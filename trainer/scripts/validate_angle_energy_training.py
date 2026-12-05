"""Controlled empirical validation of rotation-angle math in ternary energy-based training.

Tests three core hypotheses derived from 2024-2026 primary literature:
  1. Intrinsic angular distortion floor of 1-trit {-1,0,+1} vs balanced 2-trit {-4..+4}
     on R^d (shows global orthogonal rotation cannot remove the 1-trit spherical floor).
  2. Experiment E1 (2nd-order EBT / Score-Matching + Langevin dynamics in R^16):
     compares FP32, 1-trit STE (no rot), 1-trit unconstrained non-orthogonal R,
     1-trit Cayley SO(d) + hard STE (SingleQuant Prop. 1 oscillation test),
     1-trit Cayley SO(d) + smooth temperature annealing (HESTIA-style),
     and balanced 2-trit + Cayley SO(d) + smooth annealing.
  3. Experiment E2 (O(3)-equivariant energy + force training & NVE Velocity-Verlet):
     compares FP32, 1-trit m-mixing angle rotation (breaks SO(3)),
     1-trit Cartesian vector quantization (GAQ/MDDQ test),
     1-trit channel-equivariant Cayley (Q_l (x) I_{2l+1}),
     and balanced 2-trit channel-equivariant Cayley.

Records results directly to qualia tables and saves artifacts/angle_energy_validation.json.
"""
import asyncio
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import qualia

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Exact angular distortion floor of 1-trit vs balanced 2-trit on R^d
# ---------------------------------------------------------------------------
def fwht_matrix(d: int) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(d)


def quant_1trit_optimal(w: torch.Tensor) -> torch.Tensor:
    # Optimal TWN threshold delta = 0.7 * E|w|, scale alpha = E[|w| | |w|>delta]
    delta = 0.7 * w.abs().mean(dim=-1, keepdim=True)
    q = torch.zeros_like(w)
    q = torch.where(w > delta, torch.ones_like(w), q)
    q = torch.where(w < -delta, -torch.ones_like(w), q)
    num = (w * q).sum(dim=-1, keepdim=True)
    den = (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
    return (num / den) * q


def quant_2trit_balanced(w: torch.Tensor) -> torch.Tensor:
    # Balanced base-3 2-trit: n = 3*q1 + q2 in {-4..+4} with optimal LS scale
    alpha = (w.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-8)
    for _ in range(3):
        n = torch.clamp(torch.round(w / alpha), -4.0, 4.0)
        alpha = ((w * n).sum(dim=-1, keepdim=True) / (n * n).sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-8)
    n = torch.clamp(torch.round(w / alpha), -4.0, 4.0)
    return alpha * n


@torch.no_grad()
def measure_angular_floor():
    set_seed(SEED)
    out = []
    for d in [16, 64, 128, 512]:
        n_vec = 2000
        # Test both isotropic Gaussian and heavy-tailed outlier vectors (k=2 spikes of 10x)
        w_iso = torch.randn(n_vec, d, device=DEVICE)
        w_out = w_iso.clone()
        w_out[:, :2] *= 10.0
        H = fwht_matrix(d).to(DEVICE)

        def mean_angle_deg(a, b):
            cos = F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0)
            return float(torch.acos(cos).mean().item() * 180.0 / math.pi)

        row = {
            "dim": d,
            "iso_1trit_no_rot_deg": mean_angle_deg(w_iso, quant_1trit_optimal(w_iso)),
            "iso_1trit_hadamard_deg": mean_angle_deg(w_iso, quant_1trit_optimal(w_iso @ H.T) @ H),
            "iso_2trit_no_rot_deg": mean_angle_deg(w_iso, quant_2trit_balanced(w_iso)),
            "iso_2trit_hadamard_deg": mean_angle_deg(w_iso, quant_2trit_balanced(w_iso @ H.T) @ H),
            "outlier_1trit_no_rot_deg": mean_angle_deg(w_out, quant_1trit_optimal(w_out)),
            "outlier_1trit_hadamard_deg": mean_angle_deg(w_out, quant_1trit_optimal(w_out @ H.T) @ H),
            "outlier_2trit_no_rot_deg": mean_angle_deg(w_out, quant_2trit_balanced(w_out)),
            "outlier_2trit_hadamard_deg": mean_angle_deg(w_out, quant_2trit_balanced(w_out @ H.T) @ H),
        }
        out.append(row)
        print(
            f"[Angular Floor d={d:3d}] "
            f"iso 1-trit={row['iso_1trit_no_rot_deg']:.2f}deg (H={row['iso_1trit_hadamard_deg']:.2f}deg) | "
            f"iso 2-trit={row['iso_2trit_no_rot_deg']:.2f}deg | "
            f"outlier 1-trit={row['outlier_1trit_no_rot_deg']:.2f}->{row['outlier_1trit_hadamard_deg']:.2f}deg | "
            f"outlier 2-trit={row['outlier_2trit_no_rot_deg']:.2f}->{row['outlier_2trit_hadamard_deg']:.2f}deg"
        )
    return out


# ---------------------------------------------------------------------------
# Quantization + Rotation Linear layer supporting all 6 regimes
# ---------------------------------------------------------------------------
def cayley_orthogonal(skew_param: torch.Tensor) -> torch.Tensor:
    A = 0.5 * (skew_param - skew_param.T)
    I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    return torch.linalg.solve(I + A, I - A)


class RotatedQuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, mode: str, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode  # fp32, 1trit_ste, 1trit_unconstrained_ste, 1trit_cayley_ste, 1trit_cayley_soft, 2trit_cayley_soft
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.tau = 1.0
        self.hard_eval = False

        if "unconstrained" in mode:
            self.rot_param = nn.Parameter(torch.eye(in_features))
        elif "cayley" in mode:
            self.rot_param = nn.Parameter(torch.zeros(in_features, in_features))
        else:
            self.rot_param = None

    def get_rotation(self) -> torch.Tensor | None:
        if self.rot_param is None:
            return None
        if "unconstrained" in self.mode:
            return self.rot_param
        return cayley_orthogonal(self.rot_param)

    def ortho_error(self) -> float:
        R = self.get_rotation()
        if R is None:
            return 0.0
        I = torch.eye(R.shape[0], device=R.device, dtype=R.dtype)
        return float(torch.linalg.norm(R.T @ R - I, ord="fro").item())

    def _quantize_matrix(self, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "fp32":
            return W, torch.zeros_like(W, dtype=torch.int8)

        is_2trit = "2trit" in self.mode
        use_soft = ("soft" in self.mode) and (not self.hard_eval)

        if not is_2trit:
            # 1-trit levels {-1, 0, +1} with AbsMean scale (BitNet b1.58 style)
            alpha = W.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
            Wn = W / alpha
            q_hard = torch.clamp(torch.round(Wn), -1.0, 1.0)
            if use_soft:
                levels = torch.tensor([-1.0, 0.0, 1.0], device=W.device, dtype=W.dtype)
                logits = -((Wn.unsqueeze(-1) - levels) ** 2) / max(self.tau, 1e-3)
                probs = F.softmax(logits, dim=-1)
                q_soft = (probs * levels).sum(dim=-1)
                return alpha * q_soft, q_hard.detach().to(torch.int8)
            else:
                q_ste = Wn + (q_hard - Wn).detach()
                return alpha * q_ste, q_hard.detach().to(torch.int8)
        else:
            # Balanced base-3 2-trit levels {-4, -3, -2, -1, 0, +1, +2, +3, +4}
            alpha = (W.abs().amax(dim=-1, keepdim=True) / 4.0).clamp(min=1e-5)
            Wn = W / alpha
            q_hard = torch.clamp(torch.round(Wn), -4.0, 4.0)
            if use_soft:
                levels = torch.arange(-4, 5, device=W.device, dtype=W.dtype)
                logits = -((Wn.unsqueeze(-1) - levels) ** 2) / max(self.tau, 1e-3)
                probs = F.softmax(logits, dim=-1)
                q_soft = (probs * levels).sum(dim=-1)
                return alpha * q_soft, q_hard.detach().to(torch.int8)
            else:
                q_ste = Wn + (q_hard - Wn).detach()
                return alpha * q_ste, q_hard.detach().to(torch.int8)

    def current_codes(self) -> torch.Tensor:
        with torch.no_grad():
            R = self.get_rotation()
            W_rot = self.weight @ R.T if R is not None else self.weight
            _, codes = self._quantize_matrix(W_rot)
            return codes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = self.get_rotation()
        if R is not None:
            # Notice: if R is unconstrained (R^T R != I), x @ R^T followed by W_rot = W @ R^T
            # breaks exact gauge invariance W_rot @ R x = W (R^T R) x != W x!
            x_rot = x @ R.T
            W_rot = self.weight @ R.T
            W_q, _ = self._quantize_matrix(W_rot)
            return F.linear(x_rot, W_q, self.bias)
        W_q, _ = self._quantize_matrix(self.weight)
        return F.linear(x, W_q, self.bias)


# ---------------------------------------------------------------------------
# 2. Experiment E1: 2nd-order EBT + Score Matching + Langevin on R^16
# ---------------------------------------------------------------------------
class TargetEnergyLandscape:
    """Analytical multimodal energy landscape on R^16 with known exact score."""
    def __init__(self, dim=16, n_modes=4, sigma=0.55):
        set_seed(SEED)
        self.dim = dim
        self.sigma = sigma
        # Well-separated modes + mild anisotropy to test directional/angular sensitivity
        centers = torch.randn(n_modes, dim, device=DEVICE)
        centers = F.normalize(centers, dim=-1) * 2.2
        self.centers = centers
        self.aniso = torch.linspace(0.6, 1.8, dim, device=DEVICE)  # anisotropic curvature

    def energy_and_score(self, x: torch.Tensor):
        # p(x) = (1/K) sum_k exp(-0.5 * ||(x - mu_k) * sqrt(aniso)||^2 / sigma^2)
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)  # [B, K, D]
        quad = 0.5 * ((diff ** 2) * self.aniso).sum(dim=-1) / (self.sigma ** 2)  # [B, K]
        E = -torch.logsumexp(-quad, dim=-1)  # [B]
        w = F.softmax(-quad, dim=-1).unsqueeze(-1)  # [B, K, 1]
        grad_E = (w * diff * self.aniso / (self.sigma ** 2)).sum(dim=1)  # [B, D]
        return E, grad_E

    def sample_clean_and_noisy(self, n: int, noise_std: float = 0.45):
        idx = torch.randint(0, self.centers.shape[0], (n,), device=DEVICE)
        clean = self.centers[idx] + torch.randn(n, self.dim, device=DEVICE) * (self.sigma / torch.sqrt(self.aniso))
        noisy = clean + torch.randn_like(clean) * noise_std
        return clean, noisy


class QuantEBMNet(nn.Module):
    def __init__(self, dim: int, hidden: int, mode: str):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.fc1 = RotatedQuantLinear(hidden, hidden, mode)
        self.fc2 = RotatedQuantLinear(hidden, hidden, mode)
        self.out_proj = nn.Linear(hidden, 1)
        self.quant_layers = [self.fc1, self.fc2]

    def set_tau(self, tau: float):
        for l in self.quant_layers:
            l.tau = tau

    def set_hard_eval(self, flag: bool):
        for l in self.quant_layers:
            l.hard_eval = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        h = F.silu(self.fc1(h))
        h = F.silu(self.fc2(h))
        # Quadratic confining envelope + learned residual energy
        return self.out_proj(h).squeeze(-1) + 0.05 * (x ** 2).sum(dim=-1)


def run_experiment_e1():
    print("\n=== EXPERIMENT E1: 2nd-Order Energy-Based Training (EBT + Score Matching + Langevin) ===")
    landscape = TargetEnergyLandscape(dim=16, n_modes=4, sigma=0.55)
    # Fixed held-out validation set (disjoint from training batches)
    set_seed(SEED + 999)
    val_clean, val_noisy = landscape.sample_clean_and_noisy(1024, noise_std=0.45)
    _, val_true_score = landscape.energy_and_score(val_noisy)
    val_true_E, _ = landscape.energy_and_score(val_noisy)
    langevin_init = torch.randn(512, 16, device=DEVICE) * 2.5

    modes = [
        ("fp32", "FP32 baseline"),
        ("1trit_ste", "1-trit STE (no rotation)"),
        ("1trit_unconstrained_ste", "1-trit unconstrained R + STE"),
        ("1trit_cayley_ste", "1-trit Cayley SO(d) + hard STE"),
        ("1trit_cayley_soft", "1-trit Cayley SO(d) + soft anneal"),
        ("2trit_cayley_soft", "2-trit balanced + Cayley SO(d) + soft"),
    ]

    rows = []
    n_steps = 450
    alpha_ebt = 0.12
    seeds = [42, 43, 44]

    for mode, label in modes:
        seed_metrics = []
        t0 = time.perf_counter()
        for sd in seeds:
            set_seed(sd)
            model = QuantEBMNet(dim=16, hidden=64, mode=mode).to(DEVICE)
            opt = torch.optim.Adam(model.parameters(), lr=3e-3)
            prev_codes = None
            late_flip_rates = []
            late_rot_grad_norms = []

            for step in range(n_steps):
                frac = step / max(n_steps - 1, 1)
                tau = 1.0 * ((0.04 / 1.0) ** frac)
                model.set_tau(tau)
                model.set_hard_eval(False)

                clean, noisy = landscape.sample_clean_and_noisy(256, noise_std=0.45)
                _, true_score = landscape.energy_and_score(noisy)

                x_in = noisy.detach().requires_grad_(True)
                E = model(x_in)
                grad_E = torch.autograd.grad(E.sum(), x_in, create_graph=True)[0]

                x_step = x_in - alpha_ebt * grad_E
                loss_ebt = F.mse_loss(x_step, clean)
                loss_sm = F.mse_loss(grad_E, true_score)
                loss = loss_ebt + 0.35 * loss_sm

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)

                if step >= n_steps - 60:
                    gn = 0.0
                    for l in model.quant_layers:
                        if l.rot_param is not None and l.rot_param.grad is not None:
                            gn += float(l.rot_param.grad.norm().item())
                    late_rot_grad_norms.append(gn)

                opt.step()

                if step >= n_steps - 60:
                    cur_codes = torch.cat([l.current_codes().flatten() for l in model.quant_layers])
                    if prev_codes is not None and mode != "fp32":
                        late_flip_rates.append(float((cur_codes != prev_codes).float().mean().item() * 100.0))
                    prev_codes = cur_codes

            model.set_hard_eval(True)
            x_val = val_noisy.detach().requires_grad_(True)
            E_val = model(x_val)
            grad_val = torch.autograd.grad(E_val.sum(), x_val, create_graph=False)[0].detach()

            score_rel_err = float(
                (torch.linalg.norm(grad_val - val_true_score, dim=-1).mean()
                 / torch.linalg.norm(val_true_score, dim=-1).mean()).item() * 100.0
            )
            ebt_step_mse = float(F.mse_loss(val_noisy - alpha_ebt * grad_val, val_clean).item())
            e_corr = float(torch.corrcoef(torch.stack([E_val.detach(), val_true_E]))[0, 1].item())

            x_lang = langevin_init.clone()
            diverged = False
            for _ in range(30):
                x_lang = x_lang.detach().requires_grad_(True)
                g = torch.autograd.grad(model(x_lang).sum(), x_lang, create_graph=False)[0].detach()
                x_lang = x_lang.detach() - 0.06 * g.clamp(-20.0, 20.0) + math.sqrt(2 * 0.06) * 0.25 * torch.randn_like(x_lang)
                if not torch.isfinite(x_lang).all() or x_lang.abs().max().item() > 50.0:
                    diverged = True
                    break
            lang_mode_dist = 99.0 if diverged else float(torch.cdist(x_lang, landscape.centers).min(dim=-1).values.mean().item())
            seed_metrics.append({
                "score_rel_err_pct": score_rel_err,
                "ebt_step_mse": ebt_step_mse,
                "energy_corr": e_corr,
                "langevin_mode_dist": lang_mode_dist,
                "ortho_err_frob": float(np.mean([l.ortho_error() for l in model.quant_layers])),
                "late_flip_rate_pct": float(np.mean(late_flip_rates)) if late_flip_rates else 0.0,
                "rot_grad_norm_std": float(np.std(late_rot_grad_norms)) if late_rot_grad_norms else 0.0,
            })

        dt = time.perf_counter() - t0
        score_vals = [m["score_rel_err_pct"] for m in seed_metrics]
        lang_vals = [m["langevin_mode_dist"] for m in seed_metrics]
        rec = {
            "variant": mode,
            "label": label,
            "n_seeds": len(seeds),
            "trits_per_weight": 0 if mode == "fp32" else (2 if "2trit" in mode else 1),
            "rotation_group": "none" if ("no_rot" in label or mode in ("fp32", "1trit_ste")) else ("unconstrained_GL" if "unconstrained" in mode else "SO_d_Cayley"),
            "quant_training": "fp32" if mode == "fp32" else ("soft_anneal" if "soft" in mode else "hard_STE"),
            "score_rel_err_pct": round(float(np.mean(score_vals)), 3),
            "score_rel_err_sd": round(float(np.std(score_vals)), 3),
            "ebt_step_mse": round(float(np.mean([m["ebt_step_mse"] for m in seed_metrics])), 5),
            "energy_corr": round(float(np.mean([m["energy_corr"] for m in seed_metrics])), 4),
            "langevin_mode_dist": round(float(np.mean(lang_vals)), 4),
            "langevin_mode_sd": round(float(np.std(lang_vals)), 4),
            "ortho_err_frob": round(float(np.mean([m["ortho_err_frob"] for m in seed_metrics])), 6),
            "late_flip_rate_pct": round(float(np.mean([m["late_flip_rate_pct"] for m in seed_metrics])), 4),
            "rot_grad_norm_std": round(float(np.mean([m["rot_grad_norm_std"] for m in seed_metrics])), 5),
            "train_sec": round(dt, 2),
        }
        rows.append(rec)
        print(
            f"  [{mode:24s}] score_err={rec['score_rel_err_pct']:6.2f}+-{rec['score_rel_err_sd']:5.2f}% | "
            f"ebt_mse={rec['ebt_step_mse']:.4f} | E_corr={rec['energy_corr']:.3f} | "
            f"lang_dist={rec['langevin_mode_dist']:.3f}+-{rec['langevin_mode_sd']:.3f} | "
            f"ortho_err={rec['ortho_err_frob']:.4f} | flip={rec['late_flip_rate_pct']:.3f}%/step"
        )
    return rows


# ---------------------------------------------------------------------------
# 3. Experiment E2: O(3) Energy + Force Training & NVE Velocity-Verlet
# ---------------------------------------------------------------------------
def true_molecular_potential(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(3)-invariant 4-atom potential (Morse pair + 3-body angular cosine term)."""
    # pos: [B, 4, 3]
    p = pos.detach().requires_grad_(True)
    # Pairwise distances for all 6 pairs
    diff = p.unsqueeze(2) - p.unsqueeze(1)  # [B, 4, 4, 3]
    dist2 = (diff ** 2).sum(dim=-1) + torch.eye(4, device=p.device).unsqueeze(0)
    dist = torch.sqrt(dist2)
    tri_i, tri_j = torch.triu_indices(4, 4, offset=1)
    r = dist[:, tri_i, tri_j]  # [B, 6]
    # Morse potential around r0 = 1.5
    D_e, a, r0 = 1.2, 1.1, 1.5
    e_pair = (D_e * (1.0 - torch.exp(-a * (r - r0))) ** 2).sum(dim=-1)
    # 3-body angular term centered at atom 0: pairs (1,2), (1,3), (2,3)
    v1 = F.normalize(p[:, 1] - p[:, 0], dim=-1)
    v2 = F.normalize(p[:, 2] - p[:, 0], dim=-1)
    v3 = F.normalize(p[:, 3] - p[:, 0], dim=-1)
    cos_t = -1.0 / 3.0  # tetrahedral target
    e_ang = 0.8 * (((v1 * v2).sum(-1) - cos_t) ** 2 + ((v1 * v3).sum(-1) - cos_t) ** 2 + ((v2 * v3).sum(-1) - cos_t) ** 2)
    E = e_pair + e_ang
    F_true = -torch.autograd.grad(E.sum(), p, create_graph=False)[0]
    return E.detach(), F_true.detach()


def sample_molecular_geoms(n: int, noise: float = 0.22) -> torch.Tensor:
    # Start near regular tetrahedron of edge ~1.5 with random 3D rotations & thermal perturbation
    base = torch.tensor([
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [0.75, 1.299, 0.0],
        [0.75, 0.433, 1.225],
    ], device=DEVICE, dtype=torch.float32)
    base = base - base.mean(dim=0, keepdim=True)
    # Random SO(3) rotations via QR
    M = torch.randn(n, 3, 3, device=DEVICE)
    Q, R_qr = torch.linalg.qr(M)
    det = torch.linalg.det(Q).unsqueeze(-1).unsqueeze(-1)
    Q = Q * torch.sign(det)
    pos = torch.einsum("nij,kj->nki", Q, base) + torch.randn(n, 4, 3, device=DEVICE) * noise
    return pos


class EquivariantQuantPotential(nn.Module):
    """Exact O(3)-equivariant scalar (l=0) + vector (l=1) potential (bias=False on l=1 by Schur's Lemma)."""
    def __init__(self, c: int, mode: str):
        super().__init__()
        self.c = c
        self.mode = mode  # fp32, 1trit_bad_mmix, 1trit_cartesian_ste, 1trit_equiv_cayley_ste, 1trit_equiv_cayley_soft, 2trit_equiv_cayley_soft
        self.rbf_centers = nn.Parameter(torch.linspace(0.7, 2.5, 24), requires_grad=False)
        self.edge_s = nn.Linear(24, c)
        self.edge_v = nn.Linear(24, c)

        qmode = (
            "fp32" if mode == "fp32"
            else ("2trit_cayley_soft" if "2trit" in mode
                  else ("1trit_cayley_soft" if "cayley_soft" in mode
                        else ("1trit_cayley_ste" if "cayley_ste" in mode else "1trit_ste")))
        )
        # Schur's Lemma: l=0 scalar mixer may have bias, l=1 equivariant vector mixer MUST have bias=False!
        self.s_mix = RotatedQuantLinear(c, c, qmode, bias=True)
        self.v_mix = RotatedQuantLinear(c, c, qmode, bias=False)
        if mode == "1trit_bad_mmix":
            self.bad_m_rot = nn.Parameter(torch.zeros(3, 3))
        else:
            self.bad_m_rot = None

        self.readout = nn.Sequential(nn.Linear(2 * c, c), nn.SiLU(), nn.Linear(c, 1))
        self.quant_layers = [self.s_mix, self.v_mix]

    def set_tau(self, tau: float):
        for l in self.quant_layers:
            l.tau = tau

    def set_hard_eval(self, flag: bool):
        for l in self.quant_layers:
            l.hard_eval = flag

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        B, N, _ = pos.shape
        diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # [B, N, N, 3]
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
        mask = (1.0 - torch.eye(N, device=pos.device)).unsqueeze(0)
        u = diff / dist.unsqueeze(-1).clamp(min=1e-4)

        rbf = torch.exp(-((dist.unsqueeze(-1) - self.rbf_centers) ** 2) / 0.08) * mask.unsqueeze(-1)
        h_s = F.silu(self.edge_s(rbf)).sum(dim=2)  # [B, N, C] invariant l=0
        v_w = self.edge_v(rbf)  # [B, N, N, C]
        h_v = torch.einsum("bnjc,bnjm->bncm", v_w, u)  # [B, N, C, 3] equivariant l=1

        if self.mode == "1trit_bad_mmix":
            # WRONG angle math: rotates & quantizes magnetic index m={x,y,z} in fixed frame (breaks SO(3)!)
            Rm = cayley_orthogonal(self.bad_m_rot)
            h_v_rot = torch.einsum("bncm,km->bnck", h_v, Rm)
            sc = h_v_rot.abs().mean(dim=(-1, -2), keepdim=True).clamp(min=1e-4)
            hv_n = h_v_rot / sc
            hv_q = hv_n + (torch.clamp(torch.round(hv_n), -1.0, 1.0) - hv_n).detach()
            h_v = sc * hv_q
        elif self.mode == "1trit_cartesian_ste":
            # Cartesian grid quantization on l=1 vector components (GAQ/MDDQ arXiv:2603.05343 failure test!)
            sc = h_v.abs().mean(dim=(-1, -2), keepdim=True).clamp(min=1e-4)
            hv_n = h_v / sc
            hv_q = hv_n + (torch.clamp(torch.round(hv_n), -1.0, 1.0) - hv_n).detach()
            h_v = sc * hv_q

        # Channel mixing: v_mix has bias=False and acts identically on m=0,1,2 -> exact Q_l (x) I_3 equivariance!
        h_s2 = F.silu(self.s_mix(h_s))
        h_v2 = self.v_mix(h_v.transpose(-1, -2)).transpose(-1, -2)
        v_inv = torch.sqrt((h_v2 ** 2).sum(dim=-1) + 1e-6)  # O(3)-invariant norm of l=1 channels
        feat = torch.cat([h_s2, v_inv], dim=-1)
        return self.readout(feat).sum(dim=(1, 2))


def run_experiment_e2():
    print("\n=== EXPERIMENT E2: O(3) Energy + Force Training & NVE Energy Conservation ===")
    set_seed(SEED)
    train_pos = sample_molecular_geoms(2048, noise=0.22)
    train_E, train_F = true_molecular_potential(train_pos)
    set_seed(SEED + 555)
    val_pos = sample_molecular_geoms(512, noise=0.22)
    val_E, val_F = true_molecular_potential(val_pos)

    M = torch.randn(16, 3, 3, device=DEVICE)
    Q_test, _ = torch.linalg.qr(M)
    Q_test = Q_test * torch.sign(torch.linalg.det(Q_test)).view(-1, 1, 1)

    modes = [
        ("fp32", "FP32 O(3) baseline"),
        ("1trit_bad_mmix", "1-trit bad m-mixing angle (breaks SO(3))"),
        ("1trit_cartesian_ste", "1-trit Cartesian vector quant + STE"),
        ("1trit_equiv_cayley_ste", "1-trit channel-equiv Cayley + hard STE"),
        ("1trit_equiv_cayley_soft", "1-trit channel-equiv Cayley + soft anneal"),
        ("2trit_equiv_cayley_soft", "2-trit balanced + channel-equiv Cayley"),
    ]

    rows = []
    n_epochs = 65
    batch_size = 128

    for mode, label in modes:
        set_seed(SEED)
        model = EquivariantQuantPotential(c=48, mode=mode).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=4e-3)
        t0 = time.perf_counter()

        for ep in range(n_epochs):
            frac = ep / max(n_epochs - 1, 1)
            model.set_tau(1.0 * ((0.04 / 1.0) ** frac))
            model.set_hard_eval(False)
            perm = torch.randperm(train_pos.shape[0], device=DEVICE)
            for i in range(0, train_pos.shape[0], batch_size):
                idx = perm[i : i + batch_size]
                p = train_pos[idx].detach().requires_grad_(True)
                E_pred = model(p)
                F_pred = -torch.autograd.grad(E_pred.sum(), p, create_graph=True)[0]
                loss = F.l1_loss(E_pred, train_E[idx]) + 10.0 * F.l1_loss(F_pred, train_F[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()

        model.set_hard_eval(True)
        pv = val_pos.detach().requires_grad_(True)
        Ev = model(pv)
        Fv = -torch.autograd.grad(Ev.sum(), pv, create_graph=False)[0].detach()
        e_mae = float(F.l1_loss(Ev.detach(), val_E).item())
        f_mae = float(F.l1_loss(Fv, val_F).item())

        sub_p = val_pos[:32]
        p0 = sub_p.detach().requires_grad_(True)
        F0 = -torch.autograd.grad(model(p0).sum(), p0, create_graph=False)[0].detach()
        lee_vals = []
        for R in Q_test:
            pr = torch.einsum("ij,bnj->bni", R, sub_p).detach().requires_grad_(True)
            Fr = -torch.autograd.grad(model(pr).sum(), pr, create_graph=False)[0].detach()
            RF0 = torch.einsum("ij,bnj->bni", R, F0)
            lee_vals.append(float((Fr - RF0).abs().max().item()))
        lee_force_max = float(np.mean(lee_vals))

        # NVE microcanonical Velocity-Verlet integration (300 steps, dt=0.015, 16 trajectories)
        r_md = val_pos[:16].clone()
        v_md = torch.randn_like(r_md) * 0.12
        v_md = v_md - v_md.mean(dim=1, keepdim=True)
        dt_md = 0.015

        def eval_EF(pos_t):
            pt = pos_t.detach().requires_grad_(True)
            et = model(pt)
            ft = -torch.autograd.grad(et.sum(), pt, create_graph=False)[0].detach()
            return et.detach(), ft

        E0_md, F_md = eval_EF(r_md)
        Etot0 = E0_md + 0.5 * (v_md ** 2).sum(dim=(1, 2))
        max_drift = 0.0
        for _ in range(300):
            v_half = v_md + 0.5 * dt_md * F_md
            r_md = r_md + dt_md * v_half
            E_md, F_md = eval_EF(r_md)
            v_md = v_half + 0.5 * dt_md * F_md
            Etot = E_md + 0.5 * (v_md ** 2).sum(dim=(1, 2))
            cur_drift = float((Etot - Etot0).abs().mean().item())
            if not math.isfinite(cur_drift) or cur_drift > 50.0:
                max_drift = 50.0
                break
            max_drift = max(max_drift, cur_drift)

        dt = time.perf_counter() - t0
        rec = {
            "variant": mode,
            "label": label,
            "trits_per_weight": 0 if mode == "fp32" else (2 if "2trit" in mode else 1),
            "preserves_O3": mode in ("fp32", "1trit_equiv_cayley_ste", "1trit_equiv_cayley_soft", "2trit_equiv_cayley_soft"),
            "energy_mae": round(e_mae, 5),
            "force_mae": round(f_mae, 5),
            "lee_force_max": round(lee_force_max, 6),
            "nve_max_energy_drift": round(max_drift, 5),
            "train_sec": round(dt, 2),
        }
        rows.append(rec)
        print(
            f"  [{mode:23s}] E_MAE={e_mae:.4f} | F_MAE={f_mae:.4f} | "
            f"LEE_F={lee_force_max:.2e} | NVE_drift={max_drift:.5f}"
        )
    return rows


async def main():
    os.makedirs("artifacts", exist_ok=True)
    print(f"Running controlled angle + ternary energy-training validation on {DEVICE}")
    ang_rows = measure_angular_floor()
    e1_rows = run_experiment_e1()
    e2_rows = run_experiment_e2()

    payload = {
        "device": str(DEVICE),
        "seed": SEED,
        "angular_floor": ang_rows,
        "exp_e1_ebm_2nd_order": e1_rows,
        "exp_e2_o3_force_nve": e2_rows,
    }
    with open("artifacts/angle_energy_validation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Record experimental tables into Qualia Knowledge Graph
    t1 = qualia.table(
        "angle-ebm-2nd-order-multiseed",
        title="2nd-order EBM and Langevin training under ternary angle parameterizations (3 seeds)",
        replace_own=True,
    )
    r1 = await t1.write(e1_rows, row_ids=[r["variant"] for r in e1_rows])
    print("Wrote table angle-ebm-2nd-order-multiseed:", r1)

    t2 = qualia.table(
        "angle-o3-force-nve-eval",
        title="O(3) energy-force training and NVE drift under ternary angle parameterizations",
        replace_own=True,
    )
    r2 = await t2.write(e2_rows, row_ids=[r["variant"] for r in e2_rows])
    print("Wrote table angle-o3-force-nve-eval:", r2)

    t3 = qualia.table(
        "ternary-angular-floor",
        title="Intrinsic angular quantization error floor of 1-trit vs balanced 2-trit",
        replace_own=True,
    )
    r3 = await t3.write(ang_rows, row_ids=[f"d{r['dim']}" for r in ang_rows])
    print("Wrote table ternary-angular-floor:", r3)


if __name__ == "__main__":
    asyncio.run(main())
