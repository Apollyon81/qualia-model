"""Formal Hardening Module v11.7 for the 6 Geometric Pillars of Voltron 1.1 Mini.

Implements exact primary-literature constructions resolving the formal gaps identified in
the 6-pillar audit (C-ae5903fb0f5c):
  1. Unbiased O(1) 1-sample True Fisher diagonal estimator (Kunstner, Balles & Hennig,
     NeurIPS 2019, arXiv:1905.12558v3 Appendix B Eq. 38; Martens 2020 JMLR arXiv:1412.1193).
  2. Mini-batch SGD gradient noise anisotropy & effective rank tracker (Chaudhari & Soatto,
     ICLR 2018, arXiv:1710.11029v2).
  3. Exact scale-invariant Nash-MTL bargaining solver G^T G alpha = 1/alpha (Navon et al.,
     ICML 2022, arXiv:2202.01017v2 Claim 3.1) and PCGrad gradient surgery (Yu et al.,
     NeurIPS 2020, arXiv:2001.06782v4).
  4. 2-hop Simplicial Normalized Orthogonal Sheaf Laplacian with non-trivial H^1 obstruction
     (Hansen & Ghrist 2019 arXiv:1808.01513v2; Singer & Wu 2012 arXiv:1102.0075; Bodnar et al.
     NeurIPS 2022 arXiv:2202.04579 Def. 2), exact so(k) Lie matrix logarithm, and Davis-Kahan
     PCA subspace stability bound.
  5. Discrete Wilczek-Zee SU(2) plaquette connection verifying BOTH sides of the Impens &
     Guery-Odelin Quantum Geometric Limit (arXiv:2605.28754v1 Eqs. 4-5) and exact local
     SU(2) gauge invariance (Simon 1983 PRL 51:2167; Wilczek & Zee 1984 PRL 52:2111).
  6. QuIP# Lemma 3.1 incoherence audit (deterministic H_b vs Randomized Hadamard S_U H_b S_V)
     and 2-trit vs Gaussian rate-distortion gap (Chee et al. 2307.13304; Tseng et al. 2402.04396).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.balanced_ternary_2trit import encode_balanced_2trit, fit_optimal_alpha_2trit
from src.rotations_ternary import apply_block_hadamard


# ---------------------------------------------------------------------------
# 1. P4 + P5: Unbiased O(1) 1-Sample True Fisher (Kunstner 1905.12558v3 App. B Eq. 38)
#    & Mini-Batch SGD Noise Anisotropy (Chaudhari & Soatto 1710.11029v2)
# ---------------------------------------------------------------------------

def estimate_true_fisher_diag_1sample(
    logits: torch.Tensor,
    params: Sequence[nn.Parameter],
    retain_graph: bool = False,
    generator: Optional[torch.Generator] = None,
) -> list[torch.Tensor]:
    """Unbiased O(1)-backward estimator of the diagonal True Fisher Information Matrix.

    Source: Kunstner, Balles & Hennig (NeurIPS 2019, arXiv:1905.12558v3, Appendix B Eq. 38).
    Samples y_tilde_n ~ p_theta(y | x_n) independently for each token/example n=1..N and
    computes g = grad_theta( (1 / sqrt(N)) * sum_n log p_theta(y_tilde_n | x_n) ).
    Because the score identity gives E_{y_tilde ~ p_theta}[grad log p(y_tilde | x_n)] = 0
    identically, all cross terms m != n vanish in expectation, so g^2 is an exact unbiased
    estimator of (1/N) sum_n E_{y ~ p_theta}[(grad log p(y | x_n))^2] = diag(F_true(theta)).
    """
    logits_2d = logits.float().reshape(-1, logits.shape[-1])
    n_items = max(int(logits_2d.shape[0]), 1)
    with torch.no_grad():
        probs = F.softmax(logits_2d, dim=-1)
        y_tilde = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    log_p = F.log_softmax(logits_2d, dim=-1)
    idx = torch.arange(n_items, device=logits_2d.device)
    score_sum = log_p[idx, y_tilde].sum() / math.sqrt(float(n_items))
    grads = torch.autograd.grad(
        score_sum,
        list(params),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    out: list[torch.Tensor] = []
    for p, g in zip(params, grads):
        if g is None:
            out.append(torch.zeros(p.shape, device=p.device, dtype=torch.float32))
        else:
            out.append(g.detach().float().pow(2))
    return out


def estimate_true_fisher_diag_from_hidden(
    h_student_final: torch.Tensor,
    norm_layer: nn.Module,
    lm_head_w: torch.Tensor,
    params: Sequence[nn.Parameter],
    temperature: float = 1.0,
    chunk: int = 32,
    retain_graph: bool = False,
    generator: Optional[torch.Generator] = None,
) -> list[torch.Tensor]:
    """Memory-bounded chunked 1-sample unbiased True Fisher diagonal estimator for 24L LLMs.

    Avoids materializing full [B*T, vocab_size] logits while preserving exact unbiasedness
    of Kunstner (1905.12558v3) Appendix B Eq. 38 in a single backward pass.
    """
    B, T, D = h_student_final.shape
    hs_norm = norm_layer(h_student_final).reshape(B * T, D)
    n_toks = max(int(B * T), 1)
    score_acc = h_student_final.new_tensor(0.0, dtype=torch.float32)
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    for s in range(0, n_toks, chunk):
        e = min(s + chunk, n_toks)
        logits_c = F.linear(hs_norm[s:e], lm_head_w).float() * inv_temp
        with torch.no_grad():
            probs_c = F.softmax(logits_c, dim=-1)
            y_c = torch.multinomial(probs_c, num_samples=1, generator=generator).squeeze(-1)
        log_p_c = F.log_softmax(logits_c, dim=-1)
        idx_c = torch.arange(e - s, device=logits_c.device)
        score_acc = score_acc + log_p_c[idx_c, y_c].sum()
    score_obj = score_acc / math.sqrt(float(n_toks))
    grads = torch.autograd.grad(
        score_obj,
        list(params),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    out: list[torch.Tensor] = []
    for p, g in zip(params, grads):
        if g is None:
            out.append(torch.zeros(p.shape, device=p.device, dtype=torch.float32))
        else:
            out.append(g.detach().float().pow(2))
    return out


@torch.no_grad()
def compute_sgd_noise_anisotropy(micro_grads: Sequence[torch.Tensor]) -> dict[str, float]:
    """Measure mini-batch gradient noise covariance D(theta) effective rank & anisotropy.

    Source: Chaudhari & Soatto (ICLR 2018, arXiv:1710.11029v2).
    Uses the exact K x K Gram matrix M = (1/K) G_c G_c^T (identical non-zero spectrum to
    D = (1/K) G_c^T G_c in R^{d x d}) to compute participation-ratio effective rank:
        r_eff = (Tr M)^2 / Tr(M^2),  eff_rank_ratio = r_eff / min(K - 1, d).
    Values near 1 indicate near-isotropic equilibrium noise; small values (<0.2) flag strong
    anisotropy where SGD minimizes a modified potential with non-equilibrium currents j(x) != 0.
    """
    k = len(micro_grads)
    if k < 2:
        return {
            "n_samples": float(k),
            "eff_rank": 1.0,
            "eff_rank_ratio": 1.0,
            "eff_rank_over_dim": 1.0,
            "top1_var_frac": 1.0,
            "noise_trace": 0.0,
        }
    G = torch.stack([g.detach().float().reshape(-1) for g in micro_grads], dim=0)  # [K, d]
    d = int(G.shape[1])
    Gc = G - G.mean(dim=0, keepdim=True)
    M = (Gc @ Gc.T) / float(k)  # [K, K] PSD
    tr_m = float(torch.trace(M).item())
    tr_m2 = float((M * M).sum().item())
    if tr_m <= 1e-18 or tr_m2 <= 1e-30:
        return {
            "n_samples": float(k),
            "eff_rank": 0.0,
            "eff_rank_ratio": 0.0,
            "eff_rank_over_dim": 0.0,
            "top1_var_frac": 0.0,
            "noise_trace": 0.0,
        }
    r_eff = (tr_m * tr_m) / tr_m2
    max_obs_rank = float(max(min(k - 1, d), 1))
    eigs = torch.linalg.eigvalsh(M.double()).clamp(min=0.0)
    top1_frac = float(eigs[-1].item() / max(tr_m, 1e-18))
    return {
        "n_samples": float(k),
        "eff_rank": float(r_eff),
        "eff_rank_ratio": float(min(r_eff / max_obs_rank, 1.0)),
        "eff_rank_over_dim": float(min(r_eff / max(float(d), 1.0), 1.0)),
        "top1_var_frac": top1_frac,
        "noise_trace": tr_m,
    }


# ---------------------------------------------------------------------------
# 2. P5: Exact Scale-Invariant Nash-MTL (Navon 2202.01017v2 Claim 3.1) & PCGrad (Yu 2001.06782v4)
# ---------------------------------------------------------------------------

def nash_mtl_combine(
    grads: Sequence[torch.Tensor],
    max_iter: int = 100,
    tol: float = 1e-11,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact Nash Bargaining Multi-Task Gradient Combiner solving G^T G alpha = 1 / alpha.

    Source: Navon et al. (ICML 2022, arXiv:2202.01017v2, Claim 3.1).
    - For K=2 linearly independent gradients, uses the exact analytical solution:
          alpha_1 = 1 / (||g_1|| * sqrt(1 + cos(g_1, g_2))),
          alpha_2 = 1 / (||g_2|| * sqrt(1 + cos(g_1, g_2))),
      which is strictly invariant to positive rescaling g_i -> c_i g_i and satisfies
      d^T g_i = 1 / alpha_i > 0 for both tasks whenever cos > -1.
    - For K>2, solves F(u) = e^u * (M e^u) - 1 = 0 in log-weights u = log(alpha) via
      damped Newton steps on the SPD Jacobian J(u) = diag(e^u * (M e^u)) + diag(e^u) M diag(e^u).
    """
    K = len(grads)
    assert K >= 1
    ref = grads[0]
    if K == 1:
        g0 = ref.detach().float()
        n0 = float(g0.norm().item())
        alpha0 = 1.0 / max(n0, eps)
        return (alpha0 * g0).to(dtype=ref.dtype), {"nash_residual": 0.0, "conflict": 0.0, "cos_sim": 1.0}

    G = torch.stack([g.detach().to(torch.float64).reshape(-1) for g in grads], dim=1)  # [d, K]
    norms = G.norm(dim=0)
    active = norms > eps
    if int(active.sum().item()) == 0:
        return torch.zeros_like(ref), {"nash_residual": 0.0, "conflict": 0.0, "cos_sim": 0.0}
    if int(active.sum().item()) == 1:
        idx = int(torch.nonzero(active, as_tuple=False)[0].item())
        a_i = 1.0 / float(norms[idx].item())
        d_out = (a_i * G[:, idx]).reshape(ref.shape).to(dtype=ref.dtype)
        return d_out, {"nash_residual": 0.0, "conflict": 0.0, "cos_sim": 0.0}

    M = G.T @ G  # [K, K] PSD
    cos12 = float((M[0, 1] / (norms[0] * norms[1]).clamp(min=eps)).clamp(-1.0, 1.0).item())
    if K == 2:
        denom = math.sqrt(max(1.0 + cos12, eps))
        alpha = torch.tensor(
            [1.0 / (float(norms[0].item()) * denom), 1.0 / (float(norms[1].item()) * denom)],
            device=G.device,
            dtype=torch.float64,
        )
    else:
        # Regularize slightly only if near rank-deficient
        M_reg = M + (1e-12 * float(torch.trace(M).item()) / K) * torch.eye(K, device=G.device, dtype=torch.float64)
        u = -torch.log(norms.clamp(min=eps))
        for _ in range(max_iter):
            a = torch.exp(u)
            Ma = M_reg @ a
            res = a * Ma - 1.0
            if float(res.abs().max().item()) < tol:
                break
            J = torch.diag(a * Ma) + (a[:, None] * M_reg) * a[None, :]
            J = J + 1e-12 * torch.eye(K, device=G.device, dtype=torch.float64)
            step = torch.linalg.solve(J, res)
            # Backtracking line search on ||res||^2
            cur_norm = float(res.pow(2).sum().item())
            t_ls = 1.0
            while t_ls > 1e-6:
                u_try = (u - t_ls * step).clamp(-30.0, 30.0)
                a_try = torch.exp(u_try)
                r_try = a_try * (M_reg @ a_try) - 1.0
                if float(r_try.pow(2).sum().item()) < cur_norm:
                    u = u_try
                    break
                t_ls *= 0.5
            else:
                u = (u - t_ls * step).clamp(-30.0, 30.0)
        alpha = torch.exp(u)

    d_flat = G @ alpha
    nash_res = float((alpha * (M @ alpha) - 1.0).abs().max().item())
    d_out = d_flat.reshape(ref.shape).to(dtype=ref.dtype)
    return d_out, {
        "nash_residual": nash_res,
        "conflict": float(cos12 < 0.0),
        "cos_sim": cos12,
        "alpha_0": float(alpha[0].item()),
        "alpha_1": float(alpha[1].item()),
        "dot_g1": float((d_flat * G[:, 0]).sum().item()),
        "dot_g2": float((d_flat * G[:, 1]).sum().item()),
    }


def pcgrad_combine(
    grads: Sequence[torch.Tensor],
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Projecting Conflicting Gradients (PCGrad, Yu et al., NeurIPS 2020, arXiv:2001.06782v4).

    For each task gradient g_i, projects out any conflicting component along g_j whenever
    <g_i, g_j> < 0: g_i <- g_i - (<g_i, g_j> / ||g_j||^2) g_j, then sums projected gradients.
    """
    K = len(grads)
    assert K >= 1
    ref = grads[0]
    g_orig = [g.detach().to(torch.float64).reshape(-1) for g in grads]
    g_proj = [g.clone() for g in g_orig]
    n_conflicts = 0
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            dot_ij = float((g_proj[i] * g_orig[j]).sum().item())
            if dot_ij < 0.0:
                nj_sq = float((g_orig[j] * g_orig[j]).sum().item())
                if nj_sq > eps:
                    g_proj[i] = g_proj[i] - (dot_ij / nj_sq) * g_orig[j]
                    n_conflicts += 1
    d_flat = sum(g_proj)
    cos12 = 0.0
    if K >= 2:
        n1, n2 = float(g_orig[0].norm().item()), float(g_orig[1].norm().item())
        cos12 = float((g_orig[0] * g_orig[1]).sum().item() / max(n1 * n2, eps))
    return d_flat.reshape(ref.shape).to(dtype=ref.dtype), {
        "n_projections": float(n_conflicts),
        "conflict": float(n_conflicts > 0),
        "cos_sim": cos12,
        "dot_g1": float((d_flat * g_orig[0]).sum().item()),
        "dot_g2": float((d_flat * g_orig[1]).sum().item()) if K >= 2 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. P6: 2-Hop Simplicial Normalized Sheaf Laplacian (H^1 != 0) + Exact so(k) Matrix Log
#    & Davis-Kahan PCA Stability (Hansen & Ghrist 1808.01513; Singer & Wu 1102.0075; Bodnar 2202.04579)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_simplicial_sheaf_laplacian_2hop(
    F_1hop: Sequence[torch.Tensor],
    F_2hop: Sequence[torch.Tensor],
    zero_tol: float = 1e-8,
) -> dict:
    """Build exact Normalized Orthogonal Sheaf Laplacian Delta_F = D^{-1/2} L_F D^{-1/2}
    over a 1-hop + 2-hop triangle complex (non-trivial cycle topology allowing H^1 != 0).

    Unlike a 1D chain (tree, where every O(k)-bundle is gauge-equivalent to the constant sheaf
    with H^1 = 0), including the 2-hop edges directly in BOTH L_F and the degree matrix D_m
    preserves exact Bodnar (2202.04579) Def. 2 normalization (spectrum strictly in [0, 2])
    while making dim ker(Delta_F) = dim H^0(X; F) drop from k (flat bundle) to < k whenever
    2-hop triangle holonomy H_m = F_{m->m+2}^T F_{m+1->m+2} F_{m->m+1} != I_k.
    """
    n1 = len(F_1hop)
    M = n1 + 1
    assert len(F_2hop) == max(M - 2, 0), f"Expected {max(M - 2, 0)} 2-hop maps, got {len(F_2hop)}"
    k = int(F_1hop[0].shape[0])
    device = F_1hop[0].device
    dtype = torch.float64

    L = torch.zeros(M * k, M * k, device=device, dtype=dtype)
    deg = [0] * M
    I_k = torch.eye(k, device=device, dtype=dtype)

    def _add_edge(u: int, v: int, F_uv: torch.Tensor) -> None:
        F64 = F_uv.detach().to(device=device, dtype=dtype)
        deg[u] += 1
        deg[v] += 1
        su, sv = u * k, v * k
        L[su : su + k, su : su + k] += F64.T @ F64
        L[sv : sv + k, sv : sv + k] += I_k
        L[su : su + k, sv : sv + k] -= F64.T
        L[sv : sv + k, su : su + k] -= F64

    for m, Fm in enumerate(F_1hop):
        _add_edge(m, m + 1, Fm)
    for m, Fm2 in enumerate(F_2hop):
        _add_edge(m, m + 2, Fm2)

    inv_sd = torch.zeros(M * k, device=device, dtype=dtype)
    for m in range(M):
        inv_sd[m * k : (m + 1) * k] = 1.0 / math.sqrt(max(deg[m], 1))
    Delta_raw = (inv_sd[:, None] * L) * inv_sd[None, :]
    sym_err = float((Delta_raw - Delta_raw.T).abs().max().item())
    Delta_F = 0.5 * (Delta_raw + Delta_raw.T)
    eigs = torch.linalg.eigvalsh(Delta_F)
    dim_h0 = int((eigs.abs() < zero_tol).sum().item())
    return {
        "Delta_F": Delta_F,
        "degrees": deg,
        "sym_err": sym_err,
        "eig_min": float(eigs[0].item()),
        "eig_max": float(eigs[-1].item()),
        "dim_h0": dim_h0,
        "cohomology_obstructed": bool(dim_h0 < k),
    }


@torch.no_grad()
def so_matrix_log(R: torch.Tensor) -> torch.Tensor:
    """Exact principal Lie-algebra matrix logarithm log(R) in so(k) for R in SO(k).

    Replaces the first-order approximation 0.5*(R - R^T) = sin(Theta) (which incurs O(||Theta||^3)
    error at large angles) with exact complex spectral decomposition of the unitary matrix R
    in float64 / complex128, guaranteeing ||exp(log(R)) - R||_F ~ 1e-15 and log(R)^T = -log(R).
    """
    R64 = R.detach().to(torch.float64)
    # Re-project to exact SO(k) for numerical cleanliness if near machine noise
    U, _, Vh = torch.linalg.svd(R64, full_matrices=False)
    Q = U @ Vh
    if float(torch.linalg.det(Q).item()) < 0.0:
        U[:, -1] *= -1.0
        Q = U @ Vh
    evals, evecs = torch.linalg.eig(Q.to(torch.complex128))
    angles = torch.angle(evals)  # principal branch (-pi, pi]
    # Note: for normal/unitary Q, evecs is unitary up to degenerate eigenspaces; solve handles any degeneracy
    log_c = torch.linalg.solve(evecs.T, (evecs * (1j * angles).unsqueeze(0)).T).T
    log_r = log_c.real
    return 0.5 * (log_r - log_r.T)


@torch.no_grad()
def pca_subspace_stability_davis_kahan(U_a: torch.Tensor, U_b: torch.Tensor) -> dict[str, float]:
    """Measure principal-angle (sin Theta) stability between two orthonormal PCA bases U_a, U_b [D, k]."""
    Qa = torch.linalg.qr(U_a.detach().to(torch.float64)).Q
    Qb = torch.linalg.qr(U_b.detach().to(torch.float64)).Q
    svals = torch.linalg.svdvals(Qa.T @ Qb).clamp(-1.0, 1.0)
    sin_th = torch.sqrt((1.0 - svals * svals).clamp(min=0.0))
    return {
        "max_sin_theta": float(sin_th.max().item()),
        "rms_sin_theta": float(sin_th.pow(2).mean().sqrt().item()),
        "min_cos_theta": float(svals.min().item()),
    }


# ---------------------------------------------------------------------------
# 4. P3: Discrete Wilczek-Zee SU(2) Plaquette Connection & Full QGL (LHS <= RHS)
#    (Impens & Guery-Odelin 2605.28754v1 Eqs. 4-5; Simon 1983; Wilczek & Zee 1984)
# ---------------------------------------------------------------------------

def _su2_from_vec(a: torch.Tensor) -> torch.Tensor:
    """Exact su(2) -> SU(2) exponential exp(-i/2 * a . sigma) in complex128."""
    a64 = a.to(torch.float64)
    th_sq = float((a64 * a64).sum().item())
    th = math.sqrt(th_sq)
    half = 0.5 * th
    sinc_h = (math.sin(half) / th) if th > 1e-8 else (0.5 - th_sq / 48.0)
    q0 = math.cos(half)
    qx = -float(a64[0].item()) * sinc_h
    qy = -float(a64[1].item()) * sinc_h
    qz = -float(a64[2].item()) * sinc_h
    return torch.tensor(
        [[complex(q0, qz), complex(-qy, qx)], [complex(qy, qx), complex(q0, -qz)]],
        dtype=torch.complex128,
        device=a.device,
    )


def _su2_qgl_hs_norm(U: torch.Tensor) -> float:
    """Exact normalized Hilbert-Schmidt holonomy magnitude ||log_min U||_HS for U in SU(2).

    Under Impens & Guery-Odelin (2605.28754v1) inner product <A, B>_HS = (1/N) Tr(A^dag B)
    with N=2, an SU(2) matrix with eigenvalues exp(+/- i theta/2) has ||log_min U||_HS = |theta|/2
    = arccos(clamp(Re(Tr(U)/2), -1, 1)).
    """
    half_tr = float((0.5 * torch.trace(U)).real.item())
    half_tr = max(-1.0, min(1.0, half_tr))
    return float(math.acos(half_tr))


@torch.no_grad()
def compute_wilczek_zee_plaquette_qgl(
    grid_n: int = 4,
    field_strength: float = 0.3,
    seed: int = 0,
    su2_generators: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    """Verify BOTH sides of Impens & Guery-Odelin QGL (2605.28754v1 Eqs. 4-5) and exact local
    SU(2) gauge invariance on a discrete n x n Wilczek-Zee plaquette lattice.

    Builds SU(2) link matrices Ux[i, j] (horizontal (i,j)->(i+1,j)) and Uy[i, j] (vertical
    (i,j)->(i,j+1)), computes:
      - Boundary Wilson loop U(C) around the outer perimeter of the n x n surface Sigma(C),
      - LHS = ||log_min U(C)||_HS,
      - RHS = sum_{i,j} ||log_min W_{i,j}||_HS where W_{i,j} = Ux[i,j] Uy[i+1,j] Ux[i,j+1]^dag Uy[i,j]^dag
        is the exact discrete non-Abelian curvature plaquette exp(F_{ij} dS),
      - Gauge invariance check under random local g[i,j] in SU(2) at every vertex.
    """
    gen = torch.Generator().manual_seed(int(seed))
    n = int(grid_n)
    # Build link matrices Ux[n, n+1] and Uy[n+1, n]
    Ux = [[None for _ in range(n + 1)] for _ in range(n)]
    Uy = [[None for _ in range(n)] for _ in range(n + 1)]

    if su2_generators is not None and su2_generators.numel() >= 3:
        pool = su2_generators.detach().to(torch.float64).reshape(-1, 3)
        p_len = int(pool.shape[0])
        k_idx = 0
        for i in range(n):
            for j in range(n + 1):
                v = pool[k_idx % p_len] * (0.25 if field_strength == 0.0 else float(field_strength))
                Ux[i][j] = _su2_from_vec(v)
                k_idx += 1
        for i in range(n + 1):
            for j in range(n):
                v = pool[k_idx % p_len] * (0.25 if field_strength == 0.0 else float(field_strength))
                Uy[i][j] = _su2_from_vec(v)
                k_idx += 1
    else:
        for i in range(n):
            for j in range(n + 1):
                v = torch.randn(3, generator=gen, dtype=torch.float64) * float(field_strength)
                Ux[i][j] = _su2_from_vec(v)
        for i in range(n + 1):
            for j in range(n):
                v = torch.randn(3, generator=gen, dtype=torch.float64) * float(field_strength)
                Uy[i][j] = _su2_from_vec(v)

    def _eval_loop_and_flux(ux, uy) -> tuple[float, float]:
        # Outer boundary loop C starting at (0, 0): bottom -> right -> top^{-1} -> left^{-1}
        U_loop = torch.eye(2, dtype=torch.complex128)
        for i in range(n):
            U_loop = U_loop @ ux[i][0]
        for j in range(n):
            U_loop = U_loop @ uy[n][j]
        for i in range(n - 1, -1, -1):
            U_loop = U_loop @ ux[i][n].conj().T
        for j in range(n - 1, -1, -1):
            U_loop = U_loop @ uy[0][j].conj().T
        lhs = _su2_qgl_hs_norm(U_loop)

        rhs = 0.0
        for i in range(n):
            for j in range(n):
                W_ij = ux[i][j] @ uy[i + 1][j] @ ux[i][j + 1].conj().T @ uy[i][j].conj().T
                rhs += _su2_qgl_hs_norm(W_ij)
        return lhs, rhs

    lhs, rhs = _eval_loop_and_flux(Ux, Uy)

    # Apply arbitrary local SU(2) gauge transformation g[i, j] at every vertex
    g_vert = [
        [_su2_from_vec(torch.randn(3, generator=gen, dtype=torch.float64) * 1.5) for _ in range(n + 1)]
        for _ in range(n + 1)
    ]
    Ux_g = [[g_vert[i][j] @ Ux[i][j] @ g_vert[i + 1][j].conj().T for j in range(n + 1)] for i in range(n)]
    Uy_g = [[g_vert[i][j] @ Uy[i][j] @ g_vert[i][j + 1].conj().T for j in range(n)] for i in range(n + 1)]
    lhs_g, rhs_g = _eval_loop_and_flux(Ux_g, Uy_g)

    return {
        "grid_n": float(n),
        "lhs_holonomy_hs": lhs,
        "rhs_curvature_flux_hs": rhs,
        "qgl_slack": rhs - lhs,
        "qgl_holds": bool(lhs <= rhs + 1e-12),
        "gauge_lhs_err": abs(lhs_g - lhs),
        "gauge_rhs_err": abs(rhs_g - rhs),
    }


# ---------------------------------------------------------------------------
# 5. P1: QuIP# Lemma 3.1 Incoherence Audit & 2-Trit vs Gaussian Rate-Distortion Gap
#    (Chee et al. 2307.13304; Tseng et al. 2402.04396 Lemma 3.1 & Theorem 4.1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def audit_quip_incoherence_and_rd(
    W: torch.Tensor,
    block_size: int = 256,
    group_size: int = 32,
    delta: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Audit weight incoherence mu_W under deterministic H_b vs Randomized Hadamard (S_U H_b S_V)
    and measure the 2-trit scalar quantization rate-distortion gap against the Gaussian D(R) bound.

    Source: Tseng et al. (ICML 2024, arXiv:2402.04396, Lemma 3.1 & Theorem 4.1).
    Incoherence definition: mu_W(W) = sqrt(m * n) * max_{i,j} |W_{ij}| / ||W||_F.
    Lemma 3.1 bound (with prob >= 1 - delta): mu_W <= 2 * log(4 * m * n / delta).
    """
    Wf = W.detach().float()
    m, n = int(Wf.shape[0]), int(Wf.shape[1])

    def _mu(M: torch.Tensor) -> float:
        frob = float(M.norm().item())
        if frob <= 1e-12:
            return 0.0
        return float(math.sqrt(float(M.numel())) * float(M.abs().max().item()) / frob)

    # Ensure power-of-2 block size dividing n (and m for left RHT)
    b_col = int(block_size)
    while b_col > 1 and (n % b_col != 0 or (b_col & (b_col - 1)) != 0):
        b_col //= 2
    b_row = min(b_col, m)
    while b_row > 1 and (m % b_row != 0 or (b_row & (b_row - 1)) != 0):
        b_row //= 2

    mu_raw = _mu(Wf)
    # Deterministic right Hadamard (current Voltron M6 convention)
    W_det = apply_block_hadamard(Wf, block_size=b_col) if b_col >= 2 else Wf
    mu_det = _mu(W_det)

    # Randomized Hadamard Transform (QuIP# Lemma 3.1): U S_U W S_V V^T
    gen = torch.Generator(device=Wf.device).manual_seed(int(seed))
    s_v = torch.where(torch.rand(n, generator=gen, device=Wf.device) < 0.5, -1.0, 1.0)
    s_u = torch.where(torch.rand(m, generator=gen, device=Wf.device) < 0.5, -1.0, 1.0)
    W_rht = Wf * s_v.unsqueeze(0)
    if b_col >= 2:
        W_rht = apply_block_hadamard(W_rht, block_size=b_col)
    W_rht = W_rht * s_u.unsqueeze(1)
    if b_row >= 2:
        W_rht = apply_block_hadamard(W_rht.T, block_size=b_row).T
    mu_rht = _mu(W_rht)

    lemma31_bound = float(2.0 * math.log(4.0 * float(m * n) / max(float(delta), 1e-12)))

    # 2-trit scalar quantization rate-distortion gap on post-RHT sub-Gaussian weights
    g_eff = int(group_size)
    while g_eff > 1 and (n % g_eff != 0):
        g_eff //= 2
    wg = W_rht.reshape(m * (n // g_eff), g_eff)
    alpha = fit_optimal_alpha_2trit(wg)
    n_int = torch.round(wg / alpha.unsqueeze(-1)).clamp(-4.0, 4.0).to(torch.int8)
    q1, q2 = encode_balanced_2trit(n_int)
    w_hat = (3 * q1.float() + q2.float()) * alpha.unsqueeze(-1)
    mse_2trit = float((wg - w_hat).pow(2).mean().item())
    var_w = float(wg.var(unbiased=False).item())
    # Gaussian Shannon rate-distortion lower bound D(R) = sigma^2 * 2^{-2R}
    # At Base-9 packed rate R_packed = 3.375 bpw (and entropy ceiling R_ent = log2(9) = 3.170)
    r_packed = 3.375
    r_entropy = math.log2(9.0)
    d_gauss_packed = max(var_w * (2.0 ** (-2.0 * r_packed)), 1e-18)
    d_gauss_ent = max(var_w * (2.0 ** (-2.0 * r_entropy)), 1e-18)
    rd_gap_db_packed = float(10.0 * math.log10(max(mse_2trit, 1e-18) / d_gauss_packed))
    rd_gap_db_ent = float(10.0 * math.log10(max(mse_2trit, 1e-18) / d_gauss_ent))

    return {
        "rows": float(m),
        "cols": float(n),
        "mu_w_raw": mu_raw,
        "mu_w_det": mu_det,
        "mu_w_rht": mu_rht,
        "lemma31_mu_w_bound": lemma31_bound,
        "mse_2trit": mse_2trit,
        "var_w": var_w,
        "rd_gap_db_vs_gaussian": rd_gap_db_packed,
        "rd_gap_db_vs_gaussian_entropy": rd_gap_db_ent,
    }
