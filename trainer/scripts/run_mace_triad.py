"""Task T-5b4cf3066af7 (Part 1): Equivariant O(3) Interatomic Potential Triad Benchmark
(Ternary q in {-1,0,+1} + Equivariant Channel Rotation phi + TP Path Pruning + Physical Energy/Angle).

Tests:
  - Gate C1a: Exact equivariant channel-space gauge absorption Q_{l,p} (x) I_{2l+1} -> |dE| < 1e-6 & O(3) intact.
  - Negative control: Non-equivariant rotation mixing m-components breaks O(3) equivariance.
  - Gate C1b: Physical angular derivative dE/dtheta autograd vs finite differences (< 2%) across all variants.
  - Gate C1c: Global O(3) invariance |E(Rx)-E(x)| and force equivariance |F(Rx)-R F(x)|_max.
  - Controlled factorial on held-out angular geometries:
      1. dense_fp32
      2. ternary_pure (no phi)
      3. ternary_haar_phi (frozen random equivariant phi - negative control)
      4. ternary_learned_phi (Cayley trimodal equivariant phi)
      5. pruned_tp_paths (40% complete TP paths pruned on val, zero test leakage)
      6. combined_ternary_phi_pruned (ternary + learned equivariant phi + TP path pruning)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from tqdm import tqdm

from src.rotations_ternary import (
    apply_block_orthogonal,
    cayley_orthogonal,
    random_haar_orthogonal,
    twn_quantize_group,
)


# ---------------------------------------------------------------------------
# 1. Exact O(3)-invariant 3-body physical potential dataset (Morse + angular V(theta))
# ---------------------------------------------------------------------------

def physical_energy_and_forces(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact conservative physical potential on 4-atom clusters: Morse 2-body + 3-body angular term.

    pos: [B, N_atoms, 3]
    Returns (E [B], F [B, N_atoms, 3] = -dE/dpos).
    """
    p = pos.detach().clone().requires_grad_(True)
    B, N, _ = p.shape
    # Pairwise vectors r_ij = p_j - p_i
    diff = p.unsqueeze(2) - p.unsqueeze(1)  # [B, N, N, 3]
    dist2 = (diff ** 2).sum(dim=-1)
    eye = torch.eye(N, device=p.device, dtype=torch.bool).unsqueeze(0)
    dist = torch.sqrt(dist2 + eye.float()).masked_fill(eye, 1.0)

    # 2-body Morse potential: D * (1 - exp(-a*(r - r0)))^2 summed over i < j
    D_e, a, r0 = 1.2, 1.4, 1.5
    triu = torch.triu(torch.ones(N, N, device=p.device, dtype=torch.bool), diagonal=1)
    r_pairs = dist[:, triu]
    e_morse = (D_e * (1.0 - torch.exp(-a * (r_pairs - r0))) ** 2).sum(dim=-1)

    # 3-body Stillinger-Weber-style angular term centered on atom 0: k * (cos(theta_0ij) - cos(theta0))^2 * f(r_0i) f(r_0j)
    k_ang, cos0 = 0.85, -1.0 / 3.0  # tetrahedral equilibrium angle ~109.5 deg
    v0 = diff[:, 0, 1:, :]  # [B, N-1, 3] vectors from atom 0 to others
    d0 = torch.sqrt((v0 ** 2).sum(dim=-1) + 1e-12)  # [B, N-1]
    u0 = v0 / d0.unsqueeze(-1)
    e_ang = torch.zeros(B, device=p.device, dtype=p.dtype)
    n_nb = N - 1
    for i in range(n_nb):
        for j in range(i + 1, n_nb):
            cos_th = (u0[:, i] * u0[:, j]).sum(dim=-1).clamp(-1.0, 1.0)
            damp = torch.exp(-0.5 * (d0[:, i] - r0) ** 2 - 0.5 * (d0[:, j] - r0) ** 2)
            e_ang = e_ang + k_ang * ((cos_th - cos0) ** 2) * damp

    E = e_morse + e_ang
    grad_p = torch.autograd.grad(E.sum(), p, create_graph=False)[0]
    F_phys = -grad_p
    return E.detach(), F_phys.detach()


def make_cluster_dataset(n_samples: int, seed: int, angular_regime: str = "train") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate physically realistic 4-atom 3D clusters with min interatomic spacing >= 1.05."""
    gen = torch.Generator().manual_seed(seed)
    N = 4
    pos_list = []
    # Base tetrahedral-like directions around atom 0, perturbed in bond length and bond angle theta
    while len(pos_list) < n_samples:
        batch = max(n_samples - len(pos_list), 64)
        p = torch.zeros(batch, N, 3, dtype=torch.float32)
        # Place atom 1 along +z at r1 in [1.3, 1.75]
        r1 = 1.30 + 0.45 * torch.rand(batch, generator=gen)
        p[:, 1, 2] = r1
        # Place atoms 2 and 3 at controlled polar angles theta relative to +z and azimuths separated by ~120 deg
        for k, phi0 in ((2, 0.0), (3, 2.0 * math.pi / 3.0)):
            rk = 1.30 + 0.45 * torch.rand(batch, generator=gen)
            if angular_regime == "train":
                theta = (0.45 + 0.35 * torch.rand(batch, generator=gen)) * math.pi  # 81..144 deg
            else:
                half = batch // 2
                t1 = (0.32 + 0.12 * torch.rand(half, generator=gen)) * math.pi      # held-out 58..79 deg
                t2 = (0.81 + 0.10 * torch.rand(batch - half, generator=gen)) * math.pi  # held-out 146..164 deg
                theta = torch.cat([t1, t2], dim=0)
            phi = phi0 + 0.35 * (2.0 * torch.rand(batch, generator=gen) - 1.0)
            p[:, k, 0] = rk * torch.sin(theta) * torch.cos(phi)
            p[:, k, 1] = rk * torch.sin(theta) * torch.sin(phi)
            p[:, k, 2] = rk * torch.cos(theta)
        # Filter out unphysical atomic clashes (min pairwise distance >= 1.05)
        diff = p.unsqueeze(2) - p.unsqueeze(1)
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + torch.eye(N).unsqueeze(0) * 100.0)
        min_d = dist.amin(dim=(1, 2))
        valid = p[min_d >= 1.05]
        for row in valid:
            pos_list.append(row)
            if len(pos_list) >= n_samples:
                break
    pos = torch.stack(pos_list[:n_samples], dim=0)
    # Apply random global 3D rotations so orientation is uniform on SO(3)
    torch.manual_seed(seed + 1000)
    R_rand = o3.rand_matrix(n_samples)
    pos = torch.einsum("bij,bnj->bni", R_rand, pos)
    E, F_phys = physical_energy_and_forces(pos)
    return pos, E, F_phys


# ---------------------------------------------------------------------------
# 2. Equivariant O(3) Interatomic Potential (e3nn TP + Channel Linear + Readout)
# ---------------------------------------------------------------------------

class EquivariantPotential(nn.Module):
    """2-layer O(3)-equivariant interatomic potential with explicit TP path masks & channel linear blocks."""

    def __init__(self, n_channels: int = 16, n_rbf: int = 16, r_max: float = 3.5):
        super().__init__()
        self.C = n_channels
        self.n_rbf = n_rbf
        self.r_max = r_max
        self.register_buffer("rbf_centers", torch.linspace(0.7, r_max, n_rbf))
        self.rbf_width = (r_max - 0.7) / n_rbf

        self.irreps_sh = o3.Irreps("1x0e + 1x1o + 1x2e")
        self.irreps_h = o3.Irreps(f"{n_channels}x0e + {n_channels}x1o + {n_channels}x2e")

        # Initial scalar embedding (identical species -> learned scalar vector)
        self.node_init = nn.Parameter(torch.randn(1, n_channels) * 0.2)

        # Layer 1: scalar 0e (x) sh -> irreps_h
        self.tp1 = o3.FullyConnectedTensorProduct(
            o3.Irreps(f"{n_channels}x0e"), self.irreps_sh, self.irreps_h, shared_weights=False
        )
        self.rad1 = nn.Sequential(
            nn.Linear(n_rbf, 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, self.tp1.weight_numel, bias=False),
        )

        # Equivariant channel mixing pair (supports EXACT gauge absorption Q_{l,p} (x) I_{2l+1}!)
        self.lin_mid1 = o3.Linear(self.irreps_h, self.irreps_h)
        self.lin_mid2 = o3.Linear(self.irreps_h, self.irreps_h)

        # Layer 2: full angular coupling irreps_h (x) sh -> irreps_h (11 distinct symmetry-allowed TP paths!)
        self.tp2 = o3.FullyConnectedTensorProduct(
            self.irreps_h, self.irreps_sh, self.irreps_h, shared_weights=False
        )
        self.rad2 = nn.Sequential(
            nn.Linear(n_rbf, 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, self.tp2.weight_numel, bias=False),
        )

        # Path mask for complete TP2 paths (m_p in {0, 1}, NEVER masking individual m-components!)
        self.n_tp2_paths = len(self.tp2.instructions)
        self.register_buffer("tp2_path_mask", torch.ones(self.n_tp2_paths, dtype=torch.float32))

        # Invariant scalar readout (0e channels -> scalar atomic energy)
        self.readout1 = nn.Linear(n_channels, 32, bias=False)
        self.readout2 = nn.Linear(32, 1, bias=False)

    def _rbf(self, dist: torch.Tensor) -> torch.Tensor:
        # Smooth cutoff envelope
        env = 0.5 * (torch.cos(math.pi * (dist / self.r_max).clamp(max=1.0)) + 1.0)
        gauss = torch.exp(-0.5 * ((dist.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2)
        return gauss * env.unsqueeze(-1)

    def _apply_tp2_path_mask(self, tp2_weights: torch.Tensor) -> torch.Tensor:
        """Zero out complete TP2 path slices according to self.tp2_path_mask (exact O(3) equivariance)."""
        if bool((self.tp2_path_mask == 1.0).all()):
            return tp2_weights
        masked = tp2_weights.clone()
        offset = 0
        for p_idx, ins in enumerate(self.tp2.instructions):
            # Each fully-connected path has shape (mul_in1, mul_in2, mul_out)
            size = int(math.prod(ins.path_shape))
            if self.tp2_path_mask[p_idx].item() == 0.0:
                masked[..., offset : offset + size] = 0.0
            offset += size
        return masked

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """Compute total invariant energy E [B] from positions [B, N, 3]."""
        B, N, _ = pos.shape
        # Build all directed edges i != j
        src, dst = [], []
        for i in range(N):
            for j in range(N):
                if i != j:
                    src.append(i)
                    dst.append(j)
        src_t = torch.tensor(src, device=pos.device)
        dst_t = torch.tensor(dst, device=pos.device)

        vec = pos[:, dst_t] - pos[:, src_t]  # [B, E, 3]
        dist = torch.sqrt((vec ** 2).sum(dim=-1) + 1e-12)  # [B, E]
        sh = o3.spherical_harmonics(self.irreps_sh, vec / dist.unsqueeze(-1), normalize=True, normalization="component")
        rbf = self._rbf(dist)  # [B, E, n_rbf]

        # Node features initialized identically for all atoms
        h0 = self.node_init.expand(B, N, self.C)
        h0_src = h0[:, src_t, :]  # [B, E, C]

        # Layer 1 TP + neighbor aggregation
        w1 = self.rad1(rbf)
        m1 = self.tp1(h0_src.reshape(-1, self.C), sh.reshape(-1, sh.shape[-1]), w1.reshape(-1, w1.shape[-1]))
        m1 = m1.view(B, len(src), -1)
        h1 = torch.zeros(B, N, self.irreps_h.dim, device=pos.device, dtype=pos.dtype)
        h1.index_add_(1, dst_t, m1)
        h1 = h1 / (N - 1)

        # Equivariant channel linear pair (where exact gauge Q_{l,p} (x) I_{2l+1} acts)
        h1 = self.lin_mid2(self.lin_mid1(h1))

        # Layer 2 TP (with optional complete-path mask) + aggregation
        h1_src = h1[:, src_t, :]
        w2 = self._apply_tp2_path_mask(self.rad2(rbf))
        m2 = self.tp2(h1_src.reshape(-1, self.irreps_h.dim), sh.reshape(-1, sh.shape[-1]), w2.reshape(-1, w2.shape[-1]))
        m2 = m2.view(B, len(src), -1)
        h2 = torch.zeros(B, N, self.irreps_h.dim, device=pos.device, dtype=pos.dtype)
        h2.index_add_(1, dst_t, m2)
        h2 = h1 + h2 / (N - 1)

        # Invariant 0e readout
        h_scalar = h2[..., : self.C]  # first C dims are Cx0e
        e_atom = self.readout2(F.silu(self.readout1(h_scalar))).squeeze(-1)  # [B, N]
        return e_atom.sum(dim=-1)

    def energy_and_forces(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = pos.detach().clone().requires_grad_(True)
        E = self.forward(p)
        g = torch.autograd.grad(E.sum(), p, create_graph=self.training)[0]
        return E, -g


def absorb_equivariant_channel_gauge(model: EquivariantPotential, Q_list: list[torch.Tensor]) -> None:
    """Apply exact O(3)-equivariant gauge rotation Q_{l,p} (x) I_{2l+1} between lin_mid1 and lin_mid2.

    In e3nn.o3.Linear, weights are stored as concatenated flat blocks of shape (mul_in, mul_out)
    for each irrep (l=0, 1, 2). Transforming:
      W1_new_ir = W1_ir @ Q_ir    and    W2_new_ir = Q_ir^T @ W2_ir
    satisfies lin_mid2_new(lin_mid1_new(h)) == lin_mid2(lin_mid1(h)) identically while preserving O(3)!
    """
    C = model.C
    with torch.no_grad():
        w1 = model.lin_mid1.weight.data.clone()
        w2 = model.lin_mid2.weight.data.clone()
        off = 0
        for ir_idx, Q in enumerate(Q_list):
            sz = C * C
            b1 = w1[off : off + sz].view(C, C)
            b2 = w2[off : off + sz].view(C, C)
            Qf = Q.to(device=w1.device, dtype=w1.dtype)
            w1[off : off + sz] = (b1 @ Qf).reshape(-1)
            w2[off : off + sz] = (Qf.T @ b2).reshape(-1)
            off += sz
        model.lin_mid1.weight.data.copy_(w1)
        model.lin_mid2.weight.data.copy_(w2)


def check_c1b_c1c(model: EquivariantPotential, pos_sample: torch.Tensor, device: torch.device) -> dict[str, float]:
    """Verify C1c (global O(3) invariance & force equivariance) and C1b (dE/dtheta autograd vs FD)."""
    model.eval()
    p = pos_sample[:8].to(device)
    E0, F0 = model.energy_and_forces(p)

    # C1c: 3 random global O(3) rotations (including reflections via det=-1 on one)
    torch.manual_seed(99)
    max_e_err = 0.0
    max_f_err = 0.0
    for k in range(3):
        R = o3.rand_matrix(1)[0].to(device)
        if k == 2:
            R = -R  # improper rotation (inversion * SO(3)) in O(3)
        p_rot = torch.einsum("ij,bnj->bni", R, p)
        Er, Fr = model.energy_and_forces(p_rot)
        F_expected = torch.einsum("ij,bnj->bni", R, F0)
        max_e_err = max(max_e_err, float((Er - E0).abs().max().item()))
        max_f_err = max(max_f_err, float((Fr - F_expected).abs().max().item()))

    # C1b: Rotate atom 1 around z-axis by physical angle theta and compare autograd dE/dtheta vs centered FD
    p1 = pos_sample[0:1].to(device).clone()
    eps = 1e-4

    def _rot_atom1(th_tensor: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(th_tensor), torch.sin(th_tensor)
        out = p1.clone()
        x, y = p1[0, 1, 0], p1[0, 1, 1]
        out[0, 1, 0] = c * x - s * y
        out[0, 1, 1] = s * x + c * y
        return out

    th0 = torch.tensor(0.35, device=device, requires_grad=True)
    e_th = model(_rot_atom1(th0))
    dE_dth_auto = float(torch.autograd.grad(e_th.sum(), th0)[0].item())
    with torch.no_grad():
        ep = float(model(_rot_atom1(torch.tensor(0.35 + eps, device=device))).item())
        em = float(model(_rot_atom1(torch.tensor(0.35 - eps, device=device))).item())
    dE_dth_fd = (ep - em) / (2.0 * eps)
    rel_fd_err_pct = 100.0 * abs(dE_dth_auto - dE_dth_fd) / max(abs(dE_dth_fd), 1e-8)

    return {
        "c1c_max_dE": max_e_err,
        "c1c_max_dF": max_f_err,
        "c1b_dE_dtheta_auto": dE_dth_auto,
        "c1b_dE_dtheta_fd": dE_dth_fd,
        "c1b_fd_rel_err_pct": rel_fd_err_pct,
    }


def evaluate_potential(model: EquivariantPotential, pos: torch.Tensor, E_true: torch.Tensor, F_true: torch.Tensor, device: torch.device) -> dict[str, float]:
    model.eval()
    p = pos.to(device)
    Et = E_true.to(device)
    Ft = F_true.to(device)
    t0 = time.perf_counter()
    E_pred, F_pred = model.energy_and_forces(p)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / len(pos)
    mae_e = float((E_pred - Et).abs().mean().item())
    mae_f = float((F_pred - Ft).abs().mean().item())
    return {"mae_e": mae_e, "mae_f": mae_f, "ms_per_struct": elapsed_ms}


def apply_ternary_to_potential(
    base_model: EquivariantPotential,
    phi_mode: str = "none",  # "none", "haar", "learned_trimodal"
    device: torch.device = torch.device("cuda"),
) -> EquivariantPotential:
    """Clone model and ternarize all 2D linear weights (rad1, rad2, readout1, lin_mid1, lin_mid2)
    while preserving exact O(3) equivariance!

    Note:
      - In scalar radial/readout MLPs (0e invariant), any orthogonal rotation Q in SO(b) on input features
        commutes with O(3) trivially (scalars are O(3)-invariant!).
      - In equivariant channel linears (lin_mid1, lin_mid2), Q_{l,p} acts ONLY on channel multiplicity C
        as Q_{l,p} (x) I_{2l+1} so O(3) equivariance stays exact!
    """
    import copy
    m = copy.deepcopy(base_model).to(device)

    # 1. Equivariant channel gauge phi between lin_mid1 and lin_mid2
    C = m.C
    if phi_mode == "haar":
        Qs = [random_haar_orthogonal(C, device=device, seed=200 + i) for i in range(3)]
        absorb_equivariant_channel_gauge(m, Qs)
    elif phi_mode == "learned_trimodal":
        # Optimize Q_ir in SO(C) for each irrep (l=0,1,2) jointly minimizing ternary error on BOTH W1@Q and Q^T@W2
        Qs = []
        w1_raw = m.lin_mid1.weight.data.clone()
        w2_raw = m.lin_mid2.weight.data.clone()
        for ir_idx in range(3):
            b1 = w1_raw[ir_idx * C * C : (ir_idx + 1) * C * C].view(C, C).detach()
            b2 = w2_raw[ir_idx * C * C : (ir_idx + 1) * C * C].view(C, C).detach()
            skew = torch.zeros(C, C, device=device, requires_grad=True)
            opt = torch.optim.Adam([skew], lr=0.08)
            best_Q = torch.eye(C, device=device)
            best_loss = float("inf")
            for _ in range(120):
                opt.zero_grad()
                Q = cayley_orthogonal(skew)
                r1 = b1 @ Q
                r2 = Q.T @ b2
                with torch.no_grad():
                    q1, _, _, _ = twn_quantize_group(r1, group_size=C, asymmetric=False, n_iter=3)
                    q2, _, _, _ = twn_quantize_group(r2, group_size=C, asymmetric=False, n_iter=3)
                loss = (r1 - q1).pow(2).mean() + (r2 - q2).pow(2).mean()
                loss.backward()
                opt.step()
                if float(loss.item()) < best_loss:
                    best_loss = float(loss.item())
                    best_Q = Q.detach().clone()
            Qs.append(best_Q)
        absorb_equivariant_channel_gauge(m, Qs)

    # Quantize lin_mid1 and lin_mid2 per-irrep block strictly ternary
    with torch.no_grad():
        for lin in (m.lin_mid1, m.lin_mid2):
            w = lin.weight.data.clone()
            for ir_idx in range(3):
                blk = w[ir_idx * C * C : (ir_idx + 1) * C * C].view(C, C)
                wh, _, _, _ = twn_quantize_group(blk, group_size=C, asymmetric=False, n_iter=3)
                w[ir_idx * C * C : (ir_idx + 1) * C * C] = wh.reshape(-1)
            lin.weight.data.copy_(w)

    # 2. Quantize radial MLPs (rad1[2], rad2[2] are the large matrices mapping 32 -> tp_weights)
    # Using exact orthogonal rotation on the 32-dim hidden activation (invariant scalar features!):
    # Absorb Q between rad[0] (in->32) and rad[2] (32->out)? Note SiLU is between rad[0] and rad[2],
    # so we keep rad[2] rotated on its input by wrapping a tiny orthogonal transform Q (x'=x@Q, W'=W@Q)
    # which is exact in FP32 and strictly O(3)-invariant since radial features are 0e scalars!
    class _RotatedTernaryLinear(nn.Module):
        def __init__(self, W_fp: torch.Tensor, Q_orth: torch.Tensor | None):
            super().__init__()
            if Q_orth is not None:
                W_rot = W_fp @ Q_orth
                self.register_buffer("Q", Q_orth.detach().clone())
            else:
                W_rot = W_fp
                self.Q = None
            W_hat, _, _, _ = twn_quantize_group(W_rot, group_size=W_rot.shape[1], asymmetric=False, n_iter=3)
            self.register_buffer("W_hat", W_hat.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xr = x @ self.Q if self.Q is not None else x
            return F.linear(xr, self.W_hat)

    for seq in (m.rad1, m.rad2):
        for idx in (0, 2):
            W_fp = seq[idx].weight.data.clone()
            in_d = W_fp.shape[1]
            if phi_mode == "none":
                Q_orth = None
            elif phi_mode == "haar":
                Q_orth = random_haar_orthogonal(in_d, device=device, seed=300 + idx + in_d)
            else:
                skew = torch.zeros(in_d, in_d, device=device, requires_grad=True)
                opt = torch.optim.Adam([skew], lr=0.08)
                best_Q = torch.eye(in_d, device=device)
                best_loss = float("inf")
                for _ in range(120):
                    opt.zero_grad()
                    Q = cayley_orthogonal(skew)
                    Wr = W_fp @ Q
                    with torch.no_grad():
                        Wq, _, _, _ = twn_quantize_group(Wr, group_size=in_d, asymmetric=False, n_iter=3)
                    loss = (Wr - Wq).pow(2).mean()
                    loss.backward()
                    opt.step()
                    if float(loss.item()) < best_loss:
                        best_loss = float(loss.item())
                        best_Q = Q.detach().clone()
                Q_orth = best_Q
            seq[idx] = _RotatedTernaryLinear(W_fp, Q_orth).to(device)

    return m


def select_tp2_prune_mask_on_val(
    model: EquivariantPotential,
    pos_val: torch.Tensor,
    E_val: torch.Tensor,
    F_val: torch.Tensor,
    prune_fraction: float,
    device: torch.device,
) -> torch.Tensor:
    """Rank TP2 paths by leave-one-out force MAE increase strictly on VALIDATION set (zero test leakage)."""
    base_res = evaluate_potential(model, pos_val, E_val, F_val, device)
    n_paths = model.n_tp2_paths
    scores = []
    for p_idx in range(n_paths):
        mask = torch.ones(n_paths, device=device)
        mask[p_idx] = 0.0
        model.tp2_path_mask.copy_(mask)
        res = evaluate_potential(model, pos_val, E_val, F_val, device)
        scores.append((res["mae_f"] - base_res["mae_f"], p_idx))
    model.tp2_path_mask.fill_(1.0)
    scores.sort(key=lambda x: x[0])  # smallest increase = least important
    n_prune = int(round(prune_fraction * n_paths))
    final_mask = torch.ones(n_paths, device=device)
    for _, p_idx in scores[:n_prune]:
        final_mask[p_idx] = 0.0
    return final_mask


async def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    print(f"Running Equivariant O(3) Potential Triad Benchmark on {device}...")

    # Strictly disjoint train / val / held-out-angle test splits
    pos_tr, E_tr, F_tr = make_cluster_dataset(600, seed=10, angular_regime="train")
    pos_val, E_val, F_val = make_cluster_dataset(150, seed=20, angular_regime="train")
    pos_te, E_te, F_te = make_cluster_dataset(200, seed=30, angular_regime="heldout_angle")

    model = EquivariantPotential(n_channels=16, n_rbf=16, r_max=3.5).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160, eta_min=1e-4)

    # Train dense equivariant reference model on energy + forces
    bs = 64
    pbar = tqdm(range(160), desc="Train O(3) MACE-style")
    for epoch in pbar:
        model.train()
        perm = torch.randperm(len(pos_tr))
        for s in range(0, len(pos_tr), bs):
            idx = perm[s : s + bs]
            pb = pos_tr[idx].to(device)
            eb = E_tr[idx].to(device)
            fb = F_tr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            ep, fp = model.energy_and_forces(pb)
            loss = F.mse_loss(ep, eb) + 10.0 * F.mse_loss(fp, fb)
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 40 == 0:
            vr = evaluate_potential(model, pos_val, E_val, F_val, device)
            pbar.set_postfix(val_mae_e=f"{vr['mae_e']:.4f}", val_mae_f=f"{vr['mae_f']:.4f}")

    # Gate C1a: Exact equivariant channel gauge absorption Q_{l,p} (x) I_{2l+1}
    import copy
    m_gauge = copy.deepcopy(model).to(device)
    Qs_test = [random_haar_orthogonal(m_gauge.C, device=device, seed=555 + i) for i in range(3)]
    absorb_equivariant_channel_gauge(m_gauge, Qs_test)
    with torch.no_grad():
        e_orig = model(pos_val[:16].to(device))
        e_gauge = m_gauge(pos_val[:16].to(device))
        mace_c1a_gauge_diff = float((e_orig - e_gauge).abs().max().item())
    c1_gauge = check_c1b_c1c(m_gauge, pos_val, device)
    print(f"[GATE C1a MACE-equiv] Channel gauge absorption |dE| = {mace_c1a_gauge_diff:.3e}, C1c dE={c1_gauge['c1c_max_dE']:.3e}, dF={c1_gauge['c1c_max_dF']:.3e}")
    await qualia.add_evidence(
        "mace_c1a_gauge_diff",
        description="Max abs energy diff in FP32 after exact O(3)-equivariant channel gauge rotation Q_{l,p} (x) I_{2l+1} in equivariant potential",
    )

    # Negative control: non-equivariant rotation mixing m-components of l=1 feature -> breaks C1c!
    m_broken = copy.deepcopy(model).to(device)
    R_bad = random_haar_orthogonal(3, device=device, seed=888)
    def _bad_hook(mod, inp, out):
        o = out.clone()
        # Slice first 1o vector (dims C .. C+3) and apply fixed matrix in lab frame (breaks SO(3)!)
        o[..., m_broken.C : m_broken.C + 3] = o[..., m_broken.C : m_broken.C + 3] @ R_bad
        return o
    h_handle = m_broken.lin_mid1.register_forward_hook(_bad_hook)
    c1_broken = check_c1b_c1c(m_broken, pos_val, device)
    h_handle.remove()
    mace_nonequiv_c1c_dE = float(c1_broken["c1c_max_dE"])
    print(f"[NEG CONTROL] Non-equivariant m-mixing breaks C1c: max |dE| = {mace_nonequiv_c1c_dE:.3e}, max |dF| = {c1_broken['c1c_max_dF']:.3e}")
    await qualia.add_evidence(
        "mace_nonequiv_c1c_dE",
        description="Max abs energy invariance violation under O(3) rotation when a non-equivariant rotation mixes m-components (negative control)",
    )

    # Select complete TP2 path pruning mask strictly on validation split (45% of paths)
    prune_mask_val = select_tp2_prune_mask_on_val(model, pos_val, E_val, F_val, prune_fraction=0.45, device=device)
    pruned_frac = float((prune_mask_val == 0).float().mean().item())
    print(f"Selected TP2 path mask on val: pruned {int((prune_mask_val==0).sum().item())}/{model.n_tp2_paths} paths ({100*pruned_frac:.1f}%)")

    # Controlled factorial on held-out angular geometries
    variants = [
        ("dense_fp32", copy.deepcopy(model), False, "none", 0.0),
        ("ternary_pure", apply_ternary_to_potential(model, "none", device), True, "none", 0.0),
        ("ternary_haar_phi", apply_ternary_to_potential(model, "haar", device), True, "haar", 0.0),
        ("ternary_learned_phi", apply_ternary_to_potential(model, "learned_trimodal", device), True, "learned_trimodal", 0.0),
    ]
    m_pruned = copy.deepcopy(model).to(device)
    m_pruned.tp2_path_mask.copy_(prune_mask_val)
    variants.append(("pruned_tp_paths", m_pruned, False, "none", pruned_frac))

    m_comb = apply_ternary_to_potential(model, "learned_trimodal", device)
    m_comb.tp2_path_mask.copy_(prune_mask_val)
    variants.append(("combined_ternary_phi_pruned", m_comb, True, "learned_trimodal", pruned_frac))

    table = qualia.table("mace-triad-eval", title="Equivariant O(3) potential triad ablation on held-out angles")
    results_all = []
    for name, mod, is_tern, phi_m, p_frac in variants:
        ev = evaluate_potential(mod, pos_te, E_te, F_te, device)
        c1 = check_c1b_c1c(mod, pos_te, device)
        row = {
            "variant": name,
            "ternary_weights": is_tern,
            "phi_mode": phi_m,
            "tp_pruned_frac": float(p_frac),
            "heldout_mae_e": float(ev["mae_e"]),
            "heldout_mae_f": float(ev["mae_f"]),
            "c1b_fd_err_pct": float(c1["c1b_fd_rel_err_pct"]),
            "c1c_max_dE": float(c1["c1c_max_dE"]),
            "c1c_max_dF": float(c1["c1c_max_dF"]),
            "ms_per_struct": float(ev["ms_per_struct"]),
        }
        results_all.append(row)
        print(
            f"  {name:28s} | MAE_E={row['heldout_mae_e']:.4f} | MAE_F={row['heldout_mae_f']:.4f} | "
            f"C1b_FD={row['c1b_fd_err_pct']:.3f}% | C1c_dE={row['c1c_max_dE']:.2e} | C1c_dF={row['c1c_max_dF']:.2e}"
        )

    receipt = await table.write(results_all, row_ids=[r["variant"] for r in results_all])
    await table.flush()
    with open("artifacts/mace_triad_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mace_c1a_gauge_diff": mace_c1a_gauge_diff,
                "mace_nonequiv_c1c_dE": mace_nonequiv_c1c_dE,
                "pruned_mask": prune_mask_val.cpu().tolist(),
                "variants": results_all,
            },
            f,
            indent=2,
        )
    print("Recorded mace-triad-eval receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
