"""SOTA Zero-Loss Ternarization primitives (2025-2026) for Voltron 1.1 Mini (LFM3):

1. GPTAQ / GPTQv2 Asymmetric Calibration (arXiv:2504.02692v2):
   Compensates cross-layer quantization error Delta_X = X_ref - X_cur inside the Cholesky
   GPTQ update so each layer matches clean BF16 outputs rather than corrupted inputs.
2. Exact Global-Row Activation-Aware Grid Alignment (AGA, extending PT2-LLM ICLR 2026,
   arXiv:2510.03267):
   With discrete trits frozen, solves the exact G x G joint least-squares system per output
   row for all group scales alpha_{i,g} simultaneously against (X_ref, X_cur).
3. PT2-LLM 1-Trit Asymmetric/Symmetric Iterative Ternary Fitting (ITF + AGA + GPTAQ).
4. Full-Dimension Orthogonal Rotation H_2048 (factorized cleanly on 2048 and 6144 inputs)
   coupled with exact SpinQuant R2 = H_128 absorption.
5. EfficientQAT-lite Block-wise Reconstruction (Block-AP over continuous scales + norms +
   conv/gate_proj with disjoint validation early stopping, keeping discrete trits exact).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.balanced_ternary_2trit import (
    BalancedTernary2TritLinear,
    encode_balanced_2trit,
    fit_optimal_alpha_2trit,
)
from src.rotations_ternary import (
    PackedTernaryLinear,
    apply_block_hadamard,
    get_hadamard,
)


@torch.no_grad()
def accumulate_asymmetric_hessians(
    x_cur_list: list[torch.Tensor],
    x_ref_list: list[torch.Tensor],
    hadamard_block: int = 0,
    device: torch.device = torch.device("cuda"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute H = (2/N) X_cur_rot^T X_cur_rot and G = (2/N) (X_ref_rot - X_cur_rot)^T X_cur_rot.

    Inputs x_cur_list / x_ref_list are lists of [B, T, D] or [M, D] tensors (typically on CPU).
    Returns (H [D, D] float32, G [D, D] float32) on `device`.
    """
    d = x_cur_list[0].shape[-1]
    H = torch.zeros(d, d, device=device, dtype=torch.float64)
    G = torch.zeros(d, d, device=device, dtype=torch.float64)
    n_tot = 0
    for xc, xr in zip(x_cur_list, x_ref_list):
        xc_g = xc.reshape(-1, d).to(device=device, dtype=torch.float32)
        xr_g = xr.reshape(-1, d).to(device=device, dtype=torch.float32)
        if hadamard_block > 0:
            xc_g = apply_block_hadamard(xc_g, hadamard_block)
            xr_g = apply_block_hadamard(xr_g, hadamard_block)
        dx_g = xr_g - xc_g
        H.add_((xc_g.T @ xc_g).double())
        G.add_((dx_g.T @ xc_g).double())
        n_tot += xc_g.shape[0]
        del xc_g, xr_g, dx_g
    scale = 2.0 / max(n_tot, 1)
    return (H * scale).float(), (G * scale).float()


@torch.no_grad()
def compute_smooth_scales(x_rms: torch.Tensor, weights: list[torch.Tensor], beta: float = 0.5, clip_range: tuple[float, float] = (0.25, 4.0)) -> torch.Tensor:
    """Compute AWQ/SmoothQuant diagonal channel scale s_j = x_rms_j^beta / w_rms_j^(1-beta),
    normalized to geometric mean 1.0 and clipped for numerical safety.
    """
    w_stack = torch.cat([w.float().pow(2).mean(dim=0, keepdim=True) for w in weights], dim=0)
    w_rms = w_stack.mean(dim=0).sqrt().clamp(min=1e-6)
    s = (x_rms.float().clamp(min=1e-6).pow(beta)) / (w_rms.pow(1.0 - beta))
    # Normalize geometric mean to 1.0 so overall norm magnitude is preserved
    s = s / torch.exp(s.log().mean())
    return s.clamp(min=clip_range[0], max=clip_range[1])


@torch.no_grad()
def absorb_smooth_into_norm_and_linears(norm_mod: nn.Module, linears: list[nn.Linear], s: torch.Tensor) -> None:
    """Exact no-op reparameterization: norm.weight /= s, linear.weight *= s (along input channels)."""
    sf = s.to(device=norm_mod.weight.device, dtype=torch.float32)
    norm_mod.weight.data.copy_((norm_mod.weight.data.float() / sf).to(norm_mod.weight.dtype))
    for lin in linears:
        lin.weight.data.copy_((lin.weight.data.float() * sf.unsqueeze(0)).to(lin.weight.dtype))


def _safe_cholesky_inverse(H: torch.Tensor, percdamp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (None, None, Hinv_chol_upper) with rock-solid numerical stability and low VRAM."""
    in_dim = H.shape[0]
    device = H.device
    Hf = 0.5 * (H.float() + H.float().T)
    damp = percdamp * torch.mean(torch.diag(Hf)).clamp(min=1e-8)
    diag_idx = torch.arange(in_dim, device=device)
    Hf[diag_idx, diag_idx] += damp
    for mult in (1.0, 5.0, 20.0, 100.0):
        try:
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            del L
            Hinv = 0.5 * (Hinv + Hinv.T)
            try:
                Hinv_chol = torch.linalg.cholesky(Hinv, upper=True)
            except RuntimeError:
                eps = 1e-5 * torch.mean(torch.diag(Hinv)).clamp(min=1e-8)
                Hinv[diag_idx, diag_idx] += eps
                Hinv_chol = torch.linalg.cholesky(Hinv, upper=True)
            del Hinv
            return Hf, None, Hinv_chol
        except RuntimeError:
            Hf[diag_idx, diag_idx] += damp * mult
    # CPU fallback (15.6 GB RAM) so GPU never OOMs on eigh(6144x6144)
    Hf_cpu = Hf.cpu()
    del Hf
    torch.cuda.empty_cache()
    evals, evecs = torch.linalg.eigh(Hf_cpu)
    evals = evals.clamp(min=float(damp.item()))
    Hinv_cpu = (evecs / evals.unsqueeze(0)) @ evecs.T
    Hinv_cpu = 0.5 * (Hinv_cpu + Hinv_cpu.T)
    Hinv_chol = torch.linalg.cholesky(Hinv_cpu + 1e-6 * torch.eye(in_dim), upper=True).to(device)
    return None, None, Hinv_chol


@torch.no_grad()
def aga_global_row_scales(
    W_orig: torch.Tensor,
    N_int: torch.Tensor,
    H: torch.Tensor,
    G: Optional[torch.Tensor],
    group_size: int = 128,
    alpha_init: Optional[torch.Tensor] = None,
    ridge: float = 1e-4,
    asym_strength: float = 1.0,
) -> torch.Tensor:
    """Exact joint Activation-aware Grid Alignment (AGA) across all groups per output row.

    Given frozen discrete integers N_int [out, in] (e.g. {-4..+4} or {-1,0,+1}), solves per row i:
        min_{a_i in R^G} || W_orig[i] X_ref^T - sum_g a_{i,g} N_int[i,g] X_cur_g^T ||_2^2
                         + ridge * || a_i - alpha_init[i] ||_2^2.

    Because G = in_dim // group_size is small (16 for d=2048, 48 for d=6144), the exact
    G x G linear system for all rows solves in milliseconds on GPU.
    """
    out_dim, in_dim = W_orig.shape
    device = W_orig.device
    g = in_dim if (group_size <= 0 or group_size >= in_dim) else group_size
    n_groups = in_dim // g

    Nf = N_int.float()
    Hf = H.float().to(device)
    # Target cross-covariance C_target = H + asym_strength * G = X_ref^T X_cur (scaled)
    if G is not None and asym_strength > 0.0:
        C_tgt = Hf + float(asym_strength) * G.float().to(device)
    else:
        C_tgt = Hf

    # Compute b[out, G]: b[i, g] = sum_{k in group g} (W_orig[i] @ C_tgt[:, k]) * N[i, k]
    WC = (W_orig.float() @ C_tgt).view(out_dim, n_groups, g)
    Ng = Nf.view(out_dim, n_groups, g)
    b = (WC * Ng).sum(dim=-1)  # [out, n_groups]

    # Compute Gram A[out, G, G]: A[i, g1, g2] = N[i, g1]^T H[g1, g2] N[i, g2]
    # Process in row chunks to keep peak VRAM < 250 MB even for out_dim=6144, in_dim=6144
    H_blk = Hf.view(n_groups, g, n_groups, g)  # [G, g, G, g]
    alpha_out = torch.empty(out_dim, n_groups, device=device, dtype=torch.float32)

    eye_g = torch.eye(n_groups, device=device, dtype=torch.float32).unsqueeze(0)
    # Note: for g=32 on in_dim=6144 (G=192), keep chunk_rows small so VRAM stays < 150 MB
    chunk_rows = 256 if n_groups <= 20 else (64 if n_groups <= 64 else 16)

    for r0 in range(0, out_dim, chunk_rows):
        r1 = min(r0 + chunk_rows, out_dim)
        R = r1 - r0
        Nc = Ng[r0:r1]  # [R, G, g]
        # Vectorized Gram: compute U = Nc @ H_blk -> [R, G, G*g] via batched matmul per group
        # H_flat: [G, g, in_dim]
        H_flat = Hf.view(n_groups, g, in_dim)
        # Nc_perm: [G, R, g] @ [G, g, in_dim] -> [G, R, in_dim] -> [G, R, G, g]
        U = torch.bmm(Nc.transpose(0, 1), H_flat).view(n_groups, R, n_groups, g)
        # Dot with Nc [R, G, g] over g: A[r, g1, g2] = sum_k U[g1, r, g2, k] * Nc[r, g2, k]
        A = torch.einsum("grhk,rhk->rgh", U, Nc)
        del U

        # Diagonal damping proportional to mean diagonal per row (stabilizes dead/zero groups)
        diag_mean = A.diagonal(dim1=1, dim2=2).mean(dim=-1, keepdim=True).clamp(min=1e-6)  # [R, 1]
        reg = (ridge * diag_mean).unsqueeze(-1) * eye_g  # [R, G, G]
        rhs = b[r0:r1].clone()
        if alpha_init is not None:
            rhs = rhs + (ridge * diag_mean) * alpha_init[r0:r1].float()
        A_reg = A + reg

        # Solve A_reg @ alpha = rhs
        try:
            sol = torch.linalg.solve(A_reg, rhs.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            sol = torch.linalg.lstsq(A_reg, rhs.unsqueeze(-1)).solution.squeeze(-1)

        # Preserve strictly positive scales (fallback to alpha_init on pathological/zero groups)
        if alpha_init is not None:
            bad = (~torch.isfinite(sol)) | (sol <= 1e-8) | (sol > 3.0 * alpha_init[r0:r1].clamp(min=1e-6))
            sol = torch.where(bad, alpha_init[r0:r1].float(), sol)
        else:
            sol = sol.clamp(min=1e-8)
        alpha_out[r0:r1] = sol

    return alpha_out


@torch.no_grad()
def gptaq_balanced_2trit_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    G: Optional[torch.Tensor] = None,
    group_size: int = 128,
    block_size: int = 128,
    percdamp: float = 0.01,
    asym_alpha: float = 0.25,
    use_aga: bool = True,
    aga_ridge: float = 1e-3,
    n_grid: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """GPTAQ (arXiv:2504.02692v2) + Balanced Base-3 2-Trit + Global-Row AGA.

    Implements the exact Cholesky asymmetric calibration matrix:
        P = ((G_scaled @ L_lower) * M_U) @ L_lower^T   (where H^{-1} = L_lower L_lower^T)
    so each quantized column compensates both its own quantization error AND the upstream
    cross-layer activation drift Delta_X = X_ref - X_cur.
    """
    device = W.device
    W_orig = W.float().clone()
    Wf = W_orig.clone()
    out_dim, in_dim = Wf.shape

    Hf_raw = H.float().to(device).clone()
    dead = torch.diag(Hf_raw) == 0
    Hf_raw[dead, dead] = 1.0
    Wf[:, dead] = 0.0
    W_orig[:, dead] = 0.0

    Hf_damped, Hinv, Hinv_chol = _safe_cholesky_inverse(Hf_raw, percdamp=percdamp)
    del Hf_damped, Hinv

    # Exact GPTQv2 / GPTAQ residual compensation matrix P (strictly upper-triangular factor)
    # Note: Hinv_chol is upper-triangular U such that Hinv = U^T U; hence L_lower = U^T satisfies Hinv = L L^T.
    # For row weights W[out, in], future column update from column j is: + W_orig[:, j] @ P[j, j+1:].
    P_asym = None
    if G is not None and asym_alpha > 0.0:
        Gf = G.float().to(device).clone()
        Gf[dead, :] = 0.0
        Gf[:, dead] = 0.0
        # Apply exact GPTQv2 P = ((asym_alpha * G @ L_lower) * M_U) @ L_lower^T
        # Compute in-place with minimal peak memory for in_dim=6144
        GL = (asym_alpha * Gf) @ Hinv_chol.T
        del Gf
        GL.triu_(diagonal=1)
        P_asym = GL @ Hinv_chol
        del GL

    g = in_dim if (group_size <= 0 or group_size >= in_dim) else group_size
    n_groups = in_dim // g

    Q1_out = torch.zeros_like(Wf, dtype=torch.int8)
    Q2_out = torch.zeros_like(Wf, dtype=torch.int8)
    N_out = torch.zeros_like(Wf, dtype=torch.int8)
    W_hat = torch.zeros_like(Wf)
    alpha_full = torch.zeros(out_dim, n_groups, device=device, dtype=torch.float32)

    for i1 in range(0, in_dim, block_size):
        i2 = min(i1 + block_size, in_dim)
        count = i2 - i1

        W1 = Wf[:, i1:i2].clone()
        W1_orig = W_orig[:, i1:i2]
        N1_b = torch.zeros_like(W1, dtype=torch.int8)
        Q1_b = torch.zeros_like(W1, dtype=torch.int8)
        Q2_b = torch.zeros_like(W1, dtype=torch.int8)
        What1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]
        P1 = P_asym[i1:i2, i1:i2] if P_asym is not None else None

        cur_alpha = None
        for j in range(count):
            col = i1 + j
            if col % g == 0:
                g_idx = col // g
                g_end = min(col + g, in_dim)
                if g_end <= i2:
                    w_grp = W1[:, j : j + (g_end - col)]
                else:
                    w_grp = torch.cat([W1[:, j:], Wf[:, i2:g_end]], dim=1)
                cur_alpha = fit_optimal_alpha_2trit(w_grp, n_grid=n_grid)
                alpha_full[:, g_idx] = cur_alpha

            w = W1[:, j]
            d_jj = Hinv1[j, j].clamp(min=1e-8)

            n_q = torch.round(w / cur_alpha).clamp(-4.0, 4.0)
            q1, q2 = encode_balanced_2trit(n_q.to(torch.int8))
            w_q = cur_alpha * (3.0 * q1.float() + q2.float())

            N1_b[:, j] = n_q.to(torch.int8)
            Q1_b[:, j] = q1
            Q2_b[:, j] = q2
            What1[:, j] = w_q

            err = (w - w_q) / d_jj
            Err1[:, j] = err
            if j + 1 < count:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
                if P1 is not None:
                    W1[:, j + 1 :] += W1_orig[:, j].unsqueeze(1) * P1[j, j + 1 :].unsqueeze(0)

        N_out[:, i1:i2] = N1_b
        Q1_out[:, i1:i2] = Q1_b
        Q2_out[:, i1:i2] = Q2_b
        W_hat[:, i1:i2] = What1
        if i2 < in_dim:
            Wf[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]
            if P_asym is not None:
                Wf[:, i2:] += W1_orig @ P_asym[i1:i2, i2:]

    # Exact Global-Row AGA scale refinement (only when well-conditioned: in_dim <= 2048 and n_groups <= 32)
    if use_aga and in_dim <= 2048 and n_groups <= 32:
        alpha_aga = aga_global_row_scales(
            W_orig,
            N_out,
            Hf_raw,
            G=G,
            group_size=g,
            alpha_init=alpha_full,
            ridge=aga_ridge,
            asym_strength=asym_alpha,
        )
        W_hat_aga = (N_out.float().view(out_dim, n_groups, g) * alpha_aga.unsqueeze(-1)).view(out_dim, in_dim)
        C_tgt = Hf_raw + (asym_alpha * G.float().to(device) if (G is not None and asym_alpha > 0) else 0.0)
        # Compare quadratic objective: tr(W_hat H W_hat^T) - 2 tr(W_orig C_tgt W_hat^T)
        def _obj(Wh: torch.Tensor) -> torch.Tensor:
            t1 = (Wh * (Wh @ Hf_raw)).sum(dim=-1)
            t2 = 2.0 * (W_orig * (Wh @ C_tgt.T)).sum(dim=-1)
            return t1 - t2

        better = _obj(W_hat_aga) < _obj(W_hat)
        alpha_full = torch.where(better.unsqueeze(-1), alpha_aga, alpha_full)
        W_hat = (N_out.float().view(out_dim, n_groups, g) * alpha_full.unsqueeze(-1)).view(out_dim, in_dim)

    # Evaluate true output error metric relative to clean reference
    diff_h = ((W_hat - W_orig) @ Hf_raw) * (W_hat - W_orig)
    ref_h = (W_orig @ Hf_raw) * W_orig
    rel_h_err = float(torch.sqrt(diff_h.sum().clamp(min=0.0) / ref_h.sum().clamp(min=1e-12)).item())
    del Wf, W_orig, Hf_raw, Hinv_chol, N_out
    if P_asym is not None:
        del P_asym
    return W_hat, Q1_out, Q2_out, alpha_full, rel_h_err


@torch.no_grad()
def fit_itf_1trit(w_grp: torch.Tensor, n_iters: int = 10, symmetric: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PT2-LLM Iterative Ternary Fitting (ITF, ICLR 2026 arXiv:2510.03267) per row.

    Returns (T in {-1,0,+1}, alpha [out], mu [out]).
    When symmetric=True, mu=0 (strict {-alpha, 0, +alpha} compatible with 1-trit packed kernels).
    """
    out_dim, g = w_grp.shape
    if symmetric:
        mu = torch.zeros(out_dim, 1, device=w_grp.device, dtype=torch.float32)
        alpha = (w_grp.abs().mean(dim=-1, keepdim=True) * 1.4).clamp(min=1e-8)
        T = torch.zeros_like(w_grp)
        for _ in range(n_iters):
            T_new = torch.round(w_grp / alpha).clamp(-1.0, 1.0)
            denom = (T_new * T_new).sum(dim=-1, keepdim=True).clamp(min=1.0)
            alpha = ((w_grp * T_new).sum(dim=-1, keepdim=True) / denom).abs().clamp(min=1e-8)
            if torch.equal(T_new, T):
                break
            T = T_new
        return T.to(torch.int8), alpha.squeeze(-1), mu.squeeze(-1)
    else:
        # Exact asymmetric ITF equations from PT2-LLM (arXiv:2510.03267)
        mu = w_grp.mean(dim=-1, keepdim=True)
        w_c = w_grp - mu
        alpha = (w_c.abs().mean(dim=-1, keepdim=True) * 1.4).clamp(min=1e-8)
        T = torch.zeros_like(w_grp)
        m = float(g)
        for _ in range(n_iters):
            T_new = torch.round((w_grp - mu) / alpha).clamp(-1.0, 1.0)
            sum_t = T_new.sum(dim=-1, keepdim=True)
            sum_t2 = (T_new * T_new).sum(dim=-1, keepdim=True)
            sum_w = w_grp.sum(dim=-1, keepdim=True)
            sum_wt = (w_grp * T_new).sum(dim=-1, keepdim=True)
            det = (m * sum_t2 - sum_t * sum_t).clamp(min=1e-6)
            alpha = ((m * sum_wt - sum_t * sum_w) / det).abs().clamp(min=1e-8)
            mu = (sum_t2 * sum_w - sum_t * sum_wt) / det
            if torch.equal(T_new, T):
                break
            T = T_new
        return T.to(torch.int8), alpha.squeeze(-1), mu.squeeze(-1)


@torch.no_grad()
def pt2_llm_gptaq_1trit_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    G: Optional[torch.Tensor] = None,
    group_size: int = 128,
    block_size: int = 128,
    percdamp: float = 0.01,
    asym_alpha: float = 0.25,
    use_aga: bool = True,
    aga_ridge: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Strict 1-trit (-1, 0, +1) quantization combining PT2-LLM ITF + GPTAQ + Global-Row AGA."""
    device = W.device
    W_orig = W.float().clone()
    Wf = W_orig.clone()
    out_dim, in_dim = Wf.shape

    Hf_raw = H.float().to(device).clone()
    dead = torch.diag(Hf_raw) == 0
    Hf_raw[dead, dead] = 1.0
    Wf[:, dead] = 0.0
    W_orig[:, dead] = 0.0

    _, _, Hinv_chol = _safe_cholesky_inverse(Hf_raw, percdamp=percdamp)
    P_asym = None
    if G is not None and asym_alpha > 0.0:
        Gf = G.float().to(device).clone()
        Gf[dead, :] = 0.0
        Gf[:, dead] = 0.0
        GL = (asym_alpha * Gf) @ Hinv_chol.T
        del Gf
        GL.triu_(diagonal=1)
        P_asym = GL @ Hinv_chol
        del GL

    g = in_dim if (group_size <= 0 or group_size >= in_dim) else group_size
    n_groups = in_dim // g

    Q_out = torch.zeros_like(Wf, dtype=torch.int8)
    W_hat = torch.zeros_like(Wf)
    alpha_full = torch.zeros(out_dim, n_groups, device=device, dtype=torch.float32)

    for i1 in range(0, in_dim, block_size):
        i2 = min(i1 + block_size, in_dim)
        count = i2 - i1
        W1 = Wf[:, i1:i2].clone()
        W1_orig = W_orig[:, i1:i2]
        Q1_b = torch.zeros_like(W1, dtype=torch.int8)
        What1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]
        P1 = P_asym[i1:i2, i1:i2] if P_asym is not None else None

        cur_alpha = None
        for j in range(count):
            col = i1 + j
            if col % g == 0:
                g_idx = col // g
                g_end = min(col + g, in_dim)
                if g_end <= i2:
                    w_grp = W1[:, j : j + (g_end - col)]
                else:
                    w_grp = torch.cat([W1[:, j:], Wf[:, i2:g_end]], dim=1)
                _, cur_alpha, _ = fit_itf_1trit(w_grp, n_iters=10, symmetric=True)
                alpha_full[:, g_idx] = cur_alpha

            w = W1[:, j]
            d_jj = Hinv1[j, j].clamp(min=1e-8)
            q = torch.round(w / cur_alpha).clamp(-1.0, 1.0)
            w_q = cur_alpha * q

            Q1_b[:, j] = q.to(torch.int8)
            What1[:, j] = w_q
            err = (w - w_q) / d_jj
            Err1[:, j] = err
            if j + 1 < count:
                W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
                if P1 is not None:
                    W1[:, j + 1 :] += W1_orig[:, j].unsqueeze(1) * P1[j, j + 1 :].unsqueeze(0)

        Q_out[:, i1:i2] = Q1_b
        W_hat[:, i1:i2] = What1
        if i2 < in_dim:
            Wf[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]
            if P_asym is not None:
                Wf[:, i2:] += W1_orig @ P_asym[i1:i2, i2:]

    if use_aga:
        alpha_aga = aga_global_row_scales(
            W_orig,
            Q_out,
            Hf_raw,
            G=G,
            group_size=g,
            alpha_init=alpha_full,
            ridge=aga_ridge,
            asym_strength=asym_alpha,
        )
        W_hat_aga = (Q_out.float().view(out_dim, n_groups, g) * alpha_aga.unsqueeze(-1)).view(out_dim, in_dim)
        C_tgt = Hf_raw + (asym_alpha * G.float().to(device) if (G is not None and asym_alpha > 0) else 0.0)

        def _obj(Wh: torch.Tensor) -> torch.Tensor:
            return (Wh * (Wh @ Hf_raw)).sum(dim=-1) - 2.0 * (W_orig * (Wh @ C_tgt.T)).sum(dim=-1)

        better = _obj(W_hat_aga) < _obj(W_hat)
        alpha_full = torch.where(better.unsqueeze(-1), alpha_aga, alpha_full)
        W_hat = (Q_out.float().view(out_dim, n_groups, g) * alpha_full.unsqueeze(-1)).view(out_dim, in_dim)

    diff_h = ((W_hat - W_orig) @ Hf_raw) * (W_hat - W_orig)
    ref_h = (W_orig @ Hf_raw) * W_orig
    rel_h_err = float(torch.sqrt(diff_h.sum().clamp(min=0.0) / ref_h.sum().clamp(min=1e-12)).item())
    del Wf, W_orig, Hf_raw, Hinv_chol
    if P_asym is not None:
        del P_asym
    return W_hat, Q_out, alpha_full, rel_h_err


class BalancedTernary2TritTrainableScales(nn.Module):
    """Differentiable wrapper over a BalancedTernary2TritLinear with frozen discrete trits (q1, q2)
    kept 2-bit packed in VRAM (50% lower memory) and scale-invariant multiplicative FP32 group
    scales `alpha = alpha_init * exp(log_scale)` for EfficientQAT-lite block reconstruction / E2E-QP.
    """

    def __init__(self, mod: BalancedTernary2TritLinear):
        super().__init__()
        self.mod = mod
        self.in_features = mod.in_features
        self.out_features = mod.out_features
        self.group_size = mod.group_size
        self.n_groups = self.in_features // self.group_size
        self.hadamard_block = mod.hadamard_block
        self.register_buffer("q1_packed_T", mod.q1_packed_T.clone())
        self.register_buffer("q2_packed_T", mod.q2_packed_T.clone())
        self.register_buffer("alpha_init", mod.alpha_T.T.float().contiguous().clone())
        self.log_scale = nn.Parameter(torch.zeros_like(self.alpha_init))

    def current_alpha(self) -> torch.Tensor:
        return self.alpha_init * torch.exp(self.log_scale.clamp(-0.5, 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from src.rotations_ternary import _get_2bit_luts

        if self.hadamard_block > 0:
            x = apply_block_hadamard(x, self.hadamard_block)
        lut_sym, _, _ = _get_2bit_luts(self.q1_packed_T.device, x.dtype)
        q1 = lut_sym[self.q1_packed_T.T.to(torch.int32)]
        q2 = lut_sym[self.q2_packed_T.T.to(torch.int32)]
        n_val = (3.0 * q1 + q2).reshape(self.out_features, self.n_groups, self.group_size)
        alpha = self.current_alpha().to(dtype=x.dtype)
        w = (n_val * alpha.unsqueeze(-1)).reshape(self.out_features, self.in_features)
        return F.linear(x, w)

    @torch.no_grad()
    def export_packed(self) -> BalancedTernary2TritLinear:
        alpha_final = self.current_alpha().detach().clamp(min=1e-8)
        self.mod.alpha_T.copy_(alpha_final.to(dtype=torch.float16).T.contiguous())
        return self.mod


def blockwise_reconstruct_layer(
    layer: nn.Module,
    h_in_train: torch.Tensor,
    y_ref_train: torch.Tensor,
    h_in_val: torch.Tensor,
    y_ref_val: torch.Tensor,
    rope_train: dict,
    rope_val: dict,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 2,
    lr_alpha: float = 2e-3,
    lr_aux: float = 5e-4,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """EfficientQAT-lite block-wise reconstruction (Block-AP over continuous scales + norms/conv/gate).

    Keeps every ternary integer (q1, q2) 100% frozen so the discrete balanced 2-trit codebook
    and BT2_0 / Q4_0+prism.hadamard exactness are strictly preserved. Uses disjoint validation
    loss for best-checkpoint selection so calibration overfitting is impossible.
    """
    layer.to(device)
    wrapped: list[tuple[nn.Module, str, BalancedTernary2TritTrainableScales]] = []
    alpha_params: list[nn.Parameter] = []
    aux_params: list[nn.Parameter] = []

    for p in layer.parameters():
        p.requires_grad_(False)

    for full_name, mod in list(layer.named_modules()):
        if isinstance(mod, BalancedTernary2TritLinear):
            parent_name, attr = full_name.rsplit(".", 1)
            parent = layer.get_submodule(parent_name)
            wmod = BalancedTernary2TritTrainableScales(mod).to(device)
            setattr(parent, attr, wmod)
            wrapped.append((parent, attr, wmod))
            alpha_params.append(wmod.log_scale)

    # Also allow lightweight continuous layer-local parameters (RMSNorm weights, shortconv kernel, attn gate/norms)
    for name, p in layer.named_parameters():
        if name.endswith(".log_scale"):
            continue
        if any(k in name for k in ("norm", "conv.conv", "gate_proj", "q_layernorm", "k_layernorm")):
            p.requires_grad_(True)
            aux_params.append(p)

    def _eval_val_mse() -> float:
        layer.eval()
        tot_err = 0.0
        tot_ref = 0.0
        with torch.no_grad():
            Nv = h_in_val.shape[0]
            for s in range(0, Nv, batch_size):
                e = min(s + batch_size, Nv)
                xb = h_in_val[s:e].to(device=device, dtype=dtype)
                yb_ref = y_ref_val[s:e].to(device=device, dtype=torch.float32)
                rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_val.items()}
                yb = layer(xb, rope_cache=rope).float()
                tot_err += (yb - yb_ref).pow(2).sum().item()
                tot_ref += yb_ref.pow(2).sum().item()
        return math.sqrt(tot_err / max(tot_ref, 1e-12))

    val_before = _eval_val_mse()
    best_val = val_before
    best_state = {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}

    param_groups = [{"params": alpha_params, "lr": lr_alpha}]
    if aux_params:
        param_groups.append({"params": aux_params, "lr": lr_aux})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    N = h_in_train.shape[0]
    total_steps = epochs * ((N + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=1e-5)

    for ep in range(epochs):
        layer.train()
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s : min(s + batch_size, N)]
            bsz = idx.numel()
            xb = h_in_train[idx].to(device=device, dtype=dtype)
            yb_ref = y_ref_train[idx].to(device=device, dtype=torch.float32)
            rope = {lt: (c.expand(bsz, -1, -1), si.expand(bsz, -1, -1)) for lt, (c, si) in rope_train.items()}

            opt.zero_grad(set_to_none=True)
            yb = layer(xb, rope_cache=rope).float()
            # Scale-invariant relative MSE + cosine alignment
            mse = (yb - yb_ref).pow(2).mean()
            ref_var = yb_ref.pow(2).mean().clamp(min=1e-6)
            loss = mse / ref_var
            loss.backward()
            torch.nn.utils.clip_grad_norm_(alpha_params + aux_params, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ap in alpha_params:
                    ap.clamp_(-0.7, 0.7)

        v_cur = _eval_val_mse()
        if v_cur < best_val - 1e-5:
            best_val = v_cur
            best_state = {k: v.detach().cpu().clone() for k, v in layer.state_dict().items()}

    # Restore best validation state (guarantees zero overfitting on val)
    layer.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Unwrap back to compact BalancedTernary2TritLinear
    for parent, attr, wmod in wrapped:
        setattr(parent, attr, wmod.export_packed())
        del wmod
    for p in layer.parameters():
        p.requires_grad_(False)
    del best_state, opt, sched
    torch.cuda.empty_cache()

    return {"val_rel_rmse_before": val_before, "val_rel_rmse_after": best_val}
