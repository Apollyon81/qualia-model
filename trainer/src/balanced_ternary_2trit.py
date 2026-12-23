"""Balanced Ternary Base-3 (2-trit: W = alpha * (3*q1 + q2), q1, q2 in {-1, 0, +1})
with Joint Hessian GPTQ, Orthogonal Rotation phi (H_512 + SpinQuant R2), and
shared-table multiplication-free T-MAC LUT GEMV.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rotations_ternary import (
    _get_2bit_luts,
    apply_block_hadamard,
    apply_block_orthogonal,
    pack_ternary_2bit,
)


def encode_balanced_2trit(n_int: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bijective encoding of integer n in {-4, ..., +4} into two strict trits q1, q2 in {-1, 0, +1}
    such that 3*q1 + q2 == n identically.
    """
    n = n_int.clamp(-4, 4)
    q1 = torch.where(n >= 2, 1, torch.where(n <= -2, -1, 0)).to(torch.int8)
    q2 = (n - 3 * q1).to(torch.int8)
    return q1, q2


@torch.no_grad()
def fit_optimal_alpha_2trit(w_grp: torch.Tensor, n_grid: int = 16, max_lloyd_iters: int = 4) -> torch.Tensor:
    """Find per-row optimal scale alpha > 0 minimizing ||w_grp - alpha * clamp(round(w_grp/alpha), -4, 4)||_2^2.

    Combines analytical 9-level Gaussian Lloyd-Max initialization (Max 1960: alpha_LM ~= 0.586 * sigma)
    with a log-spaced clipping grid [0.25, 1.05] (covering leptokurtic heavy tails and sub-Gaussian
    groups) followed by convergent Lloyd-Max fixed-point refinement (up to max_lloyd_iters steps).

    w_grp: [out_dim, g] float32
    Returns alpha: [out_dim] float32.
    """
    out_dim, g = w_grp.shape
    max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)  # [out, 1]
    rms = w_grp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    base_alpha = max_abs / 4.0

    best_err = torch.full((out_dim,), float("inf"), device=w_grp.device, dtype=torch.float32)
    best_alpha = base_alpha.squeeze(-1).clone()

    # Candidate initial scales: analytical Lloyd-Max 9-level Gaussian optimal (0.586 * rms) + log-grid
    ratios = torch.exp(torch.linspace(math.log(0.25), math.log(1.05), n_grid, device=w_grp.device))
    candidates = [rms * 0.586] + [(base_alpha * r).clamp(min=1e-8) for r in ratios]

    for a_init in candidates:
        a = a_init.clamp(min=1e-8)
        for _ in range(max(max_lloyd_iters, 1)):
            n = torch.round(w_grp / a).clamp(-4.0, 4.0)
            denom = (n * n).sum(dim=-1, keepdim=True).clamp(min=1.0)
            a_new = ((w_grp * n).sum(dim=-1, keepdim=True) / denom).abs().clamp(min=1e-8)
            if float(((a_new - a).abs() / a).max().item()) < 1e-4:
                a = a_new
                break
            a = a_new
        n_fin = torch.round(w_grp / a).clamp(-4.0, 4.0)
        err = (w_grp - a * n_fin).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_alpha = torch.where(better, a.squeeze(-1), best_alpha)

    return best_alpha


@torch.no_grad()
def gptq_balanced_2trit_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    group_size: int = 128,
    block_size: int = 128,
    percdamp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Joint second-order GPTQ directly into balanced base-3 2-trit representation:
        W_hat = alpha * (3 * q1 + q2),  with q1, q2 in {-1, 0, +1}.

    Returns (W_hat [out, in], q1 [out, in] int8, q2 [out, in] int8, alpha [out, n_groups] fp32, rel_h_err).
    """
    device = W.device
    Wf = W.float().clone()
    out_dim, in_dim = Wf.shape
    Hf = H.float().to(device).clone()

    dead = torch.diag(Hf) == 0
    Hf[dead, dead] = 1.0
    Wf[:, dead] = 0.0

    W_orig = Wf.clone()
    H_orig = Hf.clone()

    damp = percdamp * torch.mean(torch.diag(Hf)).clamp(min=1e-8)
    diag_idx = torch.arange(in_dim, device=device)
    Hf[diag_idx, diag_idx] += damp

    for mult in (1.0, 5.0, 20.0, 100.0):
        try:
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            Hinv_chol = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            Hf[diag_idx, diag_idx] += damp * mult
    else:
        evals, evecs = torch.linalg.eigh(Hf)
        evals = evals.clamp(min=damp)
        Hinv = (evecs / evals.unsqueeze(0)) @ evecs.T
        Hinv_chol = torch.linalg.cholesky(Hinv + 1e-6 * torch.eye(in_dim, device=device), upper=True)

    g = in_dim if (group_size <= 0 or group_size >= in_dim) else group_size
    n_groups = in_dim // g

    Q1_out = torch.zeros_like(Wf, dtype=torch.int8)
    Q2_out = torch.zeros_like(Wf, dtype=torch.int8)
    W_hat = torch.zeros_like(Wf)
    alpha_full = torch.zeros(out_dim, n_groups, device=device, dtype=torch.float32)

    for i1 in range(0, in_dim, block_size):
        i2 = min(i1 + block_size, in_dim)
        count = i2 - i1

        W1 = Wf[:, i1:i2].clone()
        Q1_b = torch.zeros_like(W1, dtype=torch.int8)
        Q2_b = torch.zeros_like(W1, dtype=torch.int8)
        What1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_chol[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w_col = W1[:, i]
            d_inv = Hinv1[i, i]

            if col_idx % g == 0:
                grp = col_idx // g
                grp_end = min(col_idx + g, in_dim)
                if grp_end <= i2:
                    w_grp = W1[:, i : i + (grp_end - col_idx)]
                else:
                    w_grp = torch.cat([W1[:, i:], Wf[:, i2:grp_end]], dim=1)
                alpha_full[:, grp] = fit_optimal_alpha_2trit(w_grp, n_grid=16)

            grp = col_idx // g
            a = alpha_full[:, grp]
            n_col = torch.round(w_col / a).clamp(-4.0, 4.0)
            q1_c, q2_c = encode_balanced_2trit(n_col.to(torch.int16))
            wh_col = (3.0 * q1_c.float() + q2_c.float()) * a

            Q1_b[:, i] = q1_c
            Q2_b[:, i] = q2_c
            What1[:, i] = wh_col

            err = (w_col - wh_col) / d_inv
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        Q1_out[:, i1:i2] = Q1_b
        Q2_out[:, i1:i2] = Q2_b
        W_hat[:, i1:i2] = What1
        if i2 < in_dim:
            Wf[:, i2:] -= Err1 @ Hinv_chol[i1:i2, i2:]

    dW = W_orig - W_hat
    num = torch.sum((dW @ H_orig) * dW).clamp(min=0.0)
    den = torch.sum((W_orig @ H_orig) * W_orig).clamp(min=1e-12)
    rel_h_err = float(torch.sqrt(num / den).item())

    return W_hat, Q1_out, Q2_out, alpha_full, rel_h_err


class BalancedTernary2TritLinear(nn.Module):
    """Strict 2-trit balanced ternary linear layer: W = alpha * (3 * q1 + q2), q1, q2 in {-1, 0, +1}.

    - Stores two 2-bit packed ternary bitplanes + 1 fp16 group scale (~4.125 bpw at group_size=128).
    - Single-token decode uses ONE shared T-MAC LUT table T_x for both bitplanes (multiplication-free!).
    - Exact zero-preservation (q1=0, q2=0 -> 0).
    """

    def __init__(
        self,
        q1_int8: torch.Tensor,
        q2_int8: torch.Tensor,
        alpha: torch.Tensor,
        group_size: int = 128,
        hadamard_block: int = 0,
        block_Q: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.out_features, self.in_features = q1_int8.shape
        self.group_size = group_size if (group_size > 0 and group_size < self.in_features) else self.in_features
        self.hadamard_block = hadamard_block

        p1 = pack_ternary_2bit(q1_int8.cpu())
        p2 = pack_ternary_2bit(q2_int8.cpu())
        self.register_buffer("q1_packed_T", p1.T.contiguous())
        self.register_buffer("q2_packed_T", p2.T.contiguous())
        self.register_buffer("alpha_T", alpha.to(torch.float16).T.contiguous().cpu())
        if block_Q is not None:
            self.register_buffer("block_Q", block_Q.to(torch.float16).cpu())
        else:
            self.block_Q = None

    def memory_bytes(self) -> int:
        b = (
            self.q1_packed_T.numel() * self.q1_packed_T.element_size()
            + self.q2_packed_T.numel() * self.q2_packed_T.element_size()
            + self.alpha_T.numel() * self.alpha_T.element_size()
        )
        if self.block_Q is not None:
            b += self.block_Q.numel() * self.block_Q.element_size()
        return b

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        lut_sym, _, _ = _get_2bit_luts(self.q1_packed_T.device, dtype)
        q1 = lut_sym[self.q1_packed_T.T.to(torch.int32)]
        q2 = lut_sym[self.q2_packed_T.T.to(torch.int32)]
        n_groups = self.in_features // self.group_size
        n_val = (3.0 * q1 + q2).reshape(self.out_features, n_groups, self.group_size)
        w = n_val * self.alpha_T.T.to(dtype).unsqueeze(-1)
        return w.reshape(self.out_features, self.in_features)

    def _tmac_gemv_single(self, xr_1d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Shared-table multiplication-free T-MAC LUT GEMV for 2 balanced trits."""
        n_groups = self.in_features // self.group_size
        lut_sym, _, _ = _get_2bit_luts(xr_1d.device, torch.float32)
        xg = xr_1d.float().view(self.in_features // 4, 4)
        # Single shared LUT table for both ternary bitplanes!
        T_x = torch.matmul(xg, lut_sym.T)  # [in//4, 256]
        s1 = torch.gather(T_x, 1, self.q1_packed_T.to(torch.int64)).view(n_groups, self.group_size // 4, self.out_features).sum(dim=1)
        s2 = torch.gather(T_x, 1, self.q2_packed_T.to(torch.int64)).view(n_groups, self.group_size // 4, self.out_features).sum(dim=1)
        y = ((3.0 * s1 + s2) * self.alpha_T.float()).sum(dim=0)
        return y.to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x
        if self.hadamard_block > 0:
            xr = apply_block_hadamard(xr, self.hadamard_block)
        if self.block_Q is not None:
            xr = apply_block_orthogonal(xr, self.block_Q, transpose=False)
        if xr.numel() == self.in_features:
            y = self._tmac_gemv_single(xr.reshape(-1), xr.dtype)
            return y.view(*xr.shape[:-1], self.out_features)
        w = self.dequantize(xr.dtype)
        return F.linear(xr, w)
