"""Phase 2 (Task T-adece849392b): Post-ternarization Geometric QAT on Voltron 1.1 Mini (RTX 3050 4 GB).

Implements the full v2 geometric plan with real memory efficiency (fits in < 3.2 GB VRAM):
1. Free-Energy / KL Distillation objective against clean BF16 teacher hidden states:
       L_FE = KL(p_BF16 || p_theta) + lambda_ce * NLL + lambda_h * rel_MSE(h_theta, h_BF16)
   directly operationalizing F(q, theta) = F_eq(theta) + T * D_KL(q || p_theta).
2. HESTIA Differentiable Softmax-Annealing + Tequila Dead-Zone Escape over the balanced
   2-trit codebook {-4, ..., +4} coupled with exact Cayley SO(b) orthogonal rotations:
       W_eff = alpha * E_{p_tau}[c]  (annealing tau: 1.0 -> 0.04, then exact hard projection)
   plus a controlled Hard-STE + Cayley SO(b) comparator under the identical budget/seed.
3. E2E-QP (EfficientQAT Stage 2) over all 24 layers' continuous group scales `alpha`,
   RMSNorms, shortconv kernels, and attention gate_proj using gradient checkpointing.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.balanced_ternary_2trit import BalancedTernary2TritLinear, encode_balanced_2trit
from src.rotations_ternary import (
    _get_2bit_luts,
    apply_block_hadamard,
    apply_block_orthogonal,
    cayley_orthogonal,
)


class CayleyHestiaBalanced2TritLinear(nn.Module):
    """Trainable balanced 2-trit linear layer with exact Cayley SO(b) rotation + HESTIA
    temperature-annealed Softmax expectation over {-4..+4} + Tequila dead-zone bias,
    OR Hard-STE comparator (controlled ablation).

    Forward maps x -> H_had(x) -> Q_cayley(x) -> linear(W_q), where during export W_q is
    projected strictly onto discrete balanced 2-trit integers (q1, q2 in {-1, 0, +1}) and
    Q_cayley is stored in `block_Q` (exact SO(b) orthogonality preserved!).
    """

    def __init__(
        self,
        mod: BalancedTernary2TritLinear,
        cayley_block: int = 64,
        use_hard_ste: bool = False,
        tequila_lambda: float = 0.02,
    ):
        super().__init__()
        self.in_features = mod.in_features
        self.out_features = mod.out_features
        self.group_size = mod.group_size
        self.n_groups = self.in_features // self.group_size
        self.hadamard_block = mod.hadamard_block
        self.cayley_block = cayley_block if (cayley_block > 0 and self.in_features % cayley_block == 0) else 0
        self.use_hard_ste = use_hard_ste
        self.tequila_lambda = tequila_lambda
        self.tau: float = 1.0

        # Reconstruct initial rotated continuous weights W_init = alpha * (3*q1 + q2)
        dev = mod.q1_packed_T.device
        lut_sym, _, _ = _get_2bit_luts(dev, torch.float32)
        q1 = lut_sym[mod.q1_packed_T.T.to(torch.int32)].reshape(self.out_features, self.in_features)
        q2 = lut_sym[mod.q2_packed_T.T.to(torch.int32)].reshape(self.out_features, self.in_features)
        n_init = torch.round(3.0 * q1 + q2)
        alpha_init = mod.alpha_T.T.float().contiguous()  # [out, n_groups]
        w_init = (n_init.view(self.out_features, self.n_groups, self.group_size) * alpha_init.unsqueeze(-1)).view(
            self.out_features, self.in_features
        )

        self.w_lat = nn.Parameter(w_init.clone())
        self.alpha = nn.Parameter(alpha_init.clone())

        if self.cayley_block > 0:
            # Shared SO(b) generator initialized at 0 -> Q = I (exact no-op at step 0!)
            self.skew_A = nn.Parameter(torch.zeros(self.cayley_block, self.cayley_block, dtype=torch.float32))
        else:
            self.skew_A = None

        self.register_buffer("codebook", torch.arange(-4, 5, dtype=torch.float32))  # 9 levels {-4..+4}

    def current_Q(self) -> Optional[torch.Tensor]:
        if self.skew_A is None:
            return None
        return cayley_orthogonal(self.skew_A)

    def ortho_error(self) -> float:
        Q = self.current_Q()
        if Q is None:
            return 0.0
        eye = torch.eye(Q.shape[0], device=Q.device, dtype=Q.dtype)
        return float((Q.T @ Q - eye).norm().item())

    def _quantize_weight(self) -> torch.Tensor:
        # Rotate latent weight by Q in SO(b) -> W_rot = W_lat @ blkdiag(Q)
        W = self.w_lat
        Q = self.current_Q()
        if Q is not None:
            W = apply_block_orthogonal(W, Q, transpose=False)

        a = self.alpha.clamp(min=1e-6)  # [out, n_groups]
        wg = W.view(self.out_features, self.n_groups, self.group_size)
        u = wg / a.unsqueeze(-1)  # normalized coordinate in [-4, 4]

        if self.use_hard_ste:
            n_hard = torch.round(u).clamp(-4.0, 4.0)
            n_ste = u + (n_hard - u).detach()
            wq = (n_ste * a.unsqueeze(-1)).view(self.out_features, self.in_features)
            return wq
        else:
            # HESTIA: differentiable C^infty Softmax expectation over {-4..+4} chunked over output rows
            tau_min = 0.02
            tau = max(float(self.tau), tau_min)
            # Smooth C^infty Tequila dead-zone weight vanishing continuously as tau -> tau_min
            tequila_weight = self.tequila_lambda * max((tau - tau_min) / (1.0 - tau_min), 0.0)
            chunks = []
            row_chunk = 1024
            for r0 in range(0, self.out_features, row_chunk):
                r1 = min(r0 + row_chunk, self.out_features)
                uc = u[r0:r1]
                diff = uc.unsqueeze(-1) - self.codebook  # [rc, G, g, 9]
                probs = F.softmax(-(diff * diff) / (2.0 * tau), dim=-1)
                n_soft_c = (probs * self.codebook).sum(dim=-1)
                if tequila_weight > 0.0:
                    # Smooth Boltzmann zero-class probability p_tau(c=0 | u) replaces discontinuous |u|<0.5 step
                    p_zero = probs[..., 4]
                    n_soft_c = n_soft_c + tequila_weight * p_zero * uc
                chunks.append(n_soft_c * a[r0:r1].unsqueeze(-1))
            wq = torch.cat(chunks, dim=0).view(self.out_features, self.in_features)
            return wq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x
        if self.hadamard_block > 0:
            xr = apply_block_hadamard(xr, self.hadamard_block)
        Q = self.current_Q()
        if Q is not None:
            xr = apply_block_orthogonal(xr, Q.to(dtype=xr.dtype), transpose=False)
        wq = self._quantize_weight()
        return F.linear(xr, wq.to(dtype=xr.dtype))

    @torch.no_grad()
    def export_hard_packed(self) -> BalancedTernary2TritLinear:
        """Strictly project onto discrete balanced 2-trit integers (q1, q2 in {-1,0,+1}) + exact Q in SO(b)."""
        W = self.w_lat.detach().float()
        Q = self.current_Q()
        if Q is not None:
            Q = Q.detach().float()
            W = apply_block_orthogonal(W, Q, transpose=False)
        a = self.alpha.detach().float().clamp(min=1e-6)
        wg = W.view(self.out_features, self.n_groups, self.group_size)
        n_hard = torch.round(wg / a.unsqueeze(-1)).clamp(-4.0, 4.0).view(self.out_features, self.in_features)
        q1, q2 = encode_balanced_2trit(n_hard.to(torch.int16))
        return BalancedTernary2TritLinear(
            q1,
            q2,
            a,
            group_size=self.group_size,
            hadamard_block=self.hadamard_block,
            block_Q=Q,
        )


def compute_free_energy_distill_loss(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    labels: torch.Tensor,
    norm_layer: nn.Module,
    lm_head_w: torch.Tensor,
    temperature: float = 1.5,
    lambda_ce: float = 0.25,
    lambda_h: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Variational Free-Energy / KL distillation loss chunked over sequence tokens
    to avoid large [B, T, 128000] logit tensors overflowing 4 GB VRAM.
    """
    B, T, D = h_student.shape
    h_s_f = h_student.float()
    h_t_f = h_teacher.float()
    h_loss = (h_s_f - h_t_f).pow(2).mean() / h_t_f.pow(2).mean().clamp(min=1e-6)

    # Chunked KL + CE over tokens (32 tokens at a time -> logits [32, 128000] fp32 = 16 MB!)
    hs_norm = norm_layer(h_student).reshape(B * T, D)
    with torch.no_grad():
        ht_norm = norm_layer(h_teacher.to(dtype=h_student.dtype)).reshape(B * T, D)

    # Shift for next-token CE
    kl_sum = h_student.new_tensor(0.0, dtype=torch.float32)
    ce_sum = h_student.new_tensor(0.0, dtype=torch.float32)
    n_kl = 0
    n_ce = 0
    chunk = 32
    total_toks = B * T
    # Prepare shifted labels aligned with flat indices
    flat_labels = torch.full((B, T), -100, device=labels.device, dtype=torch.long)
    flat_labels[:, :-1] = labels[:, 1:]
    flat_labels = flat_labels.reshape(-1)

    for s in range(0, total_toks, chunk):
        e = min(s + chunk, total_toks)
        logits_s = F.linear(hs_norm[s:e], lm_head_w).float()
        with torch.no_grad():
            logits_t = F.linear(ht_norm[s:e], lm_head_w).float()
            p_t = F.softmax(logits_t / temperature, dim=-1)
            log_p_t = F.log_softmax(logits_t / temperature, dim=-1)
        log_p_s = F.log_softmax(logits_s / temperature, dim=-1)
        kl_chunk = (p_t * (log_p_t - log_p_s)).sum(dim=-1).sum() * (temperature * temperature)
        kl_sum = kl_sum + kl_chunk
        n_kl += (e - s)

        lbl = flat_labels[s:e]
        valid = lbl != -100
        if valid.any():
            ce_sum = ce_sum + F.cross_entropy(logits_s[valid], lbl[valid], reduction="sum")
            n_ce += int(valid.sum().item())

    kl_mean = kl_sum / max(n_kl, 1)
    ce_mean = ce_sum / max(n_ce, 1)
    total = kl_mean + lambda_ce * ce_mean + lambda_h * h_loss
    return total, {
        "loss": float(total.detach().item()),
        "kl": float(kl_mean.detach().item()),
        "ce": float(ce_mean.detach().item()),
        "h_mse": float(h_loss.detach().item()),
    }
