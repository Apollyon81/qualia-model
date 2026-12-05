"""Layer-by-layer ternary quantizer with orthogonal rotations (phi), SpinQuant R2,
Hessian-aware GPTQ, and error-compensated block refinement for Voltron 1.1 Mini (LFM3).
"""
from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.rotations_ternary import (
    PackedTernaryLinear,
    absorb_r2_into_lfm3_attention,
    apply_block_hadamard,
    apply_block_orthogonal,
    cayley_orthogonal,
    get_hadamard,
    gptq_ternary_quantize,
    optimize_trimodal_rotation,
    random_haar_orthogonal,
    twn_quantize_group,
)
from src.voltron_model import (
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
)


@dataclass
class QuantConfig:
    name: str
    mode: str = "gptq"             # "twn" or "gptq"
    group_size: int = 128          # -1 for per-row
    asymmetric: bool = False       # zero-preserving {-a_neg, 0, +a_pos}
    hadamard_block: int = 128      # 0, 128, or 512
    use_r2: bool = True            # exact SpinQuant R2 absorption on v_proj <-> o_proj
    r2_type: str = "hadamard"      # "hadamard" or "haar_random"
    trimodal_block: int = 0        # >0 (e.g. 16): optimize Cayley SO(b) rotation per linear
    trimodal_steps: int = 30
    percdamp: float = 0.01
    actorder: bool = False         # note: after Hadamard, variances are equalized; True uses static groups
    block_refine_steps: int = 0    # >0: end-to-end block STE refinement on (scales, norm/alpha, flips)
    block_refine_lr: float = 3e-3
    propagate_quant_inputs: bool = True  # feed quantized layer output to next layer (error compensation)
    ternary_stages: int = 1        # 1 = strict single ternary q in {-1,0,+1}; 2 = residual sum of 2 ternaries


class DualStagePackedTernaryLinear(nn.Module):
    """Residual two-stage strict ternary linear: W_hat = alpha1*q1 + alpha2*q2 with q1, q2 in {-1, 0, +1}.

    Purely ternary add/sub operations (no weight multiplications), stored as two 2-bit packed tensors
    (~4.25 bpw including scales). Only used if single-stage ternary cannot meet lossless capability gate.
    """

    def __init__(self, stage1: PackedTernaryLinear, stage2: PackedTernaryLinear):
        super().__init__()
        self.stage1 = stage1
        self.stage2 = stage2
        self.out_features = stage1.out_features
        self.in_features = stage1.in_features
        self.hadamard_block = stage1.hadamard_block
        self.block_Q = stage1.block_Q
        # Avoid rotating input twice
        self.stage1.hadamard_block = 0
        self.stage1.block_Q = None
        self.stage2.hadamard_block = 0
        self.stage2.block_Q = None

    def memory_bytes(self) -> int:
        b = self.stage1.memory_bytes() + self.stage2.memory_bytes()
        if self.block_Q is not None:
            b += self.block_Q.numel() * self.block_Q.element_size()
        return b

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        return self.stage1.dequantize(dtype) + self.stage2.dequantize(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x
        if self.hadamard_block > 0:
            xr = apply_block_hadamard(xr, self.hadamard_block)
        if self.block_Q is not None:
            xr = apply_block_orthogonal(xr, self.block_Q, transpose=False)
        if xr.numel() == self.in_features:
            xr1 = xr.reshape(-1)
            y = self.stage1._tmac_gemv_single(xr1, xr.dtype) + self.stage2._tmac_gemv_single(xr1, xr.dtype)
            return y.view(*xr.shape[:-1], self.out_features)
        w = self.dequantize(xr.dtype)
        return F.linear(xr, w)


class _TrainableTernaryLinear(nn.Module):
    """Temporary differentiable STE wrapper used only during per-block refinement on GPU.

    Optimizes continuous group scales (alpha_pos, alpha_neg) and latent weights (allowing discrete
    ternary state flips q in {-1, 0, +1} via straight-through estimator) before final 2-bit packing.
    """

    def __init__(
        self,
        w_rot_init: torch.Tensor,
        q_init: torch.Tensor,
        alpha_pos: torch.Tensor,
        alpha_neg: Optional[torch.Tensor],
        group_size: int,
        hadamard_block: int,
        block_Q: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.out_features, self.in_features = w_rot_init.shape
        self.group_size = group_size if (group_size > 0 and group_size < self.in_features) else self.in_features
        self.n_groups = self.in_features // self.group_size
        self.hadamard_block = hadamard_block
        self.asymmetric = alpha_neg is not None
        if block_Q is not None:
            self.register_buffer("block_Q", block_Q.float())
        else:
            self.block_Q = None

        # Latent weight initialized from GPTQ-reconstructed value blended gently with rotated FP weight
        # so STE can flip borderline weights while keeping GPTQ's error-compensated structure.
        self.w_latent = nn.Parameter(w_rot_init.float().clone())
        self.alpha_pos = nn.Parameter(alpha_pos.float().clone())
        if alpha_neg is not None:
            self.alpha_neg = nn.Parameter(alpha_neg.float().clone())
        else:
            self.alpha_neg = None

    def _quant_ste(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        wg = self.w_latent.view(self.out_features, self.n_groups, self.group_size)
        ap = self.alpha_pos.abs().clamp(min=1e-6).unsqueeze(-1)
        if not self.asymmetric:
            q_hard = torch.where(wg > 0.5 * ap, 1.0, torch.where(wg < -0.5 * ap, -1.0, 0.0))
            # STE on q_hard with normalized latent
            q_soft = (wg / ap).clamp(-1.0, 1.0)
            q_ste = q_soft + (q_hard - q_soft).detach()
            w_hat = (q_ste * ap).reshape(self.out_features, self.in_features)
            return w_hat, q_hard.to(torch.int8).reshape(self.out_features, self.in_features), ap.squeeze(-1), None
        else:
            an = self.alpha_neg.abs().clamp(min=1e-6).unsqueeze(-1)
            pos_m = (wg > 0.5 * ap).float()
            neg_m = (wg < -0.5 * an).float()
            w_hard = pos_m * ap - neg_m * an
            # Smooth identity STE inside [-an, +ap]
            w_clipped = torch.minimum(torch.maximum(wg, -an), ap)
            w_ste = w_clipped + (w_hard - w_clipped).detach()
            q_int8 = (pos_m - neg_m).to(torch.int8).reshape(self.out_features, self.in_features)
            return w_ste.reshape(self.out_features, self.in_features), q_int8, ap.squeeze(-1), an.squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x.float()
        if self.hadamard_block > 0:
            xr = apply_block_hadamard(xr, self.hadamard_block)
        if self.block_Q is not None:
            xr = apply_block_orthogonal(xr, self.block_Q, transpose=False)
        w_hat, _, _, _ = self._quant_ste()
        return F.linear(xr, w_hat).to(x.dtype)

    @torch.no_grad()
    def to_packed(self) -> PackedTernaryLinear:
        _, q_int8, ap, an = self._quant_ste()
        return PackedTernaryLinear(
            q_int8=q_int8,
            alpha_pos=ap,
            alpha_neg=an,
            group_size=self.group_size,
            hadamard_block=self.hadamard_block,
            block_Q=self.block_Q,
        )


def _accumulate_hessian(
    acts_cpu: torch.Tensor,
    hadamard_block: int,
    block_Q: Optional[torch.Tensor],
    device: torch.device,
    chunk_seqs: int = 8,
) -> torch.Tensor:
    """Compute H = (2 / N_tok) * X_rot^T X_rot in float32 on GPU without OOM."""
    N, T, D = acts_cpu.shape
    H = torch.zeros(D, D, device=device, dtype=torch.float32)
    total_tok = N * T
    for s in range(0, N, chunk_seqs):
        e = min(s + chunk_seqs, N)
        x = acts_cpu[s:e].to(device=device, dtype=torch.float32)
        if hadamard_block > 0:
            x = apply_block_hadamard(x, hadamard_block)
        if block_Q is not None:
            x = apply_block_orthogonal(x, block_Q, transpose=False)
        x2d = x.reshape(-1, D)
        H.addmm_(x2d.T, x2d)
        del x, x2d
    H.mul_(2.0 / max(total_tok, 1))
    return H


def _quantize_single_linear(
    W_bf16: torch.Tensor,
    H: Optional[torch.Tensor],
    qcfg: QuantConfig,
    hadamard_block: int,
    device: torch.device,
) -> tuple[nn.Module, Optional[_TrainableTernaryLinear], float]:
    """Rotate and quantize one 2D linear weight matrix W [out, in] into packed strict ternary."""
    W_rot = W_bf16.to(device=device, dtype=torch.float32)
    if hadamard_block > 0:
        W_rot = apply_block_hadamard(W_rot, hadamard_block)

    block_Q = None
    if qcfg.trimodal_block > 0:
        H_diag = torch.diag(H) if H is not None else None
        block_Q, _, _ = optimize_trimodal_rotation(
            W_rot,
            block_size=qcfg.trimodal_block,
            group_size=qcfg.group_size,
            steps=qcfg.trimodal_steps,
            lr=0.08,
            H_diag=H_diag,
        )
        W_rot = apply_block_orthogonal(W_rot, block_Q, transpose=False)
        # Rotate Hessian into the same block_Q basis if provided
        if H is not None:
            # H' = Q^T H Q (block diagonal)
            b = qcfg.trimodal_block
            D = H.shape[0]
            nb = D // b
            # Left and right block multiply: H_4d [nb, b, nb, b]
            H4 = H.view(nb, b, nb, b)
            # Apply Q^T on first block-axis and Q on second block-axis:
            # Since x' = x @ Q (row vector) => X' = X @ Q => X'^T X' = Q^T (X^T X) Q
            H4 = torch.einsum("kba,kbmj->kamj", block_Q, H4)
            H4 = torch.einsum("kamj,mjc->kamc", H4, block_Q)
            H = H4.reshape(D, D).contiguous()

    if qcfg.mode == "twn":
        W_hat, q1, ap1, an1 = twn_quantize_group(
            W_rot, group_size=qcfg.group_size, asymmetric=qcfg.asymmetric, n_iter=3
        )
        if H is not None:
            dW = W_rot - W_hat
            num = torch.sum((dW @ H) * dW).clamp(min=0.0)
            den = torch.sum((W_rot @ H) * W_rot).clamp(min=1e-12)
            rel_err = float(torch.sqrt(num / den).item())
        else:
            rel_err = float((W_rot - W_hat).norm().item() / W_rot.norm().clamp(min=1e-12).item())
    elif qcfg.mode == "gptq":
        assert H is not None, "GPTQ requires Hessian H"
        W_hat, q1, ap1, an1, rel_err = gptq_ternary_quantize(
            W_rot,
            H,
            group_size=qcfg.group_size,
            block_size=128,
            percdamp=qcfg.percdamp,
            actorder=qcfg.actorder,
            asymmetric=qcfg.asymmetric,
        )
    else:
        raise ValueError(f"Unknown mode: {qcfg.mode}")

    p1 = PackedTernaryLinear(
        q_int8=q1,
        alpha_pos=ap1,
        alpha_neg=an1,
        group_size=qcfg.group_size,
        hadamard_block=hadamard_block,
        block_Q=block_Q,
    )

    if qcfg.ternary_stages == 2:
        # Second strict ternary stage on the residual R = W_rot - W_hat
        R = W_rot - W_hat
        if qcfg.mode == "gptq":
            W_hat2, q2, ap2, an2, _ = gptq_ternary_quantize(
                R,
                H,
                group_size=qcfg.group_size,
                block_size=128,
                percdamp=qcfg.percdamp,
                actorder=qcfg.actorder,
                asymmetric=qcfg.asymmetric,
            )
        else:
            W_hat2, q2, ap2, an2 = twn_quantize_group(
                R, group_size=qcfg.group_size, asymmetric=qcfg.asymmetric, n_iter=3
            )
        p2 = PackedTernaryLinear(
            q_int8=q2,
            alpha_pos=ap2,
            alpha_neg=an2,
            group_size=qcfg.group_size,
            hadamard_block=0,
            block_Q=None,
        )
        if H is not None:
            dW2 = W_rot - (W_hat + W_hat2)
            num2 = torch.sum((dW2 @ H) * dW2).clamp(min=0.0)
            den2 = torch.sum((W_rot @ H) * W_rot).clamp(min=1e-12)
            rel_err = float(torch.sqrt(num2 / den2).item())
        return DualStagePackedTernaryLinear(p1, p2), None, rel_err

    trainable = None
    if qcfg.block_refine_steps > 0:
        # Initialize latent weights near GPTQ solution so STE preserves Cholesky compensation
        # while allowing targeted scale adjustments and discrete flips under real layer loss
        trainable = _TrainableTernaryLinear(
            w_rot_init=W_hat,
            q_init=q1,
            alpha_pos=ap1,
            alpha_neg=an1,
            group_size=qcfg.group_size,
            hadamard_block=hadamard_block,
            block_Q=block_Q,
        )
    return p1, trainable, rel_err


def _refine_layer_block(
    layer_train: Lfm3Layer,
    x_in_cpu: torch.Tensor,
    y_ref_cpu: torch.Tensor,
    cfg: Lfm3MinimalConfig,
    device: torch.device,
    steps: int = 50,
    lr: float = 3e-3,
    batch_size: int = 4,
) -> tuple[float, float]:
    """End-to-end per-layer block reconstruction optimization on GPU (STE scales + flips + post-norms)."""
    layer_train.to(device)
    layer_train.train()

    # Freeze non-ternary small weights except scales, latent weights, and sandwich post-norms
    # (post_operator_norm and post_ffn_norm are 2048-param vectors already in BF16; tuning them
    # compensates variance shift caused by quantization with zero overhead!)
    params_scales = []
    params_latent = []
    for name, p in layer_train.named_parameters():
        if name.endswith("alpha_pos") or name.endswith("alpha_neg"):
            p.requires_grad_(True)
            params_scales.append(p)
        elif name.endswith("w_latent"):
            p.requires_grad_(True)
            params_latent.append(p)
        else:
            p.requires_grad_(False)

    opt = torch.optim.Adam(
        [
            {"params": params_scales, "lr": lr},
            {"params": params_latent, "lr": lr * 0.2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    N, T, _ = x_in_cpu.shape
    pos = torch.arange(T, device=device).unsqueeze(0)
    rope_base = {
        lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.bfloat16)
        for lt in ("full_attention", "sliding_attention")
    }

    @torch.no_grad()
    def _eval_mse() -> float:
        tot = 0.0
        ref_n = 0.0
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            xb = x_in_cpu[s:e].to(device=device, dtype=torch.bfloat16)
            yb = y_ref_cpu[s:e].to(device=device, dtype=torch.float32)
            rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
            yp = layer_train(xb, rope_cache=rope).float()
            tot += (yp - yb).pow(2).sum().item()
            ref_n += yb.pow(2).sum().item()
        return math.sqrt(tot / max(ref_n, 1e-12))

    err_before = _eval_mse()
    gen = torch.Generator().manual_seed(1234 + layer_train.layer_idx)

    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=gen)
        xb = x_in_cpu[idx].to(device=device, dtype=torch.bfloat16)
        yb = y_ref_cpu[idx].to(device=device, dtype=torch.float32)
        rope = {lt: (c.expand(batch_size, -1, -1), si.expand(batch_size, -1, -1)) for lt, (c, si) in rope_base.items()}

        opt.zero_grad(set_to_none=True)
        yp = layer_train(xb, rope_cache=rope).float()
        loss = F.mse_loss(yp, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_scales + params_latent, 1.0)
        opt.step()
        sched.step()

    err_after = _eval_mse()
    layer_train.eval()
    return err_before, err_after


def quantize_voltron_streaming(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    calib_tokens: torch.Tensor,
    qcfg: QuantConfig,
    device: torch.device,
    batch_size: int = 4,
) -> tuple[list[Lfm3Layer], dict]:
    """Quantize all 24 Voltron 1.1 Mini layers sequentially on GPU with strict memory bounds.

    Returns (quantized_layers_on_cpu, stats_dict).
    """
    t0 = time.perf_counter()
    N, T = calib_tokens.shape
    dtype = torch.bfloat16

    with NoMmapSafetensorsReader(sf_path) as sf:
        emb_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
    h_ref = F.embedding(calib_tokens, emb_w).contiguous()  # BF16 reference stream [N, T, 2048] CPU
    h_cur = h_ref.clone()                                  # Quantized input stream [N, T, 2048] CPU
    del emb_w
    gc.collect()

    pos = torch.arange(T, device=device).unsqueeze(0)
    rope_base = {
        lt: compute_rope_cos_sin(cfg, lt, pos, device, dtype)
        for lt in ("full_attention", "sliding_attention")
    }

    quant_layers: list[Lfm3Layer] = []
    layer_stats = []
    total_packed_bytes = 0
    total_quant_weights = 0
    total_layer_params = 0

    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        pbar = tqdm(range(cfg.num_hidden_layers), desc=f"Quant {qcfg.name}")
        for lidx in pbar:
            layer_fp = load_layer_from_safetensors(sf_reader, cfg, lidx, device=device, dtype=dtype)

            # 1. Compute reference BF16 output y_ref for this layer (on BF16 reference stream h_ref)
            y_ref_next = torch.empty_like(h_ref)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_ref[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                    y_ref_next[s:e] = layer_fp(xb, rope_cache=rope).cpu()

            # Active input stream for Hessian collection and refinement
            h_in = h_cur if qcfg.propagate_quant_inputs else h_ref

            # 2. Apply exact SpinQuant R2 absorption on attention layers BEFORE quantizing v_proj & o_proj
            o_hadamard = qcfg.hadamard_block
            if layer_fp.is_attn and qcfg.use_r2:
                if qcfg.r2_type == "hadamard":
                    R2 = get_hadamard(cfg.head_dim, device=device, dtype=torch.float32)
                    # Because R2 = H_128 is absorbed into o_proj input, o_proj input is ALREADY rotated!
                    o_hadamard = 0
                else:
                    R2 = random_haar_orthogonal(
                        cfg.head_dim, device=device, seed=7000 + lidx, n_blocks=cfg.num_key_value_heads
                    )
                    o_hadamard = 0
                wv_new, wo_new = absorb_r2_into_lfm3_attention(
                    layer_fp.self_attn.v_proj.weight.data,
                    layer_fp.self_attn.o_proj.weight.data,
                    R2,
                    num_heads=cfg.num_attention_heads,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                )
                layer_fp.self_attn.v_proj.weight.data.copy_(wv_new)
                layer_fp.self_attn.o_proj.weight.data.copy_(wo_new)

            # 3. Quantize Operator Sub-block (self_attn or conv)
            # Collect operator_norm(h_in)
            x_op_cpu = torch.empty_like(h_in)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    x_op_cpu[s:e] = layer_fp.operator_norm(h_in[s:e].to(device=device, dtype=dtype)).cpu()

            H_op = (
                _accumulate_hessian(x_op_cpu, qcfg.hadamard_block, None, device)
                if qcfg.mode == "gptq"
                else None
            )

            trainable_map: dict[str, _TrainableTernaryLinear] = {}
            sub_errs = {}

            if layer_fp.is_attn:
                for pname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    mod = getattr(layer_fp.self_attn, pname.split(".")[1])
                    total_quant_weights += mod.weight.numel()
                    packed_m, train_m, rerr = _quantize_single_linear(
                        mod.weight.data, H_op, qcfg, qcfg.hadamard_block, device
                    )
                    sub_errs[pname] = rerr
                    layer_fp.set_submodule_by_name(pname, packed_m.to(device))
                    if train_m is not None:
                        trainable_map[pname] = train_m
                del H_op
                torch.cuda.empty_cache()

                # Capture REAL input to o_proj (using quantized q,k,v)
                x_o_cpu = torch.empty_like(h_in)
                with torch.no_grad():
                    for s in range(0, N, batch_size):
                        e = min(s + batch_size, N)
                        xb = x_op_cpu[s:e].to(device=device, dtype=dtype)
                        B, Ts, _ = xb.shape
                        attn = layer_fp.self_attn
                        q = attn.q_norm(attn.q_proj(xb).view(B, Ts, attn.num_heads, attn.head_dim)).transpose(1, 2)
                        k = attn.k_norm(attn.k_proj(xb).view(B, Ts, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
                        v = attn.v_proj(xb).view(B, Ts, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                        cos, sin = rope_base[layer_fp.layer_type]
                        from src.voltron_model import apply_rope, make_causal_attn_mask
                        q, k = apply_rope(q, k, cos.expand(B, -1, -1), sin.expand(B, -1, -1))
                        k_rep = k[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, Ts, attn.head_dim).reshape(B, attn.num_heads, Ts, attn.head_dim)
                        v_rep = v[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, Ts, attn.head_dim).reshape(B, attn.num_heads, Ts, attn.head_dim)
                        amask = make_causal_attn_mask(Ts, Ts, attn.sliding_window, device, q.dtype)
                        ao = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask, scale=attn.scaling)
                        ao = ao.transpose(1, 2).contiguous()
                        gate = torch.sigmoid(attn.gate_proj(xb)).unsqueeze(-1)
                        x_o_cpu[s:e] = (ao * gate).reshape(B, Ts, -1).cpu()

                H_o = _accumulate_hessian(x_o_cpu, o_hadamard, None, device) if qcfg.mode == "gptq" else None
                total_quant_weights += layer_fp.self_attn.o_proj.weight.numel()
                packed_o, train_o, rerr_o = _quantize_single_linear(
                    layer_fp.self_attn.o_proj.weight.data, H_o, qcfg, o_hadamard, device
                )
                sub_errs["self_attn.o_proj"] = rerr_o
                layer_fp.set_submodule_by_name("self_attn.o_proj", packed_o.to(device))
                if train_o is not None:
                    trainable_map["self_attn.o_proj"] = train_o
                del H_o, x_o_cpu
                torch.cuda.empty_cache()
            else:
                # ShortConv layer
                total_quant_weights += layer_fp.conv.in_proj.weight.numel()
                packed_in, train_in, rerr_in = _quantize_single_linear(
                    layer_fp.conv.in_proj.weight.data, H_op, qcfg, qcfg.hadamard_block, device
                )
                sub_errs["conv.in_proj"] = rerr_in
                layer_fp.set_submodule_by_name("conv.in_proj", packed_in.to(device))
                if train_in is not None:
                    trainable_map["conv.in_proj"] = train_in
                del H_op
                torch.cuda.empty_cache()

                # Capture REAL input to conv.out_proj
                x_cout_cpu = torch.empty_like(h_in)
                with torch.no_grad():
                    conv_blk = layer_fp.conv
                    for s in range(0, N, batch_size):
                        e = min(s + batch_size, N)
                        xb = x_op_cpu[s:e].to(device=device, dtype=dtype)
                        B, Ts, D = xb.shape
                        BCx = conv_blk.in_proj(xb).transpose(-1, -2)
                        b_g, c_g, xv = BCx.chunk(3, dim=-2)
                        bx = b_g * xv
                        co = F.conv1d(
                            bx.to(conv_blk.conv.weight.dtype),
                            conv_blk.conv.weight,
                            conv_blk.conv.bias,
                            padding=conv_blk.kernel_size - 1,
                            groups=D,
                        )[:, :, :Ts].to(bx.dtype)
                        x_cout_cpu[s:e] = (c_g * co).transpose(-1, -2).contiguous().cpu()

                H_co = _accumulate_hessian(x_cout_cpu, qcfg.hadamard_block, None, device) if qcfg.mode == "gptq" else None
                total_quant_weights += layer_fp.conv.out_proj.weight.numel()
                packed_co, train_co, rerr_co = _quantize_single_linear(
                    layer_fp.conv.out_proj.weight.data, H_co, qcfg, qcfg.hadamard_block, device
                )
                sub_errs["conv.out_proj"] = rerr_co
                layer_fp.set_submodule_by_name("conv.out_proj", packed_co.to(device))
                if train_co is not None:
                    trainable_map["conv.out_proj"] = train_co
                del H_co, x_cout_cpu
                torch.cuda.empty_cache()

            del x_op_cpu

            # 4. Compute mid-layer hidden state h_mid and FFN input x_ffn
            x_ffn_cpu = torch.empty_like(h_in)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_in[s:e].to(device=device, dtype=dtype)
                    xop = layer_fp.operator_norm(xb)
                    if layer_fp.is_attn:
                        c, si = rope_base[layer_fp.layer_type]
                        oo = layer_fp.self_attn(xop, c.expand(e - s, -1, -1), si.expand(e - s, -1, -1))
                    else:
                        oo = layer_fp.conv(xop)
                    if layer_fp.use_sandwich_norm:
                        oo = layer_fp.post_operator_norm(oo)
                    hmid = xb + oo
                    x_ffn_cpu[s:e] = layer_fp.ffn_norm(hmid).cpu()

            H_ffn = _accumulate_hessian(x_ffn_cpu, qcfg.hadamard_block, None, device) if qcfg.mode == "gptq" else None
            for pname in ("feed_forward.w1", "feed_forward.w3"):
                mod = getattr(layer_fp.feed_forward, pname.split(".")[1])
                total_quant_weights += mod.weight.numel()
                packed_m, train_m, rerr = _quantize_single_linear(
                    mod.weight.data, H_ffn, qcfg, qcfg.hadamard_block, device
                )
                sub_errs[pname] = rerr
                layer_fp.set_submodule_by_name(pname, packed_m.to(device))
                if train_m is not None:
                    trainable_map[pname] = train_m
            del H_ffn
            torch.cuda.empty_cache()

            # Capture REAL intermediate activation z = silu(w1(x_ffn)) * w3(x_ffn) for w2
            z_ffn_cpu = torch.empty((N, T, cfg.intermediate_size), dtype=dtype)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xf = x_ffn_cpu[s:e].to(device=device, dtype=dtype)
                    z = F.silu(layer_fp.feed_forward.w1(xf)) * layer_fp.feed_forward.w3(xf)
                    z_ffn_cpu[s:e] = z.cpu()
            del x_ffn_cpu

            H_w2 = _accumulate_hessian(z_ffn_cpu, qcfg.hadamard_block, None, device, chunk_seqs=4) if qcfg.mode == "gptq" else None
            total_quant_weights += layer_fp.feed_forward.w2.weight.numel()
            packed_w2, train_w2, rerr_w2 = _quantize_single_linear(
                layer_fp.feed_forward.w2.weight.data, H_w2, qcfg, qcfg.hadamard_block, device
            )
            sub_errs["feed_forward.w2"] = rerr_w2
            layer_fp.set_submodule_by_name("feed_forward.w2", packed_w2.to(device))
            if train_w2 is not None:
                trainable_map["feed_forward.w2"] = train_w2
            del H_w2, z_ffn_cpu
            torch.cuda.empty_cache()

            # 5. Optional end-to-end block refinement (STE scales + flips + post-norms)
            refine_before = None
            refine_after = None
            if qcfg.block_refine_steps > 0 and trainable_map:
                for pname, tmod in trainable_map.items():
                    layer_fp.set_submodule_by_name(pname, tmod.to(device))
                refine_before, refine_after = _refine_layer_block(
                    layer_fp,
                    x_in_cpu=h_in,
                    y_ref_cpu=y_ref_next,
                    cfg=cfg,
                    device=device,
                    steps=qcfg.block_refine_steps,
                    lr=qcfg.block_refine_lr,
                    batch_size=2,
                )
                for pname, tmod in trainable_map.items():
                    layer_fp.set_submodule_by_name(pname, tmod.to_packed().to(device))
                del trainable_map
                torch.cuda.empty_cache()

            # 6. Propagate quantized layer output h_cur -> next layer and measure layer rel MSE vs y_ref_next
            h_cur_next = torch.empty_like(h_cur)
            sq_err = 0.0
            sq_ref = 0.0
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_in[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                    yq = layer_fp(xb, rope_cache=rope)
                    h_cur_next[s:e] = yq.cpu()
                    yr = y_ref_next[s:e].to(device=device, dtype=torch.float32)
                    sq_err += (yq.float() - yr).pow(2).sum().item()
                    sq_ref += yr.pow(2).sum().item()

            layer_rel_rmse = math.sqrt(sq_err / max(sq_ref, 1e-12))
            pbar.set_postfix(
                type="attn" if layer_fp.is_attn else "conv",
                rel_rmse=f"{layer_rel_rmse:.4f}",
                w2_err=f"{sub_errs['feed_forward.w2']:.4f}",
            )

            # Tally exact packed bytes for this layer (count leaf PackedTernaryLinear only to avoid double-counting)
            lyr_bytes = 0
            for m in layer_fp.modules():
                if isinstance(m, PackedTernaryLinear):
                    lyr_bytes += m.memory_bytes()
                elif isinstance(m, DualStagePackedTernaryLinear) and m.block_Q is not None:
                    lyr_bytes += m.block_Q.numel() * m.block_Q.element_size()
            # Add remaining BF16 tiny params (norms, gate_proj, conv.weight)
            for p in layer_fp.parameters():
                lyr_bytes += p.numel() * p.element_size()
                total_layer_params += p.numel()
            total_packed_bytes += lyr_bytes

            layer_stats.append(
                {
                    "layer": lidx,
                    "type": layer_fp.layer_type,
                    "layer_rel_rmse": layer_rel_rmse,
                    "refine_before": refine_before,
                    "refine_after": refine_after,
                    "sub_errs": sub_errs,
                }
            )

            # Move finished packed layer to CPU (~18 MB!) and advance streams
            quant_layers.append(layer_fp.to("cpu"))
            h_ref = y_ref_next
            h_cur = h_cur_next
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        sf_reader.close()

    total_params_24 = total_quant_weights + total_layer_params
    eff_bpw = (total_packed_bytes * 8.0) / max(total_params_24, 1)
    elapsed_s = time.perf_counter() - t0
    stats = {
        "name": qcfg.name,
        "quant_elapsed_s": elapsed_s,
        "layers_vram_mb": total_packed_bytes / (1024 ** 2),
        "effective_bpw_layers": eff_bpw,
        "quantized_weights_count": total_quant_weights,
        "mean_layer_rel_rmse": sum(x["layer_rel_rmse"] for x in layer_stats) / len(layer_stats),
        "final_layer_rel_rmse": layer_stats[-1]["layer_rel_rmse"],
        "layer_stats": layer_stats,
    }
    return quant_layers, stats
