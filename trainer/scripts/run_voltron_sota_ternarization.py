"""Task T-de8479495cbb: SOTA Zero-Loss Ternarization of clean Voltron 1.1 Mini (Akahsizrr/voltron-1.1-mini BF16).

Runs three progressively stronger ternarization methods on the identical 128x512 disjoint calibration
split + 16x256 validation split and evaluates each on held-out WikiText-2 test (PPL/KL/Top-1) and the
24-task verifiable capability suite (temp=0) + NVML GPU energy (mJ/tok):

  1. T1_PT2LLM_1trit_H2048_GPTAQ_AGA:
     Strict 1-trit (q in {-1,0,+1}, g128) + full H_2048 + SpinQuant R2=H_128 + PT2-LLM ITF
     + GPTAQ asymmetric calibration (arXiv:2504.02692v2) + Global-Row AGA (arXiv:2510.03267).
  2. M6_2trit_H2048_GPTAQ_AGA:
     Balanced base-3 2-trit (3*q1+q2, q1,q2 in {-1,0,+1}, g128) + full H_2048 + SpinQuant R2=H_128
     + GPTAQ asymmetric calibration + Global-Row AGA (zero training, analytical).
  3. M6_BlockRec (M6 + EfficientQAT-lite Block-AP):
     Same frozen discrete 2-trit integers (q1, q2) from M6 + block-wise continuous scale/norm
     reconstruction against clean BF16 layer outputs with disjoint validation early stopping.

Saves checkpoints and JSON summaries after each completed method (resumable), records per-layer
error profiles for Phase 2 QAT targeting, and writes rows to `voltron-clean-v2-campaign`.
"""
from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.eval_suite import get_expanded_capability_tasks
from src.rotations_ternary import (
    PackedTernaryLinear,
    absorb_r2_into_lfm3_attention,
    apply_block_hadamard,
    get_hadamard,
)
from src.sota_ternarization import (
    absorb_smooth_into_norm_and_linears,
    blockwise_reconstruct_layer,
    compute_smooth_scales,
    gptaq_balanced_2trit_quantize,
    pt2_llm_gptaq_1trit_quantize,
)
from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    apply_rope,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
    make_causal_attn_mask,
)


def _summarize_24(records: list[dict], extra: dict) -> dict:
    math_r = [r for r in records if r["category"] == "math"]
    code_r = [r for r in records if r["category"] == "code"]
    other_r = [r for r in records if r["category"] not in ("math", "code")]
    orig16 = records[:16]
    out = {
        "n_passed_24": sum(r["passed"] for r in records),
        "n_total_24": len(records),
        "cap24_total_pct": 100.0 * sum(r["passed"] for r in records) / max(len(records), 1),
        "cap16_total_pct": 100.0 * sum(r["passed"] for r in orig16) / max(len(orig16), 1),
        "n_passed_16": sum(r["passed"] for r in orig16),
        "cap24_math_pct": 100.0 * sum(r["passed"] for r in math_r) / max(len(math_r), 1),
        "cap24_code_pct": 100.0 * sum(r["passed"] for r in code_r) / max(len(code_r), 1),
        "cap24_logic_fmt_pct": 100.0 * sum(r["passed"] for r in other_r) / max(len(other_r), 1),
        "details": records,
    }
    out.update(extra)
    return out


@torch.no_grad()
def _stream_accum_hg(
    n_seqs: int,
    batch_size: int,
    in_dim: int,
    hadamard_block: int,
    device: torch.device,
    pair_fn,
    need_g: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Accumulate H = (2/M) X_cur_rot^T X_cur_rot and optionally G = (2/M) (X_ref_rot - X_cur_rot)^T X_cur_rot.

    For large dimensions (in_dim > 4096, e.g. w2=7680), accumulates H/G on CPU (16 cores, 15.6 GB RAM)
    so GPU VRAM never allocates 225+ MiB matrices and stays < 400 MB peak on RTX 3050 4 GB.
    """
    accum_dev = torch.device("cpu") if in_dim > 4096 else device
    H = torch.zeros(in_dim, in_dim, device=accum_dev, dtype=torch.float32)
    G = torch.zeros(in_dim, in_dim, device=accum_dev, dtype=torch.float32) if need_g else None
    n_tot = 0
    for s in range(0, n_seqs, batch_size):
        e = min(s + batch_size, n_seqs)
        xc, xr = pair_fn(s, e)
        xc_f = xc.reshape(-1, in_dim).float()
        if hadamard_block > 0:
            xc_f = apply_block_hadamard(xc_f, hadamard_block)
        xc_a = xc_f.to(accum_dev)
        H.addmm_(xc_a.T, xc_a)
        if need_g:
            xr_f = xr.reshape(-1, in_dim).float()
            if hadamard_block > 0:
                xr_f = apply_block_hadamard(xr_f, hadamard_block)
            xr_f.sub_(xc_f)
            G.addmm_(xr_f.to(accum_dev).T, xc_a)
            del xr_f
        n_tot += xc_f.shape[0]
        del xc, xr, xc_f, xc_a
    scale = 2.0 / max(n_tot, 1)
    H.mul_(scale)
    if G is not None:
        G.mul_(scale)
    return H, G


def _attn_o_input(layer: Lfm3Layer, x_op: torch.Tensor, rope_base: dict, device: torch.device) -> torch.Tensor:
    attn = layer.self_attn
    B, Ts, _ = x_op.shape
    q = attn.q_norm(attn.q_proj(x_op).view(B, Ts, attn.num_heads, attn.head_dim)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x_op).view(B, Ts, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
    v = attn.v_proj(x_op).view(B, Ts, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
    cos, sin = rope_base[layer.layer_type]
    q, k = apply_rope(q, k, cos.expand(B, -1, -1), sin.expand(B, -1, -1))
    k_rep = k[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, Ts, attn.head_dim).reshape(B, attn.num_heads, Ts, attn.head_dim)
    v_rep = v[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, Ts, attn.head_dim).reshape(B, attn.num_heads, Ts, attn.head_dim)
    amask = make_causal_attn_mask(Ts, Ts, attn.sliding_window, device, q.dtype)
    ao = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask, scale=attn.scaling)
    ao = ao.transpose(1, 2).contiguous()
    gate = torch.sigmoid(attn.gate_proj(x_op)).unsqueeze(-1)
    return (ao * gate).reshape(B, Ts, -1)


def _conv_out_input(layer: Lfm3Layer, x_op: torch.Tensor) -> torch.Tensor:
    conv_blk = layer.conv
    B, Ts, D = x_op.shape
    BCx = conv_blk.in_proj(x_op).transpose(-1, -2)
    b_g, c_g, xv = BCx.chunk(3, dim=-2)
    bx = b_g * xv
    co = F.conv1d(
        bx.to(conv_blk.conv.weight.dtype),
        conv_blk.conv.weight,
        conv_blk.conv.bias,
        padding=conv_blk.kernel_size - 1,
        groups=D,
    )[:, :, :Ts].to(bx.dtype)
    return (c_g * co).transpose(-1, -2).contiguous()


def _ffn_w2_input(layer: Lfm3Layer, h_after_op: torch.Tensor) -> torch.Tensor:
    xf = layer.ffn_norm(h_after_op)
    return F.silu(layer.feed_forward.w1(xf)) * layer.feed_forward.w3(xf)


def _op_residual(layer: Lfm3Layer, h_in: torch.Tensor, rope_base: dict, device: torch.device) -> torch.Tensor:
    x_op = layer.operator_norm(h_in)
    if layer.is_attn:
        o_in = _attn_o_input(layer, x_op, rope_base, device)
        return h_in + layer.self_attn.o_proj(o_in)
    else:
        c_in = _conv_out_input(layer, x_op)
        return h_in + layer.conv.out_proj(c_in)


def quantize_voltron_sota(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    calib_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    device: torch.device,
    mode: str = "2trit",  # "1trit" or "2trit"
    hadamard_block: int = 2048,
    group_size: int = 128,
    asym_alpha: float = 0.25,
    use_aga: bool = True,
    use_smooth: bool = False,
    use_block_rec: bool = False,
    block_rec_epochs: int = 3,
    batch_size: int = 2,
) -> tuple[list[Lfm3Layer], dict]:
    """Streaming layer-by-layer SOTA ternarization with GPTAQ + Global-Row AGA + optional Block-AP."""
    t0 = time.perf_counter()
    N, T = calib_tokens.shape
    Nv, Tv = val_tokens.shape
    dtype = torch.bfloat16

    with NoMmapSafetensorsReader(sf_path) as sf:
        emb_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
    h_ref = F.embedding(calib_tokens, emb_w).contiguous()
    h_cur = h_ref.clone()
    h_val_ref = F.embedding(val_tokens, emb_w).contiguous()
    h_val_cur = h_val_ref.clone()
    del emb_w
    gc.collect()

    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {
        lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype)
        for lt in ("full_attention", "sliding_attention")
    }
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {
        lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype)
        for lt in ("full_attention", "sliding_attention")
    }

    quant_layers: list[Lfm3Layer] = []
    layer_stats = []
    total_packed_bytes = 0
    total_quant_weights = 0
    total_small_params = 0

    def _q_lin(W_bf16: torch.Tensor, H: torch.Tensor, G: Optional[torch.Tensor], hblk: int):
        # Run GPTAQ + AGA on 16-core CPU (15.6 GB RAM) so GPU VRAM stays < 350 MB under Windows WDDM!
        qdev = torch.device("cpu")
        W_rot = W_bf16.to(device=qdev, dtype=torch.float32)
        H_c = H.to(device=qdev, dtype=torch.float32)
        # Apply GPTAQ asymmetric term only when matrix is well-conditioned (in_dim <= 4096)
        eff_asym = asym_alpha if (G is not None and W_rot.shape[1] <= 4096) else 0.0
        G_c = G.to(device=qdev, dtype=torch.float32) if (G is not None and eff_asym > 0.0) else None
        if hblk > 0:
            W_rot = apply_block_hadamard(W_rot, hblk)
        if mode == "2trit":
            _, q1, q2, alpha, rerr = gptaq_balanced_2trit_quantize(
                W_rot,
                H_c,
                G=G_c,
                group_size=group_size,
                block_size=128,
                percdamp=0.01 if W_rot.shape[1] <= 4096 else 0.05,
                asym_alpha=eff_asym,
                use_aga=use_aga,
                aga_ridge=1e-3,
            )
            mod = BalancedTernary2TritLinear(q1, q2, alpha, group_size=group_size, hadamard_block=hblk)
            del W_rot, H_c, G_c, q1, q2, alpha
            return mod, rerr
        else:
            _, q, alpha, rerr = pt2_llm_gptaq_1trit_quantize(
                W_rot,
                H_c,
                G=G_c,
                group_size=group_size,
                block_size=128,
                percdamp=0.01 if W_rot.shape[1] <= 4096 else 0.05,
                asym_alpha=eff_asym,
                use_aga=use_aga,
                aga_ridge=1e-3,
            )
            mod = PackedTernaryLinear(q, alpha, group_size=group_size, hadamard_block=hblk)
            del W_rot, H_c, G_c, q, alpha
            return mod, rerr

    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        desc = f"SOTA-{mode}(H{hadamard_block},AQ={asym_alpha},BR={int(use_block_rec)})"
        pbar = tqdm(range(cfg.num_hidden_layers), desc=desc)
        for lidx in pbar:
            layer_ref = load_layer_from_safetensors(sf_reader, cfg, lidx, device=device, dtype=dtype)
            layer_cur = load_layer_from_safetensors(sf_reader, cfg, lidx, device=device, dtype=dtype)

            # Apply exact SpinQuant R2 = H_128 absorption to BOTH ref and cur (exact no-op on attention)
            o_had = hadamard_block
            if layer_cur.is_attn:
                R2 = get_hadamard(cfg.head_dim, device=device, dtype=torch.float32)
                for lyr in (layer_ref, layer_cur):
                    wv_n, wo_n = absorb_r2_into_lfm3_attention(
                        lyr.self_attn.v_proj.weight.data,
                        lyr.self_attn.o_proj.weight.data,
                        R2,
                        num_heads=cfg.num_attention_heads,
                        num_kv_heads=cfg.num_key_value_heads,
                        head_dim=cfg.head_dim,
                    )
                    lyr.self_attn.v_proj.weight.data.copy_(wv_n)
                    lyr.self_attn.o_proj.weight.data.copy_(wo_n)
                o_had = 0

            # Compute clean BF16 reference outputs for calib and val
            y_ref_next = torch.empty_like(h_ref)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_ref[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_tr.items()}
                    y_ref_next[s:e] = layer_ref(xb, rope_cache=rope).cpu()

            y_val_ref_next = torch.empty_like(h_val_ref)
            with torch.no_grad():
                for s in range(0, Nv, batch_size):
                    e = min(s + batch_size, Nv)
                    xb = h_val_ref[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_va.items()}
                    y_val_ref_next[s:e] = layer_ref(xb, rope_cache=rope).cpu()

            sub_errs: dict[str, float] = {}

            # 1) Optional AWQ/SmoothQuant absorption into operator_norm
            if use_smooth:
                x_op_sq = torch.zeros(cfg.hidden_size, device=device, dtype=torch.float64)
                n_op_toks = 0
                with torch.no_grad():
                    for s in range(0, N, batch_size):
                        e = min(s + batch_size, N)
                        xtmp = layer_ref.operator_norm(h_ref[s:e].to(device=device, dtype=dtype)).float()
                        x_op_sq.add_(xtmp.pow(2).sum(dim=(0, 1)).double())
                        n_op_toks += xtmp.shape[0] * xtmp.shape[1]
                x_op_rms = (x_op_sq / max(n_op_toks, 1)).sqrt().float()
                if layer_cur.is_attn:
                    op_lins_ref = [layer_ref.self_attn.q_proj, layer_ref.self_attn.k_proj, layer_ref.self_attn.v_proj, layer_ref.self_attn.gate_proj]
                    op_lins_cur = [layer_cur.self_attn.q_proj, layer_cur.self_attn.k_proj, layer_cur.self_attn.v_proj, layer_cur.self_attn.gate_proj]
                else:
                    op_lins_ref = [layer_ref.conv.in_proj]
                    op_lins_cur = [layer_cur.conv.in_proj]
                s_op = compute_smooth_scales(x_op_rms, [m.weight.data for m in op_lins_cur], beta=0.5)
                absorb_smooth_into_norm_and_linears(layer_ref.operator_norm, op_lins_ref, s_op)
                absorb_smooth_into_norm_and_linears(layer_cur.operator_norm, op_lins_cur, s_op)

            # Operator norm input -> H_op, G_op
            H_op, G_op = _stream_accum_hg(
                N,
                batch_size,
                cfg.hidden_size,
                hadamard_block,
                device,
                lambda s, e: (
                    layer_cur.operator_norm(h_cur[s:e].to(device=device, dtype=dtype)),
                    layer_ref.operator_norm(h_ref[s:e].to(device=device, dtype=dtype)),
                ),
            )

            if layer_cur.is_attn:
                for pname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    w = getattr(layer_cur.self_attn, pname.split(".")[1]).weight.data
                    total_quant_weights += w.numel()
                    m, err = _q_lin(w, H_op, G_op, hadamard_block)
                    sub_errs[pname] = err
                    layer_cur.set_submodule_by_name(pname, m.to(device))
                del H_op, G_op
                torch.cuda.empty_cache()

                # o_proj input (captures exact upstream + q/k/v drift!)
                H_o, G_o = _stream_accum_hg(
                    N,
                    batch_size,
                    cfg.hidden_size,
                    o_had,
                    device,
                    lambda s, e: (
                        _attn_o_input(layer_cur, layer_cur.operator_norm(h_cur[s:e].to(device=device, dtype=dtype)), rope_tr, device),
                        _attn_o_input(layer_ref, layer_ref.operator_norm(h_ref[s:e].to(device=device, dtype=dtype)), rope_tr, device),
                    ),
                )
                total_quant_weights += layer_cur.self_attn.o_proj.weight.numel()
                m_o, err_o = _q_lin(layer_cur.self_attn.o_proj.weight.data, H_o, G_o, o_had)
                sub_errs["self_attn.o_proj"] = err_o
                layer_cur.set_submodule_by_name("self_attn.o_proj", m_o.to(device))
                del H_o, G_o
                torch.cuda.empty_cache()
            else:
                total_quant_weights += layer_cur.conv.in_proj.weight.numel()
                m_in, err_in = _q_lin(layer_cur.conv.in_proj.weight.data, H_op, G_op, hadamard_block)
                sub_errs["conv.in_proj"] = err_in
                layer_cur.set_submodule_by_name("conv.in_proj", m_in.to(device))
                del H_op, G_op
                torch.cuda.empty_cache()

                H_co, G_co = _stream_accum_hg(
                    N,
                    batch_size,
                    cfg.hidden_size,
                    hadamard_block,
                    device,
                    lambda s, e: (
                        _conv_out_input(layer_cur, layer_cur.operator_norm(h_cur[s:e].to(device=device, dtype=dtype))),
                        _conv_out_input(layer_ref, layer_ref.operator_norm(h_ref[s:e].to(device=device, dtype=dtype))),
                    ),
                )
                total_quant_weights += layer_cur.conv.out_proj.weight.numel()
                m_co, err_co = _q_lin(layer_cur.conv.out_proj.weight.data, H_co, G_co, hadamard_block)
                sub_errs["conv.out_proj"] = err_co
                layer_cur.set_submodule_by_name("conv.out_proj", m_co.to(device))
                del H_co, G_co
                torch.cuda.empty_cache()

            # 2) Post-operator residual -> optional SmoothQuant absorption into ffn_norm -> FFN w1, w3
            h_mid_cur = torch.empty_like(h_cur)
            h_mid_ref = torch.empty_like(h_ref)
            x_ffn_sq = torch.zeros(cfg.hidden_size, device=device, dtype=torch.float64)
            n_ffn_toks = 0
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    mc = _op_residual(layer_cur, h_cur[s:e].to(device=device, dtype=dtype), rope_tr, device)
                    mr = _op_residual(layer_ref, h_ref[s:e].to(device=device, dtype=dtype), rope_tr, device)
                    h_mid_cur[s:e] = mc.cpu()
                    h_mid_ref[s:e] = mr.cpu()
                    if use_smooth:
                        xf = layer_ref.ffn_norm(mr).float()
                        x_ffn_sq.add_(xf.pow(2).sum(dim=(0, 1)).double())
                        n_ffn_toks += xf.shape[0] * xf.shape[1]
            if use_smooth:
                x_ffn_rms = (x_ffn_sq / max(n_ffn_toks, 1)).sqrt().float()
                s_ffn = compute_smooth_scales(x_ffn_rms, [layer_cur.feed_forward.w1.weight.data, layer_cur.feed_forward.w3.weight.data], beta=0.5)
                absorb_smooth_into_norm_and_linears(layer_ref.ffn_norm, [layer_ref.feed_forward.w1, layer_ref.feed_forward.w3], s_ffn)
                absorb_smooth_into_norm_and_linears(layer_cur.ffn_norm, [layer_cur.feed_forward.w1, layer_cur.feed_forward.w3], s_ffn)

            H_ffn, G_ffn = _stream_accum_hg(
                N,
                batch_size,
                cfg.hidden_size,
                hadamard_block,
                device,
                lambda s, e: (
                    layer_cur.ffn_norm(h_mid_cur[s:e].to(device=device, dtype=dtype)),
                    layer_ref.ffn_norm(h_mid_ref[s:e].to(device=device, dtype=dtype)),
                ),
            )
            for pname in ("feed_forward.w1", "feed_forward.w3"):
                w = getattr(layer_cur.feed_forward, pname.split(".")[1]).weight.data
                total_quant_weights += w.numel()
                m, err = _q_lin(w, H_ffn, G_ffn, hadamard_block)
                sub_errs[pname] = err
                layer_cur.set_submodule_by_name(pname, m.to(device))
            del H_ffn, G_ffn
            torch.cuda.empty_cache()

            # 3) FFN w2 (in_dim = 7680 -> accumulated & solved on 16-core CPU, zero GPU OOM!)
            w2_in = layer_cur.feed_forward.w2.weight.shape[1]
            w2_had = hadamard_block if (hadamard_block > 0 and w2_in % hadamard_block == 0) else 512
            H_w2, G_w2 = _stream_accum_hg(
                N,
                1,
                w2_in,
                w2_had,
                device,
                lambda s, e: (
                    _ffn_w2_input(layer_cur, h_mid_cur[s:e].to(device=device, dtype=dtype)),
                    _ffn_w2_input(layer_ref, h_mid_ref[s:e].to(device=device, dtype=dtype)),
                ),
                need_g=(asym_alpha > 0.0),
            )
            del layer_ref
            torch.cuda.empty_cache()
            total_quant_weights += layer_cur.feed_forward.w2.weight.numel()
            m_w2, err_w2 = _q_lin(layer_cur.feed_forward.w2.weight.data, H_w2, G_w2, w2_had)
            sub_errs["feed_forward.w2"] = err_w2
            layer_cur.set_submodule_by_name("feed_forward.w2", m_w2.to(device))
            del H_w2, G_w2, h_mid_cur, h_mid_ref
            torch.cuda.empty_cache()

            # Optional EfficientQAT-lite Block-wise Reconstruction (frozen trits, trainable scales + aux norms)
            br_stats = None
            if use_block_rec and mode == "2trit":
                n_br = min(32, h_cur.shape[0])
                br_stats = blockwise_reconstruct_layer(
                    layer_cur,
                    h_cur[:n_br],
                    y_ref_next[:n_br],
                    h_val_cur,
                    y_val_ref_next,
                    rope_tr,
                    rope_va,
                    device=device,
                    epochs=block_rec_epochs,
                    batch_size=batch_size,
                    lr_alpha=2e-3,
                    lr_aux=5e-4,
                    dtype=dtype,
                )

            # Propagate h_cur and h_val_cur forward through finalized layer_cur
            y_cur_next = torch.empty_like(h_cur)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_cur[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_tr.items()}
                    y_cur_next[s:e] = layer_cur(xb, rope_cache=rope).cpu()

            y_val_cur_next = torch.empty_like(h_val_cur)
            with torch.no_grad():
                for s in range(0, Nv, batch_size):
                    e = min(s + batch_size, Nv)
                    xb = h_val_cur[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_va.items()}
                    y_val_cur_next[s:e] = layer_cur(xb, rope_cache=rope).cpu()

            rel_calib = float(
                ((y_cur_next.float() - y_ref_next.float()).norm() / y_ref_next.float().norm().clamp(min=1e-8)).item()
            )
            rel_val = float(
                ((y_val_cur_next.float() - y_val_ref_next.float()).norm() / y_val_ref_next.float().norm().clamp(min=1e-8)).item()
            )

            # Byte accounting
            for mod in layer_cur.modules():
                if isinstance(mod, (BalancedTernary2TritLinear, PackedTernaryLinear)):
                    total_packed_bytes += mod.memory_bytes()
            for pname, p in layer_cur.named_parameters():
                total_small_params += p.numel() * p.element_size()

            st = {
                "layer": lidx,
                "type": layer_cur.layer_type,
                "calib_rel_rmse": rel_calib,
                "val_rel_rmse": rel_val,
                "sub_errs": sub_errs,
            }
            if br_stats is not None:
                st["block_rec"] = br_stats
            layer_stats.append(st)
            pbar.set_postfix(val_err=f"{rel_val:.3f}", w3=f"{sub_errs['feed_forward.w3']:.3f}")

            layer_cur.to("cpu")
            quant_layers.append(layer_cur)
            h_ref, h_cur = y_ref_next, y_cur_next
            h_val_ref, h_val_cur = y_val_ref_next, y_val_cur_next
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        sf_reader.close()

    elapsed = time.perf_counter() - t0
    stats = {
        "mode": mode,
        "hadamard_block": hadamard_block,
        "group_size": group_size,
        "asym_alpha": asym_alpha,
        "use_aga": use_aga,
        "use_block_rec": use_block_rec,
        "quant_elapsed_s": elapsed,
        "layers_vram_mb": (total_packed_bytes + total_small_params) / (1024.0 ** 2),
        "quantized_weights_count": total_quant_weights,
        "mean_val_rel_rmse": sum(s["val_rel_rmse"] for s in layer_stats) / len(layer_stats),
        "final_val_rel_rmse": layer_stats[-1]["val_rel_rmse"],
        "layer_stats": layer_stats,
    }
    return quant_layers, stats


def _save_packed_checkpoint(layers: list[Lfm3Layer], stats: dict, path: str) -> None:
    sd_all = {f"layers.{i}": {k: v.detach().cpu() for k, v in lyr.state_dict().items()} for i, lyr in enumerate(layers)}
    torch.save({"stats": stats, "state_dict": sd_all, "hadamard_block": stats["hadamard_block"]}, path)


async def _evaluate_and_save(
    name: str,
    stage: str,
    trits: int,
    layers: list[Lfm3Layer],
    qstats: dict,
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tok,
    val_tokens: torch.Tensor,
    eval_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    h_eval_bf16: torch.Tensor,
    tasks24,
    device: torch.device,
    ckpt_path: str | None = None,
) -> dict:
    # 1. Held-out WikiText-2 test & val PPL/KL/Top-1
    h_val, _, _ = compute_eval_hidden_streaming(
        val_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, desc=f"{name} Val"
    )
    val_ppl = evaluate_ppl_kl_from_hidden(h_val, val_tokens, sf_path, cfg, device, ref_h_final_cpu=h_val_bf16)
    for lyr in layers:
        lyr.to("cpu")

    h_eval, prefill_s, prefill_j = compute_eval_hidden_streaming(
        eval_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, desc=f"{name} Test"
    )
    test_ppl = evaluate_ppl_kl_from_hidden(h_eval, eval_tokens, sf_path, cfg, device, ref_h_final_cpu=h_eval_bf16)
    for lyr in layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    if ckpt_path is not None and trits == 2:
        _save_packed_checkpoint(layers, qstats, ckpt_path)

    # 2. All 24 verifiable tasks (temp=0) + real NVML GPU energy
    runner = HybridResidentRunner(
        cfg, sf_path, layers, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    cap_raw = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{name} 24-tasks")
    runner.cleanup()
    gc.collect()
    torch.cuda.empty_cache()

    size_gb = (os.path.getsize(ckpt_path) / 1e9) if (ckpt_path and os.path.exists(ckpt_path)) else (qstats["layers_vram_mb"] / 1024.0)
    summary = _summarize_24(
        cap_raw["details"],
        {
            "name": name,
            "qstats": qstats,
            "ppl_test": test_ppl["ppl"],
            "ppl_val": val_ppl["ppl"],
            "kl_test": test_ppl["kl_vs_bf16"],
            "kl_val": val_ppl["kl_vs_bf16"],
            "top1_test_pct": test_ppl["top1_agree_pct"],
            "gen_mj_per_tok": cap_raw["gen_mj_per_tok"],
            "gen_tok_per_s": cap_raw["gen_tok_per_s"],
            "peak_vram_mb": cap_raw["peak_vram_mb"],
            "size_gb": size_gb,
        },
    )
    out_json = f"artifacts/res_{name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n>>> [{name}] test PPL={summary['ppl_test']:.2f} (val={summary['ppl_val']:.2f}) | "
          f"KL={summary['kl_test']:.4f} | Top1={summary['top1_test_pct']:.1f}% | "
          f"24-task={summary['n_passed_24']}/24 ({summary['cap24_total_pct']:.1f}%) | "
          f"16-orig={summary['n_passed_16']}/16 | {summary['gen_tok_per_s']:.2f} tok/s | "
          f"{summary['gen_mj_per_tok']:.0f} mJ/tok")

    # Record into shared runtime table
    tbl = qualia.table("voltron-clean-v2-campaign")
    await tbl.write(
        [
            {
                "method": name,
                "stage": stage,
                "trits": trits,
                "ppl_test": float(summary["ppl_test"]),
                "ppl_val": float(summary["ppl_val"]),
                "kl_test": float(summary["kl_test"]),
                "top1_test_pct": float(summary["top1_test_pct"]),
                "n_passed_24": int(summary["n_passed_24"]),
                "cap24_pct": float(summary["cap24_total_pct"]),
                "cap16_pct": float(summary["cap16_total_pct"]),
                "cap24_math_pct": float(summary["cap24_math_pct"]),
                "cap24_code_pct": float(summary["cap24_code_pct"]),
                "gen_mj_per_tok": float(summary["gen_mj_per_tok"]),
                "gen_tok_per_s": float(summary["gen_tok_per_s"]),
                "size_gb": float(summary["size_gb"]),
            }
        ],
        row_ids=[name],
    )
    return summary


def apply_blockrec_to_packed_model(
    layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    calib_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    device: torch.device,
    epochs: int = 2,
    batch_size: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Lfm3Layer], dict]:
    """Run EfficientQAT-lite block-wise scale/norm reconstruction layer-by-layer directly on top of
    an already-quantized M6 checkpoint (keeps discrete trits q1, q2 100% frozen; ~4 min on RTX 3050).
    """
    import copy
    t0 = time.perf_counter()
    br_layers = copy.deepcopy(layers)
    N, T = calib_tokens.shape
    Nv, Tv = val_tokens.shape

    with NoMmapSafetensorsReader(sf_path) as sf:
        emb_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
    h_ref = F.embedding(calib_tokens, emb_w).contiguous()
    h_cur = h_ref.clone()
    h_val_ref = F.embedding(val_tokens, emb_w).contiguous()
    h_val_cur = h_val_ref.clone()
    del emb_w
    gc.collect()

    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}

    layer_stats = []
    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        pbar = tqdm(range(cfg.num_hidden_layers), desc="M6-BlockRec (frozen trits)")
        for lidx in pbar:
            layer_ref = load_layer_from_safetensors(sf_reader, cfg, lidx, device=device, dtype=dtype)
            y_ref_next = torch.empty_like(h_ref)
            y_val_ref_next = torch.empty_like(h_val_ref)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_tr.items()}
                    y_ref_next[s:e] = layer_ref(h_ref[s:e].to(device=device, dtype=dtype), rope_cache=rc).cpu()
                for s in range(0, Nv, batch_size):
                    e = min(s + batch_size, Nv)
                    rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_va.items()}
                    y_val_ref_next[s:e] = layer_ref(h_val_ref[s:e].to(device=device, dtype=dtype), rope_cache=rc).cpu()
            del layer_ref
            torch.cuda.empty_cache()

            lyr = br_layers[lidx]
            br_st = blockwise_reconstruct_layer(
                lyr,
                h_cur,
                y_ref_next,
                h_val_cur,
                y_val_ref_next,
                rope_tr,
                rope_va,
                device=device,
                epochs=epochs,
                batch_size=2,
                lr_alpha=8e-3,
                lr_aux=3e-4,
                dtype=dtype,
            )

            # Propagate updated layer output forward
            y_cur_next = torch.empty_like(h_cur)
            y_val_cur_next = torch.empty_like(h_val_cur)
            lyr.to(device)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_tr.items()}
                    y_cur_next[s:e] = lyr(h_cur[s:e].to(device=device, dtype=dtype), rope_cache=rc).cpu()
                for s in range(0, Nv, batch_size):
                    e = min(s + batch_size, Nv)
                    rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_va.items()}
                    y_val_cur_next[s:e] = lyr(h_val_cur[s:e].to(device=device, dtype=dtype), rope_cache=rc).cpu()
            lyr.to("cpu")

            layer_stats.append({"layer": lidx, "type": lyr.layer_type, **br_st})
            pbar.set_postfix(before=f"{br_st['val_rel_rmse_before']:.3f}", after=f"{br_st['val_rel_rmse_after']:.3f}")
            h_ref, h_cur = y_ref_next, y_cur_next
            h_val_ref, h_val_cur = y_val_ref_next, y_val_cur_next
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        sf_reader.close()

    total_bytes = sum(
        m.memory_bytes()
        for lyr in br_layers
        for m in lyr.modules()
        if isinstance(m, (BalancedTernary2TritLinear, PackedTernaryLinear))
    )
    return br_layers, {
        "mode": "2trit",
        "hadamard_block": 2048,
        "group_size": 32,
        "use_block_rec": True,
        "quant_elapsed_s": time.perf_counter() - t0,
        "layers_vram_mb": total_bytes / (1024.0 ** 2),
        "final_val_rel_rmse": layer_stats[-1]["val_rel_rmse_after"],
        "layer_stats": layer_stats,
    }


async def main():
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    tp = torch.load("artifacts/tokens_calib_v2_expanded.pt", weights_only=True)
    # 64 x 256 = 16,384 balanced calib tokens (48 wiki + 16 domain chat/code/math: >2.1x full rank over w2=7680!)
    full_calib = tp["calib_tokens"]
    calib_tokens = torch.cat([full_calib[:48, :256], full_calib[96:112, :256]], dim=0).contiguous()
    val_tokens, eval_tokens = tp["val_tokens"], tp["eval_tokens"]
    h_val_bf16 = torch.load("artifacts/bf16_val_hfinal.pt", weights_only=True)
    h_eval_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)
    tasks24 = get_expanded_capability_tasks()

    with open("artifacts/baseline_bf16_24tasks.json", "r", encoding="utf-8") as f:
        bf16_24 = json.load(f)
    bf16_pass = {r["task_id"]: r["passed"] for r in bf16_24["details"]}

    # 1. M6_2trit_H2048_g32_GPTAQ (winning causal config from 3-layer ablation)
    m6_name = "M6_2trit_H2048_g32_GPTAQ"
    m6_ckpt = "artifacts/voltron_m6_g32_packed.pt"
    m6_layers = None
    if not os.path.exists(f"artifacts/res_{m6_name}.json"):
        print(f"\n==================== Running {m6_name} ====================", flush=True)
        m6_layers, qstats = quantize_voltron_sota(
            cfg, sf_path, calib_tokens, val_tokens, device,
            mode="2trit", hadamard_block=2048, group_size=32, asym_alpha=0.15,
            use_aga=False, use_smooth=False, use_block_rec=False, batch_size=4,
        )
        summary = await _evaluate_and_save(
            m6_name, "ptq_sota_2trit", 2, m6_layers, qstats, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=m6_ckpt
        )
        lost = [r["task_id"] for r in summary["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
        gained = [r["task_id"] for r in summary["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
        print(f"  [{m6_name}] vs BF16 clean: lost={lost}, gained={gained}", flush=True)
    else:
        print(f"[Skip] {m6_name} already completed", flush=True)

    # 2. M6_BlockRec_logscale_g32 (fast ~4 min balanced Wiki+ChatML block-wise log-scale alignment on M6)
    br_name = "M6_BlockRec_logscale_g32"
    br_ckpt = "artifacts/voltron_m6_blockrec_logscale_g32_packed.pt"
    if not os.path.exists(f"artifacts/res_{br_name}.json"):
        print(f"\n==================== Running {br_name} ====================", flush=True)
        if m6_layers is None:
            from scripts.run_voltron_geometric_qat import load_sota_2trit_layers
            m6_layers, _ = load_sota_2trit_layers(m6_ckpt, cfg, torch.bfloat16)
        # Balanced 40 sequences: 24 WikiText-2 + 16 domain ChatML/code/math (prevents domain drift)
        br_calib = torch.cat([calib_tokens[:24], calib_tokens[48:64]], dim=0).contiguous()
        br_layers, br_stats = apply_blockrec_to_packed_model(
            m6_layers, cfg, sf_path, br_calib, val_tokens, device, epochs=2, batch_size=4
        )
        summary_br = await _evaluate_and_save(
            br_name, "ptq_sota_2trit_br", 2, br_layers, br_stats, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=br_ckpt
        )
        lost = [r["task_id"] for r in summary_br["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
        gained = [r["task_id"] for r in summary_br["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
        print(f"  [{br_name}] vs BF16 clean: lost={lost}, gained={gained}", flush=True)
        del br_layers
    if m6_layers is not None:
        del m6_layers
    gc.collect()
    torch.cuda.empty_cache()

    # 3. T1_PT2LLM_1trit_H2048_g32_GPTAQ (SOTA 2026 strict 1-trit PTQ control at matched g32)
    t1_name = "T1_PT2LLM_1trit_H2048_g32_GPTAQ"
    if not os.path.exists(f"artifacts/res_{t1_name}.json"):
        print(f"\n==================== Running {t1_name} ====================", flush=True)
        t1_layers, t1_stats = quantize_voltron_sota(
            cfg, sf_path, calib_tokens, val_tokens, device,
            mode="1trit", hadamard_block=2048, group_size=32, asym_alpha=0.15,
            use_aga=False, use_smooth=False, use_block_rec=False, batch_size=4,
        )
        summary_t1 = await _evaluate_and_save(
            t1_name, "ptq_sota_1trit", 1, t1_layers, t1_stats, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=None
        )
        lost = [r["task_id"] for r in summary_t1["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
        gained = [r["task_id"] for r in summary_t1["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
        print(f"  [{t1_name}] vs BF16 clean: lost={lost}, gained={gained}", flush=True)
        del t1_layers
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    asyncio.run(main())
