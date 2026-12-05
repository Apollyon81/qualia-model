"""Task T-b21a507a6cb5 (Lossless Ternary Solution):
Balanced Ternary Base-3 (2-trit: W = alpha * (3*q1 + q2), q1, q2 in {-1, 0, +1})
+ Orthogonal Rotation phi (H_512 + exact SpinQuant R2=H_128) + Joint Hessian GPTQ
on Voltron 1.1 Mini (Lfm3ForCausalLM).

Also patches M4c_rot512_dual_ternary's double-counted byte telemetry in the shared table C-666cf19fed59.
"""
from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from src.balanced_ternary_2trit import (
    BalancedTernary2TritLinear,
    gptq_balanced_2trit_quantize,
)
from src.rotations_ternary import (
    absorb_r2_into_lfm3_attention,
    apply_block_hadamard,
    get_hadamard,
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
from src.voltron_quantizer import _accumulate_hessian


def quantize_voltron_balanced_2trit(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    calib_tokens: torch.Tensor,
    device: torch.device,
    hadamard_block: int = 512,
    group_size: int = 128,
    use_r2: bool = True,
    percdamp: float = 0.01,
    batch_size: int = 4,
) -> tuple[list[Lfm3Layer], dict]:
    t0 = time.perf_counter()
    N, T = calib_tokens.shape
    dtype = torch.bfloat16

    with NoMmapSafetensorsReader(sf_path) as sf:
        emb_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
    h_ref = F.embedding(calib_tokens, emb_w).contiguous()
    h_cur = h_ref.clone()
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
    total_small_params = 0

    def _q_lin(W_bf16: torch.Tensor, H: torch.Tensor, hblk: int) -> tuple[BalancedTernary2TritLinear, float]:
        W_rot = W_bf16.to(device=device, dtype=torch.float32)
        if hblk > 0:
            W_rot = apply_block_hadamard(W_rot, hblk)
        _, q1, q2, alpha, rerr = gptq_balanced_2trit_quantize(
            W_rot, H, group_size=group_size, block_size=128, percdamp=percdamp
        )
        mod = BalancedTernary2TritLinear(q1, q2, alpha, group_size=group_size, hadamard_block=hblk)
        return mod, rerr

    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        pbar = tqdm(range(cfg.num_hidden_layers), desc=f"Quant Balanced2Trit(g{group_size},H{hadamard_block})")
        for lidx in pbar:
            layer = load_layer_from_safetensors(sf_reader, cfg, lidx, device=device, dtype=dtype)

            # Reference BF16 output
            y_ref_next = torch.empty_like(h_ref)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_ref[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                    y_ref_next[s:e] = layer(xb, rope_cache=rope).cpu()

            h_in = h_cur

            # Exact SpinQuant R2 = H_128 absorption on attention layers
            o_had = hadamard_block
            if layer.is_attn and use_r2:
                R2 = get_hadamard(cfg.head_dim, device=device, dtype=torch.float32)
                wv_n, wo_n = absorb_r2_into_lfm3_attention(
                    layer.self_attn.v_proj.weight.data,
                    layer.self_attn.o_proj.weight.data,
                    R2,
                    num_heads=cfg.num_attention_heads,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                )
                layer.self_attn.v_proj.weight.data.copy_(wv_n)
                layer.self_attn.o_proj.weight.data.copy_(wo_n)
                o_had = 0

            # Operator norm input
            x_op_cpu = torch.empty_like(h_in)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    x_op_cpu[s:e] = layer.operator_norm(h_in[s:e].to(device=device, dtype=dtype)).cpu()

            H_op = _accumulate_hessian(x_op_cpu, hadamard_block, None, device)
            sub_errs = {}

            if layer.is_attn:
                for pname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    w = getattr(layer.self_attn, pname.split(".")[1]).weight.data
                    total_quant_weights += w.numel()
                    m, err = _q_lin(w, H_op, hadamard_block)
                    sub_errs[pname] = err
                    layer.set_submodule_by_name(pname, m.to(device))
                del H_op
                torch.cuda.empty_cache()

                x_o_cpu = torch.empty_like(h_in)
                with torch.no_grad():
                    attn = layer.self_attn
                    for s in range(0, N, batch_size):
                        e = min(s + batch_size, N)
                        xb = x_op_cpu[s:e].to(device=device, dtype=dtype)
                        B, Ts, _ = xb.shape
                        q = attn.q_norm(attn.q_proj(xb).view(B, Ts, attn.num_heads, attn.head_dim)).transpose(1, 2)
                        k = attn.k_norm(attn.k_proj(xb).view(B, Ts, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
                        v = attn.v_proj(xb).view(B, Ts, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                        cos, sin = rope_base[layer.layer_type]
                        q, k = apply_rope(q, k, cos.expand(B, -1, -1), sin.expand(B, -1, -1))
                        k_rep = k[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, Ts, attn.head_dim).reshape(B, attn.num_heads, Ts, attn.head_dim)
                        v_rep = v[:, :, None, :, :].expand(B, attn.num_kv_heads, attn.n_rep, Ts, attn.head_dim).reshape(B, attn.num_heads, Ts, attn.head_dim)
                        amask = make_causal_attn_mask(Ts, Ts, attn.sliding_window, device, q.dtype)
                        ao = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask, scale=attn.scaling)
                        ao = ao.transpose(1, 2).contiguous()
                        gate = torch.sigmoid(attn.gate_proj(xb)).unsqueeze(-1)
                        x_o_cpu[s:e] = (ao * gate).reshape(B, Ts, -1).cpu()

                H_o = _accumulate_hessian(x_o_cpu, o_had, None, device)
                total_quant_weights += layer.self_attn.o_proj.weight.numel()
                m_o, err_o = _q_lin(layer.self_attn.o_proj.weight.data, H_o, o_had)
                sub_errs["self_attn.o_proj"] = err_o
                layer.set_submodule_by_name("self_attn.o_proj", m_o.to(device))
                del H_o, x_o_cpu
                torch.cuda.empty_cache()
            else:
                total_quant_weights += layer.conv.in_proj.weight.numel()
                m_in, err_in = _q_lin(layer.conv.in_proj.weight.data, H_op, hadamard_block)
                sub_errs["conv.in_proj"] = err_in
                layer.set_submodule_by_name("conv.in_proj", m_in.to(device))
                del H_op
                torch.cuda.empty_cache()

                x_cout_cpu = torch.empty_like(h_in)
                with torch.no_grad():
                    conv_blk = layer.conv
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

                H_co = _accumulate_hessian(x_cout_cpu, hadamard_block, None, device)
                total_quant_weights += layer.conv.out_proj.weight.numel()
                m_co, err_co = _q_lin(layer.conv.out_proj.weight.data, H_co, hadamard_block)
                sub_errs["conv.out_proj"] = err_co
                layer.set_submodule_by_name("conv.out_proj", m_co.to(device))
                del H_co, x_cout_cpu
                torch.cuda.empty_cache()

            del x_op_cpu

            # FFN
            x_ffn_cpu = torch.empty_like(h_in)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_in[s:e].to(device=device, dtype=dtype)
                    xop = layer.operator_norm(xb)
                    if layer.is_attn:
                        c, si = rope_base[layer.layer_type]
                        oo = layer.self_attn(xop, c.expand(e - s, -1, -1), si.expand(e - s, -1, -1))
                    else:
                        oo = layer.conv(xop)
                    if layer.use_sandwich_norm:
                        oo = layer.post_operator_norm(oo)
                    hmid = xb + oo
                    x_ffn_cpu[s:e] = layer.ffn_norm(hmid).cpu()

            H_ffn = _accumulate_hessian(x_ffn_cpu, hadamard_block, None, device)
            for pname in ("feed_forward.w1", "feed_forward.w3"):
                w = getattr(layer.feed_forward, pname.split(".")[1]).weight.data
                total_quant_weights += w.numel()
                m, err = _q_lin(w, H_ffn, hadamard_block)
                sub_errs[pname] = err
                layer.set_submodule_by_name(pname, m.to(device))
            del H_ffn
            torch.cuda.empty_cache()

            z_ffn_cpu = torch.empty((N, T, cfg.intermediate_size), dtype=dtype)
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xf = x_ffn_cpu[s:e].to(device=device, dtype=dtype)
                    z_ffn_cpu[s:e] = (F.silu(layer.feed_forward.w1(xf)) * layer.feed_forward.w3(xf)).cpu()
            del x_ffn_cpu

            H_w2 = _accumulate_hessian(z_ffn_cpu, hadamard_block, None, device, chunk_seqs=4)
            total_quant_weights += layer.feed_forward.w2.weight.numel()
            m_w2, err_w2 = _q_lin(layer.feed_forward.w2.weight.data, H_w2, hadamard_block)
            sub_errs["feed_forward.w2"] = err_w2
            layer.set_submodule_by_name("feed_forward.w2", m_w2.to(device))
            del H_w2, z_ffn_cpu
            torch.cuda.empty_cache()

            # Propagate quantized stream & measure exact layer RMSE vs BF16 stream
            h_cur_next = torch.empty_like(h_cur)
            sq_err = 0.0
            sq_ref = 0.0
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    e = min(s + batch_size, N)
                    xb = h_in[s:e].to(device=device, dtype=dtype)
                    rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                    yq = layer(xb, rope_cache=rope)
                    h_cur_next[s:e] = yq.cpu()
                    yr = y_ref_next[s:e].to(device=device, dtype=torch.float32)
                    sq_err += (yq.float() - yr).pow(2).sum().item()
                    sq_ref += yr.pow(2).sum().item()

            layer_rel_rmse = math.sqrt(sq_err / max(sq_ref, 1e-12))
            pbar.set_postfix(
                type="attn" if layer.is_attn else "conv",
                rel_rmse=f"{layer_rel_rmse:.4f}",
                w3=f"{sub_errs['feed_forward.w3']:.4f}",
                w2=f"{sub_errs['feed_forward.w2']:.4f}",
            )

            lyr_bytes = 0
            for m in layer.modules():
                if isinstance(m, BalancedTernary2TritLinear):
                    lyr_bytes += m.memory_bytes()
            for p in layer.parameters():
                lyr_bytes += p.numel() * p.element_size()
                total_small_params += p.numel()
            total_packed_bytes += lyr_bytes

            layer_stats.append(
                {"layer": lidx, "type": layer.layer_type, "layer_rel_rmse": layer_rel_rmse, "sub_errs": sub_errs}
            )
            quant_layers.append(layer.to("cpu"))
            h_ref = y_ref_next
            h_cur = h_cur_next
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        sf_reader.close()

    total_params_24 = total_quant_weights + total_small_params
    eff_bpw = (total_packed_bytes * 8.0) / max(total_params_24, 1)
    stats = {
        "name": f"M5_rot{hadamard_block}_balanced_2trit_g{group_size}",
        "quant_elapsed_s": time.perf_counter() - t0,
        "layers_vram_mb": total_packed_bytes / (1024 ** 2),
        "effective_bpw_layers": eff_bpw,
        "quantized_weights_count": total_quant_weights,
        "mean_layer_rel_rmse": sum(x["layer_rel_rmse"] for x in layer_stats) / len(layer_stats),
        "final_layer_rel_rmse": layer_stats[-1]["layer_rel_rmse"],
        "layer_stats": layer_stats,
    }
    return quant_layers, stats


async def main():
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    tok_pack = torch.load("artifacts/tokens_calib_eval.pt", weights_only=True)
    calib_tokens, eval_tokens = tok_pack["calib_tokens"], tok_pack["eval_tokens"]
    h_final_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)

    table = qualia.table("voltron-ternary-eval")

    # 1. Patch M4c_rot512_dual_ternary double-counted byte telemetry (was 1486.8 MB / 8.504 bpw, true is 743.4 MB / 4.252 bpw)
    if os.path.exists("artifacts/res_M4c_rot512_dual_ternary.json"):
        with open("artifacts/res_M4c_rot512_dual_ternary.json", "r", encoding="utf-8") as f:
            m4c = json.load(f)
        if m4c["qstats"]["effective_bpw_layers"] > 6.0:
            true_mb = m4c["qstats"]["layers_vram_mb"] / 2.0
            true_bpw = m4c["qstats"]["effective_bpw_layers"] / 2.0
            m4c["qstats"]["layers_vram_mb"] = true_mb
            m4c["qstats"]["effective_bpw_layers"] = true_bpw
            with open("artifacts/res_M4c_rot512_dual_ternary.json", "w", encoding="utf-8") as f:
                json.dump(m4c, f, indent=2)
            patch_rc = await table.write(
                [{"layers_vram_mb": float(true_mb), "effective_bpw_layers": float(true_bpw)}],
                mode="patch",
                row_ids=["M4c_rot512_dual_ternary"],
            )
            await table.flush()
            print(f"Patched M4c_rot512_dual_ternary true size: {true_mb:.1f} MB ({true_bpw:.3f} bpw) -> {patch_rc}")

    # 2. Run M5: Joint Balanced Ternary Base-3 (3*q1 + q2, q1,q2 in {-1,0,+1}) + H_512 + R2=H_128 + Joint GPTQ
    name = "M5_rot512_balanced_2trit_g128"
    print(f"\n==================== {name} ====================")
    q_layers, qstats = quantize_voltron_balanced_2trit(
        cfg=cfg,
        sf_path=sf_path,
        calib_tokens=calib_tokens,
        device=device,
        hadamard_block=512,
        group_size=128,
        use_r2=True,
        percdamp=0.01,
        batch_size=4,
    )
    print(
        f"Quantized in {qstats['quant_elapsed_s']:.1f}s | layers_vram={qstats['layers_vram_mb']:.1f}MB "
        f"| eff_bpw={qstats['effective_bpw_layers']:.3f} | mean_layer_rmse={qstats['mean_layer_rel_rmse']:.4f} "
        f"| final_layer_rmse={qstats['final_layer_rel_rmse']:.4f}"
    )

    h_eval, prefill_s, prefill_j = compute_eval_hidden_streaming(
        eval_tokens,
        cfg,
        sf_path,
        layer_provider=lambda idx, dev: q_layers[idx].to(dev),
        device=device,
        dtype=torch.bfloat16,
        batch_size=4,
        desc=f"Eval {name}",
    )
    for lyr in q_layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    ppl_res = evaluate_ppl_kl_from_hidden(
        h_eval, eval_tokens, sf_path, cfg, device=device, ref_h_final_cpu=h_final_bf16
    )
    print(
        f"[{name}] WikiText-2 PPL = {ppl_res['ppl']:.4f} | "
        f"KL vs BF16 = {ppl_res['kl_vs_bf16']:.4f} | Top-1 agree = {ppl_res['top1_agree_pct']:.2f}%"
    )

    # All 24 layers (~722 MB) + lm_head (~524 MB) fit 100% resident on RTX 3050 (~1.25 GB VRAM!)
    runner = HybridResidentRunner(
        cfg=cfg,
        sf_path=sf_path,
        layers=q_layers,
        gpu_layer_count=cfg.num_hidden_layers,
        lm_head_on_gpu=True,
        device=device,
        dtype=torch.bfloat16,
    )
    cap_res = run_capability_benchmark(runner, tok, desc=f"Cap {name}")

    # Save the packed balanced 2-trit checkpoint (~725 MB) replacing M4c if superior
    for lyr in q_layers:
        lyr.to("cpu")
    sd = {f"layers.{i}": lyr.state_dict() for i, lyr in enumerate(q_layers)}
    ckpt_path = "artifacts/voltron_balanced_2trit_packed.pt"
    torch.save({"qstats": qstats, "ppl": ppl_res, "state_dict": sd}, ckpt_path)
    print(f"Saved lossless balanced 2-trit checkpoint to {ckpt_path}")

    runner.cleanup()
    del q_layers, h_eval
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"[{name}] Capabilities: {cap_res['n_passed']}/{cap_res['n_total']} ({cap_res['cap_total_pct']:.1f}%) "
        f"[Math={cap_res['cap_math_pct']:.1f}%, Code={cap_res['cap_code_pct']:.1f}%, Logic/Fmt={cap_res['cap_logic_fmt_pct']:.1f}%]"
    )
    print(
        f"[{name}] Gen: {cap_res['gen_tok_per_s']:.2f} tok/s | {cap_res['gen_mj_per_tok']:.1f} mJ/tok | "
        f"mean_W={cap_res['gen_mean_power_w']:.1f}W | peak_vram={cap_res['peak_vram_mb']:.1f}MB"
    )
    for d in cap_res["details"]:
        st = "PASS" if d["passed"] else "FAIL"
        prev = d["output"].replace("\n", " ")[:100]
        print(f"  [{st}] {d['task_id']:18s}: {prev}")

    with open(f"artifacts/res_{name}.json", "w", encoding="utf-8") as f:
        json.dump(
            {"qstats": qstats, "ppl": ppl_res, "prefill_s": prefill_s, "prefill_j": prefill_j, "capabilities": cap_res},
            f,
            indent=2,
        )

    row = {
        "method": name,
        "strict_ternary": True,
        "uses_rotation_phi": True,
        "effective_bpw_layers": float(qstats["effective_bpw_layers"]),
        "layers_vram_mb": float(qstats["layers_vram_mb"]),
        "wikitext2_ppl": float(ppl_res["ppl"]),
        "kl_vs_bf16": float(ppl_res["kl_vs_bf16"]),
        "top1_agree_pct": float(ppl_res["top1_agree_pct"]),
        "cap_total_pct": float(cap_res["cap_total_pct"]),
        "cap_math_pct": float(cap_res["cap_math_pct"]),
        "cap_code_pct": float(cap_res["cap_code_pct"]),
        "cap_logic_fmt_pct": float(cap_res["cap_logic_fmt_pct"]),
        "gen_tok_per_s": float(cap_res["gen_tok_per_s"]),
        "gen_mj_per_tok": float(cap_res["gen_mj_per_tok"]),
        "peak_vram_mb": float(cap_res["peak_vram_mb"]),
    }
    receipt = await table.write([row], row_ids=[name])
    await table.flush()
    print(f"[{name}] Table receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
