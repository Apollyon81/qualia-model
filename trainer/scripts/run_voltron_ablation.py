"""Task T-8c33a32cc030: Controlled causal ablation of Ternary Quantization + Orthogonal Rotation (phi)
+ Hessian GPTQ on Voltron 1.1 Mini (Lfm3ForCausalLM).

Compares on identical held-out WikiText-2 test + 16 verifiable tasks + NVML energy:
  M1_twn_row_norot:           Strict ternary TWN per-row, no rotation, no Hessian (negative control)
  M2a_twn_g128_norot:         Strict ternary TWN group-128, no rotation (isolates group scale)
  M2b_rot_phi_twn_g128:       Orthogonal rotation phi (H_128 + R2=H_128) + TWN group-128 (isolates phi!)
  M3a_rot_phi_gptq_sym_g128:  Rotation phi (H_128 + R2) + Hessian Ternary GPTQ symmetric (g=128)
  M3b_rot_phi_gptq_asym_g128: Rotation phi (H_128 + R2) + Hessian Ternary GPTQ asymmetric zero-preserving (g=128)
"""
from __future__ import annotations

import asyncio
import gc
import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
from transformers import AutoTokenizer

from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_model import VOLTRON_SNAP_DEFAULT, Lfm3MinimalConfig
from src.voltron_quantizer import QuantConfig, quantize_voltron_streaming


async def run_one_variant(
    qcfg: QuantConfig,
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tok,
    calib_tokens: torch.Tensor,
    eval_tokens: torch.Tensor,
    h_final_bf16: torch.Tensor,
    device: torch.device,
    table,
) -> dict:
    print(f"\n==================== {qcfg.name} ====================")
    q_layers, qstats = quantize_voltron_streaming(
        cfg=cfg,
        sf_path=sf_path,
        calib_tokens=calib_tokens,
        qcfg=qcfg,
        device=device,
        batch_size=4,
    )
    print(
        f"Quantized in {qstats['quant_elapsed_s']:.1f}s | layers_vram={qstats['layers_vram_mb']:.1f}MB "
        f"| eff_bpw={qstats['effective_bpw_layers']:.3f} | mean_layer_rmse={qstats['mean_layer_rel_rmse']:.4f} "
        f"| final_layer_rmse={qstats['final_layer_rel_rmse']:.4f}"
    )

    # 1. Held-out WikiText-2 PPL + KLD + Top-1 agreement
    h_eval, prefill_s, prefill_j = compute_eval_hidden_streaming(
        eval_tokens,
        cfg,
        sf_path,
        layer_provider=lambda idx, dev: q_layers[idx].to(dev),
        device=device,
        dtype=torch.bfloat16,
        batch_size=4,
        desc=f"Eval {qcfg.name}",
    )
    # Move layers back to CPU cleanly before lm_head pass
    for lyr in q_layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    ppl_res = evaluate_ppl_kl_from_hidden(
        h_eval, eval_tokens, sf_path, cfg, device=device, ref_h_final_cpu=h_final_bf16
    )
    print(
        f"[{qcfg.name}] WikiText-2 PPL = {ppl_res['ppl']:.4f} | "
        f"KL vs BF16 = {ppl_res['kl_vs_bf16']:.4f} | Top-1 agree = {ppl_res['top1_agree_pct']:.2f}%"
    )

    # 2. All 24 packed ternary layers + lm_head fit 100% resident on RTX 3050 (~1.0 GB VRAM)
    runner = HybridResidentRunner(
        cfg=cfg,
        sf_path=sf_path,
        layers=q_layers,
        gpu_layer_count=cfg.num_hidden_layers,
        lm_head_on_gpu=True,
        device=device,
        dtype=torch.bfloat16,
    )
    # For catastrophic word-salad baselines (PPL > 500), cap generation at 48 tokens per task to save time
    # while still evaluating all 16 tasks and real GPU tok/s + mJ/tok cleanly.
    from src.eval_suite import get_capability_tasks
    tasks = get_capability_tasks()
    if ppl_res["ppl"] > 500.0:
        for t in tasks:
            t.max_new_tokens = min(t.max_new_tokens, 48)
    cap_res = run_capability_benchmark(runner, tok, tasks=tasks, desc=f"Cap {qcfg.name}")
    runner.cleanup()
    del q_layers, h_eval
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"[{qcfg.name}] Capabilities: {cap_res['n_passed']}/{cap_res['n_total']} ({cap_res['cap_total_pct']:.1f}%) "
        f"[Math={cap_res['cap_math_pct']:.1f}%, Code={cap_res['cap_code_pct']:.1f}%, Logic/Fmt={cap_res['cap_logic_fmt_pct']:.1f}%]"
    )
    print(
        f"[{qcfg.name}] Gen: {cap_res['gen_tok_per_s']:.2f} tok/s | {cap_res['gen_mj_per_tok']:.1f} mJ/tok | "
        f"mean_W={cap_res['gen_mean_power_w']:.1f}W | peak_vram={cap_res['peak_vram_mb']:.1f}MB"
    )
    for d in cap_res["details"]:
        st = "PASS" if d["passed"] else "FAIL"
        prev = d["output"].replace("\n", " ")[:95]
        print(f"  [{st}] {d['task_id']:18s}: {prev}")

    out_record = {
        "qstats": qstats,
        "ppl": ppl_res,
        "prefill_s": prefill_s,
        "prefill_j": prefill_j,
        "capabilities": cap_res,
    }
    with open(f"artifacts/res_{qcfg.name}.json", "w", encoding="utf-8") as f:
        json.dump(out_record, f, indent=2)

    row = {
        "method": qcfg.name,
        "strict_ternary": True,
        "uses_rotation_phi": bool(qcfg.hadamard_block > 0 or qcfg.use_r2 or qcfg.trimodal_block > 0),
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
    receipt = await table.write([row], row_ids=[qcfg.name])
    await table.flush()
    print(f"[{qcfg.name}] Table receipt:", receipt)
    return out_record


async def main():
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    tok_pack = torch.load("artifacts/tokens_calib_eval.pt", weights_only=True)
    calib_tokens, eval_tokens = tok_pack["calib_tokens"], tok_pack["eval_tokens"]
    h_final_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)

    table = qualia.table("voltron-ternary-eval")

    # Select variants via CLI arg or run all 5 ablation steps
    requested = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    variants = [
        QuantConfig(
            name="M1_twn_row_norot",
            mode="twn",
            group_size=-1,
            asymmetric=False,
            hadamard_block=0,
            use_r2=False,
            propagate_quant_inputs=False,
        ),
        QuantConfig(
            name="M2a_twn_g128_norot",
            mode="twn",
            group_size=128,
            asymmetric=False,
            hadamard_block=0,
            use_r2=False,
            propagate_quant_inputs=False,
        ),
        QuantConfig(
            name="M2b_rot_phi_twn_g128",
            mode="twn",
            group_size=128,
            asymmetric=False,
            hadamard_block=128,
            use_r2=True,
            r2_type="hadamard",
            propagate_quant_inputs=False,
        ),
        QuantConfig(
            name="M3a_rot_phi_gptq_sym_g128",
            mode="gptq",
            group_size=128,
            asymmetric=False,
            hadamard_block=128,
            use_r2=True,
            r2_type="hadamard",
            percdamp=0.01,
            actorder=False,
            propagate_quant_inputs=True,
        ),
        QuantConfig(
            name="M3b_rot_phi_gptq_asym_g128",
            mode="gptq",
            group_size=128,
            asymmetric=True,
            hadamard_block=128,
            use_r2=True,
            r2_type="hadamard",
            percdamp=0.01,
            actorder=False,
            propagate_quant_inputs=True,
        ),
    ]

    for v in variants:
        if requested is not None and v.name not in requested:
            continue
        if os.path.exists(f"artifacts/res_{v.name}.json") and requested is None:
            print(f"[SKIP] {v.name} already saved in artifacts/res_{v.name}.json")
            continue
        await run_one_variant(v, cfg, sf_path, tok, calib_tokens, eval_tokens, h_final_bf16, device, table)


if __name__ == "__main__":
    asyncio.run(main())
