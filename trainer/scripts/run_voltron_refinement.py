"""Task T-b21a507a6cb5: High-fidelity Ternary Quantization Refinement for Voltron 1.1 Mini
targeting lossless / imperceptible capability degradation while preserving strict q in {-1,0,+1},
orthogonal rotation phi (Hadamard + SpinQuant R2 + Cayley trimodal), and GPU energy savings.

Supports:
  M4a_rot512_gptq_g64_ste:    Single-stage strict ternary (g=64, H_512 + R2=H_128, asymmetric GPTQ + STE block refinement)
  M4b_rot512_cayley_gptq_g64: Adds learned Cayley SO(16) trimodal rotation phi on top of H_512 + R2 + GPTQ
  M4c_rot512_dual_ternary:    Two-stage residual strict ternary W = a1*q1 + a2*q2 (q1,q2 in {-1,0,+1}, H_512 + R2 + GPTQ)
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


async def run_and_optionally_save(
    qcfg: QuantConfig,
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tok,
    calib_tokens: torch.Tensor,
    eval_tokens: torch.Tensor,
    h_final_bf16: torch.Tensor,
    device: torch.device,
    table,
    save_checkpoint_path: str | None = None,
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

    # Full 24 layers + lm_head resident on RTX 3050 (~1.0-1.4 GB VRAM)
    runner = HybridResidentRunner(
        cfg=cfg,
        sf_path=sf_path,
        layers=q_layers,
        gpu_layer_count=cfg.num_hidden_layers,
        lm_head_on_gpu=True,
        device=device,
        dtype=torch.bfloat16,
    )
    cap_res = run_capability_benchmark(runner, tok, desc=f"Cap {qcfg.name}")

    if save_checkpoint_path is not None:
        # Save packed state_dict (~450-800 MB) for direct reuse/inference
        for lyr in q_layers:
            lyr.to("cpu")
        sd = {f"layers.{i}": lyr.state_dict() for i, lyr in enumerate(q_layers)}
        torch.save(
            {
                "qcfg": qcfg.__dict__,
                "qstats": qstats,
                "ppl": ppl_res,
                "state_dict": sd,
            },
            save_checkpoint_path,
        )
        print(f"Saved packed ternary checkpoint to {save_checkpoint_path}")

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
        prev = d["output"].replace("\n", " ")[:100]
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
    requested = set(sys.argv[1:]) if len(sys.argv) > 1 else {"M4a_rot512_gptq_g64_ste", "M4c_rot512_dual_ternary"}

    catalog = {
        "M4a_rot512_gptq_g64_ste": QuantConfig(
            name="M4a_rot512_gptq_g64_ste",
            mode="gptq",
            group_size=64,
            asymmetric=True,
            hadamard_block=512,
            use_r2=True,
            r2_type="hadamard",
            percdamp=0.01,
            actorder=False,
            block_refine_steps=45,
            block_refine_lr=2.5e-3,
            propagate_quant_inputs=True,
            ternary_stages=1,
        ),
        "M4b_rot512_cayley_gptq_g64": QuantConfig(
            name="M4b_rot512_cayley_gptq_g64",
            mode="gptq",
            group_size=64,
            asymmetric=True,
            hadamard_block=512,
            use_r2=True,
            r2_type="hadamard",
            trimodal_block=16,
            trimodal_steps=25,
            percdamp=0.01,
            actorder=False,
            block_refine_steps=45,
            block_refine_lr=2.5e-3,
            propagate_quant_inputs=True,
            ternary_stages=1,
        ),
        "M4c_rot512_dual_ternary": QuantConfig(
            name="M4c_rot512_dual_ternary",
            mode="gptq",
            group_size=128,
            asymmetric=False,
            hadamard_block=512,
            use_r2=True,
            r2_type="hadamard",
            percdamp=0.01,
            actorder=False,
            block_refine_steps=0,
            propagate_quant_inputs=True,
            ternary_stages=2,
        ),
    }

    order = sys.argv[1:] if len(sys.argv) > 1 else ["M4c_rot512_dual_ternary", "M4a_rot512_gptq_g64_ste"]

    for name in order:
        if name not in catalog:
            raise ValueError(f"Unknown variant: {name}")
        qcfg = catalog[name]
        save_p = "artifacts/voltron_ternary_lossless_packed.pt" if name == "M4c_rot512_dual_ternary" else None
        await run_and_optionally_save(
            qcfg, cfg, sf_path, tok, calib_tokens, eval_tokens, h_final_bf16, device, table, save_checkpoint_path=save_p
        )


if __name__ == "__main__":
    asyncio.run(main())
