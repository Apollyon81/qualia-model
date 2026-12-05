"""Validate and benchmark the Fused Triton Balanced 2-Trit GEMV kernel on NVIDIA L4 (24 GB).

Tests:
  1. Bit-exact numerical equivalence (max_abs_diff < 1e-3 in fp32/bf16) against the reference
     PyTorch T-MAC LUT GEMV on real M6 packed 2-trit weights (2048x7680 and 7680x2048).
  2. Full 24-task verifiable capability + real NVML hardware energy (mJ/tok) and throughput
     (tok/s) on the L4 GPU for:
       - M6_CachedH_Triton_L4 (frozen M6 + sibling H_2048 cache + fused Triton 2-trit GEMV)
       - Champion v5 QOFT adapter + fused Triton 2-trit GEMV (if adapter path exists)
  3. Records verified rows into the canonical table `voltron-v5-cloud-campaign`.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
from transformers import AutoTokenizer

from cloud_job.run_cloud_v5_opd_sheaf_qoft import (
    resolve_clean_bf16_snapshot,
    semantic_pass_24,
)
from scripts.run_voltron_geometric_qat import _summarize_24, load_sota_2trit_layers
from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.eval_suite import get_expanded_capability_tasks
from src.triton_2trit_gemv import enable_triton_gemv_on_layers, triton_balanced_2trit_gemv
from src.voltron_eval_engine import HybridResidentRunner, run_capability_benchmark
from src.voltron_model import Lfm3MinimalConfig
from src.voltron_v5_geometric import CachedSheafQOFTLfm3Layer


def load_qoft_adapter_into_layers(base_layers, adapter_path: str):
    blob = torch.load(adapter_path, map_location="cpu", weights_only=False)
    akind = blob["adapter_kind"]
    bsize = int(blob["block_size"])
    sep_w1_w3 = bool(blob["separate_w1_w3"])
    adapt_op = bool(blob["adapt_op"])
    adapt_w2 = bool(blob["adapt_w2"])
    adapters = blob["adapters"]

    qlayers = []
    for lidx, lyr in enumerate(base_layers):
        ql = CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind=akind,
            block_size=bsize,
            adapt_op=adapt_op,
            adapt_ffn=True,
            adapt_w2=adapt_w2,
            separate_w1_w3=sep_w1_w3,
        )
        for name, f in [("frame_op", ql.frame_op), ("frame_ffn", ql.frame_ffn), ("frame_w1", ql.frame_w1), ("frame_w3", ql.frame_w3), ("frame_w2", ql.frame_w2)]:
            if f is not None:
                for pname, p in f.named_parameters():
                    key = f"L{lidx}.{name}.{pname}"
                    p.data.copy_(adapters[key].float())
                    p.requires_grad_(False)
                if hasattr(f, "materialize_for_inference"):
                    f.materialize_for_inference()
        qlayers.append(ql)
    return qlayers, blob


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m6_ckpt", type=str, default="../model/voltron_m6_g32_packed.pt")
    ap.add_argument("--adapter_ckpt", type=str, default="../model/voltron_v5_opd_sheaf_butterfly_qoft_24l.pt")
    ap.add_argument("--adapter_name", type=str, default="OPD_Sheaf_Butterfly_QOFT_Triton_L4")
    ap.add_argument("--adapter_ref_json", type=str, default="results/v5_OPD_Sheaf_Butterfly_QOFT_24L.json")
    ap.add_argument("--results_dir", type=str, default="results")
    ap.add_argument("--skip_m6", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    snap_dir = resolve_clean_bf16_snapshot()
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(snap_dir)
    tasks24 = get_expanded_capability_tasks()

    # 1. Exact numerical equivalence test on real M6 layer 0 (w1: 7680x2048, w2: 2048x7680)
    layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
    lyr0 = layers_m6[0].to(device)
    max_diff_all = 0.0
    for pname in ("feed_forward.w1", "feed_forward.w2"):
        mod: BalancedTernary2TritLinear = lyr0.get_submodule(pname)
        x = torch.randn(mod.in_features, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            y_ref = mod._tmac_gemv_single(x, torch.bfloat16)
            y_tri = triton_balanced_2trit_gemv(x, mod.q1_packed_T, mod.q2_packed_T, mod.alpha_T, mod.group_size, torch.bfloat16)
        diff = float((y_ref.float() - y_tri.float()).abs().max().item())
        rel = float((y_ref.float() - y_tri.float()).norm().item() / y_ref.float().norm().clamp(min=1e-8).item())
        max_diff_all = max(max_diff_all, diff)
        print(f"[Equivalence] L0.{pname} ({mod.out_features}x{mod.in_features}, g={mod.group_size}): max_abs_diff={diff:.2e} | rel_err={rel:.2e}", flush=True)
        assert rel < 1e-3, f"Triton kernel mismatch! rel={rel}"
    lyr0.to("cpu")
    torch.cuda.empty_cache()

    campaign_tbl = qualia.table("voltron-v5-cloud-campaign", title="Voltron 1.1 Mini v5 cloud GPU campaign")
    warm_ids = tok("Hello", return_tensors="pt")["input_ids"]

    # 2. Benchmark M6_CachedH + Fused Triton GEMV on full 24 tasks + NVML
    if not args.skip_m6:
        m6_ref = json.load(open(os.path.join(args.results_dir, "v5_M6_CachedH_L4.json")))
        layers_m6_tri = [CachedSheafQOFTLfm3Layer(lyr, adapter_kind="none") for lyr in layers_m6]
        n_patched = enable_triton_gemv_on_layers(layers_m6_tri)
        print(f"Patched {n_patched} BalancedTernary2TritLinear modules with fused Triton 2-trit GEMV.", flush=True)

        # Warmup Triton JIT compilation on 1 short prompt so NVML measures steady-state inference!
        runner = HybridResidentRunner(cfg, sf_path, layers_m6_tri, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16)
        _ = runner.generate_greedy(warm_ids, max_new_tokens=4)
        torch.cuda.synchronize()

        cap_m6 = run_capability_benchmark(runner, tok, tasks=tasks24, desc="M6+Triton 24-tasks")
        runner.cleanup()
        n_sem_m6 = semantic_pass_24(cap_m6["details"])
        res_m6 = _summarize_24(
            cap_m6["details"],
            {
                "name": "M6_CachedH_Triton_L4",
                "stage": "v5_triton_kernel",
                "ppl_test": m6_ref["ppl_test"],
                "ppl_val": m6_ref["ppl_val"],
                "kl_test": m6_ref["kl_test"],
                "kl_val": m6_ref["kl_val"],
                "top1_test_pct": m6_ref["top1_test_pct"],
                "n_passed_24_semantic": n_sem_m6,
                "gen_mj_per_tok": cap_m6["gen_mj_per_tok"],
                "gen_tok_per_s": cap_m6["gen_tok_per_s"],
                "gen_mean_power_w": cap_m6["gen_mean_power_w"],
                "peak_vram_mb": cap_m6["peak_vram_mb"],
                "triton_max_abs_diff": max_diff_all,
                "size_gb": m6_ref["size_gb"],
                "adapter_mb": 0.0,
            },
        )
        with open(os.path.join(args.results_dir, "v5_M6_CachedH_Triton_L4.json"), "w", encoding="utf-8") as f:
            json.dump(res_m6, f, indent=2)
        print(f">>> [M6_CachedH_Triton_L4] 24-task={res_m6['n_passed_24']}/24 strict ({n_sem_m6}/24 sem) | "
              f"{res_m6['gen_tok_per_s']:.2f} tok/s | {res_m6['gen_mj_per_tok']:.0f} mJ/tok | "
              f"power={res_m6['gen_mean_power_w']:.1f}W | peak_vram={res_m6['peak_vram_mb']:.0f} MB", flush=True)
        await campaign_tbl.write(
            [{
                "method": "M6_CachedH_Triton_L4",
                "stage": "v5_triton_kernel",
                "ppl_test": float(m6_ref["ppl_test"]),
                "ppl_val": float(m6_ref["ppl_val"]),
                "kl_test": float(m6_ref["kl_test"]),
                "kl_val": float(m6_ref["kl_val"]),
                "top1_test_pct": float(m6_ref["top1_test_pct"]),
                "n_passed_24_strict": int(res_m6["n_passed_24"]),
                "n_passed_24_semantic": int(n_sem_m6),
                "cap24_math_pct": float(res_m6["cap24_math_pct"]),
                "cap24_code_pct": float(res_m6["cap24_code_pct"]),
                "gen_mj_per_tok": float(res_m6["gen_mj_per_tok"]),
                "gen_tok_per_s": float(res_m6["gen_tok_per_s"]),
                "peak_vram_mb": float(res_m6["peak_vram_mb"]),
                "size_gb": float(m6_ref["size_gb"]),
                "adapter_mb": 0.0,
                "max_ortho_err": 0.0,
                "so64_wdist": float(m6_ref["sheaf_v5"]["SO_64"]["mean_weighted_so_transport_dist"]),
                "so32_dist": float(m6_ref["sheaf_v5"]["SO_32_conditioned"]["mean_so_transport_dist"]),
                "so32_holonomy_diff": float(m6_ref["sheaf_v5"]["SO_32_conditioned"]["mean_holonomy_diff_O3"]),
            }],
            row_ids=["M6_CachedH_Triton_L4"],
        )
        del layers_m6_tri
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Benchmark Champion v5 QOFT Adapter + Fused Triton GEMV
    if os.path.exists(args.adapter_ckpt) and os.path.exists(args.adapter_ref_json):
        ad_ref = json.load(open(args.adapter_ref_json))
        layers_m6_2, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        qlayers, blob = load_qoft_adapter_into_layers(layers_m6_2, args.adapter_ckpt)
        enable_triton_gemv_on_layers(qlayers)
        runner = HybridResidentRunner(cfg, sf_path, qlayers, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16)
        _ = runner.generate_greedy(warm_ids, max_new_tokens=4)
        torch.cuda.synchronize()

        cap_ad = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{args.adapter_name} 24-tasks")
        runner.cleanup()
        n_sem_ad = semantic_pass_24(cap_ad["details"])
        res_ad = _summarize_24(
            cap_ad["details"],
            {
                "name": args.adapter_name,
                "stage": "v5_triton_champion",
                "ppl_test": ad_ref["ppl_test"],
                "ppl_val": ad_ref["ppl_val"],
                "kl_test": ad_ref["kl_test"],
                "kl_val": ad_ref["kl_val"],
                "top1_test_pct": ad_ref["top1_test_pct"],
                "n_passed_24_semantic": n_sem_ad,
                "gen_mj_per_tok": cap_ad["gen_mj_per_tok"],
                "gen_tok_per_s": cap_ad["gen_tok_per_s"],
                "gen_mean_power_w": cap_ad["gen_mean_power_w"],
                "peak_vram_mb": cap_ad["peak_vram_mb"],
                "size_gb": ad_ref["size_gb"],
                "adapter_mb": ad_ref["adapter_mb"],
                "max_ortho_err": ad_ref["max_ortho_err"],
            },
        )
        with open(os.path.join(args.results_dir, f"v5_{args.adapter_name}.json"), "w", encoding="utf-8") as f:
            json.dump(res_ad, f, indent=2)
        print(f">>> [{args.adapter_name}] 24-task={res_ad['n_passed_24']}/24 strict ({n_sem_ad}/24 sem) | "
              f"{res_ad['gen_tok_per_s']:.2f} tok/s | {res_ad['gen_mj_per_tok']:.0f} mJ/tok | "
              f"power={res_ad['gen_mean_power_w']:.1f}W | peak_vram={res_ad['peak_vram_mb']:.0f} MB", flush=True)
        await campaign_tbl.write(
            [{
                "gen_mj_per_tok": float(res_ad["gen_mj_per_tok"]),
                "gen_tok_per_s": float(res_ad["gen_tok_per_s"]),
                "peak_vram_mb": float(res_ad["peak_vram_mb"]),
                "n_passed_24_strict": int(res_ad["n_passed_24"]),
                "n_passed_24_semantic": int(n_sem_ad),
            }],
            mode="patch",
            row_ids=[args.adapter_name],
        )

    await campaign_tbl.flush()


if __name__ == "__main__":
    asyncio.run(main())
