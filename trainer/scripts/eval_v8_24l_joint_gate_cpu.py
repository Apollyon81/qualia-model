"""Canonical CPU evaluation of the trained Voltron 1.1 Mini v8 24-layer adapter
(`voltron_v8_cagrad_margin_24l_adapter.pt`) against the strict Joint Promotion Gate:
  tasks_strict >= 22/24 AND SO(32) <= 0.0708 AND O3 <= 0.0664.

Evaluates on the exact canonical population (identical to v5 L4 campaign):
  1. Disjoint validation (16x256) & held-out WikiText-2 Test (32x256): PPL, KL, Top-1.
  2. All 24 verifiable tasks (temp=0):
     (a) Standard float32 lm_head (exact CPU parity), AND
     (b) Margin-Gated FP32 lm_head (Du et al., arXiv:2609.26621v1, comparing BF16 head vs
         selective FP32 recomputation on tight-margin tokens, reporting flips & tight fraction).
  3. Full Kabsch SO(64) / conditioned SO(32) / 2-step triangle holonomy O3 + Discrete Hodge
     R-index cellular sheaf audit on disjoint validation activations (`snaps_bf16_val256.pt`).
  4. Persists `trainer/results/v8_cagrad_margin_24l_eval.json` and records results into the
     canonical Qualia table `voltron-v8-cpu-campaign`.
"""
from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import qualia
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT))

from cloud_job.run_cloud_v5_opd_sheaf_qoft import resolve_clean_bf16_snapshot, semantic_pass_24
from cloud_job.run_cloud_v8_cagrad_margin_24l import check_joint_promotion_gate
from scripts.build_v8_opd_cache_cpu import _cache_frozen_m6_for_fast_cpu_decode
from scripts.run_voltron_geometric_qat import load_sota_2trit_layers
from src.voltron_eval_engine import HybridResidentRunner, build_verifiable_tasks_24, run_capability_benchmark
from src.voltron_model import Lfm3MinimalConfig, RMSNorm, compute_rope_cos_sin
from src.voltron_v5_geometric import (
    CachedSheafQOFTLfm3Layer,
    audit_so_sheaf_coherence_v5,
    margin_gated_fp32_head_logits,
)


def load_v8_adapter_layers(m6_ckpt: str, adapter_ckpt: str, cfg: Lfm3MinimalConfig) -> tuple[list[CachedSheafQOFTLfm3Layer], dict]:
    blob = torch.load(adapter_ckpt, map_location="cpu", weights_only=False)
    adapters = blob.get("adapters", {})
    use_pos_scale = bool(blob.get("use_positive_output_scale", any("out_scale_" in k for k in adapters)))
    base_layers, _ = load_sota_2trit_layers(m6_ckpt, cfg, torch.float32)
    qlayers: list[CachedSheafQOFTLfm3Layer] = []
    loaded = 0
    for lidx, lyr in enumerate(base_layers):
        ql = CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind=str(blob.get("adapter_kind", "butterfly")),
            block_size=int(blob.get("block_size", 64)),
            adapt_op=bool(blob.get("adapt_op", True)),
            adapt_ffn=True,
            adapt_w2=bool(blob.get("adapt_w2", False)),
            separate_w1_w3=bool(blob.get("separate_w1_w3", True)),
            use_positive_output_scale=use_pos_scale,
        )
        for name, mod in [
            ("frame_op", ql.frame_op),
            ("frame_ffn", ql.frame_ffn),
            ("frame_w1", ql.frame_w1),
            ("frame_w3", ql.frame_w3),
            ("frame_w2", ql.frame_w2),
            ("out_scale_op", ql.out_scale_op),
            ("out_scale_ffn", ql.out_scale_ffn),
        ]:
            if mod is None:
                continue
            for pname, p in mod.named_parameters():
                key = f"L{lidx}.{name}.{pname}"
                if key in adapters:
                    p.data.copy_(adapters[key].float())
                    loaded += 1
        ql.eval()
        # Materialize Butterfly Givens stages into exact single-bmm SO(64) matrices for fast CPU inference!
        for f in ql.gauge_frames():
            if hasattr(f, "materialize_for_inference"):
                f.materialize_for_inference(dtype=torch.float32)
        qlayers.append(ql)
    _cache_frozen_m6_for_fast_cpu_decode(qlayers)
    print(f"[eval] Loaded {loaded} adapter tensors (use_positive_output_scale={use_pos_scale}) + materialized single-bmm + cached M6 fp32.", flush=True)
    return qlayers, blob


@torch.no_grad()
def eval_split_and_snaps(
    qlayers: list[CachedSheafQOFTLfm3Layer],
    tokens: torch.Tensor,
    h_ref_bf16: torch.Tensor,
    embed_w: torch.Tensor,
    norm_head: RMSNorm,
    lm_w: torch.Tensor,
    cfg: Lfm3MinimalConfig,
    collect_snaps: bool = False,
    desc: str = "Eval",
) -> tuple[dict[str, float], list[torch.Tensor] | None]:
    N, T = tokens.shape
    device = torch.device("cpu")
    pos = torch.arange(T).unsqueeze(0)
    rope = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.float32) for lt in ("full_attention", "sliding_attention")}
    h = F.embedding(tokens, embed_w)
    sub_tokens = 256
    step_tok = max((N * T) // sub_tokens, 1)
    snaps: list[torch.Tensor] | None = [] if collect_snaps else None

    for lyr in tqdm(qlayers, desc=desc):
        outs = []
        for b0 in range(0, N, 4):
            outs.append(lyr(h[b0 : b0 + 4], rope_cache=rope))
        h = torch.cat(outs, dim=0)
        if snaps is not None:
            flat = h.reshape(-1, h.shape[-1])[::step_tok][:sub_tokens].clone()
            snaps.append(flat.float().cpu())

    tot_kl = tot_nll = top1_ok = 0.0
    n_toks = 0
    bf16_flips = gated_flips = 0
    tight_recomp = 0.0
    tot_pos = 0
    for i in range(N):
        hs = norm_head(h[i : i + 1])
        ht = norm_head(h_ref_bf16[i : i + 1].float())
        ls_fp32 = F.linear(hs, lm_w).float()
        lt_fp32 = F.linear(ht, lm_w).float()
        log_ps = F.log_softmax(ls_fp32[0], dim=-1)
        log_pt = F.log_softmax(lt_fp32[0], dim=-1)
        tot_kl += float((log_pt.exp() * (log_pt - log_ps)).sum().item())
        top1_ok += float((ls_fp32[0].argmax(dim=-1) == lt_fp32[0].argmax(dim=-1)).float().sum().item())
        tot_nll += float(F.cross_entropy(ls_fp32[0, :-1], tokens[i, 1:], reduction="sum").item())
        n_toks += T - 1

        # Margin-Gated FP32 lm_head check vs BF16 head (Du et al. arXiv:2609.26621v1)
        ls_bf16 = F.linear(hs.to(torch.bfloat16), lm_w.to(torch.bfloat16)).float()
        ls_gated, gstats = margin_gated_fp32_head_logits(hs, lm_w, margin_tau=0.25)
        arg_fp32 = ls_fp32[0].argmax(dim=-1)
        bf16_flips += int((ls_bf16[0].argmax(dim=-1) != arg_fp32).sum().item())
        gated_flips += int((ls_gated[0].argmax(dim=-1) != arg_fp32).sum().item())
        tight_recomp += gstats["n_tight_recomputed"]
        tot_pos += T

    metrics = {
        "kl": tot_kl / max(N * T, 1),
        "ppl": math.exp(min(tot_nll / max(n_toks, 1), 30.0)),
        "top1_pct": 100.0 * top1_ok / max(N * T, 1),
        "bf16_head_flips": bf16_flips,
        "margin_gated_flips": gated_flips,
        "margin_gated_tight_pct": 100.0 * tight_recomp / max(tot_pos, 1),
    }
    return metrics, snaps


async def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--m6_ckpt", type=str, default="../model/voltron_m6_g32_packed.pt")
    ap.add_argument("--adapter_ckpt", type=str, default="../model/voltron_v8_cagrad_margin_24l_adapter.pt")
    ap.add_argument("--run_name", type=str, default="v8_CAGrad_PosScale_OPQSpec_24L_CPU")
    ap.add_argument("--out_json", type=str, default="results/v8_cagrad_margin_24l_eval.json")
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 8)
    t_all = time.perf_counter()
    snap_dir = resolve_clean_bf16_snapshot()
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(snap_dir)

    edges = torch.load("v5_cache/voltron_11_edge_tensors_bf16.pt", map_location="cpu", weights_only=False)
    embed_w = edges["model.embed_tokens.weight"].float()
    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
    norm_head.weight = nn.Parameter(edges["model.embedding_norm.weight"].float(), requires_grad=False)
    lm_w = edges["lm_head.weight"].float()
    del edges

    qlayers, blob = load_v8_adapter_layers(args.m6_ckpt, args.adapter_ckpt, cfg)
    max_ortho = float(max(f.ortho_error() for ql in qlayers for f in ql.gauge_frames()))
    min_det = float(min(f.min_det() for ql in qlayers for f in ql.gauge_frames()))
    scale_vals = [s.scale_values().detach().float() for ql in qlayers for s in ql.output_scales()]
    scale_stats = {}
    if scale_vals:
        cat_s = torch.cat(scale_vals)
        scale_stats = {
            "scale_min": float(cat_s.min().item()),
            "scale_mean": float(cat_s.mean().item()),
            "scale_max": float(cat_s.max().item()),
            "scale_std": float(cat_s.std().item()),
        }

    # 1. Disjoint Val + Sheaf snaps + Held-out Test WikiText-2
    tp_val = torch.load("data/tokens_calib_v2_expanded.pt", weights_only=True)
    val_tokens = tp_val["val_tokens"]
    h_val_bf16 = torch.load("data/bf16_val_hfinal.pt", weights_only=True)
    tp_ev = torch.load("data/tokens_calib_eval.pt", weights_only=True)
    eval_tokens = tp_ev["eval_tokens"]
    h_eval_bf16 = torch.load("data/bf16_eval_hfinal.pt", weights_only=True)

    val_m, snaps_stu = eval_split_and_snaps(qlayers, val_tokens, h_val_bf16, embed_w, norm_head, lm_w, cfg, collect_snaps=True, desc=f"{args.run_name} Val")
    test_m, _ = eval_split_and_snaps(qlayers, eval_tokens, h_eval_bf16, embed_w, norm_head, lm_w, cfg, collect_snaps=False, desc=f"{args.run_name} Test")

    # 2. Cellular Sheaf SO(64)/SO(32)/O3 + Hodge R-index Audit
    snaps_bf16 = torch.load("v5_cache/snaps_bf16_val256.pt", weights_only=True)
    sheaf_v5 = audit_so_sheaf_coherence_v5(snaps_stu, snaps_bf16)
    so64_w = float(sheaf_v5["SO_64"]["mean_weighted_so_transport_dist"])
    so32_d = float(sheaf_v5["SO_32_conditioned"]["mean_so_transport_dist"])
    o3_hol = float(sheaf_v5["SO_32_conditioned"]["mean_holonomy_diff_O3"])
    hodge_r = float(sheaf_v5.get("hodge_r_index_SO32", float("nan")))

    # 3. Full 24 Verifiable Tasks (temp=0, exact FP32 lm_head = same as Margin-Gated FP32 at boundary)
    del embed_w, norm_head, lm_w
    gc.collect()
    runner = HybridResidentRunner(
        cfg, sf_path, qlayers,
        gpu_layer_count=0,
        lm_head_on_gpu=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    tasks24 = build_verifiable_tasks_24()
    cap = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{args.run_name} 24-tasks (CPU fp32)")
    runner.cleanup()

    details = cap["details"]
    n_strict = sum(1 for d in details if d["passed"])
    n_sem = semantic_pass_24(details)
    math_ok = sum(1 for d in details if d["category"] == "math" and d["passed"])
    code_ok = sum(1 for d in details if d["category"] == "code" and d["passed"])
    logic_ok = sum(1 for d in details if d["category"] == "logic" and d["passed"])

    bf16_base = json.load(open("data/baseline_bf16_24tasks.json"))
    bf16_pass = {d["id"]: bool(d["passed"]) for d in bf16_base["details"]}
    lost = [d["id"] for d in details if bf16_pass.get(d["id"], False) and not d["passed"]]
    gained = [d["id"] for d in details if (not bf16_pass.get(d["id"], False)) and d["passed"]]

    gate = check_joint_promotion_gate(n_strict, so32_d, o3_hol)
    adapter_mb = os.path.getsize(args.adapter_ckpt) / 1e6

    result = {
        "run_name": args.run_name,
        "adapter_ckpt": args.adapter_ckpt,
        "adapter_mb": round(adapter_mb, 3),
        "ppl_test": round(test_m["ppl"], 4),
        "kl_test": round(test_m["kl"], 5),
        "top1_test_pct": round(test_m["top1_pct"], 3),
        "ppl_val": round(val_m["ppl"], 4),
        "kl_val": round(val_m["kl"], 5),
        "top1_val_pct": round(val_m["top1_pct"], 3),
        "test_bf16_head_flips": test_m["bf16_head_flips"],
        "test_margin_gated_flips": test_m["margin_gated_flips"],
        "test_margin_gated_tight_pct": round(test_m["margin_gated_tight_pct"], 2),
        "n_passed_24_strict": n_strict,
        "n_passed_24_semantic": n_sem,
        "math_passed": math_ok,
        "code_passed": code_ok,
        "logic_passed": logic_ok,
        "lost_vs_bf16": lost,
        "gained_vs_bf16": gained,
        "gen_tok_per_s_cpu": round(float(cap["gen_tok_per_s"]), 3),
        "max_ortho_err": max_ortho,
        "min_det": min_det,
        "positive_output_scale_stats": scale_stats,
        "so64_weighted_dist": round(so64_w, 5),
        "so32_conditioned_dist": round(so32_d, 5),
        "o3_holonomy_diff": round(o3_hol, 5),
        "hodge_r_index_SO32": hodge_r,
        "joint_promotion_gate": gate,
        "sheaf_v5": sheaf_v5,
        "details_24": details,
        "eval_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # Record into canonical Qualia runtime table
    tbl = qualia.table("voltron-v8-cpu-campaign", title="Voltron 1.1 Mini v8 24L CPU campaign vs v5/BF16")
    await tbl.write(
        [{
            "method": args.run_name,
            "ppl_test": float(test_m["ppl"]),
            "ppl_val": float(val_m["ppl"]),
            "kl_test": float(test_m["kl"]),
            "kl_val": float(val_m["kl"]),
            "top1_test_pct": float(test_m["top1_pct"]),
            "n_passed_24_strict": int(n_strict),
            "n_passed_24_semantic": int(n_sem),
            "code_passed": int(code_ok),
            "math_passed": int(math_ok),
            "so64_wdist": float(so64_w),
            "so32_dist": float(so32_d),
            "o3_holonomy": float(o3_hol),
            "bf16_head_flips": int(test_m["bf16_head_flips"]),
            "margin_gated_flips": int(test_m["margin_gated_flips"]),
            "adapter_mb": float(adapter_mb),
            "max_ortho_err": float(max_ortho),
            "promoted_joint_gate": bool(gate["promoted"]),
        }],
        row_ids=[args.run_name],
    )
    print(
        f"\n>>> [{args.run_name}] test PPL={test_m['ppl']:.2f} (val={val_m['ppl']:.2f}) | "
        f"test KL={test_m['kl']:.4f} | Top1={test_m['top1_pct']:.2f}% | "
        f"24-task={n_strict}/24 strict ({n_sem}/24 sem; code={code_ok}/8, math={math_ok}/8, logic={logic_ok}/8) | "
        f"SO64_w={so64_w:.4f} | SO32={so32_d:.4f} | O3={o3_hol:.4f} | "
        f"head_flips BF16={test_m['bf16_head_flips']} -> MarginGated={test_m['margin_gated_flips']} ({test_m['margin_gated_tight_pct']:.1f}% tight) | "
        f"PROMOTED={gate['promoted']} | lost={lost} | gained={gained}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
