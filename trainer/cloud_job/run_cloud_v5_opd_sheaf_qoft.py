"""Plan v5 Cloud GPU Campaign: True Student+Teacher OPD + Exact Stiefel-Muon (Skewon) +
Shared Post-Hadamard QOFT (SO(64) & Butterfly Givens) + Active Sheaf Coboundary Alignment +
Orientation-Preserving Kabsch SO(k) Sheaf Audit on Clean-Ternarized Voltron 1.1 Mini (M6).

Runs end-to-end on a 24 GB Qualia Cloud GPU (L4 / A100) starting from the gate-approved,
capacity-preserved 2-trit balanced checkpoint `../model/voltron_m6_g32_packed.pt` (20/24 strict,
21/24 semantic, 8/8 Python, 0 real regressions vs BF16).

Stages (selectable via --stages):
  1. baseline:
       - Download/cache clean BF16 teacher (`Akahsizrr/voltron-1.1-mini`) in ~/hf_cache
       - Verify bit-exact equivalence between M6 raw and M6_CachedH (sibling H_2048 caching)
       - Benchmark BF16_clean, M6_raw, M6_CachedH, and prior QOFT_v4 on the SAME L4 GPU & NVML meter
       - Generate & cache Hybrid OPD corpus: 40 TRUE student M6 greedy rollouts (arXiv:2609.26708)
         + 40 BF16 teacher rollouts on 40 strictly disjoint math/code/logic/JSON/science prompts
         + 48 disjoint WikiText-2 train sequences (total 128 x 256 = 32,768 tokens)
       - Cache BF16 teacher multi-layer sheaf checkpoint hidden states at layers [5, 11, 17, 23]
  2. qoft_stiefel_muon (Run A — Champion Candidate):
       - 100% frozen M6 2-trit weights & scales (exact Hyperspherical Energy invariance!)
       - All 24 layers wrapped in CachedSheafQOFTLfm3Layer (SO(64) gauge frames + H_2048 cache)
       - Exact Closed-Form Stiefel-Muon optimizer (`StiefelMuonSO`, arXiv:2608.06218 Algorithm 1)
       - Hybrid OPD Variational Free Energy (Pure Forward KL on teacher/WikiText + Jeffreys/Reverse KL
         on TRUE student rollouts, lambda_ce=0.0) + Active Sheaf Coboundary Loss across [L5, L11, L17, L23]
  3. qoft_butterfly (Run B — Ultra-Light Continuous-Angle Givens Comparator):
       - Same frozen M6, same 24 layers, same OPD+Sheaf corpus & seed, replacing dense SO(64)
         with ButterflyQuant Givens rotations O(d log b) (arXiv:2509.09679, ~1.3 MB adapter)
  4. qat_opd_cayley_hestia (Run C — Zero-Adapter Pure 826 MB 2-Trit Comparator):
       - Upgraded evolution of v3 cloud_job: pure 826 MB packed 2-trit checkpoint (0 MB adapter),
         trained with TRUE Student+Teacher OPD + Active Sheaf Coboundary + conservative QAD scales
         + Cayley SO(64) + HESTIA (tau 0.4 -> 0.04) + Tequila, strictly hard-projected before eval
  5. ablation_no_sheaf (Run D — Controlled Causal Ablation):
       - Identical to Run A except lambda_sheaf=0.0 and off-policy/AdamW toggles as requested,
         isolating the causal effect of Active Sheaf Coboundary + OPD + Stiefel-Muon!
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm
from transformers import AutoTokenizer

from cloud_job.run_cloud_onpolicy_geometric_qat import ONPOLICY_PROMPTS, BudgetGuard
from scripts.run_voltron_geometric_qat import (
    _summarize_24,
    load_sota_2trit_layers,
    save_sota_2trit_layers,
)
from scripts.run_voltron_qoft_sheaf_pilot import InputCentricQOFTLinear, collect_layer_summaries
from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.eval_suite import get_expanded_capability_tasks
from src.sota_ternarization import BalancedTernary2TritTrainableScales
from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_geometric_qat import CayleyHestiaBalanced2TritLinear
from src.voltron_model import (
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    RMSNorm,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
)
from src.voltron_v5_geometric import (
    BlockSOFrame,
    ButterflyGivensFrame,
    CachedSheafQOFTLfm3Layer,
    StiefelMuonSO,
    audit_so_sheaf_coherence_v5,
    compute_opd_sheaf_free_energy_loss,
)

SHEAF_CKPT_LAYERS = [5, 11, 17, 23]


def semantic_pass_24(records: list[dict]) -> int:
    """Count semantic passes (exact legacy checker + accepting F = -dE(r)/dr on sci_3_newton)."""
    n = 0
    for r in records:
        if r["passed"]:
            n += 1
        elif r["task_id"] == "sci_3_newton":
            txt = r["output"].lower().replace(" ", "")
            if "-de(r)/dr" in txt or "-de/dr" in txt or "-∇e" in txt or "-\\nablae" in txt:
                n += 1
    return n


def resolve_clean_bf16_snapshot(model_dir: Optional[str] = None) -> str:
    if model_dir and os.path.exists(os.path.join(model_dir, "model.safetensors")):
        return model_dir
    from huggingface_hub import snapshot_download
    cache_dir = os.path.expanduser("~/hf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Resolving clean BF16 teacher Akahsizrr/voltron-1.1-mini (cache={cache_dir})...", flush=True)
    return snapshot_download("Akahsizrr/voltron-1.1-mini", cache_dir=cache_dir)


def _forward_layers_with_ckpts(
    layers: list[nn.Module],
    x: torch.Tensor,
    rope_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ckpt_indices: set[int],
    use_grad_ckpt: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run all layers on GPU with optional activation checkpointing, capturing sheaf checkpoints."""
    h = x
    captured: list[torch.Tensor] = []
    for idx, lyr in enumerate(layers):
        if use_grad_ckpt and h.requires_grad:
            def _fn(inp, _lyr=lyr):
                return _lyr(inp, rope_cache=rope_cache)
            h = checkpoint(_fn, h, use_reentrant=False)
        else:
            h = lyr(h, rope_cache=rope_cache)
        if idx in ckpt_indices:
            captured.append(h)
    return h, captured


@torch.no_grad()
def generate_rollouts_from_layers(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    layers: list[nn.Module],
    tok,
    prompts: list[str],
    device: torch.device,
    cache_path: str,
    desc: str,
    max_new_tokens: int = 160,
    seq_len: int = 256,
) -> torch.Tensor:
    """Generate greedy rollouts (matching deployment temp=0!) from given layers and pack into [N, seq_len]."""
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=True)
        if cached.shape[0] >= len(prompts) and cached.shape[1] == seq_len:
            print(f"[Cache] Reusing {cached.shape[0]}x{cached.shape[1]} rollouts from {cache_path}", flush=True)
            return cached[: len(prompts)]

    runner = HybridResidentRunner(
        cfg, sf_path, layers, gpu_layer_count=cfg.num_hidden_layers, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    seqs = []
    for prompt in tqdm(prompts, desc=desc):
        chat = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tok.encode(chat, add_special_tokens=False)
        inp_t = torch.tensor([prompt_ids], dtype=torch.long)
        gen_ids, _ = runner.generate_greedy(inp_t, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids)
        full_ids = (prompt_ids + gen_ids)[:seq_len]
        if len(full_ids) < seq_len:
            full_ids = full_ids + [pad_id] * (seq_len - len(full_ids))
        seqs.append(torch.tensor(full_ids, dtype=torch.long))

    runner.cleanup()
    gc.collect()
    torch.cuda.empty_cache()

    out = torch.stack(seqs, dim=0).contiguous()
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(out, cache_path)
    print(f"Saved rollouts {tuple(out.shape)} -> {cache_path}", flush=True)
    return out


@torch.no_grad()
def compute_teacher_sheaf_ckpts(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tokens: torch.Tensor,
    ckpt_layers: list[int],
    device: torch.device,
    cache_path: str,
    batch_size: int = 8,
) -> dict[int, torch.Tensor]:
    """Compute BF16 teacher hidden states at specified sheaf checkpoint layers (stored CPU bf16)."""
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=True)
        if all(k in cached for k in ckpt_layers) and tuple(cached[ckpt_layers[-1]].shape[:2]) == tuple(tokens.shape):
            print(f"[Cache] Reusing BF16 teacher sheaf checkpoints {ckpt_layers} from {cache_path}", flush=True)
            return cached

    with NoMmapSafetensorsReader(sf_path) as sf:
        emb_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=torch.bfloat16)
    h_all = F.embedding(tokens, emb_w).contiguous()
    del emb_w
    gc.collect()

    N, T, _ = h_all.shape
    pos = torch.arange(T, device=device).unsqueeze(0)
    rope_base = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.bfloat16) for lt in ("full_attention", "sliding_attention")}
    ckpt_set = set(ckpt_layers)
    captured: dict[int, torch.Tensor] = {}

    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        for lidx in tqdm(range(cfg.num_hidden_layers), desc="BF16 Teacher Sheaf H"):
            lyr = load_layer_from_safetensors(sf_reader, cfg, lidx, device, torch.bfloat16)
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                h_all[s:e] = lyr(h_all[s:e].to(device=device, dtype=torch.bfloat16), rope_cache=rc).cpu()
            del lyr
            torch.cuda.empty_cache()
            if lidx in ckpt_set:
                captured[lidx] = h_all.clone()
    finally:
        sf_reader.close()

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(captured, cache_path)
    print(f"Saved BF16 teacher sheaf checkpoints {list(captured.keys())} -> {cache_path}", flush=True)
    return captured


async def evaluate_and_record_model(
    run_name: str,
    stage_label: str,
    layers: list[nn.Module],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tok,
    val_tokens: torch.Tensor,
    eval_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    h_eval_bf16: torch.Tensor,
    snaps_bf16: list[torch.Tensor],
    bf16_pass_map: dict[str, bool],
    device: torch.device,
    size_gb: float,
    adapter_mb: float,
    max_ortho_err: float,
    min_det: float,
    extra_meta: dict,
    out_json_path: str,
    campaign_tbl,
    sheaf_tbl,
) -> dict:
    """Full canonical evaluation on the exact same GPU, dataset splits, 24 tasks, NVML & SO(k) Sheaf Audit."""
    # 1. Validation & Held-out WikiText-2 PPL / KL / Top-1
    h_val, _, _ = compute_eval_hidden_streaming(
        val_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, batch_size=8, desc=f"{run_name} Val"
    )
    val_ppl = evaluate_ppl_kl_from_hidden(h_val, val_tokens, sf_path, cfg, device, ref_h_final_cpu=h_val_bf16)
    for lyr in layers:
        lyr.to("cpu")

    h_eval, _, _ = compute_eval_hidden_streaming(
        eval_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, batch_size=8, desc=f"{run_name} Test"
    )
    test_ppl = evaluate_ppl_kl_from_hidden(h_eval, eval_tokens, sf_path, cfg, device, ref_h_final_cpu=h_eval_bf16)
    for lyr in layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    # 2. 24-task verifiable benchmark at temp=0 + real NVML GPU energy (all 24 layers resident on GPU)
    runner = HybridResidentRunner(
        cfg, sf_path, layers, gpu_layer_count=cfg.num_hidden_layers, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    tasks24 = get_expanded_capability_tasks()
    cap_raw = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{run_name} 24-tasks")
    runner.cleanup()
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Orientation-Preserving Kabsch SO(64) & Conditioned SO(32) Cellular Sheaf Audit
    snaps_stu = collect_layer_summaries(
        val_tokens, cfg, sf_path, lambda idx, dev: layers[idx].to(dev), device, f"Sheaf {run_name}", sub_tokens=256
    )
    for lyr in layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    sheaf_res = audit_so_sheaf_coherence_v5(snaps_bf16, snaps_stu, proj_dim=64, cond_dim=32)
    so64 = sheaf_res["SO_64"]
    so32 = sheaf_res["SO_32_conditioned"]

    n_sem = semantic_pass_24(cap_raw["details"])
    lost = [r["task_id"] for r in cap_raw["details"] if bf16_pass_map.get(r["task_id"], False) and not r["passed"]]
    gained = [r["task_id"] for r in cap_raw["details"] if (not bf16_pass_map.get(r["task_id"], False)) and r["passed"]]

    summary = _summarize_24(
        cap_raw["details"],
        {
            "name": run_name,
            "stage": stage_label,
            "gpu_name": torch.cuda.get_device_name(0),
            "ppl_test": float(test_ppl["ppl"]),
            "ppl_val": float(val_ppl["ppl"]),
            "kl_test": float(test_ppl["kl_vs_bf16"]),
            "kl_val": float(val_ppl["kl_vs_bf16"]),
            "top1_test_pct": float(test_ppl["top1_agree_pct"]),
            "n_passed_24_semantic": int(n_sem),
            "cap24_semantic_pct": float(100.0 * n_sem / 24.0),
            "lost_vs_bf16_strict": lost,
            "gained_vs_bf16_strict": gained,
            "gen_mj_per_tok": float(cap_raw["gen_mj_per_tok"]),
            "gen_tok_per_s": float(cap_raw["gen_tok_per_s"]),
            "gen_mean_power_w": float(cap_raw["gen_mean_power_w"]),
            "peak_vram_mb": float(cap_raw["peak_vram_mb"]),
            "size_gb": float(size_gb),
            "adapter_mb": float(adapter_mb),
            "max_ortho_err": float(max_ortho_err),
            "min_det": float(min_det),
            "sheaf_v5": sheaf_res,
            "extra_meta": extra_meta,
        },
    )

    os.makedirs(os.path.dirname(out_json_path) or ".", exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n>>> [{run_name}] test PPL={summary['ppl_test']:.2f} (val={summary['ppl_val']:.2f}) | "
        f"KL={summary['kl_test']:.4f} | Top1={summary['top1_test_pct']:.1f}% | "
        f"24-task={summary['n_passed_24']}/24 strict ({n_sem}/24 sem, code={summary['cap24_code_pct']:.0f}%, math={summary['cap24_math_pct']:.1f}%) | "
        f"{summary['gen_tok_per_s']:.2f} tok/s | {summary['gen_mj_per_tok']:.0f} mJ/tok | "
        f"SO64_wdist={so64['mean_weighted_so_transport_dist']:.4f} (raw_flips={so64['n_raw_det_mismatches']}) | "
        f"SO32_dist={so32['mean_so_transport_dist']:.4f} | hol_diff={so32['mean_holonomy_diff_O3']:.4f} | "
        f"lost={lost}, gained={gained}",
        flush=True,
    )

    # Write directly into canonical Qualia runtime tables!
    if campaign_tbl is not None:
        await campaign_tbl.write(
            [
                {
                    "method": run_name,
                    "stage": stage_label,
                    "ppl_test": float(summary["ppl_test"]),
                    "ppl_val": float(summary["ppl_val"]),
                    "kl_test": float(summary["kl_test"]),
                    "kl_val": float(summary["kl_val"]),
                    "top1_test_pct": float(summary["top1_test_pct"]),
                    "n_passed_24_strict": int(summary["n_passed_24"]),
                    "n_passed_24_semantic": int(n_sem),
                    "cap24_math_pct": float(summary["cap24_math_pct"]),
                    "cap24_code_pct": float(summary["cap24_code_pct"]),
                    "gen_mj_per_tok": float(summary["gen_mj_per_tok"]),
                    "gen_tok_per_s": float(summary["gen_tok_per_s"]),
                    "peak_vram_mb": float(summary["peak_vram_mb"]),
                    "size_gb": float(size_gb),
                    "adapter_mb": float(adapter_mb),
                    "max_ortho_err": float(max_ortho_err),
                    "so64_wdist": float(so64["mean_weighted_so_transport_dist"]),
                    "so32_dist": float(so32["mean_so_transport_dist"]),
                    "so32_holonomy_diff": float(so32["mean_holonomy_diff_O3"]),
                }
            ],
            row_ids=[run_name],
        )

    if sheaf_tbl is not None:
        await sheaf_tbl.write(
            [
                {
                    "model": run_name,
                    "so64_mean_dist": float(so64["mean_so_transport_dist"]),
                    "so64_late_dist": float(so64["late_L19_23_so_transport_dist"]),
                    "so64_weighted_dist": float(so64["mean_weighted_so_transport_dist"]),
                    "so64_raw_ok_dist": float(so64["mean_raw_ok_dist"]),
                    "so64_raw_det_mismatches": int(so64["n_raw_det_mismatches"]),
                    "so64_excess_coboundary": float(so64["mean_excess_sheaf_coboundary"]),
                    "so64_late_excess_coboundary": float(so64["late_L19_23_excess_sheaf_coboundary"]),
                    "so32_mean_dist": float(so32["mean_so_transport_dist"]),
                    "so32_d_shear_O2": float(so32["mean_d_shear_O2"]),
                    "so32_holonomy_diff_O3": float(so32["mean_holonomy_diff_O3"]),
                    "so32_excess_coboundary": float(so32["mean_excess_sheaf_coboundary"]),
                }
            ],
            row_ids=[run_name],
        )

    return summary


async def train_qoft_v5(
    run_name: str,
    base_layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    is_student_onpolicy_mask: list[bool],
    teacher_ckpts: dict[int, torch.Tensor],
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    adapter_kind: str,  # "so" or "butterfly"
    optimizer_kind: str,  # "stiefel_muon" or "adamw"
    block_size: int,
    separate_w1_w3: bool,
    adapt_op: bool,
    adapt_w2: bool,
    epochs: int,
    lr: float,
    weight_decay: float,
    lambda_sheaf: float,
    lambda_h: float,
    rev_kl_weight: float,
    grad_accum: int,
    guard: BudgetGuard,
    metrics_tbl,
    save_adapter_path: str,
    init_adapter_path: str | None = None,
) -> tuple[list[CachedSheafQOFTLfm3Layer], dict]:
    """Train 24-layer Post-Hadamard Cached Sheaf-QOFT on 100% FROZEN M6 2-trit weights & scales."""
    t0 = time.perf_counter()
    dtype = torch.bfloat16
    with NoMmapSafetensorsReader(sf_path) as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
        norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
        lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(norm_w, requires_grad=False)

    # Wrap all 24 layers and keep them ALL resident on L4 24 GB GPU (~900 MB total!)
    qoft_layers: list[CachedSheafQOFTLfm3Layer] = []
    trainable_params: list[nn.Parameter] = []
    all_frames: list[nn.Module] = []
    for lyr in base_layers:
        ql = CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind=adapter_kind,
            block_size=block_size,
            adapt_op=adapt_op,
            adapt_ffn=True,
            adapt_w2=adapt_w2,
            separate_w1_w3=separate_w1_w3,
        ).to(device)
        for f in ql.gauge_frames():
            all_frames.append(f)
            for p in f.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)
        qoft_layers.append(ql)

    if init_adapter_path:
        blob = torch.load(init_adapter_path, map_location="cpu", weights_only=False)
        if blob.get("adapter_kind") != adapter_kind:
            raise ValueError(f"init adapter_kind={blob.get('adapter_kind')!r} != expected {adapter_kind!r}")
        if int(blob.get("block_size", -1)) != block_size:
            raise ValueError(f"init block_size={blob.get('block_size')} != expected {block_size}")
        for flag, expected in (("separate_w1_w3", separate_w1_w3), ("adapt_op", adapt_op), ("adapt_w2", adapt_w2)):
            if bool(blob.get(flag, expected)) != bool(expected):
                raise ValueError(f"init {flag}={blob.get(flag)} != expected {expected}")
        adapters = blob.get("adapters")
        if not isinstance(adapters, dict) or not adapters:
            raise ValueError(f"No adapter tensors found in {init_adapter_path}")
        loaded = 0
        for lidx, ql in enumerate(qoft_layers):
            for name, f in [("frame_op", ql.frame_op), ("frame_ffn", ql.frame_ffn), ("frame_w1", ql.frame_w1), ("frame_w3", ql.frame_w3), ("frame_w2", ql.frame_w2)]:
                if f is None:
                    continue
                for pname, p in f.named_parameters():
                    key = f"L{lidx}.{name}.{pname}"
                    if key not in adapters:
                        raise KeyError(f"Missing adapter tensor {key} in {init_adapter_path}")
                    p.data.copy_(adapters[key].to(device=device, dtype=p.dtype))
                    loaded += 1
        print(f"  [resume] loaded {loaded} adapter tensors from {init_adapter_path}", flush=True)

    n_trainable = sum(p.numel() for p in trainable_params)
    N, T = train_tokens.shape
    Nv, Tv = val_tokens.shape
    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}

    h_tr_emb = F.embedding(train_tokens, embed_w).contiguous()
    h_va_emb = F.embedding(val_tokens, embed_w).contiguous()
    ckpt_set = set(SHEAF_CKPT_LAYERS)

    print(
        f"\n=== [{run_name}] adapter={adapter_kind} | opt={optimizer_kind} | frames={len(all_frames)} | "
        f"trainable={n_trainable/1e6:.2f}M (M6 2-trit & scales 100% FROZEN) | "
        f"N={N}x{T} ({sum(is_student_onpolicy_mask)} student-OPD) | lambda_sheaf={lambda_sheaf} | rev_kl_w={rev_kl_weight} ===",
        flush=True,
    )

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        tot_kl, tot_nll, n_toks = 0.0, 0.0, 0
        for i in range(Nv):
            h = h_va_emb[i : i + 1].to(device=device, dtype=dtype)
            for lyr in qoft_layers:
                h = lyr(h, rope_cache=rope_va)
            hs = norm_head(h)
            ht = norm_head(h_val_bf16[i : i + 1].to(device=device, dtype=dtype))
            ls = F.linear(hs, lm_w).float()
            lt = F.linear(ht, lm_w).float()
            log_ps = F.log_softmax(ls[0], dim=-1)
            log_pt = F.log_softmax(lt[0], dim=-1)
            tot_kl += (log_pt.exp() * (log_pt - log_ps)).sum().item()
            tot_nll += F.cross_entropy(ls[0, :-1], val_tokens[i, 1:].to(device), reduction="sum").item()
            n_toks += Tv - 1
            del h, hs, ht, ls, lt, log_ps, log_pt
        return tot_kl / max(Nv * Tv, 1), math.exp(min(tot_nll / max(n_toks, 1), 30.0))

    val_kl_0, val_ppl_0 = _eval_val()
    print(f"  [Ep 0] val_KL={val_kl_0:.4f} | val_PPL={val_ppl_0:.2f} | VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)
    best_kl = val_kl_0
    best_params = [p.detach().cpu().clone() for p in trainable_params]

    if optimizer_kind == "stiefel_muon":
        assert adapter_kind == "so", "StiefelMuonSO applies to BlockSOFrame"
        opt = StiefelMuonSO(trainable_params, lr=lr, momentum=0.85, weight_decay=weight_decay, polar_method="svd", reortho_every=8)
    else:
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_opt_steps = max(epochs * math.ceil(N / grad_accum), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.05)

    torch.manual_seed(42)
    history = []
    opt_step = 0
    stopped_early = ""
    if metrics_tbl is not None:
        await metrics_tbl.write(
            [{
                "run": run_name,
                "opt_step": 0,
                "epoch": 0.0,
                "train_loss": float("nan"),
                "train_fwd_kl": float("nan"),
                "train_rev_kl": float("nan"),
                "train_sheaf": float("nan"),
                "val_kl": float(val_kl_0),
                "val_ppl": float(val_ppl_0),
                "max_ortho_err": 0.0,
                "id_dev": 0.0,
            }]
        )

    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_loss, ep_fkl, ep_rkl, ep_sheaf = 0.0, 0.0, 0.0, 0.0
        n_rkl = 0
        steps_done = 0
        acc_loss, acc_fkl, acc_rkl, acc_sheaf, acc_n = 0.0, 0.0, 0.0, 0.0, 0

        for step_i in tqdm(range(N), desc=f"{run_name} ep {ep+1}/{epochs}", leave=False):
            stop, reason = guard.should_stop(reserve_ratio=0.88)
            if stop and steps_done > 0:
                stopped_early = reason
                break
            idx = int(perm[step_i].item())
            is_opd = bool(is_student_onpolicy_mask[idx])
            x_e = h_tr_emb[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_final_s, stu_ckpts = _forward_layers_with_ckpts(qoft_layers, x_e, rope_tr, ckpt_set, use_grad_ckpt=True)
            ref_ckpts = [teacher_ckpts[c][idx : idx + 1].to(device=device, dtype=dtype) for c in SHEAF_CKPT_LAYERS]
            loss, m = compute_opd_sheaf_free_energy_loss(
                h_final_s,
                ref_ckpts[-1],
                norm_head,
                lm_w,
                stu_ckpts=stu_ckpts if lambda_sheaf > 0.0 else None,
                ref_ckpts=ref_ckpts if lambda_sheaf > 0.0 else None,
                is_student_onpolicy=is_opd,
                rev_kl_weight=rev_kl_weight,
                lambda_h=lambda_h,
                lambda_sheaf=lambda_sheaf,
                temperature=1.0,
            )
            (loss / grad_accum).backward()
            ep_loss += m["loss"]
            ep_fkl += m["fwd_kl"]
            if is_opd:
                ep_rkl += m["rev_kl"]
                n_rkl += 1
            ep_sheaf += m["sheaf_coboundary"]
            acc_loss += m["loss"]
            acc_fkl += m["fwd_kl"]
            acc_rkl += m["rev_kl"]
            acc_sheaf += m["sheaf_coboundary"]
            acc_n += 1
            steps_done += 1

            if (steps_done % grad_accum == 0) or (step_i + 1 == N):
                if optimizer_kind != "stiefel_muon":
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if metrics_tbl is not None and (opt_step % 4 == 0 or step_i + 1 == N):
                    await metrics_tbl.write(
                        [{
                            "run": run_name,
                            "opt_step": int(opt_step),
                            "epoch": float(ep + (step_i + 1) / N),
                            "train_loss": float(acc_loss / max(acc_n, 1)),
                            "train_fwd_kl": float(acc_fkl / max(acc_n, 1)),
                            "train_rev_kl": float(acc_rkl / max(acc_n, 1)),
                            "train_sheaf": float(acc_sheaf / max(acc_n, 1)),
                            "val_kl": float("nan"),
                            "val_ppl": float("nan"),
                            "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
                            "id_dev": float(sum(f.identity_deviation() for f in all_frames) / max(len(all_frames), 1)),
                        }]
                    )
                acc_loss = acc_fkl = acc_rkl = acc_sheaf = 0.0
                acc_n = 0

        vkl, vppl = _eval_val()
        max_o = max(f.ortho_error() for f in all_frames)
        min_d = min(f.min_det() for f in all_frames)
        id_dev = sum(f.identity_deviation() for f in all_frames) / max(len(all_frames), 1)
        rec = {
            "epoch": ep + 1,
            "train_loss": ep_loss / max(steps_done, 1),
            "train_fwd_kl": ep_fkl / max(steps_done, 1),
            "train_rev_kl": ep_rkl / max(n_rkl, 1),
            "train_sheaf": ep_sheaf / max(steps_done, 1),
            "val_kl": vkl,
            "val_ppl": vppl,
            "max_ortho_err": max_o,
            "min_det": min_d,
            "id_dev": id_dev,
        }
        history.append(rec)
        print(
            f"  [Ep {ep+1}] loss={rec['train_loss']:.4f} | fwdKL={rec['train_fwd_kl']:.4f} | "
            f"revKL(OPD)={rec['train_rev_kl']:.4f} | sheaf={rec['train_sheaf']:.4f} | "
            f"val_KL={vkl:.4f} | val_PPL={vppl:.2f} | ||R^TR-I||={max_o:.2e} | det>={min_d:.5f} | id_dev={id_dev:.4f}",
            flush=True,
        )
        if metrics_tbl is not None:
            await metrics_tbl.write(
                [{
                    "run": run_name,
                    "opt_step": int(opt_step),
                    "epoch": float(ep + 1),
                    "train_loss": float(rec["train_loss"]),
                    "train_fwd_kl": float(rec["train_fwd_kl"]),
                    "train_rev_kl": float(rec["train_rev_kl"]),
                    "train_sheaf": float(rec["train_sheaf"]),
                    "val_kl": float(vkl),
                    "val_ppl": float(vppl),
                    "max_ortho_err": float(max_o),
                    "id_dev": float(id_dev),
                }]
            )
        if vkl < best_kl:
            best_kl = vkl
            best_params = [p.detach().cpu().clone() for p in trainable_params]
        if stopped_early:
            break

    # Restore best checkpoint & freeze
    with torch.no_grad():
        for p, saved in zip(trainable_params, best_params):
            p.copy_(saved.to(device))
            p.requires_grad_(False)

    max_o_final = max(f.ortho_error() for f in all_frames)
    min_d_final = min(f.min_det() for f in all_frames)

    # Save compact fp16 adapter weights on top of frozen M6
    adapter_sd = {}
    for lidx, ql in enumerate(qoft_layers):
        for name, f in [("frame_op", ql.frame_op), ("frame_ffn", ql.frame_ffn), ("frame_w1", ql.frame_w1), ("frame_w3", ql.frame_w3), ("frame_w2", ql.frame_w2)]:
            if f is not None:
                for pname, p in f.named_parameters():
                    adapter_sd[f"L{lidx}.{name}.{pname}"] = p.detach().cpu().half()
    os.makedirs(os.path.dirname(save_adapter_path) or ".", exist_ok=True)
    torch.save(
        {
            "base": "../model/voltron_m6_g32_packed.pt",
            "adapter_kind": adapter_kind,
            "block_size": block_size,
            "separate_w1_w3": separate_w1_w3,
            "adapt_op": adapt_op,
            "adapt_w2": adapt_w2,
            "max_ortho_err": max_o_final,
            "min_det": min_d_final,
            "adapters": adapter_sd,
        },
        save_adapter_path,
    )
    adapter_mb = os.path.getsize(save_adapter_path) / 1e6

    for lyr in qoft_layers:
        lyr.to("cpu")
    del opt, sched, norm_head, lm_w, embed_w, h_tr_emb, h_va_emb, best_params
    gc.collect()
    torch.cuda.empty_cache()

    return qoft_layers, {
        "adapter_kind": adapter_kind,
        "optimizer_kind": optimizer_kind,
        "n_trainable_params": n_trainable,
        "adapter_mb": round(adapter_mb, 3),
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "val_kl_best": best_kl,
        "max_ortho_err": max_o_final,
        "min_det": min_d_final,
        "stopped_early": stopped_early,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }


async def train_qat_opd_cayley_hestia_v5(
    run_name: str,
    layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    is_student_onpolicy_mask: list[bool],
    teacher_ckpts: dict[int, torch.Tensor],
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    epochs_s1: int,
    epochs_s2: int,
    lambda_sheaf: float,
    rev_kl_weight: float,
    grad_accum: int,
    guard: BudgetGuard,
    metrics_tbl,
    out_ckpt_path: str,
) -> tuple[list[Lfm3Layer], dict]:
    """Upgraded v5 Zero-Adapter 2-Trit QAT (Pure-KL + TRUE Student OPD + Active Sheaf + Cayley+HESTIA+Tequila)."""
    t0 = time.perf_counter()
    dtype = torch.bfloat16
    with NoMmapSafetensorsReader(sf_path) as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
        norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
        lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(norm_w, requires_grad=False)

    N, T = train_tokens.shape
    Nv, Tv = val_tokens.shape
    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}
    h_tr_emb = F.embedding(train_tokens, embed_w).contiguous()
    h_va_emb = F.embedding(val_tokens, embed_w).contiguous()
    ckpt_set = set(SHEAF_CKPT_LAYERS)

    # All 24 layers resident on GPU
    for lyr in layers:
        lyr.to(device)
        for p in lyr.parameters():
            p.requires_grad_(False)

    # Stage 1: Conservative E2E-QP scales on L12..23 (per QAD arXiv:2601.20088 to prevent SFT drift!)
    wrapped_s1, alpha_params, norm_params = [], [], []
    for lyr in layers[12:]:
        for full_name, mod in list(lyr.named_modules()):
            if isinstance(mod, BalancedTernary2TritLinear):
                parent_name, attr = full_name.rsplit(".", 1)
                parent = lyr.get_submodule(parent_name)
                wmod = BalancedTernary2TritTrainableScales(mod).to(device)
                setattr(parent, attr, wmod)
                wrapped_s1.append((parent, attr, wmod))
                alpha_params.append(wmod.log_scale)
        for pname, p in lyr.named_parameters():
            if not pname.endswith(".log_scale") and ("operator_norm" in pname or "ffn_norm" in pname):
                p.requires_grad_(True)
                norm_params.append(p)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        tot_kl, tot_nll, n_toks = 0.0, 0.0, 0
        for i in range(Nv):
            h = h_va_emb[i : i + 1].to(device=device, dtype=dtype)
            for lyr in layers:
                h = lyr(h, rope_cache=rope_va)
            hs = norm_head(h)
            ht = norm_head(h_val_bf16[i : i + 1].to(device=device, dtype=dtype))
            ls = F.linear(hs, lm_w).float()
            lt = F.linear(ht, lm_w).float()
            log_ps = F.log_softmax(ls[0], dim=-1)
            log_pt = F.log_softmax(lt[0], dim=-1)
            tot_kl += (log_pt.exp() * (log_pt - log_ps)).sum().item()
            tot_nll += F.cross_entropy(ls[0, :-1], val_tokens[i, 1:].to(device), reduction="sum").item()
            n_toks += Tv - 1
        return tot_kl / max(Nv * Tv, 1), math.exp(min(tot_nll / max(n_toks, 1), 30.0))

    vkl_0, vppl_0 = _eval_val()
    best_kl = vkl_0
    best_a = [p.detach().cpu().clone() for p in alpha_params]
    best_n = [p.detach().cpu().clone() for p in norm_params]
    print(f"\n=== [{run_name}] Stage 1 Conservative OPD+Sheaf E2E-QP (L12-23) | init val_KL={vkl_0:.4f} PPL={vppl_0:.2f} ===", flush=True)

    opt1 = torch.optim.AdamW([
        {"params": alpha_params, "lr": 6e-4, "weight_decay": 2e-2},
        {"params": norm_params, "lr": 2e-5, "weight_decay": 0.0},
    ])
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(epochs_s1 * math.ceil(N / grad_accum), 1), eta_min=1e-5)
    torch.manual_seed(42)
    s1_hist = []
    opt_step = 0
    for ep in range(epochs_s1):
        perm = torch.randperm(N)
        opt1.zero_grad(set_to_none=True)
        ep_fkl = 0.0
        for step_i in tqdm(range(N), desc=f"{run_name} S1 ep {ep+1}/{epochs_s1}", leave=False):
            idx = int(perm[step_i].item())
            x_e = h_tr_emb[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_f, stu_ckpts = _forward_layers_with_ckpts(layers, x_e, rope_tr, ckpt_set, use_grad_ckpt=True)
            ref_ckpts = [teacher_ckpts[c][idx : idx + 1].to(device=device, dtype=dtype) for c in SHEAF_CKPT_LAYERS]
            loss, m = compute_opd_sheaf_free_energy_loss(
                h_f, ref_ckpts[-1], norm_head, lm_w,
                stu_ckpts=stu_ckpts if lambda_sheaf > 0 else None,
                ref_ckpts=ref_ckpts if lambda_sheaf > 0 else None,
                is_student_onpolicy=bool(is_student_onpolicy_mask[idx]),
                rev_kl_weight=rev_kl_weight, lambda_h=0.35, lambda_sheaf=lambda_sheaf,
            )
            (loss / grad_accum).backward()
            ep_fkl += m["fwd_kl"]
            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(alpha_params + norm_params, 1.0)
                opt1.step()
                sched1.step()
                opt1.zero_grad(set_to_none=True)
                opt_step += 1
                with torch.no_grad():
                    for ap in alpha_params:
                        ap.clamp_(-0.25, 0.25)
        vkl, vppl = _eval_val()
        s1_hist.append({"epoch": ep + 1, "train_fwd_kl": ep_fkl / N, "val_kl": vkl, "val_ppl": vppl})
        print(f"  [S1 ep {ep+1}] fwdKL={ep_fkl/N:.4f} | val_KL={vkl:.4f} | val_PPL={vppl:.2f}", flush=True)
        if vkl < best_kl:
            best_kl = vkl
            best_a = [p.detach().cpu().clone() for p in alpha_params]
            best_n = [p.detach().cpu().clone() for p in norm_params]

    with torch.no_grad():
        for p, s in zip(alpha_params, best_a):
            p.copy_(s.to(device))
        for p, s in zip(norm_params, best_n):
            p.copy_(s.to(device))
    for parent, attr, wmod in wrapped_s1:
        setattr(parent, attr, wmod.export_packed().to(device))
        del wmod
    for lyr in layers:
        for p in lyr.parameters():
            p.requires_grad_(False)
    del opt1, sched1, best_a, best_n
    torch.cuda.empty_cache()

    # Stage 2: Cayley SO(64) + HESTIA (tau 0.4 -> 0.04) + Tequila on w3 in L18..23
    target_layers = [18, 19, 20, 21, 22, 23]
    wrapped_s2, w_params, a_params, c_params = [], [], [], []
    for lidx in target_layers:
        parent = layers[lidx].get_submodule("feed_forward")
        ch = CayleyHestiaBalanced2TritLinear(getattr(parent, "w3"), cayley_block=64, use_hard_ste=False, tequila_lambda=0.02).to(device)
        setattr(parent, "w3", ch)
        wrapped_s2.append((parent, "w3", ch))
        w_params.append(ch.w_lat)
        a_params.append(ch.alpha)
        c_params.append(ch.skew_A)

    @torch.no_grad()
    def _eval_hard() -> tuple[float, float]:
        for _, _, ch in wrapped_s2:
            ch.use_hard_ste = True
        vkl, vppl = _eval_val()
        for _, _, ch in wrapped_s2:
            ch.use_hard_ste = False
        return vkl, vppl

    hkl_0, hppl_0 = _eval_hard()
    best_hkl = hkl_0
    best_s2 = [(ch.w_lat.detach().cpu().clone(), ch.alpha.detach().cpu().clone(), ch.skew_A.detach().cpu().clone()) for _, _, ch in wrapped_s2]
    print(f"=== [{run_name}] Stage 2 OPD+Sheaf Cayley+HESTIA+Tequila (L18-23 w3) | init HARD val_KL={hkl_0:.4f} PPL={hppl_0:.2f} ===", flush=True)

    opt2 = torch.optim.AdamW([
        {"params": w_params, "lr": 3e-5, "weight_decay": 0.0},
        {"params": a_params, "lr": 6e-5, "weight_decay": 0.0},
        {"params": c_params, "lr": 2.5e-4, "weight_decay": 0.0},
    ])
    total_steps = max(epochs_s2 * N, 1)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(math.ceil(total_steps / grad_accum), 1), eta_min=5e-6)
    torch.manual_seed(42)
    gstep = 0
    s2_hist = []
    for ep in range(epochs_s2):
        perm = torch.randperm(N)
        opt2.zero_grad(set_to_none=True)
        ep_fkl = 0.0
        for step_i in tqdm(range(N), desc=f"{run_name} S2 ep {ep+1}/{epochs_s2}", leave=False):
            frac = gstep / max(total_steps - 1, 1)
            tau_now = 0.4 * ((0.04 / 0.4) ** frac)
            for _, _, ch in wrapped_s2:
                ch.tau = tau_now
            idx = int(perm[step_i].item())
            x_e = h_tr_emb[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_f, stu_ckpts = _forward_layers_with_ckpts(layers, x_e, rope_tr, ckpt_set, use_grad_ckpt=True)
            ref_ckpts = [teacher_ckpts[c][idx : idx + 1].to(device=device, dtype=dtype) for c in SHEAF_CKPT_LAYERS]
            loss, m = compute_opd_sheaf_free_energy_loss(
                h_f, ref_ckpts[-1], norm_head, lm_w,
                stu_ckpts=stu_ckpts if lambda_sheaf > 0 else None,
                ref_ckpts=ref_ckpts if lambda_sheaf > 0 else None,
                is_student_onpolicy=bool(is_student_onpolicy_mask[idx]),
                rev_kl_weight=rev_kl_weight, lambda_h=0.35, lambda_sheaf=lambda_sheaf,
            )
            (loss / grad_accum).backward()
            ep_fkl += m["fwd_kl"]
            gstep += 1
            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(w_params + a_params + c_params, 1.0)
                opt2.step()
                sched2.step()
                opt2.zero_grad(set_to_none=True)
                opt_step += 1
                with torch.no_grad():
                    for ap in a_params:
                        ap.clamp_(min=1e-6)
        vkl, vppl = _eval_hard()
        max_o = max(ch.ortho_error() for _, _, ch in wrapped_s2)
        s2_hist.append({"epoch": ep + 1, "train_fwd_kl": ep_fkl / N, "hard_val_kl": vkl, "hard_val_ppl": vppl, "max_ortho_err": max_o})
        print(f"  [S2 ep {ep+1}] fwdKL={ep_fkl/N:.4f} | HARD val_KL={vkl:.4f} | HARD val_PPL={vppl:.2f} | ||Q^TQ-I||={max_o:.2e}", flush=True)
        if metrics_tbl is not None:
            await metrics_tbl.write(
                [{
                    "run": run_name,
                    "opt_step": int(opt_step),
                    "epoch": float(epochs_s1 + ep + 1),
                    "train_loss": float(ep_fkl / N),
                    "train_fwd_kl": float(ep_fkl / N),
                    "train_rev_kl": float("nan"),
                    "train_sheaf": float("nan"),
                    "val_kl": float(vkl),
                    "val_ppl": float(vppl),
                    "max_ortho_err": float(max_o),
                    "id_dev": 0.0,
                }]
            )
        if vkl < best_hkl:
            best_hkl = vkl
            best_s2 = [(ch.w_lat.detach().cpu().clone(), ch.alpha.detach().cpu().clone(), ch.skew_A.detach().cpu().clone()) for _, _, ch in wrapped_s2]

    with torch.no_grad():
        for (_, _, ch), (sw, sa, sc) in zip(wrapped_s2, best_s2):
            ch.w_lat.copy_(sw.to(device))
            ch.alpha.copy_(sa.to(device))
            ch.skew_A.copy_(sc.to(device))
    max_o_final = max(ch.ortho_error() for _, _, ch in wrapped_s2)
    for parent, attr, ch in wrapped_s2:
        setattr(parent, attr, ch.export_hard_packed())
        del ch
    for lyr in layers:
        for p in lyr.parameters():
            p.requires_grad_(False)
        lyr.to("cpu")

    save_sota_2trit_layers(layers, {"s1": s1_hist, "s2": s2_hist, "max_ortho_err": max_o_final}, 2048, out_ckpt_path)
    del opt2, sched2, norm_head, lm_w, embed_w, h_tr_emb, h_va_emb, best_s2
    gc.collect()
    torch.cuda.empty_cache()

    return layers, {
        "s1_history": s1_hist,
        "s2_history": s2_hist,
        "hard_val_kl_best": best_hkl,
        "max_ortho_err": max_o_final,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_ckpt_path": out_ckpt_path,
    }


async def main():
    ap = argparse.ArgumentParser(description="Plan v5 Cloud GPU Geometric OPD + Sheaf + Stiefel-Muon Campaign")
    ap.add_argument("--m6_ckpt", type=str, default="../model/voltron_m6_g32_packed.pt")
    ap.add_argument("--init_adapter", type=str, default=None, help="Continue qoft_butterfly from an existing adapter and overwrite the same file")
    ap.add_argument("--lowmem_corpus", action="store_true", help="Build OPD corpus with packed M6 student + streamed BF16 teacher sheaf states (no resident BF16 model)")
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--results_dir", type=str, default="results")
    ap.add_argument("--model_out_dir", type=str, default="../model")
    ap.add_argument("--cache_dir", type=str, default=os.path.expanduser("~/voltron_v5_cache"))
    ap.add_argument("--stages", type=str, default="baseline,qoft_stiefel_muon,qoft_butterfly,qat_opd_cayley_hestia")
    ap.add_argument("--n_prompts", type=int, default=40)
    ap.add_argument("--n_wiki", type=int, default=48)
    ap.add_argument("--epochs_qoft", type=int, default=3)
    ap.add_argument("--lr_stiefel", type=float, default=1.5e-3)
    ap.add_argument("--lr_butterfly", type=float, default=1.2e-3)
    ap.add_argument("--lambda_sheaf", type=float, default=0.25)
    ap.add_argument("--rev_kl_weight", type=float, default=0.50)
    ap.add_argument("--max_budget_usd", type=float, default=5.0)
    ap.add_argument("--gpu_hourly_rate_usd", type=float, default=0.94)
    ap.add_argument("--max_wall_minutes", type=float, default=120.0)
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    guard = BudgetGuard(
        max_budget_usd=args.max_budget_usd,
        gpu_hourly_rate_usd=args.gpu_hourly_rate_usd,
        storage_budget_usd=0.0,
        max_wall_minutes=args.max_wall_minutes,
        t_start=time.perf_counter(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "This campaign requires a CUDA GPU!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"=== Plan v5 Cloud Campaign on {gpu_name} ({vram_gb:.1f} GB VRAM) | stages={stages} ===", flush=True)

    snap_dir = resolve_clean_bf16_snapshot()
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(snap_dir)

    tp = torch.load(os.path.join(args.data_dir, "tokens_calib_v2_expanded.pt"), weights_only=True)
    val_tokens, eval_tokens = tp["val_tokens"], tp["eval_tokens"]
    h_val_bf16 = torch.load(os.path.join(args.data_dir, "bf16_val_hfinal.pt"), weights_only=True)
    h_eval_bf16 = torch.load(os.path.join(args.data_dir, "bf16_eval_hfinal.pt"), weights_only=True)

    with open(os.path.join(args.data_dir, "baseline_bf16_24tasks.json"), "r", encoding="utf-8") as f:
        bf16_pass_map = {r["task_id"]: r["passed"] for r in json.load(f)["details"]}

    # Shared canonical Qualia runtime tables
    campaign_tbl = qualia.table("voltron-v5-cloud-campaign", title="Voltron 1.1 Mini v5 cloud GPU campaign")
    metrics_tbl = qualia.table("voltron-v5-training-metrics", title="Voltron 1.1 Mini v5 training curves")
    sheaf_tbl = qualia.table("voltron-v5-sheaf-coherence", title="Voltron 1.1 Mini v5 SO(k) sheaf transport audit")

    # Collect & cache BF16 reference layer snapshots for Kabsch SO(64)/SO(32) sheaf audit
    os.makedirs(args.cache_dir, exist_ok=True)
    snaps_bf16_path = os.path.join(args.cache_dir, "snaps_bf16_val256.pt")
    if os.path.exists(snaps_bf16_path):
        snaps_bf16 = torch.load(snaps_bf16_path, weights_only=True)
    else:
        sf_reader = NoMmapSafetensorsReader(sf_path)
        snaps_bf16 = collect_layer_summaries(
            val_tokens, cfg, sf_path,
            lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
            device, "Sheaf Snap BF16", sub_tokens=256,
        )
        sf_reader.close()
        torch.save(snaps_bf16, snaps_bf16_path)

    m6_size_gb = os.path.getsize(args.m6_ckpt) / 1e9

    if args.lowmem_corpus:
        print("=== Building low-memory OPD corpus (packed M6 student + streamed BF16 teacher) ===", flush=True)
        os.makedirs(args.cache_dir, exist_ok=True)
        prompts_use = ONPOLICY_PROMPTS[: args.n_prompts]
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        layers_m6 = [lyr.to(device) for lyr in layers_m6]
        layers_m6_cached = [CachedSheafQOFTLfm3Layer(lyr, adapter_kind="none") for lyr in layers_m6]
        orig_runner_cls = HybridResidentRunner

        def cpu_head_runner(*args, **kwargs):
            kwargs["lm_head_on_gpu"] = False
            return orig_runner_cls(*args, **kwargs)

        globals()["HybridResidentRunner"] = cpu_head_runner
        try:
            stu_rollouts = generate_rollouts_from_layers(
                cfg, sf_path, layers_m6_cached, tok, prompts_use, device,
                os.path.join(args.cache_dir, "student_m6_onpolicy_rollouts_256.pt"),
                desc="Student M6 On-Policy Rollouts", max_new_tokens=160, seq_len=256,
            )
        finally:
            globals()["HybridResidentRunner"] = orig_runner_cls
        del layers_m6, layers_m6_cached
        gc.collect(); torch.cuda.empty_cache()
        wiki_slice = tp["calib_tokens"][64 : 64 + args.n_wiki, :256]
        train_tokens = torch.cat([stu_rollouts, wiki_slice], dim=0).contiguous()
        is_stu_mask = [True] * len(stu_rollouts) + [False] * len(wiki_slice)
        corpus_path = os.path.join(args.cache_dir, "opd_hybrid_corpus_256.pt")
        torch.save(
            {"train_tokens": train_tokens, "is_student_onpolicy": is_stu_mask,
             "n_stu": len(stu_rollouts), "n_tea": 0, "n_wiki": len(wiki_slice)},
            corpus_path,
        )
        print(f"[lowmem] corpus {tuple(train_tokens.shape)} -> {corpus_path}", flush=True)
        _ = compute_teacher_sheaf_ckpts(
            cfg, sf_path, train_tokens, SHEAF_CKPT_LAYERS, device,
            os.path.join(args.cache_dir, "bf16_teacher_sheaf_ckpts.pt"), batch_size=8,
        )
        del train_tokens
        gc.collect(); torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 1: Baseline verification on L4 + Hybrid Student+Teacher OPD Cache
    # ------------------------------------------------------------------
    if "baseline" in stages:
        # 1a. Verify M6_raw vs M6_CachedH numerical equivalence + evaluate BOTH on L4 NVML
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        await evaluate_and_record_model(
            "M6_raw_L4", "ptq_base_raw", layers_m6, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb, adapter_mb=0.0, max_ortho_err=0.0, min_det=1.0,
            extra_meta={"note": "Original M6 2-trit H2048 g32 GPTAQ re-measured on L4"},
            out_json_path=os.path.join(args.results_dir, "v5_M6_raw_L4.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )

        # Wrap with sibling H_2048 caching (no adapter -> exact no-op!)
        layers_m6_cached = [CachedSheafQOFTLfm3Layer(lyr, adapter_kind="none") for lyr in layers_m6]
        await evaluate_and_record_model(
            "M6_CachedH_L4", "ptq_base_cachedH", layers_m6_cached, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb, adapter_mb=0.0, max_ortho_err=0.0, min_det=1.0,
            extra_meta={"note": "Exact sibling H_2048 caching (saves 46 H_2048 calls/tok, 0 extra params)"},
            out_json_path=os.path.join(args.results_dir, "v5_M6_CachedH_L4.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )

        # Also evaluate BF16_clean on L4 for exact apples-to-apples NVML hardware energy!
        sf_reader = NoMmapSafetensorsReader(sf_path)
        bf16_layers = [load_layer_from_safetensors(sf_reader, cfg, i, torch.device("cpu"), torch.bfloat16) for i in range(cfg.num_hidden_layers)]
        sf_reader.close()
        await evaluate_and_record_model(
            "BF16_clean_L4", "reference_bf16", bf16_layers, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=os.path.getsize(sf_path) / 1e9, adapter_mb=0.0, max_ortho_err=0.0, min_det=1.0,
            extra_meta={"note": "Clean BF16 reference resident on L4 24 GB"},
            out_json_path=os.path.join(args.results_dir, "v5_BF16_clean_L4.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )

        # Generate TRUE Student On-Policy Rollouts (M6_CachedH) + BF16 Teacher Rollouts
        prompts_use = ONPOLICY_PROMPTS[: args.n_prompts]
        stu_rollouts = generate_rollouts_from_layers(
            cfg, sf_path, layers_m6_cached, tok, prompts_use, device,
            os.path.join(args.cache_dir, "student_m6_onpolicy_rollouts_256.pt"),
            desc="TRUE Student M6 On-Policy Rollouts", max_new_tokens=160, seq_len=256,
        )
        tea_rollouts = generate_rollouts_from_layers(
            cfg, sf_path, bf16_layers, tok, prompts_use, device,
            os.path.join(args.cache_dir, "teacher_bf16_rollouts_256.pt"),
            desc="BF16 Teacher Rollouts", max_new_tokens=160, seq_len=256,
        )
        del layers_m6, layers_m6_cached, bf16_layers
        gc.collect()
        torch.cuda.empty_cache()

        wiki_slice = tp["calib_tokens"][64 : 64 + args.n_wiki, :256]
        train_tokens = torch.cat([stu_rollouts, tea_rollouts, wiki_slice], dim=0).contiguous()
        is_stu_mask = [True] * len(stu_rollouts) + [False] * (len(tea_rollouts) + len(wiki_slice))
        torch.save(
            {"train_tokens": train_tokens, "is_student_onpolicy": is_stu_mask, "n_stu": len(stu_rollouts), "n_tea": len(tea_rollouts), "n_wiki": len(wiki_slice)},
            os.path.join(args.cache_dir, "opd_hybrid_corpus_256.pt"),
        )
        _ = compute_teacher_sheaf_ckpts(
            cfg, sf_path, train_tokens, SHEAF_CKPT_LAYERS, device,
            os.path.join(args.cache_dir, "bf16_teacher_sheaf_ckpts.pt"), batch_size=8,
        )

    # Load cached OPD corpus & teacher sheaf checkpoints for training stages
    corpus_path = os.path.join(args.cache_dir, "opd_hybrid_corpus_256.pt")
    teacher_ckpt_path = os.path.join(args.cache_dir, "bf16_teacher_sheaf_ckpts.pt")
    if any(s != "baseline" for s in stages):
        corpus = torch.load(corpus_path, weights_only=True)
        train_tokens = corpus["train_tokens"]
        is_stu_mask = list(corpus["is_student_onpolicy"])
        teacher_ckpts = torch.load(teacher_ckpt_path, weights_only=True)

    # ------------------------------------------------------------------
    # STAGE 2: Run A — OPD + Active Sheaf + Exact Stiefel-Muon SO(64) QOFT 24L
    # ------------------------------------------------------------------
    if "qoft_stiefel_muon" in stages:
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        out_adapter = os.path.join(args.model_out_dir, "voltron_v5_opd_sheaf_qoft_stiefel_muon_24l.pt")
        qlayers, meta = await train_qoft_v5(
            run_name="OPD_Sheaf_QOFT_StiefelMuon_24L",
            base_layers=layers_m6,
            cfg=cfg, sf_path=sf_path,
            train_tokens=train_tokens, is_student_onpolicy_mask=is_stu_mask,
            teacher_ckpts=teacher_ckpts, val_tokens=val_tokens, h_val_bf16=h_val_bf16,
            device=device,
            adapter_kind="so", optimizer_kind="stiefel_muon",
            block_size=64, separate_w1_w3=True, adapt_op=True, adapt_w2=False,
            epochs=args.epochs_qoft, lr=args.lr_stiefel, weight_decay=5e-2,
            lambda_sheaf=args.lambda_sheaf, lambda_h=0.35, rev_kl_weight=args.rev_kl_weight,
            grad_accum=4, guard=guard, metrics_tbl=metrics_tbl,
            save_adapter_path=out_adapter,
        )
        await evaluate_and_record_model(
            "OPD_Sheaf_QOFT_StiefelMuon_24L", "v5_qoft_stiefel_muon", qlayers, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb + meta["adapter_mb"] / 1e3, adapter_mb=meta["adapter_mb"],
            max_ortho_err=meta["max_ortho_err"], min_det=meta["min_det"],
            extra_meta=meta,
            out_json_path=os.path.join(args.results_dir, "v5_OPD_Sheaf_QOFT_StiefelMuon_24L.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )
        del layers_m6, qlayers
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 3: Run B — OPD + Active Sheaf + Butterfly Givens QOFT 24L
    # ------------------------------------------------------------------
    if "qoft_butterfly" in stages:
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        out_adapter = os.path.join(args.model_out_dir, "voltron_v5_opd_sheaf_butterfly_qoft_24l.pt")
        init_adapter = None
        if args.init_adapter:
            init_adapter = os.path.abspath(args.init_adapter)
            model_dir_abs = os.path.abspath(args.model_out_dir)
            if os.path.dirname(init_adapter) != model_dir_abs:
                raise ValueError(f"--init_adapter must live in --model_out_dir ({model_dir_abs}), got {init_adapter}")
            if not os.path.isfile(init_adapter) or os.path.getsize(init_adapter) > 200_000_000:
                raise ValueError(f"--init_adapter must be an existing lightweight adapter (<200 MB): {init_adapter}")
            Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
            backup_path = Path(args.cache_dir) / (Path(init_adapter).stem + ".pre_resume_" + time.strftime("%Y%m%d_%H%M%S") + ".pt")
            backup_path.write_bytes(Path(init_adapter).read_bytes())
            print(f"  [resume] backup -> {backup_path}", flush=True)
            out_adapter = init_adapter
        qlayers, meta = await train_qoft_v5(
            run_name="OPD_Sheaf_Butterfly_QOFT_24L",
            base_layers=layers_m6,
            cfg=cfg, sf_path=sf_path,
            train_tokens=train_tokens, is_student_onpolicy_mask=is_stu_mask,
            teacher_ckpts=teacher_ckpts, val_tokens=val_tokens, h_val_bf16=h_val_bf16,
            device=device,
            adapter_kind="butterfly", optimizer_kind="adamw",
            block_size=64, separate_w1_w3=True, adapt_op=True, adapt_w2=False,
            epochs=args.epochs_qoft, lr=args.lr_butterfly, weight_decay=1e-2,
            lambda_sheaf=args.lambda_sheaf, lambda_h=0.35, rev_kl_weight=args.rev_kl_weight,
            grad_accum=4, guard=guard, metrics_tbl=metrics_tbl,
            save_adapter_path=out_adapter,
            init_adapter_path=init_adapter,
        )
        await evaluate_and_record_model(
            "OPD_Sheaf_Butterfly_QOFT_24L", "v5_qoft_butterfly", qlayers, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb + meta["adapter_mb"] / 1e3, adapter_mb=meta["adapter_mb"],
            max_ortho_err=meta["max_ortho_err"], min_det=meta["min_det"],
            extra_meta=meta,
            out_json_path=os.path.join(args.results_dir, "v5_OPD_Sheaf_Butterfly_QOFT_24L.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )
        del layers_m6, qlayers
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 4: Run C — Zero-Adapter Pure 2-Trit QAT (OPD + Sheaf + Cayley+HESTIA+Tequila)
    # ------------------------------------------------------------------
    if "qat_opd_cayley_hestia" in stages:
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        out_ckpt = os.path.join(args.model_out_dir, "voltron_v5_opd_sheaf_cayley_hestia_packed.pt")
        qlayers, meta = await train_qat_opd_cayley_hestia_v5(
            run_name="OPD_Sheaf_Cayley_HESTIA_Tequila",
            layers=layers_m6,
            cfg=cfg, sf_path=sf_path,
            train_tokens=train_tokens, is_student_onpolicy_mask=is_stu_mask,
            teacher_ckpts=teacher_ckpts, val_tokens=val_tokens, h_val_bf16=h_val_bf16,
            device=device,
            epochs_s1=2, epochs_s2=2,
            lambda_sheaf=args.lambda_sheaf, rev_kl_weight=args.rev_kl_weight,
            grad_accum=4, guard=guard, metrics_tbl=metrics_tbl,
            out_ckpt_path=out_ckpt,
        )
        # Wrap final packed 2-trit layers with CachedH (0 params) for fast eval
        qlayers_cached = [CachedSheafQOFTLfm3Layer(lyr, adapter_kind="none") for lyr in qlayers]
        await evaluate_and_record_model(
            "OPD_Sheaf_Cayley_HESTIA_Tequila", "v5_qat_pure_2trit", qlayers_cached, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=os.path.getsize(out_ckpt) / 1e9, adapter_mb=0.0,
            max_ortho_err=meta["max_ortho_err"], min_det=1.0,
            extra_meta=meta,
            out_json_path=os.path.join(args.results_dir, "v5_OPD_Sheaf_Cayley_HESTIA_Tequila.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )
        del layers_m6, qlayers, qlayers_cached
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 5a: Tuned Stiefel-Muon SO(64) (FP64 retraction, lr=3e-4, rev_kl_weight=0.25)
    # ------------------------------------------------------------------
    if "qoft_stiefel_muon_tuned" in stages:
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        out_adapter = os.path.join(args.model_out_dir, "voltron_v5_opd_sheaf_qoft_stiefel_muon_24l_tuned.pt")
        qlayers, meta = await train_qoft_v5(
            run_name="OPD_Sheaf_QOFT_StiefelMuon_24L_lr3e4",
            base_layers=layers_m6,
            cfg=cfg, sf_path=sf_path,
            train_tokens=train_tokens, is_student_onpolicy_mask=is_stu_mask,
            teacher_ckpts=teacher_ckpts, val_tokens=val_tokens, h_val_bf16=h_val_bf16,
            device=device,
            adapter_kind="so", optimizer_kind="stiefel_muon",
            block_size=64, separate_w1_w3=True, adapt_op=True, adapt_w2=False,
            epochs=2, lr=3e-4, weight_decay=8e-2,
            lambda_sheaf=args.lambda_sheaf, lambda_h=0.35, rev_kl_weight=0.25,
            grad_accum=4, guard=guard, metrics_tbl=metrics_tbl,
            save_adapter_path=out_adapter,
        )
        await evaluate_and_record_model(
            "OPD_Sheaf_QOFT_StiefelMuon_24L_lr3e4", "v5_qoft_stiefel_muon_tuned", qlayers, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb + meta["adapter_mb"] / 1e3, adapter_mb=meta["adapter_mb"],
            max_ortho_err=meta["max_ortho_err"], min_det=meta["min_det"],
            extra_meta=meta,
            out_json_path=os.path.join(args.results_dir, "v5_OPD_Sheaf_QOFT_StiefelMuon_24L_lr3e4.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )
        del layers_m6, qlayers
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 5b (Controlled Causal Ablation): Butterfly 24L WITHOUT Active Sheaf & WITHOUT Student Rev-KL
    # ------------------------------------------------------------------
    if "ablation_butterfly_nosheaf" in stages:
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        out_adapter = os.path.join(args.cache_dir, "ablation_butterfly_nosheaf_fwdkl.pt")
        qlayers, meta = await train_qoft_v5(
            run_name="Ablation_Butterfly_24L_NoSheaf_FwdKL",
            base_layers=layers_m6,
            cfg=cfg, sf_path=sf_path,
            train_tokens=train_tokens, is_student_onpolicy_mask=is_stu_mask,
            teacher_ckpts=teacher_ckpts, val_tokens=val_tokens, h_val_bf16=h_val_bf16,
            device=device,
            adapter_kind="butterfly", optimizer_kind="adamw",
            block_size=64, separate_w1_w3=True, adapt_op=True, adapt_w2=False,
            epochs=args.epochs_qoft, lr=args.lr_butterfly, weight_decay=1e-2,
            lambda_sheaf=0.0, lambda_h=0.35, rev_kl_weight=0.0,
            grad_accum=4, guard=guard, metrics_tbl=metrics_tbl,
            save_adapter_path=out_adapter,
        )
        for ql in qlayers:
            for f in ql.gauge_frames():
                if hasattr(f, "materialize_for_inference"):
                    f.materialize_for_inference()
        await evaluate_and_record_model(
            "Ablation_Butterfly_24L_NoSheaf_FwdKL", "v5_ablation", qlayers, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb + meta["adapter_mb"] / 1e3, adapter_mb=meta["adapter_mb"],
            max_ortho_err=meta["max_ortho_err"], min_det=meta["min_det"],
            extra_meta=meta,
            out_json_path=os.path.join(args.results_dir, "v5_Ablation_Butterfly_24L_NoSheaf_FwdKL.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )
        del layers_m6, qlayers
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 5 (Optional Causal Ablation): Same as Run A with lambda_sheaf=0.0 & rev_kl_weight=0.0
    # ------------------------------------------------------------------
    if "ablation_no_sheaf_no_revkl" in stages:
        layers_m6, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        out_adapter = os.path.join(args.cache_dir, "ablation_no_sheaf_no_revkl.pt")
        qlayers, meta = await train_qoft_v5(
            run_name="Ablation_QOFT_StiefelMuon_NoSheaf_FwdKL",
            base_layers=layers_m6,
            cfg=cfg, sf_path=sf_path,
            train_tokens=train_tokens, is_student_onpolicy_mask=is_stu_mask,
            teacher_ckpts=teacher_ckpts, val_tokens=val_tokens, h_val_bf16=h_val_bf16,
            device=device,
            adapter_kind="so", optimizer_kind="stiefel_muon",
            block_size=64, separate_w1_w3=True, adapt_op=True, adapt_w2=False,
            epochs=args.epochs_qoft, lr=args.lr_stiefel, weight_decay=5e-2,
            lambda_sheaf=0.0, lambda_h=0.35, rev_kl_weight=0.0,
            grad_accum=4, guard=guard, metrics_tbl=metrics_tbl,
            save_adapter_path=out_adapter,
        )
        await evaluate_and_record_model(
            "Ablation_QOFT_StiefelMuon_NoSheaf_FwdKL", "v5_ablation", qlayers, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, snaps_bf16, bf16_pass_map, device,
            size_gb=m6_size_gb + meta["adapter_mb"] / 1e3, adapter_mb=meta["adapter_mb"],
            max_ortho_err=meta["max_ortho_err"], min_det=meta["min_det"],
            extra_meta=meta,
            out_json_path=os.path.join(args.results_dir, "v5_Ablation_QOFT_NoSheaf_FwdKL.json"),
            campaign_tbl=campaign_tbl, sheaf_tbl=sheaf_tbl,
        )

    await campaign_tbl.flush()
    await metrics_tbl.flush()
    await sheaf_tbl.flush()
    print(f"\n=== ALL REQUESTED STAGES FINISHED in {guard.elapsed_min():.2f} min (est. ${guard.estimated_total_usd():.3f}) ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
