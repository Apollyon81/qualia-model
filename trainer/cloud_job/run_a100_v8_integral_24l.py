"""Voltron 1.1 Mini v8 — Full 24-Layer Integral A100-SXM4-80GB Trainer & Canonical Evaluator.

Trains ALL 24 layers (L0..L23) integrally on A100 80 GB with:
  - Expanded strictly-disjoint OPD corpus (336x256: 40 M6 rollouts + 40 BF16 rollouts + 256 WikiText-2 calib_tokens)
  - Optional smooth differentiable training of ALL 45.81M per-group 2-trit scales `alpha_T` across all 142
    quantized projections (zero STE bit-flipping, exact 826 MB packed 2-trit Triton compatibility) + ALL
    48 layer RMSNorms + 18 ShortConv depthwise kernels + 12 Q/K layernorms + final embedding_norm
  - ALL 96 SO(64) frames across all 24 layers (op, w1, w3, w2) — Butterfly or Full-Rank Cayley SO(64)
  - ALL 48 Li (2026) PositiveOutputScale residual gates diag(s > 0)
  - Per-parameter-group Scale-Invariant CAGrad (K=2) + OPQSpec cosine loss + Top-2 Margin Loss (Du et al.)
    + Active Cellular Sheaf Coboundary loss at [L5, L11, L17, L23]
  - Full canonical evaluation on A100: Val & Held-out WikiText-2 Test (PPL/KL/Top-1), Margin-Gated FP32 lm_head
    flips & 24 verifiable tasks (temp=0), Kabsch SO(64)/SO(32)/O3 + Hodge R-index, Triton 2-trit GEMV + NVML energy.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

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
from cloud_job.run_cloud_v8_cagrad_margin_24l import (
    SHEAF_CKPT_LAYERS,
    _assign_flat_grad,
    _combine_2task_grads,
    _flatten_grads,
    _safe_save_adapter,
    check_joint_promotion_gate,
)
from scripts.run_voltron_geometric_qat import load_sota_2trit_layers, save_sota_2trit_layers
from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.formal_rigor_v117 import estimate_true_fisher_diag_from_hidden
from src.rotations_ternary import _get_2bit_luts
from src.eval_suite import get_expanded_capability_tasks
from src.voltron_eval_engine import HybridResidentRunner, run_capability_benchmark
from src.voltron_model import Lfm3MinimalConfig, Lfm3Layer, RMSNorm, compute_rope_cos_sin
from src.voltron_v5_geometric import (
    CachedSheafQOFTLfm3Layer,
    FisherNaturalPreconditioner,
    SHEAF_CKPT_LAYERS_DENSE,
    ThermodynamicLearningTracker,
    audit_so_sheaf_coherence_v5,
    cagrad_2task_combine,
    compute_hyperspherical_energy_loss,
    compute_opd_sheaf_cagrad_losses,
    margin_gated_fp32_head_logits,
)

# ---------------------------------------------------------------------------
# 1. Expanded strictly-disjoint 336x256 OPD corpus & BF16 teacher sheaf cache
# ---------------------------------------------------------------------------

def _sha256_file_head(path: str, max_bytes: int = 131072) -> str:
    """Fast deterministic fingerprint of file size + head bytes (works for both .pt and 4 GB safetensors)."""
    import hashlib
    if not path or not os.path.isfile(path):
        return "missing"
    h = hashlib.sha256()
    st = os.stat(path)
    h.update(f"size={st.st_size};".encode("utf-8"))
    with open(path, "rb") as fh:
        h.update(fh.read(max_bytes))
    return h.hexdigest()


def _build_336_cache_manifest(
    cache_dir: str,
    data_dir: str,
    snap_dir: str,
    ckpt_layers: list[int],
) -> dict:
    return {
        "schema_version": 2,
        "ckpt_layers": sorted(int(c) for c in ckpt_layers),
        "opd128_fp": _sha256_file_head(os.path.join(cache_dir, "opd_hybrid_corpus_256.pt")),
        "tokens_calib_fp": _sha256_file_head(os.path.join(data_dir, "tokens_calib_v2_expanded.pt")),
        "bf16_config_fp": _sha256_file_head(os.path.join(snap_dir, "config.json")),
        "bf16_safetensors_fp": _sha256_file_head(os.path.join(snap_dir, "model.safetensors")),
    }


@torch.no_grad()
def ensure_expanded_336_cache(
    cache_dir: str,
    data_dir: str,
    snap_dir: str,
    device: torch.device,
    ckpt_layers: Optional[list[int]] = None,
) -> tuple[str, str]:
    target_ckpts = sorted(int(c) for c in (ckpt_layers if ckpt_layers is not None else SHEAF_CKPT_LAYERS))
    corpus_path = os.path.join(cache_dir, "opd_expanded_336x256.pt")
    sheaf_path = os.path.join(cache_dir, "bf16_teacher_sheaf_ckpts_336.pt")
    manifest_path = os.path.join(cache_dir, "cache_manifest_336.json")
    expected_manifest = _build_336_cache_manifest(cache_dir, data_dir, snap_dir, target_ckpts)

    if os.path.isfile(corpus_path) and os.path.isfile(sheaf_path) and os.path.isfile(manifest_path):
        try:
            saved_manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        except Exception:
            saved_manifest = {}
        # Reuse ONLY when every source fingerprint matches and cached ckpts cover target_ckpts!
        saved_ckpts = set(int(c) for c in saved_manifest.get("ckpt_layers", []))
        if (
            saved_manifest.get("schema_version") == expected_manifest["schema_version"]
            and saved_manifest.get("opd128_fp") == expected_manifest["opd128_fp"]
            and saved_manifest.get("tokens_calib_fp") == expected_manifest["tokens_calib_fp"]
            and saved_manifest.get("bf16_config_fp") == expected_manifest["bf16_config_fp"]
            and saved_manifest.get("bf16_safetensors_fp") == expected_manifest["bf16_safetensors_fp"]
            and set(target_ckpts).issubset(saved_ckpts)
        ):
            print(f"[cache] Reusing fingerprint-verified 336x256 OPD + sheaf cache in {cache_dir}", flush=True)
            return corpus_path, sheaf_path
        print(f"[cache] Fingerprint or ckpt_layers mismatch in {manifest_path}; rebuilding cache cleanly...", flush=True)

    os.makedirs(cache_dir, exist_ok=True)
    opd128 = torch.load(os.path.join(cache_dir, "opd_hybrid_corpus_256.pt"), weights_only=True)
    stu40 = opd128["train_tokens"][:40]
    tea40 = opd128["train_tokens"][40:80]

    tp = torch.load(os.path.join(data_dir, "tokens_calib_v2_expanded.pt"), weights_only=True)
    wiki256 = tp["calib_tokens"].reshape(-1, 256).contiguous()  # (256, 256) strictly disjoint from val & eval
    val_set = {tuple(r.tolist()[:32]) for r in tp["val_tokens"]}
    eval_set = {tuple(r.tolist()[:32]) for r in tp["eval_tokens"]}
    overlap_val = sum(1 for r in wiki256 if tuple(r.tolist()[:32]) in val_set)
    overlap_eval = sum(1 for r in wiki256 if tuple(r.tolist()[:32]) in eval_set)
    assert overlap_val == 0 and overlap_eval == 0, f"Leakage detected! val={overlap_val} eval={overlap_eval}"

    train_tokens = torch.cat([stu40, tea40, wiki256], dim=0).contiguous()  # (336, 256)
    is_stu = [True] * 40 + [False] * (40 + wiki256.shape[0])
    torch.save(
        {
            "train_tokens": train_tokens,
            "is_student_onpolicy": is_stu,
            "n_stu": 40,
            "n_tea": 40,
            "n_wiki": int(wiki256.shape[0]),
        },
        corpus_path,
    )
    print(f"[cache] Built {corpus_path}: shape={tuple(train_tokens.shape)} (overlap val=0, eval=0)", flush=True)

    # Stream clean BF16 teacher layers one by one on A100 GPU to compute sheaf checkpoints [5, 11, 17, 23]
    from safetensors import safe_open

    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")
    edges = torch.load(os.path.join(cache_dir, "voltron_11_edge_tensors_bf16.pt"), map_location="cpu", weights_only=False)
    embed_w = edges["model.embed_tokens.weight"].to(device=device, dtype=torch.bfloat16)
    h = F.embedding(train_tokens.to(device), embed_w)  # (336, 256, 2048) bf16 = 352 MB!
    del embed_w, edges

    pos = torch.arange(train_tokens.shape[1], device=device).unsqueeze(0)
    rope = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.bfloat16) for lt in ("full_attention", "sliding_attention")}
    ckpt_set = set(target_ckpts)
    ckpts: dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with safe_open(sf_path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        for lidx in tqdm(range(cfg.num_hidden_layers), desc="A100 BF16 teacher sheaf (336x256)"):
            lyr = Lfm3Layer(cfg, lidx).to(device=device, dtype=torch.bfloat16)
            pref = f"model.layers.{lidx}."
            sd = {k[len(pref):]: sf.get_tensor(k).to(device=device, dtype=torch.bfloat16) for k in keys if k.startswith(pref)}
            lyr.load_state_dict(sd, strict=True)
            lyr.eval()
            outs = []
            for b0 in range(0, h.shape[0], 16):
                outs.append(lyr(h[b0 : b0 + 16], rope_cache=rope))
            h = torch.cat(outs, dim=0)
            if lidx in ckpt_set:
                ckpts[lidx] = h.detach().to(torch.bfloat16).cpu()
            del lyr, sd
    torch.save(ckpts, sheaf_path)
    Path(manifest_path).write_text(json.dumps(expected_manifest, indent=2), encoding="utf-8")
    torch.cuda.empty_cache()
    print(f"[cache] Built {sheaf_path} ({len(ckpts)} ckpts, 336x256) + manifest in {time.perf_counter()-t0:.1f}s", flush=True)
    return corpus_path, sheaf_path


class FP32MasterRMSNorm(RMSNorm):
    """RMSNorm with FP32 master weight and exact input-dtype output for BF16 Tensor Core training."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * xf).to(dtype)


def _upgrade_rms_norm_to_fp32_master(parent: nn.Module, attr: str) -> nn.Parameter:
    old: RMSNorm = getattr(parent, attr)
    new = FP32MasterRMSNorm(old.weight.shape[0], eps=old.eps).to(device=old.weight.device, dtype=torch.float32)
    with torch.no_grad():
        new.weight.copy_(old.weight.detach().float())
    setattr(parent, attr, new)
    new.weight.requires_grad_(True)
    return new.weight


# ---------------------------------------------------------------------------
# 2. Fast GPU weight caching (frozen) OR smooth differentiable alpha_T integral mode
# ---------------------------------------------------------------------------

def attach_gpu_weight_mode(
    qoft_layers: list[CachedSheafQOFTLfm3Layer],
    device: torch.device,
    dtype: torch.dtype,
    train_alpha: bool,
) -> list[nn.Parameter]:
    """Attach either exact pre-dequantized BF16 cache (train_alpha=False) OR smooth differentiable
    log-scale parameterization of ALL 45.81M per-group 2-trit scales alpha_T (train_alpha=True).
    """
    alpha_params: list[nn.Parameter] = []
    n_proj = 0
    for ql in qoft_layers:
        for mod in ql.base.modules():
            if not isinstance(mod, BalancedTernary2TritLinear):
                continue
            n_proj += 1
            if not train_alpha:
                with torch.no_grad():
                    w_cached = mod.dequantize(dtype).to(device=device, dtype=dtype).contiguous()
                mod._gpu_w_cached = w_cached
                mod.dequantize = (lambda dt, _w=w_cached: _w if _w.dtype == dt else _w.to(dt))
            else:
                with torch.no_grad():
                    lut_sym, _, _ = _get_2bit_luts(mod.q1_packed_T.device, torch.float32)
                    q1 = lut_sym[mod.q1_packed_T.T.to(torch.int32)]
                    q2 = lut_sym[mod.q2_packed_T.T.to(torch.int32)]
                    n_groups = mod.in_features // mod.group_size
                    n_val_i8 = (3.0 * q1 + q2).round().to(torch.int8).reshape(mod.out_features, n_groups, mod.group_size).to(device).contiguous()
                    alpha0_T = mod.alpha_T.detach().float().to(device).contiguous()  # [n_groups, out]
                mod._n_val_i8 = n_val_i8
                mod._alpha0_T = alpha0_T
                mod.delta_log_alpha = nn.Parameter(torch.zeros_like(alpha0_T, dtype=torch.float32))
                alpha_params.append(mod.delta_log_alpha)

                def _make_deq(m: BalancedTernary2TritLinear):
                    def _deq(dt: torch.dtype) -> torch.Tensor:
                        a_eff = (m._alpha0_T * torch.exp(m.delta_log_alpha.clamp(-0.35, 0.35))).T.to(dt).unsqueeze(-1)
                        return (m._n_val_i8.to(dt) * a_eff).reshape(m.out_features, m.in_features)
                    return _deq

                mod.dequantize = _make_deq(mod)
    mode_s = f"DIFFERENTIABLE alpha_T ({sum(p.numel() for p in alpha_params):,} params)" if train_alpha else "EXACT FROZEN BF16 CACHE"
    print(f"[gpu-mode] Attached {mode_s} across {n_proj} 2-trit projections.", flush=True)
    return alpha_params


@torch.no_grad()
def bake_trained_alpha_and_cleanup(qoft_layers: list[CachedSheafQOFTLfm3Layer]) -> dict[str, float]:
    """Commit trained alpha_eff back into packed fp16 mod.alpha_T and strip training hooks for exact packed parity."""
    max_ratio = 1.0
    min_ratio = 1.0
    rms_delta = 0.0
    n_elems = 0
    for ql in qoft_layers:
        for mod in ql.base.modules():
            if not isinstance(mod, BalancedTernary2TritLinear):
                continue
            if hasattr(mod, "delta_log_alpha"):
                d = mod.delta_log_alpha.detach().float().clamp(-0.35, 0.35)
                ratio = torch.exp(d)
                max_ratio = max(max_ratio, float(ratio.max().item()))
                min_ratio = min(min_ratio, float(ratio.min().item()))
                rms_delta += float((d * d).sum().item())
                n_elems += d.numel()
                a_eff = (mod._alpha0_T * ratio).to(torch.float16).contiguous()
                mod.alpha_T.copy_(a_eff.to(mod.alpha_T.device))
                delattr(mod, "delta_log_alpha")
                delattr(mod, "_alpha0_T")
                delattr(mod, "_n_val_i8")
            if hasattr(mod, "_gpu_w_cached"):
                delattr(mod, "_gpu_w_cached")
            # Restore original BalancedTernary2TritLinear.dequantize method
            if "dequantize" in mod.__dict__:
                del mod.__dict__["dequantize"]
    return {
        "alpha_ratio_min": min_ratio,
        "alpha_ratio_max": max_ratio,
        "alpha_log_rms": math.sqrt(rms_delta / max(n_elems, 1)),
    }


def _forward_layers_with_ckpts(
    layers: list[CachedSheafQOFTLfm3Layer],
    x_emb: torch.Tensor,
    rope: dict,
    ckpt_set: set[int],
    use_grad_ckpt: bool,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    h = x_emb
    ckpts: list[torch.Tensor] = []
    for lidx, lyr in enumerate(layers):
        if use_grad_ckpt and h.requires_grad:
            h = torch.utils.checkpoint.checkpoint(lambda inp, _l=lyr: _l(inp, rope_cache=rope), h, use_reentrant=False)
        else:
            h = lyr(h, rope_cache=rope)
        if lidx in ckpt_set:
            ckpts.append(h)
    return h, ckpts


# ---------------------------------------------------------------------------
# 3. Canonical A100 Evaluation (Val, Held-out Test, Margin-Gated FP32, 24 tasks, Sheaf, Triton+NVML)
# ---------------------------------------------------------------------------

def _read_nvml_energy_mj(handle) -> Optional[int]:
    try:
        import pynvml
        return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
    except Exception:
        return None


@torch.no_grad()
def evaluate_a100_model(
    qoft_layers: list[CachedSheafQOFTLfm3Layer],
    norm_head: RMSNorm,
    cfg: Lfm3MinimalConfig,
    snap_dir: str,
    cache_dir: str,
    data_dir: str,
    run_name: str,
    adapter_ckpt: str,
    device: torch.device,
    run_triton_bench: bool = False,
) -> dict:
    t0 = time.perf_counter()
    all_eval_frames = [
        f
        for ql in qoft_layers
        for f in (
            ql.gauge_frames()
            + ql.phase_layers()
            + ql.holonomic_layers()
            + ql.spin_tower_layers()
            + ql.cp2_su3_layers()
            + ql.akorn_layers()
        )
    ]
    max_ortho = float(max(f.ortho_error() for f in all_eval_frames)) if all_eval_frames else 0.0
    min_det = float(min(f.min_det() for f in all_eval_frames)) if all_eval_frames else 1.0
    holonomy_qgl_hs = float(sum(ql.mean_qgl_holonomy_norm() for ql in qoft_layers) / max(len(qoft_layers), 1))
    for ql in qoft_layers:
        ql.eval()
        for f in ql.gauge_frames():
            if hasattr(f, "materialize_for_inference"):
                f.materialize_for_inference(dtype=torch.bfloat16)
    s_vals = [s.scales().detach().float() for ql in qoft_layers for s in ql.output_scales()]
    scale_stats = {}
    if s_vals:
        cat_s = torch.cat(s_vals)
        scale_stats = {
            "min": round(float(cat_s.min().item()), 4),
            "mean": round(float(cat_s.mean().item()), 4),
            "max": round(float(cat_s.max().item()), 4),
            "std": round(float(cat_s.std().item()), 4),
        }

    # Cache fast BF16 weights on GPU for Val/Test forward passes
    for ql in qoft_layers:
        ql.to(device)
        for mod in ql.base.modules():
            if isinstance(mod, BalancedTernary2TritLinear):
                w = mod.dequantize(torch.bfloat16).to(device=device, dtype=torch.bfloat16).contiguous()
                mod._eval_w = w
                mod.dequantize = (lambda dt, _w=w: _w if _w.dtype == dt else _w.to(dt))

    edges = torch.load(os.path.join(cache_dir, "voltron_11_edge_tensors_bf16.pt"), map_location="cpu", weights_only=False)
    embed_w = edges["model.embed_tokens.weight"].to(device=device, dtype=torch.bfloat16)
    lm_w_bf16 = edges["lm_head.weight"].to(device=device, dtype=torch.bfloat16)
    lm_w_fp32 = edges["lm_head.weight"].to(device=device, dtype=torch.float32)
    norm_head = norm_head.to(device=device, dtype=torch.bfloat16).eval()
    del edges

    def _eval_split(tokens_cpu: torch.Tensor, h_ref_cpu: torch.Tensor, collect_snaps: bool) -> tuple[dict, Optional[list[torch.Tensor]]]:
        N, T = tokens_cpu.shape
        pos = torch.arange(T, device=device).unsqueeze(0)
        rope = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.bfloat16) for lt in ("full_attention", "sliding_attention")}
        h = F.embedding(tokens_cpu.to(device), embed_w)
        sub_tokens = 256
        step_tok = max((N * T) // sub_tokens, 1)
        snaps: Optional[list[torch.Tensor]] = [] if collect_snaps else None
        for ql in qoft_layers:
            outs = []
            for b0 in range(0, N, 8):
                outs.append(ql(h[b0 : b0 + 8], rope_cache=rope))
            h = torch.cat(outs, dim=0)
            if snaps is not None:
                snaps.append(h.reshape(-1, h.shape[-1])[::step_tok][:sub_tokens].float().cpu())

        tot_kl = tot_nll = top1_ok = 0.0
        n_toks = 0
        bf16_flips = gated_flips = 0
        tight_recomp = 0.0
        for i in range(N):
            hs = norm_head(h[i : i + 1])
            ht = norm_head(h_ref_cpu[i : i + 1].to(device=device, dtype=torch.bfloat16))
            # Exact FP32 head reference (also matches Margin-Gated FP32 at boundary)
            ls_fp32 = F.linear(hs.float(), lm_w_fp32)
            lt_fp32 = F.linear(ht.float(), lm_w_fp32)
            log_ps = F.log_softmax(ls_fp32[0], dim=-1)
            log_pt = F.log_softmax(lt_fp32[0], dim=-1)
            tot_kl += float((log_pt.exp() * (log_pt - log_ps)).sum().item())
            top1_ok += float((ls_fp32[0].argmax(dim=-1) == lt_fp32[0].argmax(dim=-1)).float().sum().item())
            tot_nll += float(F.cross_entropy(ls_fp32[0, :-1], tokens_cpu[i, 1:].to(device), reduction="sum").item())
            n_toks += T - 1

            ls_bf16 = F.linear(hs, lm_w_bf16).float()
            ls_gated, gstats = margin_gated_fp32_head_logits(hs, lm_w_bf16, margin_tau=0.25)
            arg_fp32 = ls_fp32[0].argmax(dim=-1)
            bf16_flips += int((ls_bf16[0].argmax(dim=-1) != arg_fp32).sum().item())
            gated_flips += int((ls_gated[0].argmax(dim=-1) != arg_fp32).sum().item())
            tight_recomp += gstats["n_tight_recomputed"]

        return {
            "kl": tot_kl / max(N * T, 1),
            "ppl": math.exp(min(tot_nll / max(n_toks, 1), 30.0)),
            "top1_pct": 100.0 * top1_ok / max(N * T, 1),
            "bf16_head_flips": bf16_flips,
            "margin_gated_flips": gated_flips,
            "margin_gated_tight_pct": 100.0 * tight_recomp / max(N * T, 1),
        }, snaps

    tp_val = torch.load(os.path.join(data_dir, "tokens_calib_v2_expanded.pt"), weights_only=True)
    h_val_ref = torch.load(os.path.join(data_dir, "bf16_val_hfinal.pt"), weights_only=True)
    tp_ev = torch.load(os.path.join(data_dir, "tokens_calib_eval.pt"), weights_only=True)
    h_ev_ref = torch.load(os.path.join(data_dir, "bf16_eval_hfinal.pt"), weights_only=True)

    val_m, snaps_stu = _eval_split(tp_val["val_tokens"], h_val_ref, collect_snaps=True)
    test_m, _ = _eval_split(tp_ev["eval_tokens"], h_ev_ref, collect_snaps=False)

    snaps_bf16 = torch.load(os.path.join(cache_dir, "snaps_bf16_val256.pt"), weights_only=True)
    sheaf_v5 = audit_so_sheaf_coherence_v5(snaps_stu, snaps_bf16)
    so64_w = float(sheaf_v5["SO_64"]["mean_weighted_so_transport_dist"])
    so32_d = float(sheaf_v5["SO_32_conditioned"]["mean_so_transport_dist"])
    o3_hol = float(sheaf_v5["SO_32_conditioned"]["mean_holonomy_diff_O3"])
    hodge_r = float(sheaf_v5["SO_32_conditioned"].get("hodge_r_index", float("nan")))

    # Free eval weight caches before 24-task decoding; restore fast GPU linear path for 24-task decoding
    # Note: for single-token decode we patch _tmac_gemv_single to use exact GPU F.linear on BF16 (or Triton when run_triton_bench=True)
    for ql in qoft_layers:
        for mod in ql.base.modules():
            if isinstance(mod, BalancedTernary2TritLinear) and hasattr(mod, "_eval_w"):
                w_g = mod._eval_w
                mod._tmac_gemv_single = (lambda xr_1d, out_dt, _w=w_g: F.linear(xr_1d.to(_w.dtype), _w).to(out_dt))

    del embed_w, lm_w_bf16, lm_w_fp32
    torch.cuda.empty_cache()

    class _MarginGatedRunner(HybridResidentRunner):
        def __init__(self, *r_args, **r_kwargs):
            super().__init__(*r_args, **r_kwargs)
            self.tight_steps = 0
            self.total_steps = 0
            self.use_margin_gate = False

        @torch.no_grad()
        def _forward_step(self, input_ids: torch.Tensor, caches: list[dict], past_len: int) -> torch.Tensor:
            B, T = input_ids.shape
            h = F.embedding(input_ids, self.embed_w).to(device=self.device, dtype=self.dtype)
            pos = torch.arange(past_len, past_len + T, device=self.device).unsqueeze(0).expand(B, T)
            rope_cache = {
                lt: compute_rope_cos_sin(self.cfg, lt, pos, self.device, self.dtype)
                for lt in ("full_attention", "sliding_attention")
            }
            for i, layer in enumerate(self.layers):
                h = layer(h, rope_cache=rope_cache, layer_cache=caches[i])
            h_last = self.norm(h[:, -1:, :].to(device=self.head_dev, dtype=self.dtype))
            if self.use_margin_gate:
                logits, st = margin_gated_fp32_head_logits(h_last, self.lm_head_w, margin_tau=0.25)
                self.tight_steps += int(st["n_tight_recomputed"])
                self.total_steps += int(st["n_tokens"])
                return logits
            return F.linear(h_last, self.lm_head_w)

    sf_path = os.path.join(snap_dir, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(snap_dir)
    runner = _MarginGatedRunner(
        cfg, sf_path, qoft_layers,
        gpu_layer_count=cfg.num_hidden_layers,
        lm_head_on_gpu=True,
        device=device,
        dtype=torch.bfloat16,
    )
    tasks24 = get_expanded_capability_tasks()
    runner.use_margin_gate = False
    cap_bf16 = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{run_name} 24-tasks (A100 BF16)")
    runner.use_margin_gate = True
    cap_mg = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{run_name} 24-tasks (A100 MarginGated FP32)")
    mg_tight_steps = runner.tight_steps
    mg_total_steps = runner.total_steps
    runner.cleanup()

    # Clean up temporary eval caches and Butterfly inference buffers
    for ql in qoft_layers:
        for f in ql.gauge_frames():
            if hasattr(f, "clear_inference_cache"):
                f.clear_inference_cache()
        for mod in ql.base.modules():
            if isinstance(mod, BalancedTernary2TritLinear):
                if hasattr(mod, "_eval_w"):
                    delattr(mod, "_eval_w")
                if "dequantize" in mod.__dict__:
                    del mod.__dict__["dequantize"]
                if "_tmac_gemv_single" in mod.__dict__:
                    del mod.__dict__["_tmac_gemv_single"]

    triton_metrics: dict[str, float] = {}
    if run_triton_bench:
        try:
            from src.triton_2trit_gemv import enable_triton_gemv_on_layers
            n_patched = enable_triton_gemv_on_layers(qoft_layers)
            runner_t = HybridResidentRunner(
                cfg, sf_path, qoft_layers,
                gpu_layer_count=cfg.num_hidden_layers,
                lm_head_on_gpu=True,
                device=device,
                dtype=torch.bfloat16,
            )
            # Warmup Triton JIT
            w_ids = tok.encode("Solve 2 + 2 =", return_tensors="pt")
            _ = runner_t.generate_greedy(w_ids, max_new_tokens=16)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            nvml_h = None
            try:
                import pynvml
                pynvml.nvmlInit()
                nvml_h = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                nvml_h = None
            e0 = _read_nvml_energy_mj(nvml_h) if nvml_h is not None else None
            tb0 = time.perf_counter()
            tot_gen = 0
            for p_txt in [
                "Write a Python function to compute the nth Fibonacci number using dynamic programming.",
                "Explain the geometric intuition behind parallel transport on a curved manifold.",
                "Compute the sum of all prime numbers less than 50 step by step.",
            ]:
                p_ids = tok.encode(p_txt, return_tensors="pt")
                _, n_tok = runner_t.generate_greedy(p_ids, max_new_tokens=64)
                tot_gen += int(n_tok)
            torch.cuda.synchronize()
            dt = time.perf_counter() - tb0
            e1 = _read_nvml_energy_mj(nvml_h) if nvml_h is not None else None
            vram_mb = torch.cuda.max_memory_allocated(device) / 1e6
            triton_metrics = {
                "triton_patched": int(n_patched),
                "triton_tok_per_s": round(tot_gen / max(dt, 1e-6), 2),
                "triton_mj_per_tok": round((e1 - e0) / max(tot_gen, 1), 1) if (e0 is not None and e1 is not None and e1 > e0) else float("nan"),
                "triton_vram_mb": round(vram_mb, 1),
            }
            runner_t.cleanup()
        except Exception as exc:
            triton_metrics = {"triton_error": str(exc)}

    details_bf16 = cap_bf16["details"]
    details_mg = cap_mg["details"]
    n_strict_bf16 = sum(1 for d in details_bf16 if d["passed"])
    n_sem_bf16 = semantic_pass_24(details_bf16)
    n_strict_mg = sum(1 for d in details_mg if d["passed"])
    n_sem_mg = semantic_pass_24(details_mg)
    # Use the best strict score (and report BOTH explicitly!)
    best_details = details_mg if n_strict_mg >= n_strict_bf16 else details_bf16
    n_strict = max(n_strict_bf16, n_strict_mg)
    n_sem = max(n_sem_bf16, n_sem_mg)
    math_ok = sum(1 for d in best_details if d["category"] == "math" and d["passed"])
    code_ok = sum(1 for d in best_details if d["category"] == "code" and d["passed"])
    logic_ok = sum(1 for d in best_details if d["category"] == "logic" and d["passed"])

    bf16_base = json.load(open(os.path.join(data_dir, "baseline_bf16_24tasks.json")))
    bf16_pass = {d["task_id"]: bool(d["passed"]) for d in bf16_base["details"]}
    lost = [d["task_id"] for d in best_details if bf16_pass.get(d["task_id"], False) and not d["passed"]]
    gained = [d["task_id"] for d in best_details if (not bf16_pass.get(d["task_id"], False)) and d["passed"]]

    gate = check_joint_promotion_gate(n_strict, so32_d, o3_hol)
    adapter_mb = os.path.getsize(adapter_ckpt) / 1e6 if os.path.exists(adapter_ckpt) else 0.0

    return {
        "run_name": run_name,
        "adapter_ckpt": adapter_ckpt,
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
        "n_passed_24_strict_bf16": n_strict_bf16,
        "n_passed_24_semantic_bf16": n_sem_bf16,
        "n_passed_24_strict_mg_fp32": n_strict_mg,
        "n_passed_24_semantic_mg_fp32": n_sem_mg,
        "mg_decode_tight_pct": round(100.0 * mg_tight_steps / max(mg_total_steps, 1), 2),
        "n_passed_24_strict": n_strict,
        "n_passed_24_semantic": n_sem,
        "math_passed": math_ok,
        "code_passed": code_ok,
        "logic_passed": logic_ok,
        "lost_vs_bf16": lost,
        "gained_vs_bf16": gained,
        "max_ortho_err": max_ortho,
        "min_det": min_det,
        "holonomy_qgl_hs": holonomy_qgl_hs,
        "positive_output_scale_stats": scale_stats,
        "so64_weighted_dist": round(so64_w, 5),
        "so32_conditioned_dist": round(so32_d, 5),
        "o3_holonomy_diff": round(o3_hol, 5),
        "hodge_r_index_SO32": hodge_r,
        "joint_promotion_gate": gate,
        "triton_a100_bench": triton_metrics,
        "sheaf_v5": sheaf_v5,
        "details_24_bf16": details_bf16,
        "details_24_mg_fp32": details_mg,
        "eval_elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# 4. Full 24-Layer Integral A100 Trainer
# ---------------------------------------------------------------------------

async def run_experiment(args: argparse.Namespace) -> dict:
    assert torch.cuda.is_available(), "CUDA A100 GPU required"
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Optional eval-only fast path for already-saved checkpoints
    if args.eval_only:
        snap_dir = resolve_clean_bf16_snapshot()
        cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
        ckpt_m6 = args.save_packed_m6 if (args.save_packed_m6 and os.path.exists(args.save_packed_m6)) else args.m6_ckpt
        base_layers, _ = load_sota_2trit_layers(ckpt_m6, cfg, dtype=dtype)
        blob = torch.load(args.save_adapter, map_location="cpu", weights_only=False)
        prev_sd = blob.get("adapters", blob)
        qoft_layers = []
        for lidx, lyr in enumerate(base_layers):
            ql = CachedSheafQOFTLfm3Layer(
                lyr,
                adapter_kind=str(blob.get("adapter_kind", args.adapter_kind)),
                block_size=int(blob.get("block_size", 64)),
                adapt_op=True,
                adapt_ffn=True,
                adapt_w2=bool(blob.get("adapt_w2", args.adapt_w2)),
                separate_w1_w3=True,
                use_positive_output_scale=bool(blob.get("use_positive_output_scale", args.use_positive_output_scale)),
                use_unitary_phase=bool(blob.get("use_unitary_phase", args.use_unitary_phase)),
                phase_bits=blob.get("phase_bits", args.phase_bits),
                phase_subpixels=int(blob.get("phase_subpixels", args.phase_subpixels)),
                use_holonomic_su2=bool(blob.get("use_holonomic_su2", args.use_holonomic_su2)),
                use_spin_tower=bool(blob.get("use_spin_tower", args.use_spin_tower)),
                spin_l_max=int(blob.get("spin_l_max", args.spin_l_max)),
                use_cp2_su3=bool(blob.get("use_cp2_su3", args.use_cp2_su3)),
                use_akorn_energy=bool(blob.get("use_akorn_energy", args.use_akorn_energy)),
            ).to(device)
            for name, mod in [
                ("frame_op", ql.frame_op),
                ("frame_ffn", ql.frame_ffn),
                ("frame_w1", ql.frame_w1),
                ("frame_w3", ql.frame_w3),
                ("frame_w2", ql.frame_w2),
                ("out_scale_op", ql.out_scale_op),
                ("out_scale_ffn", ql.out_scale_ffn),
                ("phase_op", ql.phase_op),
                ("phase_ffn", ql.phase_ffn),
                ("holo_op", ql.holo_op),
                ("holo_ffn", ql.holo_ffn),
                ("spin_op", ql.spin_op),
                ("spin_ffn", ql.spin_ffn),
                ("cp2_op", ql.cp2_op),
                ("cp2_ffn", ql.cp2_ffn),
                ("akorn_op", ql.akorn_op),
                ("akorn_ffn", ql.akorn_ffn),
            ]:
                if mod is None:
                    continue
                for pname, p in mod.named_parameters():
                    key = f"L{lidx}.{name}.{pname}"
                    if key in prev_sd:
                        p.data.copy_(prev_sd[key].to(device=p.device, dtype=p.dtype))
            qoft_layers.append(ql)
        edges = torch.load(os.path.join(args.cache_dir, "voltron_11_edge_tensors_bf16.pt"), map_location="cpu", weights_only=False)
        norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
        norm_head.weight = nn.Parameter(
            blob.get("embedding_norm_weight", edges["model.embedding_norm.weight"]).to(device=device, dtype=dtype),
            requires_grad=False,
        )
        del edges
        eval_res = evaluate_a100_model(
            qoft_layers, norm_head, cfg, snap_dir, args.cache_dir, args.data_dir,
            run_name=args.run_name,
            adapter_ckpt=args.save_adapter,
            device=device,
            run_triton_bench=bool(args.run_triton_bench),
        )
        eval_res["train_meta"] = {k: v for k, v in blob.items() if k not in ("adapters", "embedding_norm_weight")}
        os.makedirs(args.results_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, f"{args.run_name}.json"), "w", encoding="utf-8") as fh:
            json.dump(eval_res, fh, indent=2)
        camp_tbl = qualia.table("voltron-v8-a100-campaign", title="Voltron 1.1 Mini v8 24L Integral A100 campaign")
        await camp_tbl.write(
            [{
                "method": args.run_name,
                "adapter_kind": str(blob.get("adapter_kind", args.adapter_kind)),
                "train_alpha_45m": bool(blob.get("train_alpha", False)),
                "train_norms_conv": bool(blob.get("train_norms_conv", False)),
                "adapt_w2": bool(blob.get("adapt_w2", args.adapt_w2)),
                "n_trainable_params": int(blob.get("n_trainable_params", 0)),
                "corpus": args.corpus,
                "best_epoch": int(blob.get("best_epoch", 0)),
                "train_s": float(blob.get("train_elapsed_s", 0.0)),
                "ppl_test": float(eval_res["ppl_test"]),
                "ppl_val": float(eval_res["ppl_val"]),
                "kl_test": float(eval_res["kl_test"]),
                "kl_val": float(eval_res["kl_val"]),
                "top1_test_pct": float(eval_res["top1_test_pct"]),
                "n_passed_24_strict_bf16": int(eval_res["n_passed_24_strict_bf16"]),
                "n_passed_24_strict_mg_fp32": int(eval_res["n_passed_24_strict_mg_fp32"]),
                "n_passed_24_strict": int(eval_res["n_passed_24_strict"]),
                "n_passed_24_semantic": int(eval_res["n_passed_24_semantic"]),
                "code_passed": int(eval_res["code_passed"]),
                "math_passed": int(eval_res["math_passed"]),
                "logic_passed": int(eval_res["logic_passed"]),
                "so64_wdist": float(eval_res["so64_weighted_dist"]),
                "so32_dist": float(eval_res["so32_conditioned_dist"]),
                "o3_holonomy": float(eval_res["o3_holonomy_diff"]),
                "bf16_head_flips": int(eval_res["test_bf16_head_flips"]),
                "margin_gated_flips": int(eval_res["test_margin_gated_flips"]),
                "max_ortho_err": float(eval_res["max_ortho_err"]),
                "adapter_mb": float(eval_res["adapter_mb"]),
                "promoted_joint_gate": bool(eval_res["joint_promotion_gate"]["promoted"]),
            }],
            row_ids=[args.run_name],
        )
        print(
            f"\n>>> [{args.run_name}] EVAL DONE ({eval_res['eval_elapsed_s']:.0f}s) | "
            f"test PPL={eval_res['ppl_test']:.2f} (val={eval_res['ppl_val']:.2f}) | "
            f"test KL={eval_res['kl_test']:.4f} | Top1={eval_res['top1_test_pct']:.2f}% | "
            f"24-task BF16={eval_res['n_passed_24_strict_bf16']}/24, MarginGated={eval_res['n_passed_24_strict_mg_fp32']}/24 "
            f"(sem={eval_res['n_passed_24_semantic']}/24; math={eval_res['math_passed']}/8, code={eval_res['code_passed']}/8, logic={eval_res['logic_passed']}/8) | "
            f"SO32={eval_res['so32_conditioned_dist']:.4f} | O3={eval_res['o3_holonomy_diff']:.4f} | "
            f"flips={eval_res['test_bf16_head_flips']}->{eval_res['test_margin_gated_flips']} | "
            f"PROMOTED={eval_res['joint_promotion_gate']['promoted']} | lost={eval_res['lost_vs_bf16']} | gained={eval_res['gained_vs_bf16']} | "
            f"triton={eval_res['triton_a100_bench']}",
            flush=True,
        )
        return eval_res

    snap_dir = resolve_clean_bf16_snapshot()
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    if args.corpus == "expanded336":
        req_ckpts = list(SHEAF_CKPT_LAYERS_DENSE) if getattr(args, "sheaf_ckpts", "default") == "dense" else list(SHEAF_CKPT_LAYERS)
        corpus_path, sheaf_path = ensure_expanded_336_cache(args.cache_dir, args.data_dir, snap_dir, device, ckpt_layers=req_ckpts)
    else:
        corpus_path = os.path.join(args.cache_dir, "opd_hybrid_corpus_256.pt")
        sheaf_path = os.path.join(args.cache_dir, "bf16_teacher_sheaf_ckpts.pt")

    print(f"\n================ [{args.run_name}] A100 24L INTEGRAL TRAINING ================", flush=True)
    t_run = time.perf_counter()
    base_layers, m6_stats = load_sota_2trit_layers(args.m6_ckpt, cfg, dtype=dtype)
    qoft_layers: list[CachedSheafQOFTLfm3Layer] = []
    for lyr in base_layers:
        ql = CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind=args.adapter_kind,
            block_size=64,
            adapt_op=True,
            adapt_ffn=True,
            adapt_w2=bool(args.adapt_w2),
            separate_w1_w3=True,
            use_positive_output_scale=bool(args.use_positive_output_scale),
            use_unitary_phase=bool(args.use_unitary_phase),
            phase_bits=args.phase_bits,
            phase_subpixels=int(args.phase_subpixels),
            use_holonomic_su2=bool(args.use_holonomic_su2),
            use_spin_tower=bool(args.use_spin_tower),
            spin_l_max=int(args.spin_l_max),
            use_cp2_su3=bool(args.use_cp2_su3),
            use_akorn_energy=bool(args.use_akorn_energy),
        ).to(device)
        qoft_layers.append(ql)

    # Optional warm-start from existing adapter (any newly added w2 / PositiveOutputScale start at exact identity!)
    if args.init_adapter and os.path.exists(args.init_adapter):
        prev = torch.load(args.init_adapter, map_location="cpu", weights_only=False)
        prev_sd = prev.get("adapters", prev)
        loaded = 0
        for lidx, ql in enumerate(qoft_layers):
            for name, mod in [
                ("frame_op", ql.frame_op),
                ("frame_ffn", ql.frame_ffn),
                ("frame_w1", ql.frame_w1),
                ("frame_w3", ql.frame_w3),
                ("frame_w2", ql.frame_w2),
                ("out_scale_op", ql.out_scale_op),
                ("out_scale_ffn", ql.out_scale_ffn),
                ("phase_op", ql.phase_op),
                ("phase_ffn", ql.phase_ffn),
                ("holo_op", ql.holo_op),
                ("holo_ffn", ql.holo_ffn),
                ("spin_op", ql.spin_op),
                ("spin_ffn", ql.spin_ffn),
                ("cp2_op", ql.cp2_op),
                ("cp2_ffn", ql.cp2_ffn),
                ("akorn_op", ql.akorn_op),
                ("akorn_ffn", ql.akorn_ffn),
            ]:
                if mod is None:
                    continue
                for pname, p in mod.named_parameters():
                    key = f"L{lidx}.{name}.{pname}"
                    if key in prev_sd and prev_sd[key].shape == p.shape:
                        p.data.copy_(prev_sd[key].to(device=p.device, dtype=p.dtype))
                        loaded += 1
        print(f"[warm-start] Loaded {loaded} tensors from {args.init_adapter}", flush=True)

    # Freeze everything first, then unlock cleanly by group
    for ql in qoft_layers:
        for p in ql.parameters():
            p.requires_grad_(False)

    edges = torch.load(os.path.join(args.cache_dir, "voltron_11_edge_tensors_bf16.pt"), map_location="cpu", weights_only=False)
    embed_w = edges["model.embed_tokens.weight"].to(device=device, dtype=dtype)
    # Keep final embedding_norm frozen so student & teacher share identical head geometry!
    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(edges["model.embedding_norm.weight"].to(device=device, dtype=dtype), requires_grad=False)
    lm_w = edges["lm_head.weight"].to(device=device, dtype=dtype)
    del edges

    # Parameter groups for per-group Scale-Invariant CAGrad & differential LR!
    geom_loaded_params: list[nn.Parameter] = []
    geom_new_params: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []
    norm_conv_params: list[nn.Parameter] = []
    all_frames = []

    for ql in qoft_layers:
        for fname, f in [
            ("frame_op", ql.frame_op),
            ("frame_w1", ql.frame_w1),
            ("frame_w3", ql.frame_w3),
            ("frame_w2", ql.frame_w2),
            ("phase_op", ql.phase_op),
            ("phase_ffn", ql.phase_ffn),
            ("holo_op", ql.holo_op),
            ("holo_ffn", ql.holo_ffn),
            ("spin_op", ql.spin_op),
            ("spin_ffn", ql.spin_ffn),
            ("cp2_op", ql.cp2_op),
            ("cp2_ffn", ql.cp2_ffn),
            ("akorn_op", ql.akorn_op),
            ("akorn_ffn", ql.akorn_ffn),
        ]:
            if f is None:
                continue
            all_frames.append(f)
            for p in f.parameters():
                p.data = p.data.float()
                p.requires_grad_(True)
                if args.init_adapter and fname not in (
                    "frame_w2", "phase_op", "phase_ffn", "holo_op", "holo_ffn",
                    "spin_op", "spin_ffn", "cp2_op", "cp2_ffn", "akorn_op", "akorn_ffn",
                ):
                    geom_loaded_params.append(p)
                else:
                    geom_new_params.append(p)
        for s in ql.output_scales():
            for p in s.parameters():
                p.data = p.data.float()
                p.requires_grad_(True)
                scale_params.append(p)
        if args.train_norms_conv:
            # Unlock ALL 48 layer RMSNorms, 12 Q/K layernorms (FP32 master), and 18 ShortConv kernels!
            norm_conv_params.append(_upgrade_rms_norm_to_fp32_master(ql.base, "operator_norm"))
            norm_conv_params.append(_upgrade_rms_norm_to_fp32_master(ql.base, "ffn_norm"))
            if ql.is_attn:
                norm_conv_params.append(_upgrade_rms_norm_to_fp32_master(ql.base.self_attn, "q_norm"))
                norm_conv_params.append(_upgrade_rms_norm_to_fp32_master(ql.base.self_attn, "k_norm"))
            else:
                for p in ql.base.conv.conv.parameters():
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    norm_conv_params.append(p)

    # Attach fast GPU frozen cache OR smooth differentiable alpha_T integral training across all 142 projections
    alpha_params = attach_gpu_weight_mode(qoft_layers, device, dtype, train_alpha=bool(args.train_alpha))

    param_groups = []
    cagrad_groups: list[tuple[str, list[nn.Parameter]]] = []
    if geom_loaded_params:
        param_groups.append({"params": geom_loaded_params, "lr": args.lr_loaded, "weight_decay": args.weight_decay})
        cagrad_groups.append(("geom_loaded", geom_loaded_params))
    if geom_new_params:
        param_groups.append({"params": geom_new_params, "lr": args.lr, "weight_decay": args.weight_decay})
        cagrad_groups.append(("geom_new", geom_new_params))
    if scale_params:
        param_groups.append({"params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0})
        cagrad_groups.append(("pos_scale", scale_params))
    if norm_conv_params:
        param_groups.append({"params": norm_conv_params, "lr": args.lr_norm, "weight_decay": 0.0})
        cagrad_groups.append(("norm_conv", norm_conv_params))
    if alpha_params:
        param_groups.append({"params": alpha_params, "lr": args.lr_alpha, "weight_decay": args.alpha_wd})
        cagrad_groups.append(("alpha_2trit", alpha_params))

    trainable_params = [p for _, plist in cagrad_groups for p in plist]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[params] Total trainable={n_trainable:,} across ALL 24 layers | groups: "
        + ", ".join(f"{name}={sum(p.numel() for p in pl):,}" for name, pl in cagrad_groups),
        flush=True,
    )

    # Load corpus & validation data
    opd = torch.load(corpus_path, weights_only=True)
    tr_tokens = opd["train_tokens"]
    is_stu_mask = list(opd["is_student_onpolicy"])
    teacher_ckpts = torch.load(sheaf_path, weights_only=True)
    N, T = tr_tokens.shape
    with torch.no_grad():
        h_tr_emb = F.embedding(tr_tokens.to(device), embed_w).cpu()

    tp_val = torch.load(os.path.join(args.data_dir, "tokens_calib_v2_expanded.pt"), weights_only=True)
    val_tokens = tp_val["val_tokens"]
    h_val_ref = torch.load(os.path.join(args.data_dir, "bf16_val_hfinal.pt"), weights_only=True).to(device=device, dtype=dtype)
    with torch.no_grad():
        h_val_emb = F.embedding(val_tokens.to(device), embed_w)

    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_val = torch.arange(val_tokens.shape[1], device=device).unsqueeze(0)
    rope_val = {lt: compute_rope_cos_sin(cfg, lt, pos_val, device, dtype) for lt in ("full_attention", "sliding_attention")}
    active_sheaf_ckpts = list(SHEAF_CKPT_LAYERS_DENSE) if (getattr(args, "sheaf_ckpts", "default") == "dense" and all(c in teacher_ckpts for c in SHEAF_CKPT_LAYERS_DENSE)) else list(SHEAF_CKPT_LAYERS)
    ckpt_set = set(active_sheaf_ckpts)
    thermo_tracker = ThermodynamicLearningTracker(ema_beta=0.9, damping=1e-4)
    fisher_precond = FisherNaturalPreconditioner(ema_beta=0.9, damping=1e-3, max_fisher_step=0.35) if getattr(args, "use_fisher_ng", False) else None

    # Group indices by on-policy flag so every micro-batch has clean uniform is_student_onpolicy!
    stu_idx = [i for i, f in enumerate(is_stu_mask) if f]
    off_idx = [i for i, f in enumerate(is_stu_mask) if not f]
    bs = int(args.batch_size)
    n_batches_ep = math.ceil(len(stu_idx) / bs) + math.ceil(len(off_idx) / bs)
    steps_per_ep = math.ceil(n_batches_ep / args.grad_accum)
    total_steps = max(steps_per_ep * args.epochs, 1)
    warmup_steps = max(int(0.12 * total_steps), 2)

    opt = torch.optim.AdamW(param_groups)

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    @torch.no_grad()
    def _eval_val() -> dict[str, float]:
        for ql in qoft_layers:
            ql.eval()
        h = h_val_emb
        for ql in qoft_layers:
            outs = []
            for b0 in range(0, h.shape[0], 8):
                outs.append(ql(h[b0 : b0 + 8], rope_cache=rope_val))
            h = torch.cat(outs, dim=0)
        tot_kl = tot_nll = top1_ok = 0.0
        n_toks = 0
        for i in range(val_tokens.shape[0]):
            hs = norm_head(h[i : i + 1])
            ht = norm_head(h_val_ref[i : i + 1])
            # Match exported inference/evaluation head (Margin-Gated FP32 lm_head, eliminates BF16 flips in best_state selection)
            ls, _ = margin_gated_fp32_head_logits(hs, lm_w, margin_tau=0.25)
            lt, _ = margin_gated_fp32_head_logits(ht, lm_w, margin_tau=0.25)
            lps = F.log_softmax(ls[0], dim=-1)
            lpt = F.log_softmax(lt[0], dim=-1)
            tot_kl += float((lpt.exp() * (lpt - lps)).sum().item())
            top1_ok += float((ls[0].argmax(dim=-1) == lt[0].argmax(dim=-1)).float().sum().item())
            tot_nll += float(F.cross_entropy(ls[0, :-1], val_tokens[i, 1:].to(device), reduction="sum").item())
            n_toks += val_tokens.shape[1] - 1
        return {
            "val_kl": tot_kl / max(val_tokens.numel(), 1),
            "val_ppl": math.exp(min(tot_nll / max(n_toks, 1), 30.0)),
            "val_top1": top1_ok / max(val_tokens.numel(), 1),
        }

    metrics_tbl = qualia.table("voltron-v8-a100-training-metrics", title="A100 v8 24L integral training metrics")
    v0 = _eval_val()
    print(f"[{args.run_name} Ep 0] val_KL={v0['val_kl']:.4f} | val_PPL={v0['val_ppl']:.2f} | val_Top1={v0['val_top1']*100:.2f}%", flush=True)
    await metrics_tbl.write([{
        "run_name": args.run_name,
        "opt_step": 0,
        "epoch": 0.0,
        "train_loss_task": float("nan"),
        "train_loss_sheaf": float("nan"),
        "train_margin_loss": float("nan"),
        "train_top1": float("nan"),
        "val_kl": float(v0["val_kl"]),
        "val_ppl": float(v0["val_ppl"]),
        "val_top1": float(v0["val_top1"]),
        "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
    }])

    best_score = v0["val_kl"] - 0.5 * v0["val_top1"]
    best_state = [p.detach().cpu().clone() for p in trainable_params]
    best_epoch = 0

    # Preallocate per-group gradient accumulators on A100 GPU
    acc_gt = {name: torch.zeros(sum(p.numel() for p in pl), device=device, dtype=torch.float32) for name, pl in cagrad_groups}
    acc_gs = {name: torch.zeros(sum(p.numel() for p in pl), device=device, dtype=torch.float32) for name, pl in cagrad_groups}
    use_tf_1s = bool(getattr(args, "use_true_fisher_1sample", False))
    acc_tf_map = {id(p): torch.zeros(p.shape, device=device, dtype=torch.float32) for p in trainable_params} if use_tf_1s else None
    micro_gt_buf: list[torch.Tensor] = []

    opt_step = 0
    history = []
    use_gckpt = bool(args.grad_ckpt)

    for ep in range(args.epochs):
        t_ep = time.perf_counter()
        for ql in qoft_layers:
            ql.train()
        stu_perm = [stu_idx[i] for i in torch.randperm(len(stu_idx)).tolist()]
        off_perm = [off_idx[i] for i in torch.randperm(len(off_idx)).tolist()]
        batches: list[tuple[list[int], bool]] = []
        for i in range(0, len(stu_perm), bs):
            batches.append((stu_perm[i : i + bs], True))
        for i in range(0, len(off_perm), bs):
            batches.append((off_perm[i : i + bs], False))
        b_order = torch.randperm(len(batches)).tolist()
        batches = [batches[i] for i in b_order]

        for gname in acc_gt:
            acc_gt[gname].zero_()
            acc_gs[gname].zero_()
        acc_n = 0
        acc_lt = acc_ls = acc_lm = acc_t1 = acc_ent_s = acc_ent_t = acc_dir = acc_hol = 0.0
        ep_lt = ep_ls = ep_lm = ep_t1 = ep_conf = 0.0

        for bi, (b_idx, is_onpol) in enumerate(tqdm(batches, desc=f"{args.run_name} ep {ep+1}/{args.epochs}", leave=False)):
            x_e = h_tr_emb[b_idx].to(device=device, dtype=dtype).requires_grad_(True)
            h_f, stu_ckpts = _forward_layers_with_ckpts(qoft_layers, x_e, rope_tr, ckpt_set, use_grad_ckpt=use_gckpt)
            ref_ckpts = [teacher_ckpts[c][b_idx].to(device=device, dtype=dtype) for c in active_sheaf_ckpts]

            loss_task, loss_sheaf, m = compute_opd_sheaf_cagrad_losses(
                h_f,
                ref_ckpts[-1],
                norm_head,
                lm_w,
                stu_ckpts=stu_ckpts,
                ref_ckpts=ref_ckpts,
                is_student_onpolicy=is_onpol,
                rev_kl_weight=float(args.rev_kl_weight),
                lambda_h=float(args.lambda_h),
                lambda_cos=float(args.lambda_cos),
                lambda_margin=float(args.lambda_margin),
                margin_tau=float(args.margin_tau),
                use_dirichlet_sheaf=bool(getattr(args, "use_dirichlet_sheaf", True)),
            )
            if args.train_alpha and args.lambda_alpha_reg > 0.0:
                reg = sum((p * p).mean() for p in alpha_params) / max(len(alpha_params), 1)
                loss_task = loss_task + float(args.lambda_alpha_reg) * reg
            if args.train_alpha and getattr(args, "lambda_mhe", 0.0) > 0.0:
                mhe_terms = []
                for ql in qoft_layers[::4]:
                    for mod in ql.base.modules():
                        if isinstance(mod, BalancedTernary2TritLinear) and hasattr(mod, "delta_log_alpha"):
                            w_cur = mod.dequantize(torch.float32)
                            w_ref = (mod._n_val_i8.float() * mod._alpha0_T.T.unsqueeze(-1)).reshape(mod.out_features, mod.in_features)
                            ml, _ = compute_hyperspherical_energy_loss(
                                w_cur, w_ref, s=2.0, half_space=True, max_neurons=128, sample_mode="random"
                            )
                            mhe_terms.append(ml)
                            break
                if mhe_terms:
                    loss_task = loss_task + float(args.lambda_mhe) * (sum(mhe_terms) / len(mhe_terms))

            if not (torch.isfinite(loss_task) and torch.isfinite(loss_sheaf)):
                print(f"[WARN] Non-finite loss at ep={ep+1} bi={bi}: task={loss_task.item()} sheaf={loss_sheaf.item()}", flush=True)
                continue

            need_sheaf = float(args.lambda_sheaf) > 0.0
            gt_list = torch.autograd.grad(
                loss_task, trainable_params, retain_graph=(need_sheaf or use_tf_1s), allow_unused=True
            )
            if need_sheaf:
                gs_list = torch.autograd.grad(
                    float(args.lambda_sheaf) * loss_sheaf, trainable_params, retain_graph=use_tf_1s, allow_unused=True
                )
            else:
                gs_list = [None] * len(trainable_params)
            if use_tf_1s and acc_tf_map is not None:
                tf_cur = estimate_true_fisher_diag_from_hidden(
                    h_f, norm_head, lm_w, trainable_params, temperature=1.0, chunk=32, retain_graph=False
                )
                for p, t_c in zip(trainable_params, tf_cur):
                    acc_tf_map[id(p)].add_(t_c)

            # Accumulate flat gradients per parameter group
            off_p = 0
            micro_parts = []
            for gname, plist in cagrad_groups:
                k = len(plist)
                gt_g = _flatten_grads(plist, gt_list[off_p : off_p + k])
                acc_gt[gname].add_(gt_g)
                acc_gs[gname].add_(_flatten_grads(plist, gs_list[off_p : off_p + k]))
                micro_parts.append(gt_g.detach().cpu())
                off_p += k
            micro_gt_buf.append(torch.cat(micro_parts, dim=0))

            acc_n += 1
            acc_lt += m["loss_task"]
            acc_ls += m["loss_sheaf"]
            acc_lm += m["margin_loss"]
            acc_t1 += m["top1_agree"]
            acc_ent_s += m["entropy_student"]
            acc_ent_t += m["entropy_teacher"]
            acc_dir += m["sheaf_dirichlet"]
            acc_hol += m["sheaf_holonomy_o3"]
            ep_lt += m["loss_task"]
            ep_ls += m["loss_sheaf"]
            ep_lm += m["margin_loss"]
            ep_t1 += m["top1_agree"]

            if acc_n >= args.grad_accum or (bi + 1 == len(batches)):
                opt.zero_grad(set_to_none=True)
                step_conf = 0.0
                flat_gt_all = torch.cat([acc_gt[gname] / acc_n for gname, _ in cagrad_groups], dim=0)
                tf_flat_all = (
                    torch.cat([acc_tf_map[id(p)].reshape(-1) / acc_n for p in trainable_params], dim=0)
                    if (use_tf_1s and acc_tf_map is not None)
                    else None
                )
                thermo_tracker.begin_step(
                    trainable_params,
                    grad_free_energy=flat_gt_all,
                    true_fisher_diag=tf_flat_all,
                    micro_grads=micro_gt_buf,
                )
                mtl_method = str(getattr(args, "mtl_method", "cagrad"))
                for gname, plist in cagrad_groups:
                    gt_m = acc_gt[gname] / acc_n
                    gs_m = acc_gs[gname] / acc_n
                    if (mtl_method != "cagrad" or args.cagrad_c > 0.0) and args.lambda_sheaf > 0.0 and gs_m.norm().item() > 1e-12:
                        d_comb, cinfo = _combine_2task_grads(gt_m, gs_m, mtl_method=mtl_method, cagrad_c=float(args.cagrad_c))
                        step_conf += float(cinfo["conflict"])
                    else:
                        d_comb = gt_m + gs_m
                    _assign_flat_grad(plist, d_comb)
                    acc_gt[gname].zero_()
                    acc_gs[gname].zero_()

                if fisher_precond is not None:
                    for pg in opt.param_groups:
                        pg_tf = (
                            [acc_tf_map[id(p)] / acc_n for p in pg["params"]]
                            if (use_tf_1s and acc_tf_map is not None)
                            else None
                        )
                        fisher_precond.precondition_grads(pg["params"], lr=float(pg["lr"]), true_fisher_diag=pg_tf)
                if acc_tf_map is not None:
                    for t_acc in acc_tf_map.values():
                        t_acc.zero_()
                micro_gt_buf.clear()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                trec = thermo_tracker.end_step(
                    trainable_params,
                    grad_free_energy=flat_gt_all,
                    free_energy_before=float(acc_lt / acc_n),
                    student_entropy=float(acc_ent_s / acc_n),
                    teacher_entropy=float(acc_ent_t / acc_n),
                )
                opt_step += 1
                ep_conf += step_conf / max(len(cagrad_groups), 1)
                if opt_step % 4 == 0 or (bi + 1 == len(batches)):
                    await metrics_tbl.write([{
                        "run_name": args.run_name,
                        "opt_step": int(opt_step),
                        "epoch": float(ep + (bi + 1) / len(batches)),
                        "train_loss_task": float(acc_lt / acc_n),
                        "train_loss_sheaf": float(acc_ls / acc_n),
                        "train_margin_loss": float(acc_lm / acc_n),
                        "train_top1": float(acc_t1 / acc_n),
                        "thermo_eta": float(trec["thermo_efficiency_eta"]),
                        "geodesic_eff": float(trec["geodesic_efficiency"]),
                        "entropy_ratio": float(trec["entropy_ratio_s_over_t"]),
                        "sheaf_dirichlet": float(acc_dir / acc_n),
                        "sheaf_holonomy_o3": float(acc_hol / acc_n),
                        "holonomy_qgl_hs": float(sum(ql.mean_qgl_holonomy_norm() for ql in qoft_layers) / max(len(qoft_layers), 1)),
                        "direction_ok": float(trec["direction_ok"]),
                        "val_kl": float("nan"),
                        "val_ppl": float("nan"),
                        "val_top1": float("nan"),
                        "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
                    }])
                acc_lt = acc_ls = acc_lm = acc_t1 = acc_ent_s = acc_ent_t = acc_dir = acc_hol = 0.0
                acc_n = 0

        ve = _eval_val()
        nb = max(len(batches), 1)
        rec = {
            "epoch": ep + 1,
            "train_loss_task": ep_lt / nb,
            "train_loss_sheaf": ep_ls / nb,
            "train_margin_loss": ep_lm / nb,
            "train_top1": ep_t1 / nb,
            "epoch_s": round(time.perf_counter() - t_ep, 1),
            **ve,
        }
        history.append(rec)
        score = ve["val_kl"] - 0.5 * ve["val_top1"]
        is_best = score < best_score
        if is_best:
            best_score = score
            best_epoch = ep + 1
            best_state = [p.detach().cpu().clone() for p in trainable_params]
        print(
            f"[{args.run_name} Ep {ep+1}/{args.epochs} ({rec['epoch_s']:.1f}s)] "
            f"task={rec['train_loss_task']:.4f} | sheaf={rec['train_loss_sheaf']:.4f} | "
            f"margin={rec['train_margin_loss']:.4f} | val_KL={ve['val_kl']:.4f} | "
            f"val_PPL={ve['val_ppl']:.2f} | val_Top1={ve['val_top1']*100:.2f}% {'*BEST*' if is_best else ''}",
            flush=True,
        )
        await metrics_tbl.write([{
            "run_name": args.run_name,
            "opt_step": int(opt_step),
            "epoch": float(ep + 1),
            "train_loss_task": float(rec["train_loss_task"]),
            "train_loss_sheaf": float(rec["train_loss_sheaf"]),
            "train_margin_loss": float(rec["train_margin_loss"]),
            "train_top1": float(rec["train_top1"]),
            "val_kl": float(ve["val_kl"]),
            "val_ppl": float(ve["val_ppl"]),
            "val_top1": float(ve["val_top1"]),
            "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
        }])

    # Restore best epoch state
    with torch.no_grad():
        for p, bp in zip(trainable_params, best_state):
            p.copy_(bp.to(device=p.device, dtype=p.dtype))
    print(f"[{args.run_name}] Restored best epoch={best_epoch} (best_score={best_score:.5f})", flush=True)

    # Free training tensors before saving & evaluating
    del acc_gt, acc_gs, opt, h_tr_emb, teacher_ckpts, h_val_emb, h_val_ref, embed_w, lm_w
    torch.cuda.empty_cache()

    alpha_bake_stats = bake_trained_alpha_and_cleanup(qoft_layers)
    # Restore base layer norms to bf16 cleanly for packed save & eval
    for ql in qoft_layers:
        ql.base.to(dtype=torch.bfloat16)

    # Save adapter checkpoint
    os.makedirs(os.path.dirname(args.save_adapter) or ".", exist_ok=True)
    save_meta = {
        "run_name": args.run_name,
        "base": args.save_packed_m6 if args.save_packed_m6 else args.m6_ckpt,
        "adapter_kind": args.adapter_kind,
        "block_size": 64,
        "separate_w1_w3": True,
        "adapt_op": True,
        "adapt_w2": bool(args.adapt_w2),
        "use_positive_output_scale": bool(args.use_positive_output_scale),
        "use_unitary_phase": bool(args.use_unitary_phase),
        "phase_bits": args.phase_bits,
        "phase_subpixels": int(args.phase_subpixels),
        "use_holonomic_su2": bool(args.use_holonomic_su2),
        "use_spin_tower": bool(args.use_spin_tower),
        "spin_l_max": int(args.spin_l_max),
        "use_cp2_su3": bool(args.use_cp2_su3),
        "use_akorn_energy": bool(args.use_akorn_energy),
        "holonomy_qgl_hs": float(sum(ql.mean_qgl_holonomy_norm() for ql in qoft_layers) / max(len(qoft_layers), 1)),
        "train_alpha": bool(args.train_alpha),
        "train_norms_conv": bool(args.train_norms_conv),
        "n_trainable_params": n_trainable,
        "best_epoch": best_epoch,
        "alpha_bake_stats": alpha_bake_stats,
        "embedding_norm_weight": norm_head.weight.detach().cpu().to(torch.bfloat16),
        "train_elapsed_s": round(time.perf_counter() - t_run, 1),
        "history": history,
    }
    _safe_save_adapter(qoft_layers, args.save_adapter, save_meta)
    # Enforce exact export <-> eval parity (F2a): reload the saved FP16 adapter weights before evaluating
    saved_ad = torch.load(args.save_adapter, map_location="cpu", weights_only=False).get("adapters", {})
    from cloud_job.run_cloud_v8_cagrad_margin_24l import _load_adapter_into_layers
    _load_adapter_into_layers(qoft_layers, saved_ad, device=device)

    # If full-model integral (alpha/norms/conv modified), save standalone drop-in 826 MB packed 2-trit checkpoint!
    if args.save_packed_m6 and (args.train_alpha or args.train_norms_conv):
        os.makedirs(os.path.dirname(args.save_packed_m6) or ".", exist_ok=True)
        save_sota_2trit_layers(
            [ql.base for ql in qoft_layers],
            stats={**m6_stats, "v8_integral_run": args.run_name, **alpha_bake_stats},
            hadamard_block=2048,
            path=args.save_packed_m6,
        )
        print(f"[saved] Standalone packed 2-trit integral model -> {args.save_packed_m6} ({os.path.getsize(args.save_packed_m6)/1e6:.1f} MB)", flush=True)

    # Run full canonical A100 evaluation!
    eval_res = evaluate_a100_model(
        qoft_layers, norm_head, cfg, snap_dir, args.cache_dir, args.data_dir,
        run_name=args.run_name,
        adapter_ckpt=args.save_adapter,
        device=device,
        run_triton_bench=bool(args.run_triton_bench),
    )
    eval_res["train_meta"] = {k: v for k, v in save_meta.items() if k != "embedding_norm_weight"}

    os.makedirs(args.results_dir, exist_ok=True)
    out_json = os.path.join(args.results_dir, f"{args.run_name}.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(eval_res, fh, indent=2)

    # Record into canonical Qualia runtime comparison table
    camp_tbl = qualia.table("voltron-v8-a100-campaign", title="Voltron 1.1 Mini v8 24L Integral A100 campaign")
    await camp_tbl.write(
        [{
            "method": args.run_name,
            "adapter_kind": args.adapter_kind,
            "train_alpha_45m": bool(args.train_alpha),
            "train_norms_conv": bool(args.train_norms_conv),
            "adapt_w2": bool(args.adapt_w2),
            "n_trainable_params": int(n_trainable),
            "corpus": args.corpus,
            "best_epoch": int(best_epoch),
            "train_s": float(save_meta["train_elapsed_s"]),
            "ppl_test": float(eval_res["ppl_test"]),
            "ppl_val": float(eval_res["ppl_val"]),
            "kl_test": float(eval_res["kl_test"]),
            "kl_val": float(eval_res["kl_val"]),
            "top1_test_pct": float(eval_res["top1_test_pct"]),
            "n_passed_24_strict_bf16": int(eval_res["n_passed_24_strict_bf16"]),
            "n_passed_24_strict_mg_fp32": int(eval_res["n_passed_24_strict_mg_fp32"]),
            "n_passed_24_strict": int(eval_res["n_passed_24_strict"]),
            "n_passed_24_semantic": int(eval_res["n_passed_24_semantic"]),
            "code_passed": int(eval_res["code_passed"]),
            "math_passed": int(eval_res["math_passed"]),
            "logic_passed": int(eval_res["logic_passed"]),
            "so64_wdist": float(eval_res["so64_weighted_dist"]),
            "so32_dist": float(eval_res["so32_conditioned_dist"]),
            "o3_holonomy": float(eval_res["o3_holonomy_diff"]),
            "bf16_head_flips": int(eval_res["test_bf16_head_flips"]),
            "margin_gated_flips": int(eval_res["test_margin_gated_flips"]),
            "max_ortho_err": float(eval_res["max_ortho_err"]),
            "adapter_mb": float(eval_res["adapter_mb"]),
            "promoted_joint_gate": bool(eval_res["joint_promotion_gate"]["promoted"]),
        }],
        row_ids=[args.run_name],
    )

    print(
        f"\n>>> [{args.run_name}] DONE in {save_meta['train_elapsed_s']:.0f}s train + {eval_res['eval_elapsed_s']:.0f}s eval | "
        f"test PPL={eval_res['ppl_test']:.2f} (val={eval_res['ppl_val']:.2f}) | "
        f"test KL={eval_res['kl_test']:.4f} | Top1={eval_res['top1_test_pct']:.2f}% | "
        f"24-task BF16={eval_res['n_passed_24_strict_bf16']}/24, MarginGated={eval_res['n_passed_24_strict_mg_fp32']}/24 "
        f"(sem={eval_res['n_passed_24_semantic']}/24; math={eval_res['math_passed']}/8, code={eval_res['code_passed']}/8, logic={eval_res['logic_passed']}/8) | "
        f"SO32={eval_res['so32_conditioned_dist']:.4f} | O3={eval_res['o3_holonomy_diff']:.4f} | "
        f"flips={eval_res['test_bf16_head_flips']}->{eval_res['test_margin_gated_flips']} | "
        f"PROMOTED={eval_res['joint_promotion_gate']['promoted']} | lost={eval_res['lost_vs_bf16']} | gained={eval_res['gained_vs_bf16']} | "
        f"triton={eval_res['triton_a100_bench']}",
        flush=True,
    )
    return eval_res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, required=True)
    ap.add_argument("--m6_ckpt", type=str, default="../model/voltron_m6_g32_packed.pt")
    ap.add_argument("--init_adapter", type=str, default="")
    ap.add_argument("--save_adapter", type=str, required=True)
    ap.add_argument("--save_packed_m6", type=str, default="")
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--cache_dir", type=str, default="v5_cache")
    ap.add_argument("--results_dir", type=str, default="results")
    ap.add_argument("--corpus", type=str, default="expanded336", choices=["opd128", "expanded336"])
    ap.add_argument("--adapter_kind", type=str, default="butterfly", choices=["butterfly", "so"])
    ap.add_argument("--adapt_w2", action="store_true")
    ap.add_argument("--use_positive_output_scale", action="store_true")
    ap.add_argument("--use_unitary_phase", action="store_true", help="Enable v11 partitionable UnitaryPhaseLayerSO2 (PAT + irrational-slope SLM)")
    ap.add_argument("--phase_bits", type=int, default=None, help="Optional finite-bit SLM quantization for PAT forward (e.g. 4 or 8)")
    ap.add_argument("--phase_subpixels", type=int, default=16, help="Irrational-slope subpixels per phase modulator (Harrison 2022)")
    ap.add_argument("--use_holonomic_su2", action="store_true", help="Enable v11.2 continuous non-Abelian HolonomicSU2GaugeLayer (phase x polarization + QGL)")
    ap.add_argument("--use_spin_tower", action="store_true", help="Enable v11.8 SO(3) SpinTowerEquivariantLayer l=0..l_max (NequIP 2101.03164 + e3nn)")
    ap.add_argument("--spin_l_max", type=int, default=3, choices=[0, 1, 2, 3], help="Maximum SO(3) spin order l_max (3 => 1+3+5+7=16 | 2048)")
    ap.add_argument("--use_cp2_su3", action="store_true", help="Enable v11.8 CP^2=SU(3)/U(2) Kahler isometry layer SU(3)->SO(6) (Brody & Hughston quant-ph/9906086)")
    ap.add_argument("--use_akorn_energy", action="store_true", help="Enable v11.8 AKOrN vector Kuramoto energy + so(N) rotation on S^{N-1} (Miyato et al. 2410.13821v1)")
    ap.add_argument("--train_alpha", action="store_true")
    ap.add_argument("--train_norms_conv", action="store_true")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--cagrad_c", type=float, default=0.5)
    ap.add_argument("--mtl_method", type=str, default="cagrad", choices=["cagrad", "nash", "pcgrad"], help="2-objective gradient combiner (cagrad, nash, or pcgrad)")
    ap.add_argument("--use_true_fisher_1sample", action="store_true", help="Use unbiased O(1) 1-sample True Fisher estimator (Kunstner 1905.12558 App. B Eq. 38)")
    ap.add_argument("--lambda_sheaf", type=float, default=0.25)
    ap.add_argument("--lambda_h", type=float, default=0.25)
    ap.add_argument("--lambda_cos", type=float, default=0.30)
    ap.add_argument("--lambda_margin", type=float, default=0.0)
    ap.add_argument("--margin_tau", type=float, default=2.0)
    ap.add_argument("--rev_kl_weight", type=float, default=0.5)
    ap.add_argument("--lambda_alpha_reg", type=float, default=0.05)
    ap.add_argument("--lambda_mhe", type=float, default=0.10, help="Half-Space MHE guard weight when --train_alpha is enabled (Liu 2018)")
    ap.add_argument("--use_fisher_ng", action="store_true", help="Enable Amari Fisher Natural Gradient preconditioner with trust region")
    ap.add_argument("--use_dirichlet_sheaf", action="store_true", default=True, help="Enable Bodnar 2022 Normalized Orthogonal Sheaf Dirichlet loss")
    ap.add_argument("--sheaf_ckpts", type=str, default="default", choices=["default", "dense"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr_loaded", type=float, default=1.5e-4)
    ap.add_argument("--lr_scale", type=float, default=4e-4)
    ap.add_argument("--lr_norm", type=float, default=2e-4)
    ap.add_argument("--lr_alpha", type=float, default=4e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--alpha_wd", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_triton_bench", action="store_true")
    ap.add_argument("--eval_only", action="store_true", help="Evaluate an already-saved --save_adapter checkpoint without retraining")
    args = ap.parse_args()
    asyncio.run(run_experiment(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
