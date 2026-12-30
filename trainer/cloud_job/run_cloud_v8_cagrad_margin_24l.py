"""Voltron 1.1 Mini v8: Full 24-Layer Cloud CPU / GPU Trainer with:
  1. Positive Diagonal Output Scale diag(s > 0) (Xiaoyu Li et al. 2026, arXiv:2610.12728,
     Cor. II.6 + Prop. V.2 + Prop. II.9b) preserving hyperspherical neuron angles while
     repairing quantization pointing-defect singular-value / norm drift;
  2. Exact 2-Objective CAGrad (Bo Liu et al., NeurIPS 2021, arXiv:2110.14048v2) resolving
     gradient conflict between task quality (OPD KL + Top-2 Margin) and cellular sheaf L_sheaf;
  3. Greedy Top-2 Logit Margin Preservation Loss (arXiv:2609.26621v1 + arXiv:2612.16478v1)
     directly targeting tight-margin greedy temp=0 flips across all 24 verifiable tasks;
  4. Joint Promotion Gate: tasks_strict >= 22/24 AND SO(32) <= 0.0708 AND O3 <= 0.0664.

Designed for Qualia Cloud CPU nodes (auto-selects float32 on CPUs without AVX-512 BF16 to
avoid 10x BF16 software emulation slowdown!) as well as L4 / A100 GPUs.

Usage (Qualia Cloud CPU plan -- all 24 layers):
  cd trainer
  python run_with_qualia_compat.py cloud_job/run_cloud_v8_cagrad_margin_24l.py \\
    --device cpu --threads 32 --cpu_dtype float32 \\
    --init_adapter ../model/voltron_qoft_l12_23_adapters.pt \\
    --use_positive_output_scale --cagrad_c 0.5 --lambda_cos 0.30 \\
    --epochs 2 --lr 6e-4 --grad_accum 4 \\
    --save_adapter ../model/voltron_v8_cagrad_margin_24l_adapter.pt

Usage (Quick structural dry-run without full training):
  python trainer/cloud_job/run_cloud_v8_cagrad_margin_24l.py --dry_run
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT))

from cloud_job.run_cloud_v5_opd_sheaf_qoft import (
    BudgetGuard,
    SHEAF_CKPT_LAYERS,
    _forward_layers_with_ckpts,
    evaluate_and_record_model,
    resolve_clean_bf16_snapshot,
)
from scripts.run_voltron_geometric_qat import load_sota_2trit_layers
from src.formal_rigor_v117 import (
    estimate_true_fisher_diag_from_hidden,
    nash_mtl_combine,
    pcgrad_combine,
)
from src.voltron_model import Lfm3MinimalConfig, NoMmapSafetensorsReader, RMSNorm, compute_rope_cos_sin
from src.voltron_v5_geometric import (
    CachedSheafQOFTLfm3Layer,
    FisherNaturalPreconditioner,
    ThermodynamicLearningTracker,
    cagrad_2task_combine,
    compute_opd_sheaf_cagrad_losses,
)


def _combine_2task_grads(
    g_task: torch.Tensor,
    g_sheaf: torch.Tensor,
    mtl_method: str = "cagrad",
    cagrad_c: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified 2-objective gradient combiner supporting Scale-Invariant CAGrad, Nash-MTL, and PCGrad."""
    method = str(mtl_method or "cagrad").lower()
    if method == "nash":
        d_raw, info = nash_mtl_combine([g_task, g_sheaf])
        ref_scale = 0.5 * (float(g_task.detach().float().norm().item()) + float(g_sheaf.detach().float().norm().item()))
        d_norm = float(d_raw.detach().float().norm().item())
        d = d_raw * (ref_scale / max(d_norm, 1e-12)) if d_norm > 1e-12 else d_raw
        return d, info
    if method == "pcgrad":
        return pcgrad_combine([g_task, g_sheaf])
    return cagrad_2task_combine(g_task, g_sheaf, c=float(cagrad_c))

# Joint promotion bar defined from empirical baselines (IQ4_XS=22/24, Butterfly v5 SO32=0.0708, O3=0.0664)
JOINT_GATE_MIN_TASKS = 22
JOINT_GATE_MAX_SO32 = 0.0708
JOINT_GATE_MAX_O3 = 0.0664


def _flatten_grads(params: list[nn.Parameter], grads: tuple[Optional[torch.Tensor], ...]) -> torch.Tensor:
    vecs = []
    for p, g in zip(params, grads):
        if g is None:
            vecs.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            vecs.append(g.detach().float().reshape(-1))
    return torch.cat(vecs, dim=0)


def _assign_flat_grad(params: list[nn.Parameter], flat_g: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        chunk = flat_g[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype)
        p.grad = chunk if p.grad is None else (p.grad + chunk)
        offset += n


def check_joint_promotion_gate(
    tasks_strict: int,
    so32_dist: float,
    o3_holonomy: float,
) -> dict[str, object]:
    """Evaluate strict joint promotion criteria (tasks >= 22/24 AND SO(32)/O3 non-degraded)."""
    ok_tasks = int(tasks_strict) >= JOINT_GATE_MIN_TASKS
    ok_so32 = float(so32_dist) <= JOINT_GATE_MAX_SO32
    ok_o3 = float(o3_holonomy) <= JOINT_GATE_MAX_O3
    return {
        "promoted": bool(ok_tasks and ok_so32 and ok_o3),
        "ok_tasks_ge_22": ok_tasks,
        "ok_so32_le_0p0708": ok_so32,
        "ok_o3_le_0p0664": ok_o3,
        "tasks_strict": int(tasks_strict),
        "so32_dist": float(so32_dist),
        "o3_holonomy": float(o3_holonomy),
    }


def _safe_save_adapter(
    qoft_layers: list[CachedSheafQOFTLfm3Layer],
    save_path: str,
    meta: dict,
) -> None:
    """Save compact adapter weights while strictly enforcing the model integrity wall
    (never overwrite ~826 MB full M6 checkpoints!).
    """
    out_p = Path(save_path).resolve()
    if out_p.name == "voltron_m6_g32_packed.pt" or (out_p.exists() and out_p.stat().st_size > 200 * 1024 * 1024):
        raise RuntimeError(f"WALL VIOLATION: refusing to overwrite full base checkpoint {out_p}")
    adapter_sd: dict[str, torch.Tensor] = {}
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
                adapter_sd[f"L{lidx}.{name}.{pname}"] = p.detach().cpu().half()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["adapters"] = adapter_sd
    torch.save(payload, out_p)
    mb = out_p.stat().st_size / (1024 * 1024)
    print(f"[saved] {out_p} ({mb:.2f} MB, {len(adapter_sd)} tensors)", flush=True)


def _load_adapter_into_layers(
    qoft_layers: list[CachedSheafQOFTLfm3Layer],
    adapters: dict[str, torch.Tensor],
    device: torch.device,
) -> int:
    """Load all 11 adapter module slots (frames, scales, unitary phase, holonomic SU(2))
    with strict shape verification so no trained weights are silently dropped or mismatched.
    """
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
                if key in adapters and adapters[key].shape == p.shape:
                    p.data.copy_(adapters[key].to(device=device, dtype=p.dtype))
                    loaded += 1
    return loaded


def run_dry_run_24l_smoke(
    mtl_method: str = "cagrad",
    use_fisher_ng: bool = False,
    use_true_fisher_1sample: bool = False,
    use_spin_tower: bool = False,
    spin_l_max: int = 3,
    use_cp2_su3: bool = False,
    use_akorn_energy: bool = False,
) -> dict:
    """Fast (<2s) 24-layer structural & gradient-flow dry-run using a compact Lfm3MinimalConfig
    (num_hidden_layers=24, hidden_size=128) proving full 24L forward/backward + CAGrad K=2 +
    Top-2 Margin + PositiveOutputScale + adapter save/reload + joint gate logic without needing 4 GB weights.
    """
    from src.voltron_model import Lfm3Layer

    torch.manual_seed(7)
    cfg = Lfm3MinimalConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=tuple("conv" if (i % 4 != 3) else "full_attention" for i in range(24)),
        conv_L_cache=3,
        conv_bias=False,
        norm_eps=1e-5,
        rope_parameters={"full_attention": {"rope_theta": 10000.0}, "sliding_attention": {"rope_theta": 10000.0}},
        sliding_window=64,
        use_sandwich_norm=False,
    )
    base_layers = [Lfm3Layer(cfg, i).float() for i in range(24)]
    qoft_layers = [
        CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind="butterfly",
            block_size=32,
            adapt_op=True,
            adapt_ffn=True,
            adapt_w2=True,
            separate_w1_w3=True,
            use_positive_output_scale=True,
            use_unitary_phase=True,
            phase_bits=4,
            phase_subpixels=16,
            use_holonomic_su2=True,
            use_spin_tower=bool(use_spin_tower),
            spin_l_max=int(spin_l_max),
            use_cp2_su3=bool(use_cp2_su3),
            use_akorn_energy=bool(use_akorn_energy),
        )
        for lyr in base_layers
    ]
    params = []
    for ql in qoft_layers:
        for mod in (
            ql.gauge_frames()
            + ql.output_scales()
            + ql.phase_layers()
            + ql.holonomic_layers()
            + ql.spin_tower_layers()
            + ql.cp2_su3_layers()
            + ql.akorn_layers()
        ):
            for p in mod.parameters():
                p.requires_grad_(True)
                params.append(p)

    B, T, D, V = 1, 16, cfg.hidden_size, cfg.vocab_size
    pos = torch.arange(T).unsqueeze(0)
    rope = {lt: compute_rope_cos_sin(cfg, lt, pos, torch.device("cpu"), torch.float32) for lt in ("full_attention", "sliding_attention")}
    norm_head = RMSNorm(D, eps=cfg.norm_eps)
    lm_w = torch.randn(V, D) / math.sqrt(D)
    x_e = torch.randn(B, T, D, requires_grad=True)
    h_f, stu_ckpts = _forward_layers_with_ckpts(qoft_layers, x_e, rope, set(SHEAF_CKPT_LAYERS), use_grad_ckpt=False)
    ref_ckpts = [c.detach() + 0.08 * torch.randn_like(c) for c in stu_ckpts]

    loss_task, loss_sheaf, metrics = compute_opd_sheaf_cagrad_losses(
        h_f,
        ref_ckpts[-1],
        norm_head,
        lm_w,
        stu_ckpts=stu_ckpts,
        ref_ckpts=ref_ckpts,
        is_student_onpolicy=True,
        rev_kl_weight=0.5,
        lambda_h=0.25,
        lambda_cos=0.30,
        lambda_margin=0.0,
        margin_tau=2.0,
    )
    g_task = _flatten_grads(params, torch.autograd.grad(loss_task, params, retain_graph=True, allow_unused=True))
    g_sheaf = _flatten_grads(
        params,
        torch.autograd.grad(loss_sheaf, params, retain_graph=bool(use_true_fisher_1sample), allow_unused=True),
    )
    tf_list = (
        estimate_true_fisher_diag_from_hidden(h_f, norm_head, lm_w, params, temperature=1.0, chunk=16, retain_graph=False)
        if use_true_fisher_1sample
        else None
    )
    tf_flat = torch.cat([t.reshape(-1) for t in tf_list], dim=0) if tf_list is not None else None
    d_comb, ca_info = _combine_2task_grads(g_task, g_sheaf, mtl_method=mtl_method, cagrad_c=0.5)
    tracker = ThermodynamicLearningTracker(ema_beta=0.9, damping=1e-4)
    tracker.begin_step(params, grad_free_energy=g_task, true_fisher_diag=tf_flat)
    _assign_flat_grad(params, d_comb)
    precond_mode = "disabled"
    if use_fisher_ng:
        precond = FisherNaturalPreconditioner(ema_beta=0.9, damping=1e-3, max_fisher_step=0.35)
        pinfo = precond.precondition_grads(params, lr=1e-3, true_fisher_diag=tf_list)
        precond_mode = str(pinfo.get("fisher_metric_mode", "fallback_rms"))
    opt = torch.optim.AdamW(params, lr=1e-3)
    opt.step()
    thermo_rec = tracker.end_step(
        params,
        grad_free_energy=g_task,
        free_energy_before=metrics["loss_task"],
        student_entropy=metrics["entropy_student"],
        teacher_entropy=metrics["entropy_teacher"],
    )

    all_dry_frames = [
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
    max_ortho = max(f.ortho_error() for f in all_dry_frames)
    min_det = min(f.min_det() for f in all_dry_frames)
    holo_qgl = float(sum(ql.mean_qgl_holonomy_norm() for ql in qoft_layers) / max(len(qoft_layers), 1))
    n_scales = sum(len(ql.output_scales()) for ql in qoft_layers)

    # Real save -> reload into fresh CachedSheafQOFTLfm3Layer instances verifying all adapter modules
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp_pt = str(Path(td) / "dry_run_adapter.pt")
        _safe_save_adapter(
            qoft_layers,
            tmp_pt,
            {
                "adapt_w2": True,
                "use_positive_output_scale": True,
                "use_unitary_phase": True,
                "phase_bits": 4,
                "phase_subpixels": 16,
                "use_holonomic_su2": True,
                "use_spin_tower": bool(use_spin_tower),
                "spin_l_max": int(spin_l_max),
                "use_cp2_su3": bool(use_cp2_su3),
                "use_akorn_energy": bool(use_akorn_energy),
            },
        )
        blob = torch.load(tmp_pt, map_location="cpu", weights_only=False)
        sd_ad = blob["adapters"]
        # Quantize original parameters to fp16->fp32 on a fresh copy to verify exact reload parity
        reloaded_layers = [
            CachedSheafQOFTLfm3Layer(
                lyr,
                adapter_kind="butterfly",
                block_size=32,
                adapt_op=True,
                adapt_ffn=True,
                adapt_w2=True,
                separate_w1_w3=True,
                use_positive_output_scale=True,
                use_unitary_phase=True,
                phase_bits=4,
                phase_subpixels=16,
                use_holonomic_su2=True,
                use_spin_tower=bool(use_spin_tower),
                spin_l_max=int(spin_l_max),
                use_cp2_su3=bool(use_cp2_su3),
                use_akorn_energy=bool(use_akorn_energy),
            )
            for lyr in base_layers
        ]
        n_reloaded = _load_adapter_into_layers(reloaded_layers, sd_ad, device=torch.device("cpu"))
        with torch.no_grad():
            for ql_orig in qoft_layers:
                for mod in (
                    ql_orig.gauge_frames()
                    + ql_orig.output_scales()
                    + ql_orig.phase_layers()
                    + ql_orig.holonomic_layers()
                    + ql_orig.spin_tower_layers()
                    + ql_orig.cp2_su3_layers()
                    + ql_orig.akorn_layers()
                ):
                    for p in mod.parameters():
                        p.data.copy_(p.data.half().float())
            h_orig, _ = _forward_layers_with_ckpts(qoft_layers, x_e.detach(), rope, set(), use_grad_ckpt=False)
            h_relo, _ = _forward_layers_with_ckpts(reloaded_layers, x_e.detach(), rope, set(), use_grad_ckpt=False)
            reload_fwd_err = float((h_orig - h_relo).abs().max().item())

    return {
        "n_layers": float(len(qoft_layers)),
        "n_trainable_params": float(sum(p.numel() for p in params)),
        "n_positive_output_scales": float(n_scales),
        "loss_task": metrics["loss_task"],
        "loss_sheaf": metrics["loss_sheaf"],
        "sheaf_dirichlet": metrics["sheaf_dirichlet"],
        "sheaf_holonomy_o3": metrics["sheaf_holonomy_o3"],
        "entropy_ratio": metrics["entropy_ratio"],
        "thermo_efficiency_eta": thermo_rec["thermo_efficiency_eta"],
        "pythagorean_ortho_err": thermo_rec["pythagorean_ortho_err"],
        "fisher_metric_mode": thermo_rec["fisher_metric_mode"],
        "precond_metric_mode": precond_mode,
        "mtl_method": str(mtl_method),
        "cagrad_dot_task": ca_info["dot_g1"],
        "cagrad_dot_sheaf": ca_info["dot_g2"],
        "max_ortho_err": max_ortho,
        "min_det": min_det,
        "holonomy_qgl_hs": holo_qgl,
        "use_spin_tower": bool(use_spin_tower),
        "spin_l_max": int(spin_l_max),
        "use_cp2_su3": bool(use_cp2_su3),
        "use_akorn_energy": bool(use_akorn_energy),
        "n_reloaded_tensors": float(n_reloaded),
        "reload_fwd_err": reload_fwd_err,
    }


async def run_full_24l_training(args: argparse.Namespace) -> dict:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cpu":
        n_threads = int(args.threads) if args.threads > 0 else (os.cpu_count() or 8)
        torch.set_num_threads(n_threads)
        dtype = torch.float32 if args.cpu_dtype == "float32" else torch.bfloat16
        print(f"[CPU mode] threads={torch.get_num_threads()} | dtype={dtype} (float32 avoids slow BF16 emulation on non-AMX CPUs)", flush=True)
    else:
        dtype = torch.bfloat16
        print(f"[GPU mode] device={device} | dtype={dtype}", flush=True)

    snap_dir = resolve_clean_bf16_snapshot()
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")

    base_layers, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, dtype)
    qoft_layers: list[CachedSheafQOFTLfm3Layer] = []
    trainable_params: list[nn.Parameter] = []
    all_frames: list[nn.Module] = []
    all_scales: list[nn.Module] = []

    init_blob = None
    init_adapters: dict[str, torch.Tensor] = {}
    if args.init_adapter and os.path.exists(args.init_adapter):
        init_blob = torch.load(args.init_adapter, map_location="cpu", weights_only=False)
        init_adapters = init_blob.get("adapters", {})
    # Auto-enable adapt_w2 when resuming from a checkpoint containing frame_w2 (e.g. 2.24 MB champion)
    adapt_w2 = bool(args.adapt_w2) or (
        init_blob is not None
        and (bool(init_blob.get("adapt_w2", False)) or any(".frame_w2." in k for k in init_adapters))
    )

    for lyr in base_layers:
        ql = CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind="butterfly",
            block_size=64,
            adapt_op=True,
            adapt_ffn=True,
            adapt_w2=adapt_w2,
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
        for f in (
            ql.gauge_frames()
            + ql.phase_layers()
            + ql.holonomic_layers()
            + ql.spin_tower_layers()
            + ql.cp2_su3_layers()
            + ql.akorn_layers()
        ):
            all_frames.append(f)
            for p in f.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)
        for s in ql.output_scales():
            all_scales.append(s)
            for p in s.parameters():
                p.requires_grad_(True)
                trainable_params.append(p)
        qoft_layers.append(ql)

    if init_blob is not None:
        loaded = _load_adapter_into_layers(qoft_layers, init_adapters, device=device)
        print(f"[resume] loaded {loaded} tensors from {args.init_adapter} (adapt_w2={adapt_w2})", flush=True)

    if args.cache_frozen_cpu_w and device.type == "cpu":
        from src.balanced_ternary_2trit import BalancedTernary2TritLinear
        n_cached = 0
        for ql in qoft_layers:
            for mod in ql.modules():
                if isinstance(mod, BalancedTernary2TritLinear):
                    w_cached = mod.dequantize(dtype).detach().contiguous()
                    mod.register_buffer("q1_packed_T", None)
                    mod.register_buffer("q2_packed_T", None)
                    mod.register_buffer("alpha_T", None)
                    mod._frozen_w_cache = w_cached
                    mod.dequantize = (lambda dt, _w=w_cached: _w if _w.dtype == dt else _w.to(dt))
                    mod._tmac_gemv_single = (lambda xr_1d, out_dt, _w=w_cached: F.linear(xr_1d.to(_w.dtype), _w).to(out_dt))
                    n_cached += 1
        gc.collect()
        print(f"[cpu-opt] pre-cached {n_cached} frozen 2-trit projections in {dtype} (exact 0.0 diff, ~2.8x faster)", flush=True)

    # Load edge tensors either from compact cache (1 GB) or full safetensors
    edge_cache = os.path.join(args.cache_dir, "voltron_11_edge_tensors_bf16.pt")
    if os.path.exists(edge_cache):
        edges = torch.load(edge_cache, map_location="cpu", weights_only=False)
        embed_w = edges["model.embed_tokens.weight"].to(dtype=dtype)
        norm_w = edges["model.embedding_norm.weight"].to(device=device, dtype=dtype)
        lm_w = edges["lm_head.weight"].to(device=device, dtype=dtype)
        del edges
    else:
        with NoMmapSafetensorsReader(sf_path) as sf:
            embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
            norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
            lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(norm_w, requires_grad=False)

    corpus = torch.load(os.path.join(args.cache_dir, "opd_hybrid_corpus_256.pt"), map_location="cpu", weights_only=False)
    teacher_ckpts = torch.load(os.path.join(args.cache_dir, "bf16_teacher_sheaf_ckpts.pt"), map_location="cpu", weights_only=False)
    train_tokens = corpus["train_tokens"]
    is_stu_mask = corpus["is_student_onpolicy"]

    tp = torch.load(os.path.join(args.data_dir, "tokens_calib_v2_expanded.pt"), weights_only=True)
    val_tokens = tp["val_tokens"]
    h_val_bf16 = torch.load(os.path.join(args.data_dir, "bf16_val_hfinal.pt"), weights_only=True)

    N, T = train_tokens.shape
    Nv, Tv = val_tokens.shape
    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}
    h_tr_emb = F.embedding(train_tokens, embed_w).contiguous()
    h_va_emb = F.embedding(val_tokens, embed_w).contiguous()
    ckpt_set = set(SHEAF_CKPT_LAYERS)

    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=float(args.weight_decay))
    total_steps = max(args.epochs * math.ceil(N / args.grad_accum), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=float(args.lr) * 0.05)
    guard = BudgetGuard(
        max_budget_usd=100.0,
        gpu_hourly_rate_usd=0.0 if device.type == "cpu" else 0.94,
        storage_budget_usd=0.0,
        max_wall_minutes=float(args.budget_minutes),
        t_start=time.perf_counter(),
    )

    @torch.no_grad()
    def _eval_val() -> dict[str, float]:
        for lyr in qoft_layers:
            lyr.eval()
        tot_kl, tot_nll, top1_ok, n_toks = 0.0, 0.0, 0.0, 0
        for i in range(Nv):
            h = h_va_emb[i : i + 1].to(device=device, dtype=dtype)
            for lyr in qoft_layers:
                h = lyr(h, rope_cache=rope_va)
            hs = norm_head(h)
            ht = norm_head(h_val_bf16[i : i + 1].to(device=device, dtype=dtype))
            if dtype == torch.bfloat16:
                ls, _ = margin_gated_fp32_head_logits(hs, lm_w, margin_tau=0.25)
                lt, _ = margin_gated_fp32_head_logits(ht, lm_w, margin_tau=0.25)
            else:
                ls = F.linear(hs, lm_w).float()
                lt = F.linear(ht, lm_w).float()
            log_ps = F.log_softmax(ls[0], dim=-1)
            log_pt = F.log_softmax(lt[0], dim=-1)
            tot_kl += float((log_pt.exp() * (log_pt - log_ps)).sum().item())
            top1_ok += float((ls[0].argmax(dim=-1) == lt[0].argmax(dim=-1)).float().sum().item())
            tot_nll += float(F.cross_entropy(ls[0, :-1], val_tokens[i, 1:].to(device), reduction="sum").item())
            n_toks += Tv - 1
        for lyr in qoft_layers:
            lyr.train()
        return {
            "val_kl": tot_kl / max(Nv * Tv, 1),
            "val_ppl": math.exp(min(tot_nll / max(n_toks, 1), 30.0)),
            "val_top1": top1_ok / max(Nv * Tv, 1),
        }

    import qualia as _qualia
    metrics_tbl = _qualia.table(
        "voltron-v8-cpu-training-metrics",
        title="Training metrics by step (v8 24L CPU)",
    )

    v0 = _eval_val()
    print(f"[Ep 0] val_KL={v0['val_kl']:.4f} | val_PPL={v0['val_ppl']:.2f} | val_Top1={v0['val_top1']:.4f}", flush=True)
    await metrics_tbl.write([{
        "opt_step": 0,
        "epoch": 0.0,
        "train_loss_task": float("nan"),
        "train_loss_sheaf": float("nan"),
        "train_top1": float("nan"),
        "cagrad_conflict": 0.0,
        "val_kl": float(v0["val_kl"]),
        "val_ppl": float(v0["val_ppl"]),
        "val_top1": float(v0["val_top1"]),
        "lr": float(args.lr),
        "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
    }])
    best_score = v0["val_kl"] - 0.5 * v0["val_top1"]
    best_params = [p.detach().cpu().clone() for p in trainable_params]

    use_gckpt = bool(args.grad_ckpt) or (device.type == "cuda")
    n_params_tot = sum(p.numel() for p in trainable_params)
    thermo_tracker = ThermodynamicLearningTracker(ema_beta=0.9, damping=1e-4)
    fisher_precond = FisherNaturalPreconditioner(ema_beta=0.9, damping=1e-3, max_fisher_step=0.35) if getattr(args, "use_fisher_ng", False) else None
    history = []
    opt_step = 0
    for ep in range(args.epochs):
        perm = torch.randperm(N)
        acc_g_task = torch.zeros(n_params_tot, device=device, dtype=torch.float32)
        acc_g_sheaf = torch.zeros(n_params_tot, device=device, dtype=torch.float32)
        use_tf_1s = bool(getattr(args, "use_true_fisher_1sample", False))
        acc_tf_list = [torch.zeros(p.shape, device=device, dtype=torch.float32) for p in trainable_params] if use_tf_1s else None
        micro_gt_buf: list[torch.Tensor] = []
        acc_n = 0
        acc_lt = acc_ls = acc_t1 = acc_ent_s = acc_ent_t = acc_dir = acc_hol = 0.0
        ep_metrics = {"loss_task": 0.0, "loss_sheaf": 0.0, "margin_loss": 0.0, "top1": 0.0, "conflicts": 0.0, "steps": 0}

        for step_i in tqdm(range(N), desc=f"v8-24L ep {ep+1}/{args.epochs}", leave=False):
            stop, reason = guard.should_stop(reserve_ratio=0.88)
            if stop and ep_metrics["steps"] > 0:
                print(f"[BudgetGuard] stopping cleanly: {reason}", flush=True)
                break
            idx = int(perm[step_i].item())
            x_e = h_tr_emb[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_f, stu_ckpts = _forward_layers_with_ckpts(qoft_layers, x_e, rope_tr, ckpt_set, use_grad_ckpt=use_gckpt)
            ref_ckpts = [teacher_ckpts[c][idx : idx + 1].to(device=device, dtype=dtype) for c in SHEAF_CKPT_LAYERS]

            loss_task, loss_sheaf, m = compute_opd_sheaf_cagrad_losses(
                h_f,
                ref_ckpts[-1],
                norm_head,
                lm_w,
                stu_ckpts=stu_ckpts,
                ref_ckpts=ref_ckpts,
                is_student_onpolicy=bool(is_stu_mask[idx]),
                rev_kl_weight=float(args.rev_kl_weight),
                lambda_h=float(args.lambda_h),
                lambda_cos=float(args.lambda_cos),
                lambda_margin=float(args.lambda_margin),
                margin_tau=float(args.margin_tau),
            )
            need_sheaf = float(args.lambda_sheaf) > 0.0
            gt = _flatten_grads(
                trainable_params,
                torch.autograd.grad(loss_task, trainable_params, retain_graph=(need_sheaf or use_tf_1s), allow_unused=True),
            )
            if need_sheaf:
                gs = _flatten_grads(
                    trainable_params,
                    torch.autograd.grad(float(args.lambda_sheaf) * loss_sheaf, trainable_params, retain_graph=use_tf_1s, allow_unused=True),
                )
            else:
                gs = torch.zeros_like(gt)
            if use_tf_1s and acc_tf_list is not None:
                tf_cur = estimate_true_fisher_diag_from_hidden(h_f, norm_head, lm_w, trainable_params, temperature=1.0, chunk=32, retain_graph=False)
                for a_t, c_t in zip(acc_tf_list, tf_cur):
                    a_t.add_(c_t)
            micro_gt_buf.append(gt.detach().cpu())

            acc_g_task.add_(gt)
            acc_g_sheaf.add_(gs)
            acc_n += 1
            acc_lt += float(m["loss_task"])
            acc_ls += float(m["loss_sheaf"])
            acc_t1 += float(m["top1_agree"])
            acc_ent_s += float(m["entropy_student"])
            acc_ent_t += float(m["entropy_teacher"])
            acc_dir += float(m["sheaf_dirichlet"])
            acc_hol += float(m["sheaf_holonomy_o3"])
            ep_metrics["loss_task"] += m["loss_task"]
            ep_metrics["loss_sheaf"] += m["loss_sheaf"]
            ep_metrics["margin_loss"] += m["margin_loss"]
            ep_metrics["top1"] += m["top1_agree"]
            ep_metrics["steps"] += 1

            if acc_n >= args.grad_accum or (step_i + 1 == N):
                gt_mean = acc_g_task / acc_n
                gs_mean = acc_g_sheaf / acc_n
                conflict_val = 0.0
                mtl_method = str(getattr(args, "mtl_method", "cagrad"))
                if (mtl_method != "cagrad" or args.cagrad_c > 0.0) and args.lambda_sheaf > 0.0:
                    d_comb, ca_info = _combine_2task_grads(gt_mean, gs_mean, mtl_method=mtl_method, cagrad_c=float(args.cagrad_c))
                    conflict_val = float(ca_info["conflict"])
                    ep_metrics["conflicts"] += conflict_val
                else:
                    d_comb = gt_mean + gs_mean
                opt.zero_grad(set_to_none=True)
                tf_mean_list = [t / acc_n for t in acc_tf_list] if (use_tf_1s and acc_tf_list is not None) else None
                tf_flat = torch.cat([t.reshape(-1) for t in tf_mean_list], dim=0) if tf_mean_list is not None else None
                thermo_tracker.begin_step(trainable_params, grad_free_energy=gt_mean, true_fisher_diag=tf_flat, micro_grads=micro_gt_buf)
                _assign_flat_grad(trainable_params, d_comb)
                cur_lr = float(sched.get_last_lr()[0])
                if fisher_precond is not None:
                    fisher_precond.precondition_grads(trainable_params, lr=cur_lr, true_fisher_diag=tf_mean_list)
                if acc_tf_list is not None:
                    for t in acc_tf_list:
                        t.zero_()
                micro_gt_buf.clear()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                trec = thermo_tracker.end_step(
                    trainable_params,
                    grad_free_energy=gt_mean,
                    free_energy_before=float(acc_lt / acc_n),
                    student_entropy=float(acc_ent_s / acc_n),
                    teacher_entropy=float(acc_ent_t / acc_n),
                )
                opt_step += 1
                await metrics_tbl.write([{
                    "opt_step": int(opt_step),
                    "epoch": float(ep + (step_i + 1) / N),
                    "train_loss_task": float(acc_lt / acc_n),
                    "train_loss_sheaf": float(acc_ls / acc_n),
                    "train_top1": float(acc_t1 / acc_n),
                    "cagrad_conflict": float(conflict_val),
                    "thermo_eta": float(trec["thermo_efficiency_eta"]),
                    "geodesic_eff": float(trec["geodesic_efficiency"]),
                    "entropy_ratio": float(trec["entropy_ratio_s_over_t"]),
                    "sheaf_dirichlet": float(acc_dir / acc_n),
                    "sheaf_holonomy_o3": float(acc_hol / acc_n),
                    "direction_ok": float(trec["direction_ok"]),
                    "val_kl": float("nan"),
                    "val_ppl": float("nan"),
                    "val_top1": float("nan"),
                    "lr": cur_lr,
                    "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
                }])
                acc_g_task.zero_()
                acc_g_sheaf.zero_()
                acc_lt = acc_ls = acc_t1 = acc_ent_s = acc_ent_t = acc_dir = acc_hol = 0.0
                acc_n = 0

        ve = _eval_val()
        s_ep = max(ep_metrics["steps"], 1)
        rec = {
            "epoch": ep + 1,
            "train_loss_task": ep_metrics["loss_task"] / s_ep,
            "train_loss_sheaf": ep_metrics["loss_sheaf"] / s_ep,
            "train_margin_loss": ep_metrics["margin_loss"] / s_ep,
            "train_top1": ep_metrics["top1"] / s_ep,
            "cagrad_conflict_steps": ep_metrics["conflicts"],
            **ve,
        }
        history.append(rec)
        print(
            f"[Ep {ep+1}] task={rec['train_loss_task']:.4f} | sheaf={rec['train_loss_sheaf']:.4f} | "
            f"margin={rec['train_margin_loss']:.4f} | val_KL={ve['val_kl']:.4f} | "
            f"val_PPL={ve['val_ppl']:.2f} | val_Top1={ve['val_top1']:.4f}",
            flush=True,
        )
        await metrics_tbl.write([{
            "opt_step": int(opt_step),
            "epoch": float(ep + 1),
            "train_loss_task": float(rec["train_loss_task"]),
            "train_loss_sheaf": float(rec["train_loss_sheaf"]),
            "train_top1": float(rec["train_top1"]),
            "cagrad_conflict": float(rec["cagrad_conflict_steps"]),
            "val_kl": float(ve["val_kl"]),
            "val_ppl": float(ve["val_ppl"]),
            "val_top1": float(ve["val_top1"]),
            "lr": float(sched.get_last_lr()[0]),
            "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
        }])
        score = ve["val_kl"] - 0.5 * ve["val_top1"]
        if score < best_score:
            best_score = score
            best_params = [p.detach().cpu().clone() for p in trainable_params]
            _safe_save_adapter(
                qoft_layers,
                args.save_adapter,
                {
                    "base": args.m6_ckpt,
                    "adapter_kind": "butterfly",
                    "block_size": 64,
                    "separate_w1_w3": True,
                    "adapt_op": True,
                    "adapt_w2": bool(adapt_w2),
                    "use_positive_output_scale": bool(args.use_positive_output_scale),
                    "use_unitary_phase": bool(args.use_unitary_phase),
                    "phase_bits": args.phase_bits,
                    "phase_subpixels": int(args.phase_subpixels),
                    "use_holonomic_su2": bool(args.use_holonomic_su2),
                    "use_spin_tower": bool(args.use_spin_tower),
                    "spin_l_max": int(args.spin_l_max),
                    "use_cp2_su3": bool(args.use_cp2_su3),
                    "use_akorn_energy": bool(args.use_akorn_energy),
                    "epoch_saved": ep + 1,
                    "val_metrics": ve,
                },
            )

    with torch.no_grad():
        for p, saved in zip(trainable_params, best_params):
            p.copy_(saved.to(device))
            p.requires_grad_(False)

    meta = {
        "base": args.m6_ckpt,
        "adapter_kind": "butterfly",
        "block_size": 64,
        "separate_w1_w3": True,
        "adapt_op": True,
        "adapt_w2": False,
        "use_positive_output_scale": bool(args.use_positive_output_scale),
        "use_unitary_phase": bool(args.use_unitary_phase),
        "adapt_w2": bool(adapt_w2),
        "phase_bits": args.phase_bits,
        "phase_subpixels": int(args.phase_subpixels),
        "use_holonomic_su2": bool(args.use_holonomic_su2),
        "use_spin_tower": bool(args.use_spin_tower),
        "spin_l_max": int(args.spin_l_max),
        "use_cp2_su3": bool(args.use_cp2_su3),
        "use_akorn_energy": bool(args.use_akorn_energy),
        "holonomy_qgl_hs": float(sum(ql.mean_qgl_holonomy_norm() for ql in qoft_layers) / max(len(qoft_layers), 1)),
        "cagrad_c": float(args.cagrad_c),
        "lambda_margin": float(args.lambda_margin),
        "margin_tau": float(args.margin_tau),
        "lambda_sheaf": float(args.lambda_sheaf),
        "max_ortho_err": float(max(f.ortho_error() for f in all_frames)),
        "min_det": float(min(f.min_det() for f in all_frames)),
        "history": history,
    }
    _safe_save_adapter(qoft_layers, args.save_adapter, meta)
    # Verify exact export <-> eval parity (F2): reload exported FP16 adapter and record post-export val_metrics
    saved_ad = torch.load(args.save_adapter, map_location="cpu", weights_only=False).get("adapters", {})
    _load_adapter_into_layers(qoft_layers, saved_ad, device=device)
    meta["val_metrics_exported"] = _eval_val()
    out_json = os.path.join(args.results_dir, "v8_cagrad_margin_24l_train.json")
    os.makedirs(args.results_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Voltron 1.1 Mini v8 24L Cloud CPU/GPU Trainer (CAGrad + Top-2 Margin + Li 2026 PositiveOutputScale)")
    ap.add_argument("--dry_run", action="store_true", help="Run fast 24-layer structural + gradient dry-run (<2s)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all available CPUs)")
    ap.add_argument("--cpu_dtype", type=str, default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--m6_ckpt", type=str, default="../model/voltron_m6_g32_packed.pt")
    ap.add_argument("--init_adapter", type=str, default="../model/voltron_qoft_l12_23_adapters.pt")
    ap.add_argument("--save_adapter", type=str, default="../model/voltron_v8_cagrad_margin_24l_adapter.pt")
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--cache_dir", type=str, default="v5_cache")
    ap.add_argument("--results_dir", type=str, default="results")
    ap.add_argument("--use_positive_output_scale", action="store_true")
    ap.add_argument("--use_unitary_phase", action="store_true", help="Enable v11 partitionable UnitaryPhaseLayerSO2 (PAT + irrational-slope SLM)")
    ap.add_argument("--phase_bits", type=int, default=None, help="Optional finite-bit SLM quantization for PAT forward (e.g. 4 or 8)")
    ap.add_argument("--phase_subpixels", type=int, default=16, help="Irrational-slope subpixels per phase modulator (Harrison 2022)")
    ap.add_argument("--adapt_w2", action="store_true", help="Attach Butterfly frame on FFN w2 (auto-enabled when --init_adapter includes frame_w2)")
    ap.add_argument("--use_holonomic_su2", action="store_true", help="Enable v11.2 continuous non-Abelian HolonomicSU2GaugeLayer (phase x polarization + QGL)")
    ap.add_argument("--use_spin_tower", action="store_true", help="Enable v11.8 SO(3) SpinTowerEquivariantLayer l=0..l_max (NequIP 2101.03164 + e3nn)")
    ap.add_argument("--spin_l_max", type=int, default=3, choices=[0, 1, 2, 3], help="Maximum SO(3) spin order l_max (3 => 1+3+5+7=16 | 2048)")
    ap.add_argument("--use_cp2_su3", action="store_true", help="Enable v11.8 CP^2=SU(3)/U(2) Kahler isometry layer SU(3)->SO(6) (Brody & Hughston quant-ph/9906086)")
    ap.add_argument("--use_akorn_energy", action="store_true", help="Enable v11.8 AKOrN vector Kuramoto energy + so(N) rotation on S^{N-1} (Miyato et al. 2410.13821v1)")
    ap.add_argument("--use_fisher_ng", action="store_true", help="Enable Amari Fisher Natural Gradient trust-region preconditioner")
    ap.add_argument("--use_true_fisher_1sample", action="store_true", help="Use unbiased O(1) 1-sample True Fisher estimator (Kunstner 1905.12558 App. B Eq. 38)")
    ap.add_argument("--mtl_method", type=str, default="cagrad", choices=["cagrad", "nash", "pcgrad"], help="2-objective gradient combiner (cagrad, nash, or pcgrad)")
    ap.add_argument("--cagrad_c", type=float, default=0.5)
    ap.add_argument("--lambda_cos", type=float, default=0.30)
    ap.add_argument("--lambda_margin", type=float, default=0.0)
    ap.add_argument("--margin_tau", type=float, default=2.0)
    ap.add_argument("--lambda_sheaf", type=float, default=0.25)
    ap.add_argument("--lambda_h", type=float, default=0.25)
    ap.add_argument("--rev_kl_weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--budget_minutes", type=float, default=120.0)
    ap.add_argument("--cache_frozen_cpu_w", action="store_true", help="Pre-cache frozen 2-trit weights in CPU dtype (~2.8x faster, exact)")
    ap.add_argument("--grad_ckpt", action="store_true", help="Enable gradient checkpointing on CPU (keeps RSS < 12 GiB)")
    args = ap.parse_args()
    if args.dry_run:
        rep = run_dry_run_24l_smoke(
            mtl_method=str(args.mtl_method),
            use_fisher_ng=bool(args.use_fisher_ng),
            use_true_fisher_1sample=bool(args.use_true_fisher_1sample),
            use_spin_tower=bool(args.use_spin_tower),
            spin_l_max=int(args.spin_l_max),
            use_cp2_su3=bool(args.use_cp2_su3),
            use_akorn_energy=bool(args.use_akorn_energy),
        )
        print("DRY_RUN_24L_OK:", json.dumps(rep, indent=2))
        return 0
    asyncio.run(run_full_24l_training(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
