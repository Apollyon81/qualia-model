"""Controlled RTX 3050 Pilot for Plan v4 (Category Theory + Orthogonal Sheaves + QOFT):
  1. Input-Centric QOFT (OFTv2, arXiv:2506.19847 EMNLP 2025) with Cayley-Neumann orthogonal
     rotations on FROZEN M6 2-trit weights & scales (preserving exact Hyperspherical Energy!)
     under Pure-KL Variational Free Energy (lambda_ce=0.0) + layer-transport coherence.
  2. Layer-to-layer Orthogonal Cellular Sheaf / Procrustes Transport Audit (inspired by
     arXiv:2610.17117 'Gluing Local Contexts' & arXiv:2206.08702) measuring inter-layer
     orthogonal transport distortion ||R_stu - R_ref||_F and sheaf Dirichlet residual across
     BF16_clean, M6, QAT_PureKL_Cayley_HESTIA, and QOFT_CayleyNeumann_PureKL.
"""
from __future__ import annotations

import asyncio
import copy
import gc
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.eval_suite import get_expanded_capability_tasks
from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_geometric_qat import compute_free_energy_distill_loss
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    RMSNorm,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
)
from scripts.run_voltron_geometric_qat import (
    _forward_all_layers_ckpt,
    _summarize_24,
    load_sota_2trit_layers,
)
from scripts.run_voltron_pure_kl_qat import ensure_balanced_teacher_cache


class InputCentricQOFTLinear(nn.Module):
    """OFTv2 / QOFT (arXiv:2506.19847, EMNLP 2025) wrapper around a FROZEN BalancedTernary2TritLinear.

    Applies block-diagonal orthogonal rotation R^T directly to the input vector x (O(n*d + d*b)
    instead of O(n*d^2)) before the frozen quantized linear map:
        y = W_M6 (R^T x),   R = block_diag(R_1, ..., R_B) in SO(b)^B
    Because W_M6 (trits AND scales) is 100% frozen and R is orthogonal, pairwise neuron angles
    and Hyperspherical Energy of the pretrained quantized layer are strictly preserved!

    During training, uses inversion-free Cayley-Neumann approximation:
        R_i ~= (I + Q_i) (I + sum_{k=1}^{K} Q_i^k),   Q_i = 0.5 * (A_i - A_i^T)
    During eval/export, switches to exact Cayley R_i = (I + Q_i)(I - Q_i)^{-1} (||R^T R - I|| ~ 1e-6).
    """

    def __init__(
        self,
        frozen_mod: BalancedTernary2TritLinear,
        block_size: int = 64,
        neumann_order: int = 4,
    ):
        super().__init__()
        assert frozen_mod.in_features % block_size == 0
        self.frozen_mod = frozen_mod
        for p in self.frozen_mod.parameters():
            p.requires_grad_(False)
        self.in_features = frozen_mod.in_features
        self.out_features = frozen_mod.out_features
        self.block_size = block_size
        self.n_blocks = self.in_features // block_size
        self.neumann_order = neumann_order
        # Initialize at exact identity R = I (zero distortion at step 0!)
        self.skew_A = nn.Parameter(torch.zeros(self.n_blocks, block_size, block_size, dtype=torch.float32))
        self.register_buffer("eye_blk", torch.eye(block_size, dtype=torch.float32).unsqueeze(0))
        self.use_exact_cayley: bool = False

    def _compute_R_blocks(self) -> torch.Tensor:
        Q = 0.5 * (self.skew_A - self.skew_A.transpose(-1, -2))
        # Clamp skew norm gently for guaranteed Neumann series convergence ||Q|| < 0.6
        q_norm = Q.flatten(1).norm(dim=-1).clamp(min=1e-8)
        scale = torch.clamp(0.45 / q_norm, max=1.0).view(-1, 1, 1)
        Q = Q * scale
        I = self.eye_blk.to(device=Q.device, dtype=torch.float32)
        if self.use_exact_cayley or (not self.training):
            return torch.linalg.solve(I - Q, I + Q)
        # Cayley-Neumann approximation (inversion-free during training!)
        inv_approx = I.expand_as(Q).clone()
        q_pow = Q
        for _ in range(self.neumann_order):
            inv_approx = inv_approx + q_pow
            q_pow = torch.bmm(q_pow, Q)
        return torch.bmm(I + Q, inv_approx)

    @torch.no_grad()
    def ortho_error(self) -> float:
        old = self.use_exact_cayley
        self.use_exact_cayley = True
        R = self._compute_R_blocks()
        self.use_exact_cayley = old
        err = torch.bmm(R.transpose(-1, -2), R) - self.eye_blk.to(R.device)
        return float(err.flatten(1).norm(dim=-1).max().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply R^T directly on input activations [..., in_features] -> [..., B, b]
        R = self._compute_R_blocks().to(dtype=x.dtype)
        orig_shape = x.shape
        xb = x.reshape(-1, self.n_blocks, self.block_size)
        # x_rot[t, b, j] = sum_i xb[t, b, i] * R[b, i, j]  (equivalent to R^T x per block)
        x_rot = torch.einsum("tbi,bij->tbj", xb, R).reshape(orig_shape)
        return self.frozen_mod(x_rot)


def _orthogonal_procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Solve min_{R in O(k)} ||X R - Y||_F via SVD of X^T Y (CPU float32)."""
    M = X.T @ Y
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh


@torch.no_grad()
def collect_layer_summaries(
    tokens: torch.Tensor,
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    layer_provider,
    device: torch.device,
    desc: str,
    sub_tokens: int = 256,
) -> list[torch.Tensor]:
    """Collect [sub_tokens, hidden_size] float32 activation snapshots at every layer l=0..23."""
    with NoMmapSafetensorsReader(sf_path) as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=torch.bfloat16)
    h = F.embedding(tokens, embed_w).contiguous()  # [N, T, D] on CPU
    N, T, D = h.shape
    pos = torch.arange(T, device=device).unsqueeze(0)
    rope = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.bfloat16) for lt in ("full_attention", "sliding_attention")}
    # Deterministic subsample indices across [N*T] for fast Procrustes SVD
    total = N * T
    step = max(total // sub_tokens, 1)
    idx_sub = torch.arange(0, total, step)[:sub_tokens]

    snaps: list[torch.Tensor] = []
    for lidx in tqdm(range(cfg.num_hidden_layers), desc=desc, leave=False):
        lyr = layer_provider(lidx, device)
        for s in range(0, N, 4):
            e = min(s + 4, N)
            rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope.items()}
            h[s:e] = lyr(h[s:e].to(device=device, dtype=torch.bfloat16), rope_cache=rc).cpu()
        if hasattr(lyr, "to"):
            lyr.to("cpu")
        torch.cuda.empty_cache()
        snaps.append(h.reshape(total, D)[idx_sub].float().clone())
    return snaps


def audit_orthogonal_sheaf_coherence(
    snaps_ref: list[torch.Tensor],
    snaps_stu: list[torch.Tensor],
    proj_dim: int = 64,
) -> dict:
    """Compute layer-to-layer Cellular Sheaf O(k)-bundle metrics (inspired by arXiv:2610.17117):
      - Build layerwise PCA bases P_l [D, k] from centered BF16 reference activations.
      - Fit exact orthogonal Procrustes parallel transport R_{l->l+1} in O(k) for ref & student.
      - Measure:
          (1) transport_angle_dist: ||R_stu - R_ref||_F / sqrt(k) (mean & late L20-23)
          (2) sheaf_dirichlet_ref_vs_stu: relative coboundary residual ||Z_l R_ref - Z_{l+1}||_F / ||Z_{l+1}||_F
          (3) transport_excess_energy: stu Dirichlet residual - ref Dirichlet residual
    """
    L = len(snaps_ref)
    # Build layerwise PCA projection matrices from reference BF16
    Ps, mus, Z_ref, Z_stu = [], [], [], []
    for l in range(L):
        Xr = snaps_ref[l]
        mu = Xr.mean(dim=0, keepdim=True)
        Xrc = Xr - mu
        _, _, Vh = torch.linalg.svd(Xrc, full_matrices=False)
        P = Vh[:proj_dim].T  # [D, k]
        Ps.append(P)
        mus.append(mu)
        Z_ref.append((Xrc @ P))
        Z_stu.append(((snaps_stu[l] - mu) @ P))

    per_edge = []
    for l in range(L - 1):
        R_ref = _orthogonal_procrustes(Z_ref[l], Z_ref[l + 1])
        R_stu = _orthogonal_procrustes(Z_stu[l], Z_stu[l + 1])
        # Normalized chordal distance on O(k) (0 = identical transport, up to 2)
        t_dist = float((R_stu - R_ref).norm().item() / math.sqrt(proj_dim))
        # Sheaf coboundary residual under reference parallel transport R_ref
        res_ref = float((Z_ref[l] @ R_ref - Z_ref[l + 1]).norm().item() / Z_ref[l + 1].norm().clamp(min=1e-8).item())
        res_stu = float((Z_stu[l] @ R_ref - Z_stu[l + 1]).norm().item() / Z_stu[l + 1].norm().clamp(min=1e-8).item())
        # Also intrinsic student Dirichlet residual under its own R_stu
        res_stu_own = float((Z_stu[l] @ R_stu - Z_stu[l + 1]).norm().item() / Z_stu[l + 1].norm().clamp(min=1e-8).item())
        per_edge.append({
            "edge": f"L{l}->L{l+1}",
            "transport_dist_Ok": round(t_dist, 4),
            "ref_coboundary_rel": round(res_ref, 4),
            "stu_coboundary_under_ref_R": round(res_stu, 4),
            "stu_intrinsic_coboundary": round(res_stu_own, 4),
            "excess_sheaf_coboundary": round(res_stu - res_ref, 4),
        })

    mean_td = sum(e["transport_dist_Ok"] for e in per_edge) / len(per_edge)
    late_td = sum(e["transport_dist_Ok"] for e in per_edge[-4:]) / 4.0
    mean_ex = sum(e["excess_sheaf_coboundary"] for e in per_edge) / len(per_edge)
    late_ex = sum(e["excess_sheaf_coboundary"] for e in per_edge[-4:]) / 4.0
    return {
        "proj_dim": proj_dim,
        "mean_transport_dist_Ok": round(mean_td, 4),
        "late_L19_23_transport_dist_Ok": round(late_td, 4),
        "mean_excess_sheaf_coboundary": round(mean_ex, 4),
        "late_L19_23_excess_sheaf_coboundary": round(late_ex, 4),
        "per_edge": per_edge,
    }


def run_qoft_cayley_neumann_pilot(
    layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher: torch.Tensor,
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    start_layer: int = 12,
    block_size: int = 64,
    epochs: int = 2,
    lr_qoft: float = 1.5e-3,
    grad_accum: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Lfm3Layer], dict]:
    """Train InputCentricQOFTLinear (Cayley-Neumann SO(64) on FROZEN M6 weights + scales)
    over layers [start_layer..23] FFN w1 & w3 projections under Pure-KL Free Energy (lambda_ce=0.0).
    """
    t0 = time.perf_counter()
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

    # Stream frozen prefix layers [0..start_layer-1]
    h_tr_in = F.embedding(train_tokens, embed_w).contiguous()
    h_va_in = F.embedding(val_tokens, embed_w).contiguous()
    with torch.no_grad():
        for idx in range(start_layer):
            lyr = layers[idx].to(device)
            for s in range(0, N, 4):
                e = min(s + 4, N)
                rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_tr.items()}
                h_tr_in[s:e] = lyr(h_tr_in[s:e].to(device=device, dtype=dtype), rope_cache=rc).cpu()
            for s in range(0, Nv, 4):
                e = min(s + 4, Nv)
                rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_va.items()}
                h_va_in[s:e] = lyr(h_va_in[s:e].to(device=device, dtype=dtype), rope_cache=rc).cpu()
            lyr.to("cpu")
            torch.cuda.empty_cache()

    tail = layers[start_layer:]
    qoft_mods: list[InputCentricQOFTLinear] = []
    qoft_params: list[nn.Parameter] = []
    for lyr in tail:
        lyr.to(device)
        for p in lyr.parameters():
            p.requires_grad_(False)
        ffn = lyr.get_submodule("feed_forward")
        for attr in ("w1", "w3"):
            mod = getattr(ffn, attr)
            if isinstance(mod, BalancedTernary2TritLinear):
                qm = InputCentricQOFTLinear(mod, block_size=block_size, neumann_order=4).to(device)
                setattr(ffn, attr, qm)
                qoft_mods.append(qm)
                qoft_params.append(qm.skew_A)

    n_trainable = sum(p.numel() for p in qoft_params)
    print(f"  [QOFT Start] L{start_layer}-23 wrapped={len(qoft_mods)} projs | "
          f"trainable={n_trainable/1e6:.2f}M (trits & scales 100% FROZEN!) | "
          f"VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        for qm in qoft_mods:
            qm.eval()
        tot_kl, tot_nll, n_toks = 0.0, 0.0, 0
        for i in range(Nv):
            h = h_va_in[i : i + 1].to(device=device, dtype=dtype)
            for lyr in tail:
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
        for qm in qoft_mods:
            qm.train()
        return tot_kl / max(Nv * Tv, 1), math.exp(min(tot_nll / max(n_toks, 1), 30.0))

    val_kl_0, val_ppl_0 = _eval_val()
    print(f"  [QOFT Ep 0] exact val_KL={val_kl_0:.4f} | val_PPL={val_ppl_0:.2f}", flush=True)
    best_kl = val_kl_0
    best_A = [p.detach().cpu().clone() for p in qoft_params]

    opt = torch.optim.AdamW(qoft_params, lr=lr_qoft, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * math.ceil(N / grad_accum), 1), eta_min=1e-5)

    torch.manual_seed(42)
    history = []
    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl = 0.0
        for step_i in tqdm(range(N), desc=f"QOFT Cayley-Neumann ep {ep+1}/{epochs}", leave=False):
            idx = int(perm[step_i].item())
            tok_seq = train_tokens[idx : idx + 1].to(device=device)
            x_e = h_tr_in[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_t = h_teacher[idx : idx + 1].to(device=device, dtype=dtype)
            h_s = _forward_all_layers_ckpt(tail, x_e, rope_tr, grad_start_layer=0)
            # Pure Variational Free Energy (lambda_ce=0.0) + hidden-state alignment (sheaf section match)
            loss, metrics = compute_free_energy_distill_loss(
                h_s, h_t, tok_seq, norm_head, lm_w, temperature=1.0, lambda_ce=0.0, lambda_h=0.5
            )
            (loss / grad_accum).backward()
            ep_kl += metrics["kl"]
            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(qoft_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        vkl, vppl = _eval_val()
        max_o = max(qm.ortho_error() for qm in qoft_mods)
        print(f"  [QOFT ep {ep+1}] train_kl={ep_kl/N:.4f} | exact val_KL={vkl:.4f} | val_PPL={vppl:.2f} | max||R^TR-I||={max_o:.2e}", flush=True)
        history.append({"epoch": ep + 1, "train_kl": ep_kl / N, "val_kl": vkl, "val_ppl": vppl, "max_ortho_err": max_o})
        if vkl < best_kl:
            best_kl = vkl
            best_A = [p.detach().cpu().clone() for p in qoft_params]

    with torch.no_grad():
        for p, saved in zip(qoft_params, best_A):
            p.copy_(saved.to(device))
    for qm in qoft_mods:
        qm.use_exact_cayley = True
        qm.eval()
        qm.skew_A.requires_grad_(False)
    max_o_final = max(qm.ortho_error() for qm in qoft_mods)
    for lyr in tail:
        lyr.to("cpu")

    del opt, sched, norm_head, lm_w, embed_w, h_tr_in, h_va_in, best_A
    gc.collect()
    torch.cuda.empty_cache()

    return layers, {
        "start_layer": start_layer,
        "block_size": block_size,
        "n_wrapped_projs": len(qoft_mods),
        "n_trainable_params": n_trainable,
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "val_kl_best": best_kl,
        "max_ortho_err": max_o_final,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


async def main():
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    tp = torch.load("artifacts/tokens_calib_v2_expanded.pt", weights_only=True)
    full_calib = tp["calib_tokens"]
    train_5050 = torch.cat([full_calib[64:96, :256], full_calib[96:128, :256]], dim=0).contiguous()
    val_tokens, eval_tokens = tp["val_tokens"], tp["eval_tokens"]
    h_val_bf16 = torch.load("artifacts/bf16_val_hfinal.pt", weights_only=True)
    h_eval_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)
    h_teacher = ensure_balanced_teacher_cache(cfg, sf_path, train_5050, device)
    tasks24 = get_expanded_capability_tasks()

    with open("artifacts/baseline_bf16_24tasks.json", "r", encoding="utf-8") as f:
        bf16_pass = {r["task_id"]: r["passed"] for r in json.load(f)["details"]}

    # 1. Run Input-Centric QOFT (Cayley-Neumann, frozen M6 weights + scales!) on L12-23 with smooth lr=3e-4
    qoft_name = "QOFT_CayleyNeumann_PureKL_lr3e4"
    print(f"\n==================== Pilot V4-B2: {qoft_name} (frozen M6, lr=3e-4) ====================", flush=True)
    layers_m6, _ = load_sota_2trit_layers("artifacts/voltron_m6_g32_packed.pt", cfg, torch.bfloat16)
    layers_qoft, meta_qoft = run_qoft_cayley_neumann_pilot(
        layers_m6, cfg, sf_path, train_5050, h_teacher, val_tokens, h_val_bf16, device,
        start_layer=12, block_size=64, epochs=2, lr_qoft=3e-4, grad_accum=4
    )

    # Evaluate held-out PPL, KL, Top-1, 24 tasks, NVML energy
    h_val, _, _ = compute_eval_hidden_streaming(
        val_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers_qoft[idx].to(dev), device=device, desc="QOFT Val"
    )
    val_ppl = evaluate_ppl_kl_from_hidden(h_val, val_tokens, sf_path, cfg, device, ref_h_final_cpu=h_val_bf16)
    for lyr in layers_qoft:
        lyr.to("cpu")

    h_eval, _, _ = compute_eval_hidden_streaming(
        eval_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers_qoft[idx].to(dev), device=device, desc="QOFT Test"
    )
    test_ppl = evaluate_ppl_kl_from_hidden(h_eval, eval_tokens, sf_path, cfg, device, ref_h_final_cpu=h_eval_bf16)
    for lyr in layers_qoft:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    runner = HybridResidentRunner(
        cfg, sf_path, layers_qoft, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    cap_raw = run_capability_benchmark(runner, tok, tasks=tasks24, desc="QOFT 24-tasks")
    runner.cleanup()
    gc.collect()
    torch.cuda.empty_cache()

    # Save lightweight QOFT orthogonal adapter weights (~12 MB on top of frozen M6)
    qoft_adapter = {}
    for lidx, lyr in enumerate(layers_qoft):
        for name, mod in lyr.named_modules():
            if isinstance(mod, InputCentricQOFTLinear):
                qoft_adapter[f"L{lidx}.{name}.skew_A"] = mod.skew_A.detach().cpu().half()
    torch.save({"base": "artifacts/voltron_m6_g32_packed.pt", "block_size": 64, "adapters": qoft_adapter}, "artifacts/voltron_qoft_l12_23_adapters.pt")
    adapter_mb = os.path.getsize("artifacts/voltron_qoft_l12_23_adapters.pt") / 1e6

    summary_qoft = _summarize_24(
        cap_raw["details"],
        {
            "name": qoft_name,
            "train_meta": meta_qoft,
            "ppl_test": test_ppl["ppl"],
            "ppl_val": val_ppl["ppl"],
            "kl_test": test_ppl["kl_vs_bf16"],
            "kl_val": val_ppl["kl_vs_bf16"],
            "top1_test_pct": test_ppl["top1_agree_pct"],
            "gen_mj_per_tok": cap_raw["gen_mj_per_tok"],
            "gen_tok_per_s": cap_raw["gen_tok_per_s"],
            "peak_vram_mb": cap_raw["peak_vram_mb"],
            "size_gb": (os.path.getsize("artifacts/voltron_m6_g32_packed.pt") + os.path.getsize("artifacts/voltron_qoft_l12_23_adapters.pt")) / 1e9,
            "adapter_mb": round(adapter_mb, 2),
        },
    )
    with open(f"artifacts/res_{qoft_name}.json", "w", encoding="utf-8") as f:
        json.dump(summary_qoft, f, indent=2)
    lost = [r["task_id"] for r in summary_qoft["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
    gained = [r["task_id"] for r in summary_qoft["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
    print(f"\n>>> [{qoft_name}] test PPL={summary_qoft['ppl_test']:.2f} (val={summary_qoft['ppl_val']:.2f}) | "
          f"KL={summary_qoft['kl_test']:.4f} | Top1={summary_qoft['top1_test_pct']:.1f}% | "
          f"24-task={summary_qoft['n_passed_24']}/24 ({summary_qoft['cap24_total_pct']:.1f}%) | "
          f"{summary_qoft['gen_tok_per_s']:.2f} tok/s | {summary_qoft['gen_mj_per_tok']:.0f} mJ/tok | "
          f"adapter={adapter_mb:.2f} MB | lost={lost}, gained={gained}", flush=True)

    # Record into canonical table C-dd4badb1af48
    tbl = qualia.table("voltron-clean-v2-campaign")
    await tbl.write(
        [
            {
                "method": qoft_name,
                "stage": "qat_qoft_v4",
                "trits": 2,
                "ppl_test": float(summary_qoft["ppl_test"]),
                "ppl_val": float(summary_qoft["ppl_val"]),
                "kl_test": float(summary_qoft["kl_test"]),
                "top1_test_pct": float(summary_qoft["top1_test_pct"]),
                "n_passed_24": int(summary_qoft["n_passed_24"]),
                "cap24_pct": float(summary_qoft["cap24_total_pct"]),
                "cap16_pct": float(summary_qoft["cap16_total_pct"]),
                "cap24_math_pct": float(summary_qoft["cap24_math_pct"]),
                "cap24_code_pct": float(summary_qoft["cap24_code_pct"]),
                "gen_mj_per_tok": float(summary_qoft["gen_mj_per_tok"]),
                "gen_tok_per_s": float(summary_qoft["gen_tok_per_s"]),
                "size_gb": float(summary_qoft["size_gb"]),
            }
        ],
        row_ids=[qoft_name],
    )

    # 2. Layer-to-layer Orthogonal Cellular Sheaf / Procrustes Transport Audit for the new QOFT run
    print(f"\n==================== Pilot V4-A2: Orthogonal Cellular Sheaf Audit ({qoft_name}) ====================", flush=True)
    sf_reader = NoMmapSafetensorsReader(sf_path)
    snaps_bf16 = collect_layer_summaries(
        val_tokens, cfg, sf_path,
        lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
        device, "Sheaf Snap BF16"
    )
    sf_reader.close()

    snaps_qoft = collect_layer_summaries(
        val_tokens, cfg, sf_path, lambda idx, dev: layers_qoft[idx].to(dev), device, f"Sheaf Snap {qoft_name}"
    )
    del layers_qoft
    gc.collect()
    torch.cuda.empty_cache()

    qoft_sheaf = audit_orthogonal_sheaf_coherence(snaps_bf16, snaps_qoft, proj_dim=64)
    with open("artifacts/sheaf_transport_audit_v4.json", "r", encoding="utf-8") as f:
        sheaf_audit = json.load(f)
    sheaf_audit[qoft_name] = qoft_sheaf
    with open("artifacts/sheaf_transport_audit_v4.json", "w", encoding="utf-8") as f:
        json.dump(sheaf_audit, f, indent=2)

    print(f"  [Sheaf {qoft_name}] mean_O(64)_dist={qoft_sheaf['mean_transport_dist_Ok']:.4f} | "
          f"L19-23_dist={qoft_sheaf['late_L19_23_transport_dist_Ok']:.4f} | "
          f"mean_excess_coboundary={qoft_sheaf['mean_excess_sheaf_coboundary']:+.4f} | "
          f"L19-23_excess={qoft_sheaf['late_L19_23_excess_sheaf_coboundary']:+.4f}", flush=True)
    sheaf_tbl = qualia.table("voltron-sheaf-coherence-v4")
    receipt = await sheaf_tbl.write(
        [{
            "model": qoft_name,
            "mean_transport_dist_Ok": qoft_sheaf["mean_transport_dist_Ok"],
            "late_L19_23_transport_dist_Ok": qoft_sheaf["late_L19_23_transport_dist_Ok"],
            "mean_excess_sheaf_coboundary": qoft_sheaf["mean_excess_sheaf_coboundary"],
            "late_L19_23_excess_sheaf_coboundary": qoft_sheaf["late_L19_23_excess_sheaf_coboundary"],
        }],
        row_ids=[qoft_name],
    )
    print("Appended sheaf audit row:", receipt, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
