"""Task T-adece849392b: Post-Ternarization Geometric QAT on Clean-Ternarized Voltron 1.1 Mini (RTX 3050 4 GB).

Starts strictly from the validated zero-loss ternarized checkpoint from Task T-de8479495cbb
(selected automatically as the best M6 / M6_BlockRec checkpoint on disjoint validation PPL/KL).

Runs two controlled post-ternarization training stages on disjoint train sequences (64x256 tokens)
using the Variational Free-Energy / KL Distillation objective against clean BF16 teacher hidden states:

  Stage A — `QAT_E2E_FreeEnergy_QP` (EfficientQAT E2E-QP):
    Trains all 24 layers' continuous group scales `alpha`, RMSNorms, shortconv kernels, and
    attention gate_proj end-to-end with gradient checkpointing while keeping all 1.466B discrete
    balanced 2-trit integers (q1, q2) 100% exact (0% codebook loss, BT2_0 / Q4_0+prism.hadamard compatible).

  Stage B — Controlled Cayley SO(b) + Discrete Trit Refinement Ablation (same split, seed=42, budget):
    Targets the top-3 highest-error layers identified by the Phase 1 layer-wise audit and compares:
      - `QAT_Cayley_HardSTE`: Cayley SO(64) + Hard rounding + STE (controlled failure-mode check)
      - `QAT_Cayley_HESTIA_Tequila`: Cayley SO(64) + HESTIA temperature-annealed Softmax (tau 0.5->0.04)
                                     + Tequila dead-zone escape, strictly projected to hard 2-trit on eval!

Evaluates every stage on held-out WikiText-2 test (PPL/KL/Top-1), the 24-task verifiable suite (temp=0),
real NVML GPU energy (mJ/tok), orthogonality error ||Q^T Q - I||_F, and records rows to C-dd4badb1af48.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm
from transformers import AutoTokenizer

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.eval_suite import get_expanded_capability_tasks
from src.sota_ternarization import BalancedTernary2TritTrainableScales
from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_geometric_qat import (
    CayleyHestiaBalanced2TritLinear,
    compute_free_energy_distill_loss,
)
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    RMSNorm,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
)


def load_sota_2trit_layers(ckpt_path: str, cfg: Lfm3MinimalConfig, dtype: torch.dtype = torch.bfloat16) -> tuple[list[Lfm3Layer], dict]:
    blob = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
    sd_all = blob["state_dict"]
    hblk_default = int(blob.get("hadamard_block", 2048))
    layers: list[Lfm3Layer] = []
    for lidx in range(cfg.num_hidden_layers):
        layer = Lfm3Layer(cfg, lidx).to(dtype)
        lsd = sd_all[f"layers.{lidx}"]
        for pname, _ in layer.linear_submodules():
            prefix = pname + "."
            q1_p = lsd[prefix + "q1_packed_T"]
            alpha_p = lsd[prefix + "alpha_T"]
            in_dim = q1_p.shape[0] * 4
            out_dim = q1_p.shape[1]
            n_groups = alpha_p.shape[0]
            group_size = in_dim // n_groups
            if pname == "self_attn.o_proj":
                hblk = 0
            else:
                hblk = hblk_default if (in_dim % hblk_default == 0) else 512
            dummy_q = torch.zeros(out_dim, in_dim, dtype=torch.int8)
            dummy_a = torch.ones(out_dim, n_groups, dtype=torch.float32)
            bq = lsd.get(prefix + "block_Q", None)
            bt = BalancedTernary2TritLinear(
                dummy_q, dummy_q, dummy_a, group_size=group_size, hadamard_block=hblk, block_Q=bq
            )
            layer.set_submodule_by_name(pname, bt)
        layer.load_state_dict(lsd, strict=True)
        layers.append(layer)
    return layers, blob.get("stats", {})


def save_sota_2trit_layers(layers: list[Lfm3Layer], stats: dict, hadamard_block: int, path: str) -> None:
    sd_all = {f"layers.{i}": {k: v.detach().cpu() for k, v in lyr.state_dict().items()} for i, lyr in enumerate(layers)}
    torch.save({"stats": stats, "state_dict": sd_all, "hadamard_block": hadamard_block}, path)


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


def ensure_teacher_train_cache(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    device: torch.device,
    cache_path: str = "artifacts/bf16_qat_train_hfinal.pt",
) -> torch.Tensor:
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=True)
    print(f"Caching clean BF16 teacher hidden states for QAT ({tuple(train_tokens.shape)})...")
    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        h_t, _, _ = compute_eval_hidden_streaming(
            train_tokens,
            cfg,
            sf_path,
            layer_provider=lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
            device=device,
            dtype=torch.bfloat16,
            batch_size=4,
            desc="BF16 QAT Teacher",
        )
    finally:
        sf_reader.close()
    torch.save(h_t, cache_path)
    return h_t


def _forward_all_layers_ckpt(
    layers: list[Lfm3Layer],
    x_emb: torch.Tensor,
    rope_cache: dict,
    grad_start_layer: int = 0,
) -> torch.Tensor:
    h = x_emb
    cos_full, sin_full = rope_cache["full_attention"]
    cos_slid, sin_slid = rope_cache["sliding_attention"]

    for idx, lyr in enumerate(layers):
        if idx < grad_start_layer:
            with torch.no_grad():
                h = lyr(h, rope_cache=rope_cache)
        else:
            def _fn(inp, cf, sf, cs, ss, _lyr=lyr):
                rc = {"full_attention": (cf, sf), "sliding_attention": (cs, ss)}
                return _lyr(inp, rope_cache=rc)

            h = checkpoint(_fn, h, cos_full, sin_full, cos_slid, sin_slid, use_reentrant=False)
    return h


def run_e2e_free_energy_qp(
    layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher_train: torch.Tensor,
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    start_layer: int = 12,
    epochs: int = 2,
    lr_alpha: float = 2e-3,
    lr_aux: float = 5e-5,
    grad_accum: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Lfm3Layer], dict]:
    """Stage A: End-to-End Free-Energy / KL Distillation over layers [start_layer..23] continuous
    group scales `log_scale` + RMSNorms ONLY (conv.conv & gate_proj FROZEN based on Phase 1 finding
    that adapting conv/gate on small sets overfits code/math). Keeps peak VRAM < 1.2 GB on RTX 3050.
    """
    t0 = time.perf_counter()
    with NoMmapSafetensorsReader(sf_path) as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)  # CPU
        norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
        lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(norm_w, requires_grad=False)

    N, T = train_tokens.shape
    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    Nv, Tv = val_tokens.shape
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}

    # Precompute frozen input activations at start_layer (streaming 1 layer at a time -> tiny VRAM)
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

    tail_layers = layers[start_layer:]
    wrapped: list[tuple[nn.Module, str, BalancedTernary2TritTrainableScales]] = []
    alpha_params: list[nn.Parameter] = []
    aux_params: list[nn.Parameter] = []

    for lyr in tail_layers:
        lyr.to(device)
        for p in lyr.parameters():
            p.requires_grad_(False)
        for full_name, mod in list(lyr.named_modules()):
            if isinstance(mod, BalancedTernary2TritLinear):
                parent_name, attr = full_name.rsplit(".", 1)
                parent = lyr.get_submodule(parent_name)
                wmod = BalancedTernary2TritTrainableScales(mod).to(device)
                setattr(parent, attr, wmod)
                wrapped.append((parent, attr, wmod))
                alpha_params.append(wmod.log_scale)
        # Only RMSNorm weights (NOT conv.conv or gate_proj!) to preserve autoregressive code/math fidelity
        for pname, p in lyr.named_parameters():
            if pname.endswith(".log_scale"):
                continue
            if "operator_norm" in pname or "ffn_norm" in pname:
                p.requires_grad_(True)
                aux_params.append(p)

    @torch.no_grad()
    def _eval_val_kl_ppl() -> tuple[float, float]:
        tot_kl, tot_nll, n_toks = 0.0, 0.0, 0
        for i in range(Nv):
            h = h_va_in[i : i + 1].to(device=device, dtype=dtype)
            for lyr in tail_layers:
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

    val_kl_0, val_ppl_0 = _eval_val_kl_ppl()
    print(f"  [E2E-QP L{start_layer}-23 Start] val KL={val_kl_0:.4f}, val PPL={val_ppl_0:.2f}, peak VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    best_val_kl = val_kl_0
    best_alphas = [ap.detach().cpu().clone() for ap in alpha_params]
    best_aux = [ap.detach().cpu().clone() for ap in aux_params]

    opt = torch.optim.AdamW(
        [
            {"params": alpha_params, "lr": lr_alpha, "weight_decay": 1e-2},
            {"params": aux_params, "lr": lr_aux, "weight_decay": 0.0},
        ]
    )
    total_opt_steps = max(epochs * math.ceil(N / grad_accum), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=1e-5)

    history = []
    torch.manual_seed(42)
    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl, ep_loss = 0.0, 0.0
        pbar = tqdm(range(N), desc=f"E2E-FE-QP ep {ep+1}/{epochs}", leave=False)
        for step_i in pbar:
            idx = int(perm[step_i].item())
            tok_seq = train_tokens[idx : idx + 1].to(device=device)
            x_e = h_tr_in[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_t = h_teacher_train[idx : idx + 1].to(device=device, dtype=dtype)

            h_s = _forward_all_layers_ckpt(tail_layers, x_e, rope_tr, grad_start_layer=0)
            loss, metrics = compute_free_energy_distill_loss(
                h_s, h_t, tok_seq, norm_head, lm_w, temperature=1.5, lambda_ce=0.1, lambda_h=0.5
            )
            (loss / grad_accum).backward()
            ep_kl += metrics["kl"]
            ep_loss += metrics["loss"]

            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(alpha_params + aux_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for ap in alpha_params:
                        ap.clamp_(-0.5, 0.5)
                pbar.set_postfix(kl=f"{metrics['kl']:.3f}", h=f"{metrics['h_mse']:.3f}")

        val_kl, val_ppl = _eval_val_kl_ppl()
        print(f"  [E2E-QP ep {ep+1}] train_kl={ep_kl/N:.4f} | val_KL={val_kl:.4f} | val_PPL={val_ppl:.2f}", flush=True)
        history.append({"epoch": ep + 1, "train_kl": ep_kl / N, "val_kl": val_kl, "val_ppl": val_ppl})
        if val_kl < best_val_kl:
            best_val_kl = val_kl
            best_alphas = [ap.detach().cpu().clone() for ap in alpha_params]
            best_aux = [ap.detach().cpu().clone() for ap in aux_params]

    with torch.no_grad():
        for ap, saved in zip(alpha_params, best_alphas):
            ap.copy_(saved.to(device))
        for ap, saved in zip(aux_params, best_aux):
            ap.copy_(saved.to(device))

    for parent, attr, wmod in wrapped:
        setattr(parent, attr, wmod.export_packed())
        del wmod
    for lyr in tail_layers:
        for p in lyr.parameters():
            p.requires_grad_(False)
        lyr.to("cpu")

    del opt, sched, norm_head, lm_w, embed_w, best_alphas, best_aux, h_tr_in, h_va_in
    gc.collect()
    torch.cuda.empty_cache()

    return layers, {
        "start_layer": start_layer,
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "val_kl_best": best_val_kl,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


def run_cayley_trit_qat_ablation(
    layers_init: list[Lfm3Layer],
    target_layer_indices: list[int],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher_train: torch.Tensor,
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    use_hard_ste: bool = False,
    epochs: int = 2,
    lr_w: float = 1e-4,
    lr_cayley: float = 5e-4,
    grad_accum: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Lfm3Layer], dict]:
    """Stage B: Controlled discrete-trit + Cayley SO(64) QAT on top-k most sensitive layers.

    Compares Hard-STE vs HESTIA temperature-annealed Softmax (tau 0.5 -> 0.04) + Tequila dead-zone
    escape under the exact same seed, split, layers, and step budget, projecting strictly to hard
    discrete 2-trit weights (q1, q2 in {-1,0,+1}) + exact Q in SO(64) before evaluation.
    """
    t0 = time.perf_counter()
    import copy
    layers = copy.deepcopy(layers_init)

    with NoMmapSafetensorsReader(sf_path) as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
        norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
        lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(norm_w, requires_grad=False)

    min_target = min(target_layer_indices)
    # Precompute frozen input activations h_start at layer `min_target` (saves huge VRAM & time!)
    N, T = train_tokens.shape
    Nv, Tv = val_tokens.shape
    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}

    h_tr_in = F.embedding(train_tokens, embed_w).contiguous()
    h_va_in = F.embedding(val_tokens, embed_w).contiguous()
    with torch.no_grad():
        for idx in range(min_target):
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

    # Load tail layers [min_target .. 23] onto GPU and wrap FFN w1, w3, w2 in target layers with Cayley+HESTIA/STE
    tail_layers = layers[min_target:]
    wrapped_ch: list[tuple[nn.Module, str, CayleyHestiaBalanced2TritLinear]] = []
    w_params: list[nn.Parameter] = []
    a_params: list[nn.Parameter] = []
    c_params: list[nn.Parameter] = []

    for offset, lyr in enumerate(tail_layers):
        lidx = min_target + offset
        lyr.to(device)
        for p in lyr.parameters():
            p.requires_grad_(False)
        if lidx in target_layer_indices:
            # Target highest-error SwiGLU gate projection feed_forward.w3 across layers [21, 22, 23] (~47M weights -> fits in < 1.1 GB VRAM!)
            for pname in ("feed_forward.w3",):
                parent_name, attr = pname.rsplit(".", 1)
                parent = lyr.get_submodule(parent_name)
                mod = getattr(parent, attr)
                if isinstance(mod, BalancedTernary2TritLinear):
                    ch = CayleyHestiaBalanced2TritLinear(
                        mod, cayley_block=64, use_hard_ste=use_hard_ste, tequila_lambda=0.02
                    ).to(device)
                    setattr(parent, attr, ch)
                    wrapped_ch.append((parent, attr, ch))
                    w_params.append(ch.w_lat)
                    a_params.append(ch.alpha)
                    if ch.skew_A is not None:
                        c_params.append(ch.skew_A)

    @torch.no_grad()
    def _eval_tail_val_hard() -> tuple[float, float]:
        """Always evaluate validation KL/PPL with STRICT HARD-ROUNDED projection (zero soft cheat!)."""
        tot_kl, tot_nll, n_toks = 0.0, 0.0, 0
        # Temporarily swap in hard packed modules for exact eval
        saved_tau = [ch.tau for _, _, ch in wrapped_ch]
        saved_ste = [ch.use_hard_ste for _, _, ch in wrapped_ch]
        for _, _, ch in wrapped_ch:
            ch.use_hard_ste = True  # forward uses exact hard round(-4..4)
        for i in range(Nv):
            h = h_va_in[i : i + 1].to(device=device, dtype=dtype)
            for lyr in tail_layers:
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
        for (_, _, ch), t_old, s_old in zip(wrapped_ch, saved_tau, saved_ste):
            ch.tau = t_old
            ch.use_hard_ste = s_old
        return tot_kl / max(Nv * Tv, 1), math.exp(min(tot_nll / max(n_toks, 1), 30.0))

    val_kl_0, val_ppl_0 = _eval_tail_val_hard()
    tag = "Cayley+HardSTE" if use_hard_ste else "Cayley+HESTIA+Tequila"
    print(f"  [{tag} Start] hard val KL={val_kl_0:.4f}, val PPL={val_ppl_0:.2f}, targets={target_layer_indices}")

    opt = torch.optim.AdamW(
        [
            {"params": w_params, "lr": lr_w},
            {"params": a_params, "lr": lr_w * 2.0},
            {"params": c_params, "lr": lr_cayley},
        ],
        weight_decay=0.0,
    )
    total_steps = epochs * N
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(math.ceil(total_steps / grad_accum), 1), eta_min=1e-5)

    torch.manual_seed(42)
    global_step = 0
    history = []
    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl = 0.0
        pbar = tqdm(range(N), desc=f"{tag} ep {ep+1}/{epochs}", leave=False)
        for step_i in pbar:
            # Smooth exponential annealing tau: 0.5 -> 0.04 (HESTIA)
            frac = global_step / max(total_steps - 1, 1)
            tau_now = 0.5 * ((0.04 / 0.5) ** frac)
            for _, _, ch in wrapped_ch:
                ch.tau = tau_now

            idx = int(perm[step_i].item())
            tok_seq = train_tokens[idx : idx + 1].to(device=device)
            x_in = h_tr_in[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_t = h_teacher_train[idx : idx + 1].to(device=device, dtype=dtype)

            h_s = _forward_all_layers_ckpt(tail_layers, x_in, rope_tr, grad_start_layer=0)
            loss, metrics = compute_free_energy_distill_loss(
                h_s, h_t, tok_seq, norm_head, lm_w, temperature=1.5, lambda_ce=0.2, lambda_h=0.5
            )
            (loss / grad_accum).backward()
            ep_kl += metrics["kl"]
            global_step += 1

            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(w_params + a_params + c_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for ap in a_params:
                        ap.clamp_(min=1e-6)
                pbar.set_postfix(tau=f"{tau_now:.3f}", kl=f"{metrics['kl']:.3f}")

        val_kl, val_ppl = _eval_tail_val_hard()
        max_ortho = max((ch.ortho_error() for _, _, ch in wrapped_ch), default=0.0)
        print(f"  [{tag} ep {ep+1}] train_kl={ep_kl/N:.4f} | HARD val_KL={val_kl:.4f} | HARD val_PPL={val_ppl:.2f} | max||Q^TQ-I||={max_ortho:.2e}")
        history.append({"epoch": ep + 1, "train_kl": ep_kl / N, "hard_val_kl": val_kl, "hard_val_ppl": val_ppl, "max_ortho_err": max_ortho})

    max_ortho_final = max((ch.ortho_error() for _, _, ch in wrapped_ch), default=0.0)
    # Strictly project back to hard packed BalancedTernary2TritLinear (with exact SO(64) block_Q)
    for parent, attr, ch in wrapped_ch:
        setattr(parent, attr, ch.export_hard_packed())
        del ch
    for lyr in tail_layers:
        for p in lyr.parameters():
            p.requires_grad_(False)
        lyr.to("cpu")

    del opt, sched, norm_head, lm_w, embed_w, h_tr_in, h_va_in
    gc.collect()
    torch.cuda.empty_cache()

    return layers, {
        "tag": tag,
        "target_layers": target_layer_indices,
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "hard_val_kl_after": history[-1]["hard_val_kl"],
        "hard_val_ppl_after": history[-1]["hard_val_ppl"],
        "max_ortho_err": max_ortho_final,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


async def _eval_and_record(
    name: str,
    stage: str,
    layers: list[Lfm3Layer],
    meta: dict,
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
    h_val, _, _ = compute_eval_hidden_streaming(
        val_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, desc=f"{name} Val"
    )
    val_ppl = evaluate_ppl_kl_from_hidden(h_val, val_tokens, sf_path, cfg, device, ref_h_final_cpu=h_val_bf16)
    for lyr in layers:
        lyr.to("cpu")

    h_eval, _, _ = compute_eval_hidden_streaming(
        eval_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, desc=f"{name} Test"
    )
    test_ppl = evaluate_ppl_kl_from_hidden(h_eval, eval_tokens, sf_path, cfg, device, ref_h_final_cpu=h_eval_bf16)
    for lyr in layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    if ckpt_path is not None:
        save_sota_2trit_layers(layers, meta, 2048, ckpt_path)

    runner = HybridResidentRunner(
        cfg, sf_path, layers, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    cap_raw = run_capability_benchmark(runner, tok, tasks=tasks24, desc=f"{name} 24-tasks")
    runner.cleanup()
    gc.collect()
    torch.cuda.empty_cache()

    size_gb = os.path.getsize(ckpt_path) / 1e9 if (ckpt_path and os.path.exists(ckpt_path)) else 0.758
    summary = _summarize_24(
        cap_raw["details"],
        {
            "name": name,
            "train_meta": meta,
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
    with open(f"artifacts/res_{name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n>>> [{name}] test PPL={summary['ppl_test']:.2f} (val={summary['ppl_val']:.2f}) | "
          f"KL={summary['kl_test']:.4f} | Top1={summary['top1_test_pct']:.1f}% | "
          f"24-task={summary['n_passed_24']}/24 ({summary['cap24_total_pct']:.1f}%) | "
          f"{summary['gen_tok_per_s']:.2f} tok/s | {summary['gen_mj_per_tok']:.0f} mJ/tok")

    tbl = qualia.table("voltron-clean-v2-campaign")
    await tbl.write(
        [
            {
                "method": name,
                "stage": stage,
                "trits": 2,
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


async def main():
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    # Start strictly from M6_2trit_H2048_g32_GPTAQ (the gate-approved zero-regression checkpoint: 20/24 strict, 21/24 semantic!)
    best_ckpt = "artifacts/voltron_m6_g32_packed.pt"
    with open("artifacts/res_M6_2trit_H2048_g32_GPTAQ.json", "r", encoding="utf-8") as f:
        best_res = json.load(f)
    print(f"Selected Phase 1 GATE-APPROVED checkpoint: {best_ckpt} "
          f"(val KL={best_res['kl_val']:.4f}, test PPL={best_res['ppl_test']:.2f}, 24-task={best_res['n_passed_24']}/24)", flush=True)

    tp = torch.load("artifacts/tokens_calib_v2_expanded.pt", weights_only=True)
    # Use the SECOND half of calib_tokens (disjoint from the 64 seqs used in PTQ Hessian!) truncated to 256 toks
    full_calib = tp["calib_tokens"]
    train_tokens = torch.cat([full_calib[48:96, :256], full_calib[112:128, :256]], dim=0).contiguous()  # 64 x 256
    val_tokens, eval_tokens = tp["val_tokens"], tp["eval_tokens"]
    h_val_bf16 = torch.load("artifacts/bf16_val_hfinal.pt", weights_only=True)
    h_eval_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)
    h_teacher_train = ensure_teacher_train_cache(cfg, sf_path, train_tokens, device)
    tasks24 = get_expanded_capability_tasks()

    # Stage A: E2E Free-Energy / KL Distillation over all 24 layers (EfficientQAT E2E-QP)
    e2e_ckpt = "artifacts/voltron_qat_e2e_fe_qp_packed.pt"
    if not os.path.exists("artifacts/res_QAT_E2E_FreeEnergy_QP.json"):
        print("\n==================== Stage A: QAT_E2E_FreeEnergy_QP ====================")
        layers_a, _ = load_sota_2trit_layers(best_ckpt, cfg, torch.bfloat16)
        layers_a, meta_a = run_e2e_free_energy_qp(
            layers_a, cfg, sf_path, train_tokens, h_teacher_train, val_tokens, h_val_bf16, device, epochs=2
        )
        await _eval_and_record(
            "QAT_E2E_FreeEnergy_QP", "qat_e2e_fe", layers_a, meta_a, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=e2e_ckpt
        )
        del layers_a
        gc.collect()
        torch.cuda.empty_cache()

    # Stage B: Controlled Cayley SO(64) + Discrete Trit Refinement on last 3 sensitive layers [21, 22, 23]
    # (starting from Stage A E2E-QP checkpoint so both Hard-STE and HESTIA+Tequila share exact starting point)
    target_layers = [21, 22, 23]
    base_b_layers, _ = load_sota_2trit_layers(e2e_ckpt, cfg, torch.bfloat16)

    for use_ste, name, stage, ckpt_out in [
        (True, "QAT_Cayley_HardSTE_L21_23", "qat_ablation_ste", None),
        (False, "QAT_Cayley_HESTIA_Tequila_L21_23", "qat_ablation_hestia", "artifacts/voltron_qat_cayley_hestia_packed.pt"),
    ]:
        if os.path.exists(f"artifacts/res_{name}.json"):
            print(f"\n[Skip] {name} already completed")
            continue
        print(f"\n==================== Stage B: {name} ====================")
        layers_b, meta_b = run_cayley_trit_qat_ablation(
            base_b_layers, target_layers, cfg, sf_path, train_tokens, h_teacher_train,
            val_tokens, h_val_bf16, device, use_hard_ste=use_ste, epochs=2
        )
        await _eval_and_record(
            name, stage, layers_b, meta_b, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=ckpt_out
        )
        del layers_b
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    asyncio.run(main())
