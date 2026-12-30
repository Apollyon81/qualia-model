"""Stage C (Correction from UPQ arXiv:2506.09104 & Free-Energy Identity):
Pure-KL Variational Free-Energy QAT (lambda_ce = 0.0, T = 1.0) on Clean-Ternarized Voltron 1.1 Mini.

Fixes the instruction-forgetting failure observed when lambda_ce = 0.1 on WikiText-2 overfitted
the instruction-tuned (PTO) Voltron 1.1 Mini toward prose (PPL 45.10, but 24-task dropped 20->17/24).

Uses strictly distillation-only Free-Energy objective:
    L_FE = D_KL(p_BF16 || p_theta) + 0.5 * rel_MSE(h_theta, h_BF16)   (ZERO CE loss!)
on a balanced 50% WikiText-2 + 50% ChatML/code/math training mixture (64x256, disjoint from eval):
  1. QAT_PureKL_E2E_QP (L12-23 log_scale + RMSNorm, conv/gate frozen, discrete trits exact)
  2. QAT_PureKL_Cayley_HESTIA (L21-23 w3 Cayley SO(64) + HESTIA tau 0.4->0.04 + Tequila, hard eval)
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
from src.sota_ternarization import BalancedTernary2TritTrainableScales
from src.voltron_eval_engine import compute_eval_hidden_streaming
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
from scripts.run_voltron_geometric_qat import (
    _eval_and_record,
    _forward_all_layers_ckpt,
    load_sota_2trit_layers,
)


def ensure_balanced_teacher_cache(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    device: torch.device,
    cache_path: str = "artifacts/bf16_purekl_5050_hfinal.pt",
) -> torch.Tensor:
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=True)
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
            desc="BF16 PureKL Teacher",
        )
    finally:
        sf_reader.close()
    torch.save(h_t, cache_path)
    return h_t


def run_pure_kl_e2e_qp(
    layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher: torch.Tensor,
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
    wrapped = []
    alpha_params, aux_params = [], []
    for lyr in tail:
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
        for pname, p in lyr.named_parameters():
            if not pname.endswith(".log_scale") and ("operator_norm" in pname or "ffn_norm" in pname):
                p.requires_grad_(True)
                aux_params.append(p)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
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
        return tot_kl / max(Nv * Tv, 1), math.exp(min(tot_nll / max(n_toks, 1), 30.0))

    val_kl_0, val_ppl_0 = _eval_val()
    print(f"  [PureKL E2E-QP Start] val KL={val_kl_0:.4f}, val PPL={val_ppl_0:.2f}", flush=True)
    best_val_kl = val_kl_0
    best_a = [p.detach().cpu().clone() for p in alpha_params]
    best_aux = [p.detach().cpu().clone() for p in aux_params]

    opt = torch.optim.AdamW(
        [
            {"params": alpha_params, "lr": lr_alpha, "weight_decay": 1e-2},
            {"params": aux_params, "lr": lr_aux, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * math.ceil(N / grad_accum), 1), eta_min=1e-5)

    torch.manual_seed(42)
    history = []
    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl = 0.0
        for step_i in tqdm(range(N), desc=f"PureKL-E2E ep {ep+1}/{epochs}", leave=False):
            idx = int(perm[step_i].item())
            tok_seq = train_tokens[idx : idx + 1].to(device=device)
            x_e = h_tr_in[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_t = h_teacher[idx : idx + 1].to(device=device, dtype=dtype)
            h_s = _forward_all_layers_ckpt(tail, x_e, rope_tr, grad_start_layer=0)
            # STRICTLY ZERO CE LOSS (lambda_ce=0.0, T=1.0): Pure Variational Free-Energy KL!
            loss, metrics = compute_free_energy_distill_loss(
                h_s, h_t, tok_seq, norm_head, lm_w, temperature=1.0, lambda_ce=0.0, lambda_h=0.5
            )
            (loss / grad_accum).backward()
            ep_kl += metrics["kl"]
            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(alpha_params + aux_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for ap in alpha_params:
                        ap.clamp_(-0.4, 0.4)
        vkl, vppl = _eval_val()
        print(f"  [PureKL E2E-QP ep {ep+1}] train_kl={ep_kl/N:.4f} | val_KL={vkl:.4f} | val_PPL={vppl:.2f}", flush=True)
        history.append({"epoch": ep + 1, "train_kl": ep_kl / N, "val_kl": vkl, "val_ppl": vppl})
        if vkl < best_val_kl:
            best_val_kl = vkl
            best_a = [p.detach().cpu().clone() for p in alpha_params]
            best_aux = [p.detach().cpu().clone() for p in aux_params]

    with torch.no_grad():
        for p, s in zip(alpha_params, best_a):
            p.copy_(s.to(device))
        for p, s in zip(aux_params, best_aux):
            p.copy_(s.to(device))
    for parent, attr, wmod in wrapped:
        setattr(parent, attr, wmod.export_packed())
        del wmod
    for lyr in tail:
        for p in lyr.parameters():
            p.requires_grad_(False)
        lyr.to("cpu")
    del opt, sched, norm_head, lm_w, embed_w, h_tr_in, h_va_in, best_a, best_aux
    gc.collect()
    torch.cuda.empty_cache()
    return layers, {
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "val_kl_best": best_val_kl,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


def run_pure_kl_cayley_hestia(
    layers_init: list[Lfm3Layer],
    target_layers: list[int],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher: torch.Tensor,
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    epochs: int = 2,
    lr_w: float = 8e-5,
    lr_cayley: float = 4e-4,
    grad_accum: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[Lfm3Layer], dict]:
    t0 = time.perf_counter()
    layers = copy.deepcopy(layers_init)
    with NoMmapSafetensorsReader(sf_path) as sf:
        embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)
        norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
        lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm_head = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm_head.weight = nn.Parameter(norm_w, requires_grad=False)

    min_t = min(target_layers)
    N, T = train_tokens.shape
    Nv, Tv = val_tokens.shape
    pos_tr = torch.arange(T, device=device).unsqueeze(0)
    rope_tr = {lt: compute_rope_cos_sin(cfg, lt, pos_tr, device, dtype) for lt in ("full_attention", "sliding_attention")}
    pos_va = torch.arange(Tv, device=device).unsqueeze(0)
    rope_va = {lt: compute_rope_cos_sin(cfg, lt, pos_va, device, dtype) for lt in ("full_attention", "sliding_attention")}

    h_tr_in = F.embedding(train_tokens, embed_w).contiguous()
    h_va_in = F.embedding(val_tokens, embed_w).contiguous()
    with torch.no_grad():
        for idx in range(min_t):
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

    tail = layers[min_t:]
    wrapped_ch = []
    w_params, a_params, c_params = [], [], []
    for offset, lyr in enumerate(tail):
        lidx = min_t + offset
        lyr.to(device)
        for p in lyr.parameters():
            p.requires_grad_(False)
        if lidx in target_layers:
            parent = lyr.get_submodule("feed_forward")
            mod = getattr(parent, "w3")
            ch = CayleyHestiaBalanced2TritLinear(mod, cayley_block=64, use_hard_ste=False, tequila_lambda=0.02).to(device)
            setattr(parent, "w3", ch)
            wrapped_ch.append((parent, "w3", ch))
            w_params.append(ch.w_lat)
            a_params.append(ch.alpha)
            c_params.append(ch.skew_A)

    @torch.no_grad()
    def _eval_hard() -> tuple[float, float]:
        tot_kl, tot_nll, n_toks = 0.0, 0.0, 0
        for _, _, ch in wrapped_ch:
            ch.use_hard_ste = True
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
        for _, _, ch in wrapped_ch:
            ch.use_hard_ste = False
        return tot_kl / max(Nv * Tv, 1), math.exp(min(tot_nll / max(n_toks, 1), 30.0))

    val_kl_0, val_ppl_0 = _eval_hard()
    print(f"  [PureKL Cayley+HESTIA Start] hard val KL={val_kl_0:.4f}, val PPL={val_ppl_0:.2f}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": w_params, "lr": lr_w, "weight_decay": 0.0},
            {"params": a_params, "lr": lr_w * 2.0, "weight_decay": 0.0},
            {"params": c_params, "lr": lr_cayley, "weight_decay": 0.0},
        ]
    )
    total_steps = epochs * N
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(math.ceil(total_steps / grad_accum), 1), eta_min=1e-5)

    torch.manual_seed(42)
    gstep = 0
    best_kl = val_kl_0
    best_state = [(ch.w_lat.detach().cpu().clone(), ch.alpha.detach().cpu().clone(), ch.skew_A.detach().cpu().clone()) for _, _, ch in wrapped_ch]
    history = []

    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl = 0.0
        for step_i in tqdm(range(N), desc=f"PureKL-Cayley-HESTIA ep {ep+1}/{epochs}", leave=False):
            frac = gstep / max(total_steps - 1, 1)
            tau_now = 0.4 * ((0.04 / 0.4) ** frac)
            for _, _, ch in wrapped_ch:
                ch.tau = tau_now
            idx = int(perm[step_i].item())
            tok_seq = train_tokens[idx : idx + 1].to(device=device)
            x_in = h_tr_in[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_t = h_teacher[idx : idx + 1].to(device=device, dtype=dtype)
            h_s = _forward_all_layers_ckpt(tail, x_in, rope_tr, grad_start_layer=0)
            loss, metrics = compute_free_energy_distill_loss(
                h_s, h_t, tok_seq, norm_head, lm_w, temperature=1.0, lambda_ce=0.0, lambda_h=0.5
            )
            (loss / grad_accum).backward()
            ep_kl += metrics["kl"]
            gstep += 1
            if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(w_params + a_params + c_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for ap in a_params:
                        ap.clamp_(min=1e-6)
        vkl, vppl = _eval_hard()
        max_o = max(ch.ortho_error() for _, _, ch in wrapped_ch)
        print(f"  [PureKL Cayley+HESTIA ep {ep+1}] train_kl={ep_kl/N:.4f} | HARD val_KL={vkl:.4f} | HARD val_PPL={vppl:.2f} | max||Q^TQ-I||={max_o:.2e}", flush=True)
        history.append({"epoch": ep + 1, "train_kl": ep_kl / N, "hard_val_kl": vkl, "hard_val_ppl": vppl, "max_ortho_err": max_o})
        if vkl < best_kl:
            best_kl = vkl
            best_state = [(ch.w_lat.detach().cpu().clone(), ch.alpha.detach().cpu().clone(), ch.skew_A.detach().cpu().clone()) for _, _, ch in wrapped_ch]

    # Restore best hard validation checkpoint
    with torch.no_grad():
        for (_, _, ch), (sw, sa, sc) in zip(wrapped_ch, best_state):
            ch.w_lat.copy_(sw.to(device))
            ch.alpha.copy_(sa.to(device))
            ch.skew_A.copy_(sc.to(device))
    max_o_final = max(ch.ortho_error() for _, _, ch in wrapped_ch)
    for parent, attr, ch in wrapped_ch:
        setattr(parent, attr, ch.export_hard_packed())
        del ch
    for lyr in tail:
        for p in lyr.parameters():
            p.requires_grad_(False)
        lyr.to("cpu")
    del opt, sched, norm_head, lm_w, embed_w, h_tr_in, h_va_in, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return layers, {
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "hard_val_kl_best": best_kl,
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
    # Balanced 50% WikiText-2 (32 seqs from indices 64:96) + 50% ChatML/code/math (32 seqs from indices 96:128)
    train_5050 = torch.cat([full_calib[64:96, :256], full_calib[96:128, :256]], dim=0).contiguous()
    val_tokens, eval_tokens = tp["val_tokens"], tp["eval_tokens"]
    h_val_bf16 = torch.load("artifacts/bf16_val_hfinal.pt", weights_only=True)
    h_eval_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)
    h_teacher = ensure_balanced_teacher_cache(cfg, sf_path, train_5050, device)
    tasks24 = get_expanded_capability_tasks()

    with open("artifacts/baseline_bf16_24tasks.json", "r", encoding="utf-8") as f:
        bf16_pass = {r["task_id"]: r["passed"] for r in json.load(f)["details"]}

    # 1. Pure-KL E2E-QP (lambda_ce = 0.0, T = 1.0)
    p1_ckpt = "artifacts/voltron_qat_purekl_e2e_packed.pt"
    if not os.path.exists("artifacts/res_QAT_PureKL_E2E_QP.json"):
        print("\n==================== Pure-KL Free-Energy E2E-QP (lambda_ce=0.0) ====================", flush=True)
        layers_1, _ = load_sota_2trit_layers("artifacts/voltron_m6_g32_packed.pt", cfg, torch.bfloat16)
        layers_1, meta_1 = run_pure_kl_e2e_qp(
            layers_1, cfg, sf_path, train_5050, h_teacher, val_tokens, h_val_bf16, device, start_layer=12, epochs=2
        )
        s1 = await _eval_and_record(
            "QAT_PureKL_E2E_QP", "qat_purekl_e2e", layers_1, meta_1, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=p1_ckpt
        )
        lost = [r["task_id"] for r in s1["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
        gained = [r["task_id"] for r in s1["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
        print(f"  [QAT_PureKL_E2E_QP] vs BF16: lost={lost}, gained={gained}", flush=True)
        del layers_1
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Pure-KL Cayley SO(64) + HESTIA + Tequila on L21-23 w3
    p2_ckpt = "artifacts/voltron_qat_purekl_cayley_hestia_packed.pt"
    if not os.path.exists("artifacts/res_QAT_PureKL_Cayley_HESTIA.json"):
        print("\n==================== Pure-KL Cayley SO(64) + HESTIA + Tequila (lambda_ce=0.0) ====================", flush=True)
        layers_base, _ = load_sota_2trit_layers(p1_ckpt, cfg, torch.bfloat16)
        layers_2, meta_2 = run_pure_kl_cayley_hestia(
            layers_base, [21, 22, 23], cfg, sf_path, train_5050, h_teacher, val_tokens, h_val_bf16, device, epochs=2
        )
        s2 = await _eval_and_record(
            "QAT_PureKL_Cayley_HESTIA", "qat_purekl_hestia", layers_2, meta_2, cfg, sf_path, tok,
            val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=p2_ckpt
        )
        lost = [r["task_id"] for r in s2["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
        gained = [r["task_id"] for r in s2["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
        print(f"  [QAT_PureKL_Cayley_HESTIA] vs BF16: lost={lost}, gained={gained}", flush=True)
        del layers_base, layers_2
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    asyncio.run(main())
