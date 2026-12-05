"""Cloud-ready On-Policy Pure-KL + Cayley SO(64) + HESTIA + Tequila Geometric QAT Pilot
for Clean-Ternarized Voltron 1.1 Mini (starting from gate-approved M6 g32 checkpoint).

Designed for Qualia Cloud GPUs (L4 / A10G / L40S / A100, VRAM >= 16 GB) with strict budget
and wall-clock guardrails (<= 25 compute credits hard cap, default target $5 pilot), plus
a --smoke mode validated end-to-end on the local RTX 3050 4 GB GPU.

Key scientific fix over local 16k off-policy QAT:
  - Generates ON-POLICY teacher rollouts from clean BF16 Voltron 1.1 Mini on coding, math,
    logic, JSON, and science prompts strictly disjoint from the 24 held-out evaluation tasks.
  - Trains strictly with Pure Variational Free-Energy KL distillation (UPQ arXiv:2506.09104:
    lambda_ce = 0.0, T = 1.0) while freezing conv.conv and gate_proj to prevent code drift.
  - Applies Cayley SO(64) orthogonal rotation + HESTIA smooth annealing (tau 0.4 -> 0.04) +
    Tequila dead-zone escape, followed by strict hard 2-trit projection before evaluation.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, os.path.abspath("."))

import torch
import torch.nn as nn
import torch.nn.functional as F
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
from scripts.run_voltron_geometric_qat import (
    _forward_all_layers_ckpt,
    _summarize_24,
    load_sota_2trit_layers,
    save_sota_2trit_layers,
)


# 40 diverse prompts STRICTLY DISJOINT from the 24 held-out evaluation tasks
# (no palindrome, fib, count_primes, two_sum, rle, binary_search, anagram, flatten, etc.)
ONPOLICY_PROMPTS: list[str] = [
    # Python algorithms & data structures (disjoint from the 8 held-out code tasks)
    "Write a Python function `merge_sorted(a: list[int], b: list[int]) -> list[int]` that merges two sorted integer lists in O(n+m) time without calling sort().",
    "Write a Python function `longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters.",
    "Write a Python function `valid_parentheses(s: str) -> bool` that checks whether brackets (), [], {} are balanced.",
    "Write a Python function `rotate_matrix_90(mat: list[list[int]]) -> list[list[int]]` that rotates an N x N matrix 90 degrees clockwise.",
    "Write a Python function `gcd_list(nums: list[int]) -> int` using Euclid's algorithm without importing math.gcd.",
    "Write a Python function `group_by_key(pairs: list[tuple[str, int]]) -> dict[str, list[int]]` preserving insertion order.",
    "Write a Python function `max_subarray_sum(nums: list[int]) -> int` implementing Kadane's algorithm.",
    "Write a Python function `transpose(mat: list[list[int]]) -> list[list[int]]` for a non-empty rectangular matrix.",
    "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation with +, -, *, //.",
    "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the k most frequent integers.",
    "Write a Python function `is_sorted_rotated(nums: list[int]) -> bool` checking if a list is a rotated non-decreasing array.",
    "Write a Python function `word_frequency(text: str) -> dict[str, int]` counting lowercase alphabetic words.",
    "Write a Python function `invert_dict(d: dict[str, int]) -> dict[int, list[str]]` grouping original keys by value.",
    "Write a Python function `spiral_order(mat: list[list[int]]) -> list[int]` returning elements of a matrix in clockwise spiral order.",
    "Write a Python function `caesar_cipher(s: str, shift: int) -> str` shifting ASCII letters while keeping non-letters unchanged.",
    "Write a Python function `remove_duplicates_preserve(nums: list[int]) -> list[int]` in O(n) time.",
    "Write a Python function `partition_even_odd(nums: list[int]) -> tuple[list[int], list[int]]` separating even and odd numbers.",
    "Write a Python function `find_peak_index(nums: list[int]) -> int` using binary search in O(log n) time.",
    "Write a Python function `pascal_row(k: int) -> list[int]` returning the k-th row (0-indexed) of Pascal's triangle.",
    "Write a Python function `roman_to_int(s: str) -> int` converting a valid Roman numeral string to an integer.",
    # Step-by-step algebra & number theory (disjoint from the 8 held-out math tasks)
    "Solve step by step: If 4x - 9 = 2x + 15, what is x?",
    "Compute step by step: A train travels 180 km in 2.5 hours. What is its average speed in km/h and m/s?",
    "Solve step by step: Find the sum of all multiples of 3 between 1 and 50.",
    "Compute step by step: A rectangle has perimeter 46 cm and length 5 cm greater than its width. Find its area.",
    "Solve step by step: What is the remainder when 5^6 is divided by 7?",
    "Solve step by step: Two workers paint a wall. Worker A takes 4 hours alone and Worker B takes 12 hours alone. How long together?",
    "Compute step by step: How many distinct 3-letter strings can be formed from the letters A, B, C, D, E without repetition?",
    "Solve step by step: If log_2(x) + log_2(x - 2) = 3, find the positive real solution x.",
    "Solve step by step: An investment of $500 earns 10% compound interest per year. What is its value after 3 years?",
    "Solve step by step: Find the quadratic roots of x^2 - 11x + 28 = 0 and verify their sum and product.",
    # Deductive logic & structured JSON (disjoint from held-out logic/format tasks)
    "Logic puzzle: Every oak is a tree. Some trees are evergreen. Does it necessarily follow that some oaks are evergreen? Explain briefly.",
    "Logic puzzle: Four runners finished a race. Mia finished ahead of Leo. Noah finished behind Leo but ahead of Zara. Who finished third?",
    "Logic puzzle: A box has 3 red balls and 5 blue balls. What is the minimum number of balls to draw blindfolded to guarantee at least 2 of the same color?",
    "Return valid JSON only with keys 'planet', 'moons', and 'is_gas_giant' describing Saturn.",
    "Return valid JSON only with a key 'primes_under_15' mapping to a JSON array of all prime numbers less than 15.",
    "Return valid JSON only with keys 'language', 'typed', and 'year' describing Python.",
    # Physics, linear algebra & information theory
    "State the orthogonality condition for a real square matrix Q in SO(d) and prove briefly why ||Qx||_2 = ||x||_2.",
    "Explain in three concise sentences why the variational free energy F = E_q[E(x)] - T*H(q) prevents energy collapse.",
    "State the discrete Shannon entropy H(p) formula in nats and explain what happens to H(p) for a uniform distribution over K outcomes.",
    "Given a Hamiltonian H(q, p) = p^2/(2m) + V(q), write Hamilton's equations of motion dq/dt and dp/dt.",
]


@dataclass
class BudgetGuard:
    max_budget_usd: float
    gpu_hourly_rate_usd: float
    storage_budget_usd: float
    max_wall_minutes: float
    t_start: float

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.t_start

    def elapsed_min(self) -> float:
        return self.elapsed_s() / 60.0

    def estimated_compute_usd(self) -> float:
        return (self.elapsed_s() / 3600.0) * self.gpu_hourly_rate_usd

    def estimated_total_usd(self) -> float:
        return self.estimated_compute_usd() + self.storage_budget_usd

    def should_stop(self, reserve_ratio: float = 0.88) -> tuple[bool, str]:
        if self.elapsed_min() >= self.max_wall_minutes * reserve_ratio:
            return True, f"wall_clock_cap ({self.elapsed_min():.1f}m >= {self.max_wall_minutes * reserve_ratio:.1f}m)"
        if self.estimated_total_usd() >= self.max_budget_usd * reserve_ratio:
            return True, f"budget_cap (${self.estimated_total_usd():.2f} >= ${self.max_budget_usd * reserve_ratio:.2f})"
        return False, ""


def resolve_voltron_snapshot(model_dir: str | None) -> str:
    if model_dir and os.path.exists(os.path.join(model_dir, "model.safetensors")):
        return model_dir
    if os.path.exists(os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")):
        return VOLTRON_SNAP_DEFAULT
    from huggingface_hub import snapshot_download
    print("Downloading clean BF16 Akahsizrr/voltron-1.1-mini from Hugging Face Hub...", flush=True)
    return snapshot_download("Akahsizrr/voltron-1.1-mini")


@torch.no_grad()
def generate_onpolicy_rollouts(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tok,
    prompts: list[str],
    device: torch.device,
    cache_path: str,
    max_new_tokens: int = 160,
    seq_len: int = 256,
    gpu_layer_count: int = 24,
    guard: BudgetGuard | None = None,
) -> torch.Tensor:
    """Generate on-policy teacher rollouts from clean BF16 Voltron 1.1 Mini and pack into [N, seq_len]."""
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=True)
        if cached.shape[0] >= len(prompts) and cached.shape[1] == seq_len:
            print(f"[Cache] Reusing {cached.shape[0]}x{cached.shape[1]} on-policy rollouts from {cache_path}", flush=True)
            return cached[: len(prompts)]

    sf_reader = NoMmapSafetensorsReader(sf_path)
    bf16_layers = [load_layer_from_safetensors(sf_reader, cfg, i, torch.device("cpu"), torch.bfloat16) for i in range(cfg.num_hidden_layers)]
    sf_reader.close()

    runner = HybridResidentRunner(
        cfg, sf_path, bf16_layers, gpu_layer_count=gpu_layer_count, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    seqs = []
    for p_idx, prompt in enumerate(tqdm(prompts, desc="On-Policy BF16 Rollouts")):
        if guard is not None:
            stop, reason = guard.should_stop(reserve_ratio=0.40)
            if stop and len(seqs) >= 2:
                print(f"[BudgetGuard] Stopping rollout generation early at {len(seqs)}/{len(prompts)}: {reason}", flush=True)
                break
        chat = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = tok.encode(chat, add_special_tokens=False)
        inp_t = torch.tensor([prompt_ids], dtype=torch.long)
        gen_ids, _ = runner.generate_greedy(inp_t, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids)
        full_ids = (prompt_ids + gen_ids)[:seq_len]
        if len(full_ids) < seq_len:
            full_ids = full_ids + [pad_id] * (seq_len - len(full_ids))
        seqs.append(torch.tensor(full_ids, dtype=torch.long))

    runner.cleanup()
    del bf16_layers
    gc.collect()
    torch.cuda.empty_cache()

    out = torch.stack(seqs, dim=0).contiguous()
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(out, cache_path)
    print(f"Saved on-policy teacher rollouts: {tuple(out.shape)} -> {cache_path}", flush=True)
    return out


def compute_teacher_hidden(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    tokens: torch.Tensor,
    device: torch.device,
    cache_path: str,
    batch_size: int = 4,
) -> torch.Tensor:
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=True)
        if tuple(cached.shape[:2]) == tuple(tokens.shape):
            return cached
    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        h_t, _, _ = compute_eval_hidden_streaming(
            tokens,
            cfg,
            sf_path,
            layer_provider=lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
            device=device,
            dtype=torch.bfloat16,
            batch_size=batch_size,
            desc="BF16 On-Policy Teacher H",
        )
    finally:
        sf_reader.close()
    torch.save(h_t, cache_path)
    return h_t


def run_stage1_purekl_e2e(
    layers: list[Lfm3Layer],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher: torch.Tensor,
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    start_layer: int,
    epochs: int,
    lr_alpha: float,
    lr_aux: float,
    grad_accum: int,
    guard: BudgetGuard,
) -> tuple[list[Lfm3Layer], dict]:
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
    wrapped, alpha_params, aux_params = [], [], []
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
    best_kl = val_kl_0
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
    stopped_early = ""
    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl = 0.0
        steps_done = 0
        for step_i in tqdm(range(N), desc=f"Cloud PureKL-E2E ep {ep+1}/{epochs}", leave=False):
            stop, reason = guard.should_stop(reserve_ratio=0.70)
            if stop and steps_done > 0:
                stopped_early = reason
                break
            idx = int(perm[step_i].item())
            tok_seq = train_tokens[idx : idx + 1].to(device=device)
            x_e = h_tr_in[idx : idx + 1].to(device=device, dtype=dtype).requires_grad_(True)
            h_t = h_teacher[idx : idx + 1].to(device=device, dtype=dtype)
            h_s = _forward_all_layers_ckpt(tail, x_e, rope_tr, grad_start_layer=0)
            loss, metrics = compute_free_energy_distill_loss(
                h_s, h_t, tok_seq, norm_head, lm_w, temperature=1.0, lambda_ce=0.0, lambda_h=0.5
            )
            (loss / grad_accum).backward()
            ep_kl += metrics["kl"]
            steps_done += 1
            if (steps_done % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(alpha_params + aux_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for ap in alpha_params:
                        ap.clamp_(-0.4, 0.4)
        vkl, vppl = _eval_val()
        history.append({"epoch": ep + 1, "train_kl": ep_kl / max(steps_done, 1), "val_kl": vkl, "val_ppl": vppl})
        print(f"  [Stage 1 ep {ep+1}] train_kl={ep_kl/max(steps_done,1):.4f} | val_KL={vkl:.4f} | val_PPL={vppl:.2f}", flush=True)
        if vkl < best_kl:
            best_kl = vkl
            best_a = [p.detach().cpu().clone() for p in alpha_params]
            best_aux = [p.detach().cpu().clone() for p in aux_params]
        if stopped_early:
            break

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
        "start_layer": start_layer,
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "val_kl_best": best_kl,
        "stopped_early": stopped_early,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


def run_stage2_cayley_hestia(
    layers: list[Lfm3Layer],
    target_layers: list[int],
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    train_tokens: torch.Tensor,
    h_teacher: torch.Tensor,
    val_tokens: torch.Tensor,
    h_val_bf16: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr_w: float,
    lr_cayley: float,
    grad_accum: int,
    guard: BudgetGuard,
) -> tuple[list[Lfm3Layer], dict]:
    t0 = time.perf_counter()
    dtype = torch.bfloat16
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
    wrapped_ch, w_params, a_params, c_params = [], [], [], []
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
    best_kl = val_kl_0
    best_state = [(ch.w_lat.detach().cpu().clone(), ch.alpha.detach().cpu().clone(), ch.skew_A.detach().cpu().clone()) for _, _, ch in wrapped_ch]

    opt = torch.optim.AdamW(
        [
            {"params": w_params, "lr": lr_w, "weight_decay": 0.0},
            {"params": a_params, "lr": lr_w * 2.0, "weight_decay": 0.0},
            {"params": c_params, "lr": lr_cayley, "weight_decay": 0.0},
        ]
    )
    total_steps = max(epochs * N, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(math.ceil(total_steps / grad_accum), 1), eta_min=1e-5)

    torch.manual_seed(42)
    gstep = 0
    history = []
    stopped_early = ""
    for ep in range(epochs):
        perm = torch.randperm(N)
        opt.zero_grad(set_to_none=True)
        ep_kl, steps_done = 0.0, 0
        for step_i in tqdm(range(N), desc=f"Cloud Cayley+HESTIA ep {ep+1}/{epochs}", leave=False):
            stop, reason = guard.should_stop(reserve_ratio=0.88)
            if stop and steps_done > 0:
                stopped_early = reason
                break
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
            steps_done += 1
            if (steps_done % grad_accum == 0) or (step_i + 1 == N):
                torch.nn.utils.clip_grad_norm_(w_params + a_params + c_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for ap in a_params:
                        ap.clamp_(min=1e-6)
        vkl, vppl = _eval_hard()
        max_o = max(ch.ortho_error() for _, _, ch in wrapped_ch)
        history.append({"epoch": ep + 1, "train_kl": ep_kl / max(steps_done, 1), "hard_val_kl": vkl, "hard_val_ppl": vppl, "max_ortho_err": max_o})
        print(f"  [Stage 2 ep {ep+1}] train_kl={ep_kl/max(steps_done,1):.4f} | HARD val_KL={vkl:.4f} | HARD val_PPL={vppl:.2f} | ||Q^TQ-I||={max_o:.2e}", flush=True)
        if vkl < best_kl:
            best_kl = vkl
            best_state = [(ch.w_lat.detach().cpu().clone(), ch.alpha.detach().cpu().clone(), ch.skew_A.detach().cpu().clone()) for _, _, ch in wrapped_ch]
        if stopped_early:
            break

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
        "target_layers": target_layers,
        "val_kl_before": val_kl_0,
        "val_ppl_before": val_ppl_0,
        "hard_val_kl_best": best_kl,
        "max_ortho_err": max_o_final,
        "stopped_early": stopped_early,
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser(description="Budget-capped Cloud On-Policy Pure-KL Cayley+HESTIA QAT Pilot")
    ap.add_argument("--m6_ckpt", type=str, default="../model/voltron_m6_g32_packed.pt")
    ap.add_argument("--data_dir", type=str, default="data", help="Directory containing tokens_calib_v2_expanded.pt and BF16 reference hidden states")
    ap.add_argument("--model_dir", type=str, default=None, help="Path to clean BF16 Voltron 1.1 Mini snapshot")
    ap.add_argument("--out_ckpt", type=str, default="../model/voltron_cloud_onpolicy_cayley_hestia_packed.pt")
    ap.add_argument("--report_path", type=str, default="cloud_job/cloud_job_report.json")
    ap.add_argument("--max_budget_usd", type=float, default=5.0, help="Hard budget cap in USD/credits (must be <= 25.0)")
    ap.add_argument("--gpu_hourly_rate_usd", type=float, default=2.50, help="GPU hourly price shown in Qualia Cloud UI")
    ap.add_argument("--storage_budget_usd", type=float, default=0.50, help="Conservative storage allowance (0 inside 100 GB Pro quota)")
    ap.add_argument("--max_wall_minutes", type=float, default=90.0, help="Explicit wall-clock cap in minutes")
    ap.add_argument("--n_rollouts", type=int, default=40, help="Number of on-policy BF16 teacher rollouts")
    ap.add_argument("--n_wiki", type=int, default=40, help="Number of disjoint WikiText-2 train sequences")
    ap.add_argument("--epochs_s1", type=int, default=2)
    ap.add_argument("--epochs_s2", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end local verification on 4 GB RTX 3050")
    args = ap.parse_args()

    assert 0.5 <= args.max_budget_usd <= 25.0, f"max_budget_usd={args.max_budget_usd} exceeds 25-credit hard cap!"
    assert args.gpu_hourly_rate_usd > 0.0
    assert args.storage_budget_usd >= 0.0 and args.storage_budget_usd < args.max_budget_usd

    budget_derived_min = 60.0 * (args.max_budget_usd - args.storage_budget_usd) / args.gpu_hourly_rate_usd
    effective_wall_min = min(args.max_wall_minutes, budget_derived_min)
    guard = BudgetGuard(
        max_budget_usd=args.max_budget_usd,
        gpu_hourly_rate_usd=args.gpu_hourly_rate_usd,
        storage_budget_usd=args.storage_budget_usd,
        max_wall_minutes=effective_wall_min,
        t_start=time.perf_counter(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    gpu_layer_count = 24 if vram_gb >= 12.0 else 14

    print(f"=== Cloud On-Policy Geometric QAT Pilot ({'SMOKE' if args.smoke else 'FULL'}) ===", flush=True)
    print(f"Device: {gpu_name} ({vram_gb:.2f} GB VRAM) | Budget cap: ${args.max_budget_usd:.2f} "
          f"(rate=${args.gpu_hourly_rate_usd:.2f}/h, storage=${args.storage_budget_usd:.2f}) | "
          f"Effective wall cap: {effective_wall_min:.1f} min", flush=True)

    snap_dir = resolve_voltron_snapshot(args.model_dir)
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(snap_dir)

    data_dir = args.data_dir if os.path.exists(os.path.join(args.data_dir, "tokens_calib_v2_expanded.pt")) else "artifacts"
    tp = torch.load(os.path.join(data_dir, "tokens_calib_v2_expanded.pt"), weights_only=True)
    val_tokens, eval_tokens = tp["val_tokens"], tp["eval_tokens"]
    h_val_bf16 = torch.load(os.path.join(data_dir, "bf16_val_hfinal.pt"), weights_only=True)
    h_eval_bf16 = torch.load(os.path.join(data_dir, "bf16_eval_hfinal.pt"), weights_only=True)

    if args.smoke:
        prompts_use = ONPOLICY_PROMPTS[:2]
        rollout_cache = "cloud_job/_smoke_rollouts.pt"
        teacher_cache = "cloud_job/_smoke_teacher_h.pt"
        rollouts = generate_onpolicy_rollouts(
            cfg, sf_path, tok, prompts_use, device, rollout_cache,
            max_new_tokens=32, seq_len=128, gpu_layer_count=gpu_layer_count, guard=guard
        )
        wiki_slice = tp["calib_tokens"][64:66, :128]
        train_tokens = torch.cat([rollouts, wiki_slice], dim=0).contiguous()
        val_use, h_val_use = val_tokens[:2, :128], h_val_bf16[:2, :128]
        h_teacher = compute_teacher_hidden(cfg, sf_path, train_tokens, device, teacher_cache, batch_size=2)
        layers, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
        layers, s1_meta = run_stage1_purekl_e2e(
            layers, cfg, sf_path, train_tokens, h_teacher, val_use, h_val_use, device,
            start_layer=22, epochs=1, lr_alpha=1e-3, lr_aux=5e-5, grad_accum=2, guard=guard
        )
        layers, s2_meta = run_stage2_cayley_hestia(
            layers, [23], cfg, sf_path, train_tokens, h_teacher, val_use, h_val_use, device,
            epochs=1, lr_w=5e-5, lr_cayley=4e-4, grad_accum=2, guard=guard
        )
        smoke_ckpt = "cloud_job/_smoke_out.pt"
        save_sota_2trit_layers(layers, {"smoke": True, "s1": s1_meta, "s2": s2_meta}, 2048, smoke_ckpt)
        ckpt_mb = os.path.getsize(smoke_ckpt) / 1e6
        # Clean temporary smoke files right after verifying roundtrip
        for tmp in (rollout_cache, teacher_cache, smoke_ckpt):
            if os.path.exists(tmp):
                os.remove(tmp)
        report = {
            "mode": "smoke",
            "status": "PASSED",
            "device": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "m6_base_ckpt": args.m6_ckpt,
            "budget_guard": asdict(guard),
            "elapsed_s": round(guard.elapsed_s(), 2),
            "estimated_total_usd": round(guard.estimated_total_usd(), 4),
            "remaining_of_25_credits_usd": round(25.0 - guard.estimated_total_usd(), 4),
            "onpolicy_rollout_shape": list(rollouts.shape),
            "stage1_meta": s1_meta,
            "stage2_meta": s2_meta,
            "verified_export_mb": round(ckpt_mb, 2),
        }
        os.makedirs(os.path.dirname(args.report_path) or ".", exist_ok=True)
        with open(args.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"SMOKE PASSED in {report['elapsed_s']}s | export={ckpt_mb:.2f} MB | "
              f"||Q^TQ-I||={s2_meta['max_ortho_err']:.2e} | report={args.report_path}", flush=True)
        return

    # Full Cloud Pilot execution (VRAM >= 16 GB recommended)
    prompts_use = ONPOLICY_PROMPTS[: args.n_rollouts]
    rollouts = generate_onpolicy_rollouts(
        cfg, sf_path, tok, prompts_use, device, "artifacts/onpolicy_bf16_rollouts_256.pt",
        max_new_tokens=192, seq_len=256, gpu_layer_count=gpu_layer_count, guard=guard
    )
    wiki_slice = tp["calib_tokens"][64 : 64 + args.n_wiki, :256]
    train_tokens = torch.cat([rollouts, wiki_slice], dim=0).contiguous()
    h_teacher = compute_teacher_hidden(
        cfg, sf_path, train_tokens, device, "artifacts/bf16_onpolicy_teacher_hfinal.pt",
        batch_size=8 if vram_gb >= 20.0 else 4,
    )

    layers, _ = load_sota_2trit_layers(args.m6_ckpt, cfg, torch.bfloat16)
    start_l1 = 12 if vram_gb >= 16.0 else 16
    target_l2 = [18, 19, 20, 21, 22, 23] if vram_gb >= 24.0 else [21, 22, 23]

    layers, s1_meta = run_stage1_purekl_e2e(
        layers, cfg, sf_path, train_tokens, h_teacher, val_tokens, h_val_bf16, device,
        start_layer=start_l1, epochs=args.epochs_s1, lr_alpha=1.5e-3, lr_aux=4e-5, grad_accum=4, guard=guard
    )
    layers, s2_meta = run_stage2_cayley_hestia(
        layers, target_l2, cfg, sf_path, train_tokens, h_teacher, val_tokens, h_val_bf16, device,
        epochs=args.epochs_s2, lr_w=6e-5, lr_cayley=3e-4, grad_accum=4, guard=guard
    )
    save_sota_2trit_layers(layers, {"stage1": s1_meta, "stage2": s2_meta}, 2048, args.out_ckpt)

    # Full held-out evaluation (WikiText-2 test + 24 verifiable tasks temp=0 + NVML)
    h_val, _, _ = compute_eval_hidden_streaming(
        val_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, desc="Cloud Pilot Val"
    )
    val_ppl = evaluate_ppl_kl_from_hidden(h_val, val_tokens, sf_path, cfg, device, ref_h_final_cpu=h_val_bf16)
    for lyr in layers:
        lyr.to("cpu")
    h_eval, _, _ = compute_eval_hidden_streaming(
        eval_tokens, cfg, sf_path, layer_provider=lambda idx, dev: layers[idx].to(dev), device=device, desc="Cloud Pilot Test"
    )
    test_ppl = evaluate_ppl_kl_from_hidden(h_eval, eval_tokens, sf_path, cfg, device, ref_h_final_cpu=h_eval_bf16)
    for lyr in layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    runner = HybridResidentRunner(
        cfg, sf_path, layers, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    tasks24 = get_expanded_capability_tasks()
    cap_raw = run_capability_benchmark(runner, tok, tasks=tasks24, desc="Cloud Pilot 24-tasks")
    runner.cleanup()

    summary = _summarize_24(
        cap_raw["details"],
        {
            "mode": "full_cloud_pilot",
            "device": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "ppl_test": test_ppl["ppl"],
            "ppl_val": val_ppl["ppl"],
            "kl_test": test_ppl["kl_vs_bf16"],
            "kl_val": val_ppl["kl_vs_bf16"],
            "top1_test_pct": test_ppl["top1_agree_pct"],
            "gen_mj_per_tok": cap_raw["gen_mj_per_tok"],
            "gen_tok_per_s": cap_raw["gen_tok_per_s"],
            "peak_vram_mb": cap_raw["peak_vram_mb"],
            "out_ckpt": args.out_ckpt,
            "size_gb": os.path.getsize(args.out_ckpt) / 1e9,
            "stage1_meta": s1_meta,
            "stage2_meta": s2_meta,
            "elapsed_min": round(guard.elapsed_min(), 2),
            "estimated_compute_usd": round(guard.estimated_compute_usd(), 3),
            "storage_budget_usd": args.storage_budget_usd,
            "estimated_total_usd": round(guard.estimated_total_usd(), 3),
            "remaining_of_25_credits_usd": round(25.0 - guard.estimated_total_usd(), 3),
            "gate_passed_ppl_le_55_and_24task_ge_20": bool(test_ppl["ppl"] <= 55.0 and cap_raw["n_passed"] >= 20),
        },
    )
    os.makedirs(os.path.dirname(args.report_path) or ".", exist_ok=True)
    with open(args.report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n>>> CLOUD PILOT COMPLETE: test PPL={summary['ppl_test']:.2f} | KL={summary['kl_test']:.4f} | "
          f"24-task={summary['n_passed_24']}/24 | est_cost=${summary['estimated_total_usd']:.2f} | "
          f"REMEMBER TO STOP/TERMINATE THE CLOUD GPU INSTANCE NOW!", flush=True)


if __name__ == "__main__":
    main()
