"""Shared evaluation engine for Voltron 1.1 Mini (BF16 and Ternary variants).

Guarantees identical evaluation population, tokenization, KL/Top-1 calculation,
16-task verifiable capability testing, and GPU energy telemetry across all methods.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.energy_meter import GPUEnergyMeter
from src.eval_suite import CapabilityTask, get_capability_tasks
from src.voltron_model import (
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    RMSNorm,
    compute_rope_cos_sin,
)


@torch.no_grad()
def compute_eval_hidden_streaming(
    eval_tokens: torch.Tensor,
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    layer_provider: Callable[[int, torch.device], Lfm3Layer],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 4,
    desc: str = "Eval layers",
) -> tuple[torch.Tensor, float, float]:
    """Run eval_tokens [N, T] through all 24 layers via layer_provider(idx, device).

    Returns (h_final_cpu [N, T, H] bf16, prefill_elapsed_s, prefill_energy_j).
    """
    N, T = eval_tokens.shape
    with NoMmapSafetensorsReader(sf_path) as sf:
        emb_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)  # CPU
    h_all = F.embedding(eval_tokens, emb_w).contiguous()  # [N, T, H] CPU bf16
    del emb_w
    gc.collect()

    pos = torch.arange(T, device=device).unsqueeze(0)
    rope_base = {
        lt: compute_rope_cos_sin(cfg, lt, pos, device, dtype)
        for lt in ("full_attention", "sliding_attention")
    }

    with GPUEnergyMeter(0, interval_s=0.02) as em:
        for lidx in tqdm(range(cfg.num_hidden_layers), desc=desc, leave=False):
            layer = layer_provider(lidx, device)
            layer.eval()
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                x = h_all[s:e].to(device=device, dtype=dtype)
                rope = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                y = layer(x, rope_cache=rope)
                h_all[s:e] = y.cpu()
                del x, y
            del layer
            torch.cuda.empty_cache()
    rep = em.report()
    return h_all, rep.elapsed_s, rep.energy_j


@torch.no_grad()
def evaluate_ppl_kl_from_hidden(
    h_final_cpu: torch.Tensor,
    eval_tokens: torch.Tensor,
    sf_path: str,
    cfg: Lfm3MinimalConfig,
    device: torch.device,
    ref_h_final_cpu: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Compute exact held-out WikiText-2 PPL, full-vocab KLD vs BF16, and Top-1 agreement."""
    N, T, H = h_final_cpu.shape
    with NoMmapSafetensorsReader(sf_path) as sf:
        norm_w = sf.get_tensor("model.embedding_norm.weight").to(device=device, dtype=dtype)
        lm_w = sf.get_tensor("lm_head.weight").to(device=device, dtype=dtype)

    norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps).to(device=device, dtype=dtype)
    norm.weight.data.copy_(norm_w)

    total_nll = 0.0
    total_tokens = 0
    total_kl = 0.0
    total_top1 = 0
    total_kl_tokens = 0

    for i in range(N):
        h = norm(h_final_cpu[i : i + 1].to(device=device, dtype=dtype))
        logits = F.linear(h, lm_w).float()  # [1, T, V]

        # Next-token NLL
        shift_logits = logits[:, :-1, :].reshape(-1, cfg.vocab_size)
        shift_labels = eval_tokens[i, 1:].to(device=device)
        nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum").item()
        total_nll += nll
        total_tokens += shift_labels.numel()

        if ref_h_final_cpu is not None:
            h_ref = norm(ref_h_final_cpu[i : i + 1].to(device=device, dtype=dtype))
            logits_ref = F.linear(h_ref, lm_w).float()
            log_p_ref = F.log_softmax(logits_ref[0], dim=-1)
            log_p_q = F.log_softmax(logits[0], dim=-1)
            p_ref = log_p_ref.exp()
            kl = (p_ref * (log_p_ref - log_p_q)).sum(dim=-1).sum().item()
            top1 = (logits[0].argmax(dim=-1) == logits_ref[0].argmax(dim=-1)).sum().item()
            total_kl += kl
            total_top1 += int(top1)
            total_kl_tokens += T
            del h_ref, logits_ref, log_p_ref, log_p_q, p_ref

        del h, logits

    del norm_w, lm_w, norm
    gc.collect()
    torch.cuda.empty_cache()

    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 30.0))
    return {
        "nll": mean_nll,
        "ppl": ppl,
        "kl_vs_bf16": (total_kl / max(total_kl_tokens, 1)) if ref_h_final_cpu is not None else 0.0,
        "top1_agree_pct": (100.0 * total_top1 / max(total_kl_tokens, 1)) if ref_h_final_cpu is not None else 100.0,
    }


class HybridResidentRunner:
    """Runs greedy autoregressive generation for 24 layers (either all-GPU for ternary,
    or partial-GPU + CPU-streamed layers for BF16 on 4 GB VRAM).
    """

    def __init__(
        self,
        cfg: Lfm3MinimalConfig,
        sf_path: Optional[str],
        layers: list[Lfm3Layer],
        gpu_layer_count: int,
        lm_head_on_gpu: bool,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        edge_cache_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.gpu_layer_count = gpu_layer_count
        self.lm_head_on_gpu = lm_head_on_gpu

        # Place first gpu_layer_count layers on GPU, rest on CPU (pinned if possible)
        self.layers: list[Lfm3Layer] = []
        for idx, lyr in enumerate(layers):
            lyr.eval()
            if idx < gpu_layer_count:
                self.layers.append(lyr.to(device))
            else:
                self.layers.append(lyr.to("cpu"))

        head_dev = device if lm_head_on_gpu else torch.device("cpu")
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        if edge_cache_path and os.path.exists(edge_cache_path):
            edges = torch.load(edge_cache_path, map_location="cpu", weights_only=True)
            self.embed_w = edges["model.embed_tokens.weight"].to(dtype=dtype)
            self.norm.weight = nn.Parameter(
                edges["model.embedding_norm.weight"].to(device=head_dev, dtype=dtype),
                requires_grad=False,
            )
            lm_t = edges.get("lm_head.weight", edges["model.embed_tokens.weight"])
            self.lm_head_w = lm_t.to(device=head_dev, dtype=dtype)
            del edges
        elif sf_path and os.path.exists(sf_path):
            with NoMmapSafetensorsReader(sf_path) as sf:
                self.embed_w = sf.get_tensor("model.embed_tokens.weight").to(dtype=dtype)  # CPU
                self.norm.weight = nn.Parameter(
                    sf.get_tensor("model.embedding_norm.weight").to(device=head_dev, dtype=dtype),
                    requires_grad=False,
                )
                lm_key = "lm_head.weight" if "lm_head.weight" in sf.header else "model.embed_tokens.weight"
                self.lm_head_w = sf.get_tensor(lm_key).to(device=head_dev, dtype=dtype)
        else:
            raise FileNotFoundError(
                f"Neither edge_cache_path ({edge_cache_path}) nor sf_path ({sf_path}) exists."
            )
        self.head_dev = head_dev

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
            if i < self.gpu_layer_count:
                h = layer(h, rope_cache=rope_cache, layer_cache=caches[i])
            else:
                # Stream layer to GPU, run, move back to CPU
                layer.to(self.device)
                h = layer(h, rope_cache=rope_cache, layer_cache=caches[i])
                layer.to("cpu")
        h_last = h[:, -1:, :].to(device=self.head_dev, dtype=self.dtype)
        h_last = self.norm(h_last)
        logits = F.linear(h_last, self.lm_head_w)
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        eos_token_ids: Optional[set[int]] = None,
    ) -> tuple[list[int], int]:
        if eos_token_ids is None:
            eos_token_ids = {self.cfg.eos_token_id}
        caches: list[dict[str, torch.Tensor]] = [{} for _ in range(self.cfg.num_hidden_layers)]
        logits = self._forward_step(input_ids, caches=caches, past_len=0)
        next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        generated = [next_tok]
        past_len = input_ids.shape[1]
        for _ in range(max_new_tokens - 1):
            if next_tok in eos_token_ids:
                break
            step_ids = torch.tensor([[next_tok]], dtype=torch.long)
            logits = self._forward_step(step_ids, caches=caches, past_len=past_len)
            next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            generated.append(next_tok)
            past_len += 1
        return generated, len(generated)

    def cleanup(self) -> None:
        for lyr in self.layers:
            lyr.to("cpu")
        del self.layers, self.embed_w, self.lm_head_w, self.norm
        gc.collect()
        torch.cuda.empty_cache()


def run_capability_benchmark(
    runner: HybridResidentRunner,
    tokenizer,
    tasks: Optional[list[CapabilityTask]] = None,
    desc: str = "Cap tasks",
) -> dict:
    """Run all 16 verifiable tasks (greedy temp=0) while measuring real GPU energy & speed."""
    if tasks is None:
        tasks = get_capability_tasks()

    eos_ids = {runner.cfg.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    records = []
    total_gen_tokens = 0

    with GPUEnergyMeter(0, interval_s=0.02) as em:
        for task in tqdm(tasks, desc=desc, leave=False):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": task.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
            gen_ids, n_tok = runner.generate_greedy(ids, max_new_tokens=task.max_new_tokens, eos_token_ids=eos_ids)
            total_gen_tokens += n_tok
            # Strip trailing eos
            clean_ids = [t for t in gen_ids if t not in eos_ids]
            text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
            passed = bool(task.checker(text))
            records.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "passed": passed,
                    "n_tokens": n_tok,
                    "output": text,
                }
            )
    rep = em.report()

    math_r = [r for r in records if r["category"] == "math"]
    code_r = [r for r in records if r["category"] == "code"]
    other_r = [r for r in records if r["category"] not in ("math", "code")]

    return {
        "cap_total_pct": 100.0 * sum(r["passed"] for r in records) / max(len(records), 1),
        "cap_math_pct": 100.0 * sum(r["passed"] for r in math_r) / max(len(math_r), 1),
        "cap_code_pct": 100.0 * sum(r["passed"] for r in code_r) / max(len(code_r), 1),
        "cap_logic_fmt_pct": 100.0 * sum(r["passed"] for r in other_r) / max(len(other_r), 1),
        "n_passed": sum(r["passed"] for r in records),
        "n_total": len(records),
        "total_gen_tokens": total_gen_tokens,
        "gen_elapsed_s": rep.elapsed_s,
        "gen_tok_per_s": total_gen_tokens / max(rep.elapsed_s, 1e-6),
        "gen_energy_j": rep.energy_j,
        "gen_mj_per_tok": 1000.0 * rep.energy_j / max(total_gen_tokens, 1),
        "gen_mean_power_w": rep.mean_power_w,
        "peak_vram_mb": rep.peak_vram_mb,
        "details": records,
    }
