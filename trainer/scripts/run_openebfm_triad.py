"""Task T-5b4cf3066af7 (Part 2): OpenEBFM-160M Unified LLM Triad Benchmark
(Ternary q in {-1,0,+1} + Orthogonal Rotation phi + Latent Energy Steering E_steer(x, z)).

Uses guan-wang/EBFM-OWT-160M (~320 MB bf16, fits easily on RTX 3050 4 GB VRAM):
  - Gate B1: Explicit ranking accuracy P(E(context, embed(y_true)) < E(context, embed(y_distractor)))
    with 95% Wilson CI on held-out WikiText-2 test, plus steering energy drop dE = E(x, z^K) - E(x, z^0)
    and NLL/PPL gain from K=0 (unsteered z^0) vs K=1 (energy-steered z^1).
  - Gate B2: Quantize the Transformer backbone of EBFM-OWT-160M under:
      1. bf16_baseline
      2. ternary_pure_g128 (TWN g=128, no rotation phi)
      3. ternary_rot_phi_gptq_g128 (Hadamard phi + Hessian GPTQ ternary g=128)
      4. dual_ternary_rot_phi_g128 (Hadamard phi + 2-stage residual ternary GPTQ g=128)
    Measure how phi + GPTQ preserves the energy landscape (ranking accuracy, energy drop, PPL)
    and whether K=1 energy steering recovers quantization loss!
"""
from __future__ import annotations

import asyncio
import copy
import gc
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

from src.balanced_ternary_2trit import gptq_balanced_2trit_quantize
from src.eval_suite import ensure_wikitext2
from src.rotations_ternary import (
    apply_block_hadamard,
    gptq_ternary_quantize,
    twn_quantize_group,
)


def wilson_ci95(k: int, n: int) -> tuple[float, float, float]:
    """Return (p_hat_pct, lo_pct, hi_pct) using 95% Wilson score interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


class _RotatedFixedLinear(nn.Module):
    """Linear layer with exact online block-Hadamard phi and quantized ternary weight."""

    def __init__(self, w_hat: torch.Tensor, hadamard_block: int = 0, bias: torch.Tensor | None = None):
        super().__init__()
        self.hadamard_block = hadamard_block
        self.register_buffer("weight", w_hat.detach().clone())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = apply_block_hadamard(x, self.hadamard_block) if self.hadamard_block > 0 else x
        return F.linear(xr, self.weight.to(dtype=xr.dtype), self.bias.to(dtype=xr.dtype) if self.bias is not None else None)


def _find_ebfm_core(hf_model):
    """Locate the inner EBFM_NLP module (with .embeddings, .transformer, .tf_head, .alpha)."""
    for attr in ("ebfm", "model", "base_model"):
        sub = getattr(hf_model, attr, None)
        if sub is not None and hasattr(sub, "transformer") and hasattr(sub, "embeddings"):
            return sub
    if hasattr(hf_model, "transformer") and hasattr(hf_model, "embeddings"):
        return hf_model
    for _, mod in hf_model.named_modules():
        if hasattr(mod, "transformer") and hasattr(mod, "embeddings") and hasattr(mod, "tf_head"):
            return mod
    raise RuntimeError(f"Could not locate EBFM core inside {type(hf_model).__name__}")


def _eval_energy_and_ppl(core, eval_ids: torch.Tensor, device: torch.device, vocab_size: int) -> dict[str, float]:
    """Evaluate:
    1. B1 Ranking accuracy: E_steer(ctx, embed(y_true)) < E_steer(ctx, embed(y_distractor))
       using both random-vocab and in-batch hard distractors.
    2. Steering energy drop: mean(E(ctx, z^1) - E(ctx, z^0)).
    3. Held-out NLL & PPL at K=0 (unsteered z^0) vs K=1 (energy-steered z^1).
    """
    core.eval()
    N, T = eval_ids.shape
    # Ensure parameters do not accumulate grads while enabling grad w.r.t. latent z
    for p in core.parameters():
        p.requires_grad_(False)

    # 1. Ranking accuracy using real token embeddings as candidate latent states z
    rand_wins = 0
    hard_wins = 0
    total_pairs = 0
    margin_rand_sum = 0.0
    margin_hard_sum = 0.0

    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 2. Steering K=0 vs K=1 PPL and energy drop dE
    nll_k0_sum = 0.0
    nll_k1_sum = 0.0
    tok_count = 0
    e0_sum = 0.0
    e1_sum = 0.0
    e_count = 0

    bs = 4
    with torch.no_grad():
        for s in range(0, N, bs):
            e = min(s + bs, N)
            x = eval_ids[s:e].to(device)  # [B, T]
            B = x.shape[0]
            ctx = x[:, :-1]       # [B, L]
            tgt = x[:, 1:]        # [B, L]
            L = ctx.shape[1]

            inp_emb = core.embeddings(ctx)  # [B, L, D]
            tgt_emb = core.embeddings(tgt)  # [B, L, D]

            # Distractor 1: random token from vocab (guaranteed != tgt)
            rand_tok = torch.randint(0, vocab_size, tgt.shape, generator=gen).to(device)
            rand_tok = torch.where(rand_tok == tgt, (rand_tok + 1) % vocab_size, rand_tok)
            rand_emb = core.embeddings(rand_tok)

            # Distractor 2: hard negative from same document (shifted by 7 positions)
            hard_tok = torch.roll(tgt, shifts=7, dims=1)
            hard_tok = torch.where(hard_tok == tgt, rand_tok, hard_tok)
            hard_emb = core.embeddings(hard_tok)

            # Call EBFMTimeConcat directly: transformer(cat([real_embeds, cand_embeds], dim=1), start_pos=0)
            e_true = core.transformer(torch.cat((inp_emb, tgt_emb), dim=1), start_pos=0, return_pred_hidden=False).float().reshape(B, L)
            e_rand = core.transformer(torch.cat((inp_emb, rand_emb), dim=1), start_pos=0, return_pred_hidden=False).float().reshape(B, L)
            e_hard = core.transformer(torch.cat((inp_emb, hard_emb), dim=1), start_pos=0, return_pred_hidden=False).float().reshape(B, L)

            # Evaluate positions >= 16 so context is meaningful
            sl = slice(16, L)
            rand_wins += int((e_true[:, sl] < e_rand[:, sl]).sum().item())
            hard_wins += int((e_true[:, sl] < e_hard[:, sl]).sum().item())
            margin_rand_sum += float((e_rand[:, sl] - e_true[:, sl]).sum().item())
            margin_hard_sum += float((e_hard[:, sl] - e_true[:, sl]).sum().item())
            total_pairs += int(e_true[:, sl].numel())

            # Steering K=0 (unsteered initial z0) vs K=1 (one gradient step on E_steer(x, z))
            g_z = torch.Generator(device=device).manual_seed(9000 + s)
            hp = getattr(core, "hparams", None)
            noise_scale = float(getattr(hp, "gaussian_random_noise_scaling", 1.0)) * float(
                getattr(hp, "free_embed_noise_scale", 1.0)
            )
            z0 = torch.randn(inp_emb.shape, generator=g_z, device=device, dtype=inp_emb.dtype) * noise_scale

            # K=0: energy & logits directly from z0
            e_z0, h_z0 = core.transformer(torch.cat((inp_emb, z0), dim=1), start_pos=0, return_pred_hidden=True)
            logits_k0 = core.tf_head(h_z0, inp_emb).float()
            nll_k0_sum += float(F.cross_entropy(logits_k0.reshape(-1, vocab_size), tgt.reshape(-1), reduction="sum").item())

            # K=1: gradient descent on E(inp_emb, z) w.r.t. z
            with torch.enable_grad():
                z_var = z0.detach().clone().requires_grad_(True)
                e_for_grad = core.transformer(torch.cat((inp_emb.detach(), z_var), dim=1), start_pos=0, return_pred_hidden=False)
                grad_z = torch.autograd.grad(e_for_grad.float().sum(), z_var, create_graph=False)[0]
            alpha = core.alpha.detach().clamp(min=1e-4).float()
            z1 = (z0.float() - alpha * grad_z.float()).to(dtype=inp_emb.dtype).detach()
            e_z1, h_z1 = core.transformer(torch.cat((inp_emb, z1), dim=1), start_pos=0, return_pred_hidden=True)
            logits_k1 = core.tf_head(h_z1, inp_emb).float()
            nll_k1_sum += float(F.cross_entropy(logits_k1.reshape(-1, vocab_size), tgt.reshape(-1), reduction="sum").item())

            e0_sum += float(e_z0.float().sum().item())
            e1_sum += float(e_z1.float().sum().item())
            e_count += int(e_z0.numel())
            tok_count += int(tgt.numel())

    acc_rand, lo_rand, hi_rand = wilson_ci95(rand_wins, total_pairs)
    acc_hard, lo_hard, hi_hard = wilson_ci95(hard_wins, total_pairs)
    nll_k0 = nll_k0_sum / max(tok_count, 1)
    nll_k1 = nll_k1_sum / max(tok_count, 1)
    e0_mean = e0_sum / max(e_count, 1)
    e1_mean = e1_sum / max(e_count, 1)

    return {
        "rank_acc_rand_pct": acc_rand,
        "rank_acc_rand_ci_lo": lo_rand,
        "rank_acc_rand_ci_hi": hi_rand,
        "rank_acc_hard_pct": acc_hard,
        "rank_acc_hard_ci_lo": lo_hard,
        "rank_acc_hard_ci_hi": hi_hard,
        "energy_margin_rand": margin_rand_sum / max(total_pairs, 1),
        "energy_margin_hard": margin_hard_sum / max(total_pairs, 1),
        "energy_z0": e0_mean,
        "energy_z1": e1_mean,
        "energy_drop_dE": e1_mean - e0_mean,
        "nll_k0": nll_k0,
        "nll_k1": nll_k1,
        "ppl_k0": math.exp(min(nll_k0, 30.0)),
        "ppl_k1": math.exp(min(nll_k1, 30.0)),
        "steering_nll_gain": nll_k0 - nll_k1,
        "steering_ppl_gain_pct": 100.0 * (math.exp(min(nll_k0, 30.0)) - math.exp(min(nll_k1, 30.0))) / max(math.exp(min(nll_k0, 30.0)), 1e-8),
        "n_rank_pairs": total_pairs,
    }


def quantize_ebfm_transformer(
    base_core,
    calib_ids: torch.Tensor,
    mode: str,
    hadamard_block: int,
    group_size: int,
    ternary_stages: int,
    device: torch.device,
):
    """Clone core and quantize all 2D nn.Linear layers inside core.transformer.layers to strict ternary."""
    core = copy.deepcopy(base_core).to(device)
    core.eval()

    # Collect target linear modules inside transformer blocks (exclude 1-output final_layer energy head)
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for mod_name, mod in core.transformer.named_modules():
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child.out_features > 1 and child.in_features >= 128:
                targets.append((mod, child_name, child))

    # Collect per-module Hessian H = X^T X on calibration set via forward hooks if GPTQ
    H_map: dict[int, torch.Tensor] = {}
    if mode == "gptq":
        handles = []
        counts: dict[int, int] = {}

        def _make_hook(mid: int, hblock: int):
            def _hook(m, inp, out):
                x = inp[0].detach().float()
                if hblock > 0 and x.shape[-1] % hblock == 0:
                    x = apply_block_hadamard(x, hblock)
                x2 = x.reshape(-1, x.shape[-1])
                if mid not in H_map:
                    H_map[mid] = torch.zeros(x2.shape[1], x2.shape[1], device=device, dtype=torch.float32)
                    counts[mid] = 0
                H_map[mid].addmm_(x2.T, x2)
                counts[mid] += x2.shape[0]
            return _hook

        for _, _, lin in targets:
            hblk = hadamard_block if (hadamard_block > 0 and lin.in_features % hadamard_block == 0) else 0
            handles.append(lin.register_forward_hook(_make_hook(id(lin), hblk)))

        with torch.no_grad():
            for s in range(0, len(calib_ids), 4):
                x = calib_ids[s : s + 4].to(device)
                ctx, tgt = x[:, :-1], x[:, 1:]
                cat_emb = torch.cat((core.embeddings(ctx), core.embeddings(tgt)), dim=1)
                _ = core.transformer(cat_emb, start_pos=0, return_pred_hidden=False)

        for h in handles:
            h.remove()
        for mid in H_map:
            H_map[mid].mul_(2.0 / max(counts[mid], 1))

    # Quantize every targeted linear layer
    for parent, cname, lin in targets:
        W = lin.weight.data.float().to(device)
        in_d = W.shape[1]
        hblk = hadamard_block if (hadamard_block > 0 and in_d % hadamard_block == 0) else 0
        g = group_size if (in_d % group_size == 0) else in_d
        W_rot = apply_block_hadamard(W, hblk) if hblk > 0 else W

        if mode == "twn":
            W_hat, _, _, _ = twn_quantize_group(W_rot, group_size=g, asymmetric=False, n_iter=3)
            if ternary_stages == 2:
                W_hat2, _, _, _ = twn_quantize_group(W_rot - W_hat, group_size=g, asymmetric=False, n_iter=3)
                W_hat = W_hat + W_hat2
        elif mode == "gptq":
            H = H_map[id(lin)]
            if ternary_stages == 2:
                # Joint Balanced Base-3 (3*q1 + q2) GPTQ - same winning algorithm as Voltron M5!
                W_hat, _, _, _, _ = gptq_balanced_2trit_quantize(W_rot, H, group_size=g, block_size=min(128, in_d), percdamp=0.01)
            else:
                W_hat, _, _, _, _ = gptq_ternary_quantize(W_rot, H, group_size=g, block_size=min(128, in_d), percdamp=0.01, actorder=False, asymmetric=False)
        else:
            raise ValueError(mode)

        bias = lin.bias.data if lin.bias is not None else None
        setattr(parent, cname, _RotatedFixedLinear(W_hat.to(lin.weight.dtype), hadamard_block=hblk, bias=bias).to(device))

    H_map.clear()
    torch.cuda.empty_cache()
    return core


async def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_id = "guan-wang/EBFM-OWT-160M"
    print(f"Downloading / loading {repo_id} snapshot on {device}...")

    from huggingface_hub import snapshot_download
    snap_dir = snapshot_download(repo_id=repo_id)
    if snap_dir not in sys.path:
        sys.path.insert(0, snap_dir)

    import configuration_ebfm
    import modeling_ebfm

    from safetensors.torch import load_file
    tok = modeling_ebfm.EBFMTokenizer.from_pretrained(snap_dir)
    ebfm_cfg = configuration_ebfm.EBFMConfig.from_pretrained(snap_dir)
    # Direct init avoids transformers 5.x meta-device zeroing of non-persistent buffers
    # (freqs_cos, freqs_sin, superdiag_rows, superdiag_cols)!
    hf_model = modeling_ebfm.EBFMForMaskedLM(ebfm_cfg)
    sd = load_file(os.path.join(snap_dir, "model.safetensors"))
    hf_model.load_state_dict(sd, strict=True)
    hf_model.to(device=device, dtype=torch.bfloat16).eval()
    # Keep RoPE buffers in float32 if needed (already preserved by direct init)
    core = _find_ebfm_core(hf_model)
    vocab_size = int(core.embeddings.weight.shape[0])
    print(f"Loaded EBFM core via direct init: {type(core).__name__}, vocab={vocab_size}, alpha={core.alpha.item():.4f}")

    # Build strictly disjoint WikiText-2 train (calib) and test (eval) token blocks WITH leading <|bos|>
    # (EBFM-OWT-160M requires <|bos|> as position-0 anchor: without it PPL jumps from ~42 to >25000!)
    tr_text, te_text = ensure_wikitext2()
    bos_id = int(tok.bos_token_id) if tok.bos_token_id is not None else 32759
    tr_ids = tok(tr_text, add_special_tokens=False)["input_ids"]
    te_ids = tok(te_text, add_special_tokens=False)["input_ids"]
    seq_len = 128
    body = seq_len - 1
    calib_ids = torch.tensor([[bos_id] + tr_ids[i * body : (i + 1) * body] for i in range(24)], dtype=torch.long)
    eval_ids = torch.tensor([[bos_id] + te_ids[i * body : (i + 1) * body] for i in range(16)], dtype=torch.long)
    print(f"EBFM Calib: {tuple(calib_ids.shape)} (bos={bos_id}), Held-out WikiText-2 eval: {tuple(eval_ids.shape)}")

    variants = [
        ("bf16_baseline", None, 0, 128, 0),
        ("ternary_pure_g128", "twn", 0, 128, 1),
        ("ternary_rot_phi_gptq_g128", "gptq", 128, 128, 1),
        ("dual_ternary_rot_phi_g128", "gptq", 128, 128, 2),
    ]

    table = qualia.table(
        "openebfm-triad-eval",
        title="OpenEBFM-160M energy steering under ternary quantization and phi rotation",
    )
    rows = []

    for vname, mode, hblk, gsz, stages in variants:
        print(f"\n--- Evaluating OpenEBFM-160M: {vname} ---")
        if mode is None:
            m_eval = core
        else:
            m_eval = quantize_ebfm_transformer(core, calib_ids, mode, hblk, gsz, stages, device)

        res = _eval_energy_and_ppl(m_eval, eval_ids, device, vocab_size)
        row = {
            "variant": vname,
            "strict_ternary": bool(mode is not None),
            "uses_rotation_phi": bool(hblk > 0),
            "ternary_stages": int(stages),
            "rank_acc_rand_pct": float(res["rank_acc_rand_pct"]),
            "rank_acc_rand_ci_lo": float(res["rank_acc_rand_ci_lo"]),
            "rank_acc_rand_ci_hi": float(res["rank_acc_rand_ci_hi"]),
            "rank_acc_hard_pct": float(res["rank_acc_hard_pct"]),
            "energy_drop_dE": float(res["energy_drop_dE"]),
            "ppl_k0": float(res["ppl_k0"]),
            "ppl_k1": float(res["ppl_k1"]),
            "steering_nll_gain": float(res["steering_nll_gain"]),
            "steering_ppl_gain_pct": float(res["steering_ppl_gain_pct"]),
        }
        rows.append(row)
        print(
            f"  RankAcc(rand)={row['rank_acc_rand_pct']:.2f}% [{row['rank_acc_rand_ci_lo']:.2f}%, {row['rank_acc_rand_ci_hi']:.2f}%] | "
            f"RankAcc(hard)={row['rank_acc_hard_pct']:.2f}% | dE={row['energy_drop_dE']:.4f} | "
            f"PPL(K=0)={row['ppl_k0']:.2f} -> PPL(K=1)={row['ppl_k1']:.2f} (gain={row['steering_ppl_gain_pct']:+.2f}%)"
        )
        if mode is not None:
            del m_eval
            gc.collect()
            torch.cuda.empty_cache()

    receipt = await table.write(rows, mode="patch", row_ids=[r["variant"] for r in rows])
    await table.flush()
    with open("artifacts/openebfm_triad_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("Recorded openebfm-triad-eval receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
