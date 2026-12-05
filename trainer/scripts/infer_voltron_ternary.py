"""Standalone inference CLI for the quantized Voltron 1.1 Mini Balanced-Ternary 2-Trit checkpoint.

Runs 100% resident on RTX 3050 (4 GB VRAM, ~1.36 GB allocated) using multiplication-free
T-MAC LUT GEMV on strict balanced trits q1, q2 in {-1, 0, +1} with H_512 + SpinQuant R2=H_128.

Usage:
    python scripts/infer_voltron_ternary.py "Solve 5x - 14 = 3x + 22"
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import torch
from transformers import AutoTokenizer

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.voltron_eval_engine import HybridResidentRunner
from src.voltron_model import VOLTRON_SNAP_DEFAULT, Lfm3Layer, Lfm3MinimalConfig


def load_packed_balanced_voltron(ckpt_path: str, cfg: Lfm3MinimalConfig, sf_path: str, device: torch.device) -> HybridResidentRunner:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_all = blob["state_dict"]
    layers: list[Lfm3Layer] = []
    for lidx in range(cfg.num_hidden_layers):
        layer = Lfm3Layer(cfg, lidx).to(torch.bfloat16)
        lsd = sd_all[f"layers.{lidx}"]
        # Reconstruct BalancedTernary2TritLinear placeholders matching saved buffers
        for pname, mod in layer.linear_submodules():
            prefix = pname + "."
            q1_p = lsd[prefix + "q1_packed_T"]
            alpha_p = lsd[prefix + "alpha_T"]
            in_dim = q1_p.shape[0] * 4
            out_dim = q1_p.shape[1]
            n_groups = alpha_p.shape[0]
            group_size = in_dim // n_groups
            # R2=H_128 absorbed into o_proj -> o_proj online hadamard is 0; all others H_512
            hblk = 0 if pname == "self_attn.o_proj" else 512
            dummy_q = torch.zeros(out_dim, in_dim, dtype=torch.int8)
            dummy_a = torch.ones(out_dim, n_groups, dtype=torch.float32)
            bt = BalancedTernary2TritLinear(dummy_q, dummy_q, dummy_a, group_size=group_size, hadamard_block=hblk)
            layer.set_submodule_by_name(pname, bt)
        layer.load_state_dict(lsd, strict=True)
        layers.append(layer)

    return HybridResidentRunner(
        cfg=cfg,
        sf_path=sf_path,
        layers=layers,
        gpu_layer_count=cfg.num_hidden_layers,
        lm_head_on_gpu=True,
        device=device,
        dtype=torch.bfloat16,
    )


def main():
    prompt_user = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Write a Python function to check if a number is prime."
    ckpt = "artifacts/voltron_balanced_2trit_packed.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    t0 = time.perf_counter()
    runner = load_packed_balanced_voltron(ckpt, cfg, sf_path, device)
    print(f"Loaded Balanced-Ternary Voltron 1.1 Mini in {time.perf_counter()-t0:.2f}s (VRAM: {torch.cuda.memory_allocated()/1e6:.0f} MB)")

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": prompt_user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    eos_ids = {cfg.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    t1 = time.perf_counter()
    gen_ids, n_tok = runner.generate_greedy(ids, max_new_tokens=160, eos_token_ids=eos_ids)
    dt = time.perf_counter() - t1
    clean = [t for t in gen_ids if t not in eos_ids]
    print(f"\n--- Response ({n_tok} tokens in {dt:.2f}s = {n_tok/dt:.2f} tok/s) ---")
    print(tok.decode(clean, skip_special_tokens=True).strip())
    runner.cleanup()


if __name__ == "__main__":
    main()
