#!/usr/bin/env python3
"""Generate required artifacts for QAT training."""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load qualia_compat first
import qualia_compat

import torch
from transformers import AutoTokenizer
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    load_layer_from_safetensors,
    compute_rope_cos_sin,
)

def build_calib_and_eval_tokens(
    tok, n_calib_seqs=128, calib_seq_len=512, n_eval_seqs=32, eval_seq_len=256
):
    """Build calibration and evaluation tokens from WikiText-2."""
    from datasets import load_dataset
    import torch
    
    print("Loading WikiText-2...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(ds["text"])
    
    # Tokenize
    enc = tok(text, return_tensors="pt", truncation=False)
    all_ids = enc.input_ids[0]
    
    # Split: first part for calibration, last part for eval
    total_len = all_ids.numel()
    eval_tokens_count = n_eval_seqs * eval_seq_len
    calib_ids = all_ids[:-eval_tokens_count]
    eval_ids = all_ids[-eval_tokens_count:]
    
    # Reshape
    calib_tokens = calib_ids[:n_calib_seqs * calib_seq_len].view(n_calib_seqs, calib_seq_len)
    eval_tokens = eval_ids.view(n_eval_seqs, eval_seq_len)
    
    # Also create validation set (middle)
    val_start = max(0, calib_ids.numel() - n_eval_seqs * eval_seq_len - n_calib_seqs * calib_seq_len)
    val_ids = calib_ids[val_start:val_start + n_eval_seqs * eval_seq_len]
    if val_ids.numel() < n_eval_seqs * eval_seq_len:
        # Pad from eval_ids
        val_ids = torch.cat([val_ids, eval_ids[:n_eval_seqs * eval_seq_len - val_ids.numel()]])
    val_tokens = val_ids.view(n_eval_seqs, eval_seq_len)
    
    print(f"Calib: {tuple(calib_tokens.shape)}, Val: {tuple(val_tokens.shape)}, Eval: {tuple(eval_tokens.shape)}")
    return calib_tokens, val_tokens, eval_tokens

async def main():
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)
    
    # 1. Generate expanded calibration tokens (128x512)
    print("Generating expanded calibration tokens...")
    calib_tokens, val_tokens, eval_tokens = build_calib_and_eval_tokens(
        tok, n_calib_seqs=128, calib_seq_len=512, n_eval_seqs=16, eval_seq_len=256
    )
    
    # Save expanded tokens
    torch.save({
        "calib_tokens": calib_tokens,      # 128 x 512
        "val_tokens": val_tokens,          # 16 x 256
        "eval_tokens": eval_tokens,        # 32 x 256 (from baseline)
    }, "artifacts/tokens_calib_v2_expanded.pt")
    print("Saved tokens_calib_v2_expanded.pt")
    
    # 2. Generate BF16 hidden states for training (disjoint from PTQ)
    print("Generating BF16 teacher hidden states...")
    
    # Use second half of calib (64 seqs) for QAT training
    train_tokens = torch.cat([calib_tokens[64:96, :256], calib_tokens[96:128, :256]], dim=0)
    print(f"Train tokens: {tuple(train_tokens.shape)}")
    
    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        from src.voltron_eval_engine import compute_eval_hidden_streaming
        
        h_teacher_train, _, _ = compute_eval_hidden_streaming(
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
    
    torch.save(h_teacher_train, "artifacts/bf16_qat_train_hfinal.pt")
    print(f"Saved bf16_qat_train_hfinal.pt: {tuple(h_teacher_train.shape)}")
    
    # 3. Generate BF16 validation hidden states
    print("Generating BF16 validation hidden states...")
    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        from src.voltron_eval_engine import compute_eval_hidden_streaming
        
        h_val_bf16, _, _ = compute_eval_hidden_streaming(
            val_tokens,
            cfg,
            sf_path,
            layer_provider=lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
            device=device,
            dtype=torch.bfloat16,
            batch_size=4,
            desc="BF16 Val",
        )
    finally:
        sf_reader.close()
    
    torch.save(h_val_bf16, "artifacts/bf16_val_hfinal.pt")
    print(f"Saved bf16_val_hfinal.pt: {tuple(h_val_bf16.shape)}")
    
    # 4. Generate BF16 eval hidden states (from baseline tokens)
    print("Generating BF16 eval hidden states...")
    # Load baseline eval tokens
    tok_pack = torch.load("artifacts/tokens_calib_eval.pt", weights_only=True)
    eval_tokens_baseline = tok_pack["eval_tokens"]
    
    sf_reader = NoMmapSafetensorsReader(sf_path)
    try:
        from src.voltron_eval_engine import compute_eval_hidden_streaming
        
        h_eval_bf16, _, _ = compute_eval_hidden_streaming(
            eval_tokens_baseline,
            cfg,
            sf_path,
            layer_provider=lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
            device=device,
            dtype=torch.bfloat16,
            batch_size=4,
            desc="BF16 Eval",
        )
    finally:
        sf_reader.close()
    
    torch.save(h_eval_bf16, "artifacts/bf16_eval_hfinal.pt")
    print(f"Saved bf16_eval_hfinal.pt: {tuple(h_eval_bf16.shape)}")
    
    print("\n✅ All artifacts generated!")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())