"""Final Controlled Check (~4 min): Direct Pure-KL Cayley SO(64) + HESTIA + Tequila on M6 (L21-23 w3)
WITHOUT prior 12-layer scale adaptation on 16k tokens, testing whether direct geometric QAT on the
gate-approved M6 checkpoint reduces KL/PPL while preserving 100% of M6's 20/24 verifiable score.
"""
from __future__ import annotations

import asyncio
import gc
import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import torch
from transformers import AutoTokenizer

from src.eval_suite import get_expanded_capability_tasks
from src.voltron_model import VOLTRON_SNAP_DEFAULT, Lfm3MinimalConfig
from scripts.run_voltron_geometric_qat import _eval_and_record, load_sota_2trit_layers
from scripts.run_voltron_pure_kl_qat import ensure_balanced_teacher_cache, run_pure_kl_cayley_hestia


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

    name = "QAT_Direct_PureKL_Cayley_HESTIA"
    ckpt_out = "artifacts/voltron_qat_direct_purekl_cayley_hestia_packed.pt"
    layers_m6, _ = load_sota_2trit_layers("artifacts/voltron_m6_g32_packed.pt", cfg, torch.bfloat16)
    layers_out, meta_out = run_pure_kl_cayley_hestia(
        layers_m6, [21, 22, 23], cfg, sf_path, train_5050, h_teacher,
        val_tokens, h_val_bf16, device, epochs=2, lr_w=5e-5, lr_cayley=4e-4
    )
    summary = await _eval_and_record(
        name, "qat_direct_hestia", layers_out, meta_out, cfg, sf_path, tok,
        val_tokens, eval_tokens, h_val_bf16, h_eval_bf16, tasks24, device, ckpt_path=ckpt_out
    )
    lost = [r["task_id"] for r in summary["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
    gained = [r["task_id"] for r in summary["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
    print(f"  [{name}] vs BF16: lost={lost}, gained={gained}", flush=True)
    del layers_m6, layers_out
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    asyncio.run(main())
