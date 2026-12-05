"""Task T-d67202a9d028: Voltron 1.1 Mini BF16 Baseline + Full 11-Layer Gate C1a (SpinQuant R2)."""
from __future__ import annotations

import asyncio
import gc
import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from src.eval_suite import build_calib_and_eval_tokens
from src.rotations_ternary import absorb_r2_into_lfm3_attention, random_haar_orthogonal
from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
)


async def main():
    os.makedirs("artifacts", exist_ok=True)
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    # 1. Reuse saved disjoint calibration & held-out WikiText-2 test tokens if present
    if os.path.exists("artifacts/tokens_calib_eval.pt"):
        tok_pack = torch.load("artifacts/tokens_calib_eval.pt", weights_only=True)
        calib_tokens, eval_tokens = tok_pack["calib_tokens"], tok_pack["eval_tokens"]
    else:
        print("Preparing disjoint calibration and held-out WikiText-2 test sets...")
        calib_tokens, eval_tokens = build_calib_and_eval_tokens(
            tok, n_calib_seqs=48, calib_seq_len=256, n_eval_seqs=32, eval_seq_len=256
        )
        torch.save({"calib_tokens": calib_tokens, "eval_tokens": eval_tokens}, "artifacts/tokens_calib_eval.pt")
    print(f"Calib tokens: {tuple(calib_tokens.shape)}, Held-out WikiText-2 test tokens: {tuple(eval_tokens.shape)}")

    # 2. Gate C1a already verified and recorded (C-0435badd041c: 1.788e-6) if h_final already exists
    gate_c1a_r2_max_diff = 1.7881393432617188e-06
    if not os.path.exists("artifacts/bf16_eval_hfinal.pt"):
        print("\n--- Gate C1a: SpinQuant R2 exact absorption across all 11 attention layers ---")
        torch.manual_seed(42)
        x_probe = torch.randn(1, 32, cfg.hidden_size, device=device, dtype=torch.float32) * 0.1
        pos_probe = torch.arange(32, device=device).unsqueeze(0)
        rope_probe = {
            lt: compute_rope_cos_sin(cfg, lt, pos_probe, device, torch.float32)
            for lt in ("full_attention", "sliding_attention")
        }
        r2_diffs = []
        with NoMmapSafetensorsReader(sf_path) as sf:
            for lidx in range(cfg.num_hidden_layers):
                if cfg.layer_types[lidx] == "conv":
                    continue
                layer = load_layer_from_safetensors(sf, cfg, lidx, device=device, dtype=torch.float32)
                with torch.no_grad():
                    y0 = layer(x_probe, rope_cache=rope_probe)
                R2 = random_haar_orthogonal(cfg.head_dim, device=device, seed=1000 + lidx, n_blocks=cfg.num_key_value_heads)
                wv_new, wo_new = absorb_r2_into_lfm3_attention(
                    layer.self_attn.v_proj.weight.data,
                    layer.self_attn.o_proj.weight.data,
                    R2,
                    num_heads=cfg.num_attention_heads,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                )
                layer.self_attn.v_proj.weight.data.copy_(wv_new)
                layer.self_attn.o_proj.weight.data.copy_(wo_new)
                with torch.no_grad():
                    y1 = layer(x_probe, rope_cache=rope_probe)
                dmax = float((y0 - y1).abs().max().item())
                r2_diffs.append(dmax)
                print(f"  Layer {lidx:2d} ({cfg.layer_types[lidx]:17s}): max_abs_diff = {dmax:.3e}")
                del layer, y0, y1
                torch.cuda.empty_cache()

        gate_c1a_r2_max_diff = max(r2_diffs)
        print(f"Gate C1a worst-case across 11 attention layers: {gate_c1a_r2_max_diff:.3e}")
        r_c1a = await qualia.add_evidence(
            "gate_c1a_r2_max_diff",
            description="Max abs output diff in FP32 across all 11 LFM3 attention layers after exact SpinQuant R2 (v_proj <-> o_proj) head-group absorption",
        )
        print("Recorded gate_c1a_r2_max_diff:", r_c1a)

    # 3. Held-out WikiText-2 PPL & reference final hidden states (streaming layer-by-layer)
    print("\n--- Evaluating BF16 Baseline on Held-Out WikiText-2 Test ---")
    if os.path.exists("artifacts/bf16_eval_hfinal.pt"):
        h_final_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)
        prefill_s, prefill_j = 0.0, 0.0
        print("Loaded cached artifacts/bf16_eval_hfinal.pt")
    else:
        sf_reader = NoMmapSafetensorsReader(sf_path)
        try:
            h_final_bf16, prefill_s, prefill_j = compute_eval_hidden_streaming(
                eval_tokens,
                cfg,
                sf_path,
                layer_provider=lambda idx, dev: load_layer_from_safetensors(sf_reader, cfg, idx, dev, torch.bfloat16),
                device=device,
                dtype=torch.bfloat16,
                batch_size=4,
                desc="BF16 WikiText2",
            )
        finally:
            sf_reader.close()
        torch.save(h_final_bf16, "artifacts/bf16_eval_hfinal.pt")
    ppl_res = evaluate_ppl_kl_from_hidden(h_final_bf16, eval_tokens, sf_path, cfg, device=device, ref_h_final_cpu=None)
    print(f"BF16 Held-Out WikiText-2 PPL = {ppl_res['ppl']:.4f} (NLL={ppl_res['nll']:.4f}), prefill={prefill_s:.2f}s, energy={prefill_j:.2f}J")

    # 4. Run 16-task capability benchmark in BF16 (hybrid resident: 14 layers on RTX 3050 + 10 streamed from RAM)
    print("\n--- Running 16-task verifiable capability benchmark (BF16) ---")
    layers_bf16 = []
    layers_bytes = 0
    with NoMmapSafetensorsReader(sf_path) as sf:
        for idx in tqdm(range(cfg.num_hidden_layers), desc="Load BF16 layers", leave=False):
            lyr = load_layer_from_safetensors(sf, cfg, idx, torch.device("cpu"), torch.bfloat16)
            layers_bytes += sum(p.numel() * p.element_size() for p in lyr.parameters())
            layers_bf16.append(lyr)

    runner = HybridResidentRunner(
        cfg=cfg,
        sf_path=sf_path,
        layers=layers_bf16,
        gpu_layer_count=14,
        lm_head_on_gpu=False,
        device=device,
        dtype=torch.bfloat16,
    )
    cap_res = run_capability_benchmark(runner, tok, desc="BF16 16-tasks")
    runner.cleanup()
    del layers_bf16
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"BF16 Capabilities: {cap_res['n_passed']}/{cap_res['n_total']} ({cap_res['cap_total_pct']:.1f}%) "
        f"[Math={cap_res['cap_math_pct']:.1f}%, Code={cap_res['cap_code_pct']:.1f}%, Logic/Fmt={cap_res['cap_logic_fmt_pct']:.1f}%]"
    )
    print(
        f"BF16 Generation: {cap_res['gen_tok_per_s']:.2f} tok/s, {cap_res['gen_mj_per_tok']:.1f} mJ/tok, "
        f"mean_W={cap_res['gen_mean_power_w']:.1f}W, peak_vram={cap_res['peak_vram_mb']:.1f}MB"
    )
    for d in cap_res["details"]:
        status_str = "PASS" if d["passed"] else "FAIL"
        preview = d["output"].replace("\n", " ")[:100]
        print(f"  [{status_str}] {d['task_id']:18s}: {preview}")

    with open("artifacts/baseline_bf16_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "gate_c1a_r2_max_diff": gate_c1a_r2_max_diff,
                "ppl": ppl_res,
                "prefill_s": prefill_s,
                "prefill_j": prefill_j,
                "layers_vram_mb": layers_bytes / (1024 ** 2),
                "capabilities": cap_res,
            },
            f,
            indent=2,
        )

    # 5. Record canonical baseline row in shared comparison table
    table = qualia.table(
        "voltron-ternary-eval",
        title="Voltron 1.1 Mini BF16 vs ternary quantization benchmark",
    )
    row = {
        "method": "bf16_baseline",
        "strict_ternary": False,
        "uses_rotation_phi": False,
        "effective_bpw_layers": 16.0,
        "layers_vram_mb": float(layers_bytes / (1024 ** 2)),
        "wikitext2_ppl": float(ppl_res["ppl"]),
        "kl_vs_bf16": 0.0,
        "top1_agree_pct": 100.0,
        "cap_total_pct": float(cap_res["cap_total_pct"]),
        "cap_math_pct": float(cap_res["cap_math_pct"]),
        "cap_code_pct": float(cap_res["cap_code_pct"]),
        "cap_logic_fmt_pct": float(cap_res["cap_logic_fmt_pct"]),
        "gen_tok_per_s": float(cap_res["gen_tok_per_s"]),
        "gen_mj_per_tok": float(cap_res["gen_mj_per_tok"]),
        "peak_vram_mb": float(cap_res["peak_vram_mb"]),
    }
    receipt = await table.write([row], row_ids=["bf16_baseline"])
    await table.flush()
    print("Recorded table receipt:", receipt)


if __name__ == "__main__":
    asyncio.run(main())
