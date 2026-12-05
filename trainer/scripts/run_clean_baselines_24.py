"""Task T-d3b452fbd585: Clean Voltron 1.1 Mini baselines (BF16 3.98 GB, IQ4_XS 1.15 GB, prior M5)
on held-out WikiText-2 test + expanded 24-task verifiable suite + expanded disjoint calib/val splits.
"""
from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.abspath("."))

import qualia
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.eval_suite import (
    build_calib_val_eval_tokens_v2,
    get_expanded_capability_tasks,
)
from src.voltron_eval_engine import (
    HybridResidentRunner,
    compute_eval_hidden_streaming,
    evaluate_ppl_kl_from_hidden,
    run_capability_benchmark,
)
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3Layer,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    load_layer_from_safetensors,
)

IQ4_XS_GGUF = r"C:\Users\Taiwue\AppData\Roaming\Atomic Chat\data\llamacpp\models\mradermacher\voltron-1_1-mini_IQ4_XS\model.gguf"
LLAMA_SERVER_EXE = r"C:\Users\Taiwue\AppData\Roaming\Atomic Chat\data\llamacpp-upstream\backends\b12887\win-cuda-13.5-x64\build\bin\llama-server.exe"


def _rebuild_packed_layers(ckpt_path: str, cfg: Lfm3MinimalConfig, sf_path: str, dtype: torch.dtype) -> list[Lfm3Layer]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_all = blob["state_dict"]
    layers: list[Lfm3Layer] = []
    for lidx in range(cfg.num_hidden_layers):
        layer = Lfm3Layer(cfg, lidx).to(dtype)
        lsd = sd_all[f"layers.{lidx}"]
        for pname, mod in layer.linear_submodules():
            prefix = pname + "."
            q1_p = lsd[prefix + "q1_packed_T"]
            alpha_p = lsd[prefix + "alpha_T"]
            in_dim = q1_p.shape[0] * 4
            out_dim = q1_p.shape[1]
            n_groups = alpha_p.shape[0]
            group_size = in_dim // n_groups
            hblk = 0 if pname == "self_attn.o_proj" else 512
            dummy_q = torch.zeros(out_dim, in_dim, dtype=torch.int8)
            dummy_a = torch.ones(out_dim, n_groups, dtype=torch.float32)
            bt = BalancedTernary2TritLinear(dummy_q, dummy_q, dummy_a, group_size=group_size, hadamard_block=hblk)
            layer.set_submodule_by_name(pname, bt)
        layer.load_state_dict(lsd, strict=True)
        layers.append(layer)
    return layers


def _summarize_24(records: list[dict], extra_meta: dict | None = None) -> dict:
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
    if extra_meta:
        out.update(extra_meta)
    return out


def eval_gguf_24_tasks(gguf_path: str, tokenizer, tasks, port: int = 18089) -> dict:
    """Evaluate a local GGUF model on the exact 24-task verifiable suite via llama-server (temp=0)."""
    cmd = [
        LLAMA_SERVER_EXE,
        "-m",
        gguf_path,
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "-ngl",
        "99",
        "-c",
        "2048",
        "--temp",
        "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait until /health returns 200
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server failed to become healthy within 45s")

        records = []
        total_toks = 0
        t0 = time.perf_counter()
        for task in tqdm(tasks, desc="IQ4_XS 24-tasks", leave=False):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": task.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            payload = json.dumps(
                {
                    "prompt": prompt,
                    "n_predict": task.max_new_tokens,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                    "stop": ["<|im_end|>"],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/completion",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("content", "")).strip()
            ntok = int(data.get("tokens_predicted", len(text.split())))
            total_toks += ntok
            passed = bool(task.checker(text))
            records.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "passed": passed,
                    "n_tokens": ntok,
                    "output": text,
                }
            )
        elapsed = time.perf_counter() - t0
        return _summarize_24(
            records,
            {
                "gen_elapsed_s": elapsed,
                "total_gen_tokens": total_toks,
                "gen_tok_per_s": total_toks / max(elapsed, 1e-6),
                "file_size_gb": os.path.getsize(gguf_path) / 1e9,
            },
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


async def main():
    os.makedirs("artifacts", exist_ok=True)
    device = torch.device("cuda")
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    # 1. Build expanded disjoint calib (128x512), val (16x256), and canonical eval (32x256)
    tok_v2_path = "artifacts/tokens_calib_v2_expanded.pt"
    if os.path.exists(tok_v2_path):
        tp = torch.load(tok_v2_path, weights_only=True)
        calib_tokens, val_tokens, eval_tokens = tp["calib_tokens"], tp["val_tokens"], tp["eval_tokens"]
    else:
        calib_tokens, val_tokens, eval_tokens = build_calib_val_eval_tokens_v2(
            tok, n_calib_seqs=128, calib_seq_len=512, n_val_seqs=16, val_seq_len=256
        )
        # Verify exact match with canonical eval_tokens
        old_eval = torch.load("artifacts/tokens_calib_eval.pt", weights_only=True)["eval_tokens"]
        assert torch.equal(eval_tokens, old_eval), "eval_tokens mismatch vs canonical held-out set!"
        torch.save(
            {"calib_tokens": calib_tokens, "val_tokens": val_tokens, "eval_tokens": eval_tokens},
            tok_v2_path,
        )
    print(f"Splits ready: calib={tuple(calib_tokens.shape)} ({calib_tokens.numel():,} toks), "
          f"val={tuple(val_tokens.shape)} ({val_tokens.numel():,} toks), "
          f"eval={tuple(eval_tokens.shape)} ({eval_tokens.numel():,} toks)")

    # 2. Cache BF16 hidden states on val_tokens for leak-free validation KL/PPL
    val_bf16_path = "artifacts/bf16_val_hfinal.pt"
    if os.path.exists(val_bf16_path):
        h_val_bf16 = torch.load(val_bf16_path, weights_only=True)
    else:
        sf_reader = NoMmapSafetensorsReader(sf_path)
        try:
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
        torch.save(h_val_bf16, val_bf16_path)

    val_ppl_bf16 = evaluate_ppl_kl_from_hidden(h_val_bf16, val_tokens, sf_path, cfg, device)
    h_eval_bf16 = torch.load("artifacts/bf16_eval_hfinal.pt", weights_only=True)
    eval_ppl_bf16 = evaluate_ppl_kl_from_hidden(h_eval_bf16, eval_tokens, sf_path, cfg, device)
    print(f"BF16 clean: val PPL={val_ppl_bf16['ppl']:.2f}, held-out test PPL={eval_ppl_bf16['ppl']:.2f}")

    tasks24 = get_expanded_capability_tasks()

    # 3. Clean BF16 24-task baseline (reuse exact 16 original results + evaluate the 8 new tasks)
    with open("artifacts/baseline_bf16_results.json", "r", encoding="utf-8") as f:
        bf16_orig = json.load(f)
    bf16_orig16_details = bf16_orig["capabilities"]["details"]
    assert len(bf16_orig16_details) == 16

    bf16_24_cache = "artifacts/baseline_bf16_24tasks.json"
    if os.path.exists(bf16_24_cache):
        with open(bf16_24_cache, "r", encoding="utf-8") as f:
            bf16_24 = json.load(f)
    else:
        print("\n--- Running 8 new verifiable tasks on Clean BF16 (hybrid streaming) ---")
        sf_reader = NoMmapSafetensorsReader(sf_path)
        try:
            bf16_layers = [
                load_layer_from_safetensors(sf_reader, cfg, idx, torch.device("cpu"), torch.bfloat16)
                for idx in range(cfg.num_hidden_layers)
            ]
        finally:
            sf_reader.close()
        runner = HybridResidentRunner(
            cfg, sf_path, bf16_layers, gpu_layer_count=16, lm_head_on_gpu=False, device=device, dtype=torch.bfloat16
        )
        extra8_res = run_capability_benchmark(runner, tok, tasks=tasks24[16:], desc="BF16 extra-8")
        runner.cleanup()
        del bf16_layers
        gc.collect()
        torch.cuda.empty_cache()

        all24_bf16 = bf16_orig16_details + extra8_res["details"]
        bf16_24 = _summarize_24(
            all24_bf16,
            {
                "ppl_test": eval_ppl_bf16["ppl"],
                "ppl_val": val_ppl_bf16["ppl"],
                "kl_test": 0.0,
                "top1_test_pct": 100.0,
                "gen_mj_per_tok": bf16_orig["capabilities"]["gen_mj_per_tok"],
                "gen_tok_per_s": bf16_orig["capabilities"]["gen_tok_per_s"],
                "file_size_gb": os.path.getsize(sf_path) / 1e9,
            },
        )
        with open(bf16_24_cache, "w", encoding="utf-8") as f:
            json.dump(bf16_24, f, indent=2)
    print(f"BF16 clean 24-task: {bf16_24['n_passed_24']}/24 ({bf16_24['cap24_total_pct']:.1f}%) | "
          f"16-orig: {bf16_24['n_passed_16']}/16 | math={bf16_24['cap24_math_pct']:.1f}% code={bf16_24['cap24_code_pct']:.1f}%")

    # 4. Prior M5 (balanced 2-trit + H512 + symmetric GPTQ) on all 24 tasks
    print("\n--- Evaluating prior M5 (H512 symmetric GPTQ) on all 24 tasks + val PPL ---")
    m5_layers = _rebuild_packed_layers("artifacts/voltron_balanced_2trit_packed.pt", cfg, sf_path, torch.bfloat16)
    h_val_m5, _, _ = compute_eval_hidden_streaming(
        val_tokens, cfg, sf_path, layer_provider=lambda idx, dev: m5_layers[idx].to(dev), device=device, desc="M5 Val"
    )
    m5_val_ppl = evaluate_ppl_kl_from_hidden(h_val_m5, val_tokens, sf_path, cfg, device, ref_h_final_cpu=h_val_bf16)
    for lyr in m5_layers:
        lyr.to("cpu")
    torch.cuda.empty_cache()

    runner_m5 = HybridResidentRunner(
        cfg, sf_path, m5_layers, gpu_layer_count=24, lm_head_on_gpu=True, device=device, dtype=torch.bfloat16
    )
    m5_cap24_raw = run_capability_benchmark(runner_m5, tok, tasks=tasks24, desc="M5 24-tasks")
    runner_m5.cleanup()
    del m5_layers
    gc.collect()
    torch.cuda.empty_cache()

    with open("artifacts/res_M5_rot512_balanced_2trit_g128.json", "r", encoding="utf-8") as f:
        m5_orig = json.load(f)
    m5_24 = _summarize_24(
        m5_cap24_raw["details"],
        {
            "ppl_test": m5_orig["ppl"]["ppl"],
            "ppl_val": m5_val_ppl["ppl"],
            "kl_test": m5_orig["ppl"]["kl_vs_bf16"],
            "kl_val": m5_val_ppl["kl_vs_bf16"],
            "top1_test_pct": m5_orig["ppl"]["top1_agree_pct"],
            "gen_mj_per_tok": m5_cap24_raw["gen_mj_per_tok"],
            "gen_tok_per_s": m5_cap24_raw["gen_tok_per_s"],
            "file_size_gb": os.path.getsize("artifacts/voltron_balanced_2trit_packed.pt") / 1e9,
        },
    )
    with open("artifacts/baseline_m5_24tasks.json", "w", encoding="utf-8") as f:
        json.dump(m5_24, f, indent=2)
    print(f"Prior M5 24-task: {m5_24['n_passed_24']}/24 ({m5_24['cap24_total_pct']:.1f}%) | "
          f"16-orig: {m5_24['n_passed_16']}/16 | test PPL={m5_24['ppl_test']:.2f} val PPL={m5_24['ppl_val']:.2f} KL={m5_24['kl_test']:.3f}")

    # 5. Clean IQ4_XS (1.15 GB GGUF reference) on all 24 tasks via llama-server
    print("\n--- Evaluating local IQ4_XS (1.15 GB GGUF reference) on all 24 tasks ---")
    iq4_24 = eval_gguf_24_tasks(IQ4_XS_GGUF, tok, tasks24, port=18089)
    with open("artifacts/baseline_iq4xs_24tasks.json", "w", encoding="utf-8") as f:
        json.dump(iq4_24, f, indent=2)
    print(f"IQ4_XS (1.15 GB) 24-task: {iq4_24['n_passed_24']}/24 ({iq4_24['cap24_total_pct']:.1f}%) | "
          f"16-orig: {iq4_24['n_passed_16']}/16 | math={iq4_24['cap24_math_pct']:.1f}% code={iq4_24['cap24_code_pct']:.1f}% | {iq4_24['gen_tok_per_s']:.1f} tok/s")

    # Diff per-task regressions vs BF16
    bf16_pass = {r["task_id"]: r["passed"] for r in bf16_24["details"]}
    for label, res in [("Prior M5", m5_24), ("IQ4_XS 1.15GB", iq4_24)]:
        lost = [r["task_id"] for r in res["details"] if bf16_pass[r["task_id"]] and not r["passed"]]
        gained = [r["task_id"] for r in res["details"] if (not bf16_pass[r["task_id"]]) and r["passed"]]
        print(f"  {label} vs BF16: lost={lost}, gained={gained}")

    # 6. Record into shared runtime table
    tbl = qualia.table("voltron-clean-v2-campaign")
    rows = [
        {
            "method": "BF16_clean_3.98GB",
            "stage": "baseline",
            "trits": 0,
            "ppl_test": float(bf16_24["ppl_test"]),
            "ppl_val": float(bf16_24["ppl_val"]),
            "kl_test": 0.0,
            "top1_test_pct": 100.0,
            "n_passed_24": int(bf16_24["n_passed_24"]),
            "cap24_pct": float(bf16_24["cap24_total_pct"]),
            "cap16_pct": float(bf16_24["cap16_total_pct"]),
            "cap24_math_pct": float(bf16_24["cap24_math_pct"]),
            "cap24_code_pct": float(bf16_24["cap24_code_pct"]),
            "gen_mj_per_tok": float(bf16_24["gen_mj_per_tok"]),
            "gen_tok_per_s": float(bf16_24["gen_tok_per_s"]),
            "size_gb": float(bf16_24["file_size_gb"]),
        },
        {
            "method": "IQ4_XS_clean_1.15GB",
            "stage": "baseline",
            "trits": 0,
            "ppl_test": float("nan"),
            "ppl_val": float("nan"),
            "kl_test": float("nan"),
            "top1_test_pct": float("nan"),
            "n_passed_24": int(iq4_24["n_passed_24"]),
            "cap24_pct": float(iq4_24["cap24_total_pct"]),
            "cap16_pct": float(iq4_24["cap16_total_pct"]),
            "cap24_math_pct": float(iq4_24["cap24_math_pct"]),
            "cap24_code_pct": float(iq4_24["cap24_code_pct"]),
            "gen_mj_per_tok": float("nan"),
            "gen_tok_per_s": float(iq4_24["gen_tok_per_s"]),
            "size_gb": float(iq4_24["file_size_gb"]),
        },
        {
            "method": "M5_prior_2trit_H512_GPTQ",
            "stage": "ptq_prior",
            "trits": 2,
            "ppl_test": float(m5_24["ppl_test"]),
            "ppl_val": float(m5_24["ppl_val"]),
            "kl_test": float(m5_24["kl_test"]),
            "top1_test_pct": float(m5_24["top1_test_pct"]),
            "n_passed_24": int(m5_24["n_passed_24"]),
            "cap24_pct": float(m5_24["cap24_total_pct"]),
            "cap16_pct": float(m5_24["cap16_total_pct"]),
            "cap24_math_pct": float(m5_24["cap24_math_pct"]),
            "cap24_code_pct": float(m5_24["cap24_code_pct"]),
            "gen_mj_per_tok": float(m5_24["gen_mj_per_tok"]),
            "gen_tok_per_s": float(m5_24["gen_tok_per_s"]),
            "size_gb": float(m5_24["file_size_gb"]),
        },
    ]
    rec = await tbl.write(
        rows,
        row_ids=["BF16_clean_3.98GB", "IQ4_XS_clean_1.15GB", "M5_prior_2trit_H512_GPTQ"],
    )
    print("\nRecorded baseline table:", rec)


if __name__ == "__main__":
    asyncio.run(main())
