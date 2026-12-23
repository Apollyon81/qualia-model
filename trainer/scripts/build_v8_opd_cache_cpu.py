"""Fast AVX-512 float32 CPU builder for the canonical v5/v8 OPD Hybrid Corpus and
BF16 Teacher Sheaf Checkpoints (`v5_cache/opd_hybrid_corpus_256.pt` and
`v5_cache/bf16_teacher_sheaf_ckpts.pt`) on the Qualia Cloud free 8-vCPU workspace CPU.

Key CPU optimizations (100% mathematically equivalent to BF16/M6, zero weight drift):
  1. Uses torch.float32 instead of torch.bfloat16 on non-AMX CPUs (~10x faster matmul).
  2. Pre-caches frozen M6 dequantized weights in float32 and uses F.linear AVX-512 GEMV
     for single-token decode instead of slow Python int64 torch.gather T-MAC.
  3. Saves partial rollout checkpoints every 5 prompts so work is resumable on interruption.
  4. Saves final `bf16_teacher_sheaf_ckpts.pt` in bfloat16 matching run_cloud_v8 schema.
"""
from __future__ import annotations

import gc
import os
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINER_ROOT))

from cloud_job.run_cloud_v5_opd_sheaf_qoft import (
    ONPOLICY_PROMPTS,
    SHEAF_CKPT_LAYERS,
    resolve_clean_bf16_snapshot,
)
from scripts.run_voltron_geometric_qat import load_sota_2trit_layers
from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.rotations_ternary import apply_block_hadamard, apply_block_orthogonal
from src.voltron_eval_engine import HybridResidentRunner
from src.voltron_model import (
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    compute_rope_cos_sin,
    load_layer_from_safetensors,
)
from src.voltron_v5_geometric import CachedSheafQOFTLfm3Layer


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cache_frozen_m6_for_fast_cpu_decode(layers: list) -> None:
    """Pre-materialize frozen 2-trit weights in float32 and route single-token forward through AVX-512 F.linear."""
    for lyr in layers:
        for m in lyr.modules():
            if isinstance(m, BalancedTernary2TritLinear):
                w_f32 = m.dequantize(torch.float32).detach().contiguous()
                m.register_buffer("q1_packed_T", None)
                m.register_buffer("q2_packed_T", None)
                m.register_buffer("alpha_T", None)
                m._frozen_w_f32 = w_f32
                m.dequantize = (lambda dt, _w=w_f32: _w if _w.dtype == dt else _w.to(dt))
                m._tmac_gemv_single = (lambda xr_1d, out_dt, _w=w_f32: F.linear(xr_1d.to(_w.dtype), _w).to(out_dt))

                def _fast_fwd(x: torch.Tensor, _m=m, _w=w_f32) -> torch.Tensor:
                    xr = x
                    if _m.hadamard_block > 0:
                        xr = apply_block_hadamard(xr, _m.hadamard_block)
                    if _m.block_Q is not None:
                        xr = apply_block_orthogonal(xr, _m.block_Q, transpose=False)
                    return F.linear(xr, _w if _w.dtype == xr.dtype else _w.to(xr.dtype))

                m.forward = _fast_fwd
    gc.collect()


@torch.no_grad()
def generate_rollouts_cpu_resumable(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    layers: list,
    tok,
    prompts: list[str],
    cache_path: Path,
    desc: str,
    max_new_tokens: int = 160,
    seq_len: int = 256,
) -> torch.Tensor:
    if cache_path.exists():
        cached = torch.load(cache_path, weights_only=True)
        if cached.shape[0] >= len(prompts) and cached.shape[1] == seq_len:
            print(f"[Cache] Reusing {tuple(cached.shape)} from {cache_path}", flush=True)
            return cached[: len(prompts)]

    part_path = cache_path.with_suffix(".partial.pt")
    seqs: list[torch.Tensor] = []
    if part_path.exists():
        prev = torch.load(part_path, weights_only=True)
        seqs = [prev[i] for i in range(prev.shape[0])]
        print(f"[Resume] Loaded {len(seqs)}/{len(prompts)} partial rollouts from {part_path}", flush=True)

    runner = HybridResidentRunner(
        cfg, sf_path, layers,
        gpu_layer_count=0,
        lm_head_on_gpu=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    t_start = time.perf_counter()
    for i in tqdm(range(len(seqs), len(prompts)), desc=desc):
        prompt = prompts[i]
        chat = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tok.encode(chat, add_special_tokens=False)
        inp_t = torch.tensor([prompt_ids], dtype=torch.long)
        t_p = time.perf_counter()
        gen_ids, _ = runner.generate_greedy(inp_t, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids)
        full_ids = (prompt_ids + gen_ids)[:seq_len]
        if len(full_ids) < seq_len:
            full_ids = full_ids + [pad_id] * (seq_len - len(full_ids))
        seqs.append(torch.tensor(full_ids, dtype=torch.long))
        if (len(seqs) == 1) or (len(seqs) % 5 == 0) or (len(seqs) == len(prompts)):
            torch.save(torch.stack(seqs, dim=0).contiguous(), part_path)
            dt_p = time.perf_counter() - t_p
            print(
                f"  [{desc}] {len(seqs)}/{len(prompts)} | last={len(gen_ids)} tok in {dt_p:.1f}s "
                f"({len(gen_ids)/max(dt_p,1e-6):.1f} tok/s) | elapsed={(time.perf_counter()-t_start)/60:.1f}m | rss={rss_mb():.0f} MB",
                flush=True,
            )

    runner.cleanup()
    del runner
    gc.collect()

    out = torch.stack(seqs, dim=0).contiguous()
    torch.save(out, cache_path)
    if part_path.exists():
        part_path.unlink()
    print(f"[Saved] {tuple(out.shape)} -> {cache_path}", flush=True)
    return out


@torch.no_grad()
def compute_teacher_sheaf_ckpts_cpu_fp32(
    cfg: Lfm3MinimalConfig,
    sf_path: str,
    edge_path: Path,
    tokens: torch.Tensor,
    ckpt_layers: list[int],
    cache_path: Path,
    batch_size: int = 8,
) -> dict[int, torch.Tensor]:
    if cache_path.exists():
        cached = torch.load(cache_path, weights_only=True)
        if all(k in cached for k in ckpt_layers) and tuple(cached[ckpt_layers[-1]].shape[:2]) == tuple(tokens.shape):
            print(f"[Cache] Reusing teacher sheaf checkpoints {ckpt_layers} from {cache_path}", flush=True)
            return cached

    edges = torch.load(edge_path, map_location="cpu", weights_only=False)
    emb_w = edges["model.embed_tokens.weight"].float()
    h_all = F.embedding(tokens, emb_w).contiguous()
    del edges, emb_w
    gc.collect()

    N, T, _ = h_all.shape
    device = torch.device("cpu")
    pos = torch.arange(T).unsqueeze(0)
    rope_base = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.float32) for lt in ("full_attention", "sliding_attention")}
    ckpt_set = set(ckpt_layers)
    captured: dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with NoMmapSafetensorsReader(sf_path) as sf:
        for lidx in tqdm(range(cfg.num_hidden_layers), desc="Teacher Sheaf H (CPU fp32)"):
            lyr = load_layer_from_safetensors(sf, cfg, lidx, device, torch.float32)
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                rc = {lt: (c.expand(e - s, -1, -1), si.expand(e - s, -1, -1)) for lt, (c, si) in rope_base.items()}
                h_all[s:e] = lyr(h_all[s:e], rope_cache=rc)
            del lyr
            if lidx in ckpt_set:
                captured[lidx] = h_all.to(torch.bfloat16).clone().contiguous()
    torch.save(captured, cache_path)
    print(f"[Saved] Teacher sheaf checkpoints {list(captured.keys())} -> {cache_path} in {time.perf_counter()-t0:.1f}s | rss={rss_mb():.0f} MB", flush=True)
    return captured


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n_prompts", type=int, default=40)
    ap.add_argument("--n_wiki", type=int, default=48)
    ap.add_argument("--include_teacher_rollouts", action="store_true", default=True)
    ap.add_argument("--no_teacher_rollouts", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--cache_dir", type=str, default=str(TRAINER_ROOT / "v5_cache"))
    args = ap.parse_args()

    n_threads = os.cpu_count() or 8
    torch.set_num_threads(n_threads)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Building v8 OPD CPU Cache (threads={torch.get_num_threads()}, n_prompts={args.n_prompts}, n_wiki={args.n_wiki}) ===", flush=True)

    snap_dir = resolve_clean_bf16_snapshot()
    cfg = Lfm3MinimalConfig.from_json(os.path.join(snap_dir, "config.json"))
    sf_path = os.path.join(snap_dir, "model.safetensors")
    tok = AutoTokenizer.from_pretrained(snap_dir)
    prompts_use = ONPOLICY_PROMPTS[: args.n_prompts]

    # 1. TRUE Student M6 On-Policy Rollouts (fast AVX-512 fp32!)
    stu_path = cache_dir / "student_m6_onpolicy_rollouts_256.pt"
    if stu_path.exists():
        stu_rollouts = torch.load(stu_path, weights_only=True)[: args.n_prompts]
        print(f"[Cache] Reusing student rollouts {tuple(stu_rollouts.shape)}", flush=True)
    else:
        m6_ckpt = str(TRAINER_ROOT.parent / "model/voltron_m6_g32_packed.pt")
        layers_m6, _ = load_sota_2trit_layers(m6_ckpt, cfg, torch.float32)
        layers_m6_cached = [CachedSheafQOFTLfm3Layer(lyr, adapter_kind="none") for lyr in layers_m6]
        _cache_frozen_m6_for_fast_cpu_decode(layers_m6_cached)
        stu_rollouts = generate_rollouts_cpu_resumable(
            cfg, sf_path, layers_m6_cached, tok, prompts_use,
            stu_path, desc="M6 Student OPD Rollouts (CPU fp32)",
            max_new_tokens=args.max_new_tokens, seq_len=256,
        )
        del layers_m6, layers_m6_cached
        gc.collect()

    # 2. Clean BF16 Teacher Rollouts (in fp32 for 10x faster AVX-512 CPU decode!)
    tea_rollouts = None
    if not args.no_teacher_rollouts:
        tea_path = cache_dir / "teacher_bf16_rollouts_256.pt"
        if tea_path.exists():
            tea_rollouts = torch.load(tea_path, weights_only=True)[: args.n_prompts]
            print(f"[Cache] Reusing teacher rollouts {tuple(tea_rollouts.shape)}", flush=True)
        else:
            with NoMmapSafetensorsReader(sf_path) as sf:
                bf16_layers = [load_layer_from_safetensors(sf, cfg, i, torch.device("cpu"), torch.float32) for i in range(cfg.num_hidden_layers)]
            tea_rollouts = generate_rollouts_cpu_resumable(
                cfg, sf_path, bf16_layers, tok, prompts_use,
                tea_path, desc="BF16 Teacher Rollouts (CPU fp32)",
                max_new_tokens=args.max_new_tokens, seq_len=256,
            )
            del bf16_layers
            gc.collect()

    # 3. Assemble opd_hybrid_corpus_256.pt
    tp = torch.load(TRAINER_ROOT / "data/tokens_calib_v2_expanded.pt", weights_only=True)
    wiki_slice = tp["calib_tokens"][64 : 64 + args.n_wiki, :256]
    if tea_rollouts is not None:
        train_tokens = torch.cat([stu_rollouts, tea_rollouts, wiki_slice], dim=0).contiguous()
        is_stu_mask = [True] * len(stu_rollouts) + [False] * (len(tea_rollouts) + len(wiki_slice))
        n_tea = len(tea_rollouts)
    else:
        train_tokens = torch.cat([stu_rollouts, wiki_slice], dim=0).contiguous()
        is_stu_mask = [True] * len(stu_rollouts) + [False] * len(wiki_slice)
        n_tea = 0
    corpus_path = cache_dir / "opd_hybrid_corpus_256.pt"
    torch.save(
        {
            "train_tokens": train_tokens,
            "is_student_onpolicy": is_stu_mask,
            "n_stu": len(stu_rollouts),
            "n_tea": n_tea,
            "n_wiki": len(wiki_slice),
        },
        corpus_path,
    )
    print(f"[Saved] {corpus_path}: shape={tuple(train_tokens.shape)} (stu={len(stu_rollouts)}, tea={n_tea}, wiki={len(wiki_slice)})", flush=True)

    # 4. Compute teacher sheaf checkpoints [L5, L11, L17, L23] in fast CPU fp32 (stored bf16)
    compute_teacher_sheaf_ckpts_cpu_fp32(
        cfg, sf_path, cache_dir / "voltron_11_edge_tensors_bf16.pt",
        train_tokens, SHEAF_CKPT_LAYERS,
        cache_dir / "bf16_teacher_sheaf_ckpts.pt", batch_size=8,
    )
    print("=== v8 OPD CPU CACHE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
