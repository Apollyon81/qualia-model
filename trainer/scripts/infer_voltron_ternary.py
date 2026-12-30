"""Standalone inference CLI for Voltron 1.1 Mini Balanced-Ternary 2-Trit (M6 + v8-v11.3 Adapters).

Supports:
  - Frozen M6 2-trit packed checkpoint (model/voltron_m6_g32_packed.pt, reading real hadamard_block
    from checkpoint metadata instead of hardcoding H_512).
  - Compact geometric adapters (model/voltron_v8_a100_champion_24l_adapter.pt or any v11.3 adapter
    with Butterfly/SO frames, PositiveOutputScale, UnitaryPhaseLayerSO2, and HolonomicSU2GaugeLayer).
  - Margin-Gated FP32 lm_head (Du et al. 2026, arXiv:2609.26621v1) eliminating BF16 head argmax flips.
  - Fast --dry_run smoke mode verifying M6-compatible wrapper + adapter load + Margin-Gated FP32 decode.

Usage:
    python trainer/scripts/infer_voltron_ternary.py "Solve 5x - 14 = 3x + 22"
    python trainer/scripts/infer_voltron_ternary.py --dry_run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from scripts.run_voltron_geometric_qat import load_sota_2trit_layers
from src.voltron_eval_engine import HybridResidentRunner
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3Layer,
    Lfm3MinimalConfig,
    compute_rope_cos_sin,
)
from src.voltron_v5_geometric import (
    CachedSheafQOFTLfm3Layer,
    margin_gated_fp32_head_logits,
)


def _load_adapter_into_qoft(
    qoft_layers: list[CachedSheafQOFTLfm3Layer],
    adapters: dict[str, torch.Tensor],
    device: torch.device,
) -> int:
    loaded = 0
    for lidx, ql in enumerate(qoft_layers):
        for name, mod in [
            ("frame_op", ql.frame_op),
            ("frame_ffn", ql.frame_ffn),
            ("frame_w1", ql.frame_w1),
            ("frame_w3", ql.frame_w3),
            ("frame_w2", ql.frame_w2),
            ("out_scale_op", ql.out_scale_op),
            ("out_scale_ffn", ql.out_scale_ffn),
            ("phase_op", ql.phase_op),
            ("phase_ffn", ql.phase_ffn),
            ("holo_op", ql.holo_op),
            ("holo_ffn", ql.holo_ffn),
            ("spin_op", ql.spin_op),
            ("spin_ffn", ql.spin_ffn),
            ("cp2_op", ql.cp2_op),
            ("cp2_ffn", ql.cp2_ffn),
            ("akorn_op", ql.akorn_op),
            ("akorn_ffn", ql.akorn_ffn),
        ]:
            if mod is None:
                continue
            for pname, p in mod.named_parameters():
                key = f"L{lidx}.{name}.{pname}"
                if key in adapters and adapters[key].shape == p.shape:
                    p.data.copy_(adapters[key].to(device=device, dtype=p.dtype))
                    loaded += 1
    return loaded


def wrap_layers_with_adapter(
    base_layers: list[Lfm3Layer],
    adapter_path: Optional[str],
    device: torch.device,
) -> tuple[list[torch.nn.Module], dict]:
    """Attach a v5-v11.3 geometric adapter (auto-configuring frame_w2, PositiveOutputScale,
    UnitaryPhaseLayerSO2, and HolonomicSU2GaugeLayer from checkpoint metadata and keys).
    """
    if not adapter_path or not os.path.exists(adapter_path):
        return base_layers, {"adapter_loaded": False, "tensors_loaded": 0}
    blob = torch.load(adapter_path, map_location="cpu", weights_only=False)
    adapters = blob.get("adapters", blob)
    adapt_w2 = bool(blob.get("adapt_w2", False)) or any(".frame_w2." in k for k in adapters)
    use_pos_scale = bool(blob.get("use_positive_output_scale", False)) or any(".out_scale_" in k for k in adapters)
    use_phase = bool(blob.get("use_unitary_phase", False)) or any(".phase_" in k for k in adapters)
    use_holo = bool(blob.get("use_holonomic_su2", False)) or any(".holo_" in k for k in adapters)
    use_spin = bool(blob.get("use_spin_tower", False)) or any(".spin_" in k for k in adapters)
    spin_l_max = int(blob.get("spin_l_max", 3))
    use_cp2 = bool(blob.get("use_cp2_su3", False)) or any(".cp2_" in k for k in adapters)
    use_akorn = bool(blob.get("use_akorn_energy", False)) or any(".akorn_" in k for k in adapters)
    separate_w1_w3 = bool(blob.get("separate_w1_w3", True)) or any(".frame_w1." in k for k in adapters)
    adapter_kind = str(blob.get("adapter_kind", "butterfly"))
    block_size = int(blob.get("block_size", 64))
    phase_bits = blob.get("phase_bits", None)
    phase_subpixels = int(blob.get("phase_subpixels", 16))

    qoft_layers: list[CachedSheafQOFTLfm3Layer] = []
    for lyr in base_layers:
        ql = CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind=adapter_kind,
            block_size=block_size,
            adapt_op=True,
            adapt_ffn=True,
            adapt_w2=adapt_w2,
            separate_w1_w3=separate_w1_w3,
            use_positive_output_scale=use_pos_scale,
            use_unitary_phase=use_phase,
            phase_bits=phase_bits,
            phase_subpixels=phase_subpixels,
            use_holonomic_su2=use_holo,
            use_spin_tower=use_spin,
            spin_l_max=spin_l_max,
            use_cp2_su3=use_cp2,
            use_akorn_energy=use_akorn,
        ).to(device)
        qoft_layers.append(ql)
    n_loaded = _load_adapter_into_qoft(qoft_layers, adapters, device=device)
    for ql in qoft_layers:
        ql.eval()
    return qoft_layers, {
        "adapter_loaded": True,
        "adapter_path": str(adapter_path),
        "tensors_loaded": n_loaded,
        "adapt_w2": adapt_w2,
        "use_positive_output_scale": use_pos_scale,
        "use_unitary_phase": use_phase,
        "use_holonomic_su2": use_holo,
        "use_spin_tower": use_spin,
        "use_cp2_su3": use_cp2,
        "use_akorn_energy": use_akorn,
    }


class MarginGatedResidentRunner(HybridResidentRunner):
    """HybridResidentRunner enhanced with Margin-Gated FP32 lm_head (Du et al. 2026, arXiv:2609.26621v1)."""

    def __init__(self, *args, margin_tau: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.margin_tau = float(margin_tau)
        self.tight_steps = 0
        self.total_steps = 0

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
            h = layer(h, rope_cache=rope_cache, layer_cache=caches[i])
        h_last = self.norm(h[:, -1:, :].to(device=self.head_dev, dtype=self.dtype))
        if self.margin_tau > 0.0:
            logits, st = margin_gated_fp32_head_logits(h_last, self.lm_head_w, margin_tau=self.margin_tau)
            self.tight_steps += int(st["n_tight_recomputed"])
            self.total_steps += int(st["n_tokens"])
            return logits
        return F.linear(h_last, self.lm_head_w)


def load_packed_balanced_voltron(
    ckpt_path: str,
    cfg: Lfm3MinimalConfig,
    sf_path: Optional[str],
    device: torch.device,
    adapter_path: Optional[str] = None,
    margin_tau: float = 0.25,
    dtype: torch.dtype = torch.bfloat16,
    edge_cache_path: Optional[str] = None,
) -> tuple[MarginGatedResidentRunner, dict]:
    layers, stats = load_sota_2trit_layers(ckpt_path, cfg, dtype=dtype)
    default_hblk = int(stats.get("hadamard_block", 2048))
    wrapped_layers, adapter_info = wrap_layers_with_adapter(layers, adapter_path, device=device)
    runner = MarginGatedResidentRunner(
        cfg=cfg,
        sf_path=sf_path,
        layers=wrapped_layers,
        gpu_layer_count=cfg.num_hidden_layers if device.type == "cuda" else 0,
        lm_head_on_gpu=(device.type == "cuda"),
        device=device,
        dtype=dtype,
        margin_tau=margin_tau,
        edge_cache_path=edge_cache_path,
    )
    return runner, {"hadamard_block": default_hblk, **adapter_info}


def run_inference_dry_run() -> dict:
    """Fast (<1s) inference smoke verifying M6-compatible adapter wrapping + champion/v11.3
    metadata auto-detection + Margin-Gated FP32 lm_head without requiring 4 GB safetensors.
    """
    import tempfile

    torch.manual_seed(11)
    cfg = Lfm3MinimalConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=("conv", "full_attention"),
        conv_L_cache=3,
        conv_bias=False,
        norm_eps=1e-5,
        rope_parameters={"full_attention": {"rope_theta": 10000.0}, "sliding_attention": {"rope_theta": 10000.0}},
        sliding_window=32,
        use_sandwich_norm=False,
    )
    base_layers = [Lfm3Layer(cfg, i).float() for i in range(2)]
    qoft_src = [
        CachedSheafQOFTLfm3Layer(
            lyr,
            adapter_kind="butterfly",
            block_size=32,
            adapt_op=True,
            adapt_ffn=True,
            adapt_w2=True,
            separate_w1_w3=True,
            use_positive_output_scale=True,
            use_unitary_phase=True,
            phase_bits=4,
            phase_subpixels=16,
            use_holonomic_su2=True,
        )
        for lyr in base_layers
    ]
    with torch.no_grad():
        for ql in qoft_src:
            ql.phase_op.theta.fill_(0.15)
            ql.holo_op.su2_vec.fill_(0.12)
            ql.frame_w2.thetas.fill_(0.05)

    from cloud_job.run_cloud_v8_cagrad_margin_24l import _safe_save_adapter

    with tempfile.TemporaryDirectory() as td:
        ad_path = str(Path(td) / "v113_infer_test_adapter.pt")
        _safe_save_adapter(
            qoft_src,
            ad_path,
            {
                "adapter_kind": "butterfly",
                "block_size": 32,
                "adapt_w2": True,
                "separate_w1_w3": True,
                "use_positive_output_scale": True,
                "use_unitary_phase": True,
                "phase_bits": 4,
                "phase_subpixels": 16,
                "use_holonomic_su2": True,
            },
        )
        wrapped, info = wrap_layers_with_adapter([Lfm3Layer(cfg, i).float() for i in range(2)], ad_path, device=torch.device("cpu"))
        # Exercise real MarginGatedResidentRunner --edge_cache path WITHOUT model.safetensors!
        edge_pt = str(Path(td) / "tiny_edge_tensors.pt")
        torch.save(
            {
                "model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
                "model.embedding_norm.weight": torch.ones(cfg.hidden_size, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
            },
            edge_pt,
        )
        runner = MarginGatedResidentRunner(
            cfg=cfg,
            sf_path=None,
            layers=wrapped,
            gpu_layer_count=0,
            lm_head_on_gpu=False,
            device=torch.device("cpu"),
            dtype=torch.float32,
            margin_tau=0.25,
            edge_cache_path=edge_pt,
        )
        gen_ids, n_tok = runner.generate_greedy(torch.tensor([[1, 2, 3]], dtype=torch.long), max_new_tokens=3)
        runner_tight = runner.tight_steps
        runner_total = runner.total_steps
        runner.cleanup()
        x = torch.randn(1, 4, cfg.hidden_size)
        pos = torch.arange(4).unsqueeze(0)
        rope = {lt: compute_rope_cos_sin(cfg, lt, pos, torch.device("cpu"), torch.float32) for lt in ("full_attention", "sliding_attention")}
        with torch.no_grad():
            h = x
            for ql in wrapped:
                h = ql(h, rope_cache=rope)
            lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
            logits, mg_st = margin_gated_fp32_head_logits(h.to(torch.bfloat16), lm_w, margin_tau=0.25)

    champ_path = REPO / "model" / "voltron_v8_a100_champion_24l_adapter.pt"
    champ_ok = False
    champ_tensors = 0
    if champ_path.exists():
        cblob = torch.load(champ_path, map_location="cpu", weights_only=False)
        champ_tensors = len(cblob.get("adapters", {}))
        champ_ok = champ_tensors == 144 and bool(cblob.get("adapt_w2", False))

    return {
        "dry_run_ok": bool(
            info["adapter_loaded"]
            and info["tensors_loaded"] == 20
            and n_tok == 3
            and len(gen_ids) == 3
            and runner_total == 3
            and torch.isfinite(logits).all()
        ),
        "tensors_loaded": int(info["tensors_loaded"]),
        "edge_cache_gen_tokens": int(n_tok),
        "edge_cache_tight_steps": int(runner_tight),
        "adapt_w2": bool(info["adapt_w2"]),
        "use_unitary_phase": bool(info["use_unitary_phase"]),
        "use_holonomic_su2": bool(info["use_holonomic_su2"]),
        "margin_gated_tokens": int(mg_st["n_tokens"]),
        "champion_present_and_144": bool(champ_ok),
        "champion_tensors": int(champ_tensors),
    }


def main():
    ap = argparse.ArgumentParser(description="Voltron 1.1 Mini Balanced-Ternary 2-Trit Inference CLI (M6 + v8-v11.3)")
    ap.add_argument("prompt", nargs="*", help="User prompt to generate from")
    ap.add_argument("--m6_ckpt", default=str(REPO / "model" / "voltron_m6_g32_packed.pt"))
    ap.add_argument("--adapter", default=str(REPO / "model" / "voltron_v8_a100_champion_24l_adapter.pt"))
    ap.add_argument("--edge_cache", default="", help="Optional compact voltron_11_edge_tensors_bf16.pt when full model.safetensors is absent")
    ap.add_argument("--no_adapter", action="store_true")
    ap.add_argument("--margin_tau", type=float, default=0.25, help="Margin-Gated FP32 lm_head threshold (0 disables)")
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dry_run", action="store_true", help="Run fast (<1s) wrapper + adapter + Margin-Gated smoke test")
    args = ap.parse_args()

    if args.dry_run:
        res = run_inference_dry_run()
        print(json.dumps(res, indent=2))
        assert res["dry_run_ok"], f"Inference dry-run failed: {res}"
        return

    from transformers import AutoTokenizer

    prompt_user = " ".join(args.prompt) if args.prompt else "Write a Python function to check if a number is prime."
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")
    edge_candidates = [args.edge_cache] if args.edge_cache else [
        str(ROOT / "v5_cache" / "voltron_11_edge_tensors_bf16.pt"),
        str(REPO / "model" / "voltron_11_edge_tensors_bf16.pt"),
    ]
    edge_path = next((p for p in edge_candidates if p and os.path.exists(p)), None)
    if not edge_path and not os.path.exists(sf_path):
        raise FileNotFoundError(
            f"Missing BF16 edge weights: neither --edge_cache ({edge_candidates[0]}) nor {sf_path} exists. "
            "Provide --edge_cache voltron_11_edge_tensors_bf16.pt, download Akahsizrr/voltron-1.1-mini model.safetensors, "
            "or run with --dry_run."
        )
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)

    t0 = time.perf_counter()
    adapter_arg = None if args.no_adapter else args.adapter
    runner, info = load_packed_balanced_voltron(
        args.m6_ckpt,
        cfg,
        sf_path if os.path.exists(sf_path) else None,
        device,
        adapter_path=adapter_arg,
        margin_tau=args.margin_tau,
        dtype=dtype,
        edge_cache_path=edge_path,
    )
    vram_s = f", VRAM: {torch.cuda.memory_allocated()/1e6:.0f} MB" if device.type == "cuda" else ""
    print(f"Loaded Voltron M6 (H_{info['hadamard_block']}, adapter={info.get('tensors_loaded', 0)} tensors, margin_tau={args.margin_tau}) in {time.perf_counter()-t0:.2f}s{vram_s}")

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
    gen_ids, n_tok = runner.generate_greedy(ids, max_new_tokens=args.max_new_tokens, eos_token_ids=eos_ids)
    dt = time.perf_counter() - t1
    clean = [t for t in gen_ids if t not in eos_ids]
    print(f"\n--- Response ({n_tok} tokens in {dt:.2f}s = {n_tok/max(dt,1e-6):.2f} tok/s, tight_fp32={runner.tight_steps}/{runner.total_steps}) ---")
    print(tok.decode(clean, skip_special_tokens=True).strip())
    runner.cleanup()


if __name__ == "__main__":
    main()
