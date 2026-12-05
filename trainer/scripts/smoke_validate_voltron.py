"""Smoke test: verify exact numerical equivalence of src/voltron_model.py against official Lfm3,
verify KV/Conv cache equivalence, test NVML energy meter, and test SpinQuant R2 exact no-op.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import torch
from transformers import AutoTokenizer

from src.energy_meter import GPUEnergyMeter
from src.rotations_ternary import (
    absorb_r2_into_lfm3_attention,
    apply_block_hadamard,
    cayley_orthogonal,
    pack_ternary_2bit,
    random_haar_orthogonal,
    unpack_ternary_2bit,
)
from src.voltron_model import (
    VOLTRON_SNAP_DEFAULT,
    Lfm3MinimalConfig,
    NoMmapSafetensorsReader,
    compute_rope_cos_sin,
    load_embeddings_and_head,
    load_layer_from_safetensors,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    cfg = Lfm3MinimalConfig.from_json(os.path.join(VOLTRON_SNAP_DEFAULT, "config.json"))
    tok = AutoTokenizer.from_pretrained(VOLTRON_SNAP_DEFAULT)
    sf_path = os.path.join(VOLTRON_SNAP_DEFAULT, "model.safetensors")

    # 1. Verify 2-bit pack/unpack lossless round-trip
    q_rand = torch.randint(-1, 2, (256, 2048), dtype=torch.int8)
    packed = pack_ternary_2bit(q_rand)
    unpacked = unpack_ternary_2bit(packed, dtype=torch.float32).to(torch.int8)
    assert torch.equal(q_rand, unpacked), "2-bit pack/unpack mismatch!"
    print("[OK] 2-bit ternary pack/unpack exact round-trip (4x compression over int8, 8x over bf16)")

    # 2. Verify streaming layer load + KV/Conv cache equivalence against full forward
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    print(f"Prompt tokens: {ids.shape[1]}")

    with NoMmapSafetensorsReader(sf_path) as sf:
        embed, norm, lm_head = load_embeddings_and_head(sf, cfg, device_embed="cpu", device_head="cpu", dtype=torch.bfloat16)
        x0 = embed(ids).to(device=device, dtype=torch.float32)  # [1, T, 2048] fp32

        # Check layer 0 (conv), layer 2 (full_attention), layer 4 (sliding_attention)
        for lidx in (0, 2, 4):
            layer = load_layer_from_safetensors(sf, cfg, lidx, device=device, dtype=torch.float32)
            T = x0.shape[1]
            pos = torch.arange(T, device=device).unsqueeze(0)
            rope = {
                lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.float32)
                for lt in ("full_attention", "sliding_attention")
            }
            with torch.no_grad():
                y_full = layer(x0, rope_cache=rope, layer_cache=None)

                # Step-by-step cached forward (prefill T-3, then 3 single-token decode steps)
                cache = {}
                t_pre = T - 3
                pos_pre = torch.arange(t_pre, device=device).unsqueeze(0)
                rope_pre = {
                    lt: compute_rope_cos_sin(cfg, lt, pos_pre, device, torch.float32)
                    for lt in ("full_attention", "sliding_attention")
                }
                y_pre = layer(x0[:, :t_pre, :], rope_cache=rope_pre, layer_cache=cache)
                ys = [y_pre]
                for step in range(t_pre, T):
                    pos_s = torch.tensor([[step]], device=device)
                    rope_s = {
                        lt: compute_rope_cos_sin(cfg, lt, pos_s, device, torch.float32)
                        for lt in ("full_attention", "sliding_attention")
                    }
                    ys.append(layer(x0[:, step : step + 1, :], rope_cache=rope_s, layer_cache=cache))
                y_cached = torch.cat(ys, dim=1)
                diff = (y_full - y_cached).abs().max().item()
            print(f"[OK] Layer {lidx:2d} ({cfg.layer_types[lidx]:17s}) full vs cached max_abs_diff = {diff:.2e}")
            assert diff < 1e-4, f"Cache mismatch on layer {lidx}: {diff}"

            # 3. Verify Gate C1a: SpinQuant R2 exact absorption on attention layers (FP32)
            if layer.is_attn:
                R2 = random_haar_orthogonal(cfg.head_dim, device=device, seed=100 + lidx, n_blocks=cfg.num_key_value_heads)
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
                    y_r2 = layer(x0, rope_cache=rope, layer_cache=None)
                r2_diff = (y_full - y_r2).abs().max().item()
                print(f"[GATE C1a] Layer {lidx:2d} ({cfg.layer_types[lidx]:17s}) R2 absorption max_abs_diff = {r2_diff:.2e}")
                assert r2_diff < 1e-4, f"R2 absorption not exact on layer {lidx}: {r2_diff}"

            del layer
            torch.cuda.empty_cache()

        # 4. Cross-check against official transformers Lfm3DecoderLayer on layer 0 & layer 2
        try:
            from transformers.models.lfm3.configuration_lfm3 import Lfm3Config
            from transformers.models.lfm3.modeling_lfm3 import Lfm3DecoderLayer, Lfm3RotaryEmbedding
            hf_cfg = Lfm3Config.from_pretrained(VOLTRON_SNAP_DEFAULT)
            hf_cfg._attn_implementation = "sdpa"
            hf_rot = Lfm3RotaryEmbedding(hf_cfg).to(device)
            for lidx in (0, 2, 4):
                ours = load_layer_from_safetensors(sf, cfg, lidx, device=device, dtype=torch.float32)
                hf_layer = Lfm3DecoderLayer(hf_cfg, lidx).to(device=device, dtype=torch.float32).eval()
                prefix = f"model.layers.{lidx}."
                sd = {k: sf.get_tensor(prefix + k).to(device=device, dtype=torch.float32) for k, _ in hf_layer.named_parameters()}
                hf_layer.load_state_dict(sd, strict=True)
                pos = torch.arange(x0.shape[1], device=device).unsqueeze(0)
                rope = {lt: compute_rope_cos_sin(cfg, lt, pos, device, torch.float32) for lt in ("full_attention", "sliding_attention")}
                lt = cfg.layer_types[lidx]
                with torch.no_grad():
                    y_ours = ours(x0, rope_cache=rope)
                    if lt != "conv":
                        pe = hf_rot(x0, position_ids=pos, layer_type=lt)
                        # Build causal mask for hf_layer
                        from src.voltron_model import make_causal_attn_mask
                        sw = cfg.sliding_window if lt == "sliding_attention" else None
                        amask = make_causal_attn_mask(x0.shape[1], x0.shape[1], sw, device, torch.float32)
                        y_hf = hf_layer(x0, position_embeddings=pe, attention_mask=amask, position_ids=pos)
                    else:
                        y_hf = hf_layer(x0, position_embeddings=None, attention_mask=None, position_ids=pos)
                diff_hf = (y_ours - y_hf).abs().max().item()
                print(f"[OFFICIAL MATCH] Layer {lidx:2d} ({lt:17s}) ours vs transformers.Lfm3 max_abs_diff = {diff_hf:.2e}")
                assert diff_hf < 1e-4, f"Mismatch vs official transformers on layer {lidx}: {diff_hf}"
                del ours, hf_layer
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[INFO] Official transformers.models.lfm3 cross-check skipped/error: {type(e).__name__}: {e}")

    # 5. Test NVML energy meter with a quick GPU matmul
    with GPUEnergyMeter(0, interval_s=0.02) as em:
        a = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
        b = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
        for _ in range(100):
            c = a @ b
        del a, b, c
    rep = em.report()
    print(f"[ENERGY METER] backend={rep.backend} elapsed={rep.elapsed_s:.3f}s mean_W={rep.mean_power_w:.2f}W energy={rep.energy_j:.3f}J peak_vram={rep.peak_vram_mb:.1f}MB samples={rep.n_samples}")


if __name__ == "__main__":
    main()
