"""Export the quantized Voltron 1.1 Mini Balanced-2Trit-Phi (M5) checkpoint into Atomic Chat's native GGUF model list.

Reads metadata & untouched tensors (embeddings, norms, shortconv kernels, gate_proj, rope_freqs)
from Atomic Chat's existing voltron-1.1-mini-bf16.gguf without mmap, injects the exact effective
weights of our Balanced Base-3 2-Trit + H_512 + SpinQuant R2=H_128 + Joint GPTQ checkpoint
(artifacts/voltron_balanced_2trit_packed.pt), encodes 2D weight matrices in GGML Q8_0 (34 bytes/32
weights, <0.2% re-quantization error, ~2.12 GB total fitting comfortably in 4 GB RTX 3050 VRAM),
and registers model.gguf + model.yml inside Atomic Chat's llamacpp/models directory.
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
import time

sys.path.insert(0, os.path.abspath("."))

import numpy as np
import torch
import torch.nn.functional as F

from src.balanced_ternary_2trit import BalancedTernary2TritLinear
from src.rotations_ternary import apply_block_hadamard
from src.voltron_model import VOLTRON_SNAP_DEFAULT, Lfm3Layer, Lfm3MinimalConfig

GGUF_ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

SRC_GGUF = r"C:\Users\Taiwue\AppData\Local\Atomic Chat\data\models\voltron-1.1-mini-bf16.gguf"
CKPT_PATH = "artifacts/voltron_balanced_2trit_packed.pt"
MODEL_REL_ID = "voltron/voltron-1.1-balanced-2trit-phi"
ATOMIC_MODELS_ROOT = r"C:\Users\Taiwue\AppData\Roaming\Atomic Chat\data\llamacpp\models"
OUT_DIR = os.path.join(ATOMIC_MODELS_ROOT, "voltron", "voltron-1.1-balanced-2trit-phi")
OUT_GGUF = os.path.join(OUT_DIR, "model.gguf")
OUT_YML = os.path.join(OUT_DIR, "model.yml")


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_str_raw(f) -> tuple[str, bytes]:
    n_bytes = f.read(8)
    n = struct.unpack("<Q", n_bytes)[0]
    s_bytes = f.read(n)
    return s_bytes.decode("utf-8", errors="replace"), n_bytes + s_bytes


def _read_val_raw(f, vt: int) -> bytes:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vt in fixed:
        return f.read(fixed[vt])
    if vt == 8:
        _, raw = _read_str_raw(f)
        return raw
    if vt == 9:
        hdr = f.read(12)
        et, n = struct.unpack("<IQ", hdr)
        chunks = [hdr]
        if et in fixed:
            chunks.append(f.read(fixed[et] * n))
        else:
            for _ in range(n):
                chunks.append(_read_val_raw(f, et))
        return b"".join(chunks)
    raise ValueError(f"Unsupported GGUF value type: {vt}")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _tensor_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    numel = 1
    for d in dims:
        numel *= d
    if ttype == GGML_TYPE_F32:
        return numel * 4
    if ttype == GGML_TYPE_BF16:
        return numel * 2
    if ttype == GGML_TYPE_Q8_0:
        assert dims[0] % 32 == 0, f"Q8_0 requires ne0%32==0, got {dims}"
        return (numel // 32) * 34
    raise ValueError(f"Unsupported tensor type {ttype}")


def quantize_q8_0_bytes(w_f32: torch.Tensor) -> bytes:
    """Exact GGML_TYPE_Q8_0 encoding (block size 32: fp16 scale d + 32 int8 quants)."""
    x = w_f32.contiguous().reshape(-1, 32)
    amax = x.abs().amax(dim=1, keepdim=True)
    d = (amax / 127.0).to(torch.float16)
    d_f32 = d.float()
    inv_d = torch.where(d_f32 > 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
    qs = torch.round(x * inv_d).clamp(-127.0, 127.0).to(torch.int8)
    d_u8 = d.cpu().numpy().view(np.uint8).reshape(-1, 2)
    qs_u8 = qs.cpu().numpy().view(np.uint8).reshape(-1, 32)
    return np.ascontiguousarray(np.concatenate([d_u8, qs_u8], axis=1)).tobytes()


def gguf_to_ckpt_key(gname: str) -> tuple[int, str] | None:
    """Map GGUF tensor name to (layer_idx, submodule_name) in our M5 checkpoint."""
    if not gname.startswith("blk."):
        return None
    parts = gname.split(".")
    lidx = int(parts[1])
    rest = ".".join(parts[2:])
    mapping = {
        "shortconv.in_proj.weight": "conv.in_proj",
        "shortconv.out_proj.weight": "conv.out_proj",
        "attn_q.weight": "self_attn.q_proj",
        "attn_k.weight": "self_attn.k_proj",
        "attn_v.weight": "self_attn.v_proj",
        "attn_output.weight": "self_attn.o_proj",
        "ffn_gate.weight": "feed_forward.w1",
        "ffn_down.weight": "feed_forward.w2",
        "ffn_up.weight": "feed_forward.w3",
    }
    if rest in mapping:
        return lidx, mapping[rest]
    return None


def reconstruct_effective_weight(lsd: dict, pname: str, device: torch.device) -> torch.Tensor:
    """Reconstruct exact effective weight W_eff (out_dim, in_dim) in standard basis from packed 2-trit M5."""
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
    bt.load_state_dict(
        {
            "q1_packed_T": q1_p,
            "q2_packed_T": lsd[prefix + "q2_packed_T"],
            "alpha_T": alpha_p,
        },
        strict=True,
    )
    bt = bt.to(device)
    w_rot = bt.dequantize(torch.float32)

    # Fold online input Hadamard H_512 back into weight matrix (since H_512^T = H_512):
    # y = (x H_512) W_rot^T = x (W_rot H_512)^T
    if hblk > 0:
        w_eff = apply_block_hadamard(w_rot, hblk)
    else:
        w_eff = w_rot

    # Also unfold SpinQuant R2=H_128 on both v_proj (output dim) and o_proj (input dim)
    # so KV-cache lives in standard basis while keeping attention output exact (Gate C1a)!
    if pname == "self_attn.v_proj":
        w_eff = apply_block_hadamard(w_eff.T.contiguous(), 128).T.contiguous()
    elif pname == "self_attn.o_proj":
        w_eff = apply_block_hadamard(w_eff, 128)

    return w_eff


def verify_weight_equivalence(sd_all: dict, device: torch.device) -> None:
    """Verify W_eff matches BalancedTernary2TritLinear.forward exactly before writing GGUF."""
    torch.manual_seed(0)
    # 1. Standard H_512 linear (layer 0 conv.in_proj)
    lsd0 = sd_all["layers.0"]
    w_eff = reconstruct_effective_weight(lsd0, "conv.in_proj", device)
    x = torch.randn(2, 2048, device=device, dtype=torch.float32)
    q1_p = lsd0["conv.in_proj.q1_packed_T"]
    a_p = lsd0["conv.in_proj.alpha_T"]
    bt = BalancedTernary2TritLinear(
        torch.zeros(q1_p.shape[1], q1_p.shape[0] * 4, dtype=torch.int8),
        torch.zeros(q1_p.shape[1], q1_p.shape[0] * 4, dtype=torch.int8),
        torch.ones(q1_p.shape[1], a_p.shape[0], dtype=torch.float32),
        group_size=(q1_p.shape[0] * 4) // a_p.shape[0],
        hadamard_block=512,
    )
    bt.load_state_dict({k.split("conv.in_proj.")[1]: v for k, v in lsd0.items() if k.startswith("conv.in_proj.")})
    bt = bt.to(device)
    y_bt = bt(x)
    y_eff = F.linear(x, w_eff)
    diff_h = (y_bt - y_eff).abs().max().item()
    print(f"Verification conv.in_proj (H_512 fold): max_abs_diff = {diff_h:.3e}")
    assert diff_h < 1e-4, f"H_512 fold mismatch: {diff_h}"

    # 2. Attention v_proj -> repeat_kv -> o_proj with R2=H_128 unfold (layer 2)
    lsd2 = sd_all["layers.2"]
    wv_eff = reconstruct_effective_weight(lsd2, "self_attn.v_proj", device)
    wo_eff = reconstruct_effective_weight(lsd2, "self_attn.o_proj", device)
    bt_v = BalancedTernary2TritLinear(
        torch.zeros(512, 2048, dtype=torch.int8), torch.zeros(512, 2048, dtype=torch.int8),
        torch.ones(512, 16, dtype=torch.float32), group_size=128, hadamard_block=512,
    )
    bt_v.load_state_dict({k.split("self_attn.v_proj.")[1]: v for k, v in lsd2.items() if k.startswith("self_attn.v_proj.")})
    bt_o = BalancedTernary2TritLinear(
        torch.zeros(2048, 2048, dtype=torch.int8), torch.zeros(2048, 2048, dtype=torch.int8),
        torch.ones(2048, 16, dtype=torch.float32), group_size=128, hadamard_block=0,
    )
    bt_o.load_state_dict({k.split("self_attn.o_proj.")[1]: v for k, v in lsd2.items() if k.startswith("self_attn.o_proj.")})
    bt_v, bt_o = bt_v.to(device), bt_o.to(device)
    # Simulate GQA repeat_kv (4 kv heads -> 16 heads, head_dim=128) + scalar gate per head
    gates = torch.sigmoid(torch.randn(2, 16, 1, device=device))
    v1 = bt_v(x).view(2, 4, 1, 128).expand(2, 4, 4, 128).reshape(2, 16, 128) * gates
    o1 = bt_o(v1.reshape(2, 2048))
    v2 = F.linear(x, wv_eff).view(2, 4, 1, 128).expand(2, 4, 4, 128).reshape(2, 16, 128) * gates
    o2 = F.linear(v2.reshape(2, 2048), wo_eff)
    diff_r2 = (o1 - o2).abs().max().item()
    print(f"Verification attn v_proj->o_proj (H_512 + R2 unfold): max_abs_diff = {diff_r2:.3e}")
    assert diff_r2 < 1e-4, f"R2 unfold mismatch: {diff_r2}"


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading M5 balanced 2-trit checkpoint: {CKPT_PATH}")
    blob = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd_all = blob["state_dict"]

    verify_weight_equivalence(sd_all, device)

    print(f"Parsing source GGUF header (no mmap): {SRC_GGUF}")
    kvs: list[tuple[str, int, bytes]] = []
    tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    with open(SRC_GGUF, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad GGUF magic: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k, _ = _read_str_raw(f)
            vt = _read_u32(f)
            v_raw = _read_val_raw(f, vt)
            if k == "general.name":
                v_raw = _pack_str("Voltron 1.1 Mini Balanced-2Trit-Phi (M5)")
                vt = GGUF_TYPE_STRING
            elif k == "general.file_type":
                v_raw = struct.pack("<I", 7)  # MOSTLY_Q8_0
                vt = GGUF_TYPE_UINT32
            kvs.append((k, vt, v_raw))

        for _ in range(n_tensors):
            nm, _ = _read_str_raw(f)
            nd = _read_u32(f)
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((nm, dims, tt, off))

        src_data_start = ((f.tell() + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT

    # Decide target types and compute aligned offsets
    out_plan: list[tuple[str, tuple[int, ...], int, int, int, int]] = []
    # (name, dims, src_ttype, src_off, dst_ttype, dst_off)
    cur_off = 0
    replaced_count = 0
    for nm, dims, src_tt, src_off in tensors:
        ckpt_key = gguf_to_ckpt_key(nm)
        if ckpt_key is not None:
            dst_tt = GGML_TYPE_Q8_0
            replaced_count += 1
        elif nm in ("token_embd.weight", "output.weight"):
            dst_tt = GGML_TYPE_Q8_0
        else:
            dst_tt = src_tt
        nbytes = _tensor_nbytes(dims, dst_tt)
        out_plan.append((nm, dims, src_tt, src_off, dst_tt, cur_off))
        cur_off = ((cur_off + nbytes + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT

    assert replaced_count == 142, f"Expected 142 quantized layer tensors, got {replaced_count}"
    print(f"Plan ready: {len(out_plan)} tensors ({replaced_count} from M5 balanced 2-trit), data bytes={cur_off/1e9:.3f} GB")

    os.makedirs(OUT_DIR, exist_ok=True)
    tmp_gguf = OUT_GGUF + ".tmp"
    hasher = hashlib.sha256()

    def write_chunk(fout, b: bytes):
        fout.write(b)
        hasher.update(b)

    with open(SRC_GGUF, "rb") as fin, open(tmp_gguf, "wb") as fout:
        # 1. Header
        hdr = b"GGUF" + struct.pack("<IQQ", ver, len(out_plan), len(kvs))
        write_chunk(fout, hdr)
        for k, vt, v_raw in kvs:
            write_chunk(fout, _pack_str(k) + struct.pack("<I", vt) + v_raw)
        for nm, dims, _, _, dst_tt, dst_off in out_plan:
            entry = _pack_str(nm) + struct.pack("<I", len(dims))
            entry += struct.pack(f"<{len(dims)}Q", *dims)
            entry += struct.pack("<IQ", dst_tt, dst_off)
            write_chunk(fout, entry)

        pos = fout.tell()
        pad = ((pos + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT - pos
        if pad:
            write_chunk(fout, b"\x00" * pad)
        dst_data_start = fout.tell()

        # 2. Stream tensors one by one
        for idx, (nm, dims, src_tt, src_off, dst_tt, dst_off) in enumerate(out_plan):
            assert fout.tell() - dst_data_start == dst_off, f"Offset mismatch at {nm}"
            ckpt_key = gguf_to_ckpt_key(nm)
            if ckpt_key is not None:
                lidx, pname = ckpt_key
                w_eff = reconstruct_effective_weight(sd_all[f"layers.{lidx}"], pname, device)
                assert tuple(w_eff.shape) == (dims[1], dims[0]), f"Shape mismatch {nm}: {w_eff.shape} vs {dims}"
                payload = quantize_q8_0_bytes(w_eff)
                del w_eff
            elif nm in ("token_embd.weight", "output.weight"):
                src_nbytes = _tensor_nbytes(dims, src_tt)
                fin.seek(src_data_start + src_off)
                raw = bytearray(src_nbytes)
                fin.readinto(raw)
                w_bf16 = torch.frombuffer(raw, dtype=torch.bfloat16).view(dims[1], dims[0])
                # Chunked Q8_0 on GPU to keep peak VRAM tiny
                chunks = []
                step = 8192
                for r0 in range(0, dims[1], step):
                    w_sub = w_bf16[r0 : r0 + step].to(device=device, dtype=torch.float32)
                    chunks.append(quantize_q8_0_bytes(w_sub))
                    del w_sub
                payload = b"".join(chunks)
                del raw, w_bf16, chunks
            else:
                src_nbytes = _tensor_nbytes(dims, src_tt)
                fin.seek(src_data_start + src_off)
                payload = fin.read(src_nbytes)

            write_chunk(fout, payload)
            rem = len(payload) % GGUF_ALIGNMENT
            if rem:
                write_chunk(fout, b"\x00" * (GGUF_ALIGNMENT - rem))
            if (idx + 1) % 48 == 0 or idx + 1 == len(out_plan):
                print(f"  Written {idx + 1}/{len(out_plan)} tensors ({fout.tell()/1e9:.2f} GB)...")

    if os.path.exists(OUT_GGUF):
        os.remove(OUT_GGUF)
    os.replace(tmp_gguf, OUT_GGUF)

    size_bytes = os.path.getsize(OUT_GGUF)
    sha256_hex = hasher.hexdigest()
    yml_content = (
        f"decision: false\n"
        f"embedding: false\n"
        f"model_path: llamacpp/models/{MODEL_REL_ID}/model.gguf\n"
        f"model_sha256: {sha256_hex}\n"
        f"model_size_bytes: {size_bytes}\n"
        f"name: {MODEL_REL_ID}\n"
        f"size_bytes: {size_bytes}\n"
    )
    with open(OUT_YML, "w", encoding="utf-8", newline="\n") as fy:
        fy.write(yml_content)

    print(f"\nSUCCESS in {time.perf_counter() - t0:.1f}s!")
    print(f"  GGUF: {OUT_GGUF} ({size_bytes / (1024**3):.3f} GiB)")
    print(f"  YML : {OUT_YML}")
    print(f"  SHA256: {sha256_hex}")


if __name__ == "__main__":
    main()
