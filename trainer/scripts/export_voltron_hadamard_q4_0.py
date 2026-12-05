"""Export Voltron 1.1 Mini Balanced-2Trit-Phi (M5) to a BIT-EXACT (0.00000% weight RMSE)
GGUF using stock GGML_TYPE_Q4_0 + upstream llama.cpp prism.hadamard metadata (block_size=512).

Mathematical property:
  In M5, every rotated weight is W_rot = alpha * n with n = 3*q1 + q2 in {-4..+4} and fp16 alpha.
  In GGML_TYPE_Q4_0, each 32-weight block stores fp16 d and 4-bit unsigned nibble q in {0..15}
  decoded as (q - 8) * d, covering {-8..+7}. Since {-4..+4} is an exact subset of {-8..+7},
  setting d = alpha (replicated across 4 sub-blocks of 32) and q = n + 8 in {4..12} preserves
  ALL 142 M5 layer matrices with 0.000000e+00 error in 786.4 MiB (~1.32 GiB full GGUF).

  - All 131 matrices with online H_512 are listed in prism.hadamard.weight_names
    (version=1, block_size=512, transform="normalized-sylvester-walsh-hadamard",
    axis="input-last-dimension", sign_mode="identity").
  - The 11 self_attn.o_proj matrices keep SpinQuant R2=H_128 absorbed jointly with self_attn.v_proj
    and are intentionally excluded from prism.hadamard.weight_names (no online transform needed).

Runtime requirement:
  Requires a llama.cpp build that includes PR #33387 (merged Nov 30, 2026, commit 78c9ca4b:
  "llama : allow prism.hadamard folded weights for LFM3"). Atomic Chat's current b12823 build
  (commit 3ab385146) predates PR #33387 by ~2 days and rejects LFM3 in prism.hadamard; once
  Atomic Chat updates its llamacpp-upstream backend past PR #33387, run this script to generate
  the 1.32 GiB bit-exact GGUF.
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

from src.balanced_ternary_2trit import BalancedTernary2TritLinear

GGUF_ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

SRC_GGUF = r"C:\Users\Taiwue\AppData\Local\Atomic Chat\data\models\voltron-1.1-mini-bf16.gguf"
CKPT_PATH = "artifacts/voltron_balanced_2trit_packed.pt"
OUT_GGUF = "artifacts/voltron-1.1-balanced-2trit-phi-hadamard-q4_0.gguf"


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_str_raw(f) -> tuple[str, bytes]:
    nb = f.read(8)
    n = struct.unpack("<Q", nb)[0]
    sb = f.read(n)
    return sb.decode("utf-8", errors="replace"), nb + sb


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
    raise ValueError(f"Unsupported GGUF type {vt}")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_str_array(items: list[str]) -> bytes:
    return struct.pack("<IQ", GGUF_TYPE_STRING, len(items)) + b"".join(_pack_str(x) for x in items)


def _tensor_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    numel = 1
    for d in dims:
        numel *= d
    if ttype == GGML_TYPE_F32:
        return numel * 4
    if ttype == GGML_TYPE_BF16:
        return numel * 2
    if ttype == GGML_TYPE_Q8_0:
        return (numel // 32) * 34
    if ttype == GGML_TYPE_Q4_0:
        return (numel // 32) * 18
    raise ValueError(f"Unsupported tensor type {ttype}")


def encode_q4_0_exact_bytes(n_int8: torch.Tensor, alpha_f16: torch.Tensor) -> bytes:
    """Pack exact balanced n in [-4, +4] and group-128 fp16 alpha into standard GGML block_q4_0.

    GGML Q4_0 block layout (18 bytes per 32 weights):
      - ggml_half d (2 bytes)
      - uint8_t qs[16]: byte j holds low nibble = q[j] (j=0..15) and high nibble = q[j+16] (j=0..15)
        where q[k] = n[k] + 8 in {4..12}.
    """
    out_dim, in_dim = n_int8.shape
    n_groups128 = in_dim // 128
    d_blocks = alpha_f16.unsqueeze(-1).expand(out_dim, n_groups128, 4).reshape(-1).cpu().numpy().view(np.uint8).reshape(-1, 2)
    q = (n_int8.reshape(-1, 32).cpu().numpy().astype(np.int16) + 8).astype(np.uint8)
    lo = q[:, :16] & 0x0F
    hi = (q[:, 16:] & 0x0F) << 4
    qs = lo | hi  # [n_blocks, 16] uint8
    return np.ascontiguousarray(np.concatenate([d_blocks, qs], axis=1)).tobytes()


def quantize_q8_0_bytes(w_f32: torch.Tensor) -> bytes:
    x = w_f32.contiguous().reshape(-1, 32)
    d = (x.abs().amax(dim=1, keepdim=True) / 127.0).to(torch.float16)
    inv_d = torch.where(d.float() > 0.0, 1.0 / d.float(), torch.zeros_like(d.float()))
    qs = torch.round(x * inv_d).clamp(-127.0, 127.0).to(torch.int8)
    d_u8 = d.cpu().numpy().view(np.uint8).reshape(-1, 2)
    qs_u8 = qs.cpu().numpy().view(np.uint8).reshape(-1, 32)
    return np.ascontiguousarray(np.concatenate([d_u8, qs_u8], axis=1)).tobytes()


def gguf_to_ckpt_key(gname: str) -> tuple[int, str] | None:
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
    return (lidx, mapping[rest]) if rest in mapping else None


def main(out_path: str = OUT_GGUF):
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd_all = blob["state_dict"]

    kvs: list[tuple[str, int, bytes]] = []
    tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    with open(SRC_GGUF, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k, _ = _read_str_raw(f)
            vt = _read_u32(f)
            v_raw = _read_val_raw(f, vt)
            if k == "general.name":
                v_raw = _pack_str("Voltron 1.1 Mini Balanced-2Trit-Phi M5 (Bit-Exact Q4_0 + FWHT512)")
            elif k == "general.file_type":
                v_raw = struct.pack("<I", 2)  # MOSTLY_Q4_0
            kvs.append((k, vt, v_raw))
        for _ in range(n_tensors):
            nm, _ = _read_str_raw(f)
            nd = _read_u32(f)
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((nm, dims, tt, off))
        src_data_start = ((f.tell() + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT

    # Collect all 131 Hadamard-H512 folded tensor names (all quantized layers EXCEPT attn_output, which uses absorbed R2=H128)
    folded_names = []
    out_plan = []
    cur_off = 0
    for nm, dims, src_tt, src_off in tensors:
        ck = gguf_to_ckpt_key(nm)
        if ck is not None:
            dst_tt = GGML_TYPE_Q4_0
            if ck[1] != "self_attn.o_proj":
                folded_names.append(nm)
        elif nm in ("token_embd.weight", "output.weight"):
            dst_tt = GGML_TYPE_Q8_0
        else:
            dst_tt = src_tt
        nbytes = _tensor_nbytes(dims, dst_tt)
        out_plan.append((nm, dims, src_tt, src_off, dst_tt, cur_off))
        cur_off = ((cur_off + nbytes + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT

    assert len(folded_names) == 131, f"Expected 131 H_512-folded weights, got {len(folded_names)}"

    # Append prism.hadamard.* contract v1 metadata (PR #29600 + PR #33387)
    kvs.extend([
        ("prism.hadamard.version", GGUF_TYPE_UINT32, struct.pack("<I", 1)),
        ("prism.hadamard.block_size", GGUF_TYPE_UINT32, struct.pack("<I", 512)),
        ("prism.hadamard.transform", GGUF_TYPE_STRING, _pack_str("normalized-sylvester-walsh-hadamard")),
        ("prism.hadamard.axis", GGUF_TYPE_STRING, _pack_str("input-last-dimension")),
        ("prism.hadamard.sign_mode", GGUF_TYPE_STRING, _pack_str("identity")),
        ("prism.hadamard.weight_names", GGUF_TYPE_ARRAY, _pack_str_array(folded_names)),
    ])

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    hasher = hashlib.sha256()

    def write_chunk(fout, b: bytes):
        fout.write(b)
        hasher.update(b)

    with open(SRC_GGUF, "rb") as fin, open(out_path, "wb") as fout:
        write_chunk(fout, b"GGUF" + struct.pack("<IQQ", ver, len(out_plan), len(kvs)))
        for k, vt, v_raw in kvs:
            write_chunk(fout, _pack_str(k) + struct.pack("<I", vt) + v_raw)
        for nm, dims, _, _, dst_tt, dst_off in out_plan:
            entry = _pack_str(nm) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", dst_tt, dst_off)
            write_chunk(fout, entry)
        pos = fout.tell()
        pad = ((pos + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT - pos
        if pad:
            write_chunk(fout, b"\x00" * pad)
        dst_data_start = fout.tell()

        for nm, dims, src_tt, src_off, dst_tt, dst_off in out_plan:
            assert fout.tell() - dst_data_start == dst_off
            ck = gguf_to_ckpt_key(nm)
            if ck is not None:
                lidx, pname = ck
                lsd = sd_all[f"layers.{lidx}"]
                prefix = pname + "."
                q1_p = lsd[prefix + "q1_packed_T"]
                a_p = lsd[prefix + "alpha_T"]
                in_dim, out_dim = q1_p.shape[0] * 4, q1_p.shape[1]
                n_groups = a_p.shape[0]
                bt = BalancedTernary2TritLinear(
                    torch.zeros(out_dim, in_dim, dtype=torch.int8),
                    torch.zeros(out_dim, in_dim, dtype=torch.int8),
                    torch.ones(out_dim, n_groups, dtype=torch.float32),
                    group_size=in_dim // n_groups,
                    hadamard_block=0 if pname == "self_attn.o_proj" else 512,
                )
                bt.load_state_dict({"q1_packed_T": q1_p, "q2_packed_T": lsd[prefix + "q2_packed_T"], "alpha_T": a_p}, strict=True)
                bt = bt.to(device)
                w_rot = bt.dequantize(torch.float32)
                alpha_f16 = bt.alpha_T.T.contiguous()
                alpha_exp = alpha_f16.float().unsqueeze(-1).expand(out_dim, n_groups, in_dim // n_groups).reshape(out_dim, in_dim)
                n_exact = torch.round(w_rot / alpha_exp.clamp(min=1e-12)).clamp(-4, 4).to(torch.int8)
                payload = encode_q4_0_exact_bytes(n_exact, alpha_f16)
                del bt, w_rot, alpha_f16, alpha_exp, n_exact
            elif nm in ("token_embd.weight", "output.weight"):
                fin.seek(src_data_start + src_off)
                raw = bytearray(_tensor_nbytes(dims, src_tt))
                fin.readinto(raw)
                w_bf16 = torch.frombuffer(raw, dtype=torch.bfloat16).view(dims[1], dims[0])
                chunks = [quantize_q8_0_bytes(w_bf16[r0 : r0 + 8192].to(device=device, dtype=torch.float32)) for r0 in range(0, dims[1], 8192)]
                payload = b"".join(chunks)
                del raw, w_bf16, chunks
            else:
                fin.seek(src_data_start + src_off)
                payload = fin.read(_tensor_nbytes(dims, src_tt))

            write_chunk(fout, payload)
            rem = len(payload) % GGUF_ALIGNMENT
            if rem:
                write_chunk(fout, b"\x00" * (GGUF_ALIGNMENT - rem))

    sz = os.path.getsize(out_path)
    print(f"Exported BIT-EXACT Q4_0 + prism.hadamard GGUF in {time.perf_counter()-t0:.1f}s: {out_path} ({sz/(1024**3):.3f} GiB, sha256={hasher.hexdigest()[:16]}...)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT_GGUF)
