"""Fused Triton Balanced 2-Trit GEMV Kernel (W = alpha * (3*q1 + q2), q1, q2 in {-1, 0, +1}).

Eliminates the Python/PyTorch T-MAC bottleneck discovered on NVIDIA L4 (24 GB VRAM), where
`q1_packed_T.to(torch.int64)` + `torch.gather` allocated 8x weight bandwidth and caused
2.57x higher hardware energy (5,930 mJ/tok) than resident cuBLAS BF16 (2,308 mJ/tok).

This fused kernel reads `q1_packed_T` (uint8), `q2_packed_T` (uint8), and `alpha_T` (fp16)
directly from HBM in coalesced warps (4.5 bits/weight = 3.55x less bandwidth than BF16),
unpacks 4 balanced trits per byte in SRAM registers via bitshifts, accumulates in fp32,
and scales by `alpha_T` per group (group_size=32 or 128) with zero intermediate allocations.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _balanced_2trit_gemv_kernel(
    x_ptr,
    q1_ptr,
    q2_ptr,
    alpha_ptr,
    y_ptr,
    N_OUT,
    IN_FEATURES: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_OUT

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    N_GROUPS: tl.constexpr = IN_FEATURES // GROUP_SIZE
    BYTES_PER_GROUP: tl.constexpr = GROUP_SIZE // 4

    for g in range(N_GROUPS):
        alpha = tl.load(alpha_ptr + g * N_OUT + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        grp_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        base_byte = g * BYTES_PER_GROUP
        base_x = g * GROUP_SIZE

        for kb in tl.static_range(BYTES_PER_GROUP):
            byte_row = base_byte + kb
            b1 = tl.load(q1_ptr + byte_row * N_OUT + offs_n, mask=mask_n, other=85).to(tl.int32)
            b2 = tl.load(q2_ptr + byte_row * N_OUT + offs_n, mask=mask_n, other=85).to(tl.int32)

            x0 = tl.load(x_ptr + base_x + kb * 4 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + base_x + kb * 4 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + base_x + kb * 4 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + base_x + kb * 4 + 3).to(tl.float32)

            # Balanced base-3 unpack: u in {0, 1, 2} -> q = u - 1 in {-1, 0, +1}; n = 3*q1 + q2
            n0 = (3 * ((b1 & 3) - 1) + ((b2 & 3) - 1)).to(tl.float32)
            n1 = (3 * (((b1 >> 2) & 3) - 1) + (((b2 >> 2) & 3) - 1)).to(tl.float32)
            n2 = (3 * (((b1 >> 4) & 3) - 1) + (((b2 >> 4) & 3) - 1)).to(tl.float32)
            n3 = (3 * (((b1 >> 6) & 3) - 1) + (((b2 >> 6) & 3) - 1)).to(tl.float32)

            grp_acc += n0 * x0 + n1 * x1 + n2 * x2 + n3 * x3

        acc += grp_acc * alpha

    tl.store(y_ptr + offs_n, acc, mask=mask_n)


def triton_balanced_2trit_gemv(
    x_1d: torch.Tensor,
    q1_packed_T: torch.Tensor,
    q2_packed_T: torch.Tensor,
    alpha_T: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Launch fused Triton 2-trit GEMV for a single-token vector x_1d [in_features]."""
    in_features = x_1d.numel()
    n_out = q1_packed_T.shape[1]
    x_c = x_1d.contiguous()
    y = torch.empty((n_out,), device=x_c.device, dtype=torch.float32)

    BLOCK_N = 64 if n_out >= 1024 else 32
    grid = (triton.cdiv(n_out, BLOCK_N),)
    _balanced_2trit_gemv_kernel[grid](
        x_c,
        q1_packed_T,
        q2_packed_T,
        alpha_T,
        y,
        n_out,
        IN_FEATURES=in_features,
        GROUP_SIZE=group_size,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return y.to(out_dtype)


def enable_triton_gemv_on_layers(layers) -> int:
    """Monkey-patch `BalancedTernary2TritLinear._tmac_gemv_single` on all modules in `layers`
    to use the fused Triton 2-trit GEMV kernel (bit-exact fp32 accumulation, 0 extra bytes).
    """
    from src.balanced_ternary_2trit import BalancedTernary2TritLinear

    count = 0
    for lyr in layers:
        for mod in lyr.modules():
            if isinstance(mod, BalancedTernary2TritLinear):
                def _fast_gemv(xr_1d: torch.Tensor, out_dtype: torch.dtype, _m=mod) -> torch.Tensor:
                    return triton_balanced_2trit_gemv(
                        xr_1d, _m.q1_packed_T, _m.q2_packed_T, _m.alpha_T, _m.group_size, out_dtype
                    )
                mod._tmac_gemv_single = _fast_gemv
                count += 1
    return count
