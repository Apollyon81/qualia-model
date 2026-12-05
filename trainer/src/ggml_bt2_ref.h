/*
 * Reference C99 / CUDA specification for Balanced Base-3 2-Trit GGML block types:
 *   - GGML_TYPE_BT2_0: Base-9 fixed-point division-free packing (54 bytes / 128 weights = 3.375 bpw)
 *   - GGML_TYPE_BT2_1: Dual-bitplane T-MAC layout (66 bytes / 128 weights = 4.125 bpw)
 *
 * Designed to pair with upstream llama.cpp's prism.hadamard online FWHT runtime
 * (PR #29600 + PR #33387 for LFM3, GGML_HINT_SRC0_IS_HADAMARD, fwht_cuda<512>).
 *
 * Mathematical basis (generalizing TQ1_0 PR #8151 from 3^5=243<2^8 to 9^5=59049<2^16):
 *   Each weight w = alpha * (3*q1 + q2) = alpha * n, with q1, q2 in {-1, 0, +1}, n in {-4..+4}.
 *   Shifted digit d = n + 4 in {0..8}.
 *   Packing 5 digits in uint16_t:
 *     i = (((d0*9 + d1)*9 + d2)*9 + d3)*9 + d4  in [0, 59048]
 *     q = (uint16_t)(((uint32_t)i * 65536u + 59048u) / 59049u)   // MUST use uint32_t!
 *   Division-free MSB-first unpacking (exhaustively verified over all 59,049 states):
 *     for k in 0..4: m = (uint32_t)r * 9u; d_k = (int)(m >> 16); r = (uint16_t)(m & 0xFFFFu);
 *   Tail 4 digits in uint16_t (9^4 = 6561 < 65536):
 *     q = (uint16_t)(((uint32_t)i * 65536u + 6560u) / 6561u)
 */
#ifndef GGML_BT2_REF_H
#define GGML_BT2_REF_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define QK_BT2 128

typedef uint16_t ggml_half_u16;

/*
 * BT2_0: 3.375 bpw exact balanced base-3 2-trit (group 128).
 * Structural isomorphism to block_tq1_0 (which stores 256 trits in 54 bytes):
 *   block_bt2_0 stores 128 x 2-trit weights (= 256 trits) in exactly 54 bytes!
 */
typedef struct {
    uint16_t qs[24];   /* 120 weights: 24 x 5 base-9 digits in fixed-point uint16 (48 bytes) */
    uint16_t qh[2];    /*   8 weights:  2 x 4 base-9 digits in fixed-point uint16 ( 4 bytes) */
    ggml_half_u16 d;   /* fp16 group-128 scale alpha                              ( 2 bytes) */
} block_bt2_0;
/* static_assert(sizeof(block_bt2_0) == 54, "wrong bt2_0 block size/padding"); */

/*
 * BT2_1: 4.125 bpw dual-bitplane T-MAC layout (group 128).
 * Stores q1 (most significant trit, weight 3) and q2 (least significant trit, weight 1)
 * as two power-of-two 2-bit planes (4 trits/byte) sharing ONE activation LUT table T_x.
 */
typedef struct {
    uint8_t q1[QK_BT2 / 4];  /* 32 bytes: 4 trits/byte, codes 0=-1, 1=0, 2=+1 */
    uint8_t q2[QK_BT2 / 4];  /* 32 bytes: 4 trits/byte, codes 0=-1, 1=0, 2=+1 */
    ggml_half_u16 d;         /*  2 bytes: fp16 group-128 scale alpha          */
} block_bt2_1;
/* static_assert(sizeof(block_bt2_1) == 66, "wrong bt2_1 block size/padding"); */

static inline uint16_t bt2_pack5_base9(const int8_t n[5]) {
    uint32_t i = 0;
    for (int k = 0; k < 5; ++k) {
        int d = (int)n[k] + 4; /* [0, 8] */
        if (d < 0) d = 0;
        if (d > 8) d = 8;
        i = i * 9u + (uint32_t)d;
    }
    /* uint32_t is MANDATORY: 59048 * 65536 = 3,869,769,728 > INT32_MAX */
    return (uint16_t)((i * 65536u + 59048u) / 59049u);
}

static inline uint16_t bt2_pack4_base9(const int8_t n[4]) {
    uint32_t i = 0;
    for (int k = 0; k < 4; ++k) {
        int d = (int)n[k] + 4;
        if (d < 0) d = 0;
        if (d > 8) d = 8;
        i = i * 9u + (uint32_t)d;
    }
    return (uint16_t)((i * 65536u + 6560u) / 6561u);
}

static inline void bt2_unpack5_base9(uint16_t q, int8_t out_d[5]) {
    /* Returns unsigned digits d_k in [0, 8]; balanced value is d_k - 4. */
    uint32_t r = q;
    for (int k = 0; k < 5; ++k) {
        uint32_t m = r * 9u;
        out_d[k] = (int8_t)(m >> 16);
        r = m & 0xFFFFu;
    }
}

static inline void bt2_unpack4_base9(uint16_t q, int8_t out_d[4]) {
    uint32_t r = q;
    for (int k = 0; k < 4; ++k) {
        uint32_t m = r * 9u;
        out_d[k] = (int8_t)(m >> 16);
        r = m & 0xFFFFu;
    }
}

/*
 * Constant-offset integer dot product with Q8_0 / Q8_K activations (mirrors PR #8151 optimization):
 *   sum_j (d_j - 4) * y_j = (sum_j d_j * y_j) - 4 * (sum_j y_j)
 * Avoids subtracting 4 from every unpacked digit inside the inner loop;
 * the precomputed Q8_K block sum bsums directly supplies sum_j y_j!
 */
static inline int32_t bt2_0_block_dot_i8(
    const block_bt2_0 * x,
    const int8_t      * y_qs,
    int32_t             y_sum /* precomputed sum_{j=0}^{127} y_qs[j] from Q8_K bsums */
) {
    int32_t acc = 0;
    int8_t d5[5];
    for (int g = 0; g < 24; ++g) {
        bt2_unpack5_base9(x->qs[g], d5);
        const int base = g * 5;
        acc += (int32_t)d5[0] * (int32_t)y_qs[base + 0]
             + (int32_t)d5[1] * (int32_t)y_qs[base + 1]
             + (int32_t)d5[2] * (int32_t)y_qs[base + 2]
             + (int32_t)d5[3] * (int32_t)y_qs[base + 3]
             + (int32_t)d5[4] * (int32_t)y_qs[base + 4];
    }
    int8_t d4[4];
    for (int g = 0; g < 2; ++g) {
        bt2_unpack4_base9(x->qh[g], d4);
        const int base = 120 + g * 4;
        acc += (int32_t)d4[0] * (int32_t)y_qs[base + 0]
             + (int32_t)d4[1] * (int32_t)y_qs[base + 1]
             + (int32_t)d4[2] * (int32_t)y_qs[base + 2]
             + (int32_t)d4[3] * (int32_t)y_qs[base + 3];
    }
    return acc - 4 * y_sum;
}

#endif /* GGML_BT2_REF_H */
