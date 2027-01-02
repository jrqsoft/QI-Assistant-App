/*
 * QI — Queiroz Intelligence (JRQ Soft)
 * qi_base3.c — Base-3 Shift+ADD Bare-Metal LLM Engine (.tdb3 Flash-as-RAM)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_base3.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define QI_B3_HAVE_NEON 1
#else
#  define QI_B3_HAVE_NEON 0
#endif

#if defined(__AVX2__)
#  include <immintrin.h>
#  define QI_B3_HAVE_AVX2 1
#else
#  define QI_B3_HAVE_AVX2 0
#endif

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* ---- Balanced Base-3 (3^3 = 27 levels: {-13..+13}) Block Quantizer ---- */

static inline void quantize_half32(const float *w, int bit_offset, qi_b3_block_t *blk, float *out_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(w[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        return;
    }
    float s = max_abs / 13.0f;
    /* 1-step least-squares scale refinement for optimal cosine fidelity */
    float inv_s = 1.0f / s;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(w[i] * inv_s);
        if (q > 13) q = 13;
        if (q < -13) q = -13;
        num += (double)w[i] * (double)q;
        den += (double)q * (double)q;
    }
    if (den > 0.0 && num > 0.0) s = (float)(num / den);
    inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
    *out_scale = s;

    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(w[i] * inv_s);
        if (q > 13) q = 13;
        if (q < -13) q = -13;

        /* Exact balanced Base-3 decomposition: q = t0 + 3*t1 + 9*t2, t_k in {-1, 0, +1} */
        int v = q;
        int t0 = ((v % 3) + 3) % 3;
        if (t0 == 2) t0 = -1;
        v = (v - t0) / 3;
        int t1 = ((v % 3) + 3) % 3;
        if (t1 == 2) t1 = -1;
        int t2 = (v - t1) / 3;

        uint64_t bit = UINT64_C(1) << (bit_offset + i);
        if (t0 > 0) blk->pos1 |= bit; else if (t0 < 0) blk->neg1 |= bit;
        if (t1 > 0) blk->pos3 |= bit; else if (t1 < 0) blk->neg3 |= bit;
        if (t2 > 0) blk->pos9 |= bit; else if (t2 < 0) blk->neg9 |= bit;
    }
}

void qi_b3_quantize_row(const float *src, size_t cols, qi_b3_block_t *dst_blocks) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float *w = src + b * QI_B3_BLOCK_SIZE;
        qi_b3_block_t blk;
        memset(&blk, 0, sizeof(blk));
        quantize_half32(w,      0,  &blk, &blk.scale_lo);
        quantize_half32(w + 32, 32, &blk, &blk.scale_hi);
        dst_blocks[b] = blk;
    }
}

void qi_b3_dequantize_row(const qi_b3_block_t *src_blocks, size_t cols, float *dst) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const qi_b3_block_t *blk = &src_blocks[b];
        float *out = dst + b * QI_B3_BLOCK_SIZE;
        for (size_t i = 0; i < QI_B3_BLOCK_SIZE; ++i) {
            int q = 0;
            if ((blk->pos1 >> i) & 1u) q += 1;
            if ((blk->neg1 >> i) & 1u) q -= 1;
            if ((blk->pos3 >> i) & 1u) q += 3;
            if ((blk->neg3 >> i) & 1u) q -= 3;
            if ((blk->pos9 >> i) & 1u) q += 9;
            if ((blk->neg9 >> i) & 1u) q -= 9;
            float s = (i < 32u) ? blk->scale_lo : blk->scale_hi;
            out[i] = (float)q * s;
        }
    }
}

/* ---- L1d 4-Weight Activation LUT Builder (Amortized Once Per Token!) ---- */

float qi_b3_prepare_lut4(const float *QI_RESTRICT x,
                         size_t len,
                         int16_t *QI_RESTRICT out_lut4) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(out_lut4, 0, (len / 4u) * 16u * sizeof(int16_t));
        return 0.0f;
    }

    /* Max quantized element = 2047 => max 4-element sum = 8188 (safe in int16_t!) */
    const float inv_scale = 2047.0f / max_abs;
    const float x_scale   = max_abs / 2047.0f;

    size_t n_groups = len / 4u;
    for (size_t g = 0; g < n_groups; ++g) {
        const float *xg = x + g * 4u;
        int16_t x0 = (int16_t)lrintf(xg[0] * inv_scale);
        int16_t x1 = (int16_t)lrintf(xg[1] * inv_scale);
        int16_t x2 = (int16_t)lrintf(xg[2] * inv_scale);
        int16_t x3 = (int16_t)lrintf(xg[3] * inv_scale);

        int16_t *L = out_lut4 + g * 16u;
        L[0]  = 0;
        L[1]  = x0;
        L[2]  = x1;
        L[3]  = (int16_t)(x0 + x1);
        L[4]  = x2;
        L[5]  = (int16_t)(x0 + x2);
        L[6]  = (int16_t)(x1 + x2);
        L[7]  = (int16_t)(x0 + x1 + x2);
        L[8]  = x3;
        L[9]  = (int16_t)(x0 + x3);
        L[10] = (int16_t)(x1 + x3);
        L[11] = (int16_t)(x0 + x1 + x3);
        L[12] = (int16_t)(x2 + x3);
        L[13] = (int16_t)(x0 + x2 + x3);
        L[14] = (int16_t)(x1 + x2 + x3);
        L[15] = (int16_t)(x0 + x1 + x2 + x3);
    }
    return x_scale;
}

/* ---- Bare-Metal Leaf Kernel: ZERO MUL, ZERO FLOAT, ZERO STACK SPILLS ---- */

QI_HOT static inline int64_t dot_half32_leaf(uint32_t pos1, uint32_t neg1,
                                             uint32_t pos3, uint32_t neg3,
                                             uint32_t pos9, uint32_t neg9,
                                             const int16_t *QI_RESTRICT L) {
    int32_t s1 = 0, s3 = 0, s9 = 0;
    for (unsigned g = 0; g < 8u; ++g) {
        s1 += (int32_t)L[pos1 & 15u] - (int32_t)L[neg1 & 15u];
        s3 += (int32_t)L[pos3 & 15u] - (int32_t)L[neg3 & 15u];
        s9 += (int32_t)L[pos9 & 15u] - (int32_t)L[neg9 & 15u];
        pos1 >>= 4; neg1 >>= 4;
        pos3 >>= 4; neg3 >>= 4;
        pos9 >>= 4; neg9 >>= 4;
        L += 16;
    }
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    int64_t r9 = (int64_t)s9;
    return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
}

QI_HOT QI_NOINLINE
int64_t qi_b3_dot_block_leaf(const qi_b3_block_t *QI_RESTRICT blk,
                             const int16_t *QI_RESTRICT lut4_block) {
    uint64_t pos1 = blk->pos1, neg1 = blk->neg1;
    uint64_t pos3 = blk->pos3, neg3 = blk->neg3;
    uint64_t pos9 = blk->pos9, neg9 = blk->neg9;

    int32_t s1 = 0, s3 = 0, s9 = 0;
    const int16_t *L = lut4_block;
    for (unsigned g = 0; g < 16u; ++g) {
        s1 += (int32_t)L[pos1 & 15u] - (int32_t)L[neg1 & 15u];
        s3 += (int32_t)L[pos3 & 15u] - (int32_t)L[neg3 & 15u];
        s9 += (int32_t)L[pos9 & 15u] - (int32_t)L[neg9 & 15u];
        pos1 >>= 4; neg1 >>= 4;
        pos3 >>= 4; neg3 >>= 4;
        pos9 >>= 4; neg9 >>= 4;
        L += 16;
    }
    /* Base-3 Shift+ADD reconstruction: s1 + 3*s3 + 9*s9 (0 MUL!) */
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    int64_t r9 = (int64_t)s9;
    return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
}

QI_HOT float qi_b3_dot_row(const qi_b3_block_t *QI_RESTRICT row_blocks,
                           size_t n_blocks,
                           const int16_t *QI_RESTRICT lut4,
                           float x_scale) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        if (b + 2u < n_blocks) {
            QI_PREFETCH_L1(&row_blocks[b + 2u]);
        }
        const qi_b3_block_t *blk = &row_blocks[b];
        const int16_t *Lb = lut4 + b * 256u;
        int64_t lo = dot_half32_leaf((uint32_t)blk->pos1, (uint32_t)blk->neg1,
                                     (uint32_t)blk->pos3, (uint32_t)blk->neg3,
                                     (uint32_t)blk->pos9, (uint32_t)blk->neg9,
                                     Lb);
        int64_t hi = dot_half32_leaf((uint32_t)(blk->pos1 >> 32), (uint32_t)(blk->neg1 >> 32),
                                     (uint32_t)(blk->pos3 >> 32), (uint32_t)(blk->neg3 >> 32),
                                     (uint32_t)(blk->pos9 >> 32), (uint32_t)(blk->neg9 >> 32),
                                     Lb + 128u);
        acc += (float)lo * blk->scale_lo + (float)hi * blk->scale_hi;
    }
    return acc * x_scale;
}

/* ============================================================================
 * Zero-Spill SIMD T-MAC int8_t 16-Row Engine (ARM64 NEON & x86_64 AVX2, 0 MUL)
 *
 * Compatible 100% with existing row-major .tdb3 v2 files AND existing st->lut4
 * scratchpad (`cols * 8` bytes >= `cols * 4` lut8 + `(cols/32) * 4` hscales).
 * ============================================================================ */

#if QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2

#define QI_LLM_TILE_KB 8u

typedef struct {
    float   scale_lo[16];
    float   scale_hi[16];
    uint8_t pn1[8][32];
    uint8_t pn3[8][32];
    uint8_t pn9[8][32];
} qi_llm_tile16_27_t; /* 896 bytes == 16 * sizeof(qi_b3_block_t) */

static inline int fast_round_i8(float v) {
    return (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}

/*
 * Pack per-32-element half-block int8_t LUT4 + float hscales directly inside
 * the caller's existing `int16_t *lut4_scratch` buffer (size >= cols * 8 bytes):
 *   - lut8    = (int8_t *)lut4_scratch                  (cols * 4 bytes)
 *   - hscales = (float *)((uint8_t *)lut4_scratch + cols * 4) ((cols / 32) * 4 bytes)
 * Returns 1 if any half-block is non-zero, 0 if entire vector is zero.
 */
static int prepare_lut4_i8_in_scratch(const float *QI_RESTRICT x,
                                      size_t len,
                                      int16_t *QI_RESTRICT lut4_scratch,
                                      const int8_t **out_lut8,
                                      const float **out_hscales) {
    int8_t *lut8 = (int8_t *)lut4_scratch;
    float *hscales = (float *)((uint8_t *)lut4_scratch + len * 4u);
    *out_lut8 = lut8;
    *out_hscales = hscales;

    const size_t n_halves = len / 32u;
    int any_nz = 0;
    for (size_t h = 0; h < n_halves; ++h) {
        const float *xh = x + h * 32u;
        int8_t *Lh = lut8 + h * 128u;
        float max_gsum = 0.0f;
        for (unsigned g = 0; g < 8u; ++g) {
            const float *xg = xh + g * 4u;
            float gs = fabsf(xg[0]) + fabsf(xg[1]) + fabsf(xg[2]) + fabsf(xg[3]);
            if (gs > max_gsum) max_gsum = gs;
        }
        if (max_gsum < 1e-12f) {
            hscales[h] = 0.0f;
            memset(Lh, 0, 128u);
            continue;
        }
        any_nz = 1;
        const float inv_s = 125.0f / max_gsum;
        hscales[h] = max_gsum / 125.0f;

        for (unsigned g = 0; g < 8u; ++g) {
            const float *xg = xh + g * 4u;
            int q0 = fast_round_i8(xg[0] * inv_s);
            int q1 = fast_round_i8(xg[1] * inv_s);
            int q2 = fast_round_i8(xg[2] * inv_s);
            int q3 = fast_round_i8(xg[3] * inv_s);
            int sa = (q0 < 0 ? -q0 : q0) + (q1 < 0 ? -q1 : q1)
                   + (q2 < 0 ? -q2 : q2) + (q3 < 0 ? -q3 : q3);
            while (sa > 127) {
                int *mx = &q0;
                int ma = q0 < 0 ? -q0 : q0;
                int a1 = q1 < 0 ? -q1 : q1; if (a1 > ma) { ma = a1; mx = &q1; }
                int a2 = q2 < 0 ? -q2 : q2; if (a2 > ma) { ma = a2; mx = &q2; }
                int a3 = q3 < 0 ? -q3 : q3; if (a3 > ma) { ma = a3; mx = &q3; }
                if (*mx > 0) (*mx)--; else if (*mx < 0) (*mx)++;
                sa--;
            }
            int8_t x0 = (int8_t)q0, x1 = (int8_t)q1, x2 = (int8_t)q2, x3 = (int8_t)q3;
            int8_t x01 = (int8_t)(x0 + x1), x23 = (int8_t)(x2 + x3);
            int8_t *L = Lh + g * 16u;
            L[0]  = 0;
            L[1]  = x0;
            L[2]  = x1;
            L[3]  = x01;
            L[4]  = x2;
            L[5]  = (int8_t)(x0 + x2);
            L[6]  = (int8_t)(x1 + x2);
            L[7]  = (int8_t)(x01 + x2);
            L[8]  = x3;
            L[9]  = (int8_t)(x0 + x3);
            L[10] = (int8_t)(x1 + x3);
            L[11] = (int8_t)(x01 + x3);
            L[12] = x23;
            L[13] = (int8_t)(x0 + x23);
            L[14] = (int8_t)(x1 + x23);
            L[15] = (int8_t)(x01 + x23);
        }
    }
    return any_nz;
}

/* Scalar tail row dot product reusing the exact same int8_t LUT + hscales */
QI_HOT static float dot_row_i8_scalar(const qi_b3_block_t *QI_RESTRICT row_blocks,
                                      size_t n_blocks,
                                      const int8_t *QI_RESTRICT lut8,
                                      const float *QI_RESTRICT hscales) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const qi_b3_block_t *blk = &row_blocks[b];
        const int8_t *Lb = lut8 + b * 256u;
        for (unsigned half = 0; half < 2u; ++half) {
            unsigned sh0 = half * 32u;
            uint32_t p1 = (uint32_t)(blk->pos1 >> sh0), n1 = (uint32_t)(blk->neg1 >> sh0);
            uint32_t p3 = (uint32_t)(blk->pos3 >> sh0), n3 = (uint32_t)(blk->neg3 >> sh0);
            uint32_t p9 = (uint32_t)(blk->pos9 >> sh0), n9 = (uint32_t)(blk->neg9 >> sh0);
            const int8_t *L = Lb + half * 128u;
            int32_t s1 = 0, s3 = 0, s9 = 0;
            for (unsigned g = 0; g < 8u; ++g) {
                s1 += (int32_t)L[p1 & 15u] - (int32_t)L[n1 & 15u];
                s3 += (int32_t)L[p3 & 15u] - (int32_t)L[n3 & 15u];
                s9 += (int32_t)L[p9 & 15u] - (int32_t)L[n9 & 15u];
                p1 >>= 4; n1 >>= 4;
                p3 >>= 4; n3 >>= 4;
                p9 >>= 4; n9 >>= 4;
                L += 16;
            }
            int32_t res = s1 + (s3 + (s3 << 1)) + (s9 + (s9 << 3));
            float sc = (half == 0u) ? blk->scale_lo : blk->scale_hi;
            acc += (float)res * (sc * hscales[b * 2u + half]);
        }
    }
    return acc;
}

#if QI_B3_HAVE_NEON
static inline void neon_trn_8x16_pn(uint8x16_t r0, uint8x16_t r1, uint8x16_t r2, uint8x16_t r3,
                                    uint8x16_t r4, uint8x16_t r5, uint8x16_t r6, uint8x16_t r7,
                                    uint8_t dst_pn[8][32], unsigned col_off) {
    uint8x16_t a0 = vtrn1q_u8(r0, r1), a1 = vtrn2q_u8(r0, r1);
    uint8x16_t a2 = vtrn1q_u8(r2, r3), a3 = vtrn2q_u8(r2, r3);
    uint8x16_t a4 = vtrn1q_u8(r4, r5), a5 = vtrn2q_u8(r4, r5);
    uint8x16_t a6 = vtrn1q_u8(r6, r7), a7 = vtrn2q_u8(r6, r7);

    uint32x4_t b0 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2)));
    uint32x4_t b2 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2)));
    uint32x4_t b1 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3)));
    uint32x4_t b3 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3)));
    uint32x4_t b4 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6)));
    uint32x4_t b6 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6)));
    uint32x4_t b5 = vreinterpretq_u32_u16(vtrn1q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7)));
    uint32x4_t b7 = vreinterpretq_u32_u16(vtrn2q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7)));

    uint8x16_t c0 = vreinterpretq_u8_u32(vtrn1q_u32(b0, b4));
    uint8x16_t c4 = vreinterpretq_u8_u32(vtrn2q_u32(b0, b4));
    uint8x16_t c1 = vreinterpretq_u8_u32(vtrn1q_u32(b1, b5));
    uint8x16_t c5 = vreinterpretq_u8_u32(vtrn2q_u32(b1, b5));
    uint8x16_t c2 = vreinterpretq_u8_u32(vtrn1q_u32(b2, b6));
    uint8x16_t c6 = vreinterpretq_u8_u32(vtrn2q_u32(b2, b6));
    uint8x16_t c3 = vreinterpretq_u8_u32(vtrn1q_u32(b3, b7));
    uint8x16_t c7 = vreinterpretq_u8_u32(vtrn2q_u32(b3, b7));

    vst1_u8(&dst_pn[0][col_off],       vget_low_u8(c0)); vst1_u8(&dst_pn[0][col_off + 16u], vget_high_u8(c0));
    vst1_u8(&dst_pn[1][col_off],       vget_low_u8(c1)); vst1_u8(&dst_pn[1][col_off + 16u], vget_high_u8(c1));
    vst1_u8(&dst_pn[2][col_off],       vget_low_u8(c2)); vst1_u8(&dst_pn[2][col_off + 16u], vget_high_u8(c2));
    vst1_u8(&dst_pn[3][col_off],       vget_low_u8(c3)); vst1_u8(&dst_pn[3][col_off + 16u], vget_high_u8(c3));
    vst1_u8(&dst_pn[4][col_off],       vget_low_u8(c4)); vst1_u8(&dst_pn[4][col_off + 16u], vget_high_u8(c4));
    vst1_u8(&dst_pn[5][col_off],       vget_low_u8(c5)); vst1_u8(&dst_pn[5][col_off + 16u], vget_high_u8(c5));
    vst1_u8(&dst_pn[6][col_off],       vget_low_u8(c6)); vst1_u8(&dst_pn[6][col_off + 16u], vget_high_u8(c6));
    vst1_u8(&dst_pn[7][col_off],       vget_low_u8(c7)); vst1_u8(&dst_pn[7][col_off + 16u], vget_high_u8(c7));
}
#endif

QI_NOINLINE static void repack_window_rm_to_tile16_27(const qi_b3_block_t *QI_RESTRICT rm_strip,
                                                      size_t n_blocks, size_t b0, size_t b_cnt,
                                                      qi_llm_tile16_27_t *QI_RESTRICT dst) {
    for (size_t i = 0; i < b_cnt; ++i) {
        size_t b = b0 + i;
        qi_llm_tile16_27_t *t = &dst[i];
#if QI_B3_HAVE_NEON
        const size_t row_stride = n_blocks * sizeof(qi_b3_block_t);
        const uint8_t *base = (const uint8_t *)&rm_strip[b];
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block_t *blk = (const qi_b3_block_t *)(base + (size_t)r * row_stride);
            t->scale_lo[r] = blk->scale_lo;
            t->scale_hi[r] = blk->scale_hi;
        }
        for (unsigned half_r = 0; half_r < 16u; half_r += 8u) {
            const uint8_t *p = base + (size_t)half_r * row_stride + offsetof(qi_b3_block_t, pos1);
            uint8x16_t r0 = vld1q_u8(p); p += row_stride;
            uint8x16_t r1 = vld1q_u8(p); p += row_stride;
            uint8x16_t r2 = vld1q_u8(p); p += row_stride;
            uint8x16_t r3 = vld1q_u8(p); p += row_stride;
            uint8x16_t r4 = vld1q_u8(p); p += row_stride;
            uint8x16_t r5 = vld1q_u8(p); p += row_stride;
            uint8x16_t r6 = vld1q_u8(p); p += row_stride;
            uint8x16_t r7 = vld1q_u8(p);
            neon_trn_8x16_pn(r0, r1, r2, r3, r4, r5, r6, r7, t->pn1, half_r);

            p = base + (size_t)half_r * row_stride + offsetof(qi_b3_block_t, pos3);
            r0 = vld1q_u8(p); p += row_stride;
            r1 = vld1q_u8(p); p += row_stride;
            r2 = vld1q_u8(p); p += row_stride;
            r3 = vld1q_u8(p); p += row_stride;
            r4 = vld1q_u8(p); p += row_stride;
            r5 = vld1q_u8(p); p += row_stride;
            r6 = vld1q_u8(p); p += row_stride;
            r7 = vld1q_u8(p);
            neon_trn_8x16_pn(r0, r1, r2, r3, r4, r5, r6, r7, t->pn3, half_r);

            p = base + (size_t)half_r * row_stride + offsetof(qi_b3_block_t, pos9);
            r0 = vld1q_u8(p); p += row_stride;
            r1 = vld1q_u8(p); p += row_stride;
            r2 = vld1q_u8(p); p += row_stride;
            r3 = vld1q_u8(p); p += row_stride;
            r4 = vld1q_u8(p); p += row_stride;
            r5 = vld1q_u8(p); p += row_stride;
            r6 = vld1q_u8(p); p += row_stride;
            r7 = vld1q_u8(p);
            neon_trn_8x16_pn(r0, r1, r2, r3, r4, r5, r6, r7, t->pn9, half_r);
        }
#else
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block_t *blk = &rm_strip[(size_t)r * n_blocks + b];
            t->scale_lo[r] = blk->scale_lo;
            t->scale_hi[r] = blk->scale_hi;
            uint64_t p1 = blk->pos1, n1 = blk->neg1;
            uint64_t p3 = blk->pos3, n3 = blk->neg3;
            uint64_t p9 = blk->pos9, n9 = blk->neg9;
            for (unsigned k = 0; k < 8u; ++k) {
                unsigned sh = k * 8u;
                t->pn1[k][r]       = (uint8_t)((p1 >> sh) & 0xFFu);
                t->pn1[k][r + 16u] = (uint8_t)((n1 >> sh) & 0xFFu);
                t->pn3[k][r]       = (uint8_t)((p3 >> sh) & 0xFFu);
                t->pn3[k][r + 16u] = (uint8_t)((n3 >> sh) & 0xFFu);
                t->pn9[k][r]       = (uint8_t)((p9 >> sh) & 0xFFu);
                t->pn9[k][r + 16u] = (uint8_t)((n9 >> sh) & 0xFFu);
            }
        }
#endif
    }
}

#if QI_B3_HAVE_NEON
/*
 * Audited Zero-Spill ARM64 NEON 1-Token B3-27 Leaf Kernel:
 *  - ZERO stp/ldp (0 push/pop!), ZERO [sp] spills, ZERO ldrb/strb, ZERO MUL!
 *  - Accumulates `at[0..15]` (1 single L1 cacheline) once per half-block so all
 *    18 live NEON regs stay strictly inside caller-saved v0..v7 / v16..v31!
 */
QI_HOT QI_NOINLINE static void neon_tmac_win_1tok_27_leaf(const qi_llm_tile16_27_t *QI_RESTRICT win,
                                                          size_t b_cnt,
                                                          const int8_t *QI_RESTRICT Lt,
                                                          const float *QI_RESTRICT hst,
                                                          float *QI_RESTRICT at) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (size_t bi = 0; bi < b_cnt; ++bi) {
        const qi_llm_tile16_27_t *t = &win[bi];
        for (unsigned half = 0; half < 2u; ++half) {
            const size_t loff = bi * 256u + half * 128u;
            const unsigned k_base = half * 4u;
            int16x8_t s1l = vdupq_n_s16(0), s1h = vdupq_n_s16(0);
            int16x8_t s3l = vdupq_n_s16(0), s3h = vdupq_n_s16(0);
            int16x8_t s9l = vdupq_n_s16(0), s9h = vdupq_n_s16(0);

            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned k = k_base + j;
                int8x16_t la = vld1q_s8(Lt + loff + j * 32u);
                int8x16_t lb = vld1q_s8(Lt + loff + j * 32u + 16u);
#define NEON_LLM_TMAC_27(PN32, AL, AH) do {                                        \
    uint8x16_t bp = vld1q_u8((PN32) + 0), bn = vld1q_u8((PN32) + 16);              \
    int8x16_t d0 = vsubq_s8(vqtbl1q_s8(la, vandq_u8(bp, mask0f)),                  \
                            vqtbl1q_s8(la, vandq_u8(bn, mask0f)));                 \
    int8x16_t d1 = vsubq_s8(vqtbl1q_s8(lb, vshrq_n_u8(bp, 4)),                     \
                            vqtbl1q_s8(lb, vshrq_n_u8(bn, 4)));                    \
    AL = vaddq_s16(AL, vaddl_s8(vget_low_s8(d0), vget_low_s8(d1)));                \
    AH = vaddq_s16(AH, vaddl_high_s8(d0, d1));                                     \
} while (0)
                NEON_LLM_TMAC_27(t->pn1[k], s1l, s1h);
                NEON_LLM_TMAC_27(t->pn3[k], s3l, s3h);
                NEON_LLM_TMAC_27(t->pn9[k], s9l, s9h);
#undef NEON_LLM_TMAC_27
            }

            int16x8_t rl = vaddq_s16(vaddq_s16(s1l, vaddq_s16(s3l, vshlq_n_s16(s3l, 1))),
                                     vaddq_s16(s9l, vshlq_n_s16(s9l, 3)));
            int16x8_t rh = vaddq_s16(vaddq_s16(s1h, vaddq_s16(s3h, vshlq_n_s16(s3h, 1))),
                                     vaddq_s16(s9h, vshlq_n_s16(s9h, 3)));
            const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
            float32x4_t xs = vdupq_n_f32(hst[bi * 2u + half]);
            vst1q_f32(at + 0,  vfmaq_f32(vld1q_f32(at + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rl))), vmulq_f32(vld1q_f32(sc + 0),  xs)));
            vst1q_f32(at + 4,  vfmaq_f32(vld1q_f32(at + 4),  vcvtq_f32_s32(vmovl_high_s16(rl)),          vmulq_f32(vld1q_f32(sc + 4),  xs)));
            vst1q_f32(at + 8,  vfmaq_f32(vld1q_f32(at + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rh))), vmulq_f32(vld1q_f32(sc + 8),  xs)));
            vst1q_f32(at + 12, vfmaq_f32(vld1q_f32(at + 12), vcvtq_f32_s32(vmovl_high_s16(rh)),          vmulq_f32(vld1q_f32(sc + 12), xs)));
        }
    }
}

QI_HOT static void simd_tmac_strip16_1tok(const qi_b3_block_t *QI_RESTRICT rm_strip,
                                          size_t n_blocks,
                                          const int8_t *QI_RESTRICT lut8,
                                          const float *QI_RESTRICT hscales,
                                          float *QI_RESTRICT out16) {
    float acc[16];
    memset(acc, 0, sizeof(acc));
    qi_llm_tile16_27_t tmp_win[QI_LLM_TILE_KB];
    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_LLM_TILE_KB) {
        const size_t b_cnt = (b0 + QI_LLM_TILE_KB < n_blocks) ? QI_LLM_TILE_KB : (n_blocks - b0);
        repack_window_rm_to_tile16_27(rm_strip, n_blocks, b0, b_cnt, tmp_win);
        neon_tmac_win_1tok_27_leaf(tmp_win, b_cnt, lut8 + b0 * 256u, hscales + b0 * 2u, acc);
    }
    memcpy(out16, acc, sizeof(acc));
}

/*
 * Audited Zero-Loop-Spill ARM64 NEON 2-Token B3-27 Leaf Kernel for Batched Prefill:
 * Each 256-bit weight load (ldp q, q) feeds 2 tokens at once inside tmp_win[8]!
 */
QI_HOT QI_NOINLINE static void neon_tmac_win_2tok_27_leaf(const qi_llm_tile16_27_t *QI_RESTRICT win,
                                                          size_t b_cnt,
                                                          const int8_t *QI_RESTRICT L0,
                                                          const int8_t *QI_RESTRICT L1,
                                                          const float *QI_RESTRICT hs0,
                                                          const float *QI_RESTRICT hs1,
                                                          float *QI_RESTRICT at0,
                                                          float *QI_RESTRICT at1) {
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (size_t bi = 0; bi < b_cnt; ++bi) {
        const qi_llm_tile16_27_t *t = &win[bi];
        for (unsigned half = 0; half < 2u; ++half) {
            const size_t loff = bi * 256u + half * 128u;
            const unsigned k_base = half * 4u;

            int16x8_t s1_0l = vdupq_n_s16(0), s1_0h = vdupq_n_s16(0);
            int16x8_t s1_1l = vdupq_n_s16(0), s1_1h = vdupq_n_s16(0);
            int16x8_t s3_0l = vdupq_n_s16(0), s3_0h = vdupq_n_s16(0);
            int16x8_t s3_1l = vdupq_n_s16(0), s3_1h = vdupq_n_s16(0);
            int16x8_t s9_0l = vdupq_n_s16(0), s9_0h = vdupq_n_s16(0);
            int16x8_t s9_1l = vdupq_n_s16(0), s9_1h = vdupq_n_s16(0);

            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned k = k_base + j;
                const size_t goff = loff + j * 32u;
                int8x16_t l0a = vld1q_s8(L0 + goff), l0b = vld1q_s8(L0 + goff + 16u);
                int8x16_t l1a = vld1q_s8(L1 + goff), l1b = vld1q_s8(L1 + goff + 16u);

#define NEON_LLM_TMAC_2T27(PN32, A0L, A0H, A1L, A1H) do {                          \
    uint8x16_t bp = vld1q_u8((PN32) + 0), bn = vld1q_u8((PN32) + 16);              \
    uint8x16_t p0 = vandq_u8(bp, mask0f), n0 = vandq_u8(bn, mask0f);               \
    uint8x16_t p1 = vshrq_n_u8(bp, 4),    n1 = vshrq_n_u8(bn, 4);                  \
    int8x16_t d0a = vsubq_s8(vqtbl1q_s8(l0a, p0), vqtbl1q_s8(l0a, n0));            \
    int8x16_t d0b = vsubq_s8(vqtbl1q_s8(l0b, p1), vqtbl1q_s8(l0b, n1));            \
    A0L = vaddq_s16(A0L, vaddl_s8(vget_low_s8(d0a), vget_low_s8(d0b)));            \
    A0H = vaddq_s16(A0H, vaddl_high_s8(d0a, d0b));                                 \
    int8x16_t d1a = vsubq_s8(vqtbl1q_s8(l1a, p0), vqtbl1q_s8(l1a, n0));            \
    int8x16_t d1b = vsubq_s8(vqtbl1q_s8(l1b, p1), vqtbl1q_s8(l1b, n1));            \
    A1L = vaddq_s16(A1L, vaddl_s8(vget_low_s8(d1a), vget_low_s8(d1b)));            \
    A1H = vaddq_s16(A1H, vaddl_high_s8(d1a, d1b));                                 \
} while (0)
                NEON_LLM_TMAC_2T27(t->pn1[k], s1_0l, s1_0h, s1_1l, s1_1h);
                NEON_LLM_TMAC_2T27(t->pn3[k], s3_0l, s3_0h, s3_1l, s3_1h);
                NEON_LLM_TMAC_2T27(t->pn9[k], s9_0l, s9_0h, s9_1l, s9_1h);
#undef NEON_LLM_TMAC_2T27
            }

            const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
            float32x4_t sc0 = vld1q_f32(sc + 0),  sc1 = vld1q_f32(sc + 4);
            float32x4_t sc2 = vld1q_f32(sc + 8),  sc3 = vld1q_f32(sc + 12);
            const size_t hi_idx = bi * 2u + half;

#define NEON_LLM_ACC27(AT, S1L, S1H, S3L, S3H, S9L, S9H, XHS) do {                 \
    int16x8_t rl = vaddq_s16(vaddq_s16((S1L), vaddq_s16((S3L), vshlq_n_s16((S3L), 1))), \
                             vaddq_s16((S9L), vshlq_n_s16((S9L), 3)));             \
    int16x8_t rh = vaddq_s16(vaddq_s16((S1H), vaddq_s16((S3H), vshlq_n_s16((S3H), 1))), \
                             vaddq_s16((S9H), vshlq_n_s16((S9H), 3)));             \
    float32x4_t xs = vdupq_n_f32((XHS));                                           \
    vst1q_f32((AT) + 0,  vfmaq_f32(vld1q_f32((AT) + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rl))), vmulq_f32(sc0, xs))); \
    vst1q_f32((AT) + 4,  vfmaq_f32(vld1q_f32((AT) + 4),  vcvtq_f32_s32(vmovl_high_s16(rl)),          vmulq_f32(sc1, xs))); \
    vst1q_f32((AT) + 8,  vfmaq_f32(vld1q_f32((AT) + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rh))), vmulq_f32(sc2, xs))); \
    vst1q_f32((AT) + 12, vfmaq_f32(vld1q_f32((AT) + 12), vcvtq_f32_s32(vmovl_high_s16(rh)),          vmulq_f32(sc3, xs))); \
} while (0)
            NEON_LLM_ACC27(at0, s1_0l, s1_0h, s3_0l, s3_0h, s9_0l, s9_0h, hs0[hi_idx]);
            NEON_LLM_ACC27(at1, s1_1l, s1_1h, s3_1l, s3_1h, s9_1l, s9_1h, hs1[hi_idx]);
#undef NEON_LLM_ACC27
        }
    }
}

QI_HOT static void simd_tmac_strip16_mtok(const qi_b3_block_t *QI_RESTRICT rm_strip,
                                          size_t n_blocks,
                                          const int8_t *QI_RESTRICT all_lut8,
                                          size_t lut8_stride,
                                          const float *QI_RESTRICT all_hscales,
                                          size_t hscale_stride,
                                          uint32_t M,
                                          uint32_t total_rows,
                                          uint32_t r0,
                                          float *QI_RESTRICT Y) {
    float acc[16 * 16]; /* M <= 16 */
    memset(acc, 0, (size_t)M * 16u * sizeof(float));
    qi_llm_tile16_27_t tmp_win[QI_LLM_TILE_KB];
    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_LLM_TILE_KB) {
        const size_t b_cnt = (b0 + QI_LLM_TILE_KB < n_blocks) ? QI_LLM_TILE_KB : (n_blocks - b0);
        repack_window_rm_to_tile16_27(rm_strip, n_blocks, b0, b_cnt, tmp_win);
        uint32_t tok = 0;
        for (; tok + 2u <= M; tok += 2u) {
            neon_tmac_win_2tok_27_leaf(
                tmp_win, b_cnt,
                all_lut8 + (size_t)(tok + 0u) * lut8_stride + b0 * 256u,
                all_lut8 + (size_t)(tok + 1u) * lut8_stride + b0 * 256u,
                all_hscales + (size_t)(tok + 0u) * hscale_stride + b0 * 2u,
                all_hscales + (size_t)(tok + 1u) * hscale_stride + b0 * 2u,
                acc + (size_t)(tok + 0u) * 16u,
                acc + (size_t)(tok + 1u) * 16u);
        }
        for (; tok < M; ++tok) {
            neon_tmac_win_1tok_27_leaf(
                tmp_win, b_cnt,
                all_lut8 + (size_t)tok * lut8_stride + b0 * 256u,
                all_hscales + (size_t)tok * hscale_stride + b0 * 2u,
                acc + (size_t)tok * 16u);
        }
    }
    for (uint32_t tok = 0; tok < M; ++tok) {
        memcpy(Y + (size_t)tok * total_rows + r0, acc + (size_t)tok * 16u, 16u * sizeof(float));
    }
}
#elif QI_B3_HAVE_AVX2
QI_HOT QI_NOINLINE static void avx2_tmac_win_1tok_27_leaf(const qi_llm_tile16_27_t *QI_RESTRICT win,
                                                          size_t b_cnt,
                                                          const int8_t *QI_RESTRICT Lt,
                                                          const float *QI_RESTRICT hst,
                                                          float *QI_RESTRICT at) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256 a0 = _mm256_loadu_ps(at + 0);
    __m256 a1 = _mm256_loadu_ps(at + 8);
    for (size_t bi = 0; bi < b_cnt; ++bi) {
        const qi_llm_tile16_27_t *t = &win[bi];
        for (unsigned half = 0; half < 2u; ++half) {
            const size_t loff = bi * 256u + half * 128u;
            const unsigned k_base = half * 4u;
            __m256i s1 = _mm256_setzero_si256();
            __m256i s3 = _mm256_setzero_si256();
            __m256i s9 = _mm256_setzero_si256();

            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned k = k_base + j;
                const size_t goff = loff + j * 32u;
                __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(Lt + goff)));
                __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(Lt + goff + 16u)));
#define AVX2_LLM_TMAC_27(PN32, ACC) do {                                           \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                     \
    __m256i v0 = _mm256_shuffle_epi8(la, _mm256_and_si256(raw, mask0f));           \
    __m256i v1 = _mm256_shuffle_epi8(lb, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f)); \
    __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
    __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
    ACC = _mm256_add_epi16(ACC, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
} while (0)
                AVX2_LLM_TMAC_27(t->pn1[k], s1);
                AVX2_LLM_TMAC_27(t->pn3[k], s3);
                AVX2_LLM_TMAC_27(t->pn9[k], s9);
#undef AVX2_LLM_TMAC_27
            }

            __m256i r16 = _mm256_add_epi16(
                _mm256_add_epi16(s1, _mm256_add_epi16(s3, _mm256_slli_epi16(s3, 1))),
                _mm256_add_epi16(s9, _mm256_slli_epi16(s9, 3)));
            const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
            __m256 xs = _mm256_set1_ps(hst[bi * 2u + half]);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(r16))),
                                                 _mm256_mul_ps(_mm256_loadu_ps(sc + 0), xs)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(r16, 1))),
                                                 _mm256_mul_ps(_mm256_loadu_ps(sc + 8), xs)));
        }
    }
    _mm256_storeu_ps(at + 0, a0);
    _mm256_storeu_ps(at + 8, a1);
}

QI_HOT static void simd_tmac_strip16_1tok(const qi_b3_block_t *QI_RESTRICT rm_strip,
                                          size_t n_blocks,
                                          const int8_t *QI_RESTRICT lut8,
                                          const float *QI_RESTRICT hscales,
                                          float *QI_RESTRICT out16) {
    float acc[16];
    memset(acc, 0, sizeof(acc));
    qi_llm_tile16_27_t tmp_win[QI_LLM_TILE_KB];
    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_LLM_TILE_KB) {
        const size_t b_cnt = (b0 + QI_LLM_TILE_KB < n_blocks) ? QI_LLM_TILE_KB : (n_blocks - b0);
        repack_window_rm_to_tile16_27(rm_strip, n_blocks, b0, b_cnt, tmp_win);
        avx2_tmac_win_1tok_27_leaf(tmp_win, b_cnt, lut8 + b0 * 256u, hscales + b0 * 2u, acc);
    }
    memcpy(out16, acc, sizeof(acc));
}

QI_HOT static void simd_tmac_strip16_mtok(const qi_b3_block_t *QI_RESTRICT rm_strip,
                                          size_t n_blocks,
                                          const int8_t *QI_RESTRICT all_lut8,
                                          size_t lut8_stride,
                                          const float *QI_RESTRICT all_hscales,
                                          size_t hscale_stride,
                                          uint32_t M,
                                          uint32_t total_rows,
                                          uint32_t r0,
                                          float *QI_RESTRICT Y) {
    float acc[16 * 16]; /* M <= 16 */
    memset(acc, 0, (size_t)M * 16u * sizeof(float));
    qi_llm_tile16_27_t tmp_win[QI_LLM_TILE_KB];
    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_LLM_TILE_KB) {
        const size_t b_cnt = (b0 + QI_LLM_TILE_KB < n_blocks) ? QI_LLM_TILE_KB : (n_blocks - b0);
        repack_window_rm_to_tile16_27(rm_strip, n_blocks, b0, b_cnt, tmp_win);
        for (uint32_t tok = 0; tok < M; ++tok) {
            avx2_tmac_win_1tok_27_leaf(
                tmp_win, b_cnt,
                all_lut8 + (size_t)tok * lut8_stride + b0 * 256u,
                all_hscales + (size_t)tok * hscale_stride + b0 * 2u,
                acc + (size_t)tok * 16u);
        }
    }
    for (uint32_t tok = 0; tok < M; ++tok) {
        memcpy(Y + (size_t)tok * total_rows + r0, acc + (size_t)tok * 16u, 16u * sizeof(float));
    }
}
#endif

#endif /* QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2 */

/* ---- Persistent Top-Down Pinned Worker Pool (Lock-Free big.LITTLE Work-Stealing!) ---- */

#define QI_B3_MAX_THREADS 16u

typedef struct {
    const qi_b3_mat_t *W;
    const int16_t     *lut4;         /* Scalar fallback LUT4 */
    float              x_scale;      /* Scalar fallback x_scale */
    const int8_t      *lut8;         /* SIMD T-MAC i8 LUT8 [M][lut8_stride] */
    const float       *hscales;      /* SIMD T-MAC i8 scales [M][hscale_stride] */
    size_t             lut8_stride;
    size_t             hscale_stride;
    float             *out;          /* [M][W->rows] */
    uint32_t           M;
    uint32_t           n_active;
    uint32_t           n_strips;
    uint32_t           step;
    int                use_tmac;
} qi_pool_task_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[QI_B3_MAX_THREADS];
    int             cpus[QI_B3_MAX_THREADS];
    uint32_t        worker_count;
    uint64_t        gen;
    uint32_t        pending;
    uint32_t        strip_cursor;
    int             initialized;
    qi_pool_task_t  task;
} qi_b3_pool_t;

static qi_b3_pool_t g_b3_pool;

static void run_gemv_strip_range(const qi_pool_task_t *t, uint32_t s_start, uint32_t s_end) {
    const uint32_t rows = t->W->rows;
    const size_t n_blocks = t->W->cols / QI_B3_BLOCK_SIZE;
    for (uint32_t s = s_start; s < s_end; ++s) {
        const uint32_t r0 = s * 16u;
        if (r0 >= rows) break;
        uint32_t r1 = r0 + 16u;
        if (r1 > rows) r1 = rows;
#if QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2
        if (t->use_tmac) {
            if (t->M <= 1u) {
                if (r1 - r0 == 16u) {
                    simd_tmac_strip16_1tok(t->W->blocks + (size_t)r0 * n_blocks,
                                           n_blocks, t->lut8, t->hscales, t->out + r0);
                } else {
                    for (uint32_t r = r0; r < r1; ++r) {
                        t->out[r] = dot_row_i8_scalar(t->W->blocks + (size_t)r * n_blocks,
                                                      n_blocks, t->lut8, t->hscales);
                    }
                }
            } else {
                if (r1 - r0 == 16u) {
                    simd_tmac_strip16_mtok(t->W->blocks + (size_t)r0 * n_blocks,
                                           n_blocks, t->lut8, t->lut8_stride,
                                           t->hscales, t->hscale_stride,
                                           t->M, rows, r0, t->out);
                } else {
                    for (uint32_t tok = 0; tok < t->M; ++tok) {
                        const int8_t *Lt = t->lut8 + (size_t)tok * t->lut8_stride;
                        const float *hst = t->hscales + (size_t)tok * t->hscale_stride;
                        float *yo = t->out + (size_t)tok * rows;
                        for (uint32_t r = r0; r < r1; ++r) {
                            yo[r] = dot_row_i8_scalar(t->W->blocks + (size_t)r * n_blocks,
                                                      n_blocks, Lt, hst);
                        }
                    }
                }
            }
            continue;
        }
#endif
        for (uint32_t r = r0; r < r1; ++r) {
            t->out[r] = qi_b3_dot_row(t->W->blocks + (size_t)r * n_blocks,
                                      n_blocks, t->lut4, t->x_scale);
        }
    }
}

static void run_gemv_worksteal(const qi_pool_task_t *t) {
    const uint32_t total = t->n_strips;
    const uint32_t step  = t->step;
    for (;;) {
        uint32_t s0 = __atomic_fetch_add(&g_b3_pool.strip_cursor, step, __ATOMIC_RELAXED);
        if (s0 >= total) break;
        uint32_t s1 = s0 + step;
        if (s1 > total) s1 = total;
        run_gemv_strip_range(t, s0, s1);
    }
}

typedef struct {
    uint32_t tid;
} qi_worker_arg_t;

static qi_worker_arg_t g_worker_args[QI_B3_MAX_THREADS];

static void *pool_worker_main(void *arg) {
    uint32_t tid = ((qi_worker_arg_t *)arg)->tid;
    if (g_b3_pool.cpus[tid] >= 0) {
        qi_bm_pin_current_thread(g_b3_pool.cpus[tid]);
    }
    uint64_t my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_b3_pool.mu);
        while (g_b3_pool.gen == my_gen) {
            pthread_cond_wait(&g_b3_pool.cv_work, &g_b3_pool.mu);
        }
        my_gen = g_b3_pool.gen;
        qi_pool_task_t local_task = g_b3_pool.task;
        pthread_mutex_unlock(&g_b3_pool.mu);

        if (tid < local_task.n_active) {
            run_gemv_worksteal(&local_task);
        }

        pthread_mutex_lock(&g_b3_pool.mu);
        if (--g_b3_pool.pending == 0u) {
            pthread_cond_signal(&g_b3_pool.cv_done);
        }
        pthread_mutex_unlock(&g_b3_pool.mu);
    }
    return NULL;
}

static void ensure_pool_threads(uint32_t wanted) {
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t max_safe = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (max_safe > QI_B3_MAX_THREADS) max_safe = QI_B3_MAX_THREADS;
    if (wanted > max_safe) wanted = max_safe;
    if (wanted <= 1u) return;

    if (!g_b3_pool.initialized) {
        pthread_mutex_init(&g_b3_pool.mu, NULL);
        pthread_cond_init(&g_b3_pool.cv_work, NULL);
        pthread_cond_init(&g_b3_pool.cv_done, NULL);
        g_b3_pool.worker_count = 1u; /* tid 0 is calling thread */
        g_b3_pool.initialized = 1;
        qi_bm_pick_top_down_cpus(g_b3_pool.cpus, (int)QI_B3_MAX_THREADS);
    }
    while (g_b3_pool.worker_count < wanted) {
        uint32_t tid = g_b3_pool.worker_count;
        g_worker_args[tid].tid = tid;
        if (pthread_create(&g_b3_pool.threads[tid], NULL, pool_worker_main, &g_worker_args[tid]) != 0) {
            break;
        }
        pthread_detach(g_b3_pool.threads[tid]);
        g_b3_pool.worker_count++;
    }
}

static void dispatch_gemv_task(const qi_pool_task_t *task_in, uint32_t n_threads) {
    const uint32_t n_strips = (task_in->W->rows + 15u) / 16u;
    qi_pool_task_t t = *task_in;
    t.n_strips = n_strips;
    t.step = 1u;

    if (n_threads <= 1u || n_strips < 4u) {
        run_gemv_strip_range(&t, 0u, n_strips);
        return;
    }

    ensure_pool_threads(n_threads);
    uint32_t active = n_threads;
    if (active > g_b3_pool.worker_count) active = g_b3_pool.worker_count;
    if (active > n_strips) active = n_strips;
    if (active <= 1u) {
        run_gemv_strip_range(&t, 0u, n_strips);
        return;
    }

    /* Fine-grained atomic work-stealing: fast Prime/Big cores steal more strips! */
    uint32_t step = 1u;
    if (n_strips >= active * 16u) step = 4u;
    else if (n_strips >= active * 6u) step = 2u;

    pthread_mutex_lock(&g_b3_pool.mu);
    t.n_active            = active;
    t.step                = step;
    g_b3_pool.task        = t;
    __atomic_store_n(&g_b3_pool.strip_cursor, 0u, __ATOMIC_RELAXED);
    g_b3_pool.pending     = g_b3_pool.worker_count - 1u;
    g_b3_pool.gen++;
    pthread_cond_broadcast(&g_b3_pool.cv_work);
    pthread_mutex_unlock(&g_b3_pool.mu);

    run_gemv_worksteal(&t);

    pthread_mutex_lock(&g_b3_pool.mu);
    while (g_b3_pool.pending > 0u) {
        pthread_cond_wait(&g_b3_pool.cv_done, &g_b3_pool.mu);
    }
    pthread_mutex_unlock(&g_b3_pool.mu);
}

#if QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2
static void qi_b3_gemv_with_lut8(const qi_b3_mat_t *W,
                                 const int8_t *QI_RESTRICT lut8,
                                 const float *QI_RESTRICT hscales,
                                 int any_nz,
                                 float *QI_RESTRICT out,
                                 uint32_t n_threads) {
    if (!W || !W->blocks || W->rows == 0 || W->cols == 0) return;
    if (!any_nz) {
        memset(out, 0, (size_t)W->rows * sizeof(float));
        return;
    }
    qi_pool_task_t t;
    memset(&t, 0, sizeof(t));
    t.W        = W;
    t.lut8     = lut8;
    t.hscales  = hscales;
    t.out      = out;
    t.M        = 1u;
    t.use_tmac = 1;
    dispatch_gemv_task(&t, n_threads);
}

static void prepare_lut4_i8_batch(const float *QI_RESTRICT X,
                                  uint32_t M,
                                  size_t len,
                                  int8_t *QI_RESTRICT all_lut8,
                                  float *QI_RESTRICT all_hscales) {
    const size_t lut8_stride = len * 4u;
    const size_t hs_stride   = len / 32u;
    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *x = X + (size_t)tok * len;
        int8_t *lut8 = all_lut8 + (size_t)tok * lut8_stride;
        float *hscales = all_hscales + (size_t)tok * hs_stride;
        const size_t n_halves = len / 32u;
        for (size_t h = 0; h < n_halves; ++h) {
            const float *xh = x + h * 32u;
            int8_t *Lh = lut8 + h * 128u;
            float max_gsum = 0.0f;
            for (unsigned g = 0; g < 8u; ++g) {
                const float *xg = xh + g * 4u;
                float gs = fabsf(xg[0]) + fabsf(xg[1]) + fabsf(xg[2]) + fabsf(xg[3]);
                if (gs > max_gsum) max_gsum = gs;
            }
            if (max_gsum < 1e-12f) {
                hscales[h] = 0.0f;
                memset(Lh, 0, 128u);
                continue;
            }
            const float inv_s = 125.0f / max_gsum;
            hscales[h] = max_gsum / 125.0f;
            for (unsigned g = 0; g < 8u; ++g) {
                const float *xg = xh + g * 4u;
                int q0 = fast_round_i8(xg[0] * inv_s);
                int q1 = fast_round_i8(xg[1] * inv_s);
                int q2 = fast_round_i8(xg[2] * inv_s);
                int q3 = fast_round_i8(xg[3] * inv_s);
                int sa = (q0 < 0 ? -q0 : q0) + (q1 < 0 ? -q1 : q1)
                       + (q2 < 0 ? -q2 : q2) + (q3 < 0 ? -q3 : q3);
                while (sa > 127) {
                    int *mx = &q0;
                    int ma = q0 < 0 ? -q0 : q0;
                    int a1 = q1 < 0 ? -q1 : q1; if (a1 > ma) { ma = a1; mx = &q1; }
                    int a2 = q2 < 0 ? -q2 : q2; if (a2 > ma) { ma = a2; mx = &q2; }
                    int a3 = q3 < 0 ? -q3 : q3; if (a3 > ma) { ma = a3; mx = &q3; }
                    if (*mx > 0) (*mx)--; else if (*mx < 0) (*mx)++;
                    sa--;
                }
                int8_t x0 = (int8_t)q0, x1 = (int8_t)q1, x2 = (int8_t)q2, x3 = (int8_t)q3;
                int8_t x01 = (int8_t)(x0 + x1), x23 = (int8_t)(x2 + x3);
                int8_t *L = Lh + g * 16u;
                L[0]  = 0;
                L[1]  = x0;
                L[2]  = x1;
                L[3]  = x01;
                L[4]  = x2;
                L[5]  = (int8_t)(x0 + x2);
                L[6]  = (int8_t)(x1 + x2);
                L[7]  = (int8_t)(x01 + x2);
                L[8]  = x3;
                L[9]  = (int8_t)(x0 + x3);
                L[10] = (int8_t)(x1 + x3);
                L[11] = (int8_t)(x01 + x3);
                L[12] = x23;
                L[13] = (int8_t)(x0 + x23);
                L[14] = (int8_t)(x1 + x23);
                L[15] = (int8_t)(x01 + x23);
            }
        }
    }
}

static void qi_b3_gemm_batch_lut8(const qi_b3_mat_t *W,
                                  const int8_t *QI_RESTRICT all_lut8,
                                  const float *QI_RESTRICT all_hscales,
                                  uint32_t M,
                                  float *QI_RESTRICT Y,
                                  uint32_t n_threads) {
    if (!W || !W->blocks || W->rows == 0 || W->cols == 0 || M == 0) return;
    qi_pool_task_t t;
    memset(&t, 0, sizeof(t));
    t.W             = W;
    t.lut8          = all_lut8;
    t.hscales       = all_hscales;
    t.lut8_stride   = (size_t)W->cols * 4u;
    t.hscale_stride = (size_t)(W->cols / 32u);
    t.out           = Y;
    t.M             = M;
    t.use_tmac      = 1;
    dispatch_gemv_task(&t, n_threads);
}
#else
static void qi_b3_gemv_with_lut(const qi_b3_mat_t *W,
                                const int16_t *QI_RESTRICT lut4,
                                float x_scale,
                                float *QI_RESTRICT out,
                                uint32_t n_threads) {
    if (!W || !W->blocks || W->rows == 0 || W->cols == 0) return;
    if (x_scale == 0.0f) {
        memset(out, 0, (size_t)W->rows * sizeof(float));
        return;
    }
    qi_pool_task_t t;
    memset(&t, 0, sizeof(t));
    t.W        = W;
    t.lut4     = lut4;
    t.x_scale  = x_scale;
    t.out      = out;
    t.use_tmac = 0;
    dispatch_gemv_task(&t, n_threads);
}
#endif

void qi_b3_gemv(const qi_b3_mat_t *W,
                const float *QI_RESTRICT x,
                float *QI_RESTRICT out,
                int16_t *QI_RESTRICT lut4_scratch,
                uint32_t n_threads) {
    if (!W || !W->blocks || W->rows == 0 || W->cols == 0) return;
#if QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2
    const int8_t *lut8 = NULL;
    const float *hscales = NULL;
    int nz = prepare_lut4_i8_in_scratch(x, W->cols, lut4_scratch, &lut8, &hscales);
    qi_b3_gemv_with_lut8(W, lut8, hscales, nz, out, n_threads);
#else
    float x_scale = qi_b3_prepare_lut4(x, W->cols, lut4_scratch);
    qi_b3_gemv_with_lut(W, lut4_scratch, x_scale, out, n_threads);
#endif
}

/* ---- .tdb3 File Layout & Flash-as-RAM Mmap Loader ---- */

static uint64_t mat_bytes_aligned(uint32_t rows, uint32_t cols) {
    uint64_t raw = (uint64_t)rows * (uint64_t)(cols / QI_B3_BLOCK_SIZE) * sizeof(qi_b3_block_t);
    return align_up_u64(raw, 64u);
}

static uint64_t vec_bytes_aligned(uint32_t len) {
    return align_up_u64((uint64_t)len * sizeof(float), 64u);
}

uint64_t qi_b3_calc_file_bytes(const qi_b3_header_t *cfg) {
    uint32_t dim      = cfg->dim;
    uint32_t hdim     = cfg->hidden_dim;
    uint32_t head_dim = dim / cfg->n_heads;
    uint32_t kv_dim   = head_dim * cfg->n_kv_heads;
    int has_bias      = (cfg->flags & QI_TDB3_FLAG_HAS_QKV_BIAS) != 0u;

    uint64_t off = QI_TDB3_PAGE_ALIGN;
    /* tok_emb */
    off += mat_bytes_aligned(cfg->vocab_size, dim);
    /* layers */
    for (uint32_t l = 0; l < cfg->n_layers; ++l) {
        off += vec_bytes_aligned(dim); /* rms_att_w */
        off += vec_bytes_aligned(dim); /* rms_ffn_w */
        off += mat_bytes_aligned(dim, dim);       /* wq */
        off += mat_bytes_aligned(kv_dim, dim);    /* wk */
        off += mat_bytes_aligned(kv_dim, dim);    /* wv */
        if (has_bias) {
            off += vec_bytes_aligned(dim);        /* bq */
            off += vec_bytes_aligned(kv_dim);     /* bk */
            off += vec_bytes_aligned(kv_dim);     /* bv */
        }
        off += mat_bytes_aligned(dim, dim);       /* wo */
        off += mat_bytes_aligned(hdim, dim);      /* w_gate */
        off += mat_bytes_aligned(hdim, dim);      /* w_up */
        off += mat_bytes_aligned(dim, hdim);      /* w_down */
    }
    /* rms_final */
    off += vec_bytes_aligned(dim);
    /* lm_head (if not tied) */
    if ((cfg->flags & QI_TDB3_FLAG_TIED_EMBED) == 0u) {
        off += mat_bytes_aligned(cfg->vocab_size, dim);
    }
    return align_up_u64(off, QI_TDB3_PAGE_ALIGN);
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int write_synth_mat(int fd, uint64_t *off, uint32_t rows, uint32_t cols, uint64_t *rng) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    size_t row_bytes = n_blocks * sizeof(qi_b3_block_t);
    qi_b3_block_t *row_buf = (qi_b3_block_t *)malloc(row_bytes);
    if (!row_buf) return -1;

    /* Generate realistic Base-3 weight distributions (sparse 0, mostly +-1/+-3, rare +-9) */
    for (uint32_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < n_blocks; ++b) {
            uint64_t r1 = xorshift64(rng), s1 = xorshift64(rng);
            uint64_t r3 = xorshift64(rng) & xorshift64(rng), s3 = xorshift64(rng);
            uint64_t r9 = xorshift64(rng) & xorshift64(rng) & xorshift64(rng), s9 = xorshift64(rng);
            row_buf[b].pos1 = r1 & s1;
            row_buf[b].neg1 = r1 & ~s1;
            row_buf[b].pos3 = r3 & s3;
            row_buf[b].neg3 = r3 & ~s3;
            row_buf[b].pos9 = r9 & s9;
            row_buf[b].neg9 = r9 & ~s9;
            row_buf[b].scale_lo = 0.008f;
            row_buf[b].scale_hi = 0.008f;
        }
        ssize_t nw = pwrite(fd, row_buf, row_bytes, (off_t)(*off));
        if (nw != (ssize_t)row_bytes) {
            free(row_buf);
            return -1;
        }
        *off += (uint64_t)row_bytes;
    }
    free(row_buf);
    *off = align_up_u64(*off, 64u);
    return 0;
}

static int write_ones_vec(int fd, uint64_t *off, uint32_t len) {
    float *buf = (float *)malloc((size_t)len * sizeof(float));
    if (!buf) return -1;
    for (uint32_t i = 0; i < len; ++i) buf[i] = 1.0f;
    size_t nb = (size_t)len * sizeof(float);
    ssize_t nw = pwrite(fd, buf, nb, (off_t)(*off));
    free(buf);
    if (nw != (ssize_t)nb) return -1;
    *off = align_up_u64(*off + (uint64_t)nb, 64u);
    return 0;
}

int qi_b3_create_synthetic_file(const char *path, const qi_b3_header_t *cfg, uint64_t seed) {
    if (!path || !cfg) return -1;
    if ((cfg->dim % QI_B3_BLOCK_SIZE) != 0u || (cfg->hidden_dim % QI_B3_BLOCK_SIZE) != 0u) return -2;
    if (cfg->n_heads == 0 || cfg->n_kv_heads == 0 || (cfg->dim % cfg->n_heads) != 0u) return -3;

    qi_b3_header_t hdr = *cfg;
    memcpy(hdr.magic, "QITDB3\0\0", 8);
    hdr.version     = QI_TDB3_VERSION;
    hdr.data_offset = QI_TDB3_PAGE_ALIGN;
    hdr.total_bytes = qi_b3_calc_file_bytes(&hdr);

    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) return -4;

    if (ftruncate(fd, (off_t)hdr.total_bytes) != 0) {
        close(fd);
        return -5;
    }
    if (pwrite(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        close(fd);
        return -6;
    }

    uint64_t rng = seed ? seed : UINT64_C(0x5149424153453301);
    uint64_t off = hdr.data_offset;
    uint32_t dim = hdr.dim;
    uint32_t hdim = hdr.hidden_dim;
    uint32_t kv_dim = (dim / hdr.n_heads) * hdr.n_kv_heads;

    if (write_synth_mat(fd, &off, hdr.vocab_size, dim, &rng) != 0) { close(fd); return -7; }
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        if (write_ones_vec(fd, &off, dim) != 0) { close(fd); return -8; }
        if (write_ones_vec(fd, &off, dim) != 0) { close(fd); return -9; }
        if (write_synth_mat(fd, &off, dim, dim, &rng) != 0) { close(fd); return -10; }
        if (write_synth_mat(fd, &off, kv_dim, dim, &rng) != 0) { close(fd); return -11; }
        if (write_synth_mat(fd, &off, kv_dim, dim, &rng) != 0) { close(fd); return -12; }
        if (write_synth_mat(fd, &off, dim, dim, &rng) != 0) { close(fd); return -13; }
        if (write_synth_mat(fd, &off, hdim, dim, &rng) != 0) { close(fd); return -14; }
        if (write_synth_mat(fd, &off, hdim, dim, &rng) != 0) { close(fd); return -15; }
        if (write_synth_mat(fd, &off, dim, hdim, &rng) != 0) { close(fd); return -16; }
    }
    if (write_ones_vec(fd, &off, dim) != 0) { close(fd); return -17; }
    if ((hdr.flags & QI_TDB3_FLAG_TIED_EMBED) == 0u) {
        if (write_synth_mat(fd, &off, hdr.vocab_size, dim, &rng) != 0) { close(fd); return -18; }
    }

    close(fd);
    return 0;
}

static qi_b3_mat_t map_mat(const uint8_t *base, uint64_t *off, uint32_t rows, uint32_t cols) {
    qi_b3_mat_t m;
    m.rows   = rows;
    m.cols   = cols;
    m.blocks = (const qi_b3_block_t *)(base + *off);
    *off += mat_bytes_aligned(rows, cols);
    return m;
}

static const float *map_vec(const uint8_t *base, uint64_t *off, uint32_t len) {
    const float *p = (const float *)(base + *off);
    *off += vec_bytes_aligned(len);
    return p;
}

int qi_b3_model_open(const char *path, qi_b3_model_t *out) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(qi_b3_header_t)) {
        close(fd);
        return -2;
    }

    void *ptr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return -3;
    }
    madvise(ptr, (size_t)st.st_size, MADV_SEQUENTIAL);

    const qi_b3_header_t *hdr = (const qi_b3_header_t *)ptr;
    if (memcmp(hdr->magic, "QITDB3\0\0", 8) != 0 || hdr->version != QI_TDB3_VERSION) {
        munmap(ptr, (size_t)st.st_size);
        close(fd);
        return -4;
    }
    if ((uint64_t)st.st_size < hdr->total_bytes) {
        munmap(ptr, (size_t)st.st_size);
        close(fd);
        return -5;
    }

    out->hdr       = *hdr;
    out->fd        = fd;
    out->mmap_base = ptr;
    out->mmap_size = (size_t)st.st_size;
    out->layers    = (qi_b3_layer_t *)calloc(hdr->n_layers, sizeof(qi_b3_layer_t));
    if (!out->layers) {
        munmap(ptr, (size_t)st.st_size);
        close(fd);
        out->fd = -1;
        return -6;
    }

    const uint8_t *base = (const uint8_t *)ptr;
    uint64_t off = hdr->data_offset;
    uint32_t dim = hdr->dim;
    uint32_t hdim = hdr->hidden_dim;
    uint32_t kv_dim = (dim / hdr->n_heads) * hdr->n_kv_heads;
    int has_bias = (hdr->flags & QI_TDB3_FLAG_HAS_QKV_BIAS) != 0u;

    out->tok_emb = map_mat(base, &off, hdr->vocab_size, dim);
    for (uint32_t l = 0; l < hdr->n_layers; ++l) {
        out->layers[l].rms_att_w = map_vec(base, &off, dim);
        out->layers[l].rms_ffn_w = map_vec(base, &off, dim);
        out->layers[l].wq        = map_mat(base, &off, dim, dim);
        out->layers[l].wk        = map_mat(base, &off, kv_dim, dim);
        out->layers[l].wv        = map_mat(base, &off, kv_dim, dim);
        if (has_bias) {
            out->layers[l].bq    = map_vec(base, &off, dim);
            out->layers[l].bk    = map_vec(base, &off, kv_dim);
            out->layers[l].bv    = map_vec(base, &off, kv_dim);
        }
        out->layers[l].wo        = map_mat(base, &off, dim, dim);
        out->layers[l].w_gate    = map_mat(base, &off, hdim, dim);
        out->layers[l].w_up      = map_mat(base, &off, hdim, dim);
        out->layers[l].w_down    = map_mat(base, &off, dim, hdim);
    }
    out->rms_final = map_vec(base, &off, dim);
    if (hdr->flags & QI_TDB3_FLAG_TIED_EMBED) {
        out->lm_head = out->tok_emb;
    } else {
        out->lm_head = map_mat(base, &off, hdr->vocab_size, dim);
    }
    return 0;
}

void qi_b3_model_close(qi_b3_model_t *m) {
    if (!m) return;
    free(m->layers);
    if (m->mmap_base && m->mmap_size > 0) {
        munmap(m->mmap_base, m->mmap_size);
    }
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

/* ---- Inference State & Transformer Forward Pass ---- */

int qi_b3_state_init(qi_b3_state_t *st, const qi_b3_model_t *m, uint32_t max_seq, uint32_t n_threads) {
    memset(st, 0, sizeof(*st));
    const qi_b3_header_t *h = &m->hdr;
    if (max_seq == 0 || max_seq > h->max_seq_len) max_seq = h->max_seq_len;
    st->max_seq_len = max_seq;
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t max_safe = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    uint32_t req = n_threads ? n_threads : 1u;
    if (req > max_safe) req = max_safe;
    st->n_threads   = req;

    uint32_t dim    = h->dim;
    uint32_t hdim   = h->hidden_dim;
    uint32_t kv_dim = (dim / h->n_heads) * h->n_kv_heads;
    uint32_t max_k  = (dim > hdim) ? dim : hdim;

    st->x         = (float *)calloc(dim, sizeof(float));
    st->xb        = (float *)calloc(dim, sizeof(float));
    st->xb2       = (float *)calloc(dim, sizeof(float));
    st->hb        = (float *)calloc(hdim, sizeof(float));
    st->hb2       = (float *)calloc(hdim, sizeof(float));
    st->q         = (float *)calloc(dim, sizeof(float));
    st->k         = (float *)calloc(kv_dim, sizeof(float));
    st->v         = (float *)calloc(kv_dim, sizeof(float));
    st->att       = (float *)calloc((size_t)h->n_heads * max_seq, sizeof(float));
    st->logits    = (float *)calloc(h->vocab_size, sizeof(float));
    st->key_cache = (float *)calloc((size_t)h->n_layers * max_seq * kv_dim, sizeof(float));
    st->val_cache = (float *)calloc((size_t)h->n_layers * max_seq * kv_dim, sizeof(float));
    st->lut4      = (int16_t *)calloc((size_t)(max_k / 4u) * 16u, sizeof(int16_t));

    if (!st->x || !st->xb || !st->xb2 || !st->hb || !st->hb2 ||
        !st->q || !st->k || !st->v || !st->att || !st->logits ||
        !st->key_cache || !st->val_cache || !st->lut4) {
        qi_b3_state_free(st);
        return -1;
    }
    return 0;
}

void qi_b3_state_free(qi_b3_state_t *st) {
    if (!st) return;
    free(st->x); free(st->xb); free(st->xb2);
    free(st->hb); free(st->hb2);
    free(st->q); free(st->k); free(st->v);
    free(st->att); free(st->logits);
    free(st->key_cache); free(st->val_cache);
    free(st->lut4);
    memset(st, 0, sizeof(*st));
}

static inline float vec_dot_f32(const float *QI_RESTRICT a, const float *QI_RESTRICT b, uint32_t n) {
    uint32_t i = 0;
    float sum = 0.0f;
#if QI_B3_HAVE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline void vec_axpy_f32(float *QI_RESTRICT dst, const float *QI_RESTRICT src, float alpha, uint32_t n) {
    uint32_t i = 0;
#if QI_B3_HAVE_NEON
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(dst + i,      vfmaq_n_f32(vld1q_f32(dst + i),      vld1q_f32(src + i),      alpha));
        vst1q_f32(dst + i + 4u, vfmaq_n_f32(vld1q_f32(dst + i + 4u), vld1q_f32(src + i + 4u), alpha));
    }
#endif
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

static void rmsnorm(float *out, const float *x, const float *QI_RESTRICT w, uint32_t n, float eps) {
    float ss = vec_dot_f32(x, x, n);
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    uint32_t i = 0;
#if QI_B3_HAVE_NEON
    float32x4_t vss = vdupq_n_f32(ss);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(w + i), vmulq_f32(vss, vld1q_f32(x + i))));
    }
#endif
    for (; i < n; ++i) out[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, uint32_t n) {
    float max_val = x[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

const float *qi_b3_forward_token_opts(const qi_b3_model_t *m,
                                      qi_b3_state_t *st,
                                      uint32_t token_id,
                                      uint32_t pos,
                                      int compute_logits) {
    const qi_b3_header_t *h = &m->hdr;
    uint32_t dim      = h->dim;
    uint32_t hdim     = h->hidden_dim;
    uint32_t head_dim = dim / h->n_heads;
    uint32_t kv_dim   = head_dim * h->n_kv_heads;
    uint32_t kv_mul   = h->n_heads / h->n_kv_heads;
    uint32_t tok      = token_id % h->vocab_size;
    int rope_neox     = (h->flags & QI_TDB3_FLAG_ROPE_NEOX) != 0u;
    if (pos >= st->max_seq_len) pos = st->max_seq_len - 1u;

    /* 1. Dequantize token embedding row directly from Base-3 Flash table */
    size_t emb_blocks = dim / QI_B3_BLOCK_SIZE;
    qi_b3_dequantize_row(m->tok_emb.blocks + (size_t)tok * emb_blocks, dim, st->x);

    /* 2. Forward through all Transformer layers */
    for (uint32_t l = 0; l < h->n_layers; ++l) {
        const qi_b3_layer_t *ly = &m->layers[l];

        /* Attention RMSNorm */
        rmsnorm(st->xb, st->x, ly->rms_att_w, dim, h->rms_eps);

        /* Q, K, V projections share ONE L1d activation LUT! */
#if QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2
        {
            const int8_t *lut8 = NULL;
            const float *hscales = NULL;
            int att_nz = prepare_lut4_i8_in_scratch(st->xb, dim, st->lut4, &lut8, &hscales);
            qi_b3_gemv_with_lut8(&ly->wq, lut8, hscales, att_nz, st->q, st->n_threads);
            qi_b3_gemv_with_lut8(&ly->wk, lut8, hscales, att_nz, st->k, st->n_threads);
            qi_b3_gemv_with_lut8(&ly->wv, lut8, hscales, att_nz, st->v, st->n_threads);
        }
#else
        {
            float att_xs = qi_b3_prepare_lut4(st->xb, dim, st->lut4);
            qi_b3_gemv_with_lut(&ly->wq, st->lut4, att_xs, st->q, st->n_threads);
            qi_b3_gemv_with_lut(&ly->wk, st->lut4, att_xs, st->k, st->n_threads);
            qi_b3_gemv_with_lut(&ly->wv, st->lut4, att_xs, st->v, st->n_threads);
        }
#endif

        /* Optional Q, K, V biases (required for Qwen 2.5!) */
        if (ly->bq) {
            for (uint32_t i = 0; i < dim; ++i) st->q[i] += ly->bq[i];
        }
        if (ly->bk) {
            for (uint32_t i = 0; i < kv_dim; ++i) st->k[i] += ly->bk[i];
        }
        if (ly->bv) {
            for (uint32_t i = 0; i < kv_dim; ++i) st->v[i] += ly->bv[i];
        }

        /* RoPE (Rotary Positional Embedding: NeoX half-split for Qwen 2.5 or interleaved LLaMA) */
        if (rope_neox) {
            uint32_t half = head_dim / 2u;
            for (uint32_t j = 0; j < half; ++j) {
                float freq = 1.0f / powf(h->rope_theta, (float)(2u * j) / (float)head_dim);
                float val  = (float)pos * freq;
                float fcr  = cosf(val);
                float fci  = sinf(val);

                for (uint32_t head = 0; head < h->n_heads; ++head) {
                    uint32_t i0 = head * head_dim + j;
                    uint32_t i1 = i0 + half;
                    float q0 = st->q[i0];
                    float q1 = st->q[i1];
                    st->q[i0] = q0 * fcr - q1 * fci;
                    st->q[i1] = q0 * fci + q1 * fcr;
                }
                for (uint32_t head = 0; head < h->n_kv_heads; ++head) {
                    uint32_t i0 = head * head_dim + j;
                    uint32_t i1 = i0 + half;
                    float k0 = st->k[i0];
                    float k1 = st->k[i1];
                    st->k[i0] = k0 * fcr - k1 * fci;
                    st->k[i1] = k0 * fci + k1 * fcr;
                }
            }
        } else {
            for (uint32_t i = 0; i < dim; i += 2u) {
                uint32_t hd_i = i % head_dim;
                float freq = 1.0f / powf(h->rope_theta, (float)hd_i / (float)head_dim);
                float val  = (float)pos * freq;
                float fcr  = cosf(val);
                float fci  = sinf(val);

                float q0 = st->q[i];
                float q1 = st->q[i + 1u];
                st->q[i]      = q0 * fcr - q1 * fci;
                st->q[i + 1u] = q0 * fci + q1 * fcr;

                if (i < kv_dim) {
                    float k0 = st->k[i];
                    float k1 = st->k[i + 1u];
                    st->k[i]      = k0 * fcr - k1 * fci;
                    st->k[i + 1u] = k0 * fci + k1 * fcr;
                }
            }
        }

        /* Save K, V to KV-Cache */
        size_t loff = (size_t)l * st->max_seq_len * kv_dim;
        memcpy(st->key_cache + loff + (size_t)pos * kv_dim, st->k, kv_dim * sizeof(float));
        memcpy(st->val_cache + loff + (size_t)pos * kv_dim, st->v, kv_dim * sizeof(float));

        /* Multi-Head Grouped-Query Attention */
        float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
        for (uint32_t head = 0; head < h->n_heads; ++head) {
            const float *qh = st->q + (size_t)head * head_dim;
            float *att = st->att + (size_t)head * st->max_seq_len;
            uint32_t kv_head = head / kv_mul;

            for (uint32_t t = 0; t <= pos; ++t) {
                const float *kh = st->key_cache + loff + (size_t)t * kv_dim + (size_t)kv_head * head_dim;
                att[t] = vec_dot_f32(qh, kh, head_dim) * inv_sqrt_hd;
            }

            softmax(att, pos + 1u);

            float *xbh = st->xb + (size_t)head * head_dim;
            memset(xbh, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; ++t) {
                const float *vh = st->val_cache + loff + (size_t)t * kv_dim + (size_t)kv_head * head_dim;
                vec_axpy_f32(xbh, vh, att[t], head_dim);
            }
        }

        /* Output projection + residual */
        qi_b3_gemv(&ly->wo, st->xb, st->xb2, st->lut4, st->n_threads);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb2[i];

        /* FFN RMSNorm + SwiGLU (gate & up share ONE L1d activation LUT!) */
        rmsnorm(st->xb, st->x, ly->rms_ffn_w, dim, h->rms_eps);
#if QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2
        {
            const int8_t *lut8 = NULL;
            const float *hscales = NULL;
            int ffn_nz = prepare_lut4_i8_in_scratch(st->xb, dim, st->lut4, &lut8, &hscales);
            qi_b3_gemv_with_lut8(&ly->w_gate, lut8, hscales, ffn_nz, st->hb,  st->n_threads);
            qi_b3_gemv_with_lut8(&ly->w_up,   lut8, hscales, ffn_nz, st->hb2, st->n_threads);
        }
#else
        {
            float ffn_xs = qi_b3_prepare_lut4(st->xb, dim, st->lut4);
            qi_b3_gemv_with_lut(&ly->w_gate, st->lut4, ffn_xs, st->hb,  st->n_threads);
            qi_b3_gemv_with_lut(&ly->w_up,   st->lut4, ffn_xs, st->hb2, st->n_threads);
        }
#endif

        for (uint32_t i = 0; i < hdim; ++i) {
            float v = st->hb[i];
            v *= (1.0f / (1.0f + expf(-v))); /* SiLU */
            st->hb[i] = v * st->hb2[i];
        }

        qi_b3_gemv(&ly->w_down, st->hb, st->xb, st->lut4, st->n_threads);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb[i];
    }

    if (!compute_logits) {
        return NULL;
    }

    /* 3. Final RMSNorm + LM Head logits */
    rmsnorm(st->x, st->x, m->rms_final, dim, h->rms_eps);
    qi_b3_gemv(&m->lm_head, st->x, st->logits, st->lut4, st->n_threads);
    return st->logits;
}

const float *qi_b3_forward_token(const qi_b3_model_t *m,
                                 qi_b3_state_t *st,
                                 uint32_t token_id,
                                 uint32_t pos) {
    return qi_b3_forward_token_opts(m, st, token_id, pos, 1);
}

const float *qi_b3_prefill_tokens(const qi_b3_model_t *m,
                                  qi_b3_state_t *st,
                                  const uint32_t *tokens,
                                  size_t n_tokens,
                                  uint32_t start_pos,
                                  int compute_last_logits,
                                  const volatile int *cancel_flag) {
    if (!m || !st || !tokens || n_tokens == 0u) return NULL;
#if !(QI_B3_HAVE_NEON || QI_B3_HAVE_AVX2)
    for (size_t i = 0; i < n_tokens; ++i) {
        if (cancel_flag && *cancel_flag) return NULL;
        int is_last = (i + 1u == n_tokens) && compute_last_logits;
        const float *res = qi_b3_forward_token_opts(m, st, tokens[i], start_pos + (uint32_t)i, is_last);
        if (is_last) return res;
    }
    return NULL;
#else
    if (n_tokens == 1u) {
        if (cancel_flag && *cancel_flag) return NULL;
        return qi_b3_forward_token_opts(m, st, tokens[0], start_pos, compute_last_logits);
    }

    const qi_b3_header_t *h = &m->hdr;
    const uint32_t dim      = h->dim;
    const uint32_t hdim     = h->hidden_dim;
    const uint32_t head_dim = dim / h->n_heads;
    const uint32_t kv_dim   = head_dim * h->n_kv_heads;
    const uint32_t kv_mul   = h->n_heads / h->n_kv_heads;
    const uint32_t max_k    = (dim > hdim) ? dim : hdim;
    const int rope_neox     = (h->flags & QI_TDB3_FLAG_ROPE_NEOX) != 0u;
    const size_t emb_blocks = dim / QI_B3_BLOCK_SIZE;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);

    const uint32_t max_B = (n_tokens < 8u) ? (uint32_t)n_tokens : 8u;
    float  *X    = (float  *)malloc((size_t)max_B * dim    * sizeof(float));
    float  *XB   = (float  *)malloc((size_t)max_B * dim    * sizeof(float));
    float  *XB2  = (float  *)malloc((size_t)max_B * dim    * sizeof(float));
    float  *HB   = (float  *)malloc((size_t)max_B * hdim   * sizeof(float));
    float  *HB2  = (float  *)malloc((size_t)max_B * hdim   * sizeof(float));
    float  *Q    = (float  *)malloc((size_t)max_B * dim    * sizeof(float));
    float  *K    = (float  *)malloc((size_t)max_B * kv_dim * sizeof(float));
    float  *V    = (float  *)malloc((size_t)max_B * kv_dim * sizeof(float));
    int8_t *LUT8 = (int8_t *)malloc((size_t)max_B * max_k  * 4u);
    float  *HSC  = (float  *)malloc((size_t)max_B * (max_k / 32u) * sizeof(float));

    if (!X || !XB || !XB2 || !HB || !HB2 || !Q || !K || !V || !LUT8 || !HSC) {
        free(X); free(XB); free(XB2); free(HB); free(HB2);
        free(Q); free(K); free(V); free(LUT8); free(HSC);
        /* Safe fallback to token-by-token on extreme low-memory OOM */
        for (size_t i = 0; i < n_tokens; ++i) {
            if (cancel_flag && *cancel_flag) return NULL;
            int is_last = (i + 1u == n_tokens) && compute_last_logits;
            const float *res = qi_b3_forward_token_opts(m, st, tokens[i], start_pos + (uint32_t)i, is_last);
            if (is_last) return res;
        }
        return NULL;
    }

    const float *ret_logits = NULL;
    for (size_t c0 = 0; c0 < n_tokens; c0 += max_B) {
        if (cancel_flag && *cancel_flag) break;
        const uint32_t B = (c0 + max_B <= n_tokens) ? max_B : (uint32_t)(n_tokens - c0);

        /* 1. Dequantize B token embeddings */
        for (uint32_t ti = 0; ti < B; ++ti) {
            uint32_t tok = tokens[c0 + ti] % h->vocab_size;
            qi_b3_dequantize_row(m->tok_emb.blocks + (size_t)tok * emb_blocks, dim, X + (size_t)ti * dim);
        }

        /* 2. Forward B tokens through all layers (1 weight read per B tokens!) */
        for (uint32_t l = 0; l < h->n_layers; ++l) {
            if (cancel_flag && *cancel_flag) goto cleanup;
            const qi_b3_layer_t *ly = &m->layers[l];

            for (uint32_t ti = 0; ti < B; ++ti) {
                rmsnorm(XB + (size_t)ti * dim, X + (size_t)ti * dim, ly->rms_att_w, dim, h->rms_eps);
            }

            /* Q, K, V share ONE batched LUT8! */
            prepare_lut4_i8_batch(XB, B, dim, LUT8, HSC);
            qi_b3_gemm_batch_lut8(&ly->wq, LUT8, HSC, B, Q, st->n_threads);
            qi_b3_gemm_batch_lut8(&ly->wk, LUT8, HSC, B, K, st->n_threads);
            qi_b3_gemm_batch_lut8(&ly->wv, LUT8, HSC, B, V, st->n_threads);

            const size_t loff = (size_t)l * st->max_seq_len * kv_dim;
            for (uint32_t ti = 0; ti < B; ++ti) {
                float *qt = Q + (size_t)ti * dim;
                float *kt = K + (size_t)ti * kv_dim;
                float *vt = V + (size_t)ti * kv_dim;
                uint32_t pos = start_pos + (uint32_t)(c0 + ti);
                if (pos >= st->max_seq_len) pos = st->max_seq_len - 1u;

                if (ly->bq) { for (uint32_t i = 0; i < dim; ++i)    qt[i] += ly->bq[i]; }
                if (ly->bk) { for (uint32_t i = 0; i < kv_dim; ++i) kt[i] += ly->bk[i]; }
                if (ly->bv) { for (uint32_t i = 0; i < kv_dim; ++i) vt[i] += ly->bv[i]; }

                if (rope_neox) {
                    uint32_t half = head_dim / 2u;
                    for (uint32_t j = 0; j < half; ++j) {
                        float freq = 1.0f / powf(h->rope_theta, (float)(2u * j) / (float)head_dim);
                        float val  = (float)pos * freq;
                        float fcr  = cosf(val), fci = sinf(val);
                        for (uint32_t head = 0; head < h->n_heads; ++head) {
                            uint32_t i0 = head * head_dim + j, i1 = i0 + half;
                            float q0 = qt[i0], q1 = qt[i1];
                            qt[i0] = q0 * fcr - q1 * fci;
                            qt[i1] = q0 * fci + q1 * fcr;
                        }
                        for (uint32_t head = 0; head < h->n_kv_heads; ++head) {
                            uint32_t i0 = head * head_dim + j, i1 = i0 + half;
                            float k0 = kt[i0], k1 = kt[i1];
                            kt[i0] = k0 * fcr - k1 * fci;
                            kt[i1] = k0 * fci + k1 * fcr;
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < dim; i += 2u) {
                        uint32_t hd_i = i % head_dim;
                        float freq = 1.0f / powf(h->rope_theta, (float)hd_i / (float)head_dim);
                        float val  = (float)pos * freq;
                        float fcr  = cosf(val), fci = sinf(val);
                        float q0 = qt[i], q1 = qt[i + 1u];
                        qt[i]      = q0 * fcr - q1 * fci;
                        qt[i + 1u] = q0 * fci + q1 * fcr;
                        if (i < kv_dim) {
                            float k0 = kt[i], k1 = kt[i + 1u];
                            kt[i]      = k0 * fcr - k1 * fci;
                            kt[i + 1u] = k0 * fci + k1 * fcr;
                        }
                    }
                }

                memcpy(st->key_cache + loff + (size_t)pos * kv_dim, kt, kv_dim * sizeof(float));
                memcpy(st->val_cache + loff + (size_t)pos * kv_dim, vt, kv_dim * sizeof(float));
            }

            /* Causal Multi-Head GQA for each token in the batch */
            for (uint32_t ti = 0; ti < B; ++ti) {
                uint32_t pos = start_pos + (uint32_t)(c0 + ti);
                if (pos >= st->max_seq_len) pos = st->max_seq_len - 1u;
                const float *qt = Q + (size_t)ti * dim;
                float *xbt = XB + (size_t)ti * dim;
                for (uint32_t head = 0; head < h->n_heads; ++head) {
                    const float *qh = qt + (size_t)head * head_dim;
                    float *att = st->att + (size_t)head * st->max_seq_len;
                    uint32_t kv_head = head / kv_mul;
                    for (uint32_t t = 0; t <= pos; ++t) {
                        const float *kh = st->key_cache + loff + (size_t)t * kv_dim + (size_t)kv_head * head_dim;
                        att[t] = vec_dot_f32(qh, kh, head_dim) * inv_sqrt_hd;
                    }
                    softmax(att, pos + 1u);
                    float *xbh = xbt + (size_t)head * head_dim;
                    memset(xbh, 0, head_dim * sizeof(float));
                    for (uint32_t t = 0; t <= pos; ++t) {
                        const float *vh = st->val_cache + loff + (size_t)t * kv_dim + (size_t)kv_head * head_dim;
                        vec_axpy_f32(xbh, vh, att[t], head_dim);
                    }
                }
            }

            /* Output projection + residual */
            prepare_lut4_i8_batch(XB, B, dim, LUT8, HSC);
            qi_b3_gemm_batch_lut8(&ly->wo, LUT8, HSC, B, XB2, st->n_threads);
            const size_t b_dim = (size_t)B * dim;
            for (size_t i = 0; i < b_dim; ++i) X[i] += XB2[i];

            /* FFN RMSNorm + SwiGLU (gate & up share ONE batched LUT8!) */
            for (uint32_t ti = 0; ti < B; ++ti) {
                rmsnorm(XB + (size_t)ti * dim, X + (size_t)ti * dim, ly->rms_ffn_w, dim, h->rms_eps);
            }
            prepare_lut4_i8_batch(XB, B, dim, LUT8, HSC);
            qi_b3_gemm_batch_lut8(&ly->w_gate, LUT8, HSC, B, HB,  st->n_threads);
            qi_b3_gemm_batch_lut8(&ly->w_up,   LUT8, HSC, B, HB2, st->n_threads);

            const size_t b_hdim = (size_t)B * hdim;
            for (size_t i = 0; i < b_hdim; ++i) {
                float v = HB[i];
                v *= (1.0f / (1.0f + expf(-v)));
                HB[i] = v * HB2[i];
            }

            prepare_lut4_i8_batch(HB, B, hdim, LUT8, HSC);
            qi_b3_gemm_batch_lut8(&ly->w_down, LUT8, HSC, B, XB, st->n_threads);
            for (size_t i = 0; i < b_dim; ++i) X[i] += XB[i];
        }

        /* 3. Final RMSNorm + LM Head ONLY for the last prompt token! */
        if (c0 + B == n_tokens && compute_last_logits) {
            memcpy(st->x, X + (size_t)(B - 1u) * dim, (size_t)dim * sizeof(float));
            rmsnorm(st->x, st->x, m->rms_final, dim, h->rms_eps);
            qi_b3_gemv(&m->lm_head, st->x, st->logits, st->lut4, st->n_threads);
            ret_logits = st->logits;
        }
    }

cleanup:
    free(X); free(XB); free(XB2); free(HB); free(HB2);
    free(Q); free(K); free(V); free(LUT8); free(HSC);
    return ret_logits;
#endif
}

uint32_t qi_b3_argmax(const float *logits, uint32_t n) {
    uint32_t best_i = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    return best_i;
}

uint32_t qi_b3_sample_greedy_penalized(float *logits,
                                       uint32_t vocab_size,
                                       const uint32_t *recent_tokens,
                                       size_t n_recent,
                                       float repeat_penalty) {
    if (repeat_penalty > 1.0f && recent_tokens && n_recent > 0) {
        for (size_t i = 0; i < n_recent; ++i) {
            uint32_t t = recent_tokens[i];
            if (t < vocab_size) {
                if (logits[t] > 0.0f) logits[t] /= repeat_penalty;
                else logits[t] *= repeat_penalty;
            }
        }
    }
    return qi_b3_argmax(logits, vocab_size);
}
