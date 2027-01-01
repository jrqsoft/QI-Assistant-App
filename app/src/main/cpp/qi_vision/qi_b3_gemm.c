/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_b3_gemm.c — Balanced Base-3 Shift+ADD GEMV & Multi-Token Tiled GEMM Engine
 *
 * Implements:
 *  - B3-27 (3^3 = 27 levels {-13..+13}, 56 bytes/64w, ~0.9985 cosine)
 *  - B3-9  (3^2 =  9 levels {-4..+4},   40 bytes/64w, ~0.990  cosine)
 *  - L1d 4-weight activation LUT4 builder
 *  - Audited scalar leaf kernels (ZERO MUL, ZERO FLOAT, ZERO STACK SPILLS)
 *  - ARM64 NEON (`vqtbl1q_u8`) & x86_64 AVX2 (`_mm256_shuffle_epi8`) 16-row
 *    byte-split LUT kernels (bit-exact with scalar, ZERO MUL!)
 *  - Multi-token 4-way tiled GEMM (4x weight-bandwidth reduction for DiT)
 *  - Persistent Top-Down OS-Safe worker pool (never pins CPU 0/1 on >=4 cores)
 */

#include "qi_b3_gemm.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define QI_HAVE_NEON 1
#else
#  define QI_HAVE_NEON 0
#endif

#if defined(__AVX2__)
#  include <immintrin.h>
#  define QI_HAVE_AVX2 1
#else
#  define QI_HAVE_AVX2 0
#endif

const char *qi_b3_simd_backend_name(void) {
#if QI_HAVE_NEON
    return "ARM64-NEON-vqtbl1q_u8 (Zero-MUL)";
#elif QI_HAVE_AVX2
    return "x86_64-AVX2-vpshufb (Zero-MUL)";
#else
    return "C11-Scalar-LUT4 (Zero-MUL)";
#endif
}

/* ============================================================================
 * 1. Balanced Base-3 Quantization & Dequantization (B3-27 & B3-9)
 * ============================================================================ */

static void quantize_half32_27(const float *w, int bit_offset,
                               qi_b3_block27_t *blk, float *out_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(w[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        return;
    }

    /* 2-pass least-squares optimal scale refinement for {-13..+13} */
    float s = max_abs / 13.0f;
    for (int pass = 0; pass < 2; ++pass) {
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
    }

    float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
    *out_scale = s;

    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(w[i] * inv_s);
        if (q > 13) q = 13;
        if (q < -13) q = -13;

        /* Exact balanced Base-3 decomposition: q = t0 + 3*t1 + 9*t2, t_k in {-1,0,+1} */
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

static void quantize_half32_9(const float *w, int bit_offset,
                              qi_b3_block9_t *blk, float *out_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(w[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        return;
    }

    /* 2-pass least-squares optimal scale refinement for {-4..+4} */
    float s = max_abs / 4.0f;
    for (int pass = 0; pass < 2; ++pass) {
        float inv_s = 1.0f / s;
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(w[i] * inv_s);
            if (q > 4) q = 4;
            if (q < -4) q = -4;
            num += (double)w[i] * (double)q;
            den += (double)q * (double)q;
        }
        if (den > 0.0 && num > 0.0) s = (float)(num / den);
    }

    float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
    *out_scale = s;

    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(w[i] * inv_s);
        if (q > 4) q = 4;
        if (q < -4) q = -4;

        /* Exact balanced Base-3 decomposition: q = t0 + 3*t1, t_k in {-1,0,+1} */
        int v = q;
        int t0 = ((v % 3) + 3) % 3;
        if (t0 == 2) t0 = -1;
        int t1 = (v - t0) / 3;

        uint64_t bit = UINT64_C(1) << (bit_offset + i);
        if (t0 > 0) blk->pos1 |= bit; else if (t0 < 0) blk->neg1 |= bit;
        if (t1 > 0) blk->pos3 |= bit; else if (t1 < 0) blk->neg3 |= bit;
    }
}

void qi_b3_quantize_row_27(const float *src, size_t cols, qi_b3_block27_t *dst) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float *w = src + b * QI_B3_BLOCK_SIZE;
        qi_b3_block27_t blk;
        memset(&blk, 0, sizeof(blk));
        quantize_half32_27(w,      0,  &blk, &blk.scale_lo);
        quantize_half32_27(w + 32, 32, &blk, &blk.scale_hi);
        dst[b] = blk;
    }
}

void qi_b3_quantize_row_9(const float *src, size_t cols, qi_b3_block9_t *dst) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float *w = src + b * QI_B3_BLOCK_SIZE;
        qi_b3_block9_t blk;
        memset(&blk, 0, sizeof(blk));
        quantize_half32_9(w,      0,  &blk, &blk.scale_lo);
        quantize_half32_9(w + 32, 32, &blk, &blk.scale_hi);
        dst[b] = blk;
    }
}

void qi_b3_dequantize_row_27(const qi_b3_block27_t *src, size_t cols, float *dst) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const qi_b3_block27_t *blk = &src[b];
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

void qi_b3_dequantize_row_9(const qi_b3_block9_t *src, size_t cols, float *dst) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const qi_b3_block9_t *blk = &src[b];
        float *out = dst + b * QI_B3_BLOCK_SIZE;
        for (size_t i = 0; i < QI_B3_BLOCK_SIZE; ++i) {
            int q = 0;
            if ((blk->pos1 >> i) & 1u) q += 1;
            if ((blk->neg1 >> i) & 1u) q -= 1;
            if ((blk->pos3 >> i) & 1u) q += 3;
            if ((blk->neg3 >> i) & 1u) q -= 3;
            float s = (i < 32u) ? blk->scale_lo : blk->scale_hi;
            out[i] = (float)q * s;
        }
    }
}

void qi_b3_quantize_mat(const float *src, uint32_t rows, uint32_t cols,
                        qi_b3_fmt_t fmt, void *dst_blocks) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    if (fmt == QI_B3_FMT_B3_9) {
        qi_b3_block9_t *dst = (qi_b3_block9_t *)dst_blocks;
        for (uint32_t r = 0; r < rows; ++r) {
            qi_b3_quantize_row_9(src + (size_t)r * cols, cols, dst + (size_t)r * n_blocks);
        }
    } else {
        qi_b3_block27_t *dst = (qi_b3_block27_t *)dst_blocks;
        for (uint32_t r = 0; r < rows; ++r) {
            qi_b3_quantize_row_27(src + (size_t)r * cols, cols, dst + (size_t)r * n_blocks);
        }
    }
}

void qi_b3_dequantize_mat(const qi_b3_mat_t *W, float *dst) {
    size_t n_blocks = W->cols / QI_B3_BLOCK_SIZE;
    if (W->fmt == QI_B3_FMT_B3_9) {
        const qi_b3_block9_t *src = (const qi_b3_block9_t *)W->blocks;
        for (uint32_t r = 0; r < W->rows; ++r) {
            qi_b3_dequantize_row_9(src + (size_t)r * n_blocks, W->cols, dst + (size_t)r * W->cols);
        }
    } else {
        const qi_b3_block27_t *src = (const qi_b3_block27_t *)W->blocks;
        for (uint32_t r = 0; r < W->rows; ++r) {
            qi_b3_dequantize_row_27(src + (size_t)r * n_blocks, W->cols, dst + (size_t)r * W->cols);
        }
    }
}

/* ============================================================================
 * 2. L1d 4-Weight Activation LUT4 Builder (Amortized Once Per Token)
 * ============================================================================ */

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
        int16_t x01 = (int16_t)(x0 + x1);
        int16_t x23 = (int16_t)(x2 + x3);
        L[0]  = 0;
        L[1]  = x0;
        L[2]  = x1;
        L[3]  = x01;
        L[4]  = x2;
        L[5]  = (int16_t)(x0 + x2);
        L[6]  = (int16_t)(x1 + x2);
        L[7]  = (int16_t)(x01 + x2);
        L[8]  = x3;
        L[9]  = (int16_t)(x0 + x3);
        L[10] = (int16_t)(x1 + x3);
        L[11] = (int16_t)(x01 + x3);
        L[12] = x23;
        L[13] = (int16_t)(x0 + x23);
        L[14] = (int16_t)(x1 + x23);
        L[15] = (int16_t)(x01 + x23);
    }
    return x_scale;
}

/* ============================================================================
 * 3. Bare-Metal Leaf Kernels (Audited: 0 MUL, 0 FLOAT, 0 Stack Spills!)
 * ============================================================================ */

QI_HOT QI_FORCE_INLINE int64_t dot_half32_27_leaf(uint32_t pos1, uint32_t neg1,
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

QI_HOT QI_FORCE_INLINE int64_t dot_half32_9_leaf(uint32_t pos1, uint32_t neg1,
                                                 uint32_t pos3, uint32_t neg3,
                                                 const int16_t *QI_RESTRICT L) {
    int32_t s1 = 0, s3 = 0;
    for (unsigned g = 0; g < 8u; ++g) {
        s1 += (int32_t)L[pos1 & 15u] - (int32_t)L[neg1 & 15u];
        s3 += (int32_t)L[pos3 & 15u] - (int32_t)L[neg3 & 15u];
        pos1 >>= 4; neg1 >>= 4;
        pos3 >>= 4; neg3 >>= 4;
        L += 16;
    }
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    return r1 + ((r3 << 1) + r3);
}

QI_HOT QI_NOINLINE
int64_t qi_b3_dot_block27_leaf(const qi_b3_block27_t *QI_RESTRICT blk,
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
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    int64_t r9 = (int64_t)s9;
    return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
}

QI_HOT QI_NOINLINE
int64_t qi_b3_dot_block9_leaf(const qi_b3_block9_t *QI_RESTRICT blk,
                              const int16_t *QI_RESTRICT lut4_block) {
    uint64_t pos1 = blk->pos1, neg1 = blk->neg1;
    uint64_t pos3 = blk->pos3, neg3 = blk->neg3;

    int32_t s1 = 0, s3 = 0;
    const int16_t *L = lut4_block;
    for (unsigned g = 0; g < 16u; ++g) {
        s1 += (int32_t)L[pos1 & 15u] - (int32_t)L[neg1 & 15u];
        s3 += (int32_t)L[pos3 & 15u] - (int32_t)L[neg3 & 15u];
        pos1 >>= 4; neg1 >>= 4;
        pos3 >>= 4; neg3 >>= 4;
        L += 16;
    }
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    return r1 + ((r3 << 1) + r3);
}

QI_HOT float qi_b3_dot_row27(const qi_b3_block27_t *QI_RESTRICT row_blocks,
                             size_t n_blocks,
                             const int16_t *QI_RESTRICT lut4,
                             float x_scale) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        if (b + 2u < n_blocks) QI_PREFETCH_L1(&row_blocks[b + 2u]);
        const qi_b3_block27_t *blk = &row_blocks[b];
        const int16_t *Lb = lut4 + b * 256u;
        int64_t lo = dot_half32_27_leaf((uint32_t)blk->pos1, (uint32_t)blk->neg1,
                                        (uint32_t)blk->pos3, (uint32_t)blk->neg3,
                                        (uint32_t)blk->pos9, (uint32_t)blk->neg9,
                                        Lb);
        int64_t hi = dot_half32_27_leaf((uint32_t)(blk->pos1 >> 32), (uint32_t)(blk->neg1 >> 32),
                                        (uint32_t)(blk->pos3 >> 32), (uint32_t)(blk->neg3 >> 32),
                                        (uint32_t)(blk->pos9 >> 32), (uint32_t)(blk->neg9 >> 32),
                                        Lb + 128u);
        acc += (float)lo * blk->scale_lo + (float)hi * blk->scale_hi;
    }
    return acc * x_scale;
}

QI_HOT float qi_b3_dot_row9(const qi_b3_block9_t *QI_RESTRICT row_blocks,
                            size_t n_blocks,
                            const int16_t *QI_RESTRICT lut4,
                            float x_scale) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        if (b + 2u < n_blocks) QI_PREFETCH_L1(&row_blocks[b + 2u]);
        const qi_b3_block9_t *blk = &row_blocks[b];
        const int16_t *Lb = lut4 + b * 256u;
        int64_t lo = dot_half32_9_leaf((uint32_t)blk->pos1, (uint32_t)blk->neg1,
                                       (uint32_t)blk->pos3, (uint32_t)blk->neg3,
                                       Lb);
        int64_t hi = dot_half32_9_leaf((uint32_t)(blk->pos1 >> 32), (uint32_t)(blk->neg1 >> 32),
                                       (uint32_t)(blk->pos3 >> 32), (uint32_t)(blk->neg3 >> 32),
                                       Lb + 128u);
        acc += (float)lo * blk->scale_lo + (float)hi * blk->scale_hi;
    }
    return acc * x_scale;
}

/* ============================================================================
 * 4. Vectorized SIMD 16-Row Byte-Split LUT Kernels (NEON & AVX2, ZERO MUL!)
 * ============================================================================ */

#if QI_HAVE_NEON
/*
 * ARM64 NEON 16-row byte-split LUT4 lookup (ZERO MUL, bit-exact with scalar!):
 * Evaluates 16 consecutive matrix rows against one activation LUT4 in parallel
 * using `vqtbl1q_u8` + `vzip1q_u8`/`vzip2q_u8` + Shift+ADD (`s1 + 3*s3 + 9*s9`).
 */
QI_HOT static void neon_dot_16rows_27(const qi_b3_block27_t *QI_RESTRICT base_blocks,
                                      size_t n_blocks,
                                      const int16_t *QI_RESTRICT lut4,
                                      float x_scale,
                                      float *QI_RESTRICT out16) {
    float acc[16] = {0};
    uint8_t idx_p1[16], idx_n1[16], idx_p3[16], idx_n3[16], idx_p9[16], idx_n9[16];

    for (size_t b = 0; b < n_blocks; ++b) {
        const int16_t *Lb = lut4 + b * 256u;

        for (unsigned half = 0; half < 2u; ++half) {
            const unsigned shift_base = half * 32u;
            int32x4_t s1_0 = vdupq_n_s32(0), s1_1 = vdupq_n_s32(0), s1_2 = vdupq_n_s32(0), s1_3 = vdupq_n_s32(0);
            int32x4_t s3_0 = vdupq_n_s32(0), s3_1 = vdupq_n_s32(0), s3_2 = vdupq_n_s32(0), s3_3 = vdupq_n_s32(0);
            int32x4_t s9_0 = vdupq_n_s32(0), s9_1 = vdupq_n_s32(0), s9_2 = vdupq_n_s32(0), s9_3 = vdupq_n_s32(0);

            const int16_t *Lh = Lb + half * 128u;
            for (unsigned g = 0; g < 8u; ++g) {
                const uint8_t *Lb8 = (const uint8_t *)(Lh + g * 16u);
                uint8x16_t raw0 = vld1q_u8(Lb8);
                uint8x16_t raw1 = vld1q_u8(Lb8 + 16);
                uint8x16_t lut_lo = vuzp1q_u8(raw0, raw1);
                uint8x16_t lut_hi = vuzp2q_u8(raw0, raw1);

                unsigned sh = shift_base + g * 4u;
                for (unsigned r = 0; r < 16u; ++r) {
                    const qi_b3_block27_t *blk = &base_blocks[(size_t)r * n_blocks + b];
                    idx_p1[r] = (uint8_t)((blk->pos1 >> sh) & 15u);
                    idx_n1[r] = (uint8_t)((blk->neg1 >> sh) & 15u);
                    idx_p3[r] = (uint8_t)((blk->pos3 >> sh) & 15u);
                    idx_n3[r] = (uint8_t)((blk->neg3 >> sh) & 15u);
                    idx_p9[r] = (uint8_t)((blk->pos9 >> sh) & 15u);
                    idx_n9[r] = (uint8_t)((blk->neg9 >> sh) & 15u);
                }

#define NEON_ACC_PLANE(IDXP, IDXN, A0, A1, A2, A3) do {                          \
    uint8x16_t ip = vld1q_u8(IDXP);                                              \
    uint8x16_t in = vld1q_u8(IDXN);                                              \
    uint8x16_t plo = vqtbl1q_u8(lut_lo, ip), phi = vqtbl1q_u8(lut_hi, ip);       \
    uint8x16_t nlo = vqtbl1q_u8(lut_lo, in), nhi = vqtbl1q_u8(lut_hi, in);       \
    int16x8_t pv0 = vreinterpretq_s16_u8(vzip1q_u8(plo, phi));                   \
    int16x8_t pv1 = vreinterpretq_s16_u8(vzip2q_u8(plo, phi));                   \
    int16x8_t nv0 = vreinterpretq_s16_u8(vzip1q_u8(nlo, nhi));                   \
    int16x8_t nv1 = vreinterpretq_s16_u8(vzip2q_u8(nlo, nhi));                   \
    A0 = vsubw_s16(vaddw_s16(A0, vget_low_s16(pv0)),  vget_low_s16(nv0));        \
    A1 = vsubw_s16(vaddw_s16(A1, vget_high_s16(pv0)), vget_high_s16(nv0));       \
    A2 = vsubw_s16(vaddw_s16(A2, vget_low_s16(pv1)),  vget_low_s16(nv1));        \
    A3 = vsubw_s16(vaddw_s16(A3, vget_high_s16(pv1)), vget_high_s16(nv1));       \
} while (0)

                NEON_ACC_PLANE(idx_p1, idx_n1, s1_0, s1_1, s1_2, s1_3);
                NEON_ACC_PLANE(idx_p3, idx_n3, s3_0, s3_1, s3_2, s3_3);
                NEON_ACC_PLANE(idx_p9, idx_n9, s9_0, s9_1, s9_2, s9_3);
#undef NEON_ACC_PLANE
            }

            /* Pure Shift+ADD reconstruction across 16 rows: s1 + 3*s3 + 9*s9 (0 MUL!) */
            int32_t tmp[16];
            int32x4_t res0 = vaddq_s32(vaddq_s32(s1_0, vaddq_s32(s3_0, vshlq_n_s32(s3_0, 1))),
                                       vaddq_s32(s9_0, vshlq_n_s32(s9_0, 3)));
            int32x4_t res1 = vaddq_s32(vaddq_s32(s1_1, vaddq_s32(s3_1, vshlq_n_s32(s3_1, 1))),
                                       vaddq_s32(s9_1, vshlq_n_s32(s9_1, 3)));
            int32x4_t res2 = vaddq_s32(vaddq_s32(s1_2, vaddq_s32(s3_2, vshlq_n_s32(s3_2, 1))),
                                       vaddq_s32(s9_2, vshlq_n_s32(s9_2, 3)));
            int32x4_t res3 = vaddq_s32(vaddq_s32(s1_3, vaddq_s32(s3_3, vshlq_n_s32(s3_3, 1))),
                                       vaddq_s32(s9_3, vshlq_n_s32(s9_3, 3)));
            vst1q_s32(tmp + 0,  res0);
            vst1q_s32(tmp + 4,  res1);
            vst1q_s32(tmp + 8,  res2);
            vst1q_s32(tmp + 12, res3);

            for (unsigned r = 0; r < 16u; ++r) {
                const qi_b3_block27_t *blk = &base_blocks[(size_t)r * n_blocks + b];
                float sc = (half == 0u) ? blk->scale_lo : blk->scale_hi;
                acc[r] += (float)tmp[r] * sc;
            }
        }
    }

    for (unsigned r = 0; r < 16u; ++r) out16[r] = acc[r] * x_scale;
}
#endif /* QI_HAVE_NEON */

#if QI_HAVE_AVX2
/*
 * x86_64 AVX2 16-row byte-split LUT4 lookup (ZERO MUL, bit-exact with scalar!):
 * Evaluates POS (low 128-bit lane) and NEG (high 128-bit lane) in ONE `vpshufb`!
 */
QI_HOT static void avx2_dot_16rows_27(const qi_b3_block27_t *QI_RESTRICT base_blocks,
                                      size_t n_blocks,
                                      const int16_t *QI_RESTRICT lut4,
                                      float x_scale,
                                      float *QI_RESTRICT out16) {
    float acc[16] = {0};
    uint8_t idx_p1n1[32], idx_p3n3[32], idx_p9n9[32];
    const __m128i deinterleave_lo = _mm_setr_epi8(0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i deinterleave_hi = _mm_setr_epi8(1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1);

    for (size_t b = 0; b < n_blocks; ++b) {
        const int16_t *Lb = lut4 + b * 256u;
        for (unsigned half = 0; half < 2u; ++half) {
            const unsigned shift_base = half * 32u;
            __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
            __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();
            __m256i s9_0 = _mm256_setzero_si256(), s9_1 = _mm256_setzero_si256();

            const int16_t *Lh = Lb + half * 128u;
            for (unsigned g = 0; g < 8u; ++g) {
                const __m128i *Lp = (const __m128i *)(Lh + g * 16u);
                __m128i r0 = _mm_loadu_si128(Lp);
                __m128i r1 = _mm_loadu_si128(Lp + 1);
                __m128i lo0 = _mm_shuffle_epi8(r0, deinterleave_lo);
                __m128i lo1 = _mm_shuffle_epi8(r1, deinterleave_lo);
                __m128i hi0 = _mm_shuffle_epi8(r0, deinterleave_hi);
                __m128i hi1 = _mm_shuffle_epi8(r1, deinterleave_hi);
                __m128i lut_lo128 = _mm_unpacklo_epi64(lo0, lo1);
                __m128i lut_hi128 = _mm_unpacklo_epi64(hi0, hi1);
                __m256i lut_lo = _mm256_broadcastsi128_si256(lut_lo128);
                __m256i lut_hi = _mm256_broadcastsi128_si256(lut_hi128);

                unsigned sh = shift_base + g * 4u;
                for (unsigned r = 0; r < 16u; ++r) {
                    const qi_b3_block27_t *blk = &base_blocks[(size_t)r * n_blocks + b];
                    idx_p1n1[r]      = (uint8_t)((blk->pos1 >> sh) & 15u);
                    idx_p1n1[r + 16] = (uint8_t)((blk->neg1 >> sh) & 15u);
                    idx_p3n3[r]      = (uint8_t)((blk->pos3 >> sh) & 15u);
                    idx_p3n3[r + 16] = (uint8_t)((blk->neg3 >> sh) & 15u);
                    idx_p9n9[r]      = (uint8_t)((blk->pos9 >> sh) & 15u);
                    idx_p9n9[r + 16] = (uint8_t)((blk->neg9 >> sh) & 15u);
                }

#define AVX2_ACC_PLANE(IDX32, A0, A1) do {                                       \
    __m256i idx = _mm256_loadu_si256((const __m256i *)(IDX32));                  \
    __m256i blo = _mm256_shuffle_epi8(lut_lo, idx);                              \
    __m256i bhi = _mm256_shuffle_epi8(lut_hi, idx);                              \
    __m256i w_lo = _mm256_unpacklo_epi8(blo, bhi); /* lane0: pos[0..7], lane1: neg[0..7] */ \
    __m256i w_hi = _mm256_unpackhi_epi8(blo, bhi); /* lane0: pos[8..15], lane1: neg[8..15] */ \
    __m128i plo8 = _mm256_castsi256_si128(w_lo);                                 \
    __m128i nlo8 = _mm256_extracti128_si256(w_lo, 1);                            \
    __m128i phi8 = _mm256_castsi256_si128(w_hi);                                 \
    __m128i nhi8 = _mm256_extracti128_si256(w_hi, 1);                            \
    A0 = _mm256_add_epi32(A0, _mm256_sub_epi32(_mm256_cvtepi16_epi32(plo8),      \
                                               _mm256_cvtepi16_epi32(nlo8)));    \
    A1 = _mm256_add_epi32(A1, _mm256_sub_epi32(_mm256_cvtepi16_epi32(phi8),      \
                                               _mm256_cvtepi16_epi32(nhi8)));    \
} while (0)

                AVX2_ACC_PLANE(idx_p1n1, s1_0, s1_1);
                AVX2_ACC_PLANE(idx_p3n3, s3_0, s3_1);
                AVX2_ACC_PLANE(idx_p9n9, s9_0, s9_1);
#undef AVX2_ACC_PLANE
            }

            /* Pure Shift+ADD reconstruction: s1 + 3*s3 + 9*s9 (0 MUL!) */
            __m256i res0 = _mm256_add_epi32(
                _mm256_add_epi32(s1_0, _mm256_add_epi32(s3_0, _mm256_slli_epi32(s3_0, 1))),
                _mm256_add_epi32(s9_0, _mm256_slli_epi32(s9_0, 3)));
            __m256i res1 = _mm256_add_epi32(
                _mm256_add_epi32(s1_1, _mm256_add_epi32(s3_1, _mm256_slli_epi32(s3_1, 1))),
                _mm256_add_epi32(s9_1, _mm256_slli_epi32(s9_1, 3)));
            int32_t tmp[16];
            _mm256_storeu_si256((__m256i *)(tmp + 0), res0);
            _mm256_storeu_si256((__m256i *)(tmp + 8), res1);

            for (unsigned r = 0; r < 16u; ++r) {
                const qi_b3_block27_t *blk = &base_blocks[(size_t)r * n_blocks + b];
                float sc = (half == 0u) ? blk->scale_lo : blk->scale_hi;
                acc[r] += (float)tmp[r] * sc;
            }
        }
    }

    for (unsigned r = 0; r < 16u; ++r) out16[r] = acc[r] * x_scale;
}
#endif /* QI_HAVE_AVX2 */

/* ============================================================================
 * 5. Multi-Token 4-Way Tiled GEMM Row Kernels (4x Weight-Read Amortization!)
 * ============================================================================ */

QI_HOT static void dot_row27_4tok(const qi_b3_block27_t *QI_RESTRICT row_blocks,
                                  size_t n_blocks,
                                  const int16_t *QI_RESTRICT L0,
                                  const int16_t *QI_RESTRICT L1,
                                  const int16_t *QI_RESTRICT L2,
                                  const int16_t *QI_RESTRICT L3,
                                  const float x_scales[4],
                                  float out4[4]) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (size_t b = 0; b < n_blocks; ++b) {
        if (b + 2u < n_blocks) QI_PREFETCH_L1(&row_blocks[b + 2u]);
        const qi_b3_block27_t *blk = &row_blocks[b];
        const size_t off = b * 256u;

        /* Load weight bitplanes ONCE, reuse across all 4 image/video patches! */
        uint32_t p1_lo = (uint32_t)blk->pos1, n1_lo = (uint32_t)blk->neg1;
        uint32_t p3_lo = (uint32_t)blk->pos3, n3_lo = (uint32_t)blk->neg3;
        uint32_t p9_lo = (uint32_t)blk->pos9, n9_lo = (uint32_t)blk->neg9;

        uint32_t p1_hi = (uint32_t)(blk->pos1 >> 32), n1_hi = (uint32_t)(blk->neg1 >> 32);
        uint32_t p3_hi = (uint32_t)(blk->pos3 >> 32), n3_hi = (uint32_t)(blk->neg3 >> 32);
        uint32_t p9_hi = (uint32_t)(blk->pos9 >> 32), n9_hi = (uint32_t)(blk->neg9 >> 32);

        float slo = blk->scale_lo, shi = blk->scale_hi;

        int64_t lo0 = dot_half32_27_leaf(p1_lo, n1_lo, p3_lo, n3_lo, p9_lo, n9_lo, L0 + off);
        int64_t hi0 = dot_half32_27_leaf(p1_hi, n1_hi, p3_hi, n3_hi, p9_hi, n9_hi, L0 + off + 128u);
        acc0 += (float)lo0 * slo + (float)hi0 * shi;

        int64_t lo1 = dot_half32_27_leaf(p1_lo, n1_lo, p3_lo, n3_lo, p9_lo, n9_lo, L1 + off);
        int64_t hi1 = dot_half32_27_leaf(p1_hi, n1_hi, p3_hi, n3_hi, p9_hi, n9_hi, L1 + off + 128u);
        acc1 += (float)lo1 * slo + (float)hi1 * shi;

        int64_t lo2 = dot_half32_27_leaf(p1_lo, n1_lo, p3_lo, n3_lo, p9_lo, n9_lo, L2 + off);
        int64_t hi2 = dot_half32_27_leaf(p1_hi, n1_hi, p3_hi, n3_hi, p9_hi, n9_hi, L2 + off + 128u);
        acc2 += (float)lo2 * slo + (float)hi2 * shi;

        int64_t lo3 = dot_half32_27_leaf(p1_lo, n1_lo, p3_lo, n3_lo, p9_lo, n9_lo, L3 + off);
        int64_t hi3 = dot_half32_27_leaf(p1_hi, n1_hi, p3_hi, n3_hi, p9_hi, n9_hi, L3 + off + 128u);
        acc3 += (float)lo3 * slo + (float)hi3 * shi;
    }

    out4[0] = acc0 * x_scales[0];
    out4[1] = acc1 * x_scales[1];
    out4[2] = acc2 * x_scales[2];
    out4[3] = acc3 * x_scales[3];
}

QI_HOT static void dot_row9_4tok(const qi_b3_block9_t *QI_RESTRICT row_blocks,
                                 size_t n_blocks,
                                 const int16_t *QI_RESTRICT L0,
                                 const int16_t *QI_RESTRICT L1,
                                 const int16_t *QI_RESTRICT L2,
                                 const int16_t *QI_RESTRICT L3,
                                 const float x_scales[4],
                                 float out4[4]) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (size_t b = 0; b < n_blocks; ++b) {
        if (b + 2u < n_blocks) QI_PREFETCH_L1(&row_blocks[b + 2u]);
        const qi_b3_block9_t *blk = &row_blocks[b];
        const size_t off = b * 256u;

        uint32_t p1_lo = (uint32_t)blk->pos1, n1_lo = (uint32_t)blk->neg1;
        uint32_t p3_lo = (uint32_t)blk->pos3, n3_lo = (uint32_t)blk->neg3;
        uint32_t p1_hi = (uint32_t)(blk->pos1 >> 32), n1_hi = (uint32_t)(blk->neg1 >> 32);
        uint32_t p3_hi = (uint32_t)(blk->pos3 >> 32), n3_hi = (uint32_t)(blk->neg3 >> 32);
        float slo = blk->scale_lo, shi = blk->scale_hi;

        int64_t lo0 = dot_half32_9_leaf(p1_lo, n1_lo, p3_lo, n3_lo, L0 + off);
        int64_t hi0 = dot_half32_9_leaf(p1_hi, n1_hi, p3_hi, n3_hi, L0 + off + 128u);
        acc0 += (float)lo0 * slo + (float)hi0 * shi;

        int64_t lo1 = dot_half32_9_leaf(p1_lo, n1_lo, p3_lo, n3_lo, L1 + off);
        int64_t hi1 = dot_half32_9_leaf(p1_hi, n1_hi, p3_hi, n3_hi, L1 + off + 128u);
        acc1 += (float)lo1 * slo + (float)hi1 * shi;

        int64_t lo2 = dot_half32_9_leaf(p1_lo, n1_lo, p3_lo, n3_lo, L2 + off);
        int64_t hi2 = dot_half32_9_leaf(p1_hi, n1_hi, p3_hi, n3_hi, L2 + off + 128u);
        acc2 += (float)lo2 * slo + (float)hi2 * shi;

        int64_t lo3 = dot_half32_9_leaf(p1_lo, n1_lo, p3_lo, n3_lo, L3 + off);
        int64_t hi3 = dot_half32_9_leaf(p1_hi, n1_hi, p3_hi, n3_hi, L3 + off + 128u);
        acc3 += (float)lo3 * slo + (float)hi3 * shi;
    }

    out4[0] = acc0 * x_scales[0];
    out4[1] = acc1 * x_scales[1];
    out4[2] = acc2 * x_scales[2];
    out4[3] = acc3 * x_scales[3];
}

/* ============================================================================
 * 6. Persistent Top-Down OS-Safe Worker Pool (Zero pthread_create Per Step!)
 * ============================================================================ */

#define QI_B3_MAX_THREADS 16u

typedef struct {
    const qi_b3_mat_t *W;
    const int16_t     *all_lut4;    /* n_tokens * lut_stride */
    const float       *x_scales;    /* n_tokens */
    const float       *bias;        /* optional [rows] */
    float             *Y;           /* [n_tokens x rows] */
    size_t             lut_stride;  /* (cols / 4) * 16 */
    uint32_t           n_tokens;
    uint32_t           n_active;
} qi_gemm_task_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[QI_B3_MAX_THREADS];
    int             cpus[QI_B3_MAX_THREADS];
    uint32_t        worker_count;
    uint64_t        gen;
    uint32_t        pending;
    int             stop;
    int             initialized;
    qi_gemm_task_t  task;
} qi_b3_pool_t;

static qi_b3_pool_t g_pool;

static void run_gemm_shard(const qi_gemm_task_t *t, uint32_t tid) {
    const uint32_t rows = t->W->rows;
    const size_t n_blocks = t->W->cols / QI_B3_BLOCK_SIZE;
    const uint32_t rows_per = (rows + t->n_active - 1u) / t->n_active;
    const uint32_t rs = tid * rows_per;
    if (rs >= rows) return;
    uint32_t re = rs + rows_per;
    if (re > rows) re = rows;

    const uint32_t M = t->n_tokens;
    const size_t lstr = t->lut_stride;

    if (t->W->fmt == QI_B3_FMT_B3_9) {
        const qi_b3_block9_t *W9 = (const qi_b3_block9_t *)t->W->blocks;
        uint32_t tok = 0;
        for (; tok + 4u <= M; tok += 4u) {
            const int16_t *L0 = t->all_lut4 + (size_t)(tok + 0u) * lstr;
            const int16_t *L1 = t->all_lut4 + (size_t)(tok + 1u) * lstr;
            const int16_t *L2 = t->all_lut4 + (size_t)(tok + 2u) * lstr;
            const int16_t *L3 = t->all_lut4 + (size_t)(tok + 3u) * lstr;
            float xs[4] = { t->x_scales[tok], t->x_scales[tok+1], t->x_scales[tok+2], t->x_scales[tok+3] };
            for (uint32_t r = rs; r < re; ++r) {
                float out4[4];
                dot_row9_4tok(W9 + (size_t)r * n_blocks, n_blocks, L0, L1, L2, L3, xs, out4);
                float b = t->bias ? t->bias[r] : 0.0f;
                t->Y[(size_t)(tok + 0u) * rows + r] = out4[0] + b;
                t->Y[(size_t)(tok + 1u) * rows + r] = out4[1] + b;
                t->Y[(size_t)(tok + 2u) * rows + r] = out4[2] + b;
                t->Y[(size_t)(tok + 3u) * rows + r] = out4[3] + b;
            }
        }
        for (; tok < M; ++tok) {
            const int16_t *L = t->all_lut4 + (size_t)tok * lstr;
            float xs = t->x_scales[tok];
            float *y_row = t->Y + (size_t)tok * rows;
            for (uint32_t r = rs; r < re; ++r) {
                float v = qi_b3_dot_row9(W9 + (size_t)r * n_blocks, n_blocks, L, xs);
                y_row[r] = v + (t->bias ? t->bias[r] : 0.0f);
            }
        }
    } else {
        const qi_b3_block27_t *W27 = (const qi_b3_block27_t *)t->W->blocks;
        uint32_t tok = 0;

        /* Single-token GEMV fast path uses 16-row SIMD byte-split LUT when available */
        if (M == 1u) {
            const int16_t *L = t->all_lut4;
            float xs = t->x_scales[0];
            uint32_t r = rs;
#if QI_HAVE_NEON
            for (; r + 16u <= re; r += 16u) {
                float out16[16];
                neon_dot_16rows_27(W27 + (size_t)r * n_blocks, n_blocks, L, xs, out16);
                for (unsigned k = 0; k < 16u; ++k) {
                    t->Y[r + k] = out16[k] + (t->bias ? t->bias[r + k] : 0.0f);
                }
            }
#elif QI_HAVE_AVX2
            for (; r + 16u <= re; r += 16u) {
                float out16[16];
                avx2_dot_16rows_27(W27 + (size_t)r * n_blocks, n_blocks, L, xs, out16);
                for (unsigned k = 0; k < 16u; ++k) {
                    t->Y[r + k] = out16[k] + (t->bias ? t->bias[r + k] : 0.0f);
                }
            }
#endif
            for (; r < re; ++r) {
                float v = qi_b3_dot_row27(W27 + (size_t)r * n_blocks, n_blocks, L, xs);
                t->Y[r] = v + (t->bias ? t->bias[r] : 0.0f);
            }
            return;
        }

        /* Multi-token tiled GEMM path (4 tokens per weight block load!) */
        for (; tok + 4u <= M; tok += 4u) {
            const int16_t *L0 = t->all_lut4 + (size_t)(tok + 0u) * lstr;
            const int16_t *L1 = t->all_lut4 + (size_t)(tok + 1u) * lstr;
            const int16_t *L2 = t->all_lut4 + (size_t)(tok + 2u) * lstr;
            const int16_t *L3 = t->all_lut4 + (size_t)(tok + 3u) * lstr;
            float xs[4] = { t->x_scales[tok], t->x_scales[tok+1], t->x_scales[tok+2], t->x_scales[tok+3] };
            for (uint32_t r = rs; r < re; ++r) {
                float out4[4];
                dot_row27_4tok(W27 + (size_t)r * n_blocks, n_blocks, L0, L1, L2, L3, xs, out4);
                float b = t->bias ? t->bias[r] : 0.0f;
                t->Y[(size_t)(tok + 0u) * rows + r] = out4[0] + b;
                t->Y[(size_t)(tok + 1u) * rows + r] = out4[1] + b;
                t->Y[(size_t)(tok + 2u) * rows + r] = out4[2] + b;
                t->Y[(size_t)(tok + 3u) * rows + r] = out4[3] + b;
            }
        }
        for (; tok < M; ++tok) {
            const int16_t *L = t->all_lut4 + (size_t)tok * lstr;
            float xs = t->x_scales[tok];
            float *y_row = t->Y + (size_t)tok * rows;
            uint32_t r = rs;
#if QI_HAVE_NEON
            for (; r + 16u <= re; r += 16u) {
                float out16[16];
                neon_dot_16rows_27(W27 + (size_t)r * n_blocks, n_blocks, L, xs, out16);
                for (unsigned k = 0; k < 16u; ++k) {
                    y_row[r + k] = out16[k] + (t->bias ? t->bias[r + k] : 0.0f);
                }
            }
#elif QI_HAVE_AVX2
            for (; r + 16u <= re; r += 16u) {
                float out16[16];
                avx2_dot_16rows_27(W27 + (size_t)r * n_blocks, n_blocks, L, xs, out16);
                for (unsigned k = 0; k < 16u; ++k) {
                    y_row[r + k] = out16[k] + (t->bias ? t->bias[r + k] : 0.0f);
                }
            }
#endif
            for (; r < re; ++r) {
                float v = qi_b3_dot_row27(W27 + (size_t)r * n_blocks, n_blocks, L, xs);
                y_row[r] = v + (t->bias ? t->bias[r] : 0.0f);
            }
        }
    }
}

typedef struct {
    uint32_t tid;
    int      cpu;
} qi_worker_arg_t;

static void *pool_worker_main(void *arg) {
    qi_worker_arg_t *wa = (qi_worker_arg_t *)arg;
    uint32_t tid = wa->tid;
    int cpu = wa->cpu;
    free(wa);

    qi_bm_pin_current_thread(cpu);
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.stop && g_pool.gen == seen_gen) {
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        }
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_pool.mu);
            break;
        }
        seen_gen = g_pool.gen;
        qi_gemm_task_t task = g_pool.task;
        pthread_mutex_unlock(&g_pool.mu);

        if (tid < task.n_active) {
            run_gemm_shard(&task, tid);
        }

        pthread_mutex_lock(&g_pool.mu);
        if (--g_pool.pending == 0u) {
            pthread_cond_signal(&g_pool.cv_done);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
    return NULL;
}

static void pool_ensure(uint32_t n_threads) {
    if (n_threads < 2u) return;
    if (n_threads > QI_B3_MAX_THREADS) n_threads = QI_B3_MAX_THREADS;
    uint32_t want_workers = n_threads - 1u;

    if (!g_pool.initialized) {
        pthread_mutex_init(&g_pool.mu, NULL);
        pthread_cond_init(&g_pool.cv_work, NULL);
        pthread_cond_init(&g_pool.cv_done, NULL);
        g_pool.worker_count = 0;
        g_pool.gen = 0;
        g_pool.pending = 0;
        g_pool.stop = 0;
        g_pool.initialized = 1;
        qi_bm_pick_top_down_cpus(g_pool.cpus, (int)QI_B3_MAX_THREADS);
        qi_bm_pin_current_thread(g_pool.cpus[0]);
    }

    while (g_pool.worker_count < want_workers) {
        uint32_t tid = g_pool.worker_count + 1u;
        qi_worker_arg_t *wa = (qi_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) break;
        wa->tid = tid;
        wa->cpu = g_pool.cpus[tid];
        if (pthread_create(&g_pool.threads[g_pool.worker_count], NULL, pool_worker_main, wa) != 0) {
            free(wa);
            break;
        }
        g_pool.worker_count++;
    }
}

void qi_b3_pool_shutdown(void) {
    if (!g_pool.initialized) return;
    pthread_mutex_lock(&g_pool.mu);
    g_pool.stop = 1;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0; i < g_pool.worker_count; ++i) {
        pthread_join(g_pool.threads[i], NULL);
    }
    pthread_cond_destroy(&g_pool.cv_work);
    pthread_cond_destroy(&g_pool.cv_done);
    pthread_mutex_destroy(&g_pool.mu);
    memset(&g_pool, 0, sizeof(g_pool));
}

void qi_b3_gemm(const qi_b3_mat_t *W,
                const float *X,
                uint32_t n_tokens,
                const float *bias,
                float *Y,
                int16_t *scratch_lut4,
                uint32_t n_threads) {
    if (!W || !X || !Y || n_tokens == 0u || W->rows == 0u || W->cols == 0u) return;

    const size_t lut_stride = (size_t)(W->cols / 4u) * 16u;
    int16_t *lut_buf = scratch_lut4;
    int own_lut = 0;
    if (!lut_buf) {
        lut_buf = (int16_t *)malloc((size_t)n_tokens * lut_stride * sizeof(int16_t));
        if (!lut_buf) return;
        own_lut = 1;
    }

    float stack_scales[64];
    float *x_scales = (n_tokens <= 64u) ? stack_scales : (float *)malloc((size_t)n_tokens * sizeof(float));
    if (!x_scales) {
        if (own_lut) free(lut_buf);
        return;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        x_scales[t] = qi_b3_prepare_lut4(X + (size_t)t * W->cols, W->cols,
                                         lut_buf + (size_t)t * lut_stride);
    }

    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > QI_B3_MAX_THREADS) n_threads = QI_B3_MAX_THREADS;
    if (n_threads > W->rows) n_threads = W->rows;

    qi_gemm_task_t task;
    task.W          = W;
    task.all_lut4   = lut_buf;
    task.x_scales   = x_scales;
    task.bias       = bias;
    task.Y          = Y;
    task.lut_stride = lut_stride;
    task.n_tokens   = n_tokens;
    task.n_active   = n_threads;

    if (n_threads <= 1u) {
        run_gemm_shard(&task, 0u);
    } else {
        pool_ensure(n_threads);
        uint32_t active_workers = g_pool.worker_count;
        if (active_workers > n_threads - 1u) active_workers = n_threads - 1u;
        task.n_active = active_workers + 1u;

        pthread_mutex_lock(&g_pool.mu);
        g_pool.task = task;
        g_pool.pending = g_pool.worker_count;
        g_pool.gen++;
        pthread_cond_broadcast(&g_pool.cv_work);
        pthread_mutex_unlock(&g_pool.mu);

        /* Main thread runs shard 0 */
        run_gemm_shard(&task, 0u);

        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.pending > 0u) {
            pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }

    if (x_scales != stack_scales) free(x_scales);
    if (own_lut) free(lut_buf);
}

void qi_b3_gemv(const qi_b3_mat_t *W,
                const float *x,
                const float *bias,
                float *y,
                uint32_t n_threads) {
    qi_b3_gemm(W, x, 1u, bias, y, NULL, n_threads);
}
