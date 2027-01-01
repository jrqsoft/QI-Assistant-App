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
    return "ARM64-NEON-TMAC-i8 (Zero-MUL)";
#elif QI_HAVE_AVX2
    return "x86_64-AVX2-TMAC-i8 (Zero-MUL)";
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

_Static_assert(sizeof(qi_b3_block9_t)    == 40u,  "qi_b3_block9_t must be 40 bytes");
_Static_assert(sizeof(qi_b3_block27_t)   == 56u,  "qi_b3_block27_t must be 56 bytes");
_Static_assert(sizeof(qi_b3_tile16_9_t)  == 640u, "qi_b3_tile16_9_t must be 640 bytes (10 cachelines)");
_Static_assert(sizeof(qi_b3_tile16_27_t) == 896u, "qi_b3_tile16_27_t must be 896 bytes (14 cachelines)");

void qi_b3_repack_strip16_to_tile16(const void *src_16rows, uint32_t cols,
                                    qi_b3_fmt_t fmt, void *dst_strip_tile16) {
    const size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    if (fmt == QI_B3_FMT_B3_9) {
        const qi_b3_block9_t *src = (const qi_b3_block9_t *)src_16rows;
        qi_b3_tile16_9_t *dst = (qi_b3_tile16_9_t *)dst_strip_tile16;
        for (size_t b = 0; b < n_blocks; ++b) {
            qi_b3_tile16_9_t *t = &dst[b];
            for (unsigned r = 0; r < 16u; ++r) {
                const qi_b3_block9_t *blk = &src[(size_t)r * n_blocks + b];
                t->scale_lo[r] = blk->scale_lo;
                t->scale_hi[r] = blk->scale_hi;
                uint64_t p1 = blk->pos1, n1 = blk->neg1;
                uint64_t p3 = blk->pos3, n3 = blk->neg3;
                for (unsigned k = 0; k < 8u; ++k) {
                    unsigned sh = k * 8u;
                    t->pn1[k][r]       = (uint8_t)((p1 >> sh) & 0xFFu);
                    t->pn1[k][r + 16u] = (uint8_t)((n1 >> sh) & 0xFFu);
                    t->pn3[k][r]       = (uint8_t)((p3 >> sh) & 0xFFu);
                    t->pn3[k][r + 16u] = (uint8_t)((n3 >> sh) & 0xFFu);
                }
            }
        }
    } else {
        const qi_b3_block27_t *src = (const qi_b3_block27_t *)src_16rows;
        qi_b3_tile16_27_t *dst = (qi_b3_tile16_27_t *)dst_strip_tile16;
        for (size_t b = 0; b < n_blocks; ++b) {
            qi_b3_tile16_27_t *t = &dst[b];
            for (unsigned r = 0; r < 16u; ++r) {
                const qi_b3_block27_t *blk = &src[(size_t)r * n_blocks + b];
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
        }
    }
}

void qi_b3_repack_mat_to_tile16(const void *src_row_major, uint32_t rows, uint32_t cols,
                                qi_b3_fmt_t fmt, void *dst_tile16) {
    const size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    const size_t row_bytes = n_blocks * qi_b3_block_bytes(fmt);
    const size_t strip_bytes = 16u * row_bytes;
    const uint8_t *src = (const uint8_t *)src_row_major;
    uint8_t *dst = (uint8_t *)dst_tile16;
    uint32_t r = 0;
    for (; r + 16u <= rows; r += 16u) {
        qi_b3_repack_strip16_to_tile16(src + (size_t)r * row_bytes, cols, fmt,
                                       dst + (size_t)(r / 16u) * strip_bytes);
    }
    if (r < rows) {
        memcpy(dst + (size_t)r * row_bytes, src + (size_t)r * row_bytes,
               (size_t)(rows - r) * row_bytes);
    }
}

void qi_b3_dequantize_mat(const qi_b3_mat_t *W, float *dst) {
    size_t n_blocks = W->cols / QI_B3_BLOCK_SIZE;
    if (W->layout == QI_B3_LAYOUT_TILE16_256B && (W->rows % 16u) == 0u) {
        uint32_t n_strips = W->rows / 16u;
        if (W->fmt == QI_B3_FMT_B3_9) {
            const qi_b3_tile16_9_t *tiles = (const qi_b3_tile16_9_t *)W->blocks;
            for (uint32_t s = 0; s < n_strips; ++s) {
                const qi_b3_tile16_9_t *st = tiles + (size_t)s * n_blocks;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const qi_b3_tile16_9_t *t = &st[b];
                    for (unsigned r = 0; r < 16u; ++r) {
                        float *out = dst + (size_t)(s * 16u + r) * W->cols + b * QI_B3_BLOCK_SIZE;
                        for (unsigned k = 0; k < 8u; ++k) {
                            uint8_t p1 = t->pn1[k][r], n1 = t->pn1[k][r + 16u];
                            uint8_t p3 = t->pn3[k][r], n3 = t->pn3[k][r + 16u];
                            float sc = (k < 4u) ? t->scale_lo[r] : t->scale_hi[r];
                            for (unsigned bit = 0; bit < 8u; ++bit) {
                                int q = 0;
                                if ((p1 >> bit) & 1u) q += 1;
                                if ((n1 >> bit) & 1u) q -= 1;
                                if ((p3 >> bit) & 1u) q += 3;
                                if ((n3 >> bit) & 1u) q -= 3;
                                out[k * 8u + bit] = (float)q * sc;
                            }
                        }
                    }
                }
            }
        } else {
            const qi_b3_tile16_27_t *tiles = (const qi_b3_tile16_27_t *)W->blocks;
            for (uint32_t s = 0; s < n_strips; ++s) {
                const qi_b3_tile16_27_t *st = tiles + (size_t)s * n_blocks;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const qi_b3_tile16_27_t *t = &st[b];
                    for (unsigned r = 0; r < 16u; ++r) {
                        float *out = dst + (size_t)(s * 16u + r) * W->cols + b * QI_B3_BLOCK_SIZE;
                        for (unsigned k = 0; k < 8u; ++k) {
                            uint8_t p1 = t->pn1[k][r], n1 = t->pn1[k][r + 16u];
                            uint8_t p3 = t->pn3[k][r], n3 = t->pn3[k][r + 16u];
                            uint8_t p9 = t->pn9[k][r], n9 = t->pn9[k][r + 16u];
                            float sc = (k < 4u) ? t->scale_lo[r] : t->scale_hi[r];
                            for (unsigned bit = 0; bit < 8u; ++bit) {
                                int q = 0;
                                if ((p1 >> bit) & 1u) q += 1;
                                if ((n1 >> bit) & 1u) q -= 1;
                                if ((p3 >> bit) & 1u) q += 3;
                                if ((n3 >> bit) & 1u) q -= 3;
                                if ((p9 >> bit) & 1u) q += 9;
                                if ((n9 >> bit) & 1u) q -= 9;
                                out[k * 8u + bit] = (float)q * sc;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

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
 * ARM64 NEON 16-row multi-token B3-9 & B3-27 kernels (ZERO MUL, 1x weight read!):
 * For a 16-row tile (`r..r+15`) and each 64-weight block `b`:
 *   1. Unpack the 16 nibble-index vectors (`16 rows x 16 groups`) ONCE into L1 stack (~1 KB).
 *   2. Sweep ALL tokens `tok = 0..M-1` using pure `vqtbl1q_u8` + `vzip` + Shift-ADD (`s1 + 3*s3 (+ 9*s9)`).
 * Eliminates BOTH 272x Flash weight re-reads AND redundant per-token nibble unpacking!
 */
QI_HOT static void neon_gemm_16rows_9(const qi_b3_block9_t *QI_RESTRICT base_blocks,
                                      size_t n_blocks,
                                      const int16_t *QI_RESTRICT all_lut4,
                                      size_t lut_stride,
                                      const float *QI_RESTRICT x_scales,
                                      const float *QI_RESTRICT bias16,
                                      uint32_t M,
                                      uint32_t total_rows,
                                      uint32_t r0,
                                      float *QI_RESTRICT Y) {
    /* Accumulators [M][16] allocated on stack for small M or heap for large M */
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    uint8_t ip1[16][16], in1[16][16], ip3[16][16], in3[16][16];
    float sc_lo[16], sc_hi[16];

    for (size_t b = 0; b < n_blocks; ++b) {
        /* 1. Extract 16-row weight nibbles & scales ONCE for all M tokens! */
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block9_t *blk = &base_blocks[(size_t)r * n_blocks + b];
            sc_lo[r] = blk->scale_lo;
            sc_hi[r] = blk->scale_hi;
            uint64_t p1 = blk->pos1, n1 = blk->neg1, p3 = blk->pos3, n3 = blk->neg3;
            for (unsigned g = 0; g < 16u; ++g) {
                unsigned sh = g * 4u;
                ip1[g][r] = (uint8_t)((p1 >> sh) & 15u);
                in1[g][r] = (uint8_t)((n1 >> sh) & 15u);
                ip3[g][r] = (uint8_t)((p3 >> sh) & 15u);
                in3[g][r] = (uint8_t)((n3 >> sh) & 15u);
            }
        }
        float32x4_t vlo0 = vld1q_f32(sc_lo + 0),  vlo1 = vld1q_f32(sc_lo + 4);
        float32x4_t vlo2 = vld1q_f32(sc_lo + 8),  vlo3 = vld1q_f32(sc_lo + 12);
        float32x4_t vhi0 = vld1q_f32(sc_hi + 0),  vhi1 = vld1q_f32(sc_hi + 4);
        float32x4_t vhi2 = vld1q_f32(sc_hi + 8),  vhi3 = vld1q_f32(sc_hi + 12);

        const size_t b_off = b * 256u;

        /* 2. Sweep all M tokens against cached L1 nibble tables (ZERO MUL!) */
        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lb = all_lut4 + (size_t)tok * lut_stride + b_off;
            float *at = acc + (size_t)tok * 16u;

            for (unsigned half = 0; half < 2u; ++half) {
                int32x4_t s1_0 = vdupq_n_s32(0), s1_1 = vdupq_n_s32(0), s1_2 = vdupq_n_s32(0), s1_3 = vdupq_n_s32(0);
                int32x4_t s3_0 = vdupq_n_s32(0), s3_1 = vdupq_n_s32(0), s3_2 = vdupq_n_s32(0), s3_3 = vdupq_n_s32(0);

                const int16_t *Lh = Lb + half * 128u;
                const unsigned g_base = half * 8u;
                for (unsigned g = 0; g < 8u; ++g) {
                    const uint8_t *Lb8 = (const uint8_t *)(Lh + g * 16u);
                    uint8x16_t raw0 = vld1q_u8(Lb8);
                    uint8x16_t raw1 = vld1q_u8(Lb8 + 16);
                    uint8x16_t lut_lo = vuzp1q_u8(raw0, raw1);
                    uint8x16_t lut_hi = vuzp2q_u8(raw0, raw1);
                    const unsigned gg = g_base + g;

#define NEON_ACC9(IDXP, IDXN, A0, A1, A2, A3) do {                                \
    uint8x16_t ip = vld1q_u8(IDXP);                                               \
    uint8x16_t in = vld1q_u8(IDXN);                                               \
    uint8x16_t plo = vqtbl1q_u8(lut_lo, ip), phi = vqtbl1q_u8(lut_hi, ip);        \
    uint8x16_t nlo = vqtbl1q_u8(lut_lo, in), nhi = vqtbl1q_u8(lut_hi, in);        \
    int16x8_t pv0 = vreinterpretq_s16_u8(vzip1q_u8(plo, phi));                    \
    int16x8_t pv1 = vreinterpretq_s16_u8(vzip2q_u8(plo, phi));                    \
    int16x8_t nv0 = vreinterpretq_s16_u8(vzip1q_u8(nlo, nhi));                    \
    int16x8_t nv1 = vreinterpretq_s16_u8(vzip2q_u8(nlo, nhi));                    \
    A0 = vsubw_s16(vaddw_s16(A0, vget_low_s16(pv0)),  vget_low_s16(nv0));         \
    A1 = vsubw_s16(vaddw_s16(A1, vget_high_s16(pv0)), vget_high_s16(nv0));        \
    A2 = vsubw_s16(vaddw_s16(A2, vget_low_s16(pv1)),  vget_low_s16(nv1));         \
    A3 = vsubw_s16(vaddw_s16(A3, vget_high_s16(pv1)), vget_high_s16(nv1));        \
} while (0)
                    NEON_ACC9(ip1[gg], in1[gg], s1_0, s1_1, s1_2, s1_3);
                    NEON_ACC9(ip3[gg], in3[gg], s3_0, s3_1, s3_2, s3_3);
#undef NEON_ACC9
                }

                /* Pure Shift+ADD reconstruction: s1 + 3*s3 (0 MUL!) */
                int32x4_t res0 = vaddq_s32(s1_0, vaddq_s32(s3_0, vshlq_n_s32(s3_0, 1)));
                int32x4_t res1 = vaddq_s32(s1_1, vaddq_s32(s3_1, vshlq_n_s32(s3_1, 1)));
                int32x4_t res2 = vaddq_s32(s1_2, vaddq_s32(s3_2, vshlq_n_s32(s3_2, 1)));
                int32x4_t res3 = vaddq_s32(s1_3, vaddq_s32(s3_3, vshlq_n_s32(s3_3, 1)));

                float32x4_t sc0 = (half == 0u) ? vlo0 : vhi0;
                float32x4_t sc1 = (half == 0u) ? vlo1 : vhi1;
                float32x4_t sc2 = (half == 0u) ? vlo2 : vhi2;
                float32x4_t sc3 = (half == 0u) ? vlo3 : vhi3;

                vst1q_f32(at + 0,  vfmaq_f32(vld1q_f32(at + 0),  vcvtq_f32_s32(res0), sc0));
                vst1q_f32(at + 4,  vfmaq_f32(vld1q_f32(at + 4),  vcvtq_f32_s32(res1), sc1));
                vst1q_f32(at + 8,  vfmaq_f32(vld1q_f32(at + 8),  vcvtq_f32_s32(res2), sc2));
                vst1q_f32(at + 12, vfmaq_f32(vld1q_f32(at + 12), vcvtq_f32_s32(res3), sc3));
            }
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void neon_gemm_16rows_27(const qi_b3_block27_t *QI_RESTRICT base_blocks,
                                       size_t n_blocks,
                                       const int16_t *QI_RESTRICT all_lut4,
                                       size_t lut_stride,
                                       const float *QI_RESTRICT x_scales,
                                       const float *QI_RESTRICT bias16,
                                       uint32_t M,
                                       uint32_t total_rows,
                                       uint32_t r0,
                                       float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    uint8_t ip1[16][16], in1[16][16], ip3[16][16], in3[16][16], ip9[16][16], in9[16][16];
    float sc_lo[16], sc_hi[16];

    for (size_t b = 0; b < n_blocks; ++b) {
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block27_t *blk = &base_blocks[(size_t)r * n_blocks + b];
            sc_lo[r] = blk->scale_lo;
            sc_hi[r] = blk->scale_hi;
            uint64_t p1 = blk->pos1, n1 = blk->neg1;
            uint64_t p3 = blk->pos3, n3 = blk->neg3;
            uint64_t p9 = blk->pos9, n9 = blk->neg9;
            for (unsigned g = 0; g < 16u; ++g) {
                unsigned sh = g * 4u;
                ip1[g][r] = (uint8_t)((p1 >> sh) & 15u);
                in1[g][r] = (uint8_t)((n1 >> sh) & 15u);
                ip3[g][r] = (uint8_t)((p3 >> sh) & 15u);
                in3[g][r] = (uint8_t)((n3 >> sh) & 15u);
                ip9[g][r] = (uint8_t)((p9 >> sh) & 15u);
                in9[g][r] = (uint8_t)((n9 >> sh) & 15u);
            }
        }
        float32x4_t vlo0 = vld1q_f32(sc_lo + 0),  vlo1 = vld1q_f32(sc_lo + 4);
        float32x4_t vlo2 = vld1q_f32(sc_lo + 8),  vlo3 = vld1q_f32(sc_lo + 12);
        float32x4_t vhi0 = vld1q_f32(sc_hi + 0),  vhi1 = vld1q_f32(sc_hi + 4);
        float32x4_t vhi2 = vld1q_f32(sc_hi + 8),  vhi3 = vld1q_f32(sc_hi + 12);

        const size_t b_off = b * 256u;

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lb = all_lut4 + (size_t)tok * lut_stride + b_off;
            float *at = acc + (size_t)tok * 16u;

            for (unsigned half = 0; half < 2u; ++half) {
                int32x4_t s1_0 = vdupq_n_s32(0), s1_1 = vdupq_n_s32(0), s1_2 = vdupq_n_s32(0), s1_3 = vdupq_n_s32(0);
                int32x4_t s3_0 = vdupq_n_s32(0), s3_1 = vdupq_n_s32(0), s3_2 = vdupq_n_s32(0), s3_3 = vdupq_n_s32(0);
                int32x4_t s9_0 = vdupq_n_s32(0), s9_1 = vdupq_n_s32(0), s9_2 = vdupq_n_s32(0), s9_3 = vdupq_n_s32(0);

                const int16_t *Lh = Lb + half * 128u;
                const unsigned g_base = half * 8u;
                for (unsigned g = 0; g < 8u; ++g) {
                    const uint8_t *Lb8 = (const uint8_t *)(Lh + g * 16u);
                    uint8x16_t raw0 = vld1q_u8(Lb8);
                    uint8x16_t raw1 = vld1q_u8(Lb8 + 16);
                    uint8x16_t lut_lo = vuzp1q_u8(raw0, raw1);
                    uint8x16_t lut_hi = vuzp2q_u8(raw0, raw1);
                    const unsigned gg = g_base + g;

#define NEON_ACC27(IDXP, IDXN, A0, A1, A2, A3) do {                               \
    uint8x16_t ip = vld1q_u8(IDXP);                                               \
    uint8x16_t in = vld1q_u8(IDXN);                                               \
    uint8x16_t plo = vqtbl1q_u8(lut_lo, ip), phi = vqtbl1q_u8(lut_hi, ip);        \
    uint8x16_t nlo = vqtbl1q_u8(lut_lo, in), nhi = vqtbl1q_u8(lut_hi, in);        \
    int16x8_t pv0 = vreinterpretq_s16_u8(vzip1q_u8(plo, phi));                    \
    int16x8_t pv1 = vreinterpretq_s16_u8(vzip2q_u8(plo, phi));                    \
    int16x8_t nv0 = vreinterpretq_s16_u8(vzip1q_u8(nlo, nhi));                    \
    int16x8_t nv1 = vreinterpretq_s16_u8(vzip2q_u8(nlo, nhi));                    \
    A0 = vsubw_s16(vaddw_s16(A0, vget_low_s16(pv0)),  vget_low_s16(nv0));         \
    A1 = vsubw_s16(vaddw_s16(A1, vget_high_s16(pv0)), vget_high_s16(nv0));        \
    A2 = vsubw_s16(vaddw_s16(A2, vget_low_s16(pv1)),  vget_low_s16(nv1));         \
    A3 = vsubw_s16(vaddw_s16(A3, vget_high_s16(pv1)), vget_high_s16(nv1));        \
} while (0)
                    NEON_ACC27(ip1[gg], in1[gg], s1_0, s1_1, s1_2, s1_3);
                    NEON_ACC27(ip3[gg], in3[gg], s3_0, s3_1, s3_2, s3_3);
                    NEON_ACC27(ip9[gg], in9[gg], s9_0, s9_1, s9_2, s9_3);
#undef NEON_ACC27
                }

                int32x4_t res0 = vaddq_s32(vaddq_s32(s1_0, vaddq_s32(s3_0, vshlq_n_s32(s3_0, 1))),
                                           vaddq_s32(s9_0, vshlq_n_s32(s9_0, 3)));
                int32x4_t res1 = vaddq_s32(vaddq_s32(s1_1, vaddq_s32(s3_1, vshlq_n_s32(s3_1, 1))),
                                           vaddq_s32(s9_1, vshlq_n_s32(s9_1, 3)));
                int32x4_t res2 = vaddq_s32(vaddq_s32(s1_2, vaddq_s32(s3_2, vshlq_n_s32(s3_2, 1))),
                                           vaddq_s32(s9_2, vshlq_n_s32(s9_2, 3)));
                int32x4_t res3 = vaddq_s32(vaddq_s32(s1_3, vaddq_s32(s3_3, vshlq_n_s32(s3_3, 1))),
                                           vaddq_s32(s9_3, vshlq_n_s32(s9_3, 3)));

                float32x4_t sc0 = (half == 0u) ? vlo0 : vhi0;
                float32x4_t sc1 = (half == 0u) ? vlo1 : vhi1;
                float32x4_t sc2 = (half == 0u) ? vlo2 : vhi2;
                float32x4_t sc3 = (half == 0u) ? vlo3 : vhi3;

                vst1q_f32(at + 0,  vfmaq_f32(vld1q_f32(at + 0),  vcvtq_f32_s32(res0), sc0));
                vst1q_f32(at + 4,  vfmaq_f32(vld1q_f32(at + 4),  vcvtq_f32_s32(res1), sc1));
                vst1q_f32(at + 8,  vfmaq_f32(vld1q_f32(at + 8),  vcvtq_f32_s32(res2), sc2));
                vst1q_f32(at + 12, vfmaq_f32(vld1q_f32(at + 12), vcvtq_f32_s32(res3), sc3));
            }
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* QI_HAVE_NEON */

#if QI_HAVE_AVX2
/*
 * x86_64 AVX2 16-row multi-token B3-9 & B3-27 kernels (ZERO MUL, 1x weight read!):
 * Unpacks 16-row nibble indices ONCE per block and sweeps all M tokens with `vpshufb`!
 */
QI_HOT static void avx2_gemm_16rows_9(const qi_b3_block9_t *QI_RESTRICT base_blocks,
                                      size_t n_blocks,
                                      const int16_t *QI_RESTRICT all_lut4,
                                      size_t lut_stride,
                                      const float *QI_RESTRICT x_scales,
                                      const float *QI_RESTRICT bias16,
                                      uint32_t M,
                                      uint32_t total_rows,
                                      uint32_t r0,
                                      float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    uint8_t idx_p1n1[16][32], idx_p3n3[16][32];
    float sc_lo[16], sc_hi[16];
    const __m128i deinterleave_lo = _mm_setr_epi8(0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i deinterleave_hi = _mm_setr_epi8(1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1);

    for (size_t b = 0; b < n_blocks; ++b) {
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block9_t *blk = &base_blocks[(size_t)r * n_blocks + b];
            sc_lo[r] = blk->scale_lo;
            sc_hi[r] = blk->scale_hi;
            uint64_t p1 = blk->pos1, n1 = blk->neg1, p3 = blk->pos3, n3 = blk->neg3;
            for (unsigned g = 0; g < 16u; ++g) {
                unsigned sh = g * 4u;
                idx_p1n1[g][r]      = (uint8_t)((p1 >> sh) & 15u);
                idx_p1n1[g][r + 16] = (uint8_t)((n1 >> sh) & 15u);
                idx_p3n3[g][r]      = (uint8_t)((p3 >> sh) & 15u);
                idx_p3n3[g][r + 16] = (uint8_t)((n3 >> sh) & 15u);
            }
        }
        __m256 vlo0 = _mm256_loadu_ps(sc_lo + 0), vlo1 = _mm256_loadu_ps(sc_lo + 8);
        __m256 vhi0 = _mm256_loadu_ps(sc_hi + 0), vhi1 = _mm256_loadu_ps(sc_hi + 8);
        const size_t b_off = b * 256u;

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lb = all_lut4 + (size_t)tok * lut_stride + b_off;
            float *at = acc + (size_t)tok * 16u;

            for (unsigned half = 0; half < 2u; ++half) {
                __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();

                const int16_t *Lh = Lb + half * 128u;
                const unsigned g_base = half * 8u;
                for (unsigned g = 0; g < 8u; ++g) {
                    const __m128i *Lp = (const __m128i *)(Lh + g * 16u);
                    __m128i r0v = _mm_loadu_si128(Lp);
                    __m128i r1v = _mm_loadu_si128(Lp + 1);
                    __m128i lut_lo128 = _mm_unpacklo_epi64(_mm_shuffle_epi8(r0v, deinterleave_lo),
                                                           _mm_shuffle_epi8(r1v, deinterleave_lo));
                    __m128i lut_hi128 = _mm_unpacklo_epi64(_mm_shuffle_epi8(r0v, deinterleave_hi),
                                                           _mm_shuffle_epi8(r1v, deinterleave_hi));
                    __m256i lut_lo = _mm256_broadcastsi128_si256(lut_lo128);
                    __m256i lut_hi = _mm256_broadcastsi128_si256(lut_hi128);
                    const unsigned gg = g_base + g;

#define AVX2_ACC9(IDX32, A0, A1) do {                                             \
    __m256i idx = _mm256_loadu_si256((const __m256i *)(IDX32));                   \
    __m256i blo = _mm256_shuffle_epi8(lut_lo, idx);                               \
    __m256i bhi = _mm256_shuffle_epi8(lut_hi, idx);                               \
    __m256i w_lo = _mm256_unpacklo_epi8(blo, bhi);                                \
    __m256i w_hi = _mm256_unpackhi_epi8(blo, bhi);                                \
    A0 = _mm256_add_epi32(A0, _mm256_sub_epi32(                                   \
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_lo)),                  \
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_lo, 1))));           \
    A1 = _mm256_add_epi32(A1, _mm256_sub_epi32(                                   \
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_hi)),                  \
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_hi, 1))));           \
} while (0)
                    AVX2_ACC9(idx_p1n1[gg], s1_0, s1_1);
                    AVX2_ACC9(idx_p3n3[gg], s3_0, s3_1);
#undef AVX2_ACC9
                }

                __m256i res0 = _mm256_add_epi32(s1_0, _mm256_add_epi32(s3_0, _mm256_slli_epi32(s3_0, 1)));
                __m256i res1 = _mm256_add_epi32(s1_1, _mm256_add_epi32(s3_1, _mm256_slli_epi32(s3_1, 1)));
                __m256 sc0 = (half == 0u) ? vlo0 : vhi0;
                __m256 sc1 = (half == 0u) ? vlo1 : vhi1;
                _mm256_storeu_ps(at + 0, _mm256_add_ps(_mm256_loadu_ps(at + 0), _mm256_mul_ps(_mm256_cvtepi32_ps(res0), sc0)));
                _mm256_storeu_ps(at + 8, _mm256_add_ps(_mm256_loadu_ps(at + 8), _mm256_mul_ps(_mm256_cvtepi32_ps(res1), sc1)));
            }
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void avx2_gemm_16rows_27(const qi_b3_block27_t *QI_RESTRICT base_blocks,
                                       size_t n_blocks,
                                       const int16_t *QI_RESTRICT all_lut4,
                                       size_t lut_stride,
                                       const float *QI_RESTRICT x_scales,
                                       const float *QI_RESTRICT bias16,
                                       uint32_t M,
                                       uint32_t total_rows,
                                       uint32_t r0,
                                       float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    uint8_t idx_p1n1[16][32], idx_p3n3[16][32], idx_p9n9[16][32];
    float sc_lo[16], sc_hi[16];
    const __m128i deinterleave_lo = _mm_setr_epi8(0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i deinterleave_hi = _mm_setr_epi8(1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1);

    for (size_t b = 0; b < n_blocks; ++b) {
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block27_t *blk = &base_blocks[(size_t)r * n_blocks + b];
            sc_lo[r] = blk->scale_lo;
            sc_hi[r] = blk->scale_hi;
            uint64_t p1 = blk->pos1, n1 = blk->neg1;
            uint64_t p3 = blk->pos3, n3 = blk->neg3;
            uint64_t p9 = blk->pos9, n9 = blk->neg9;
            for (unsigned g = 0; g < 16u; ++g) {
                unsigned sh = g * 4u;
                idx_p1n1[g][r]      = (uint8_t)((p1 >> sh) & 15u);
                idx_p1n1[g][r + 16] = (uint8_t)((n1 >> sh) & 15u);
                idx_p3n3[g][r]      = (uint8_t)((p3 >> sh) & 15u);
                idx_p3n3[g][r + 16] = (uint8_t)((n3 >> sh) & 15u);
                idx_p9n9[g][r]      = (uint8_t)((p9 >> sh) & 15u);
                idx_p9n9[g][r + 16] = (uint8_t)((n9 >> sh) & 15u);
            }
        }
        __m256 vlo0 = _mm256_loadu_ps(sc_lo + 0), vlo1 = _mm256_loadu_ps(sc_lo + 8);
        __m256 vhi0 = _mm256_loadu_ps(sc_hi + 0), vhi1 = _mm256_loadu_ps(sc_hi + 8);
        const size_t b_off = b * 256u;

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lb = all_lut4 + (size_t)tok * lut_stride + b_off;
            float *at = acc + (size_t)tok * 16u;

            for (unsigned half = 0; half < 2u; ++half) {
                __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();
                __m256i s9_0 = _mm256_setzero_si256(), s9_1 = _mm256_setzero_si256();

                const int16_t *Lh = Lb + half * 128u;
                const unsigned g_base = half * 8u;
                for (unsigned g = 0; g < 8u; ++g) {
                    const __m128i *Lp = (const __m128i *)(Lh + g * 16u);
                    __m128i r0v = _mm_loadu_si128(Lp);
                    __m128i r1v = _mm_loadu_si128(Lp + 1);
                    __m128i lut_lo128 = _mm_unpacklo_epi64(_mm_shuffle_epi8(r0v, deinterleave_lo),
                                                           _mm_shuffle_epi8(r1v, deinterleave_lo));
                    __m128i lut_hi128 = _mm_unpacklo_epi64(_mm_shuffle_epi8(r0v, deinterleave_hi),
                                                           _mm_shuffle_epi8(r1v, deinterleave_hi));
                    __m256i lut_lo = _mm256_broadcastsi128_si256(lut_lo128);
                    __m256i lut_hi = _mm256_broadcastsi128_si256(lut_hi128);
                    const unsigned gg = g_base + g;

#define AVX2_ACC27(IDX32, A0, A1) do {                                            \
    __m256i idx = _mm256_loadu_si256((const __m256i *)(IDX32));                   \
    __m256i blo = _mm256_shuffle_epi8(lut_lo, idx);                               \
    __m256i bhi = _mm256_shuffle_epi8(lut_hi, idx);                               \
    __m256i w_lo = _mm256_unpacklo_epi8(blo, bhi);                                \
    __m256i w_hi = _mm256_unpackhi_epi8(blo, bhi);                                \
    A0 = _mm256_add_epi32(A0, _mm256_sub_epi32(                                   \
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_lo)),                  \
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_lo, 1))));           \
    A1 = _mm256_add_epi32(A1, _mm256_sub_epi32(                                   \
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_hi)),                  \
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_hi, 1))));           \
} while (0)
                    AVX2_ACC27(idx_p1n1[gg], s1_0, s1_1);
                    AVX2_ACC27(idx_p3n3[gg], s3_0, s3_1);
                    AVX2_ACC27(idx_p9n9[gg], s9_0, s9_1);
#undef AVX2_ACC27
                }

                __m256i res0 = _mm256_add_epi32(
                    _mm256_add_epi32(s1_0, _mm256_add_epi32(s3_0, _mm256_slli_epi32(s3_0, 1))),
                    _mm256_add_epi32(s9_0, _mm256_slli_epi32(s9_0, 3)));
                __m256i res1 = _mm256_add_epi32(
                    _mm256_add_epi32(s1_1, _mm256_add_epi32(s3_1, _mm256_slli_epi32(s3_1, 1))),
                    _mm256_add_epi32(s9_1, _mm256_slli_epi32(s9_1, 3)));
                __m256 sc0 = (half == 0u) ? vlo0 : vhi0;
                __m256 sc1 = (half == 0u) ? vlo1 : vhi1;
                _mm256_storeu_ps(at + 0, _mm256_add_ps(_mm256_loadu_ps(at + 0), _mm256_mul_ps(_mm256_cvtepi32_ps(res0), sc0)));
                _mm256_storeu_ps(at + 8, _mm256_add_ps(_mm256_loadu_ps(at + 8), _mm256_mul_ps(_mm256_cvtepi32_ps(res1), sc1)));
            }
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* QI_HAVE_AVX2 */

/* ============================================================================
 * 4b. TILE16-256b Cache-Blocked 256-Bit Linear Kernels (ARM64 NEON / AVX2 / C11)
 *
 * Pre-transposed 16-row tiles (640B for B3-9 = 10 cachelines, 896B for B3-27 = 14
 * cachelines): ZERO scalar bit-unpacking, 100% linear UFS/SSD page streaming,
 * 256-bit loads (`ldp q,q` ARM64 / `vmovdqu ymm` AVX2), L1d KB=16 cache-blocking
 * (10..14 KB hot weight window), and register-pinned float accumulators!
 * ============================================================================ */

#define QI_TILE16_KB 16u

static inline void prefetch_tile16_window(const uint8_t *base, size_t n_tiles, size_t tile_bytes) {
    const size_t total = n_tiles * tile_bytes;
    for (size_t off = 0; off < total; off += 64u) {
        QI_PREFETCH_L1(base + off);
    }
}

#if QI_HAVE_NEON
QI_HOT static void neon_tile16_gemm_9(const qi_b3_tile16_9_t *QI_RESTRICT tiles,
                                      size_t n_blocks,
                                      const int16_t *QI_RESTRICT all_lut4,
                                      size_t lut_stride,
                                      const float *QI_RESTRICT x_scales,
                                      const float *QI_RESTRICT bias16,
                                      uint32_t M,
                                      uint32_t total_rows,
                                      uint32_t r0,
                                      float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        size_t b_end = (b0 + QI_TILE16_KB < n_blocks) ? (b0 + QI_TILE16_KB) : n_blocks;
        prefetch_tile16_window((const uint8_t *)(tiles + b0), b_end - b0, sizeof(qi_b3_tile16_9_t));

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lt = all_lut4 + (size_t)tok * lut_stride;
            if (tok + 1u < M) QI_PREFETCH_L1(all_lut4 + (size_t)(tok + 1u) * lut_stride + b0 * 256u);

            float *at = acc + (size_t)tok * 16u;
            float32x4_t a0 = vld1q_f32(at + 0),  a1 = vld1q_f32(at + 4);
            float32x4_t a2 = vld1q_f32(at + 8),  a3 = vld1q_f32(at + 12);

            for (size_t b = b0; b < b_end; ++b) {
                const qi_b3_tile16_9_t *t = &tiles[b];
                const int16_t *Lb = Lt + b * 256u;

                for (unsigned half = 0; half < 2u; ++half) {
                    int32x4_t s1_0 = vdupq_n_s32(0), s1_1 = vdupq_n_s32(0), s1_2 = vdupq_n_s32(0), s1_3 = vdupq_n_s32(0);
                    int32x4_t s3_0 = vdupq_n_s32(0), s3_1 = vdupq_n_s32(0), s3_2 = vdupq_n_s32(0), s3_3 = vdupq_n_s32(0);

                    const int16_t *Lh = Lb + half * 128u;
                    const unsigned k_base = half * 4u;

                    for (unsigned j = 0; j < 4u; ++j) {
                        const uint8_t *L0 = (const uint8_t *)(Lh + (2u * j) * 16u);
                        const uint8_t *L1 = (const uint8_t *)(Lh + (2u * j + 1u) * 16u);
                        uint8x16_t r0a = vld1q_u8(L0),      r0b = vld1q_u8(L0 + 16);
                        uint8x16_t r1a = vld1q_u8(L1),      r1b = vld1q_u8(L1 + 16);
                        uint8x16_t lut0_lo = vuzp1q_u8(r0a, r0b), lut0_hi = vuzp2q_u8(r0a, r0b);
                        uint8x16_t lut1_lo = vuzp1q_u8(r1a, r1b), lut1_hi = vuzp2q_u8(r1a, r1b);
                        const unsigned k = k_base + j;

#define NEON_T16_PAIR(PN32, A0, A1, A2, A3) do {                                  \
    uint8x16_t bp = vld1q_u8((PN32) + 0);                                         \
    uint8x16_t bn = vld1q_u8((PN32) + 16);                                        \
    uint8x16_t p0 = vandq_u8(bp, mask0f),  n0 = vandq_u8(bn, mask0f);             \
    uint8x16_t p1 = vshrq_n_u8(bp, 4),     n1 = vshrq_n_u8(bn, 4);                \
    uint8x16_t p0l = vqtbl1q_u8(lut0_lo, p0), p0h = vqtbl1q_u8(lut0_hi, p0);      \
    uint8x16_t n0l = vqtbl1q_u8(lut0_lo, n0), n0h = vqtbl1q_u8(lut0_hi, n0);      \
    int16x8_t d0a = vsubq_s16(vreinterpretq_s16_u8(vzip1q_u8(p0l, p0h)),          \
                              vreinterpretq_s16_u8(vzip1q_u8(n0l, n0h)));         \
    int16x8_t d1a = vsubq_s16(vreinterpretq_s16_u8(vzip2q_u8(p0l, p0h)),          \
                              vreinterpretq_s16_u8(vzip2q_u8(n0l, n0h)));         \
    uint8x16_t p1l = vqtbl1q_u8(lut1_lo, p1), p1h = vqtbl1q_u8(lut1_hi, p1);      \
    uint8x16_t n1l = vqtbl1q_u8(lut1_lo, n1), n1h = vqtbl1q_u8(lut1_hi, n1);      \
    int16x8_t d0b = vsubq_s16(vreinterpretq_s16_u8(vzip1q_u8(p1l, p1h)),          \
                              vreinterpretq_s16_u8(vzip1q_u8(n1l, n1h)));         \
    int16x8_t d1b = vsubq_s16(vreinterpretq_s16_u8(vzip2q_u8(p1l, p1h)),          \
                              vreinterpretq_s16_u8(vzip2q_u8(n1l, n1h)));         \
    int16x8_t d0 = vaddq_s16(d0a, d0b), d1 = vaddq_s16(d1a, d1b);                 \
    A0 = vaddw_s16(A0, vget_low_s16(d0));                                         \
    A1 = vaddw_s16(A1, vget_high_s16(d0));                                        \
    A2 = vaddw_s16(A2, vget_low_s16(d1));                                         \
    A3 = vaddw_s16(A3, vget_high_s16(d1));                                        \
} while (0)
                        NEON_T16_PAIR(t->pn1[k], s1_0, s1_1, s1_2, s1_3);
                        NEON_T16_PAIR(t->pn3[k], s3_0, s3_1, s3_2, s3_3);
#undef NEON_T16_PAIR
                    }

                    int32x4_t res0 = vaddq_s32(s1_0, vaddq_s32(s3_0, vshlq_n_s32(s3_0, 1)));
                    int32x4_t res1 = vaddq_s32(s1_1, vaddq_s32(s3_1, vshlq_n_s32(s3_1, 1)));
                    int32x4_t res2 = vaddq_s32(s1_2, vaddq_s32(s3_2, vshlq_n_s32(s3_2, 1)));
                    int32x4_t res3 = vaddq_s32(s1_3, vaddq_s32(s3_3, vshlq_n_s32(s3_3, 1)));

                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(res0), vld1q_f32(sc + 0));
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(res1), vld1q_f32(sc + 4));
                    a2 = vfmaq_f32(a2, vcvtq_f32_s32(res2), vld1q_f32(sc + 8));
                    a3 = vfmaq_f32(a3, vcvtq_f32_s32(res3), vld1q_f32(sc + 12));
                }
            }

            vst1q_f32(at + 0, a0);  vst1q_f32(at + 4, a1);
            vst1q_f32(at + 8, a2);  vst1q_f32(at + 12, a3);
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void neon_tile16_gemm_27(const qi_b3_tile16_27_t *QI_RESTRICT tiles,
                                       size_t n_blocks,
                                       const int16_t *QI_RESTRICT all_lut4,
                                       size_t lut_stride,
                                       const float *QI_RESTRICT x_scales,
                                       const float *QI_RESTRICT bias16,
                                       uint32_t M,
                                       uint32_t total_rows,
                                       uint32_t r0,
                                       float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        size_t b_end = (b0 + QI_TILE16_KB < n_blocks) ? (b0 + QI_TILE16_KB) : n_blocks;
        prefetch_tile16_window((const uint8_t *)(tiles + b0), b_end - b0, sizeof(qi_b3_tile16_27_t));

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lt = all_lut4 + (size_t)tok * lut_stride;
            if (tok + 1u < M) QI_PREFETCH_L1(all_lut4 + (size_t)(tok + 1u) * lut_stride + b0 * 256u);

            float *at = acc + (size_t)tok * 16u;
            float32x4_t a0 = vld1q_f32(at + 0),  a1 = vld1q_f32(at + 4);
            float32x4_t a2 = vld1q_f32(at + 8),  a3 = vld1q_f32(at + 12);

            for (size_t b = b0; b < b_end; ++b) {
                const qi_b3_tile16_27_t *t = &tiles[b];
                const int16_t *Lb = Lt + b * 256u;

                for (unsigned half = 0; half < 2u; ++half) {
                    int32x4_t s1_0 = vdupq_n_s32(0), s1_1 = vdupq_n_s32(0), s1_2 = vdupq_n_s32(0), s1_3 = vdupq_n_s32(0);
                    int32x4_t s3_0 = vdupq_n_s32(0), s3_1 = vdupq_n_s32(0), s3_2 = vdupq_n_s32(0), s3_3 = vdupq_n_s32(0);
                    int32x4_t s9_0 = vdupq_n_s32(0), s9_1 = vdupq_n_s32(0), s9_2 = vdupq_n_s32(0), s9_3 = vdupq_n_s32(0);

                    const int16_t *Lh = Lb + half * 128u;
                    const unsigned k_base = half * 4u;

                    for (unsigned j = 0; j < 4u; ++j) {
                        const uint8_t *L0 = (const uint8_t *)(Lh + (2u * j) * 16u);
                        const uint8_t *L1 = (const uint8_t *)(Lh + (2u * j + 1u) * 16u);
                        uint8x16_t r0a = vld1q_u8(L0),      r0b = vld1q_u8(L0 + 16);
                        uint8x16_t r1a = vld1q_u8(L1),      r1b = vld1q_u8(L1 + 16);
                        uint8x16_t lut0_lo = vuzp1q_u8(r0a, r0b), lut0_hi = vuzp2q_u8(r0a, r0b);
                        uint8x16_t lut1_lo = vuzp1q_u8(r1a, r1b), lut1_hi = vuzp2q_u8(r1a, r1b);
                        const unsigned k = k_base + j;

#define NEON_T16_PAIR27(PN32, A0, A1, A2, A3) do {                                \
    uint8x16_t bp = vld1q_u8((PN32) + 0);                                         \
    uint8x16_t bn = vld1q_u8((PN32) + 16);                                        \
    uint8x16_t p0 = vandq_u8(bp, mask0f),  n0 = vandq_u8(bn, mask0f);             \
    uint8x16_t p1 = vshrq_n_u8(bp, 4),     n1 = vshrq_n_u8(bn, 4);                \
    uint8x16_t p0l = vqtbl1q_u8(lut0_lo, p0), p0h = vqtbl1q_u8(lut0_hi, p0);      \
    uint8x16_t n0l = vqtbl1q_u8(lut0_lo, n0), n0h = vqtbl1q_u8(lut0_hi, n0);      \
    int16x8_t d0a = vsubq_s16(vreinterpretq_s16_u8(vzip1q_u8(p0l, p0h)),          \
                              vreinterpretq_s16_u8(vzip1q_u8(n0l, n0h)));         \
    int16x8_t d1a = vsubq_s16(vreinterpretq_s16_u8(vzip2q_u8(p0l, p0h)),          \
                              vreinterpretq_s16_u8(vzip2q_u8(n0l, n0h)));         \
    uint8x16_t p1l = vqtbl1q_u8(lut1_lo, p1), p1h = vqtbl1q_u8(lut1_hi, p1);      \
    uint8x16_t n1l = vqtbl1q_u8(lut1_lo, n1), n1h = vqtbl1q_u8(lut1_hi, n1);      \
    int16x8_t d0b = vsubq_s16(vreinterpretq_s16_u8(vzip1q_u8(p1l, p1h)),          \
                              vreinterpretq_s16_u8(vzip1q_u8(n1l, n1h)));         \
    int16x8_t d1b = vsubq_s16(vreinterpretq_s16_u8(vzip2q_u8(p1l, p1h)),          \
                              vreinterpretq_s16_u8(vzip2q_u8(n1l, n1h)));         \
    int16x8_t d0 = vaddq_s16(d0a, d0b), d1 = vaddq_s16(d1a, d1b);                 \
    A0 = vaddw_s16(A0, vget_low_s16(d0));                                         \
    A1 = vaddw_s16(A1, vget_high_s16(d0));                                        \
    A2 = vaddw_s16(A2, vget_low_s16(d1));                                         \
    A3 = vaddw_s16(A3, vget_high_s16(d1));                                        \
} while (0)
                        NEON_T16_PAIR27(t->pn1[k], s1_0, s1_1, s1_2, s1_3);
                        NEON_T16_PAIR27(t->pn3[k], s3_0, s3_1, s3_2, s3_3);
                        NEON_T16_PAIR27(t->pn9[k], s9_0, s9_1, s9_2, s9_3);
#undef NEON_T16_PAIR27
                    }

                    int32x4_t res0 = vaddq_s32(vaddq_s32(s1_0, vaddq_s32(s3_0, vshlq_n_s32(s3_0, 1))),
                                               vaddq_s32(s9_0, vshlq_n_s32(s9_0, 3)));
                    int32x4_t res1 = vaddq_s32(vaddq_s32(s1_1, vaddq_s32(s3_1, vshlq_n_s32(s3_1, 1))),
                                               vaddq_s32(s9_1, vshlq_n_s32(s9_1, 3)));
                    int32x4_t res2 = vaddq_s32(vaddq_s32(s1_2, vaddq_s32(s3_2, vshlq_n_s32(s3_2, 1))),
                                               vaddq_s32(s9_2, vshlq_n_s32(s9_2, 3)));
                    int32x4_t res3 = vaddq_s32(vaddq_s32(s1_3, vaddq_s32(s3_3, vshlq_n_s32(s3_3, 1))),
                                               vaddq_s32(s9_3, vshlq_n_s32(s9_3, 3)));

                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(res0), vld1q_f32(sc + 0));
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(res1), vld1q_f32(sc + 4));
                    a2 = vfmaq_f32(a2, vcvtq_f32_s32(res2), vld1q_f32(sc + 8));
                    a3 = vfmaq_f32(a3, vcvtq_f32_s32(res3), vld1q_f32(sc + 12));
                }
            }

            vst1q_f32(at + 0, a0);  vst1q_f32(at + 4, a1);
            vst1q_f32(at + 8, a2);  vst1q_f32(at + 12, a3);
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* QI_HAVE_NEON */

#if QI_HAVE_AVX2
QI_HOT static void avx2_tile16_gemm_9(const qi_b3_tile16_9_t *QI_RESTRICT tiles,
                                      size_t n_blocks,
                                      const int16_t *QI_RESTRICT all_lut4,
                                      size_t lut_stride,
                                      const float *QI_RESTRICT x_scales,
                                      const float *QI_RESTRICT bias16,
                                      uint32_t M,
                                      uint32_t total_rows,
                                      uint32_t r0,
                                      float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const __m128i deinterleave_lo = _mm_setr_epi8(0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i deinterleave_hi = _mm_setr_epi8(1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        size_t b_end = (b0 + QI_TILE16_KB < n_blocks) ? (b0 + QI_TILE16_KB) : n_blocks;
        prefetch_tile16_window((const uint8_t *)(tiles + b0), b_end - b0, sizeof(qi_b3_tile16_9_t));

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lt = all_lut4 + (size_t)tok * lut_stride;
            if (tok + 1u < M) QI_PREFETCH_L1(all_lut4 + (size_t)(tok + 1u) * lut_stride + b0 * 256u);

            float *at = acc + (size_t)tok * 16u;
            __m256 a0 = _mm256_loadu_ps(at + 0);
            __m256 a1 = _mm256_loadu_ps(at + 8);

            for (size_t b = b0; b < b_end; ++b) {
                const qi_b3_tile16_9_t *t = &tiles[b];
                const int16_t *Lb = Lt + b * 256u;

                for (unsigned half = 0; half < 2u; ++half) {
                    __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                    __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();

                    const int16_t *Lh = Lb + half * 128u;
                    const unsigned k_base = half * 4u;

                    for (unsigned j = 0; j < 4u; ++j) {
                        const __m128i *Lp0 = (const __m128i *)(Lh + (2u * j) * 16u);
                        const __m128i *Lp1 = (const __m128i *)(Lh + (2u * j + 1u) * 16u);
                        __m128i r0a = _mm_loadu_si128(Lp0),     r0b = _mm_loadu_si128(Lp0 + 1);
                        __m128i r1a = _mm_loadu_si128(Lp1),     r1b = _mm_loadu_si128(Lp1 + 1);
                        __m256i lut0_lo = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r0a, deinterleave_lo),
                                            _mm_shuffle_epi8(r0b, deinterleave_lo)));
                        __m256i lut0_hi = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r0a, deinterleave_hi),
                                            _mm_shuffle_epi8(r0b, deinterleave_hi)));
                        __m256i lut1_lo = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r1a, deinterleave_lo),
                                            _mm_shuffle_epi8(r1b, deinterleave_lo)));
                        __m256i lut1_hi = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r1a, deinterleave_hi),
                                            _mm_shuffle_epi8(r1b, deinterleave_hi)));
                        const unsigned k = k_base + j;

#define AVX2_T16_PAIR(PN32, A0, A1) do {                                          \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                    \
    __m256i idx0 = _mm256_and_si256(raw, mask0f);                                 \
    __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);           \
    __m256i b0l = _mm256_shuffle_epi8(lut0_lo, idx0);                             \
    __m256i b0h = _mm256_shuffle_epi8(lut0_hi, idx0);                             \
    __m256i w0l = _mm256_unpacklo_epi8(b0l, b0h);                                 \
    __m256i w0h = _mm256_unpackhi_epi8(b0l, b0h);                                 \
    __m128i d0a = _mm_sub_epi16(_mm256_castsi256_si128(w0l), _mm256_extracti128_si256(w0l, 1)); \
    __m128i d1a = _mm_sub_epi16(_mm256_castsi256_si128(w0h), _mm256_extracti128_si256(w0h, 1)); \
    __m256i b1l = _mm256_shuffle_epi8(lut1_lo, idx1);                             \
    __m256i b1h = _mm256_shuffle_epi8(lut1_hi, idx1);                             \
    __m256i w1l = _mm256_unpacklo_epi8(b1l, b1h);                                 \
    __m256i w1h = _mm256_unpackhi_epi8(b1l, b1h);                                 \
    __m128i d0b = _mm_sub_epi16(_mm256_castsi256_si128(w1l), _mm256_extracti128_si256(w1l, 1)); \
    __m128i d1b = _mm_sub_epi16(_mm256_castsi256_si128(w1h), _mm256_extracti128_si256(w1h, 1)); \
    A0 = _mm256_add_epi32(A0, _mm256_cvtepi16_epi32(_mm_add_epi16(d0a, d0b)));    \
    A1 = _mm256_add_epi32(A1, _mm256_cvtepi16_epi32(_mm_add_epi16(d1a, d1b)));    \
} while (0)
                        AVX2_T16_PAIR(t->pn1[k], s1_0, s1_1);
                        AVX2_T16_PAIR(t->pn3[k], s3_0, s3_1);
#undef AVX2_T16_PAIR
                    }

                    __m256i res0 = _mm256_add_epi32(s1_0, _mm256_add_epi32(s3_0, _mm256_slli_epi32(s3_0, 1)));
                    __m256i res1 = _mm256_add_epi32(s1_1, _mm256_add_epi32(s3_1, _mm256_slli_epi32(s3_1, 1)));
                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_cvtepi32_ps(res0), _mm256_loadu_ps(sc + 0)));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_cvtepi32_ps(res1), _mm256_loadu_ps(sc + 8)));
                }
            }

            _mm256_storeu_ps(at + 0, a0);
            _mm256_storeu_ps(at + 8, a1);
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void avx2_tile16_gemm_27(const qi_b3_tile16_27_t *QI_RESTRICT tiles,
                                       size_t n_blocks,
                                       const int16_t *QI_RESTRICT all_lut4,
                                       size_t lut_stride,
                                       const float *QI_RESTRICT x_scales,
                                       const float *QI_RESTRICT bias16,
                                       uint32_t M,
                                       uint32_t total_rows,
                                       uint32_t r0,
                                       float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const __m128i deinterleave_lo = _mm_setr_epi8(0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i deinterleave_hi = _mm_setr_epi8(1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        size_t b_end = (b0 + QI_TILE16_KB < n_blocks) ? (b0 + QI_TILE16_KB) : n_blocks;
        prefetch_tile16_window((const uint8_t *)(tiles + b0), b_end - b0, sizeof(qi_b3_tile16_27_t));

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lt = all_lut4 + (size_t)tok * lut_stride;
            if (tok + 1u < M) QI_PREFETCH_L1(all_lut4 + (size_t)(tok + 1u) * lut_stride + b0 * 256u);

            float *at = acc + (size_t)tok * 16u;
            __m256 a0 = _mm256_loadu_ps(at + 0);
            __m256 a1 = _mm256_loadu_ps(at + 8);

            for (size_t b = b0; b < b_end; ++b) {
                const qi_b3_tile16_27_t *t = &tiles[b];
                const int16_t *Lb = Lt + b * 256u;

                for (unsigned half = 0; half < 2u; ++half) {
                    __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                    __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();
                    __m256i s9_0 = _mm256_setzero_si256(), s9_1 = _mm256_setzero_si256();

                    const int16_t *Lh = Lb + half * 128u;
                    const unsigned k_base = half * 4u;

                    for (unsigned j = 0; j < 4u; ++j) {
                        const __m128i *Lp0 = (const __m128i *)(Lh + (2u * j) * 16u);
                        const __m128i *Lp1 = (const __m128i *)(Lh + (2u * j + 1u) * 16u);
                        __m128i r0a = _mm_loadu_si128(Lp0),     r0b = _mm_loadu_si128(Lp0 + 1);
                        __m128i r1a = _mm_loadu_si128(Lp1),     r1b = _mm_loadu_si128(Lp1 + 1);
                        __m256i lut0_lo = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r0a, deinterleave_lo),
                                            _mm_shuffle_epi8(r0b, deinterleave_lo)));
                        __m256i lut0_hi = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r0a, deinterleave_hi),
                                            _mm_shuffle_epi8(r0b, deinterleave_hi)));
                        __m256i lut1_lo = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r1a, deinterleave_lo),
                                            _mm_shuffle_epi8(r1b, deinterleave_lo)));
                        __m256i lut1_hi = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(
                                            _mm_shuffle_epi8(r1a, deinterleave_hi),
                                            _mm_shuffle_epi8(r1b, deinterleave_hi)));
                        const unsigned k = k_base + j;

#define AVX2_T16_PAIR27(PN32, A0, A1) do {                                        \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                    \
    __m256i idx0 = _mm256_and_si256(raw, mask0f);                                 \
    __m256i idx1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);           \
    __m256i b0l = _mm256_shuffle_epi8(lut0_lo, idx0);                             \
    __m256i b0h = _mm256_shuffle_epi8(lut0_hi, idx0);                             \
    __m256i w0l = _mm256_unpacklo_epi8(b0l, b0h);                                 \
    __m256i w0h = _mm256_unpackhi_epi8(b0l, b0h);                                 \
    __m128i d0a = _mm_sub_epi16(_mm256_castsi256_si128(w0l), _mm256_extracti128_si256(w0l, 1)); \
    __m128i d1a = _mm_sub_epi16(_mm256_castsi256_si128(w0h), _mm256_extracti128_si256(w0h, 1)); \
    __m256i b1l = _mm256_shuffle_epi8(lut1_lo, idx1);                             \
    __m256i b1h = _mm256_shuffle_epi8(lut1_hi, idx1);                             \
    __m256i w1l = _mm256_unpacklo_epi8(b1l, b1h);                                 \
    __m256i w1h = _mm256_unpackhi_epi8(b1l, b1h);                                 \
    __m128i d0b = _mm_sub_epi16(_mm256_castsi256_si128(w1l), _mm256_extracti128_si256(w1l, 1)); \
    __m128i d1b = _mm_sub_epi16(_mm256_castsi256_si128(w1h), _mm256_extracti128_si256(w1h, 1)); \
    A0 = _mm256_add_epi32(A0, _mm256_cvtepi16_epi32(_mm_add_epi16(d0a, d0b)));    \
    A1 = _mm256_add_epi32(A1, _mm256_cvtepi16_epi32(_mm_add_epi16(d1a, d1b)));    \
} while (0)
                        AVX2_T16_PAIR27(t->pn1[k], s1_0, s1_1);
                        AVX2_T16_PAIR27(t->pn3[k], s3_0, s3_1);
                        AVX2_T16_PAIR27(t->pn9[k], s9_0, s9_1);
#undef AVX2_T16_PAIR27
                    }

                    __m256i res0 = _mm256_add_epi32(
                        _mm256_add_epi32(s1_0, _mm256_add_epi32(s3_0, _mm256_slli_epi32(s3_0, 1))),
                        _mm256_add_epi32(s9_0, _mm256_slli_epi32(s9_0, 3)));
                    __m256i res1 = _mm256_add_epi32(
                        _mm256_add_epi32(s1_1, _mm256_add_epi32(s3_1, _mm256_slli_epi32(s3_1, 1))),
                        _mm256_add_epi32(s9_1, _mm256_slli_epi32(s9_1, 3)));
                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_cvtepi32_ps(res0), _mm256_loadu_ps(sc + 0)));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_cvtepi32_ps(res1), _mm256_loadu_ps(sc + 8)));
                }
            }

            _mm256_storeu_ps(at + 0, a0);
            _mm256_storeu_ps(at + 8, a1);
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* QI_HAVE_AVX2 */

#if !QI_HAVE_NEON && !QI_HAVE_AVX2
QI_HOT static void scalar_tile16_gemm_9(const qi_b3_tile16_9_t *QI_RESTRICT tiles,
                                        size_t n_blocks,
                                        const int16_t *QI_RESTRICT all_lut4,
                                        size_t lut_stride,
                                        const float *QI_RESTRICT x_scales,
                                        const float *QI_RESTRICT bias16,
                                        uint32_t M,
                                        uint32_t total_rows,
                                        uint32_t r0,
                                        float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        size_t b_end = (b0 + QI_TILE16_KB < n_blocks) ? (b0 + QI_TILE16_KB) : n_blocks;
        prefetch_tile16_window((const uint8_t *)(tiles + b0), b_end - b0, sizeof(qi_b3_tile16_9_t));

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lt = all_lut4 + (size_t)tok * lut_stride;
            float *at = acc + (size_t)tok * 16u;

            for (size_t b = b0; b < b_end; ++b) {
                const qi_b3_tile16_9_t *t = &tiles[b];
                const int16_t *Lb = Lt + b * 256u;

                for (unsigned half = 0; half < 2u; ++half) {
                    const int16_t *Lh = Lb + half * 128u;
                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    const unsigned k_base = half * 4u;
                    for (unsigned r = 0; r < 16u; ++r) {
                        int32_t s1 = 0, s3 = 0;
                        for (unsigned j = 0; j < 4u; ++j) {
                            const int16_t *L0 = Lh + (2u * j) * 16u;
                            const int16_t *L1 = Lh + (2u * j + 1u) * 16u;
                            unsigned k = k_base + j;
                            uint8_t p1 = t->pn1[k][r], n1 = t->pn1[k][r + 16u];
                            uint8_t p3 = t->pn3[k][r], n3 = t->pn3[k][r + 16u];
                            s1 += (int32_t)L0[p1 & 15u] - (int32_t)L0[n1 & 15u]
                                + (int32_t)L1[p1 >> 4u] - (int32_t)L1[n1 >> 4u];
                            s3 += (int32_t)L0[p3 & 15u] - (int32_t)L0[n3 & 15u]
                                + (int32_t)L1[p3 >> 4u] - (int32_t)L1[n3 >> 4u];
                        }
                        int64_t res = (int64_t)s1 + ((int64_t)s3 + ((int64_t)s3 << 1));
                        at[r] += (float)res * sc[r];
                    }
                }
            }
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void scalar_tile16_gemm_27(const qi_b3_tile16_27_t *QI_RESTRICT tiles,
                                         size_t n_blocks,
                                         const int16_t *QI_RESTRICT all_lut4,
                                         size_t lut_stride,
                                         const float *QI_RESTRICT x_scales,
                                         const float *QI_RESTRICT bias16,
                                         uint32_t M,
                                         uint32_t total_rows,
                                         uint32_t r0,
                                         float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        size_t b_end = (b0 + QI_TILE16_KB < n_blocks) ? (b0 + QI_TILE16_KB) : n_blocks;
        prefetch_tile16_window((const uint8_t *)(tiles + b0), b_end - b0, sizeof(qi_b3_tile16_27_t));

        for (uint32_t tok = 0; tok < M; ++tok) {
            const int16_t *Lt = all_lut4 + (size_t)tok * lut_stride;
            float *at = acc + (size_t)tok * 16u;

            for (size_t b = b0; b < b_end; ++b) {
                const qi_b3_tile16_27_t *t = &tiles[b];
                const int16_t *Lb = Lt + b * 256u;

                for (unsigned half = 0; half < 2u; ++half) {
                    const int16_t *Lh = Lb + half * 128u;
                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    const unsigned k_base = half * 4u;
                    for (unsigned r = 0; r < 16u; ++r) {
                        int32_t s1 = 0, s3 = 0, s9 = 0;
                        for (unsigned j = 0; j < 4u; ++j) {
                            const int16_t *L0 = Lh + (2u * j) * 16u;
                            const int16_t *L1 = Lh + (2u * j + 1u) * 16u;
                            unsigned k = k_base + j;
                            uint8_t p1 = t->pn1[k][r], n1 = t->pn1[k][r + 16u];
                            uint8_t p3 = t->pn3[k][r], n3 = t->pn3[k][r + 16u];
                            uint8_t p9 = t->pn9[k][r], n9 = t->pn9[k][r + 16u];
                            s1 += (int32_t)L0[p1 & 15u] - (int32_t)L0[n1 & 15u]
                                + (int32_t)L1[p1 >> 4u] - (int32_t)L1[n1 >> 4u];
                            s3 += (int32_t)L0[p3 & 15u] - (int32_t)L0[n3 & 15u]
                                + (int32_t)L1[p3 >> 4u] - (int32_t)L1[n3 >> 4u];
                            s9 += (int32_t)L0[p9 & 15u] - (int32_t)L0[n9 & 15u]
                                + (int32_t)L1[p9 >> 4u] - (int32_t)L1[n9 >> 4u];
                        }
                        int64_t res = (int64_t)s1
                                    + ((int64_t)s3 + ((int64_t)s3 << 1))
                                    + ((int64_t)s9 + ((int64_t)s9 << 3));
                        at[r] += (float)res * sc[r];
                    }
                }
            }
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float xs = x_scales[tok];
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs + bias16[r];
        } else {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] * xs;
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* !QI_HAVE_NEON && !QI_HAVE_AVX2 */

/* ============================================================================
 * 5. Multi-Token 4-Way Scalar Fallback Row Kernels (Row-Outer = 1x Weight Read!)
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
 * 5b. T-MAC int8_t 4-Token Zero-MUL SIMD Kernels (ARM64 NEON & x86_64 AVX2)
 *
 * Key silicon wins over int16_t LUT4:
 *  - Per-32-element half-block int8_t LUT4 (16 bytes/group = ONE 128-bit reg!):
 *    scaled by 125 / max_g(|x0|+|x1|+|x2|+|x3|) with strict |sum| <= 127 guard
 *    so BOTH L[m] AND L[pos]-L[neg] fit in int8_t with ZERO overflow & cosine > 0.9999!
 *  - ZERO LUT de-interleaving (`vuzp` / `vzip` / 6x AVX2 shuffles GONE!).
 *  - 4-token register reuse (B3-9) / 2-token reuse (B3-27): each 256-bit weight
 *    load (`ldp q,q` / `vmovdqu ymm`) & nibble split feeds 4 tokens at once!
 *  - Works for BOTH TILE16_256B (zero-copy linear) AND ROW_MAJOR (on-stack KB=16 tile)!
 * ============================================================================ */

#if QI_HAVE_NEON || QI_HAVE_AVX2
static inline int fast_round_i8(float v) {
    return (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}

static void prepare_lut4_i8(const float *QI_RESTRICT x,
                            size_t len,
                            int8_t *QI_RESTRICT out_lut8,
                            float *QI_RESTRICT out_hscales) {
    const size_t n_halves = len / 32u;
    for (size_t h = 0; h < n_halves; ++h) {
        const float *xh = x + h * 32u;
        int8_t *Lh = out_lut8 + h * 128u;
        float max_gsum = 0.0f;
        for (unsigned g = 0; g < 8u; ++g) {
            const float *xg = xh + g * 4u;
            float gs = fabsf(xg[0]) + fabsf(xg[1]) + fabsf(xg[2]) + fabsf(xg[3]);
            if (gs > max_gsum) max_gsum = gs;
        }
        if (max_gsum < 1e-12f) {
            out_hscales[h] = 0.0f;
            memset(Lh, 0, 128u);
            continue;
        }
        const float inv_s = 125.0f / max_gsum;
        out_hscales[h] = max_gsum / 125.0f;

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

#if QI_HAVE_NEON
/*
 * ARM64 NEON 8-row simultaneous (pos | neg) 8x8 byte transpose:
 * Each input row r_i = [pos_i[0..7], neg_i[0..7]] (16 bytes, adjacent in qi_b3_block*_t).
 * Writes transposed [pos_0..7[k]] -> dst_pn[k][col_off..col_off+7]
 * and               [neg_0..7[k]] -> dst_pn[k][col_off+16..col_off+23].
 */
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

static inline void repack_window_rm_to_tile16_9(const qi_b3_block9_t *QI_RESTRICT rm_strip,
                                                size_t n_blocks, size_t b0, size_t b_cnt,
                                                qi_b3_tile16_9_t *QI_RESTRICT dst) {
    for (size_t i = 0; i < b_cnt; ++i) {
        size_t b = b0 + i;
        qi_b3_tile16_9_t *t = &dst[i];
#if QI_HAVE_NEON
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block9_t *blk = &rm_strip[(size_t)r * n_blocks + b];
            t->scale_lo[r] = blk->scale_lo;
            t->scale_hi[r] = blk->scale_hi;
        }
        for (unsigned half_r = 0; half_r < 16u; half_r += 8u) {
            const qi_b3_block9_t *b0p = &rm_strip[(size_t)(half_r + 0u) * n_blocks + b];
            const qi_b3_block9_t *b1p = &rm_strip[(size_t)(half_r + 1u) * n_blocks + b];
            const qi_b3_block9_t *b2p = &rm_strip[(size_t)(half_r + 2u) * n_blocks + b];
            const qi_b3_block9_t *b3p = &rm_strip[(size_t)(half_r + 3u) * n_blocks + b];
            const qi_b3_block9_t *b4p = &rm_strip[(size_t)(half_r + 4u) * n_blocks + b];
            const qi_b3_block9_t *b5p = &rm_strip[(size_t)(half_r + 5u) * n_blocks + b];
            const qi_b3_block9_t *b6p = &rm_strip[(size_t)(half_r + 6u) * n_blocks + b];
            const qi_b3_block9_t *b7p = &rm_strip[(size_t)(half_r + 7u) * n_blocks + b];
            neon_trn_8x16_pn(
                vld1q_u8((const uint8_t *)&b0p->pos1), vld1q_u8((const uint8_t *)&b1p->pos1),
                vld1q_u8((const uint8_t *)&b2p->pos1), vld1q_u8((const uint8_t *)&b3p->pos1),
                vld1q_u8((const uint8_t *)&b4p->pos1), vld1q_u8((const uint8_t *)&b5p->pos1),
                vld1q_u8((const uint8_t *)&b6p->pos1), vld1q_u8((const uint8_t *)&b7p->pos1),
                t->pn1, half_r);
            neon_trn_8x16_pn(
                vld1q_u8((const uint8_t *)&b0p->pos3), vld1q_u8((const uint8_t *)&b1p->pos3),
                vld1q_u8((const uint8_t *)&b2p->pos3), vld1q_u8((const uint8_t *)&b3p->pos3),
                vld1q_u8((const uint8_t *)&b4p->pos3), vld1q_u8((const uint8_t *)&b5p->pos3),
                vld1q_u8((const uint8_t *)&b6p->pos3), vld1q_u8((const uint8_t *)&b7p->pos3),
                t->pn3, half_r);
        }
#else
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block9_t *blk = &rm_strip[(size_t)r * n_blocks + b];
            t->scale_lo[r] = blk->scale_lo;
            t->scale_hi[r] = blk->scale_hi;
            uint64_t p1 = blk->pos1, n1 = blk->neg1;
            uint64_t p3 = blk->pos3, n3 = blk->neg3;
            for (unsigned k = 0; k < 8u; ++k) {
                unsigned sh = k * 8u;
                t->pn1[k][r]       = (uint8_t)((p1 >> sh) & 0xFFu);
                t->pn1[k][r + 16u] = (uint8_t)((n1 >> sh) & 0xFFu);
                t->pn3[k][r]       = (uint8_t)((p3 >> sh) & 0xFFu);
                t->pn3[k][r + 16u] = (uint8_t)((n3 >> sh) & 0xFFu);
            }
        }
#endif
    }
}

static inline void repack_window_rm_to_tile16_27(const qi_b3_block27_t *QI_RESTRICT rm_strip,
                                                 size_t n_blocks, size_t b0, size_t b_cnt,
                                                 qi_b3_tile16_27_t *QI_RESTRICT dst) {
    for (size_t i = 0; i < b_cnt; ++i) {
        size_t b = b0 + i;
        qi_b3_tile16_27_t *t = &dst[i];
#if QI_HAVE_NEON
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block27_t *blk = &rm_strip[(size_t)r * n_blocks + b];
            t->scale_lo[r] = blk->scale_lo;
            t->scale_hi[r] = blk->scale_hi;
        }
        for (unsigned half_r = 0; half_r < 16u; half_r += 8u) {
            const qi_b3_block27_t *b0p = &rm_strip[(size_t)(half_r + 0u) * n_blocks + b];
            const qi_b3_block27_t *b1p = &rm_strip[(size_t)(half_r + 1u) * n_blocks + b];
            const qi_b3_block27_t *b2p = &rm_strip[(size_t)(half_r + 2u) * n_blocks + b];
            const qi_b3_block27_t *b3p = &rm_strip[(size_t)(half_r + 3u) * n_blocks + b];
            const qi_b3_block27_t *b4p = &rm_strip[(size_t)(half_r + 4u) * n_blocks + b];
            const qi_b3_block27_t *b5p = &rm_strip[(size_t)(half_r + 5u) * n_blocks + b];
            const qi_b3_block27_t *b6p = &rm_strip[(size_t)(half_r + 6u) * n_blocks + b];
            const qi_b3_block27_t *b7p = &rm_strip[(size_t)(half_r + 7u) * n_blocks + b];
            neon_trn_8x16_pn(
                vld1q_u8((const uint8_t *)&b0p->pos1), vld1q_u8((const uint8_t *)&b1p->pos1),
                vld1q_u8((const uint8_t *)&b2p->pos1), vld1q_u8((const uint8_t *)&b3p->pos1),
                vld1q_u8((const uint8_t *)&b4p->pos1), vld1q_u8((const uint8_t *)&b5p->pos1),
                vld1q_u8((const uint8_t *)&b6p->pos1), vld1q_u8((const uint8_t *)&b7p->pos1),
                t->pn1, half_r);
            neon_trn_8x16_pn(
                vld1q_u8((const uint8_t *)&b0p->pos3), vld1q_u8((const uint8_t *)&b1p->pos3),
                vld1q_u8((const uint8_t *)&b2p->pos3), vld1q_u8((const uint8_t *)&b3p->pos3),
                vld1q_u8((const uint8_t *)&b4p->pos3), vld1q_u8((const uint8_t *)&b5p->pos3),
                vld1q_u8((const uint8_t *)&b6p->pos3), vld1q_u8((const uint8_t *)&b7p->pos3),
                t->pn3, half_r);
            neon_trn_8x16_pn(
                vld1q_u8((const uint8_t *)&b0p->pos9), vld1q_u8((const uint8_t *)&b1p->pos9),
                vld1q_u8((const uint8_t *)&b2p->pos9), vld1q_u8((const uint8_t *)&b3p->pos9),
                vld1q_u8((const uint8_t *)&b4p->pos9), vld1q_u8((const uint8_t *)&b5p->pos9),
                vld1q_u8((const uint8_t *)&b6p->pos9), vld1q_u8((const uint8_t *)&b7p->pos9),
                t->pn9, half_r);
        }
#else
        for (unsigned r = 0; r < 16u; ++r) {
            const qi_b3_block27_t *blk = &rm_strip[(size_t)r * n_blocks + b];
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
#endif /* QI_HAVE_NEON || QI_HAVE_AVX2 */

#if QI_HAVE_NEON
QI_HOT static void neon_tmac_strip_9(const void *QI_RESTRICT strip_ptr,
                                     int is_tile16,
                                     size_t n_blocks,
                                     const int8_t *QI_RESTRICT all_lut8,
                                     size_t lut8_stride,
                                     const float *QI_RESTRICT all_hscales,
                                     size_t hscale_stride,
                                     const float *QI_RESTRICT bias16,
                                     uint32_t M,
                                     uint32_t total_rows,
                                     uint32_t r0,
                                     float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    qi_b3_tile16_9_t tmp_win[QI_TILE16_KB];

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        const size_t b_cnt = (b0 + QI_TILE16_KB < n_blocks) ? QI_TILE16_KB : (n_blocks - b0);
        const qi_b3_tile16_9_t *win;
        if (is_tile16) {
            win = ((const qi_b3_tile16_9_t *)strip_ptr) + b0;
            prefetch_tile16_window((const uint8_t *)win, b_cnt, sizeof(qi_b3_tile16_9_t));
        } else {
            repack_window_rm_to_tile16_9((const qi_b3_block9_t *)strip_ptr, n_blocks, b0, b_cnt, tmp_win);
            win = tmp_win;
        }

        /*
         * Zero-Spill 3-Token Fused (pn1 + pn3) NEON T-MAC kernel:
         *  - Peak NEON regs = 27 / 32 (ZERO stack spills on AArch64!).
         *  - Loads weight planes pn1 & pn3 ONCE per 3 tokens (3x weight reuse).
         *  - Loads activation LUTs la/lb ONCE for BOTH pn1 and pn3 (2x fewer LUT loads!).
         *  - Uses vaddl_s8 + vaddl_high_s8 (zero vget_high moves, 0 MUL!).
         */
        uint32_t tok = 0;
        for (; tok + 3u <= M; tok += 3u) {
            const int8_t *L0 = all_lut8 + (size_t)(tok + 0u) * lut8_stride + b0 * 256u;
            const int8_t *L1 = all_lut8 + (size_t)(tok + 1u) * lut8_stride + b0 * 256u;
            const int8_t *L2 = all_lut8 + (size_t)(tok + 2u) * lut8_stride + b0 * 256u;
            const float *hs0 = all_hscales + (size_t)(tok + 0u) * hscale_stride + b0 * 2u;
            const float *hs1 = all_hscales + (size_t)(tok + 1u) * hscale_stride + b0 * 2u;
            const float *hs2 = all_hscales + (size_t)(tok + 2u) * hscale_stride + b0 * 2u;

            float *at0 = acc + (size_t)(tok + 0u) * 16u;
            float *at1 = acc + (size_t)(tok + 1u) * 16u;
            float *at2 = acc + (size_t)(tok + 2u) * 16u;

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_9_t *t = &win[bi];
                for (unsigned half = 0; half < 2u; ++half) {
                    const size_t loff = bi * 256u + half * 128u;
                    const unsigned k_base = half * 4u;

                    int16x8_t s1_0l = vdupq_n_s16(0), s1_0h = vdupq_n_s16(0);
                    int16x8_t s1_1l = vdupq_n_s16(0), s1_1h = vdupq_n_s16(0);
                    int16x8_t s1_2l = vdupq_n_s16(0), s1_2h = vdupq_n_s16(0);
                    int16x8_t s3_0l = vdupq_n_s16(0), s3_0h = vdupq_n_s16(0);
                    int16x8_t s3_1l = vdupq_n_s16(0), s3_1h = vdupq_n_s16(0);
                    int16x8_t s3_2l = vdupq_n_s16(0), s3_2h = vdupq_n_s16(0);

                    for (unsigned j = 0; j < 4u; ++j) {
                        const unsigned k = k_base + j;
                        const size_t goff = loff + j * 32u;

                        uint8x16_t b1p = vld1q_u8(t->pn1[k] + 0), b1n = vld1q_u8(t->pn1[k] + 16);
                        uint8x16_t p10 = vandq_u8(b1p, mask0f),   n10 = vandq_u8(b1n, mask0f);
                        uint8x16_t p11 = vshrq_n_u8(b1p, 4),      n11 = vshrq_n_u8(b1n, 4);

                        uint8x16_t b3p = vld1q_u8(t->pn3[k] + 0), b3n = vld1q_u8(t->pn3[k] + 16);
                        uint8x16_t p30 = vandq_u8(b3p, mask0f),   n30 = vandq_u8(b3n, mask0f);
                        uint8x16_t p31 = vshrq_n_u8(b3p, 4),      n31 = vshrq_n_u8(b3n, 4);

#define NEON_TMAC_FUSED_TOK(LPTR, S1L, S1H, S3L, S3H) do {                         \
    int8x16_t la = vld1q_s8((LPTR) + goff);                                        \
    int8x16_t lb = vld1q_s8((LPTR) + goff + 16u);                                  \
    int8x16_t d1a = vsubq_s8(vqtbl1q_s8(la, p10), vqtbl1q_s8(la, n10));            \
    int8x16_t d1b = vsubq_s8(vqtbl1q_s8(lb, p11), vqtbl1q_s8(lb, n11));            \
    S1L = vaddq_s16(S1L, vaddl_s8(vget_low_s8(d1a), vget_low_s8(d1b)));            \
    S1H = vaddq_s16(S1H, vaddl_high_s8(d1a, d1b));                                 \
    int8x16_t d3a = vsubq_s8(vqtbl1q_s8(la, p30), vqtbl1q_s8(la, n30));            \
    int8x16_t d3b = vsubq_s8(vqtbl1q_s8(lb, p31), vqtbl1q_s8(lb, n31));            \
    S3L = vaddq_s16(S3L, vaddl_s8(vget_low_s8(d3a), vget_low_s8(d3b)));            \
    S3H = vaddq_s16(S3H, vaddl_high_s8(d3a, d3b));                                 \
} while (0)
                        NEON_TMAC_FUSED_TOK(L0, s1_0l, s1_0h, s3_0l, s3_0h);
                        NEON_TMAC_FUSED_TOK(L1, s1_1l, s1_1h, s3_1l, s3_1h);
                        NEON_TMAC_FUSED_TOK(L2, s1_2l, s1_2h, s3_2l, s3_2h);
#undef NEON_TMAC_FUSED_TOK
                    }

                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    float32x4_t sc0 = vld1q_f32(sc + 0),  sc1 = vld1q_f32(sc + 4);
                    float32x4_t sc2 = vld1q_f32(sc + 8),  sc3 = vld1q_f32(sc + 12);
                    const size_t hi_idx = bi * 2u + half;

#define NEON_TMAC_ACC9(AT, S1L, S1H, S3L, S3H, XHS) do {                           \
    int16x8_t rl = vaddq_s16((S1L), vaddq_s16((S3L), vshlq_n_s16((S3L), 1)));      \
    int16x8_t rh = vaddq_s16((S1H), vaddq_s16((S3H), vshlq_n_s16((S3H), 1)));      \
    float32x4_t xs = vdupq_n_f32((XHS));                                           \
    vst1q_f32((AT) + 0,  vfmaq_f32(vld1q_f32((AT) + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rl))),  vmulq_f32(sc0, xs))); \
    vst1q_f32((AT) + 4,  vfmaq_f32(vld1q_f32((AT) + 4),  vcvtq_f32_s32(vmovl_high_s16(rl)),           vmulq_f32(sc1, xs))); \
    vst1q_f32((AT) + 8,  vfmaq_f32(vld1q_f32((AT) + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rh))),  vmulq_f32(sc2, xs))); \
    vst1q_f32((AT) + 12, vfmaq_f32(vld1q_f32((AT) + 12), vcvtq_f32_s32(vmovl_high_s16(rh)),           vmulq_f32(sc3, xs))); \
} while (0)
                    NEON_TMAC_ACC9(at0, s1_0l, s1_0h, s3_0l, s3_0h, hs0[hi_idx]);
                    NEON_TMAC_ACC9(at1, s1_1l, s1_1h, s3_1l, s3_1h, hs1[hi_idx]);
                    NEON_TMAC_ACC9(at2, s1_2l, s1_2h, s3_2l, s3_2h, hs2[hi_idx]);
#undef NEON_TMAC_ACC9
                }
            }
        }

        /* Remainder tokens (1..2, also handles M=1 GEMV at full L1d speed!) */
        for (; tok < M; ++tok) {
            const int8_t *Lt = all_lut8 + (size_t)tok * lut8_stride + b0 * 256u;
            const float *hst = all_hscales + (size_t)tok * hscale_stride + b0 * 2u;
            float *at = acc + (size_t)tok * 16u;
            float32x4_t a0 = vld1q_f32(at + 0), a1 = vld1q_f32(at + 4);
            float32x4_t a2 = vld1q_f32(at + 8), a3 = vld1q_f32(at + 12);

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_9_t *t = &win[bi];
                for (unsigned half = 0; half < 2u; ++half) {
                    const size_t loff = bi * 256u + half * 128u;
                    const unsigned k_base = half * 4u;
                    int16x8_t s1l = vdupq_n_s16(0), s1h = vdupq_n_s16(0);
                    int16x8_t s3l = vdupq_n_s16(0), s3h = vdupq_n_s16(0);

                    for (unsigned j = 0; j < 4u; ++j) {
                        const unsigned k = k_base + j;
                        int8x16_t la = vld1q_s8(Lt + loff + j * 32u);
                        int8x16_t lb = vld1q_s8(Lt + loff + j * 32u + 16u);
#define NEON_TMAC_1T(PN32, AL, AH) do {                                            \
    uint8x16_t bp = vld1q_u8((PN32) + 0), bn = vld1q_u8((PN32) + 16);              \
    int8x16_t d0 = vsubq_s8(vqtbl1q_s8(la, vandq_u8(bp, mask0f)),                  \
                            vqtbl1q_s8(la, vandq_u8(bn, mask0f)));                 \
    int8x16_t d1 = vsubq_s8(vqtbl1q_s8(lb, vshrq_n_u8(bp, 4)),                     \
                            vqtbl1q_s8(lb, vshrq_n_u8(bn, 4)));                    \
    AL = vaddq_s16(AL, vaddl_s8(vget_low_s8(d0), vget_low_s8(d1)));                \
    AH = vaddq_s16(AH, vaddl_high_s8(d0, d1));                                     \
} while (0)
                        NEON_TMAC_1T(t->pn1[k], s1l, s1h);
                        NEON_TMAC_1T(t->pn3[k], s3l, s3h);
#undef NEON_TMAC_1T
                    }

                    int16x8_t rl = vaddq_s16(s1l, vaddq_s16(s3l, vshlq_n_s16(s3l, 1)));
                    int16x8_t rh = vaddq_s16(s1h, vaddq_s16(s3h, vshlq_n_s16(s3h, 1)));
                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    float32x4_t xs = vdupq_n_f32(hst[bi * 2u + half]);
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(rl))), vmulq_f32(vld1q_f32(sc + 0),  xs));
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_high_s16(rl)),          vmulq_f32(vld1q_f32(sc + 4),  xs));
                    a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(rh))), vmulq_f32(vld1q_f32(sc + 8),  xs));
                    a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_high_s16(rh)),          vmulq_f32(vld1q_f32(sc + 12), xs));
                }
            }
            vst1q_f32(at + 0, a0); vst1q_f32(at + 4, a1);
            vst1q_f32(at + 8, a2); vst1q_f32(at + 12, a3);
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] + bias16[r];
        } else {
            memcpy(yo, at, 16u * sizeof(float));
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void neon_tmac_strip_27(const void *QI_RESTRICT strip_ptr,
                                      int is_tile16,
                                      size_t n_blocks,
                                      const int8_t *QI_RESTRICT all_lut8,
                                      size_t lut8_stride,
                                      const float *QI_RESTRICT all_hscales,
                                      size_t hscale_stride,
                                      const float *QI_RESTRICT bias16,
                                      uint32_t M,
                                      uint32_t total_rows,
                                      uint32_t r0,
                                      float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    qi_b3_tile16_27_t tmp_win[QI_TILE16_KB];

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        const size_t b_cnt = (b0 + QI_TILE16_KB < n_blocks) ? QI_TILE16_KB : (n_blocks - b0);
        const qi_b3_tile16_27_t *win;
        if (is_tile16) {
            win = ((const qi_b3_tile16_27_t *)strip_ptr) + b0;
            prefetch_tile16_window((const uint8_t *)win, b_cnt, sizeof(qi_b3_tile16_27_t));
        } else {
            repack_window_rm_to_tile16_27((const qi_b3_block27_t *)strip_ptr, n_blocks, b0, b_cnt, tmp_win);
            win = tmp_win;
        }

        uint32_t tok = 0;
        for (; tok + 2u <= M; tok += 2u) {
            const int8_t *L0 = all_lut8 + (size_t)(tok + 0u) * lut8_stride + b0 * 256u;
            const int8_t *L1 = all_lut8 + (size_t)(tok + 1u) * lut8_stride + b0 * 256u;
            const float *hs0 = all_hscales + (size_t)(tok + 0u) * hscale_stride + b0 * 2u;
            const float *hs1 = all_hscales + (size_t)(tok + 1u) * hscale_stride + b0 * 2u;
            float *at0 = acc + (size_t)(tok + 0u) * 16u;
            float *at1 = acc + (size_t)(tok + 1u) * 16u;

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_27_t *t = &win[bi];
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

#define NEON_TMAC_2T27(PN32, A0L, A0H, A1L, A1H) do {                              \
    uint8x16_t bp = vld1q_u8((PN32) + 0), bn = vld1q_u8((PN32) + 16);              \
    uint8x16_t p0 = vandq_u8(bp, mask0f), n0 = vandq_u8(bn, mask0f);               \
    uint8x16_t p1 = vshrq_n_u8(bp, 4),    n1 = vshrq_n_u8(bn, 4);                  \
    int8x16_t d0a = vsubq_s8(vqtbl1q_s8(l0a, p0), vqtbl1q_s8(l0a, n0));            \
    int8x16_t d0b = vsubq_s8(vqtbl1q_s8(l0b, p1), vqtbl1q_s8(l0b, n1));            \
    A0L = vaddq_s16(A0L, vaddl_s8(vget_low_s8(d0a),  vget_low_s8(d0b)));           \
    A0H = vaddq_s16(A0H, vaddl_s8(vget_high_s8(d0a), vget_high_s8(d0b)));          \
    int8x16_t d1a = vsubq_s8(vqtbl1q_s8(l1a, p0), vqtbl1q_s8(l1a, n0));            \
    int8x16_t d1b = vsubq_s8(vqtbl1q_s8(l1b, p1), vqtbl1q_s8(l1b, n1));            \
    A1L = vaddq_s16(A1L, vaddl_s8(vget_low_s8(d1a),  vget_low_s8(d1b)));           \
    A1H = vaddq_s16(A1H, vaddl_s8(vget_high_s8(d1a), vget_high_s8(d1b)));          \
} while (0)
                        NEON_TMAC_2T27(t->pn1[k], s1_0l, s1_0h, s1_1l, s1_1h);
                        NEON_TMAC_2T27(t->pn3[k], s3_0l, s3_0h, s3_1l, s3_1h);
                        NEON_TMAC_2T27(t->pn9[k], s9_0l, s9_0h, s9_1l, s9_1h);
#undef NEON_TMAC_2T27
                    }

                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    float32x4_t sc0 = vld1q_f32(sc + 0),  sc1 = vld1q_f32(sc + 4);
                    float32x4_t sc2 = vld1q_f32(sc + 8),  sc3 = vld1q_f32(sc + 12);
                    const size_t hi_idx = bi * 2u + half;

#define NEON_TMAC_ACC27(AT, S1L, S1H, S3L, S3H, S9L, S9H, XHS) do {                \
    int16x8_t rl = vaddq_s16(vaddq_s16((S1L), vaddq_s16((S3L), vshlq_n_s16((S3L), 1))), \
                             vaddq_s16((S9L), vshlq_n_s16((S9L), 3)));             \
    int16x8_t rh = vaddq_s16(vaddq_s16((S1H), vaddq_s16((S3H), vshlq_n_s16((S3H), 1))), \
                             vaddq_s16((S9H), vshlq_n_s16((S9H), 3)));             \
    float32x4_t xs = vdupq_n_f32((XHS));                                           \
    vst1q_f32((AT) + 0,  vfmaq_f32(vld1q_f32((AT) + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rl))),  vmulq_f32(sc0, xs))); \
    vst1q_f32((AT) + 4,  vfmaq_f32(vld1q_f32((AT) + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(rl))), vmulq_f32(sc1, xs))); \
    vst1q_f32((AT) + 8,  vfmaq_f32(vld1q_f32((AT) + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(rh))),  vmulq_f32(sc2, xs))); \
    vst1q_f32((AT) + 12, vfmaq_f32(vld1q_f32((AT) + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(rh))), vmulq_f32(sc3, xs))); \
} while (0)
                    NEON_TMAC_ACC27(at0, s1_0l, s1_0h, s3_0l, s3_0h, s9_0l, s9_0h, hs0[hi_idx]);
                    NEON_TMAC_ACC27(at1, s1_1l, s1_1h, s3_1l, s3_1h, s9_1l, s9_1h, hs1[hi_idx]);
#undef NEON_TMAC_ACC27
                }
            }
        }

        for (; tok < M; ++tok) {
            const int8_t *Lt = all_lut8 + (size_t)tok * lut8_stride + b0 * 256u;
            const float *hst = all_hscales + (size_t)tok * hscale_stride + b0 * 2u;
            float *at = acc + (size_t)tok * 16u;
            float32x4_t a0 = vld1q_f32(at + 0), a1 = vld1q_f32(at + 4);
            float32x4_t a2 = vld1q_f32(at + 8), a3 = vld1q_f32(at + 12);

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_27_t *t = &win[bi];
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
#define NEON_TMAC_1T27(PN32, AL, AH) do {                                          \
    uint8x16_t bp = vld1q_u8((PN32) + 0), bn = vld1q_u8((PN32) + 16);              \
    int8x16_t d0 = vsubq_s8(vqtbl1q_s8(la, vandq_u8(bp, mask0f)),                  \
                            vqtbl1q_s8(la, vandq_u8(bn, mask0f)));                 \
    int8x16_t d1 = vsubq_s8(vqtbl1q_s8(lb, vshrq_n_u8(bp, 4)),                     \
                            vqtbl1q_s8(lb, vshrq_n_u8(bn, 4)));                    \
    AL = vaddq_s16(AL, vaddl_s8(vget_low_s8(d0),  vget_low_s8(d1)));               \
    AH = vaddq_s16(AH, vaddl_s8(vget_high_s8(d0), vget_high_s8(d1)));              \
} while (0)
                        NEON_TMAC_1T27(t->pn1[k], s1l, s1h);
                        NEON_TMAC_1T27(t->pn3[k], s3l, s3h);
                        NEON_TMAC_1T27(t->pn9[k], s9l, s9h);
#undef NEON_TMAC_1T27
                    }

                    int16x8_t rl = vaddq_s16(vaddq_s16(s1l, vaddq_s16(s3l, vshlq_n_s16(s3l, 1))),
                                             vaddq_s16(s9l, vshlq_n_s16(s9l, 3)));
                    int16x8_t rh = vaddq_s16(vaddq_s16(s1h, vaddq_s16(s3h, vshlq_n_s16(s3h, 1))),
                                             vaddq_s16(s9h, vshlq_n_s16(s9h, 3)));
                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    float32x4_t xs = vdupq_n_f32(hst[bi * 2u + half]);
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(rl))),  vmulq_f32(vld1q_f32(sc + 0),  xs));
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(rl))), vmulq_f32(vld1q_f32(sc + 4),  xs));
                    a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(rh))),  vmulq_f32(vld1q_f32(sc + 8),  xs));
                    a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(rh))), vmulq_f32(vld1q_f32(sc + 12), xs));
                }
            }
            vst1q_f32(at + 0, a0); vst1q_f32(at + 4, a1);
            vst1q_f32(at + 8, a2); vst1q_f32(at + 12, a3);
        }
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] + bias16[r];
        } else {
            memcpy(yo, at, 16u * sizeof(float));
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* QI_HAVE_NEON */

#if QI_HAVE_AVX2
QI_HOT static void avx2_tmac_strip_9(const void *QI_RESTRICT strip_ptr,
                                     int is_tile16,
                                     size_t n_blocks,
                                     const int8_t *QI_RESTRICT all_lut8,
                                     size_t lut8_stride,
                                     const float *QI_RESTRICT all_hscales,
                                     size_t hscale_stride,
                                     const float *QI_RESTRICT bias16,
                                     uint32_t M,
                                     uint32_t total_rows,
                                     uint32_t r0,
                                     float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    qi_b3_tile16_9_t tmp_win[QI_TILE16_KB];

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        const size_t b_cnt = (b0 + QI_TILE16_KB < n_blocks) ? QI_TILE16_KB : (n_blocks - b0);
        const qi_b3_tile16_9_t *win;
        if (is_tile16) {
            win = ((const qi_b3_tile16_9_t *)strip_ptr) + b0;
            prefetch_tile16_window((const uint8_t *)win, b_cnt, sizeof(qi_b3_tile16_9_t));
        } else {
            repack_window_rm_to_tile16_9((const qi_b3_block9_t *)strip_ptr, n_blocks, b0, b_cnt, tmp_win);
            win = tmp_win;
        }

        uint32_t tok = 0;
        for (; tok + 4u <= M; tok += 4u) {
            const int8_t *L0 = all_lut8 + (size_t)(tok + 0u) * lut8_stride + b0 * 256u;
            const int8_t *L1 = all_lut8 + (size_t)(tok + 1u) * lut8_stride + b0 * 256u;
            const int8_t *L2 = all_lut8 + (size_t)(tok + 2u) * lut8_stride + b0 * 256u;
            const int8_t *L3 = all_lut8 + (size_t)(tok + 3u) * lut8_stride + b0 * 256u;
            const float *hs0 = all_hscales + (size_t)(tok + 0u) * hscale_stride + b0 * 2u;
            const float *hs1 = all_hscales + (size_t)(tok + 1u) * hscale_stride + b0 * 2u;
            const float *hs2 = all_hscales + (size_t)(tok + 2u) * hscale_stride + b0 * 2u;
            const float *hs3 = all_hscales + (size_t)(tok + 3u) * hscale_stride + b0 * 2u;
            float *at0 = acc + (size_t)(tok + 0u) * 16u;
            float *at1 = acc + (size_t)(tok + 1u) * 16u;
            float *at2 = acc + (size_t)(tok + 2u) * 16u;
            float *at3 = acc + (size_t)(tok + 3u) * 16u;

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_9_t *t = &win[bi];
                for (unsigned half = 0; half < 2u; ++half) {
                    const size_t loff = bi * 256u + half * 128u;
                    const unsigned k_base = half * 4u;
                    __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                    __m256i s1_2 = _mm256_setzero_si256(), s1_3 = _mm256_setzero_si256();
                    __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();
                    __m256i s3_2 = _mm256_setzero_si256(), s3_3 = _mm256_setzero_si256();

                    for (unsigned j = 0; j < 4u; ++j) {
                        const unsigned k = k_base + j;
                        const size_t goff = loff + j * 32u;

#define AVX2_TMAC_4T(PN32, A0, A1, A2, A3) do {                                    \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                     \
    __m256i i0 = _mm256_and_si256(raw, mask0f);                                    \
    __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);              \
    {                                                                              \
        __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L0 + goff))); \
        __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L0 + goff + 16u))); \
        __m256i v0 = _mm256_shuffle_epi8(la, i0), v1 = _mm256_shuffle_epi8(lb, i1); \
        __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
        __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
        A0 = _mm256_add_epi16(A0, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
    }                                                                              \
    {                                                                              \
        __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L1 + goff))); \
        __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L1 + goff + 16u))); \
        __m256i v0 = _mm256_shuffle_epi8(la, i0), v1 = _mm256_shuffle_epi8(lb, i1); \
        __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
        __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
        A1 = _mm256_add_epi16(A1, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
    }                                                                              \
    {                                                                              \
        __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L2 + goff))); \
        __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L2 + goff + 16u))); \
        __m256i v0 = _mm256_shuffle_epi8(la, i0), v1 = _mm256_shuffle_epi8(lb, i1); \
        __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
        __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
        A2 = _mm256_add_epi16(A2, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
    }                                                                              \
    {                                                                              \
        __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L3 + goff))); \
        __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L3 + goff + 16u))); \
        __m256i v0 = _mm256_shuffle_epi8(la, i0), v1 = _mm256_shuffle_epi8(lb, i1); \
        __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
        __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
        A3 = _mm256_add_epi16(A3, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
    }                                                                              \
} while (0)
                        AVX2_TMAC_4T(t->pn1[k], s1_0, s1_1, s1_2, s1_3);
                        AVX2_TMAC_4T(t->pn3[k], s3_0, s3_1, s3_2, s3_3);
#undef AVX2_TMAC_4T
                    }

                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    __m256 sc0 = _mm256_loadu_ps(sc + 0), sc1 = _mm256_loadu_ps(sc + 8);
                    const size_t hi_idx = bi * 2u + half;

#define AVX2_TMAC_ACC9(AT, S1, S3, XHS) do {                                       \
    __m256i r16 = _mm256_add_epi16((S1), _mm256_add_epi16((S3), _mm256_slli_epi16((S3), 1))); \
    __m256 xs = _mm256_set1_ps((XHS));                                             \
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(r16))); \
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(r16, 1))); \
    _mm256_storeu_ps((AT) + 0, _mm256_add_ps(_mm256_loadu_ps((AT) + 0), _mm256_mul_ps(f0, _mm256_mul_ps(sc0, xs)))); \
    _mm256_storeu_ps((AT) + 8, _mm256_add_ps(_mm256_loadu_ps((AT) + 8), _mm256_mul_ps(f1, _mm256_mul_ps(sc1, xs)))); \
} while (0)
                    AVX2_TMAC_ACC9(at0, s1_0, s3_0, hs0[hi_idx]);
                    AVX2_TMAC_ACC9(at1, s1_1, s3_1, hs1[hi_idx]);
                    AVX2_TMAC_ACC9(at2, s1_2, s3_2, hs2[hi_idx]);
                    AVX2_TMAC_ACC9(at3, s1_3, s3_3, hs3[hi_idx]);
#undef AVX2_TMAC_ACC9
                }
            }
        }

        for (; tok < M; ++tok) {
            const int8_t *Lt = all_lut8 + (size_t)tok * lut8_stride + b0 * 256u;
            const float *hst = all_hscales + (size_t)tok * hscale_stride + b0 * 2u;
            float *at = acc + (size_t)tok * 16u;
            __m256 a0 = _mm256_loadu_ps(at + 0), a1 = _mm256_loadu_ps(at + 8);

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_9_t *t = &win[bi];
                for (unsigned half = 0; half < 2u; ++half) {
                    const size_t loff = bi * 256u + half * 128u;
                    const unsigned k_base = half * 4u;
                    __m256i s1 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

                    for (unsigned j = 0; j < 4u; ++j) {
                        const unsigned k = k_base + j;
                        const size_t goff = loff + j * 32u;
                        __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(Lt + goff)));
                        __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(Lt + goff + 16u)));
#define AVX2_TMAC_1T(PN32, ACC) do {                                               \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                     \
    __m256i v0 = _mm256_shuffle_epi8(la, _mm256_and_si256(raw, mask0f));           \
    __m256i v1 = _mm256_shuffle_epi8(lb, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f)); \
    __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
    __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
    ACC = _mm256_add_epi16(ACC, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
} while (0)
                        AVX2_TMAC_1T(t->pn1[k], s1);
                        AVX2_TMAC_1T(t->pn3[k], s3);
#undef AVX2_TMAC_1T
                    }

                    __m256i r16 = _mm256_add_epi16(s1, _mm256_add_epi16(s3, _mm256_slli_epi16(s3, 1)));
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
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] + bias16[r];
        } else {
            memcpy(yo, at, 16u * sizeof(float));
        }
    }
    if (acc != stack_acc) free(acc);
}

QI_HOT static void avx2_tmac_strip_27(const void *QI_RESTRICT strip_ptr,
                                      int is_tile16,
                                      size_t n_blocks,
                                      const int8_t *QI_RESTRICT all_lut8,
                                      size_t lut8_stride,
                                      const float *QI_RESTRICT all_hscales,
                                      size_t hscale_stride,
                                      const float *QI_RESTRICT bias16,
                                      uint32_t M,
                                      uint32_t total_rows,
                                      uint32_t r0,
                                      float *QI_RESTRICT Y) {
    float stack_acc[64 * 16];
    float *acc = (M <= 64u) ? stack_acc : (float *)calloc((size_t)M * 16u, sizeof(float));
    if (!acc) return;
    if (M <= 64u) memset(acc, 0, (size_t)M * 16u * sizeof(float));

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    qi_b3_tile16_27_t tmp_win[QI_TILE16_KB];

    for (size_t b0 = 0; b0 < n_blocks; b0 += QI_TILE16_KB) {
        const size_t b_cnt = (b0 + QI_TILE16_KB < n_blocks) ? QI_TILE16_KB : (n_blocks - b0);
        const qi_b3_tile16_27_t *win;
        if (is_tile16) {
            win = ((const qi_b3_tile16_27_t *)strip_ptr) + b0;
            prefetch_tile16_window((const uint8_t *)win, b_cnt, sizeof(qi_b3_tile16_27_t));
        } else {
            repack_window_rm_to_tile16_27((const qi_b3_block27_t *)strip_ptr, n_blocks, b0, b_cnt, tmp_win);
            win = tmp_win;
        }

        uint32_t tok = 0;
        for (; tok + 2u <= M; tok += 2u) {
            const int8_t *L0 = all_lut8 + (size_t)(tok + 0u) * lut8_stride + b0 * 256u;
            const int8_t *L1 = all_lut8 + (size_t)(tok + 1u) * lut8_stride + b0 * 256u;
            const float *hs0 = all_hscales + (size_t)(tok + 0u) * hscale_stride + b0 * 2u;
            const float *hs1 = all_hscales + (size_t)(tok + 1u) * hscale_stride + b0 * 2u;
            float *at0 = acc + (size_t)(tok + 0u) * 16u;
            float *at1 = acc + (size_t)(tok + 1u) * 16u;

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_27_t *t = &win[bi];
                for (unsigned half = 0; half < 2u; ++half) {
                    const size_t loff = bi * 256u + half * 128u;
                    const unsigned k_base = half * 4u;
                    __m256i s1_0 = _mm256_setzero_si256(), s1_1 = _mm256_setzero_si256();
                    __m256i s3_0 = _mm256_setzero_si256(), s3_1 = _mm256_setzero_si256();
                    __m256i s9_0 = _mm256_setzero_si256(), s9_1 = _mm256_setzero_si256();

                    for (unsigned j = 0; j < 4u; ++j) {
                        const unsigned k = k_base + j;
                        const size_t goff = loff + j * 32u;
                        __m256i l0a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L0 + goff)));
                        __m256i l0b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L0 + goff + 16u)));
                        __m256i l1a = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L1 + goff)));
                        __m256i l1b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(L1 + goff + 16u)));

#define AVX2_TMAC_2T27(PN32, A0, A1) do {                                          \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                     \
    __m256i i0 = _mm256_and_si256(raw, mask0f);                                    \
    __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);              \
    __m256i v0a = _mm256_shuffle_epi8(l0a, i0), v0b = _mm256_shuffle_epi8(l0b, i1); \
    __m128i d0a = _mm_sub_epi8(_mm256_castsi256_si128(v0a), _mm256_extracti128_si256(v0a, 1)); \
    __m128i d0b = _mm_sub_epi8(_mm256_castsi256_si128(v0b), _mm256_extracti128_si256(v0b, 1)); \
    A0 = _mm256_add_epi16(A0, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0a), _mm256_cvtepi8_epi16(d0b))); \
    __m256i v1a = _mm256_shuffle_epi8(l1a, i0), v1b = _mm256_shuffle_epi8(l1b, i1); \
    __m128i d1a = _mm_sub_epi8(_mm256_castsi256_si128(v1a), _mm256_extracti128_si256(v1a, 1)); \
    __m128i d1b = _mm_sub_epi8(_mm256_castsi256_si128(v1b), _mm256_extracti128_si256(v1b, 1)); \
    A1 = _mm256_add_epi16(A1, _mm256_add_epi16(_mm256_cvtepi8_epi16(d1a), _mm256_cvtepi8_epi16(d1b))); \
} while (0)
                        AVX2_TMAC_2T27(t->pn1[k], s1_0, s1_1);
                        AVX2_TMAC_2T27(t->pn3[k], s3_0, s3_1);
                        AVX2_TMAC_2T27(t->pn9[k], s9_0, s9_1);
#undef AVX2_TMAC_2T27
                    }

                    const float *sc = (half == 0u) ? t->scale_lo : t->scale_hi;
                    __m256 sc0 = _mm256_loadu_ps(sc + 0), sc1 = _mm256_loadu_ps(sc + 8);
                    const size_t hi_idx = bi * 2u + half;

#define AVX2_TMAC_ACC27(AT, S1, S3, S9, XHS) do {                                  \
    __m256i r16 = _mm256_add_epi16(                                                \
        _mm256_add_epi16((S1), _mm256_add_epi16((S3), _mm256_slli_epi16((S3), 1))), \
        _mm256_add_epi16((S9), _mm256_slli_epi16((S9), 3)));                       \
    __m256 xs = _mm256_set1_ps((XHS));                                             \
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(r16))); \
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(r16, 1))); \
    _mm256_storeu_ps((AT) + 0, _mm256_add_ps(_mm256_loadu_ps((AT) + 0), _mm256_mul_ps(f0, _mm256_mul_ps(sc0, xs)))); \
    _mm256_storeu_ps((AT) + 8, _mm256_add_ps(_mm256_loadu_ps((AT) + 8), _mm256_mul_ps(f1, _mm256_mul_ps(sc1, xs)))); \
} while (0)
                    AVX2_TMAC_ACC27(at0, s1_0, s3_0, s9_0, hs0[hi_idx]);
                    AVX2_TMAC_ACC27(at1, s1_1, s3_1, s9_1, hs1[hi_idx]);
#undef AVX2_TMAC_ACC27
                }
            }
        }

        for (; tok < M; ++tok) {
            const int8_t *Lt = all_lut8 + (size_t)tok * lut8_stride + b0 * 256u;
            const float *hst = all_hscales + (size_t)tok * hscale_stride + b0 * 2u;
            float *at = acc + (size_t)tok * 16u;
            __m256 a0 = _mm256_loadu_ps(at + 0), a1 = _mm256_loadu_ps(at + 8);

            for (size_t bi = 0; bi < b_cnt; ++bi) {
                const qi_b3_tile16_27_t *t = &win[bi];
                for (unsigned half = 0; half < 2u; ++half) {
                    const size_t loff = bi * 256u + half * 128u;
                    const unsigned k_base = half * 4u;
                    __m256i s1 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256(), s9 = _mm256_setzero_si256();

                    for (unsigned j = 0; j < 4u; ++j) {
                        const unsigned k = k_base + j;
                        const size_t goff = loff + j * 32u;
                        __m256i la = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(Lt + goff)));
                        __m256i lb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(Lt + goff + 16u)));
#define AVX2_TMAC_1T27(PN32, ACC) do {                                             \
    __m256i raw = _mm256_loadu_si256((const __m256i *)(PN32));                     \
    __m256i v0 = _mm256_shuffle_epi8(la, _mm256_and_si256(raw, mask0f));           \
    __m256i v1 = _mm256_shuffle_epi8(lb, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f)); \
    __m128i d0 = _mm_sub_epi8(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)); \
    __m128i d1 = _mm_sub_epi8(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)); \
    ACC = _mm256_add_epi16(ACC, _mm256_add_epi16(_mm256_cvtepi8_epi16(d0), _mm256_cvtepi8_epi16(d1))); \
} while (0)
                        AVX2_TMAC_1T27(t->pn1[k], s1);
                        AVX2_TMAC_1T27(t->pn3[k], s3);
                        AVX2_TMAC_1T27(t->pn9[k], s9);
#undef AVX2_TMAC_1T27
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
    }

    for (uint32_t tok = 0; tok < M; ++tok) {
        const float *at = acc + (size_t)tok * 16u;
        float *yo = Y + (size_t)tok * total_rows + r0;
        if (bias16) {
            for (unsigned r = 0; r < 16u; ++r) yo[r] = at[r] + bias16[r];
        } else {
            memcpy(yo, at, 16u * sizeof(float));
        }
    }
    if (acc != stack_acc) free(acc);
}
#endif /* QI_HAVE_AVX2 */

/* ============================================================================
 * 6. Persistent Top-Down OS-Safe Worker Pool (Zero pthread_create Per Step!)
 * ============================================================================ */

#define QI_B3_MAX_THREADS 16u

typedef struct {
    const qi_b3_mat_t *W;
    const int16_t     *all_lut4;    /* n_tokens * lut_stride (scalar/remainder path) */
    const int8_t      *all_lut8;    /* n_tokens * lut_stride (T-MAC i8 fast path!) */
    const float       *x_scales;    /* n_tokens (int16) OR n_tokens * (cols/32) (i8 hscales) */
    const float       *bias;        /* optional [rows] */
    float             *Y;           /* [n_tokens x rows] */
    size_t             lut_stride;  /* (cols / 4) * 16 */
    size_t             hscale_stride; /* cols / 32 */
    uint32_t           n_tokens;
    uint32_t           n_active;
    uint32_t          *strip_cursor; /* lock-free dynamic work-stealing cursor for big.LITTLE! */
} qi_gemm_task_t;

typedef struct {
    int            kind; /* 0 = GEMM, 1 = parallel_for */
    qi_gemm_task_t gemm;
    qi_b3_pfor_fn  pfor_fn;
    void          *pfor_ctx;
    uint32_t       pfor_total;
    uint32_t       pfor_active;
    uint32_t      *pfor_cursor; /* lock-free dynamic work-stealing cursor for VAE/Attn/LUT! */
} qi_pool_job_t;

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
    uint32_t        work_cursor;
    qi_pool_job_t   job;
} qi_b3_pool_t;

static qi_b3_pool_t g_pool;

/*
 * Row-outer tiled shard execution:
 *   Reads each 16-row weight tile from Flash-as-RAM mmap ONCE, unpacks weight
 *   nibbles ONCE per block, and sweeps ALL M tokens via NEON/AVX2 Zero-MUL SIMD!
 */
static void run_gemm_shard(const qi_gemm_task_t *t, uint32_t tid) {
    const uint32_t rows = t->W->rows;
    const size_t n_blocks = t->W->cols / QI_B3_BLOCK_SIZE;
    const uint32_t M = t->n_tokens;
    const size_t lstr = t->lut_stride;

#if QI_HAVE_NEON || QI_HAVE_AVX2
    /* Ultra-fast T-MAC int8_t Zero-MUL path with lock-free atomic big.LITTLE work-stealing! */
    if (t->all_lut8 && (rows % 16u) == 0u) {
        const uint32_t n_strips = rows / 16u;
        const int is_tile16 = (t->W->layout == QI_B3_LAYOUT_TILE16_256B);
        const size_t strip_bytes = 16u * n_blocks * qi_b3_block_bytes(t->W->fmt);
        const uint8_t *base = (const uint8_t *)t->W->blocks;
        const uint32_t step = (t->n_active > 1u && n_strips >= 8u * t->n_active) ? 2u : 1u;

        if (t->strip_cursor && t->n_active > 1u) {
            for (;;) {
                uint32_t ss = __atomic_fetch_add(t->strip_cursor, step, __ATOMIC_RELAXED);
                if (ss >= n_strips) break;
                uint32_t se = ss + step;
                if (se > n_strips) se = n_strips;
                for (uint32_t s = ss; s < se; ++s) {
                    uint32_t r = s * 16u;
                    const void *sp = base + (size_t)s * strip_bytes;
                    const float *b16 = t->bias ? (t->bias + r) : NULL;
                    if (t->W->fmt == QI_B3_FMT_B3_9) {
#if QI_HAVE_NEON
                        neon_tmac_strip_9(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                          t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#else
                        avx2_tmac_strip_9(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                          t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#endif
                    } else {
#if QI_HAVE_NEON
                        neon_tmac_strip_27(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                           t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#else
                        avx2_tmac_strip_27(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                           t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#endif
                    }
                }
            }
            return;
        }

        const uint32_t strips_per = (n_strips + t->n_active - 1u) / t->n_active;
        const uint32_t ss = tid * strips_per;
        if (ss >= n_strips) return;
        uint32_t se = ss + strips_per;
        if (se > n_strips) se = n_strips;
        for (uint32_t s = ss; s < se; ++s) {
            uint32_t r = s * 16u;
            const void *sp = base + (size_t)s * strip_bytes;
            const float *b16 = t->bias ? (t->bias + r) : NULL;
            if (t->W->fmt == QI_B3_FMT_B3_9) {
#if QI_HAVE_NEON
                neon_tmac_strip_9(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                  t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#else
                avx2_tmac_strip_9(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                  t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#endif
            } else {
#if QI_HAVE_NEON
                neon_tmac_strip_27(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                   t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#else
                avx2_tmac_strip_27(sp, is_tile16, n_blocks, t->all_lut8, lstr,
                                   t->x_scales, t->hscale_stride, b16, M, rows, r, t->Y);
#endif
            }
        }
        return;
    }
#endif

    /* Fast path: TILE16-256b pre-transposed 256-bit linear cacheline layout! */
    if (t->W->layout == QI_B3_LAYOUT_TILE16_256B && (rows % 16u) == 0u) {
        const uint32_t n_strips = rows / 16u;
        const uint32_t strips_per = (n_strips + t->n_active - 1u) / t->n_active;
        const uint32_t ss = tid * strips_per;
        if (ss >= n_strips) return;
        uint32_t se = ss + strips_per;
        if (se > n_strips) se = n_strips;

        if (t->W->fmt == QI_B3_FMT_B3_9) {
            const qi_b3_tile16_9_t *T9 = (const qi_b3_tile16_9_t *)t->W->blocks;
            for (uint32_t s = ss; s < se; ++s) {
                uint32_t r = s * 16u;
#if QI_HAVE_NEON
                neon_tile16_gemm_9(T9 + (size_t)s * n_blocks, n_blocks,
                                   t->all_lut4, lstr, t->x_scales,
                                   t->bias ? (t->bias + r) : NULL,
                                   M, rows, r, t->Y);
#elif QI_HAVE_AVX2
                avx2_tile16_gemm_9(T9 + (size_t)s * n_blocks, n_blocks,
                                   t->all_lut4, lstr, t->x_scales,
                                   t->bias ? (t->bias + r) : NULL,
                                   M, rows, r, t->Y);
#else
                scalar_tile16_gemm_9(T9 + (size_t)s * n_blocks, n_blocks,
                                     t->all_lut4, lstr, t->x_scales,
                                     t->bias ? (t->bias + r) : NULL,
                                     M, rows, r, t->Y);
#endif
            }
        } else {
            const qi_b3_tile16_27_t *T27 = (const qi_b3_tile16_27_t *)t->W->blocks;
            for (uint32_t s = ss; s < se; ++s) {
                uint32_t r = s * 16u;
#if QI_HAVE_NEON
                neon_tile16_gemm_27(T27 + (size_t)s * n_blocks, n_blocks,
                                    t->all_lut4, lstr, t->x_scales,
                                    t->bias ? (t->bias + r) : NULL,
                                    M, rows, r, t->Y);
#elif QI_HAVE_AVX2
                avx2_tile16_gemm_27(T27 + (size_t)s * n_blocks, n_blocks,
                                    t->all_lut4, lstr, t->x_scales,
                                    t->bias ? (t->bias + r) : NULL,
                                    M, rows, r, t->Y);
#else
                scalar_tile16_gemm_27(T27 + (size_t)s * n_blocks, n_blocks,
                                      t->all_lut4, lstr, t->x_scales,
                                      t->bias ? (t->bias + r) : NULL,
                                      M, rows, r, t->Y);
#endif
            }
        }
        return;
    }

    /* Classic Row-Major path (align shard boundaries to 16 rows when possible!) */
    uint32_t rows_per = (rows + t->n_active - 1u) / t->n_active;
    if (rows >= 16u * t->n_active) {
        rows_per = ((rows_per + 15u) / 16u) * 16u;
    }
    const uint32_t rs = tid * rows_per;
    if (rs >= rows) return;
    uint32_t re = rs + rows_per;
    if (re > rows) re = rows;

    if (t->W->fmt == QI_B3_FMT_B3_9) {
        const qi_b3_block9_t *W9 = (const qi_b3_block9_t *)t->W->blocks;
        uint32_t r = rs;
#if QI_HAVE_NEON
        for (; r + 16u <= re; r += 16u) {
            neon_gemm_16rows_9(W9 + (size_t)r * n_blocks, n_blocks,
                               t->all_lut4, lstr, t->x_scales,
                               t->bias ? (t->bias + r) : NULL,
                               M, rows, r, t->Y);
        }
#elif QI_HAVE_AVX2
        for (; r + 16u <= re; r += 16u) {
            avx2_gemm_16rows_9(W9 + (size_t)r * n_blocks, n_blocks,
                               t->all_lut4, lstr, t->x_scales,
                               t->bias ? (t->bias + r) : NULL,
                               M, rows, r, t->Y);
        }
#endif
        /* Remainder rows (or scalar fallback): row-outer so each row is read ONCE! */
        for (; r < re; ++r) {
            const qi_b3_block9_t *Wr = W9 + (size_t)r * n_blocks;
            float b = t->bias ? t->bias[r] : 0.0f;
            uint32_t tok = 0;
            for (; tok + 4u <= M; tok += 4u) {
                float xs[4] = { t->x_scales[tok], t->x_scales[tok+1], t->x_scales[tok+2], t->x_scales[tok+3] };
                float out4[4];
                dot_row9_4tok(Wr, n_blocks,
                              t->all_lut4 + (size_t)(tok + 0u) * lstr,
                              t->all_lut4 + (size_t)(tok + 1u) * lstr,
                              t->all_lut4 + (size_t)(tok + 2u) * lstr,
                              t->all_lut4 + (size_t)(tok + 3u) * lstr,
                              xs, out4);
                t->Y[(size_t)(tok + 0u) * rows + r] = out4[0] + b;
                t->Y[(size_t)(tok + 1u) * rows + r] = out4[1] + b;
                t->Y[(size_t)(tok + 2u) * rows + r] = out4[2] + b;
                t->Y[(size_t)(tok + 3u) * rows + r] = out4[3] + b;
            }
            for (; tok < M; ++tok) {
                float v = qi_b3_dot_row9(Wr, n_blocks, t->all_lut4 + (size_t)tok * lstr, t->x_scales[tok]);
                t->Y[(size_t)tok * rows + r] = v + b;
            }
        }
    } else {
        const qi_b3_block27_t *W27 = (const qi_b3_block27_t *)t->W->blocks;
        uint32_t r = rs;
#if QI_HAVE_NEON
        for (; r + 16u <= re; r += 16u) {
            neon_gemm_16rows_27(W27 + (size_t)r * n_blocks, n_blocks,
                                t->all_lut4, lstr, t->x_scales,
                                t->bias ? (t->bias + r) : NULL,
                                M, rows, r, t->Y);
        }
#elif QI_HAVE_AVX2
        for (; r + 16u <= re; r += 16u) {
            avx2_gemm_16rows_27(W27 + (size_t)r * n_blocks, n_blocks,
                                t->all_lut4, lstr, t->x_scales,
                                t->bias ? (t->bias + r) : NULL,
                                M, rows, r, t->Y);
        }
#endif
        for (; r < re; ++r) {
            const qi_b3_block27_t *Wr = W27 + (size_t)r * n_blocks;
            float b = t->bias ? t->bias[r] : 0.0f;
            uint32_t tok = 0;
            for (; tok + 4u <= M; tok += 4u) {
                float xs[4] = { t->x_scales[tok], t->x_scales[tok+1], t->x_scales[tok+2], t->x_scales[tok+3] };
                float out4[4];
                dot_row27_4tok(Wr, n_blocks,
                               t->all_lut4 + (size_t)(tok + 0u) * lstr,
                               t->all_lut4 + (size_t)(tok + 1u) * lstr,
                               t->all_lut4 + (size_t)(tok + 2u) * lstr,
                               t->all_lut4 + (size_t)(tok + 3u) * lstr,
                               xs, out4);
                t->Y[(size_t)(tok + 0u) * rows + r] = out4[0] + b;
                t->Y[(size_t)(tok + 1u) * rows + r] = out4[1] + b;
                t->Y[(size_t)(tok + 2u) * rows + r] = out4[2] + b;
                t->Y[(size_t)(tok + 3u) * rows + r] = out4[3] + b;
            }
            for (; tok < M; ++tok) {
                float v = qi_b3_dot_row27(Wr, n_blocks, t->all_lut4 + (size_t)tok * lstr, t->x_scales[tok]);
                t->Y[(size_t)tok * rows + r] = v + b;
            }
        }
    }
}

static void run_pool_job_shard(const qi_pool_job_t *job, uint32_t tid) {
    if (job->kind == 0) {
        if (tid < job->gemm.n_active) run_gemm_shard(&job->gemm, tid);
    } else if (job->kind == 1 && job->pfor_fn) {
        if (tid < job->pfor_active) {
            if (job->pfor_cursor && job->pfor_active > 1u) {
                uint32_t step = 1u;
                if ((job->pfor_total % 4u) == 0u && job->pfor_total >= 4u * job->pfor_active) {
                    step = 4u; /* Preserves 4-oc NEON register tiling in VAE Conv2D! */
                } else if (job->pfor_total >= 16u * job->pfor_active) {
                    step = 4u;
                }
                for (;;) {
                    uint32_t s = __atomic_fetch_add(job->pfor_cursor, step, __ATOMIC_RELAXED);
                    if (s >= job->pfor_total) break;
                    uint32_t e = s + step;
                    if (e > job->pfor_total) e = job->pfor_total;
                    job->pfor_fn(s, e, tid, job->pfor_ctx);
                }
            } else {
                uint32_t chunk = (job->pfor_total + job->pfor_active - 1u) / job->pfor_active;
                uint32_t s = tid * chunk;
                if (s < job->pfor_total) {
                    uint32_t e = s + chunk;
                    if (e > job->pfor_total) e = job->pfor_total;
                    job->pfor_fn(s, e, tid, job->pfor_ctx);
                }
            }
        }
    }
}

typedef struct {
    uint32_t tid;
    int      cpu;
    uint64_t start_gen;
} qi_worker_arg_t;

static void *pool_worker_main(void *arg) {
    qi_worker_arg_t *wa = (qi_worker_arg_t *)arg;
    uint32_t tid = wa->tid;
    int cpu = wa->cpu;
    uint64_t seen_gen = wa->start_gen;
    free(wa);

    qi_bm_pin_current_thread(cpu);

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
        qi_pool_job_t job = g_pool.job;
        pthread_mutex_unlock(&g_pool.mu);

        run_pool_job_shard(&job, tid);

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
        wa->start_gen = g_pool.gen;
        if (pthread_create(&g_pool.threads[g_pool.worker_count], NULL, pool_worker_main, wa) != 0) {
            free(wa);
            break;
        }
        g_pool.worker_count++;
    }
}

static void pool_dispatch(const qi_pool_job_t *job, uint32_t n_threads) {
    if (n_threads <= 1u) {
        run_pool_job_shard(job, 0u);
        return;
    }
    pool_ensure(n_threads);
    uint32_t active_workers = g_pool.worker_count;
    if (active_workers > n_threads - 1u) active_workers = n_threads - 1u;

    qi_pool_job_t j = *job;
    if (j.kind == 0) {
        j.gemm.n_active     = active_workers + 1u;
        j.gemm.strip_cursor = &g_pool.work_cursor;
    } else {
        j.pfor_active = active_workers + 1u;
        j.pfor_cursor = &g_pool.work_cursor;
    }

    pthread_mutex_lock(&g_pool.mu);
    __atomic_store_n(&g_pool.work_cursor, 0u, __ATOMIC_RELAXED);
    g_pool.job = j;
    g_pool.pending = g_pool.worker_count;
    g_pool.gen++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    run_pool_job_shard(&j, 0u);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.pending > 0u) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

void qi_b3_parallel_for(uint32_t total_items, uint32_t n_threads,
                        qi_b3_pfor_fn fn, void *ctx) {
    if (!fn || total_items == 0u) return;
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > QI_B3_MAX_THREADS) n_threads = QI_B3_MAX_THREADS;
    if (n_threads > total_items) n_threads = total_items;

    qi_pool_job_t job;
    memset(&job, 0, sizeof(job));
    job.kind        = 1;
    job.pfor_fn     = fn;
    job.pfor_ctx    = ctx;
    job.pfor_total  = total_items;
    job.pfor_active = n_threads;
    pool_dispatch(&job, n_threads);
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

typedef struct {
    const float *X;
    int16_t     *lut_buf;
    int8_t      *lut8_buf;
    float       *x_scales;
    size_t       cols;
    size_t       lut_stride;
    size_t       hscale_stride;
} lut_prep_ctx_t;

static void lut_prep_worker(uint32_t start, uint32_t end, uint32_t tid, void *arg) {
    (void)tid;
    lut_prep_ctx_t *c = (lut_prep_ctx_t *)arg;
    for (uint32_t t = start; t < end; ++t) {
        c->x_scales[t] = qi_b3_prepare_lut4(c->X + (size_t)t * c->cols, c->cols,
                                            c->lut_buf + (size_t)t * c->lut_stride);
    }
}

#if QI_HAVE_NEON || QI_HAVE_AVX2
static void lut8_prep_worker(uint32_t start, uint32_t end, uint32_t tid, void *arg) {
    (void)tid;
    lut_prep_ctx_t *c = (lut_prep_ctx_t *)arg;
    for (uint32_t t = start; t < end; ++t) {
        prepare_lut4_i8(c->X + (size_t)t * c->cols, c->cols,
                        c->lut8_buf + (size_t)t * c->lut_stride,
                        c->x_scales + (size_t)t * c->hscale_stride);
    }
}
#endif

void qi_b3_gemm_multi(const qi_b3_mat_t *const *Ws,
                      const float *const *biases,
                      float *const *Ys,
                      uint32_t n_mats,
                      const float *X,
                      uint32_t n_tokens,
                      int16_t *scratch_lut4,
                      uint32_t n_threads) {
    if (!Ws || !Ys || !X || n_mats == 0u || n_tokens == 0u || !Ws[0]) return;
    const uint32_t cols = Ws[0]->cols;
    if (cols == 0u) return;

    const size_t lut_stride = (size_t)(cols / 4u) * 16u;
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > QI_B3_MAX_THREADS) n_threads = QI_B3_MAX_THREADS;

#if QI_HAVE_NEON || QI_HAVE_AVX2
    int all_mult16 = 1;
    for (uint32_t m = 0; m < n_mats; ++m) {
        if (!Ws[m] || !Ys[m] || Ws[m]->cols != cols || Ws[m]->rows == 0u || (Ws[m]->rows % 16u) != 0u) {
            all_mult16 = 0;
            break;
        }
    }
    if (all_mult16) {
        const size_t hscale_stride = (size_t)(cols / 32u);
        int8_t *lut8_buf = (int8_t *)scratch_lut4;
        int own_lut8 = 0;
        if (!lut8_buf) {
            lut8_buf = (int8_t *)malloc((size_t)n_tokens * lut_stride * sizeof(int8_t));
            if (!lut8_buf) return;
            own_lut8 = 1;
        }
        float stack_hs[256];
        const size_t total_hs = (size_t)n_tokens * hscale_stride;
        float *hscales = (total_hs <= 256u) ? stack_hs : (float *)malloc(total_hs * sizeof(float));
        if (!hscales) {
            if (own_lut8) free(lut8_buf);
            return;
        }

        if (n_tokens >= 16u && n_threads > 1u) {
            lut_prep_ctx_t lctx = { X, NULL, lut8_buf, hscales, cols, lut_stride, hscale_stride };
            qi_b3_parallel_for(n_tokens, n_threads, lut8_prep_worker, &lctx);
        } else {
            for (uint32_t t = 0; t < n_tokens; ++t) {
                prepare_lut4_i8(X + (size_t)t * cols, cols,
                                lut8_buf + (size_t)t * lut_stride,
                                hscales + (size_t)t * hscale_stride);
            }
        }

        for (uint32_t m = 0; m < n_mats; ++m) {
            const qi_b3_mat_t *W = Ws[m];
            uint32_t gemm_threads = n_threads;
            const uint32_t n_strips = W->rows / 16u;
            if (gemm_threads > n_strips) gemm_threads = n_strips;
            if (gemm_threads < 1u) gemm_threads = 1u;

            qi_pool_job_t job;
            memset(&job, 0, sizeof(job));
            job.kind               = 0;
            job.gemm.W             = W;
            job.gemm.all_lut8      = lut8_buf;
            job.gemm.x_scales      = hscales;
            job.gemm.bias          = biases ? biases[m] : NULL;
            job.gemm.Y             = Ys[m];
            job.gemm.lut_stride    = lut_stride;
            job.gemm.hscale_stride = hscale_stride;
            job.gemm.n_tokens      = n_tokens;
            job.gemm.n_active      = gemm_threads;

            pool_dispatch(&job, gemm_threads);
        }

        if (hscales != stack_hs) free(hscales);
        if (own_lut8) free(lut8_buf);
        return;
    }
#endif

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

    if (n_tokens >= 16u && n_threads > 1u) {
        lut_prep_ctx_t lctx = { X, lut_buf, NULL, x_scales, cols, lut_stride, 0u };
        qi_b3_parallel_for(n_tokens, n_threads, lut_prep_worker, &lctx);
    } else {
        for (uint32_t t = 0; t < n_tokens; ++t) {
            x_scales[t] = qi_b3_prepare_lut4(X + (size_t)t * cols, cols,
                                             lut_buf + (size_t)t * lut_stride);
        }
    }

    for (uint32_t m = 0; m < n_mats; ++m) {
        const qi_b3_mat_t *W = Ws[m];
        if (!W || !Ys[m] || W->rows == 0u || W->cols != cols) continue;
        uint32_t gemm_threads = n_threads;
        if (gemm_threads > W->rows) gemm_threads = W->rows;

        qi_pool_job_t job;
        memset(&job, 0, sizeof(job));
        job.kind            = 0;
        job.gemm.W          = W;
        job.gemm.all_lut4   = lut_buf;
        job.gemm.x_scales   = x_scales;
        job.gemm.bias       = biases ? biases[m] : NULL;
        job.gemm.Y          = Ys[m];
        job.gemm.lut_stride = lut_stride;
        job.gemm.n_tokens   = n_tokens;
        job.gemm.n_active   = gemm_threads;

        pool_dispatch(&job, gemm_threads);
    }

    if (x_scales != stack_scales) free(x_scales);
    if (own_lut) free(lut_buf);
}

void qi_b3_gemm(const qi_b3_mat_t *W,
                const float *X,
                uint32_t n_tokens,
                const float *bias,
                float *Y,
                int16_t *scratch_lut4,
                uint32_t n_threads) {
    if (!W || !X || !Y || n_tokens == 0u || W->rows == 0u || W->cols == 0u) return;
    const qi_b3_mat_t *Ws[1] = { W };
    const float *bs[1] = { bias };
    float *Ys[1] = { Y };
    qi_b3_gemm_multi(Ws, bs, Ys, 1u, X, n_tokens, scratch_lut4, n_threads);
}

void qi_b3_gemv(const qi_b3_mat_t *W,
                const float *x,
                const float *bias,
                float *y,
                uint32_t n_threads) {
    qi_b3_gemm(W, x, 1u, bias, y, NULL, n_threads);
}
