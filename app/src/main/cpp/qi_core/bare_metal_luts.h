#pragma once

#include "bare_metal_regs.h"

#ifdef __cplusplus
#include <cmath>
#include <cstdint>
#include <cstring>
#else
#include <math.h>
#include <stdalign.h>
#include <stdint.h>
#include <string.h>
#endif

// ============================================================================
// Lumina Local -> QI — Precomputed L1/L2 Lookup Tables
// (Zero libm sinf/cosf/expf CALL in hot loops!)
//
// 1. Sin/Cos LUT (for RoPE): 4096 entries covering [0, 2*PI] + 1 guard = 16 KB.
//    Fits completely inside a single Cortex-A725 / ARM64 64 KB L1D cache.
//    Linear interpolation accuracy: max error < 1.5e-6 rad.
//
// 2. FP16 SiLU & Sigmoid LUTs (for SwiGLU / Gated DeltaNet in Loyal 6GB):
//    65536 uint16_t entries = 128 KB each (L2-resident).
//    Single O(1) indexed load replaces expf + division for every FP16 element.
//
// 3. TQ1_0 Byte-to-5-Trits LUT (for Loyal 6GB ternary mat-vec):
//    256 * 5 int8_t entries = 1,280 bytes (L1D-resident).
//    Single indexed load replaces base-3 unpack arithmetic in inner loops.
// ============================================================================

#define QI_TRIG_LUT_SIZE       4096
#define QI_TRIG_LUT_MASK       (QI_TRIG_LUT_SIZE - 1)
#define QI_TWO_PI_F            6.28318530717958647692f
#define QI_TWO_PI_D            6.283185307179586476925286766559
#define QI_INV_TWO_PI_SCALE_F  ((float)QI_TRIG_LUT_SIZE / QI_TWO_PI_F)

/* ---- Portable IEEE 754 FP16 <-> FP32 bit helpers (ARM64 native __fp16 when available) ---- */

BM_ALWAYS_INLINE float bm_fp16_bits_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
#else
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (BM_UNLIKELY(e == 0)) {
        if (m == 0) {
            f = s;
        } else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (BM_UNLIKELY(e == 31)) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

BM_ALWAYS_INLINE uint16_t bm_f32_to_fp16_bits(float v) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = (__fp16)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t f;
    memcpy(&f, &v, sizeof(f));
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t e = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (f >> 13) & 0x03FFu;
    if (BM_UNLIKELY(e <= 0)) return (uint16_t)s;
    if (BM_UNLIKELY(e >= 31)) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
#endif
}

/* ---- Pure C11 / C++ Shared LUT Tables ---- */

typedef struct {
    BM_ALIGN64 float    sin_tab[QI_TRIG_LUT_SIZE + 1]; /*  16 KB (L1D) */
    BM_ALIGN64 int8_t   tq1_trits[256][5];             /* 1.25 KB (L1D) */
    BM_ALIGN64 uint16_t silu_fp16[65536];              /* 128 KB (L2)  */
    BM_ALIGN64 uint16_t sigmoid_fp16[65536];           /* 128 KB (L2)  */
} qi_bm_luts_t;

static inline void qi_bm_luts_init(qi_bm_luts_t *luts) {
    /* 1. Sin/Cos LUT (4096 + 1 guard entry) */
    for (int i = 0; i <= QI_TRIG_LUT_SIZE; ++i) {
        double angle = ((double)i * QI_TWO_PI_D) / (double)QI_TRIG_LUT_SIZE;
        luts->sin_tab[i] = (float)sin(angle);
    }

    /* 2. TQ1_0 base-3 trit unpack LUT (256 bytes -> 5 trits each) */
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    for (int b = 0; b < 256; ++b) {
        for (int n = 0; n < 5; ++n) {
            uint8_t q = (uint8_t)((uint8_t)b * pow3[n]);
            luts->tq1_trits[b][n] = (int8_t)((int)(((uint16_t)q * 3u) >> 8) - 1);
        }
    }

    /* 3. FP16 SiLU & Sigmoid LUTs (65536 entries each) */
    for (int i = 0; i < 65536; ++i) {
        float x = bm_fp16_bits_to_f32((uint16_t)i);
        float sig = 1.0f / (1.0f + expf(-x));
        luts->sigmoid_fp16[i] = bm_f32_to_fp16_bits(sig);
        luts->silu_fp16[i]    = bm_f32_to_fp16_bits(x * sig);
    }
}

/* Zero-libm-call RoPE sin+cos lookup with linear interpolation */
BM_ALWAYS_INLINE void qi_lut_sincos_f32(const qi_bm_luts_t * BM_RESTRICT luts,
                                        float x,
                                        float * BM_RESTRICT out_sin,
                                        float * BM_RESTRICT out_cos) {
    const float * BM_RESTRICT tab = luts->sin_tab;
    float scaled = x * QI_INV_TWO_PI_SCALE_F;
    float base_f = floorf(scaled);
    float frac   = scaled - base_f;
    int64_t idx64 = (int64_t)base_f;
    int idx_s = (int)(idx64 & QI_TRIG_LUT_MASK);
    int idx_c = (idx_s + (QI_TRIG_LUT_SIZE / 4)) & QI_TRIG_LUT_MASK;

    float s0 = tab[idx_s];
    float s1 = tab[idx_s + 1];
    float c0 = tab[idx_c];
    float c1 = tab[idx_c + 1];

    *out_sin = s0 + frac * (s1 - s0);
    *out_cos = c0 + frac * (c1 - c0);
}

BM_ALWAYS_INLINE uint16_t qi_lut_silu_fp16(const qi_bm_luts_t * BM_RESTRICT luts, uint16_t fp16_bits) {
    return luts->silu_fp16[fp16_bits];
}

BM_ALWAYS_INLINE uint16_t qi_lut_sigmoid_fp16(const qi_bm_luts_t * BM_RESTRICT luts, uint16_t fp16_bits) {
    return luts->sigmoid_fp16[fp16_bits];
}

/* ---- C++ Lumina-compatible namespace (drop-in for llama.cpp / ggml C++ kernels) ---- */

#ifdef __cplusplus
namespace lumina {

struct TrigLut {
    static constexpr int kSize = QI_TRIG_LUT_SIZE;
    static constexpr int kMask = QI_TRIG_LUT_MASK;
    static constexpr float kTwoPi = QI_TWO_PI_F;
    static constexpr float kInvTwoPiScale = static_cast<float>(kSize) / kTwoPi;

    BM_ALIGN64 float sinTab[kSize + 1];

    TrigLut() {
        for (int i = 0; i <= kSize; ++i) {
            const double angle = (static_cast<double>(i) * QI_TWO_PI_D) / static_cast<double>(kSize);
            sinTab[i] = static_cast<float>(std::sin(angle));
        }
    }
};

BM_ALWAYS_INLINE const TrigLut& get_trig_lut() {
    static const TrigLut kLut;
    return kLut;
}

BM_ALWAYS_INLINE void lut_sincos_f32(float x, float* BM_RESTRICT out_sin, float* BM_RESTRICT out_cos) {
    const float* BM_RESTRICT tab = get_trig_lut().sinTab;
    float scaled = x * TrigLut::kInvTwoPiScale;
    float base_f = std::floor(scaled);
    float frac = scaled - base_f;
    int64_t idx64 = static_cast<int64_t>(base_f);
    int idx_s = static_cast<int>(idx64 & TrigLut::kMask);
    int idx_c = (idx_s + (TrigLut::kSize / 4)) & TrigLut::kMask;

    float s0 = tab[idx_s];
    float s1 = tab[idx_s + 1];
    float c0 = tab[idx_c];
    float c1 = tab[idx_c + 1];

    *out_sin = s0 + frac * (s1 - s0);
    *out_cos = c0 + frac * (c1 - c0);
}

BM_ALWAYS_INLINE float lut_sin_f32(float x) {
    const float* BM_RESTRICT tab = get_trig_lut().sinTab;
    float scaled = x * TrigLut::kInvTwoPiScale;
    float base_f = std::floor(scaled);
    float frac = scaled - base_f;
    int idx = static_cast<int>(static_cast<int64_t>(base_f) & TrigLut::kMask);
    float s0 = tab[idx];
    return s0 + frac * (tab[idx + 1] - s0);
}

BM_ALWAYS_INLINE float lut_cos_f32(float x) {
    const float* BM_RESTRICT tab = get_trig_lut().sinTab;
    float scaled = x * TrigLut::kInvTwoPiScale;
    float base_f = std::floor(scaled);
    float frac = scaled - base_f;
    int idx = static_cast<int>((static_cast<int64_t>(base_f) + (TrigLut::kSize / 4)) & TrigLut::kMask);
    float c0 = tab[idx];
    return c0 + frac * (tab[idx + 1] - c0);
}

struct Fp16ActLuts {
    BM_ALIGN64 uint16_t silu[65536];
    BM_ALIGN64 uint16_t sigmoid[65536];

    static inline float fp16_bits_to_f32(uint16_t h) { return bm_fp16_bits_to_f32(h); }
    static inline uint16_t f32_to_fp16_bits(float v) { return bm_f32_to_fp16_bits(v); }

    Fp16ActLuts() {
        for (int i = 0; i < 65536; ++i) {
            const float x = fp16_bits_to_f32(static_cast<uint16_t>(i));
            const float sig = 1.0f / (1.0f + std::exp(-x));
            sigmoid[i] = f32_to_fp16_bits(sig);
            silu[i] = f32_to_fp16_bits(x * sig);
        }
    }
};

BM_ALWAYS_INLINE const Fp16ActLuts& get_fp16_act_luts() {
    static const Fp16ActLuts kLuts;
    return kLuts;
}

} // namespace lumina
#endif
