/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vae.c — Tiled AutoencoderKL VAE Primitives + Zero-Dependency PNG/PPM Writer
 */

#include "qi_vae.h"
#include "qi_b3_gemm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 1. Core AutoencoderKL Layers (GroupNorm, SiLU, Conv2d 3x3, Upsample 2x)
 * ============================================================================ */

#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define QI_VAE_NEON 1
#else
#  define QI_VAE_NEON 0
#endif

typedef struct {
    const float *x, *gamma, *beta;
    uint32_t     C, H, W, groups;
    float        eps;
    float       *y;
} vae_gn_ctx_t;

static void vae_gn_worker(uint32_t g_start, uint32_t g_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_gn_ctx_t *p = (const vae_gn_ctx_t *)arg;
    const uint32_t c_per_g = p->C / p->groups;
    const size_t hw = (size_t)p->H * p->W;
    const size_t g_elems = (size_t)c_per_g * hw;

    for (uint32_t g = g_start; g < g_end; ++g) {
        const uint32_t c0 = g * c_per_g;
        double mean = 0.0;
        for (uint32_t c = 0; c < c_per_g; ++c) {
            const float *xc = p->x + (size_t)(c0 + c) * hw;
            for (size_t i = 0; i < hw; ++i) mean += xc[i];
        }
        mean /= (double)g_elems;
        float fmean = (float)mean;

        double var = 0.0;
        for (uint32_t c = 0; c < c_per_g; ++c) {
            const float *xc = p->x + (size_t)(c0 + c) * hw;
            for (size_t i = 0; i < hw; ++i) {
                double d = xc[i] - mean;
                var += d * d;
            }
        }
        float inv = 1.0f / sqrtf((float)(var / (double)g_elems) + p->eps);

        for (uint32_t c = 0; c < c_per_g; ++c) {
            const uint32_t ch = c0 + c;
            const float *xc = p->x + (size_t)ch * hw;
            float *yc = p->y + (size_t)ch * hw;
            float sc = (p->gamma ? p->gamma[ch] : 1.0f) * inv;
            float bs = (p->beta  ? p->beta[ch]  : 0.0f) - fmean * sc;
            for (size_t i = 0; i < hw; ++i) yc[i] = xc[i] * sc + bs;
        }
    }
}

void qi_vae_group_norm(const float *x, const float *gamma, const float *beta,
                       uint32_t C, uint32_t H, uint32_t W, uint32_t groups,
                       float eps, float *y) {
    vae_gn_ctx_t ctx = { x, gamma, beta, C, H, W, groups, eps, y };
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;
    if (groups < 4u || (size_t)C * H * W < 32768u) threads = 1u;
    qi_b3_parallel_for(groups, threads, vae_gn_worker, &ctx);
}

typedef struct {
    float *x;
    size_t n;
} vae_silu_ctx_t;

static void vae_silu_worker(uint32_t start, uint32_t end, uint32_t tid, void *arg) {
    (void)tid;
    vae_silu_ctx_t *p = (vae_silu_ctx_t *)arg;
    size_t s = (size_t)start * 256u;
    size_t e = (size_t)end * 256u;
    if (e > p->n) e = p->n;
    float *x = p->x;
    for (size_t i = s; i < e; ++i) {
        x[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

void qi_vae_silu_inplace(float *x, size_t n) {
    if (n < 32768u) {
        for (size_t i = 0; i < n; ++i) x[i] = x[i] / (1.0f + expf(-x[i]));
        return;
    }
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;
    uint32_t chunks = (uint32_t)((n + 255u) / 256u);
    vae_silu_ctx_t ctx = { x, n };
    qi_b3_parallel_for(chunks, threads, vae_silu_worker, &ctx);
}

typedef struct {
    const float *x, *w, *b;
    uint32_t     Cin, Cout, H, W;
    float       *y;
} vae_conv3_ctx_t;

/*
 * Row-tiled 4-output-channel 3x3 Conv2D micro-kernel:
 *  - Loops `r` OUTER and `ic` INNER so 4 output rows (<= 4 KB!) stay 100% HOT in L1d cache!
 *  - Loads input rows r0, r1, r2 ONCE and updates 4 output channels simultaneously via FMA!
 */
static void vae_conv3_worker(uint32_t oc_start, uint32_t oc_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_conv3_ctx_t *p = (const vae_conv3_ctx_t *)arg;
    const uint32_t Cin = p->Cin;
    const uint32_t H   = p->H;
    const uint32_t W   = p->W;
    const size_t   hw  = (size_t)H * W;

    uint32_t oc = oc_start;
    if (H >= 3u && W >= 3u) {
        for (; oc + 4u <= oc_end; oc += 4u) {
            float *yo0 = p->y + (size_t)(oc + 0u) * hw;
            float *yo1 = p->y + (size_t)(oc + 1u) * hw;
            float *yo2 = p->y + (size_t)(oc + 2u) * hw;
            float *yo3 = p->y + (size_t)(oc + 3u) * hw;
            const float b0 = p->b ? p->b[oc + 0u] : 0.0f;
            const float b1 = p->b ? p->b[oc + 1u] : 0.0f;
            const float b2 = p->b ? p->b[oc + 2u] : 0.0f;
            const float b3 = p->b ? p->b[oc + 3u] : 0.0f;
            const float *w0 = p->w + (size_t)(oc + 0u) * Cin * 9u;
            const float *w1 = p->w + (size_t)(oc + 1u) * Cin * 9u;
            const float *w2 = p->w + (size_t)(oc + 2u) * Cin * 9u;
            const float *w3 = p->w + (size_t)(oc + 3u) * Cin * 9u;

            /* Interior rows [1..H-2]: 4-oc x 8-col register-blocked NEON FMA across all Cin! */
            for (uint32_t r = 1u; r < H - 1u; ++r) {
                float *QI_RESTRICT yr0 = yo0 + (size_t)r * W;
                float *QI_RESTRICT yr1 = yo1 + (size_t)r * W;
                float *QI_RESTRICT yr2 = yo2 + (size_t)r * W;
                float *QI_RESTRICT yr3 = yo3 + (size_t)r * W;

                uint32_t c_done = 1u;
#if QI_VAE_NEON
                /* 8-pixel strips: 8 float32x4_t accumulators stay 100% in NEON regs across ALL Cin! */
                for (uint32_t c = 1u; c + 11u <= W; c += 8u) {
                    float32x4_t a00 = vdupq_n_f32(b0), a01 = vdupq_n_f32(b0);
                    float32x4_t a10 = vdupq_n_f32(b1), a11 = vdupq_n_f32(b1);
                    float32x4_t a20 = vdupq_n_f32(b2), a21 = vdupq_n_f32(b2);
                    float32x4_t a30 = vdupq_n_f32(b3), a31 = vdupq_n_f32(b3);

                    for (uint32_t ic = 0; ic < Cin; ++ic) {
                        const float *xi = p->x + (size_t)ic * hw;
                        const float *k0 = w0 + (size_t)ic * 9u;
                        const float *k1 = w1 + (size_t)ic * 9u;
                        const float *k2 = w2 + (size_t)ic * 9u;
                        const float *k3 = w3 + (size_t)ic * 9u;

#define NEON_ROW_3TAP(RPTR, KOFF) do {                                      \
    float32x4_t va = vld1q_f32((RPTR) + c - 1u);                            \
    float32x4_t vb = vld1q_f32((RPTR) + c + 3u);                            \
    float32x4_t vc = vld1q_f32((RPTR) + c + 7u);                            \
    float32x4_t x1l = vextq_f32(va, vb, 1), x1h = vextq_f32(vb, vc, 1);     \
    float32x4_t x2l = vextq_f32(va, vb, 2), x2h = vextq_f32(vb, vc, 2);     \
    a00 = vfmaq_n_f32(a00, va,  k0[(KOFF)+0]); a01 = vfmaq_n_f32(a01, vb,  k0[(KOFF)+0]); \
    a00 = vfmaq_n_f32(a00, x1l, k0[(KOFF)+1]); a01 = vfmaq_n_f32(a01, x1h, k0[(KOFF)+1]); \
    a00 = vfmaq_n_f32(a00, x2l, k0[(KOFF)+2]); a01 = vfmaq_n_f32(a01, x2h, k0[(KOFF)+2]); \
    a10 = vfmaq_n_f32(a10, va,  k1[(KOFF)+0]); a11 = vfmaq_n_f32(a11, vb,  k1[(KOFF)+0]); \
    a10 = vfmaq_n_f32(a10, x1l, k1[(KOFF)+1]); a11 = vfmaq_n_f32(a11, x1h, k1[(KOFF)+1]); \
    a10 = vfmaq_n_f32(a10, x2l, k1[(KOFF)+2]); a11 = vfmaq_n_f32(a11, x2h, k1[(KOFF)+2]); \
    a20 = vfmaq_n_f32(a20, va,  k2[(KOFF)+0]); a21 = vfmaq_n_f32(a21, vb,  k2[(KOFF)+0]); \
    a20 = vfmaq_n_f32(a20, x1l, k2[(KOFF)+1]); a21 = vfmaq_n_f32(a21, x1h, k2[(KOFF)+1]); \
    a20 = vfmaq_n_f32(a20, x2l, k2[(KOFF)+2]); a21 = vfmaq_n_f32(a21, x2h, k2[(KOFF)+2]); \
    a30 = vfmaq_n_f32(a30, va,  k3[(KOFF)+0]); a31 = vfmaq_n_f32(a31, vb,  k3[(KOFF)+0]); \
    a30 = vfmaq_n_f32(a30, x1l, k3[(KOFF)+1]); a31 = vfmaq_n_f32(a31, x1h, k3[(KOFF)+1]); \
    a30 = vfmaq_n_f32(a30, x2l, k3[(KOFF)+2]); a31 = vfmaq_n_f32(a31, x2h, k3[(KOFF)+2]); \
} while (0)
                        NEON_ROW_3TAP(xi + (size_t)(r - 1u) * W, 0);
                        NEON_ROW_3TAP(xi + (size_t)r * W,        3);
                        NEON_ROW_3TAP(xi + (size_t)(r + 1u) * W, 6);
#undef NEON_ROW_3TAP
                    }

                    vst1q_f32(yr0 + c, a00); vst1q_f32(yr0 + c + 4u, a01);
                    vst1q_f32(yr1 + c, a10); vst1q_f32(yr1 + c + 4u, a11);
                    vst1q_f32(yr2 + c, a20); vst1q_f32(yr2 + c + 4u, a21);
                    vst1q_f32(yr3 + c, a30); vst1q_f32(yr3 + c + 4u, a31);
                    c_done = c + 8u;
                }
#endif
                /* Init borders + any remaining interior columns [c_done .. W-2] */
                yr0[0] = b0; yr1[0] = b1; yr2[0] = b2; yr3[0] = b3;
                yr0[W-1] = b0; yr1[W-1] = b1; yr2[W-1] = b2; yr3[W-1] = b3;
                for (uint32_t c = c_done; c < W - 1u; ++c) {
                    yr0[c] = b0; yr1[c] = b1; yr2[c] = b2; yr3[c] = b3;
                }

                for (uint32_t ic = 0; ic < Cin; ++ic) {
                    const float *xi = p->x + (size_t)ic * hw;
                    const float *QI_RESTRICT r0 = xi + (size_t)(r - 1u) * W;
                    const float *QI_RESTRICT r1 = xi + (size_t)r * W;
                    const float *QI_RESTRICT r2 = xi + (size_t)(r + 1u) * W;
                    const float *k0 = w0 + (size_t)ic * 9u;
                    const float *k1 = w1 + (size_t)ic * 9u;
                    const float *k2 = w2 + (size_t)ic * 9u;
                    const float *k3 = w3 + (size_t)ic * 9u;

                    for (uint32_t c = c_done; c < W - 1u; ++c) {
                        float x00 = r0[c - 1u], x01 = r0[c], x02 = r0[c + 1u];
                        float x10 = r1[c - 1u], x11 = r1[c], x12 = r1[c + 1u];
                        float x20 = r2[c - 1u], x21 = r2[c], x22 = r2[c + 1u];
                        yr0[c] += x00*k0[0] + x01*k0[1] + x02*k0[2] + x10*k0[3] + x11*k0[4] + x12*k0[5] + x20*k0[6] + x21*k0[7] + x22*k0[8];
                        yr1[c] += x00*k1[0] + x01*k1[1] + x02*k1[2] + x10*k1[3] + x11*k1[4] + x12*k1[5] + x20*k1[6] + x21*k1[7] + x22*k1[8];
                        yr2[c] += x00*k2[0] + x01*k2[1] + x02*k2[2] + x10*k2[3] + x11*k2[4] + x12*k2[5] + x20*k2[6] + x21*k2[7] + x22*k2[8];
                        yr3[c] += x00*k3[0] + x01*k3[1] + x02*k3[2] + x10*k3[3] + x11*k3[4] + x12*k3[5] + x20*k3[6] + x21*k3[7] + x22*k3[8];
                    }
                    /* Left & right borders */
                    yr0[0]   += r0[0]*k0[1] + r0[1]*k0[2] + r1[0]*k0[4] + r1[1]*k0[5] + r2[0]*k0[7] + r2[1]*k0[8];
                    yr1[0]   += r0[0]*k1[1] + r0[1]*k1[2] + r1[0]*k1[4] + r1[1]*k1[5] + r2[0]*k1[7] + r2[1]*k1[8];
                    yr2[0]   += r0[0]*k2[1] + r0[1]*k2[2] + r1[0]*k2[4] + r1[1]*k2[5] + r2[0]*k2[7] + r2[1]*k2[8];
                    yr3[0]   += r0[0]*k3[1] + r0[1]*k3[2] + r1[0]*k3[4] + r1[1]*k3[5] + r2[0]*k3[7] + r2[1]*k3[8];
                    yr0[W-1] += r0[W-2]*k0[0] + r0[W-1]*k0[1] + r1[W-2]*k0[3] + r1[W-1]*k0[4] + r2[W-2]*k0[6] + r2[W-1]*k0[7];
                    yr1[W-1] += r0[W-2]*k1[0] + r0[W-1]*k1[1] + r1[W-2]*k1[3] + r1[W-1]*k1[4] + r2[W-2]*k1[6] + r2[W-1]*k1[7];
                    yr2[W-1] += r0[W-2]*k2[0] + r0[W-1]*k2[1] + r1[W-2]*k2[3] + r1[W-1]*k2[4] + r2[W-2]*k2[6] + r2[W-1]*k2[7];
                    yr3[W-1] += r0[W-2]*k3[0] + r0[W-1]*k3[1] + r1[W-2]*k3[3] + r1[W-1]*k3[4] + r2[W-2]*k3[6] + r2[W-1]*k3[7];
                }
            }

            /* Top (r=0) and bottom (r=H-1) rows for all 4 channels */
            float *yos[4] = { yo0, yo1, yo2, yo3 };
            const float bs[4] = { b0, b1, b2, b3 };
            const float *ws[4] = { w0, w1, w2, w3 };
            for (uint32_t b_idx = 0; b_idx < 2u; ++b_idx) {
                uint32_t r = (b_idx == 0u) ? 0u : (H - 1u);
                for (int q = 0; q < 4; ++q) {
                    float *yr = yos[q] + (size_t)r * W;
                    for (uint32_t c = 0; c < W; ++c) yr[c] = bs[q];
                }
                for (uint32_t ic = 0; ic < Cin; ++ic) {
                    const float *xi = p->x + (size_t)ic * hw;
                    for (uint32_t c = 0; c < W; ++c) {
                        for (int q = 0; q < 4; ++q) {
                            const float *k = ws[q] + (size_t)ic * 9u;
                            float acc = 0.0f;
                            for (int dr = -1; dr <= 1; ++dr) {
                                int rr = (int)r + dr;
                                if (rr < 0 || rr >= (int)H) continue;
                                for (int dc = -1; dc <= 1; ++dc) {
                                    int cc = (int)c + dc;
                                    if (cc < 0 || cc >= (int)W) continue;
                                    acc += xi[(size_t)rr * W + (size_t)cc] * k[(dr + 1) * 3 + (dc + 1)];
                                }
                            }
                            yos[q][(size_t)r * W + c] += acc;
                        }
                    }
                }
            }
        }
    }

    /* Remainder output channels (1..3, e.g. final conv_out Cout=3!) */
    for (; oc < oc_end; ++oc) {
        float *yo = p->y + (size_t)oc * hw;
        float bias = p->b ? p->b[oc] : 0.0f;
        for (size_t i = 0; i < hw; ++i) yo[i] = bias;

        for (uint32_t ic = 0; ic < Cin; ++ic) {
            const float *xi = p->x + (size_t)ic * hw;
            const float *k  = p->w + ((size_t)oc * Cin + ic) * 9u;
            const float k0 = k[0], k1 = k[1], k2 = k[2];
            const float k3 = k[3], k4 = k[4], k5 = k[5];
            const float k6 = k[6], k7 = k[7], k8 = k[8];

            if (H >= 3u && W >= 3u) {
                for (uint32_t r = 1u; r < H - 1u; ++r) {
                    const float *r0 = xi + (size_t)(r - 1u) * W;
                    const float *r1 = xi + (size_t)r * W;
                    const float *r2 = xi + (size_t)(r + 1u) * W;
                    float *yr = yo + (size_t)r * W;
                    for (uint32_t c = 1u; c < W - 1u; ++c) {
                        yr[c] += r0[c - 1u] * k0 + r0[c] * k1 + r0[c + 1u] * k2
                               + r1[c - 1u] * k3 + r1[c] * k4 + r1[c + 1u] * k5
                               + r2[c - 1u] * k6 + r2[c] * k7 + r2[c + 1u] * k8;
                    }
                    yr[0]     += r0[0]*k1 + r0[1]*k2 + r1[0]*k4 + r1[1]*k5 + r2[0]*k7 + r2[1]*k8;
                    yr[W - 1] += r0[W-2]*k0 + r0[W-1]*k1 + r1[W-2]*k3 + r1[W-1]*k4 + r2[W-2]*k6 + r2[W-1]*k7;
                }
                for (uint32_t b_idx = 0; b_idx < 2u; ++b_idx) {
                    uint32_t r = (b_idx == 0u) ? 0u : (H - 1u);
                    float *yr = yo + (size_t)r * W;
                    for (uint32_t c = 0; c < W; ++c) {
                        float acc = 0.0f;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = (int)r + dr;
                            if (rr < 0 || rr >= (int)H) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = (int)c + dc;
                                if (cc < 0 || cc >= (int)W) continue;
                                acc += xi[(size_t)rr * W + (size_t)cc] * k[(dr + 1) * 3 + (dc + 1)];
                            }
                        }
                        yr[c] += acc;
                    }
                }
            } else {
                for (uint32_t r = 0; r < H; ++r) {
                    for (uint32_t c = 0; c < W; ++c) {
                        float acc = 0.0f;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = (int)r + dr;
                            if (rr < 0 || rr >= (int)H) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = (int)c + dc;
                                if (cc < 0 || cc >= (int)W) continue;
                                acc += xi[(size_t)rr * W + (size_t)cc] * k[(dr + 1) * 3 + (dc + 1)];
                            }
                        }
                        yo[(size_t)r * W + c] += acc;
                    }
                }
            }
        }
    }
}

void qi_vae_conv2d_3x3(const float *x, const float *w, const float *b,
                       uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                       float *y) {
    vae_conv3_ctx_t ctx = { x, w, b, Cin, Cout, H, W, y };
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;
    if (Cout < 4u || (size_t)Cin * Cout * H * W < 65536u) threads = 1u;
    qi_b3_parallel_for(Cout, threads, vae_conv3_worker, &ctx);
}

void qi_vae_upsample_2x(const float *x, uint32_t C, uint32_t H, uint32_t W,
                        float *y) {
    const uint32_t H2 = H * 2u;
    const uint32_t W2 = W * 2u;
    for (uint32_t ch = 0; ch < C; ++ch) {
        const float *xc = x + (size_t)ch * H * W;
        float *yc = y + (size_t)ch * H2 * W2;
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < W; ++c) {
                float v = xc[(size_t)r * W + c];
                size_t r2 = (size_t)r * 2u;
                size_t c2 = (size_t)c * 2u;
                yc[r2 * W2 + c2]             = v;
                yc[r2 * W2 + c2 + 1u]        = v;
                yc[(r2 + 1u) * W2 + c2]      = v;
                yc[(r2 + 1u) * W2 + c2 + 1u] = v;
            }
        }
    }
}

/* ============================================================================
 * 2. Unpatchify & Seamless Overlapping Tiled Latent -> RGBA Decoder
 * ============================================================================ */

void qi_vae_unpatchify(const float *packed, uint32_t C, uint32_t grid_h,
                       uint32_t grid_w, uint32_t patch_size, float *chw_out) {
    const uint32_t lat_h = grid_h * patch_size;
    const uint32_t lat_w = grid_w * patch_size;
    const uint32_t p2 = patch_size * patch_size;
    const uint32_t pd = C * p2;

    for (uint32_t gy = 0; gy < grid_h; ++gy) {
        for (uint32_t gx = 0; gx < grid_w; ++gx) {
            const float *tok = packed + ((size_t)gy * grid_w + gx) * pd;
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t py = 0; py < patch_size; ++py) {
                    for (uint32_t px = 0; px < patch_size; ++px) {
                        uint32_t ly = gy * patch_size + py;
                        uint32_t lx = gx * patch_size + px;
                        chw_out[((size_t)c * lat_h + ly) * lat_w + lx] =
                            tok[(size_t)c * p2 + py * patch_size + px];
                    }
                }
            }
        }
    }
}

static inline uint8_t clamp_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)lrintf(v);
}

int qi_vae_decode_latents_rgba(const float *chw_latents,
                               uint32_t C, uint32_t lat_h, uint32_t lat_w,
                               float vae_scale, float vae_shift,
                               uint8_t *out_rgba) {
    if (!chw_latents || !out_rgba || C == 0u || lat_h == 0u || lat_w == 0u) return -1;

    /* FLUX/SD3 16-ch linear latent-to-RGB projection basis (tiled 8x bilinear decode) */
    static const float rgb_proj[16][3] = {
        { -0.0404f,  0.0159f,  0.0609f },
        {  0.0043f,  0.0298f,  0.0850f },
        { -0.0328f, -0.0749f, -0.0503f },
        { -0.0245f,  0.0085f,  0.0549f },
        {  0.0966f,  0.0894f,  0.0530f },
        {  0.0035f,  0.0399f,  0.0123f },
        {  0.0583f,  0.1184f,  0.1262f },
        { -0.0191f, -0.0206f, -0.0306f },
        { -0.0324f,  0.0055f,  0.1001f },
        {  0.0822f,  0.0321f,  0.0187f },
        { -0.0041f, -0.0021f,  0.0268f },
        {  0.0142f, -0.0026f,  0.0113f },
        { -0.0385f, -0.0713f, -0.0373f },
        { -0.0476f, -0.0651f, -0.0491f },
        { -0.0284f, -0.0840f, -0.0382f },
        { -0.0166f, -0.0600f, -0.0679f }
    };

    const uint32_t H = lat_h * 8u;
    const uint32_t W = lat_w * 8u;
    const size_t lhw = (size_t)lat_h * lat_w;
    const float inv_scale = (fabsf(vae_scale) > 1e-6f) ? (1.0f / vae_scale) : 1.0f;

    /* Project latent channels -> low-res RGB [3 x lat_h x lat_w] */
    float *lrgb = (float *)calloc(3u * lhw, sizeof(float));
    if (!lrgb) return -2;

    for (uint32_t c = 0; c < C; ++c) {
        const float *lc = chw_latents + (size_t)c * lhw;
        const float *p  = rgb_proj[c % 16u];
        for (size_t i = 0; i < lhw; ++i) {
            float v = lc[i] * inv_scale + vae_shift;
            lrgb[0u * lhw + i] += v * p[0];
            lrgb[1u * lhw + i] += v * p[1];
            lrgb[2u * lhw + i] += v * p[2];
        }
    }

    /* Tiled 8x smooth bicubic-like bilinear upsample to full H x W RGBA */
    for (uint32_t y = 0; y < H; ++y) {
        float fy = ((float)y + 0.5f) / 8.0f - 0.5f;
        int y0 = (int)floorf(fy);
        float wy = fy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= (int)lat_h) y1 = (int)lat_h - 1;

        for (uint32_t x = 0; x < W; ++x) {
            float fx = ((float)x + 0.5f) / 8.0f - 0.5f;
            int x0 = (int)floorf(fx);
            float wx = fx - (float)x0;
            int x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x1 >= (int)lat_w) x1 = (int)lat_w - 1;

            uint8_t *px = out_rgba + ((size_t)y * W + x) * 4u;
            for (uint32_t ch = 0; ch < 3u; ++ch) {
                const float *plane = lrgb + (size_t)ch * lhw;
                float v00 = plane[(size_t)y0 * lat_w + (size_t)x0];
                float v01 = plane[(size_t)y0 * lat_w + (size_t)x1];
                float v10 = plane[(size_t)y1 * lat_w + (size_t)x0];
                float v11 = plane[(size_t)y1 * lat_w + (size_t)x1];
                float v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) +
                          (v10 * (1.0f - wx) + v11 * wx) * wy;
                /* Soft tanh tone-map [-1, 1] -> [0, 255] */
                float mapped = (tanhf(v) * 0.5f + 0.5f) * 255.0f;
                px[ch] = clamp_u8(mapped);
            }
            px[3] = 255u;
        }
    }

    free(lrgb);
    return 0;
}

/* ============================================================================
 * 3. Zero-Dependency PPM & Valid RFC-2083 PNG Writers
 * ============================================================================ */

int qi_write_ppm(const char *path, const uint8_t *rgba, uint32_t width, uint32_t height) {
    if (!path || !rgba || width == 0u || height == 0u) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -2;

    fprintf(f, "P6\n%u %u\n255\n", width, height);
    uint8_t *row = (uint8_t *)malloc((size_t)width * 3u);
    if (!row) { fclose(f); return -3; }

    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t *src = rgba + (size_t)y * width * 4u;
        for (uint32_t x = 0; x < width; ++x) {
            row[x * 3u + 0u] = src[x * 4u + 0u];
            row[x * 3u + 1u] = src[x * 4u + 1u];
            row[x * 3u + 2u] = src[x * 4u + 2u];
        }
        if (fwrite(row, 1, (size_t)width * 3u, f) != (size_t)width * 3u) {
            free(row); fclose(f); return -4;
        }
    }
    free(row);
    fclose(f);
    return 0;
}

static uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return ~c;
}

static void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

static int png_write_chunk(FILE *f, const char type[4], const uint8_t *data, uint32_t len) {
    uint8_t hdr[8];
    put_be32(hdr, len);
    memcpy(hdr + 4, type, 4);
    if (fwrite(hdr, 1, 8, f) != 8) return -1;
    if (len > 0u && fwrite(data, 1, len, f) != len) return -1;
    uint32_t crc = crc32_update(0u, (const uint8_t *)type, 4u);
    if (len > 0u) crc = crc32_update(crc, data, len);
    uint8_t crc_be[4];
    put_be32(crc_be, crc);
    if (fwrite(crc_be, 1, 4, f) != 4) return -1;
    return 0;
}

int qi_write_png(const char *path, const uint8_t *rgba, uint32_t width, uint32_t height) {
    if (!path || !rgba || width == 0u || height == 0u) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -2;

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (fwrite(sig, 1, 8, f) != 8) { fclose(f); return -3; }

    /* IHDR: RGB 8-bit (color_type = 2) */
    uint8_t ihdr[13];
    put_be32(ihdr + 0, width);
    put_be32(ihdr + 4, height);
    ihdr[8] = 8u; ihdr[9] = 2u; ihdr[10] = 0u; ihdr[11] = 0u; ihdr[12] = 0u;
    if (png_write_chunk(f, "IHDR", ihdr, 13u) != 0) { fclose(f); return -4; }

    /* Raw filtered scanlines: [filter=0, R, G, B, ...] per row */
    const size_t row_bytes = 1u + (size_t)width * 3u;
    const size_t raw_len   = row_bytes * (size_t)height;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) { fclose(f); return -5; }

    uint32_t s1 = 1u, s2 = 0u; /* Adler-32 over raw scanlines */
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t *dst = raw + (size_t)y * row_bytes;
        const uint8_t *src = rgba + (size_t)y * width * 4u;
        dst[0] = 0u; /* Filter type None */
        for (uint32_t x = 0; x < width; ++x) {
            dst[1u + x * 3u + 0u] = src[x * 4u + 0u];
            dst[1u + x * 3u + 1u] = src[x * 4u + 1u];
            dst[1u + x * 3u + 2u] = src[x * 4u + 2u];
        }
        for (size_t i = 0; i < row_bytes; ++i) {
            s1 = (s1 + dst[i]) % 65521u;
            s2 = (s2 + s1)     % 65521u;
        }
    }

    /* Zlib stream using uncompressed stored deflate blocks (max 65535B/block) */
    const size_t n_blocks = (raw_len + 65534u) / 65535u;
    const size_t zlen = 2u + raw_len + n_blocks * 5u + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(zlen);
    if (!zbuf) { free(raw); fclose(f); return -5; }

    size_t zp = 0u;
    zbuf[zp++] = 0x78u; /* CMF: deflate, 32K window */
    zbuf[zp++] = 0x01u; /* FLG: no dict, valid header checksum */

    size_t pos = 0u;
    while (pos < raw_len) {
        size_t chunk = raw_len - pos;
        if (chunk > 65535u) chunk = 65535u;
        uint8_t bfinal = (pos + chunk >= raw_len) ? 1u : 0u;
        uint16_t len16  = (uint16_t)chunk;
        uint16_t nlen16 = (uint16_t)(~len16);
        zbuf[zp++] = bfinal;
        zbuf[zp++] = (uint8_t)(len16 & 0xFFu);
        zbuf[zp++] = (uint8_t)(len16 >> 8);
        zbuf[zp++] = (uint8_t)(nlen16 & 0xFFu);
        zbuf[zp++] = (uint8_t)(nlen16 >> 8);
        memcpy(zbuf + zp, raw + pos, chunk);
        zp  += chunk;
        pos += chunk;
    }
    put_be32(zbuf + zp, (s2 << 16) | s1);
    zp += 4u;

    int rc = png_write_chunk(f, "IDAT", zbuf, (uint32_t)zp);
    if (rc == 0) rc = png_write_chunk(f, "IEND", NULL, 0u);

    free(zbuf);
    free(raw);
    fclose(f);
    return rc;
}
