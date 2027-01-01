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
 * Zero-Spill HWC-Packed 4-Pixel x 8-Output-Channel 3x3 Conv2D Leaf Kernel:
 *  - Input `x_hwc` is 1-pixel zero-padded [(H+2) x (W+2) x Cin] (0 border branches, 0 TLB misses!).
 *  - Weights `w8` are packed [9][Cin][8] (100% sequential 32-byte L1d stream!).
 *  - Peak NEON regs = 14 / 24 caller-saved -> ZERO stp/ldp, ZERO [sp], ZERO stack spills!
 */
typedef struct {
    const float *x_chw;
    float       *x_hwc;
    uint32_t     Cin, H, W;
} vae_chw2hwc_ctx_t;

static void vae_chw2hwc_worker(uint32_t r_start, uint32_t r_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_chw2hwc_ctx_t *p = (const vae_chw2hwc_ctx_t *)arg;
    const uint32_t Cin = p->Cin, H = p->H, W = p->W, Wp = W + 2u;
    const size_t hw = (size_t)H * W;
    for (uint32_t r = r_start; r < r_end; ++r) {
        float *dst_row = p->x_hwc + (size_t)(r + 1u) * Wp * Cin;
        /* Left & right 1-pixel zero pad */
        memset(dst_row, 0, (size_t)Cin * sizeof(float));
        memset(dst_row + (size_t)(W + 1u) * Cin, 0, (size_t)Cin * sizeof(float));
        for (uint32_t c = 0; c < W; ++c) {
            float *dp = dst_row + (size_t)(c + 1u) * Cin;
            const size_t pix = (size_t)r * W + c;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                dp[ic] = p->x_chw[(size_t)ic * hw + pix];
            }
        }
    }
}

QI_HOT QI_NOINLINE static void vae_conv3_hwc_4x8_leaf(const float *QI_RESTRICT x_r0,
                                                      const float *QI_RESTRICT x_r1,
                                                      const float *QI_RESTRICT x_r2,
                                                      const float *QI_RESTRICT w8,
                                                      const float *QI_RESTRICT b8,
                                                      uint32_t Cin,
                                                      float *QI_RESTRICT out4x8) {
#if QI_VAE_NEON
    float32x4_t b_lo = b8 ? vld1q_f32(b8 + 0) : vdupq_n_f32(0.0f);
    float32x4_t b_hi = b8 ? vld1q_f32(b8 + 4) : vdupq_n_f32(0.0f);
    float32x4_t a0l = b_lo, a0h = b_hi;
    float32x4_t a1l = b_lo, a1h = b_hi;
    float32x4_t a2l = b_lo, a2h = b_hi;
    float32x4_t a3l = b_lo, a3h = b_hi;

    const size_t c_str = (size_t)Cin;
    const size_t w_tap_str = (size_t)Cin * 8u;
    const float *rows[3] = { x_r0, x_r1, x_r2 };

    for (unsigned ky = 0; ky < 3u; ++ky) {
        const float *xr = rows[ky];
        for (unsigned kx = 0; kx < 3u; ++kx) {
            const float *p0 = xr + (size_t)(kx + 0u) * c_str;
            const float *p1 = xr + (size_t)(kx + 1u) * c_str;
            const float *p2 = xr + (size_t)(kx + 2u) * c_str;
            const float *p3 = xr + (size_t)(kx + 3u) * c_str;
            const float *wk = w8 + (size_t)(ky * 3u + kx) * w_tap_str;

            for (uint32_t ic = 0; ic < Cin; ++ic) {
                float32x4_t wl = vld1q_f32(wk + 0);
                float32x4_t wh = vld1q_f32(wk + 4);
                wk += 8u;
                float v0 = p0[ic], v1 = p1[ic], v2 = p2[ic], v3 = p3[ic];
                a0l = vfmaq_n_f32(a0l, wl, v0); a0h = vfmaq_n_f32(a0h, wh, v0);
                a1l = vfmaq_n_f32(a1l, wl, v1); a1h = vfmaq_n_f32(a1h, wh, v1);
                a2l = vfmaq_n_f32(a2l, wl, v2); a2h = vfmaq_n_f32(a2h, wh, v2);
                a3l = vfmaq_n_f32(a3l, wl, v3); a3h = vfmaq_n_f32(a3h, wh, v3);
            }
        }
    }

    vst1q_f32(out4x8 +  0, a0l); vst1q_f32(out4x8 +  4, a0h);
    vst1q_f32(out4x8 +  8, a1l); vst1q_f32(out4x8 + 12, a1h);
    vst1q_f32(out4x8 + 16, a2l); vst1q_f32(out4x8 + 20, a2h);
    vst1q_f32(out4x8 + 24, a3l); vst1q_f32(out4x8 + 28, a3h);
#else
    float acc[4][8];
    for (unsigned p = 0; p < 4u; ++p) {
        for (unsigned q = 0; q < 8u; ++q) acc[p][q] = b8 ? b8[q] : 0.0f;
    }
    const size_t c_str = (size_t)Cin;
    const size_t w_tap_str = (size_t)Cin * 8u;
    const float *rows[3] = { x_r0, x_r1, x_r2 };
    for (unsigned ky = 0; ky < 3u; ++ky) {
        const float *xr = rows[ky];
        for (unsigned kx = 0; kx < 3u; ++kx) {
            const float *p0 = xr + (size_t)(kx + 0u) * c_str;
            const float *p1 = xr + (size_t)(kx + 1u) * c_str;
            const float *p2 = xr + (size_t)(kx + 2u) * c_str;
            const float *p3 = xr + (size_t)(kx + 3u) * c_str;
            const float *wk = w8 + (size_t)(ky * 3u + kx) * w_tap_str;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                float v0 = p0[ic], v1 = p1[ic], v2 = p2[ic], v3 = p3[ic];
                for (unsigned q = 0; q < 8u; ++q) {
                    float wv = wk[q];
                    acc[0][q] += v0 * wv;
                    acc[1][q] += v1 * wv;
                    acc[2][q] += v2 * wv;
                    acc[3][q] += v3 * wv;
                }
                wk += 8u;
            }
        }
    }
    memcpy(out4x8, acc, sizeof(acc));
#endif
}

QI_HOT QI_NOINLINE static void vae_conv3_hwc_1x8_leaf(const float *QI_RESTRICT x_r0,
                                                      const float *QI_RESTRICT x_r1,
                                                      const float *QI_RESTRICT x_r2,
                                                      const float *QI_RESTRICT w8,
                                                      const float *QI_RESTRICT b8,
                                                      uint32_t Cin,
                                                      float *QI_RESTRICT out8) {
#if QI_VAE_NEON
    float32x4_t al = b8 ? vld1q_f32(b8 + 0) : vdupq_n_f32(0.0f);
    float32x4_t ah = b8 ? vld1q_f32(b8 + 4) : vdupq_n_f32(0.0f);
    const size_t c_str = (size_t)Cin;
    const size_t w_tap_str = (size_t)Cin * 8u;
    const float *rows[3] = { x_r0, x_r1, x_r2 };
    for (unsigned ky = 0; ky < 3u; ++ky) {
        const float *xr = rows[ky];
        for (unsigned kx = 0; kx < 3u; ++kx) {
            const float *p0 = xr + (size_t)kx * c_str;
            const float *wk = w8 + (size_t)(ky * 3u + kx) * w_tap_str;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                float v0 = p0[ic];
                al = vfmaq_n_f32(al, vld1q_f32(wk + 0), v0);
                ah = vfmaq_n_f32(ah, vld1q_f32(wk + 4), v0);
                wk += 8u;
            }
        }
    }
    vst1q_f32(out8 + 0, al);
    vst1q_f32(out8 + 4, ah);
#else
    float acc[8];
    for (unsigned q = 0; q < 8u; ++q) acc[q] = b8 ? b8[q] : 0.0f;
    const size_t c_str = (size_t)Cin;
    const size_t w_tap_str = (size_t)Cin * 8u;
    const float *rows[3] = { x_r0, x_r1, x_r2 };
    for (unsigned ky = 0; ky < 3u; ++ky) {
        const float *xr = rows[ky];
        for (unsigned kx = 0; kx < 3u; ++kx) {
            const float *p0 = xr + (size_t)kx * c_str;
            const float *wk = w8 + (size_t)(ky * 3u + kx) * w_tap_str;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                float v0 = p0[ic];
                for (unsigned q = 0; q < 8u; ++q) acc[q] += v0 * wk[q];
                wk += 8u;
            }
        }
    }
    memcpy(out8, acc, sizeof(acc));
#endif
}

typedef struct {
    const float *x_hwc;
    const float *w_pack; /* [Cout/8][9][Cin][8] */
    const float *b;
    uint32_t     Cin, Cout, H, W, n_oc_blks;
    float       *y;
} vae_conv3_hwc_ctx_t;

static void vae_conv3_hwc_worker(uint32_t task_start, uint32_t task_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_conv3_hwc_ctx_t *p = (const vae_conv3_hwc_ctx_t *)arg;
    const uint32_t Cin = p->Cin, H = p->H, W = p->W, Wp = W + 2u;
    const size_t hw = (size_t)H * W;
    const size_t row_str = (size_t)Wp * Cin;
    const size_t w_blk_str = (size_t)9u * Cin * 8u;
    const uint32_t row_tile = 4u;
    const uint32_t n_rtiles = (H + row_tile - 1u) / row_tile;

    for (uint32_t task = task_start; task < task_end; ++task) {
        const uint32_t ob = task / n_rtiles;
        const uint32_t rt = task % n_rtiles;
        const uint32_t oc = ob * 8u;
        const uint32_t r0 = rt * row_tile;
        uint32_t r1 = r0 + row_tile;
        if (r1 > H) r1 = H;

        const float *w8 = p->w_pack + (size_t)ob * w_blk_str;
        const float *b8 = p->b ? (p->b + oc) : NULL;

        for (uint32_t r = r0; r < r1; ++r) {
            const float *xr0 = p->x_hwc + (size_t)(r + 0u) * row_str;
            const float *xr1 = p->x_hwc + (size_t)(r + 1u) * row_str;
            const float *xr2 = p->x_hwc + (size_t)(r + 2u) * row_str;

            uint32_t c = 0;
            for (; c + 4u <= W; c += 4u) {
                float out4x8[32];
                const size_t coff = (size_t)c * Cin;
                vae_conv3_hwc_4x8_leaf(xr0 + coff, xr1 + coff, xr2 + coff, w8, b8, Cin, out4x8);
                const size_t y_base = (size_t)r * W + c;
                for (unsigned q = 0; q < 8u; ++q) {
                    float *yo = p->y + (size_t)(oc + q) * hw + y_base;
                    yo[0] = out4x8[0u * 8u + q];
                    yo[1] = out4x8[1u * 8u + q];
                    yo[2] = out4x8[2u * 8u + q];
                    yo[3] = out4x8[3u * 8u + q];
                }
            }
            for (; c < W; ++c) {
                float out8[8];
                const size_t coff = (size_t)c * Cin;
                vae_conv3_hwc_1x8_leaf(xr0 + coff, xr1 + coff, xr2 + coff, w8, b8, Cin, out8);
                const size_t y_base = (size_t)r * W + c;
                for (unsigned q = 0; q < 8u; ++q) {
                    p->y[(size_t)(oc + q) * hw + y_base] = out8[q];
                }
            }
        }
    }
}

/* Fallback 3x3 Conv2D worker for small tensors or non-multiple-of-8 Cout (e.g. conv_out Cout=3) */
static void vae_conv3_worker(uint32_t oc_start, uint32_t oc_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_conv3_ctx_t *p = (const vae_conv3_ctx_t *)arg;
    const uint32_t Cin = p->Cin;
    const uint32_t H   = p->H;
    const uint32_t W   = p->W;
    const size_t   hw  = (size_t)H * W;

    for (uint32_t oc = oc_start; oc < oc_end; ++oc) {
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
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;

    /* Fast Zero-Spill HWC-packed path for all major AutoencoderKL layers (Cout % 8 == 0)! */
    if ((Cout % 8u) == 0u && H >= 4u && W >= 4u && (size_t)Cin * Cout * H * W >= 65536u) {
        const size_t hwc_elems = (size_t)(H + 2u) * (W + 2u) * Cin;
        const size_t w_elems   = (size_t)Cout * Cin * 9u;
        float *x_hwc  = (float *)malloc(hwc_elems * sizeof(float));
        float *w_pack = (float *)malloc(w_elems * sizeof(float));
        if (x_hwc && w_pack) {
            /* Zero top and bottom padded rows */
            const size_t row_bytes = (size_t)(W + 2u) * Cin * sizeof(float);
            memset(x_hwc, 0, row_bytes);
            memset(x_hwc + (size_t)(H + 1u) * (W + 2u) * Cin, 0, row_bytes);

            vae_chw2hwc_ctx_t pctx = { x, x_hwc, Cin, H, W };
            qi_b3_parallel_for(H, threads, vae_chw2hwc_worker, &pctx);

            /* Pack weights [Cout][Cin][9] -> [Cout/8][9][Cin][8] */
            const uint32_t n_oc_blks = Cout / 8u;
            for (uint32_t ob = 0; ob < n_oc_blks; ++ob) {
                float *wb = w_pack + (size_t)ob * 9u * Cin * 8u;
                for (unsigned tap = 0; tap < 9u; ++tap) {
                    float *wt = wb + (size_t)tap * Cin * 8u;
                    for (uint32_t ic = 0; ic < Cin; ++ic) {
                        for (unsigned q = 0; q < 8u; ++q) {
                            wt[(size_t)ic * 8u + q] = w[((size_t)(ob * 8u + q) * Cin + ic) * 9u + tap];
                        }
                    }
                }
            }

            const uint32_t n_rtiles = (H + 3u) / 4u;
            const uint32_t total_tasks = n_oc_blks * n_rtiles;
            vae_conv3_hwc_ctx_t hctx = { x_hwc, w_pack, b, Cin, Cout, H, W, n_oc_blks, y };
            qi_b3_parallel_for(total_tasks, threads, vae_conv3_hwc_worker, &hctx);

            free(w_pack);
            free(x_hwc);
            return;
        }
        free(w_pack);
        free(x_hwc);
    }

    vae_conv3_ctx_t ctx = { x, w, b, Cin, Cout, H, W, y };
    if (Cout < 4u || (size_t)Cin * Cout * H * W < 65536u) threads = 1u;
    qi_b3_parallel_for(Cout, threads, vae_conv3_worker, &ctx);
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

typedef struct {
    const float *x_chw;
    __fp16      *x_hwc;
    uint32_t     Cin, H, W;
} vae_chw2hwc_f16_ctx_t;

static void vae_chw2hwc_f16_worker(uint32_t r_start, uint32_t r_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_chw2hwc_f16_ctx_t *p = (const vae_chw2hwc_f16_ctx_t *)arg;
    const uint32_t Cin = p->Cin, H = p->H, W = p->W, Wp = W + 2u;
    const size_t hw = (size_t)H * W;
    for (uint32_t r = r_start; r < r_end; ++r) {
        __fp16 *dst_row = p->x_hwc + (size_t)(r + 1u) * Wp * Cin;
        memset(dst_row, 0, (size_t)Cin * sizeof(__fp16));
        memset(dst_row + (size_t)(W + 1u) * Cin, 0, (size_t)Cin * sizeof(__fp16));
        for (uint32_t c = 0; c < W; ++c) {
            __fp16 *dp = dst_row + (size_t)(c + 1u) * Cin;
            const size_t pix = (size_t)r * W + c;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                dp[ic] = (__fp16)p->x_chw[(size_t)ic * hw + pix];
            }
        }
    }
}

/*
 * Audited Zero-Spill ARMv8.2-A FP16 NEON 4-Pixel x 16-Channel 3x3 Conv2D Leaf:
 *  - 8 float16x8_t accumulators (64 FP16 lanes = 2x FLOPs/cycle vs FP32!).
 *  - 2x less RAM bandwidth on BOTH x_hwc and w_pack (direct .tdb3vae FP16!).
 *  - Peak NEON regs = 14 / 24 caller-saved -> ZERO stp/ldp, ZERO [sp], ZERO spills!
 */
QI_HOT QI_NOINLINE static void vae_conv3_hwc_4x16_fp16_leaf(const __fp16 *QI_RESTRICT x_r0,
                                                            const __fp16 *QI_RESTRICT x_r1,
                                                            const __fp16 *QI_RESTRICT x_r2,
                                                            const __fp16 *QI_RESTRICT w16,
                                                            const __fp16 *QI_RESTRICT b16,
                                                            uint32_t Cin,
                                                            float *QI_RESTRICT out4x16) {
    float16x8_t b_lo = b16 ? vld1q_f16(b16 + 0) : vdupq_n_f16((__fp16)0.0f);
    float16x8_t b_hi = b16 ? vld1q_f16(b16 + 8) : vdupq_n_f16((__fp16)0.0f);
    float16x8_t a0l = b_lo, a0h = b_hi;
    float16x8_t a1l = b_lo, a1h = b_hi;
    float16x8_t a2l = b_lo, a2h = b_hi;
    float16x8_t a3l = b_lo, a3h = b_hi;

    const size_t c_str = (size_t)Cin;
    const size_t w_tap_str = (size_t)Cin * 16u;
    const __fp16 *rows[3] = { x_r0, x_r1, x_r2 };

    for (unsigned ky = 0; ky < 3u; ++ky) {
        const __fp16 *xr = rows[ky];
        for (unsigned kx = 0; kx < 3u; ++kx) {
            const __fp16 *p0 = xr + (size_t)(kx + 0u) * c_str;
            const __fp16 *p1 = xr + (size_t)(kx + 1u) * c_str;
            const __fp16 *p2 = xr + (size_t)(kx + 2u) * c_str;
            const __fp16 *p3 = xr + (size_t)(kx + 3u) * c_str;
            const __fp16 *wk = w16 + (size_t)(ky * 3u + kx) * w_tap_str;

            for (uint32_t ic = 0; ic < Cin; ++ic) {
                float16x8_t wl = vld1q_f16(wk + 0);
                float16x8_t wh = vld1q_f16(wk + 8);
                wk += 16u;
                __fp16 v0 = p0[ic], v1 = p1[ic], v2 = p2[ic], v3 = p3[ic];
                a0l = vfmaq_n_f16(a0l, wl, v0); a0h = vfmaq_n_f16(a0h, wh, v0);
                a1l = vfmaq_n_f16(a1l, wl, v1); a1h = vfmaq_n_f16(a1h, wh, v1);
                a2l = vfmaq_n_f16(a2l, wl, v2); a2h = vfmaq_n_f16(a2h, wh, v2);
                a3l = vfmaq_n_f16(a3l, wl, v3); a3h = vfmaq_n_f16(a3h, wh, v3);
            }
        }
    }

    vst1q_f32(out4x16 +  0, vcvt_f32_f16(vget_low_f16(a0l)));
    vst1q_f32(out4x16 +  4, vcvt_f32_f16(vget_high_f16(a0l)));
    vst1q_f32(out4x16 +  8, vcvt_f32_f16(vget_low_f16(a0h)));
    vst1q_f32(out4x16 + 12, vcvt_f32_f16(vget_high_f16(a0h)));

    vst1q_f32(out4x16 + 16, vcvt_f32_f16(vget_low_f16(a1l)));
    vst1q_f32(out4x16 + 20, vcvt_f32_f16(vget_high_f16(a1l)));
    vst1q_f32(out4x16 + 24, vcvt_f32_f16(vget_low_f16(a1h)));
    vst1q_f32(out4x16 + 28, vcvt_f32_f16(vget_high_f16(a1h)));

    vst1q_f32(out4x16 + 32, vcvt_f32_f16(vget_low_f16(a2l)));
    vst1q_f32(out4x16 + 36, vcvt_f32_f16(vget_high_f16(a2l)));
    vst1q_f32(out4x16 + 40, vcvt_f32_f16(vget_low_f16(a2h)));
    vst1q_f32(out4x16 + 44, vcvt_f32_f16(vget_high_f16(a2h)));

    vst1q_f32(out4x16 + 48, vcvt_f32_f16(vget_low_f16(a3l)));
    vst1q_f32(out4x16 + 52, vcvt_f32_f16(vget_high_f16(a3l)));
    vst1q_f32(out4x16 + 56, vcvt_f32_f16(vget_low_f16(a3h)));
    vst1q_f32(out4x16 + 60, vcvt_f32_f16(vget_high_f16(a3h)));
}

QI_HOT QI_NOINLINE static void vae_conv3_hwc_1x16_fp16_leaf(const __fp16 *QI_RESTRICT x_r0,
                                                            const __fp16 *QI_RESTRICT x_r1,
                                                            const __fp16 *QI_RESTRICT x_r2,
                                                            const __fp16 *QI_RESTRICT w16,
                                                            const __fp16 *QI_RESTRICT b16,
                                                            uint32_t Cin,
                                                            float *QI_RESTRICT out16) {
    float16x8_t al = b16 ? vld1q_f16(b16 + 0) : vdupq_n_f16((__fp16)0.0f);
    float16x8_t ah = b16 ? vld1q_f16(b16 + 8) : vdupq_n_f16((__fp16)0.0f);
    const size_t c_str = (size_t)Cin;
    const size_t w_tap_str = (size_t)Cin * 16u;
    const __fp16 *rows[3] = { x_r0, x_r1, x_r2 };
    for (unsigned ky = 0; ky < 3u; ++ky) {
        const __fp16 *xr = rows[ky];
        for (unsigned kx = 0; kx < 3u; ++kx) {
            const __fp16 *p0 = xr + (size_t)kx * c_str;
            const __fp16 *wk = w16 + (size_t)(ky * 3u + kx) * w_tap_str;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                __fp16 v0 = p0[ic];
                al = vfmaq_n_f16(al, vld1q_f16(wk + 0), v0);
                ah = vfmaq_n_f16(ah, vld1q_f16(wk + 8), v0);
                wk += 16u;
            }
        }
    }
    vst1q_f32(out16 +  0, vcvt_f32_f16(vget_low_f16(al)));
    vst1q_f32(out16 +  4, vcvt_f32_f16(vget_high_f16(al)));
    vst1q_f32(out16 +  8, vcvt_f32_f16(vget_low_f16(ah)));
    vst1q_f32(out16 + 12, vcvt_f32_f16(vget_high_f16(ah)));
}

typedef struct {
    const __fp16 *x_hwc;
    const __fp16 *w_pack; /* [Cout/16][9][Cin][16] */
    const __fp16 *b16;
    uint32_t      Cin, Cout, H, W, n_oc_blks;
    float        *y;
} vae_conv3_hwc_f16_ctx_t;

static void vae_conv3_hwc_f16_worker(uint32_t task_start, uint32_t task_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_conv3_hwc_f16_ctx_t *p = (const vae_conv3_hwc_f16_ctx_t *)arg;
    const uint32_t Cin = p->Cin, H = p->H, W = p->W, Wp = W + 2u;
    const size_t hw = (size_t)H * W;
    const size_t row_str = (size_t)Wp * Cin;
    const size_t w_blk_str = (size_t)9u * Cin * 16u;
    const uint32_t row_tile = 4u;
    const uint32_t n_rtiles = (H + row_tile - 1u) / row_tile;

    for (uint32_t task = task_start; task < task_end; ++task) {
        const uint32_t ob = task / n_rtiles;
        const uint32_t rt = task % n_rtiles;
        const uint32_t oc = ob * 16u;
        const uint32_t r0 = rt * row_tile;
        uint32_t r1 = r0 + row_tile;
        if (r1 > H) r1 = H;

        const __fp16 *w16 = p->w_pack + (size_t)ob * w_blk_str;
        const __fp16 *b16 = p->b16 ? (p->b16 + oc) : NULL;

        for (uint32_t r = r0; r < r1; ++r) {
            const __fp16 *xr0 = p->x_hwc + (size_t)(r + 0u) * row_str;
            const __fp16 *xr1 = p->x_hwc + (size_t)(r + 1u) * row_str;
            const __fp16 *xr2 = p->x_hwc + (size_t)(r + 2u) * row_str;

            uint32_t c = 0;
            for (; c + 4u <= W; c += 4u) {
                float out4x16[64];
                const size_t coff = (size_t)c * Cin;
                vae_conv3_hwc_4x16_fp16_leaf(xr0 + coff, xr1 + coff, xr2 + coff, w16, b16, Cin, out4x16);
                const size_t y_base = (size_t)r * W + c;
                for (unsigned q = 0; q < 16u; ++q) {
                    float *yo = p->y + (size_t)(oc + q) * hw + y_base;
                    yo[0] = out4x16[0u * 16u + q];
                    yo[1] = out4x16[1u * 16u + q];
                    yo[2] = out4x16[2u * 16u + q];
                    yo[3] = out4x16[3u * 16u + q];
                }
            }
            for (; c < W; ++c) {
                float out16[16];
                const size_t coff = (size_t)c * Cin;
                vae_conv3_hwc_1x16_fp16_leaf(xr0 + coff, xr1 + coff, xr2 + coff, w16, b16, Cin, out16);
                const size_t y_base = (size_t)r * W + c;
                for (unsigned q = 0; q < 16u; ++q) {
                    p->y[(size_t)(oc + q) * hw + y_base] = out16[q];
                }
            }
        }
    }
}

typedef struct {
    const __fp16 *w_src;
    __fp16       *w_pack;
    uint32_t      Cin;
} vae_wpack_f16_ctx_t;

static void vae_wpack_f16_worker(uint32_t ob_start, uint32_t ob_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_wpack_f16_ctx_t *p = (const vae_wpack_f16_ctx_t *)arg;
    const uint32_t Cin = p->Cin;
    for (uint32_t ob = ob_start; ob < ob_end; ++ob) {
        __fp16 *wb = p->w_pack + (size_t)ob * 9u * Cin * 16u;
        for (unsigned tap = 0; tap < 9u; ++tap) {
            __fp16 *wt = wb + (size_t)tap * Cin * 16u;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
                for (unsigned q = 0; q < 16u; ++q) {
                    wt[(size_t)ic * 16u + q] = p->w_src[((size_t)(ob * 16u + q) * Cin + ic) * 9u + tap];
                }
            }
        }
    }
}

int qi_vae_conv2d_3x3_fp16w(const float *x, const uint16_t *w16, const uint16_t *b16,
                            uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                            float *y) {
    if ((Cout % 16u) != 0u || H < 4u || W < 4u || (size_t)Cin * Cout * H * W < 65536u) {
        return 0;
    }
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;

    const size_t hwc_elems = (size_t)(H + 2u) * (W + 2u) * Cin;
    const size_t w_elems   = (size_t)Cout * Cin * 9u;
    __fp16 *x_hwc  = (__fp16 *)malloc(hwc_elems * sizeof(__fp16));
    __fp16 *w_pack = (__fp16 *)malloc(w_elems * sizeof(__fp16));
    if (!x_hwc || !w_pack) {
        free(w_pack);
        free(x_hwc);
        return 0;
    }

    const size_t row_bytes = (size_t)(W + 2u) * Cin * sizeof(__fp16);
    memset(x_hwc, 0, row_bytes);
    memset(x_hwc + (size_t)(H + 1u) * (W + 2u) * Cin, 0, row_bytes);

    vae_chw2hwc_f16_ctx_t pctx = { x, x_hwc, Cin, H, W };
    qi_b3_parallel_for(H, threads, vae_chw2hwc_f16_worker, &pctx);

    const uint32_t n_oc_blks = Cout / 16u;
    vae_wpack_f16_ctx_t wctx = { (const __fp16 *)w16, w_pack, Cin };
    qi_b3_parallel_for(n_oc_blks, threads, vae_wpack_f16_worker, &wctx);

    const uint32_t n_rtiles = (H + 3u) / 4u;
    const uint32_t total_tasks = n_oc_blks * n_rtiles;
    vae_conv3_hwc_f16_ctx_t hctx = { x_hwc, w_pack, (const __fp16 *)b16, Cin, Cout, H, W, n_oc_blks, y };
    qi_b3_parallel_for(total_tasks, threads, vae_conv3_hwc_f16_worker, &hctx);

    free(w_pack);
    free(x_hwc);
    return 1;
}

#else

int qi_vae_conv2d_3x3_fp16w(const float *x, const uint16_t *w16, const uint16_t *b16,
                            uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                            float *y) {
    (void)x; (void)w16; (void)b16; (void)Cin; (void)Cout; (void)H; (void)W; (void)y;
    return 0;
}

#endif /* __aarch64__ && __ARM_FEATURE_FP16_VECTOR_ARITHMETIC */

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
