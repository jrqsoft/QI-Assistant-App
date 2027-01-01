/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vae_model.c — Real AutoencoderKL VAE Decoder (.tdb3vae Flash-as-RAM, FP16)
 */

#include "qi_vae_model.h"
#include "qi_b3_gemm.h"
#include "qi_convert.h"
#include "qi_vae.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * 1. Exact IEEE-754 FP32 -> FP16 Encoder & Helpers
 * ============================================================================ */

static uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

static inline size_t align_up_v(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
static inline float fast_f16_to_f32(uint16_t h) {
    __fp16 f16;
    memcpy(&f16, &h, sizeof(f16));
    return (float)f16;
}
#else
static float g_f16_lut[65536];
static int   g_f16_lut_ready = 0;

static void ensure_f16_lut(void) {
    if (!g_f16_lut_ready) {
        for (uint32_t i = 0; i < 65536u; ++i) g_f16_lut[i] = qi_fp16_to_fp32((uint16_t)i);
        g_f16_lut_ready = 1;
    }
}

static inline float fast_f16_to_f32(uint16_t h) {
    return g_f16_lut[h];
}
#endif

static float *unpack_fp16_alloc(const uint16_t *src, size_t n) {
    if (!src) return NULL;
#if !(defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE))
    ensure_f16_lut();
#endif
    float *dst = (float *)malloc(n * sizeof(float));
    if (!dst) return NULL;
    for (size_t i = 0; i < n; ++i) dst[i] = fast_f16_to_f32(src[i]);
    return dst;
}

typedef struct {
    const float    *x;
    const uint16_t *w16;
    const uint16_t *b16;
    uint32_t        Cin, Cout, H, W;
    float          *y;
} vae_conv1_ctx_t;

#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define QI_VAEM_NEON 1
#else
#  define QI_VAEM_NEON 0
#endif

static void vae_conv1_worker(uint32_t oc_start, uint32_t oc_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_conv1_ctx_t *p = (const vae_conv1_ctx_t *)arg;
    const size_t hw = (size_t)p->H * p->W;
    uint32_t oc = oc_start;
#if QI_VAEM_NEON
    for (; oc + 4u <= oc_end; oc += 4u) {
        float *yo0 = p->y + (size_t)(oc + 0u) * hw;
        float *yo1 = p->y + (size_t)(oc + 1u) * hw;
        float *yo2 = p->y + (size_t)(oc + 2u) * hw;
        float *yo3 = p->y + (size_t)(oc + 3u) * hw;
        const float b0 = p->b16 ? fast_f16_to_f32(p->b16[oc + 0u]) : 0.0f;
        const float b1 = p->b16 ? fast_f16_to_f32(p->b16[oc + 1u]) : 0.0f;
        const float b2 = p->b16 ? fast_f16_to_f32(p->b16[oc + 2u]) : 0.0f;
        const float b3 = p->b16 ? fast_f16_to_f32(p->b16[oc + 3u]) : 0.0f;
        const uint16_t *w0 = p->w16 + (size_t)(oc + 0u) * p->Cin;
        const uint16_t *w1 = p->w16 + (size_t)(oc + 1u) * p->Cin;
        const uint16_t *w2 = p->w16 + (size_t)(oc + 2u) * p->Cin;
        const uint16_t *w3 = p->w16 + (size_t)(oc + 3u) * p->Cin;

        size_t i = 0;
        for (; i + 8u <= hw; i += 8u) {
            float32x4_t a00 = vdupq_n_f32(b0), a01 = vdupq_n_f32(b0);
            float32x4_t a10 = vdupq_n_f32(b1), a11 = vdupq_n_f32(b1);
            float32x4_t a20 = vdupq_n_f32(b2), a21 = vdupq_n_f32(b2);
            float32x4_t a30 = vdupq_n_f32(b3), a31 = vdupq_n_f32(b3);
            for (uint32_t ic = 0; ic < p->Cin; ++ic) {
                const float *xi = p->x + (size_t)ic * hw + i;
                float32x4_t x0 = vld1q_f32(xi), x1 = vld1q_f32(xi + 4u);
                float f0 = fast_f16_to_f32(w0[ic]), f1 = fast_f16_to_f32(w1[ic]);
                float f2 = fast_f16_to_f32(w2[ic]), f3 = fast_f16_to_f32(w3[ic]);
                a00 = vfmaq_n_f32(a00, x0, f0); a01 = vfmaq_n_f32(a01, x1, f0);
                a10 = vfmaq_n_f32(a10, x0, f1); a11 = vfmaq_n_f32(a11, x1, f1);
                a20 = vfmaq_n_f32(a20, x0, f2); a21 = vfmaq_n_f32(a21, x1, f2);
                a30 = vfmaq_n_f32(a30, x0, f3); a31 = vfmaq_n_f32(a31, x1, f3);
            }
            vst1q_f32(yo0 + i, a00); vst1q_f32(yo0 + i + 4u, a01);
            vst1q_f32(yo1 + i, a10); vst1q_f32(yo1 + i + 4u, a11);
            vst1q_f32(yo2 + i, a20); vst1q_f32(yo2 + i + 4u, a21);
            vst1q_f32(yo3 + i, a30); vst1q_f32(yo3 + i + 4u, a31);
        }
        for (; i < hw; ++i) {
            float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
            for (uint32_t ic = 0; ic < p->Cin; ++ic) {
                float xv = p->x[(size_t)ic * hw + i];
                s0 += xv * fast_f16_to_f32(w0[ic]);
                s1 += xv * fast_f16_to_f32(w1[ic]);
                s2 += xv * fast_f16_to_f32(w2[ic]);
                s3 += xv * fast_f16_to_f32(w3[ic]);
            }
            yo0[i] = s0; yo1[i] = s1; yo2[i] = s2; yo3[i] = s3;
        }
    }
#endif
    for (; oc < oc_end; ++oc) {
        float *yo = p->y + (size_t)oc * hw;
        float bias = p->b16 ? fast_f16_to_f32(p->b16[oc]) : 0.0f;
        for (size_t i = 0; i < hw; ++i) yo[i] = bias;
        for (uint32_t ic = 0; ic < p->Cin; ++ic) {
            float w = fast_f16_to_f32(p->w16[(size_t)oc * p->Cin + ic]);
            const float *xi = p->x + (size_t)ic * hw;
            for (size_t i = 0; i < hw; ++i) yo[i] += xi[i] * w;
        }
    }
}

static void conv2d_1x1_fp16(const float *x, const uint16_t *w16, const uint16_t *b16,
                            uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                            float *y) {
#if !(defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE))
    ensure_f16_lut();
#endif
    vae_conv1_ctx_t ctx = { x, w16, b16, Cin, Cout, H, W, y };
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;
    if (Cout < 4u || (size_t)Cin * Cout * H * W < 65536u) threads = 1u;
    qi_b3_parallel_for(Cout, threads, vae_conv1_worker, &ctx);
}

static int conv2d_3x3_fp16(const float *x, const uint16_t *w16, const uint16_t *b16,
                           uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                           float *y) {
    if (qi_vae_conv2d_3x3_fp16w(x, w16, b16, Cin, Cout, H, W, y)) {
        return 0;
    }
    float *wf = unpack_fp16_alloc(w16, (size_t)Cout * Cin * 9u);
    float *bf = b16 ? unpack_fp16_alloc(b16, Cout) : NULL;
    if (!wf || (b16 && !bf)) { free(wf); free(bf); return -1; }
    qi_vae_conv2d_3x3(x, wf, bf, Cin, Cout, H, W, y);
    free(wf);
    free(bf);
    return 0;
}

static int group_norm_fp16(const float *x, const uint16_t *w16, const uint16_t *b16,
                           uint32_t C, uint32_t H, uint32_t W, uint32_t groups,
                           float eps, float *y) {
    float *wf = unpack_fp16_alloc(w16, C);
    float *bf = unpack_fp16_alloc(b16, C);
    if (!wf || !bf) { free(wf); free(bf); return -1; }
    qi_vae_group_norm(x, wf, bf, C, H, W, groups, eps, y);
    free(wf);
    free(bf);
    return 0;
}

/* ============================================================================
 * 2. .tdb3vae Layout Calculator & Zero-Copy mmap Loader
 * ============================================================================ */

static size_t vae_layout(const qi_vae_header_t *h, qi_vae_model_t *v, uint8_t *base) {
    size_t off = (size_t)h->data_offset;
    const uint32_t L = h->latent_channels;
    const uint32_t stage_ch[QI_VAE_NUM_STAGES] = {
        h->base_ch * h->ch_mult[3],
        h->base_ch * h->ch_mult[2],
        h->base_ch * h->ch_mult[1],
        h->base_ch * h->ch_mult[0]
    };

#define V_MAP16(PTR_EXPR, COUNT) do {                                  \
    off = align_up_v(off, 64u);                                        \
    if (v && base) (PTR_EXPR) = (const uint16_t *)(base + off);        \
    off += (size_t)(COUNT) * sizeof(uint16_t);                         \
} while (0)

#define V_SKIP16(COUNT) do {                                           \
    off = align_up_v(off, 64u) + (size_t)(COUNT) * sizeof(uint16_t);   \
} while (0)

#define V_MAP_RES(R_PTR, CIN, COUT) do {                               \
    if (v && base) {                                                   \
        (R_PTR)->cin = (CIN); (R_PTR)->cout = (COUT);                  \
        V_MAP16((R_PTR)->norm1_w, (CIN));                              \
        V_MAP16((R_PTR)->norm1_b, (CIN));                              \
        V_MAP16((R_PTR)->conv1_w, (size_t)(COUT) * (CIN) * 9u);        \
        V_MAP16((R_PTR)->conv1_b, (COUT));                             \
        V_MAP16((R_PTR)->norm2_w, (COUT));                             \
        V_MAP16((R_PTR)->norm2_b, (COUT));                             \
        V_MAP16((R_PTR)->conv2_w, (size_t)(COUT) * (COUT) * 9u);       \
        V_MAP16((R_PTR)->conv2_b, (COUT));                             \
        if ((CIN) != (COUT)) {                                         \
            V_MAP16((R_PTR)->short_w, (size_t)(COUT) * (CIN));         \
            V_MAP16((R_PTR)->short_b, (COUT));                         \
        } else {                                                       \
            (R_PTR)->short_w = NULL; (R_PTR)->short_b = NULL;          \
        }                                                              \
    } else {                                                           \
        V_SKIP16(CIN); V_SKIP16(CIN);                                  \
        V_SKIP16((size_t)(COUT) * (CIN) * 9u); V_SKIP16(COUT);         \
        V_SKIP16(COUT); V_SKIP16(COUT);                                \
        V_SKIP16((size_t)(COUT) * (COUT) * 9u); V_SKIP16(COUT);        \
        if ((CIN) != (COUT)) {                                         \
            V_SKIP16((size_t)(COUT) * (CIN)); V_SKIP16(COUT);          \
        }                                                              \
    }                                                                  \
} while (0)

    if (h->has_post_quant) {
        if (v && base) { V_MAP16(v->post_q_w, (size_t)L * L); V_MAP16(v->post_q_b, L); }
        else           { V_SKIP16((size_t)L * L); V_SKIP16(L); }
    }

    const uint32_t C_top = stage_ch[0];
    if (v && base) {
        V_MAP16(v->conv_in_w, (size_t)C_top * L * 9u);
        V_MAP16(v->conv_in_b, C_top);
    } else {
        V_SKIP16((size_t)C_top * L * 9u);
        V_SKIP16(C_top);
    }

    /* Mid block: ResNet0 -> Spatial Self-Attention -> ResNet1 */
    V_MAP_RES(v ? &v->mid_res0 : NULL, C_top, C_top);
    if (v && base) {
        v->mid_attn.ch = C_top;
        V_MAP16(v->mid_attn.norm_w, C_top);
        V_MAP16(v->mid_attn.norm_b, C_top);
        V_MAP16(v->mid_attn.to_q_w, (size_t)C_top * C_top);
        V_MAP16(v->mid_attn.to_q_b, C_top);
        V_MAP16(v->mid_attn.to_k_w, (size_t)C_top * C_top);
        V_MAP16(v->mid_attn.to_k_b, C_top);
        V_MAP16(v->mid_attn.to_v_w, (size_t)C_top * C_top);
        V_MAP16(v->mid_attn.to_v_b, C_top);
        V_MAP16(v->mid_attn.proj_w, (size_t)C_top * C_top);
        V_MAP16(v->mid_attn.proj_b, C_top);
    } else {
        V_SKIP16(C_top); V_SKIP16(C_top);
        for (int k = 0; k < 4; ++k) { V_SKIP16((size_t)C_top * C_top); V_SKIP16(C_top); }
    }
    V_MAP_RES(v ? &v->mid_res1 : NULL, C_top, C_top);

    /* 4 Up stages (8x total upsampling) */
    uint32_t prev_c = C_top;
    for (uint32_t s = 0; s < QI_VAE_NUM_STAGES; ++s) {
        uint32_t cur_c = stage_ch[s];
        for (uint32_t r = 0; r < QI_VAE_RES_PER_STAGE; ++r) {
            uint32_t cin = (r == 0u) ? prev_c : cur_c;
            V_MAP_RES(v ? &v->up[s].res[r] : NULL, cin, cur_c);
        }
        int has_up = (s + 1u < QI_VAE_NUM_STAGES) ? 1 : 0;
        if (v && base) v->up[s].has_upsample = has_up;
        if (has_up) {
            if (v && base) {
                V_MAP16(v->up[s].up_conv_w, (size_t)cur_c * cur_c * 9u);
                V_MAP16(v->up[s].up_conv_b, cur_c);
            } else {
                V_SKIP16((size_t)cur_c * cur_c * 9u);
                V_SKIP16(cur_c);
            }
        }
        prev_c = cur_c;
    }

    /* Final GroupNorm -> SiLU -> Conv2d 3x3 -> RGB */
    if (v && base) {
        V_MAP16(v->norm_out_w, prev_c);
        V_MAP16(v->norm_out_b, prev_c);
        V_MAP16(v->conv_out_w, (size_t)3u * prev_c * 9u);
        V_MAP16(v->conv_out_b, 3u);
    } else {
        V_SKIP16(prev_c); V_SKIP16(prev_c);
        V_SKIP16((size_t)3u * prev_c * 9u); V_SKIP16(3u);
    }

#undef V_MAP16
#undef V_SKIP16
#undef V_MAP_RES
    return align_up_v(off, QI_TDB3VAE_PAGE_ALIGN);
}

int qi_vae_model_open(const char *path, qi_vae_model_t *v) {
    if (!path || !v) return -1;
    memset(v, 0, sizeof(*v));
    v->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(qi_vae_header_t)) {
        close(fd); return -3;
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -4; }

    qi_vae_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, QI_TDB3VAE_MAGIC, 7) != 0 || hdr.version != QI_TDB3VAE_VERSION) {
        munmap(base, (size_t)st.st_size); close(fd); return -5;
    }
    if (hdr.base_ch == 0u || hdr.norm_groups == 0u || (hdr.base_ch % hdr.norm_groups) != 0u) {
        munmap(base, (size_t)st.st_size); close(fd); return -6;
    }

    size_t expected = vae_layout(&hdr, NULL, NULL);
    if ((size_t)st.st_size < expected) {
        munmap(base, (size_t)st.st_size); close(fd); return -7;
    }

    v->hdr = hdr;
    v->fd = fd;
    v->mmap_base = base;
    v->mmap_size = (size_t)st.st_size;
    vae_layout(&hdr, v, (uint8_t *)base);
    madvise(base, v->mmap_size, MADV_SEQUENTIAL);
    return 0;
}

void qi_vae_model_close(qi_vae_model_t *v) {
    if (!v) return;
    if (v->mmap_base && v->mmap_size > 0u) {
        madvise(v->mmap_base, v->mmap_size, MADV_DONTNEED);
        munmap(v->mmap_base, v->mmap_size);
    }
    if (v->fd >= 0) close(v->fd);
    memset(v, 0, sizeof(*v));
    v->fd = -1;
}

/* ============================================================================
 * 3. Real AutoencoderKL Forward Pass (ResNet + Mid-Attn + 8x Up + Tiled Blend)
 * ============================================================================ */

static int run_resnet_block(const qi_vae_resnet_t *rb, const float *x,
                            uint32_t H, uint32_t W, uint32_t groups, float eps,
                            float *out) {
    const size_t hw = (size_t)H * W;
    float *h1 = (float *)malloc((size_t)rb->cin  * hw * sizeof(float));
    float *h2 = (float *)malloc((size_t)rb->cout * hw * sizeof(float));
    float *h3 = (float *)malloc((size_t)rb->cout * hw * sizeof(float));
    if (!h1 || !h2 || !h3) { free(h1); free(h2); free(h3); return -1; }

    /* Norm1 -> SiLU -> Conv1 (3x3) */
    if (group_norm_fp16(x, rb->norm1_w, rb->norm1_b, rb->cin, H, W, groups, eps, h1) != 0) goto fail;
    qi_vae_silu_inplace(h1, (size_t)rb->cin * hw);
    if (conv2d_3x3_fp16(h1, rb->conv1_w, rb->conv1_b, rb->cin, rb->cout, H, W, h2) != 0) goto fail;

    /* Norm2 -> SiLU -> Conv2 (3x3) */
    if (group_norm_fp16(h2, rb->norm2_w, rb->norm2_b, rb->cout, H, W, groups, eps, h3) != 0) goto fail;
    qi_vae_silu_inplace(h3, (size_t)rb->cout * hw);
    if (conv2d_3x3_fp16(h3, rb->conv2_w, rb->conv2_b, rb->cout, rb->cout, H, W, out) != 0) goto fail;

    /* Residual skip connection (with 1x1 conv shortcut when Cin != Cout) */
    if (rb->short_w) {
        conv2d_1x1_fp16(x, rb->short_w, rb->short_b, rb->cin, rb->cout, H, W, h2);
        for (size_t i = 0; i < (size_t)rb->cout * hw; ++i) out[i] += h2[i];
    } else {
        for (size_t i = 0; i < (size_t)rb->cout * hw; ++i) out[i] += x[i];
    }

    free(h1); free(h2); free(h3);
    return 0;
fail:
    free(h1); free(h2); free(h3);
    return -2;
}

typedef struct {
    const float *Qt, *Kt, *Vt; /* contiguous [N][C] */
    float       *att_chw;      /* output [C][N] */
    uint32_t     C;
    size_t       N;
    float        scale;
} vae_mid_attn_ctx_t;

static void vae_mid_attn_worker(uint32_t i_start, uint32_t i_end, uint32_t tid, void *arg) {
    (void)tid;
    const vae_mid_attn_ctx_t *p = (const vae_mid_attn_ctx_t *)arg;
    const uint32_t C = p->C;
    const size_t N = p->N;
    const float scale = p->scale;

    float sc_stack[1024];
    float out_stack[512];
    float *sc  = (N <= 1024u) ? sc_stack  : (float *)malloc(N * sizeof(float));
    float *acc = (C <= 512u)  ? out_stack : (float *)malloc((size_t)C * sizeof(float));
    if (!sc || !acc) {
        if (sc  != sc_stack)  free(sc);
        if (acc != out_stack) free(acc);
        return;
    }

    for (uint32_t i = i_start; i < i_end; ++i) {
        const float *qi = p->Qt + (size_t)i * C;
        float mx = -1e30f;
        for (size_t j = 0; j < N; ++j) {
            const float *kj = p->Kt + j * C;
            uint32_t c = 0;
            float dot = 0.0f;
#if QI_VAEM_NEON
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (; c + 16u <= C; c += 16u) {
                s0 = vfmaq_f32(s0, vld1q_f32(qi + c +  0u), vld1q_f32(kj + c +  0u));
                s1 = vfmaq_f32(s1, vld1q_f32(qi + c +  4u), vld1q_f32(kj + c +  4u));
                s2 = vfmaq_f32(s2, vld1q_f32(qi + c +  8u), vld1q_f32(kj + c +  8u));
                s3 = vfmaq_f32(s3, vld1q_f32(qi + c + 12u), vld1q_f32(kj + c + 12u));
            }
            dot = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
            for (; c < C; ++c) dot += qi[c] * kj[c];
            float v = dot * scale;
            sc[j] = v;
            if (v > mx) mx = v;
        }

        float sum = 0.0f;
        for (size_t j = 0; j < N; ++j) {
            float e = expf(sc[j] - mx);
            sc[j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;

        memset(acc, 0, (size_t)C * sizeof(float));
        for (size_t j = 0; j < N; ++j) {
            const float pr = sc[j] * inv;
            const float *vj = p->Vt + j * C;
            uint32_t c = 0;
#if QI_VAEM_NEON
            for (; c + 16u <= C; c += 16u) {
                vst1q_f32(acc + c +  0u, vfmaq_n_f32(vld1q_f32(acc + c +  0u), vld1q_f32(vj + c +  0u), pr));
                vst1q_f32(acc + c +  4u, vfmaq_n_f32(vld1q_f32(acc + c +  4u), vld1q_f32(vj + c +  4u), pr));
                vst1q_f32(acc + c +  8u, vfmaq_n_f32(vld1q_f32(acc + c +  8u), vld1q_f32(vj + c +  8u), pr));
                vst1q_f32(acc + c + 12u, vfmaq_n_f32(vld1q_f32(acc + c + 12u), vld1q_f32(vj + c + 12u), pr));
            }
#endif
            for (; c < C; ++c) acc[c] += pr * vj[c];
        }

        for (uint32_t c = 0; c < C; ++c) {
            p->att_chw[(size_t)c * N + i] = acc[c];
        }
    }

    if (sc  != sc_stack)  free(sc);
    if (acc != out_stack) free(acc);
}

static int run_mid_attention(const qi_vae_attn_t *at, float *x,
                             uint32_t H, uint32_t W, uint32_t groups, float eps) {
    const uint32_t C = at->ch;
    const size_t N = (size_t)H * W;
    float *xn  = (float *)malloc((size_t)C * N * sizeof(float));
    float *Q   = (float *)malloc((size_t)C * N * sizeof(float));
    float *K   = (float *)malloc((size_t)C * N * sizeof(float));
    float *V   = (float *)malloc((size_t)C * N * sizeof(float));
    float *Qt  = (float *)malloc((size_t)C * N * sizeof(float));
    float *Kt  = (float *)malloc((size_t)C * N * sizeof(float));
    float *Vt  = (float *)malloc((size_t)C * N * sizeof(float));
    float *att = (float *)malloc((size_t)C * N * sizeof(float));
    float *out = (float *)malloc((size_t)C * N * sizeof(float));
    if (!xn || !Q || !K || !V || !Qt || !Kt || !Vt || !att || !out) {
        free(xn); free(Q); free(K); free(V); free(Qt); free(Kt); free(Vt); free(att); free(out);
        return -1;
    }

    if (group_norm_fp16(x, at->norm_w, at->norm_b, C, H, W, groups, eps, xn) != 0) {
        free(xn); free(Q); free(K); free(V); free(Qt); free(Kt); free(Vt); free(att); free(out);
        return -2;
    }

    conv2d_1x1_fp16(xn, at->to_q_w, at->to_q_b, C, C, H, W, Q);
    conv2d_1x1_fp16(xn, at->to_k_w, at->to_k_b, C, C, H, W, K);
    conv2d_1x1_fp16(xn, at->to_v_w, at->to_v_b, C, C, H, W, V);

    /* Transpose [C][N] -> contiguous [N][C] to eliminate 4 KB channel-stride misses */
    for (size_t i = 0; i < N; ++i) {
        float *qi = Qt + i * C;
        float *ki = Kt + i * C;
        float *vi = Vt + i * C;
        for (uint32_t c = 0; c < C; ++c) {
            const size_t idx = (size_t)c * N + i;
            qi[c] = Q[idx];
            ki[c] = K[idx];
            vi[c] = V[idx];
        }
    }

    /* Parallel NEON single-head spatial self-attention over all H*W tokens */
    int ncpu = qi_bm_online_cpus();
    int res  = qi_bm_os_reserved_cpus(ncpu);
    uint32_t threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
    if (threads > 8u) threads = 8u;
    if (N < 16u) threads = 1u;

    vae_mid_attn_ctx_t actx = { Qt, Kt, Vt, att, C, N, 1.0f / sqrtf((float)C) };
    qi_b3_parallel_for((uint32_t)N, threads, vae_mid_attn_worker, &actx);

    conv2d_1x1_fp16(att, at->proj_w, at->proj_b, C, C, H, W, out);
    for (size_t i = 0; i < (size_t)C * N; ++i) x[i] += out[i];

    free(xn); free(Q); free(K); free(V); free(Qt); free(Kt); free(Vt); free(att); free(out);
    return 0;
}

/* Decode one latent tile `[L, th, tw]` -> FP32 RGB `[3, th*8, tw*8]` */
static int decode_single_tile_rgb(const qi_vae_model_t *v,
                                  const float *tile_z,
                                  uint32_t th, uint32_t tw,
                                  float *out_rgb) {
    const qi_vae_header_t *h = &v->hdr;
    const uint32_t L = h->latent_channels;
    const uint32_t G = h->norm_groups;
    const float eps  = h->norm_eps;
    const size_t lhw = (size_t)th * tw;

    /* 1. Unscale latent (scalar for Z-Image/FLUX.1; skip when FLUX.2 BN already denormalized) */
    float *z = (float *)malloc((size_t)L * lhw * sizeof(float));
    if (!z) return -1;
    if (h->has_bn) {
        memcpy(z, tile_z, (size_t)L * lhw * sizeof(float));
    } else {
        float inv_s = (fabsf(h->scaling_factor) > 1e-6f) ? (1.0f / h->scaling_factor) : 1.0f;
        for (size_t i = 0; i < (size_t)L * lhw; ++i) {
            z[i] = tile_z[i] * inv_s + h->shift_factor;
        }
    }
    if (h->has_post_quant && v->post_q_w) {
        float *z2 = (float *)malloc((size_t)L * lhw * sizeof(float));
        if (!z2) { free(z); return -2; }
        conv2d_1x1_fp16(z, v->post_q_w, v->post_q_b, L, L, th, tw, z2);
        free(z);
        z = z2;
    }

    /* 2. conv_in: [L, th, tw] -> [C_top, th, tw] */
    uint32_t cur_c = h->base_ch * h->ch_mult[3];
    uint32_t cur_h = th, cur_w = tw;
    float *cur = (float *)malloc((size_t)cur_c * cur_h * cur_w * sizeof(float));
    if (!cur) { free(z); return -3; }
    if (conv2d_3x3_fp16(z, v->conv_in_w, v->conv_in_b, L, cur_c, cur_h, cur_w, cur) != 0) {
        free(z); free(cur); return -4;
    }
    free(z);

    /* 3. Mid block: ResNet0 -> Attention -> ResNet1 */
    float *nxt = (float *)malloc((size_t)cur_c * cur_h * cur_w * sizeof(float));
    if (!nxt) { free(cur); return -5; }
    if (run_resnet_block(&v->mid_res0, cur, cur_h, cur_w, G, eps, nxt) != 0) { free(cur); free(nxt); return -6; }
    free(cur); cur = nxt;

    if (run_mid_attention(&v->mid_attn, cur, cur_h, cur_w, G, eps) != 0) { free(cur); return -7; }

    nxt = (float *)malloc((size_t)cur_c * cur_h * cur_w * sizeof(float));
    if (!nxt) { free(cur); return -8; }
    if (run_resnet_block(&v->mid_res1, cur, cur_h, cur_w, G, eps, nxt) != 0) { free(cur); free(nxt); return -9; }
    free(cur); cur = nxt;

    /* 4. 4 Up stages (3 ResNets + 2x nearest upsample + 3x3 conv) */
    for (uint32_t s = 0; s < QI_VAE_NUM_STAGES; ++s) {
        const qi_vae_up_stage_t *st = &v->up[s];
        for (uint32_t r = 0; r < QI_VAE_RES_PER_STAGE; ++r) {
            uint32_t next_c = st->res[r].cout;
            nxt = (float *)malloc((size_t)next_c * cur_h * cur_w * sizeof(float));
            if (!nxt) { free(cur); return -10; }
            if (run_resnet_block(&st->res[r], cur, cur_h, cur_w, G, eps, nxt) != 0) {
                free(cur); free(nxt); return -11;
            }
            free(cur); cur = nxt; cur_c = next_c;
        }
        if (st->has_upsample) {
            uint32_t nh = cur_h * 2u, nw = cur_w * 2u;
            float *up = (float *)malloc((size_t)cur_c * nh * nw * sizeof(float));
            nxt       = (float *)malloc((size_t)cur_c * nh * nw * sizeof(float));
            if (!up || !nxt) { free(cur); free(up); free(nxt); return -12; }
            qi_vae_upsample_2x(cur, cur_c, cur_h, cur_w, up);
            free(cur);
            if (conv2d_3x3_fp16(up, st->up_conv_w, st->up_conv_b, cur_c, cur_c, nh, nw, nxt) != 0) {
                free(up); free(nxt); return -13;
            }
            free(up);
            cur = nxt; cur_h = nh; cur_w = nw;
        }
    }

    /* 5. conv_norm_out -> SiLU -> conv_out (3x3 -> 3 RGB) */
    nxt = (float *)malloc((size_t)cur_c * cur_h * cur_w * sizeof(float));
    if (!nxt) { free(cur); return -14; }
    if (group_norm_fp16(cur, v->norm_out_w, v->norm_out_b, cur_c, cur_h, cur_w, G, eps, nxt) != 0) {
        free(cur); free(nxt); return -15;
    }
    free(cur);
    qi_vae_silu_inplace(nxt, (size_t)cur_c * cur_h * cur_w);
    int rc = conv2d_3x3_fp16(nxt, v->conv_out_w, v->conv_out_b, cur_c, 3u, cur_h, cur_w, out_rgb);
    free(nxt);
    return rc;
}

static inline uint8_t rgb_to_u8(float v) {
    float m = (v * 0.5f + 0.5f) * 255.0f;
    if (m <= 0.0f) return 0u;
    if (m >= 255.0f) return 255u;
    return (uint8_t)lrintf(m);
}

void qi_vae_model_denorm_unpatchify(const qi_vae_model_t *v,
                                    const float *packed_latents,
                                    uint32_t grid_h, uint32_t grid_w,
                                    uint32_t patch_size,
                                    float *chw_out) {
    if (!v || !packed_latents || !chw_out) return;
    const uint32_t C = v->hdr.latent_channels;
    const uint32_t p2 = patch_size * patch_size;
    const uint32_t pd = C * p2;

    if (!v->hdr.has_bn || pd > QI_VAE_MAX_BN_CH) {
        qi_vae_unpatchify(packed_latents, C, grid_h, grid_w, patch_size, chw_out);
        return;
    }

    const uint32_t lat_h = grid_h * patch_size;
    const uint32_t lat_w = grid_w * patch_size;
    const float bn_eps = (v->hdr.bn_eps > 0.0f) ? v->hdr.bn_eps : 1e-4f;

    float std_lut[QI_VAE_MAX_BN_CH];
    for (uint32_t k = 0; k < pd; ++k) {
        std_lut[k] = sqrtf(v->hdr.bn_var[k] + bn_eps);
    }

    for (uint32_t gy = 0; gy < grid_h; ++gy) {
        for (uint32_t gx = 0; gx < grid_w; ++gx) {
            const float *tok = packed_latents + ((size_t)gy * grid_w + gx) * pd;
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t py = 0; py < patch_size; ++py) {
                    for (uint32_t px = 0; px < patch_size; ++px) {
                        uint32_t k  = c * p2 + py * patch_size + px;
                        uint32_t ly = gy * patch_size + py;
                        uint32_t lx = gx * patch_size + px;
                        chw_out[((size_t)c * lat_h + ly) * lat_w + lx] =
                            tok[k] * std_lut[k] + v->hdr.bn_mean[k];
                    }
                }
            }
        }
    }
}

int qi_vae_model_decode_rgba(const qi_vae_model_t *v,
                             const float *chw_latents,
                             uint32_t lat_h, uint32_t lat_w,
                             uint32_t tile_lat, uint32_t overlap_lat,
                             uint8_t *out_rgba) {
    if (!v || !chw_latents || !out_rgba || lat_h == 0u || lat_w == 0u) return -1;

    const uint32_t H = lat_h * 8u;
    const uint32_t W = lat_w * 8u;
    const uint32_t L = v->hdr.latent_channels;

    if (tile_lat == 0u) { tile_lat = 32u; overlap_lat = 4u; }

    /* Fast path: single tile covers entire latent */
    if (lat_h <= tile_lat && lat_w <= tile_lat) {
        float *rgb = (float *)malloc((size_t)3u * H * W * sizeof(float));
        if (!rgb) return -2;
        int rc = decode_single_tile_rgb(v, chw_latents, lat_h, lat_w, rgb);
        if (rc == 0) {
            const size_t hw = (size_t)H * W;
            for (size_t i = 0; i < hw; ++i) {
                out_rgba[i * 4u + 0u] = rgb_to_u8(rgb[0u * hw + i]);
                out_rgba[i * 4u + 1u] = rgb_to_u8(rgb[1u * hw + i]);
                out_rgba[i * 4u + 2u] = rgb_to_u8(rgb[2u * hw + i]);
                out_rgba[i * 4u + 3u] = 255u;
            }
        }
        free(rgb);
        return rc;
    }

    /* Seamless overlapping tiled decode with linear feathering */
    if (overlap_lat >= tile_lat / 2u) overlap_lat = tile_lat / 4u;
    const uint32_t stride = tile_lat - overlap_lat;

    float *acc_rgb = (float *)calloc((size_t)3u * H * W, sizeof(float));
    float *acc_w   = (float *)calloc((size_t)H * W, sizeof(float));
    if (!acc_rgb || !acc_w) { free(acc_rgb); free(acc_w); return -3; }

    int rc = 0;
    for (uint32_t y0 = 0; y0 < lat_h && rc == 0; y0 += stride) {
        uint32_t y1 = y0 + tile_lat;
        if (y1 > lat_h) { y1 = lat_h; y0 = (y1 > tile_lat) ? (y1 - tile_lat) : 0u; }
        uint32_t th = y1 - y0;

        for (uint32_t x0 = 0; x0 < lat_w && rc == 0; x0 += stride) {
            uint32_t x1 = x0 + tile_lat;
            if (x1 > lat_w) { x1 = lat_w; x0 = (x1 > tile_lat) ? (x1 - tile_lat) : 0u; }
            uint32_t tw = x1 - x0;

            float *tz   = (float *)malloc((size_t)L * th * tw * sizeof(float));
            float *trgb = (float *)malloc((size_t)3u * (th * 8u) * (tw * 8u) * sizeof(float));
            if (!tz || !trgb) { free(tz); free(trgb); rc = -4; break; }

            for (uint32_t c = 0; c < L; ++c) {
                for (uint32_t r = 0; r < th; ++r) {
                    memcpy(tz + ((size_t)c * th + r) * tw,
                           chw_latents + ((size_t)c * lat_h + (y0 + r)) * lat_w + x0,
                           (size_t)tw * sizeof(float));
                }
            }

            rc = decode_single_tile_rgb(v, tz, th, tw, trgb);
            if (rc == 0) {
                const uint32_t ph = th * 8u, pw = tw * 8u;
                const uint32_t ov_px = overlap_lat * 8u;
                const size_t thw = (size_t)ph * pw;
                const size_t fhw = (size_t)H * W;

                for (uint32_t py = 0; py < ph; ++py) {
                    float wy = 1.0f;
                    if (y0 > 0u && py < ov_px)           wy = (float)(py + 1u) / (float)(ov_px + 1u);
                    if (y1 < lat_h && py >= ph - ov_px) {
                        float wy2 = (float)(ph - py) / (float)(ov_px + 1u);
                        if (wy2 < wy) wy = wy2;
                    }
                    for (uint32_t px = 0; px < pw; ++px) {
                        float wx = 1.0f;
                        if (x0 > 0u && px < ov_px)           wx = (float)(px + 1u) / (float)(ov_px + 1u);
                        if (x1 < lat_w && px >= pw - ov_px) {
                            float wx2 = (float)(pw - px) / (float)(ov_px + 1u);
                            if (wx2 < wx) wx = wx2;
                        }
                        float w = wx * wy;
                        size_t ti = (size_t)py * pw + px;
                        size_t fi = (size_t)(y0 * 8u + py) * W + (x0 * 8u + px);
                        acc_rgb[0u * fhw + fi] += trgb[0u * thw + ti] * w;
                        acc_rgb[1u * fhw + fi] += trgb[1u * thw + ti] * w;
                        acc_rgb[2u * fhw + fi] += trgb[2u * thw + ti] * w;
                        acc_w[fi] += w;
                    }
                }
            }
            free(tz);
            free(trgb);
            if (x1 == lat_w) break;
        }
        if (y1 == lat_h) break;
    }

    if (rc == 0) {
        const size_t fhw = (size_t)H * W;
        for (size_t i = 0; i < fhw; ++i) {
            float inv = (acc_w[i] > 1e-6f) ? (1.0f / acc_w[i]) : 1.0f;
            out_rgba[i * 4u + 0u] = rgb_to_u8(acc_rgb[0u * fhw + i] * inv);
            out_rgba[i * 4u + 1u] = rgb_to_u8(acc_rgb[1u * fhw + i] * inv);
            out_rgba[i * 4u + 2u] = rgb_to_u8(acc_rgb[2u * fhw + i] * inv);
            out_rgba[i * 4u + 3u] = 255u;
        }
    }

    free(acc_rgb);
    free(acc_w);
    return rc;
}

/* ============================================================================
 * 4. Preset Generator & Streaming Safetensors -> .tdb3vae Converter
 * ============================================================================ */

static int vae_pad_to(FILE *f, size_t target) {
    static const uint8_t z[4096] = {0};
    long cur = ftell(f);
    if (cur < 0 || (size_t)cur > target) return -1;
    size_t rem = target - (size_t)cur;
    while (rem > 0u) {
        size_t c = (rem > sizeof(z)) ? sizeof(z) : rem;
        if (fwrite(z, 1, c, f) != c) return -2;
        rem -= c;
    }
    return 0;
}

static int write_rand_fp16(FILE *f, uint32_t *st, size_t count, float std, float add) {
    uint16_t buf[1024];
    size_t rem = count;
    while (rem > 0u) {
        size_t c = (rem > 1024u) ? 1024u : rem;
        for (size_t i = 0; i < c; ++i) {
            *st = (*st) * 1664525u + 1013904223u;
            float u = ((float)((*st) >> 8) / 8388608.0f - 1.0f);
            buf[i] = fp32_to_fp16(u * std + add);
        }
        if (fwrite(buf, sizeof(uint16_t), c, f) != c) return -1;
        rem -= c;
    }
    return 0;
}

int qi_vae_model_create_preset(const char *path, const char *preset, uint64_t seed) {
    if (!path || !preset) return -1;

    qi_vae_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, QI_TDB3VAE_MAGIC, 8);
    h.version        = QI_TDB3VAE_VERSION;
    h.ch_mult[0]     = 1u; h.ch_mult[1] = 2u; h.ch_mult[2] = 4u; h.ch_mult[3] = 4u;
    h.has_post_quant = 1u;
    h.scaling_factor = 0.3611f;
    h.shift_factor   = 0.1159f;
    h.norm_eps       = 1e-6f;
    h.data_offset    = QI_TDB3VAE_PAGE_ALIGN;

    if (strcmp(preset, "tiny") == 0) {
        h.latent_channels = 16u;
        h.base_ch         = 8u;
        h.norm_groups     = 4u;
    } else if (strcmp(preset, "flux2") == 0) {
        h.latent_channels = 32u;
        h.base_ch         = 128u;
        h.norm_groups     = 32u;
        h.has_bn          = 1u;
        h.scaling_factor  = 0.0f;
        h.shift_factor    = 0.0f;
        h.bn_eps          = 1e-4f;
        for (uint32_t k = 0; k < QI_VAE_MAX_BN_CH; ++k) {
            h.bn_mean[k] = 0.0f;
            h.bn_var[k]  = 1.0f;
        }
    } else if (strcmp(preset, "zimage") == 0) {
        h.latent_channels = 16u;
        h.base_ch         = 128u;
        h.norm_groups     = 32u;
    } else {
        return -2;
    }

    h.total_bytes = vae_layout(&h, NULL, NULL);
    FILE *f = fopen(path, "wb");
    if (!f) return -3;
    if (fwrite(&h, sizeof(h), 1, f) != 1) { fclose(f); return -4; }

    uint32_t rng = (uint32_t)(seed ? seed : 42u);
    size_t off = h.data_offset;
    const uint32_t L = h.latent_channels;
    const uint32_t stage_ch[4] = {
        h.base_ch * h.ch_mult[3], h.base_ch * h.ch_mult[2],
        h.base_ch * h.ch_mult[1], h.base_ch * h.ch_mult[0]
    };

#define W16(CNT, STD, ADD) do {                                      \
    off = align_up_v(off, 64u);                                      \
    if (vae_pad_to(f, off) != 0) goto fail;                          \
    if (write_rand_fp16(f, &rng, (CNT), (STD), (ADD)) != 0) goto fail;\
    off += (size_t)(CNT) * sizeof(uint16_t);                         \
} while (0)

#define W_RES(CIN, COUT) do {                                        \
    float s1 = 1.0f / sqrtf((float)((CIN) * 9u));                    \
    float s2 = 1.0f / sqrtf((float)((COUT) * 9u));                   \
    W16((CIN),  0.0f, 1.0f); W16((CIN),  0.0f, 0.0f);                \
    W16((size_t)(COUT) * (CIN) * 9u, s1, 0.0f); W16((COUT), 0.0f, 0.0f); \
    W16((COUT), 0.0f, 1.0f); W16((COUT), 0.0f, 0.0f);                \
    W16((size_t)(COUT) * (COUT) * 9u, s2, 0.0f); W16((COUT), 0.0f, 0.0f); \
    if ((CIN) != (COUT)) {                                           \
        W16((size_t)(COUT) * (CIN), 1.0f / sqrtf((float)(CIN)), 0.0f);\
        W16((COUT), 0.0f, 0.0f);                                     \
    }                                                                \
} while (0)

    if (h.has_post_quant) {
        W16((size_t)L * L, 1.0f / sqrtf((float)L), 0.0f);
        W16(L, 0.0f, 0.0f);
    }

    const uint32_t C_top = stage_ch[0];
    W16((size_t)C_top * L * 9u, 1.0f / sqrtf((float)(L * 9u)), 0.0f);
    W16(C_top, 0.0f, 0.0f);

    W_RES(C_top, C_top);
    /* Mid attention */
    W16(C_top, 0.0f, 1.0f); W16(C_top, 0.0f, 0.0f);
    for (int k = 0; k < 4; ++k) {
        W16((size_t)C_top * C_top, 1.0f / sqrtf((float)C_top), 0.0f);
        W16(C_top, 0.0f, 0.0f);
    }
    W_RES(C_top, C_top);

    uint32_t prev_c = C_top;
    for (uint32_t s = 0; s < QI_VAE_NUM_STAGES; ++s) {
        uint32_t cur_c = stage_ch[s];
        for (uint32_t r = 0; r < QI_VAE_RES_PER_STAGE; ++r) {
            W_RES((r == 0u) ? prev_c : cur_c, cur_c);
        }
        if (s + 1u < QI_VAE_NUM_STAGES) {
            W16((size_t)cur_c * cur_c * 9u, 1.0f / sqrtf((float)(cur_c * 9u)), 0.0f);
            W16(cur_c, 0.0f, 0.0f);
        }
        prev_c = cur_c;
    }

    W16(prev_c, 0.0f, 1.0f); W16(prev_c, 0.0f, 0.0f);
    W16((size_t)3u * prev_c * 9u, 1.0f / sqrtf((float)(prev_c * 9u)), 0.0f);
    W16(3u, 0.0f, 0.0f);

    off = align_up_v(off, QI_TDB3VAE_PAGE_ALIGN);
    if (vae_pad_to(f, off) != 0) goto fail;

#undef W16
#undef W_RES
    fclose(f);
    return 0;

fail:
    fclose(f);
    remove(path);
    return -5;
}

/* ---- Minimal Safetensors -> .tdb3vae Streaming Converter ---- */

typedef struct {
    char     name[192];
    int      dtype; /* 0=F32, 1=F16, 2=BF16 */
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t s0, s1;
} vae_st_t;

static const char *v_ws(const char *p, const char *e) {
    while (p < e && isspace((unsigned char)*p)) p++;
    return p;
}

static const char *v_str(const char *p, const char *e, char *o, size_t cap) {
    p = v_ws(p, e);
    if (p >= e || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < e && *p != '"') {
        if (*p == '\\' && p + 1 < e) p++;
        if (o && n + 1 < cap) o[n++] = *p;
        p++;
    }
    if (o && cap) o[n] = '\0';
    return (p < e && *p == '"') ? p + 1 : NULL;
}

static const char *v_u64(const char *p, const char *e, uint64_t *v) {
    p = v_ws(p, e);
    if (p >= e || !isdigit((unsigned char)*p)) return NULL;
    uint64_t x = 0;
    while (p < e && isdigit((unsigned char)*p)) { x = x * 10u + (uint64_t)(*p - '0'); p++; }
    if (v) *v = x;
    return p;
}

static const char *v_skip(const char *p, const char *e) {
    p = v_ws(p, e);
    if (p >= e) return NULL;
    if (*p == '"') return v_str(p, e, NULL, 0);
    if (*p == '{' || *p == '[') {
        char o = *p, c = (*p == '{') ? '}' : ']';
        int d = 0;
        while (p < e) {
            if (*p == '"') { p = v_str(p, e, NULL, 0); if (!p) return NULL; continue; }
            if (*p == o) d++; else if (*p == c && --d == 0) return p + 1;
            p++;
        }
        return NULL;
    }
    while (p < e && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static const vae_st_t *v_find(const vae_st_t *arr, size_t n, const char *name) {
    for (size_t i = 0; i < n; ++i) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

static int stream_st_fp16(FILE *in, uint64_t base_off, FILE *out,
                          const vae_st_t *arr, size_t n_arr,
                          const char *name, size_t expected, float def_val,
                          size_t *cur_off) {
    *cur_off = align_up_v(*cur_off, 64u);
    if (vae_pad_to(out, *cur_off) != 0) return -1;

    uint16_t *buf = (uint16_t *)malloc(expected * sizeof(uint16_t));
    if (!buf) return -2;

    const vae_st_t *t = v_find(arr, n_arr, name);
    if (t) {
        size_t total = 1u;
        for (uint32_t d = 0; d < t->ndim; ++d) total *= (size_t)t->shape[d];
        size_t cnt = (total < expected) ? total : expected;
        fseeko(in, (off_t)(base_off + t->s0), SEEK_SET);
        if (t->dtype == 1) {
            if (fread(buf, sizeof(uint16_t), cnt, in) != cnt) { free(buf); return -3; }
        } else if (t->dtype == 0) {
            float *tmp = (float *)malloc(cnt * sizeof(float));
            if (!tmp || fread(tmp, sizeof(float), cnt, in) != cnt) { free(tmp); free(buf); return -3; }
            for (size_t i = 0; i < cnt; ++i) buf[i] = fp32_to_fp16(tmp[i]);
            free(tmp);
        } else {
            uint16_t *tmp = (uint16_t *)malloc(cnt * sizeof(uint16_t));
            if (!tmp || fread(tmp, sizeof(uint16_t), cnt, in) != cnt) { free(tmp); free(buf); return -3; }
            for (size_t i = 0; i < cnt; ++i) buf[i] = fp32_to_fp16(qi_bf16_to_fp32(tmp[i]));
            free(tmp);
        }
        for (size_t i = cnt; i < expected; ++i) buf[i] = fp32_to_fp16(def_val);
    } else {
        uint16_t dv = fp32_to_fp16(def_val);
        for (size_t i = 0; i < expected; ++i) buf[i] = dv;
    }

    int rc = (fwrite(buf, sizeof(uint16_t), expected, out) == expected) ? 0 : -4;
    free(buf);
    if (rc == 0) *cur_off += expected * sizeof(uint16_t);
    return rc;
}

int qi_safetensors_to_tdb3vae(const char *safetensors_path,
                              const char *tdb3vae_path,
                              char *err_buf,
                              size_t err_cap) {
    if (!safetensors_path || !tdb3vae_path) return -1;
    FILE *in = fopen(safetensors_path, "rb");
    if (!in) {
        if (err_buf) snprintf(err_buf, err_cap, "cannot open VAE safetensors: %s", safetensors_path);
        return -2;
    }

    uint64_t hlen = 0;
    if (fread(&hlen, 8, 1, in) != 1 || hlen == 0u || hlen > (32u * 1024u * 1024u)) {
        fclose(in); return -3;
    }
    char *json = (char *)malloc((size_t)hlen + 1u);
    if (!json || fread(json, 1, (size_t)hlen, in) != (size_t)hlen) {
        free(json); fclose(in); return -4;
    }
    json[hlen] = '\0';
    uint64_t data_base = 8u + hlen;

    vae_st_t *items = NULL;
    size_t count = 0, cap = 0;
    const char *p = v_ws(json, json + hlen), *end = json + hlen;
    if (p < end && *p == '{') p++;
    while (p && p < end) {
        p = v_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        char key[192];
        p = v_str(p, end, key, sizeof(key));
        if (!p) break;
        p = v_ws(p, end); if (p < end && *p == ':') p++;
        p = v_ws(p, end);
        if (strcmp(key, "__metadata__") == 0 || *p != '{') { p = v_skip(p, end); continue; }
        p++;
        vae_st_t t;
        memset(&t, 0, sizeof(t));
        snprintf(t.name, sizeof(t.name), "%s", key);
        t.dtype = -1;
        while (p && p < end) {
            p = v_ws(p, end);
            if (p >= end || *p == '}') { if (p < end) p++; break; }
            if (*p == ',') { p++; continue; }
            char fk[64];
            p = v_str(p, end, fk, sizeof(fk)); if (!p) break;
            p = v_ws(p, end); if (p < end && *p == ':') p++;
            p = v_ws(p, end);
            if (strcmp(fk, "dtype") == 0) {
                char dt[16]; p = v_str(p, end, dt, sizeof(dt));
                if (strcmp(dt, "F32") == 0) t.dtype = 0;
                else if (strcmp(dt, "F16") == 0) t.dtype = 1;
                else if (strcmp(dt, "BF16") == 0) t.dtype = 2;
            } else if (strcmp(fk, "shape") == 0 && *p == '[') {
                p++;
                while (p < end) {
                    p = v_ws(p, end);
                    if (*p == ']') { p++; break; }
                    if (*p == ',') { p++; continue; }
                    uint64_t dv = 0; p = v_u64(p, end, &dv); if (!p) break;
                    if (t.ndim < 4u) t.shape[t.ndim++] = dv;
                }
            } else if (strcmp(fk, "data_offsets") == 0 && *p == '[') {
                p++; p = v_u64(p, end, &t.s0); p = v_ws(p, end);
                if (p && *p == ',') p++;
                p = v_u64(p, end, &t.s1);
                while (p && p < end && *p != ']') p++;
                if (p && p < end) p++;
            } else { p = v_skip(p, end); }
        }
        if (t.dtype >= 0) {
            if (count == cap) {
                cap = cap ? cap * 2u : 128u;
                items = (vae_st_t *)realloc(items, cap * sizeof(*items));
            }
            items[count++] = t;
        }
    }
    free(json);

    const vae_st_t *cin_t  = v_find(items, count, "decoder.conv_in.weight");
    const vae_st_t *cout_t = v_find(items, count, "decoder.conv_out.weight");
    if (!cin_t || cin_t->ndim != 4u || !cout_t || cout_t->ndim != 4u) {
        if (err_buf) snprintf(err_buf, err_cap, "missing decoder.conv_in.weight or decoder.conv_out.weight");
        free(items); fclose(in); return -5;
    }

    qi_vae_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, QI_TDB3VAE_MAGIC, 8);
    h.version         = QI_TDB3VAE_VERSION;
    h.latent_channels = (uint32_t)cin_t->shape[1];
    h.base_ch         = (uint32_t)cout_t->shape[1];
    h.ch_mult[0] = 1u; h.ch_mult[1] = 2u; h.ch_mult[2] = 4u; h.ch_mult[3] = 4u;
    h.norm_groups     = (h.base_ch >= 32u) ? 32u : 4u;
    h.has_post_quant  = v_find(items, count, "post_quant_conv.weight") ? 1u : 0u;
    h.norm_eps        = 1e-6f;
    h.data_offset     = QI_TDB3VAE_PAGE_ALIGN;

    const vae_st_t *bn_mean_t = v_find(items, count, "bn.running_mean");
    const vae_st_t *bn_var_t  = v_find(items, count, "bn.running_var");
    if (bn_mean_t && bn_var_t) {
        h.has_bn         = 1u;
        h.bn_eps         = 1e-4f;
        h.scaling_factor = 0.0f;
        h.shift_factor   = 0.0f;
        const vae_st_t *bn_ts[2] = { bn_mean_t, bn_var_t };
        float          *bn_dst[2] = { h.bn_mean, h.bn_var };
        for (int b = 0; b < 2; ++b) {
            size_t cnt = (bn_ts[b]->ndim >= 1u) ? (size_t)bn_ts[b]->shape[0] : 0u;
            if (cnt > QI_VAE_MAX_BN_CH) cnt = QI_VAE_MAX_BN_CH;
            fseeko(in, (off_t)(data_base + bn_ts[b]->s0), SEEK_SET);
            if (bn_ts[b]->dtype == 0) {
                if (fread(bn_dst[b], sizeof(float), cnt, in) != cnt) {
                    free(items); fclose(in); return -5;
                }
            } else {
                uint16_t tmp16[QI_VAE_MAX_BN_CH];
                if (fread(tmp16, sizeof(uint16_t), cnt, in) != cnt) {
                    free(items); fclose(in); return -5;
                }
                for (size_t i = 0; i < cnt; ++i) {
                    bn_dst[b][i] = (bn_ts[b]->dtype == 1)
                        ? qi_fp16_to_fp32(tmp16[i])
                        : qi_bf16_to_fp32(tmp16[i]);
                }
            }
        }
    } else {
        h.has_bn         = 0u;
        h.bn_eps         = 0.0f;
        h.scaling_factor = 0.3611f;
        h.shift_factor   = 0.1159f;
    }

    FILE *out = fopen(tdb3vae_path, "wb");
    if (!out) { free(items); fclose(in); return -6; }
    fwrite(&h, sizeof(h), 1, out);

    size_t cur_off = h.data_offset;
    const uint32_t L = h.latent_channels;
    const uint32_t stage_ch[4] = {
        h.base_ch * 4u, h.base_ch * 4u, h.base_ch * 2u, h.base_ch
    };
    const uint32_t C_top = stage_ch[0];
    char nm[192];

#define S16(NAME, CNT, DEF) do { \
    if (stream_st_fp16(in, data_base, out, items, count, (NAME), (CNT), (DEF), &cur_off) != 0) goto fail; \
} while (0)

#define S_RES(PFX, CIN, COUT) do { \
    snprintf(nm, sizeof(nm), "%s.norm1.weight", (PFX)); S16(nm, (CIN), 1.0f); \
    snprintf(nm, sizeof(nm), "%s.norm1.bias",   (PFX)); S16(nm, (CIN), 0.0f); \
    snprintf(nm, sizeof(nm), "%s.conv1.weight", (PFX)); S16(nm, (size_t)(COUT)*(CIN)*9u, 0.0f); \
    snprintf(nm, sizeof(nm), "%s.conv1.bias",   (PFX)); S16(nm, (COUT), 0.0f); \
    snprintf(nm, sizeof(nm), "%s.norm2.weight", (PFX)); S16(nm, (COUT), 1.0f); \
    snprintf(nm, sizeof(nm), "%s.norm2.bias",   (PFX)); S16(nm, (COUT), 0.0f); \
    snprintf(nm, sizeof(nm), "%s.conv2.weight", (PFX)); S16(nm, (size_t)(COUT)*(COUT)*9u, 0.0f); \
    snprintf(nm, sizeof(nm), "%s.conv2.bias",   (PFX)); S16(nm, (COUT), 0.0f); \
    if ((CIN) != (COUT)) { \
        snprintf(nm, sizeof(nm), "%s.conv_shortcut.weight", (PFX)); S16(nm, (size_t)(COUT)*(CIN), 0.0f); \
        snprintf(nm, sizeof(nm), "%s.conv_shortcut.bias",   (PFX)); S16(nm, (COUT), 0.0f); \
    } \
} while (0)

    if (h.has_post_quant) {
        S16("post_quant_conv.weight", (size_t)L * L, 0.0f);
        S16("post_quant_conv.bias",   L, 0.0f);
    }
    S16("decoder.conv_in.weight", (size_t)C_top * L * 9u, 0.0f);
    S16("decoder.conv_in.bias",   C_top, 0.0f);

    S_RES("decoder.mid_block.resnets.0", C_top, C_top);
    S16("decoder.mid_block.attentions.0.group_norm.weight", C_top, 1.0f);
    S16("decoder.mid_block.attentions.0.group_norm.bias",   C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_q.weight",       (size_t)C_top * C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_q.bias",         C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_k.weight",       (size_t)C_top * C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_k.bias",         C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_v.weight",       (size_t)C_top * C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_v.bias",         C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_out.0.weight",   (size_t)C_top * C_top, 0.0f);
    S16("decoder.mid_block.attentions.0.to_out.0.bias",     C_top, 0.0f);
    S_RES("decoder.mid_block.resnets.1", C_top, C_top);

    uint32_t prev_c = C_top;
    for (uint32_t s = 0; s < QI_VAE_NUM_STAGES; ++s) {
        uint32_t cur_c = stage_ch[s];
        for (uint32_t r = 0; r < QI_VAE_RES_PER_STAGE; ++r) {
            char pfx[96];
            snprintf(pfx, sizeof(pfx), "decoder.up_blocks.%u.resnets.%u", s, r);
            S_RES(pfx, (r == 0u) ? prev_c : cur_c, cur_c);
        }
        if (s + 1u < QI_VAE_NUM_STAGES) {
            snprintf(nm, sizeof(nm), "decoder.up_blocks.%u.upsamplers.0.conv.weight", s);
            S16(nm, (size_t)cur_c * cur_c * 9u, 0.0f);
            snprintf(nm, sizeof(nm), "decoder.up_blocks.%u.upsamplers.0.conv.bias", s);
            S16(nm, cur_c, 0.0f);
        }
        prev_c = cur_c;
    }

    S16("decoder.conv_norm_out.weight", prev_c, 1.0f);
    S16("decoder.conv_norm_out.bias",   prev_c, 0.0f);
    S16("decoder.conv_out.weight",      (size_t)3u * prev_c * 9u, 0.0f);
    S16("decoder.conv_out.bias",        3u, 0.0f);

    cur_off = align_up_v(cur_off, QI_TDB3VAE_PAGE_ALIGN);
    if (vae_pad_to(out, cur_off) != 0) goto fail;

    h.total_bytes = cur_off;
    fseeko(out, 0, SEEK_SET);
    fwrite(&h, sizeof(h), 1, out);

#undef S16
#undef S_RES
    fclose(out);
    free(items);
    fclose(in);
    return 0;

fail:
    if (err_buf) snprintf(err_buf, err_cap, "failed streaming VAE weights");
    fclose(out);
    remove(tdb3vae_path);
    free(items);
    fclose(in);
    return -7;
}
