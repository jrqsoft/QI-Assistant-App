/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_dit.c — Bare-Metal C11 Base-3 Diffusion Transformer (.tdb3v Flash-as-RAM)
 */

#include "qi_dit.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define QI_DIT_NEON 1
#else
#  define QI_DIT_NEON 0
#endif

/* ============================================================================
 * 1. Deterministic PRNG (Xoshiro256** + Box-Muller Gaussian)
 * ============================================================================ */

typedef struct {
    uint64_t s[4];
} qi_rng_t;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void rng_seed(qi_rng_t *r, uint64_t seed) {
    uint64_t x = seed ? seed : UINT64_C(0x5149564953494f4e);
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t rng_next(qi_rng_t *r) {
    uint64_t res = rotl64(r->s[1] * 5u, 7) * 9u;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static float rng_uniform01(qi_rng_t *r) {
    /* Strictly in (0, 1) for safe log() in Box-Muller */
    return ((float)(rng_next(r) >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

static void rng_fill_normal(qi_rng_t *r, float *dst, size_t n, float std) {
    size_t i = 0;
    while (i < n) {
        float u1 = rng_uniform01(r);
        float u2 = rng_uniform01(r);
        float mag = std * sqrtf(-2.0f * logf(u1));
        float ang = 2.0f * (float)M_PI * u2;
        dst[i++] = mag * cosf(ang);
        if (i < n) dst[i++] = mag * sinf(ang);
    }
}

/* ============================================================================
 * 2. Scalar / Vector Primitives (RMSNorm, LayerNorm, SiLU, adaLN, Linear FP32)
 * ============================================================================ */

static inline float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static void rms_norm_vec(float *x, const float *w, uint32_t dim, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)dim) + eps);
    if (w) {
        for (uint32_t i = 0; i < dim; ++i) x[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0; i < dim; ++i) x[i] *= inv;
    }
}

/* Unweighted LayerNorm + adaLN shift/scale: y = LN(x) * (1 + scale) + shift */
static void adaln_modulate_tokens(const float *x, uint32_t n_tokens, uint32_t dim,
                                  const float *shift, const float *scale,
                                  float eps, float *out) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float *xt = x + (size_t)t * dim;
        float *ot = out + (size_t)t * dim;
        double mean = 0.0;
        for (uint32_t i = 0; i < dim; ++i) mean += xt[i];
        mean /= (double)dim;
        double var = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            double d = xt[i] - mean;
            var += d * d;
        }
        float inv = 1.0f / sqrtf((float)(var / (double)dim) + eps);
        for (uint32_t i = 0; i < dim; ++i) {
            float nrm = (xt[i] - (float)mean) * inv;
            ot[i] = nrm * (1.0f + scale[i]) + shift[i];
        }
    }
}

/* Residual gated add: dst[t, i] += gate[i] * delta[t, i] */
static void gated_residual_add(float *dst, const float *delta, const float *gate,
                               uint32_t n_tokens, uint32_t dim) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
        float *d = dst + (size_t)t * dim;
        const float *s = delta + (size_t)t * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            d[i] += gate[i] * s[i];
        }
    }
}

/* Small FP32 linear projection for input/output/time heads (<2% of FLOPs) */
static void fp32_linear_batch(const float *W, const float *bias,
                              const float *X, uint32_t n_tokens,
                              uint32_t in_dim, uint32_t out_dim, float *Y) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float *xt = X + (size_t)t * in_dim;
        float *yt = Y + (size_t)t * out_dim;
        for (uint32_t r = 0; r < out_dim; ++r) {
            const float *wr = W + (size_t)r * in_dim;
            float acc = bias ? bias[r] : 0.0f;
            for (uint32_t c = 0; c < in_dim; ++c) acc += wr[c] * xt[c];
            yt[r] = acc;
        }
    }
}

/* Exact IEEE-754 FP16 <-> FP32 conversion for lossless global modulation / txt_in */
static inline float dit_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t dit_f32_to_f16(float f) {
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
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

static void fp16_linear_batch(const uint16_t *W16, const float *bias,
                              const float *X, uint32_t n_tokens,
                              uint32_t in_dim, uint32_t out_dim, float *Y) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float *xt = X + (size_t)t * in_dim;
        float *yt = Y + (size_t)t * out_dim;
        for (uint32_t r = 0; r < out_dim; ++r) {
            const uint16_t *wr = W16 + (size_t)r * in_dim;
            float acc = bias ? bias[r] : 0.0f;
            for (uint32_t c = 0; c < in_dim; ++c) acc += dit_f16_to_f32(wr[c]) * xt[c];
            yt[r] = acc;
        }
    }
}

typedef struct {
    const uint16_t *W16;
    const float    *bias;
    const float    *X;
    uint32_t        n_tokens;
    uint32_t        in_dim;
    uint32_t        out_dim;
    float          *Y;
} fp16_lin_ctx_t;

static void fp16_lin_rows_worker(uint32_t r_start, uint32_t r_end, uint32_t tid, void *arg) {
    (void)tid;
    const fp16_lin_ctx_t *c = (const fp16_lin_ctx_t *)arg;
    const uint32_t in_d  = c->in_dim;
    const uint32_t out_d = c->out_dim;
    const uint32_t M     = c->n_tokens;
    /* Row-outer: read each FP16 weight row ONCE from Flash/RAM, reuse across all M tokens! */
    float *w_row = (float *)malloc((size_t)in_d * sizeof(float));
    if (!w_row) return;
    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint16_t *wr = c->W16 + (size_t)r * in_d;
        for (uint32_t k = 0; k < in_d; ++k) w_row[k] = dit_f16_to_f32(wr[k]);
        float b = c->bias ? c->bias[r] : 0.0f;
        for (uint32_t t = 0; t < M; ++t) {
            const float *xt = c->X + (size_t)t * in_d;
            float acc = b;
            for (uint32_t k = 0; k < in_d; ++k) acc += w_row[k] * xt[k];
            c->Y[(size_t)t * out_d + r] = acc;
        }
    }
    free(w_row);
}

static void fp16_linear_parallel(const uint16_t *W16, const float *bias,
                                 const float *X, uint32_t n_tokens,
                                 uint32_t in_dim, uint32_t out_dim,
                                 uint32_t n_threads, float *Y) {
    if (n_threads <= 1u || out_dim < 64u) {
        fp16_linear_batch(W16, bias, X, n_tokens, in_dim, out_dim, Y);
        return;
    }
    fp16_lin_ctx_t ctx = { W16, bias, X, n_tokens, in_dim, out_dim, Y };
    qi_b3_parallel_for(out_dim, n_threads, fp16_lin_rows_worker, &ctx);
}

/* ============================================================================
 * 3. Timestep Sinusoidal Embedding, 4-Axis RoPE, and Bidirectional FlashAttention
 * ============================================================================ */

void qi_dit_timestep_embed(float timestep, float *out_256) {
    const float t_scaled = timestep * 1000.0f;
    const uint32_t half = 128u;
    const float log_max = logf(10000.0f);
    for (uint32_t i = 0; i < half; ++i) {
        float freq = expf(-log_max * (float)i / (float)half);
        float arg = t_scaled * freq;
        out_256[i]        = cosf(arg);
        out_256[i + half] = sinf(arg);
    }
}

static void dit_build_rope4d_table(uint32_t n_tokens, uint32_t head_dim,
                                   const qi_rope4d_pos_t *pos, float theta,
                                   float *cos_tab, float *sin_tab) {
    const uint32_t axis_dim  = head_dim / 4u;
    const uint32_t half_axis = axis_dim / 2u;
    const uint32_t half_hd   = head_dim / 2u;
    const float log_theta = logf(theta > 1.0f ? theta : 10000.0f);

    float inv_freq[64];
    for (uint32_t i = 0; i < half_axis && i < 64u; ++i) {
        inv_freq[i] = expf(-log_theta * (2.0f * (float)i) / (float)axis_dim);
    }

    for (uint32_t tok = 0; tok < n_tokens; ++tok) {
        int32_t coords[4] = { pos[tok].t, pos[tok].h, pos[tok].w, pos[tok].l };
        float *ct = cos_tab + (size_t)tok * half_hd;
        float *st = sin_tab + (size_t)tok * half_hd;
        for (uint32_t ax = 0; ax < 4u; ++ax) {
            float p = (float)coords[ax];
            float *ca = ct + ax * half_axis;
            float *sa = st + ax * half_axis;
            if (p == 0.0f) {
                for (uint32_t i = 0; i < half_axis; ++i) { ca[i] = 1.0f; sa[i] = 0.0f; }
            } else {
                for (uint32_t i = 0; i < half_axis; ++i) {
                    float ang = p * inv_freq[i];
                    ca[i] = cosf(ang);
                    sa[i] = sinf(ang);
                }
            }
        }
    }
}

static void dit_apply_rope4d_table(float *q_or_k, uint32_t n_tokens, uint32_t n_heads,
                                   uint32_t head_dim, const float *cos_tab, const float *sin_tab) {
    const uint32_t half_hd = head_dim / 2u;
    for (uint32_t tok = 0; tok < n_tokens; ++tok) {
        const float *ct = cos_tab + (size_t)tok * half_hd;
        const float *st = sin_tab + (size_t)tok * half_hd;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *v = q_or_k + ((size_t)tok * n_heads + h) * head_dim;
            for (uint32_t i = 0; i < half_hd; ++i) {
                float c = ct[i], s = st[i];
                float v0 = v[2u * i];
                float v1 = v[2u * i + 1u];
                v[2u * i]      = v0 * c - v1 * s;
                v[2u * i + 1u] = v0 * s + v1 * c;
            }
        }
    }
}

void qi_dit_apply_rope4d(float *q_or_k, uint32_t n_tokens, uint32_t n_heads,
                         uint32_t head_dim, const qi_rope4d_pos_t *pos, float theta) {
    const uint32_t half_hd = head_dim / 2u;
    float *ct = (float *)malloc((size_t)n_tokens * half_hd * sizeof(float));
    float *st = (float *)malloc((size_t)n_tokens * half_hd * sizeof(float));
    if (!ct || !st) { free(ct); free(st); return; }
    dit_build_rope4d_table(n_tokens, head_dim, pos, theta, ct, st);
    dit_apply_rope4d_table(q_or_k, n_tokens, n_heads, head_dim, ct, st);
    free(ct);
    free(st);
}

/*
 * Bidirectional Tiled FlashAttention (Online Softmax, O(TILE_KV) scratch RAM, Multithreaded!):
 * Splits attention heads across all worker cores with zero contention!
 */
#define QI_ATTN_TILE_KV 64u

typedef struct {
    const float *Q, *K, *V;
    uint32_t     n_tokens, n_heads, head_dim;
    float       *O;
} dit_attn_ctx_t;

static void dit_attn_heads_worker(uint32_t h_start, uint32_t h_end, uint32_t tid, void *arg) {
    (void)tid;
    const dit_attn_ctx_t *c = (const dit_attn_ctx_t *)arg;
    const uint32_t N  = c->n_tokens;
    const uint32_t HD = c->head_dim;
    const float scale = 1.0f / sqrtf((float)HD);
    const size_t row_stride = (size_t)c->n_heads * HD;
    float scores[QI_ATTN_TILE_KV];

    for (uint32_t h = h_start; h < h_end; ++h) {
        const size_t h_off = (size_t)h * HD;
        for (uint32_t qi = 0; qi < N; ++qi) {
            const float *q = c->Q + (size_t)qi * row_stride + h_off;
            float *o = c->O + (size_t)qi * row_stride + h_off;
            memset(o, 0, (size_t)HD * sizeof(float));

            float m_i = -1e30f;
            float l_i = 0.0f;

            for (uint32_t k0 = 0; k0 < N; k0 += QI_ATTN_TILE_KV) {
                uint32_t k_end = k0 + QI_ATTN_TILE_KV;
                if (k_end > N) k_end = N;
                uint32_t tile_n = k_end - k0;

                float tile_max = -1e30f;
                for (uint32_t j = 0; j < tile_n; ++j) {
                    const float *k = c->K + (size_t)(k0 + j) * row_stride + h_off;
                    float dot = 0.0f;
                    uint32_t d = 0u;
#if QI_DIT_NEON
                    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                    for (; d + 8u <= HD; d += 8u) {
                        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),      vld1q_f32(k + d));
                        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4u), vld1q_f32(k + d + 4u));
                    }
                    dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
                    for (; d < HD; ++d) dot += q[d] * k[d];
                    float s = dot * scale;
                    scores[j] = s;
                    if (s > tile_max) tile_max = s;
                }

                float m_new = (tile_max > m_i) ? tile_max : m_i;
                float alpha = expf(m_i - m_new);
                if (l_i > 0.0f) {
                    uint32_t d = 0u;
#if QI_DIT_NEON
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (; d + 4u <= HD; d += 4u) {
                        vst1q_f32(o + d, vmulq_f32(vld1q_f32(o + d), va));
                    }
#endif
                    for (; d < HD; ++d) o[d] *= alpha;
                    l_i *= alpha;
                }

                for (uint32_t j = 0; j < tile_n; ++j) {
                    float p = expf(scores[j] - m_new);
                    l_i += p;
                    const float *v = c->V + (size_t)(k0 + j) * row_stride + h_off;
                    uint32_t d = 0u;
#if QI_DIT_NEON
                    float32x4_t vp = vdupq_n_f32(p);
                    for (; d + 8u <= HD; d += 8u) {
                        vst1q_f32(o + d,      vfmaq_f32(vld1q_f32(o + d),      vld1q_f32(v + d),      vp));
                        vst1q_f32(o + d + 4u, vfmaq_f32(vld1q_f32(o + d + 4u), vld1q_f32(v + d + 4u), vp));
                    }
#endif
                    for (; d < HD; ++d) o[d] += p * v[d];
                }
                m_i = m_new;
            }

            float inv_l = (l_i > 1e-12f) ? (1.0f / l_i) : 0.0f;
            for (uint32_t d = 0; d < HD; ++d) o[d] *= inv_l;
        }
    }
}

static void dit_tiled_attention_mt(const float *Q, const float *K, const float *V,
                                   uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
                                   uint32_t n_threads, float *O) {
    dit_attn_ctx_t ctx = { Q, K, V, n_tokens, n_heads, head_dim, O };
    qi_b3_parallel_for(n_heads, n_threads, dit_attn_heads_worker, &ctx);
}

void qi_dit_tiled_attention(const float *Q, const float *K, const float *V,
                            uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
                            float *O) {
    dit_tiled_attention_mt(Q, K, V, n_tokens, n_heads, head_dim, 1u, O);
}

/*
 * FlowMatch Euler Sigma Schedule:
 *  - If flow_shift == 0: FLUX.2 Klein empirical mu shift based on image_seq_len & steps
 *  - If flow_shift >  0: Fixed FlowMatch shift `s * t / (1 + (s - 1) * t)` (Z-Image/Wan)
 */
void qi_dit_build_sigmas(uint32_t steps, uint32_t img_seq_len, float flow_shift,
                         float *out_sigmas) {
    if (steps == 0u) steps = 4u;

    float mu = 0.0f;
    if (flow_shift <= 0.0f) {
        /* Exact Black Forest Labs FLUX.2 empirical mu schedule */
        const float a1 = 8.73809524e-05f, b1 = 1.89833333f;
        const float a2 = 0.00016927f,     b2 = 0.45666666f;
        float seq = (float)img_seq_len;
        if (img_seq_len > 4300u) {
            mu = a2 * seq + b2;
        } else {
            float m_200 = a2 * seq + b2;
            float m_10  = a1 * seq + b1;
            float a = (m_200 - m_10) / 190.0f;
            float b = m_200 - 200.0f * a;
            mu = a * (float)steps + b;
        }
    }

    for (uint32_t i = 0; i <= steps; ++i) {
        if (i == steps) {
            out_sigmas[i] = 0.0f;
        } else {
            float t = 1.0f - (float)i / (float)steps;
            if (i == 0u) {
                out_sigmas[i] = 1.0f;
            } else if (flow_shift <= 0.0f) {
                float emu = expf(mu);
                out_sigmas[i] = emu / (emu + (1.0f / t - 1.0f));
            } else {
                out_sigmas[i] = (flow_shift * t) / (1.0f + (flow_shift - 1.0f) * t);
            }
        }
    }
}

void qi_dit_encode_prompt_fallback(const char *prompt, uint32_t n_txt,
                                   uint32_t text_dim, float *out_txt_emb) {
    uint64_t h = UINT64_C(14695981039346656037);
    if (prompt) {
        for (const unsigned char *p = (const unsigned char *)prompt; *p; ++p) {
            h ^= (uint64_t)(*p);
            h *= UINT64_C(1099511628211);
        }
    }
    qi_rng_t rng;
    rng_seed(&rng, h);
    rng_fill_normal(&rng, out_txt_emb, (size_t)n_txt * text_dim, 0.25f);
}

/* ============================================================================
 * 4. .tdb3v Layout Calculator, Zero-Copy mmap Loader & Preset Creator
 * ============================================================================ */

static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static size_t compute_payload_layout(const qi_dit_header_t *h, qi_dit_model_t *m,
                                     uint8_t *base) {
    const uint32_t D  = h->dim;
    const uint32_t M  = h->mlp_dim;
    const uint32_t HD = h->head_dim;
    const uint32_t TD = h->text_dim;
    const uint32_t PD = qi_dit_patch_dim(h);
    const qi_b3_fmt_t fmt = (qi_b3_fmt_t)h->b3_fmt;
    const uint32_t b3_layout = (h->flags & QI_TDB3V_FLAG_TILE16_256B)
                             ? (uint32_t)QI_B3_LAYOUT_TILE16_256B
                             : (uint32_t)QI_B3_LAYOUT_ROW_MAJOR;

    size_t off = (size_t)h->data_offset;

#define MAP_F32(FIELD, COUNT) do {                                   \
    off = align_up(off, 64u);                                        \
    if (m && base) (FIELD) = (const float *)(base + off);            \
    off += (size_t)(COUNT) * sizeof(float);                          \
} while (0)

#define MAP_F16(FIELD, COUNT) do {                                   \
    off = align_up(off, 64u);                                        \
    if (m && base) (FIELD) = (const uint16_t *)(base + off);         \
    off += (size_t)(COUNT) * sizeof(uint16_t);                       \
} while (0)

#define MAP_B3(FIELD, ROWS, COLS) do {                               \
    off = align_up(off, 64u);                                        \
    if (m && base) {                                                 \
        (FIELD).rows   = (ROWS);                                     \
        (FIELD).cols   = (COLS);                                     \
        (FIELD).fmt    = fmt;                                        \
        (FIELD).blocks = (const void *)(base + off);                 \
        (FIELD).layout = b3_layout;                                  \
    }                                                                \
    off += qi_b3_mat_bytes((ROWS), (COLS), fmt);                     \
} while (0)

    /* Global heads (FP32 small heads + FP16 lossless large txt_in & FLUX.2 shared modulations) */
    if (m && base) {
        MAP_F32(m->img_in_w, (size_t)D * PD);
        MAP_F32(m->img_in_b, D);
        MAP_F32(m->time_w1,  (size_t)D * 256u);
        MAP_F32(m->time_b1,  D);
        MAP_F32(m->time_w2,  (size_t)D * D);
        MAP_F32(m->time_b2,  D);
        MAP_F32(m->final_proj_w, (size_t)PD * D);
        MAP_F32(m->final_proj_b, PD);

        off = align_up(off, QI_TDB3V_PAGE_ALIGN);
        size_t mod_start = off;
        MAP_F16(m->txt_in_w,         (size_t)D * TD);
        MAP_F32(m->txt_in_b,         D);
        MAP_F16(m->double_mod_img_w, (size_t)(6u * D) * D);
        MAP_F16(m->double_mod_txt_w, (size_t)(6u * D) * D);
        MAP_F16(m->single_mod_w,     (size_t)(3u * D) * D);
        MAP_F16(m->final_mod_w,      (size_t)(2u * D) * D);
        m->global_mod_start = mod_start;
        m->global_mod_len   = off - mod_start;
    } else {
        off = align_up(off, 64u) + (size_t)D * PD * sizeof(float);
        off = align_up(off, 64u) + (size_t)D * sizeof(float);
        off = align_up(off, 64u) + (size_t)D * 256u * sizeof(float);
        off = align_up(off, 64u) + (size_t)D * sizeof(float);
        off = align_up(off, 64u) + (size_t)D * D * sizeof(float);
        off = align_up(off, 64u) + (size_t)D * sizeof(float);
        off = align_up(off, 64u) + (size_t)PD * D * sizeof(float);
        off = align_up(off, 64u) + (size_t)PD * sizeof(float);

        off = align_up(off, QI_TDB3V_PAGE_ALIGN);
        off = align_up(off, 64u) + (size_t)D * TD * sizeof(uint16_t);
        off = align_up(off, 64u) + (size_t)D * sizeof(float);
        off = align_up(off, 64u) + (size_t)(6u * D) * D * sizeof(uint16_t);
        off = align_up(off, 64u) + (size_t)(6u * D) * D * sizeof(uint16_t);
        off = align_up(off, 64u) + (size_t)(3u * D) * D * sizeof(uint16_t);
        off = align_up(off, 64u) + (size_t)(2u * D) * D * sizeof(uint16_t);
    }

    /* Double-stream MMDiT blocks (4 KB page-aligned per block for Flash-as-RAM streaming!) */
    for (uint32_t i = 0; i < h->n_double_blocks; ++i) {
        off = align_up(off, QI_TDB3V_PAGE_ALIGN);
        size_t b_start = off;
        qi_dit_double_block_t *blk = (m && m->double_blocks) ? &m->double_blocks[i] : NULL;
        if (blk && base) {
            MAP_F32(blk->img_q_norm, HD);
            MAP_F32(blk->img_k_norm, HD);
            MAP_F32(blk->txt_q_norm, HD);
            MAP_F32(blk->txt_k_norm, HD);

            MAP_B3(blk->img_qkv,      3u * D, D);
            MAP_B3(blk->img_proj,     D,      D);
            MAP_B3(blk->img_mlp_gate, M,      D);
            MAP_B3(blk->img_mlp_up,   M,      D);
            MAP_B3(blk->img_mlp_down, D,      M);

            MAP_B3(blk->txt_qkv,      3u * D, D);
            MAP_B3(blk->txt_proj,     D,      D);
            MAP_B3(blk->txt_mlp_gate, M,      D);
            MAP_B3(blk->txt_mlp_up,   M,      D);
            MAP_B3(blk->txt_mlp_down, D,      M);

            blk->mmap_start = b_start;
            blk->mmap_len   = off - b_start;
        } else {
            off = align_up(off, 64u) + (size_t)HD * sizeof(float);
            off = align_up(off, 64u) + (size_t)HD * sizeof(float);
            off = align_up(off, 64u) + (size_t)HD * sizeof(float);
            off = align_up(off, 64u) + (size_t)HD * sizeof(float);

            off = align_up(off, 64u) + qi_b3_mat_bytes(3u * D, D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(D,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(M,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(M,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(D,      M, fmt);

            off = align_up(off, 64u) + qi_b3_mat_bytes(3u * D, D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(D,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(M,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(M,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(D,      M, fmt);
        }
    }

    /* Single-stream DiT blocks (4 KB page-aligned per block for Flash-as-RAM streaming!) */
    for (uint32_t i = 0; i < h->n_single_blocks; ++i) {
        off = align_up(off, QI_TDB3V_PAGE_ALIGN);
        size_t b_start = off;
        qi_dit_single_block_t *blk = (m && m->single_blocks) ? &m->single_blocks[i] : NULL;
        if (blk && base) {
            MAP_F32(blk->q_norm, HD);
            MAP_F32(blk->k_norm, HD);

            MAP_B3(blk->qkv,      3u * D, D);
            MAP_B3(blk->proj,     D,      D);
            MAP_B3(blk->mlp_gate, M,      D);
            MAP_B3(blk->mlp_up,   M,      D);
            MAP_B3(blk->mlp_down, D,      M);

            blk->mmap_start = b_start;
            blk->mmap_len   = off - b_start;
        } else {
            off = align_up(off, 64u) + (size_t)HD * sizeof(float);
            off = align_up(off, 64u) + (size_t)HD * sizeof(float);

            off = align_up(off, 64u) + qi_b3_mat_bytes(3u * D, D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(D,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(M,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(M,      D, fmt);
            off = align_up(off, 64u) + qi_b3_mat_bytes(D,      M, fmt);
        }
    }

#undef MAP_F32
#undef MAP_F16
#undef MAP_B3
    return align_up(off, QI_TDB3V_PAGE_ALIGN);
}

int qi_dit_open(const char *path, qi_dit_model_t *m) {
    if (!path || !m) return -1;
    memset(m, 0, sizeof(*m));
    m->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(qi_dit_header_t)) {
        close(fd);
        return -3;
    }

    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return -4;
    }

    qi_dit_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, QI_TDB3V_MAGIC, 7) != 0 || hdr.version != QI_TDB3V_VERSION) {
        munmap(base, (size_t)st.st_size);
        close(fd);
        return -5;
    }
    if ((hdr.dim % 64u) != 0u || (hdr.mlp_dim % 64u) != 0u ||
        (hdr.head_dim % 4u) != 0u || hdr.n_heads * hdr.head_dim != hdr.dim) {
        munmap(base, (size_t)st.st_size);
        close(fd);
        return -6;
    }

    size_t expected = compute_payload_layout(&hdr, NULL, NULL);
    if ((size_t)st.st_size < expected) {
        munmap(base, (size_t)st.st_size);
        close(fd);
        return -7;
    }

    m->hdr = hdr;
    m->fd = fd;
    m->mmap_base = base;
    m->mmap_size = (size_t)st.st_size;

    if (hdr.n_double_blocks > 0u) {
        m->double_blocks = (qi_dit_double_block_t *)calloc(hdr.n_double_blocks, sizeof(*m->double_blocks));
        if (!m->double_blocks) { qi_dit_close(m); return -8; }
    }
    if (hdr.n_single_blocks > 0u) {
        m->single_blocks = (qi_dit_single_block_t *)calloc(hdr.n_single_blocks, sizeof(*m->single_blocks));
        if (!m->single_blocks) { qi_dit_close(m); return -8; }
    }

    compute_payload_layout(&hdr, m, (uint8_t *)base);
    madvise(base, m->mmap_size, MADV_SEQUENTIAL);
    return 0;
}

void qi_dit_close(qi_dit_model_t *m) {
    if (!m) return;
    free(m->double_blocks);
    free(m->single_blocks);
    if (m->mmap_base && m->mmap_size > 0u) {
        madvise(m->mmap_base, m->mmap_size, MADV_DONTNEED);
        munmap(m->mmap_base, m->mmap_size);
    }
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

static int write_zeros(FILE *f, size_t n) {
    static const uint8_t z[4096] = {0};
    while (n > 0u) {
        size_t chunk = (n > sizeof(z)) ? sizeof(z) : n;
        if (fwrite(z, 1, chunk, f) != chunk) return -1;
        n -= chunk;
    }
    return 0;
}

static int pad_file_to(FILE *f, size_t target_off) {
    long cur = ftell(f);
    if (cur < 0 || (size_t)cur > target_off) return -1;
    return write_zeros(f, target_off - (size_t)cur);
}

static int write_rand_f32(FILE *f, qi_rng_t *rng, size_t count, float std, float add_const) {
    float buf[1024];
    size_t rem = count;
    while (rem > 0u) {
        size_t chunk = (rem > 1024u) ? 1024u : rem;
        rng_fill_normal(rng, buf, chunk, std);
        if (add_const != 0.0f) {
            for (size_t i = 0; i < chunk; ++i) buf[i] += add_const;
        }
        if (fwrite(buf, sizeof(float), chunk, f) != chunk) return -1;
        rem -= chunk;
    }
    return 0;
}

static int write_rand_f16(FILE *f, qi_rng_t *rng, size_t count, float std, float add_const) {
    float    fbuf[1024];
    uint16_t hbuf[1024];
    size_t rem = count;
    while (rem > 0u) {
        size_t chunk = (rem > 1024u) ? 1024u : rem;
        rng_fill_normal(rng, fbuf, chunk, std);
        for (size_t i = 0; i < chunk; ++i) {
            hbuf[i] = dit_f32_to_f16(fbuf[i] + add_const);
        }
        if (fwrite(hbuf, sizeof(uint16_t), chunk, f) != chunk) return -1;
        rem -= chunk;
    }
    return 0;
}

static int write_rand_b3_mat(FILE *f, qi_rng_t *rng, uint32_t rows, uint32_t cols,
                             qi_b3_fmt_t fmt, float std) {
    float *row_f = (float *)malloc((size_t)cols * sizeof(float));
    size_t row_bytes = qi_b3_mat_bytes(1u, cols, fmt);
    void *row_q = malloc(row_bytes);
    if (!row_f || !row_q) { free(row_f); free(row_q); return -1; }

    int rc = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        rng_fill_normal(rng, row_f, cols, std);
        if (fmt == QI_B3_FMT_B3_9) {
            qi_b3_quantize_row_9(row_f, cols, (qi_b3_block9_t *)row_q);
        } else {
            qi_b3_quantize_row_27(row_f, cols, (qi_b3_block27_t *)row_q);
        }
        if (fwrite(row_q, 1, row_bytes, f) != row_bytes) { rc = -1; break; }
    }
    free(row_f);
    free(row_q);
    return rc;
}

int qi_dit_create_preset(const char *path, const char *preset, qi_b3_fmt_t fmt, uint64_t seed) {
    if (!path || !preset) return -1;

    qi_dit_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, QI_TDB3V_MAGIC, 8);
    h.version     = QI_TDB3V_VERSION;
    h.b3_fmt      = (uint32_t)fmt;
    h.data_offset = QI_TDB3V_PAGE_ALIGN;
    h.rms_eps     = 1e-6f;
    h.vae_scale   = 0.3611f;
    h.vae_shift   = 0.1159f;
    h.patch_size  = 2u;

    if (strcmp(preset, "tiny") == 0) {
        h.arch            = QI_DIT_ARCH_FLUX2_KLEIN;
        h.dim             = 128u;
        h.mlp_dim         = 384u;
        h.n_heads         = 4u;
        h.head_dim        = 32u;
        h.n_double_blocks = 1u;
        h.n_single_blocks = 2u;
        h.text_dim        = 128u;
        h.latent_channels = 16u;
        h.default_steps   = 4u;
        h.rope_theta      = 2000.0f;
        h.flow_shift      = 0.0f;
        h.flags           = QI_TDB3V_FLAG_VIDEO_CAPABLE | QI_TDB3V_FLAG_PARALLEL_SINGLE;
    } else if (strcmp(preset, "mini") == 0) {
        h.arch            = QI_DIT_ARCH_FLUX2_KLEIN;
        h.dim             = 384u;
        h.mlp_dim         = 1152u;
        h.n_heads         = 6u;
        h.head_dim        = 64u;
        h.n_double_blocks = 2u;
        h.n_single_blocks = 4u;
        h.text_dim        = 384u;
        h.latent_channels = 16u;
        h.default_steps   = 4u;
        h.rope_theta      = 2000.0f;
        h.flow_shift      = 0.0f;
        h.flags           = QI_TDB3V_FLAG_VIDEO_CAPABLE | QI_TDB3V_FLAG_PARALLEL_SINGLE;
    } else if (strcmp(preset, "video-mini") == 0) {
        h.arch            = QI_DIT_ARCH_VIDEO_DIT;
        h.dim             = 256u;
        h.mlp_dim         = 768u;
        h.n_heads         = 4u;
        h.head_dim        = 64u;
        h.n_double_blocks = 1u;
        h.n_single_blocks = 3u;
        h.text_dim        = 256u;
        h.latent_channels = 16u;
        h.default_steps   = 4u;
        h.rope_theta      = 10000.0f;
        h.flow_shift      = 3.0f;
        h.flags           = QI_TDB3V_FLAG_VIDEO_CAPABLE | QI_TDB3V_FLAG_PARALLEL_SINGLE;
    } else if (strcmp(preset, "flux2-klein-4b") == 0) {
        /* Exact Black Forest Labs FLUX.2-klein-4B architecture constants */
        h.arch            = QI_DIT_ARCH_FLUX2_KLEIN;
        h.dim             = 3072u;
        h.mlp_dim         = 9216u;
        h.n_heads         = 24u;
        h.head_dim        = 128u;
        h.n_double_blocks = 5u;
        h.n_single_blocks = 20u;
        h.text_dim        = 7680u;
        h.latent_channels = 32u;
        h.default_steps   = 4u;
        h.rope_theta      = 2000.0f;
        h.vae_scale       = 0.0f; /* FLUX.2 32-ch VAE uses BatchNorm2d */
        h.vae_shift       = 0.0f;
        h.flow_shift      = 0.0f;
        h.flags           = QI_TDB3V_FLAG_VIDEO_CAPABLE | QI_TDB3V_FLAG_PARALLEL_SINGLE;
    } else if (strcmp(preset, "zimage-turbo") == 0) {
        /* Exact Tongyi-MAI Z-Image-Turbo S3-DiT architecture constants */
        h.arch            = QI_DIT_ARCH_S3_DIT;
        h.dim             = 3840u;
        h.mlp_dim         = 10240u;
        h.n_heads         = 30u;
        h.head_dim        = 128u;
        h.n_double_blocks = 0u;
        h.n_single_blocks = 30u;
        h.text_dim        = 2560u;
        h.latent_channels = 16u;
        h.default_steps   = 8u;
        h.rope_theta      = 256.0f;
        h.flow_shift      = 3.0f;
        h.flags           = QI_TDB3V_FLAG_VIDEO_CAPABLE;
    } else {
        return -2;
    }

    h.total_bytes = compute_payload_layout(&h, NULL, NULL);

    FILE *f = fopen(path, "wb");
    if (!f) return -3;

    if (fwrite(&h, sizeof(h), 1, f) != 1) { fclose(f); return -4; }

    qi_rng_t rng;
    rng_seed(&rng, seed ? seed : 42u);

    const uint32_t D  = h.dim;
    const uint32_t M  = h.mlp_dim;
    const uint32_t HD = h.head_dim;
    const uint32_t TD = h.text_dim;
    const uint32_t PD = qi_dit_patch_dim(&h);
    const float w_std = 1.0f / sqrtf((float)D);
    size_t off = h.data_offset;

#define W_F32(CNT, STD, ADD) do {                                    \
    off = align_up(off, 64u);                                        \
    if (pad_file_to(f, off) != 0) goto fail;                         \
    if (write_rand_f32(f, &rng, (CNT), (STD), (ADD)) != 0) goto fail;\
    off += (size_t)(CNT) * sizeof(float);                            \
} while (0)

#define W_F16(CNT, STD, ADD) do {                                    \
    off = align_up(off, 64u);                                        \
    if (pad_file_to(f, off) != 0) goto fail;                         \
    if (write_rand_f16(f, &rng, (CNT), (STD), (ADD)) != 0) goto fail;\
    off += (size_t)(CNT) * sizeof(uint16_t);                         \
} while (0)

#define W_B3(R, C, STD) do {                                         \
    off = align_up(off, 64u);                                        \
    if (pad_file_to(f, off) != 0) goto fail;                         \
    if (write_rand_b3_mat(f, &rng, (R), (C), fmt, (STD)) != 0) goto fail; \
    off += qi_b3_mat_bytes((R), (C), fmt);                           \
} while (0)

    /* Small FP32 global heads */
    W_F32((size_t)D * PD, 1.0f / sqrtf((float)PD), 0.0f);
    W_F32(D, 0.01f, 0.0f);
    W_F32((size_t)D * 256u, 0.05f, 0.0f);
    W_F32(D, 0.01f, 0.0f);
    W_F32((size_t)D * D, w_std, 0.0f);
    W_F32(D, 0.01f, 0.0f);
    W_F32((size_t)PD * D, w_std, 0.0f);
    W_F32(PD, 0.01f, 0.0f);

    /* Page-aligned FP16 txt_in + FLUX.2 shared global modulation matrices */
    off = align_up(off, QI_TDB3V_PAGE_ALIGN);
    W_F16((size_t)D * TD, 1.0f / sqrtf((float)TD), 0.0f);
    W_F32(D, 0.01f, 0.0f);
    W_F16((size_t)(6u * D) * D, 0.02f * w_std, 0.0f);
    W_F16((size_t)(6u * D) * D, 0.02f * w_std, 0.0f);
    W_F16((size_t)(3u * D) * D, 0.02f * w_std, 0.0f);
    W_F16((size_t)(2u * D) * D, 0.02f * w_std, 0.0f);

    for (uint32_t i = 0; i < h.n_double_blocks; ++i) {
        off = align_up(off, QI_TDB3V_PAGE_ALIGN);
        W_F32(HD, 0.0f, 1.0f);
        W_F32(HD, 0.0f, 1.0f);
        W_F32(HD, 0.0f, 1.0f);
        W_F32(HD, 0.0f, 1.0f);

        W_B3(3u * D, D, w_std);
        W_B3(D,      D, w_std);
        W_B3(M,      D, w_std);
        W_B3(M,      D, w_std);
        W_B3(D,      M, 1.0f / sqrtf((float)M));

        W_B3(3u * D, D, w_std);
        W_B3(D,      D, w_std);
        W_B3(M,      D, w_std);
        W_B3(M,      D, w_std);
        W_B3(D,      M, 1.0f / sqrtf((float)M));
    }

    for (uint32_t i = 0; i < h.n_single_blocks; ++i) {
        off = align_up(off, QI_TDB3V_PAGE_ALIGN);
        W_F32(HD, 0.0f, 1.0f);
        W_F32(HD, 0.0f, 1.0f);

        W_B3(3u * D, D, w_std);
        W_B3(D,      D, w_std);
        W_B3(M,      D, w_std);
        W_B3(M,      D, w_std);
        W_B3(D,      M, 1.0f / sqrtf((float)M));
    }

    off = align_up(off, QI_TDB3V_PAGE_ALIGN);
    if (pad_file_to(f, off) != 0) goto fail;

#undef W_F32
#undef W_F16
#undef W_B3
    fclose(f);
    return 0;

fail:
    fclose(f);
    remove(path);
    return -5;
}

/* ============================================================================
 * 5. DiT Forward Pass (FLUX.2-klein-4B 1:1 Parity + Flash-as-RAM Eviction)
 * ============================================================================ */

static void split_qkv_and_norm(const float *qkv, uint32_t n_tokens,
                               uint32_t n_heads, uint32_t head_dim,
                               const float *q_norm, const float *k_norm,
                               float eps, float *Q, float *K, float *V) {
    const uint32_t D = n_heads * head_dim;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float *src = qkv + (size_t)t * (3u * D);
        float *qt = Q + (size_t)t * D;
        float *kt = K + (size_t)t * D;
        float *vt = V + (size_t)t * D;
        memcpy(qt, src,            (size_t)D * sizeof(float));
        memcpy(kt, src + D,        (size_t)D * sizeof(float));
        memcpy(vt, src + 2u * D,   (size_t)D * sizeof(float));
        for (uint32_t h = 0; h < n_heads; ++h) {
            rms_norm_vec(qt + (size_t)h * head_dim, q_norm, head_dim, eps);
            rms_norm_vec(kt + (size_t)h * head_dim, k_norm, head_dim, eps);
        }
    }
}

static void swiglu_inplace(float *gate, const float *up, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        gate[i] = silu_f(gate[i]) * up[i];
    }
}

static void evict_flash_pages(const qi_dit_model_t *m, size_t start, size_t len) {
    if (!m->flash_stream || !m->mmap_base || len == 0u) return;
    size_t page_start = start & ~(size_t)(QI_TDB3V_PAGE_ALIGN - 1u);
    size_t page_end   = align_up(start + len, QI_TDB3V_PAGE_ALIGN);
    if (page_end > m->mmap_size) page_end = m->mmap_size;
    if (page_end > page_start) {
        madvise((uint8_t *)m->mmap_base + page_start, page_end - page_start, MADV_DONTNEED);
    }
}

typedef struct {
    float   *joint;
    float   *norm_buf;
    float   *qkv_buf;
    float   *Q_buf;
    float   *K_buf;
    float   *V_buf;
    float   *attn_out;
    float   *proj_out;
    float   *mlp_gate;
    float   *mlp_up;
    float   *t_vec;
    float   *t_mid;
    float   *mod_txt;
    float   *mod_img;
    float   *mod_sgl;
    float   *mod_fin;
    int16_t *lut_sc;
} dit_scratch_t;

static int dit_scratch_alloc(dit_scratch_t *s, uint32_t n_all, uint32_t D, uint32_t M) {
    memset(s, 0, sizeof(*s));
    const uint32_t max_in = (M > D) ? M : D;
    const size_t lut_stride = (size_t)(max_in / 4u) * 16u;

    s->joint    = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->norm_buf = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->qkv_buf  = (float *)malloc((size_t)n_all * (3u * D) * sizeof(float));
    s->Q_buf    = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->K_buf    = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->V_buf    = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->attn_out = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->proj_out = (float *)malloc((size_t)n_all * D * sizeof(float));
    s->mlp_gate = (float *)malloc((size_t)n_all * M * sizeof(float));
    s->mlp_up   = (float *)malloc((size_t)n_all * M * sizeof(float));
    s->t_vec    = (float *)malloc((size_t)D * sizeof(float));
    s->t_mid    = (float *)malloc((size_t)D * sizeof(float));
    s->mod_txt  = (float *)malloc((size_t)(6u * D) * sizeof(float));
    s->mod_img  = (float *)malloc((size_t)(6u * D) * sizeof(float));
    s->mod_sgl  = (float *)malloc((size_t)(3u * D) * sizeof(float));
    s->mod_fin  = (float *)malloc((size_t)(2u * D) * sizeof(float));
    s->lut_sc   = (int16_t *)malloc((size_t)n_all * lut_stride * sizeof(int16_t));

    if (!s->joint || !s->norm_buf || !s->qkv_buf || !s->Q_buf || !s->K_buf || !s->V_buf ||
        !s->attn_out || !s->proj_out || !s->mlp_gate || !s->mlp_up || !s->t_vec || !s->t_mid ||
        !s->mod_txt || !s->mod_img || !s->mod_sgl || !s->mod_fin || !s->lut_sc) {
        free(s->joint); free(s->norm_buf); free(s->qkv_buf); free(s->Q_buf); free(s->K_buf); free(s->V_buf);
        free(s->attn_out); free(s->proj_out); free(s->mlp_gate); free(s->mlp_up); free(s->t_vec); free(s->t_mid);
        free(s->mod_txt); free(s->mod_img); free(s->mod_sgl); free(s->mod_fin); free(s->lut_sc);
        memset(s, 0, sizeof(*s));
        return -1;
    }
    return 0;
}

static void dit_scratch_free(dit_scratch_t *s) {
    free(s->joint); free(s->norm_buf); free(s->qkv_buf); free(s->Q_buf); free(s->K_buf); free(s->V_buf);
    free(s->attn_out); free(s->proj_out); free(s->mlp_gate); free(s->mlp_up); free(s->t_vec); free(s->t_mid);
    free(s->mod_txt); free(s->mod_img); free(s->mod_sgl); free(s->mod_fin); free(s->lut_sc);
    memset(s, 0, sizeof(*s));
}

static int dit_forward_step_cached(const qi_dit_model_t *m,
                                   const float *img_latents,
                                   uint32_t n_img,
                                   const float *txt_h_preproj,
                                   uint32_t n_txt,
                                   const float *rope_cos,
                                   const float *rope_sin,
                                   float timestep,
                                   uint32_t n_threads,
                                   dit_scratch_t *sc,
                                   uint32_t step_idx,
                                   uint32_t total_steps,
                                   qi_dit_progress_cb progress_cb,
                                   void *progress_ctx,
                                   float *out_v_pred) {
    const qi_dit_header_t *h = &m->hdr;
    const uint32_t D  = h->dim;
    const uint32_t M  = h->mlp_dim;
    const uint32_t HD = h->head_dim;
    const uint32_t NH = h->n_heads;
    const uint32_t PD = qi_dit_patch_dim(h);
    const uint32_t n_all = n_txt + n_img;
    const uint32_t total_blocks = h->n_double_blocks + h->n_single_blocks;

    /* 1. Timestep embedding MLP: sin(t*1000) -> 256 -> D -> SiLU -> D */
    float t_sin[256];
    qi_dit_timestep_embed(timestep, t_sin);
    fp32_linear_batch(m->time_w1, m->time_b1, t_sin, 1u, 256u, D, sc->t_mid);
    for (uint32_t i = 0; i < D; ++i) sc->t_mid[i] = silu_f(sc->t_mid[i]);
    fp32_linear_batch(m->time_w2, m->time_b2, sc->t_mid, 1u, D, D, sc->t_vec);

    /* 2. FLUX.2 shared AdaLN modulation vectors computed ONCE per step from SiLU(t_vec) */
    for (uint32_t i = 0; i < D; ++i) sc->t_mid[i] = silu_f(sc->t_vec[i]);
    if (h->n_double_blocks > 0u) {
        fp16_linear_parallel(m->double_mod_txt_w, NULL, sc->t_mid, 1u, D, 6u * D, n_threads, sc->mod_txt);
        fp16_linear_parallel(m->double_mod_img_w, NULL, sc->t_mid, 1u, D, 6u * D, n_threads, sc->mod_img);
    }
    if (h->n_single_blocks > 0u) {
        fp16_linear_parallel(m->single_mod_w, NULL, sc->t_mid, 1u, D, 3u * D, n_threads, sc->mod_sgl);
    }
    fp16_linear_parallel(m->final_mod_w, NULL, sc->t_mid, 1u, D, 2u * D, n_threads, sc->mod_fin);
    evict_flash_pages(m, m->global_mod_start, m->global_mod_len);

    /* 3. Copy pre-projected text tokens & project image/video latents into `joint = [txt | img]` */
    float *txt_h = sc->joint;
    float *img_h = sc->joint + (size_t)n_txt * D;
    memcpy(txt_h, txt_h_preproj, (size_t)n_txt * D * sizeof(float));
    fp32_linear_batch(m->img_in_w, m->img_in_b, img_latents, n_img, PD, D, img_h);

    /* 4. Double-stream MMDiT Blocks (separate Text/Image Base-3 weights + Joint Attention) */
    char stg[64];
    for (uint32_t l = 0; l < h->n_double_blocks; ++l) {
        if (progress_cb) {
            snprintf(stg, sizeof(stg), "stage2_s%u/%u_b%u/%u",
                     step_idx + 1u, total_steps, l + 1u, total_blocks);
            if (progress_cb(step_idx * total_blocks + l, total_steps * total_blocks, stg, progress_ctx) != 0) {
                return -10;
            }
        }
        const qi_dit_double_block_t *blk = &m->double_blocks[l];

        adaln_modulate_tokens(txt_h, n_txt, D, sc->mod_txt + 0*D, sc->mod_txt + 1*D, h->rms_eps, sc->norm_buf);
        adaln_modulate_tokens(img_h, n_img, D, sc->mod_img + 0*D, sc->mod_img + 1*D, h->rms_eps,
                              sc->norm_buf + (size_t)n_txt * D);

        qi_b3_gemm(&blk->txt_qkv, sc->norm_buf, n_txt, NULL, sc->qkv_buf, sc->lut_sc, n_threads);
        qi_b3_gemm(&blk->img_qkv, sc->norm_buf + (size_t)n_txt * D, n_img, NULL,
                   sc->qkv_buf + (size_t)n_txt * (3u * D), sc->lut_sc, n_threads);

        split_qkv_and_norm(sc->qkv_buf, n_txt, NH, HD, blk->txt_q_norm, blk->txt_k_norm,
                           h->rms_eps, sc->Q_buf, sc->K_buf, sc->V_buf);
        split_qkv_and_norm(sc->qkv_buf + (size_t)n_txt * (3u * D), n_img, NH, HD,
                           blk->img_q_norm, blk->img_k_norm, h->rms_eps,
                           sc->Q_buf + (size_t)n_txt * D, sc->K_buf + (size_t)n_txt * D,
                           sc->V_buf + (size_t)n_txt * D);

        dit_apply_rope4d_table(sc->Q_buf, n_all, NH, HD, rope_cos, rope_sin);
        dit_apply_rope4d_table(sc->K_buf, n_all, NH, HD, rope_cos, rope_sin);

        dit_tiled_attention_mt(sc->Q_buf, sc->K_buf, sc->V_buf, n_all, NH, HD, n_threads, sc->attn_out);

        qi_b3_gemm(&blk->txt_proj, sc->attn_out, n_txt, NULL, sc->proj_out, sc->lut_sc, n_threads);
        qi_b3_gemm(&blk->img_proj, sc->attn_out + (size_t)n_txt * D, n_img, NULL,
                   sc->proj_out + (size_t)n_txt * D, sc->lut_sc, n_threads);
        gated_residual_add(txt_h, sc->proj_out, sc->mod_txt + 2*D, n_txt, D);
        gated_residual_add(img_h, sc->proj_out + (size_t)n_txt * D, sc->mod_img + 2*D, n_img, D);

        adaln_modulate_tokens(txt_h, n_txt, D, sc->mod_txt + 3*D, sc->mod_txt + 4*D, h->rms_eps, sc->norm_buf);
        {
            const qi_b3_mat_t *Ws[2] = { &blk->txt_mlp_gate, &blk->txt_mlp_up };
            float *Ys[2] = { sc->mlp_gate, sc->mlp_up };
            qi_b3_gemm_multi(Ws, NULL, Ys, 2u, sc->norm_buf, n_txt, sc->lut_sc, n_threads);
        }
        swiglu_inplace(sc->mlp_gate, sc->mlp_up, (size_t)n_txt * M);
        qi_b3_gemm(&blk->txt_mlp_down, sc->mlp_gate, n_txt, NULL, sc->proj_out, sc->lut_sc, n_threads);
        gated_residual_add(txt_h, sc->proj_out, sc->mod_txt + 5*D, n_txt, D);

        adaln_modulate_tokens(img_h, n_img, D, sc->mod_img + 3*D, sc->mod_img + 4*D, h->rms_eps, sc->norm_buf);
        {
            const qi_b3_mat_t *Ws[2] = { &blk->img_mlp_gate, &blk->img_mlp_up };
            float *Ys[2] = { sc->mlp_gate, sc->mlp_up };
            qi_b3_gemm_multi(Ws, NULL, Ys, 2u, sc->norm_buf, n_img, sc->lut_sc, n_threads);
        }
        swiglu_inplace(sc->mlp_gate, sc->mlp_up, (size_t)n_img * M);
        qi_b3_gemm(&blk->img_mlp_down, sc->mlp_gate, n_img, NULL, sc->proj_out, sc->lut_sc, n_threads);
        gated_residual_add(img_h, sc->proj_out, sc->mod_img + 5*D, n_img, D);

        evict_flash_pages(m, blk->mmap_start, blk->mmap_len);
    }

    /* 5. Single-stream DiT Blocks (unified [Text | Image/Video] Base-3 weights) */
    const int parallel_single = ((h->flags & QI_TDB3V_FLAG_PARALLEL_SINGLE) != 0u) ? 1 : 0;
    for (uint32_t l = 0; l < h->n_single_blocks; ++l) {
        if (progress_cb) {
            uint32_t b_idx = h->n_double_blocks + l;
            snprintf(stg, sizeof(stg), "stage2_s%u/%u_b%u/%u",
                     step_idx + 1u, total_steps, b_idx + 1u, total_blocks);
            if (progress_cb(step_idx * total_blocks + b_idx, total_steps * total_blocks, stg, progress_ctx) != 0) {
                return -10;
            }
        }
        const qi_dit_single_block_t *blk = &m->single_blocks[l];

        adaln_modulate_tokens(sc->joint, n_all, D, sc->mod_sgl + 0*D, sc->mod_sgl + 1*D, h->rms_eps, sc->norm_buf);
        if (parallel_single) {
            /* FLUX.2 parallel single block: QKV + MLP gate + MLP up ALL share sc->norm_buf (1x LUT8 instead of 3x!) */
            const qi_b3_mat_t *Ws[3] = { &blk->qkv, &blk->mlp_gate, &blk->mlp_up };
            float *Ys[3] = { sc->qkv_buf, sc->mlp_gate, sc->mlp_up };
            qi_b3_gemm_multi(Ws, NULL, Ys, 3u, sc->norm_buf, n_all, sc->lut_sc, n_threads);
        } else {
            qi_b3_gemm(&blk->qkv, sc->norm_buf, n_all, NULL, sc->qkv_buf, sc->lut_sc, n_threads);
        }
        split_qkv_and_norm(sc->qkv_buf, n_all, NH, HD, blk->q_norm, blk->k_norm,
                           h->rms_eps, sc->Q_buf, sc->K_buf, sc->V_buf);

        dit_apply_rope4d_table(sc->Q_buf, n_all, NH, HD, rope_cos, rope_sin);
        dit_apply_rope4d_table(sc->K_buf, n_all, NH, HD, rope_cos, rope_sin);
        dit_tiled_attention_mt(sc->Q_buf, sc->K_buf, sc->V_buf, n_all, NH, HD, n_threads, sc->attn_out);

        if (parallel_single) {
            qi_b3_gemm(&blk->proj, sc->attn_out, n_all, NULL, sc->proj_out, sc->lut_sc, n_threads);
            swiglu_inplace(sc->mlp_gate, sc->mlp_up, (size_t)n_all * M);
            qi_b3_gemm(&blk->mlp_down, sc->mlp_gate, n_all, NULL, sc->attn_out, sc->lut_sc, n_threads);

            const size_t tot = (size_t)n_all * D;
            for (size_t i = 0; i < tot; ++i) sc->proj_out[i] += sc->attn_out[i];
            gated_residual_add(sc->joint, sc->proj_out, sc->mod_sgl + 2*D, n_all, D);
        } else {
            qi_b3_gemm(&blk->proj, sc->attn_out, n_all, NULL, sc->proj_out, sc->lut_sc, n_threads);
            gated_residual_add(sc->joint, sc->proj_out, sc->mod_sgl + 2*D, n_all, D);

            adaln_modulate_tokens(sc->joint, n_all, D, sc->mod_sgl + 0*D, sc->mod_sgl + 1*D, h->rms_eps, sc->norm_buf);
            {
                const qi_b3_mat_t *Ws[2] = { &blk->mlp_gate, &blk->mlp_up };
                float *Ys[2] = { sc->mlp_gate, sc->mlp_up };
                qi_b3_gemm_multi(Ws, NULL, Ys, 2u, sc->norm_buf, n_all, sc->lut_sc, n_threads);
            }
            swiglu_inplace(sc->mlp_gate, sc->mlp_up, (size_t)n_all * M);
            qi_b3_gemm(&blk->mlp_down, sc->mlp_gate, n_all, NULL, sc->proj_out, sc->lut_sc, n_threads);
            gated_residual_add(sc->joint, sc->proj_out, sc->mod_sgl + 2*D, n_all, D);
        }

        evict_flash_pages(m, blk->mmap_start, blk->mmap_len);
    }

    /* 6. Final adaLN + FP32 linear projection back to packed latent velocity [n_img x PD].
     *    CRITICAL FLUX.2 SPEC: norm_out.linear outputs [scale, shift] (scale FIRST, shift SECOND)! */
    const float *final_scale = sc->mod_fin;
    const float *final_shift = sc->mod_fin + D;
    adaln_modulate_tokens(img_h, n_img, D, final_shift, final_scale, h->rms_eps, sc->norm_buf);
    fp32_linear_batch(m->final_proj_w, m->final_proj_b, sc->norm_buf, n_img, D, PD, out_v_pred);
    return 0;
}

int qi_dit_forward_step(const qi_dit_model_t *m,
                        const float *img_latents,
                        uint32_t n_frames, uint32_t grid_h, uint32_t grid_w,
                        const float *txt_emb, uint32_t n_txt,
                        float timestep,
                        uint32_t n_threads,
                        float *out_v_pred) {
    if (!m || !img_latents || !txt_emb || !out_v_pred) return -1;
    const qi_dit_header_t *h = &m->hdr;
    const uint32_t n_img = n_frames * grid_h * grid_w;
    const uint32_t n_all = n_txt + n_img;

    qi_rope4d_pos_t *pos = (qi_rope4d_pos_t *)malloc((size_t)n_all * sizeof(*pos));
    float *rope_cos = (float *)malloc((size_t)n_all * (h->head_dim / 2u) * sizeof(float));
    float *rope_sin = (float *)malloc((size_t)n_all * (h->head_dim / 2u) * sizeof(float));
    float *txt_h0   = (float *)malloc((size_t)n_txt * h->dim * sizeof(float));
    dit_scratch_t sc;
    if (!pos || !rope_cos || !rope_sin || !txt_h0 || dit_scratch_alloc(&sc, n_all, h->dim, h->mlp_dim) != 0) {
        free(pos); free(rope_cos); free(rope_sin); free(txt_h0);
        return -2;
    }

    for (uint32_t i = 0; i < n_txt; ++i) { pos[i].t = 0; pos[i].h = 0; pos[i].w = 0; pos[i].l = (int32_t)i; }
    uint32_t idx = n_txt;
    for (uint32_t f = 0; f < n_frames; ++f) {
        for (uint32_t y = 0; y < grid_h; ++y) {
            for (uint32_t x = 0; x < grid_w; ++x) {
                pos[idx].t = (int32_t)f; pos[idx].h = (int32_t)y; pos[idx].w = (int32_t)x; pos[idx].l = 0;
                idx++;
            }
        }
    }
    dit_build_rope4d_table(n_all, h->head_dim, pos, h->rope_theta, rope_cos, rope_sin);
    fp16_linear_parallel(m->txt_in_w, m->txt_in_b, txt_emb, n_txt, h->text_dim, h->dim, n_threads, txt_h0);

    int rc = dit_forward_step_cached(m, img_latents, n_img, txt_h0, n_txt,
                                     rope_cos, rope_sin, timestep, n_threads,
                                     &sc, 0u, 1u, NULL, NULL, out_v_pred);

    dit_scratch_free(&sc);
    free(pos); free(rope_cos); free(rope_sin); free(txt_h0);
    return rc;
}

int qi_dit_denoise(const qi_dit_model_t *m,
                   const float *txt_emb,
                   uint32_t n_txt,
                   const qi_dit_gen_params_t *params,
                   float *out_latents,
                   double *out_total_ms) {
    if (!m || !txt_emb || !params || !out_latents) return -1;
    if (params->width < 16u || params->height < 16u ||
        (params->width % 16u) != 0u || (params->height % 16u) != 0u) {
        return -2;
    }

    const qi_dit_header_t *h = &m->hdr;
    const uint32_t n_frames = (params->n_frames > 0u) ? params->n_frames : 1u;
    const uint32_t steps    = (params->steps > 0u) ? params->steps : h->default_steps;
    const uint32_t threads  = (params->n_threads > 0u) ? params->n_threads : 4u;
    const uint32_t grid_h   = (params->height / 8u) / h->patch_size;
    const uint32_t grid_w   = (params->width  / 8u) / h->patch_size;
    const uint32_t n_img    = n_frames * grid_h * grid_w;
    const uint32_t n_all    = n_txt + n_img;
    const uint32_t PD       = qi_dit_patch_dim(h);
    const size_t   n_elems  = (size_t)n_img * PD;

    float *sigmas   = (float *)malloc((size_t)(steps + 1u) * sizeof(float));
    float *v_pred   = (float *)malloc(n_elems * sizeof(float));
    float *txt_h0   = (float *)malloc((size_t)n_txt * h->dim * sizeof(float));
    float *rope_cos = (float *)malloc((size_t)n_all * (h->head_dim / 2u) * sizeof(float));
    float *rope_sin = (float *)malloc((size_t)n_all * (h->head_dim / 2u) * sizeof(float));
    qi_rope4d_pos_t *pos = (qi_rope4d_pos_t *)malloc((size_t)n_all * sizeof(*pos));
    dit_scratch_t sc;

    if (!sigmas || !v_pred || !txt_h0 || !rope_cos || !rope_sin || !pos ||
        dit_scratch_alloc(&sc, n_all, h->dim, h->mlp_dim) != 0) {
        free(sigmas); free(v_pred); free(txt_h0); free(rope_cos); free(rope_sin); free(pos);
        return -3;
    }

    qi_dit_build_sigmas(steps, grid_h * grid_w, h->flow_shift, sigmas);

    /* Build 4-Axis RoPE table ONCE for all denoising steps! */
    for (uint32_t i = 0; i < n_txt; ++i) { pos[i].t = 0; pos[i].h = 0; pos[i].w = 0; pos[i].l = (int32_t)i; }
    uint32_t idx = n_txt;
    for (uint32_t f = 0; f < n_frames; ++f) {
        for (uint32_t y = 0; y < grid_h; ++y) {
            for (uint32_t x = 0; x < grid_w; ++x) {
                pos[idx].t = (int32_t)f; pos[idx].h = (int32_t)y; pos[idx].w = (int32_t)x; pos[idx].l = 0;
                idx++;
            }
        }
    }
    dit_build_rope4d_table(n_all, h->head_dim, pos, h->rope_theta, rope_cos, rope_sin);
    free(pos);

    /* Initialize pure Gaussian noise latents from deterministic seed */
    qi_rng_t rng;
    rng_seed(&rng, params->seed);
    rng_fill_normal(&rng, out_latents, n_elems, 1.0f);

    /* Allow per-call flash_stream override on local shallow copy */
    qi_dit_model_t m_run = *m;
    m_run.flash_stream = params->flash_stream;

    double t0 = qi_now_ms();
    int rc = 0;

    /* Pre-project text prompt embeddings ONCE across all threads (4x less FP16 work!) */
    fp16_linear_parallel(m_run.txt_in_w, m_run.txt_in_b, txt_emb, n_txt, h->text_dim, h->dim, threads, txt_h0);
    evict_flash_pages(&m_run, m_run.global_mod_start, m_run.global_mod_len);

    for (uint32_t s = 0; s < steps; ++s) {
        float sigma      = sigmas[s];
        float sigma_next = sigmas[s + 1u];
        float dt         = sigma_next - sigma; /* Negative: integrates from noise (1.0) -> clean (0.0) */

        rc = dit_forward_step_cached(&m_run, out_latents, n_img, txt_h0, n_txt,
                                     rope_cos, rope_sin, sigma, threads, &sc,
                                     s, steps, params->progress_cb, params->progress_ctx, v_pred);
        if (rc != 0) break;

        for (size_t i = 0; i < n_elems; ++i) {
            out_latents[i] += dt * v_pred[i];
        }
    }

    if (rc == 0 && params->progress_cb) {
        params->progress_cb(steps, steps, "dit_done", params->progress_ctx);
    }

    double t1 = qi_now_ms();
    if (out_total_ms) *out_total_ms = t1 - t0;

    dit_scratch_free(&sc);
    free(sigmas);
    free(v_pred);
    free(txt_h0);
    free(rope_cos);
    free(rope_sin);
    return rc;
}
