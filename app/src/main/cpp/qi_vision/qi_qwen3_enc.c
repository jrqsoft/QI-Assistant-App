/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_qwen3_enc.c — Bare-Metal C11 Base-3 Qwen3 Text Encoder (.tdb3t Flash-as-RAM)
 */

#include "qi_qwen3_enc.h"
#include "qi_convert.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define QI_BPE_MAGIC "QIBPE01"

/* ============================================================================
 * 1. Exact IEEE-754 FP16 Helpers & Math Primitives
 * ============================================================================ */

static inline size_t q3_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline float q3_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline uint16_t q3_f32_to_f16(float f) {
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

static void q3_rms_norm_rows(const float *x, const float *w, uint32_t n_rows,
                             uint32_t dim, float eps, float *out) {
    for (uint32_t r = 0; r < n_rows; ++r) {
        const float *xr = x + (size_t)r * dim;
        float *yr = out + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t i = 0; i < dim; ++i) ss += (double)xr[i] * (double)xr[i];
        float inv = 1.0f / sqrtf((float)(ss / (double)dim) + eps);
        if (w) {
            for (uint32_t i = 0; i < dim; ++i) yr[i] = xr[i] * inv * w[i];
        } else {
            for (uint32_t i = 0; i < dim; ++i) yr[i] = xr[i] * inv;
        }
    }
}

static void q3_head_rms_norm(float *x, const float *w, uint32_t seq_len,
                             uint32_t n_heads, uint32_t head_dim, float eps) {
    for (uint32_t s = 0; s < seq_len; ++s) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *v = x + ((size_t)s * n_heads + h) * head_dim;
            double ss = 0.0;
            for (uint32_t i = 0; i < head_dim; ++i) ss += (double)v[i] * (double)v[i];
            float inv = 1.0f / sqrtf((float)(ss / (double)head_dim) + eps);
            for (uint32_t i = 0; i < head_dim; ++i) v[i] = v[i] * inv * w[i];
        }
    }
}

/* Precompute Qwen3 split-half (NeoX) RoPE cos/sin table ONCE per prompt (theta = 1,000,000) */
static void q3_build_rope_table(uint32_t seq_len, uint32_t head_dim, float theta,
                                float *cos_tab, float *sin_tab) {
    const uint32_t half = head_dim / 2u;
    const float log_theta = logf(theta > 1.0f ? theta : 1000000.0f);
    float inv_freq[128];
    for (uint32_t i = 0; i < half && i < 128u; ++i) {
        inv_freq[i] = expf(-log_theta * (2.0f * (float)i) / (float)head_dim);
    }
    for (uint32_t s = 0; s < seq_len; ++s) {
        float *cs = cos_tab + (size_t)s * half;
        float *sn = sin_tab + (size_t)s * half;
        for (uint32_t i = 0; i < half; ++i) {
            float ang = (float)s * inv_freq[i];
            cs[i] = cosf(ang);
            sn[i] = sinf(ang);
        }
    }
}

static void q3_apply_rope_table(float *x, uint32_t seq_len, uint32_t n_heads,
                                uint32_t head_dim, const float *cos_tab, const float *sin_tab) {
    const uint32_t half = head_dim / 2u;
    for (uint32_t s = 0; s < seq_len; ++s) {
        const float *cs = cos_tab + (size_t)s * half;
        const float *sn = sin_tab + (size_t)s * half;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *v = x + ((size_t)s * n_heads + h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                float c = cs[i], si = sn[i];
                float x0 = v[i];
                float x1 = v[i + half];
                v[i]        = x0 * c - x1 * si;
                v[i + half] = x1 * c + x0 * si;
            }
        }
    }
}

/* Multithreaded Causal + Padding-Masked GQA Attention (32 Q heads, 8 KV heads) */
typedef struct {
    const float   *Q, *K, *V;
    const uint8_t *attn_mask;
    uint32_t       seq_len, n_heads, n_kv_heads, head_dim;
    float         *O;
} q3_gqa_ctx_t;

static void q3_gqa_heads_worker(uint32_t h_start, uint32_t h_end, uint32_t tid, void *arg) {
    (void)tid;
    const q3_gqa_ctx_t *c = (const q3_gqa_ctx_t *)arg;
    const uint32_t S         = c->seq_len;
    const uint32_t HD        = c->head_dim;
    const uint32_t q_stride  = c->n_heads * HD;
    const uint32_t kv_stride = c->n_kv_heads * HD;
    const uint32_t group     = (c->n_kv_heads > 0u) ? (c->n_heads / c->n_kv_heads) : 1u;
    const float    scale     = 1.0f / sqrtf((float)HD);

    float stack_scores[512];
    float *scores = (S <= 512u) ? stack_scores : (float *)malloc((size_t)S * sizeof(float));
    if (!scores) return;

    for (uint32_t h = h_start; h < h_end; ++h) {
        const uint32_t kvh = h / group;
        for (uint32_t i = 0; i < S; ++i) {
            const float *qi = c->Q + (size_t)i * q_stride + (size_t)h * HD;
            float *oi = c->O + (size_t)i * q_stride + (size_t)h * HD;

            float max_s = -1e30f;
            uint32_t valid_cnt = 0u;
            for (uint32_t j = 0; j <= i; ++j) {
                if (c->attn_mask && !c->attn_mask[j]) {
                    scores[j] = -1e30f;
                    continue;
                }
                const float *kj = c->K + (size_t)j * kv_stride + (size_t)kvh * HD;
                float dot = 0.0f;
                for (uint32_t d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                float s = dot * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
                valid_cnt++;
            }

            memset(oi, 0, (size_t)HD * sizeof(float));
            if (valid_cnt == 0u) continue;

            float sum_exp = 0.0f;
            for (uint32_t j = 0; j <= i; ++j) {
                if (c->attn_mask && !c->attn_mask[j]) {
                    scores[j] = 0.0f;
                    continue;
                }
                float w = expf(scores[j] - max_s);
                scores[j] = w;
                sum_exp += w;
            }
            float inv_sum = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : 0.0f;

            for (uint32_t j = 0; j <= i; ++j) {
                float w = scores[j] * inv_sum;
                if (w == 0.0f) continue;
                const float *vj = c->V + (size_t)j * kv_stride + (size_t)kvh * HD;
                for (uint32_t d = 0; d < HD; ++d) oi[d] += w * vj[d];
            }
        }
    }

    if (scores != stack_scores) free(scores);
}

static void q3_causal_gqa_attention(const float *Q, const float *K, const float *V,
                                    const uint8_t *attn_mask, uint32_t seq_len,
                                    uint32_t n_heads, uint32_t n_kv_heads,
                                    uint32_t head_dim, uint32_t n_threads, float *O) {
    q3_gqa_ctx_t ctx = { Q, K, V, attn_mask, seq_len, n_heads, n_kv_heads, head_dim, O };
    qi_b3_parallel_for(n_heads, n_threads, q3_gqa_heads_worker, &ctx);
}

/* ============================================================================
 * 2. Embedded Binary Byte-Level BPE Tokenizer (GPT-2 / Qwen3 Exact)
 * ============================================================================ */

typedef struct {
    uint32_t left;
    uint32_t right;
    uint32_t merged;
    uint32_t rank;
} bpe_merge_entry_t;

typedef struct {
    const uint8_t *str;
    uint16_t       len;
    uint32_t       id;
    uint8_t        used;
} bpe_vocab_slot_t;

struct qi_qwen3_bpe {
    uint32_t           vocab_count;
    uint32_t           merges_count;
    bpe_vocab_slot_t  *vocab_ht;
    uint32_t           vocab_ht_cap;
    bpe_merge_entry_t *merge_ht;
    uint32_t           merge_ht_cap;
    uint32_t           byte_token_id[256]; /* Direct lookup for single GPT-2 byte-unicode token */
};

static uint64_t fnv1a_bytes(const uint8_t *s, size_t n) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; ++i) {
        h ^= s[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t hash_pair_u32(uint32_t a, uint32_t b) {
    uint64_t x = ((uint64_t)a << 32) | (uint64_t)b;
    x ^= x >> 33;
    x *= UINT64_C(0xff51afd7ed558ccd);
    x ^= x >> 33;
    return x;
}

/* Standard OpenAI/Qwen3 byte_to_unicode codepoint mapping encoded as UTF-8 */
static size_t gpt2_byte_to_utf8(uint8_t b, uint8_t out[4]) {
    uint32_t cp;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174)) {
        cp = (uint32_t)b;
    } else {
        /* Count how many non-printable/gap bytes precede `b` */
        uint32_t idx = 0u;
        for (uint32_t i = 0; i < (uint32_t)b; ++i) {
            if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174))) idx++;
        }
        cp = 256u + idx;
    }
    if (cp < 0x80u) {
        out[0] = (uint8_t)cp;
        return 1u;
    } else {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
}

static int bpe_vocab_lookup(const qi_qwen3_bpe_t *bpe, const uint8_t *s, size_t len, uint32_t *out_id) {
    if (!bpe || !bpe->vocab_ht || bpe->vocab_ht_cap == 0u) return 0;
    uint32_t mask = bpe->vocab_ht_cap - 1u;
    uint32_t slot = (uint32_t)fnv1a_bytes(s, len) & mask;
    for (uint32_t probe = 0; probe < bpe->vocab_ht_cap; ++probe) {
        const bpe_vocab_slot_t *e = &bpe->vocab_ht[(slot + probe) & mask];
        if (!e->used) return 0;
        if (e->len == len && memcmp(e->str, s, len) == 0) {
            *out_id = e->id;
            return 1;
        }
    }
    return 0;
}

static int bpe_merge_lookup(const qi_qwen3_bpe_t *bpe, uint32_t left, uint32_t right,
                            uint32_t *out_rank, uint32_t *out_merged) {
    if (!bpe || !bpe->merge_ht || bpe->merge_ht_cap == 0u) return 0;
    uint32_t mask = bpe->merge_ht_cap - 1u;
    uint32_t slot = (uint32_t)hash_pair_u32(left, right) & mask;
    for (uint32_t probe = 0; probe < bpe->merge_ht_cap; ++probe) {
        const bpe_merge_entry_t *e = &bpe->merge_ht[(slot + probe) & mask];
        if (e->rank == UINT32_MAX) return 0;
        if (e->left == left && e->right == right) {
            *out_rank   = e->rank;
            *out_merged = e->merged;
            return 1;
        }
    }
    return 0;
}

static void q3_bpe_free(qi_qwen3_bpe_t *bpe) {
    if (!bpe) return;
    free(bpe->vocab_ht);
    free(bpe->merge_ht);
    free(bpe);
}

static uint32_t next_pow2_u32(uint32_t x) {
    uint32_t p = 64u;
    while (p < x && p < (1u << 28)) p <<= 1;
    return p;
}

static qi_qwen3_bpe_t *q3_bpe_load_from_mem(const uint8_t *buf, size_t len) {
    if (!buf || len < 16u || memcmp(buf, QI_BPE_MAGIC, 8) != 0) return NULL;
    uint32_t vocab_count = 0, merges_count = 0;
    memcpy(&vocab_count,  buf + 8,  4);
    memcpy(&merges_count, buf + 12, 4);
    if (vocab_count == 0u) return NULL;

    qi_qwen3_bpe_t *bpe = (qi_qwen3_bpe_t *)calloc(1, sizeof(*bpe));
    if (!bpe) return NULL;
    bpe->vocab_count  = vocab_count;
    bpe->merges_count = merges_count;
    bpe->vocab_ht_cap = next_pow2_u32(vocab_count * 2u + 16u);
    bpe->vocab_ht     = (bpe_vocab_slot_t *)calloc(bpe->vocab_ht_cap, sizeof(*bpe->vocab_ht));
    if (!bpe->vocab_ht) { q3_bpe_free(bpe); return NULL; }

    size_t pos = 16u;
    uint32_t vmask = bpe->vocab_ht_cap - 1u;
    for (uint32_t id = 0; id < vocab_count; ++id) {
        if (pos + 2u > len) { q3_bpe_free(bpe); return NULL; }
        uint16_t slen = 0;
        memcpy(&slen, buf + pos, 2);
        pos += 2u;
        if (pos + slen > len) { q3_bpe_free(bpe); return NULL; }
        const uint8_t *sp = buf + pos;
        pos += slen;

        uint32_t slot = (uint32_t)fnv1a_bytes(sp, slen) & vmask;
        while (bpe->vocab_ht[slot].used) slot = (slot + 1u) & vmask;
        bpe->vocab_ht[slot].str  = sp;
        bpe->vocab_ht[slot].len  = slen;
        bpe->vocab_ht[slot].id   = id;
        bpe->vocab_ht[slot].used = 1u;
    }

    if (merges_count > 0u) {
        bpe->merge_ht_cap = next_pow2_u32(merges_count * 2u + 16u);
        bpe->merge_ht = (bpe_merge_entry_t *)malloc(bpe->merge_ht_cap * sizeof(*bpe->merge_ht));
        if (!bpe->merge_ht) { q3_bpe_free(bpe); return NULL; }
        for (uint32_t i = 0; i < bpe->merge_ht_cap; ++i) bpe->merge_ht[i].rank = UINT32_MAX;

        uint32_t mmask = bpe->merge_ht_cap - 1u;
        for (uint32_t rank = 0; rank < merges_count; ++rank) {
            if (pos + 12u > len) { q3_bpe_free(bpe); return NULL; }
            uint32_t triple[3];
            memcpy(triple, buf + pos, 12);
            pos += 12u;
            uint32_t slot = (uint32_t)hash_pair_u32(triple[0], triple[1]) & mmask;
            while (bpe->merge_ht[slot].rank != UINT32_MAX) slot = (slot + 1u) & mmask;
            bpe->merge_ht[slot].left   = triple[0];
            bpe->merge_ht[slot].right  = triple[1];
            bpe->merge_ht[slot].merged = triple[2];
            bpe->merge_ht[slot].rank   = rank;
        }
    }

    for (uint32_t b = 0; b < 256u; ++b) {
        uint8_t u8[4];
        size_t ulen = gpt2_byte_to_utf8((uint8_t)b, u8);
        uint32_t tid = 0u;
        bpe->byte_token_id[b] = bpe_vocab_lookup(bpe, u8, ulen, &tid) ? tid : (b % vocab_count);
    }
    return bpe;
}

/* Encode one byte span using exact iterative lowest-rank BPE merges */
static uint32_t q3_bpe_encode_span(const qi_qwen3_bpe_t *bpe, const uint8_t *bytes, size_t nbytes,
                                   uint32_t *out_ids, uint32_t max_out) {
    if (nbytes == 0u || max_out == 0u) return 0u;
    uint32_t *seq = (uint32_t *)malloc(nbytes * sizeof(uint32_t));
    if (!seq) return 0u;

    size_t len = nbytes;
    for (size_t i = 0; i < nbytes; ++i) seq[i] = bpe->byte_token_id[bytes[i]];

    while (len > 1u) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_merged = 0u;
        size_t   best_pos = 0u;
        for (size_t i = 0; i + 1u < len; ++i) {
            uint32_t rank = 0, merged = 0;
            if (bpe_merge_lookup(bpe, seq[i], seq[i + 1u], &rank, &merged)) {
                if (rank < best_rank) {
                    best_rank   = rank;
                    best_merged = merged;
                    best_pos    = i;
                }
            }
        }
        if (best_rank == UINT32_MAX) break;
        seq[best_pos] = best_merged;
        if (best_pos + 2u < len) {
            memmove(seq + best_pos + 1u, seq + best_pos + 2u, (len - best_pos - 2u) * sizeof(uint32_t));
        }
        len--;
    }

    uint32_t emit = (len > max_out) ? max_out : (uint32_t)len;
    memcpy(out_ids, seq, emit * sizeof(uint32_t));
    free(seq);
    return emit;
}

/* GPT-2/Qwen3 pre-tokenization chunker: splits cleanly along spaces/words/numbers/punct */
static uint32_t q3_bpe_encode_text(const qi_qwen3_bpe_t *bpe, const char *text,
                                   uint32_t vocab_size, uint32_t *out_ids, uint32_t max_out) {
    if (!text || max_out == 0u) return 0u;
    const uint8_t *s = (const uint8_t *)text;
    size_t slen = strlen(text);
    uint32_t total = 0u;

    if (!bpe) {
        /* Fallback deterministic byte tokenization for synthetic unit-test presets */
        for (size_t i = 0; i < slen && total < max_out; ++i) {
            out_ids[total++] = (uint32_t)s[i] % (vocab_size ? vocab_size : 256u);
        }
        return total;
    }

    size_t i = 0u;
    while (i < slen && total < max_out) {
        size_t start = i;
        if (s[i] == '\n' || s[i] == '\r') {
            while (i < slen && (s[i] == '\n' || s[i] == '\r')) i++;
        } else {
            if (s[i] == ' ' && i + 1u < slen && s[i + 1u] != ' ' && s[i + 1u] != '\n') i++;
            if (i < slen && (s[i] >= 0x80u || isalpha(s[i]))) {
                while (i < slen && (s[i] >= 0x80u || isalpha(s[i]))) i++;
            } else if (i < slen && isdigit(s[i])) {
                i++; /* Qwen3 splits digits individually! */
            } else if (i < slen && s[i] == ' ') {
                while (i < slen && s[i] == ' ') i++;
            } else if (i < slen) {
                while (i < slen && !isspace(s[i]) && !isalnum(s[i]) && s[i] < 0x80u) i++;
            }
        }
        if (i == start) i++;
        total += q3_bpe_encode_span(bpe, s + start, i - start, out_ids + total, max_out - total);
    }
    return total;
}

/* Format prompt with exact FLUX.2-klein-4B Qwen3 chat template & right-pad to max_seq_len */
static uint32_t q3_tokenize_flux2_chat(const qi_qwen3_enc_t *enc, const char *prompt,
                                       uint32_t *out_ids, uint8_t *out_mask) {
    const qi_qwen3_header_t *h = &enc->hdr;
    const uint32_t max_len = h->max_seq_len;
    const uint32_t V = h->vocab_size;
    uint32_t n = 0u;

    if (n < max_len) out_ids[n++] = h->im_start_id % V;
    n += q3_bpe_encode_text(enc->bpe, "user\n", V, out_ids + n, max_len - n);
    n += q3_bpe_encode_text(enc->bpe, prompt ? prompt : "", V, out_ids + n, max_len - n);
    if (n < max_len) out_ids[n++] = h->im_end_id % V;
    n += q3_bpe_encode_text(enc->bpe, "\n", V, out_ids + n, max_len - n);
    if (n < max_len) out_ids[n++] = h->im_start_id % V;
    n += q3_bpe_encode_text(enc->bpe, "assistant\n", V, out_ids + n, max_len - n);

    if ((h->flags & QI_TDB3T_FLAG_SKIP_THINK_TAGS) == 0u) {
        if (n < max_len) out_ids[n++] = h->think_start_id % V;
        n += q3_bpe_encode_text(enc->bpe, "\n\n", V, out_ids + n, max_len - n);
        if (n < max_len) out_ids[n++] = h->think_end_id % V;
        n += q3_bpe_encode_text(enc->bpe, "\n\n", V, out_ids + n, max_len - n);
    }

    uint32_t real_tokens = n;
    for (uint32_t i = 0; i < max_len; ++i) {
        if (i < real_tokens) {
            out_mask[i] = 1u;
        } else {
            out_ids[i]  = h->pad_token_id % V;
            out_mask[i] = 0u;
        }
    }
    return real_tokens;
}

/* ============================================================================
 * 3. .tdb3t Layout Calculator, Zero-Copy mmap Loader & Preset Creator
 * ============================================================================ */

static size_t q3_compute_layout(const qi_qwen3_header_t *h, qi_qwen3_enc_t *enc, uint8_t *base) {
    const uint32_t D   = h->hidden_size;
    const uint32_t M   = h->intermediate_size;
    const uint32_t QD  = h->n_heads * h->head_dim;
    const uint32_t KVD = h->n_kv_heads * h->head_dim;
    const uint32_t HD  = h->head_dim;
    const qi_b3_fmt_t fmt = (qi_b3_fmt_t)h->b3_fmt;
    const uint32_t b3_layout = (h->flags & QI_TDB3T_FLAG_TILE16_256B)
                             ? (uint32_t)QI_B3_LAYOUT_TILE16_256B
                             : (uint32_t)QI_B3_LAYOUT_ROW_MAJOR;

    size_t off = (size_t)h->data_offset;

    /* 1. Embedding table (FP16, 4 KB page-aligned for instant post-lookup MADV_DONTNEED) */
    off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
    size_t emb_start = off;
    if (enc && base) enc->embed_tokens_f16 = (const uint16_t *)(base + off);
    off += (size_t)h->vocab_size * D * sizeof(uint16_t);
    if (enc && base) {
        enc->embed_start = emb_start;
        enc->embed_len   = off - emb_start;
    }

#define Q3_F32(FIELD, CNT) do {                                      \
    off = q3_align_up(off, 64u);                                     \
    if (lyr && base) (FIELD) = (const float *)(base + off);          \
    off += (size_t)(CNT) * sizeof(float);                            \
} while (0)

#define Q3_B3(FIELD, ROWS, COLS) do {                                \
    off = q3_align_up(off, 64u);                                     \
    if (lyr && base) {                                               \
        (FIELD).rows   = (ROWS);                                     \
        (FIELD).cols   = (COLS);                                     \
        (FIELD).fmt    = fmt;                                        \
        (FIELD).blocks = (const void *)(base + off);                 \
        (FIELD).layout = b3_layout;                                  \
    }                                                                \
    off += qi_b3_mat_bytes((ROWS), (COLS), fmt);                     \
} while (0)

    /* 2. Transformer layers (4 KB page-aligned per layer for Flash-as-RAM streaming!) */
    for (uint32_t i = 0; i < h->n_layers; ++i) {
        off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
        size_t l_start = off;
        qi_qwen3_layer_t *lyr = (enc && enc->layers) ? &enc->layers[i] : NULL;
        if (lyr && base) {
            Q3_F32(lyr->in_norm_w,   D);
            Q3_F32(lyr->post_norm_w, D);
            Q3_F32(lyr->q_norm_w,    HD);
            Q3_F32(lyr->k_norm_w,    HD);

            Q3_B3(lyr->q_proj,    QD,  D);
            Q3_B3(lyr->k_proj,    KVD, D);
            Q3_B3(lyr->v_proj,    KVD, D);
            Q3_B3(lyr->o_proj,    D,   QD);
            Q3_B3(lyr->gate_proj, M,   D);
            Q3_B3(lyr->up_proj,   M,   D);
            Q3_B3(lyr->down_proj, D,   M);

            lyr->mmap_start = l_start;
            lyr->mmap_len   = off - l_start;
        } else {
            off = q3_align_up(off, 64u) + (size_t)D  * sizeof(float);
            off = q3_align_up(off, 64u) + (size_t)D  * sizeof(float);
            off = q3_align_up(off, 64u) + (size_t)HD * sizeof(float);
            off = q3_align_up(off, 64u) + (size_t)HD * sizeof(float);

            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(QD,  D,  fmt);
            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(KVD, D,  fmt);
            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(KVD, D,  fmt);
            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(D,   QD, fmt);
            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(M,   D,  fmt);
            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(M,   D,  fmt);
            off = q3_align_up(off, 64u) + qi_b3_mat_bytes(D,   M,  fmt);
        }
    }

#undef Q3_F32
#undef Q3_B3
    return q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
}

static void q3_evict_pages(const qi_qwen3_enc_t *enc, size_t start, size_t len) {
    if (!enc->flash_stream || !enc->mmap_base || len == 0u) return;
    size_t p0 = start & ~(size_t)(QI_TDB3T_PAGE_ALIGN - 1u);
    size_t p1 = q3_align_up(start + len, QI_TDB3T_PAGE_ALIGN);
    if (p1 > enc->mmap_size) p1 = enc->mmap_size;
    if (p1 > p0) madvise((uint8_t *)enc->mmap_base + p0, p1 - p0, MADV_DONTNEED);
}

int qi_qwen3_enc_open(const char *tdb3t_path, qi_qwen3_enc_t *enc) {
    if (!tdb3t_path || !enc) return -1;
    memset(enc, 0, sizeof(*enc));
    enc->fd = -1;

    int fd = open(tdb3t_path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(qi_qwen3_header_t)) {
        close(fd); return -3;
    }

    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -4; }

    qi_qwen3_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, QI_TDB3T_MAGIC, 7) != 0 || hdr.version != QI_TDB3T_VERSION) {
        munmap(base, (size_t)st.st_size); close(fd); return -5;
    }
    if ((hdr.hidden_size % 64u) != 0u || (hdr.intermediate_size % 64u) != 0u ||
        hdr.n_layers == 0u || hdr.n_extract_layers == 0u ||
        hdr.n_extract_layers > QI_QWEN3_MAX_EXTRACT ||
        hdr.n_kv_heads == 0u || (hdr.n_heads % hdr.n_kv_heads) != 0u) {
        munmap(base, (size_t)st.st_size); close(fd); return -6;
    }

    size_t expected = q3_compute_layout(&hdr, NULL, NULL);
    if ((size_t)st.st_size < expected) {
        munmap(base, (size_t)st.st_size); close(fd); return -7;
    }

    enc->hdr       = hdr;
    enc->fd        = fd;
    enc->mmap_base = base;
    enc->mmap_size = (size_t)st.st_size;
    enc->layers    = (qi_qwen3_layer_t *)calloc(hdr.n_layers, sizeof(*enc->layers));
    if (!enc->layers) { qi_qwen3_enc_close(enc); return -8; }

    q3_compute_layout(&hdr, enc, (uint8_t *)base);

    if (hdr.tok_offset > 0u && hdr.tok_bytes > 0u &&
        hdr.tok_offset + hdr.tok_bytes <= (uint64_t)st.st_size) {
        enc->bpe = q3_bpe_load_from_mem((const uint8_t *)base + hdr.tok_offset,
                                        (size_t)hdr.tok_bytes);
    }

    madvise(base, enc->mmap_size, MADV_SEQUENTIAL);
    return 0;
}

void qi_qwen3_enc_close(qi_qwen3_enc_t *enc) {
    if (!enc) return;
    q3_bpe_free(enc->bpe);
    free(enc->layers);
    if (enc->mmap_base && enc->mmap_size > 0u) {
        madvise(enc->mmap_base, enc->mmap_size, MADV_DONTNEED);
        munmap(enc->mmap_base, enc->mmap_size);
    }
    if (enc->fd >= 0) close(enc->fd);
    memset(enc, 0, sizeof(*enc));
    enc->fd = -1;
}

/* ============================================================================
 * 4. Forward Pass (Layers 0..last_extract_layer -> Concatenated [seq x 3*D])
 * ============================================================================ */

int qi_qwen3_enc_encode_ex(const qi_qwen3_enc_t *enc,
                           const char *prompt,
                           uint32_t n_threads,
                           int flash_stream,
                           qi_qwen3_progress_fn progress_cb,
                           void *progress_ctx,
                           float **out_emb,
                           uint32_t *out_seq_len,
                           uint32_t *out_text_dim) {
    if (!enc || !out_emb || !out_seq_len || !out_text_dim) return -1;

    const qi_qwen3_header_t *h = &enc->hdr;
    const uint32_t S_max = h->max_seq_len;
    const uint32_t D     = h->hidden_size;
    const uint32_t M     = h->intermediate_size;
    const uint32_t NH    = h->n_heads;
    const uint32_t NKV   = h->n_kv_heads;
    const uint32_t HD    = h->head_dim;
    const uint32_t QD    = NH * HD;
    const uint32_t KVD   = NKV * HD;
    const uint32_t NE    = h->n_extract_layers;
    const uint32_t TD    = NE * D;
    const uint32_t threads = (n_threads > 0u) ? n_threads : 4u;

    uint32_t last_layer = 0u;
    for (uint32_t e = 0; e < NE; ++e) {
        if (h->extract_layers[e] >= h->n_layers) return -2;
        if (h->extract_layers[e] > last_layer) last_layer = h->extract_layers[e];
    }

    qi_qwen3_enc_t run_enc = *enc;
    run_enc.flash_stream = flash_stream;

    uint32_t *token_ids = (uint32_t *)malloc((size_t)S_max * sizeof(uint32_t));
    uint8_t  *attn_mask = (uint8_t  *)malloc((size_t)S_max * sizeof(uint8_t));
    if (!token_ids || !attn_mask) {
        free(token_ids); free(attn_mask);
        return -3;
    }

    /* 1. Tokenize with FLUX.2 Qwen3 chat template & right-padding.
     *    Use compact active sequence length (multiple of 8, min 32 when max_seq > 32)
     *    preserving bit-exact real prompt tokens + 8..15 padding sink tokens for 2x mobile speed! */
    uint32_t n_real = q3_tokenize_flux2_chat(&run_enc, prompt, token_ids, attn_mask);
    uint32_t S = S_max;
    if (S_max > 32u) {
        uint32_t want = ((n_real + 8u + 7u) & ~7u);
        if (want < 32u) want = 32u;
        if (want < S_max) S = want;
    }

    uint32_t max_in = D;
    if (QD > max_in) max_in = QD;
    if (M  > max_in) max_in = M;
    size_t lut_stride = (size_t)(max_in / 4u) * 16u;

    float   *hidden    = (float   *)malloc((size_t)S * D * sizeof(float));
    float   *norm_buf  = (float   *)malloc((size_t)S * D * sizeof(float));
    float   *Q_buf     = (float   *)malloc((size_t)S * QD * sizeof(float));
    float   *K_buf     = (float   *)malloc((size_t)S * KVD * sizeof(float));
    float   *V_buf     = (float   *)malloc((size_t)S * KVD * sizeof(float));
    float   *attn_out  = (float   *)malloc((size_t)S * QD * sizeof(float));
    float   *proj_out  = (float   *)malloc((size_t)S * D * sizeof(float));
    float   *mlp_gate  = (float   *)malloc((size_t)S * M * sizeof(float));
    float   *mlp_up    = (float   *)malloc((size_t)S * M * sizeof(float));
    float   *rope_cos  = (float   *)malloc((size_t)S * (HD / 2u) * sizeof(float));
    float   *rope_sin  = (float   *)malloc((size_t)S * (HD / 2u) * sizeof(float));
    int16_t *lut_sc    = (int16_t *)malloc((size_t)S * lut_stride * sizeof(int16_t));
    float   *final_emb = (float   *)malloc((size_t)S * TD * sizeof(float));

    if (!hidden || !norm_buf || !Q_buf || !K_buf || !V_buf || !attn_out || !proj_out ||
        !mlp_gate || !mlp_up || !rope_cos || !rope_sin || !lut_sc || !final_emb) {
        free(token_ids); free(attn_mask); free(hidden); free(norm_buf);
        free(Q_buf); free(K_buf); free(V_buf); free(attn_out); free(proj_out);
        free(mlp_gate); free(mlp_up); free(rope_cos); free(rope_sin);
        free(lut_sc); free(final_emb);
        return -3;
    }

    q3_build_rope_table(S, HD, h->rope_theta, rope_cos, rope_sin);

    /* 2. Embedding lookup (FP16 -> FP32) + immediate MADV_DONTNEED eviction of 742 MB table! */
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t tid = token_ids[s];
        float *dst = hidden + (size_t)s * D;
        if (tid < h->vocab_size) {
            const uint16_t *src = enc->embed_tokens_f16 + (size_t)tid * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = qi_fp16_to_fp32(src[d]);
        } else {
            memset(dst, 0, (size_t)D * sizeof(float));
        }
    }
    q3_evict_pages(&run_enc, enc->embed_start, enc->embed_len);

    /* 3. Run layers 0..last_layer ONLY, saving extracted layers directly into final_emb */
    int rc = 0;
    const uint32_t total_layers = last_layer + 1u;
    for (uint32_t l = 0; l <= last_layer; ++l) {
        if (progress_cb && progress_cb(l, total_layers, progress_ctx) != 0) {
            rc = -10;
            break;
        }
        const qi_qwen3_layer_t *lyr = &enc->layers[l];

        /* Pre-attention RMSNorm + Base-3 Q/K/V projections (shared LUT8!) */
        q3_rms_norm_rows(hidden, lyr->in_norm_w, S, D, h->rms_eps, norm_buf);
        {
            const qi_b3_mat_t *Ws[3] = { &lyr->q_proj, &lyr->k_proj, &lyr->v_proj };
            float *Ys[3] = { Q_buf, K_buf, V_buf };
            qi_b3_gemm_multi(Ws, NULL, Ys, 3u, norm_buf, S, lut_sc, threads);
        }

        /* Per-head Q/K RMSNorm + Precomputed Split-Half NeoX RoPE */
        q3_head_rms_norm(Q_buf, lyr->q_norm_w, S, NH,  HD, h->rms_eps);
        q3_head_rms_norm(K_buf, lyr->k_norm_w, S, NKV, HD, h->rms_eps);
        q3_apply_rope_table(Q_buf, S, NH,  HD, rope_cos, rope_sin);
        q3_apply_rope_table(K_buf, S, NKV, HD, rope_cos, rope_sin);

        /* Multithreaded Causal + Padding-Masked GQA Attention + Base-3 O-Proj + Residual */
        q3_causal_gqa_attention(Q_buf, K_buf, V_buf, attn_mask, S, NH, NKV, HD,
                                threads, attn_out);
        qi_b3_gemm(&lyr->o_proj, attn_out, S, NULL, proj_out, lut_sc, threads);
        for (size_t i = 0; i < (size_t)S * D; ++i) hidden[i] += proj_out[i];

        /* Post-attention RMSNorm + Base-3 SwiGLU MLP + Residual (shared LUT8!) */
        q3_rms_norm_rows(hidden, lyr->post_norm_w, S, D, h->rms_eps, norm_buf);
        {
            const qi_b3_mat_t *Ws[2] = { &lyr->gate_proj, &lyr->up_proj };
            float *Ys[2] = { mlp_gate, mlp_up };
            qi_b3_gemm_multi(Ws, NULL, Ys, 2u, norm_buf, S, lut_sc, threads);
        }
        for (size_t i = 0; i < (size_t)S * M; ++i) mlp_gate[i] = q3_silu(mlp_gate[i]) * mlp_up[i];
        qi_b3_gemm(&lyr->down_proj, mlp_gate, S, NULL, proj_out, lut_sc, threads);
        for (size_t i = 0; i < (size_t)S * D; ++i) hidden[i] += proj_out[i];

        /* Immediately evict finished layer from Flash-as-RAM page cache! */
        q3_evict_pages(&run_enc, lyr->mmap_start, lyr->mmap_len);

        /* Copy directly into the target slice of final_emb [S x (NE * D)] */
        for (uint32_t e = 0; e < NE; ++e) {
            if (l == h->extract_layers[e]) {
                for (uint32_t s = 0; s < S; ++s) {
                    memcpy(final_emb + (size_t)s * TD + (size_t)e * D,
                           hidden + (size_t)s * D,
                           (size_t)D * sizeof(float));
                }
            }
        }
    }

    free(token_ids); free(attn_mask); free(hidden); free(norm_buf);
    free(Q_buf); free(K_buf); free(V_buf); free(attn_out); free(proj_out);
    free(mlp_gate); free(mlp_up); free(rope_cos); free(rope_sin); free(lut_sc);

    if (rc != 0) {
        free(final_emb);
        return rc;
    }

    if (progress_cb) progress_cb(total_layers, total_layers, progress_ctx);
    *out_emb      = final_emb;
    *out_seq_len  = S;
    *out_text_dim = TD;
    return 0;
}

int qi_qwen3_enc_encode(const qi_qwen3_enc_t *enc,
                        const char *prompt,
                        uint32_t n_threads,
                        int flash_stream,
                        float **out_emb,
                        uint32_t *out_seq_len,
                        uint32_t *out_text_dim) {
    return qi_qwen3_enc_encode_ex(enc, prompt, n_threads, flash_stream, NULL, NULL,
                                  out_emb, out_seq_len, out_text_dim);
}

int qi_qwen3_encode_oneshot_ex(const char *tdb3t_path,
                               const char *prompt,
                               uint32_t n_threads,
                               int flash_stream,
                               qi_qwen3_progress_fn progress_cb,
                               void *progress_ctx,
                               float **out_emb,
                               uint32_t *out_seq_len,
                               uint32_t *out_text_dim,
                               double *out_ms) {
    if (!tdb3t_path || !out_emb || !out_seq_len || !out_text_dim) return -1;
    double t0 = qi_now_ms();

    qi_qwen3_enc_t enc;
    int rc = qi_qwen3_enc_open(tdb3t_path, &enc);
    if (rc != 0) return rc;

    rc = qi_qwen3_enc_encode_ex(&enc, prompt, n_threads, flash_stream,
                                progress_cb, progress_ctx,
                                out_emb, out_seq_len, out_text_dim);

    /* Zero-buffer-leak guarantee: evict & unmap Qwen3 IMMEDIATELY before Stage 2! */
    qi_qwen3_enc_close(&enc);

    double t1 = qi_now_ms();
    if (out_ms) *out_ms = t1 - t0;
    return rc;
}

int qi_qwen3_encode_oneshot(const char *tdb3t_path,
                            const char *prompt,
                            uint32_t n_threads,
                            int flash_stream,
                            float **out_emb,
                            uint32_t *out_seq_len,
                            uint32_t *out_text_dim,
                            double *out_ms) {
    return qi_qwen3_encode_oneshot_ex(tdb3t_path, prompt, n_threads, flash_stream, NULL, NULL,
                                      out_emb, out_seq_len, out_text_dim, out_ms);
}

/* ============================================================================
 * 5. Preset Creator (for Fast Unit Testing & Benchmarking)
 * ============================================================================ */

static int q3_pad_to(FILE *f, size_t target) {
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

static float q3_lcg_f(uint64_t *st) {
    *st = (*st) * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    return ((float)((*st) >> 40) / 8388608.0f) - 1.0f;
}

static int q3_write_rand_b3(FILE *f, uint64_t *rng, uint32_t rows, uint32_t cols,
                            qi_b3_fmt_t fmt, float scale) {
    float *rf = (float *)malloc((size_t)cols * sizeof(float));
    size_t rb = qi_b3_mat_bytes(1u, cols, fmt);
    void  *rq = malloc(rb);
    if (!rf || !rq) { free(rf); free(rq); return -1; }
    int rc = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) rf[c] = q3_lcg_f(rng) * scale;
        if (fmt == QI_B3_FMT_B3_9) qi_b3_quantize_row_9(rf, cols, (qi_b3_block9_t *)rq);
        else                       qi_b3_quantize_row_27(rf, cols, (qi_b3_block27_t *)rq);
        if (fwrite(rq, 1, rb, f) != rb) { rc = -2; break; }
    }
    free(rf); free(rq);
    return rc;
}

int qi_qwen3_enc_create_preset(const char *path, const char *preset,
                               qi_b3_fmt_t fmt, uint64_t seed) {
    if (!path || !preset) return -1;

    qi_qwen3_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, QI_TDB3T_MAGIC, 8);
    h.version        = QI_TDB3T_VERSION;
    h.b3_fmt         = (uint32_t)fmt;
    h.pad_token_id   = 151643u;
    h.im_start_id    = 151644u;
    h.im_end_id      = 151645u;
    h.think_start_id = 151667u;
    h.think_end_id   = 151668u;
    h.rope_theta     = 1000000.0f;
    h.rms_eps        = 1e-6f;
    h.data_offset    = QI_TDB3T_PAGE_ALIGN;

    if (strcmp(preset, "tiny") == 0) {
        /* 3 extracted layers x 64 = 192 -> matches tiny/test text_dim or standalone verify */
        h.vocab_size        = 256u;
        h.hidden_size       = 64u;
        h.intermediate_size = 128u;
        h.n_layers          = 3u;
        h.n_heads           = 4u;
        h.n_kv_heads        = 2u;
        h.head_dim          = 16u;
        h.max_seq_len       = 16u;
        h.n_extract_layers  = 2u; /* 2 * 64 = 128 -> matches tiny DiT text_dim=128! */
        h.extract_layers[0] = 0u;
        h.extract_layers[1] = 2u;
        h.pad_token_id      = 0u;
        h.im_start_id       = 1u;
        h.im_end_id         = 2u;
        h.think_start_id    = 3u;
        h.think_end_id      = 4u;
    } else if (strcmp(preset, "flux2-qwen3-4b") == 0) {
        /* Exact FLUX.2-klein-4B Qwen3-4B (layers 0..26 ONLY, 3x2560 = 7680!) */
        h.vocab_size        = 151936u;
        h.hidden_size       = 2560u;
        h.intermediate_size = 9728u;
        h.n_layers          = 27u;
        h.n_heads           = 32u;
        h.n_kv_heads        = 8u;
        h.head_dim          = 128u;
        h.max_seq_len       = 512u;
        h.n_extract_layers  = 3u;
        h.extract_layers[0] = 8u;
        h.extract_layers[1] = 17u;
        h.extract_layers[2] = 26u;
    } else {
        return -2;
    }

    h.total_bytes = q3_compute_layout(&h, NULL, NULL);
    FILE *f = fopen(path, "wb");
    if (!f) return -3;
    if (fwrite(&h, sizeof(h), 1, f) != 1) { fclose(f); return -4; }

    uint64_t rng = seed ? seed : UINT64_C(0x5157454E33);
    const uint32_t D   = h.hidden_size;
    const uint32_t M   = h.intermediate_size;
    const uint32_t QD  = h.n_heads * h.head_dim;
    const uint32_t KVD = h.n_kv_heads * h.head_dim;
    const uint32_t HD  = h.head_dim;
    const float w_std  = 1.0f / sqrtf((float)D);
    size_t off = h.data_offset;

    /* Embeddings FP16 */
    off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
    if (q3_pad_to(f, off) != 0) goto fail;
    {
        uint16_t *row16 = (uint16_t *)malloc((size_t)D * sizeof(uint16_t));
        if (!row16) goto fail;
        for (uint32_t v = 0; v < h.vocab_size; ++v) {
            for (uint32_t d = 0; d < D; ++d) row16[d] = q3_f32_to_f16(q3_lcg_f(&rng) * 0.1f);
            if (fwrite(row16, sizeof(uint16_t), D, f) != D) { free(row16); goto fail; }
        }
        free(row16);
        off += (size_t)h.vocab_size * D * sizeof(uint16_t);
    }

    /* Layers */
    float *ones = (float *)malloc((size_t)((D > HD) ? D : HD) * sizeof(float));
    if (!ones) goto fail;
    for (uint32_t i = 0; i < ((D > HD) ? D : HD); ++i) ones[i] = 1.0f;

    for (uint32_t l = 0; l < h.n_layers; ++l) {
        off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
        size_t cnts[4] = { D, D, HD, HD };
        for (int k = 0; k < 4; ++k) {
            off = q3_align_up(off, 64u);
            if (q3_pad_to(f, off) != 0) { free(ones); goto fail; }
            if (fwrite(ones, sizeof(float), cnts[k], f) != cnts[k]) { free(ones); goto fail; }
            off += cnts[k] * sizeof(float);
        }
        const uint32_t dims[7][2] = {
            { QD, D }, { KVD, D }, { KVD, D }, { D, QD },
            { M,  D }, { M,   D }, { D,   M }
        };
        for (int k = 0; k < 7; ++k) {
            off = q3_align_up(off, 64u);
            if (q3_pad_to(f, off) != 0) { free(ones); goto fail; }
            if (q3_write_rand_b3(f, &rng, dims[k][0], dims[k][1], fmt, w_std) != 0) {
                free(ones); goto fail;
            }
            off += qi_b3_mat_bytes(dims[k][0], dims[k][1], fmt);
        }
    }
    free(ones);

    off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
    if (q3_pad_to(f, off) != 0) goto fail;
    fclose(f);
    return 0;

fail:
    fclose(f);
    remove(path);
    return -5;
}

/* ============================================================================
 * 6. Streaming Safetensors (Qwen3-4B) + tokenizer.json -> .tdb3t Converter
 * ============================================================================ */

#define QI_QWEN3_MAX_SHARDS 16u

typedef struct {
    char     name[192];
    int      dtype; /* 0=F32, 1=F16, 2=BF16 */
    uint32_t shard_idx;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t s0, s1;
} q3_st_t;

static const char *q3_ws(const char *p, const char *e) {
    while (p < e && isspace((unsigned char)*p)) p++;
    return p;
}

static unsigned q3_hex4(const char *p) {
    unsigned cp = 0;
    for (int k = 0; k < 4; ++k) {
        char hc = p[k];
        unsigned v = (hc >= '0' && hc <= '9') ? (unsigned)(hc - '0')
                   : (hc >= 'a' && hc <= 'f') ? (unsigned)(hc - 'a' + 10)
                   : (hc >= 'A' && hc <= 'F') ? (unsigned)(hc - 'A' + 10) : 0u;
        cp = (cp << 4) | v;
    }
    return cp;
}

static const char *q3_jstr(const char *p, const char *e, char *o, size_t cap) {
    p = q3_ws(p, e);
    if (p >= e || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < e && *p != '"') {
        if (*p == '\\' && p + 1 < e) {
            p++;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'u' && p + 4 < e) {
                unsigned cp = q3_hex4(p + 1);
                p += 5;
                /* Handle UTF-16 surrogate pairs (\uD800..\uDBFF followed by \uDC00..\uDFFF) */
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 5 < e && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = q3_hex4(p + 2);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (cp < 0x80u) {
                    if (o && n + 1 < cap) o[n++] = (char)cp;
                } else if (cp < 0x800u) {
                    if (o && n + 2 < cap) {
                        o[n++] = (char)(0xC0u | (cp >> 6));
                        o[n++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else if (cp < 0x10000u) {
                    if (o && n + 3 < cap) {
                        o[n++] = (char)(0xE0u | (cp >> 12));
                        o[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        o[n++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else {
                    if (o && n + 4 < cap) {
                        o[n++] = (char)(0xF0u | (cp >> 18));
                        o[n++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                        o[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        o[n++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
                continue;
            }
            if (o && n + 1 < cap) o[n++] = c;
            p++;
            continue;
        }
        if (o && n + 1 < cap) o[n++] = *p;
        p++;
    }
    if (o && cap) o[n] = '\0';
    return (p < e && *p == '"') ? p + 1 : NULL;
}

static const char *q3_ju64(const char *p, const char *e, uint64_t *v) {
    p = q3_ws(p, e);
    if (p >= e || !isdigit((unsigned char)*p)) return NULL;
    uint64_t x = 0;
    while (p < e && isdigit((unsigned char)*p)) { x = x * 10u + (uint64_t)(*p - '0'); p++; }
    if (v) *v = x;
    return p;
}

static const char *q3_jskip(const char *p, const char *e) {
    p = q3_ws(p, e);
    if (p >= e) return NULL;
    if (*p == '"') return q3_jstr(p, e, NULL, 0);
    if (*p == '{' || *p == '[') {
        char o = *p, c = (*p == '{') ? '}' : ']';
        int d = 0;
        while (p < e) {
            if (*p == '"') { p = q3_jstr(p, e, NULL, 0); if (!p) return NULL; continue; }
            if (*p == o) d++; else if (*p == c && --d == 0) return p + 1;
            p++;
        }
        return NULL;
    }
    while (p < e && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static const q3_st_t *q3_st_find(const q3_st_t *arr, size_t n, const char *name) {
    for (size_t i = 0; i < n; ++i) if (strcmp(arr[i].name, name) == 0) return &arr[i];
    return NULL;
}

static int q3_read_slice_f32(FILE *const *ins, const uint64_t *data_bases, const q3_st_t *t,
                             size_t elem_off, size_t count, float *dst) {
    FILE *in = ins[t->shard_idx];
    uint64_t data_base = data_bases[t->shard_idx];
    size_t elem_sz = (t->dtype == 0) ? 4u : 2u;
    if (fseeko(in, (off_t)(data_base + t->s0 + elem_off * elem_sz), SEEK_SET) != 0) return -1;
    if (t->dtype == 0) return (fread(dst, sizeof(float), count, in) == count) ? 0 : -2;
    uint16_t *tmp = (uint16_t *)malloc(count * sizeof(uint16_t));
    if (!tmp) return -3;
    int rc = (fread(tmp, sizeof(uint16_t), count, in) == count) ? 0 : -2;
    if (rc == 0) {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = (t->dtype == 1) ? qi_fp16_to_fp32(tmp[i]) : qi_bf16_to_fp32(tmp[i]);
        }
    }
    free(tmp);
    return rc;
}

static int q3_stream_f32(FILE *const *ins, const uint64_t *bases, FILE *out, const q3_st_t *t,
                         size_t cnt, float def, size_t *off) {
    *off = q3_align_up(*off, 64u);
    if (q3_pad_to(out, *off) != 0) return -1;
    float *buf = (float *)malloc(cnt * sizeof(float));
    if (!buf) return -2;
    if (t) {
        if (q3_read_slice_f32(ins, bases, t, 0u, cnt, buf) != 0) { free(buf); return -3; }
    } else {
        for (size_t i = 0; i < cnt; ++i) buf[i] = def;
    }
    int rc = (fwrite(buf, sizeof(float), cnt, out) == cnt) ? 0 : -4;
    free(buf);
    if (rc == 0) *off += cnt * sizeof(float);
    return rc;
}

static int q3_stream_b3(FILE *const *ins, const uint64_t *bases, FILE *out, const q3_st_t *t,
                        uint32_t rows, uint32_t cols, qi_b3_fmt_t fmt, size_t *off) {
    *off = q3_align_up(*off, 64u);
    if (q3_pad_to(out, *off) != 0) return -1;
    size_t rb = qi_b3_mat_bytes(1u, cols, fmt);
    const int use_tile16 = ((rows % 16u) == 0u);
    float   *rf     = (float *)calloc(cols, sizeof(float));
    uint8_t *strip  = (uint8_t *)malloc((use_tile16 ? 16u : 1u) * rb);
    uint8_t *packed = use_tile16 ? (uint8_t *)malloc(16u * rb) : NULL;
    if (!rf || !strip || (use_tile16 && !packed)) {
        free(rf); free(strip); free(packed);
        return -2;
    }
    int rc = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (t && r < (uint32_t)t->shape[0]) {
            size_t sc = (size_t)t->shape[1];
            size_t cp = (sc < cols) ? sc : cols;
            memset(rf, 0, (size_t)cols * sizeof(float));
            if (q3_read_slice_f32(ins, bases, t, (size_t)r * sc, cp, rf) != 0) { rc = -3; break; }
        } else {
            memset(rf, 0, (size_t)cols * sizeof(float));
        }
        uint8_t *dst_row = use_tile16 ? (strip + (size_t)(r & 15u) * rb) : strip;
        if (fmt == QI_B3_FMT_B3_9) qi_b3_quantize_row_9(rf, cols, (qi_b3_block9_t *)dst_row);
        else                       qi_b3_quantize_row_27(rf, cols, (qi_b3_block27_t *)dst_row);
        if (use_tile16) {
            if ((r & 15u) == 15u) {
                qi_b3_repack_strip16_to_tile16(strip, cols, fmt, packed);
                if (fwrite(packed, 1, 16u * rb, out) != 16u * rb) { rc = -4; break; }
            }
        } else {
            if (fwrite(strip, 1, rb, out) != rb) { rc = -4; break; }
        }
    }
    free(rf); free(strip); free(packed);
    if (rc == 0) *off += (size_t)rows * rb;
    return rc;
}

/* Compile HuggingFace tokenizer.json ("model": { "vocab", "merges" }) into compact QIBPE01 blob */
static uint8_t *compile_hf_tokenizer_json(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseeko(f, 0, SEEK_END);
    size_t fsz = (size_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
    char *json = (char *)malloc(fsz + 1u);
    if (!json || fread(json, 1, fsz, f) != fsz) { free(json); fclose(f); return NULL; }
    json[fsz] = '\0';
    fclose(f);

    /* Anchor to "model" section first if present, then find "vocab": { ... } */
    const char *end = json + fsz;
    const char *mroot = strstr(json, "\"model\"");
    const char *vp = strstr(mroot ? mroot : json, "\"vocab\"");
    if (!vp) { free(json); return NULL; }
    vp = strchr(vp + 7, '{');
    if (!vp) { free(json); return NULL; }
    vp++;

    char **vocab = NULL;
    uint32_t max_id = 0u, vcap = 0u;
    const char *p = vp;
    char tok[512];
    while (p && p < end) {
        p = q3_ws(p, end);
        if (p >= end || *p == '}') { if (p < end) p++; break; }
        if (*p == ',') { p++; continue; }
        p = q3_jstr(p, end, tok, sizeof(tok));
        if (!p) break;
        p = q3_ws(p, end); if (p < end && *p == ':') p++;
        uint64_t tid = 0;
        p = q3_ju64(p, end, &tid);
        if (!p) break;
        if ((uint32_t)tid >= vcap) {
            uint32_t nc = (uint32_t)tid + 4096u;
            char **nv = (char **)realloc(vocab, (size_t)nc * sizeof(char *));
            if (!nv) break;
            memset(nv + vcap, 0, (size_t)(nc - vcap) * sizeof(char *));
            vocab = nv; vcap = nc;
        }
        free(vocab[tid]);
        vocab[tid] = strdup(tok);
        if ((uint32_t)tid + 1u > max_id) max_id = (uint32_t)tid + 1u;
    }

    if (max_id == 0u) { free(vocab); free(json); return NULL; }

    /* Temporary hash table to resolve merge strings -> token IDs */
    uint32_t hcap = next_pow2_u32(max_id * 2u + 16u);
    bpe_vocab_slot_t *ht = (bpe_vocab_slot_t *)calloc(hcap, sizeof(*ht));
    if (!ht) {
        for (uint32_t i = 0; i < max_id; ++i) free(vocab[i]);
        free(vocab); free(json); return NULL;
    }
    uint32_t hmask = hcap - 1u;
    for (uint32_t id = 0; id < max_id; ++id) {
        if (!vocab[id]) continue;
        size_t sl = strlen(vocab[id]);
        uint32_t slt = (uint32_t)fnv1a_bytes((const uint8_t *)vocab[id], sl) & hmask;
        while (ht[slt].used) slt = (slt + 1u) & hmask;
        ht[slt].str = (const uint8_t *)vocab[id];
        ht[slt].len = (uint16_t)sl;
        ht[slt].id  = id;
        ht[slt].used = 1u;
    }

    qi_qwen3_bpe_t tmp_bpe;
    memset(&tmp_bpe, 0, sizeof(tmp_bpe));
    tmp_bpe.vocab_ht = ht;
    tmp_bpe.vocab_ht_cap = hcap;

    /* Parse "merges": [ "a b", ... ] or [ ["a","b"], ... ] */
    uint32_t *triples = NULL;
    uint32_t mcnt = 0u, mcap = 0u;
    const char *mp = strstr(p ? p : json, "\"merges\"");
    if (mp) {
        mp = strchr(mp + 8, '[');
        if (mp) {
            mp++;
            char a[256], b[256], merged[512];
            while (mp && mp < end) {
                mp = q3_ws(mp, end);
                if (mp >= end || *mp == ']') break;
                if (*mp == ',') { mp++; continue; }
                a[0] = '\0'; b[0] = '\0';
                if (*mp == '[') {
                    mp++;
                    mp = q3_jstr(mp, end, a, sizeof(a));
                    if (!mp) break;
                    mp = q3_ws(mp, end); if (mp < end && *mp == ',') mp++;
                    mp = q3_jstr(mp, end, b, sizeof(b));
                    if (!mp) break;
                    while (mp < end && *mp != ']') mp++;
                    if (mp < end) mp++;
                } else if (*mp == '"') {
                    mp = q3_jstr(mp, end, merged, sizeof(merged));
                    if (!mp) break;
                    char *sp = strchr(merged, ' ');
                    if (sp) {
                        *sp = '\0';
                        snprintf(a, sizeof(a), "%.255s", merged);
                        snprintf(b, sizeof(b), "%.255s", sp + 1);
                    }
                } else {
                    mp = q3_jskip(mp, end);
                    continue;
                }
                if (a[0] && b[0]) {
                    snprintf(merged, sizeof(merged), "%.255s%.255s", a, b);
                    uint32_t id_a = 0, id_b = 0, id_m = 0;
                    if (bpe_vocab_lookup(&tmp_bpe, (const uint8_t *)a, strlen(a), &id_a) &&
                        bpe_vocab_lookup(&tmp_bpe, (const uint8_t *)b, strlen(b), &id_b) &&
                        bpe_vocab_lookup(&tmp_bpe, (const uint8_t *)merged, strlen(merged), &id_m)) {
                        if (mcnt == mcap) {
                            mcap = mcap ? mcap * 2u : 16384u;
                            triples = (uint32_t *)realloc(triples, (size_t)mcap * 3u * sizeof(uint32_t));
                        }
                        triples[mcnt * 3u + 0u] = id_a;
                        triples[mcnt * 3u + 1u] = id_b;
                        triples[mcnt * 3u + 2u] = id_m;
                        mcnt++;
                    }
                }
            }
        }
    }

    size_t blob_sz = 16u + (size_t)mcnt * 12u;
    for (uint32_t i = 0; i < max_id; ++i) {
        blob_sz += 2u + (vocab[i] ? strlen(vocab[i]) : 0u);
    }

    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    if (blob) {
        memcpy(blob, QI_BPE_MAGIC, 8);
        memcpy(blob + 8,  &max_id, 4);
        memcpy(blob + 12, &mcnt,   4);
        size_t pos = 16u;
        for (uint32_t i = 0; i < max_id; ++i) {
            uint16_t sl = vocab[i] ? (uint16_t)strlen(vocab[i]) : 0u;
            memcpy(blob + pos, &sl, 2); pos += 2u;
            if (sl > 0u) { memcpy(blob + pos, vocab[i], sl); pos += sl; }
        }
        if (mcnt > 0u) {
            memcpy(blob + pos, triples, (size_t)mcnt * 12u);
            pos += (size_t)mcnt * 12u;
        }
        *out_len = pos;
    }

    free(triples);
    free(ht);
    for (uint32_t i = 0; i < max_id; ++i) free(vocab[i]);
    free(vocab);
    free(json);
    return blob;
}

int qi_safetensors_to_tdb3t_multi(const char *const *shard_paths,
                                  uint32_t n_shards,
                                  const char *tokenizer_json_path,
                                  const char *tdb3t_path,
                                  qi_b3_fmt_t target_fmt,
                                  uint32_t max_layers,
                                  qi_qwen3_conv_progress_cb progress_cb,
                                  void *user_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    if (!shard_paths || n_shards == 0u || n_shards > QI_QWEN3_MAX_SHARDS || !tdb3t_path) return -1;

    FILE    *ins[QI_QWEN3_MAX_SHARDS];
    uint64_t data_bases[QI_QWEN3_MAX_SHARDS];
    memset(ins, 0, sizeof(ins));
    memset(data_bases, 0, sizeof(data_bases));

    q3_st_t *items = NULL;
    size_t count = 0, cap = 0;
    uint8_t *tok_blob = NULL;
    FILE *out = NULL;
    int ret = -7;

    if (progress_cb) progress_cb(2, "Lendo cabeçalhos Qwen3...", user_ctx);

    for (uint32_t s = 0; s < n_shards; ++s) {
        if (!shard_paths[s]) { ret = -1; goto fail_open; }
        ins[s] = fopen(shard_paths[s], "rb");
        if (!ins[s]) {
            if (err_buf) snprintf(err_buf, err_cap, "cannot open Qwen3 shard: %s", shard_paths[s]);
            ret = -2;
            goto fail_open;
        }
        uint64_t hlen = 0;
        if (fread(&hlen, 8, 1, ins[s]) != 1 || hlen == 0u || hlen > (64u * 1024u * 1024u)) {
            ret = -3;
            goto fail_open;
        }
        char *json = (char *)malloc((size_t)hlen + 1u);
        if (!json || fread(json, 1, (size_t)hlen, ins[s]) != (size_t)hlen) {
            free(json);
            ret = -4;
            goto fail_open;
        }
        json[hlen] = '\0';
        data_bases[s] = 8u + hlen;

        const char *p = q3_ws(json, json + hlen), *end = json + hlen;
        if (p < end && *p == '{') p++;
        while (p && p < end) {
            p = q3_ws(p, end);
            if (p >= end || *p == '}') break;
            if (*p == ',') { p++; continue; }
            char key[192];
            p = q3_jstr(p, end, key, sizeof(key));
            if (!p) break;
            p = q3_ws(p, end); if (p < end && *p == ':') p++;
            p = q3_ws(p, end);
            if (strcmp(key, "__metadata__") == 0 || *p != '{') { p = q3_jskip(p, end); continue; }
            p++;
            q3_st_t t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "%s", key);
            t.dtype = -1;
            t.shard_idx = s;
            while (p && p < end) {
                p = q3_ws(p, end);
                if (p >= end || *p == '}') { if (p < end) p++; break; }
                if (*p == ',') { p++; continue; }
                char fk[64];
                p = q3_jstr(p, end, fk, sizeof(fk)); if (!p) break;
                p = q3_ws(p, end); if (p < end && *p == ':') p++;
                p = q3_ws(p, end);
                if (strcmp(fk, "dtype") == 0) {
                    char dt[16]; p = q3_jstr(p, end, dt, sizeof(dt));
                    if (strcmp(dt, "F32") == 0) t.dtype = 0;
                    else if (strcmp(dt, "F16") == 0) t.dtype = 1;
                    else if (strcmp(dt, "BF16") == 0) t.dtype = 2;
                } else if (strcmp(fk, "shape") == 0 && *p == '[') {
                    p++;
                    while (p < end) {
                        p = q3_ws(p, end);
                        if (*p == ']') { p++; break; }
                        if (*p == ',') { p++; continue; }
                        uint64_t dv = 0; p = q3_ju64(p, end, &dv); if (!p) break;
                        if (t.ndim < 4u) t.shape[t.ndim++] = dv;
                    }
                } else if (strcmp(fk, "data_offsets") == 0 && *p == '[') {
                    p++; p = q3_ju64(p, end, &t.s0); p = q3_ws(p, end);
                    if (p && *p == ',') p++;
                    p = q3_ju64(p, end, &t.s1);
                    while (p && p < end && *p != ']') p++;
                    if (p && p < end) p++;
                } else { p = q3_jskip(p, end); }
            }
            if (t.dtype >= 0) {
                if (count == cap) {
                    cap = cap ? cap * 2u : 256u;
                    items = (q3_st_t *)realloc(items, cap * sizeof(*items));
                }
                items[count++] = t;
            }
        }
        free(json);
    }

    /* Auto-detect "model." vs "model.language_model." prefix */
    const char *pfx = "model.";
    if (!q3_st_find(items, count, "model.embed_tokens.weight") &&
        q3_st_find(items, count, "model.language_model.embed_tokens.weight")) {
        pfx = "model.language_model.";
    }

    char nm[192];
    snprintf(nm, sizeof(nm), "%sembed_tokens.weight", pfx);
    const q3_st_t *emb_t = q3_st_find(items, count, nm);
    snprintf(nm, sizeof(nm), "%slayers.0.self_attn.q_proj.weight", pfx);
    const q3_st_t *q0_t  = q3_st_find(items, count, nm);
    snprintf(nm, sizeof(nm), "%slayers.0.self_attn.k_proj.weight", pfx);
    const q3_st_t *k0_t  = q3_st_find(items, count, nm);
    snprintf(nm, sizeof(nm), "%slayers.0.self_attn.q_norm.weight", pfx);
    const q3_st_t *qn0_t = q3_st_find(items, count, nm);
    snprintf(nm, sizeof(nm), "%slayers.0.mlp.gate_proj.weight", pfx);
    const q3_st_t *g0_t  = q3_st_find(items, count, nm);
    if (!emb_t || !q0_t || !k0_t || !g0_t) {
        if (err_buf) snprintf(err_buf, err_cap, "missing Qwen3 core tensors across %u shard(s)", n_shards);
        ret = -5;
        goto fail_open;
    }

    uint32_t total_found = 0u;
    for (uint32_t i = 0; i < 128u; ++i) {
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.q_proj.weight", pfx, i);
        if (q3_st_find(items, count, nm)) total_found = i + 1u;
        else break;
    }
    uint32_t keep_layers = (max_layers > 0u && max_layers <= total_found)
                         ? max_layers
                         : (total_found >= 27u ? 27u : total_found);

    qi_qwen3_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, QI_TDB3T_MAGIC, 8);
    h.version           = QI_TDB3T_VERSION;
    h.b3_fmt            = (uint32_t)target_fmt;
    h.vocab_size        = (uint32_t)emb_t->shape[0];
    h.hidden_size       = (uint32_t)emb_t->shape[1];
    h.intermediate_size = (uint32_t)g0_t->shape[0];
    h.n_layers          = keep_layers;
    h.head_dim          = qn0_t ? (uint32_t)qn0_t->shape[0] : 128u;
    h.n_heads           = (uint32_t)q0_t->shape[0] / h.head_dim;
    h.n_kv_heads        = (uint32_t)k0_t->shape[0] / h.head_dim;
    h.max_seq_len       = 512u;
    if (keep_layers >= 27u) {
        h.n_extract_layers  = 3u;
        h.extract_layers[0] = 8u;
        h.extract_layers[1] = 17u;
        h.extract_layers[2] = 26u;
    } else {
        h.n_extract_layers  = 1u;
        h.extract_layers[0] = keep_layers - 1u;
    }
    h.pad_token_id      = 151643u;
    h.im_start_id       = 151644u;
    h.im_end_id         = 151645u;
    h.think_start_id    = 151667u;
    h.think_end_id      = 151668u;
    h.rope_theta        = 1000000.0f;
    h.rms_eps           = 1e-6f;
    if ((h.hidden_size % 16u) == 0u && (h.intermediate_size % 16u) == 0u &&
        ((h.n_heads * h.head_dim) % 16u) == 0u && ((h.n_kv_heads * h.head_dim) % 16u) == 0u) {
        h.flags |= QI_TDB3T_FLAG_TILE16_256B;
    }
    h.data_offset       = QI_TDB3T_PAGE_ALIGN;

    if (progress_cb) progress_cb(5, "Compilando tokenizador BPE...", user_ctx);
    size_t tok_len = 0u;
    tok_blob = (tokenizer_json_path && tokenizer_json_path[0])
             ? compile_hf_tokenizer_json(tokenizer_json_path, &tok_len) : NULL;

    out = fopen(tdb3t_path, "wb");
    if (!out) { ret = -6; goto fail_open; }
    if (fwrite(&h, sizeof(h), 1, out) != 1) goto fail_io;

    size_t off = h.data_offset;
    const uint32_t D   = h.hidden_size;
    const uint32_t M   = h.intermediate_size;
    const uint32_t QD  = h.n_heads * h.head_dim;
    const uint32_t KVD = h.n_kv_heads * h.head_dim;
    const uint32_t HD  = h.head_dim;

    /* 1. Stream embed_tokens -> FP16 */
    if (progress_cb) progress_cb(8, "Convertendo embeddings Qwen3...", user_ctx);
    off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
    if (q3_pad_to(out, off) != 0) goto fail_io;
    {
        float    *rf = (float *)malloc((size_t)D * sizeof(float));
        uint16_t *rh = (uint16_t *)malloc((size_t)D * sizeof(uint16_t));
        if (!rf || !rh) { free(rf); free(rh); goto fail_io; }
        for (uint32_t v = 0; v < h.vocab_size; ++v) {
            if (q3_read_slice_f32(ins, data_bases, emb_t, (size_t)v * D, D, rf) != 0) {
                free(rf); free(rh); goto fail_io;
            }
            for (uint32_t d = 0; d < D; ++d) rh[d] = q3_f32_to_f16(rf[d]);
            if (fwrite(rh, sizeof(uint16_t), D, out) != D) { free(rf); free(rh); goto fail_io; }
            if (progress_cb && (v & 8191u) == 0u && h.vocab_size > 0u) {
                int pct = 8 + (int)((14u * v) / h.vocab_size);
                progress_cb(pct, "Convertendo embeddings Qwen3...", user_ctx);
            }
        }
        free(rf); free(rh);
        off += (size_t)h.vocab_size * D * sizeof(uint16_t);
    }

    /* 2. Stream layers 0..keep_layers-1 -> Base-3 directly across shards */
    for (uint32_t l = 0; l < keep_layers; ++l) {
        if (progress_cb) {
            char stg[64];
            snprintf(stg, sizeof(stg), "Qwen3 Base-3 camada %u/%u...", l + 1u, keep_layers);
            int pct = 22 + (int)((74u * l) / (keep_layers ? keep_layers : 1u));
            progress_cb(pct, stg, user_ctx);
        }
        off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
        snprintf(nm, sizeof(nm), "%slayers.%u.input_layernorm.weight", pfx, l);
        if (q3_stream_f32(ins, data_bases, out, q3_st_find(items, count, nm), D, 1.0f, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.post_attention_layernorm.weight", pfx, l);
        if (q3_stream_f32(ins, data_bases, out, q3_st_find(items, count, nm), D, 1.0f, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.q_norm.weight", pfx, l);
        if (q3_stream_f32(ins, data_bases, out, q3_st_find(items, count, nm), HD, 1.0f, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.k_norm.weight", pfx, l);
        if (q3_stream_f32(ins, data_bases, out, q3_st_find(items, count, nm), HD, 1.0f, &off) != 0) goto fail_io;

        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.q_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), QD, D, target_fmt, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.k_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), KVD, D, target_fmt, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.v_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), KVD, D, target_fmt, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.self_attn.o_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), D, QD, target_fmt, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.mlp.gate_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), M, D, target_fmt, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.mlp.up_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), M, D, target_fmt, &off) != 0) goto fail_io;
        snprintf(nm, sizeof(nm), "%slayers.%u.mlp.down_proj.weight", pfx, l);
        if (q3_stream_b3(ins, data_bases, out, q3_st_find(items, count, nm), D, M, target_fmt, &off) != 0) goto fail_io;
    }

    /* 3. Append embedded binary BPE tokenizer (page-aligned tail!) */
    if (progress_cb) progress_cb(97, "Gravando tokenizador BPE...", user_ctx);
    off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
    if (q3_pad_to(out, off) != 0) goto fail_io;
    if (tok_blob && tok_len > 0u) {
        h.tok_offset = (uint64_t)off;
        h.tok_bytes  = (uint64_t)tok_len;
        if (fwrite(tok_blob, 1, tok_len, out) != tok_len) goto fail_io;
        off += tok_len;
        off = q3_align_up(off, QI_TDB3T_PAGE_ALIGN);
        if (q3_pad_to(out, off) != 0) goto fail_io;
    }

    h.total_bytes = (uint64_t)off;
    fseeko(out, 0, SEEK_SET);
    if (fwrite(&h, sizeof(h), 1, out) != 1) goto fail_io;

    fclose(out);
    free(tok_blob);
    free(items);
    for (uint32_t s = 0; s < n_shards; ++s) if (ins[s]) fclose(ins[s]);
    if (progress_cb) progress_cb(100, "Qwen3 Base-3 (.tdb3t) pronto!", user_ctx);
    return 0;

fail_io:
    if (err_buf && err_buf[0] == '\0') snprintf(err_buf, err_cap, "I/O error writing .tdb3t");
    if (out) fclose(out);
    remove(tdb3t_path);
    ret = -7;

fail_open:
    free(tok_blob);
    free(items);
    for (uint32_t s = 0; s < n_shards; ++s) if (ins[s]) fclose(ins[s]);
    return ret;
}

int qi_safetensors_to_tdb3t(const char *safetensors_path,
                            const char *tokenizer_json_path,
                            const char *tdb3t_path,
                            qi_b3_fmt_t target_fmt,
                            uint32_t max_layers,
                            char *err_buf,
                            size_t err_cap) {
    if (!safetensors_path) return -1;
    return qi_safetensors_to_tdb3t_multi(&safetensors_path, 1u, tokenizer_json_path,
                                         tdb3t_path, target_fmt, max_layers,
                                         NULL, NULL, err_buf, err_cap);
}
