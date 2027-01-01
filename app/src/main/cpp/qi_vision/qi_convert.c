/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_convert.c — Zero-Dependency C11 Streaming Safetensors -> .tdb3v Converter
 *
 * Parses the Safetensors JSON header in pure C11 without external libraries,
 * streams F32 / F16 / BF16 rows through Balanced Base-3 quantization (B3-27 or
 * B3-9), keeps sensitive norms/embedders/adaLN in FP32, and computes exact
 * cosine similarity metrics for every quantized matrix.
 */

#include "qi_convert.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Exact IEEE-754 FP16 & BF16 -> FP32 Converters
 * ============================================================================ */

float qi_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

float qi_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;

    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            /* Subnormal */
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

/* ============================================================================
 * 2. Minimal Zero-Dependency Safetensors JSON Header Parser
 * ============================================================================ */

typedef enum {
    ST_DTYPE_F32  = 0,
    ST_DTYPE_F16  = 1,
    ST_DTYPE_BF16 = 2,
    ST_DTYPE_OTHER = 99
} st_dtype_t;

typedef struct {
    char       name[192];
    st_dtype_t dtype;
    uint32_t   ndim;
    uint64_t   shape[4];
    uint64_t   off_start;
    uint64_t   off_end;
} st_tensor_t;

typedef struct {
    st_tensor_t *items;
    size_t       count;
    size_t       cap;
    uint64_t     data_base;
} st_index_t;

static void st_index_free(st_index_t *idx) {
    free(idx->items);
    memset(idx, 0, sizeof(*idx));
}

static int st_index_push(st_index_t *idx, const st_tensor_t *t) {
    if (idx->count == idx->cap) {
        size_t ncap = idx->cap ? idx->cap * 2u : 128u;
        st_tensor_t *ni = (st_tensor_t *)realloc(idx->items, ncap * sizeof(*ni));
        if (!ni) return -1;
        idx->items = ni;
        idx->cap = ncap;
    }
    idx->items[idx->count++] = *t;
    return 0;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p++;
        if (out && n + 1 < cap) out[n++] = *p;
        p++;
    }
    if (out && cap > 0) out[n] = '\0';
    if (p >= end || *p != '"') return NULL;
    return p + 1;
}

static const char *parse_json_u64(const char *p, const char *end, uint64_t *val) {
    p = skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        v = v * 10u + (uint64_t)(*p - '0');
        p++;
    }
    if (val) *val = v;
    return p;
}

static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 0;
        while (p < end) {
            if (*p == '"') {
                p = parse_json_str(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) { depth--; if (depth == 0) return p + 1; }
            p++;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static int parse_safetensors_header(FILE *f, st_index_t *idx) {
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, sizeof(hdr_len), 1, f) != 1) return -1;
    if (hdr_len == 0u || hdr_len > (64u * 1024u * 1024u)) return -2;

    char *json = (char *)malloc((size_t)hdr_len + 1u);
    if (!json) return -3;
    if (fread(json, 1, (size_t)hdr_len, f) != (size_t)hdr_len) {
        free(json); return -4;
    }
    json[hdr_len] = '\0';
    idx->data_base = 8u + hdr_len;

    const char *p = json;
    const char *end = json + hdr_len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') { free(json); return -5; }
    p++;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) break;
        if (*p == '}') break;
        if (*p == ',') { p++; continue; }

        char key[192];
        p = parse_json_str(p, end, key, sizeof(key));
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = skip_ws(p, end);

        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_value(p, end);
            if (!p) break;
            continue;
        }

        if (p >= end || *p != '{') {
            p = skip_json_value(p, end);
            if (!p) break;
            continue;
        }
        p++; /* enter tensor object */

        st_tensor_t t;
        memset(&t, 0, sizeof(t));
        snprintf(t.name, sizeof(t.name), "%s", key);
        t.dtype = ST_DTYPE_OTHER;

        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end) break;
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }

            char fk[64];
            p = parse_json_str(p, end, fk, sizeof(fk));
            if (!p) break;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') break;
            p++;
            p = skip_ws(p, end);

            if (strcmp(fk, "dtype") == 0) {
                char dt[32];
                p = parse_json_str(p, end, dt, sizeof(dt));
                if (!p) break;
                if (strcmp(dt, "F32") == 0) t.dtype = ST_DTYPE_F32;
                else if (strcmp(dt, "F16") == 0) t.dtype = ST_DTYPE_F16;
                else if (strcmp(dt, "BF16") == 0) t.dtype = ST_DTYPE_BF16;
            } else if (strcmp(fk, "shape") == 0 && p < end && *p == '[') {
                p++;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p >= end || *p == ']') { if (p < end) p++; break; }
                    if (*p == ',') { p++; continue; }
                    uint64_t dv = 0;
                    p = parse_json_u64(p, end, &dv);
                    if (!p) break;
                    if (t.ndim < 4u) t.shape[t.ndim++] = dv;
                }
            } else if (strcmp(fk, "data_offsets") == 0 && p < end && *p == '[') {
                p++;
                p = parse_json_u64(p, end, &t.off_start);
                if (!p) break;
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
                p = parse_json_u64(p, end, &t.off_end);
                if (!p) break;
                while (p < end && *p != ']') p++;
                if (p < end) p++;
            } else {
                p = skip_json_value(p, end);
                if (!p) break;
            }
        }

        if (t.dtype != ST_DTYPE_OTHER) {
            if (st_index_push(idx, &t) != 0) { free(json); return -6; }
        }
    }

    free(json);
    return 0;
}

static const st_tensor_t *st_find(const st_index_t *idx, const char *name) {
    if (!name) return NULL;
    for (size_t i = 0; i < idx->count; ++i) {
        if (strcmp(idx->items[i].name, name) == 0) return &idx->items[i];
    }
    /* Also allow common HuggingFace prefixes (`model.diffusion_model.`, `transformer.`) */
    for (size_t i = 0; i < idx->count; ++i) {
        const char *k = idx->items[i].name;
        if (strncmp(k, "model.diffusion_model.", 22) == 0 && strcmp(k + 22, name) == 0) return &idx->items[i];
        if (strncmp(k, "transformer.", 12) == 0 && strcmp(k + 12, name) == 0) return &idx->items[i];
    }
    return NULL;
}

static const st_tensor_t *st_find_alias(const st_index_t *idx, const char *a, const char *b, const char *c) {
    const st_tensor_t *t = st_find(idx, a);
    if (!t && b) t = st_find(idx, b);
    if (!t && c) t = st_find(idx, c);
    return t;
}

static int read_tensor_slice_f32(FILE *in, const st_index_t *idx,
                                 const st_tensor_t *t, size_t elem_off,
                                 size_t elem_cnt, float *out_f32) {
    size_t esz = (t->dtype == ST_DTYPE_F32) ? 4u : 2u;
    uint64_t byte_off = idx->data_base + t->off_start + (uint64_t)elem_off * esz;
    if (fseeko(in, (off_t)byte_off, SEEK_SET) != 0) return -1;

    if (t->dtype == ST_DTYPE_F32) {
        return (fread(out_f32, sizeof(float), elem_cnt, in) == elem_cnt) ? 0 : -2;
    }

    uint16_t *raw = (uint16_t *)malloc(elem_cnt * sizeof(uint16_t));
    if (!raw) return -3;
    if (fread(raw, sizeof(uint16_t), elem_cnt, in) != elem_cnt) {
        free(raw); return -4;
    }
    if (t->dtype == ST_DTYPE_F16) {
        for (size_t i = 0; i < elem_cnt; ++i) out_f32[i] = qi_fp16_to_fp32(raw[i]);
    } else {
        for (size_t i = 0; i < elem_cnt; ++i) out_f32[i] = qi_bf16_to_fp32(raw[i]);
    }
    free(raw);
    return 0;
}

/* ============================================================================
 * 3. Streaming Safetensors -> .tdb3v Writer (Canonical + FLUX.2 Klein 4B / Diffusers)
 * ============================================================================ */

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static int pad_out_to(FILE *f, size_t target) {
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

static int stream_fp32_tensor_ptr(FILE *in, FILE *out, const st_index_t *idx,
                                  const st_tensor_t *t, size_t expected_elems,
                                  float default_val, size_t *cur_off,
                                  qi_conv_report_t *rep) {
    *cur_off = align_up_sz(*cur_off, 64u);
    if (pad_out_to(out, *cur_off) != 0) return -1;

    float *buf = (float *)malloc(expected_elems * sizeof(float));
    if (!buf) return -2;

    if (t) {
        size_t total = 1u;
        for (uint32_t d = 0; d < t->ndim; ++d) total *= (size_t)t->shape[d];
        size_t copy_n = (total < expected_elems) ? total : expected_elems;
        if (read_tensor_slice_f32(in, idx, t, 0u, copy_n, buf) != 0) {
            free(buf); return -3;
        }
        for (size_t i = copy_n; i < expected_elems; ++i) buf[i] = default_val;
        rep->tensors_converted++;
    } else {
        for (size_t i = 0; i < expected_elems; ++i) buf[i] = default_val;
    }

    int rc = (fwrite(buf, sizeof(float), expected_elems, out) == expected_elems) ? 0 : -4;
    free(buf);
    if (rc == 0) {
        *cur_off += expected_elems * sizeof(float);
        rep->fp32_tensors++;
    }
    return rc;
}

static inline uint16_t conv_f32_to_f16(float f) {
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

static int stream_fp16_tensor_ptr(FILE *in, FILE *out, const st_index_t *idx,
                                  const st_tensor_t *t, size_t expected_elems,
                                  float default_val, size_t *cur_off,
                                  qi_conv_report_t *rep) {
    *cur_off = align_up_sz(*cur_off, 64u);
    if (pad_out_to(out, *cur_off) != 0) return -1;

    const size_t chunk_cap = 65536u;
    float    *fbuf = (float *)malloc(chunk_cap * sizeof(float));
    uint16_t *hbuf = (uint16_t *)malloc(chunk_cap * sizeof(uint16_t));
    if (!fbuf || !hbuf) { free(fbuf); free(hbuf); return -2; }

    size_t src_total = 0u;
    if (t) {
        src_total = 1u;
        for (uint32_t d = 0; d < t->ndim; ++d) src_total *= (size_t)t->shape[d];
    }

    int rc = 0;
    size_t done = 0u;
    while (done < expected_elems) {
        size_t n = expected_elems - done;
        if (n > chunk_cap) n = chunk_cap;

        size_t read_n = 0u;
        if (t && done < src_total) {
            read_n = src_total - done;
            if (read_n > n) read_n = n;
            if (read_tensor_slice_f32(in, idx, t, done, read_n, fbuf) != 0) {
                rc = -3; break;
            }
        }
        for (size_t i = read_n; i < n; ++i) fbuf[i] = default_val;
        for (size_t i = 0; i < n; ++i) hbuf[i] = conv_f32_to_f16(fbuf[i]);

        if (fwrite(hbuf, sizeof(uint16_t), n, out) != n) { rc = -4; break; }
        done += n;
    }

    free(fbuf);
    free(hbuf);
    if (rc == 0) {
        if (t) rep->tensors_converted++;
        rep->fp32_tensors++;
        *cur_off += expected_elems * sizeof(uint16_t);
    }
    return rc;
}

/*
 * Stream a 2D slice `t[row_off : row_off+rows, col_off : col_off+cols]` directly
 * into Balanced Base-3 bitplanes (`B3-27` or `B3-9`) with < 1 MiB scratch RAM!
 * Handles both standalone matrices AND fused FLUX.2 matrices (`linear1`, `linear2`, `img_mlp.0`).
 */
static int stream_b3_slice(FILE *in, FILE *out, const st_index_t *idx,
                           const st_tensor_t *t, uint32_t row_off, uint32_t col_off,
                           uint32_t rows, uint32_t cols, qi_b3_fmt_t fmt,
                           size_t *cur_off, qi_conv_report_t *rep, double *cos_sum) {
    *cur_off = align_up_sz(*cur_off, 64u);
    if (pad_out_to(out, *cur_off) != 0) return -1;

    size_t row_bytes = qi_b3_mat_bytes(1u, cols, fmt);
    const int use_tile16 = ((rows % 16u) == 0u);
    float   *row_f  = (float *)calloc(cols, sizeof(float));
    float   *row_d  = (float *)calloc(cols, sizeof(float));
    uint8_t *strip  = (uint8_t *)malloc((use_tile16 ? 16u : 1u) * row_bytes);
    uint8_t *packed = use_tile16 ? (uint8_t *)malloc(16u * row_bytes) : NULL;
    if (!row_f || !row_d || !strip || (use_tile16 && !packed)) {
        free(row_f); free(row_d); free(strip); free(packed);
        return -2;
    }

    double dot = 0.0, n_src = 0.0, n_dq = 0.0;
    int rc = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        memset(row_f, 0, (size_t)cols * sizeof(float));
        if (t && t->ndim == 2u && (row_off + r) < (uint32_t)t->shape[0]) {
            size_t src_cols = (size_t)t->shape[1];
            if (col_off < src_cols) {
                size_t avail = src_cols - col_off;
                size_t copy_c = (avail < cols) ? avail : cols;
                size_t elem_off = (size_t)(row_off + r) * src_cols + col_off;
                if (read_tensor_slice_f32(in, idx, t, elem_off, copy_c, row_f) != 0) {
                    rc = -3; break;
                }
            }
        }
        uint8_t *row_q = use_tile16 ? (strip + (size_t)(r & 15u) * row_bytes) : strip;
        if (fmt == QI_B3_FMT_B3_9) {
            qi_b3_quantize_row_9(row_f, cols, (qi_b3_block9_t *)row_q);
            qi_b3_dequantize_row_9((const qi_b3_block9_t *)row_q, cols, row_d);
        } else {
            qi_b3_quantize_row_27(row_f, cols, (qi_b3_block27_t *)row_q);
            qi_b3_dequantize_row_27((const qi_b3_block27_t *)row_q, cols, row_d);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            dot   += (double)row_f[c] * (double)row_d[c];
            n_src += (double)row_f[c] * (double)row_f[c];
            n_dq  += (double)row_d[c] * (double)row_d[c];
        }
        if (use_tile16) {
            if ((r & 15u) == 15u) {
                qi_b3_repack_strip16_to_tile16(strip, cols, fmt, packed);
                if (fwrite(packed, 1, 16u * row_bytes, out) != 16u * row_bytes) { rc = -4; break; }
            }
        } else {
            if (fwrite(strip, 1, row_bytes, out) != row_bytes) { rc = -4; break; }
        }
    }

    free(row_f); free(row_d); free(strip); free(packed);
    if (rc != 0) return rc;

    if (t) {
        rep->tensors_converted++;
        if (n_src > 1e-18 && n_dq > 1e-18) {
            double cos_sim = dot / sqrt(n_src * n_dq);
            *cos_sum += cos_sim;
            if (cos_sim < rep->min_b3_cosine) rep->min_b3_cosine = cos_sim;
        }
    }
    rep->b3_matrices++;
    *cur_off += (size_t)rows * row_bytes;
    return 0;
}

/* Stream 3 separate [D x D] tensors (Q, K, V) into one contiguous Base-3 [3*D x D] matrix */
static int stream_b3_concat3(FILE *in, FILE *out, const st_index_t *idx,
                             const st_tensor_t *tq, const st_tensor_t *tk, const st_tensor_t *tv,
                             uint32_t D, qi_b3_fmt_t fmt,
                             size_t *cur_off, qi_conv_report_t *rep, double *cos_sum) {
    *cur_off = align_up_sz(*cur_off, 64u);
    if (pad_out_to(out, *cur_off) != 0) return -1;

    const st_tensor_t *ts[3] = { tq, tk, tv };
    size_t row_bytes = qi_b3_mat_bytes(1u, D, fmt);
    const int use_tile16 = (((3u * D) % 16u) == 0u);
    float   *row_f  = (float *)calloc(D, sizeof(float));
    float   *row_d  = (float *)calloc(D, sizeof(float));
    uint8_t *strip  = (uint8_t *)malloc((use_tile16 ? 16u : 1u) * row_bytes);
    uint8_t *packed = use_tile16 ? (uint8_t *)malloc(16u * row_bytes) : NULL;
    if (!row_f || !row_d || !strip || (use_tile16 && !packed)) {
        free(row_f); free(row_d); free(strip); free(packed);
        return -2;
    }

    double dot = 0.0, n_src = 0.0, n_dq = 0.0;
    int rc = 0;
    uint32_t global_r = 0u;
    for (int k = 0; k < 3 && rc == 0; ++k) {
        const st_tensor_t *t = ts[k];
        for (uint32_t r = 0; r < D; ++r, ++global_r) {
            memset(row_f, 0, (size_t)D * sizeof(float));
            if (t && t->ndim == 2u && r < (uint32_t)t->shape[0]) {
                size_t src_cols = (size_t)t->shape[1];
                size_t copy_c = (src_cols < D) ? src_cols : D;
                if (read_tensor_slice_f32(in, idx, t, (size_t)r * src_cols, copy_c, row_f) != 0) {
                    rc = -3; break;
                }
            }
            uint8_t *row_q = use_tile16 ? (strip + (size_t)(global_r & 15u) * row_bytes) : strip;
            if (fmt == QI_B3_FMT_B3_9) {
                qi_b3_quantize_row_9(row_f, D, (qi_b3_block9_t *)row_q);
                qi_b3_dequantize_row_9((const qi_b3_block9_t *)row_q, D, row_d);
            } else {
                qi_b3_quantize_row_27(row_f, D, (qi_b3_block27_t *)row_q);
                qi_b3_dequantize_row_27((const qi_b3_block27_t *)row_q, D, row_d);
            }
            for (uint32_t c = 0; c < D; ++c) {
                dot   += (double)row_f[c] * (double)row_d[c];
                n_src += (double)row_f[c] * (double)row_f[c];
                n_dq  += (double)row_d[c] * (double)row_d[c];
            }
            if (use_tile16) {
                if ((global_r & 15u) == 15u) {
                    qi_b3_repack_strip16_to_tile16(strip, D, fmt, packed);
                    if (fwrite(packed, 1, 16u * row_bytes, out) != 16u * row_bytes) { rc = -4; break; }
                }
            } else {
                if (fwrite(strip, 1, row_bytes, out) != row_bytes) { rc = -4; break; }
            }
        }
        if (rc == 0 && t) rep->tensors_converted++;
    }

    free(row_f); free(row_d); free(strip); free(packed);
    if (rc != 0) return rc;

    if (n_src > 1e-18 && n_dq > 1e-18) {
        double cos_sim = dot / sqrt(n_src * n_dq);
        *cos_sum += cos_sim;
        if (cos_sim < rep->min_b3_cosine) rep->min_b3_cosine = cos_sim;
    }
    rep->b3_matrices++;
    *cur_off += (size_t)(3u * D) * row_bytes;
    return 0;
}

int qi_safetensors_to_tdb3v(const char *safetensors_path,
                            const char *tdb3v_path,
                            qi_b3_fmt_t target_fmt,
                            qi_conv_progress_cb progress_cb,
                            void *user_ctx,
                            qi_conv_report_t *out_report,
                            char *err_buf,
                            size_t err_cap) {
    if (!safetensors_path || !tdb3v_path) return -1;

    FILE *in = fopen(safetensors_path, "rb");
    if (!in) {
        if (err_buf) snprintf(err_buf, err_cap, "cannot open input: %s", safetensors_path);
        return -2;
    }

    fseeko(in, 0, SEEK_END);
    uint64_t in_size = (uint64_t)ftello(in);
    fseeko(in, 0, SEEK_SET);

    st_index_t idx;
    memset(&idx, 0, sizeof(idx));
    if (parse_safetensors_header(in, &idx) != 0) {
        if (err_buf) snprintf(err_buf, err_cap, "invalid safetensors header");
        fclose(in);
        return -3;
    }

    /* Infer DiT architecture dimensions from canonical QI or Diffusers/BFL FLUX.2 names */
    const st_tensor_t *t_img_in = st_find_alias(&idx, "img_in.weight", "x_embedder.weight", NULL);
    const st_tensor_t *t_txt_in = st_find_alias(&idx, "txt_in.weight", "context_embedder.weight", NULL);
    if (!t_img_in || t_img_in->ndim != 2u || !t_txt_in || t_txt_in->ndim != 2u) {
        if (err_buf) snprintf(err_buf, err_cap, "missing img_in/x_embedder or txt_in/context_embedder weight");
        st_index_free(&idx);
        fclose(in);
        return -4;
    }

    uint32_t D  = (uint32_t)t_img_in->shape[0];
    uint32_t PD = (uint32_t)t_img_in->shape[1];
    uint32_t TD = (uint32_t)t_txt_in->shape[1];

    /* Count double & single blocks (supports QI canonical, BFL FLUX.2, and Diffusers names!) */
    uint32_t n_double = 0u, n_single = 0u;
    char p1[160], p2[160], p3[160];
    for (;;) {
        snprintf(p1, sizeof(p1), "double_blocks.%u.img_qkv.weight", n_double);
        snprintf(p2, sizeof(p2), "double_blocks.%u.img_attn.qkv.weight", n_double);
        snprintf(p3, sizeof(p3), "transformer_blocks.%u.attn.to_q.weight", n_double);
        if (!st_find_alias(&idx, p1, p2, p3)) break;
        n_double++;
    }
    for (;;) {
        snprintf(p1, sizeof(p1), "single_blocks.%u.qkv.weight", n_single);
        snprintf(p2, sizeof(p2), "single_blocks.%u.linear1.weight", n_single);
        snprintf(p3, sizeof(p3), "single_transformer_blocks.%u.attn.to_qkv_mlp_proj.weight", n_single);
        if (!st_find_alias(&idx, p1, p2, p3)) break;
        n_single++;
    }

    /* Infer MLP dim M (handles split mlp_gate [M,D], fused img_mlp.0 [2M,D], fused linear1 [3D+2M,D]) */
    uint32_t M = D * 3u;
    const st_tensor_t *t_mlp = st_find_alias(&idx, "double_blocks.0.img_mlp_gate.weight",
                                             "single_blocks.0.mlp_gate.weight", NULL);
    if (t_mlp && t_mlp->ndim == 2u) {
        M = (uint32_t)t_mlp->shape[0];
    } else if ((t_mlp = st_find_alias(&idx, "double_blocks.0.img_mlp.0.weight",
                                      "transformer_blocks.0.ff.linear_in.weight", NULL)) != NULL && t_mlp->ndim == 2u) {
        M = (uint32_t)(t_mlp->shape[0] / 2u);
    } else if ((t_mlp = st_find_alias(&idx, "single_blocks.0.linear1.weight",
                                      "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight", NULL)) != NULL &&
               t_mlp->ndim == 2u && t_mlp->shape[0] > 3u * D) {
        M = (uint32_t)((t_mlp->shape[0] - 3u * D) / 2u);
    }

    uint32_t HD = (D >= 128u && (D % 128u) == 0u) ? 128u : 32u;
    const st_tensor_t *t_qn = st_find_alias(&idx, "double_blocks.0.img_q_norm.weight",
                                            "double_blocks.0.img_attn.norm.query_norm.scale",
                                            "transformer_blocks.0.attn.norm_q.weight");
    if (!t_qn) t_qn = st_find_alias(&idx, "single_blocks.0.q_norm.weight",
                                    "single_blocks.0.norm.query_norm.scale",
                                    "single_transformer_blocks.0.attn.norm_q.weight");
    if (t_qn && t_qn->ndim == 1u && t_qn->shape[0] > 0u) HD = (uint32_t)t_qn->shape[0];

    if ((D % 64u) != 0u || (M % 64u) != 0u || (D % HD) != 0u || (PD % 4u) != 0u) {
        if (err_buf) snprintf(err_buf, err_cap, "incompatible dims D=%u M=%u HD=%u PD=%u", D, M, HD, PD);
        st_index_free(&idx);
        fclose(in);
        return -5;
    }

    qi_dit_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, QI_TDB3V_MAGIC, 8);
    h.version         = QI_TDB3V_VERSION;
    h.arch            = (n_double > 0u) ? QI_DIT_ARCH_FLUX2_KLEIN : QI_DIT_ARCH_S3_DIT;
    h.b3_fmt          = (uint32_t)target_fmt;
    h.dim             = D;
    h.mlp_dim         = M;
    h.n_heads         = D / HD;
    h.head_dim        = HD;
    h.n_double_blocks = n_double;
    h.n_single_blocks = n_single;
    h.text_dim        = TD;
    h.patch_size      = 2u;
    h.latent_channels = PD / 4u;
    h.default_steps   = (n_double > 0u) ? 4u : 8u;
    h.rope_theta      = 2000.0f;
    h.rms_eps         = 1e-6f;
    h.vae_scale       = (h.latent_channels == 32u) ? 0.0f : 0.3611f;
    h.vae_shift       = (h.latent_channels == 32u) ? 0.0f : 0.1159f;
    h.flow_shift      = (n_double > 0u) ? 0.0f : 3.0f;
    h.flags           = QI_TDB3V_FLAG_VIDEO_CAPABLE |
                        QI_TDB3V_FLAG_TILE16_256B |
                        ((n_double > 0u) ? QI_TDB3V_FLAG_PARALLEL_SINGLE : 0u);
    h.data_offset     = QI_TDB3V_PAGE_ALIGN;

    FILE *out = fopen(tdb3v_path, "wb");
    if (!out) {
        if (err_buf) snprintf(err_buf, err_cap, "cannot create output: %s", tdb3v_path);
        st_index_free(&idx);
        fclose(in);
        return -6;
    }
    if (fwrite(&h, sizeof(h), 1, out) != 1) {
        fclose(out); st_index_free(&idx); fclose(in); return -7;
    }

    qi_conv_report_t rep;
    memset(&rep, 0, sizeof(rep));
    rep.min_b3_cosine = 1.0;
    rep.input_bytes   = in_size;

    double cos_sum = 0.0;
    size_t cur_off = h.data_offset;
    uint32_t total_blocks = n_double + n_single + 1u;

    if (progress_cb) progress_cb(0, "global_heads", user_ctx);

    /* 1. Small FP32 global heads */
    if (stream_fp32_tensor_ptr(in, out, &idx, t_img_in, (size_t)D * PD, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "img_in.bias", "x_embedder.bias", NULL),
                               D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "time_in.w1", "time_in.in_layer.weight",
                               "time_guidance_embed.timestep_embedder.linear_1.weight"),
                               (size_t)D * 256u, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "time_in.b1", "time_in.in_layer.bias",
                               "time_guidance_embed.timestep_embedder.linear_1.bias"),
                               D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "time_in.w2", "time_in.out_layer.weight",
                               "time_guidance_embed.timestep_embedder.linear_2.weight"),
                               (size_t)D * D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "time_in.b2", "time_in.out_layer.bias",
                               "time_guidance_embed.timestep_embedder.linear_2.bias"),
                               D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "final_proj.weight", "final_layer.linear.weight",
                               "proj_out.weight"),
                               (size_t)PD * D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "final_proj.bias", "final_layer.linear.bias",
                               "proj_out.bias"),
                               PD, 0.0f, &cur_off, &rep) != 0) {
        goto fail;
    }

    /* 2. Page-aligned FP16 txt_in + FLUX.2 shared global modulation matrices */
    cur_off = align_up_sz(cur_off, QI_TDB3V_PAGE_ALIGN);
    if (stream_fp16_tensor_ptr(in, out, &idx, t_txt_in, (size_t)D * TD, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, "txt_in.bias", "context_embedder.bias", NULL),
                               D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp16_tensor_ptr(in, out, &idx, st_find_alias(&idx,
                               "double_stream_modulation_img.linear.weight",
                               "double_stream_modulation_img.lin.weight",
                               "double_mod_img.weight"),
                               (size_t)(6u * D) * D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp16_tensor_ptr(in, out, &idx, st_find_alias(&idx,
                               "double_stream_modulation_txt.linear.weight",
                               "double_stream_modulation_txt.lin.weight",
                               "double_mod_txt.weight"),
                               (size_t)(6u * D) * D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp16_tensor_ptr(in, out, &idx, st_find_alias(&idx,
                               "single_stream_modulation.linear.weight",
                               "single_stream_modulation.lin.weight",
                               "single_mod.weight"),
                               (size_t)(3u * D) * D, 0.0f, &cur_off, &rep) != 0 ||
        stream_fp16_tensor_ptr(in, out, &idx, st_find_alias(&idx,
                               "norm_out.linear.weight",
                               "final_layer.adaLN_modulation.1.weight",
                               "final_mod.weight"),
                               (size_t)(2u * D) * D, 0.0f, &cur_off, &rep) != 0) {
        goto fail;
    }

    char a1[192], a2[192], a3[192];
    for (uint32_t i = 0; i < n_double; ++i) {
        cur_off = align_up_sz(cur_off, QI_TDB3V_PAGE_ALIGN);
        if (progress_cb) progress_cb((int)((i + 1u) * 100u / total_blocks), "double_block", user_ctx);

        snprintf(a1, sizeof(a1), "double_blocks.%u.img_q_norm.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.img_attn.norm.query_norm.scale", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.norm_q.weight", i);
        if (stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, a1, a2, a3), HD, 1.0f, &cur_off, &rep) != 0) goto fail;

        snprintf(a1, sizeof(a1), "double_blocks.%u.img_k_norm.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.img_attn.norm.key_norm.scale", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.norm_k.weight", i);
        if (stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, a1, a2, a3), HD, 1.0f, &cur_off, &rep) != 0) goto fail;

        snprintf(a1, sizeof(a1), "double_blocks.%u.txt_q_norm.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.txt_attn.norm.query_norm.scale", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.norm_added_q.weight", i);
        if (stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, a1, a2, a3), HD, 1.0f, &cur_off, &rep) != 0) goto fail;

        snprintf(a1, sizeof(a1), "double_blocks.%u.txt_k_norm.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.txt_attn.norm.key_norm.scale", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.norm_added_k.weight", i);
        if (stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, a1, a2, a3), HD, 1.0f, &cur_off, &rep) != 0) goto fail;

        /* Image stream QKV: fused (BFL/canonical) OR separate to_q/to_k/to_v (Diffusers FLUX.2!) */
        snprintf(a1, sizeof(a1), "double_blocks.%u.img_qkv.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.img_attn.qkv.weight", i);
        const st_tensor_t *img_qkv_fused = st_find_alias(&idx, a1, a2, NULL);
        if (img_qkv_fused) {
            if (stream_b3_slice(in, out, &idx, img_qkv_fused, 0, 0, 3u * D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        } else {
            snprintf(a1, sizeof(a1), "transformer_blocks.%u.attn.to_q.weight", i);
            snprintf(a2, sizeof(a2), "transformer_blocks.%u.attn.to_k.weight", i);
            snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.to_v.weight", i);
            if (stream_b3_concat3(in, out, &idx, st_find(&idx, a1), st_find(&idx, a2), st_find(&idx, a3),
                                  D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        }

        snprintf(a1, sizeof(a1), "double_blocks.%u.img_proj.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.img_attn.proj.weight", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.to_out.0.weight", i);
        if (stream_b3_slice(in, out, &idx, st_find_alias(&idx, a1, a2, a3), 0, 0, D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;

        snprintf(a1, sizeof(a1), "double_blocks.%u.img_mlp.0.weight", i);
        snprintf(a2, sizeof(a2), "transformer_blocks.%u.ff.linear_in.weight", i);
        const st_tensor_t *img_fused_mlp = st_find_alias(&idx, a1, a2, NULL);
        if (img_fused_mlp) {
            if (stream_b3_slice(in, out, &idx, img_fused_mlp, 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            if (stream_b3_slice(in, out, &idx, img_fused_mlp, M, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        } else {
            snprintf(a1, sizeof(a1), "double_blocks.%u.img_mlp_gate.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            snprintf(a1, sizeof(a1), "double_blocks.%u.img_mlp_up.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        }

        snprintf(a1, sizeof(a1), "double_blocks.%u.img_mlp_down.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.img_mlp.2.weight", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.ff.linear_out.weight", i);
        if (stream_b3_slice(in, out, &idx, st_find_alias(&idx, a1, a2, a3), 0, 0, D, M, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;

        /* Text stream QKV: fused (BFL/canonical) OR separate add_q/k/v_proj (Diffusers FLUX.2!) */
        snprintf(a1, sizeof(a1), "double_blocks.%u.txt_qkv.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.txt_attn.qkv.weight", i);
        const st_tensor_t *txt_qkv_fused = st_find_alias(&idx, a1, a2, NULL);
        if (txt_qkv_fused) {
            if (stream_b3_slice(in, out, &idx, txt_qkv_fused, 0, 0, 3u * D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        } else {
            snprintf(a1, sizeof(a1), "transformer_blocks.%u.attn.add_q_proj.weight", i);
            snprintf(a2, sizeof(a2), "transformer_blocks.%u.attn.add_k_proj.weight", i);
            snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.add_v_proj.weight", i);
            if (stream_b3_concat3(in, out, &idx, st_find(&idx, a1), st_find(&idx, a2), st_find(&idx, a3),
                                  D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        }

        snprintf(a1, sizeof(a1), "double_blocks.%u.txt_proj.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.txt_attn.proj.weight", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.attn.to_add_out.weight", i);
        if (stream_b3_slice(in, out, &idx, st_find_alias(&idx, a1, a2, a3), 0, 0, D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;

        snprintf(a1, sizeof(a1), "double_blocks.%u.txt_mlp.0.weight", i);
        snprintf(a2, sizeof(a2), "transformer_blocks.%u.ff_context.linear_in.weight", i);
        const st_tensor_t *txt_fused_mlp = st_find_alias(&idx, a1, a2, NULL);
        if (txt_fused_mlp) {
            if (stream_b3_slice(in, out, &idx, txt_fused_mlp, 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            if (stream_b3_slice(in, out, &idx, txt_fused_mlp, M, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        } else {
            snprintf(a1, sizeof(a1), "double_blocks.%u.txt_mlp_gate.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            snprintf(a1, sizeof(a1), "double_blocks.%u.txt_mlp_up.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        }

        snprintf(a1, sizeof(a1), "double_blocks.%u.txt_mlp_down.weight", i);
        snprintf(a2, sizeof(a2), "double_blocks.%u.txt_mlp.2.weight", i);
        snprintf(a3, sizeof(a3), "transformer_blocks.%u.ff_context.linear_out.weight", i);
        if (stream_b3_slice(in, out, &idx, st_find_alias(&idx, a1, a2, a3), 0, 0, D, M, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
    }

    for (uint32_t i = 0; i < n_single; ++i) {
        cur_off = align_up_sz(cur_off, QI_TDB3V_PAGE_ALIGN);
        if (progress_cb) progress_cb((int)((n_double + i + 1u) * 100u / total_blocks), "single_block", user_ctx);

        snprintf(a1, sizeof(a1), "single_blocks.%u.q_norm.weight", i);
        snprintf(a2, sizeof(a2), "single_blocks.%u.norm.query_norm.scale", i);
        snprintf(a3, sizeof(a3), "single_transformer_blocks.%u.attn.norm_q.weight", i);
        if (stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, a1, a2, a3), HD, 1.0f, &cur_off, &rep) != 0) goto fail;

        snprintf(a1, sizeof(a1), "single_blocks.%u.k_norm.weight", i);
        snprintf(a2, sizeof(a2), "single_blocks.%u.norm.key_norm.scale", i);
        snprintf(a3, sizeof(a3), "single_transformer_blocks.%u.attn.norm_k.weight", i);
        if (stream_fp32_tensor_ptr(in, out, &idx, st_find_alias(&idx, a1, a2, a3), HD, 1.0f, &cur_off, &rep) != 0) goto fail;

        /* Check for FLUX.2 fused `linear1 [3D+2M, D]` and `linear2 [D, D+M]`! */
        snprintf(a1, sizeof(a1), "single_blocks.%u.linear1.weight", i);
        snprintf(a2, sizeof(a2), "single_transformer_blocks.%u.attn.to_qkv_mlp_proj.weight", i);
        const st_tensor_t *lin1 = st_find_alias(&idx, a1, a2, NULL);

        snprintf(a1, sizeof(a1), "single_blocks.%u.linear2.weight", i);
        snprintf(a2, sizeof(a2), "single_transformer_blocks.%u.attn.to_out.weight", i);
        const st_tensor_t *lin2 = st_find_alias(&idx, a1, a2, NULL);

        if (lin1) {
            /* Split fused linear1 = [QKV (3D) | gate (M) | up (M)] */
            if (stream_b3_slice(in, out, &idx, lin1, 0,         0, 3u * D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            if (lin2) {
                /* Split fused linear2 = [proj (cols 0..D) | mlp_down (cols D..D+M)] */
                if (stream_b3_slice(in, out, &idx, lin2, 0, 0, D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            } else {
                snprintf(a1, sizeof(a1), "single_blocks.%u.proj.weight", i);
                if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            }
            if (stream_b3_slice(in, out, &idx, lin1, 3u * D,     0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            if (stream_b3_slice(in, out, &idx, lin1, 3u * D + M, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            if (lin2) {
                if (stream_b3_slice(in, out, &idx, lin2, 0, D, D, M, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            } else {
                snprintf(a1, sizeof(a1), "single_blocks.%u.mlp_down.weight", i);
                if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, D, M, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            }
        } else {
            snprintf(a1, sizeof(a1), "single_blocks.%u.qkv.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, 3u * D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            snprintf(a1, sizeof(a1), "single_blocks.%u.proj.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, D, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            snprintf(a1, sizeof(a1), "single_blocks.%u.mlp_gate.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            snprintf(a1, sizeof(a1), "single_blocks.%u.mlp_up.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, M, D, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
            snprintf(a1, sizeof(a1), "single_blocks.%u.mlp_down.weight", i);
            if (stream_b3_slice(in, out, &idx, st_find(&idx, a1), 0, 0, D, M, target_fmt, &cur_off, &rep, &cos_sum) != 0) goto fail;
        }
    }

    cur_off = align_up_sz(cur_off, QI_TDB3V_PAGE_ALIGN);
    if (pad_out_to(out, cur_off) != 0) goto fail;

    h.total_bytes = (uint64_t)cur_off;
    fseeko(out, 0, SEEK_SET);
    if (fwrite(&h, sizeof(h), 1, out) != 1) goto fail;

    rep.output_bytes = h.total_bytes;
    if (rep.b3_matrices > 0u) rep.mean_b3_cosine = cos_sum / (double)rep.b3_matrices;
    if (out_report) *out_report = rep;
    if (progress_cb) progress_cb(100, "done", user_ctx);

    fclose(out);
    st_index_free(&idx);
    fclose(in);
    return 0;

fail:
    if (err_buf && err_buf[0] == '\0') snprintf(err_buf, err_cap, "I/O error during streaming conversion");
    fclose(out);
    remove(tdb3v_path);
    st_index_free(&idx);
    fclose(in);
    return -8;
}
