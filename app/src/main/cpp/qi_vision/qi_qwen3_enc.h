/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_qwen3_enc.h — Bare-Metal C11 Base-3 Qwen3 Text Encoder (.tdb3t Flash-as-RAM)
 *
 * Stage 1 of the Zero-Buffer-Leak 3-Stage FLUX.2-klein-4B Pipeline:
 *  - Opens a 4 KB page-aligned `.tdb3t` Base-3 Qwen3 text encoder via zero-copy mmap.
 *  - Tokenizes UTF-8 prompts using embedded byte-level BPE + exact FLUX.2 Qwen3 chat template:
 *      `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
 *  - Runs prefill through layers 0..26 ONLY (skips unused layers 27..35 & lm_head!)
 *    using the exact same Zero-MUL Base-3 GEMM kernels (`qi_b3_gemm.h`) as QI-Base3-LLM.
 *  - Evicts every finished layer immediately via `madvise(MADV_DONTNEED)`.
 *  - Extracts & concatenates hidden states from layers `[8, 17, 26]` (0-indexed)
 *    into `[seq_len x (3 * hidden_size)]` (`[512 x 7680]` for FLUX.2-klein-4B).
 *  - Immediately `munmap`s + frees ALL Qwen3 weights and scratch buffers before Stage 2!
 */

#ifndef QI_QWEN3_ENC_H
#define QI_QWEN3_ENC_H

#include "qi_b3_gemm.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_TDB3T_MAGIC       "QITDB3T"
#define QI_TDB3T_VERSION     1u
#define QI_TDB3T_PAGE_ALIGN  4096u
#define QI_QWEN3_MAX_EXTRACT 8u

typedef struct {
    char     magic[8];          /* "QITDB3T\0" */
    uint32_t version;           /* QI_TDB3T_VERSION (1) */
    uint32_t b3_fmt;            /* qi_b3_fmt_t (0 = B3_27, 1 = B3_9) */
    uint32_t vocab_size;        /* 151936 for Qwen3-4B */
    uint32_t hidden_size;       /* 2560 (multiple of 64) */
    uint32_t intermediate_size; /* 9728 (multiple of 64) */
    uint32_t n_layers;          /* Stored layers: 27 (0..26) for FLUX.2-klein-4B */
    uint32_t n_heads;           /* 32 query heads */
    uint32_t n_kv_heads;        /* 8 KV heads (GQA 4:1) */
    uint32_t head_dim;          /* 128 */
    uint32_t max_seq_len;       /* 512 for FLUX.2-klein-4B */
    uint32_t n_extract_layers;  /* 3 for FLUX.2 ([8, 17, 26]) */
    uint32_t extract_layers[QI_QWEN3_MAX_EXTRACT];
    uint32_t pad_token_id;      /* 151643 (<|endoftext|>) */
    uint32_t im_start_id;       /* 151644 (<|im_start|>) */
    uint32_t im_end_id;         /* 151645 (<|im_end|>) */
    uint32_t think_start_id;    /* 151667 (<think>) */
    uint32_t think_end_id;      /* 151668 (</think>) */
    float    rope_theta;        /* 1000000.0f for Qwen3 */
    float    rms_eps;           /* 1e-6f */
    uint32_t flags;             /* Bit 0: skip_think_tags (0 for FLUX.2, 1 for Z-Image) */
    uint64_t tok_offset;        /* Optional embedded binary BPE tokenizer offset (0 = none) */
    uint64_t tok_bytes;         /* Embedded binary BPE tokenizer bytes */
    uint64_t data_offset;       /* 4 KB-aligned tensor payload offset */
    uint64_t total_bytes;       /* Total 4 KB-aligned file size */
} qi_qwen3_header_t;

#define QI_TDB3T_FLAG_SKIP_THINK_TAGS (1u << 0)
#define QI_TDB3T_FLAG_TILE16_256B     (1u << 1)

typedef struct {
    const float *in_norm_w;     /* FP32 [hidden] */
    const float *post_norm_w;   /* FP32 [hidden] */
    const float *q_norm_w;      /* FP32 [head_dim] */
    const float *k_norm_w;      /* FP32 [head_dim] */

    qi_b3_mat_t  q_proj;        /* [n_heads * head_dim x hidden] */
    qi_b3_mat_t  k_proj;        /* [n_kv_heads * head_dim x hidden] */
    qi_b3_mat_t  v_proj;        /* [n_kv_heads * head_dim x hidden] */
    qi_b3_mat_t  o_proj;        /* [hidden x n_heads * head_dim] */
    qi_b3_mat_t  gate_proj;     /* [intermediate x hidden] */
    qi_b3_mat_t  up_proj;       /* [intermediate x hidden] */
    qi_b3_mat_t  down_proj;     /* [hidden x intermediate] */

    size_t       mmap_start;
    size_t       mmap_len;
} qi_qwen3_layer_t;

typedef struct qi_qwen3_bpe qi_qwen3_bpe_t;

typedef struct {
    qi_qwen3_header_t hdr;
    int               fd;
    void             *mmap_base;
    size_t            mmap_size;
    int               flash_stream; /* 1 = evict embed & layers via MADV_DONTNEED */

    const uint16_t   *embed_tokens_f16; /* FP16 [vocab_size x hidden_size] */
    size_t            embed_start;
    size_t            embed_len;
    qi_qwen3_layer_t *layers;
    qi_qwen3_bpe_t   *bpe;
} qi_qwen3_enc_t;

/* Open / close a .tdb3t Flash-as-RAM Qwen3 text encoder (MADV_DONTNEED + munmap on close) */
int  qi_qwen3_enc_open(const char *tdb3t_path, qi_qwen3_enc_t *out_enc);
void qi_qwen3_enc_close(qi_qwen3_enc_t *enc);

/* Create a synthetic/preset .tdb3t file on disk ("tiny" | "flux2-qwen3-4b") for testing */
int qi_qwen3_enc_create_preset(const char *path, const char *preset,
                               qi_b3_fmt_t fmt, uint64_t seed);

/* Progress/cancel callback during Qwen3 prefill (return non-zero to cancel) */
typedef int (*qi_qwen3_progress_fn)(uint32_t layer, uint32_t total_layers, void *ctx);

/*
 * Encode a UTF-8 prompt string into concatenated hidden states
 * `out_emb[seq_len x (n_extract_layers * hidden_size)]` (caller allocates or use helper).
 * Returns 0 on success and sets `*out_seq_len` and `*out_text_dim`.
 */
int qi_qwen3_enc_encode_ex(const qi_qwen3_enc_t *enc,
                           const char *prompt,
                           uint32_t n_threads,
                           int flash_stream,
                           qi_qwen3_progress_fn progress_cb,
                           void *progress_ctx,
                           float **out_emb,
                           uint32_t *out_seq_len,
                           uint32_t *out_text_dim);

int qi_qwen3_enc_encode(const qi_qwen3_enc_t *enc,
                        const char *prompt,
                        uint32_t n_threads,
                        int flash_stream,
                        float **out_emb,
                        uint32_t *out_seq_len,
                        uint32_t *out_text_dim);

/*
 * One-shot Stage-1 helper: opens `.tdb3t` -> encodes prompt -> IMMEDIATELY evicts & closes
 * `.tdb3t` (0 B of Qwen3 left in RAM!) -> returns malloc'd `[seq_len x text_dim]` buffer.
 */
int qi_qwen3_encode_oneshot_ex(const char *tdb3t_path,
                               const char *prompt,
                               uint32_t n_threads,
                               int flash_stream,
                               qi_qwen3_progress_fn progress_cb,
                               void *progress_ctx,
                               float **out_emb,
                               uint32_t *out_seq_len,
                               uint32_t *out_text_dim,
                               double *out_ms);

int qi_qwen3_encode_oneshot(const char *tdb3t_path,
                            const char *prompt,
                            uint32_t n_threads,
                            int flash_stream,
                            float **out_emb,
                            uint32_t *out_seq_len,
                            uint32_t *out_text_dim,
                            double *out_ms);

/* Progress callback for streaming Qwen3 safetensors -> .tdb3t conversion (0..100%) */
typedef void (*qi_qwen3_conv_progress_cb)(int percent, const char *stage, void *user_ctx);

/*
 * Multi-shard streaming Safetensors (Qwen3-4B: 2 shards) + optional HuggingFace `tokenizer.json`
 * -> `.tdb3t` converter. Streams directly across shards with < 16 MiB RAM and 0 merged temp files!
 * Quantizes layers 0..26 (dropping unused layers 27..35 and lm_head) to Base-3 (`B3-9` or `B3-27`)
 * and embeds the compiled binary BPE vocab+merges table directly inside the `.tdb3t` file.
 */
int qi_safetensors_to_tdb3t_multi(const char *const *shard_paths,
                                  uint32_t n_shards,
                                  const char *tokenizer_json_path, /* optional, may be NULL */
                                  const char *tdb3t_path,
                                  qi_b3_fmt_t target_fmt,
                                  uint32_t max_layers, /* 0 = auto (27 for FLUX.2 Qwen3-4B) */
                                  qi_qwen3_conv_progress_cb progress_cb,
                                  void *user_ctx,
                                  char *err_buf,
                                  size_t err_cap);

/* Single-file convenience wrapper over qi_safetensors_to_tdb3t_multi */
int qi_safetensors_to_tdb3t(const char *safetensors_path,
                            const char *tokenizer_json_path, /* optional, may be NULL */
                            const char *tdb3t_path,
                            qi_b3_fmt_t target_fmt,
                            uint32_t max_layers, /* 0 = auto (27 for FLUX.2 Qwen3-4B) */
                            char *err_buf,
                            size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* QI_QWEN3_ENC_H */
