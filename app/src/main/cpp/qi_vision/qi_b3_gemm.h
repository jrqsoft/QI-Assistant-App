/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_b3_gemm.h — Base-3 Balanced Shift+ADD GEMV & Multi-Token Tiled GEMM Engine
 *
 * Two native Base-3 weight profiles (both 64 weights/block, ZERO MUL, ZERO FLOAT):
 *
 * 1. QI_B3_FMT_B3_27 (High Quality — Q5-class, ~0.9985 cosine similarity):
 *    64 Balanced Base-3 weights (3^3 = 27 levels: {-13..+13}) in 6 bitplanes
 *    + 2 sub-block FP32 scales (32 weights each) = 56 bytes/block (7.0 bpw).
 *      q = t0 * 1 + t1 * 3 + t2 * 9,   t_k in {-1, 0, +1}
 *    Bit-exact compatible with QI-Base3-LLM v2!
 *
 * 2. QI_B3_FMT_B3_9 (Fast Mobile — Q4-class, ~0.990 cosine similarity):
 *    64 Balanced Base-3 weights (3^2 = 9 levels: {-4..+4}) in 4 bitplanes
 *    + 2 sub-block FP32 scales (32 weights each) = 40 bytes/block (5.0 bpw).
 *      q = t0 * 1 + t1 * 3,            t_k in {-1, 0, +1}
 *    ~29% smaller & ~33% fewer LUT lookups — ideal for 6 GB Android devices!
 *
 * Diffusion-specific acceleration:
 *  - Multi-token tiled GEMM (T_TILE = 4): reads each Base-3 weight block ONCE
 *    from Flash-as-RAM mmap and evaluates 4 image/video patches simultaneously
 *    against their L1d activation LUTs (4x less weight memory traffic!).
 *  - ARM64 NEON (`vqtbl1q_u8`) and x86_64 AVX2 (`_mm256_shuffle_epi8`) byte-split
 *    LUT kernels evaluate 4-bit nibble lookups in parallel with ZERO MUL!
 *  - Persistent Top-Down OS-Safe worker pool (zero pthread_create per step).
 */

#ifndef QI_B3_GEMM_H
#define QI_B3_GEMM_H

#include "qi_bare_metal.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_B3_BLOCK_SIZE   64u
#define QI_B3_GEMM_T_TILE  4u

typedef enum {
    QI_B3_FMT_B3_27 = 0, /* 27 levels {-13..+13}, 56 bytes/64w (7.0 bpw, Q5-class) */
    QI_B3_FMT_B3_9  = 1  /*  9 levels {-4..+4},   40 bytes/64w (5.0 bpw, Q4-class) */
} qi_b3_fmt_t;

typedef enum {
    QI_B3_LAYOUT_ROW_MAJOR   = 0, /* Classic row-major [rows][cols/64] blocks */
    QI_B3_LAYOUT_TILE16_256B = 1  /* 16-row pre-transposed 256-bit (32B/64B) cacheline tiles */
} qi_b3_layout_t;

/* 56 bytes exact (zero struct padding) — identical layout to QI-Base3-LLM v2 */
typedef struct {
    uint64_t pos1;
    uint64_t neg1;
    uint64_t pos3;
    uint64_t neg3;
    uint64_t pos9;
    uint64_t neg9;
    float    scale_lo;
    float    scale_hi;
} qi_b3_block27_t;

/* 40 bytes exact (zero struct padding) — compact 2-trit balanced Base-3 */
typedef struct {
    uint64_t pos1;
    uint64_t neg1;
    uint64_t pos3;
    uint64_t neg3;
    float    scale_lo;
    float    scale_hi;
} qi_b3_block9_t;

/*
 * TILE16-256b pre-transposed 16-row block layouts (EXACT same byte size as 16 rows!):
 *  - Every tile starts on a 64-byte cacheline & 32-byte (256-bit) boundary.
 *  - pnX[k][0..15]  = byte k of posX across 16 rows (low nibble = g=2k, high nibble = g=2k+1)
 *  - pnX[k][16..31] = byte k of negX across 16 rows
 *  - One 256-bit load (`ldp q,q` ARM64 / `vmovdqu ymm` AVX2) loads BOTH pos & neg for 16 rows x 2 groups!
 */
typedef struct {
    float   scale_lo[16]; /*   0.. 63 ( 64 B = 1 cacheline = 2 x 256-bit) */
    float   scale_hi[16]; /*  64..127 ( 64 B = 1 cacheline = 2 x 256-bit) */
    uint8_t pn1[8][32];   /* 128..383 (256 B = 4 cachelines = 8 x 256-bit) */
    uint8_t pn3[8][32];   /* 384..639 (256 B = 4 cachelines = 8 x 256-bit) */
} qi_b3_tile16_9_t;       /* 640 bytes exact == 16 * sizeof(qi_b3_block9_t) */

typedef struct {
    float   scale_lo[16]; /*   0.. 63 ( 64 B = 1 cacheline = 2 x 256-bit) */
    float   scale_hi[16]; /*  64..127 ( 64 B = 1 cacheline = 2 x 256-bit) */
    uint8_t pn1[8][32];   /* 128..383 (256 B = 4 cachelines = 8 x 256-bit) */
    uint8_t pn3[8][32];   /* 384..639 (256 B = 4 cachelines = 8 x 256-bit) */
    uint8_t pn9[8][32];   /* 640..895 (256 B = 4 cachelines = 8 x 256-bit) */
} qi_b3_tile16_27_t;      /* 896 bytes exact == 16 * sizeof(qi_b3_block27_t) */

/* Read-only view of a Base-3 quantized linear weight matrix [rows x cols] */
typedef struct {
    uint32_t    rows;
    uint32_t    cols;   /* padded multiple of 64 */
    qi_b3_fmt_t fmt;
    const void *blocks; /* row-major blocks OR tile16-256b tiles (same total byte size!) */
    uint32_t    layout; /* qi_b3_layout_t (0 = ROW_MAJOR, 1 = TILE16_256B) */
} qi_b3_mat_t;

/* Precomputed activation LUT4 for one vector of length `cols` */
typedef struct {
    int16_t *lut4;   /* (cols / 4) * 16 int16_t entries (fits in L1d) */
    float    x_scale;
} qi_b3_act_lut_t;

/* Byte size of a single 64-weight block for a given Base-3 format */
static inline size_t qi_b3_block_bytes(qi_b3_fmt_t fmt) {
    return (fmt == QI_B3_FMT_B3_9) ? sizeof(qi_b3_block9_t) : sizeof(qi_b3_block27_t);
}

/* Byte size of an entire [rows x cols] quantized matrix (cols must be % 64 == 0) */
static inline size_t qi_b3_mat_bytes(uint32_t rows, uint32_t cols, qi_b3_fmt_t fmt) {
    return (size_t)rows * (size_t)(cols / QI_B3_BLOCK_SIZE) * qi_b3_block_bytes(fmt);
}

/* Quantize / dequantize rows (supports both B3_27 and B3_9) */
void qi_b3_quantize_row_27(const float *src, size_t cols, qi_b3_block27_t *dst);
void qi_b3_quantize_row_9(const float *src, size_t cols, qi_b3_block9_t *dst);
void qi_b3_dequantize_row_27(const qi_b3_block27_t *src, size_t cols, float *dst);
void qi_b3_dequantize_row_9(const qi_b3_block9_t *src, size_t cols, float *dst);

void qi_b3_quantize_mat(const float *src, uint32_t rows, uint32_t cols,
                        qi_b3_fmt_t fmt, void *dst_blocks);
void qi_b3_dequantize_mat(const qi_b3_mat_t *W, float *dst);

/* Repack row-major Base-3 blocks into 256-bit aligned TILE16_256B layout (exact same size!) */
void qi_b3_repack_strip16_to_tile16(const void *src_16rows, uint32_t cols,
                                    qi_b3_fmt_t fmt, void *dst_strip_tile16);
void qi_b3_repack_mat_to_tile16(const void *src_row_major, uint32_t rows, uint32_t cols,
                                qi_b3_fmt_t fmt, void *dst_tile16);

/* Build L1d 4-weight nibble lookup table for one input activation vector x[len] */
float qi_b3_prepare_lut4(const float *QI_RESTRICT x,
                         size_t len,
                         int16_t *QI_RESTRICT out_lut4);

/* Audited bare-metal leaf kernels (ZERO MUL, ZERO FLOAT, ZERO STACK SPILLS) */
int64_t qi_b3_dot_block27_leaf(const qi_b3_block27_t *QI_RESTRICT blk,
                               const int16_t *QI_RESTRICT lut4_block);
int64_t qi_b3_dot_block9_leaf(const qi_b3_block9_t *QI_RESTRICT blk,
                              const int16_t *QI_RESTRICT lut4_block);

/* Single-row dot product (GEMV building block) */
float qi_b3_dot_row27(const qi_b3_block27_t *QI_RESTRICT row_blocks,
                      size_t n_blocks,
                      const int16_t *QI_RESTRICT lut4,
                      float x_scale);
float qi_b3_dot_row9(const qi_b3_block9_t *QI_RESTRICT row_blocks,
                     size_t n_blocks,
                     const int16_t *QI_RESTRICT lut4,
                     float x_scale);

/* Single-token GEMV: y[rows] = W[rows x cols] @ x[cols] (+ optional bias[rows]) */
void qi_b3_gemv(const qi_b3_mat_t *W,
                const float *x,
                const float *bias,
                float *y,
                uint32_t n_threads);

/*
 * Multi-token Tiled GEMM (core Diffusion Transformer operation!):
 *   Y[n_tokens x rows] = X[n_tokens x cols] @ W[rows x cols]^T (+ optional bias[rows])
 *
 * Processes tokens in tiles of QI_B3_GEMM_T_TILE (4) so every Base-3 weight block
 * read from Flash-as-RAM mmap is reused 4x in L1d/registers before moving on.
 * Optional `scratch_lut4` buffer of size `n_tokens * (cols / 4) * 16` int16_t
 * avoids repeated heap allocation across DiT layers.
 */
void qi_b3_gemm(const qi_b3_mat_t *W,
                const float *X,
                uint32_t n_tokens,
                const float *bias,
                float *Y,
                int16_t *scratch_lut4,
                uint32_t n_threads);

/*
 * Multi-matrix shared-LUT GEMM: builds activation LUT ONCE for X[n_tokens x cols]
 * and executes Ws[0..n_mats-1] sharing the same warm LUT (e.g. QKV + gate + up).
 */
void qi_b3_gemm_multi(const qi_b3_mat_t *const *Ws,
                      const float *const *biases,
                      float *const *Ys,
                      uint32_t n_mats,
                      const float *X,
                      uint32_t n_tokens,
                      int16_t *scratch_lut4,
                      uint32_t n_threads);

/* Report active SIMD backend ("ARM64-NEON-TBL", "x86-AVX2-PSHUFB", or "C11-Scalar-LUT4") */
const char *qi_b3_simd_backend_name(void);

/* Reusable parallel-for over [0, total_items) using the same Top-Down worker pool */
typedef void (*qi_b3_pfor_fn)(uint32_t start, uint32_t end, uint32_t tid, void *ctx);
void qi_b3_parallel_for(uint32_t total_items, uint32_t n_threads,
                        qi_b3_pfor_fn fn, void *ctx);

/* Shutdown persistent worker pool cleanly at process exit */
void qi_b3_pool_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* QI_B3_GEMM_H */
