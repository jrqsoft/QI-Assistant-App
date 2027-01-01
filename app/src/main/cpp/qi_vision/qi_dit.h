/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_dit.h — Bare-Metal C11 Base-3 Diffusion Transformer (.tdb3v Flash-as-RAM)
 *
 * Unified Image & Video Diffusion Transformer architecture compatible with:
 *  - FLUX.2 Klein 4B (5 double-stream + 20 single-stream, dim=3072, 24h, 4 steps)
 *  - Z-Image Turbo   (0 double-stream + 30 single-stream, dim=3840, 30h, 8 steps)
 *  - Video DiTs      (Wan / LTX / Flux-Video via 4-Axis RoPE T-axis!)
 *
 * Selective Base-3 Quantization:
 *  - ~92% of weights (all QKV/Proj/SwiGLU linear matrices) stored in Balanced Base-3
 *    (B3-27: 56B/64w Q5-class or B3-9: 40B/64w Q4-class) with ZERO MUL / ZERO FLOAT.
 *  - ~8% sensitive weights (patch/text/time embedders, adaLN modulation, QK-Norm,
 *    final projection) kept in FP32 to guarantee zero visual degradation in PTQ.
 *
 * Flash-as-RAM Discipline:
 *  - 4 KB page-aligned .tdb3v binary file mapped directly via mmap().
 *  - Optional per-layer `madvise(MADV_DONTNEED)` evicts finished DiT blocks
 *    immediately so 4B models run comfortably inside 6 GB Android phones.
 */

#ifndef QI_DIT_H
#define QI_DIT_H

#include "qi_b3_gemm.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_TDB3V_MAGIC       "QITDB3V"
#define QI_TDB3V_VERSION     2u
#define QI_TDB3V_PAGE_ALIGN  4096u

typedef enum {
    QI_DIT_ARCH_FLUX2_KLEIN = 0, /* MMDiT double + parallel single blocks (FLUX.2 Klein 4B) */
    QI_DIT_ARCH_S3_DIT      = 1, /* Pure single-stream DiT (Z-Image Turbo) */
    QI_DIT_ARCH_VIDEO_DIT   = 2  /* Spatio-temporal 3D/4D RoPE Video DiT */
} qi_dit_arch_t;

/* 4 KB-aligned binary header for .tdb3v Vision DiT files */
typedef struct {
    char     magic[8];          /* "QITDB3V\0" */
    uint32_t version;           /* QI_TDB3V_VERSION (2) */
    uint32_t arch;              /* qi_dit_arch_t */
    uint32_t b3_fmt;            /* qi_b3_fmt_t (0 = B3_27, 1 = B3_9) */
    uint32_t dim;               /* Hidden dim D (multiple of 64, e.g. 3072) */
    uint32_t mlp_dim;           /* SwiGLU intermediate dim M (multiple of 64, e.g. 9216) */
    uint32_t n_heads;           /* Attention heads (e.g. 24) */
    uint32_t head_dim;          /* Head dim (multiple of 4, e.g. 128) */
    uint32_t n_double_blocks;   /* MMDiT dual-stream blocks (e.g. 5) */
    uint32_t n_single_blocks;   /* Unified single-stream blocks (e.g. 20) */
    uint32_t text_dim;          /* Prompt embedding dim (multiple of 64, e.g. 7680) */
    uint32_t latent_channels;   /* VAE latent channels (e.g. 32 for Flux2, 16 for Z-Image) */
    uint32_t patch_size;        /* Spatial patch size on latents (e.g. 2 -> patch_dim=ch*4) */
    uint32_t default_steps;     /* Distilled step count (e.g. 4 for Klein, 8 for Z-Image) */
    float    rope_theta;        /* RoPE base theta (e.g. 2000.0 for Flux2) */
    float    rms_eps;           /* RMSNorm / QK-Norm epsilon (e.g. 1e-6) */
    float    vae_scale;         /* VAE latent scaling factor (0 = BN in .tdb3vae, >0 = scalar) */
    float    vae_shift;         /* VAE latent shift factor */
    float    flow_shift;        /* FlowMatch shift (0 = Flux2 empirical mu, >0 = fixed shift) */
    uint32_t flags;             /* Feature flags */
    uint64_t data_offset;       /* Byte offset to 4 KB-aligned tensor payload */
    uint64_t total_bytes;       /* Total file size in bytes */
    uint64_t vae_offset;        /* Optional embedded VAE section offset (0 = external) */
    uint64_t vae_bytes;         /* Optional embedded VAE section bytes */
} qi_dit_header_t;

#define QI_TDB3V_FLAG_HAS_EMBEDDED_VAE (1u << 0)
#define QI_TDB3V_FLAG_VIDEO_CAPABLE    (1u << 1)
#define QI_TDB3V_FLAG_PARALLEL_SINGLE  (1u << 2)
#define QI_TDB3V_FLAG_TILE16_256B      (1u << 3)

/* Double-stream MMDiT block (Image stream + Text stream with joint attention) */
typedef struct {
    /* QK-Norm weights (FP32) */
    const float *img_q_norm;   /* [head_dim] */
    const float *img_k_norm;   /* [head_dim] */
    const float *txt_q_norm;   /* [head_dim] */
    const float *txt_k_norm;   /* [head_dim] */

    /* Heavy linear projections (Base-3 bitplanes: ZERO MUL!) */
    qi_b3_mat_t  img_qkv;      /* [3*dim x dim] */
    qi_b3_mat_t  img_proj;     /* [dim x dim] */
    qi_b3_mat_t  img_mlp_gate; /* [mlp_dim x dim] */
    qi_b3_mat_t  img_mlp_up;   /* [mlp_dim x dim] */
    qi_b3_mat_t  img_mlp_down; /* [dim x mlp_dim] */

    qi_b3_mat_t  txt_qkv;      /* [3*dim x dim] */
    qi_b3_mat_t  txt_proj;     /* [dim x dim] */
    qi_b3_mat_t  txt_mlp_gate; /* [mlp_dim x dim] */
    qi_b3_mat_t  txt_mlp_up;   /* [mlp_dim x dim] */
    qi_b3_mat_t  txt_mlp_down; /* [dim x mlp_dim] */

    /* Byte range in mmap for Flash-as-RAM MADV_DONTNEED eviction */
    size_t       mmap_start;
    size_t       mmap_len;
} qi_dit_double_block_t;

/* Single-stream DiT block (Unified [Text, Image/Video] sequence, FLUX.2 parallel Attn||SwiGLU) */
typedef struct {
    const float *q_norm;       /* [head_dim] */
    const float *k_norm;       /* [head_dim] */

    qi_b3_mat_t  qkv;          /* [3*dim x dim] */
    qi_b3_mat_t  proj;         /* [dim x dim]    (cols 0..D-1 of to_out) */
    qi_b3_mat_t  mlp_gate;     /* [mlp_dim x dim] */
    qi_b3_mat_t  mlp_up;       /* [mlp_dim x dim] */
    qi_b3_mat_t  mlp_down;     /* [dim x mlp_dim] (cols D..D+M-1 of to_out) */

    size_t       mmap_start;
    size_t       mmap_len;
} qi_dit_single_block_t;

/* Memory-mapped .tdb3v Vision DiT model (Flash-as-RAM) */
typedef struct {
    qi_dit_header_t        hdr;
    int                    fd;
    void                  *mmap_base;
    size_t                 mmap_size;
    int                    flash_stream; /* 1 = evict finished blocks via MADV_DONTNEED */

    /* Input/Time/Shared-Modulation/Output heads (FP32/FP16 lossless) */
    const float           *img_in_w;         /* FP32 [dim x patch_dim] */
    const float           *img_in_b;         /* FP32 [dim] */
    const uint16_t        *txt_in_w;         /* FP16 [dim x text_dim] */
    const float           *txt_in_b;         /* FP32 [dim] */
    const float           *time_w1;          /* FP32 [dim x 256] */
    const float           *time_b1;          /* FP32 [dim] */
    const float           *time_w2;          /* FP32 [dim x dim] */
    const float           *time_b2;          /* FP32 [dim] */
    const uint16_t        *double_mod_img_w; /* FP16 [6*dim x dim] (shift1,scale1,gate1,shift2,scale2,gate2) */
    const uint16_t        *double_mod_txt_w; /* FP16 [6*dim x dim] */
    const uint16_t        *single_mod_w;     /* FP16 [3*dim x dim] (shift,scale,gate) */
    const uint16_t        *final_mod_w;      /* FP16 [2*dim x dim] (scale,shift) — FLUX.2 order! */
    const float           *final_proj_w;     /* FP32 [patch_dim x dim] */
    const float           *final_proj_b;     /* FP32 [patch_dim] */

    size_t                 global_mod_start; /* Page range of txt_in + global mod matrices for MADV_DONTNEED */
    size_t                 global_mod_len;

    qi_dit_double_block_t *double_blocks;
    qi_dit_single_block_t *single_blocks;
} qi_dit_model_t;

/* 4-Axis coordinate for RoPE: (T=frame, H=row, W=col, L=text_idx) */
typedef struct {
    int32_t t;
    int32_t h;
    int32_t w;
    int32_t l;
} qi_rope4d_pos_t;

/* Step progress callback: returns non-zero to cancel generation early */
typedef int (*qi_dit_progress_cb)(uint32_t step, uint32_t total_steps,
                                  const char *stage, void *user_ctx);

/* Generation parameters for both Image (n_frames=1) and Video (n_frames>1) */
typedef struct {
    uint32_t width;         /* Pixel width  (multiple of 16, e.g. 512) */
    uint32_t height;        /* Pixel height (multiple of 16, e.g. 512) */
    uint32_t n_frames;      /* 1 = Image, >1 = Video frames */
    uint32_t steps;         /* 0 = use model hdr.default_steps */
    uint64_t seed;          /* Deterministic Xoshiro256** seed */
    uint32_t n_threads;     /* Top-down worker thread count */
    int      flash_stream;  /* 1 = enable per-layer MADV_DONTNEED (low-RAM Android mode) */
    qi_dit_progress_cb progress_cb;
    void              *progress_ctx;
} qi_dit_gen_params_t;

/* Compute exact patch_dim = latent_channels * patch_size * patch_size */
static inline uint32_t qi_dit_patch_dim(const qi_dit_header_t *h) {
    return h->latent_channels * h->patch_size * h->patch_size;
}

/* Open/close a .tdb3v Flash-as-RAM model via zero-copy mmap */
int  qi_dit_open(const char *path, qi_dit_model_t *out_model);
void qi_dit_close(qi_dit_model_t *m);

/* Create a synthetic/preset .tdb3v model on disk ("tiny"|"mini"|"flux2-klein-4b"|"zimage-turbo"|"video-mini") */
int qi_dit_create_preset(const char *path, const char *preset, qi_b3_fmt_t fmt, uint64_t seed);

/* Core DiT building blocks (exposed for unit tests & verification) */
void qi_dit_timestep_embed(float timestep, float *out_256);
void qi_dit_apply_rope4d(float *q_or_k, uint32_t n_tokens, uint32_t n_heads,
                         uint32_t head_dim, const qi_rope4d_pos_t *pos, float theta);
void qi_dit_tiled_attention(const float *Q, const float *K, const float *V,
                            uint32_t n_tokens, uint32_t n_heads, uint32_t head_dim,
                            float *O);
void qi_dit_build_sigmas(uint32_t steps, uint32_t img_seq_len, float flow_shift,
                         float *out_sigmas /* [steps + 1] */);

/*
 * Encode a UTF-8 prompt string into deterministic lightweight embeddings
 * `[n_txt x text_dim]` when no external Qwen3 .tdb3 text encoder is loaded.
 * (Real deployments pass Qwen3 hidden states directly to `qi_dit_denoise`!)
 */
void qi_dit_encode_prompt_fallback(const char *prompt, uint32_t n_txt,
                                   uint32_t text_dim, float *out_txt_emb);

/*
 * Run a single DiT forward pass predicting velocity v_pred[n_img x patch_dim]
 * from packed noisy latents `img_latents[n_img x patch_dim]`, prompt embeddings
 * `txt_emb[n_txt x text_dim]`, and scalar timestep `t` in [0, 1].
 */
int qi_dit_forward_step(const qi_dit_model_t *m,
                        const float *img_latents,
                        uint32_t n_frames, uint32_t grid_h, uint32_t grid_w,
                        const float *txt_emb, uint32_t n_txt,
                        float timestep,
                        uint32_t n_threads,
                        float *out_v_pred);

/*
 * Full FlowMatch Euler denoising loop (4..N steps) from pure Gaussian noise
 * to clean packed latents `out_latents[n_frames * grid_h * grid_w * patch_dim]`.
 */
int qi_dit_denoise(const qi_dit_model_t *m,
                   const float *txt_emb,
                   uint32_t n_txt,
                   const qi_dit_gen_params_t *params,
                   float *out_latents,
                   double *out_total_ms);

#ifdef __cplusplus
}
#endif

#endif /* QI_DIT_H */
