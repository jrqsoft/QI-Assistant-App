/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vision_api.h — Stable C ABI for Android (`libqi_b3_vision.so`), JNI & QView
 *
 * Designed for drop-in integration beside QI-Base3-LLM:
 *  - Opens a separate `.tdb3v` Vision Flash-as-RAM vault in microseconds via mmap.
 *  - Closes / unmaps cleanly right after generating an image or video clip so the
 *    LLM `.tdb3` and Vision `.tdb3v` NEVER bloat Android RAM at the same time!
 *  - Thread-safe cancel flag & step progress callback for responsive mobile UIs.
 */

#ifndef QI_VISION_API_H
#define QI_VISION_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qi_vision_ctx qi_vision_ctx_t;

typedef int (*qi_vision_progress_fn)(uint32_t step, uint32_t total_steps,
                                     const char *stage, void *user_ctx);

typedef struct {
    uint32_t width;        /* Pixel width  (multiple of 16, e.g. 512) */
    uint32_t height;       /* Pixel height (multiple of 16, e.g. 512) */
    uint32_t n_frames;     /* 1 = still image, >1 = video clip frames */
    uint32_t steps;        /* 0 = model default (4 for FLUX.2 Klein) */
    uint64_t seed;         /* Deterministic seed */
    uint32_t n_threads;    /* 0 = auto top-down OS-safe thread count */
    int      flash_stream; /* 1 = low-RAM MADV_DONTNEED per DiT block */
} qi_vision_request_t;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t n_frames;
    double   text_enc_ms;
    double   denoise_ms;
    double   vae_ms;
    double   total_ms;
} qi_vision_stats_t;

/* Open / close a .tdb3v Flash-as-RAM Vision model (microsecond mmap/munmap!) */
qi_vision_ctx_t *qi_vision_open(const char *tdb3v_path);
/* Open .tdb3v DiT paired with a real FP16 AutoencoderKL .tdb3vae Flash-as-RAM decoder */
qi_vision_ctx_t *qi_vision_open_with_vae(const char *tdb3v_path, const char *tdb3vae_path);
void             qi_vision_close(qi_vision_ctx_t *ctx);

/*
 * Immediately flush all Vision worker thread pools and return freed heap pages
 * to the OS (malloc_trim(0) on glibc / mallopt(M_PURGE, 0) on Android Bionic).
 */
void qi_vision_flush_buffers(void);

/* Query active SIMD backend & model metadata string */
const char *qi_vision_backend_info(void);
int         qi_vision_describe_model(const qi_vision_ctx_t *ctx, char *buf, size_t cap);

/* Request early cancellation from UI thread */
void qi_vision_cancel(qi_vision_ctx_t *ctx);

/*
 * Generate an image (`n_frames == 1`) or video frame sequence (`n_frames > 1`)
 * into caller-provided `out_rgba` buffer of size `n_frames * width * height * 4`.
 * Optional `external_txt_emb` lets callers pass real Qwen3 .tdb3t hidden states!
 */
int qi_vision_generate_rgba(qi_vision_ctx_t *ctx,
                            const char *prompt,
                            const float *external_txt_emb,
                            uint32_t external_n_txt,
                            const qi_vision_request_t *req,
                            qi_vision_progress_fn progress_cb,
                            void *progress_ctx,
                            uint8_t *out_rgba,
                            qi_vision_stats_t *out_stats);

/* Convenience: generate image and save directly as PNG or PPM */
int qi_vision_generate_to_file(qi_vision_ctx_t *ctx,
                               const char *prompt,
                               const qi_vision_request_t *req,
                               const char *output_path,
                               qi_vision_progress_fn progress_cb,
                               void *progress_ctx,
                               qi_vision_stats_t *out_stats);

/*
 * Strict Zero-Buffer-Leak 3-Stage Sequential Flash-as-RAM Pipeline:
 *   Stage 1: mmap Qwen3 `.tdb3t` (optional) -> encode prompt -> MADV_DONTNEED + munmap + flush!
 *   Stage 2: mmap FLUX.2 `.tdb3v` -> 4-step Euler denoise -> free(prompt_emb) + munmap + flush!
 *   Stage 3: mmap AutoencoderKL `.tdb3vae` (optional) -> BN denorm + tiled decode -> PNG
 *            -> free(latents/rgba) + munmap + qi_vision_flush_buffers()!
 * Guarantees ZERO models stay resident in RAM after the PNG is written to disk.
 */
int qi_vision_generate_3stage_to_file(const char *tdb3t_path,
                                      const char *tdb3v_path,
                                      const char *tdb3vae_path,
                                      const char *prompt,
                                      const qi_vision_request_t *req,
                                      const char *output_path,
                                      qi_vision_progress_fn progress_cb,
                                      void *progress_ctx,
                                      qi_vision_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* QI_VISION_API_H */
