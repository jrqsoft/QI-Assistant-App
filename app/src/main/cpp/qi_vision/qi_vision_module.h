/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vision_module.h — Optional Runtime-Loadable Vision Module & Intent Router
 *
 * Allows QI-Assistant-App (or any host app) to keep Vision 100% OPTIONAL:
 *  - When disabled: `libqi_b3_vision.so` is NEVER loaded (`0 bytes` RAM, `0 ms` boot).
 *  - When enabled: loads dynamically via `dlopen()` (or direct static link),
 *    detects image/video requests in PT-BR & EN in microseconds (just like
 *    `qi_math_eval`), executes one-shot Flash-as-RAM mmap -> generate -> munmap,
 *    and leaves zero residual RAM next to QI-Base3-LLM!
 */

#ifndef QI_VISION_MODULE_H
#define QI_VISION_MODULE_H

#include "qi_vision_api.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QI_VISION_INTENT_NONE  = 0, /* Normal chat / math / code -> stays on QI-Base3-LLM */
    QI_VISION_INTENT_IMAGE = 1, /* Still image generation request */
    QI_VISION_INTENT_VIDEO = 2  /* Multi-frame video generation request */
} qi_vision_intent_t;

/*
 * Fast C11 PT-BR & EN intent detector (< 2 us, zero allocations).
 * Detects prompts like:
 *   - "gera uma imagem de um gato samurai" / "desenha um robozinho azul"
 *   - "cria uma foto de praia ao por do sol" / "generate an image of ..."
 *   - "gera um video de ondas do mar" / "generate a video of ..."
 * Extracts the cleaned visual prompt into `clean_prompt` (optional).
 * Returns QI_VISION_INTENT_NONE for normal chat, questions, and math expressions.
 */
qi_vision_intent_t qi_vision_detect_intent(const char *utf8_prompt,
                                           char *clean_prompt,
                                           size_t clean_cap);

/*
 * One-shot Flash-as-RAM generation:
 * Opens `tdb3v_path` (+ optional `tdb3vae_path`) via zero-copy mmap, renders
 * the requested image/video directly to `output_path`, and immediately calls
 * `qi_vision_close()` (munmap) so Vision never stays resident beside the LLM!
 */
int qi_vision_run_oneshot(const char *tdb3v_path,
                          const char *tdb3vae_path,
                          const char *prompt,
                          const qi_vision_request_t *req,
                          const char *output_path,
                          qi_vision_progress_fn progress_cb,
                          void *progress_ctx,
                          qi_vision_stats_t *out_stats);

/* Zero-buffer-leak 3-stage sequential Flash-as-RAM generation (.tdb3t -> .tdb3v -> .tdb3vae) */
int qi_vision_run_oneshot_3stage(const char *tdb3t_path,
                                 const char *tdb3v_path,
                                 const char *tdb3vae_path,
                                 const char *prompt,
                                 const qi_vision_request_t *req,
                                 const char *output_path,
                                 qi_vision_progress_fn progress_cb,
                                 void *progress_ctx,
                                 qi_vision_stats_t *out_stats);

/* Dynamic optional module handle (loaded on demand via dlopen("libqi_b3_vision.so")) */
typedef struct {
    void *dl_handle;
    qi_vision_ctx_t *(*open_with_vae)(const char *, const char *);
    void             (*close_fn)(qi_vision_ctx_t *);
    const char      *(*backend_info)(void);
    int              (*describe_model)(const qi_vision_ctx_t *, char *, size_t);
    void             (*cancel_fn)(qi_vision_ctx_t *);
    int              (*generate_to_file)(qi_vision_ctx_t *, const char *,
                                         const qi_vision_request_t *, const char *,
                                         qi_vision_progress_fn, void *, qi_vision_stats_t *);
    qi_vision_intent_t (*detect_intent)(const char *, char *, size_t);
    int              (*run_oneshot)(const char *, const char *, const char *,
                                    const qi_vision_request_t *, const char *,
                                    qi_vision_progress_fn, void *, qi_vision_stats_t *);
    int              (*run_oneshot_3stage)(const char *, const char *, const char *, const char *,
                                           const qi_vision_request_t *, const char *,
                                           qi_vision_progress_fn, void *, qi_vision_stats_t *);
    void             (*flush_buffers)(void);
} qi_vision_dynmod_t;

/* Dynamically load/unload `libqi_b3_vision.so` only if the user opted into Vision */
int  qi_vision_dynmod_load(const char *so_path, qi_vision_dynmod_t *out_mod);
void qi_vision_dynmod_unload(qi_vision_dynmod_t *mod);

#ifdef __cplusplus
}
#endif

#endif /* QI_VISION_MODULE_H */
