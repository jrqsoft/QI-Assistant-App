/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_convert.h — Zero-Dependency C11 Streaming Safetensors -> .tdb3v Converter
 *
 * Converts real trained Diffusion Transformer weights (FP32 / FP16 / BF16)
 * from .safetensors directly into 4 KB-aligned .tdb3v Base-3 bitplanes
 * (B3-27 Q5-class or B3-9 Q4-class) row-by-row with < 32 MiB peak RAM!
 *
 * Runs both on Linux CLI and directly inside Android `libqi_b3_vision.so`.
 */

#ifndef QI_CONVERT_H
#define QI_CONVERT_H

#include "qi_dit.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*qi_conv_progress_cb)(int percent, const char *stage, void *user_ctx);

typedef struct {
    uint32_t tensors_converted;
    uint32_t b3_matrices;
    uint32_t fp32_tensors;
    double   mean_b3_cosine;   /* Average cosine similarity across all Base-3 matrices */
    double   min_b3_cosine;    /* Worst-case matrix cosine similarity */
    uint64_t input_bytes;
    uint64_t output_bytes;
} qi_conv_report_t;

/*
 * Convert a `.safetensors` DiT checkpoint into a 4 KB-aligned `.tdb3v` file.
 * Supports F32, F16, and BF16 source tensors.
 * Automatically infers dim/mlp/heads/blocks from tensor shapes if not overridden.
 */
int qi_safetensors_to_tdb3v(const char *safetensors_path,
                            const char *tdb3v_path,
                            qi_b3_fmt_t target_fmt,
                            qi_conv_progress_cb progress_cb,
                            void *user_ctx,
                            qi_conv_report_t *out_report,
                            char *err_buf,
                            size_t err_cap);

/* Helper: IEEE-754 F16 and BF16 decoders (exposed for tests) */
float qi_fp16_to_fp32(uint16_t h);
float qi_bf16_to_fp32(uint16_t b);

#ifdef __cplusplus
}
#endif

#endif /* QI_CONVERT_H */
