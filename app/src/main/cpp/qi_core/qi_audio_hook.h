/*
 * QI — Queiroz Intelligence
 * qi_audio_hook.h — Zero-Copy Text-to-Audio Dispatch Hook
 *
 * Fires at the exact instant QI prints text to the screen (either from a
 * 4 us TiozaoDB CERTA hit or from Loyal 6GB streaming output), passing the
 * direct pointer + length + seq_op64 straight to the Tiozao audio generator:
 *
 *   1. Direct C11/JNI callback (`qi_audio_register_cb`): ZERO string copies,
 *      passes exact `const char *text_ptr` + `size_t text_len` + `seq_op64`.
 *   2. Binary wire pipe/FIFO (`QI_AUDIO_FIFO=/path/to/pipe`): writes a compact
 *      16-byte bare-metal header ["QIAU"][uint32 len][uint64 seq_op64] followed
 *      immediately by raw UTF-8 text bytes (zero JSON parsing overhead).
 */

#ifndef QI_AUDIO_HOOK_H
#define QI_AUDIO_HOOK_H

#include "bare_metal_regs.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_AUDIO_WIRE_MAGIC   "QIAU"

#define QI_AUDIO_FLAG_SENTENCE  (1u << 0) /* Complete sentence boundary (. ! ? \n) */
#define QI_AUDIO_FLAG_FINAL     (1u << 1) /* Final chunk of this response */
#define QI_AUDIO_FLAG_CACHE_HIT (1u << 2) /* Came from Layer 1 TiozaoDB CERTA hit */

/* Zero-copy text view handed directly to the audio engine */
typedef struct {
    const char *text_ptr;  /* Direct address of the text being displayed */
    size_t      text_len;  /* Byte length of the slice (not necessarily NUL-terminated) */
    uint64_t    seq_op64;  /* Prompt/chunk 64-bit opcode */
    uint32_t    chunk_id;  /* Sequential chunk index (0, 1, 2...) */
    uint32_t    flags;     /* QI_AUDIO_FLAG_* */
} qi_audio_span_t;

/* 16-byte bare-metal binary wire header for FIFO/pipe IPC (zero JSON) */
typedef struct {
    char     magic[4];     /* "QIAU" */
    uint32_t text_len;     /* Payload byte length following this header */
    uint64_t seq_op64;     /* 64-bit opcode */
} qi_audio_wire_hdr_t;

_Static_assert(sizeof(qi_audio_wire_hdr_t) == 16, "qi_audio_wire_hdr_t must be 16 bytes");

typedef void (*qi_audio_cb_t)(const qi_audio_span_t *span, void *user_ctx);

/* Register/unregister direct zero-copy C11/NDK audio callback. */
void qi_audio_register_cb(qi_audio_cb_t cb, void *user_ctx);

/* Open/close optional binary wire FIFO/file sink (or auto-reads env QI_AUDIO_FIFO). */
int  qi_audio_open_fifo(const char *path);
void qi_audio_close_fifo(void);

/*
 * Emit a single zero-copy text span straight to the registered audio callback
 * and/or binary FIFO. Returns 0 if dispatched (or no sink active), < 0 on I/O error.
 */
int qi_audio_emit(const char *text_ptr,
                  size_t text_len,
                  uint64_t seq_op64,
                  uint32_t chunk_id,
                  uint32_t flags);

/*
 * Splits a full response buffer in-place (ZERO allocations, ZERO copies) along
 * sentence boundaries ('.', '!', '?', '\n') and emits each sentence slice
 * immediately so audio playback starts on sentence #1.
 */
int qi_audio_emit_sentences(const char *text_ptr,
                            size_t text_len,
                            uint64_t seq_op64,
                            uint32_t base_flags);

/*
 * Tiozao Half-Table Sign-Bit Helper (IEEE-754 float, 1-cycle ORR, zero FPU):
 * Given a positive-half LUT value's uint32 bits and `is_neg` (0 or 1),
 * flips bit 31 to produce the exact negative sample without multiplication.
 */
BM_ALWAYS_INLINE float qi_audio_half_lut_sign_f32(uint32_t pos_f32_bits, uint32_t is_neg) {
    uint32_t bits = pos_f32_bits | (is_neg << 31);
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

#ifdef __cplusplus
}
#endif

#endif /* QI_AUDIO_HOOK_H */
