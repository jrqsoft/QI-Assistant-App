/*
 * QI — Queiroz Intelligence
 * Prompt Interpreter (Layer 0): L1d-resident 64-bit prompt opcode engine.
 *
 * Design rules:
 *  - Zero heap allocations, zero libc locale/case-folding overhead.
 *  - Zero multiplications, zero bit rotations, zero subtractions in the hot loop.
 *  - Pure LUT + ADD + XOR (non-commutative carry breaks anagrams and word swaps).
 *  - Every character has its own weight: 'A' != 'a', UTF-8 accent bytes,
 *    and punctuation ('.', ',', ';', ':', '!', '?', '-', '/') all weigh distinctly.
 *  - Outputs both exact-order opcode (seq_op64), order-free bag opcode (bag_op64),
 *    and individual 64-bit word opcodes for partial context retrieval in TiozaoDB.
 */

#ifndef QI_PROMPT_H
#define QI_PROMPT_H

#include "qi_bare_metal.h"
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_CACHE_ALIGN      QI_CACHE_LINE
#define QI_POS_SALT_COUNT   32
#define QI_WORD_SALT_COUNT  32
#define QI_MAX_INDEX_WORDS  64
#define QI_DEFAULT_SEED     UINT64_C(0x51495F54494F5A41) /* "QI_TIOZA" */

/* 2816 bytes total (~2.75 KB) — fits comfortably inside ARM64/x86_64 L1d cache. */
typedef struct {
    alignas(QI_CACHE_ALIGN) uint64_t lut[256];                    /* 2048 B */
    alignas(QI_CACHE_ALIGN) uint64_t pos_salt[QI_POS_SALT_COUNT]; /*  256 B */
    alignas(QI_CACHE_ALIGN) uint64_t wsalt[QI_WORD_SALT_COUNT];   /*  256 B */
    alignas(QI_CACHE_ALIGN) uint8_t  is_punct[256];               /*  256 B */
} qi_l1_table_t;

typedef struct {
    uint64_t seq_op64;                       /* Exact word + punctuation order */
    uint64_t bag_op64;                       /* Order-independent word + punct set */
    uint32_t word_count;                     /* Total word + punctuation tokens */
    uint32_t byte_len;                       /* Input byte length */
    uint32_t word_op_count;                  /* Number of unique word_ops stored */
    uint32_t _pad;
    uint64_t word_ops[QI_MAX_INDEX_WORDS];   /* Per-word opcodes (non-punct) */
} qi_prompt_sig_t;

/* Deterministic table initialization (identical bit-for-bit on x86_64 and ARM64). */
void qi_l1_table_init(qi_l1_table_t *tbl, uint64_t seed);

/* Single-pass prompt interpreter: returns seq_op64, bag_op64, and word opcodes. */
void qi_prompt_analyze(const qi_l1_table_t *tbl,
                       const uint8_t *msg,
                       size_t len,
                       qi_prompt_sig_t *out);

/* Fast-path single opcode64 (exact ordered prompt signature). */
uint64_t qi_prompt_opcode64(const qi_l1_table_t *tbl,
                            const uint8_t *msg,
                            size_t len);

/* Count shared word opcodes between two prompt signatures (for context scoring). */
uint32_t qi_prompt_word_overlap(const qi_prompt_sig_t *a,
                                const qi_prompt_sig_t *b);

#ifdef __cplusplus
}
#endif

#endif /* QI_PROMPT_H */
