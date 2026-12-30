/*
 * QI — Queiroz Intelligence
 * Prompt Interpreter (Layer 0) implementation.
 */

#include "qi_prompt.h"
#include <stdbool.h>
#include <string.h>

static uint64_t qi_splitmix64(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

void qi_l1_table_init(qi_l1_table_t *tbl, uint64_t seed) {
    memset(tbl, 0, sizeof(*tbl));
    uint64_t s = (seed != 0) ? seed : QI_DEFAULT_SEED;

    for (size_t i = 0; i < 256; ++i) {
        /* Guarantee non-zero odd weights so every character contributes distinctly. */
        tbl->lut[i] = qi_splitmix64(&s) | UINT64_C(1);
    }
    for (size_t i = 0; i < QI_POS_SALT_COUNT; ++i) {
        tbl->pos_salt[i] = qi_splitmix64(&s);
    }
    for (size_t i = 0; i < QI_WORD_SALT_COUNT; ++i) {
        tbl->wsalt[i] = qi_splitmix64(&s);
    }

    static const uint8_t punct_chars[] = {
        ',', '.', ';', ':', '!', '?', '-', '/', '(', ')', '[', ']', '"', '\''
    };
    for (size_t i = 0; i < sizeof(punct_chars); ++i) {
        tbl->is_punct[punct_chars[i]] = 1u;
    }
}

static bool qi_is_stopword(const uint8_t *w, size_t len) {
    if (len == 0 || len > 6) {
        return false;
    }
    static const char *const kStopwords[] = {
        /* PT */
        "a", "o", "e", "as", "os", "de", "do", "da", "dos", "das",
        "em", "no", "na", "nos", "nas", "um", "uma", "uns", "umas",
        "por", "para", "com", "sem", "que", "como", "qual", "quais",
        "quem", "onde", "quando", "se", "ou", "mas", "eu", "tu",
        "ele", "ela", "voce", "voces", "meu", "minha", "seu", "sua",
        "este", "esta", "isso", "isto", "esse", "essa", "ao", "aos",
        "pelo", "pela", "pra", "pro", "nao", "sim", "eh", "foi",
        "sao", "ser", "ter", "tem", "mais", "muito", "bem",
        /* EN */
        "the", "and", "for", "with", "that", "this", "from", "are",
        "was", "were", "is", "in", "on", "at", "to", "of", "by",
        "an", "or", "be", "it", "how", "what", "when", "where",
        "who", "why", "can", "does", "did", "not", "you", "your"
    };
    for (size_t i = 0; i < sizeof(kStopwords) / sizeof(kStopwords[0]); ++i) {
        const char *sw = kStopwords[i];
        if (strlen(sw) == len && memcmp(w, sw, len) == 0) {
            return true;
        }
    }
    return false;
}

static inline void qi_push_unique_arr(uint64_t *arr, uint32_t *count, uint64_t wop) {
    if (*count >= QI_MAX_INDEX_WORDS) {
        return;
    }
    for (uint32_t i = 0; i < *count; ++i) {
        if (arr[i] == wop) {
            return;
        }
    }
    arr[(*count)++] = wop;
}

void qi_prompt_analyze(const qi_l1_table_t *tbl,
                       const uint8_t *msg,
                       size_t len,
                       qi_prompt_sig_t *out) {
    uint64_t bag_acc      = 0;
    uint64_t seq_acc      = 0;
    uint64_t word_acc     = 0;
    uint64_t ctx_word_acc = 0;
    uint64_t fb_ops[QI_MAX_INDEX_WORDS];
    uint32_t fb_count     = 0;
    uint8_t  wbuf[8];
    size_t   wpos         = 0;
    size_t   widx         = 0;

    out->seq_op64      = 0;
    out->bag_op64      = 0;
    out->word_count    = 0;
    out->byte_len      = (uint32_t)len;
    out->word_op_count = 0;
    out->_pad          = 0;

    if (len > 0) {
        QI_PREFETCH_L2(msg);
    }

    for (size_t i = 0; i < len; ++i) {
        if ((i & 63u) == 0u && (i + 64u) < len) {
            QI_PREFETCH_L2(&msg[i + 64u]);
        }

        uint8_t c = msg[i];

        /* Whitespace closes the current word without adding a character weight. */
        if (c <= 0x20u) {
            if (word_acc != 0) {
                bag_acc += word_acc;
                seq_acc += word_acc ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
                if (!qi_is_stopword(wbuf, wpos)) {
                    qi_push_unique_arr(out->word_ops, &out->word_op_count, ctx_word_acc);
                } else if (out->word_op_count == 0) {
                    qi_push_unique_arr(fb_ops, &fb_count, ctx_word_acc);
                }
                word_acc = 0;
                ctx_word_acc = 0;
                wpos = 0;
                widx++;
            }
            continue;
        }

        /* Punctuation closes the current word AND adds its own distinct weight. */
        if (tbl->is_punct[c]) {
            if (word_acc != 0) {
                bag_acc += word_acc;
                seq_acc += word_acc ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
                if (!qi_is_stopword(wbuf, wpos)) {
                    qi_push_unique_arr(out->word_ops, &out->word_op_count, ctx_word_acc);
                } else if (out->word_op_count == 0) {
                    qi_push_unique_arr(fb_ops, &fb_count, ctx_word_acc);
                }
                word_acc = 0;
                ctx_word_acc = 0;
                wpos = 0;
                widx++;
            }
            uint64_t pw = tbl->lut[c];
            bag_acc += pw;
            seq_acc += pw ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
            widx++;
            continue;
        }

        /*
         * Core non-commutative accumulator: ADD + XOR with positional salt.
         * Zero mul, zero bit-rotation, zero subtraction.
         * Exact `word_acc` drives seq_op64/bag_op64; ASCII-folded `ctx_word_acc`
         * drives context word_ops[] so "ARM64" and "arm64" match in recall.
         */
        uint64_t ps = tbl->pos_salt[wpos & (QI_POS_SALT_COUNT - 1u)];
        word_acc = (word_acc + tbl->lut[c]) ^ ps;

        uint8_t cl = (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32u) : c;
        ctx_word_acc = (ctx_word_acc + tbl->lut[cl]) ^ ps;
        if (wpos < sizeof(wbuf)) {
            wbuf[wpos] = cl;
        }
        wpos++;
    }

    if (word_acc != 0) {
        bag_acc += word_acc;
        seq_acc += word_acc ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
        if (!qi_is_stopword(wbuf, wpos)) {
            qi_push_unique_arr(out->word_ops, &out->word_op_count, ctx_word_acc);
        } else if (out->word_op_count == 0) {
            qi_push_unique_arr(fb_ops, &fb_count, ctx_word_acc);
        }
        widx++;
    }

    /* v0.3.1: Fallback for stopword-only prompts (e.g. "O que e isso?") */
    if (out->word_op_count == 0 && fb_count > 0) {
        memcpy(out->word_ops, fb_ops, (size_t)fb_count * sizeof(uint64_t));
        out->word_op_count = fb_count;
    }

    out->seq_op64   = seq_acc;
    out->bag_op64   = bag_acc;
    out->word_count = (uint32_t)widx;
}

QI_HOT uint64_t qi_prompt_opcode64(const qi_l1_table_t * QI_RESTRICT tbl,
                                   const uint8_t * QI_RESTRICT msg,
                                   size_t len) {
    /*
     * Single base pointer (`tbl`) + `wstate` packing (low 32 = wpos, high 32 = widx)
     * -> fits strictly inside 8 caller-saved registers on x86_64 and ARM64:
     * LITERALLY ZERO push/pop instructions in the entire function!
     */
    uint64_t seq_acc  = 0;
    uint64_t word_acc = 0;
    uint64_t wstate   = 0; /* low 32 bits: wpos, high 32 bits: widx */
    const uint8_t * QI_RESTRICT p   = msg;
    const uint8_t * QI_RESTRICT end = msg + len;

    if (QI_LIKELY(p < end)) {
        QI_PREFETCH_L2(p);
    }

    while (p < end) {
        uint8_t c = *p++;

        if (QI_UNLIKELY(c <= 0x20u)) {
            if (QI_LIKELY(word_acc != 0)) {
                uint32_t widx = (uint32_t)(wstate >> 32);
                seq_acc += word_acc ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
                word_acc = 0;
                wstate = (uint64_t)(widx + 1u) << 32;
            }
            continue;
        }

        if (QI_UNLIKELY(tbl->is_punct[c])) {
            uint32_t widx = (uint32_t)(wstate >> 32);
            if (QI_LIKELY(word_acc != 0)) {
                seq_acc += word_acc ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
                word_acc = 0;
                widx++;
            }
            seq_acc += tbl->lut[c] ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
            wstate = (uint64_t)(widx + 1u) << 32;
            continue;
        }

        word_acc = (word_acc + tbl->lut[c]) ^ tbl->pos_salt[(uint32_t)wstate & (QI_POS_SALT_COUNT - 1u)];
        wstate += 1u;
    }

    if (QI_LIKELY(word_acc != 0)) {
        uint32_t widx = (uint32_t)(wstate >> 32);
        seq_acc += word_acc ^ tbl->wsalt[widx & (QI_WORD_SALT_COUNT - 1u)];
    }

    return seq_acc;
}

uint32_t qi_prompt_word_overlap(const qi_prompt_sig_t *a,
                                const qi_prompt_sig_t *b) {
    uint32_t hits = 0;
    for (uint32_t i = 0; i < a->word_op_count; ++i) {
        uint64_t wa = a->word_ops[i];
        for (uint32_t j = 0; j < b->word_op_count; ++j) {
            if (wa == b->word_ops[j]) {
                hits++;
                break;
            }
        }
    }
    return hits;
}
