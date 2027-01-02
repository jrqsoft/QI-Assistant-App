/*
 * QI — Queiroz Intelligence (Android JNI Bridge — v0.1.1)
 * Bridges the real C11 QI core (Layer 0 opcode64, Layer 1 Transactional Flash Vault,
 * Zero-Copy QIAU Audio Hook, and Adaptive 1/8 RAM policy) to com.jrqsoft.qi.QiEngine.
 *
 * v0.1.1 fixes:
 *  - PT-BR UTF-8 canonicalization (case-folding + accent-folding + punctuation trim)
 *    so voice ("qual seu nome") and keyboard ("Qual é o seu nome?") hit the EXACT
 *    same 64-bit seq_op64 in O(1) microseconds!
 *  - Smart bag_op64 + word_ops[] fallback scan across committed .tdbl segments
 *    when O(1) exact misses (returns "2|<us>|<answer>").
 *  - Never stages the offline placeholder message as a CERTA answer (prevents
 *    poisoning the Flash Vault and hiding the "Ensinar" banner).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <fcntl.h>
#include <jni.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "qi_audio_hook.h"
#include "qi_b3_plastic.h"
#include "qi_base3.h"
#include "qi_bpe.h"
#include "qi_c_vm.h"
#include "qi_cpu_sim.h"
#include "qi_formula.h"
#include "qi_gguf2tdb3.h"
#include "qi_math_eval.h"
#include "qi_prompt.h"
#include "qi_tdb.h"
#include "qi_vault.h"

static JavaVM         *g_jvm             = NULL;
static jobject         g_engine_obj      = NULL;
static jmethodID       g_on_audio_method = NULL;
static jmethodID       g_on_b3_delta_mid = NULL;
static jclass          g_string_cls      = NULL;
static jmethodID       g_string_ctor     = NULL;
static jstring         g_utf8_name       = NULL;

static qi_l1_table_t   g_prompt_tbl;
static qi_vault_t     *g_vault           = NULL;
static qi_b3p_db_t     g_b3p;
static int             g_b3p_open        = 0;
static char            g_vault_dir[512]  = {0};
static pthread_mutex_t g_vault_lock      = PTHREAD_MUTEX_INITIALIZER;

/* Native QI-Base3-LLM (.tdb3 Flash-as-RAM + C11 BPE) runtime */
static pthread_mutex_t g_b3_lock         = PTHREAD_MUTEX_INITIALIZER;
static qi_b3_model_t   g_b3_model;
static qi_bpe_t        g_b3_tok;
static qi_b3_state_t   g_b3_state;
static int             g_b3_loaded       = 0;
static volatile int    g_b3_cancel       = 0;

static const char *const kOfflinePlaceholderPrefix =
    "Ainda não tenho essa resposta gravada no Flash.";

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int is_placeholder_response(const char *resp) {
    if (!resp) return 1;
    return strncmp(resp, kOfflinePlaceholderPrefix, strlen(kOfflinePlaceholderPrefix)) == 0;
}

static int is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}

static int has_non_commutative_math_op(const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '-' || s[i] == '/') return 1;
    }
    return 0;
}

/*
 * Fast zero-allocation PT-BR UTF-8 canonicalizer for user prompts:
 *  - ASCII A-Z -> a-z
 *  - Latin-1/PT-BR UTF-8 accents (C3 80..BF) -> base ASCII lowercase (a/e/i/o/u/c/n)
 *  - Separates arithmetic operators between digits (`7x8` -> `7 x 8`, `7+8` -> `7 + 8`,
 *    `10-3` -> `10 - 3`, `10/2` -> `10 / 2`) so `7x8` == `7 x 8` in O(1) AND
 *    commutative `8x7` hits `bag_op64` context in ~20 us!
 *  - Strips non-math punctuation (. , ; : ! ? ( ) [ ] " ') and collapses spaces.
 */
static size_t qi_canonicalize_prompt(const char *in, size_t in_len, char *out, size_t out_cap) {
    if (!in || !out || out_cap == 0) return 0;
    size_t w = 0;
    int last_space = 1; /* trim leading spaces */

    for (size_t i = 0; i < in_len && w + 1u < out_cap; ) {
        uint8_t c = (uint8_t)in[i];
        uint8_t mapped = 0;

        /* 2-byte UTF-8 Latin-1 Supplement (Portuguese accents: 0xC3 0x80..0xBF) */
        if (c == 0xC3u && i + 1u < in_len) {
            uint8_t b = (uint8_t)in[i + 1u];
            i += 2u;
            switch (b) {
                case 0x80: case 0x81: case 0x82: case 0x83: case 0x84: case 0x85:
                case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA4: case 0xA5:
                    mapped = 'a'; break;
                case 0x87: case 0xA7:
                    mapped = 'c'; break;
                case 0x88: case 0x89: case 0x8A: case 0x8B:
                case 0xA8: case 0xA9: case 0xAA: case 0xAB:
                    mapped = 'e'; break;
                case 0x8C: case 0x8D: case 0x8E: case 0x8F:
                case 0xAC: case 0xAD: case 0xAE: case 0xAF:
                    mapped = 'i'; break;
                case 0x91: case 0xB1:
                    mapped = 'n'; break;
                case 0x92: case 0x93: case 0x94: case 0x95: case 0x96:
                case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6:
                    mapped = 'o'; break;
                case 0x99: case 0x9A: case 0x9B: case 0x9C:
                case 0xB9: case 0xBA: case 0xBB: case 0xBC:
                    mapped = 'u'; break;
                case 0x97: /* UTF-8 multiplication sign × -> 'x' */
                    mapped = 'x'; break;
                default:
                    mapped = 0; break;
            }
        } else {
            uint8_t prev_c = (i > 0) ? (uint8_t)in[i - 1u] : 0;
            uint8_t next_c = (i + 1u < in_len) ? (uint8_t)in[i + 1u] : 0;
            i += 1u;

            if (c <= 0x20u) {
                if (!last_space) {
                    out[w++] = ' ';
                    last_space = 1;
                }
                continue;
            }

            /* Preserve & space-separate arithmetic operators when used in math expressions */
            int is_math_x = ((c == 'x' || c == 'X') && is_ascii_digit(prev_c) && is_ascii_digit(next_c));
            int is_math_op = (c == '+' || c == '*' ||
                              ((c == '-' || c == '/') &&
                               (is_ascii_digit(prev_c) || is_ascii_digit(next_c) || prev_c == ' ' || next_c == ' ')));
            if (is_math_x || is_math_op) {
                uint8_t op = (c == '*' || c == 'X') ? 'x' : c;
                if (!last_space && w + 1u < out_cap) {
                    out[w++] = ' ';
                }
                if (w + 1u < out_cap) {
                    out[w++] = (char)op;
                }
                if (w + 1u < out_cap) {
                    out[w++] = ' ';
                    last_space = 1;
                }
                continue;
            }

            if (g_prompt_tbl.is_punct[c]) {
                if (!last_space) {
                    out[w++] = ' ';
                    last_space = 1;
                }
                continue;
            }
            if (c >= 'A' && c <= 'Z') {
                mapped = (uint8_t)(c + 32u);
            } else {
                mapped = c;
            }
        }

        if (mapped != 0) {
            /* Also space-separate UTF-8 multiplication sign × between digits/spaces */
            if (mapped == 'x' && w > 0 && is_ascii_digit((uint8_t)out[w - 1u])) {
                if (w + 2u < out_cap) {
                    out[w++] = ' ';
                    out[w++] = 'x';
                    if (w + 1u < out_cap) {
                        out[w++] = ' ';
                        last_space = 1;
                    }
                }
                continue;
            }
            out[w++] = (char)mapped;
            last_space = 0;
        }
    }

    while (w > 0 && out[w - 1u] == ' ') {
        w--;
    }
    out[w] = '\0';

    /* Normalize common PT-BR Android voice STT errors for technical terms */
    static const struct { const char *from; const char *to; } stt_aliases[] = {
        {"armin 64", "arm64"},
        {"armin64",  "arm64"},
        {"arm 64",   "arm64"},
        {"arma 64",  "arm64"},
        {"arme 64",  "arm64"},
        {"aarch 64", "arm64"},
        {"x86 - 64", "x86_64"},
        {"x 86 - 64","x86_64"},
        {"x 86 64",  "x86_64"},
        {"x86 64",   "x86_64"},
        {"xis 86 64","x86_64"},
        {"xis 86",   "x86_64"},
        {"x 86",     "x86_64"},
        {"c 11",     "c11"}
    };
    for (size_t a = 0; a < sizeof(stt_aliases) / sizeof(stt_aliases[0]); ++a) {
        const char *needle = stt_aliases[a].from;
        const char *repl   = stt_aliases[a].to;
        size_t nlen = strlen(needle);
        size_t rlen = strlen(repl);
        char *hit = strstr(out, needle);
        while (hit) {
            size_t pos = (size_t)(hit - out);
            int left_ok  = (pos == 0 || out[pos - 1u] == ' ');
            int right_ok = (pos + nlen == w || out[pos + nlen] == ' ');
            if (left_ok && right_ok && (w - nlen + rlen + 1u) < out_cap) {
                memmove(out + pos + rlen, out + pos + nlen, w - (pos + nlen) + 1u);
                memcpy(out + pos, repl, rlen);
                w = w - nlen + rlen;
                hit = strstr(out + pos + rlen, needle);
            } else {
                hit = strstr(hit + 1u, needle);
            }
        }
    }

    return w;
}

#define QI_ARCH_ARM64 1u
#define QI_ARCH_X86   2u

static int has_token_ci(const char *s, size_t len, const char *tok) {
    size_t tlen = strlen(tok);
    if (tlen == 0 || tlen > len) return 0;
    for (size_t i = 0; i + tlen <= len; ++i) {
        int left_ok = (i == 0 || !((s[i - 1u] >= 'a' && s[i - 1u] <= 'z') ||
                                   (s[i - 1u] >= 'A' && s[i - 1u] <= 'Z') ||
                                   (s[i - 1u] >= '0' && s[i - 1u] <= '9') ||
                                   s[i - 1u] == '_'));
        if (!left_ok) continue;
        int right_ok = (i + tlen == len || !((s[i + tlen] >= 'a' && s[i + tlen] <= 'z') ||
                                             (s[i + tlen] >= 'A' && s[i + tlen] <= 'Z') ||
                                             (s[i + tlen] >= '0' && s[i + tlen] <= '9') ||
                                             s[i + tlen] == '_'));
        if (!right_ok) continue;
        int match = 1;
        for (size_t k = 0; k < tlen; ++k) {
            unsigned char c = (unsigned char)s[i + k];
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32u);
            if (c != (unsigned char)tok[k]) { match = 0; break; }
        }
        if (match) return 1;
    }
    return 0;
}

static unsigned int detect_arch_domain(const char *s, size_t len) {
    if (!s || len == 0) return 0u;
    unsigned int mask = 0u;
    static const char *const arm_toks[] = {
        "arm64", "aarch64", "cortex", "neon", "aapcs64", "xzr", "wzr",
        "x30", "x29", "stp", "ldp", "adrp", "bic", "lsl", "lsr", "asr"
    };
    static const char *const x86_toks[] = {
        "x86_64", "x86", "amd64", "avx", "avx2", "sse", "rax", "rbx",
        "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "rip", "rflags",
        "lea", "andn", "shr", "sar", "cpuid", "rdtsc", "xmm", "ymm"
    };
    for (size_t i = 0; i < sizeof(arm_toks) / sizeof(arm_toks[0]); ++i) {
        if (has_token_ci(s, len, arm_toks[i])) { mask |= QI_ARCH_ARM64; break; }
    }
    for (size_t i = 0; i < sizeof(x86_toks) / sizeof(x86_toks[0]); ++i) {
        if (has_token_ci(s, len, x86_toks[i])) { mask |= QI_ARCH_X86; break; }
    }
    return mask;
}

static int arch_domains_conflict(unsigned int q_dom, unsigned int r_dom) {
    if (q_dom == QI_ARCH_ARM64 && r_dom == QI_ARCH_X86) return 1;
    if (q_dom == QI_ARCH_X86   && r_dom == QI_ARCH_ARM64) return 1;
    return 0;
}

/*
 * Safe UTF-8 -> Java String conversion (handles 4-byte emojis & full UTF-8
 * without triggering ART CheckJNI Modified-UTF-8 aborts).
 */
static jstring new_jstring_utf8(JNIEnv *env, const char *data, size_t len) {
    if (!data || len == 0) {
        return (*env)->NewStringUTF(env, "");
    }
    if (g_string_cls && g_string_ctor && g_utf8_name) {
        jbyteArray arr = (*env)->NewByteArray(env, (jsize)len);
        if (arr) {
            (*env)->SetByteArrayRegion(env, arr, 0, (jsize)len, (const jbyte *)data);
            jstring s = (jstring)(*env)->NewObject(env, g_string_cls, g_string_ctor, arr, g_utf8_name);
            (*env)->DeleteLocalRef(env, arr);
            if (s) return s;
        }
    }
    char *tmp = (char *)malloc(len + 1u);
    if (!tmp) return (*env)->NewStringUTF(env, "");
    memcpy(tmp, data, len);
    tmp[len] = '\0';
    jstring res = (*env)->NewStringUTF(env, tmp);
    free(tmp);
    return res;
}

/* Callback zero-copy disparado pelo C11 a cada frase (. ! ? \n) */
static void on_qiau_audio_cb(const qi_audio_span_t *span, void *user_ctx) {
    (void)user_ctx;
    if (!g_jvm || !g_engine_obj || !g_on_audio_method || !span || !span->text_ptr || span->text_len == 0) {
        return;
    }

    JNIEnv *env = NULL;
    int attached = 0;
    if ((*g_jvm)->GetEnv(g_jvm, (void **)&env, JNI_VERSION_1_6) != JNI_OK) {
        if ((*g_jvm)->AttachCurrentThread(g_jvm, &env, NULL) != 0) return;
        attached = 1;
    }

    size_t n = span->text_len < 4095u ? span->text_len : 4095u;
    jstring jtext = new_jstring_utf8(env, span->text_ptr, n);
    if (jtext) {
        (*env)->CallVoidMethod(env, g_engine_obj, g_on_audio_method, jtext, (jint)span->flags);
        (*env)->DeleteLocalRef(env, jtext);
    }

    if (attached) {
        (*g_jvm)->DetachCurrentThread(g_jvm);
    }
}

/*
 * Context / semantic keyword fallback across the active committed .tdbl segment
 * when O(1) exact lookup misses (e.g. user taught "qual o telefone da pizzaria"
 * and asks "telefone da pizzaria"). Uses bag_op64 and word_ops[] overlap.
 * Latest committed matching lesson wins ties.
 */
static int lookup_similar_in_active_segment(const qi_prompt_sig_t *qsig,
                                            unsigned int q_arch_dom,
                                            char **out_resp,
                                            size_t *out_len) {
    *out_resp = NULL;
    *out_len = 0;
    if (!g_vault || !qsig || qsig->word_op_count == 0) return 0;

    qi_vault_status_t st;
    qi_vault_get_status(g_vault, &st);
    if (st.segment_count == 0 || st.active_seg_name[0] == '\0') return 0;
    /* Keep fallback sub-millisecond on large vaults */
    if (st.committed_records > 20000u) return 0;

    char seg_path[640];
    snprintf(seg_path, sizeof(seg_path), "%s/%s", g_vault_dir, st.active_seg_name);
    int fd = open(seg_path, O_RDONLY);
    if (fd < 0) return 0;

    qi_learn_file_hdr_t fhdr;
    if (pread(fd, &fhdr, sizeof(fhdr), 0) != (ssize_t)sizeof(fhdr) ||
        memcmp(fhdr.magic, QI_LEARN_MAGIC, 8) != 0) {
        close(fd);
        return 0;
    }

    uint64_t off = sizeof(fhdr);
    uint64_t file_limit = st.active_seg_bytes;
    uint32_t best_score = 0;
    uint64_t best_resp_off = 0;
    uint32_t best_resp_len = 0;

    while (off + sizeof(qi_learn_rec_hdr_t) <= file_limit) {
        qi_learn_rec_hdr_t rh;
        if (pread(fd, &rh, sizeof(rh), (off_t)off) != (ssize_t)sizeof(rh)) break;
        if (rh.word_op_count > QI_MAX_INDEX_WORDS) break;

        uint64_t wbytes = (uint64_t)rh.word_op_count * sizeof(uint64_t);
        uint64_t rec_sz = sizeof(rh) + wbytes + rh.prompt_len + rh.response_len + rh.correction_len;
        if (off + rec_sz > file_limit) break;

        if (rh.verdict == QI_VERDICT_CERTA && rh.confidence > 0 && rh.response_len > 0) {
            uint32_t score = 0;

            if (rh.bag_op64 == qsig->bag_op64 && qsig->bag_op64 != 0) {
                score = 5000u;
            } else if (rh.word_op_count > 0) {
                uint64_t rec_ops[QI_MAX_INDEX_WORDS];
                if (pread(fd, rec_ops, (size_t)wbytes, (off_t)(off + sizeof(rh))) == (ssize_t)wbytes) {
                    qi_prompt_sig_t rsig;
                    memset(&rsig, 0, sizeof(rsig));
                    rsig.word_op_count = rh.word_op_count;
                    memcpy(rsig.word_ops, rec_ops, (size_t)wbytes);

                    uint32_t overlap = qi_prompt_word_overlap(qsig, &rsig);
                    if (overlap > 0) {
                        uint32_t q_cov = (overlap * 100u) / qsig->word_op_count;
                        uint32_t r_cov = (overlap * 100u) / rsig.word_op_count;
                        /* Require solid bidirectional keyword match (>= 60% of one and >= 50% of the other) */
                        if ((q_cov >= 60u && r_cov >= 50u) || (r_cov >= 60u && q_cov >= 50u)) {
                            score = overlap * 200u + q_cov + r_cov;
                        }
                    }
                }
            }

            if (score > 0 && score >= best_score) {
                /* Guard against ARM64 vs x86_64 architecture mixup */
                int domain_ok = 1;
                if (q_arch_dom != 0u && rh.prompt_len > 0) {
                    char pprobe[256];
                    size_t plen = rh.prompt_len < (sizeof(pprobe) - 1u) ? rh.prompt_len : (sizeof(pprobe) - 1u);
                    uint64_t p_off = off + sizeof(rh) + wbytes;
                    if (pread(fd, pprobe, plen, (off_t)p_off) == (ssize_t)plen) {
                        pprobe[plen] = '\0';
                        unsigned int r_dom = detect_arch_domain(pprobe, plen);
                        if (arch_domains_conflict(q_arch_dom, r_dom)) {
                            domain_ok = 0;
                        }
                    }
                }

                /* Verify it's not an old v0.1.0 poisoned placeholder before accepting */
                if (domain_ok) {
                    uint64_t resp_off = off + sizeof(rh) + wbytes + rh.prompt_len;
                    char probe[64];
                    size_t probe_len = rh.response_len < (sizeof(probe) - 1u) ? rh.response_len : (sizeof(probe) - 1u);
                    if (pread(fd, probe, probe_len, (off_t)resp_off) == (ssize_t)probe_len) {
                        probe[probe_len] = '\0';
                        if (!is_placeholder_response(probe)) {
                            best_score = score;
                            best_resp_off = resp_off;
                            best_resp_len = rh.response_len;
                        }
                    }
                }
            }
        }

        off += rec_sz;
    }

    int found = 0;
    if (best_score > 0 && best_resp_len > 0) {
        char *buf = (char *)malloc((size_t)best_resp_len + 1u);
        if (buf && pread(fd, buf, best_resp_len, (off_t)best_resp_off) == (ssize_t)best_resp_len) {
            buf[best_resp_len] = '\0';
            *out_resp = buf;
            *out_len = best_resp_len;
            found = 1;
        } else {
            free(buf);
        }
    }

    close(fd);
    return found;
}

/*
 * Performs two-stage lookup under g_vault_lock:
 *  1) O(1) exact lookup on canonicalized prompt (and raw prompt for v0.1.0 compatibility)
 *  2) Bag/word_ops context lookup if exact misses (with ARM64 vs x86_64 domain isolation)
 * Returns: 1 = exact O(1) HIT, 2 = context HIT, 0 = MISS.
 */
static int vault_lookup_smart_locked(const char *raw_q,
                                     size_t raw_len,
                                     uint64_t *out_seq_op64,
                                     char **out_resp,
                                     size_t *out_resp_len) {
    *out_resp = NULL;
    *out_resp_len = 0;

    char canon_buf[2048];
    size_t canon_len = qi_canonicalize_prompt(raw_q, raw_len, canon_buf, sizeof(canon_buf));
    unsigned int q_arch_dom = detect_arch_domain(canon_buf, canon_len);

    qi_prompt_sig_t canon_sig;
    qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)canon_buf, canon_len, &canon_sig);
    if (out_seq_op64) *out_seq_op64 = canon_sig.seq_op64;

    /* 1a. O(1) exact lookup on canonical key */
    qi_learn_hit_t hit;
    memset(&hit, 0, sizeof(hit));
    int found = qi_vault_lookup_exact(g_vault, &canon_sig, false, &hit);
    if (found == 1 && hit.response != NULL && !is_placeholder_response(hit.response)) {
        size_t rlen = strlen(hit.response);
        char *copy = (char *)malloc(rlen + 1u);
        if (copy) {
            memcpy(copy, hit.response, rlen + 1u);
            *out_resp = copy;
            *out_resp_len = rlen;
            qi_learn_hit_free(&hit);
            return 1;
        }
    }
    if (found == 1) qi_learn_hit_free(&hit);

    /* 1b. Backward-compat O(1) exact lookup on raw un-normalized prompt (from v0.1.0/v0.1.2) */
    if (canon_len != raw_len || memcmp(canon_buf, raw_q, raw_len) != 0) {
        qi_prompt_sig_t raw_sig;
        qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)raw_q, raw_len, &raw_sig);
        memset(&hit, 0, sizeof(hit));
        found = qi_vault_lookup_exact(g_vault, &raw_sig, false, &hit);
        if (found == 1 && hit.response != NULL && !is_placeholder_response(hit.response)) {
            size_t rlen = strlen(hit.response);
            char *copy = (char *)malloc(rlen + 1u);
            if (copy) {
                memcpy(copy, hit.response, rlen + 1u);
                *out_resp = copy;
                *out_resp_len = rlen;
                qi_learn_hit_free(&hit);
                return 1;
            }
        }
        if (found == 1) qi_learn_hit_free(&hit);
    }

    /* 1c. Backward-compat O(1) compact math form ("7 x 8" -> "7x8" and swapped "8 x 7" -> "7x8") */
    {
        char compact[2048];
        size_t cw = 0;
        for (size_t i = 0; i < canon_len && cw + 1u < sizeof(compact); ++i) {
            if (canon_buf[i] == ' ' && i > 0 && i + 1u < canon_len) {
                char prev = canon_buf[i - 1u];
                char next = canon_buf[i + 1u];
                if ((is_ascii_digit((uint8_t)prev) && (next == 'x' || next == '+' || next == '-' || next == '/')) ||
                    ((prev == 'x' || prev == '+' || prev == '-' || prev == '/') && is_ascii_digit((uint8_t)next))) {
                    continue;
                }
            }
            compact[cw++] = canon_buf[i];
        }
        compact[cw] = '\0';
        if (cw != canon_len) {
            qi_prompt_sig_t csig;
            qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)compact, cw, &csig);
            memset(&hit, 0, sizeof(hit));
            found = qi_vault_lookup_exact(g_vault, &csig, false, &hit);
            if (found == 1 && hit.response != NULL && !is_placeholder_response(hit.response)) {
                size_t rlen = strlen(hit.response);
                char *copy = (char *)malloc(rlen + 1u);
                if (copy) {
                    memcpy(copy, hit.response, rlen + 1u);
                    *out_resp = copy;
                    *out_resp_len = rlen;
                    qi_learn_hit_free(&hit);
                    return 1;
                }
            }
            if (found == 1) qi_learn_hit_free(&hit);

            /* Swapped commutative pair ("8x7" -> "7x8" or "8+7" -> "7+8") for v0.1.2 records */
            const char *op_pos = NULL;
            for (size_t i = 1u; i + 1u < cw; ++i) {
                if (compact[i] == 'x' || compact[i] == '+') {
                    if (op_pos != NULL) { op_pos = NULL; break; }
                    op_pos = &compact[i];
                } else if (!is_ascii_digit((uint8_t)compact[i])) {
                    op_pos = NULL;
                    break;
                }
            }
            if (op_pos != NULL) {
                size_t lhs_len = (size_t)(op_pos - compact);
                size_t rhs_len = cw - lhs_len - 1u;
                char swapped[2048];
                if (lhs_len > 0 && rhs_len > 0 && cw + 1u < sizeof(swapped)) {
                    memcpy(swapped, op_pos + 1u, rhs_len);
                    swapped[rhs_len] = *op_pos;
                    memcpy(swapped + rhs_len + 1u, compact, lhs_len);
                    swapped[cw] = '\0';
                    qi_prompt_sig_t ssig;
                    qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)swapped, cw, &ssig);
                    memset(&hit, 0, sizeof(hit));
                    found = qi_vault_lookup_exact(g_vault, &ssig, false, &hit);
                    if (found == 1 && hit.response != NULL && !is_placeholder_response(hit.response)) {
                        size_t rlen = strlen(hit.response);
                        char *copy = (char *)malloc(rlen + 1u);
                        if (copy) {
                            memcpy(copy, hit.response, rlen + 1u);
                            *out_resp = copy;
                            *out_resp_len = rlen;
                            qi_learn_hit_free(&hit);
                            return 2;
                        }
                    }
                    if (found == 1) qi_learn_hit_free(&hit);
                }
            }
        }
    }

    /* 2. Smart bag/word_ops context lookup (disabled for non-commutative '-' and '/' math) */
    if (!has_non_commutative_math_op(canon_buf, canon_len)) {
        if (lookup_similar_in_active_segment(&canon_sig, q_arch_dom, out_resp, out_resp_len) == 1) {
            return 2;
        }
    }

    return 0;
}

JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeInit(JNIEnv *env, jobject thiz, jstring vaultDir) {
    pthread_mutex_lock(&g_vault_lock);

    (*env)->GetJavaVM(env, &g_jvm);
    if (g_engine_obj) {
        (*env)->DeleteGlobalRef(env, g_engine_obj);
        g_engine_obj = NULL;
    }
    g_engine_obj = (*env)->NewGlobalRef(env, thiz);

    jclass cls = (*env)->GetObjectClass(env, thiz);
    g_on_audio_method = (*env)->GetMethodID(env, cls, "onNativeAudioChunk", "(Ljava/lang/String;I)V");
    g_on_b3_delta_mid = (*env)->GetMethodID(env, cls, "onNativeBase3Delta", "(Ljava/lang/String;)V");
    (*env)->DeleteLocalRef(env, cls);

    if (!g_string_cls) {
        jclass local_str = (*env)->FindClass(env, "java/lang/String");
        if (local_str) {
            g_string_cls = (jclass)(*env)->NewGlobalRef(env, local_str);
            g_string_ctor = (*env)->GetMethodID(env, g_string_cls, "<init>", "([BLjava/lang/String;)V");
            (*env)->DeleteLocalRef(env, local_str);
        }
        jstring local_utf8 = (*env)->NewStringUTF(env, "UTF-8");
        if (local_utf8) {
            g_utf8_name = (jstring)(*env)->NewGlobalRef(env, local_utf8);
            (*env)->DeleteLocalRef(env, local_utf8);
        }
    }

    const char *dir = (*env)->GetStringUTFChars(env, vaultDir, NULL);
    if (!dir) {
        pthread_mutex_unlock(&g_vault_lock);
        return JNI_FALSE;
    }

    /* 1. Inicializa tabela L1d determinística (2.75 KB) */
    qi_l1_table_init(&g_prompt_tbl, QI_DEFAULT_SEED);

    /* 2. Abre o cofre transacional no Flash interno do Android (< 4 GiB rollover) */
    if (g_vault) {
        qi_vault_close(g_vault);
        g_vault = NULL;
    }
    if (g_b3p_open) {
        qi_b3p_close(&g_b3p);
        g_b3p_open = 0;
    }
    snprintf(g_vault_dir, sizeof(g_vault_dir), "%s", dir);
    int rc = qi_vault_open(dir, &g_prompt_tbl, 0, &g_vault);

    /* 2b. Abre o Banco Neural Plástico Base-3 (.tdb3p) no Flash (saltos 3x64-bit) */
    char b3p_path[640];
    snprintf(b3p_path, sizeof(b3p_path), "%s/qi_plastic.tdb3p", dir);
    if (qi_b3p_open(b3p_path, &g_b3p) == 0) {
        g_b3p_open = 1;
    }

    (*env)->ReleaseStringUTFChars(env, vaultDir, dir);

    /* 3. Registra hook de áudio zero-copy QIAU */
    qi_audio_register_cb(on_qiau_audio_cb, NULL);

    jboolean ok = (rc == 0 && g_vault != NULL) ? JNI_TRUE : JNI_FALSE;
    pthread_mutex_unlock(&g_vault_lock);
    return ok;
}

/*
 * Retorna: "ESTADO|RESPOSTA"
 *   1 = CERTA (Coprocessador C11, Fórmula, Base-3 Flash ou HIT no .tdbl commitado)
 *   3 = MISS (não gravado no Flash — NÃO polui staging com mensagem de placeholder!)
 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeAsk(JNIEnv *env, jobject thiz, jstring prompt) {
    (void)thiz;

    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    if (!q) {
        return new_jstring_utf8(env, "3|Erro: prompt inválido.", 25);
    }
    size_t q_len = strlen(q);

    /* 0. Coprocessador Matemático C11 + Quarentena de Fórmulas PRIMEIRO */
    char math_ans[512];
    if (qi_math_try_eval(q, math_ans, sizeof(math_ans)) ||
        qi_formula_try_solve(q, math_ans, sizeof(math_ans))) {
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        size_t mlen = strlen(math_ans);
        qi_audio_emit_sentences(math_ans, mlen, 0, QI_AUDIO_FLAG_CACHE_HIT);
        char out[560];
        int n = snprintf(out, sizeof(out), "1|%s", math_ans);
        if (n > 0) {
            return new_jstring_utf8(env, out, (size_t)n);
        }
        return new_jstring_utf8(env, "3|Erro de buffer.", 17);
    }

    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault) {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        const char *err = "3|Erro: cofre Flash não inicializado.";
        return new_jstring_utf8(env, err, strlen(err));
    }

    uint64_t seq_op64 = 0;
    char *resp_copy = NULL;
    size_t resp_len = 0;
    int hit_kind = vault_lookup_smart_locked(q, q_len, &seq_op64, &resp_copy, &resp_len);

    int state_code = 3;
    uint32_t audio_flags = 0;

    if (hit_kind > 0 && resp_copy != NULL) {
        state_code = 1;
        audio_flags = QI_AUDIO_FLAG_CACHE_HIT;
    } else {
        /* MISS no Flash: limpa qualquer staging anterior, SEM gravar placeholder como CERTA! */
        qi_vault_discard(g_vault);
        if (g_b3p_open) qi_b3p_rollback_errada(&g_b3p);
        const char *nova_resp =
            "Ainda não tenho essa resposta gravada no Flash. Toque em 'Ensinar' para me dizer o que responder da próxima vez.";
        state_code = 3;
        audio_flags = 0;
        resp_len = strlen(nova_resp);
        resp_copy = (char *)malloc(resp_len + 1u);
        if (resp_copy) {
            memcpy(resp_copy, nova_resp, resp_len + 1u);
        }
    }

    pthread_mutex_unlock(&g_vault_lock);
    (*env)->ReleaseStringUTFChars(env, prompt, q);

    if (!resp_copy) {
        const char *oom = "3|Erro: memória insuficiente.";
        return new_jstring_utf8(env, oom, strlen(oom));
    }

    /* Dispara áudio instantâneo via QIAU fora do mutex */
    qi_audio_emit_sentences(resp_copy, resp_len, seq_op64, audio_flags);

    size_t total_len = resp_len + 2u;
    char *out_buf = (char *)malloc(total_len + 1u);
    jstring result;
    if (out_buf) {
        out_buf[0] = (state_code == 1) ? '1' : '3';
        out_buf[1] = '|';
        memcpy(out_buf + 2, resp_copy, resp_len);
        out_buf[total_len] = '\0';
        result = new_jstring_utf8(env, out_buf, total_len);
        free(out_buf);
    } else {
        result = new_jstring_utf8(env, "3|Erro de buffer.", 17);
    }

    free(resp_copy);
    return result;
}

/*
 * Camada 0 Silício (v0.2.12):
 *  - Motor C in-memory (qi_c_vm): executa main.c / printf direto na RAM sem compilador externo
 *  - Simulador Dual ARM64 + x86_64 com Tabela de Registradores por Ciclo & Leitor de Disassembly (qi_cpu_sim)
 * Retorna 1 se executou e preencheu `out`, 0 caso contrário.
 */
static int qi_looks_like_asm_or_disasm(const char *q, qi_cpu_arch_t *forced_arch, const char **code_start) {
    if (!q) return 0;
    const char *p = q;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '"') p++;
    *forced_arch = QI_CPU_ARCH_AUTO;
    *code_start = p;

    /* Explicit prefixes: "simula arm64:", "sim arm64:", "sim x86:", "disasm:", "objdump:" */
    static const struct { const char *pfx; qi_cpu_arch_t arch; } pfx_map[] = {
        {"simula arm64:", QI_CPU_ARCH_ARM64}, {"simular arm64:", QI_CPU_ARCH_ARM64},
        {"sim arm64:",    QI_CPU_ARCH_ARM64}, {"arm64:",         QI_CPU_ARCH_ARM64},
        {"simula x86_64:", QI_CPU_ARCH_X86_64}, {"simula x86:",  QI_CPU_ARCH_X86_64},
        {"simular x86:",  QI_CPU_ARCH_X86_64}, {"sim x86:",      QI_CPU_ARCH_X86_64},
        {"x86_64:",       QI_CPU_ARCH_X86_64}, {"x86:",          QI_CPU_ARCH_X86_64},
        {"disasm:",       QI_CPU_ARCH_AUTO},   {"desmonta:",     QI_CPU_ARCH_AUTO},
        {"objdump:",      QI_CPU_ARCH_AUTO},   {"simula:",       QI_CPU_ARCH_AUTO},
        {"sim:",          QI_CPU_ARCH_AUTO}
    };
    for (size_t i = 0; i < sizeof(pfx_map) / sizeof(pfx_map[0]); ++i) {
        size_t l = strlen(pfx_map[i].pfx);
        if (strncasecmp(p, pfx_map[i].pfx, l) == 0) {
            *forced_arch = pfx_map[i].arch;
            p += l;
            while (*p == ' ' || *p == '\t' || *p == '\n') p++;
            *code_start = p;
            return (*p != '\0');
        }
    }

    /* Raw assembly / llvm-objdump auto-detection (strict to avoid colliding with PT-BR questions!) */
    /* 1) Contains objdump hex address + 8-hex opcode like "e4a4: 93407d49" */
    const char *colon = strchr(p, ':');
    if (colon && colon > p && (size_t)(colon - p) <= 16u && strchr(p, '\n') != NULL) {
        int hex_ok = 1;
        for (const char *h = p; h < colon; ++h) {
            if (!((*h >= '0' && *h <= '9') || (*h >= 'a' && *h <= 'f') || (*h >= 'A' && *h <= 'F') || *h == ' ')) {
                hex_ok = 0; break;
            }
        }
        if (hex_ok && (strstr(p, "add") || strstr(p, "mov") || strstr(p, "sub") ||
                       strstr(p, "lea") || strstr(p, "sxtw") || strstr(p, "ret"))) {
            return 1;
        }
    }

    /* 2) Starts directly with an assembly mnemonic + comma-separated register operands (e.g. "MOV X1, #7; ADD X0, ...") */
    static const char *const mnems[] = {
        "mov ", "add ", "adds ", "sub ", "subs ", "bic ", "eor ", "orr ",
        "lea ", "andn ", "sxtw ", "push ", "cmp "
    };
    for (size_t i = 0; i < sizeof(mnems) / sizeof(mnems[0]); ++i) {
        size_t l = strlen(mnems[i]);
        if (strncasecmp(p, mnems[i], l) == 0 && strchr(p, ',') != NULL) {
            return 1;
        }
    }
    return 0;
}

static int qi_silicon_try_exec(const char *q, char *out, size_t out_cap) {
    if (!q || !out || out_cap < 256u) return 0;

    /* 1. In-memory C VM (main.c + printf, zero external compiler!) */
    const char *p = q;
    while (*p == ' ' || *p == '\t' || *p == '\n') p++;
    int explicit_c = (strncasecmp(p, "c:", 2) == 0 || strncasecmp(p, "rodar c:", 8) == 0 ||
                      strncasecmp(p, "executar c:", 11) == 0 || strncasecmp(p, "main.c:", 7) == 0);
    if (explicit_c || qi_cvm_looks_like_c(p)) {
        qi_cvm_result_t res;
        if (qi_cvm_run(p, &res)) {
            const char *body = res.stdout_buf[0] ? res.stdout_buf : "(sem saída no stdout)";
            snprintf(out, out_cap,
                     "💻 Motor C in-memory (0 compilador · %u passos · exit=%lld):\n%s",
                     res.steps, (long long)res.exit_code, body);
        } else {
            snprintf(out, out_cap, "💻 Sandbox C in-memory: %s", res.error_msg);
        }
        return 1;
    }

    /* 2. Dual ARM64 + x86_64 Register-Cycle Simulator & Reverse Disassembler */
    qi_cpu_arch_t forced = QI_CPU_ARCH_AUTO;
    const char *code = NULL;
    if (qi_looks_like_asm_or_disasm(p, &forced, &code)) {
        qi_cpu_sim_t sim;
        qi_cpu_arch_t arch = (forced == QI_CPU_ARCH_AUTO) ? qi_sim_detect_arch(code) : forced;
        qi_sim_init(&sim, arch);
        int ran = qi_sim_run(&sim, code);
        if (ran > 0) {
            qi_sim_format_table(&sim, out, out_cap);
            return 1;
        }
    }
    return 0;
}

/*
 * Consulta rápida sem poluir staging (ordem determinística v0.2.12):
 *   1º "4|<us>|<resposta>" = Camada 0 Silício: C in-memory (main.c/printf) + Simulador ARM64/x86 + ALU C11
 *   2º "5|<us>|<resposta>" = Fórmula ensinada no Base-3 Flash (.tdb3p) com [[CALC:...]]
 *   3º "4|<us>|<resposta>" = Quarentena de Fórmulas C11 (Ohm/Potência, Triângulo/Áreas, Pitágoras, Resistores...)
 *   4º "1|<us>|<resposta>" = HIT O(1) exato no Flash .tdbl (+ resolve [[CALC:...]] se houver)
 *   5º "2|<us>|<resposta>" = HIT por contexto no Flash .tdbl (isolamento ARM64/x86)
 *   6º "5|<us>|<resposta>" = Generalização Semântica Base-3 Flash (.tdb3p, 0-MUL)
 *   7º "0|<us>|"           = MISS (segue para Cabeça Pensante + Auditoria ALU pós-LLM)
 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeLookupOnly(JNIEnv *env, jobject thiz, jstring prompt) {
    (void)thiz;
    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    if (!q) return new_jstring_utf8(env, "0|0|", 4);
    size_t q_len = strlen(q);

    /* Camada 0a: Motor C in-memory (main.c/printf) + Simulador ARM64/x86 com tabela por ciclo */
    {
        char *sil_ans = (char *)malloc(4096u);
        if (sil_ans) {
            uint64_t ts0 = now_ns();
            int is_sil = qi_silicon_try_exec(q, sil_ans, 4096u);
            uint64_t sil_us = (now_ns() - ts0) / 1000u;
            if (is_sil) {
                (*env)->ReleaseStringUTFChars(env, prompt, q);
                size_t slen = strlen(sil_ans);
                if (slen < 220u) {
                    qi_audio_emit_sentences(sil_ans, slen, 0, QI_AUDIO_FLAG_CACHE_HIT);
                }
                char *out = (char *)malloc(slen + 64u);
                jstring res;
                if (out) {
                    int n = snprintf(out, slen + 64u, "4|%llu|%s", (unsigned long long)sil_us, sil_ans);
                    res = (n > 0) ? new_jstring_utf8(env, out, (size_t)n) : new_jstring_utf8(env, "0|0|", 4);
                    free(out);
                } else {
                    res = new_jstring_utf8(env, "0|0|", 4);
                }
                free(sil_ans);
                return res;
            }
            free(sil_ans);
        }
    }

    /* Camada 0b (PRIMEIRO): Coprocessador Matemático C11 puro antes do Flash e antes da LLM! */
    char math_ans[512];
    uint64_t tm0 = now_ns();
    int is_math = qi_math_try_eval(q, math_ans, sizeof(math_ans));
    uint64_t math_us = (now_ns() - tm0) / 1000u;

    if (is_math) {
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        size_t mlen = strlen(math_ans);
        qi_audio_emit_sentences(math_ans, mlen, 0, QI_AUDIO_FLAG_CACHE_HIT);
        char out[576];
        int n = snprintf(out, sizeof(out), "4|%llu|%s", (unsigned long long)math_us, math_ans);
        if (n > 0) {
            return new_jstring_utf8(env, out, (size_t)n);
        }
        return new_jstring_utf8(env, "0|0|", 4);
    }

    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault) {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        return new_jstring_utf8(env, "0|0|", 4);
    }

    uint64_t t0 = now_ns();

    /* Camada 0.5: Fórmula ensinada no Banco Plástico Base-3 (.tdb3p) com [[CALC:...]] */
    qi_b3p_result_t b3_res;
    memset(&b3_res, 0, sizeof(b3_res));
    int b3_hit = 0;
    if (g_b3p_open && g_b3p.hdr.record_count > 0) {
        b3_hit = qi_b3p_query(&g_b3p, q, &b3_res);
        if (b3_hit && b3_res.calc_executed > 0 && b3_res.answer[0] != '\0') {
            uint64_t b3_us = (now_ns() - t0) / 1000u;
            pthread_mutex_unlock(&g_vault_lock);
            (*env)->ReleaseStringUTFChars(env, prompt, q);
            size_t blen = strlen(b3_res.answer);
            qi_audio_emit_sentences(b3_res.answer, blen, 0, QI_AUDIO_FLAG_CACHE_HIT);
            char out[1100];
            int n = snprintf(out, sizeof(out), "5|%llu|%s", (unsigned long long)b3_us, b3_res.answer);
            if (n > 0) {
                return new_jstring_utf8(env, out, (size_t)n);
            }
            return new_jstring_utf8(env, "0|0|", 4);
        }
    }

    /* Camada 0.8 (ANTES do .tdbl): Quarentena de Fórmulas C11 (evita que lição numérica antiga sequestre cálculo novo!) */
    uint64_t tf0 = now_ns();
    int is_formula = qi_formula_try_solve(q, math_ans, sizeof(math_ans));
    uint64_t form_us = (now_ns() - tf0) / 1000u;
    if (is_formula) {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        size_t mlen = strlen(math_ans);
        qi_audio_emit_sentences(math_ans, mlen, 0, QI_AUDIO_FLAG_CACHE_HIT);
        char out[576];
        int n = snprintf(out, sizeof(out), "4|%llu|%s", (unsigned long long)form_us, math_ans);
        if (n > 0) {
            return new_jstring_utf8(env, out, (size_t)n);
        }
        return new_jstring_utf8(env, "0|0|", 4);
    }

    /* Camada 1: Memória Permanente Flash .tdbl (O(1) exato + contexto isolado) */
    uint64_t seq_op64 = 0;
    char *resp_copy = NULL;
    size_t resp_len = 0;
    int hit_kind = vault_lookup_smart_locked(q, q_len, &seq_op64, &resp_copy, &resp_len);
    uint64_t elapsed_us = (now_ns() - t0) / 1000u;

    pthread_mutex_unlock(&g_vault_lock);

    char hdr[64];
    if (hit_kind > 0 && resp_copy) {
        /* Se a lição do Flash contiver [[CALC: ...]], executa na Quarentena ALU C11! */
        if (strstr(resp_copy, "[[CALC:") != NULL) {
            qi_var_t vars[QI_FORMULA_MAX_VARS];
            size_t nv = qi_formula_extract_vars(q, vars, QI_FORMULA_MAX_VARS);
            char resolved[1024];
            if (qi_calc_resolve_tags(resp_copy, vars, nv, resolved, sizeof(resolved)) > 0) {
                size_t rlen = strlen(resolved);
                char *rcopy = (char *)malloc(rlen + 1u);
                if (rcopy) {
                    memcpy(rcopy, resolved, rlen + 1u);
                    free(resp_copy);
                    resp_copy = rcopy;
                    resp_len = rlen;
                }
            }
        }
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        qi_audio_emit_sentences(resp_copy, resp_len, seq_op64, QI_AUDIO_FLAG_CACHE_HIT);
        int hlen = snprintf(hdr, sizeof(hdr), "%d|%llu|", hit_kind, (unsigned long long)elapsed_us);
        size_t total = (size_t)hlen + resp_len;
        char *buf = (char *)malloc(total + 1u);
        jstring res;
        if (buf) {
            memcpy(buf, hdr, (size_t)hlen);
            memcpy(buf + hlen, resp_copy, resp_len);
            buf[total] = '\0';
            res = new_jstring_utf8(env, buf, total);
            free(buf);
        } else {
            res = new_jstring_utf8(env, "0|0|", 4);
        }
        free(resp_copy);
        return res;
    }

    (*env)->ReleaseStringUTFChars(env, prompt, q);

    /* Camada 1.8: Generalização Semântica Base-3 (.tdb3p no Flash, 0-MUL) */
    if (b3_hit && b3_res.answer[0] != '\0') {
        size_t blen = strlen(b3_res.answer);
        qi_audio_emit_sentences(b3_res.answer, blen, 0, QI_AUDIO_FLAG_CACHE_HIT);
        char out[1100];
        int n = snprintf(out, sizeof(out), "5|%llu|%s", (unsigned long long)elapsed_us, b3_res.answer);
        if (n > 0) {
            return new_jstring_utf8(env, out, (size_t)n);
        }
    }

    int hlen = snprintf(hdr, sizeof(hdr), "0|%llu|", (unsigned long long)elapsed_us);
    return new_jstring_utf8(env, hdr, (size_t)hlen);
}

/* Intercepta [[CALC: ...]] e audita equações aritméticas vindas da Cabeça Pensante na ALU C11 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeResolveCalcTags(JNIEnv *env, jobject thiz, jstring prompt, jstring text) {
    (void)thiz;
    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    const char *t = (*env)->GetStringUTFChars(env, text, NULL);
    if (!t) {
        if (q) (*env)->ReleaseStringUTFChars(env, prompt, q);
        return new_jstring_utf8(env, "", 0);
    }

    qi_var_t vars[QI_FORMULA_MAX_VARS];
    size_t nv = q ? qi_formula_extract_vars(q, vars, QI_FORMULA_MAX_VARS) : 0u;
    char resolved[2048];
    qi_calc_resolve_tags(t, vars, nv, resolved, sizeof(resolved));

    char audited[2560];
    qi_calc_audit_llm_output(resolved, audited, sizeof(audited));

    if (q) (*env)->ReleaseStringUTFChars(env, prompt, q);
    (*env)->ReleaseStringUTFChars(env, text, t);
    return new_jstring_utf8(env, audited, strlen(audited));
}

/* Coloca uma resposta real na quarentena staging.tdbl + .tdb3p.stage sob chave canônica */
JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeStage(JNIEnv *env, jobject thiz, jstring prompt, jstring answer) {
    (void)thiz;
    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    const char *a = (*env)->GetStringUTFChars(env, answer, NULL);
    if (!q || !a) {
        if (q) (*env)->ReleaseStringUTFChars(env, prompt, q);
        if (a) (*env)->ReleaseStringUTFChars(env, answer, a);
        return JNI_FALSE;
    }

    char canon_buf[2048];
    size_t canon_len = qi_canonicalize_prompt(q, strlen(q), canon_buf, sizeof(canon_buf));
    const char *key = (canon_len > 0) ? canon_buf : q;

    pthread_mutex_lock(&g_vault_lock);
    int rc = -1;
    if (g_vault && !is_placeholder_response(a)) {
        qi_vault_discard(g_vault);
        uint32_t pos = 0;
        rc = qi_vault_stage(g_vault, QI_VERDICT_CERTA, 100, key, a, NULL, &pos);
        if (rc == 0 && g_b3p_open) {
            qi_b3p_stage(&g_b3p, key, a, 0u);
        }
    }
    pthread_mutex_unlock(&g_vault_lock);

    (*env)->ReleaseStringUTFChars(env, prompt, q);
    (*env)->ReleaseStringUTFChars(env, answer, a);
    return (rc == 0) ? JNI_TRUE : JNI_FALSE;
}

typedef struct {
    uint64_t seq_op64;
    uint32_t score;
    uint64_t prompt_off;
    uint32_t prompt_len;
    uint64_t resp_off;
    uint32_t resp_len;
} qi_hint_cand_t;

static size_t trim_utf8_len(const char *s, size_t len) {
    if (len == 0) return 0;
    size_t n = len;
    while (n > 0 && (((unsigned char)s[n - 1u]) & 0xC0u) == 0x80u) {
        n--;
    }
    if (n == 0) return 0;
    unsigned char lead = (unsigned char)s[n - 1u];
    size_t expected = 1u;
    if ((lead & 0x80u) == 0u) expected = 1u;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2u;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3u;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4u;
    else return n - 1u;
    return ((len - (n - 1u)) < expected) ? (n - 1u) : len;
}

/*
 * Generic question/verb opcodes ignored when measuring topic overlap for Flash -> LLM RAG.
 * Prevents lessons like "como voce funciona" or "como funciona printf" from matching
 * unrelated questions solely on "funciona", "explicar", "serve", "fazer", etc.
 */
static uint64_t g_rag_generic_ops[64];
static size_t   g_rag_generic_count = 0;
static int      g_rag_generic_ready = 0;

static void ensure_rag_generic_ops(void) {
    if (g_rag_generic_ready) return;
    static const char *const kGenericWords[] = {
        "funciona", "funcionam", "funcionar", "serve", "servem", "servir",
        "explica", "explicar", "explique", "significa", "significam",
        "fazer", "faz", "fazem", "usar", "usa", "usam", "usado",
        "voce", "qual", "quais", "como", "onde", "quando", "porque", "quem",
        "melhor", "pior", "maior", "menor", "diferenca", "exemplo", "exemplos",
        "tipo", "tipos", "coisa", "sobre", "diga", "fala", "fale",
        "mostra", "mostre", "quero", "saber", "entender", "oque", "isto", "isso"
    };
    size_t n = 0;
    for (size_t i = 0; i < sizeof(kGenericWords) / sizeof(kGenericWords[0]) && n < 64u; ++i) {
        qi_prompt_sig_t ws;
        qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)kGenericWords[i], strlen(kGenericWords[i]), &ws);
        if (ws.word_op_count > 0u) {
            g_rag_generic_ops[n++] = ws.word_ops[0];
        }
    }
    g_rag_generic_count = n;
    g_rag_generic_ready = 1;
}

static int is_rag_generic_op(uint64_t op) {
    for (size_t i = 0; i < g_rag_generic_count; ++i) {
        if (g_rag_generic_ops[i] == op) return 1;
    }
    return 0;
}

/*
 * Ponte Flash -> Cabeça Pensante (RAG instantâneo em C11):
 * Busca até maxResults (1..5) lições CERTA relacionadas no segmento ativo .tdbl
 * usando sobreposição de termos reais de assunto (filtrando verbos genéricos),
 * deduplicando por seq_op64 (mantendo sempre a versão mais recente ensinada).
 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeFindContextHints(JNIEnv *env,
                                                    jobject thiz,
                                                    jstring prompt,
                                                    jint maxResults) {
    (void)thiz;
    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    if (!q) return new_jstring_utf8(env, "", 0);

    int limit_k = (int)maxResults;
    if (limit_k < 1) limit_k = 1;
    if (limit_k > 5) limit_k = 5;

    char canon_buf[2048];
    size_t canon_len = qi_canonicalize_prompt(q, strlen(q), canon_buf, sizeof(canon_buf));
    (*env)->ReleaseStringUTFChars(env, prompt, q);

    if (canon_len == 0) return new_jstring_utf8(env, "", 0);
    unsigned int q_arch_dom = detect_arch_domain(canon_buf, canon_len);

    qi_prompt_sig_t qsig;
    qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)canon_buf, canon_len, &qsig);
    if (qsig.word_op_count == 0) return new_jstring_utf8(env, "", 0);

    ensure_rag_generic_ops();
    uint64_t q_topic_ops[QI_MAX_INDEX_WORDS];
    uint32_t q_topic_n = 0;
    for (uint32_t i = 0; i < qsig.word_op_count; ++i) {
        if (!is_rag_generic_op(qsig.word_ops[i])) {
            q_topic_ops[q_topic_n++] = qsig.word_ops[i];
        }
    }
    if (q_topic_n == 0u) return new_jstring_utf8(env, "", 0);

    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault || g_vault_dir[0] == '\0') {
        pthread_mutex_unlock(&g_vault_lock);
        return new_jstring_utf8(env, "", 0);
    }

    qi_vault_status_t st;
    qi_vault_get_status(g_vault, &st);
    if (st.segment_count == 0 || st.active_seg_name[0] == '\0' || st.committed_records > 20000u) {
        pthread_mutex_unlock(&g_vault_lock);
        return new_jstring_utf8(env, "", 0);
    }

    char seg_path[640];
    snprintf(seg_path, sizeof(seg_path), "%s/%s", g_vault_dir, st.active_seg_name);
    int fd = open(seg_path, O_RDONLY);
    if (fd < 0) {
        pthread_mutex_unlock(&g_vault_lock);
        return new_jstring_utf8(env, "", 0);
    }

    qi_learn_file_hdr_t fhdr;
    if (pread(fd, &fhdr, sizeof(fhdr), 0) != (ssize_t)sizeof(fhdr) ||
        memcmp(fhdr.magic, QI_LEARN_MAGIC, 8) != 0) {
        close(fd);
        pthread_mutex_unlock(&g_vault_lock);
        return new_jstring_utf8(env, "", 0);
    }

    qi_hint_cand_t top[5];
    int top_n = 0;
    memset(top, 0, sizeof(top));

    uint64_t off = sizeof(fhdr);
    uint64_t file_limit = st.active_seg_bytes;
    while (off + sizeof(qi_learn_rec_hdr_t) <= file_limit) {
        qi_learn_rec_hdr_t rh;
        if (pread(fd, &rh, sizeof(rh), (off_t)off) != (ssize_t)sizeof(rh)) break;
        if (rh.word_op_count > QI_MAX_INDEX_WORDS) break;

        uint64_t wbytes = (uint64_t)rh.word_op_count * sizeof(uint64_t);
        uint64_t rec_sz = sizeof(rh) + wbytes + rh.prompt_len + rh.response_len + rh.correction_len;
        if (off + rec_sz > file_limit) break;

        if (rh.verdict == QI_VERDICT_CERTA && rh.confidence > 0 &&
            rh.prompt_len > 0 && rh.response_len > 0 && rh.word_op_count > 0) {
            uint64_t rec_ops[QI_MAX_INDEX_WORDS];
            if (pread(fd, rec_ops, (size_t)wbytes, (off_t)(off + sizeof(rh))) == (ssize_t)wbytes) {
                uint32_t r_topic_n = 0;
                uint32_t topic_overlap = 0;
                for (uint32_t j = 0; j < rh.word_op_count; ++j) {
                    uint64_t rop = rec_ops[j];
                    if (is_rag_generic_op(rop)) continue;
                    r_topic_n++;
                    for (uint32_t i = 0; i < q_topic_n; ++i) {
                        if (q_topic_ops[i] == rop) {
                            topic_overlap++;
                            break;
                        }
                    }
                }
                if (topic_overlap > 0u && r_topic_n > 0u) {
                    uint32_t q_cov = (topic_overlap * 100u) / q_topic_n;
                    uint32_t r_cov = (topic_overlap * 100u) / r_topic_n;
                    int topic_match = (topic_overlap >= 2u) ||
                                      (topic_overlap == 1u && r_topic_n == 1u) ||
                                      (topic_overlap == 1u && q_topic_n == 1u && r_topic_n <= 2u);
                    if (topic_match) {
                        uint32_t score = topic_overlap * 300u + q_cov + r_cov;
                        if (rh.bag_op64 == qsig.bag_op64 && qsig.bag_op64 != 0) {
                            score += 1000u;
                        }

                        uint64_t p_off = off + sizeof(rh) + wbytes;
                        uint64_t r_off = p_off + rh.prompt_len;

                        /* Guard against ARM64 vs x86_64 mixup in RAG hints */
                        int domain_ok = 1;
                        if (q_arch_dom != 0u) {
                            char pprobe[256];
                            size_t pplen = rh.prompt_len < (sizeof(pprobe) - 1u)
                                ? rh.prompt_len : (sizeof(pprobe) - 1u);
                            if (pread(fd, pprobe, pplen, (off_t)p_off) == (ssize_t)pplen) {
                                pprobe[pplen] = '\0';
                                unsigned int r_dom = detect_arch_domain(pprobe, pplen);
                                if (arch_domains_conflict(q_arch_dom, r_dom)) {
                                    domain_ok = 0;
                                }
                            }
                        }

                        char probe[64];
                        size_t probe_len = rh.response_len < (sizeof(probe) - 1u)
                            ? rh.response_len : (sizeof(probe) - 1u);
                        if (domain_ok && pread(fd, probe, probe_len, (off_t)r_off) == (ssize_t)probe_len) {
                            probe[probe_len] = '\0';
                            if (!is_placeholder_response(probe)) {
                                qi_hint_cand_t cand;
                                cand.seq_op64 = rh.seq_op64;
                                cand.score = score;
                                cand.prompt_off = p_off;
                                cand.prompt_len = rh.prompt_len;
                                cand.resp_off = r_off;
                                cand.resp_len = rh.response_len;

                                /* Deduplicate by seq_op64 (newer lesson replaces older) */
                                int existing_idx = -1;
                                for (int i = 0; i < top_n; ++i) {
                                    if (top[i].seq_op64 == cand.seq_op64) {
                                        existing_idx = i;
                                        break;
                                    }
                                }
                                if (existing_idx >= 0) {
                                    top[existing_idx] = cand;
                                } else if (top_n < limit_k) {
                                    top[top_n++] = cand;
                                } else {
                                    int min_idx = 0;
                                    for (int i = 1; i < top_n; ++i) {
                                        if (top[i].score < top[min_idx].score) min_idx = i;
                                    }
                                    if (cand.score >= top[min_idx].score) {
                                        top[min_idx] = cand;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        off += rec_sz;
    }

    /* Sort descending by score */
    for (int i = 0; i < top_n; ++i) {
        for (int j = i + 1; j < top_n; ++j) {
            if (top[j].score > top[i].score) {
                qi_hint_cand_t tmp = top[i];
                top[i] = top[j];
                top[j] = tmp;
            }
        }
    }

    char out_buf[2048];
    size_t out_w = 0;
    out_buf[0] = '\0';

    for (int i = 0; i < top_n && out_w + 64u < sizeof(out_buf); ++i) {
        char pbuf[256];
        char rbuf[320];
        size_t plen = top[i].prompt_len < (sizeof(pbuf) - 1u) ? top[i].prompt_len : (sizeof(pbuf) - 1u);
        size_t rlen = top[i].resp_len < (sizeof(rbuf) - 1u) ? top[i].resp_len : (sizeof(rbuf) - 1u);
        if (pread(fd, pbuf, plen, (off_t)top[i].prompt_off) != (ssize_t)plen) continue;
        if (pread(fd, rbuf, rlen, (off_t)top[i].resp_off) != (ssize_t)rlen) continue;
        if (plen == sizeof(pbuf) - 1u) plen = trim_utf8_len(pbuf, plen);
        if (rlen == sizeof(rbuf) - 1u) rlen = trim_utf8_len(rbuf, rlen);
        pbuf[plen] = '\0';
        rbuf[rlen] = '\0';

        int written = snprintf(
            out_buf + out_w,
            sizeof(out_buf) - out_w,
            "%sP: %s\nR: %s",
            (out_w > 0) ? "\n---\n" : "",
            pbuf,
            rbuf
        );
        if (written > 0 && (size_t)written < sizeof(out_buf) - out_w) {
            out_w += (size_t)written;
        } else {
            break;
        }
    }

    close(fd);
    pthread_mutex_unlock(&g_vault_lock);

    return new_jstring_utf8(env, out_buf, out_w);
}

/* Envia uma frase em streaming (ex.: Loyal 6GB) direto pelo hook QIAU */
JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeEmitAudioSentence(JNIEnv *env, jobject thiz, jstring sentence, jint flags) {
    (void)thiz;
    const char *s = (*env)->GetStringUTFChars(env, sentence, NULL);
    if (!s) return;
    size_t len = strlen(s);
    if (len > 0) {
        qi_audio_emit(s, len, 0, 0, (uint32_t)flags | QI_AUDIO_FLAG_SENTENCE);
    }
    (*env)->ReleaseStringUTFChars(env, sentence, s);
}

/* Usuário tocou em "Sim, gravar" -> Promove da quarentena para .tdbl + .tdb3p Base-3 definitivo */
JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeCommit(JNIEnv *env, jobject thiz) {
    (void)env;
    (void)thiz;
    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault) {
        pthread_mutex_unlock(&g_vault_lock);
        return JNI_FALSE;
    }

    uint32_t committed = 0;
    int rc = qi_vault_commit(g_vault, &committed);
    if (rc == 0 && committed > 0 && g_b3p_open && g_b3p.has_staged) {
        qi_b3p_commit_certa(&g_b3p);
    }
    pthread_mutex_unlock(&g_vault_lock);
    return (rc == 0 && committed > 0) ? JNI_TRUE : JNI_FALSE;
}

/* Usuário tocou em "Não gravar" -> Descarta o rascunho da quarentena (.tdbl + .tdb3p) */
JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeDiscard(JNIEnv *env, jobject thiz) {
    (void)env;
    (void)thiz;
    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault) {
        pthread_mutex_unlock(&g_vault_lock);
        return JNI_FALSE;
    }

    int rc = qi_vault_discard(g_vault);
    if (g_b3p_open) {
        qi_b3p_rollback_errada(&g_b3p);
    }
    pthread_mutex_unlock(&g_vault_lock);
    return (rc == 0) ? JNI_TRUE : JNI_FALSE;
}

/* Permite ao usuário ensinar a resposta certa e já gravar no .tdbl + Banco Base-3 (.tdb3p) */
JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeTeachAndCommit(JNIEnv *env, jobject thiz, jstring prompt, jstring answer) {
    (void)thiz;
    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    const char *a = (*env)->GetStringUTFChars(env, answer, NULL);
    if (!q || !a) {
        if (q) (*env)->ReleaseStringUTFChars(env, prompt, q);
        if (a) (*env)->ReleaseStringUTFChars(env, answer, a);
        return JNI_FALSE;
    }

    char canon_buf[2048];
    size_t canon_len = qi_canonicalize_prompt(q, strlen(q), canon_buf, sizeof(canon_buf));
    const char *key = (canon_len > 0) ? canon_buf : q;

    pthread_mutex_lock(&g_vault_lock);
    int rc = -1;
    uint32_t committed = 0;
    if (g_vault && !is_placeholder_response(a)) {
        qi_vault_discard(g_vault);
        uint32_t pos = 0;
        rc = qi_vault_stage(g_vault, QI_VERDICT_CERTA, 100, key, a, NULL, &pos);
        if (rc == 0) {
            rc = qi_vault_commit(g_vault, &committed);
            if (rc == 0 && committed > 0 && g_b3p_open) {
                if (qi_b3p_stage(&g_b3p, key, a, 0u) == 0) {
                    qi_b3p_commit_certa(&g_b3p);
                }
            }
        }
    }
    pthread_mutex_unlock(&g_vault_lock);

    (*env)->ReleaseStringUTFChars(env, prompt, q);
    (*env)->ReleaseStringUTFChars(env, answer, a);
    return (rc == 0 && committed > 0) ? JNI_TRUE : JNI_FALSE;
}

/* Retorna métricas para mostrar a barra "Tamanho do QI" na tela */
JNIEXPORT jlongArray JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeGetStatus(JNIEnv *env, jobject thiz) {
    (void)thiz;
    jlong stats[5] = {0, 0, 0, 0, 0};

    pthread_mutex_lock(&g_vault_lock);
    if (g_vault) {
        qi_vault_status_t st;
        qi_vault_get_status(g_vault, &st);
        stats[0] = (jlong)st.committed_records;
        stats[1] = (jlong)st.active_seg_bytes;
        stats[2] = (jlong)st.rollover_limit_bytes;
        stats[3] = (jlong)st.segment_count;
        stats[4] = (jlong)st.staging_cursor;
    }
    pthread_mutex_unlock(&g_vault_lock);

    jlongArray arr = (*env)->NewLongArray(env, 5);
    (*env)->SetLongArrayRegion(env, arr, 0, 5, stats);
    return arr;
}

/* Retorna métricas reais de RAM (/proc/self/status) e teto adaptativo 1/8 RAM */
JNIEXPORT jlongArray JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeGetMemoryStats(JNIEnv *env, jobject thiz) {
    (void)thiz;
    jlong mem[4] = {0, 0, 0, 0};

    qi_proc_mem_t pm;
    memset(&pm, 0, sizeof(pm));
    if (qi_read_proc_mem(&pm) == 0) {
        mem[0] = (jlong)pm.vm_rss_kb;
        mem[1] = (jlong)pm.vm_hwm_kb;
    }

    qi_ram_policy_t pol;
    memset(&pol, 0, sizeof(pol));
    if (qi_get_live_ram_policy(QI_POLICY_DEFAULT_MIN_BYTES, QI_POLICY_DEFAULT_MAX_BYTES, &pol) == 0) {
        mem[2] = (jlong)(pol.effective_budget_bytes >> 20); /* MiB */
        mem[3] = (jlong)pol.lmk_halvings;
    }

    jlongArray arr = (*env)->NewLongArray(env, 4);
    (*env)->SetLongArrayRegion(env, arr, 0, 4, mem);
    return arr;
}

static void write_json_escaped(FILE *fp, const char *s, size_t len) {
    fputc('"', fp);
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\b': fputs("\\b", fp);  break;
            case '\f': fputs("\\f", fp);  break;
            case '\n': fputs("\\n", fp);  break;
            case '\r': fputs("\\r", fp);  break;
            case '\t': fputs("\\t", fp);  break;
            default:
                if (c < 0x20u) {
                    fprintf(fp, "\\u%04x", (unsigned)c);
                } else {
                    fputc((int)c, fp);
                }
                break;
        }
    }
    fputc('"', fp);
}

/*
 * Exporta todas as lições CERTA commitadas no Cofre Flash (.tdbl) para JSON
 * compatível com jrqsoft/QI-Certification e importação direta no app.
 * Retorna o número de lições exportadas (>= 0), ou < 0 em caso de erro.
 */
JNIEXPORT jint JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeExportVaultJson(JNIEnv *env,
                                                   jobject thiz,
                                                   jstring outPath,
                                                   jstring area,
                                                   jstring subarea,
                                                   jstring auditor) {
    (void)thiz;
    const char *c_out = (*env)->GetStringUTFChars(env, outPath, NULL);
    const char *c_area = (*env)->GetStringUTFChars(env, area, NULL);
    const char *c_sub = (*env)->GetStringUTFChars(env, subarea, NULL);
    const char *c_aud = (*env)->GetStringUTFChars(env, auditor, NULL);
    if (!c_out) {
        if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
        if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
        if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
        return -1;
    }

    const char *area_s = (c_area && c_area[0]) ? c_area : "Comunidade";
    const char *sub_s  = (c_sub  && c_sub[0])  ? c_sub  : "Cofre Local";
    const char *aud_s  = (c_aud  && c_aud[0])  ? c_aud  : "@usuario";

    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault || g_vault_dir[0] == '\0') {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, outPath, c_out);
        if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
        if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
        if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
        return -2;
    }

    /* Read manifest to enumerate all committed < 4 GiB segments */
    char man_path[640];
    snprintf(man_path, sizeof(man_path), "%s/qi_manifest.bin", g_vault_dir);
    int mfd = open(man_path, O_RDONLY);
    if (mfd < 0) {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, outPath, c_out);
        if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
        if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
        if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
        return 0;
    }

    typedef struct {
        char     magic[8];
        uint32_t version;
        uint32_t segment_count;
        uint32_t committed_total;
        uint32_t rollover_limit;
        uint64_t reserved[5];
    } local_man_hdr_t;

    local_man_hdr_t mhdr;
    if (pread(mfd, &mhdr, sizeof(mhdr), 0) != (ssize_t)sizeof(mhdr) ||
        memcmp(mhdr.magic, QI_VAULT_MAN_MAGIC, 8) != 0) {
        close(mfd);
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, outPath, c_out);
        if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
        if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
        if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
        return -3;
    }

    qi_seg_info_t *segs = NULL;
    if (mhdr.segment_count > 0) {
        size_t sbytes = (size_t)mhdr.segment_count * sizeof(qi_seg_info_t);
        segs = (qi_seg_info_t *)malloc(sbytes);
        if (!segs || pread(mfd, segs, sbytes, (off_t)sizeof(mhdr)) != (ssize_t)sbytes) {
            free(segs);
            close(mfd);
            pthread_mutex_unlock(&g_vault_lock);
            (*env)->ReleaseStringUTFChars(env, outPath, c_out);
            if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
            if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
            if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
            return -4;
        }
    }
    close(mfd);

    FILE *fp = fopen(c_out, "wb");
    if (!fp) {
        free(segs);
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, outPath, c_out);
        if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
        if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
        if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
        return -5;
    }

    fprintf(fp, "{\n  \"pack_id\": \"qi-local-export\",\n  \"area\": ");
    write_json_escaped(fp, area_s, strlen(area_s));
    fprintf(fp, ",\n  \"subarea\": ");
    write_json_escaped(fp, sub_s, strlen(sub_s));
    fprintf(fp, ",\n  \"records\": [\n");

    int exported = 0;
    for (uint32_t s = 0; s < mhdr.segment_count; ++s) {
        char spath[640];
        snprintf(spath, sizeof(spath), "%s/%s", g_vault_dir, segs[s].filename);
        int sfd = open(spath, O_RDONLY);
        if (sfd < 0) continue;

        qi_learn_file_hdr_t fhdr;
        if (pread(sfd, &fhdr, sizeof(fhdr), 0) != (ssize_t)sizeof(fhdr) ||
            memcmp(fhdr.magic, QI_LEARN_MAGIC, 8) != 0) {
            close(sfd);
            continue;
        }

        uint64_t off = sizeof(fhdr);
        uint64_t limit = segs[s].byte_size;
        while (off + sizeof(qi_learn_rec_hdr_t) <= limit) {
            qi_learn_rec_hdr_t rh;
            if (pread(sfd, &rh, sizeof(rh), (off_t)off) != (ssize_t)sizeof(rh)) break;
            if (rh.word_op_count > QI_MAX_INDEX_WORDS) break;

            uint64_t wbytes = (uint64_t)rh.word_op_count * sizeof(uint64_t);
            uint64_t rec_sz = sizeof(rh) + wbytes + rh.prompt_len + rh.response_len + rh.correction_len;
            if (off + rec_sz > limit) break;

            if (rh.verdict == QI_VERDICT_CERTA && rh.confidence > 0 &&
                rh.prompt_len > 0 && rh.response_len > 0) {
                char *pbuf = (char *)malloc((size_t)rh.prompt_len + 1u);
                char *rbuf = (char *)malloc((size_t)rh.response_len + 1u);
                if (pbuf && rbuf) {
                    uint64_t p_off = off + sizeof(rh) + wbytes;
                    uint64_t r_off = p_off + rh.prompt_len;
                    if (pread(sfd, pbuf, rh.prompt_len, (off_t)p_off) == (ssize_t)rh.prompt_len &&
                        pread(sfd, rbuf, rh.response_len, (off_t)r_off) == (ssize_t)rh.response_len) {
                        pbuf[rh.prompt_len] = '\0';
                        rbuf[rh.response_len] = '\0';
                        if (!is_placeholder_response(rbuf)) {
                            if (exported > 0) fputs(",\n", fp);
                            fprintf(fp, "    {\n      \"id\": \"qi-exp-%05d\",\n      \"estado\": \"certified\",\n      \"area\": ", exported + 1);
                            write_json_escaped(fp, area_s, strlen(area_s));
                            fputs(",\n      \"subarea\": ", fp);
                            write_json_escaped(fp, sub_s, strlen(sub_s));
                            fputs(",\n      \"pergunta\": ", fp);
                            write_json_escaped(fp, pbuf, rh.prompt_len);
                            fputs(",\n      \"resposta\": ", fp);
                            write_json_escaped(fp, rbuf, rh.response_len);
                            fputs(",\n      \"auditor_declarado\": ", fp);
                            write_json_escaped(fp, aud_s, strlen(aud_s));
                            fputs(",\n      \"commit_sha\": \"local\"\n    }", fp);
                            exported++;
                        }
                    }
                }
                free(pbuf);
                free(rbuf);
            }
            off += rec_sz;
        }
        close(sfd);
    }

    fprintf(fp, "\n  ]\n}\n");
    fclose(fp);
    free(segs);
    pthread_mutex_unlock(&g_vault_lock);

    (*env)->ReleaseStringUTFChars(env, outPath, c_out);
    if (c_area) (*env)->ReleaseStringUTFChars(env, area, c_area);
    if (c_sub) (*env)->ReleaseStringUTFChars(env, subarea, c_sub);
    if (c_aud) (*env)->ReleaseStringUTFChars(env, auditor, c_aud);
    return (jint)exported;
}

static void unload_base3_locked(void) {
    if (g_b3_loaded) {
        qi_b3_state_free(&g_b3_state);
        qi_bpe_free(&g_b3_tok);
        qi_b3_model_close(&g_b3_model);
        g_b3_loaded = 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeConvertGgufToTdb3(JNIEnv *env,
                                                     jobject thiz,
                                                     jstring ggufPath,
                                                     jstring tdb3Path) {
    (void)thiz;
    const char *in_p = (*env)->GetStringUTFChars(env, ggufPath, NULL);
    const char *out_p = (*env)->GetStringUTFChars(env, tdb3Path, NULL);
    if (!in_p || !out_p) {
        if (in_p) (*env)->ReleaseStringUTFChars(env, ggufPath, in_p);
        if (out_p) (*env)->ReleaseStringUTFChars(env, tdb3Path, out_p);
        return new_jstring_utf8(env, "ERR:Invalid path", 16);
    }

    char err[256];
    err[0] = '\0';
    int rc = qi_gguf_to_tdb3(in_p, out_p, NULL, NULL, err, sizeof(err));

    (*env)->ReleaseStringUTFChars(env, ggufPath, in_p);
    (*env)->ReleaseStringUTFChars(env, tdb3Path, out_p);

    if (rc == 0) {
        return new_jstring_utf8(env, "OK", 2);
    }
    char out[300];
    int n = snprintf(out, sizeof(out), "ERR:%s (rc=%d)", err[0] ? err : "Conversion failed", rc);
    return new_jstring_utf8(env, out, (size_t)(n > 0 ? n : 4));
}

JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeLoadBase3Model(JNIEnv *env,
                                                  jobject thiz,
                                                  jstring tdb3Path,
                                                  jint maxSeq,
                                                  jint threads) {
    (void)thiz;
    const char *p = (*env)->GetStringUTFChars(env, tdb3Path, NULL);
    if (!p) return JNI_FALSE;

    pthread_mutex_lock(&g_b3_lock);
    unload_base3_locked();

    uint32_t mseq = (maxSeq > 64) ? (uint32_t)maxSeq : 1024u;
    uint32_t nthr = (threads > 0) ? (uint32_t)threads : 4u;

    int ok = 0;
    if (qi_b3_model_open(p, &g_b3_model) == 0) {
        if (qi_bpe_load_from_model(&g_b3_tok, &g_b3_model) == 0) {
            if (qi_b3_state_init(&g_b3_state, &g_b3_model, mseq, nthr) == 0) {
                g_b3_loaded = 1;
                ok = 1;
            } else {
                qi_bpe_free(&g_b3_tok);
                qi_b3_model_close(&g_b3_model);
            }
        } else {
            qi_b3_model_close(&g_b3_model);
        }
    }
    pthread_mutex_unlock(&g_b3_lock);
    (*env)->ReleaseStringUTFChars(env, tdb3Path, p);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeUnloadBase3Model(JNIEnv *env, jobject thiz) {
    (void)env;
    (void)thiz;
    g_b3_cancel = 1;
    pthread_mutex_lock(&g_b3_lock);
    unload_base3_locked();
    pthread_mutex_unlock(&g_b3_lock);
}

JNIEXPORT jboolean JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeIsBase3Loaded(JNIEnv *env, jobject thiz) {
    (void)env;
    (void)thiz;
    return g_b3_loaded ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeCancelBase3Gen(JNIEnv *env, jobject thiz) {
    (void)env;
    (void)thiz;
    g_b3_cancel = 1;
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeGenerateBase3(JNIEnv *env,
                                                 jobject thiz,
                                                 jstring systemPrompt,
                                                 jstring userPrompt,
                                                 jint maxTokens) {
    (void)thiz;
    const char *sys = systemPrompt ? (*env)->GetStringUTFChars(env, systemPrompt, NULL) : NULL;
    const char *usr = userPrompt   ? (*env)->GetStringUTFChars(env, userPrompt, NULL)   : NULL;
    if (!usr) {
        if (sys) (*env)->ReleaseStringUTFChars(env, systemPrompt, sys);
        return new_jstring_utf8(env, "", 0);
    }

    g_b3_cancel = 0;
    pthread_mutex_lock(&g_b3_lock);
    if (!g_b3_loaded) {
        pthread_mutex_unlock(&g_b3_lock);
        if (sys) (*env)->ReleaseStringUTFChars(env, systemPrompt, sys);
        (*env)->ReleaseStringUTFChars(env, userPrompt, usr);
        return new_jstring_utf8(env, "", 0);
    }

    uint32_t max_new = (maxTokens > 8 && maxTokens <= 256) ? (uint32_t)maxTokens : 96u;
    uint32_t prompt_ids[512];
    size_t n_prompt = qi_bpe_encode_chatml(&g_b3_tok, sys ? sys : "", usr, prompt_ids, 512u);

    if (sys) (*env)->ReleaseStringUTFChars(env, systemPrompt, sys);
    (*env)->ReleaseStringUTFChars(env, userPrompt, usr);

    if (n_prompt == 0u || n_prompt + 4u >= g_b3_state.max_seq_len) {
        pthread_mutex_unlock(&g_b3_lock);
        return new_jstring_utf8(env, "", 0);
    }

    /* Batched multi-token prefill (8 tokens per weight read, LM head ONLY on last token!) */
    const float *prefill_logits = qi_b3_prefill_tokens(
        &g_b3_model, &g_b3_state, prompt_ids, n_prompt, 0u, 1, &g_b3_cancel);
    if (g_b3_cancel || !prefill_logits) {
        pthread_mutex_unlock(&g_b3_lock);
        return new_jstring_utf8(env, "", 0);
    }

    uint32_t recent[64];
    size_t n_recent = 0;
    uint32_t next_tok = qi_b3_sample_greedy_penalized(
        g_b3_state.logits, g_b3_model.hdr.vocab_size, recent, n_recent, 1.15f);

    char out_buf[4096];
    size_t out_len = 0;
    out_buf[0] = '\0';

    char sent_buf[512];
    size_t sent_len = 0;

    for (uint32_t gen = 0; gen < max_new && !g_b3_cancel; ++gen) {
        if (next_tok == g_b3_tok.eos_id ||
            (g_b3_tok.im_end_id > 0u && next_tok == g_b3_tok.im_end_id)) {
            break;
        }
        const char *piece = NULL;
        size_t plen = qi_bpe_decode_piece(&g_b3_tok, next_tok, &piece);
        if (plen > 0u && out_len + plen + 1u < sizeof(out_buf)) {
            memcpy(out_buf + out_len, piece, plen);
            out_len += plen;
            out_buf[out_len] = '\0';

            if (g_engine_obj && g_on_b3_delta_mid) {
                jstring jpartial = new_jstring_utf8(env, out_buf, out_len);
                if (jpartial) {
                    (*env)->CallVoidMethod(env, g_engine_obj, g_on_b3_delta_mid, jpartial);
                    (*env)->DeleteLocalRef(env, jpartial);
                }
            }

            /* Sentence-level QIAU real-time voice hook */
            if (sent_len + plen + 1u < sizeof(sent_buf)) {
                memcpy(sent_buf + sent_len, piece, plen);
                sent_len += plen;
                sent_buf[sent_len] = '\0';
                char last_c = sent_buf[sent_len - 1u];
                if (last_c == '.' || last_c == '!' || last_c == '?' || last_c == '\n') {
                    qi_audio_emit(sent_buf, sent_len, 0, 0, QI_AUDIO_FLAG_SENTENCE);
                    sent_len = 0;
                }
            }
        }

        if (n_recent < 64u) recent[n_recent++] = next_tok;
        else { memmove(recent, recent + 1, 63u * sizeof(uint32_t)); recent[63] = next_tok; }

        uint32_t pos = (uint32_t)(n_prompt + gen);
        if (pos + 1u >= g_b3_state.max_seq_len) break;
        (void)qi_b3_forward_token_opts(&g_b3_model, &g_b3_state, next_tok, pos, 1);
        next_tok = qi_b3_sample_greedy_penalized(
            g_b3_state.logits, g_b3_model.hdr.vocab_size, recent, n_recent, 1.15f);
    }

    if (sent_len > 0u && !g_b3_cancel) {
        qi_audio_emit(sent_buf, sent_len, 0, 0, QI_AUDIO_FLAG_SENTENCE | QI_AUDIO_FLAG_FINAL);
    }

    pthread_mutex_unlock(&g_b3_lock);
    return new_jstring_utf8(env, out_buf, out_len);
}

JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeClose(JNIEnv *env, jobject thiz) {
    (void)thiz;
    g_b3_cancel = 1;
    pthread_mutex_lock(&g_b3_lock);
    unload_base3_locked();
    pthread_mutex_unlock(&g_b3_lock);

    pthread_mutex_lock(&g_vault_lock);
    qi_audio_register_cb(NULL, NULL);
    if (g_vault) {
        qi_vault_close(g_vault);
        g_vault = NULL;
    }
    if (g_b3p_open) {
        qi_b3p_close(&g_b3p);
        g_b3p_open = 0;
    }
    if (g_engine_obj) {
        (*env)->DeleteGlobalRef(env, g_engine_obj);
        g_engine_obj = NULL;
    }
    pthread_mutex_unlock(&g_vault_lock);
}
