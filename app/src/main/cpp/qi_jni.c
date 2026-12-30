/*
 * QI — Queiroz Intelligence (Android JNI Bridge)
 * Bridges the real C11 QI core (Layer 0 opcode64, Layer 1 Transactional Flash Vault,
 * Zero-Copy QIAU Audio Hook, and Adaptive 1/8 RAM policy) to com.jrqsoft.qi.QiEngine.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <jni.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "qi_audio_hook.h"
#include "qi_prompt.h"
#include "qi_tdb.h"
#include "qi_vault.h"

static JavaVM         *g_jvm             = NULL;
static jobject         g_engine_obj      = NULL;
static jmethodID       g_on_audio_method = NULL;
static jclass          g_string_cls      = NULL;
static jmethodID       g_string_ctor     = NULL;
static jstring         g_utf8_name       = NULL;

static qi_l1_table_t   g_prompt_tbl;
static qi_vault_t     *g_vault           = NULL;
static pthread_mutex_t g_vault_lock      = PTHREAD_MUTEX_INITIALIZER;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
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
    /* Fallback to NUL-terminated NewStringUTF */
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
    int rc = qi_vault_open(dir, &g_prompt_tbl, 0, &g_vault);

    (*env)->ReleaseStringUTFChars(env, vaultDir, dir);

    /* 3. Registra hook de áudio zero-copy QIAU */
    qi_audio_register_cb(on_qiau_audio_cb, NULL);

    jboolean ok = (rc == 0 && g_vault != NULL) ? JNI_TRUE : JNI_FALSE;
    pthread_mutex_unlock(&g_vault_lock);
    return ok;
}

/*
 * Retorna: "ESTADO|RESPOSTA"
 *   1 = CERTA (HIT exato no Flash commitado)
 *   3 = QUARENTENA (Novo — colocado em staging aguardando aprovação do usuário)
 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeAsk(JNIEnv *env, jobject thiz, jstring prompt) {
    (void)thiz;

    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    if (!q) {
        return new_jstring_utf8(env, "3|Erro: prompt inválido.", 25);
    }
    size_t q_len = strlen(q);

    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault) {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        const char *err = "3|Erro: cofre Flash não inicializado.";
        return new_jstring_utf8(env, err, strlen(err));
    }

    /* Camada 0: Gera assinatura de 64 bits (seq_op64 + bag_op64 + word_ops) */
    qi_prompt_sig_t sig;
    qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)q, q_len, &sig);

    /* Camada 1: Busca O(1) exata (false = ignora quarentena pendente) */
    qi_learn_hit_t hit;
    memset(&hit, 0, sizeof(hit));
    int found = qi_vault_lookup_exact(g_vault, &sig, false, &hit);

    char *resp_copy = NULL;
    size_t resp_len = 0;
    int state_code = 3;
    uint32_t audio_flags = 0;

    if (found == 1 && hit.response != NULL) {
        state_code = 1;
        audio_flags = QI_AUDIO_FLAG_CACHE_HIT;
        resp_len = strlen(hit.response);
        resp_copy = (char *)malloc(resp_len + 1u);
        if (resp_copy) {
            memcpy(resp_copy, hit.response, resp_len + 1u);
        }
        qi_learn_hit_free(&hit);
    } else {
        if (found == 1) {
            qi_learn_hit_free(&hit);
        }

        /*
         * MISS no Flash:
         * Limpa qualquer staging anterior pendente e coloca a nova resposta
         * em quarentena (`staging.tdbl`) para o usuário decidir se grava!
         */
        qi_vault_discard(g_vault);

        const char *nova_resp =
            "Ainda não tenho essa resposta gravada no Flash. Toque em 'Ensinar' para me dizer o que responder da próxima vez.";
        uint32_t stage_pos = 0;
        qi_vault_stage(g_vault, QI_VERDICT_CERTA, 100, q, nova_resp, NULL, &stage_pos);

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

    /* Dispara áudio instantâneo via QIAU fora do mutex (sem risco de deadlock) */
    qi_audio_emit_sentences(resp_copy, resp_len, sig.seq_op64, audio_flags);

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
 * Versão rápida somente-consulta (sem falar nem sobrescrever staging se der MISS),
 * útil quando o Loyal 6GB local está ativo como Camada 2 antes do fallback offline.
 * Retorna "1|<us>|<resposta>" em HIT exato (e já dispara QIAU), ou "0|<us>|" em MISS.
 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeLookupOnly(JNIEnv *env, jobject thiz, jstring prompt) {
    (void)thiz;
    const char *q = (*env)->GetStringUTFChars(env, prompt, NULL);
    if (!q) return new_jstring_utf8(env, "0|0|", 4);
    size_t q_len = strlen(q);

    pthread_mutex_lock(&g_vault_lock);
    if (!g_vault) {
        pthread_mutex_unlock(&g_vault_lock);
        (*env)->ReleaseStringUTFChars(env, prompt, q);
        return new_jstring_utf8(env, "0|0|", 4);
    }

    uint64_t t0 = now_ns();
    qi_prompt_sig_t sig;
    qi_prompt_analyze(&g_prompt_tbl, (const uint8_t *)q, q_len, &sig);

    qi_learn_hit_t hit;
    memset(&hit, 0, sizeof(hit));
    int found = qi_vault_lookup_exact(g_vault, &sig, false, &hit);
    uint64_t elapsed_us = (now_ns() - t0) / 1000u;

    char *resp_copy = NULL;
    size_t resp_len = 0;
    if (found == 1 && hit.response != NULL) {
        resp_len = strlen(hit.response);
        resp_copy = (char *)malloc(resp_len + 1u);
        if (resp_copy) {
            memcpy(resp_copy, hit.response, resp_len + 1u);
        }
        qi_learn_hit_free(&hit);
    } else if (found == 1) {
        qi_learn_hit_free(&hit);
    }

    pthread_mutex_unlock(&g_vault_lock);
    (*env)->ReleaseStringUTFChars(env, prompt, q);

    char hdr[64];
    if (resp_copy) {
        qi_audio_emit_sentences(resp_copy, resp_len, sig.seq_op64, QI_AUDIO_FLAG_CACHE_HIT);
        int hlen = snprintf(hdr, sizeof(hdr), "1|%llu|", (unsigned long long)elapsed_us);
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

    int hlen = snprintf(hdr, sizeof(hdr), "0|%llu|", (unsigned long long)elapsed_us);
    return new_jstring_utf8(env, hdr, (size_t)hlen);
}

/* Coloca uma resposta gerada (ex.: Loyal 6GB) na quarentena staging.tdbl aguardando aprovação */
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

    pthread_mutex_lock(&g_vault_lock);
    int rc = -1;
    if (g_vault) {
        qi_vault_discard(g_vault);
        uint32_t pos = 0;
        rc = qi_vault_stage(g_vault, QI_VERDICT_CERTA, 100, q, a, NULL, &pos);
    }
    pthread_mutex_unlock(&g_vault_lock);

    (*env)->ReleaseStringUTFChars(env, prompt, q);
    (*env)->ReleaseStringUTFChars(env, answer, a);
    return (rc == 0) ? JNI_TRUE : JNI_FALSE;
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

/* Usuário tocou em "Sim, gravar" -> Promove da quarentena para o .tdbl definitivo + índice O(1) */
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
    pthread_mutex_unlock(&g_vault_lock);
    return (rc == 0 && committed > 0) ? JNI_TRUE : JNI_FALSE;
}

/* Usuário tocou em "Não gravar" -> Descarta o rascunho da quarentena */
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
    pthread_mutex_unlock(&g_vault_lock);
    return (rc == 0) ? JNI_TRUE : JNI_FALSE;
}

/* Permite ao usuário comum ensinar a resposta certa e já fazer commit no Flash */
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

    pthread_mutex_lock(&g_vault_lock);
    int rc = -1;
    uint32_t committed = 0;
    if (g_vault) {
        qi_vault_discard(g_vault);
        uint32_t pos = 0;
        rc = qi_vault_stage(g_vault, QI_VERDICT_CERTA, 100, q, a, NULL, &pos);
        if (rc == 0) {
            rc = qi_vault_commit(g_vault, &committed);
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

JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiEngine_nativeClose(JNIEnv *env, jobject thiz) {
    (void)thiz;
    pthread_mutex_lock(&g_vault_lock);
    qi_audio_register_cb(NULL, NULL);
    if (g_vault) {
        qi_vault_close(g_vault);
        g_vault = NULL;
    }
    if (g_engine_obj) {
        (*env)->DeleteGlobalRef(env, g_engine_obj);
        g_engine_obj = NULL;
    }
    pthread_mutex_unlock(&g_vault_lock);
}
