/*
 * QI-Base3-Vision (JRQ Soft)
 * android/qi_vision_jni.c — Optional Standalone Android JNI Bridge
 *
 * Bridges `com.jrqsoft.qi.QiVisionModule` directly to the C11 Base-3 Vision core.
 * Built into its own `libqi_b3_vision.so` so QI-Assistant-App can choose at runtime
 * whether to load the Vision module or leave it completely unloaded (0 bytes RAM!).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <jni.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qi_convert.h"
#include "qi_dit.h"
#include "qi_qwen3_enc.h"
#include "qi_vae_model.h"
#include "qi_vision_api.h"
#include "qi_vision_module.h"

static volatile int g_cancel_3stage = 0;

typedef struct {
    JNIEnv   *env;
    jobject   cb_obj;
    jmethodID cb_mid;
} jni_prog_t;

static int jni_progress_bridge(uint32_t step, uint32_t total,
                               const char *stage, void *arg) {
    if (g_cancel_3stage) return 1;
    jni_prog_t *jp = (jni_prog_t *)arg;
    if (!jp || !jp->cb_obj || !jp->cb_mid) return 0;
    jstring jstage = (*jp->env)->NewStringUTF(jp->env, stage ? stage : "");
    jboolean cancel = (*jp->env)->CallBooleanMethod(jp->env, jp->cb_obj, jp->cb_mid,
                                                    (jint)step, (jint)total, jstage);
    (*jp->env)->DeleteLocalRef(jp->env, jstage);
    return cancel ? 1 : 0;
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeBackendInfo(JNIEnv *env, jclass cls) {
    (void)cls;
    return (*env)->NewStringUTF(env, qi_vision_backend_info());
}

JNIEXPORT jint JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeDetectIntent(JNIEnv *env, jclass cls, jstring jprompt) {
    (void)cls;
    if (!jprompt) return (jint)QI_VISION_INTENT_NONE;
    const char *p = (*env)->GetStringUTFChars(env, jprompt, NULL);
    qi_vision_intent_t intent = qi_vision_detect_intent(p, NULL, 0u);
    (*env)->ReleaseStringUTFChars(env, jprompt, p);
    return (jint)intent;
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeExtractPrompt(JNIEnv *env, jclass cls, jstring jprompt) {
    (void)cls;
    if (!jprompt) return (*env)->NewStringUTF(env, "");
    const char *p = (*env)->GetStringUTFChars(env, jprompt, NULL);
    char clean[1024] = {0};
    qi_vision_detect_intent(p, clean, sizeof(clean));
    (*env)->ReleaseStringUTFChars(env, jprompt, p);
    return (*env)->NewStringUTF(env, clean);
}

JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeCancel(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    g_cancel_3stage = 1;
}

JNIEXPORT void JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeFlushBuffers(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    qi_vision_flush_buffers();
}

/*
 * Strict Zero-Buffer-Leak 3-Stage Sequential Flash-as-RAM Generation:
 *   Stage 1: Qwen3 `.tdb3t` -> prompt_emb -> MADV_DONTNEED + munmap + flush
 *   Stage 2: FLUX.2 `.tdb3v` -> latents -> free(prompt_emb) + munmap + flush
 *   Stage 3: AutoencoderKL `.tdb3vae` -> PNG -> free(all) + munmap + flush!
 * Returns "0|<total_ms>|<denoise_ms>|<vae_ms>|<text_enc_ms>" on success.
 */
JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeGenerate3Stage(JNIEnv *env, jclass cls,
                                                        jstring jqwen_path,
                                                        jstring jdit_path,
                                                        jstring jvae_path,
                                                        jstring jprompt,
                                                        jstring jout_path,
                                                        jint width, jint height,
                                                        jint steps, jint n_frames,
                                                        jint n_threads, jlong seed,
                                                        jboolean flash_stream,
                                                        jobject progress_cb) {
    (void)cls;
    const char *qwen_path = jqwen_path ? (*env)->GetStringUTFChars(env, jqwen_path, NULL) : NULL;
    const char *dit_path  = jdit_path  ? (*env)->GetStringUTFChars(env, jdit_path, NULL)  : NULL;
    const char *vae_path  = jvae_path  ? (*env)->GetStringUTFChars(env, jvae_path, NULL)  : NULL;
    const char *prompt    = jprompt    ? (*env)->GetStringUTFChars(env, jprompt, NULL)    : "";
    const char *out_path  = jout_path  ? (*env)->GetStringUTFChars(env, jout_path, NULL)  : NULL;

    g_cancel_3stage = 0;

    jni_prog_t jp = { env, NULL, NULL };
    if (progress_cb) {
        jclass ccls = (*env)->GetObjectClass(env, progress_cb);
        jp.cb_obj = progress_cb;
        jp.cb_mid = (*env)->GetMethodID(env, ccls, "onProgress", "(IILjava/lang/String;)Z");
        (*env)->DeleteLocalRef(env, ccls);
    }

    qi_vision_request_t req;
    memset(&req, 0, sizeof(req));
    req.width        = (uint32_t)(width > 0 ? width : 256);
    req.height       = (uint32_t)(height > 0 ? height : 256);
    req.n_frames     = (uint32_t)(n_frames > 0 ? n_frames : 1);
    req.steps        = (uint32_t)(steps >= 0 ? steps : 0);
    req.n_threads    = (uint32_t)(n_threads >= 0 ? n_threads : 0);
    req.seed         = (uint64_t)seed;
    req.flash_stream = flash_stream ? 1 : 0;

    qi_vision_stats_t st;
    memset(&st, 0, sizeof(st));
    int rc = qi_vision_generate_3stage_to_file(
        (qwen_path && qwen_path[0]) ? qwen_path : NULL,
        dit_path,
        (vae_path && vae_path[0]) ? vae_path : NULL,
        prompt, &req, out_path,
        jp.cb_mid ? jni_progress_bridge : NULL,
        &jp, &st);

    char res[256];
    if (rc == 0) {
        snprintf(res, sizeof(res), "0|%.2f|%.2f|%.2f|%.2f",
                 st.total_ms, st.denoise_ms, st.vae_ms, st.text_enc_ms);
    } else if (rc == -10) {
        snprintf(res, sizeof(res), "-10|geração cancelada");
    } else if (rc == -2) {
        snprintf(res, sizeof(res), "-2|arquivo .tdb3v/.tdb3t não encontrado ou inválido");
    } else if (rc == -5 || rc == -6 || rc == -7) {
        snprintf(res, sizeof(res), "%d|formato/versão incompatível no arquivo Base-3", rc);
    } else if (rc == -3 || rc == -4 || rc == -8) {
        snprintf(res, sizeof(res), "%d|memória/mmap insuficiente (feche apps pesados)", rc);
    } else {
        snprintf(res, sizeof(res), "%d|falha na geração Base-3 Vision", rc);
    }

    if (qwen_path) (*env)->ReleaseStringUTFChars(env, jqwen_path, qwen_path);
    if (dit_path)  (*env)->ReleaseStringUTFChars(env, jdit_path, dit_path);
    if (vae_path)  (*env)->ReleaseStringUTFChars(env, jvae_path, vae_path);
    if (jprompt)   (*env)->ReleaseStringUTFChars(env, jprompt, prompt);
    if (out_path)  (*env)->ReleaseStringUTFChars(env, jout_path, out_path);
    return (*env)->NewStringUTF(env, res);
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeGenerateOneShot(JNIEnv *env, jclass cls,
                                                         jstring jdit_path,
                                                         jstring jvae_path,
                                                         jstring jprompt,
                                                         jstring jout_path,
                                                         jint width, jint height,
                                                         jint steps, jint n_frames,
                                                         jint n_threads, jlong seed,
                                                         jboolean flash_stream,
                                                         jobject progress_cb) {
    return Java_com_jrqsoft_qi_QiVisionModule_nativeGenerate3Stage(
        env, cls, NULL, jdit_path, jvae_path, jprompt, jout_path,
        width, height, steps, n_frames, n_threads, seed, flash_stream, progress_cb);
}

typedef struct {
    JNIEnv   *env;
    jobject   cb_obj;
    jmethodID cb_mid;
} jni_conv_prog_t;

static void jni_conv_progress_bridge(int percent, const char *stage, void *arg) {
    jni_conv_prog_t *jp = (jni_conv_prog_t *)arg;
    if (!jp || !jp->cb_obj || !jp->cb_mid) return;
    jstring jstage = (*jp->env)->NewStringUTF(jp->env, stage ? stage : "");
    (*jp->env)->CallVoidMethod(jp->env, jp->cb_obj, jp->cb_mid, (jint)percent, jstage);
    (*jp->env)->DeleteLocalRef(jp->env, jstage);
}

JNIEXPORT jint JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeConvertSafetensors(JNIEnv *env, jclass cls,
                                                            jstring jsrc, jstring jdst,
                                                            jboolean compact_b3_9) {
    (void)cls;
    const char *src = (*env)->GetStringUTFChars(env, jsrc, NULL);
    const char *dst = (*env)->GetStringUTFChars(env, jdst, NULL);
    int rc = qi_safetensors_to_tdb3v(src, dst,
                                     compact_b3_9 ? QI_B3_FMT_B3_9 : QI_B3_FMT_B3_27,
                                     NULL, NULL, NULL, NULL, 0u);
    (*env)->ReleaseStringUTFChars(env, jsrc, src);
    (*env)->ReleaseStringUTFChars(env, jdst, dst);
    qi_vision_flush_buffers();
    return (jint)rc;
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeConvertSafetensorsWithProgress(JNIEnv *env, jclass cls,
                                                                        jstring jsrc, jstring jdst,
                                                                        jboolean compact_b3_9,
                                                                        jobject progress_cb) {
    (void)cls;
    const char *src = (*env)->GetStringUTFChars(env, jsrc, NULL);
    const char *dst = (*env)->GetStringUTFChars(env, jdst, NULL);

    jni_conv_prog_t jp = { env, NULL, NULL };
    if (progress_cb) {
        jclass ccls = (*env)->GetObjectClass(env, progress_cb);
        jp.cb_obj = progress_cb;
        jp.cb_mid = (*env)->GetMethodID(env, ccls, "onConvertProgress", "(ILjava/lang/String;)V");
        (*env)->DeleteLocalRef(env, ccls);
    }

    char err[256] = {0};
    qi_conv_report_t rep;
    memset(&rep, 0, sizeof(rep));
    int rc = qi_safetensors_to_tdb3v(src, dst,
                                     compact_b3_9 ? QI_B3_FMT_B3_9 : QI_B3_FMT_B3_27,
                                     jp.cb_mid ? jni_conv_progress_bridge : NULL,
                                     &jp, &rep, err, sizeof(err));
    (*env)->ReleaseStringUTFChars(env, jsrc, src);
    (*env)->ReleaseStringUTFChars(env, jdst, dst);
    qi_vision_flush_buffers();

    char res[320];
    if (rc == 0) {
        snprintf(res, sizeof(res), "OK|tensors=%u|b3=%u|cos=%.4f",
                 rep.tensors_converted, rep.b3_matrices, rep.mean_b3_cosine);
    } else {
        snprintf(res, sizeof(res), "ERR(%d): %s", rc, err[0] ? err : "falha na conversão DiT");
    }
    return (*env)->NewStringUTF(env, res);
}

JNIEXPORT jint JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeConvertVaeSafetensors(JNIEnv *env, jclass cls,
                                                               jstring jsrc, jstring jdst) {
    (void)cls;
    const char *src = (*env)->GetStringUTFChars(env, jsrc, NULL);
    const char *dst = (*env)->GetStringUTFChars(env, jdst, NULL);
    int rc = qi_safetensors_to_tdb3vae(src, dst, NULL, 0u);
    (*env)->ReleaseStringUTFChars(env, jsrc, src);
    (*env)->ReleaseStringUTFChars(env, jdst, dst);
    qi_vision_flush_buffers();
    return (jint)rc;
}

JNIEXPORT jstring JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeConvertQwen3Shards(JNIEnv *env, jclass cls,
                                                            jobjectArray jshards,
                                                            jstring jtok_json,
                                                            jstring jdst,
                                                            jboolean compact_b3_9,
                                                            jobject progress_cb) {
    (void)cls;
    if (!jshards || !jdst) {
        return (*env)->NewStringUTF(env, "ERR(-1): argumentos inválidos");
    }
    jsize n = (*env)->GetArrayLength(env, jshards);
    if (n <= 0 || n > 16) {
        return (*env)->NewStringUTF(env, "ERR(-1): número de shards inválido");
    }

    jstring     jstrs[16];
    const char *cpaths[16];
    memset(jstrs, 0, sizeof(jstrs));
    memset(cpaths, 0, sizeof(cpaths));
    for (jsize i = 0; i < n; ++i) {
        jstrs[i] = (jstring)(*env)->GetObjectArrayElement(env, jshards, i);
        cpaths[i] = jstrs[i] ? (*env)->GetStringUTFChars(env, jstrs[i], NULL) : NULL;
    }

    const char *tok_path = jtok_json ? (*env)->GetStringUTFChars(env, jtok_json, NULL) : NULL;
    const char *dst_path = (*env)->GetStringUTFChars(env, jdst, NULL);

    jni_conv_prog_t jp = { env, NULL, NULL };
    if (progress_cb) {
        jclass ccls = (*env)->GetObjectClass(env, progress_cb);
        jp.cb_obj = progress_cb;
        jp.cb_mid = (*env)->GetMethodID(env, ccls, "onConvertProgress", "(ILjava/lang/String;)V");
        (*env)->DeleteLocalRef(env, ccls);
    }

    char err[256] = {0};
    int rc = qi_safetensors_to_tdb3t_multi(
        cpaths, (uint32_t)n,
        (tok_path && tok_path[0]) ? tok_path : NULL,
        dst_path,
        compact_b3_9 ? QI_B3_FMT_B3_9 : QI_B3_FMT_B3_27,
        0u, /* auto: 27 layers for FLUX.2 Qwen3-4B */
        jp.cb_mid ? jni_conv_progress_bridge : NULL,
        &jp, err, sizeof(err));

    for (jsize i = 0; i < n; ++i) {
        if (jstrs[i] && cpaths[i]) (*env)->ReleaseStringUTFChars(env, jstrs[i], cpaths[i]);
        if (jstrs[i]) (*env)->DeleteLocalRef(env, jstrs[i]);
    }
    if (tok_path) (*env)->ReleaseStringUTFChars(env, jtok_json, tok_path);
    (*env)->ReleaseStringUTFChars(env, jdst, dst_path);
    qi_vision_flush_buffers();

    char res[320];
    if (rc == 0) {
        snprintf(res, sizeof(res), "OK");
    } else {
        snprintf(res, sizeof(res), "ERR(%d): %s", rc, err[0] ? err : "falha na conversão Qwen3");
    }
    return (*env)->NewStringUTF(env, res);
}

JNIEXPORT jint JNICALL
Java_com_jrqsoft_qi_QiVisionModule_nativeCreatePreset(JNIEnv *env, jclass cls,
                                                      jstring jdst, jstring jpreset,
                                                      jboolean compact_b3_9, jlong seed) {
    (void)cls;
    const char *dst    = (*env)->GetStringUTFChars(env, jdst, NULL);
    const char *preset = (*env)->GetStringUTFChars(env, jpreset, NULL);
    int rc = qi_dit_create_preset(dst, preset,
                                  compact_b3_9 ? QI_B3_FMT_B3_9 : QI_B3_FMT_B3_27,
                                  (uint64_t)seed);
    (*env)->ReleaseStringUTFChars(env, jdst, dst);
    (*env)->ReleaseStringUTFChars(env, jpreset, preset);
    qi_vision_flush_buffers();
    return (jint)rc;
}

