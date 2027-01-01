/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vision_module.c — Optional Runtime-Loadable Vision Module & Intent Router
 */

#include "qi_vision_module.h"
#include <ctype.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

/* ASCII + PT-BR UTF-8 lowercase/accent-folding normalizer into stack buffer */
static void fold_ptbr_ascii(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    size_t n = 0u;
    const unsigned char *p = (const unsigned char *)src;
    while (p && *p && n + 1u < cap) {
        if (p[0] == 0xC3u && p[1] != 0u) {
            unsigned char b = p[1];
            char rep = ' ';
            /* a: à á â ã ä (0x80..0x84, 0xA0..0xA4) */
            if ((b >= 0x80u && b <= 0x85u) || (b >= 0xA0u && b <= 0xA5u)) rep = 'a';
            /* c: ç Ç (0x87, 0xA7) */
            else if (b == 0x87u || b == 0xA7u) rep = 'c';
            /* e: è é ê ë (0x88..0x8B, 0xA8..0xAB) */
            else if ((b >= 0x88u && b <= 0x8Bu) || (b >= 0xA8u && b <= 0xABu)) rep = 'e';
            /* i: ì í î ï (0x8C..0x8F, 0xAC..0xAF) */
            else if ((b >= 0x8Cu && b <= 0x8Fu) || (b >= 0xACu && b <= 0xAFu)) rep = 'i';
            /* o: ò ó ô õ ö (0x92..0x96, 0xB2..0xB6) */
            else if ((b >= 0x92u && b <= 0x96u) || (b >= 0xB2u && b <= 0xB6u)) rep = 'o';
            /* u: ù ú û ü (0x99..0x9C, 0xB9..0xBC) */
            else if ((b >= 0x99u && b <= 0x9Cu) || (b >= 0xB9u && b <= 0xBCu)) rep = 'u';
            dst[n++] = rep;
            p += 2;
        } else {
            dst[n++] = (char)tolower((int)p[0]);
            p += 1;
        }
    }
    dst[n] = '\0';
}

static const char *match_prefix_phrase(const char *folded, const char *const *phrases, size_t n_phrases) {
    for (size_t i = 0; i < n_phrases; ++i) {
        const char *hit = strstr(folded, phrases[i]);
        if (hit) {
            const char *after = hit + strlen(phrases[i]);
            while (*after == ' ' || *after == ':' || *after == ',' || *after == '-') after++;
            /* Strip optional PT-BR/EN connectors ("de ", "do ", "da ", "um ", "uma ", "of ", "a ") */
            static const char *const conn[] = { "de ", "do ", "da ", "of ", "for " };
            for (size_t c = 0; c < sizeof(conn) / sizeof(conn[0]); ++c) {
                if (strncmp(after, conn[c], strlen(conn[c])) == 0) {
                    after += strlen(conn[c]);
                    break;
                }
            }
            return after;
        }
    }
    return NULL;
}

static void copy_trimmed_prompt(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    if (!src) { dst[0] = '\0'; return; }
    while (*src == ' ' || *src == '\t' || *src == '"' || *src == '\'') src++;
    size_t len = strlen(src);
    while (len > 0u && (src[len - 1u] == ' ' || src[len - 1u] == '\t' ||
                        src[len - 1u] == '"' || src[len - 1u] == '\'')) {
        len--;
    }
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

qi_vision_intent_t qi_vision_detect_intent(const char *utf8_prompt,
                                           char *clean_prompt,
                                           size_t clean_cap) {
    if (clean_prompt && clean_cap > 0u) clean_prompt[0] = '\0';
    if (!utf8_prompt || utf8_prompt[0] == '\0') return QI_VISION_INTENT_NONE;

    char folded[1024];
    fold_ptbr_ascii(utf8_prompt, folded, sizeof(folded));

    /* Video trigger phrases (checked BEFORE image so "video" wins over generic "cria") */
    static const char *const video_triggers[] = {
        "gera um video", "gerar um video", "gere um video", "gera video", "gerar video",
        "cria um video", "criar um video", "crie um video", "faz um video", "fazer um video",
        "gera uma animacao", "cria uma animacao", "generate a video", "generate video",
        "create a video", "make a video", "/video"
    };

    const char *after = match_prefix_phrase(folded, video_triggers,
                                            sizeof(video_triggers) / sizeof(video_triggers[0]));
    if (after) {
        if (clean_prompt && clean_cap > 0u) {
            copy_trimmed_prompt((*after != '\0') ? after : utf8_prompt, clean_prompt, clean_cap);
        }
        return QI_VISION_INTENT_VIDEO;
    }

    /* Image trigger phrases (PT-BR & EN) */
    static const char *const image_triggers[] = {
        "gera uma imagem", "gerar uma imagem", "gere uma imagem", "gera imagem", "gerar imagem",
        "cria uma imagem", "criar uma imagem", "crie uma imagem", "cria imagem",
        "faz uma imagem",  "fazer uma imagem", "gera uma foto",   "cria uma foto",
        "desenha para mim", "desenha pra mim", "desenha um", "desenha uma", "desenhe um", "desenhe uma",
        "pinta um", "pinta uma", "ilustra um", "ilustra uma",
        "generate an image", "generate image", "create an image", "create image",
        "draw a ", "draw an ", "render an image", "/image", "/img"
    };

    after = match_prefix_phrase(folded, image_triggers,
                                sizeof(image_triggers) / sizeof(image_triggers[0]));
    if (after) {
        if (clean_prompt && clean_cap > 0u) {
            copy_trimmed_prompt((*after != '\0') ? after : utf8_prompt, clean_prompt, clean_cap);
        }
        return QI_VISION_INTENT_IMAGE;
    }

    return QI_VISION_INTENT_NONE;
}

int qi_vision_run_oneshot(const char *tdb3v_path,
                          const char *tdb3vae_path,
                          const char *prompt,
                          const qi_vision_request_t *req,
                          const char *output_path,
                          qi_vision_progress_fn progress_cb,
                          void *progress_ctx,
                          qi_vision_stats_t *out_stats) {
    return qi_vision_generate_3stage_to_file(NULL, tdb3v_path, tdb3vae_path,
                                             prompt, req, output_path,
                                             progress_cb, progress_ctx, out_stats);
}

int qi_vision_run_oneshot_3stage(const char *tdb3t_path,
                                 const char *tdb3v_path,
                                 const char *tdb3vae_path,
                                 const char *prompt,
                                 const qi_vision_request_t *req,
                                 const char *output_path,
                                 qi_vision_progress_fn progress_cb,
                                 void *progress_ctx,
                                 qi_vision_stats_t *out_stats) {
    return qi_vision_generate_3stage_to_file(tdb3t_path, tdb3v_path, tdb3vae_path,
                                             prompt, req, output_path,
                                             progress_cb, progress_ctx, out_stats);
}

int qi_vision_dynmod_load(const char *so_path, qi_vision_dynmod_t *out_mod) {
    if (!so_path || !out_mod) return -1;
    memset(out_mod, 0, sizeof(*out_mod));

    void *h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return -2;

    out_mod->dl_handle        = h;
    *(void **)(&out_mod->open_with_vae)      = dlsym(h, "qi_vision_open_with_vae");
    *(void **)(&out_mod->close_fn)           = dlsym(h, "qi_vision_close");
    *(void **)(&out_mod->backend_info)       = dlsym(h, "qi_vision_backend_info");
    *(void **)(&out_mod->describe_model)     = dlsym(h, "qi_vision_describe_model");
    *(void **)(&out_mod->cancel_fn)          = dlsym(h, "qi_vision_cancel");
    *(void **)(&out_mod->generate_to_file)   = dlsym(h, "qi_vision_generate_to_file");
    *(void **)(&out_mod->detect_intent)      = dlsym(h, "qi_vision_detect_intent");
    *(void **)(&out_mod->run_oneshot)        = dlsym(h, "qi_vision_run_oneshot");
    *(void **)(&out_mod->run_oneshot_3stage) = dlsym(h, "qi_vision_run_oneshot_3stage");
    *(void **)(&out_mod->flush_buffers)      = dlsym(h, "qi_vision_flush_buffers");

    if (!out_mod->open_with_vae || !out_mod->close_fn || !out_mod->generate_to_file ||
        !out_mod->detect_intent || !out_mod->run_oneshot || !out_mod->run_oneshot_3stage) {
        dlclose(h);
        memset(out_mod, 0, sizeof(*out_mod));
        return -3;
    }
    return 0;
}

void qi_vision_dynmod_unload(qi_vision_dynmod_t *mod) {
    if (!mod) return;
    if (mod->flush_buffers) mod->flush_buffers();
    if (mod->dl_handle) dlclose(mod->dl_handle);
    memset(mod, 0, sizeof(*mod));
}
