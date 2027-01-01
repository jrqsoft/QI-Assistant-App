/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vision_api.c — Drop-in C ABI Implementation for Android (`libqi_b3_vision.so`)
 */

#include "qi_vision_api.h"
#include "qi_dit.h"
#include "qi_qwen3_enc.h"
#include "qi_vae.h"
#include "qi_vae_model.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__) || defined(__ANDROID__)
#  include <malloc.h>
#endif

struct qi_vision_ctx {
    qi_dit_model_t model;
    qi_vae_model_t vae;
    int            has_vae;
    atomic_int     cancelled;
};

typedef struct {
    qi_vision_ctx_t      *ctx;
    qi_vision_progress_fn user_cb;
    void                 *user_ctx;
} progress_bridge_t;

static int progress_bridge_cb(uint32_t step, uint32_t total,
                              const char *stage, void *arg) {
    progress_bridge_t *pb = (progress_bridge_t *)arg;
    if (pb->ctx && atomic_load(&pb->ctx->cancelled)) return 1;
    if (pb->user_cb) return pb->user_cb(step, total, stage, pb->user_ctx);
    return 0;
}

void qi_vision_flush_buffers(void) {
    /* Tear down persistent worker threads & return freed pages back to the OS */
    qi_b3_pool_shutdown();
#if defined(__ANDROID__) && defined(M_PURGE)
    mallopt(M_PURGE, 0);
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
}

qi_vision_ctx_t *qi_vision_open_with_vae(const char *tdb3v_path, const char *tdb3vae_path) {
    if (!tdb3v_path) return NULL;
    qi_vision_ctx_t *ctx = (qi_vision_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    atomic_init(&ctx->cancelled, 0);
    if (qi_dit_open(tdb3v_path, &ctx->model) != 0) {
        free(ctx);
        return NULL;
    }
    if (tdb3vae_path && tdb3vae_path[0] != '\0') {
        if (qi_vae_model_open(tdb3vae_path, &ctx->vae) != 0) {
            qi_dit_close(&ctx->model);
            free(ctx);
            return NULL;
        }
        ctx->has_vae = 1;
    }
    return ctx;
}

qi_vision_ctx_t *qi_vision_open(const char *tdb3v_path) {
    return qi_vision_open_with_vae(tdb3v_path, NULL);
}

void qi_vision_close(qi_vision_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->has_vae) qi_vae_model_close(&ctx->vae);
    qi_dit_close(&ctx->model);
    free(ctx);
    qi_vision_flush_buffers();
}

const char *qi_vision_backend_info(void) {
    return qi_b3_simd_backend_name();
}

int qi_vision_describe_model(const qi_vision_ctx_t *ctx, char *buf, size_t cap) {
    if (!ctx || !buf || cap == 0u) return -1;
    const qi_dit_header_t *h = &ctx->model.hdr;
    const char *fmt_s = (h->b3_fmt == QI_B3_FMT_B3_9) ? "B3-9 (5.0 bpw)" : "B3-27 (7.0 bpw)";
    return snprintf(buf, cap,
                    "QI-Base3-Vision .tdb3v v%u | %s | D=%u M=%u H=%ux%u | "
                    "blocks=%uD+%uS | steps=%u | %.2f MiB | VAE=%s",
                    h->version, fmt_s, h->dim, h->mlp_dim, h->n_heads, h->head_dim,
                    h->n_double_blocks, h->n_single_blocks, h->default_steps,
                    (double)h->total_bytes / (1024.0 * 1024.0),
                    ctx->has_vae ? "AutoencoderKL(.tdb3vae)" : "FastPreview");
}

void qi_vision_cancel(qi_vision_ctx_t *ctx) {
    if (ctx) atomic_store(&ctx->cancelled, 1);
}

int qi_vision_generate_rgba(qi_vision_ctx_t *ctx,
                            const char *prompt,
                            const float *external_txt_emb,
                            uint32_t external_n_txt,
                            const qi_vision_request_t *req,
                            qi_vision_progress_fn progress_cb,
                            void *progress_ctx,
                            uint8_t *out_rgba,
                            qi_vision_stats_t *out_stats) {
    if (!ctx || !req || !out_rgba) return -1;
    atomic_store(&ctx->cancelled, 0);

    const qi_dit_header_t *h = &ctx->model.hdr;
    const uint32_t W = req->width;
    const uint32_t H = req->height;
    const uint32_t F = (req->n_frames > 0u) ? req->n_frames : 1u;
    if (W < 16u || H < 16u || (W % 16u) != 0u || (H % 16u) != 0u) return -2;

    uint32_t threads = req->n_threads;
    if (threads == 0u) {
        int ncpu = qi_bm_online_cpus();
        int res  = qi_bm_os_reserved_cpus(ncpu);
        threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
        if (threads > 8u) threads = 8u;
    }

    const uint32_t grid_h = (H / 8u) / h->patch_size;
    const uint32_t grid_w = (W / 8u) / h->patch_size;
    const uint32_t PD     = qi_dit_patch_dim(h);
    const size_t frame_packed = (size_t)grid_h * grid_w * PD;

    const float *txt_ptr = external_txt_emb;
    uint32_t n_txt = external_n_txt;
    float *own_txt = NULL;
    if (!txt_ptr || n_txt == 0u) {
        n_txt = 16u;
        own_txt = (float *)malloc((size_t)n_txt * h->text_dim * sizeof(float));
        if (!own_txt) return -3;
        qi_dit_encode_prompt_fallback(prompt ? prompt : "", n_txt, h->text_dim, own_txt);
        txt_ptr = own_txt;
    }

    float *packed_latents = (float *)malloc((size_t)F * frame_packed * sizeof(float));
    float *chw_frame      = (float *)malloc((size_t)h->latent_channels * (H / 8u) * (W / 8u) * sizeof(float));
    if (!packed_latents || !chw_frame) {
        free(own_txt); free(packed_latents); free(chw_frame);
        return -4;
    }

    progress_bridge_t pb = { ctx, progress_cb, progress_ctx };
    qi_dit_gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.width        = W;
    gp.height       = H;
    gp.n_frames     = F;
    gp.steps        = req->steps;
    gp.seed         = req->seed;
    gp.n_threads    = threads;
    gp.flash_stream = req->flash_stream;
    gp.progress_cb  = progress_bridge_cb;
    gp.progress_ctx = &pb;

    double t_all0 = qi_now_ms();
    double denoise_ms = 0.0;
    int rc = qi_dit_denoise(&ctx->model, txt_ptr, n_txt, &gp, packed_latents, &denoise_ms);

    double t_vae0 = qi_now_ms();
    if (rc == 0) {
        const size_t frame_rgba_bytes = (size_t)W * H * 4u;
        for (uint32_t f = 0; f < F; ++f) {
            if (ctx->has_vae) {
                qi_vae_model_denorm_unpatchify(&ctx->vae,
                                               packed_latents + (size_t)f * frame_packed,
                                               grid_h, grid_w, h->patch_size, chw_frame);
                rc = qi_vae_model_decode_rgba(&ctx->vae, chw_frame, H / 8u, W / 8u,
                                              0u, 0u, out_rgba + (size_t)f * frame_rgba_bytes);
            } else {
                qi_vae_unpatchify(packed_latents + (size_t)f * frame_packed,
                                  h->latent_channels, grid_h, grid_w, h->patch_size, chw_frame);
                rc = qi_vae_decode_latents_rgba(chw_frame, h->latent_channels, H / 8u, W / 8u,
                                                h->vae_scale, h->vae_shift,
                                                out_rgba + (size_t)f * frame_rgba_bytes);
            }
            if (rc != 0) break;
        }
    }
    double t_all1 = qi_now_ms();

    if (out_stats) {
        out_stats->width       = W;
        out_stats->height      = H;
        out_stats->n_frames    = F;
        out_stats->text_enc_ms = 0.0;
        out_stats->denoise_ms  = denoise_ms;
        out_stats->vae_ms      = t_all1 - t_vae0;
        out_stats->total_ms    = t_all1 - t_all0;
    }

    free(own_txt);
    free(packed_latents);
    free(chw_frame);
    return rc;
}

static int ends_with_ci(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    if (ls < lf) return 0;
    const char *p = s + ls - lf;
    for (size_t i = 0; i < lf; ++i) {
        char a = p[i], b = suf[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

int qi_vision_generate_to_file(qi_vision_ctx_t *ctx,
                               const char *prompt,
                               const qi_vision_request_t *req,
                               const char *output_path,
                               qi_vision_progress_fn progress_cb,
                               void *progress_ctx,
                               qi_vision_stats_t *out_stats) {
    if (!ctx || !req || !output_path) return -1;
    const uint32_t F = (req->n_frames > 0u) ? req->n_frames : 1u;
    const size_t frame_bytes = (size_t)req->width * req->height * 4u;
    uint8_t *rgba = (uint8_t *)malloc((size_t)F * frame_bytes);
    if (!rgba) return -2;

    int rc = qi_vision_generate_rgba(ctx, prompt, NULL, 0u, req,
                                     progress_cb, progress_ctx, rgba, out_stats);
    if (rc == 0) {
        if (F == 1u) {
            rc = ends_with_ci(output_path, ".ppm")
                 ? qi_write_ppm(output_path, rgba, req->width, req->height)
                 : qi_write_png(output_path, rgba, req->width, req->height);
        } else {
            /* Video clip: save numbered frames <output_path>_000.png .. */
            char fpath[512];
            for (uint32_t f = 0; f < F; ++f) {
                snprintf(fpath, sizeof(fpath), "%s_%03u.png", output_path, f);
                rc = qi_write_png(fpath, rgba + (size_t)f * frame_bytes, req->width, req->height);
                if (rc != 0) break;
            }
        }
    }
    free(rgba);
    return rc;
}

typedef struct {
    qi_vision_progress_fn user_cb;
    void                 *user_ctx;
} qwen3_prog_bridge_t;

static int qwen3_stage1_progress_bridge(uint32_t layer, uint32_t total_layers, void *arg) {
    qwen3_prog_bridge_t *qb = (qwen3_prog_bridge_t *)arg;
    if (!qb || !qb->user_cb) return 0;
    char stg[48];
    snprintf(stg, sizeof(stg), "stage1_qwen3_%u/%u", layer + 1u, total_layers);
    return qb->user_cb(layer, total_layers, stg, qb->user_ctx);
}

int qi_vision_generate_3stage_to_file(const char *tdb3t_path,
                                      const char *tdb3v_path,
                                      const char *tdb3vae_path,
                                      const char *prompt,
                                      const qi_vision_request_t *req,
                                      const char *output_path,
                                      qi_vision_progress_fn progress_cb,
                                      void *progress_ctx,
                                      qi_vision_stats_t *out_stats) {
    if (!tdb3v_path || !req || !output_path) return -1;
    const uint32_t W = req->width;
    const uint32_t H = req->height;
    const uint32_t F = (req->n_frames > 0u) ? req->n_frames : 1u;
    if (W < 16u || H < 16u || (W % 16u) != 0u || (H % 16u) != 0u) return -2;

    uint32_t threads = req->n_threads;
    if (threads == 0u) {
        int ncpu = qi_bm_online_cpus();
        int res  = qi_bm_os_reserved_cpus(ncpu);
        threads = (ncpu > res) ? (uint32_t)(ncpu - res) : 1u;
        if (threads > 8u) threads = 8u;
    }

    double t_all0 = qi_now_ms();
    double text_ms = 0.0, denoise_ms = 0.0, vae_ms = 0.0;

    /* ========================================================================
     * STAGE 1: Qwen3 `.tdb3t` Text Encoder -> `prompt_emb` -> FULL EVICT/UNMAP!
     * ======================================================================== */
    float   *prompt_emb  = NULL;
    uint32_t n_txt       = 0u;
    uint32_t enc_td      = 0u;
    int rc = 0;

    if (tdb3t_path && tdb3t_path[0] != '\0') {
        qwen3_prog_bridge_t qb = { progress_cb, progress_ctx };
        if (progress_cb && progress_cb(0u, 27u, "stage1_qwen3", progress_ctx) != 0) {
            qi_vision_flush_buffers();
            return -10;
        }
        rc = qi_qwen3_encode_oneshot_ex(tdb3t_path, prompt ? prompt : "",
                                        threads, req->flash_stream,
                                        progress_cb ? qwen3_stage1_progress_bridge : NULL, &qb,
                                        &prompt_emb, &n_txt, &enc_td, &text_ms);
        /* Flush Qwen3 allocator pages BEFORE mapping the 2.5 GB DiT! */
        qi_vision_flush_buffers();
        if (rc != 0) {
            free(prompt_emb);
            qi_vision_flush_buffers();
            return rc;
        }
    }

    /* ========================================================================
     * STAGE 2: FLUX.2 `.tdb3v` DiT Denoise -> `packed_latents` -> FULL EVICT/UNMAP!
     * ======================================================================== */
    qi_dit_model_t dit;
    rc = qi_dit_open(tdb3v_path, &dit);
    if (rc != 0) {
        free(prompt_emb);
        qi_vision_flush_buffers();
        return rc;
    }

    const qi_dit_header_t hdr = dit.hdr; /* Copy small header before closing DiT! */
    const uint32_t grid_h = (H / 8u) / hdr.patch_size;
    const uint32_t grid_w = (W / 8u) / hdr.patch_size;
    const uint32_t PD     = qi_dit_patch_dim(&hdr);
    const size_t   frame_packed = (size_t)grid_h * grid_w * PD;

    /* If no Qwen3 encoder (or text_dim mismatch), fall back cleanly */
    if (!prompt_emb || enc_td != hdr.text_dim) {
        free(prompt_emb);
        n_txt = 16u;
        prompt_emb = (float *)malloc((size_t)n_txt * hdr.text_dim * sizeof(float));
        if (!prompt_emb) {
            qi_dit_close(&dit);
            qi_vision_flush_buffers();
            return -3;
        }
        qi_dit_encode_prompt_fallback(prompt ? prompt : "", n_txt, hdr.text_dim, prompt_emb);
    }

    float *packed_latents = (float *)malloc((size_t)F * frame_packed * sizeof(float));
    if (!packed_latents) {
        free(prompt_emb);
        qi_dit_close(&dit);
        qi_vision_flush_buffers();
        return -4;
    }

    progress_bridge_t pb = { NULL, progress_cb, progress_ctx };
    qi_dit_gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.width        = W;
    gp.height       = H;
    gp.n_frames     = F;
    gp.steps        = req->steps;
    gp.seed         = req->seed;
    gp.n_threads    = threads;
    gp.flash_stream = req->flash_stream;
    gp.progress_cb  = progress_bridge_cb;
    gp.progress_ctx = &pb;

    rc = qi_dit_denoise(&dit, prompt_emb, n_txt, &gp, packed_latents, &denoise_ms);

    /* Zero-buffer-leak: free prompt_emb AND MADV_DONTNEED+munmap DiT BEFORE Stage 3! */
    free(prompt_emb);
    prompt_emb = NULL;
    qi_dit_close(&dit);
    qi_vision_flush_buffers();

    if (rc != 0) {
        free(packed_latents);
        qi_vision_flush_buffers();
        return rc;
    }

    /* ========================================================================
     * STAGE 3: AutoencoderKL `.tdb3vae` Decode -> PNG on Disk -> FULL EVICT/FLUSH!
     * ======================================================================== */
    double t_vae0 = qi_now_ms();
    if (progress_cb && progress_cb(2u, 3u, "stage3_vae", progress_ctx) != 0) {
        free(packed_latents);
        qi_vision_flush_buffers();
        return -10;
    }

    qi_vae_model_t vae;
    int has_vae = 0;
    if (tdb3vae_path && tdb3vae_path[0] != '\0') {
        if (qi_vae_model_open(tdb3vae_path, &vae) == 0) has_vae = 1;
    }

    const size_t frame_bytes = (size_t)W * H * 4u;
    float   *chw_frame = (float   *)malloc((size_t)hdr.latent_channels * (H / 8u) * (W / 8u) * sizeof(float));
    uint8_t *rgba      = (uint8_t *)malloc((size_t)F * frame_bytes);
    if (!chw_frame || !rgba) {
        if (has_vae) qi_vae_model_close(&vae);
        free(chw_frame);
        free(rgba);
        free(packed_latents);
        qi_vision_flush_buffers();
        return -5;
    }

    for (uint32_t f = 0; f < F; ++f) {
        if (has_vae) {
            qi_vae_model_denorm_unpatchify(&vae,
                                           packed_latents + (size_t)f * frame_packed,
                                           grid_h, grid_w, hdr.patch_size, chw_frame);
            rc = qi_vae_model_decode_rgba(&vae, chw_frame, H / 8u, W / 8u,
                                          0u, 0u, rgba + (size_t)f * frame_bytes);
        } else {
            qi_vae_unpatchify(packed_latents + (size_t)f * frame_packed,
                              hdr.latent_channels, grid_h, grid_w, hdr.patch_size, chw_frame);
            rc = qi_vae_decode_latents_rgba(chw_frame, hdr.latent_channels, H / 8u, W / 8u,
                                            hdr.vae_scale, hdr.vae_shift,
                                            rgba + (size_t)f * frame_bytes);
        }
        if (rc != 0) break;
    }

    /* Immediately free latents & unmap VAE before writing PNG */
    if (has_vae) qi_vae_model_close(&vae);
    free(chw_frame);
    free(packed_latents);

    if (rc == 0) {
        if (F == 1u) {
            rc = ends_with_ci(output_path, ".ppm")
                 ? qi_write_ppm(output_path, rgba, W, H)
                 : qi_write_png(output_path, rgba, W, H);
        } else {
            char fpath[512];
            for (uint32_t f = 0; f < F; ++f) {
                snprintf(fpath, sizeof(fpath), "%s_%03u.png", output_path, f);
                rc = qi_write_png(fpath, rgba + (size_t)f * frame_bytes, W, H);
                if (rc != 0) break;
            }
        }
    }

    free(rgba);
    /* Final guaranteed buffer flush: 0 threads, 0 mmaps, 0 retained heap pages! */
    qi_vision_flush_buffers();

    double t_all1 = qi_now_ms();
    vae_ms = t_all1 - t_vae0;
    if (out_stats) {
        out_stats->width       = W;
        out_stats->height      = H;
        out_stats->n_frames    = F;
        out_stats->text_enc_ms = text_ms;
        out_stats->denoise_ms  = denoise_ms;
        out_stats->vae_ms      = vae_ms;
        out_stats->total_ms    = t_all1 - t_all0;
    }
    return rc;
}
