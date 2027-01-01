/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vision_api.c — Drop-in C ABI Implementation for Android (`libqi_b3_vision.so`)
 */

#include "qi_vision_api.h"
#include "qi_dit.h"
#include "qi_vae.h"
#include "qi_vae_model.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (atomic_load(&pb->ctx->cancelled)) return 1;
    if (pb->user_cb) return pb->user_cb(step, total, stage, pb->user_ctx);
    return 0;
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
            qi_vae_unpatchify(packed_latents + (size_t)f * frame_packed,
                              h->latent_channels, grid_h, grid_w, h->patch_size, chw_frame);
            if (ctx->has_vae) {
                rc = qi_vae_model_decode_rgba(&ctx->vae, chw_frame, H / 8u, W / 8u,
                                              0u, 0u, out_rgba + (size_t)f * frame_rgba_bytes);
            } else {
                rc = qi_vae_decode_latents_rgba(chw_frame, h->latent_channels, H / 8u, W / 8u,
                                                h->vae_scale, h->vae_shift,
                                                out_rgba + (size_t)f * frame_rgba_bytes);
            }
            if (rc != 0) break;
        }
    }
    double t_all1 = qi_now_ms();

    if (out_stats) {
        out_stats->width      = W;
        out_stats->height     = H;
        out_stats->n_frames   = F;
        out_stats->denoise_ms = denoise_ms;
        out_stats->vae_ms     = t_all1 - t_vae0;
        out_stats->total_ms   = t_all1 - t_all0;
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
