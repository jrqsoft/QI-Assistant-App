/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vae_model.h — Real AutoencoderKL VAE Decoder (.tdb3vae Flash-as-RAM, FP16)
 *
 * Compatible with PyTorch Diffusers AutoencoderKL decoders:
 *  - FLUX.2 Klein 4B  (latent_channels = 32, base_ch = 128, ch_mult = [1,2,4,4], 8x)
 *  - Z-Image Turbo    (latent_channels = 16, base_ch = 128, ch_mult = [1,2,4,4], 8x)
 *  - FLUX.1 / SDXL    (latent_channels = 16 or 4, base_ch = 128, 8x)
 *
 * Design:
 *  - Separate 4 KB page-aligned `.tdb3vae` file stored in compact FP16 (~98 MiB for
 *    full FLUX.2 / Z-Image VAE), mapped via mmap() ONLY for the 1-shot decode stage.
 *  - Full ResNet + Mid Spatial Self-Attention + 3x Upsample2x (8x total) pipeline.
 *  - Seamless overlapping tiled decode (`tile_lat`, `overlap_lat`) keeps activation
 *    RAM bounded even for 1024x1024 output on 6 GB Android devices!
 */

#ifndef QI_VAE_MODEL_H
#define QI_VAE_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_TDB3VAE_MAGIC      "QIVAE01"
#define QI_TDB3VAE_VERSION    2u
#define QI_TDB3VAE_PAGE_ALIGN 4096u
#define QI_VAE_NUM_STAGES     4u
#define QI_VAE_RES_PER_STAGE  3u
#define QI_VAE_MAX_BN_CH      128u

typedef struct {
    char     magic[8];        /* "QIVAE01\0" */
    uint32_t version;         /* QI_TDB3VAE_VERSION (2) */
    uint32_t latent_channels; /* 32 (FLUX.2), 16 (Z-Image/FLUX.1), 4 (SDXL/SD1.5) */
    uint32_t base_ch;         /* 128 standard (16 for tiny test preset) */
    uint32_t ch_mult[4];      /* {1, 2, 4, 4} -> decoder stages: [4, 4, 2, 1] * base_ch */
    uint32_t norm_groups;     /* 32 standard (4 for tiny test preset) */
    uint32_t has_post_quant;  /* 1 if 1x1 post_quant_conv is present */
    uint32_t has_bn;          /* 1 = FLUX.2 BatchNorm2d latent denorm, 0 = scalar scale/shift */
    float    scaling_factor;  /* Z-Image/FLUX.1 scalar scale (0 when has_bn == 1) */
    float    shift_factor;    /* Z-Image/FLUX.1 scalar shift (0 when has_bn == 1) */
    float    norm_eps;        /* GroupNorm epsilon (1e-6) */
    float    bn_eps;          /* FLUX.2 BatchNorm epsilon (1e-4) */
    uint64_t data_offset;     /* 4096 */
    uint64_t total_bytes;     /* Total 4 KB-aligned file size */
    float    bn_mean[QI_VAE_MAX_BN_CH]; /* FLUX.2 bn.running_mean [128] (fits in 4 KB header!) */
    float    bn_var[QI_VAE_MAX_BN_CH];  /* FLUX.2 bn.running_var  [128] */
} qi_vae_header_t;

/* ResNet block weights stored in FP16 on disk inside mmap */
typedef struct {
    const uint16_t *norm1_w, *norm1_b; /* [Cin] */
    const uint16_t *conv1_w, *conv1_b; /* [Cout x Cin x 3 x 3], [Cout] */
    const uint16_t *norm2_w, *norm2_b; /* [Cout] */
    const uint16_t *conv2_w, *conv2_b; /* [Cout x Cout x 3 x 3], [Cout] */
    const uint16_t *short_w, *short_b; /* optional 1x1 [Cout x Cin], [Cout] when Cin != Cout */
    uint32_t        cin;
    uint32_t        cout;
} qi_vae_resnet_t;

/* Mid-block spatial self-attention weights (FP16) */
typedef struct {
    const uint16_t *norm_w, *norm_b;   /* [C] */
    const uint16_t *to_q_w, *to_q_b;   /* [C x C], [C] */
    const uint16_t *to_k_w, *to_k_b;   /* [C x C], [C] */
    const uint16_t *to_v_w, *to_v_b;   /* [C x C], [C] */
    const uint16_t *proj_w, *proj_b;   /* [C x C], [C] */
    uint32_t        ch;
} qi_vae_attn_t;

/* One upsampling stage (3 ResNets + optional 2x nearest upsample + 3x3 conv) */
typedef struct {
    qi_vae_resnet_t res[QI_VAE_RES_PER_STAGE];
    int             has_upsample;
    const uint16_t *up_conv_w, *up_conv_b; /* [Cout x Cout x 3 x 3], [Cout] */
} qi_vae_up_stage_t;

typedef struct {
    qi_vae_header_t   hdr;
    int               fd;
    void             *mmap_base;
    size_t            mmap_size;

    const uint16_t   *post_q_w, *post_q_b;     /* optional [L x L], [L] */
    const uint16_t   *conv_in_w, *conv_in_b;   /* [C_top x L x 3 x 3], [C_top] */
    qi_vae_resnet_t   mid_res0;
    qi_vae_attn_t     mid_attn;
    qi_vae_resnet_t   mid_res1;
    qi_vae_up_stage_t up[QI_VAE_NUM_STAGES];
    const uint16_t   *norm_out_w, *norm_out_b; /* [base_ch] */
    const uint16_t   *conv_out_w, *conv_out_b; /* [3 x base_ch x 3 x 3], [3] */
} qi_vae_model_t;

/* Open / close .tdb3vae Flash-as-RAM VAE decoder */
int  qi_vae_model_open(const char *path, qi_vae_model_t *out_vae);
void qi_vae_model_close(qi_vae_model_t *vae);

/* Create preset .tdb3vae on disk ("tiny" | "flux2" | "zimage") */
int qi_vae_model_create_preset(const char *path, const char *preset, uint64_t seed);

/*
 * Prepare packed DiT latents `[grid_h * grid_w, latent_ch * patch_size^2]` for VAE decode:
 *  - If `vae->hdr.has_bn == 1` (FLUX.2): applies exact BatchNorm2d denormalization
 *    `z = z * sqrt(bn_var[k] + bn_eps) + bn_mean[k]` in 128-ch patch space, then unpatchifies.
 *  - Otherwise (Z-Image / FLUX.1): unpatchifies directly (scalar scale/shift runs in decode).
 */
void qi_vae_model_denorm_unpatchify(const qi_vae_model_t *vae,
                                    const float *packed_latents,
                                    uint32_t grid_h, uint32_t grid_w,
                                    uint32_t patch_size,
                                    float *chw_out);

/*
 * Decode spatial CHW latents `[latent_ch, lat_h, lat_w]` -> `[lat_h*8, lat_w*8, 4]` RGBA
 * using exact AutoencoderKL decoder (untiled for small grids, or seamless overlapping tiles).
 * Set `tile_lat == 0` for automatic mobile-safe tiling (default 32 latents = 256px, overlap 4).
 */
int qi_vae_model_decode_rgba(const qi_vae_model_t *vae,
                             const float *chw_latents,
                             uint32_t lat_h, uint32_t lat_w,
                             uint32_t tile_lat, uint32_t overlap_lat,
                             uint8_t *out_rgba);

/*
 * Convert a PyTorch Diffusers AutoencoderKL `.safetensors` (F32/F16/BF16)
 * directly into a 4 KB-aligned FP16 `.tdb3vae` file.
 */
int qi_safetensors_to_tdb3vae(const char *safetensors_path,
                              const char *tdb3vae_path,
                              char *err_buf,
                              size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* QI_VAE_MODEL_H */
