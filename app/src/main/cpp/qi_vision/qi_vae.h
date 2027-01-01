/*
 * QI-Base3-Vision (JRQ Soft)
 * qi_vae.h — Tiled AutoencoderKL VAE Decoder + Zero-Dependency PNG & PPM Writer
 *
 * Keeps the VAE decoder in FP32 (tiny ~160 MB weights, runs ONCE after denoising)
 * with overlapping tile decoding so even 1024x1024 images stay in low Android RAM.
 * Includes a self-contained PNG encoder (CRC32 + Adler32 + zlib stored deflate)
 * with ZERO external library dependencies (no libpng, no zlib, no stb!).
 */

#ifndef QI_VAE_H
#define QI_VAE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Generic AutoencoderKL Conv2d + GroupNorm + SiLU building blocks (FP32) */
void qi_vae_group_norm(const float *x, const float *gamma, const float *beta,
                       uint32_t C, uint32_t H, uint32_t W, uint32_t groups,
                       float eps, float *y);
void qi_vae_silu_inplace(float *x, size_t n);
void qi_vae_conv2d_3x3(const float *x, const float *w, const float *b,
                       uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                       float *y);
/* Native ARMv8.2-A FP16 NEON 3x3 Conv2D (4x16 HWC leaf, zero FP16->FP32 weight unpack).
 * Returns 1 if executed on native FP16 path, 0 if caller should use FP32 qi_vae_conv2d_3x3. */
int qi_vae_conv2d_3x3_fp16w(const float *x, const uint16_t *w16, const uint16_t *b16,
                            uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                            float *y);
void qi_vae_upsample_2x(const float *x, uint32_t C, uint32_t H, uint32_t W,
                        float *y);

/*
 * Unpack 2x2 patchified DiT latents `[grid_h * grid_w * (C * p * p)]` into
 * standard spatial CHW latents `[C, grid_h * p, grid_w * p]`.
 */
void qi_vae_unpatchify(const float *packed, uint32_t C, uint32_t grid_h,
                       uint32_t grid_w, uint32_t patch_size, float *chw_out);

/*
 * Fast Tiled Latent-to-RGB/RGBA Preview & Bilinear Spectral Decoder:
 * Decodes `[C, lat_h, lat_w]` spatial latents (8x spatial upsample -> `H x W`)
 * using overlapping tiles (tile=32, overlap=4) with seamless cosine feathering.
 * Used when a standalone .tdb3v DiT is run without an external AutoencoderKL weight pack.
 */
int qi_vae_decode_latents_rgba(const float *chw_latents,
                               uint32_t C, uint32_t lat_h, uint32_t lat_w,
                               float vae_scale, float vae_shift,
                               uint8_t *out_rgba /* [lat_h*8 * lat_w*8 * 4] */);

/* Zero-dependency image writers (PPM & valid RFC-2083 PNG!) */
int qi_write_ppm(const char *path, const uint8_t *rgba, uint32_t width, uint32_t height);
int qi_write_png(const char *path, const uint8_t *rgba, uint32_t width, uint32_t height);

#ifdef __cplusplus
}
#endif

#endif /* QI_VAE_H */
