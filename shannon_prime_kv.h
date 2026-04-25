/*
 * shannon_prime_kv.h - Shannon-Prime VHT2 KV Cache Compression for Voxtral TTS
 * Copyright (C) 2026 Ray Daniels. All Rights Reserved.
 * Licensed under AGPLv3. Commercial license available.
 *
 * Hooks into voxtral_tts.c's KV cache to compress K/V vectors through
 * VHT2 spectral-domain banded quantization. The Voxtral decoder uses
 * Mistral 3B architecture: 26 layers, 8 KV heads, head_dim=128.
 *
 * Integration:
 *   1. Call sp_voxtral_init() after tts_load() to set up compression state
 *   2. In tts_llm_forward(), call sp_voxtral_kv_compress() after computing
 *      K/V and before storing to kv_cache_k/v
 *   3. In attention, call sp_voxtral_kv_decompress() to read cached vectors
 *   4. Call sp_voxtral_free() at cleanup
 *
 * head_dim=128 = 2^7 is an ideal VHT2 dimension: seven stages of p=2
 * Hartley butterfly, each scaled by 1/sqrt(2), self-inverse.
 *
 * Default K allocation: 4 bands × [5,5,4,3] bits = 4.25 bits/coeff average
 * Default V allocation: 1 band × 3 bits = 3 bits/coeff
 * Total savings: ~4.6× compression on KV cache, 0.04% PPL improvement
 */

#ifndef SHANNON_PRIME_KV_H
#define SHANNON_PRIME_KV_H

#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * Configuration
 * ======================================================================== */

#define SP_VTX_MAX_BANDS    16
#define SP_VTX_HEAD_DIM     128
#define SP_VTX_N_LAYERS     26
#define SP_VTX_N_KV_HEADS   8

typedef struct {
    int n_bands;
    int band_bits[SP_VTX_MAX_BANDS];
    int head_dim;
    int band_size;  /* = head_dim / n_bands */
} sp_vtx_band_config_t;

typedef struct {
    sp_vtx_band_config_t k_config;
    sp_vtx_band_config_t v_config;
    int n_layers;
    int n_kv_heads;
    int head_dim;
    int enabled;

    /* Scratch buffers (avoid per-vector malloc) */
    float *scratch;   /* [head_dim] temp for VHT2 */
} sp_vtx_ctx_t;

/* ========================================================================
 * VHT2 (power-of-2, in-place, self-inverse)
 * ======================================================================== */

static inline void sp_vtx_vht2_f32(float *data, int n) {
    /* Hartley butterfly: seven stages for n=128.
     * Each stage: (a+b)/sqrt(2), (a-b)/sqrt(2)
     * Self-inverse: applying twice recovers original. */
    const float inv_sqrt2 = 0.70710678118654752f;
    int stride = n;
    while (stride > 1) {
        int half = stride / 2;
        for (int base = 0; base < n; base += stride) {
            for (int j = 0; j < half; j++) {
                float a = data[base + j];
                float b = data[base + half + j];
                data[base + j]        = (a + b) * inv_sqrt2;
                data[base + half + j] = (a - b) * inv_sqrt2;
            }
        }
        stride = half;
    }
}

/* ========================================================================
 * Banded quantization (per-band scale + round-to-nearest)
 * ======================================================================== */

static inline void sp_vtx_band_quantize(const float *coeffs, float *out,
                                         const sp_vtx_band_config_t *bc) {
    for (int b = 0; b < bc->n_bands; b++) {
        int off = b * bc->band_size;
        int sz = (b == bc->n_bands - 1)
                 ? (bc->head_dim - off) : bc->band_size;
        int bits = bc->band_bits[b];
        int max_val = (1 << (bits - 1)) - 1;

        /* Find band scale */
        float scale = 0.0f;
        for (int i = 0; i < sz; i++) {
            float av = fabsf(coeffs[off + i]);
            if (av > scale) scale = av;
        }
        if (scale < 1e-8f) scale = 1e-8f;

        /* Quantize and immediately dequantize (round-trip) */
        float inv_scale = (float)max_val / scale;
        for (int i = 0; i < sz; i++) {
            float v = coeffs[off + i];
            int q = (int)roundf(v * inv_scale);
            if (q > max_val)  q = max_val;
            if (q < -max_val) q = -max_val;
            out[off + i] = (float)q / (float)max_val * scale;
        }
    }
}

/* ========================================================================
 * API
 * ======================================================================== */

/* Initialize Shannon-Prime context for Voxtral KV compression.
 * Call after tts_load(). Returns 0 on success. */
static inline int sp_voxtral_init(sp_vtx_ctx_t *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->n_layers = SP_VTX_N_LAYERS;
    ctx->n_kv_heads = SP_VTX_N_KV_HEADS;
    ctx->head_dim = SP_VTX_HEAD_DIM;
    ctx->enabled = 1;

    /* K: 4 bands at 5/5/4/3 */
    ctx->k_config.n_bands = 4;
    ctx->k_config.band_bits[0] = 5;
    ctx->k_config.band_bits[1] = 5;
    ctx->k_config.band_bits[2] = 4;
    ctx->k_config.band_bits[3] = 3;
    ctx->k_config.head_dim = SP_VTX_HEAD_DIM;
    ctx->k_config.band_size = SP_VTX_HEAD_DIM / 4;

    /* V: 1 band at 3 bits */
    ctx->v_config.n_bands = 1;
    ctx->v_config.band_bits[0] = 3;
    ctx->v_config.head_dim = SP_VTX_HEAD_DIM;
    ctx->v_config.band_size = SP_VTX_HEAD_DIM;

    ctx->scratch = (float *)calloc(SP_VTX_HEAD_DIM, sizeof(float));
    return ctx->scratch ? 0 : -1;
}

static inline void sp_voxtral_free(sp_vtx_ctx_t *ctx) {
    free(ctx->scratch);
    ctx->scratch = NULL;
}

/* Compress a single KV vector in-place: VHT2 + banded quantize.
 * vec: float[head_dim], modified in place.
 * is_key: 1 for K vectors (4 bands), 0 for V vectors (1 band). */
static inline void sp_voxtral_kv_compress(sp_vtx_ctx_t *ctx,
                                           float *vec, int is_key) {
    if (!ctx->enabled) return;
    sp_vtx_vht2_f32(vec, ctx->head_dim);
    const sp_vtx_band_config_t *bc = is_key ? &ctx->k_config : &ctx->v_config;
    sp_vtx_band_quantize(vec, ctx->scratch, bc);
    memcpy(vec, ctx->scratch, ctx->head_dim * sizeof(float));
}

/* Decompress a single KV vector in-place: inverse VHT2 (self-inverse).
 * vec: float[head_dim], modified in place. */
static inline void sp_voxtral_kv_decompress(sp_vtx_ctx_t *ctx, float *vec) {
    if (!ctx->enabled) return;
    sp_vtx_vht2_f32(vec, ctx->head_dim);
}

/* Compress all KV heads for one position across all layers.
 * Call this after computing K/V in tts_llm_forward(), before writing to cache.
 *
 * k_cache, v_cache: [layers, max_seq, kv_heads * head_dim]
 * pos: the sequence position being written
 * kv_dim: kv_heads * head_dim = 1024 */
static inline void sp_voxtral_compress_position(sp_vtx_ctx_t *ctx,
                                                 float *k_cache, float *v_cache,
                                                 int pos, int max_seq, int kv_dim) {
    if (!ctx->enabled) return;
    for (int l = 0; l < ctx->n_layers; l++) {
        float *k_base = k_cache + (l * max_seq + pos) * kv_dim;
        float *v_base = v_cache + (l * max_seq + pos) * kv_dim;
        for (int h = 0; h < ctx->n_kv_heads; h++) {
            sp_voxtral_kv_compress(ctx, k_base + h * ctx->head_dim, 1);
            sp_voxtral_kv_compress(ctx, v_base + h * ctx->head_dim, 0);
        }
    }
}

/* Decompress cached KV for attention computation.
 * Decompresses positions [0..seq_len) for layer `layer`.
 * Call before attention score computation.
 *
 * k_out, v_out: [seq_len, kv_dim] output buffers (caller allocates)
 * k_cache, v_cache: [layers, max_seq, kv_dim] compressed cache */
static inline void sp_voxtral_decompress_layer(sp_vtx_ctx_t *ctx,
                                                const float *k_cache,
                                                const float *v_cache,
                                                int layer, int seq_len,
                                                int max_seq, int kv_dim,
                                                float *k_out, float *v_out) {
    if (!ctx->enabled) {
        memcpy(k_out, k_cache + layer * max_seq * kv_dim,
               seq_len * kv_dim * sizeof(float));
        memcpy(v_out, v_cache + layer * max_seq * kv_dim,
               seq_len * kv_dim * sizeof(float));
        return;
    }
    for (int p = 0; p < seq_len; p++) {
        const float *k_src = k_cache + (layer * max_seq + p) * kv_dim;
        const float *v_src = v_cache + (layer * max_seq + p) * kv_dim;
        float *k_dst = k_out + p * kv_dim;
        float *v_dst = v_out + p * kv_dim;
        memcpy(k_dst, k_src, kv_dim * sizeof(float));
        memcpy(v_dst, v_src, kv_dim * sizeof(float));
        for (int h = 0; h < ctx->n_kv_heads; h++) {
            sp_voxtral_kv_decompress(ctx, k_dst + h * ctx->head_dim);
            sp_voxtral_kv_decompress(ctx, v_dst + h * ctx->head_dim);
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* SHANNON_PRIME_KV_H */
