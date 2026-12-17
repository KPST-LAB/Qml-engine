// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_image.h — a text-to-image model folder on one GPU: Qwen-Image (diffusers QwenImagePipeline: the transformer
// gen/qml_gen_qimage, the Qwen2.5-VL conditioner gen/qml_gen_text kind qwen25vl, the Wan2.1-layout VAE
// gen/qml_gen_vae), the pipeline's sampling (flow-match Euler with the exponential time shift by the picture's rows, true
// classifier-free guidance with the norm of the conditional prediction kept) and a PNG writer. Internal to the engine.
#ifndef QML_GEN_IMAGE_H
#define QML_GEN_IMAGE_H

#include "qml/qml_types.h"

#include <stdint.h>

#include <string>
#include <vector>

struct image_model;   // opaque

//------------------------------------------------------------
//Type : image_req_t — one picture
//------------------------------------------------------------
struct image_req_t
{
    std::string   prompt, negative = " ";      // the pipeline's negative of a request without one: a space
    uint32_t      width = 1024, height = 1024; // multiples of 16
    uint32_t      steps = 50;
    float         guidance = 4.0f;             // true classifier-free guidance scale (1 or less: one pass a step)
    uint64_t      seed = 0;
    const float * noise = nullptr;             // the initial rows [height / 16 x width / 16][64] instead of the seed's (checks)
};

//------------------------------------------------------------
//Func : image_open
//  in: dir — the model folder (model_index.json names QwenImagePipeline; text_encoder/ holds tokenizer.json); device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string image_open(const std::string & dir, int device, image_model ** out);

//------------------------------------------------------------
//Func : image_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
QML_API void image_close(image_model * m);

//------------------------------------------------------------
//Func : image_limits
//  in: m
// out: the largest side and the most rows (height / 16 x width / 16) of a request
//------------------------------------------------------------
QML_API void image_limits(const image_model * m, uint32_t * max_side, uint32_t * max_rows);

//------------------------------------------------------------
//Func : image_generate
//  in: m; r; rgb (out) — [height][width][3] bytes; latents (out, or NULL) — the final rows [height / 16 x width / 16][64];
//      secs (out, or NULL) — text, sampling, VAE seconds
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string image_generate(image_model * m, const image_req_t & r, std::vector<uint8_t> & rgb, std::vector<float> * latents, double secs[3]);

//------------------------------------------------------------
//Func : image_sigmas
//the pipeline's schedule: linspace(1, 1 / steps), the exponential time shift mu of the picture's rows (0.5 at 256 rows to 0.9 at
//8192), stretched to end at 0.02, then 0
//  in: steps; rows
// out: steps + 1 values
//------------------------------------------------------------
QML_API std::vector<float> image_sigmas(uint32_t steps, uint32_t rows);

//------------------------------------------------------------
//Func : png_encode
//a PNG file of 8-bit RGB (stored deflate blocks: no compression, no library)
//  in: rgb — [h][w][3]; w, h
// out: the file's bytes
//------------------------------------------------------------
QML_API std::string png_encode(const uint8_t * rgb, uint32_t w, uint32_t h);

#endif // QML_GEN_IMAGE_H
