// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_qimage.h — Qwen-Image's image diffusion transformer (diffusers QwenImageTransformer2DModel: 60 blocks of two
// streams, text and image rows with weights of their own and one joint self-attention; width 3072, 24 heads of 128), bf16 as the
// release runs it: each linear's fp32 sum and bias rounded to bf16, LayerNorm / RMSNorm / RoPE in fp32 then bf16, as the
// reference's bf16 ops. Internal to the engine (gen/qml_gen_image).
#ifndef QML_GEN_QIMAGE_H
#define QML_GEN_QIMAGE_H

#include "qml/qml_types.h"

#include <stdint.h>

#include <string>

struct qimage_model;   // opaque

//------------------------------------------------------------
//Func : qimage_open
//the transformer's weights on one device (40.9 GB bf16)
//  in: dir — the transformer folder (config.json names QwenImageTransformer2DModel); device; max_rows — the most image rows
//      (latent patches) of a call; out (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string qimage_open(const std::string & dir, int device, uint32_t max_rows, qimage_model ** out);

//------------------------------------------------------------
//Func : qimage_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
QML_API void qimage_close(qimage_model * m);

//------------------------------------------------------------
//Func : qimage_forward
//one transformer call: the velocity of the image rows
//  in: m; latents — [gh gw][64] (the packed 2 x 2 patches of the 16-channel latent, bf16 values as fp32); gh, gw — the patch
//      grid (image height / 16, width / 16); text — [n_text][3584] (the text encoder's rows, bf16 values as fp32); n_text
//      (1 .. 1024); t — the timestep as the pipeline passes it (sigma, 0 .. 1); out (out) — [gh gw][64]
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string qimage_forward(qimage_model * m, const float * latents, uint32_t gh, uint32_t gw, const float * text, uint32_t n_text, float t, float * out);

#endif // QML_GEN_QIMAGE_H
