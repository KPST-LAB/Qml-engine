// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen.h — image generation of a unified model whose language model draws the image itself.
//
// Kind flow_pixel (SenseNova U1.5, NEOChatModel with use_pixel_head): flow matching in pixel space. The prompt (and, with
// guidance, the empty prompt) fills KV slots on the language layers; each Euler step turns the current image into image rows
// (the generation vision part: 16 x 16 patches, GELU, 2D RoPE, 2 x 2 merge, plus the timestep and noise-scale embeddings),
// runs them as one pass on the model's generation layers (qml_exec_forward, qml_batch_seq_t.gen: the rows attend the prompt
// and each other both ways, their KV rows after the prompt are written and dropped), and turns the final-norm rows into the
// predicted clean image with the head (kind conv: pixel shuffle and 3 x 3 convolutions; kind mlp, SenseNova U1, not yet).
// All on the qml kernels (cuBLASLt GEMM plans of tensor and the kernels of this file); bf16 roundings where the
// reference (SGLang t2i_generate) rounds.
//
// Thread safety: one call at a time per qml_gen_t; the executor's thread (the call runs passes on it).
#ifndef QML_GEN_H
#define QML_GEN_H

#include "qml/qml_types.h"

#include <stddef.h>
#include <stdint.h>

struct qml_exec;

QML_EXTERN_C_BEGIN

typedef struct qml_gen qml_gen_t; // opaque

//------------------------------------------------------------
//Type : qml_gen_params_t — one image
//------------------------------------------------------------
typedef struct
{
    uint32_t      width, height;   // pixels, multiples of patch x merge (32 for SenseNova U1.5)
    uint32_t      steps;           // Euler steps (0: 50, the model's)
    float         cfg;             // guidance scale (0: 4.0); 1 or less: the prompt's branch alone (no empty-prompt slot)
    float         shift;           // timestep shift (0: 3.0)
    float         t_eps;           // smallest 1 - t of the velocity (0: 0.02)
    uint64_t      seed;            // starting noise of the engine's generator (splitmix64, Box-Muller)
    const float * noise;           // or this standard normal noise [3][height][width] (tests: the reference's), NULL: from seed
    float *       trace_v0;        // NULL, or (out) the velocity of step 0 after guidance [3][height][width] (tests)
} qml_gen_params_t;

//------------------------------------------------------------
//Type : qml_gen_times_t — where a call spent its time
//------------------------------------------------------------
typedef struct
{
    double prefix_ms;              // the prompt passes
    double rows_ms;                // image rows of every step (vision part, embeddings, copies)
    double pass_ms;                // the generation-layer passes of every step
    double head_ms;                // the head and the Euler updates of every step
} qml_gen_times_t;

//------------------------------------------------------------
//Func : qml_gen_create
//the generation parts of a model directory (config.json, the safetensors shards): kind flow_pixel with head conv
//  in: dir — model directory (the one the executor's model was opened from); device — CUDA device index; out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (not a model of a kind here), QML_ERR_FORMAT, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_gen_create(const char * dir, int device, qml_gen_t ** out);

//------------------------------------------------------------
//Func : qml_gen_destroy
//  in: g — or NULL
// out: none
//------------------------------------------------------------
void qml_gen_destroy(qml_gen_t * g);

//------------------------------------------------------------
//Func : qml_gen_image
//one image: the prompt tokens on slots[0] (and the empty prompt's on slots[1] with guidance) from row 0, then the Euler steps.
//The slots' rows up to the prompt length + (width / 32) (height / 32) (one image row per patch x merge block) are written;
//the caller owns the slots and drops or reuses them after
//  in: g; x — executor of the same model (its generation layers loaded); cond, n_cond — the prompt's tokens, ending with the
//      image start token; uncond, n_uncond — the empty prompt's (with guidance); slots — 2 KV slots (slots[1] unused without
//      guidance); p; rgb (out) — height x width x 3 bytes; times (out) — or NULL
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, QML_ERR_IO (a kernel or pass failed)
//------------------------------------------------------------
qml_status_t qml_gen_image(qml_gen_t * g, struct qml_exec * x, const int32_t * cond, uint32_t n_cond, const int32_t * uncond, uint32_t n_uncond,
                           const uint32_t slots[2], const qml_gen_params_t * p, uint8_t * rgb, qml_gen_times_t * times);

QML_EXTERN_C_END

#endif
