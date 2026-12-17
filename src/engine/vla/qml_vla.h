// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/vla/qml_vla.h — the vision part and the action head of a VLA (vision-language-action) model.
//
// OpenVLA (Prismatic dinosiglip-vit-so-224px + Llama 2): an image becomes the 256 rows the language model takes after BOS,
// on the qml kernels only (tensor/qml_tensor_encoder.cu with f16 GEMM plans; no ggml): Pillow BICUBIC resize to
// 224, the two encoders' normalizations, DINOv2 ViT-L/14 with 4 registers and LayerScale, SigLIP so400m/14, each up to the
// output of its second-to-last block without the prefix rows, their patch rows side by side, and the fused GELU MLP
// projector. The 7 action tokens the language model draws become actions: the center of their bin in [-1, 1], scaled back
// with the dataset's q01 / q99 where the mask says so.
//
// Thread safety: one encode at a time per qml_vla_t (serialized inside); qml_vla_action reads only.

#ifndef QML_VLA_H
#define QML_VLA_H

#include "qml/qml_types.h"

#include <stddef.h>
#include <stdint.h>

QML_EXTERN_C_BEGIN

typedef struct qml_vla qml_vla_t; // opaque

//------------------------------------------------------------
//Type : qml_vla_info_t — what the model takes and gives
//------------------------------------------------------------
typedef struct
{
    uint32_t n_rows;       // image rows the language model takes (256)
    uint32_t n_embd;       // width of a row (the language model's, 4096)
    uint32_t image_size;   // square side the image is resized to (224)
    uint32_t action_dim;   // values of an action (7)
    uint32_t n_keys;       // datasets with statistics (unnorm keys)
    int32_t  action_base;  // the language model's vocabulary without padding (32000): token t is bin action_base - t
    // fields added later go here
    uint32_t prompt_style; // 0: "In: ...?\nOut:" and the empty token 29871 (Llama 2); 1: Vicuna v1.5 chat, the answer may start
                           //    with reasoning (ECoT: "TASK: ... ACTION:" then the action tokens and EOS)
    uint32_t oft;          // 1: OpenVLA-OFT (2026-10-29): one pass of bidirectional attention over the prompt, chunk x action_dim
                           //    empty action rows and a stop token; the action head reads their last hidden state (qml_vla_chunk)
    uint32_t chunk;        // actions per pass (OFT 8, else 1)
    uint32_t proprio_dim;  // robot state values the projector takes (OFT 8; 0: none); flow: the robot state values
    uint32_t flow;         // 1: a flow matching policy (SmolVLA, 2026-10-30): the whole model here (qml_vla_flow), no language
                           //    model of the engine; n_rows / n_embd are its image rows and width, chunk its actions per call
    uint32_t steps;        // flow: Euler steps per call
    uint32_t cameras;      // images per call (flow: the checkpoint's cameras; OpenVLA 1; OFT 0 = 1 to 4)
} qml_vla_info_t;

//------------------------------------------------------------
//Type : qml_vla_image_t — one decoded image
//------------------------------------------------------------
typedef struct
{
    const uint8_t * rgb;   // h rows of w RGB pixels
    int             w, h;
} qml_vla_image_t;

//------------------------------------------------------------
//Type : qml_vla_flow_times_t — where a flow call spent its time
//------------------------------------------------------------
typedef struct
{
    double   vision_ms;    // images, instruction and state rows
    double   prefix_ms;    // the language model over the prefix
    double   flow_ms;      // the Euler steps of the action expert
    uint32_t prefix_rows;
} qml_vla_flow_times_t;

//------------------------------------------------------------
//Func : qml_vla_create
//the vision backbone and projector of an OpenVLA checkpoint directory (config.json, model.safetensors.index.json and its
//shards, preprocessor_config.json) on a CUDA device; a path inside it (its weight image <dir>/.qml/*.qimg) names the directory
//  in: dir — model directory; device — CUDA device index; out (out) — model
// out: QML_OK, QML_ERR_UNSUPPORTED (not an OpenVLA directory, or another backbone), QML_ERR_FORMAT, QML_ERR_IO,
//      QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_vla_create(const char * dir, int device, qml_vla_t ** out);

//------------------------------------------------------------
//Func : qml_vla_destroy
//  in: v — model or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_vla_destroy(qml_vla_t * v);

//------------------------------------------------------------
//Func : qml_vla_get_info
//  in: v; out (out)
// out: none
//------------------------------------------------------------
QML_API void qml_vla_get_info(const qml_vla_t * v, qml_vla_info_t * out);

//------------------------------------------------------------
//Func : qml_vla_key
//  in: v; i — 0 .. n_keys - 1
// out: the dataset name (unnorm key), NULL past the end
//------------------------------------------------------------
QML_API const char * qml_vla_key(const qml_vla_t * v, uint32_t i);

//------------------------------------------------------------
//Func : qml_vla_encode
//one image (JPEG / PNG bytes) to the language model's image rows
//  in: v; data, n — the file bytes; rows (out) — host [n_rows][n_embd] fp32
// out: QML_OK, QML_ERR_FORMAT (not an image), QML_ERR_IO (a kernel failed)
//------------------------------------------------------------
QML_API qml_status_t qml_vla_encode(qml_vla_t * v, const uint8_t * data, size_t n, float * rows);

//------------------------------------------------------------
//Func : qml_vla_encode_rgb
//qml_vla_encode of decoded RGB bytes
//  in: v; rgb — h rows of w RGB pixels; w, h; rows (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_vla_encode_rgb(qml_vla_t * v, const uint8_t * rgb, int w, int h, float * rows);

//------------------------------------------------------------
//Func : qml_vla_prompt
//the prompt text of an instruction in the model's style, BOS not included; prefix — what the answer starts with (ECoT
//reasoning: "TASK:" for a full reasoning, or an earlier step's reasoning up to " MOVE REASONING:" to keep it), NULL = none.
//Style 0 then takes the empty token 29871 after its tokens; style 1 lower-cases the instruction as ECoT does
//  in: v; instruction; prefix; out, cap — buffer
// out: the text's length (written up to cap - 1 bytes, NUL-terminated); 0 for a bad argument
//------------------------------------------------------------
QML_API size_t qml_vla_prompt(const qml_vla_t * v, const char * instruction, const char * prefix, char * out, size_t cap);

//------------------------------------------------------------
//Func : qml_vla_action
//the action of generated action tokens
//  in: v; key — unnorm key (NULL: the only one); tokens, n — n == action_dim; action (out) — action_dim values
// out: QML_OK, QML_ERR_INVALID_ARG (count), QML_ERR_NOT_FOUND (key)
//------------------------------------------------------------
QML_API qml_status_t qml_vla_action(const qml_vla_t * v, const char * key, const int32_t * tokens, uint32_t n, float * action);

//------------------------------------------------------------
//Func : qml_vla_proprio
//OpenVLA-OFT: the robot state as one language model row (after the image rows): BOUNDS_Q99 normalization with the dataset's
//proprio q01 / q99 (clipped to [-1, 1]), then the projector (fc1, GELU, fc2)
//  in: v; key — unnorm key (NULL: the only one); state, n — n == proprio_dim; row (out) — [n_embd] fp32
// out: QML_OK, QML_ERR_INVALID_ARG (not OFT, count), QML_ERR_NOT_FOUND (key, or no robot state statistics), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_vla_proprio(qml_vla_t * v, const char * key, const float * state, uint32_t n, float * row);

//------------------------------------------------------------
//Func : qml_vla_chunk
//OpenVLA-OFT: the action chunk of the last hidden state of the chunk x action_dim action rows (the L1 regression head:
//LayerNorm, fc1 + ReLU, two residual blocks, LayerNorm, fc2), scaled back with the dataset's q01 / q99 where the mask says so
//  in: v; key — unnorm key (NULL: the only one); hidden — [chunk * action_dim][n_embd] fp32; actions (out) — [chunk][action_dim]
// out: QML_OK, QML_ERR_INVALID_ARG (not OFT), QML_ERR_NOT_FOUND (key), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_vla_chunk(qml_vla_t * v, const char * key, const float * hidden, float * actions);

//------------------------------------------------------------
//Func : qml_vla_flow
//a flow matching policy's action chunk: the images in the checkpoint's camera order (lerobot's
//orientation: the caller flips LIBERO frames as lerobot's LIBERO processor does), the instruction, the robot state; noise from
//the seed (the engine's generator: the same seed gives the same chunk), or the given noise (chunk x 32 values, tests)
//  in: v; images, sizes, n_images — JPEG / PNG files; instruction; state, n_state; seed; noise — NULL or chunk x 32 values;
//      actions (out) — [chunk][action_dim] scaled back with the action statistics; times (out) — may be NULL
// out: QML_OK, QML_ERR_INVALID_ARG (not a flow policy, counts), QML_ERR_FORMAT (an image), QML_ERR_IO (a kernel failed)
//------------------------------------------------------------
QML_API qml_status_t qml_vla_flow(qml_vla_t * v, const uint8_t * const * images, const size_t * sizes, uint32_t n_images, const char * instruction,
                          const float * state, uint32_t n_state, uint64_t seed, const float * noise, float * actions, qml_vla_flow_times_t * times);

//------------------------------------------------------------
//Func : qml_vla_flow_rgb
//qml_vla_flow of decoded images
//  in: v; images, n_images; instruction; state, n_state; seed; noise; actions (out); times (out)
// out: as qml_vla_flow
//------------------------------------------------------------
qml_status_t qml_vla_flow_rgb(qml_vla_t * v, const qml_vla_image_t * images, uint32_t n_images, const char * instruction, const float * state,
                              uint32_t n_state, uint64_t seed, const float * noise, float * actions, qml_vla_flow_times_t * times);

//------------------------------------------------------------
//Func : qml_vla_flow_image
//a flow policy's image rows (the connector's output, before the prefix's sqrt(width) scale; tests)
//  in: v; rgb, w, h; rows (out) — [n_rows][n_embd]
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_vla_flow_image(qml_vla_t * v, const uint8_t * rgb, int w, int h, float * rows);

//------------------------------------------------------------
//Func : qml_vla_flow_tokens
//a flow policy's instruction tokens (a newline added at the end, no special tokens, at most its tokenizer_max_length)
//  in: v; instruction; out, cap
// out: the count (written up to cap), -1 when it is not a flow policy or the text could not be tokenized
//------------------------------------------------------------
int32_t qml_vla_flow_tokens(const qml_vla_t * v, const char * instruction, int32_t * out, int32_t cap);

QML_EXTERN_C_END

#endif
