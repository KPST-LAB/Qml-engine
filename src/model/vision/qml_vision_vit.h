// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/vision/qml_vision_vit.h — one ViT vision encoder for the kinds of mmproj GGUF that share its parts (internal to
// model/vision). A kind is a value of the encoder, not a module of its own: the parts it picks
// are the norm (RMS), the attention (Q / K head norms, V norm, 2D RoPE), the feed-forward (gated GELU), the position
// (x / y tables) and the projector (pooling, standardization, input projection).
// Kinds: gemma4v (Gemma 4: patches of 16 px, x / y position tables, 2D NEOX RoPE (theta 100) on the two halves of each
// head, RMS norms before and after attention and feed-forward, gated GELU (tanh form, as HF gelu_pytorch_tanh), 3 x 3
// average pooling times sqrt(width), std bias / scale, RMS norm and the input projection: one row per 48 x 48 pixels; the
// E2B / E4B files also bound each block matmul's input and output, HF Gemma4ClippableLinear); qwen2vl_merger / qwen2.5vl_merger
// (Qwen2-VL / Qwen2.5-VL: patches of 14 px from two temporal kernels summed, LayerNorm (2-VL) or RMS norm (2.5-VL), Q / K / V with
// biases, 2D M-RoPE in 2 x 2 groups, GELU quick (2-VL) or SwiGLU (2.5-VL) feed-forward, window attention of 112 px on all but
// every n_wa_pattern-th layer (2.5-VL), post norm, merger of each 2 x 2 group: one row per 28 x 28 pixels); qwen3vl_merger
// (Qwen3-VL / Qwen3.5: learned positions resized to the grid, M-RoPE, LayerNorm, merger and deepstack parts after given
// layers); gemma3 (Gemma 3: SigLIP of 896 px, 4 x 4 average pooling, RMS norm and the input projection: 256 rows); pixtral
// (Pixtral: patches of 16 px, 2D RoPE, RMS norm, SwiGLU, patch merger, an [IMG_BREAK] row after each patch row but the last);
// internvl (InternViT: class row, LayerNorm with layer scales, pixel shuffle 2 x 2 and an MLP projector, per tile); mlp
// (LLaVA-1.5: CLIP with class row, quick GELU, the second-to-last layer's patch rows through a two-layer MLP).
// The image arrives resized and normalized (qml_vision.cpp); any size whose sides are multiples of patch x merge.

#ifndef QML_VISION_VIT_H
#define QML_VISION_VIT_H

#include "model/gguf/qml_gguf_file.h"
#include "qml/qml_types.h"

#include <cstddef>
#include <cstdint>

struct qml_vision_vit; // opaque

//------------------------------------------------------------
//Func : qml_vision_vit_create
//  in: g — the mmproj GGUF's metadata (clip.projector_type names the kind); path — its file (tensor data); device — CUDA
//      device; out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (another projector), QML_ERR_FORMAT (hyperparameters, tensors), QML_ERR_NO_MEMORY,
//      QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_vision_vit_create(const qml_gguf_t * g, const char * path, int device, qml_vision_vit ** out);

//------------------------------------------------------------
//Func : qml_vision_vit_create_dir
//kind qwen3vl_merger from a Hugging Face folder of Qwen3-VL (config.json's vision_config, the safetensors' tensors under prefix):
//the vision part of a model that is not served as a chat model (MiniMax-H3's text encoder, Qwen3-VL-32B), read under the
//mmproj's names (llama.cpp's conversion). A Mistral folder (params.json with a vision_encoder, Mistral 5): kind pixtral with a
//patch merger, prefix and max_rows not read
//  in: dir; prefix — of the vision tensors ("model.visual."); device; max_rows — output rows an image may become (0: 4096);
//      out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (no Qwen3-VL vision_config), QML_ERR_FORMAT, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_vision_vit_create_dir(const char * dir, const char * prefix, int device, uint32_t max_rows, qml_vision_vit ** out);
//------------------------------------------------------------
//Func : qml_vision_vit_destroy
//  in: q — encoder (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_vision_vit_destroy(qml_vision_vit * q);

//------------------------------------------------------------
//Func : qml_vision_vit_release
//the encoder's device memory freed (weights, plans, buffers); its sizes stay for the functions below that only read them
//(n_embd, align, n_deepstack, rows, limits), encoding fails after it
//  in: q
// out: none
//------------------------------------------------------------
void qml_vision_vit_release(qml_vision_vit * q);

//------------------------------------------------------------
//Func : qml_vision_vit_side_max
//  in: q
// out: the longest side an image keeps (pixtral of a Mistral folder: each side then rounded up to a multiple of the alignment),
//      0 when the row limits bound its size
//------------------------------------------------------------
uint32_t qml_vision_vit_side_max(const qml_vision_vit * q);

//------------------------------------------------------------
//Func : qml_vision_vit_n_embd
//  in: q
// out: width of an output row (the language model's)
//------------------------------------------------------------
uint32_t qml_vision_vit_n_embd(const qml_vision_vit * q);

//------------------------------------------------------------
//Func : qml_vision_vit_align
//  in: q
// out: pixels the image's sides are multiples of (patch x merge)
//------------------------------------------------------------
uint32_t qml_vision_vit_align(const qml_vision_vit * q);

//------------------------------------------------------------
//Func : qml_vision_vit_limits
//  in: q; min_rows, max_rows (out) — output rows an image may become (its resize keeps it inside)
// out: none
//------------------------------------------------------------
void qml_vision_vit_limits(const qml_vision_vit * q, uint32_t * min_rows, uint32_t * max_rows);

//------------------------------------------------------------
//Func : qml_vision_vit_n_deepstack
//  in: q
// out: deepstack parts after each output row's n_embd values (qwen3vl: part 1 + k for the language model's layer k), else 0
//------------------------------------------------------------
uint32_t qml_vision_vit_n_deepstack(const qml_vision_vit * q);

//------------------------------------------------------------
//Func : qml_vision_vit_rows
//the output rows of an image at its encoder size, as a grid
//  in: q; w, h — multiples of qml_vision_vit_align; nx, ny (out) — (w / align) x (h / align); pixtral: nx ny + ny - 1 rows (each
//      patch row and an [IMG_BREAK] row between rows) as one line (ny 1)
// out: none
//------------------------------------------------------------
void qml_vision_vit_rows(const qml_vision_vit * q, uint32_t w, uint32_t h, uint32_t * nx, uint32_t * ny);

//------------------------------------------------------------
//Func : qml_vision_vit_encode
//  in: q; img — 3 planes of h x w floats (normalized); w, h — multiples of qml_vision_vit_align; out (out) — (w / align) x
//      (h / align) rows of n_embd floats (qwen3vl: (1 + n_deepstack) n_embd), row-major (qml_vision_vit_rows); img2 — qwen3vl:
//      the second frame of a pair of video frames at the same size (the rows are the pair's), NULL = a still image
// out: QML_OK, QML_ERR_INVALID_ARG (size), QML_ERR_UNSUPPORTED (img2 on another kind), QML_ERR_IO (a kernel failed)
//------------------------------------------------------------
QML_API qml_status_t qml_vision_vit_encode(qml_vision_vit * q, const float * img, uint32_t w, uint32_t h, float * out, const float * img2 = nullptr);

//------------------------------------------------------------
//Func : qml_vision_vit_encode_pairs
//qwen3vl: n pairs of video frames of one size in one set of launches (each pair's rows as qml_vision_vit_encode gives them)
//  in: q; img, img2 — the n pairs' first and second frames; n — pairs, n x rows of a pair <= max_rows
//      (qml_vision_vit_limits); w, h; out (out) — the pairs' rows one after the other
// out: QML_OK, QML_ERR_INVALID_ARG (size, n), QML_ERR_UNSUPPORTED (another kind), QML_ERR_IO (a kernel failed)
//------------------------------------------------------------
qml_status_t qml_vision_vit_encode_pairs(qml_vision_vit * q, const float * const * img, const float * const * img2, uint32_t n, uint32_t w, uint32_t h,
                                         float * out);

#endif // QML_VISION_VIT_H
