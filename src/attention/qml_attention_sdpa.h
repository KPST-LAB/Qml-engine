// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// attention/qml_attention_sdpa.h — causal attention of a prefill over the KV pool on cuDNN SDPA (optional build: CMake
// QML_WITH_CUDNN). One plan per layer shape, built once for the largest pass and context: the actual query and key
// counts are passed per call (padding mask), the diagonal is aligned bottom-right (query row i of a pass that starts at
// position pos0 sees keys 0 .. pos0 + i). K / V are read in place from the pool layout (positions bytes_per_token
// apart, heads D apart); Q comes as ggml's f32 rows and the output goes back as f32 [n][HQ][D].
//
// Measured on B200 (Qwen3-30B-A3B shape: 32 query heads, 4 KV heads, D 128; 32K prompt in passes of 2048): 6.5 ms per
// layer against 31 ms for ggml's flash attention.

#ifndef QML_ATTENTION_SDPA_H
#define QML_ATTENTION_SDPA_H

#include "tensor/qml_tensor.h"

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Type : qml_attention_sdpa_params_t — one layer shape
//------------------------------------------------------------
typedef struct
{
    uint32_t hq, hkv, d;       // query heads, KV heads (divides hq), head width of K and V (64, 128 or 256; full: any multiple of 8 to 256)
    uint32_t max_q, max_kv;    // largest query rows and key rows of a call
    int64_t  kv_row;           // f16 elements from one position to the next in K and V (pool bytes per token / 2)
    int64_t  kv_head;          // f16 elements from one head to the next in K and V
    float    scale;            // score scale (1 / sqrt(d) for most models)
    int      sinks;            // 1: a per-head sink logit joins each row's softmax (gpt-oss), given with every call
    uint32_t window;           // sliding window: query row q sees keys q - window + 1 .. q (bottom-right aligned), 0 = all
    uint32_t full;             // 1: no causal mask, every query row sees all n_kv keys (bidirectional, OpenVLA-OFT); no window
                               //   (n_kv may be below n and max_kv below max_q: a cross-attention to fewer keys, Wan2.2)
    uint32_t batch;            // 0 or 1: one sequence; B > 1 (full plans without sinks, qml_attention_sdpa_prefill_h only): B sequences
                               //   of max_q rows each, one after another in q, k, v and out, every one attending within itself in
                               //   one call (n = max_q, n_kv = max_kv = max_q)
} qml_attention_sdpa_params_t;

typedef struct qml_attention_sdpa qml_attention_sdpa_t;

//------------------------------------------------------------
//Func : qml_attention_sdpa_create
//the cuDNN plan of one layer shape on the current device (fixed for every later call: same kernel whatever the sizes)
//  in: p; out (out) — the plan
// out: QML_TENSOR_OK; QML_TENSOR_E_ARG (shape refused, cuDNN not built in or no engine for it); QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_sdpa_create(const qml_attention_sdpa_params_t * p, qml_attention_sdpa_t ** out);

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill
//out = softmax(scale Q K^T, causal bottom-right) V for n query rows against the first n_kv keys
//  in: s — plan; q — f32, element (d, row i, head h) at q + d * qnb[0] + i * qnb[1] + h * qnb[2] (bytes)
//  in: k, v — f16, position 0 of head 0 of the layer (pool layout of the plan); sinks — f32 [hq] sink logits of a plan made
//      with sinks (as ggml_flash_attn_ext_add_sinks: compared with the scaled scores), else NULL; out — f32 [n][hq][d] contiguous
//  in: n (1 .. max_q), n_kv (n .. max_kv); st — stream (the call is asynchronous on it)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill(qml_attention_sdpa_t * s, const void * q, const size_t qnb[3], const void * k, const void * v, const float * sinks,
                                    float * out, uint32_t n, uint32_t n_kv, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_h
//as qml_attention_sdpa_prefill with packed f16 queries and output (no conversion): q, out — [n][hq][d] f16; plans without sinks.
//The plan describes q and out as max_q rows: both buffers must hold max_q rows from the pointers given, not only n (the
//kernel's loads may reach them; past an allocation: an illegal address and the CUDA context lost)
//  in: s; q; k, v; out; n (1 .. max_q); n_kv; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_sdpa_prefill_h(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, void * out, uint32_t n, uint32_t n_kv,
                                      cudaStream_t st);

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_hf
//as qml_attention_sdpa_prefill_h with the output as f32 (the runner prefill path's long passes: q from qml_tensor_rope_kv, out into the
//output projection's input); plans without sinks
//  in: s; q — [n][hq][d] f16, max_q rows readable from q (as qml_attention_sdpa_prefill_h); k, v; out — [n][hq][d] f32; n (1 .. max_q);
//      n_kv; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_sdpa_prefill_hf(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, float * out, uint32_t n, uint32_t n_kv,
                                       cudaStream_t st);

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_hfs
//as qml_attention_sdpa_prefill_hf with the sinks of a plan made with them (gpt-oss's full attention layers on the runner prefill path)
//  in: s; q, k, v (as qml_attention_sdpa_prefill_hf); sinks — f32 [hq] for a plan with sinks, NULL for one without; out; n; n_kv; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_sdpa_prefill_hfs(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, const float * sinks, float * out,
                                        uint32_t n, uint32_t n_kv, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_attention_sdpa_destroy
//  in: s — plan or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_attention_sdpa_destroy(qml_attention_sdpa_t * s);

#ifdef __cplusplus
}
#endif

#endif // QML_ATTENTION_SDPA_H
