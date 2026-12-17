// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_attn.h — full (non-causal) attention with Q K^T on int8 tensor cores (sm_80 and later: mma.sync
// m16n8k32 s8), the SageAttention way: K minus its mean over the keys (per head and channel: every score of a row moves by the
// same amount, the softmax does not change), Q (with the score scale and log2 e) quantized per 192 rows and K per 64 keys with
// one scale each; online softmax in fp32; P (fp16) V (fp16) with fp32 sums. Head width 128. Packed f16 rows [n][heads][128] in
// and out (as cuDNN's SDPA in the Wan DiT). Internal to the engine (gen: the Wan DiT's self-attention).
#ifndef QML_GEN_ATTN_H
#define QML_GEN_ATTN_H
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string>

struct gattn;   // opaque: the quantized Q and K, their scales, the key mean (sized for a largest call)

//------------------------------------------------------------
//Func : gattn_create
//  in: heads; max_q, max_kv — the largest query rows and keys of a call; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string gattn_create(uint32_t heads, uint32_t max_q, uint32_t max_kv, gattn ** out);

//------------------------------------------------------------
//Func : gattn_run
//o = softmax(scale q k^T) v for n query rows against n_kv keys
//  in: a; q [n] rows, k / v [n_kv] rows (f16, head h of row r at r x row + h x 128); o [n] rows (f16, the same layout); n, n_kv;
//      row — elements from one row to the next; scale; st — stream (asynchronous on it)
// out: empty, or what failed
//------------------------------------------------------------
std::string gattn_run(gattn * a, const __half * q, const __half * k, const __half * v, __half * o, uint32_t n, uint32_t n_kv, int64_t row, float scale,
                      cudaStream_t st);

//------------------------------------------------------------
//Func : gattn_destroy
//  in: a (or NULL)
// out: none
//------------------------------------------------------------
void gattn_destroy(gattn * a);

#endif // QML_GEN_ATTN_H
