// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_kv_codec_cuda.h — INT8_ABSMAX encode / decode on the GPU (qml_kv_codec.h; the bytes equal
// the CPU tiers'). Launches are asynchronous on the given stream.

#ifndef QML_KV_CODEC_CUDA_H
#define QML_KV_CODEC_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Type : qml_kv_int8_cuda_t — the heads of a token row; off / wid point to device memory
//------------------------------------------------------------
typedef struct
{
    const uint32_t * off;      // per group: offset of its first value in the row (values; = fp16 elements of the F16 row)
    const uint32_t * wid;      // per group: values
    uint32_t         n_groups;
    uint64_t         vals;     // values of a row (sum of wid); an encoded row is vals + 2 x n_groups bytes
} qml_kv_int8_cuda_t;

//------------------------------------------------------------
//Func : qml_kv_int8_cuda_decode
//  in: t — group table; enc — n_rows encoded rows back to back (device); dst (out) — F16 rows dst_stride bytes apart (device)
//  in: stream — cudaStream_t
// out: cudaError_t of the launch (0 = cudaSuccess)
//------------------------------------------------------------
int qml_kv_int8_cuda_decode(const qml_kv_int8_cuda_t * t, const void * enc, uint32_t n_rows, void * dst, uint64_t dst_stride, void * stream);

//------------------------------------------------------------
//Func : qml_kv_int8_cuda_encode
//  in: t — group table; src — F16 rows src_stride bytes apart (device); n_rows; enc (out) — encoded rows back to back (device)
//  in: stream — cudaStream_t
// out: cudaError_t of the launch (0 = cudaSuccess)
//------------------------------------------------------------
int qml_kv_int8_cuda_encode(const qml_kv_int8_cuda_t * t, const void * src, uint64_t src_stride, uint32_t n_rows, void * enc, void * stream);

#ifdef __cplusplus
}
#endif

#endif // QML_KV_CODEC_CUDA_H
