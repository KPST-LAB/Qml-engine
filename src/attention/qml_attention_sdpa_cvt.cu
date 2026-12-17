// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// attention/qml_attention_sdpa_cvt.cu — the small kernels around qml_attention_sdpa: ggml's f32 query rows (any strides) to the
// plan's packed f16 [n][hq][d], the f16 output back to f32 (round to nearest, as ggml's own f32 -> f16 copy), and the
// call's query / key counts into the plan's device lengths (as kernel arguments: no host buffer to keep alive).

#include "qml/qml_platform.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdint.h>

namespace
{
//------------------------------------------------------------
//Func : q_to_f16_k
//  in: q, nb0..nb2 — f32 source and its byte strides (d, row, head); dst — [n][hq][d] f16; n, hq, d
// out: dst
//------------------------------------------------------------
__global__ void q_to_f16_k(const char * q, size_t nb0, size_t nb1, size_t nb2, __half * dst, uint32_t n, uint32_t hq, uint32_t d)
{
    const uint64_t total = QML_CAST(uint64_t, n) * hq * d;
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t c = QML_CAST(uint32_t, e % d), h = QML_CAST(uint32_t, e / d % hq), i = QML_CAST(uint32_t, e / (QML_CAST(uint64_t, d) * hq));
        dst[e] = __float2half_rn(*QML_PTR_CAST(const float *, q + c * nb0 + QML_CAST(size_t, i) * nb1 + QML_CAST(size_t, h) * nb2));
    }
}

//------------------------------------------------------------
//Func : o_to_f32_k
//  in: src — f16; dst — f32; count
// out: dst
//------------------------------------------------------------
__global__ void o_to_f32_k(const __half * src, float * dst, uint64_t count)
{
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < count; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        dst[e] = __half2float(src[e]);
}

//------------------------------------------------------------
//Func : lens_k
//  in: lens — device [2]; n, n_kv
// out: lens
//------------------------------------------------------------
__global__ void lens_k(int32_t * lens, int32_t n, int32_t n_kv)
{
    lens[0] = n;
    lens[1] = n_kv;
}

//------------------------------------------------------------
//Func : blocks_for
//  in: count — elements
// out: grid size (256 threads per block, at most 4096 blocks; the kernels loop over the rest)
//------------------------------------------------------------
unsigned blocks_for(uint64_t count)
{
    const uint64_t b = (count + 255) / 256;
    return QML_CAST(unsigned, b < 4096 ? (b ? b : 1) : 4096);
}
}   // namespace

//------------------------------------------------------------
//Func : qml_attention_sdpa_q_to_f16
//  in: q, nb — f32 rows (byte strides of d, row, head); dst — f16 [n][hq][d]; n, hq, d; st
// out: CUDA status of the launch
//------------------------------------------------------------
cudaError_t qml_attention_sdpa_q_to_f16(const void * q, const size_t nb[3], void * dst, uint32_t n, uint32_t hq, uint32_t d, cudaStream_t st)
{
    const uint64_t total = QML_CAST(uint64_t, n) * hq * d;
    q_to_f16_k<<<blocks_for(total), 256, 0, st>>>(QML_PTR_CAST(const char *, q), nb[0], nb[1], nb[2], QML_PTR_CAST(__half *, dst), n, hq, d);
    return cudaGetLastError();
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_o_to_f32
//  in: src — f16; dst — f32; count — elements; st
// out: CUDA status of the launch
//------------------------------------------------------------
cudaError_t qml_attention_sdpa_o_to_f32(const void * src, float * dst, uint64_t count, cudaStream_t st)
{
    o_to_f32_k<<<blocks_for(count), 256, 0, st>>>(QML_PTR_CAST(const __half *, src), dst, count);
    return cudaGetLastError();
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_set_lens
//  in: lens — device int32 [2]; n, n_kv; st
// out: CUDA status of the launch
//------------------------------------------------------------
cudaError_t qml_attention_sdpa_set_lens(int32_t * lens, int32_t n, int32_t n_kv, cudaStream_t st)
{
    lens_k<<<1, 1, 0, st>>>(lens, n, n_kv);
    return cudaGetLastError();
}
