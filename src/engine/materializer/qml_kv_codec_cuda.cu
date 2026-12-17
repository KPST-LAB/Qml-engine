// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/materializer/qml_kv_codec_cuda.cu — INT8_ABSMAX on the GPU (qml_kv_codec.h): a capture encodes the slot
// rows where they are and copies half the bytes to the host; a restore copies the encoded rows to the GPU and
// decodes them into the slot rows. One warp per head (group); the numbers are those of the CPU tiers (IEEE
// division and reciprocal, round to nearest even, no fused multiply-add), so the bytes are the same either way.

#include "qml/qml_platform.h"
#include "engine/materializer/qml_kv_codec_cuda.h"

#include <cuda_fp16.h>

namespace
{
const int k_warps = 8;   // groups per block

//------------------------------------------------------------
//Func : decode_kernel
//  in: enc — encoded rows; n_groups, vals — groups and values of a row; off, wid — per group value offset, width
//  in: dst (out) — F16 rows, dst_stride bytes apart
// out: none
//------------------------------------------------------------
__global__ void decode_kernel(const uint8_t * enc, uint32_t n_groups, uint64_t vals, const uint32_t * off, const uint32_t * wid,
                              uint8_t * dst, uint64_t dst_stride)
{
    const uint32_t row = blockIdx.x, g = blockIdx.y * k_warps + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (g >= n_groups)
        return;
    const uint64_t rq = vals + 2ull * n_groups;
    const uint8_t * r = enc + QML_CAST(uint64_t, row) * rq;
    const int8_t * q = QML_PTR_CAST(const int8_t *, r) + off[g];
    const __half s16 = (QML_PTR_CAST(const __half *, r + vals))[g];
    const float s = __half2float(s16);
    __half * x = QML_PTR_CAST(__half *, dst + QML_CAST(uint64_t, row) * dst_stride) + off[g];
    for (uint32_t i = lane; i < wid[g]; i += 32)
        x[i] = __float2half_rn(__fmul_rn(QML_CAST(float, q[i]), s));
}

//------------------------------------------------------------
//Func : encode_kernel
//  in: src — F16 rows, src_stride bytes apart; n_groups, vals, off, wid — as decode_kernel
//  in: enc (out) — encoded rows
// out: none
//------------------------------------------------------------
__global__ void encode_kernel(const uint8_t * src, uint64_t src_stride, uint32_t n_groups, uint64_t vals, const uint32_t * off,
                              const uint32_t * wid, uint8_t * enc)
{
    const uint32_t row = blockIdx.x, g = blockIdx.y * k_warps + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (g >= n_groups)
        return;
    const uint64_t rq = vals + 2ull * n_groups;
    const __half * x = QML_PTR_CAST(const __half *, src + QML_CAST(uint64_t, row) * src_stride) + off[g];
    const uint32_t w = wid[g];
    float a = 0.0f;
    for (uint32_t i = lane; i < w; i += 32)
        a = fmaxf(a, fabsf(__half2float(x[i])));
    for (int o = 16; o > 0; o >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    // the scale as stored (fp16) quantizes, as the CPU tiers do
    const __half s16 = __float2half_rn(__fdiv_rn(a, 127.0f));
    const float s = __half2float(s16);
    const float inv = s > 0.0f ? __frcp_rn(s) : 0.0f;
    uint8_t * r = enc + QML_CAST(uint64_t, row) * rq;
    int8_t * q = QML_PTR_CAST(int8_t *, r) + off[g];
    for (uint32_t i = lane; i < w; i += 32)
    {
        float v = rintf(__fmul_rn(__half2float(x[i]), inv));
        v = v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v;
        q[i] = QML_CAST(int8_t, v);
    }
    if (lane == 0)
        (QML_PTR_CAST(__half *, r + vals))[g] = s16;
}
} // namespace

//------------------------------------------------------------
//Func : qml_kv_int8_cuda_decode
//  in: t — group table on the device; enc — encoded rows (device); n_rows; dst (out), dst_stride; stream
// out: cudaError_t of the launch
//------------------------------------------------------------
extern "C" int qml_kv_int8_cuda_decode(const qml_kv_int8_cuda_t * t, const void * enc, uint32_t n_rows, void * dst, uint64_t dst_stride,
                                       void * stream)
{
    if (!n_rows)
        return 0;
    const dim3 grid(n_rows, (t->n_groups + k_warps - 1) / k_warps);
    decode_kernel<<<grid, 32 * k_warps, 0, QML_CAST(cudaStream_t, stream)>>>(QML_PTR_CAST(const uint8_t *, enc), t->n_groups, t->vals, t->off, t->wid,
                                                                    QML_PTR_CAST(uint8_t *, dst), dst_stride);
    return QML_CAST(int, cudaGetLastError());
}

//------------------------------------------------------------
//Func : qml_kv_int8_cuda_encode
//  in: t — group table on the device; src — F16 rows (device), src_stride; n_rows; enc (out) — encoded rows; stream
// out: cudaError_t of the launch
//------------------------------------------------------------
extern "C" int qml_kv_int8_cuda_encode(const qml_kv_int8_cuda_t * t, const void * src, uint64_t src_stride, uint32_t n_rows, void * enc,
                                       void * stream)
{
    if (!n_rows)
        return 0;
    const dim3 grid(n_rows, (t->n_groups + k_warps - 1) / k_warps);
    encode_kernel<<<grid, 32 * k_warps, 0, QML_CAST(cudaStream_t, stream)>>>(QML_PTR_CAST(const uint8_t *, src), src_stride, t->n_groups, t->vals, t->off,
                                                                    t->wid, QML_PTR_CAST(uint8_t *, enc));
    return QML_CAST(int, cudaGetLastError());
}
