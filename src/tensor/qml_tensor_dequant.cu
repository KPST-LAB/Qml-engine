// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_dequant.cu — GGUF block formats to bf16 rows on the GPU (tensor/qml_tensor.h,
// qml_tensor_dequant_bf16). The block layouts are the GGUF ones (QK_K = 256 super-blocks for the K types); each value is
// computed in fp32 in the order the reference CPU code uses, without contraction (__fmul_rn / __fsub_rn), then rounded
// to bf16 (nearest even). Every tensor of a model was compared with ggml's CPU conversion.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_e8fp4.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "tensor/qml_tensor_decode.cuh"

namespace
{
//------------------------------------------------------------
//Func : src_row
//the source row of output row r: row r, or with an expert order row r % per of expert order[r / per], read from the expert
//cache's pool where slot holds the expert (qml_tensor_moe_dec_t.cache_slot; same rows), else from src
//  in: src, nb1; order, per; r; slot, pool (NULL: none), pool_nb2 — bytes between two slots; stage — the uncached experts'
//      rows copied to the device in order position (qml_tensor_moe_ffn), or NULL: read from src
// out: the row's first byte
//------------------------------------------------------------
__device__ __forceinline__ const uint8_t * src_row(const uint8_t * src, size_t nb1, const int32_t * order, uint32_t per, uint32_t r, const int32_t * slot,
                                                   const uint8_t * pool, uint64_t pool_nb2, const uint8_t * stage)
{
    if (!order)
        return src + QML_CAST(uint64_t, r) * nb1;
    const uint32_t i = r / per, e = QML_CAST(uint32_t, order[i]), rr = r % per;
    const int32_t c = slot ? slot[e] : -1;
    const uint64_t h = c < -1 ? QML_CAST(uint64_t, -(c + 2)) : e;                // exclusive tiers: RAM slot -c - 2
    return c >= 0 ? pool + QML_CAST(uint64_t, c) * pool_nb2 + QML_CAST(uint64_t, rr) * nb1
           : stage ? stage + (QML_CAST(uint64_t, i) * per + rr) * nb1 : src + (h * per + rr) * nb1;
}

//------------------------------------------------------------
//Func : dequant8_k
//eight consecutive values per thread (one 16-byte store); output row r reads source row r, or with an expert order
//row order[r / per] * per + r % per
//  in: T; src, nb1; groups — rows * k / 8; k8 — k / 8; order, per (order NULL: rows as they are); dst
// out: dst
//------------------------------------------------------------
template <int T>
__global__ void dequant8_k(const uint8_t * src, size_t nb1, uint32_t groups, uint32_t k8, const int32_t * order, uint32_t per, uint32_t dper,
                           uint32_t drow0, __nv_bfloat16 * dst, const int32_t * slot, const uint8_t * pool, uint64_t pnb2, const uint8_t * stg)
{
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x)
    {
        const uint32_t r = g / k8, c = (g - r * k8) * 8;
        const uint8_t * blk = src_row(src, nb1, order, per, r, slot, pool, pnb2, stg) + QML_CAST(size_t, c / fmt<T>::bv) * fmt<T>::bb;
        const uint32_t p0 = c % fmt<T>::bv;
        __align__(16) __nv_bfloat16 v[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __float2bfloat16_rn(fmt<T>::bv == 1 ? value_at<T>(blk + i * fmt<T>::bb, 0) : value_at<T>(blk, p0 + i));
        const uint64_t dr = order ? QML_CAST(uint64_t, r / per) * dper + drow0 + r % per : r;
        *QML_PTR_CAST(uint4 *, dst + dr * k8 * 8 + c) = *QML_PTR_CAST(const uint4 *, v);
    }
}

//------------------------------------------------------------
//Func : dequant32_k
//32 consecutive values per thread (four 16-byte stores); rows as dequant8_k
//  in: T; src, nb1; groups — rows * k / 32; k32 — k / 32; order, per; dst
// out: dst
//------------------------------------------------------------
template <int T>
__global__ void dequant32_k(const uint8_t * src, size_t nb1, uint32_t groups, uint32_t k32, const int32_t * order, uint32_t per, uint32_t dper,
                            uint32_t drow0, __nv_bfloat16 * dst, const int32_t * slot, const uint8_t * pool, uint64_t pnb2, const uint8_t * stg)
{
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x)
    {
        const uint32_t r = g / k32, c = (g - r * k32) * 32;
        const uint8_t * blk = src_row(src, nb1, order, per, r, slot, pool, pnb2, stg) + QML_CAST(size_t, c / fmt<T>::bv) * fmt<T>::bb;
        float v[32];
        if constexpr (T == QML_TENSOR_T_IQ2_XXS || T == QML_TENSOR_T_IQ3_XXS || T == QML_TENSOR_T_IQ3_S || T == QML_TENSOR_T_IQ4_XS)
        {
            // the group's int8 codes times its scale (gdec, the decode kernels' own reading; ggml dequantize_row_iq3_xxs /
            // _iq4_xs: the same product)
            const gw_t w = gdec<T>(blk, c % fmt<T>::bv);
#pragma unroll
            for (int i = 0; i < 32; i++)
                v[i] = __fmul_rn(w.a, QML_CAST(float, QML_CAST(int8_t, (w.c[i / 4] >> (8 * (i % 4))) & 0xFFu)));
        }
        else
            decode32<T>(blk, c % fmt<T>::bv, v);
        __align__(16) __nv_bfloat16 o[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            o[i] = __float2bfloat16_rn(v[i]);
        const uint64_t dr = order ? QML_CAST(uint64_t, r / per) * dper + drow0 + r % per : r;
        uint4 * dp = QML_PTR_CAST(uint4 *, dst + dr * k32 * 32 + c);
#pragma unroll
        for (int i = 0; i < 4; i++)
            dp[i] = (QML_PTR_CAST(const uint4 *, o))[i];
    }
}

//------------------------------------------------------------
//Func : dequant8_mx_k
//QML_TENSOR_T_MXFP8 rows (the scales, then the values at sp): eight consecutive values per thread, each E4M3 value to fp16 by
//the hardware conversion and times its block's 2^(e - 127), exact in bf16; rows as dequant8_k
//  in: src, nb1; groups — rows * k / 8; k8 — k / 8; sp — bytes before the values; order, per, dper, drow0; dst
// out: dst
//------------------------------------------------------------
__global__ void dequant8_mx_k(const uint8_t * src, size_t nb1, uint32_t groups, uint32_t k8, uint32_t sp, const int32_t * order, uint32_t per,
                              uint32_t dper, uint32_t drow0, __nv_bfloat16 * dst, const int32_t * slot, const uint8_t * pool, uint64_t pnb2, const uint8_t * stg)
{
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x)
    {
        const uint32_t r = g / k8, c = (g - r * k8) * 8;
        const uint8_t * row = src_row(src, nb1, order, per, r, slot, pool, pnb2, stg);
        const uint2 q = *QML_PTR_CAST(const uint2 *, row + sp + c);
        const float sc = e8m0_full(row[c / 32]);
        const uint32_t w[2] = { q.x, q.y };
        __align__(16) __nv_bfloat16 v[8];
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(QML_CAST(__nv_fp8x2_storage_t, (w[i / 2] >> (16 * (i & 1))) & 0xffffu), __NV_E4M3)));
            v[2 * i] = __float2bfloat16_rn(__fmul_rn(f.x, sc));
            v[2 * i + 1] = __float2bfloat16_rn(__fmul_rn(f.y, sc));
        }
        const uint64_t dr = order ? QML_CAST(uint64_t, r / per) * dper + drow0 + r % per : r;
        *QML_PTR_CAST(uint4 *, dst + dr * k8 * 8 + c) = *QML_PTR_CAST(const uint4 *, v);
    }
}

//------------------------------------------------------------
//Func : dequant8_q8r_k
//QML_TENSOR_T_Q8_0R rows (the K int8 values, then the K / 32 f16 scales at k): eight consecutive values per thread, each
//bf16_rn(d x q) (Q8_0's decode32: the same values as the Q8_0 blocks the row came from); rows as dequant8_k
//  in: src, nb1; groups — rows * k / 8; k8 — k / 8; k; order, per, dper, drow0; dst
// out: dst
//------------------------------------------------------------
__global__ void dequant8_q8r_k(const uint8_t * src, size_t nb1, uint32_t groups, uint32_t k8, uint32_t k, const int32_t * order, uint32_t per,
                               uint32_t dper, uint32_t drow0, __nv_bfloat16 * dst, const int32_t * slot, const uint8_t * pool, uint64_t pnb2, const uint8_t * stg)
{
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x)
    {
        const uint32_t r = g / k8, c = (g - r * k8) * 8;
        const uint8_t * row = src_row(src, nb1, order, per, r, slot, pool, pnb2, stg);
        const uint2 q = *QML_PTR_CAST(const uint2 *, row + c);
        __half_raw h;
        h.x = *QML_PTR_CAST(const unsigned short *, row + k + (c / 32) * 2);
        const float d = __half2float(__half(h));
        const uint32_t w[2] = { q.x, q.y };
        __align__(16) __nv_bfloat16 v[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __float2bfloat16_rn(__fmul_rn(d, QML_CAST(float, QML_CAST(int8_t, (w[i / 4] >> (8 * (i % 4))) & 0xFFu))));
        const uint64_t dr = order ? QML_CAST(uint64_t, r / per) * dper + drow0 + r % per : r;
        *QML_PTR_CAST(uint4 *, dst + dr * k8 * 8 + c) = *QML_PTR_CAST(const uint4 *, v);
    }
}

//------------------------------------------------------------
//Func : quant_q8r_k
//rows of F32 / F16 / BF16 values to QML_TENSOR_T_Q8_0R rows with the values of GGUF Q8_0 (the converter's quantize_q8_0: d =
//max |x| / 127 stored as f16, codes round(x / d) of the fp32 d, half away from zero); rows of Q8_0 blocks moved as they are
//(each block's codes and f16 d to their places: the same values): one 32-value group per thread
//  in: T; src, nb1; groups — rows * k / 32; k32 — k / 32; k; dst, dnb1
// out: dst
//------------------------------------------------------------
template <int T>
__global__ void quant_q8r_k(const uint8_t * src, size_t nb1, uint32_t groups, uint32_t k32, uint32_t k, uint8_t * dst, size_t dnb1)
{
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x)
    {
        const uint32_t r = g / k32, b = g - r * k32;
        uint8_t * row = dst + QML_CAST(uint64_t, r) * dnb1;
        if constexpr (T == QML_TENSOR_T_Q8_0)
        {
            const uint8_t * blk = src + QML_CAST(uint64_t, r) * nb1 + QML_CAST(size_t, b) * 34;   // f16 d, then 32 int8 codes
#pragma unroll
            for (int i = 0; i < 32; i++)
                row[QML_CAST(size_t, b) * 32 + i] = blk[2 + i];
            row[k + QML_CAST(size_t, b) * 2] = blk[0], row[k + QML_CAST(size_t, b) * 2 + 1] = blk[1];
            continue;
        }
        float v[32];
        decode32<T>(src + QML_CAST(uint64_t, r) * nb1 + QML_CAST(size_t, b) * 32 * fmt<T>::bb, 0, v);
        float am = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i++)
            am = fmaxf(am, fabsf(v[i]));
        const float d = __fdiv_rn(am, 127.0f), id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
        __align__(16) int8_t q[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            q[i] = QML_CAST(int8_t, roundf(__fmul_rn(v[i], id)));
        uint4 * qp = QML_PTR_CAST(uint4 *, row + QML_CAST(size_t, b) * 32);
        qp[0] = QML_PTR_CAST(const uint4 *, q)[0], qp[1] = QML_PTR_CAST(const uint4 *, q)[1];
        const __half_raw h = __half_raw(__float2half_rn(d));
        *QML_PTR_CAST(unsigned short *, row + k + QML_CAST(size_t, b) * 2) = h.x;
    }
}

//------------------------------------------------------------
//Func : launch
//  in: type; src, nb1; rows, k (k % 8 == 0); order, per; dst; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t launch(int type, const void * src, size_t nb1, uint64_t rows, uint32_t k, const int32_t * order, uint32_t per, uint32_t dper,
                       uint32_t drow0, void * dst, cudaStream_t st, const int32_t * slot = nullptr, const void * pool = nullptr, uint64_t pool_nb2 = 0,
                       const void * stage = nullptr)
{
    const uint8_t * s = QML_PTR_CAST(const uint8_t *, src), * pl = QML_PTR_CAST(const uint8_t *, pool), * sg = QML_PTR_CAST(const uint8_t *, stage);
    const uint64_t pnb2 = pool_nb2 ? pool_nb2 : QML_CAST(uint64_t, per) * nb1;
    __nv_bfloat16 * d = QML_PTR_CAST(__nv_bfloat16 *, dst);
    if (type == QML_TENSOR_T_E8FP4)
        return order || slot || pool || stage || drow0 ? QML_TENSOR_E_ARG : e8fp4_bf16(src, nb1, rows, k, dst, st);
    if (type == QML_TENSOR_T_MXFP8)
    {
        const uint64_t groups = rows * k / 8;
        const uint32_t sp = (k / 32 + 15) / 16 * 16;
        if (groups >= (1ull << 32) || k % 32 || nb1 < sp + k || nb1 % 16 || QML_PTR_CAST(uintptr_t, src) % 16)
            return QML_TENSOR_E_ARG;
        const unsigned grid = QML_CAST(unsigned, (groups + 255) / 256 < 65536 ? (groups + 255) / 256 : 65536);
        dequant8_mx_k<<<grid, 256, 0, st>>>(s, nb1, QML_CAST(uint32_t, groups), k / 8, sp, order, per, dper, drow0, d, slot, pl, pnb2, sg);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (type == QML_TENSOR_T_Q8_0R)
    {
        const uint64_t groups = rows * k / 8;
        if (groups >= (1ull << 32) || k % 32 || nb1 < QML_CAST(size_t, k) / 32 * 34 || nb1 % 8 || QML_PTR_CAST(uintptr_t, src) % 8)
            return QML_TENSOR_E_ARG;
        const unsigned grid = QML_CAST(unsigned, (groups + 255) / 256 < 65536 ? (groups + 255) / 256 : 65536);
        dequant8_q8r_k<<<grid, 256, 0, st>>>(s, nb1, QML_CAST(uint32_t, groups), k / 8, k, order, per, dper, drow0, d, slot, pl, pnb2, sg);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (k % 32 == 0)
    {
        const uint64_t groups = rows * k / 32;
        if (groups >= (1ull << 32))
            return QML_TENSOR_E_ARG;
        const unsigned grid = QML_CAST(unsigned, (groups + 127) / 128 < 65536 ? (groups + 127) / 128 : 65536);
        const uint32_t g = QML_CAST(uint32_t, groups), k32 = k / 32;
        switch (type)
        {
        case QML_TENSOR_T_F32: dequant32_k<QML_TENSOR_T_F32><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_F16: dequant32_k<QML_TENSOR_T_F16><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_BF16: dequant32_k<QML_TENSOR_T_BF16><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_Q4_0: dequant32_k<QML_TENSOR_T_Q4_0><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_Q8_0: dequant32_k<QML_TENSOR_T_Q8_0><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_MXFP4: dequant32_k<QML_TENSOR_T_MXFP4><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_NVFP4: dequant32_k<QML_TENSOR_T_NVFP4><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_Q3_K: dequant32_k<QML_TENSOR_T_Q3_K><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_Q4_K: dequant32_k<QML_TENSOR_T_Q4_K><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_Q5_K: dequant32_k<QML_TENSOR_T_Q5_K><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_Q6_K: dequant32_k<QML_TENSOR_T_Q6_K><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_IQ2_XXS: dequant32_k<QML_TENSOR_T_IQ2_XXS><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_IQ3_XXS: dequant32_k<QML_TENSOR_T_IQ3_XXS><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_IQ3_S: dequant32_k<QML_TENSOR_T_IQ3_S><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        case QML_TENSOR_T_IQ4_XS: dequant32_k<QML_TENSOR_T_IQ4_XS><<<grid, 128, 0, st>>>(s, nb1, g, k32, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
        default: return QML_TENSOR_E_ARG;
        }
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    const uint64_t groups = rows * k / 8;
    if (groups >= (1ull << 32))
        return QML_TENSOR_E_ARG;
    const unsigned grid = QML_CAST(unsigned, (groups + 255) / 256 < 65536 ? (groups + 255) / 256 : 65536);
    const uint32_t g = QML_CAST(uint32_t, groups), k8 = k / 8;
    switch (type)
    {
    case QML_TENSOR_T_F32: dequant8_k<QML_TENSOR_T_F32><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_F16: dequant8_k<QML_TENSOR_T_F16><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_BF16: dequant8_k<QML_TENSOR_T_BF16><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_Q4_0: dequant8_k<QML_TENSOR_T_Q4_0><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_Q8_0: dequant8_k<QML_TENSOR_T_Q8_0><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_MXFP4: dequant8_k<QML_TENSOR_T_MXFP4><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_NVFP4: dequant8_k<QML_TENSOR_T_NVFP4><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_Q3_K: dequant8_k<QML_TENSOR_T_Q3_K><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_Q4_K: dequant8_k<QML_TENSOR_T_Q4_K><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_Q5_K: dequant8_k<QML_TENSOR_T_Q5_K><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    case QML_TENSOR_T_Q6_K: dequant8_k<QML_TENSOR_T_Q6_K><<<grid, 256, 0, st>>>(s, nb1, g, k8, order, per, dper, drow0, d, slot, pl, pnb2, sg); break;
    default: return QML_TENSOR_E_ARG;
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_dequant_block
//  in: type — QML_TENSOR_T_*; bytes, values (out) — block size; may be NULL
// out: 1 when the type is converted, 0 otherwise
//------------------------------------------------------------
int qml_tensor_dequant_block(int type, uint32_t * bytes, uint32_t * values)
{
    uint32_t b = 0, v = 0;
    switch (type)
    {
    case QML_TENSOR_T_F32: b = 4, v = 1; break;
    case QML_TENSOR_T_F16: b = 2, v = 1; break;
    case QML_TENSOR_T_BF16: b = 2, v = 1; break;
    case QML_TENSOR_T_Q4_0: b = 18, v = 32; break;
    case QML_TENSOR_T_Q8_0: b = 34, v = 32; break;
    case QML_TENSOR_T_MXFP4: b = 17, v = 32; break;
    case QML_TENSOR_T_NVFP4: b = 18, v = 32; break;        // without the matrix's global scale (the callers apply it)
    case QML_TENSOR_T_MXFP8: b = 33, v = 32; break;        // 33 bytes per 32 values on average (rows: scales, then values)
    case QML_TENSOR_T_NVFP4_LR: b = 72, v = 128; break;     // without the 140 bytes a row of scale and low-rank part
    case QML_TENSOR_T_E8FP4: b = 34, v = 128; break;       // without the 16 bytes a row of scales and sums (all rows of a matrix at once)
    case QML_TENSOR_T_Q8_0R: b = 34, v = 32; break;        // 34 bytes per 32 values (rows: the int8 values, then the f16 scales)
    case QML_TENSOR_T_Q3_K: b = 110, v = QK_K; break;
    case QML_TENSOR_T_Q4_K: b = 144, v = QK_K; break;
    case QML_TENSOR_T_Q5_K: b = 176, v = QK_K; break;
    case QML_TENSOR_T_Q6_K: b = 210, v = QK_K; break;
    default: return 0;
    }
    if (bytes)
        *bytes = b;
    if (values)
        *values = v;
    return 1;
}

//------------------------------------------------------------
//Func : qml_tensor_dequant_bf16
//  in: type; src, nb1 — n_rows rows of k values, nb1 bytes apart; dst — bf16 [n_rows][k]; st
// out: status (QML_TENSOR_E_ARG: type not converted, or k not a whole number of blocks and of 8)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dequant_bf16(int type, const void * src, size_t nb1, uint64_t n_rows, uint32_t k, void * dst, cudaStream_t st)
{
    uint32_t bb = 0, bv = 0;
    if (!src || !dst || !k || !qml_tensor_dequant_experts_block(type, &bb, &bv) || k % bv || k % 8)
        return QML_TENSOR_E_ARG;
    return n_rows ? launch(type, src, nb1, n_rows, k, nullptr, 1, 1, 0, dst, st) : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_dequant_experts_block
//  in: type; bytes, values (out, may be NULL)
// out: 1 when qml_tensor_dequant_bf16_experts takes the type: qml_tensor_dequant_block's types and IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS (whole
//      groups of 32 values)
//------------------------------------------------------------
int qml_tensor_dequant_experts_block(int type, uint32_t * bytes, uint32_t * values)
{
    if (type == QML_TENSOR_T_IQ2_XXS || type == QML_TENSOR_T_IQ3_XXS || type == QML_TENSOR_T_IQ3_S || type == QML_TENSOR_T_IQ4_XS)
    {
        if (bytes)
            *bytes = type == QML_TENSOR_T_IQ2_XXS ? 66 : type == QML_TENSOR_T_IQ3_XXS ? 98 : type == QML_TENSOR_T_IQ3_S ? 110 : 136;
        if (values)
            *values = QK_K;
        return 1;
    }
    return qml_tensor_dequant_block(type, bytes, values);
}

//------------------------------------------------------------
//Func : qml_tensor_dequant_bf16_experts
//  in: type; src, nb1; rows_per; k; order, n_order; dst; st; slot, pool, pool_nb2 — expert cache (NULL: none); stage
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dequant_bf16_experts(int type, const void * src, size_t nb1, uint32_t rows_per, uint32_t k, const int32_t * order,
                                            uint32_t n_order, void * dst, cudaStream_t st, const int32_t * slot, const void * pool, uint64_t pool_nb2,
                                            const void * stage)
{
    uint32_t bb = 0, bv = 0;
    if (!src || !dst || !order || !k || !rows_per || !qml_tensor_dequant_experts_block(type, &bb, &bv) || k % bv || k % 8)
        return QML_TENSOR_E_ARG;
    return n_order ? launch(type, src, nb1, QML_CAST(uint64_t, n_order) * rows_per, k, order, rows_per, rows_per, 0, dst, st, slot, pool, pool_nb2, stage) : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_dequant_bf16_experts_at
//  in: as qml_tensor_dequant_bf16_experts; dst_rows_per — rows per expert in dst (>= rows_per); dst_row0 — first row of each
//      expert's block in dst; slot, pool, pool_nb2 — expert cache (NULL: none); stage
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dequant_bf16_experts_at(int type, const void * src, size_t nb1, uint32_t rows_per, uint32_t k, const int32_t * order,
                                               uint32_t n_order, void * dst, uint32_t dst_rows_per, uint32_t dst_row0, cudaStream_t st,
                                               const int32_t * slot, const void * pool, uint64_t pool_nb2, const void * stage)
{
    uint32_t bb = 0, bv = 0;
    if (!src || !dst || !order || !k || !rows_per || dst_row0 + rows_per > dst_rows_per || !qml_tensor_dequant_experts_block(type, &bb, &bv) || k % bv || k % 8)
        return QML_TENSOR_E_ARG;
    return n_order ? launch(type, src, nb1, QML_CAST(uint64_t, n_order) * rows_per, k, order, rows_per, dst_rows_per, dst_row0, dst, st, slot, pool, pool_nb2, stage) : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_quant_weight
//  in: type — F32, F16 or BF16; src, nb1 — n_rows rows of k values; out_type — QML_TENSOR_T_Q8_0R; dst, dst_nb1 — rows (16-byte
//      aligned, dst_nb1 >= k / 32 x 34); st
// out: status (QML_TENSOR_E_ARG: a type or shape it does not take, nothing launched)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_quant_weight(int type, const void * src, size_t nb1, uint64_t n_rows, uint32_t k, int out_type, void * dst, size_t dst_nb1,
                                    cudaStream_t st)
{
    if (!src || !dst || !k || k % 32 || out_type != QML_TENSOR_T_Q8_0R || dst_nb1 < QML_CAST(size_t, k) / 32 * 34 || dst_nb1 % 16 ||
        QML_PTR_CAST(uintptr_t, dst) % 16 || (type != QML_TENSOR_T_F32 && type != QML_TENSOR_T_F16 && type != QML_TENSOR_T_BF16 && type != QML_TENSOR_T_Q8_0))
        return QML_TENSOR_E_ARG;
    const uint64_t groups = n_rows * k / 32;
    if (!groups)
        return QML_TENSOR_OK;
    if (groups >= (1ull << 32))
        return QML_TENSOR_E_ARG;
    const unsigned grid = QML_CAST(unsigned, (groups + 127) / 128 < 65536 ? (groups + 127) / 128 : 65536);
    const uint8_t * s = QML_PTR_CAST(const uint8_t *, src);
    uint8_t * d = QML_PTR_CAST(uint8_t *, dst);
    const uint32_t g = QML_CAST(uint32_t, groups), k32 = k / 32;
    if (type == QML_TENSOR_T_F32)
        quant_q8r_k<QML_TENSOR_T_F32><<<grid, 128, 0, st>>>(s, nb1, g, k32, k, d, dst_nb1);
    else if (type == QML_TENSOR_T_F16)
        quant_q8r_k<QML_TENSOR_T_F16><<<grid, 128, 0, st>>>(s, nb1, g, k32, k, d, dst_nb1);
    else if (type == QML_TENSOR_T_Q8_0)
        quant_q8r_k<QML_TENSOR_T_Q8_0><<<grid, 128, 0, st>>>(s, nb1, g, k32, k, d, dst_nb1);
    else
        quant_q8r_k<QML_TENSOR_T_BF16><<<grid, 128, 0, st>>>(s, nb1, g, k32, k, d, dst_nb1);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
