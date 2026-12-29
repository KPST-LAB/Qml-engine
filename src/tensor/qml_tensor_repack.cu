// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_repack.cu — the engine's decode copies of weights: a GGUF block
// format's rows rewritten in an aligned form that decodes (gdec) to the same groups, so every int8 decode kernel gives
// the same bits on the copy; built once when a model opens.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_decode.cuh"

#include <cuda_fp16.h>

namespace
{
//------------------------------------------------------------
//Func : q3kr_k
//thread = one 32-value group of a Q3_K row: gdec of the GGUF block, written as the Q3_KR record (codes + 4 in nibbles,
//d f16, the two 16-value scales)
//  in: src, nb1; rows; G — groups per row; dst — rows of G records
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) q3kr_k(const uint8_t * src, uint64_t nb1, uint64_t rows, uint32_t G, uint8_t * dst)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * G)
        return;
    const uint64_t r = i / G;
    const uint32_t g = QML_CAST(uint32_t, i % G), k0 = g * 32;
    const gw_t w = gdec<QML_TENSOR_T_Q3_K>(src + r * nb1 + QML_CAST(uint64_t, k0 / QK_K) * fmt<QML_TENSOR_T_Q3_K>::bb, k0 % QK_K);
    uint32_t o[5];
#pragma unroll
    for (int j = 0; j < 4; j++)
        o[j] = __vadd4(w.c[j], 0x04040404u) | (__vadd4(w.c[4 + j], 0x04040404u) << 4);   // codes -4 .. 3 as 0 .. 7
    o[4] = QML_CAST(uint32_t, __half_as_ushort(__float2half_rn(w.a))) | (QML_CAST(uint32_t, QML_CAST(uint8_t, QML_CAST(int8_t, w.ia))) << 16) |
           (QML_CAST(uint32_t, QML_CAST(uint8_t, QML_CAST(int8_t, w.ib))) << 24);                 // d came from f16: exact
    uint32_t * d = QML_PTR_CAST(uint32_t *, dst + i * fmt<QML_TENSOR_T_Q3_KR>::bb);
#pragma unroll
    for (int j = 0; j < 5; j++)
        d[j] = o[j];
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_decode_block
//  in: type; bytes, values (out, may be NULL)
// out: 1 when the int8 decode kernels read the type, 0 otherwise
//------------------------------------------------------------
int qml_tensor_decode_block(int type, uint32_t * bytes, uint32_t * values)
{
    uint32_t b = 0, v = 0;
    if (type == QML_TENSOR_T_Q3_KR)
        b = fmt<QML_TENSOR_T_Q3_KR>::bb, v = fmt<QML_TENSOR_T_Q3_KR>::bv;
    else if (type == QML_TENSOR_T_IQ2_XXS)
        b = fmt<QML_TENSOR_T_IQ2_XXS>::bb, v = fmt<QML_TENSOR_T_IQ2_XXS>::bv;
    else if (type == QML_TENSOR_T_IQ3_XXS)
        b = fmt<QML_TENSOR_T_IQ3_XXS>::bb, v = fmt<QML_TENSOR_T_IQ3_XXS>::bv;
    else if (type == QML_TENSOR_T_IQ3_S)
        b = fmt<QML_TENSOR_T_IQ3_S>::bb, v = fmt<QML_TENSOR_T_IQ3_S>::bv;
    else if (type == QML_TENSOR_T_IQ4_XS)
        b = fmt<QML_TENSOR_T_IQ4_XS>::bb, v = fmt<QML_TENSOR_T_IQ4_XS>::bv;
    else if (type == QML_TENSOR_T_F32 || type == QML_TENSOR_T_F16 || type == QML_TENSOR_T_BF16 || type == QML_TENSOR_T_MXFP8 || type == QML_TENSOR_T_Q8_0R ||
             !qml_tensor_dequant_block(type, &b, &v))
        return 0;
    if (bytes)
        *bytes = b;
    if (values)
        *values = v;
    return 1;
}

//------------------------------------------------------------
//Func : qml_tensor_repack_type
//  in: type; K; nb1 (out, may be NULL)
// out: the decode copy's type, -1 when none
//------------------------------------------------------------
int qml_tensor_repack_type(int type, uint32_t K, uint64_t * nb1)
{
    if (type != QML_TENSOR_T_Q3_K || !K || K % QK_K)
        return -1;
    if (nb1)
        *nb1 = QML_CAST(uint64_t, K) / 32 * fmt<QML_TENSOR_T_Q3_KR>::bb;
    return QML_TENSOR_T_Q3_KR;
}

//------------------------------------------------------------
//Func : qml_tensor_repack
//  in: type; src, nb1; rows; K; dst; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_repack(int type, const void * src, uint64_t nb1, uint64_t rows, uint32_t K, void * dst, cudaStream_t st)
{
    if (!src || !dst || !rows || qml_tensor_repack_type(type, K, nullptr) < 0 || nb1 < QML_CAST(uint64_t, K) / QK_K * fmt<QML_TENSOR_T_Q3_K>::bb ||
        QML_PTR_CAST(uintptr_t, dst) % 4)
        return QML_TENSOR_E_ARG;
    const uint64_t n = rows * (K / 32);
    q3kr_k<<<QML_CAST(unsigned, (n + 255) / 256), 256, 0, st>>>(QML_PTR_CAST(const uint8_t *, src), nb1, rows, K / 32, QML_PTR_CAST(uint8_t *, dst));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
