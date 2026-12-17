// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_act.cuh — activations shared by kernels that must give the same bits: the element-wise pass
// (QML_TENSOR_EW_F_*), the gated matvec ops (QML_TENSOR_MV_SWIGLU / GEGLU / SITUGLU) and the expert kernels use one definition each
#ifndef QML_TENSOR_ACT_CUH
#define QML_TENSOR_ACT_CUH

#include "tensor/qml_tensor.h"
#include <cuda_runtime.h>
#include <stdint.h>

//------------------------------------------------------------
//Func : is_gated
//  in: op — qml_tensor_mv_op_t
// out: true for the ops with a gate and an up weight (SWIGLU, GEGLU)
//------------------------------------------------------------
__host__ __device__ constexpr bool is_gated(uint32_t op)
{
    return op == QML_TENSOR_MV_SWIGLU || op == QML_TENSOR_MV_GEGLU || op == QML_TENSOR_MV_SITUGLU;
}

//------------------------------------------------------------
//Func : silu_of
//  in: a
// out: a / (1 + exp(-a)), as ggml_silu
//------------------------------------------------------------
__device__ __forceinline__ float silu_of(float a)
{
    return __fdiv_rn(a, __fadd_rn(1.0f, expf(-a)));
}

//------------------------------------------------------------
//Func : gelu_of
//  in: b
// out: 0.5 b (1 + tanh(sqrt(2 / pi) b (1 + 0.044715 b^2))), as ggml_gelu (the tanh form)
//------------------------------------------------------------
__device__ __forceinline__ float gelu_of(float b)
{
    return 0.5f * b * (1.0f + tanhf(0.79788456080286535587989211986876f * b * (1.0f + 0.044715f * b * b)));
}

//------------------------------------------------------------
//Func : situ_of
//  in: g — gate value; beta — its limit
// out: beta tanh(g / beta) sigmoid(g) in fp32 (Raon-1 mini situ_glu's gate)
//------------------------------------------------------------
__device__ __forceinline__ float situ_of(float g, float beta)
{
    return __fmul_rn(__fmul_rn(beta, tanhf(__fdiv_rn(g, beta))), __frcp_rn(__fadd_rn(1.0f, expf(-g))));
}

//------------------------------------------------------------
//Func : soft_cap_of
//  in: v — value; beta — its limit
// out: beta tanh(v / beta) (Raon-1 mini situ_glu's value)
//------------------------------------------------------------
__device__ __forceinline__ float soft_cap_of(float v, float beta)
{
    return __fmul_rn(beta, tanhf(__fdiv_rn(v, beta)));
}

#endif // QML_TENSOR_ACT_CUH
