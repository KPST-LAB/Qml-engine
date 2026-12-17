// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_reduce.cuh — sums over a warp and over a block in a fixed order, shared by the kernels of
// libqml_tensor that had their own copies (the same order and bits as those copies). qml_tensor_pass.cu keeps its block sum
// of another order (each warp by a shuffle tree, then the warps' sums by thread 0).
#ifndef QML_TENSOR_REDUCE_CUH
#define QML_TENSOR_REDUCE_CUH
#include "qml/qml_platform.h"
#include <stdint.h>

namespace
{
//------------------------------------------------------------
//Func : warp_sum
//sum of the 32 lanes' values, the same butterfly order on every call
//  in: v — this lane's value
// out: the sum (every lane)
//------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

//------------------------------------------------------------
//Func : block_sum
//sum over a block in a fixed order: each thread's value into shared memory, then a halving tree (blockDim.x a power of two)
//  in: v — this thread's value; sh — shared scratch of blockDim.x floats
// out: the sum (every thread)
//------------------------------------------------------------
__device__ inline float block_sum(float v, float * sh)
{
    sh[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
            sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
}   // namespace

#endif
