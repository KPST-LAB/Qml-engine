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
//Func : warp_sums
//M values' sums over each group of W lanes (warp_sum's tree each: the same bits) by one tree: from the first level each half of
//the lanes goes on with half of the values still there, its partner lane giving the other addend, so M values take
//M - 1 + log2(W / M) exchanges instead of M log2(W)
//  in: M, W — powers of two, M <= W <= 32; v — [M] this lane's values (overwritten)
// out: the sum of value (lane % W) / (W / M)
//------------------------------------------------------------
template <int W = 32, size_t M> __device__ __forceinline__ float warp_sums(float (&v)[M])
{
    const int lane = threadIdx.x & 31;
    int n = QML_CAST(int, M);
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1)
    {
        if (n > 1)
        {
            const bool up = (lane & o) != 0;
            n >>= 1;
#pragma unroll
            for (int i = 0; i < QML_CAST(int, M) / 2; i++)
                if (i < n)
                {
                    const float keep = up ? v[i + n] : v[i], give = up ? v[i] : v[i + n];
                    v[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, give, o));
                }
        }
        else
            v[0] = __fadd_rn(v[0], __shfl_xor_sync(0xffffffffu, v[0], o));
    }
    return v[0];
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
