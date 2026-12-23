// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_encoder.cu — kernels of the RIG embedding encoder (BERT form: bge-m3): bias + GELU into f16
// GEMM inputs and residual add + LayerNorm (its attention: attention/qml_attention_encoder.cu), with the f16 GEMM plan
// (qml_tensor_gemm_plan_create_f16) the encoder of rig/qml_embed.cpp.
// The VLA vision encoders (engine/vla: ViT, pre-norm) also use the pre-norm residual with LayerScale, heads of 72 and the
// strided f16 row copy.
// Every sum runs in a fixed order (no atomics): the same text gives the same vector bits whatever else is packed with it.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda_fp16.h>

#include <math.h>

namespace
{
//------------------------------------------------------------
//Func : bias_half_k
//out = act(x + bias) as f16, one thread per value
//  in: x, rows, n, bias, gelu; out (out)
// out: none
//------------------------------------------------------------
__global__ void bias_half_k(const float * __restrict__ x, uint32_t rows, uint32_t n, const float * __restrict__ bias, int gelu,
                            __half * __restrict__ out)
{
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < total; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float v = x[i] + (bias ? bias[i % n] : 0.0f);
        if (gelu == 1)
            v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));   // ggml_gelu's form
        else if (gelu == 2)
            v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));                               // torch nn.GELU (erf)
        out[i] = __float2half(v);
    }
}

//------------------------------------------------------------
//Func : add_layernorm_k
//one block per row: h = a + a_bias + b + row into shared memory, mean, variance of h - mean, then scale and shift
//  in: a, a_bias, b, row, d, w, wb, eps; out, out_h (out)
// out: none
//------------------------------------------------------------
__global__ void add_layernorm_k(const float * __restrict__ a, const float * __restrict__ a_bias, const float * b, const float * __restrict__ row,
                                uint32_t d, const float * __restrict__ w, const float * __restrict__ wb, float eps, float * out,
                                __half * __restrict__ out_h)
{
    extern __shared__ float sm[];
    float * h = sm;                       // [d]
    float * red = sm + d;                 // [blockDim.x]
    const uint64_t r0 = QML_CAST(uint64_t, blockIdx.x) * d;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    {
        float v = a[r0 + i];
        if (a_bias)
            v += a_bias[i];
        if (b)
            v += b[r0 + i];
        if (row)
            v += row[i];
        h[i] = v;
        s += v;
    }
    const float mean = block_sum(s, red) / QML_CAST(float, d);
    float q = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    {
        const float c = h[i] - mean;
        q += c * c;
    }
    const float inv = rsqrtf(block_sum(q, red) / QML_CAST(float, d) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    {
        const float v = (h[i] - mean) * inv * w[i] + wb[i];
        out[r0 + i] = v;
        if (out_h)
            out_h[r0 + i] = __float2half(v);
    }
}

constexpr uint32_t k_ln_step = 1024;       // values of a row one step of wide_layernorm_k's 256 threads covers (a float4 each)

//------------------------------------------------------------
//Func : wide_layernorm_k
//add_layernorm_k of a alone, for rows of a multiple of 4 values on 16-byte boundaries: the same sums in the same order (the
//same bits), the row, w and wb read and the result written 16 bytes a thread with every read in flight at once (one value at a
//time waited for memory 48 times on a row of 12,288)
//  in: a, d (at most 12,032, a multiple of 4), w, wb, eps; out (out)
// out: none
//------------------------------------------------------------
__global__ void wide_layernorm_k(const float * __restrict__ a, uint32_t d, const float * __restrict__ w, const float * __restrict__ wb, float eps, float * out)
{
    constexpr uint32_t N = 12288 / k_ln_step;
    extern __shared__ __align__(16) float sm[];
    float * h = sm;                       // [d]
    float * red = sm + d;                 // [blockDim.x]
    const uint32_t t = threadIdx.x, q4 = k_ln_step / 4, n = t < d / 4 ? (d / 4 - 1 - t) / q4 + 1 : 0;   // n: this thread's float4s
    const uint64_t r0 = QML_CAST(uint64_t, blockIdx.x) * d;
    float4 x[N], wv[N], bv[N];
#pragma unroll
    for (uint32_t j = 0; j < N; j++)      // (weights: no kernel writes them)
        if (j < n)
            wv[j] = QML_PTR_CAST(const float4 *, w)[t + j * q4], bv[j] = QML_PTR_CAST(const float4 *, wb)[t + j * q4];
    qml_tensor_griddep_wait();
#pragma unroll
    for (uint32_t j = 0; j < N; j++)
        if (j < n)
            x[j] = QML_PTR_CAST(const float4 *, a + r0)[t + j * q4];
#pragma unroll
    for (uint32_t j = 0; j < N; j++)
        if (j < n)
            QML_PTR_CAST(float4 *, h)[t + j * q4] = x[j];
    __syncthreads();
    float s = 0.0f;
    for (uint32_t i = t; i < d; i += 256)
        s += h[i];
    const float mean = block_sum(s, red) / QML_CAST(float, d);
    float q = 0.0f;
    for (uint32_t i = t; i < d; i += 256)
    {
        const float c = h[i] - mean;
        q += c * c;
    }
    const float inv = rsqrtf(block_sum(q, red) / QML_CAST(float, d) + eps);
    const auto one = [&](float v, float wi, float bi) { return (v - mean) * inv * wi + bi; };
#pragma unroll
    for (uint32_t j = 0; j < N; j++)
        if (j < n)
            QML_PTR_CAST(float4 *, out + r0)[t + j * q4] = make_float4(one(x[j].x, wv[j].x, bv[j].x), one(x[j].y, wv[j].y, bv[j].y),
                                                                      one(x[j].z, wv[j].z, bv[j].z), one(x[j].w, wv[j].w, bv[j].w));
}

//------------------------------------------------------------
//Func : res_layernorm_k
//one block per row: res += ls * (a + a_bias) (when a is given), then out_h = LayerNorm(res) * w + wb as f16 (when w is
//given); sums in a fixed order
//  in: a, a_ld, a_bias, ls, res, d, w, wb, eps; out_h (out)
// out: none
//------------------------------------------------------------
__global__ void res_layernorm_k(const float * __restrict__ a, uint32_t a_ld, const float * __restrict__ a_bias, const float * __restrict__ ls,
                                float * __restrict__ res, uint32_t d, const float * __restrict__ w, const float * __restrict__ wb, float eps,
                                __half * __restrict__ out_h)
{
    extern __shared__ float sm[];
    float * red = sm;                     // [blockDim.x]
    float * x = res + QML_CAST(uint64_t, blockIdx.x) * d;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    {
        float v = x[i];
        if (a)
        {
            float t = a[QML_CAST(uint64_t, blockIdx.x) * a_ld + i] + (a_bias ? a_bias[i] : 0.0f);
            if (ls)
                t *= ls[i];
            v += t;
            x[i] = v;
        }
        s += v;
    }
    if (!w)
        return;
    __syncthreads();                      // this block's res writes before the second read
    const float mean = block_sum(s, red) / QML_CAST(float, d);
    float q = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    {
        const float c = x[i] - mean;
        q += c * c;
    }
    const float inv = rsqrtf(block_sum(q, red) / QML_CAST(float, d) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
        out_h[QML_CAST(uint64_t, blockIdx.x) * d + i] = __float2half((x[i] - mean) * inv * w[i] + wb[i]);
}

//------------------------------------------------------------
//Func : rows_half_k
//dst[r][i] = f16(src[r][i]) with row strides of their own, one thread per value
//  in: src, src_ld, rows, n, dst_ld; dst (out)
// out: none
//------------------------------------------------------------
__global__ void rows_half_k(const float * __restrict__ src, uint32_t src_ld, uint32_t rows, uint32_t n, __half * __restrict__ dst, uint32_t dst_ld)
{
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < total; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / n, c = i % n;
        dst[r * dst_ld + c] = __float2half(src[r * src_ld + c]);
    }
}

//------------------------------------------------------------
//Func : bias_relu_k
//v = max(x + bias, 0); res += v when res is given, else x = v; one thread per value
//  in: x, rows, n, bias, res
// out: none
//------------------------------------------------------------
__global__ void bias_relu_k(float * __restrict__ x, uint32_t rows, uint32_t n, const float * __restrict__ bias, float * __restrict__ res)
{
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < total; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const float v = fmaxf(x[i] + (bias ? bias[i % n] : 0.0f), 0.0f);
        if (res)
            res[i] += v;
        else
            x[i] = v;
    }
}

//------------------------------------------------------------
//Func : heads_rope_k
//one thread per output value pair (i, i + dh / 2) of a head: source head h / group, rotated by the row's position when base > 0
//(RoPE with the halves split, positions as fp32, angle pos / base^(2i / dh)), written as f16 and / or fp32
//  in: src, src_ld, rows, heads (output heads), group, dh, pos0, base; dst, dst_ld, dst32 (out)
// out: none
//------------------------------------------------------------
__global__ void heads_rope_k(const float * __restrict__ src, uint32_t src_ld, uint32_t rows, uint32_t heads, uint32_t group, uint32_t dh,
                             int32_t pos0, float base, __half * __restrict__ dst, float * __restrict__ dst32, uint32_t dst_ld)
{
    const uint32_t half = dh / 2;
    const uint64_t total = QML_CAST(uint64_t, rows) * heads * half;
    for (uint64_t t = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; t < total; t += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t i = QML_CAST(uint32_t, t % half), h = QML_CAST(uint32_t, (t / half) % heads);
        const uint64_t r = t / (QML_CAST(uint64_t, half) * heads);
        const float * s = src + r * src_ld + QML_CAST(uint64_t, h / group) * dh;
        float x1 = s[i], x2 = s[i + half];
        if (base > 0.0f)
        {
            const float ts = powf(base, (2.0f / QML_CAST(float, dh)) * QML_CAST(float, i)), a = QML_CAST(float, pos0 + QML_CAST(int64_t, r)) / ts;
            const float c = cosf(a), sn = sinf(a), y1 = x1 * c - x2 * sn, y2 = x2 * c + x1 * sn;
            x1 = y1, x2 = y2;
        }
        const uint64_t o = r * dst_ld + QML_CAST(uint64_t, h) * dh;
        if (dst)
            dst[o + i] = __float2half(x1), dst[o + i + half] = __float2half(x2);
        if (dst32)
            dst32[o + i] = x1, dst32[o + i + half] = x2;
    }
}
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_heads_rope
//  in: src, src_ld, rows, kv_heads, group, dh, pos0, base; dst, dst32, dst_ld; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_heads_rope(const float * src, uint32_t src_ld, uint32_t rows, uint32_t kv_heads, uint32_t group, uint32_t dh, int32_t pos0,
                                  float base, void * dst, float * dst32, uint32_t dst_ld, cudaStream_t st)
{
    if (!src || (!dst && !dst32) || !rows || !kv_heads || !group || !dh || dh % 2 || src_ld < kv_heads * dh || dst_ld < kv_heads * group * dh)
        return QML_TENSOR_E_ARG;
    const uint64_t total = QML_CAST(uint64_t, rows) * kv_heads * group * (dh / 2);
    const uint32_t blocks = QML_CAST(uint32_t, (total + 255) / 256 < 65535 ? (total + 255) / 256 : 65535);
    heads_rope_k<<<blocks, 256, 0, st>>>(src, src_ld, rows, kv_heads * group, group, dh, pos0, base, QML_PTR_CAST(__half *, dst), dst32, dst_ld);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_bias_relu
//  in: x, rows, n, bias, res; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_bias_relu(float * x, uint32_t rows, uint32_t n, const float * bias, float * res, cudaStream_t st)
{
    if (!x || !rows || !n)
        return QML_TENSOR_E_ARG;
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    const uint32_t blocks = QML_CAST(uint32_t, (total + 255) / 256 < 65535 ? (total + 255) / 256 : 65535);
    bias_relu_k<<<blocks, 256, 0, st>>>(x, rows, n, bias, res);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_bias_half
//  in: x, rows, n, bias, gelu; out; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_bias_half(const float * x, uint32_t rows, uint32_t n, const float * bias, int gelu, void * out, cudaStream_t st)
{
    if (!x || !out || !rows || !n)
        return QML_TENSOR_E_ARG;
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    const uint32_t blocks = QML_CAST(uint32_t, (total + 255) / 256 < 65535 ? (total + 255) / 256 : 65535);
    bias_half_k<<<blocks, 256, 0, st>>>(x, rows, n, bias, gelu, QML_PTR_CAST(__half *, out));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_add_layernorm
//  in: a, a_bias, b, row, rows, d, w, wb, eps; out, out_h; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_add_layernorm(const float * a, const float * a_bias, const float * b, const float * row, uint32_t rows, uint32_t d,
                                     const float * w, const float * wb, float eps, float * out, void * out_h, cudaStream_t st)
{
    if (!a || !w || !wb || !out || !rows || !d || d > 12032)        // (d + 256) floats in the 48 KiB a block has unasked
        return QML_TENSOR_E_ARG;
    const uint32_t th = 256;
    const auto a16 = [](const void * p) { return QML_PTR_CAST(uintptr_t, p) % 16 == 0; };
    if (!a_bias && !b && !row && !out_h && d % 4 == 0 && a16(a) && a16(w) && a16(wb) && a16(out))
        qml_tensor_launch(wide_layernorm_k, dim3(rows), dim3(th), (d + th) * sizeof(float), st, a, d, w, wb, eps, out);
    else
        add_layernorm_k<<<rows, th, (d + th) * sizeof(float), st>>>(a, a_bias, b, row, d, w, wb, eps, out, QML_PTR_CAST(__half *, out_h));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_res_layernorm
//  in: a, a_ld, a_bias, ls, res, rows, d, w, wb, eps; out_h; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_res_layernorm(const float * a, uint32_t a_ld, const float * a_bias, const float * ls, float * res, uint32_t rows, uint32_t d,
                                     const float * w, const float * wb, float eps, void * out_h, cudaStream_t st)
{
    if (!res || !rows || !d || (a && a_ld < d) || (w && (!wb || !out_h)) || (!a && !w))
        return QML_TENSOR_E_ARG;
    const uint32_t th = 256;
    res_layernorm_k<<<rows, th, th * sizeof(float), st>>>(a, a_ld, a_bias, ls, res, d, w, wb, eps, QML_PTR_CAST(__half *, out_h));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_rows_half
//  in: src, src_ld, rows, n; dst, dst_ld; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_rows_half(const float * src, uint32_t src_ld, uint32_t rows, uint32_t n, void * dst, uint32_t dst_ld, cudaStream_t st)
{
    if (!src || !dst || !rows || !n || src_ld < n || dst_ld < n)
        return QML_TENSOR_E_ARG;
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    const uint32_t blocks = QML_CAST(uint32_t, (total + 255) / 256 < 65535 ? (total + 255) / 256 : 65535);
    rows_half_k<<<blocks, 256, 0, st>>>(src, src_ld, rows, n, QML_PTR_CAST(__half *, dst), dst_ld);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
