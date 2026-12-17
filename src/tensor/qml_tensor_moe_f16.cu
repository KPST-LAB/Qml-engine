// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_moe_f16.cu — the expert block of a decode step for F16 / BF16 expert weights (tensor/qml_tensor.h,
// qml_tensor_moe_f16). qml_tensor_moe_decode reads GGUF blocks against the int8 codes of the row and takes no 16-bit weights; the
// weight-major block (qml_tensor_moe_small) is made for tens of rows and launches every expert's tiles for one token (H200,
// Qwen3-30B-A3B BF16: 18.9 ms per token against 5.5 on ggml). Here only the selected experts' rows are read:
//   gateup_k  block = (token, slot, 32 rows of the expert's width), a warp per row: gate . x and up . x in fp32 over 16-byte
//             loads of the weight (lane l the 8-value groups l, l + 32, ...), butterflies, silu(g) u as ggml_swiglu
//   down_k    block = (token, 8 output rows), a warp per row: down_e . act for each slot in order, h += w_0 y_0 + w_1 y_1 + ...
//             (each product rounded, the adds in slot order, as ggml's mul and adds)
// MXFP8 weights (blocks of an E8M0 byte and 32 E4M3 values, 33 bytes: rows not 16-byte aligned) on their own pair of kernels:
//   gateup_mx_k / down_mx_k  MXFP8 rows (QML_TENSOR_T_MXFP8: the scales, then the values): a warp per row as above, lane l the
//             16-value groups l, l + 32, ... (16-byte loads), E4M3 to fp16 by the hardware conversion (exact), 16 products
//             added in order, that sum times its block's 2^(e - 127)
// Every sum has an order set by the shapes: a token's bits do not depend on the other tokens of the step, and the launch
// allocates nothing (CUDA graph capture).

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_act.cuh"
#include "tensor/qml_tensor_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace
{
constexpr uint32_t k_rows = 32;          // gate / up rows per block (a warp each)
constexpr uint32_t k_out = 8;            // down rows per block (a warp each)
constexpr uint32_t k_mx_rows = 8;        // MXFP8: gate / up rows per block (a warp each)

//------------------------------------------------------------
//Func : act_of
//  in: p — act_beta, act_value_beta; g, u — gate and up sums
// out: the activation (act_beta 0: as ggml_swiglu; act_beta > 0: SiTU-GLU)
//------------------------------------------------------------
__device__ __forceinline__ float act_of(const qml_tensor_moe_f16_t & p, float g, float u)
{
    if (p.act_beta > 0.0f)
        return __fmul_rn(situ_of(g, p.act_beta), soft_cap_of(u, p.act_value_beta));
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}

//------------------------------------------------------------
//Func : wsum32
//  in: v — this lane's part
// out: the warp's sum (butterfly, the same order on every lane)
//------------------------------------------------------------
__device__ __forceinline__ float wsum32(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

//------------------------------------------------------------
//Func : dot8
//eight 16-bit weights (one 16-byte load) times eight fp32 values, added to acc in order
//  in: T — QML_TENSOR_T_F16 / QML_TENSOR_T_BF16; q — the weights; x — 8 values; acc
// out: acc after the 8 products
//------------------------------------------------------------
template <int T> __device__ __forceinline__ float dot8(const uint4 q, const float * x, float acc)
{
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const unsigned short h = QML_CAST(unsigned short, w[i / 2] >> (16 * (i & 1)));
        float v;
        if constexpr (T == QML_TENSOR_T_F16)
        {
            __half_raw r;
            r.x = h;
            v = __half2float(__half(r));
        }
        else
            v = __uint_as_float(QML_CAST(uint32_t, h) << 16);
        acc = __fmaf_rn(v, x[i], acc);
    }
    return acc;
}

//------------------------------------------------------------
//Func : gateup_k
//block (pair = token s, slot j; rows r0 .. r0 + 31 of the expert's width): warp w takes row r0 + w: g = gate_e[r] . x[s],
//u = up_e[r] . x[s], act[pair][r] = silu(g) * u
//  in: p
// out: none (act)
//------------------------------------------------------------
template <int T> __global__ void __launch_bounds__(k_rows * 32) gateup_k(qml_tensor_moe_f16_t p)
{
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, rb = p.F / k_rows;
    const uint32_t pair = blockIdx.x / rb, r = (blockIdx.x % rb) * k_rows + wi, s = pair / p.top_k;
    const int32_t e = __ldg(p.ids + pair);
    const uint8_t * gr = QML_PTR_CAST(const uint8_t *, p.gate) + QML_CAST(uint64_t, e) * p.gate_nb2 + QML_CAST(uint64_t, r) * p.gate_nb1;
    const uint8_t * ur = QML_PTR_CAST(const uint8_t *, p.up) + QML_CAST(uint64_t, e) * p.up_nb2 + QML_CAST(uint64_t, r) * p.up_nb1;
    const float * x = p.x + QML_CAST(uint64_t, s) * p.x_rs;
    float g = 0.0f, u = 0.0f;
    for (uint32_t q = lane; q < p.E / 8; q += 32)
    {
        const float4 a = __ldg(QML_PTR_CAST(const float4 *, x + q * 8)), b = __ldg(QML_PTR_CAST(const float4 *, x + q * 8) + 1);
        const float xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        g = dot8<T>(__ldg(QML_PTR_CAST(const uint4 *, gr) + q), xv, g);
        u = dot8<T>(__ldg(QML_PTR_CAST(const uint4 *, ur) + q), xv, u);
    }
    g = wsum32(g);
    u = wsum32(u);
    if (lane == 0)
        p.act[QML_CAST(uint64_t, pair) * p.F + r] = act_of(p, g, u);
}

//------------------------------------------------------------
//Func : down_k
//block (token s, output rows r0 .. r0 + 7): warp w takes row r = r0 + w: y_j = down_e(j)[r] . act[(s, j)] for each slot j in
//order, h[s][r] += w_0 y_0 + w_1 y_1 + ... (each product rounded, the adds in slot order)
//  in: p
// out: none (h)
//------------------------------------------------------------
template <int T> __global__ void __launch_bounds__(k_out * 32) down_k(qml_tensor_moe_f16_t p)
{
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, ob = p.E / k_out;
    const uint32_t s = blockIdx.x / ob, r = (blockIdx.x % ob) * k_out + wi;
    float o = 0.0f;
    for (uint32_t j = 0; j < p.top_k; j++)
    {
        const uint32_t pair = s * p.top_k + j;
        const int32_t e = __ldg(p.ids + pair);
        const uint8_t * dr = QML_PTR_CAST(const uint8_t *, p.down) + QML_CAST(uint64_t, e) * p.down_nb2 + QML_CAST(uint64_t, r) * p.down_nb1;
        const float * a = p.act + QML_CAST(uint64_t, pair) * p.F;
        float y = 0.0f;
        for (uint32_t q = lane; q < p.F / 8; q += 32)
        {
            const float4 a0 = *(QML_PTR_CAST(const float4 *, a + q * 8)), a1 = *(QML_PTR_CAST(const float4 *, a + q * 8) + 1);
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            y = dot8<T>(__ldg(QML_PTR_CAST(const uint4 *, dr) + q), av, y);
        }
        y = wsum32(y);
        const float t = __fmul_rn(__ldg(p.weights + pair), y);
        o = j ? __fadd_rn(o, t) : t;
    }
    if (lane == 0)
    {
        float * h = p.h + QML_CAST(uint64_t, s) * p.h_rs + r;
        *h = __fadd_rn(*h, o);
    }
}

//------------------------------------------------------------
//Func : mx_dot16
//16 MXFP8 values (one 16-byte load, half a block) times 16 fp32 values: the products added in order from 0 (E4M3 to fp16 by
//the hardware conversion, exact), that sum times the block's scale (a power of two: exact) added to acc
//  in: q — the 16 values; sc — the block's 2^(e - 127); x — 16 values (16-byte aligned); acc
// out: acc after the 16 values
//------------------------------------------------------------
__device__ __forceinline__ float mx_dot16(const uint4 q, float sc, const float * x, float acc)
{
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const float4 xv = *(QML_PTR_CAST(const float4 *, x) + i);
        const float2 f01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(QML_CAST(__nv_fp8x2_storage_t, w[i] & 0xffffu), __NV_E4M3)));
        const float2 f23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(QML_CAST(__nv_fp8x2_storage_t, w[i] >> 16), __NV_E4M3)));
        s = __fmaf_rn(f01.x, xv.x, s);
        s = __fmaf_rn(f01.y, xv.y, s);
        s = __fmaf_rn(f23.x, xv.z, s);
        s = __fmaf_rn(f23.y, xv.w, s);
    }
    return __fmaf_rn(s, sc, acc);
}

//------------------------------------------------------------
//Func : mx_row
//row . x for a QML_TENSOR_T_MXFP8 row of K values (scales, then values 16-byte aligned): lane l the 16-value groups l, l + 32,
//... in order (coalesced 16-byte loads), then the warp's sum
//  in: row; K; x — K values (16-byte aligned); lane
// out: the dot product (every lane)
//------------------------------------------------------------
__device__ __forceinline__ float mx_row(const uint8_t * row, uint32_t K, const float * x, uint32_t lane)
{
    const uint4 * v = QML_PTR_CAST(const uint4 *, row + (K / 32 + 15) / 16 * 16);
    float acc = 0.0f;
    for (uint32_t q = lane; q < K / 16; q += 32)
        acc = mx_dot16(__ldg(v + q), e8m0_full(__ldg(row + q / 2)), x + q * 16, acc);
    return wsum32(acc);
}

//------------------------------------------------------------
//Func : gateup_mx_k
//as gateup_k for MXFP8 weights: block (pair, rows r0 .. r0 + 7), warp w takes row r0 + w
//  in: p
// out: none (act)
//------------------------------------------------------------
__global__ void __launch_bounds__(k_mx_rows * 32) gateup_mx_k(qml_tensor_moe_f16_t p)
{
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, rb = p.F / k_mx_rows;
    const uint32_t pair = blockIdx.x / rb, r = (blockIdx.x % rb) * k_mx_rows + wi, s = pair / p.top_k;
    const int32_t e = __ldg(p.ids + pair);
    const uint8_t * gr = QML_PTR_CAST(const uint8_t *, p.gate) + QML_CAST(uint64_t, e) * p.gate_nb2 + QML_CAST(uint64_t, r) * p.gate_nb1;
    const uint8_t * ur = QML_PTR_CAST(const uint8_t *, p.up) + QML_CAST(uint64_t, e) * p.up_nb2 + QML_CAST(uint64_t, r) * p.up_nb1;
    const float * x = p.x + QML_CAST(uint64_t, s) * p.x_rs;
    const float g = mx_row(gr, p.E, x, lane), u = mx_row(ur, p.E, x, lane);
    if (lane == 0)
        p.act[QML_CAST(uint64_t, pair) * p.F + r] = act_of(p, g, u);
}

//------------------------------------------------------------
//Func : down_mx_k
//as down_k for MXFP8 weights
//  in: p
// out: none (h)
//------------------------------------------------------------
__global__ void __launch_bounds__(k_out * 32) down_mx_k(qml_tensor_moe_f16_t p)
{
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, ob = p.E / k_out;
    const uint32_t s = blockIdx.x / ob, r = (blockIdx.x % ob) * k_out + wi;
    float o = 0.0f;
    for (uint32_t j = 0; j < p.top_k; j++)
    {
        const uint32_t pair = s * p.top_k + j;
        const int32_t e = __ldg(p.ids + pair);
        const uint8_t * dr = QML_PTR_CAST(const uint8_t *, p.down) + QML_CAST(uint64_t, e) * p.down_nb2 + QML_CAST(uint64_t, r) * p.down_nb1;
        const float y = mx_row(dr, p.F, p.act + QML_CAST(uint64_t, pair) * p.F, lane);
        const float t = __fmul_rn(__ldg(p.weights + pair), y);
        o = j ? __fadd_rn(o, t) : t;
    }
    if (lane == 0)
    {
        float * h = p.h + QML_CAST(uint64_t, s) * p.h_rs + r;
        *h = __fadd_rn(*h, o);
    }
}

//------------------------------------------------------------
//Func : launch
//  in: T; p; st
// out: status
//------------------------------------------------------------
template <int T> qml_tensor_status_t launch(const qml_tensor_moe_f16_t & p, cudaStream_t st)
{
    if constexpr (T == QML_TENSOR_T_MXFP8)
    {
        gateup_mx_k<<<p.S * p.top_k * (p.F / k_mx_rows), k_mx_rows * 32, 0, st>>>(p);
        down_mx_k<<<p.S * (p.E / k_out), k_out * 32, 0, st>>>(p);
    }
    else
    {
        gateup_k<T><<<p.S * p.top_k * (p.F / k_rows), k_rows * 32, 0, st>>>(p);
        down_k<T><<<p.S * (p.E / k_out), k_out * 32, 0, st>>>(p);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_moe_f16
//  in: p; st
// out: status (QML_TENSOR_E_ARG: type, sizes or alignment refused)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_f16(const qml_tensor_moe_f16_t * p, cudaStream_t st)
{
    const bool mx = p && p->w_type == QML_TENSOR_T_MXFP8;
    if (!p || (p->w_type != QML_TENSOR_T_F16 && p->w_type != QML_TENSOR_T_BF16 && !mx) || !p->S || !p->top_k || !p->E || !p->F || p->E % 8 ||
        p->F % k_rows || p->E % k_out || !p->gate || !p->up || !p->down || !p->x || !p->ids || !p->weights || !p->act || !p->h || p->x_rs % 4 ||
        !(p->act_beta >= 0.0f) || (p->act_beta > 0.0f && !(p->act_value_beta > 0.0f)) ||
        (QML_PTR_CAST(uintptr_t, p->x) | QML_PTR_CAST(uintptr_t, p->act)) % 16)
        return QML_TENSOR_E_ARG;
    if ((QML_PTR_CAST(uintptr_t, p->gate) | QML_PTR_CAST(uintptr_t, p->up) | QML_PTR_CAST(uintptr_t, p->down) | p->gate_nb1 | p->gate_nb2 | p->up_nb1 |
         p->up_nb2 | p->down_nb1 | p->down_nb2) % 16)
        return QML_TENSOR_E_ARG;
    if (mx)
    {
        const uint64_t re = (p->E / 32 + 15) / 16 * 16 + p->E, rf = (p->F / 32 + 15) / 16 * 16 + p->F;   // bytes of a row of E / F values
        return p->E % 32 || p->gate_nb1 < re || p->up_nb1 < re || p->down_nb1 < rf ? QML_TENSOR_E_ARG : launch<QML_TENSOR_T_MXFP8>(*p, st);
    }
    return p->w_type == QML_TENSOR_T_F16 ? launch<QML_TENSOR_T_F16>(*p, st) : launch<QML_TENSOR_T_BF16>(*p, st);
}
