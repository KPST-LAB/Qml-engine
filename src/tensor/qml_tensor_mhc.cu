// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_mhc.cu — multi-stream residual (Raon-mHC): the selector of a site, the branch input it takes from
// the streams and the write-back of the branch output with the stream mixing (qml_tensor_mhc_t in qml_tensor.h has the
// equations). One block per row; the selector's products are fp32 sums over the flattened streams.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_reduce.cuh"
#include "tensor/qml_tensor_launch.cuh"

#include <cuda_bf16.h>
#include <cstdlib>
#include <algorithm>

namespace
{
constexpr int NT = 256;          // threads per block
constexpr int MAXN = 8;          // streams
constexpr int MAXZ = 2 * MAXN + (MAXN - 1) * (MAXN - 1);   // selector outputs
constexpr uint32_t k_few_rows = 64;  // rows up to which the selector runs one block per product (decode batches)

//------------------------------------------------------------
//Func : w_at
//one selector weight as fp32
//  in: w — row; type — QML_TENSOR_T_F32 or QML_TENSOR_T_BF16; i — index
// out: the value
//------------------------------------------------------------
__device__ inline float w_at(const void * w, int type, uint32_t i)
{
    if (type == QML_TENSOR_T_F32)
        return QML_PTR_CAST(const float *, w)[i];
    return __bfloat162float(QML_PTR_CAST(const __nv_bfloat16 *, w)[i]);
}

//------------------------------------------------------------
//Func : coef_of
//a row's coefficients from its selector outputs: pre and post gates (sigmoid), the stream mix (Helmert basis, scaled to
//stay doubly stochastic, blended with the identity by sigmoid(mix))
//  in: n — streams; z — the selector outputs times the row's inverse RMS (2 n + (n - 1)^2); the site's biases and scales
// out: cf — [pre n | post n | mix n x n]
//------------------------------------------------------------
__device__ void coef_of(uint32_t n, const float * z, const float * b_pre, const float * b_post, const float * b_res, const float * s_pre,
                        const float * s_post, const float * s_res, const float * mix, float post_factor, float * cf)
{
    const uint32_t nm = n - 1;
    for (uint32_t i = 0; i < n; i++)
    {
        cf[i] = 1.f / (1.f + expf(-(s_pre[0] * z[i] + b_pre[i])));
        cf[n + i] = post_factor / (1.f + expf(-(s_post[0] * z[n + i] + b_post[i])));
    }
    // Helmert basis Q [n][n - 1]: column k (1-based) has 1 on rows < k and -k on row k, over sqrt(k (k + 1))
    float Q[MAXN][MAXN - 1];
    for (uint32_t k = 1; k < n; k++)
    {
        const float s = rsqrtf(QML_CAST(float, k) * (QML_CAST(float, k) + 1.f));
        for (uint32_t i = 0; i < n; i++)
            Q[i][k - 1] = i < k ? s : i == k ? -QML_CAST(float, k) * s : 0.f;
    }
    float Em[MAXN][MAXN], rho = 0.f;
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t jj = 0; jj < n; jj++)
        {
            float e = 0.f;
            for (uint32_t mi = 0; mi < nm; mi++)
                for (uint32_t k = 0; k < nm; k++)
                    e += Q[i][mi] * (s_res[0] * z[2 * n + mi * nm + k] + b_res[mi * nm + k]) * Q[jj][k];
            Em[i][jj] = e;
            const float B = 0.5f * ((i == jj ? 1.f : 0.f) + 1.f / QML_CAST(float, n));
            rho = fmaxf(rho, -e / B);
        }
    const float gamma = 1.f / (1.f + expf(-mix[0]));
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t jj = 0; jj < n; jj++)
        {
            const float I = i == jj ? 1.f : 0.f, B = 0.5f * (I + 1.f / QML_CAST(float, n));
            cf[2 * n + i * n + jj] = (1.f - gamma) * I + gamma * (B + Em[i][jj] / (1.f + rho));
        }
}

//------------------------------------------------------------
//Func : mhc_route_k
//one block per row: the selector outputs, the coefficients (thread 0), then h and a
//  in: the site's fields (qml_tensor_mhc_t)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) mhc_route_k(const float * x, uint32_t n, uint32_t E, int w_type, const void * w_pre, const void * w_post,
                                                 const void * w_res, const float * b_pre, const float * b_post, const float * b_res,
                                                 const float * s_pre, const float * s_post, const float * s_res, const float * mix, float post_factor,
                                                 float eps, float * coef, float * h, uint64_t h_rs, float * a)
{
    __shared__ float sh[NT];
    __shared__ float z[MAXZ];
    __shared__ float cf[2 * MAXN + MAXN * MAXN];
    const uint32_t row = blockIdx.x, tid = threadIdx.x, NE = n * E, nm = n - 1;
    const float * xr = x + QML_CAST(size_t, row) * NE;
    if (w_pre)
    {
        float ss = 0.f;
        for (uint32_t i = tid; i < NE; i += NT)
            ss += xr[i] * xr[i];
        const float inv = rsqrtf(block_sum(ss, sh) / QML_CAST(float, NE) + eps);
        const uint32_t nz = 2 * n + nm * nm;
        for (uint32_t j = 0; j < nz; j++)
        {
            const void * w = j < n ? w_pre : j < 2 * n ? w_post : w_res;
            const size_t at = QML_CAST(size_t, j < n ? j : j < 2 * n ? j - n : j - 2 * n) * NE;
            float acc = 0.f;
            for (uint32_t i = tid; i < NE; i += NT)
                acc += w_at(w, w_type, QML_CAST(uint32_t, at + i)) * xr[i];
            const float s = block_sum(acc, sh);
            if (tid == 0)
                z[j] = s * inv;
        }
        __syncthreads();
        if (tid == 0)
        {
            coef_of(n, z, b_pre, b_post, b_res, s_pre, s_post, s_res, mix, post_factor, cf);
            float * cr = coef + QML_CAST(size_t, row) * (2 * n + n * n);
            for (uint32_t i = 0; i < 2 * n + n * n; i++)
                cr[i] = cf[i];
        }
        __syncthreads();
    }
    float * hr = h + QML_CAST(size_t, row) * h_rs;
    float * ar = a + QML_CAST(size_t, row) * E;
    const float mean = 1.f / QML_CAST(float, n);
    for (uint32_t e = tid; e < E; e += NT)
    {
        float s = 0.f;
        for (uint32_t i = 0; i < n; i++)
            s += (w_pre ? cf[i] : mean) * xr[QML_CAST(size_t, i) * E + e];
        hr[e] = s;
        ar[e] = s;
    }
}

//------------------------------------------------------------
//Func : sel_dot_k
//the selector products of few rows, one block per (output, row): block j < 2 n + (n - 1)^2 writes w_j . x_row, the last
//block the row's sum of squares, into the row's coef entries (the same sums, in the same order, as mhc_route_k)
//  in: the site's fields (qml_tensor_mhc_t)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) sel_dot_k(const float * x, uint32_t n, uint32_t E, int w_type, const void * w_pre, const void * w_post,
                                                const void * w_res, float * coef)
{
    __shared__ float sh[NT];
    const uint32_t j = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, NE = n * E, nz = 2 * n + (n - 1) * (n - 1);
    const float * xr = x + QML_CAST(size_t, row) * NE;
    float acc = 0.f;
    if (j < nz)
    {
        const void * w = j < n ? w_pre : j < 2 * n ? w_post : w_res;
        const size_t at = QML_CAST(size_t, j < n ? j : j < 2 * n ? j - n : j - 2 * n) * NE;
        for (uint32_t i = tid; i < NE; i += NT)
            acc += w_at(w, w_type, QML_CAST(uint32_t, at + i)) * xr[i];
    }
    else
        for (uint32_t i = tid; i < NE; i += NT)
            acc += xr[i] * xr[i];
    const float s = block_sum(acc, sh);
    if (tid == 0)
        coef[QML_CAST(size_t, row) * (2 * n + n * n) + j] = s;
}

//------------------------------------------------------------
//Func : sel_coef_k
//one block per row after sel_dot_k: the coefficients from the row's sums (overwriting them; coef_of as mhc_route_k)
//  in: the site's fields (qml_tensor_mhc_t)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(32) sel_coef_k(uint32_t n, uint32_t E, const float * b_pre, const float * b_post, const float * b_res,
                                                 const float * s_pre, const float * s_post, const float * s_res, const float * mix,
                                                 float post_factor, float eps, float * coef)
{
    __shared__ float z[MAXZ + 1];
    const uint32_t row = blockIdx.x, nm = n - 1, nz = 2 * n + nm * nm;
    float * cr = coef + QML_CAST(size_t, row) * (2 * n + n * n);
    for (uint32_t j = threadIdx.x; j <= nz; j += 32)
        z[j] = cr[j];
    __syncwarp();
    if (threadIdx.x != 0)
        return;
    const float inv = rsqrtf(z[nz] / QML_CAST(float, n * E) + eps);
    for (uint32_t j = 0; j < nz; j++)
        z[j] = z[j] * inv;
    float cf[2 * MAXN + MAXN * MAXN];
    coef_of(n, z, b_pre, b_post, b_res, s_pre, s_post, s_res, mix, post_factor, cf);
    for (uint32_t i = 0; i < 2 * n + n * n; i++)
        cr[i] = cf[i];
}

//------------------------------------------------------------
//Func : sel_in_k
//the branch input of few rows after sel_coef_k (or the mean without a selector), blocks over (values, rows)
//  in: the site's fields (qml_tensor_mhc_t); sel — 0: no selector
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) sel_in_k(const float * x, uint32_t n, uint32_t E, int sel, const float * coef, float * h, uint64_t h_rs,
                                               float * a)
{
    const uint32_t row = blockIdx.y, e = blockIdx.x * NT + threadIdx.x;
    if (e >= E)
        return;
    const float * xr = x + QML_CAST(size_t, row) * n * E;
    const float * cr = coef + QML_CAST(size_t, row) * (2 * n + n * n);
    const float mean = 1.f / QML_CAST(float, n);
    float s = 0.f;
    for (uint32_t i = 0; i < n; i++)
        s += (sel ? cr[i] : mean) * xr[QML_CAST(size_t, i) * E + e];
    h[QML_CAST(size_t, row) * h_rs + e] = s;
    a[QML_CAST(size_t, row) * E + e] = s;
}

//------------------------------------------------------------
//Func : x_at / x_put / x8_at
//a stream value read or written in the streams' type (qml_tensor_mhc_t.x_type), and 8 values at once (16 bytes of bf16)
//  in: x — the streams; i — the value's place; xb — 1: bf16 streams; v; a, b (out)
// out: the value (x_at)
//------------------------------------------------------------
__device__ __forceinline__ float x_at(const float * x, size_t i, int xb)
{
    return xb ? __bfloat162float((QML_PTR_CAST(const __nv_bfloat16 *, x))[i]) : x[i];
}

__device__ __forceinline__ void x_put(float * x, size_t i, float v, int xb)
{
    if (xb)
        (QML_PTR_CAST(__nv_bfloat16 *, x))[i] = __float2bfloat16_rn(v);
    else
        x[i] = v;
}

__device__ __forceinline__ void x8_at(const float * x, size_t i, int xb, float4 & a, float4 & b)
{
    if (xb)
    {
        const uint4 u = *QML_PTR_CAST(const uint4 *, QML_PTR_CAST(const __nv_bfloat16 *, x) + i);
        const float2 f0 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.x)), f1 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.y));
        const float2 f2 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.z)), f3 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.w));
        a = make_float4(f0.x, f0.y, f1.x, f1.y), b = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    else
        a = *QML_PTR_CAST(const float4 *, x + i), b = *QML_PTR_CAST(const float4 *, x + i + 4);
}

//------------------------------------------------------------
//Func : x4_at
//4 stream values at once (x8_at's types)
//  in: x, i, xb — as x8_at
// out: the values
//------------------------------------------------------------
__device__ __forceinline__ float4 x4_at(const float * x, size_t i, int xb)
{
    if (!xb)
        return *QML_PTR_CAST(const float4 *, x + i);
    const uint2 u = *QML_PTR_CAST(const uint2 *, QML_PTR_CAST(const __nv_bfloat16 *, x) + i);
    const float2 f0 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.x)), f1 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

//------------------------------------------------------------
//Func : mhc_mix_k
//blocks over (values, rows): every stream value from the row's coefficients, the old streams and h - a
//  in: the site's fields (qml_tensor_mhc_t); sel — 0: no selector (every stream += h - a)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) mhc_mix_k(float * x, uint32_t n, uint32_t E, int sel, const float * coef, const float * h, uint64_t h_rs,
                                               const float * a, int xb)
{
    const uint32_t row = blockIdx.y;
    const size_t xo = QML_CAST(size_t, row) * n * E;
    const float * hr = h + QML_CAST(size_t, row) * h_rs;
    const float * ar = a + QML_CAST(size_t, row) * E;
    const float * cr = sel ? coef + QML_CAST(size_t, row) * (2 * n + n * n) : nullptr;
    for (uint32_t e = blockIdx.x * NT + threadIdx.x; e < E; e += NT * gridDim.x)
    {
        const float o = hr[e] - ar[e];
        float xs[MAXN];
        for (uint32_t i = 0; i < n; i++)
            xs[i] = x_at(x, xo + QML_CAST(size_t, i) * E + e, xb);
        for (uint32_t i = 0; i < n; i++)
        {
            float s = xs[i] + o;
            if (sel)
            {
                s = cr[n + i] * o;
                for (uint32_t j = 0; j < n; j++)
                    s += cr[2 * n + i * n + j] * xs[j];
            }
            x_put(x, xo + QML_CAST(size_t, i) * E + e, s, xb);
        }
    }
}

//------------------------------------------------------------
//Func : g_stride
//floats per row of a gated site's workspace: normed streams, gates, low-rank values, inject values
//  in: n, E, rank
// out: the row stride
//------------------------------------------------------------
__host__ __device__ inline uint32_t g_stride(uint32_t n, uint32_t E, uint32_t rank)
{
    return 2 * n * E + rank + 4 * ((n + 3) / 4);
}

//------------------------------------------------------------
//Func : g_norm_k
//block per (stream, row): the stream's RMS norm times its weights into the workspace's normed rows
//  in: x [rows][n][E]; norm_w [n E]; eps; ws, wst — workspace and its row stride
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) g_norm_k(const float * x, uint32_t n, uint32_t E, const float * norm_w, float eps, float * ws, uint32_t wst)
{
    const uint32_t i = blockIdx.x, row = blockIdx.y;
    const float * xr = x + (QML_CAST(size_t, row) * n + i) * E;
    float ss = 0.f;
    for (uint32_t e = threadIdx.x; e < E; e += NT)
        ss = __fmaf_rn(xr[e], xr[e], ss);
    __shared__ float red[NT];
    ss = block_sum(ss, red);
    const float r = rsqrtf(ss / QML_CAST(float, E) + eps);
    float * o = ws + QML_CAST(size_t, row) * wst + QML_CAST(size_t, i) * E;
    for (uint32_t e = threadIdx.x; e < E; e += NT)
        o[e] = xr[e] * r * norm_w[QML_CAST(size_t, i) * E + e];
}

//------------------------------------------------------------
//Func : g_act_k
//the low-rank values z = silu(d / n) in place and the inject weights 2 sigmoid(j / n) into coef
//  in: ws, wst; n, E, rank; coef ([rows][2 n + n n], or NULL); inj — 1 when the site has W_inj
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) g_act_k(float * ws, uint32_t wst, uint32_t n, uint32_t E, uint32_t rank, float * coef, int inj)
{
    const uint32_t row = blockIdx.x;
    float * d = ws + QML_CAST(size_t, row) * wst + 2 * QML_CAST(size_t, n) * E;
    const float inv = 1.f / QML_CAST(float, n);
    for (uint32_t k = threadIdx.x; k < rank; k += NT)
    {
        const float v = d[k] * inv;
        d[k] = v / (1.f + expf(-v));
    }
    if (inj && coef && threadIdx.x < n)
        coef[QML_CAST(size_t, row) * (2 * n + n * n) + threadIdx.x] = 2.f / (1.f + expf(-d[rank + threadIdx.x] * inv));
}

//------------------------------------------------------------
//Func : g_mean_k
//blocks over (values, rows): h = mean over the streams of sigmoid(g_i) n_i; a = h
//  in: ws, wst; n, E; h, h_rs; a
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) g_mean_k(const float * ws, uint32_t wst, uint32_t n, uint32_t E, float * h, uint64_t h_rs, float * a)
{
    const uint32_t row = blockIdx.y;
    const float * nr = ws + QML_CAST(size_t, row) * wst;
    const float * gr = nr + QML_CAST(size_t, n) * E;
    for (uint32_t e = blockIdx.x * NT + threadIdx.x; e < E; e += NT * gridDim.x)
    {
        float s = 0.f;
        for (uint32_t i = 0; i < n; i++)
            s += nr[QML_CAST(size_t, i) * E + e] / (1.f + expf(-gr[QML_CAST(size_t, i) * E + e]));
        s /= QML_CAST(float, n);
        h[QML_CAST(size_t, row) * h_rs + e] = s;
        if (a)
            a[QML_CAST(size_t, row) * E + e] = s;
    }
}

//------------------------------------------------------------
//Func : g_mix_k
//blocks over (values, rows): every stream += its inject weight x (h - a); V values a thread (V 4: fp32 streams, E a multiple
//of 4, the rows of x / h / a / the adds 16-byte aligned: 16-byte loads and stores, the same sums per value)
//  in: x; n, E; coef; h, h_rs; a; add_a, add_b (or NULL); xb — 1 when the streams are bf16 (V 1 only)
// out: none
//------------------------------------------------------------
template <int V>
__global__ void __launch_bounds__(NT) g_mix_k(float * x, uint32_t n, uint32_t E, const float * coef, const float * h, uint64_t h_rs, const float * a,
                                              const float * add_a, const float * add_b, int xb)
{
    qml_tensor_griddep_wait();
    const uint32_t row = blockIdx.y;
    const size_t xo = QML_CAST(size_t, row) * n * E;
    const float * cr = coef + QML_CAST(size_t, row) * (2 * n + n * n);
    if constexpr (V == 4)
    {
        const uint32_t e = (blockIdx.x * NT + threadIdx.x) * 4;
        if (e >= E)
            return;
        const size_t ro = QML_CAST(size_t, row) * E + e;
        float4 hv = *QML_PTR_CAST(const float4 *, h + QML_CAST(size_t, row) * h_rs + e);
        if (add_a)
        {
            const float4 q = *QML_PTR_CAST(const float4 *, add_a + ro);
            hv.x = __fadd_rn(hv.x, q.x), hv.y = __fadd_rn(hv.y, q.y), hv.z = __fadd_rn(hv.z, q.z), hv.w = __fadd_rn(hv.w, q.w);
        }
        if (add_b)
        {
            const float4 q = *QML_PTR_CAST(const float4 *, add_b + ro);
            hv.x = __fadd_rn(hv.x, q.x), hv.y = __fadd_rn(hv.y, q.y), hv.z = __fadd_rn(hv.z, q.z), hv.w = __fadd_rn(hv.w, q.w);
        }
        const float4 av = *QML_PTR_CAST(const float4 *, a + ro);
        const float4 o = make_float4(hv.x - av.x, hv.y - av.y, hv.z - av.z, hv.w - av.w);
        for (uint32_t i = 0; i < n; i++)
        {
            float4 * xp = QML_PTR_CAST(float4 *, x + xo + QML_CAST(size_t, i) * E + e);
            const float4 xv = *xp;
            const float c = cr[i];
            *xp = make_float4(xv.x + c * o.x, xv.y + c * o.y, xv.z + c * o.z, xv.w + c * o.w);
        }
    }
    else
        for (uint32_t e = blockIdx.x * NT + threadIdx.x; e < E; e += NT * gridDim.x)
        {
            float hv = h[QML_CAST(size_t, row) * h_rs + e];
            if (add_a)
                hv = __fadd_rn(hv, add_a[QML_CAST(size_t, row) * E + e]);
            if (add_b)
                hv = __fadd_rn(hv, add_b[QML_CAST(size_t, row) * E + e]);
            const float o = hv - a[QML_CAST(size_t, row) * E + e];
            for (uint32_t i = 0; i < n; i++)
                x_put(x, xo + QML_CAST(size_t, i) * E + e, x_at(x, xo + QML_CAST(size_t, i) * E + e, xb) + cr[i] * o, xb);
        }
}

//------------------------------------------------------------
//Func : g_mv
//one BF16 matvec of the workspace rows r0 .. r0 + S - 1 (bf16 tensor cores: the same bits for any S)
//  in: w, n_out, K — weight [n_out][K]; x, out — first row of the input / output; wst — their row stride; S; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t g_mv(const void * w, uint32_t n_out, uint32_t K, const float * x, float * out, uint32_t wst, uint32_t S, cudaStream_t st)
{
    qml_tensor_mv_t m{};
    m.w_type = QML_TENSOR_T_BF16, m.w = w, m.nb1 = QML_CAST(uint64_t, K) * 2, m.n_out = n_out, m.K = K, m.S = S;
    m.x = x, m.x_rs = wst, m.out = out, m.out_rs = wst, m.op = QML_TENSOR_MV_STORE, m.mma_min_s = 1;
    return qml_tensor_matvec(&m, st);
}

constexpr uint32_t k_ch = 256;    // values of one stream per split of g_dot_k
constexpr uint32_t k_dw = 8;      // warps per block of g_dot_k (16 outputs each) at least
constexpr uint32_t k_dw_max = 9;  // and at most: R + n = 260 outputs (17 tiles) in two blocks, not three

//------------------------------------------------------------
//Func : g_chunk
//the values per split of a stream in g_dot_k
//  in: E
// out: the chunk, 0 when the fused read does not take E
//------------------------------------------------------------
__host__ __device__ inline uint32_t g_chunk(uint32_t E)
{
    return E % k_ch == 0 ? k_ch : 0;
}

//------------------------------------------------------------
//Func : g_mma
//one m16n8k16 bf16 tensor-core product added to c (16 weight rows x 8 input rows x 16 values, fp32 sums)
//  in: c — this lane's 4 sums; a0 .. a3 — A rows lane / 4 and lane / 4 + 8; b0, b1 — B column lane / 4
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void g_mma(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    qml_dk_mma_bf16(c, a0, a1, a2, a3, b0, b1);                      // the build's device kind (qml_device_kind.cuh)
}

//------------------------------------------------------------
//Func : q8r_piece
//8 values of a QML_TENSOR_T_Q8_0R row as the bf16 the loader's conversion gives (bf16_rn(q x d), qml_tensor_dequant_bf16)
//  in: u — the 8 int8 values; d — their block's scale
// out: the 8 bf16 values in order (an mma operand piece)
//------------------------------------------------------------
__device__ __forceinline__ uint4 q8r_piece(uint2 u, __half d)
{
    const float df = __half2float(d);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
    {
        const uint32_t w = k < 2 ? u.x : u.y, s = QML_CAST(uint32_t, k & 1) * 16;
        const float a = __fmul_rn(QML_CAST(float, QML_CAST(int32_t, w << (24 - s)) >> 24), df);
        const float b = __fmul_rn(QML_CAST(float, QML_CAST(int32_t, w << (16 - s)) >> 24), df);
        const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
        o[k] = *QML_PTR_CAST(const uint32_t *, &p);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

//------------------------------------------------------------
//Func : q8r_span
//a lane's 8 pieces of 256 values of a QML_TENSOR_T_Q8_0R row (piece j: values j 32 + 8 t .. + 7), as bf16 (q8r_piece)
//  in: row — the row's bytes; K — its values; col — the span's first value (a multiple of 256); t — lane % 4; A (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void q8r_span(const uint8_t * row, uint32_t K, uint32_t col, uint32_t t, uint4 (&A)[8])
{
    const uint4 sv = *QML_PTR_CAST(const uint4 *, row + K + col / 16);   // the span's 8 scales
    const __half * sc = QML_PTR_CAST(const __half *, &sv);
    uint2 q[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        q[j] = *QML_PTR_CAST(const uint2 *, row + col + j * 32 + 8 * t);
#pragma unroll
    for (int j = 0; j < 8; j++)
        A[j] = q8r_piece(q[j], sc[j]);
}

//------------------------------------------------------------
//Func : q8r_bytes
//  in: K — values of a row
// out: the bytes of a QML_TENSOR_T_Q8_0R row
//------------------------------------------------------------
__host__ __device__ inline size_t q8r_bytes(uint32_t K)
{
    return QML_CAST(size_t, K) / 32 * 34;
}

//------------------------------------------------------------
//Func : g_dot_k
//block per (W = blockDim.x / 32 tiles of 16 outputs, k_dw <= W <= k_dw_max, split): the products of W_down / W_inj rows
//with x_i x norm_w_i (rounded to bf16) over one k_ch-value chunk of one stream on bf16 tensor cores (no RMS yet), every row
//of the block at once (8-row tiles, NT of them; a warp stages RW rows = 8 NT / W rounded up), into part [row][split][output]
//at the row's workspace start; the blocks of output group 0 also sum the chunk's squares of x per row (sq [row][split] after
//the parts at O SP). A warp's piece of 32 values: lane (g = lane / 4, t = lane % 4) loads values 8 t .. 8 t + 7 of weight
//rows g and g + 8 and of input row g of each tile; values 0 - 3 go to one mma, 4 - 7 to a second (the weights and the inputs
//in the same order). A row's sums do not depend on the other rows
//  in: Q — the weights are QML_TENSOR_T_Q8_0R rows (read as the bf16 values the loader's conversion gives: the same bits);
//      x [rows][n][E]; n, E; norm_w; w_down [R][n E]; w_inj [n][n E] or NULL; R; rows (block z: rows 8 NT z ..); ws, wst;
//      mc, mh, mh_rs, ma, xw — qml_tensor_mhc_t's mix_coef, mix_h, mix_h_rs, mix_a, x_out (mc NULL: no mix): every block
//      reads x_i + mc_i (mh - ma) (the sums of g_mix_k), the blocks of output group 0 write it to xw
//      PF — after its own weights a thread pulls lines of pf (pfb bytes: W_up) into L2, so that g_up_k, which starts two
//      kernels later, reads them from there (Jetson AGX Thor)
//      CL (output groups 0 and 1 of a split and row group a cluster: grid x 2, sm_90 and later) — each block stages half of the rows
//      (RW of them a warp at most) for both, so the streams, mix_h and mix_a are read once: the same bits (B200, 64 rows: staged
//      2.7 -> 2.0 us after the start)
// out: none
//------------------------------------------------------------
template <int NT, int RW, bool Q, bool PF = false, bool CL = false>
__global__ void __launch_bounds__(k_dw_max * 32) g_dot_k(const float * x, uint32_t n, uint32_t E, const float * norm_w, const __nv_bfloat16 * w_down,
                                                        const __nv_bfloat16 * w_inj, uint32_t R, uint32_t rows, float * ws, uint32_t wst, int xb,
                                                        const float * mc, const float * mh, uint64_t mh_rs, const float * ma, float * xw, const uint8_t * pf, size_t pfb)
{
    __shared__ __align__(16) __nv_bfloat16 xs[8 * NT][k_ch];
    const uint32_t c = E / k_ch, sp = blockIdx.y, i = sp / c, e0 = (sp % c) * k_ch, SP = n * c, O = R + (w_inj ? n : 0);
    const uint32_t wp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, W = blockDim.x / 32;
    const uint32_t o0 = (blockIdx.x * W + wp) * 16;
    const uint32_t r0 = blockIdx.z * 8 * NT;                    // the block's rows r0 .. r0 + 8 NT - 1 of the call
    const size_t xo = QML_CAST(size_t, r0) * n * E;
    ws += QML_CAST(size_t, r0) * wst, rows = rows > r0 ? rows - r0 : 0;
    // the warp's weights: rows o0 + g and o0 + g + 8 (clamped), 8 pieces of 32 values, all loaded before the wait (weights)
    auto wrow = [&](uint32_t o) {
        o = min(o, O - 1);
        return (o < R ? w_down + QML_CAST(size_t, o) * n * E : w_inj + QML_CAST(size_t, o - R) * n * E) + QML_CAST(size_t, i) * E + e0;
    };
    const bool live = o0 < O;
    uint4 A[k_ch / 32], B[k_ch / 32];
    if constexpr (Q)
    {
        // QML_TENSOR_T_Q8_0R rows of n E values
        auto qrow = [&](uint32_t o) {
            o = min(o, O - 1);
            return o < R ? QML_PTR_CAST(const uint8_t *, w_down) + o * q8r_bytes(n * E) : QML_PTR_CAST(const uint8_t *, w_inj) + (o - R) * q8r_bytes(n * E);
        };
        if (live)
            q8r_span(qrow(o0 + g), n * E, i * E + e0, t, A), q8r_span(qrow(o0 + g + 8), n * E, i * E + e0, t, B);
    }
    else
    {
        const __nv_bfloat16 * wa = wrow(o0 + g), * wb = wrow(o0 + g + 8);
#pragma unroll
        for (uint32_t j = 0; j < k_ch / 32; j++)
            if (live)
                A[j] = *QML_PTR_CAST(const uint4 *, wa + j * 32 + 8 * t), B[j] = *QML_PTR_CAST(const uint4 *, wb + j * 32 + 8 * t);
    }
    if constexpr (PF)
    {
        const size_t grid = QML_CAST(size_t, gridDim.x) * gridDim.y * gridDim.z * blockDim.x;
        const size_t me = ((QML_CAST(size_t, blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        for (size_t q = me; q * 128 < pfb; q += grid)
            qml_dk_prefetch_l2(QML_PTR_CAST(uint64_t, pf + q * 128));
    }
    qml_tensor_griddep_wait();   // weights above (constant), the streams below (the previous kernel's)
    // the chunk's x times norm_w as bf16 for every row of the call (the warp's rows wp, wp + W, ...: every load issued
    // before the products); output group 0 sums the squares of x per row
    // CL: the two blocks of a split (output groups 0 and 1) are a cluster; each stages half of the rows for both
    constexpr uint32_t SR = CL ? 4 * NT : 8 * NT;
    const uint32_t rb = CL ? blockIdx.x * SR : 0;
    const bool sq_on = CL || !blockIdx.x;
    // RW: rows a warp stages at most (8 NT / W rounded up)
    const uint32_t e = lane * 8;                                // k_ch = 256: one 8-value piece a lane
    const float4 ga = *QML_PTR_CAST(const float4 *, norm_w + QML_CAST(size_t, i) * E + e0 + e), gb = *QML_PTR_CAST(const float4 *, norm_w + QML_CAST(size_t, i) * E + e0 + e + 4);
    float4 xa[RW], xc[RW];
#pragma unroll
    for (int q = 0; q < RW; q++)
    {
        const uint32_t r = rb + wp + q * W;
        xa[q] = xc[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < rb + SR && r < rows)
        {
            x8_at(x, xo + (QML_CAST(size_t, r) * n + i) * E + e0 + e, xb, xa[q], xc[q]);
            if (mc)
            {
                // the mix of the site before, as g_mix_k: x_i + coef_i (h - a)
                const size_t gr = QML_CAST(size_t, r0) + r;
                const float c = mc[gr * (2 * n + n * n) + i];
                const float4 h0 = *QML_PTR_CAST(const float4 *, mh + gr * mh_rs + e0 + e), h1 = *QML_PTR_CAST(const float4 *, mh + gr * mh_rs + e0 + e + 4);
                const float4 a0 = *QML_PTR_CAST(const float4 *, ma + gr * E + e0 + e), a1 = *QML_PTR_CAST(const float4 *, ma + gr * E + e0 + e + 4);
                const float4 u = make_float4(h0.x - a0.x, h0.y - a0.y, h0.z - a0.z, h0.w - a0.w), v = make_float4(h1.x - a1.x, h1.y - a1.y, h1.z - a1.z, h1.w - a1.w);
                const float4 xv = xa[q], yv = xc[q];
                xa[q] = make_float4(xv.x + c * u.x, xv.y + c * u.y, xv.z + c * u.z, xv.w + c * u.w);
                xc[q] = make_float4(yv.x + c * v.x, yv.y + c * v.y, yv.z + c * v.z, yv.w + c * v.w);
                if (sq_on)
                {
                    float4 * xp = QML_PTR_CAST(float4 *, xw + xo + (QML_CAST(size_t, r) * n + i) * E + e0 + e);
                    xp[0] = xa[q], xp[1] = xc[q];
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
    {
        const uint32_t r = rb + wp + q * W;
        if (r >= rb + SR)
            break;
        const float4 a4 = xa[q], b4 = xc[q];
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(a4.x * ga.x, a4.y * ga.y), p1 = __floats2bfloat162_rn(a4.z * ga.z, a4.w * ga.w);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(b4.x * gb.x, b4.y * gb.y), p3 = __floats2bfloat162_rn(b4.z * gb.z, b4.w * gb.w);
        uint4 pk;
        pk.x = *QML_PTR_CAST(const uint32_t *, &p0), pk.y = *QML_PTR_CAST(const uint32_t *, &p1);
        pk.z = *QML_PTR_CAST(const uint32_t *, &p2), pk.w = *QML_PTR_CAST(const uint32_t *, &p3);
        *QML_PTR_CAST(uint4 *, &xs[r][e]) = pk;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if constexpr (CL)
        {
            uint32_t to;
            asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(to) : "r"(QML_CAST(uint32_t, __cvta_generic_to_shared(&xs[r][e]))), "r"(blockIdx.x ^ 1u));
            asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(to), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w) : "memory");
        }
#endif
        if (sq_on)
        {
            float t = 0.f;
            t = __fmaf_rn(a4.x, a4.x, t), t = __fmaf_rn(a4.y, a4.y, t), t = __fmaf_rn(a4.z, a4.z, t), t = __fmaf_rn(a4.w, a4.w, t);
            t = __fmaf_rn(b4.x, b4.x, t), t = __fmaf_rn(b4.y, b4.y, t), t = __fmaf_rn(b4.z, b4.z, t), t = __fmaf_rn(b4.w, b4.w, t);
            t = warp_sum(t);
            if (!lane && r < rows)
                ws[QML_CAST(size_t, r) * wst + QML_CAST(size_t, O) * SP + sp] = t;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (CL)
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    else
#endif
        __syncthreads();
    if (!live)
        return;
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
    for (uint32_t j = 0; j < k_ch / 32; j++)
    {
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
        {
            const uint4 b = *QML_PTR_CAST(const uint4 *, &xs[nt * 8 + g][j * 32 + 8 * t]);
            g_mma(acc[nt], A[j].x, B[j].x, A[j].y, B[j].y, b.x, b.y);
            g_mma(acc[nt], A[j].z, B[j].z, A[j].w, B[j].w, b.z, b.w);
        }
    }
    // sum q of tile nt: output o0 + g (+ 8 for q >= 2), input row 8 nt + 2 t + q % 2
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int q = 0; q < 4; q++)
        {
            const uint32_t o = o0 + g + (q >= 2 ? 8 : 0), r = nt * 8 + 2 * t + (q & 1);
            if (o < O && r < rows)
                ws[QML_CAST(size_t, r) * wst + QML_CAST(size_t, sp) * O + o] = acc[nt][q];   // (a split's outputs side by side: no line shared with another block)
        }
}

//------------------------------------------------------------
//Func : g_rz_k
//block per row: the streams' inverse RMS r_i from g_dot_k's sums of squares (kept in the inject slot), d_k = sum over the
//splits of r_i part, z = silu(d / n) into the low-rank slot, and with W_inj the inject weights 2 sigmoid(j / n) into coef.
//z is written as bf16 (at the low-rank slot's start: g_up_k's operand). V outputs a warp (4: each lane reads the 4 neighbouring outputs of
//its split in one 16-byte load, with SP <= 32 before the block's r_i are there; R and n multiples of 4; the sums
//per output as with 1, a quarter of the blocks: 64 rows of 260 outputs are 2,112 blocks with 1, more than the B200 holds at once)
//  in: n, E; R; inj; ws, wst; coef (or NULL); eps
// out: none
//------------------------------------------------------------
template <int V>
__global__ void __launch_bounds__(NT) g_rz_k(uint32_t n, uint32_t E, uint32_t R, int inj, float * ws, uint32_t wst, float * coef, float eps)
{
    qml_tensor_griddep_wait();
    const uint32_t row = blockIdx.x, c = E / g_chunk(E), SP = n * c, O = R + (inj ? n : 0);
    float * wr = ws + QML_CAST(size_t, row) * wst;
    float * d = wr + 2 * QML_CAST(size_t, n) * E, * rs = d + R;
    __shared__ float rv[MAXN];
    const uint32_t lane = threadIdx.x % 32, k = (blockIdx.y * (NT / 32) + threadIdx.x / 32) * V;
    // V 4 with SP <= 32: the lane's parts are read at once with the squares
    const bool one = V == 4 && SP <= 32;
    float4 f1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (one && k < O && lane < SP)
        f1 = *QML_PTR_CAST(const float4 *, wr + QML_CAST(size_t, lane) * O + k);
    if (threadIdx.x < n)
    {
        const float * ss = wr + QML_CAST(size_t, O) * SP + QML_CAST(size_t, threadIdx.x) * c;
        float t = 0.f;
        if (V == 4 && c == 8)
        {
            const float4 u = *QML_PTR_CAST(const float4 *, ss), v = *QML_PTR_CAST(const float4 *, ss + 4);
            t = t + u.x + u.y + u.z + u.w + v.x + v.y + v.z + v.w;
        }
        else
            for (uint32_t q = 0; q < c; q++)
                t += ss[q];
        rv[threadIdx.x] = rsqrtf(t / QML_CAST(float, E) + eps);
        if (!blockIdx.y)
            rs[threadIdx.x] = rv[threadIdx.x];
    }
    __syncthreads();
    // warp per V outputs (block y: V NT / 32 outputs): their SP parts (lanes, SP <= 32 a pass) times their stream's r, summed in
    // butterfly order (parts at the row start, d and the inject slot after 2 n E: no overlap)
    const float inv = 1.f / QML_CAST(float, n);
    if (k >= O)
        return;
    float s[V];
#pragma unroll
    for (int v = 0; v < V; v++)
        s[v] = 0.f;
    for (uint32_t sp = lane; sp < SP; sp += 32)
    {
        const float q = rv[sp / c], * pp = wr + QML_CAST(size_t, sp) * O + k;
        float p[V];
        if constexpr (V == 4)
        {
            const float4 f = one ? f1 : *QML_PTR_CAST(const float4 *, pp);
            p[0] = f.x, p[1] = f.y, p[2] = f.z, p[3] = f.w;
        }
        else
            p[0] = *pp;
#pragma unroll
        for (int v = 0; v < V; v++)
            s[v] = __fmaf_rn(q, p[v], s[v]);
    }
    // output k + lane / (32 / V) (the values of warp_sum)
    const float t = warp_sums<32>(s) * inv;
    if (lane % (32 / V))
        return;
    const uint32_t o = k + lane / (32 / V);
    if (o < R)
        QML_PTR_CAST(__nv_bfloat16 *, d)[o] = __float2bfloat16_rn(t / (1.f + expf(-t)));
    else if (coef)
        coef[QML_CAST(size_t, row) * (2 * n + n * n) + o - R] = 2.f / (1.f + expf(-t));
}

constexpr uint32_t k_down_sp = 32;    // splits of a row g_down_k takes: one pass of g_rz_k's butterfly sum

//------------------------------------------------------------
//Func : rev5_of
//  in: q — 0 .. 31
// out: q with its 5 bits reversed (the leaf order in which a pairwise sum equals warp_sum's butterfly)
//------------------------------------------------------------
__host__ __device__ constexpr uint32_t rev5_of(uint32_t q)
{
    return ((q & 1u) << 4) | ((q & 2u) << 2) | (q & 4u) | ((q & 8u) >> 2) | ((q & 16u) >> 4);
}

//------------------------------------------------------------
//Func : g_square_k
//block per row (many rows, before g_down_k): warp per split sums the squares of its k_ch values of x as g_dot_k does and
//leaves x norm_w rounded to bf16 (g_dot_k's staging) at the row's workspace start [n E]; then the streams' inverse RMS r_i
//as g_rz_k does, into the inject slot
//  in: x [rows][n][E]; n, E (n E / k_ch = k_down_sp); norm_w; R; ws, wst; eps
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_down_sp * 32) g_square_k(const float * x, uint32_t n, uint32_t E, const float * norm_w, uint32_t R, float * ws,
                                                            uint32_t wst, float eps)
{
    __shared__ float ss[k_down_sp];
    const uint32_t row = blockIdx.x, c = E / k_ch, sp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t k = QML_CAST(size_t, sp) * k_ch + lane * 8;    // values k .. k + 7 of the flattened streams
    const float4 ga = *QML_PTR_CAST(const float4 *, norm_w + k), gb = *QML_PTR_CAST(const float4 *, norm_w + k + 4);
    qml_tensor_griddep_wait();
    const float * xr = x + QML_CAST(size_t, row) * n * E + k;
    const float4 a4 = *QML_PTR_CAST(const float4 *, xr), b4 = *QML_PTR_CAST(const float4 *, xr + 4);
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a4.x * ga.x, a4.y * ga.y), p1 = __floats2bfloat162_rn(a4.z * ga.z, a4.w * ga.w);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(b4.x * gb.x, b4.y * gb.y), p3 = __floats2bfloat162_rn(b4.z * gb.z, b4.w * gb.w);
    uint4 pk;
    pk.x = *QML_PTR_CAST(const uint32_t *, &p0), pk.y = *QML_PTR_CAST(const uint32_t *, &p1);
    pk.z = *QML_PTR_CAST(const uint32_t *, &p2), pk.w = *QML_PTR_CAST(const uint32_t *, &p3);
    *QML_PTR_CAST(uint4 *, QML_PTR_CAST(__nv_bfloat16 *, ws + QML_CAST(size_t, row) * wst) + k) = pk;
    float t = 0.f;
    t = __fmaf_rn(a4.x, a4.x, t), t = __fmaf_rn(a4.y, a4.y, t), t = __fmaf_rn(a4.z, a4.z, t), t = __fmaf_rn(a4.w, a4.w, t);
    t = __fmaf_rn(b4.x, b4.x, t), t = __fmaf_rn(b4.y, b4.y, t), t = __fmaf_rn(b4.z, b4.z, t), t = __fmaf_rn(b4.w, b4.w, t);
    t = warp_sum(t);
    if (!lane)
        ss[sp] = t;
    __syncthreads();
    if (threadIdx.x < n)
    {
        float u = 0.f;
        for (uint32_t q = 0; q < c; q++)
            u += ss[threadIdx.x * c + q];
        ws[QML_CAST(size_t, row) * wst + 2 * QML_CAST(size_t, n) * E + R + threadIdx.x] = rsqrtf(u / QML_CAST(float, E) + eps);
    }
}

//------------------------------------------------------------
//Func : g_down_k
//many rows (a prefill pass): block per (W warps of 16 outputs, 8 NT rows) walks the k_down_sp splits itself. A split's
//inputs come as bf16 from g_square_k (16-byte copies into one of two buffers, the next split's while this one's products
//run); the products are g_dot_k's (same tiles, same order); the split's part times its stream's r is a leaf of a pairwise
//sum taken in bit-reversed split order (the open pairs in shared memory), which is g_rz_k's butterfly; then z = silu(d / n)
//rounded to bf16 (as g_up_k stages it) after the inputs [R at n E floats] and the inject weights into coef: the bits of
//g_dot_k + g_rz_k
//  in: n, E; w_down; w_inj or NULL; R; rows; ws, wst; coef (or NULL)
// out: none
//------------------------------------------------------------
template <int NT, int W>
__global__ void __launch_bounds__(W * 32) g_down_k(uint32_t n, uint32_t E, const __nv_bfloat16 * w_down, const __nv_bfloat16 * w_inj, uint32_t R,
                                                  uint32_t rows, float * ws, uint32_t wst, float * coef)
{
    __shared__ __align__(16) __nv_bfloat16 xs[2][8 * NT][k_ch];
    __shared__ float rv[8 * NT][4];
    extern __shared__ float stk[];                              // the open pairs: [5 levels][4 NT sums][W 32 threads] (g_down_smem)
    const uint32_t c = E / k_ch, O = R + (w_inj ? n : 0);
    const uint32_t wp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint32_t o0 = (blockIdx.x * W + wp) * 16;
    const uint32_t r0 = blockIdx.y * 8 * NT;                    // the block's rows r0 .. r0 + 8 NT - 1 of the call
    ws += QML_CAST(size_t, r0) * wst, rows = rows > r0 ? rows - r0 : 0;
    const bool live = o0 < O;
    const uint32_t oa = min(o0 + g, O - 1), ob = min(o0 + g + 8, O - 1);
    const __nv_bfloat16 * wa = oa < R ? w_down + QML_CAST(size_t, oa) * n * E : w_inj + QML_CAST(size_t, oa - R) * n * E;
    const __nv_bfloat16 * wb = ob < R ? w_down + QML_CAST(size_t, ob) * n * E : w_inj + QML_CAST(size_t, ob - R) * n * E;
    qml_tensor_griddep_wait();
    for (uint32_t q = threadIdx.x; q < 8 * NT * 4; q += W * 32)
    {
        const uint32_t r = q / 4, i = q % 4;
        rv[r][i] = r < rows && i < n ? ws[QML_CAST(size_t, r) * wst + 2 * QML_CAST(size_t, n) * E + R + i] : 0.f;
    }
    // split sp of the block's rows into buffer b: piece p = row p / 32, values 8 (p % 32) .. (a row past the call: row 0's)
    auto stage = [&](uint32_t b, uint32_t sp) {
        for (uint32_t p = threadIdx.x; p < 8 * NT * 32; p += W * 32)
        {
            const uint32_t r = p / 32, e = (p % 32) * 8;
            const __nv_bfloat16 * src = QML_PTR_CAST(const __nv_bfloat16 *, ws + QML_CAST(size_t, r < rows ? r : 0) * wst) + QML_CAST(size_t, sp) * k_ch + e;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(&xs[b][r][e]))), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    stage(0, rev5_of(0));
    float v[NT][4];
    for (uint32_t q = 0; q < k_down_sp; q++)
    {
        const uint32_t sp = rev5_of(q), i = sp / c, bf = q & 1u; // stream i, values sp k_ch .. of the flattened streams
        const size_t s0 = QML_CAST(size_t, sp) * k_ch;
        uint4 A[k_ch / 32], B[k_ch / 32];
        if (live)
#pragma unroll
            for (uint32_t j = 0; j < k_ch / 32; j++)
                A[j] = *QML_PTR_CAST(const uint4 *, wa + s0 + j * 32 + 8 * t), B[j] = *QML_PTR_CAST(const uint4 *, wb + s0 + j * 32 + 8 * t);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();                                        // this split staged; the other buffer's products are done
        if (q + 1 < k_down_sp)
            stage(bf ^ 1u, rev5_of(q + 1));
        float acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
        if (live)
#pragma unroll
            for (uint32_t j = 0; j < k_ch / 32; j++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                {
                    const uint4 b = *QML_PTR_CAST(const uint4 *, &xs[bf][nt * 8 + g][j * 32 + 8 * t]);
                    g_mma(acc[nt], A[j].x, B[j].x, A[j].y, B[j].y, b.x, b.y);
                    g_mma(acc[nt], A[j].z, B[j].z, A[j].w, B[j].w, b.z, b.w);
                }
        // leaf = r of the part's stream times the part; pairs close as the split count's low bits carry (the count is the
        // block's: every thread takes the same levels)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int k = 0; k < 4; k++)
                v[nt][k] = __fmaf_rn(rv[nt * 8 + 2 * t + (k & 1)][i], acc[nt][k], 0.f);
        uint32_t b = 0;
        for (; (q >> b) & 1u; b++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int k = 0; k < 4; k++)
                    v[nt][k] = __fadd_rn(stk[(b * 4 * NT + nt * 4 + k) * W * 32 + threadIdx.x], v[nt][k]);
        if (q + 1 < k_down_sp)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int k = 0; k < 4; k++)
                    stk[(b * 4 * NT + nt * 4 + k) * W * 32 + threadIdx.x] = v[nt][k];
    }
    if (!live)
        return;
    const float inv = 1.f / QML_CAST(float, n);
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int k = 0; k < 4; k++)
        {
            const uint32_t o = o0 + g + (k >= 2 ? 8 : 0), r = nt * 8 + 2 * t + (k & 1);
            if (o >= O || r >= rows)
                continue;
            const float s = v[nt][k] * inv;
            if (o < R)
                QML_PTR_CAST(__nv_bfloat16 *, ws + QML_CAST(size_t, r) * wst + QML_CAST(size_t, n) * E)[o] = __float2bfloat16_rn(s / (1.f + expf(-s)));
            else if (coef)
                coef[QML_CAST(size_t, r0 + r) * (2 * n + n * n) + o - R] = 2.f / (1.f + expf(-s));
        }
}

//------------------------------------------------------------
//Func : g_down_smem
//  in: NT, W — of g_down_k
// out: bytes of its dynamic shared memory (the open pairs of the pairwise sum)
//------------------------------------------------------------
constexpr size_t g_down_smem(int NT, int W)
{
    return QML_CAST(size_t, 5) * 4 * NT * W * 32 * sizeof(float);
}

//------------------------------------------------------------
//Func : g_up_k
//block per 16 values e (warp i: stream i, n <= 4 warps): g = W_up z on bf16 tensor cores for every row of the call (z from
//g_rz_k, bf16; 8-row tiles, NT of them), then h[row][e] = mean_i sigmoid(g_i) x_i r_i norm_w_i (streams added in
//order), a = h. Lane mapping as g_dot_k; a row's sums do not depend on the other rows. The read goes in pieces of 4 values
//(thread 4 row + piece: the piece of every stream, loaded while the products run)
//  in: Q — w_up is QML_TENSOR_T_Q8_0R rows (as g_dot_k); x; n, E; norm_w; w_up [n E][R]; R (256); rows (<= 8 NT); ws, wst;
//      h, h_rs; a (or NULL)
// out: none
//------------------------------------------------------------
template <int NT, bool Q>
__global__ void __launch_bounds__(128) g_up_k(const float * x, uint32_t n, uint32_t E, const float * norm_w, const __nv_bfloat16 * w_up, uint32_t R,
                                             uint32_t rows, const float * ws, uint32_t wst, float * h, uint64_t h_rs, float * a, __nv_bfloat16 * hb, int xb)
{
    __shared__ __align__(16) __nv_bfloat16 zs[8 * NT][256];
    __shared__ __align__(16) float tm[4][8 * NT][16];
    __shared__ __align__(16) float nw[4][16];                   // norm_w of the block's values
    const uint32_t wp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, e0 = blockIdx.x * 16;
    size_t xo = 0;
    {
        const uint32_t r0 = blockIdx.y * 8 * NT;                // the block's rows r0 .. r0 + 8 NT - 1 of the call
        xo = QML_CAST(size_t, r0) * n * E, ws += QML_CAST(size_t, r0) * wst, h += QML_CAST(size_t, r0) * h_rs;
        a = a ? a + QML_CAST(size_t, r0) * E : nullptr, hb = hb ? hb + QML_CAST(size_t, r0) * E : nullptr;
        rows = rows > r0 ? rows - r0 : 0;
    }
    const bool live = wp < n;
    const size_t ra = QML_CAST(size_t, live ? wp : 0) * E + e0 + g;   // the lane's weight rows ra, ra + 8
    uint4 A[8], B[8];                                           // R = 256: 8 pieces, loaded before the wait (weights)
    if constexpr (Q)
    {
        const uint8_t * wq = QML_PTR_CAST(const uint8_t *, w_up);
        if (live)
            q8r_span(wq + ra * q8r_bytes(R), R, 0, t, A), q8r_span(wq + (ra + 8) * q8r_bytes(R), R, 0, t, B);
    }
    else
    {
        const __nv_bfloat16 * wa = w_up + ra * R, * wb = wa + 8 * QML_CAST(size_t, R);
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
            if (live)
                A[j] = *QML_PTR_CAST(const uint4 *, wa + j * 32 + 8 * t), B[j] = *QML_PTR_CAST(const uint4 *, wb + j * 32 + 8 * t);
    }
    // the thread's values of the read: row tr, values 4 tg .. + 3 of the n streams
    const uint32_t tr = threadIdx.x / 4, tg = threadIdx.x % 4;
    const bool rd = tr < 8 * NT;
    if (tr < n)
        *QML_PTR_CAST(float4 *, &nw[tr][4 * tg]) = *QML_PTR_CAST(const float4 *, norm_w + QML_CAST(size_t, tr) * E + e0 + 4 * tg);
    qml_tensor_griddep_wait();
    constexpr int ZQ = 8 * NT * 32 / 128;
    uint4 zu[ZQ];
#pragma unroll
    for (int qq = 0; qq < ZQ; qq++)
    {
        const uint32_t q = threadIdx.x + qq * 128, r = q / 32;
        zu[qq] = make_uint4(0u, 0u, 0u, 0u);
        if (r < rows)
            zu[qq] = *QML_PTR_CAST(const uint4 *, QML_PTR_CAST(const __nv_bfloat16 *, ws + QML_CAST(size_t, r) * wst + 2 * QML_CAST(size_t, n) * E) + (q % 32) * 8);
    }
    const bool out = rd && tr < rows;
    float4 xv[4];                                               // x_i r_i norm_w_i of the thread's piece
    float4 rv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (out)
        rv = *QML_PTR_CAST(const float4 *, ws + QML_CAST(size_t, tr) * wst + 2 * QML_CAST(size_t, n) * E + R);
#pragma unroll
    for (uint32_t i = 0; i < 4; i++)
        if (out && i < n)
            xv[i] = x4_at(x, xo + (QML_CAST(size_t, tr) * n + i) * E + e0 + 4 * tg, xb);
#pragma unroll
    for (int qq = 0; qq < ZQ; qq++)
    {
        const uint32_t q = threadIdx.x + qq * 128;
        *QML_PTR_CAST(uint4 *, &zs[q / 32][(q % 32) * 8]) = zu[qq];
    }
    __syncthreads();
    if (out)
    {
        const float rq[4] = { rv.x, rv.y, rv.z, rv.w };
#pragma unroll
        for (uint32_t i = 0; i < 4; i++)
            if (i < n)
            {
                const float4 w = *QML_PTR_CAST(const float4 *, &nw[i][4 * tg]), v = xv[i];
                xv[i] = make_float4(v.x * rq[i] * w.x, v.y * rq[i] * w.y, v.z * rq[i] * w.z, v.w * rq[i] * w.w);
            }
    }
    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    if (live)
    {
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
            {
                const uint4 b = *QML_PTR_CAST(const uint4 *, &zs[nt * 8 + g][j * 32 + 8 * t]);
                g_mma(acc[nt], A[j].x, B[j].x, A[j].y, B[j].y, b.x, b.y);
                g_mma(acc[nt], A[j].z, B[j].z, A[j].w, B[j].w, b.z, b.w);
            }
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                tm[wp][nt * 8 + 2 * t + (q & 1)][g + (q >= 2 ? 8 : 0)] = 1.f + expf(-acc[nt][q]);
    }
    __syncthreads();
    if (!out)
        return;
    const float inv = 1.f / QML_CAST(float, n);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (uint32_t i = 0; i < 4; i++)
        if (i < n)
        {
            const float4 e = *QML_PTR_CAST(const float4 *, &tm[i][tr][4 * tg]);
            o.x += xv[i].x / e.x, o.y += xv[i].y / e.y, o.z += xv[i].z / e.z, o.w += xv[i].w / e.w;
        }
    o.x *= inv, o.y *= inv, o.z *= inv, o.w *= inv;
    *QML_PTR_CAST(float4 *, h + QML_CAST(size_t, tr) * h_rs + e0 + 4 * tg) = o;
    if (a)
        *QML_PTR_CAST(float4 *, a + QML_CAST(size_t, tr) * E + e0 + 4 * tg) = o;
    if (hb)
    {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(o.x, o.y), p1 = __floats2bfloat162_rn(o.z, o.w);
        *QML_PTR_CAST(uint2 *, hb + QML_CAST(size_t, tr) * E + e0 + 4 * tg) = make_uint2(*QML_PTR_CAST(const uint32_t *, &p0), *QML_PTR_CAST(const uint32_t *, &p1));
    }
}

//------------------------------------------------------------
//Func : g_gate_k
//many rows (after g_down_k): block per (8 NT rows, a range of 16-value groups), z staged once (bf16 from g_down_k); a warp
//takes one group at a time and walks the streams itself: g = W_up z as g_up_k (same tiles, same order), the stream's term
//x_i r_i norm_w_i sigmoid(g_i) added in stream order, then the mean into h and a: the bits of g_up_k
//  in: x; n, E; norm_w; w_up [n E][R]; R (256); rows; ws, wst; h, h_rs; a (or NULL)
// out: none
//------------------------------------------------------------
template <int NT, int W>
__global__ void __launch_bounds__(W * 32) g_gate_k(const float * x, uint32_t n, uint32_t E, const float * norm_w, const __nv_bfloat16 * w_up, uint32_t R,
                                                  uint32_t rows, const float * ws, uint32_t wst, float * h, uint64_t h_rs, float * a)
{
    __shared__ __align__(16) __nv_bfloat16 zs[8 * NT][256];
    __shared__ float rv[8 * NT][4];
    const uint32_t wp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint32_t r0 = blockIdx.y * 8 * NT;                    // the block's rows r0 .. r0 + 8 NT - 1 of the call
    x += QML_CAST(size_t, r0) * n * E, ws += QML_CAST(size_t, r0) * wst, h += QML_CAST(size_t, r0) * h_rs;
    a = a ? a + QML_CAST(size_t, r0) * E : nullptr;
    rows = rows > r0 ? rows - r0 : 0;
    const uint32_t G = E / 16, per = (G + gridDim.x - 1) / gridDim.x, g0 = blockIdx.x * per, g1 = min(G, g0 + per);
    qml_tensor_griddep_wait();
    for (uint32_t p = threadIdx.x; p < 8 * NT * 32; p += W * 32)
    {
        const uint32_t r = p / 32, k = (p % 32) * 8;            // a row past the call: row 0's z
        const __nv_bfloat16 * src = QML_PTR_CAST(const __nv_bfloat16 *, ws + QML_CAST(size_t, r < rows ? r : 0) * wst + QML_CAST(size_t, n) * E) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(&zs[r][k]))), "l"(src));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    for (uint32_t q = threadIdx.x; q < 8 * NT * 4; q += W * 32)
    {
        const uint32_t r = q / 4, i = q % 4;
        rv[r][i] = r < rows && i < n ? ws[QML_CAST(size_t, r) * wst + 2 * QML_CAST(size_t, n) * E + R + i] : 0.f;
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    const float inv = 1.f / QML_CAST(float, n);
    for (uint32_t eg = g0 + wp; eg < g1; eg += W)
    {
        const uint32_t e0 = eg * 16;
        float s[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        for (uint32_t i = 0; i < n; i++)
        {
            const __nv_bfloat16 * wa = w_up + (QML_CAST(size_t, i) * E + e0 + g) * R, * wb = wa + 8 * QML_CAST(size_t, R);
            uint4 A[8], B[8];
#pragma unroll
            for (uint32_t j = 0; j < 8; j++)
                A[j] = *QML_PTR_CAST(const uint4 *, wa + j * 32 + 8 * t), B[j] = *QML_PTR_CAST(const uint4 *, wb + j * 32 + 8 * t);
            float xn[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++)
                {
                    const uint32_t ee = g + (q >= 2 ? 8 : 0), r = nt * 8 + 2 * t + (q & 1);
                    xn[nt][q] = r < rows ? x[(QML_CAST(size_t, r) * n + i) * E + e0 + ee] : 0.f;
                }
            const float nwa = norm_w[QML_CAST(size_t, i) * E + e0 + g], nwb = norm_w[QML_CAST(size_t, i) * E + e0 + g + 8];
            float acc[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
                acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
            for (uint32_t j = 0; j < 8; j++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                {
                    const uint4 b = *QML_PTR_CAST(const uint4 *, &zs[nt * 8 + g][j * 32 + 8 * t]);
                    g_mma(acc[nt], A[j].x, B[j].x, A[j].y, B[j].y, b.x, b.y);
                    g_mma(acc[nt], A[j].z, B[j].z, A[j].w, B[j].w, b.z, b.w);
                }
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++)
                {
                    const uint32_t r = nt * 8 + 2 * t + (q & 1);
                    float v = 0.f;
                    if (r < rows)
                        v = xn[nt][q] * rv[r][i] * (q >= 2 ? nwb : nwa) / (1.f + expf(-acc[nt][q]));
                    s[nt][q] = __fadd_rn(s[nt][q], v);
                }
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++)
            {
                const uint32_t ee = g + (q >= 2 ? 8 : 0), r = nt * 8 + 2 * t + (q & 1);
                if (r >= rows)
                    continue;
                const float sv = s[nt][q] * inv;
                h[QML_CAST(size_t, r) * h_rs + e0 + ee] = sv;
                if (a)
                    a[QML_CAST(size_t, r) * E + e0 + ee] = sv;
            }
    }
}

//------------------------------------------------------------
//Func : f8_of / f8_put
//8 bf16 values (16 bytes) as floats, and 8 floats rounded to bf16 and stored
//  in: p — the 8 values' place (16-byte aligned); v
// out: v (f8_of)
//------------------------------------------------------------
__device__ __forceinline__ void f8_of(const __nv_bfloat16 * p, float v[8])
{
    const uint4 u = *QML_PTR_CAST(const uint4 *, p);
    const float2 f0 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.x)), f1 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.y));
    const float2 f2 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.z)), f3 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.w));
    v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y, v[4] = f2.x, v[5] = f2.y, v[6] = f3.x, v[7] = f3.y;
}

__device__ __forceinline__ void f8_put(__nv_bfloat16 * p, const float v[8])
{
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]), p3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 pk;
    pk.x = *QML_PTR_CAST(const uint32_t *, &p0), pk.y = *QML_PTR_CAST(const uint32_t *, &p1);
    pk.z = *QML_PTR_CAST(const uint32_t *, &p2), pk.w = *QML_PTR_CAST(const uint32_t *, &p3);
    *QML_PTR_CAST(uint4 *, p) = pk;
}

//------------------------------------------------------------
//Var : k_gemm_rows — rows a GEMM call of g_route_gemm takes at most (the plans' max_m)
//------------------------------------------------------------
constexpr uint32_t k_gemm_rows = 4096;

//------------------------------------------------------------
//Func : g_scale_k
//block per row (many rows, the GEMM path): warp per split; the streams' inverse RMS r_i, then n_i = x_i r_i norm_w_i rounded
//to bf16 at the row's workspace start [n E] (the GEMMs' rows), r into the inject slot; with w_inj also W_inj's n products
//with those bf16 values (fp32, the splits' sums added in split order) at float offset oj (no GEMM for an n-row weight)
//  in: x [rows][n][E] of the streams' type (xb — 1: bf16); n, E (n E / k_ch = k_down_sp); norm_w; R; ws, wst; eps;
//      w_inj — bf16 [n][n E] (or NULL); oj
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_down_sp * 32) g_scale_k(const float * x, uint32_t n, uint32_t E, const float * norm_w, uint32_t R,
                                                           float * ws, uint32_t wst, float eps, int xb, const __nv_bfloat16 * w_inj, uint32_t oj)
{
    __shared__ float ss[k_down_sp], sj[MAXN][k_down_sp];
    const uint32_t row = blockIdx.x, c = E / k_ch, sp = threadIdx.x / 32, lane = threadIdx.x % 32, i = sp / c;
    const size_t k = QML_CAST(size_t, sp) * k_ch + lane * 8;    // values k .. k + 7 of the flattened streams
    const float4 ga = *QML_PTR_CAST(const float4 *, norm_w + k), gb = *QML_PTR_CAST(const float4 *, norm_w + k + 4);
    qml_tensor_griddep_wait();
    float4 a4, b4;
    x8_at(x, QML_CAST(size_t, row) * n * E + k, xb, a4, b4);
    float t = 0.f;
    t = __fmaf_rn(a4.x, a4.x, t), t = __fmaf_rn(a4.y, a4.y, t), t = __fmaf_rn(a4.z, a4.z, t), t = __fmaf_rn(a4.w, a4.w, t);
    t = __fmaf_rn(b4.x, b4.x, t), t = __fmaf_rn(b4.y, b4.y, t), t = __fmaf_rn(b4.z, b4.z, t), t = __fmaf_rn(b4.w, b4.w, t);
    t = warp_sum(t);
    if (!lane)
        ss[sp] = t;
    __syncthreads();
    float u = 0.f;
    for (uint32_t q = 0; q < c; q++)
        u += ss[i * c + q];
    const float r = rsqrtf(u / QML_CAST(float, E) + eps);
    if (!lane && sp % c == 0)
        ws[QML_CAST(size_t, row) * wst + 2 * QML_CAST(size_t, n) * E + R + i] = r;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a4.x * r * ga.x, a4.y * r * ga.y), p1 = __floats2bfloat162_rn(a4.z * r * ga.z, a4.w * r * ga.w);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(b4.x * r * gb.x, b4.y * r * gb.y), p3 = __floats2bfloat162_rn(b4.z * r * gb.z, b4.w * r * gb.w);
    uint4 pk;
    pk.x = *QML_PTR_CAST(const uint32_t *, &p0), pk.y = *QML_PTR_CAST(const uint32_t *, &p1);
    pk.z = *QML_PTR_CAST(const uint32_t *, &p2), pk.w = *QML_PTR_CAST(const uint32_t *, &p3);
    *QML_PTR_CAST(uint4 *, QML_PTR_CAST(__nv_bfloat16 *, ws + QML_CAST(size_t, row) * wst) + k) = pk;
    if (!w_inj)
        return;
    const size_t nE = QML_CAST(size_t, n) * E;
    float v[8];
    f8_of(QML_PTR_CAST(const __nv_bfloat16 *, &pk), v);
    for (uint32_t j = 0; j < n; j++)
    {
        float w[8], d = 0.f;
        f8_of(w_inj + j * nE + k, w);
#pragma unroll
        for (int q = 0; q < 8; q++)
            d = __fmaf_rn(v[q], w[q], d);
        d = warp_sum(d);
        if (!lane)
            sj[j][sp] = d;
    }
    __syncthreads();
    if (threadIdx.x < n)
    {
        float d = 0.f;
        for (uint32_t q = 0; q < k_down_sp; q++)
            d += sj[threadIdx.x][q];
        ws[QML_CAST(size_t, row) * wst + oj + threadIdx.x] = d;
    }
}

//------------------------------------------------------------
//Func : g_silu_k
//the GEMM path's low-rank values, block per row: z = silu(d / n_streams) of W_down's output rounded to bf16 (W_up's input),
//and from W_inj's output j the inject weights 2 sigmoid(j / n_streams) into coef
//  in: n; R; ws, wst; od, oz, oj — float offsets of d, z and j in a workspace row; coef (or NULL: no inject)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) g_silu_k(uint32_t n, uint32_t R, float * ws, uint32_t wst, uint32_t od, uint32_t oz, uint32_t oj, float * coef)
{
    qml_tensor_griddep_wait();
    float * wr = ws + QML_CAST(size_t, blockIdx.x) * wst;
    const float inv = 1.f / QML_CAST(float, n);
    for (uint32_t k = threadIdx.x; k < R; k += NT)
    {
        const float s = wr[od + k] * inv;
        (QML_PTR_CAST(__nv_bfloat16 *, wr + oz))[k] = __float2bfloat16_rn(s / (1.f + expf(-s)));
    }
    if (coef && threadIdx.x < n)
        coef[QML_CAST(size_t, blockIdx.x) * (2 * n + n * n) + threadIdx.x] = 2.f / (1.f + expf(-wr[oj + threadIdx.x] * inv));
}

//------------------------------------------------------------
//Func : g_term_k
//the GEMM path's read, blocks over (8-value pieces, rows): h = mean_i(n_i sigmoid(g_i)) with n_i the bf16 normed streams at
//the row's workspace start and g = W_up z (bf16, as the GEMM wrote it) at og; into h and a (16-byte pieces: E a multiple of
//8, rows 16-byte aligned), and h rounded to bf16 into hb (rows of E, or NULL)
//  in: n, E; ws, wst; og; h, h_rs; a (or NULL); hb (or NULL)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) g_term_k(uint32_t n, uint32_t E, const float * ws, uint32_t wst, uint32_t og, float * h, uint64_t h_rs, float * a,
                                               __nv_bfloat16 * hb)
{
    qml_tensor_griddep_wait();
    const uint32_t row = blockIdx.y;
    const float * wr = ws + QML_CAST(size_t, row) * wst;
    const __nv_bfloat16 * xn = QML_PTR_CAST(const __nv_bfloat16 *, wr);
    const float inv = 1.f / QML_CAST(float, n);
    for (uint32_t e = (blockIdx.x * NT + threadIdx.x) * 8; e < E; e += NT * gridDim.x * 8)
    {
        float s[8] = {};
        for (uint32_t i = 0; i < n; i++)
        {
            float v[8];
            f8_of(xn + QML_CAST(size_t, i) * E + e, v);
            float g[8];
            f8_of(QML_PTR_CAST(const __nv_bfloat16 *, wr + og) + QML_CAST(size_t, i) * E + e, g);
#pragma unroll
            for (int j = 0; j < 8; j++)
                s[j] = __fadd_rn(s[j], v[j] / (1.f + expf(-g[j])));
        }
        const float4 o0 = make_float4(s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv), o1 = make_float4(s[4] * inv, s[5] * inv, s[6] * inv, s[7] * inv);
        *QML_PTR_CAST(float4 *, h + QML_CAST(size_t, row) * h_rs + e) = o0, *QML_PTR_CAST(float4 *, h + QML_CAST(size_t, row) * h_rs + e + 4) = o1;
        if (a)
            *QML_PTR_CAST(float4 *, a + QML_CAST(size_t, row) * E + e) = o0, *QML_PTR_CAST(float4 *, a + QML_CAST(size_t, row) * E + e + 4) = o1;
        if (hb)
        {
            __align__(16) __nv_bfloat16 b[8] = { __float2bfloat16_rn(o0.x), __float2bfloat16_rn(o0.y), __float2bfloat16_rn(o0.z), __float2bfloat16_rn(o0.w),
                                                 __float2bfloat16_rn(o1.x), __float2bfloat16_rn(o1.y), __float2bfloat16_rn(o1.z), __float2bfloat16_rn(o1.w) };
            *QML_PTR_CAST(uint4 *, hb + QML_CAST(size_t, row) * E + e) = *QML_PTR_CAST(const uint4 *, b);
        }
    }
}

//------------------------------------------------------------
//Func : g_mix8_k
//g_mix_k on bf16 streams, 8 values a thread (16-byte pieces: E a multiple of 8, rows of h / a / the adds 16-byte aligned);
//with a NULL the branch outputs alone (add_a, then plus add_b; h not read)
//  in: x — bf16 streams; n, E; coef; h, h_rs; a (or NULL); add_a, add_b
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) g_mix8_k(__nv_bfloat16 * x, uint32_t n, uint32_t E, const float * coef, const float * h, uint64_t h_rs, const float * a,
                                               const float * add_a, const float * add_b)
{
    const uint32_t row = blockIdx.y;
    __nv_bfloat16 * xr = x + QML_CAST(size_t, row) * n * E;
    const float * cr = coef + QML_CAST(size_t, row) * (2 * n + n * n);
    auto f8 = [](const float * p, float v[8]) {
        const float4 u0 = *QML_PTR_CAST(const float4 *, p), u1 = *QML_PTR_CAST(const float4 *, p + 4);
        v[0] = u0.x, v[1] = u0.y, v[2] = u0.z, v[3] = u0.w, v[4] = u1.x, v[5] = u1.y, v[6] = u1.z, v[7] = u1.w;
    };
    for (uint32_t e = (blockIdx.x * NT + threadIdx.x) * 8; e < E; e += NT * gridDim.x * 8)
    {
        float o[8], t[8];
        if (a)
            f8(h + QML_CAST(size_t, row) * h_rs + e, o);
        else
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j] = 0.f;
        if (add_a)
        {
            f8(add_a + QML_CAST(size_t, row) * E + e, t);
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j] = __fadd_rn(o[j], t[j]);
        }
        if (add_b)
        {
            f8(add_b + QML_CAST(size_t, row) * E + e, t);
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j] = __fadd_rn(o[j], t[j]);
        }
        if (a)
        {
            f8(a + QML_CAST(size_t, row) * E + e, t);
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j] -= t[j];
        }
        for (uint32_t i = 0; i < n; i++)
        {
            float v[8];
            f8_of(xr + QML_CAST(size_t, i) * E + e, v);
#pragma unroll
            for (int j = 0; j < 8; j++)
                v[j] += cr[i] * o[j];
            f8_put(xr + QML_CAST(size_t, i) * E + e, v);
        }
    }
}

//------------------------------------------------------------
//Func : g_route_gemm
//a gated site's read of many rows with the products as GEMMs through qml_tensor_mhc_t.dense (the bits follow the rows of
//the call): g_scale_k (with W_inj's products), W_down, g_silu_k, W_up, g_term_k; k_gemm_rows rows a round. In a workspace row: the normed
//streams (bf16 [n E]) at the start, z (bf16 [R]) at n E / 2 floats, W_down's output (fp32 [R]) after it, then W_inj's
//(fp32 [n]), W_up's output (bf16 [n E], rounded by the GEMM: qml_tensor_dense_call_t.out_type; fp32 there was 32 KB a row
//written and read again, half the site's GEMM traffic) at n E floats, r in the inject slot
//  in: p — a gated site g_fused_ok takes, n E / k_ch = k_down_sp, dense; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t g_route_gemm(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    const uint32_t n = p->n, E = p->E, R = p->rank, nE = n * E, wst = g_stride(n, E, R);
    const uint32_t OZ = nE / 2, OD = nE / 2 + R, OJ = OD + R, OG = nE;
    const int xb = p->x_type == QML_TENSOR_T_BF16 ? 1 : 0;
    if (2 * R + 8 > nE / 2)
        return QML_TENSOR_E_ARG;
    const size_t row_b = QML_CAST(size_t, wst) * 4;
    for (uint32_t r0 = 0; r0 < p->rows; r0 += k_gemm_rows)
    {
        const uint32_t S = std::min(k_gemm_rows, p->rows - r0);
        float * ws = p->ws + QML_CAST(size_t, r0) * wst;
        float * coef = p->w_inj && p->coef ? p->coef + QML_CAST(size_t, r0) * (2 * n + n * n) : nullptr;
        // one weight matmul on the rows' bf16 values at float offset in_at of the workspace rows
        auto mm = [&](const void * w, uint32_t wn, uint32_t wk, uint32_t in_at, uint32_t out_at, int out_type) {
            qml_tensor_dense_call_t c{};
            c.out_type = out_type;
            c.w_type = QML_TENSOR_T_BF16, c.w = w, c.w_nb1 = QML_CAST(size_t, wk) * 2, c.n = wn, c.k = wk, c.in = ws + in_at, c.in_nb1 = row_b, c.n_tokens = S;
            c.out = ws + out_at, c.out_nb1 = row_b, c.in_type = QML_TENSOR_T_BF16;
            return qml_tensor_dense_matmul(p->dense, &c, st);
        };
        // W_inj's n products inside g_scale_k (cuBLAS took an n-column GEMM as split-K and a reduction: about 40 us a 4,096-row round)
        if (qml_tensor_launch(g_scale_k, dim3(S), dim3(k_down_sp * 32), 0, st, QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, p->x) + QML_CAST(size_t, r0) * nE * (xb ? 2 : 4)),
                              n, E, p->norm_w, R, ws, wst, p->eps, xb, coef ? QML_PTR_CAST(const __nv_bfloat16 *, p->w_inj) : nullptr, OJ) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        qml_tensor_status_t q = mm(p->w_down, R, nE, 0, OD, QML_TENSOR_T_F32);
        if (q != QML_TENSOR_OK)
            return q;
        if (qml_tensor_launch(g_silu_k, dim3(S), dim3(NT), 0, st, n, R, ws, wst, OD, OZ, OJ, coef) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        if ((q = mm(p->w_up, nE, R, OZ, OG, QML_TENSOR_T_BF16)) != QML_TENSOR_OK)
            return q;
        if (qml_tensor_launch(g_term_k, dim3((E / 8 + NT - 1) / NT, S), dim3(NT), 0, st, n, E, QML_PTR_CAST(const float *, ws), wst, OG,
                              p->h + QML_CAST(size_t, r0) * p->h_rs, p->h_rs, p->w_inj && p->a ? p->a + QML_CAST(size_t, r0) * E : nullptr,
                              p->h_bf ? QML_PTR_CAST(__nv_bfloat16 *, p->h_bf) + QML_CAST(size_t, r0) * E : nullptr) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : q8r_bf_k
//QML_TENSOR_T_Q8_0R rows to the bf16 values the loader's conversion gives (q8r_piece), 8 values a thread
//  in: w — rows of K values; K; n8 — rows x K / 8; out — bf16 [rows][K]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) q8r_bf_k(const uint8_t * w, uint32_t K, size_t n8, __nv_bfloat16 * out)
{
    qml_tensor_griddep_wait();
    for (size_t g = QML_CAST(size_t, blockIdx.x) * NT + threadIdx.x; g < n8; g += QML_CAST(size_t, gridDim.x) * NT)
    {
        const size_t r = g / (K / 8);
        const uint32_t c = QML_CAST(uint32_t, g % (K / 8)) * 8;
        const uint8_t * row = w + r * q8r_bytes(K);
        const __half d = *QML_PTR_CAST(const __half *, row + K + c / 32 * 2);
        *QML_PTR_CAST(uint4 *, out + r * K + c) = q8r_piece(*QML_PTR_CAST(const uint2 *, row + c), d);
    }
}

//------------------------------------------------------------
//Func : g_fused_ok
//  in: p — a gated site
// out: true when the tensor-core read (g_dot_k, g_rz_k, g_up_k) takes the site (any rows: 64-row groups past 64)
//------------------------------------------------------------
bool g_fused_ok(const qml_tensor_mhc_t * p)
{
    const uint32_t CH = g_chunk(p->E), O = p->rank + (p->w_inj ? p->n : 0);
    return CH && p->n <= 4 && p->rank == 256 && p->E % 16 == 0 && QML_PTR_CAST(uintptr_t, p->w_up) % 16 == 0 &&
           QML_CAST(size_t, O + 1) * p->n * (p->E / CH) <= 2 * QML_CAST(size_t, p->n) * p->E &&
           QML_PTR_CAST(uintptr_t, p->w_down) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->norm_w) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, p->x) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->ws) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, p->h) % 16 == 0 && p->h_rs % 4 == 0 &&
           QML_PTR_CAST(uintptr_t, p->a) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->h_bf) % 8 == 0 && g_stride(p->n, p->E, p->rank) % 4 == 0 &&
           (!p->w_inj || QML_PTR_CAST(uintptr_t, p->w_inj) % 16 == 0);
}

//------------------------------------------------------------
//Func : dot_pairs
//  in: none (the current device)
// out: true where g_dot_k's CL form is used: compute capability 10.x
//------------------------------------------------------------
bool dot_pairs()
{
    return qml_tensor_per_device<bool>([] {
        int dev = 0, major = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major == 10;
    });
}

//------------------------------------------------------------
//Func : dot_launch
//qml_tensor_launch, with pairs in clusters of two blocks along x
//  in: k — kernel; g, b — grid, block; pairs; st; args — the kernel's arguments
// out: CUDA status of the launch
//------------------------------------------------------------
template <class... KArgs, class... Args>
cudaError_t dot_launch(void (*k)(KArgs...), dim3 g, dim3 b, bool pairs, cudaStream_t st, Args &&... args)
{
    if (!pairs)
        return qml_tensor_launch(k, g, b, 0, st, std::forward<Args>(args)...);
    cudaLaunchConfig_t c{};
    c.gridDim = g, c.blockDim = b, c.stream = st;
    cudaLaunchAttribute a[2];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = 2, a[0].val.clusterDim.y = 1, a[0].val.clusterDim.z = 1;
    a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[1].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a, c.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    return cudaLaunchKernelEx(&c, k, std::forward<Args>(args)...);
}

//------------------------------------------------------------
//Func : g_route
//a gated site's read (qml_tensor_mhc_t, kind QML_TENSOR_MHC_GATED)
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t g_route(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    const uint32_t n = p->n, E = p->E, R = p->rank, nE = n * E, wst = g_stride(n, E, R);
    const bool q8 = p->w_type == QML_TENSOR_T_Q8_0R;
    if (q8 && (p->rows > 64 || !g_fused_ok(p)))
    {
        // QML_TENSOR_T_Q8_0R weights on a path that reads bf16 rows (more than 64 rows: the GEMMs; or the plain path): their
        // bf16 values (as the loader's conversion) into w_bf, W_down, W_inj, W_up in that order, then the bf16 read
        if (!p->w_bf || R % 32 || nE % 256 || QML_PTR_CAST(uintptr_t, p->w_bf) % 16)
            return QML_TENSOR_E_ARG;
        __nv_bfloat16 * bd = QML_PTR_CAST(__nv_bfloat16 *, p->w_bf), * bi = bd + QML_CAST(size_t, R) * nE;
        __nv_bfloat16 * bu = bi + (p->w_inj ? QML_CAST(size_t, n) * nE : 0);
        auto conv = [&](const void * w, uint32_t rows, uint32_t K, __nv_bfloat16 * out) {
            const size_t n8 = QML_CAST(size_t, rows) * K / 8;
            return qml_tensor_launch(q8r_bf_k, dim3(QML_CAST(uint32_t, std::min<size_t>((n8 + NT - 1) / NT, 4096))), dim3(NT), 0, st,
                                     QML_PTR_CAST(const uint8_t *, w), K, n8, out) == cudaSuccess;
        };
        if (!conv(p->w_down, R, nE, bd) || (p->w_inj && !conv(p->w_inj, n, nE, bi)) || !conv(p->w_up, nE, R, bu))
            return QML_TENSOR_E_CUDA;
        qml_tensor_mhc_t b = *p;
        b.w_type = QML_TENSOR_T_BF16, b.w_down = bd, b.w_inj = p->w_inj ? bi : nullptr, b.w_up = bu;
        return g_route(&b, st);
    }
    if (g_fused_ok(p))
    {
        // the products with W_down / W_inj per stream chunk (many blocks) and the chunks' sums of squares; the RMS and the
        // activations per row; W_up and the mean (the weights read before each waits for the kernel before it)
        const uint32_t O = R + (p->w_inj ? n : 0);
        const uint32_t RG = (p->rows + 63) / 64;                // more than 64 rows (a prefill pass): 64-row groups, 8 tiles each
        const dim3 gu(E / 16, RG);                              // g_up_k: 16 values a block
        const __nv_bfloat16 * wd = QML_PTR_CAST(const __nv_bfloat16 *, p->w_down), * wi = QML_PTR_CAST(const __nv_bfloat16 *, p->w_inj);
        const __nv_bfloat16 * wu = QML_PTR_CAST(const __nv_bfloat16 *, p->w_up);
        const float * wsc = p->ws;
        float * a = p->w_inj ? p->a : nullptr;
        // g_dot_k: the 16-output tiles in as few blocks of k_dw .. k_dw_max warps as hold them (260 outputs: 2 blocks of 9
        // warps; 3 blocks of 8 put 384 blocks a 32-row site on the device, past one wave of 2 blocks an SM: 14.6 -> 13.4 us)
        const uint32_t T = (O + 15) / 16, TB = (T + k_dw_max - 1) / k_dw_max, TW = std::max(k_dw, (T + TB - 1) / TB);
        const uint32_t S = p->rows;
        const uint32_t dw = S <= 8 ? p->dot_warps : 0;          // smaller blocks of g_dot_k (the device's value)
        const dim3 gt(dw ? (T + dw - 1) / dw : TB, n * (E / k_ch), RG);
        // mix_coef: only where g_dot_k reads the streams (up to 64 rows, fp32 streams, 16-byte pieces)
        if (p->mix_coef && (RG > 1 || p->x_type != QML_TENSOR_T_F32 || !p->mix_h || !p->mix_a || !p->x_out || p->x_out == p->x || E % 4 || p->mix_h_rs % 4 ||
                            (QML_PTR_CAST(uintptr_t, p->x) | QML_PTR_CAST(uintptr_t, p->x_out) | QML_PTR_CAST(uintptr_t, p->mix_h) | QML_PTR_CAST(uintptr_t, p->mix_a)) % 16))
            return QML_TENSOR_E_ARG;
        if (RG > 1 && n * (E / k_ch) == k_down_sp && p->dense)
            return g_route_gemm(p, st);
        const int xb = p->x_type == QML_TENSOR_T_BF16 ? 1 : 0;
        if (xb && RG > 1)
            return QML_TENSOR_E_ARG;                            // bf16 streams of many rows: the GEMM path only
        if (RG > 1 && n * (E / k_ch) == k_down_sp)
        {
            // many rows: the squares and r per row, then the products with every split inside a block (the same bits)
            constexpr int DNT = 4, DW = 6;
            constexpr int UNT = 4, UW = 16;
            const uint32_t gr = (S + 8 * UNT - 1) / (8 * UNT);  // g_gate_k: row groups, and group ranges until the blocks fill the device
            uint32_t ep = 1;
            while (ep < E / 16 / UW && ep * gr < 1024)
                ep *= 2;
            const dim3 gg(ep, gr);
            const dim3 gd((O + 16 * DW - 1) / (16 * DW), (S + 8 * DNT - 1) / (8 * DNT));
            const cudaError_t at = qml_tensor_per_device<cudaError_t>([&] { return cudaFuncSetAttribute(g_down_k<DNT, DW>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, g_down_smem(DNT, DW))); });
            if (at != cudaSuccess ||
                qml_tensor_launch(g_square_k, dim3(S), dim3(k_down_sp * 32), 0, st, p->x, n, E, p->norm_w, R, p->ws, wst, p->eps) != cudaSuccess ||
                qml_tensor_launch(g_down_k<DNT, DW>, gd, dim3(DW * 32), g_down_smem(DNT, DW), st, n, E, wd, wi, R, S, p->ws, wst, p->coef) != cudaSuccess ||
                qml_tensor_launch(g_gate_k<UNT, UW>, gg, dim3(UW * 32), 0, st, p->x, n, E, p->norm_w, wu, R, S, wsc, wst, p->h, p->h_rs, a) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            return p->h_bf ? qml_tensor_dequant_bf16(QML_TENSOR_T_F32, p->h, QML_CAST(size_t, p->h_rs) * 4, p->rows, E, p->h_bf, st) : QML_TENSOR_OK;   // h as bf16 too
        }
        // up to 64 rows (a decode step): 8 rows a block of g_up_k (16 past 32 rows), the rest of the rows in further blocks — a
        // block per SM with every row took 23 us a site at 32 rows, this 17 (H200; 64 rows 32 -> 26). g_dot_k: 8 rows a block
        // up to 16 rows, 16 up to 32, 32 up to 64 = two row groups past 8 rows (W_down read twice a site; 8 or 16 rows a block
        // read it 4 times: H200 Qwen4 site at 32 / 64 rows 13.4 -> 12.5 / 19.0 -> 17.4 us). A row's bits do not depend on the
        // rows of its block
        const bool up2 = S > 32;
        const dim3 gv(gu.x, up2 ? (S + 15) / 16 : (S + 7) / 8);
        const uint32_t DN = S <= 16 ? 1 : S <= 32 ? 2 : 4;
        const dim3 gx(gt.x, gt.y, (S + 8 * DN - 1) / (8 * DN)), bx((dw ? dw : TW) * 32);
        // the mix of the site before inside g_dot_k (qml_tensor_mhc_t.mix_coef): the later kernels read the mixed streams x_out
        const float * mc = p->mix_coef, * xr2 = mc ? p->x_out : p->x;
        // more than 32 rows: the two output groups' blocks as a cluster (g_dot_k's CL; B200, a site of 64 rows 14.0 -> 13.4 us, of 17 .. 32
        // rows no gain). Other generations not measured: as before
        const bool pairs = DN == 4 && !q8 && gx.x == 2 && dot_pairs();
        auto dot = [&](auto k) {
            return dot_launch(k, gx, bx, pairs, st, p->x, n, E, p->norm_w, wd, wi, R, S, p->ws, wst, xb, mc, p->mix_h, p->mix_h_rs, p->mix_a, p->x_out,
                                     QML_PTR_CAST(const uint8_t *, p->w_up), q8 ? nE * q8r_bytes(R) : QML_CAST(size_t, nE) * R * 2);
        };
        auto up = [&](auto k) {
            return qml_tensor_launch(k, gv, dim3(128), 0, st, xr2, n, E, p->norm_w, wu, R, S, wsc, wst, p->h, p->h_rs, a, QML_PTR_CAST(__nv_bfloat16 *, p->h_bf), xb);
        };
        // the pair form's split of an SM's memory: half shared memory. By its need alone (16 KB) the driver sets 32 KB, and the change from
        // the 228 KB of the tensor-core product before it held the kernel's loads back (B200, Qwen4 at 64 rows: a site after a
        // projection 15.3 -> 13.9 us; 35 .. 75 % alike, 85 % no gain)
        if (pairs && !qml_tensor_per_device<bool>([] { return cudaFuncSetAttribute(g_dot_k<4, 2, false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50) == cudaSuccess; }))
            return QML_TENSOR_E_CUDA;
        const cudaError_t xr = DN == 1 ? (dw == 6 ? (q8 ? dot(g_dot_k<1, 2, true, true>) : dot(g_dot_k<1, 2, false, true>))
                                        : dw == 3 ? (q8 ? dot(g_dot_k<1, 3, true>) : dot(g_dot_k<1, 3, false>)) : q8 ? dot(g_dot_k<1, 1, true>) : dot(g_dot_k<1, 1, false>))
                             : DN == 2 ? (q8 ? dot(g_dot_k<2, 2, true>) : dot(g_dot_k<2, 2, false>))
                                       : (q8 ? dot(g_dot_k<4, 4, true>) : pairs ? dot(g_dot_k<4, 2, false, false, true>) : dot(g_dot_k<4, 4, false>));
        const bool rz4 = R % 4 == 0 && O % 4 == 0 && wst % 4 == 0 && QML_PTR_CAST(uintptr_t, p->ws) % 16 == 0;
        const uint32_t rzo = NT / 32 * (rz4 ? 4 : 1);           // outputs a block of g_rz_k
        if (xr != cudaSuccess ||
            qml_tensor_launch(rz4 ? g_rz_k<4> : g_rz_k<1>, dim3(p->rows, (O + rzo - 1) / rzo), dim3(NT), 0, st, n, E, R, p->w_inj ? 1 : 0, p->ws, wst, p->coef, p->eps) !=
                cudaSuccess ||
            (up2 ? (q8 ? up(g_up_k<2, true>) : up(g_up_k<2, false>)) : (q8 ? up(g_up_k<1, true>) : up(g_up_k<1, false>))) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        return QML_TENSOR_OK;
    }
    if (p->x_type == QML_TENSOR_T_BF16)
        return QML_TENSOR_E_ARG;
    g_norm_k<<<dim3(n, p->rows), NT, 0, st>>>(p->x, n, E, p->norm_w, p->eps, p->ws, wst);
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    for (uint32_t r0 = 0; r0 < p->rows; r0 += QML_TENSOR_MV_MAX_S)
    {
        const uint32_t S = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, p->rows - r0);
        float * w0 = p->ws + QML_CAST(size_t, r0) * wst;
        qml_tensor_status_t q = g_mv(p->w_down, R, nE, w0, w0 + 2 * QML_CAST(size_t, nE), wst, S, st);
        if (q == QML_TENSOR_OK && p->w_inj)
            q = g_mv(p->w_inj, n, nE, w0, w0 + 2 * QML_CAST(size_t, nE) + R, wst, S, st);
        if (q != QML_TENSOR_OK)
            return q;
    }
    g_act_k<<<p->rows, NT, 0, st>>>(p->ws, wst, n, E, R, p->coef, p->w_inj ? 1 : 0);
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    for (uint32_t r0 = 0; r0 < p->rows; r0 += QML_TENSOR_MV_MAX_S)
    {
        const uint32_t S = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, p->rows - r0);
        float * w0 = p->ws + QML_CAST(size_t, r0) * wst;
        const qml_tensor_status_t q = g_mv(p->w_up, nE, R, w0 + 2 * QML_CAST(size_t, nE), w0 + nE, wst, S, st);
        if (q != QML_TENSOR_OK)
            return q;
    }
    g_mean_k<<<dim3((E + NT - 1) / NT, p->rows), NT, 0, st>>>(p->ws, wst, n, E, p->h, p->h_rs, p->w_inj ? p->a : nullptr);
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return p->h_bf ? qml_tensor_dequant_bf16(QML_TENSOR_T_F32, p->h, QML_CAST(size_t, p->h_rs) * 4, p->rows, E, p->h_bf, st) : QML_TENSOR_OK;   // h as bf16 too
}

//------------------------------------------------------------
//Func : site_ok
//  in: p — the site; mix — for qml_tensor_mhc_mix (a gated mix with a NULL reads no h)
// out: true when its fields may reach the GPU
//------------------------------------------------------------
bool site_ok(const qml_tensor_mhc_t * p, bool mix)
{
    const bool g = p && p->kind == QML_TENSOR_MHC_GATED;
    if (!p || !p->x || (!p->h && !(g && mix && !p->a)) || (!p->a && !g) || p->n < 2 || p->n > MAXN || !p->E || !p->rows || p->h_rs < p->E ||
        (p->x_type != QML_TENSOR_T_F32 && p->x_type != QML_TENSOR_T_BF16))
        return false;
    if (p->kind == QML_TENSOR_MHC_GATED)
        return p->rank && p->rank % 32 == 0 && (p->n * p->E) % 32 == 0 && p->norm_w && p->w_down && p->w_up && p->ws &&
               QML_PTR_CAST(uintptr_t, p->ws) % 16 == 0 && (!p->w_inj || p->coef);
    if (p->kind)
        return false;
    if (!p->w_pre)
        return true;
    return p->w_post && p->w_res && p->b_pre && p->b_post && p->b_res && p->s_pre && p->s_post && p->s_res && p->mix && p->coef &&
           (p->w_type == QML_TENSOR_T_F32 || p->w_type == QML_TENSOR_T_BF16);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_mhc_route
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_mhc_route(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    if (!site_ok(p, false) || !p->h)
        return QML_TENSOR_E_ARG;
    if (p->kind == QML_TENSOR_MHC_GATED)
        return g_route(p, st);
    if (p->x_type == QML_TENSOR_T_BF16)
        return QML_TENSOR_E_ARG;                                // the selector kind reads fp32 streams
    const dim3 gin((p->E + NT - 1) / NT, p->rows);
    if (p->rows > k_few_rows)                                   // many rows: one block per row keeps the SMs busy
        mhc_route_k<<<p->rows, NT, 0, st>>>(p->x, p->n, p->E, p->w_type, p->w_pre, p->w_post, p->w_res, p->b_pre, p->b_post, p->b_res,
                                            p->s_pre, p->s_post, p->s_res, p->mix, p->post_factor, p->eps, p->coef, p->h, p->h_rs, p->a);
    else if (!p->w_pre)
        sel_in_k<<<gin, NT, 0, st>>>(p->x, p->n, p->E, 0, p->coef, p->h, p->h_rs, p->a);
    else
    {
        // few rows (decode): one block per product, then the coefficients, then the input over the values
        const uint32_t nz = 2 * p->n + (p->n - 1) * (p->n - 1);
        sel_dot_k<<<dim3(nz + 1, p->rows), NT, 0, st>>>(p->x, p->n, p->E, p->w_type, p->w_pre, p->w_post, p->w_res, p->coef);
        sel_coef_k<<<p->rows, 32, 0, st>>>(p->n, p->E, p->b_pre, p->b_post, p->b_res, p->s_pre, p->s_post, p->s_res, p->mix, p->post_factor,
                                           p->eps, p->coef);
        sel_in_k<<<gin, NT, 0, st>>>(p->x, p->n, p->E, 1, p->coef, p->h, p->h_rs, p->a);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_mhc_mix
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_mhc_mix(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    if (!site_ok(p, true))
        return QML_TENSOR_E_ARG;
    if (p->kind == QML_TENSOR_MHC_GATED)
    {
        if (!p->w_inj)
            return QML_TENSOR_E_ARG;                            // the final read has nothing to write back
        const auto al = [](const void * q) { return QML_PTR_CAST(uintptr_t, q) % 16 == 0; };
        if (!p->a && !(p->x_type == QML_TENSOR_T_BF16 && p->E % 8 == 0 && al(p->x) && al(p->add_a) && al(p->add_b)))
            return QML_TENSOR_E_ARG;                            // the branch outputs alone: bf16 streams only (g_mix8_k)
        if (p->x_type == QML_TENSOR_T_BF16 && p->E % 8 == 0 && p->h_rs % 4 == 0 && al(p->x) && al(p->h) && al(p->a) && al(p->add_a) && al(p->add_b))
            g_mix8_k<<<dim3((p->E / 8 + NT - 1) / NT, p->rows), NT, 0, st>>>(QML_PTR_CAST(__nv_bfloat16 *, p->x), p->n, p->E, p->coef, p->h, p->h_rs, p->a, p->add_a,
                                                                              p->add_b);
        else if (p->x_type == QML_TENSOR_T_F32 && p->E % 4 == 0 && p->h_rs % 4 == 0 && al(p->x) && al(p->h) && al(p->a) && al(p->add_a) && al(p->add_b))
            return qml_tensor_launch(g_mix_k<4>, dim3((p->E / 4 + NT - 1) / NT, p->rows), dim3(NT), 0, st, p->x, p->n, p->E, p->coef, p->h, p->h_rs, p->a,
                                     p->add_a, p->add_b, 0) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
        else
            return qml_tensor_launch(g_mix_k<1>, dim3((p->E + NT - 1) / NT, p->rows), dim3(NT), 0, st, p->x, p->n, p->E, p->coef, p->h, p->h_rs, p->a,
                                     p->add_a, p->add_b, p->x_type == QML_TENSOR_T_BF16 ? 1 : 0) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (p->x_type == QML_TENSOR_T_BF16 && p->w_pre)
        return QML_TENSOR_E_ARG;
    mhc_mix_k<<<dim3((p->E + NT - 1) / NT, p->rows), NT, 0, st>>>(p->x, p->n, p->E, p->w_pre ? 1 : 0, p->coef, p->h, p->h_rs, p->a,
                                                                     p->x_type == QML_TENSOR_T_BF16 ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
