// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_wide.cu — Mistral 5's own steps (docs/MODEL-MISTRAL5.md): the wide residual's reads and writes over
// n streams, the gated delta product's rows (each token's Householder steps laid out as gated delta net rows, and the last
// step's outputs gathered through a gated RMS norm per head with a weight per channel), and the clamped ReLU^2.
// fp32 throughout; every row is computed alone (the same bits whatever the other rows).

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <algorithm>
#include <cmath>

namespace
{
constexpr int k_nt = 256;

//------------------------------------------------------------
//Func : wide_read_k
//out[r][e] = sum_i f[i] s[r][i][e] (streams in order; f NULL: n is 1 and the factor 1), optionally RMS-normed by w into normed.
//One block of k_rd threads a row, the read row kept in shared memory (E floats) for the norm; 4 values a thread step where
//E is a multiple of 4 (each value's sum in the same order either way); up to 12,288 such values a thread's groups stay in
//registers with every load issued first (one block a row took 4.6 us for Mistral 5's 5,632 values on H200: each stream's
//load and each norm weight waited for in turn). Waits for the previous kernel after its constant loads
//(qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL), as this file's other kernels do first
//  in: s; n; E; f; w (NULL: no norm); eps; out (may be NULL), normed (may be NULL)
// out: none
//------------------------------------------------------------
constexpr int k_rd = 1024;
__global__ void __launch_bounds__(k_rd) wide_read_k(const float * s, uint32_t n, uint32_t E, const float * f, const float * w, float eps,
                                                    float * out, float * normed)
{
    extern __shared__ float vrow[];
    const uint32_t r = blockIdx.x;
    const float * row = s + QML_CAST(uint64_t, r) * n * E;
    __shared__ float part[k_rd / 32];
    const bool regs = E % 4 == 0 && E <= k_rd * 4 * 3;
    // the factors and the norm weights (no kernel of a step writes them) before the wait for the previous kernel
    float fi[8];
    for (uint32_t i = 0; i < n && i < 8; i++)
        fi[i] = f ? f[i] : 1.0f;
    float4 w4[3];
#pragma unroll
    for (uint32_t k = 0; k < 3; k++)
    {
        const uint32_t e = threadIdx.x * 4 + k * k_rd * 4;
        if (regs && e < E && normed)
            w4[k] = *QML_PTR_CAST(const float4 *, w + e);
    }
    qml_tensor_griddep_wait();
    float ss = 0.0f;
    if (regs)
    {
        // a thread's (at most 3) groups of 4 values in registers: every stream's loads and the norm weights issued before the
        // sums (the same sums in the same order: stream 0 first), the normed values from the registers
        float4 v4[3];
#pragma unroll
        for (uint32_t k = 0; k < 3; k++)
        {
            const uint32_t e = threadIdx.x * 4 + k * k_rd * 4;
            if (e >= E)
                break;
            float4 x[8];
#pragma unroll
            for (uint32_t i = 0; i < 8; i++)
                if (i < n)
                    x[i] = *QML_PTR_CAST(const float4 *, row + QML_CAST(uint64_t, i) * E + e);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t i = 0; i < 8; i++)
                if (i < n)
                    v.x = __fmaf_rn(fi[i], x[i].x, v.x), v.y = __fmaf_rn(fi[i], x[i].y, v.y), v.z = __fmaf_rn(fi[i], x[i].z, v.z),
                    v.w = __fmaf_rn(fi[i], x[i].w, v.w);
            if (out)
                *QML_PTR_CAST(float4 *, out + QML_CAST(uint64_t, r) * E + e) = v;
            v4[k] = v;
            ss = __fmaf_rn(v.x, v.x, ss), ss = __fmaf_rn(v.y, v.y, ss), ss = __fmaf_rn(v.z, v.z, ss), ss = __fmaf_rn(v.w, v.w, ss);
        }
        if (!normed)
            return;
        ss = warp_sum(ss);
        if ((threadIdx.x & 31) == 0)
            part[threadIdx.x >> 5] = ss;
        __syncthreads();
        float t = 0.0f;
        for (int q = 0; q < k_rd / 32; q++)
            t += part[q];
        const float sc = rsqrtf(t / QML_CAST(float, E) + eps);
#pragma unroll
        for (uint32_t k = 0; k < 3; k++)
        {
            const uint32_t e = threadIdx.x * 4 + k * k_rd * 4;
            if (e >= E)
                break;
            const float4 v = v4[k], wv = w4[k];
            *QML_PTR_CAST(float4 *, normed + QML_CAST(uint64_t, r) * E + e) =
                make_float4(v.x * sc * wv.x, v.y * sc * wv.y, v.z * sc * wv.z, v.w * sc * wv.w);
        }
        return;
    }
    if (E % 4 == 0)
    {
        for (uint32_t e = threadIdx.x * 4; e < E; e += k_rd * 4)
        {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i = 0; i < n; i++)
            {
                const float4 x = *QML_PTR_CAST(const float4 *, row + QML_CAST(uint64_t, i) * E + e);
                v.x = __fmaf_rn(fi[i], x.x, v.x), v.y = __fmaf_rn(fi[i], x.y, v.y), v.z = __fmaf_rn(fi[i], x.z, v.z), v.w = __fmaf_rn(fi[i], x.w, v.w);
            }
            if (out)
                *QML_PTR_CAST(float4 *, out + QML_CAST(uint64_t, r) * E + e) = v;
            if (normed)
                *QML_PTR_CAST(float4 *, vrow + e) = v;
            ss = __fmaf_rn(v.x, v.x, ss), ss = __fmaf_rn(v.y, v.y, ss), ss = __fmaf_rn(v.z, v.z, ss), ss = __fmaf_rn(v.w, v.w, ss);
        }
    }
    else
        for (uint32_t e = threadIdx.x; e < E; e += k_rd)
        {
            float v = 0.0f;
            for (uint32_t i = 0; i < n; i++)
                v = __fmaf_rn(fi[i], row[QML_CAST(uint64_t, i) * E + e], v);
            if (out)
                out[QML_CAST(uint64_t, r) * E + e] = v;
            if (normed)
                vrow[e] = v;
            ss = __fmaf_rn(v, v, ss);
        }
    if (!normed)
        return;
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0)
        part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.0f;
    for (int q = 0; q < k_rd / 32; q++)
        t += part[q];
    const float sc = rsqrtf(t / QML_CAST(float, E) + eps);
    for (uint32_t e = threadIdx.x; e < E; e += k_rd)
        normed[QML_CAST(uint64_t, r) * E + e] = vrow[e] * sc * w[e];
}

//------------------------------------------------------------
//Func : wide_write_k
//s[r][i][e] = s[r][i][e] retain[i] + write[i] (u[r][e] (+ u2_scale u2[r][e])); h (not NULL): every stream set to h[r][e] instead
//  in: s; n (at most 8); E; rows; retain, write; u, u2 (may be NULL), u2_scale; h (may be NULL)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) wide_write_k(float * s, uint32_t n, uint32_t E, uint64_t total, const float * retain, const float * write,
                                                     const float * u, const float * u2, float u2_scale, const float * h)
{
    float rt[8], wr[8];                                               // constants: before the wait
#pragma unroll
    for (uint32_t i = 0; i < 8; i++)
        if (!h && i < n)
            rt[i] = retain[i], wr[i] = write[i];
    qml_tensor_griddep_wait();
    for (uint64_t k = QML_CAST(uint64_t, blockIdx.x) * k_nt + threadIdx.x; k < total; k += QML_CAST(uint64_t, gridDim.x) * k_nt)
    {
        const uint64_t r = k / E, e = k % E;
        float * row = s + r * n * E;
        if (h)
        {
            for (uint32_t i = 0; i < n; i++)
                row[QML_CAST(uint64_t, i) * E + e] = h[k];
            continue;
        }
        float x[8];                                                   // every stream's load issued before the first store
#pragma unroll
        for (uint32_t i = 0; i < 8; i++)
            if (i < n)
                x[i] = row[QML_CAST(uint64_t, i) * E + e];
        const float up = u2 ? __fmaf_rn(u2_scale, u2[k], u[k]) : u[k];
#pragma unroll
        for (uint32_t i = 0; i < 8; i++)
            if (i < n)
                row[QML_CAST(uint64_t, i) * E + e] = __fmaf_rn(up, wr[i], __fmul_rn(x[i], rt[i]));
    }
}

//------------------------------------------------------------
//Func : gdp_expand_k
//one token's gated delta product as `steps` gated delta net rows: row t steps + j has the j-th key / value / beta; q only on
//the last step (zeros before), the decay only on the first (log decay 0 after): g = max(a_neg softplus(alpha + dt), floor).
//Blocks (row, y): block y the channels y k_nt, (y + gridDim.y) k_nt, ..; y 0 the gates too (one block a row took 11.7 us for
//Mistral 5's three steps of a token on H200)
//  in: qk — [2][S][HB][Sk], HB = Hk (1 + steps) / 2: a token's heads q [Hk] | k [Hk][steps], its first HB and its last HB; v —
//      [S][Hv][steps][Sv] at stride v_ts; S; Hk, Sk, Hv, Sv, steps;
//      alpha [S][Hv], beta_in [S][Hv][steps] at their strides; a_neg, dt — [Hv]; floor; q3, k3, v3, g3, b3 (out)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) gdp_expand_k(const float * qk, const float * v, uint64_t v_ts, uint32_t S, uint32_t Hk, uint32_t Sk, uint32_t Hv, uint32_t Sv,
                                                     uint32_t steps, const float * alpha, uint64_t a_ts, const float * beta_in, uint64_t b_ts,
                                                     const float * a_neg, const float * dt, float floor, float * q3, float * k3, float * v3,
                                                     float * g3, float * b3)
{
    const uint32_t t = blockIdx.x / steps, j = blockIdx.x % steps;
    const float * row = v + QML_CAST(uint64_t, t) * v_ts;
    const uint64_t out_row = QML_CAST(uint64_t, t) * steps + j;
    const uint32_t QD = Hk * Sk, HB = Hk * (1 + steps) / 2;
    const uint32_t c0 = blockIdx.y * k_nt + threadIdx.x, cs = gridDim.y * k_nt;
    const auto head = [&](uint32_t h) { return qk + ((QML_CAST(uint64_t, h / HB) * S + t) * HB + h % HB) * Sk; };
    qml_tensor_griddep_wait();
    for (uint32_t c = c0; c < Hk * Sk; c += cs)
    {
        const uint32_t h = c / Sk, i = c % Sk;
        const float qv = j + 1 == steps ? head(h)[i] : 0.0f, kv = head(Hk + h * steps + j)[i];
        q3[out_row * QD + c] = qv;
        k3[out_row * QD + c] = kv;
    }
    for (uint32_t c = c0; c < Hv * Sv; c += cs)
    {
        const uint32_t h = c / Sv, i = c % Sv;
        v3[out_row * Hv * Sv + c] = row[(QML_CAST(uint64_t, h) * steps + j) * Sv + i];
    }
    for (uint32_t h = threadIdx.x; blockIdx.y == 0 && h < Hv; h += k_nt)
    {
        float g = 0.0f;
        if (j == 0)
        {
            const float z = alpha[QML_CAST(uint64_t, t) * a_ts + h] + dt[h];
            const float sp = z > 20.0f ? z : log1pf(expf(z));          // softplus (torch's threshold 20)
            g = fmaxf(a_neg[h] * sp, floor);
        }
        g3[out_row * Hv + h] = g;
        const float bv = beta_in[QML_CAST(uint64_t, t) * b_ts + QML_CAST(uint64_t, h) * steps + j];
        b3[out_row * Hv + h] = 1.0f / (1.0f + expf(-bv));
    }
}

//------------------------------------------------------------
//Func : gdp_gather_k
//each token's last-step output per value head, gated before the norm (the reference's RMSNormGated, norm_before_gate False):
//g = o silu(z), then rmsnorm of g over its Sv values times w (a weight per channel)
//  in: o3 — [S steps][Hv][Sv]; steps; Hv, Sv (at most 1024); z — [S][Hv Sv] at stride z_ts; w — [Hv Sv]; eps; out — [S][Hv Sv] (out)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(64) gdp_gather_k(const float * o3, uint32_t steps, uint32_t Hv, uint32_t Sv, const float * z, uint64_t z_ts,
                                                   const float * w, float eps, float * out)
{
    const uint32_t t = blockIdx.x / Hv, h = blockIdx.x % Hv;
    const float * o = o3 + ((QML_CAST(uint64_t, t) * steps + steps - 1) * Hv + h) * Sv;
    float * y = out + QML_CAST(uint64_t, t) * Hv * Sv + QML_CAST(uint64_t, h) * Sv;
    __shared__ float part[2];
    qml_tensor_griddep_wait();
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < Sv; i += 64)
    {
        const float zv = z[QML_CAST(uint64_t, t) * z_ts + h * Sv + i];
        const float g = o[i] * (zv / (1.0f + expf(-zv)));
        y[i] = g;
        ss = __fmaf_rn(g, g, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0)
        part[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float sc = rsqrtf((part[0] + part[1]) / QML_CAST(float, Sv) + eps);
    for (uint32_t i = threadIdx.x; i < Sv; i += 64)
        y[i] = y[i] * sc * w[h * Sv + i];
}

//------------------------------------------------------------
//Func : relu2_clamp_k
//x = relu(c tanh(x / c))^2 in place
//  in: x; n; c
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) relu2_clamp_k(float * x, uint64_t n, float c)
{
    qml_tensor_griddep_wait();
    for (uint64_t k = QML_CAST(uint64_t, blockIdx.x) * k_nt + threadIdx.x; k < n; k += QML_CAST(uint64_t, gridDim.x) * k_nt)
    {
        const float v = fmaxf(c * tanhf(x[k] / c), 0.0f);
        x[k] = v * v;
    }
}

//------------------------------------------------------------
//Func : grid_of
//  in: n — elements
// out: blocks of k_nt threads (at most 65,536)
//------------------------------------------------------------
unsigned grid_of(uint64_t n)
{
    return QML_CAST(unsigned, std::min<uint64_t>((n + k_nt - 1) / k_nt, 65536));
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_wide_read
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_wide_read(const float * s, uint32_t n, uint32_t E, uint32_t rows, const float * f, const float * w, float eps,
                                         float * out, float * normed, cudaStream_t st)
{
    if (!s || (!f && n != 1) || !n || n > 8 || !E || E > 12288 || !rows || (!out && !normed) || (normed && !w))
        return QML_TENSOR_E_ARG;
    const size_t sh = normed ? QML_CAST(size_t, E) * 4 : 0;
    if (sh > 48 * 1024 && cudaFuncSetAttribute(wide_read_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sh)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_launch(wide_read_k, dim3(rows), dim3(k_rd), sh, st, s, n, E, f, w, eps, out, normed);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_wide_write
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_wide_write(float * s, uint32_t n, uint32_t E, uint32_t rows, const float * retain, const float * write, const float * u,
                                          const float * u2, float u2_scale, const float * h, cudaStream_t st)
{
    if (!s || !n || n > 8 || !E || !rows || (!h && (!retain || !write || !u)))
        return QML_TENSOR_E_ARG;
    const uint64_t total = QML_CAST(uint64_t, rows) * E;
    qml_tensor_launch(wide_write_k, dim3(grid_of(total)), dim3(k_nt), 0, st, s, n, E, total, retain, write, u, u2, u2_scale, h);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_gdp_expand
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdp_expand(const float * qk, const float * v, uint64_t v_ts, uint32_t S, uint32_t Hk, uint32_t Sk, uint32_t Hv, uint32_t Sv, uint32_t steps,
                                          const float * alpha, uint64_t a_ts, const float * beta_in, uint64_t b_ts, const float * a_neg,
                                          const float * dt, float floor, float * q3, float * k3, float * v3, float * g3, float * b3, cudaStream_t st)
{
    if (!qk || !v || !S || !Hk || !Sk || !Hv || !Sv || !steps || Hk * (1 + steps) % 2 || !alpha || !beta_in || !a_neg || !dt || !q3 || !k3 || !v3 || !g3 || !b3 || Hk != Hv)
        return QML_TENSOR_E_ARG;
    const uint32_t ch = std::max(Hk * Sk, Hv * Sv), y = std::min<uint32_t>((ch + k_nt - 1) / k_nt, 32);
    qml_tensor_launch(gdp_expand_k, dim3(S * steps, y), dim3(k_nt), 0, st, qk, v, v_ts, S, Hk, Sk, Hv, Sv, steps, alpha, a_ts, beta_in, b_ts, a_neg, dt, floor, q3, k3, v3, g3, b3);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_gdp_gather
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdp_gather(const float * o3, uint32_t S, uint32_t steps, uint32_t Hv, uint32_t Sv, const float * z, uint64_t z_ts,
                                          const float * w, float eps, float * out, cudaStream_t st)
{
    if (!o3 || !S || !steps || !Hv || !Sv || Sv > 1024 || !z || !w || !out)
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(gdp_gather_k, dim3(S * Hv), dim3(64), 0, st, o3, steps, Hv, Sv, z, z_ts, w, eps, out);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_relu2_clamp
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_relu2_clamp(float * x, uint64_t n, float c, cudaStream_t st)
{
    if (!x || !n || !(c > 0.0f))
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(relu2_clamp_k, dim3(grid_of(n)), dim3(k_nt), 0, st, x, n, c);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
