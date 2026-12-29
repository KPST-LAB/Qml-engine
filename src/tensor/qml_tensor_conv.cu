// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_conv.cu — causal depthwise conv1d with per-slot input history, and the norms of a recurrent
// layer (L2 of q / k, RMS, gated RMS). The qml kernels (no ggml).
//
// conv: out[t][c] = act(sum_j w[c][j] * xin[t + j][c]) where xin is the slot's last K - 1 inputs followed by the
// sequence's rows; afterwards the slot keeps the last K - 1 rows of xin. Each output is the same sum in the same
// order wherever the pass is split, so a split pass gives the same bits as one pass.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <vector>

namespace
{
constexpr int CT = 128;     // channels per block
constexpr int TT = 64;      // tokens per block
constexpr int MAXS = 128;   // sequences per launch (more are run in groups)

//------------------------------------------------------------
//Type : ctab_t — the checked sequences of a launch, passed by value
//------------------------------------------------------------
struct ctab_t
{
    uint32_t tok[MAXS], len[MAXS], slot[MAXS];
    uint32_t seq0;          // the launch's first sequence times the device slot table's stride (slot_dev)
};

// history rows a slot keeps per channel, (K - 1) x dilation at most (Qwen4 n-gram conv: 3 x 3)
constexpr uint32_t k_max_hist = 16;

//------------------------------------------------------------
//Func : conv_out_k
//one block per (sequence, 128 channels, 64 tokens)
//  in: p fields; tab — checked table
// out: none
//------------------------------------------------------------
__global__ void conv_out_k(const float * x, uint64_t x_ts, const float * w, const float * state_in, float * out, uint64_t out_ts,
                           uint32_t ch, uint32_t K, uint32_t dil, uint32_t silu, const ctab_t tab, const uint32_t * slot_dev, uint32_t slot_ds)
{
    const qml_tensor_seq_t sq{tab.tok[blockIdx.x], tab.len[blockIdx.x], slot_dev ? slot_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : tab.slot[blockIdx.x]};
    const uint32_t c = blockIdx.y * CT + threadIdx.x, t0 = blockIdx.z * TT;
    if (c >= ch || t0 >= sq.n_tokens)
        return;
    const uint32_t H = (K - 1) * dil;
    const float * hs = state_in + (QML_CAST(size_t, sq.slot) * ch + c) * H;
    float wr[8];
    for (uint32_t j = 0; j < K; j++)
        wr[j] = w[QML_CAST(size_t, c) * K + j];
    const uint32_t t1 = min(sq.n_tokens, t0 + TT);
    for (uint32_t t = t0; t < t1; t++)
    {
        float s = 0.f;
        for (uint32_t j = 0; j < K; j++)
        {
            const uint32_t m = t + j * dil;   // index into xin
            const float xv = m < H ? hs[m] : x[(QML_CAST(size_t, sq.tok_offset) + m - H) * x_ts + c];
            s += wr[j] * xv;
        }
        out[(QML_CAST(size_t, sq.tok_offset) + t) * out_ts + c] = silu ? s / (1.f + expf(-s)) : s;
    }
}

//------------------------------------------------------------
//Func : conv_state_k
//the slot's new history: the last K - 1 rows of xin (read all, then write: in place is safe)
//  in: p fields; tab — checked table
// out: none
//------------------------------------------------------------
__global__ void conv_state_k(const float * x, uint64_t x_ts, const float * state_in, float * state_out, uint32_t ch, uint32_t K,
                             uint32_t dil, const ctab_t tab, const uint32_t * slot_dev, uint32_t slot_ds, const uint32_t * slot_out_dev)
{
    const qml_tensor_seq_t sq{tab.tok[blockIdx.x], tab.len[blockIdx.x], slot_dev ? slot_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : tab.slot[blockIdx.x]};
    const uint32_t c = blockIdx.y * CT + threadIdx.x;
    if (c >= ch)
        return;
    const uint32_t H = (K - 1) * dil;
    const float * hs = state_in + (QML_CAST(size_t, sq.slot) * ch + c) * H;
    float nv[k_max_hist];
    for (uint32_t m = 0; m < H; m++)
    {
        const uint32_t idx = sq.n_tokens + m;
        nv[m] = idx < H ? hs[idx] : x[(QML_CAST(size_t, sq.tok_offset) + idx - H) * x_ts + c];
    }
    const uint32_t os = slot_out_dev ? slot_out_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : sq.slot;
    float * ho = state_out + (QML_CAST(size_t, os) * ch + c) * H;
    for (uint32_t m = 0; m < H; m++)
        ho[m] = nv[m];
}

//------------------------------------------------------------
//Func : put4_bf
//4 values rounded to bf16 as one 8-byte store
//  in: p (8-byte aligned); v
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void put4_bf(__nv_bfloat16 * p, float4 v)
{
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *QML_PTR_CAST(const uint32_t *, &a), u.y = *QML_PTR_CAST(const uint32_t *, &b);
    *QML_PTR_CAST(uint2 *, p) = u;
}

//------------------------------------------------------------
//Func : conv_out4_k
//conv_out_k for K taps at dilation D (compile-time) with 4 channels a thread (16-byte loads and stores): block per (sequence,
//4 CT channels, TT tokens); the last (K - 1) D + 1 inputs stay in registers while the tokens go by (each input read once).
//The products and their order are conv_out_k's (the same bits). A warp is one head of CT channels: the first 2 l2_heads
//heads' outputs are L2-normed into l2_q / l2_k with qml_tensor_l2norm's sums (the same bits), in place of out (nothing reads
//those channels of out after the norm: 16 KB a row less written, Qwen4's 16 + 16 heads)
//  in: as conv_out_k (ch, x_ts, out_ts multiples of 4; x, out 16-byte aligned); l2_heads, l2_eps, l2_q, l2_k — as
//      qml_tensor_conv_t's (l2_heads 0: none); OB 1: out, l2_q and l2_k hold bf16 values (each rounded once; strides in values)
// out: none
//------------------------------------------------------------
template <int K, int D, int OB = 0>
__global__ void __launch_bounds__(CT) conv_out4_k(const float * x, uint64_t x_ts, const float * w, const float * state_in, float * out, uint64_t out_ts,
                                                  uint32_t ch, uint32_t silu, const ctab_t tab, const uint32_t * slot_dev, uint32_t slot_ds,
                                                  uint32_t l2_heads, float l2_eps, float * l2_q, float * l2_k)
{
    constexpr uint32_t H = (K - 1) * D;
    const qml_tensor_seq_t sq{tab.tok[blockIdx.x], tab.len[blockIdx.x], slot_dev ? slot_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : tab.slot[blockIdx.x]};
    const uint32_t c = (blockIdx.y * CT + threadIdx.x) * 4, t0 = blockIdx.z * TT, hd = c / CT;   // hd: the warp's head
    if (c >= ch || t0 >= sq.n_tokens)
        return;
    const float * hs = state_in + (QML_CAST(size_t, sq.slot) * ch + c) * H;   // channel c + q's history at hs + q H
    float4 wr[K];
#pragma unroll
    for (int j = 0; j < K; j++)
        wr[j] = make_float4(w[QML_CAST(size_t, c) * K + j], w[QML_CAST(size_t, c + 1) * K + j], w[QML_CAST(size_t, c + 2) * K + j], w[QML_CAST(size_t, c + 3) * K + j]);
    // input m of the window (m < H: the history, then the tokens)
    auto xin = [&](uint32_t m) {
        return m < H ? make_float4(hs[m], hs[H + m], hs[2 * H + m], hs[3 * H + m])
                     : *QML_PTR_CAST(const float4 *, x + (QML_CAST(size_t, sq.tok_offset) + m - H) * x_ts + c);
    };
    float4 win[H + 1];
#pragma unroll
    for (uint32_t i = 0; i < H; i++)
        win[i] = xin(t0 + i);
    const uint32_t t1 = min(sq.n_tokens, t0 + TT);
    // the next two tokens' inputs asked for ahead (the stores below may alias x for the compiler: it keeps one load a thread
    // in flight otherwise; 8,162-token pass 185.3 -> 169.6 us a layer, four ahead 176.7)
    float4 nx0 = xin(t0 + H), nx1 = t0 + 1 < t1 ? xin(t0 + 1 + H) : nx0;
    for (uint32_t t = t0; t < t1; t++)
    {
        win[H] = nx0, nx0 = nx1;
        if (t + 2 < t1)
            nx1 = xin(t + 2 + H);
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int j = 0; j < K; j++)
        {
            const float4 v = win[j * D];
            s.x += wr[j].x * v.x, s.y += wr[j].y * v.y, s.z += wr[j].z * v.z, s.w += wr[j].w * v.w;
        }
        if (silu)
            s = make_float4(s.x / (1.f + expf(-s.x)), s.y / (1.f + expf(-s.y)), s.z / (1.f + expf(-s.z)), s.w / (1.f + expf(-s.w)));
        if (hd >= 2 * l2_heads)
        {
            if (OB)
                put4_bf(QML_PTR_CAST(__nv_bfloat16 *, out) + (QML_CAST(size_t, sq.tok_offset) + t) * out_ts + c, s);
            else
                *QML_PTR_CAST(float4 *, out + (QML_CAST(size_t, sq.tok_offset) + t) * out_ts + c) = s;
        }
        else
        {
            // the head's L2 norm as l2norm_k: lane l adds the head's values l, l + 32, l + 64, l + 96 in order (lane l / 4 + 8 k
            // holds value l + 32 k as its component l % 4), then the warp tree
            const uint32_t lane = threadIdx.x & 31;
            float ss = 0.f;
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)
            {
                const int src = QML_CAST(int, (lane >> 2) + 8 * k);
                const float vx = __shfl_sync(0xffffffffu, s.x, src), vy = __shfl_sync(0xffffffffu, s.y, src);
                const float vz = __shfl_sync(0xffffffffu, s.z, src), vw = __shfl_sync(0xffffffffu, s.w, src);
                const uint32_t cp = lane & 3;
                const float v = cp == 0 ? vx : cp == 1 ? vy : cp == 2 ? vz : vw;
                ss += v * v;
            }
            const float sc = rsqrtf(fmaxf(warp_sum(ss), l2_eps * l2_eps));
            const size_t oo = ((QML_CAST(size_t, sq.tok_offset) + t) * l2_heads + hd % l2_heads) * CT + 4 * lane;
            const float4 ov = make_float4(s.x * sc, s.y * sc, s.z * sc, s.w * sc);
            if (OB)
                put4_bf(QML_PTR_CAST(__nv_bfloat16 *, hd < l2_heads ? l2_q : l2_k) + oo, ov);
            else
                *QML_PTR_CAST(float4 *, (hd < l2_heads ? l2_q : l2_k) + oo) = ov;
        }
#pragma unroll
        for (uint32_t i = 0; i < H; i++)
            win[i] = win[i + 1];
    }
}

//------------------------------------------------------------
//Func : conv_step_k
//one token per sequence (a decode step): conv_out_k and conv_state_k in one launch, thread per channel (it reads the
//channel's history and weights, waits for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL),
//reads the token, then writes the output and the history: the same sums and rows)
//  in: p fields; tab — checked table
// out: none
//------------------------------------------------------------
template <int KC, int DC>
__global__ void conv_step_k(const float * x, uint64_t x_ts, const float * w, const float * state_in, float * state_out, float * out, uint64_t out_ts,
                            uint32_t ch, uint32_t K, uint32_t dil, uint32_t silu, const ctab_t tab, const uint32_t * slot_dev, uint32_t slot_ds,
                            const uint32_t * slot_out_dev, float * state_mid, uint32_t tok_next, uint32_t l2_heads, float l2_eps, float * l2_q,
                            float * l2_k, const uint32_t * slot_mid_dev)
{
    __shared__ float l2v[2][CT];
    __shared__ float l2s[2];
    const uint32_t tok = tab.tok[blockIdx.x], slot = slot_dev ? slot_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : tab.slot[blockIdx.x];
    const uint32_t c = blockIdx.y * CT + threadIdx.x;
    const bool l2 = blockIdx.y < 2 * l2_heads;                  // a Q or K head: the whole block (CT = 128 channels) is its head
    if (c >= ch)
        return;
    if (KC)
        K = KC, dil = DC;                                         // the common shapes fixed: hv stays in registers
    const uint32_t H = (K - 1) * dil;
    const float * hs = state_in + (QML_CAST(size_t, slot) * ch + c) * H;
    // the history (written by an earlier step) and the weights (no kernel of the step writes them) before the wait for the
    // previous kernel; the token's row after it
    float hv[KC ? (KC - 1) * DC + 2 : k_max_hist + 2], wv[KC ? KC : 8];
#pragma unroll
    for (uint32_t m = 0; m < (KC ? (KC - 1) * DC : k_max_hist); m++)
        if (KC || m < H)
            hv[m] = hs[m];
#pragma unroll
    for (uint32_t j = 0; j < (KC ? KC : 8); j++)
        wv[j] = KC || j < K ? w[QML_CAST(size_t, c) * K + j] : 0.f;
    qml_tensor_griddep_wait();
    const uint32_t nt = tok_next ? 2 : 1;                        // an MTP check: the token, then the draft tok_next rows on
#pragma unroll
    for (uint32_t t = 0; t < 2; t++)
        if (t < nt)
            hv[H + t] = x[(QML_CAST(size_t, tok) + t * tok_next) * x_ts + c];
    float ov[2];
#pragma unroll
    for (uint32_t t = 0; t < 2; t++)
    {
        if (t >= nt)
            break;
        float s = 0.f;
#pragma unroll
        for (uint32_t j = 0; j < (KC ? KC : 8); j++)
            if (KC || j < K)
                s += wv[j] * hv[t + j * dil];
        ov[t] = silu ? s / (1.f + expf(-s)) : s;
        out[(QML_CAST(size_t, tok) + t * tok_next) * out_ts + c] = ov[t];
    }
    if (l2)
    {
        // the head's L2 norm as l2norm_k: lane l adds values l, l + 32, ... in order, then the warp tree
        for (uint32_t t = 0; t < nt; t++)
            l2v[t][threadIdx.x] = ov[t];
        __syncthreads();
        if (threadIdx.x < 32)
            for (uint32_t t = 0; t < nt; t++)
            {
                float s = 0.f;
                for (uint32_t l = threadIdx.x; l < CT; l += 32)
                    s += l2v[t][l] * l2v[t][l];
                const float sc = rsqrtf(fmaxf(warp_sum(s), l2_eps * l2_eps));
                if (!threadIdx.x)
                    l2s[t] = sc;
            }
        __syncthreads();
        const uint32_t hd = blockIdx.y % l2_heads;
        float * o = blockIdx.y < l2_heads ? l2_q : l2_k;
        for (uint32_t t = 0; t < nt; t++)
            o[((QML_CAST(size_t, tok) + t * tok_next) * l2_heads + hd) * CT + threadIdx.x] = l2v[t][threadIdx.x] * l2s[t];
    }
    if (tok_next)
    {
        // the history after the first token at slot_mid_dev's slot or the slot read
        const uint32_t ms = slot_mid_dev ? slot_mid_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : slot;
        float * hm = state_mid + (QML_CAST(size_t, ms) * ch + c) * H;
#pragma unroll
        for (uint32_t m = 0; m < (KC ? (KC - 1) * DC : k_max_hist); m++)
            if (KC || m < H)
                hm[m] = hv[m + 1];
    }
    const uint32_t os = slot_out_dev ? slot_out_dev[QML_CAST(size_t, tab.seq0) + blockIdx.x * slot_ds] : slot;
    float * ho = state_out + (QML_CAST(size_t, os) * ch + c) * H;
#pragma unroll
    for (uint32_t m = 0; m < (KC ? (KC - 1) * DC : k_max_hist); m++)
        if (KC || m < H)
            ho[m] = tok_next ? hv[m + 2] : hv[m + 1];
}

//------------------------------------------------------------
//Func : conv_chain_k
//conv_step_k for sequences of several tokens in a decode step (qml_tensor_conv_t.chain): token by token with conv_step_k's sums,
//the history after each token written at its row's slot_out_dev
//  in: as conv_step_k; the device tables by token row
// out: none
//------------------------------------------------------------
__global__ void conv_chain_k(const float * x, uint64_t x_ts, const float * w, const float * state_in, float * state_out, float * out, uint64_t out_ts,
                             uint32_t ch, uint32_t K, uint32_t dil, uint32_t silu, const ctab_t tab, const uint32_t * slot_dev, uint32_t slot_ds,
                             const uint32_t * slot_out_dev, uint32_t l2_heads, float l2_eps, float * l2_q, float * l2_k)
{
    __shared__ float l2v[CT];
    __shared__ float l2s;
    const uint32_t tok0 = tab.tok[blockIdx.x], n = tab.len[blockIdx.x], c = blockIdx.y * CT + threadIdx.x, H = (K - 1) * dil;
    const bool l2 = blockIdx.y < 2 * l2_heads;                  // a Q or K head: the whole block (CT = 128 channels) is its head
    if (c >= ch)
        return;
    const float * hs = state_in + (QML_CAST(size_t, slot_dev[QML_CAST(size_t, tok0) * slot_ds]) * ch + c) * H;
    float hv[k_max_hist + 1], wv[8];
    for (uint32_t m = 0; m < H; m++)
        hv[m] = hs[m];
    for (uint32_t j = 0; j < K; j++)
        wv[j] = w[QML_CAST(size_t, c) * K + j];
    qml_tensor_griddep_wait();
    for (uint32_t t = 0; t < n; t++)
    {
        const size_t tok = QML_CAST(size_t, tok0) + t;
        hv[H] = x[tok * x_ts + c];
        float s = 0.f;
        for (uint32_t j = 0; j < K; j++)
            s += wv[j] * hv[j * dil];
        const float o = silu ? s / (1.f + expf(-s)) : s;
        out[tok * out_ts + c] = o;
        if (l2)
        {
            l2v[threadIdx.x] = o;
            __syncthreads();
            if (threadIdx.x < 32)
            {
                float a = 0.f;
                for (uint32_t l = threadIdx.x; l < CT; l += 32)
                    a += l2v[l] * l2v[l];
                const float sc = rsqrtf(fmaxf(warp_sum(a), l2_eps * l2_eps));
                if (!threadIdx.x)
                    l2s = sc;
            }
            __syncthreads();
            float * q = blockIdx.y < l2_heads ? l2_q : l2_k;
            q[(tok * l2_heads + blockIdx.y % l2_heads) * CT + threadIdx.x] = o * l2s;
            __syncthreads();
        }
        float * ho = state_out + (QML_CAST(size_t, slot_out_dev[tok * slot_ds]) * ch + c) * H;
        for (uint32_t m = 0; m < H; m++)
            ho[m] = hv[m] = hv[m + 1];
    }
}

//------------------------------------------------------------
//Func : l2norm_k
//one warp per (token, head) row
//  in: x, x_ts, n, heads, d, eps; out
// out: none
//------------------------------------------------------------
__global__ void l2norm_k(const float * x, uint64_t x_ts, uint32_t n, uint32_t heads, uint32_t d, float eps, float * out)
{
    const uint64_t row = QML_CAST(uint64_t, blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    if (row >= QML_CAST(uint64_t, n) * heads)
        return;
    const float * r = x + (row / heads) * x_ts + (row % heads) * d;
    float s = 0.f;
    for (uint32_t l = lane; l < d; l += 32)
        s += r[l] * r[l];
    const float sc = rsqrtf(fmaxf(warp_sum(s), eps * eps));
    float * o = out + row * d;
    for (uint32_t l = lane; l < d; l += 32)
        o[l] = r[l] * sc;
}

constexpr int k_norm_vals = 32;   // rmsnorm_k: values per thread loaded at once (rows up to 8,192: Gemma 4 31B 5,376)

//------------------------------------------------------------
//Func : norm_put
//one result of a norm row stored as fp32 or rounded to bf16
//  in: row — the output row; i; v; bf — 1: bf16 row
// out: row[i]
//------------------------------------------------------------
__device__ __forceinline__ void norm_put(void * row, uint32_t i, float v, int bf)
{
    if (bf)
        (QML_PTR_CAST(__nv_bfloat16 *, row))[i] = __float2bfloat16_rn(v);
    else
        (QML_PTR_CAST(float *, row))[i] = v;
}

//------------------------------------------------------------
//Func : rmsnorm_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//one block of 256 threads per row
//  in: x, x_rs, d, w, eps; out, out_rs — row stride in values of the output type; bf — 1: bf16 output
// out: none
//------------------------------------------------------------
__global__ void rmsnorm_k(const float * x, uint64_t x_rs, uint32_t d, const float * w, float eps, void * out, uint64_t out_rs, int bf)
{
    qml_tensor_griddep_wait();
    __shared__ float part[8];
    const float * r = x + QML_CAST(uint64_t, blockIdx.x) * x_rs;
    void * o = QML_PTR_CAST(char *, out) + QML_CAST(uint64_t, blockIdx.x) * out_rs * (bf ? 2 : 4);
    float s = 0.f;
    if (d <= 256 * k_norm_vals)
    {
        // rows of up to 256 x k_norm_vals values: this thread's values (and weights) loaded at once, then the same
        // operations in the same order as the loops below
        float v[k_norm_vals], wv[k_norm_vals];
#pragma unroll
        for (int k = 0; k < k_norm_vals; k++)
        {
            const uint32_t l = threadIdx.x + 256 * k;
            v[k] = l < d ? r[l] : 0.f;
            wv[k] = l < d && w ? w[l] : 1.f;
        }
#pragma unroll
        for (int k = 0; k < k_norm_vals; k++)
            if (threadIdx.x + 256 * k < d)
                s += v[k] * v[k];
        s = warp_sum(s);
        if (threadIdx.x % 32 == 0)
            part[threadIdx.x / 32] = s;
        __syncthreads();
        float tot = 0.f;
        for (int i = 0; i < 8; i++)
            tot += part[i];
        const float sc = rsqrtf(tot / QML_CAST(float, d) + eps);
#pragma unroll
        for (int k = 0; k < k_norm_vals; k++)
            if (threadIdx.x + 256 * k < d)
                norm_put(o, threadIdx.x + 256 * k, v[k] * sc * wv[k], bf);
        return;
    }
    for (uint32_t l = threadIdx.x; l < d; l += blockDim.x)
        s += r[l] * r[l];
    s = warp_sum(s);
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc = rsqrtf(tot / QML_CAST(float, d) + eps);
    for (uint32_t l = threadIdx.x; l < d; l += blockDim.x)
        norm_put(o, l, r[l] * sc * (w ? w[l] : 1.f), bf);
}

//------------------------------------------------------------
//Func : norm_blend_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//one block of 256 threads per row (d <= 256 k_norm_vals): x = rmsnorm(x) * xw as rmsnorm_k computes it (the same sum and
//products), then h = h * c + x per value as the element-wise multiply and add (each rounded: the same bits as rmsnorm_k
//and two qml_tensor_eltwise calls); with out2, out2 = rmsnorm(h) * w2 of the new h as rmsnorm_k; with a, first a = rmsnorm(a) *
//aw and x = x + a (rmsnorm_k of a in place, the element-wise add)
//  in: x (in/out), x_rs, xw; h (in/out), h_rs; c — [d]; d; eps; w2, out2 (out, or NULL), out2_rs; a (in/out, or NULL), a_rs, aw
// out: none
//------------------------------------------------------------
__global__ void norm_blend_k(float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * c, uint32_t d, float eps,
                             const float * w2, float * out2, uint64_t out2_rs, float * a, uint64_t a_rs, const float * aw)
{
    qml_tensor_griddep_wait();
    __shared__ float part[8];
    float * r = x + QML_CAST(uint64_t, blockIdx.x) * x_rs;
    float * hr = h + QML_CAST(uint64_t, blockIdx.x) * h_rs;
    // h and c read with x, before any store: read after the stores to x (another pointer: the compiler keeps the order) each
    // load waited for the one before (B200 Amazon Ergo 25 us a call against 2.8 for rmsnorm_k)
    float v[k_norm_vals], wv[k_norm_vals], hv[k_norm_vals], cv[k_norm_vals];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        v[k] = l < d ? r[l] : 0.f;
        wv[k] = l < d && xw ? xw[l] : 1.f;
        hv[k] = l < d ? hr[l] : 0.f;
        cv[k] = l < d ? c[l] : 0.f;
    }
    if (a)
    {
        // a normed (its own sum, as rmsnorm_k), then added to x (x first: the element-wise add of x and a)
        float * ar = a + QML_CAST(uint64_t, blockIdx.x) * a_rs;
        float av[k_norm_vals], awv[k_norm_vals];
#pragma unroll
        for (int k = 0; k < k_norm_vals; k++)
        {
            const uint32_t l = threadIdx.x + 256 * k;
            av[k] = l < d ? ar[l] : 0.f;
            awv[k] = l < d && aw ? __ldg(aw + l) : 1.f;
        }
        float sa = 0.f;
#pragma unroll
        for (int k = 0; k < k_norm_vals; k++)
            if (threadIdx.x + 256 * k < d)
                sa += av[k] * av[k];
        sa = warp_sum(sa);
        if (threadIdx.x % 32 == 0)
            part[threadIdx.x / 32] = sa;
        __syncthreads();
        float ta = 0.f;
        for (int i = 0; i < 8; i++)
            ta += part[i];
        const float sca = rsqrtf(ta / QML_CAST(float, d) + eps);
        __syncthreads();                                // every thread past its reads of part
#pragma unroll
        for (int k = 0; k < k_norm_vals; k++)
        {
            const uint32_t l = threadIdx.x + 256 * k;
            if (l < d)
            {
                const float an = av[k] * sca * awv[k];
                ar[l] = an;
                v[k] = __fadd_rn(v[k], an);
                r[l] = v[k];
            }
        }
    }
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
        if (threadIdx.x + 256 * k < d)
            s += v[k] * v[k];
    s = warp_sum(s);
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc = rsqrtf(tot / QML_CAST(float, d) + eps);
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        if (l < d)
        {
            const float xn = v[k] * sc * wv[k];
            r[l] = xn;
            hr[l] = v[k] = __fadd_rn(__fmul_rn(hv[k], cv[k]), xn);
        }
    }
    if (!out2)
        return;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        wv[k] = l < d && w2 ? __ldg(w2 + l) : 1.f;
    }
    s = 0.f;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
        if (threadIdx.x + 256 * k < d)
            s += v[k] * v[k];
    s = warp_sum(s);
    __syncthreads();                                    // every thread past the first sum's reads of part
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc2 = rsqrtf(tot / QML_CAST(float, d) + eps);
    float * o = out2 + QML_CAST(uint64_t, blockIdx.x) * out2_rs;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
        if (threadIdx.x + 256 * k < d)
            o[threadIdx.x + 256 * k] = v[k] * sc2 * wv[k];
}

//------------------------------------------------------------
//Func : post_add_rmsnorm_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//one block of 256 threads per row (d <= 256 x k_norm_vals): x normed as rmsnorm_k does, added to h, times the scale, h
//stored, then h normed as rmsnorm_k does into out (when out)
//  in: x, x_rs, xw; h (in/out), h_rs; scale; d; w; eps; out, out_rs — row stride in values of the output type; bf
// out: none
//------------------------------------------------------------
__global__ void post_add_rmsnorm_k(const float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * scale, uint32_t d, const float * w,
                                   float eps, void * out, uint64_t out_rs, int bf)
{
    qml_tensor_griddep_wait();
    __shared__ float part[8];
    const float * r = x + QML_CAST(uint64_t, blockIdx.x) * x_rs;
    float * hr = h + QML_CAST(uint64_t, blockIdx.x) * h_rs;
    float v[k_norm_vals], wv[k_norm_vals];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        v[k] = l < d ? r[l] : 0.f;
        wv[k] = l < d ? xw[l] : 1.f;
    }
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
        if (threadIdx.x + 256 * k < d)
            s += v[k] * v[k];
    s = warp_sum(s);
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc = rsqrtf(tot / QML_CAST(float, d) + eps);
    const float g = scale ? *scale : 1.f;
    // h + the normed x (the element-wise add: h first), times the scale (h first)
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        if (l < d)
        {
            const float xn = v[k] * sc * wv[k];
            float hv = __fadd_rn(hr[l], xn);
            if (scale)
                hv = __fmul_rn(hv, g);
            hr[l] = hv, v[k] = hv;
        }
    }
    if (!out)
        return;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        wv[k] = l < d && w ? w[l] : 1.f;
    }
    s = 0.f;
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
        if (threadIdx.x + 256 * k < d)
            s += v[k] * v[k];
    s = warp_sum(s);
    __syncthreads();                                    // every thread past the first sum's reads of part
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc2 = rsqrtf(tot / QML_CAST(float, d) + eps);
    void * o = QML_PTR_CAST(char *, out) + QML_CAST(uint64_t, blockIdx.x) * out_rs * (bf ? 2 : 4);
#pragma unroll
    for (int k = 0; k < k_norm_vals; k++)
        if (threadIdx.x + 256 * k < d)
            norm_put(o, threadIdx.x + 256 * k, v[k] * sc2 * wv[k], bf);
}

//------------------------------------------------------------
//Func : post_add_rmsnorm4_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//post_add_rmsnorm_k for passes of many rows: one block of 256 threads per row, 4 values a thread a step (16-byte loads and
//stores), the row's x and h read before the first sum (d <= 1024 x k_pan4); the sums in another order than rmsnorm_k's
//  in: as post_add_rmsnorm_k (d, the row strides a multiple of 4; x, h, xw, w, out 16-byte aligned)
// out: none
//------------------------------------------------------------
constexpr int k_pan4 = 8;                           // post_add_rmsnorm4_k: steps of 1,024 values (rows up to 8,192)
__global__ void __launch_bounds__(256) post_add_rmsnorm4_k(const float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * scale,
                                                           uint32_t d, const float * w, float eps, void * out, uint64_t out_rs, int bf)
{
    qml_tensor_griddep_wait();
    __shared__ float part[8];
    const float4 * r = QML_PTR_CAST(const float4 *, x + QML_CAST(uint64_t, blockIdx.x) * x_rs);
    float4 * hr = QML_PTR_CAST(float4 *, h + QML_CAST(uint64_t, blockIdx.x) * h_rs);
    const uint32_t n4 = d / 4;
    float4 v[k_pan4], hv[k_pan4];
#pragma unroll
    for (int k = 0; k < k_pan4; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        v[k] = l < n4 ? r[l] : make_float4(0.f, 0.f, 0.f, 0.f);
        hv[k] = l < n4 ? hr[l] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < k_pan4; k++)
        s += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    s = warp_sum(s);
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc = rsqrtf(tot / QML_CAST(float, d) + eps), g = scale ? *scale : 1.f;
    s = 0.f;
#pragma unroll
    for (int k = 0; k < k_pan4; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        if (l < n4)
        {
            const float4 ww = (QML_PTR_CAST(const float4 *, xw))[l];
            float4 o = hv[k];
            o.x = __fadd_rn(o.x, v[k].x * sc * ww.x), o.y = __fadd_rn(o.y, v[k].y * sc * ww.y);
            o.z = __fadd_rn(o.z, v[k].z * sc * ww.z), o.w = __fadd_rn(o.w, v[k].w * sc * ww.w);
            if (scale)
                o.x = __fmul_rn(o.x, g), o.y = __fmul_rn(o.y, g), o.z = __fmul_rn(o.z, g), o.w = __fmul_rn(o.w, g);
            hr[l] = o, hv[k] = o;
            s += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
        }
    }
    if (!out)
        return;
    s = warp_sum(s);
    __syncthreads();                                    // every thread past the first sum's reads of part
    if (threadIdx.x % 32 == 0)
        part[threadIdx.x / 32] = s;
    __syncthreads();
    tot = 0.f;
    for (int i = 0; i < 8; i++)
        tot += part[i];
    const float sc2 = rsqrtf(tot / QML_CAST(float, d) + eps);
#pragma unroll
    for (int k = 0; k < k_pan4; k++)
    {
        const uint32_t l = threadIdx.x + 256 * k;
        if (l >= n4)
            continue;
        const float4 ww = w ? (QML_PTR_CAST(const float4 *, w))[l] : make_float4(1.f, 1.f, 1.f, 1.f);
        const float4 o = make_float4(hv[k].x * sc2 * ww.x, hv[k].y * sc2 * ww.y, hv[k].z * sc2 * ww.z, hv[k].w * sc2 * ww.w);
        if (bf)
        {
            uint2 u;
            *QML_PTR_CAST(__nv_bfloat162 *, &u.x) = __floats2bfloat162_rn(o.x, o.y), *QML_PTR_CAST(__nv_bfloat162 *, &u.y) = __floats2bfloat162_rn(o.z, o.w);
            (QML_PTR_CAST(uint2 *, QML_PTR_CAST(__nv_bfloat16 *, out) + QML_CAST(uint64_t, blockIdx.x) * out_rs))[l] = u;
        }
        else
            (QML_PTR_CAST(float4 *, QML_PTR_CAST(float *, out) + QML_CAST(uint64_t, blockIdx.x) * out_rs))[l] = o;
    }
}

//------------------------------------------------------------
//Func : gated_rmsnorm_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//one warp per row
//  in: o, z, rows, d, w, eps; out; bf — 1: out holds bf16
// out: none
//------------------------------------------------------------
__global__ void gated_rmsnorm_k(const float * o, const float * z, uint32_t rows, uint32_t d, const float * w, float eps, int gate, void * out, int bf)
{
    qml_tensor_griddep_wait();
    const uint64_t row = QML_CAST(uint64_t, blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const float * r = o + row * d;
    const float * zr = z + row * d;
    float s = 0.f;
    for (uint32_t l = lane; l < d; l += 32)
        s += r[l] * r[l];
    const float sc = rsqrtf(warp_sum(s) / QML_CAST(float, d) + eps);
    for (uint32_t l = lane; l < d; l += 32)
    {
        const float v = r[l] * sc * w[l] * ((gate ? 1.f : zr[l]) / (1.f + expf(-zr[l])));
        if (bf)
            (QML_PTR_CAST(__nv_bfloat16 *, out))[row * d + l] = __float2bfloat16_rn(v);
        else
            (QML_PTR_CAST(float *, out))[row * d + l] = v;
    }
}

//------------------------------------------------------------
//Func : gated_rmsnorm4_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//gated_rmsnorm_k for d = 128 (the same bits): the warp's sum in gated_rmsnorm_k's order (lane l: values l, l + 32, l + 64,
//l + 96), then each lane's 4 neighbouring outputs from 16-byte loads of o (again, from L1), z and w, stored as one 8-byte bf16
//or 16-byte fp32 piece (the library form's 4-byte loads and 2-byte stores a value took 120 against 81 us for 261,184 rows)
//  in: as gated_rmsnorm_k (o, z, w, out 16-byte aligned); BF — bf16 output
// out: none
//------------------------------------------------------------
template <int BF>
__global__ void gated_rmsnorm4_k(const float * o, const float * z, uint32_t rows, const float * w, float eps, int gate, void * out)
{
    qml_tensor_griddep_wait();
    const uint64_t row = QML_CAST(uint64_t, blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const uint32_t lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const float * r = o + row * 128;
    const float a0 = r[lane], a1 = r[lane + 32], a2 = r[lane + 64], a3 = r[lane + 96];
    float s = 0.f;
    s += a0 * a0, s += a1 * a1, s += a2 * a2, s += a3 * a3;
    const float sc = rsqrtf(warp_sum(s) / 128.f + eps);
    const float4 x = *QML_PTR_CAST(const float4 *, r + 4 * lane), zz = *QML_PTR_CAST(const float4 *, z + row * 128 + 4 * lane);
    const float4 ww = *QML_PTR_CAST(const float4 *, w + 4 * lane);
    auto f = [&](float rv, float wv, float zv) { return rv * sc * wv * ((gate ? 1.f : zv) / (1.f + expf(-zv))); };
    const float4 v = make_float4(f(x.x, ww.x, zz.x), f(x.y, ww.y, zz.y), f(x.z, ww.z, zz.z), f(x.w, ww.w, zz.w));
    if (BF)
    {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *QML_PTR_CAST(const uint32_t *, &p0), u.y = *QML_PTR_CAST(const uint32_t *, &p1);
        *QML_PTR_CAST(uint2 *, QML_PTR_CAST(__nv_bfloat16 *, out) + row * 128 + 4 * lane) = u;
    }
    else
        *QML_PTR_CAST(float4 *, QML_PTR_CAST(float *, out) + row * 128 + 4 * lane) = v;
}

//------------------------------------------------------------
//Func : conv_seqs_ok
//  in: seqs, n_seqs, n_all, n_slots
// out: true when the table may reach the GPU (ranges in the pass, no overlap, slot in range, one sequence per slot)
//------------------------------------------------------------
bool conv_seqs_ok(const qml_tensor_seq_t * seqs, uint32_t n_seqs, uint32_t n_all, uint32_t n_slots)
{
    if (!seqs || n_seqs == 0 || n_seqs > n_slots)
        return false;
    std::vector<std::pair<uint64_t, uint64_t>> r(n_seqs);
    std::vector<uint32_t> slots(n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const uint64_t b = seqs[s].tok_offset, e = b + seqs[s].n_tokens;
        if (seqs[s].n_tokens == 0 || e > n_all || seqs[s].slot >= n_slots)
            return false;
        r[s] = {b, e};
        slots[s] = seqs[s].slot;
    }
    std::sort(r.begin(), r.end());
    for (uint32_t s = 1; s < n_seqs; s++)
        if (r[s].first < r[s - 1].second)
            return false;
    std::sort(slots.begin(), slots.end());
    return std::adjacent_find(slots.begin(), slots.end()) == slots.end();
}
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_conv
//  in: p; seqs, n_seqs; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_conv(const qml_tensor_conv_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    const uint32_t dil = p && p->dilation ? p->dilation : 1;
    if (!p || !p->x || !p->w || !p->state_in || !p->state_out || !p->out || p->K < 2 || p->K > 8 || p->ch == 0 || (p->K - 1) * dil > k_max_hist ||
        p->x_ts < p->ch || p->out_ts < p->ch || !conv_seqs_ok(seqs, n_seqs, p->n_all, p->n_slots))
        return QML_TENSOR_E_ARG;
    if (p->out == p->x)          // a block would overwrite rows another block still reads
        return QML_TENSOR_E_ARG;
    if (p->l2_heads && (!p->l2_q || !p->l2_k || 2 * p->l2_heads * CT > p->ch))
        return QML_TENSOR_E_ARG;
    // bf16 outputs: only the 4-channel kernel with the L2 norm writes them; any group it would not take refuses the call before
    // a launch (the caller then asks for fp32)
    const bool ob = p->out_type == QML_TENSOR_T_BF16;
    if (p->out_type != QML_TENSOR_T_F32 && !ob)
        return QML_TENSOR_E_ARG;
    for (uint32_t s0 = 0; ob && s0 < n_seqs; s0 += MAXS)
    {
        if (p->tok_next || p->K != 4 || (dil != 1 && dil != 3) || p->ch % 4 || p->x_ts % 4 || p->out_ts % 4 || !p->l2_heads ||
            QML_PTR_CAST(uintptr_t, p->x) % 16 || QML_PTR_CAST(uintptr_t, p->out) % 16 || QML_PTR_CAST(uintptr_t, p->l2_q) % 16 ||
            QML_PTR_CAST(uintptr_t, p->l2_k) % 16)
            return QML_TENSOR_E_ARG;
    }
    for (uint32_t s = 0; s < n_seqs && p->tok_next; s++)           // an MTP check: one-token sequences, their drafts in the pass
        if (!p->state_mid || seqs[s].n_tokens != 1 || QML_CAST(uint64_t, seqs[s].tok_offset) + p->tok_next >= p->n_all)
            return QML_TENSOR_E_ARG;
    const uint32_t cbk = (p->ch + CT - 1) / CT;
    for (uint32_t s0 = 0; s0 < n_seqs; s0 += MAXS)
    {
        const uint32_t n = std::min<uint32_t>(MAXS, n_seqs - s0);
        ctab_t tab{};
        uint32_t maxn = 0, rows = 0;
        for (uint32_t s = 0; s < n; s++)
        {
            tab.tok[s] = seqs[s0 + s].tok_offset;
            tab.len[s] = seqs[s0 + s].n_tokens;
            tab.slot[s] = seqs[s0 + s].slot;
            maxn = std::max(maxn, tab.len[s]);
            rows += tab.len[s];
        }
        tab.seq0 = s0 * p->slot_dev_stride;
        if (p->chain)
        {
            if (p->tok_next || ob || !p->slot_dev || !p->slot_out_dev)
                return QML_TENSOR_E_ARG;
            qml_tensor_launch(conv_chain_k, dim3(n, cbk), dim3(CT), 0, st, p->x, p->x_ts, p->w, p->state_in, p->state_out, p->out, p->out_ts, p->ch,
                              p->K, dil, p->silu, tab, p->slot_dev, p->slot_dev_stride, p->slot_out_dev, p->l2_heads, p->l2_eps, p->l2_q, p->l2_k);
            if (cudaGetLastError() != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            continue;
        }
        if (maxn == 1 && !ob)
        {
            const dim3 gs(n, cbk);
#define QML_CONV_STEP(KC, DC) qml_tensor_launch(conv_step_k<KC, DC>, gs, dim3(CT), 0, st, p->x, p->x_ts, p->w, p->state_in, p->state_out, p->out, \
                                                    p->out_ts, p->ch, p->K, dil, p->silu, tab, p->slot_dev, p->slot_dev_stride, \
                                                    p->slot_dev ? p->slot_out_dev : nullptr, p->state_mid, p->tok_next, p->l2_heads, p->l2_eps, \
                                                    p->l2_q, p->l2_k, p->slot_dev ? p->slot_mid_dev : nullptr)
            if (p->K == 4 && dil == 1)
                QML_CONV_STEP(4, 1);                            // a gated delta net's conv
            else if (p->K == 4 && dil == 3)
                QML_CONV_STEP(4, 3);                            // Qwen4's n-gram conv
            else
                QML_CONV_STEP(0, 0);
#undef QML_CONV_STEP
            if (cudaGetLastError() != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            continue;
        }
        // outputs first (they read the old history), then the history (in place is safe: each thread reads all, then writes)
        // passes of many rows: 4 channels a thread (a prefill pass's GDN conv 345 -> 161 us); a decode step's few rows (MTP
        // checks) keep a channel a thread (more threads)
        const bool by4 = (rows > 64 || ob) && p->K == 4 && (dil == 1 || dil == 3) && p->ch % 4 == 0 && p->x_ts % 4 == 0 && p->out_ts % 4 == 0 &&
                         QML_PTR_CAST(uintptr_t, p->x) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->out) % 16 == 0;
        const dim3 g4(n, (p->ch / 4 + CT - 1) / CT, (maxn + TT - 1) / TT);
        const bool l2a = by4 && p->l2_q && p->l2_k && QML_PTR_CAST(uintptr_t, p->l2_q) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->l2_k) % 16 == 0;
        const uint32_t l2h = l2a ? p->l2_heads : 0;
        if (ob && dil == 1)
            conv_out4_k<4, 1, 1><<<g4, CT, 0, st>>>(p->x, p->x_ts, p->w, p->state_in, p->out, p->out_ts, p->ch, p->silu, tab, p->slot_dev,
                                                    p->slot_dev_stride, l2h, p->l2_eps, p->l2_q, p->l2_k);
        else if (ob)
            conv_out4_k<4, 3, 1><<<g4, CT, 0, st>>>(p->x, p->x_ts, p->w, p->state_in, p->out, p->out_ts, p->ch, p->silu, tab, p->slot_dev,
                                                    p->slot_dev_stride, l2h, p->l2_eps, p->l2_q, p->l2_k);
        else if (by4 && dil == 1)
            conv_out4_k<4, 1><<<g4, CT, 0, st>>>(p->x, p->x_ts, p->w, p->state_in, p->out, p->out_ts, p->ch, p->silu, tab, p->slot_dev, p->slot_dev_stride,
                                                 l2h, p->l2_eps, p->l2_q, p->l2_k);
        else if (by4)
            conv_out4_k<4, 3><<<g4, CT, 0, st>>>(p->x, p->x_ts, p->w, p->state_in, p->out, p->out_ts, p->ch, p->silu, tab, p->slot_dev, p->slot_dev_stride,
                                                 l2h, p->l2_eps, p->l2_q, p->l2_k);
        else
            conv_out_k<<<dim3(n, cbk, (maxn + TT - 1) / TT), CT, 0, st>>>(p->x, p->x_ts, p->w, p->state_in, p->out, p->out_ts, p->ch,
                                                                          p->K, dil, p->silu, tab, p->slot_dev, p->slot_dev_stride);
        // the other paths: qml_tensor_l2norm's kernel over the sequences' rows (one run when they follow each other)
        for (uint32_t s = 0; s < n && p->l2_heads && !l2h;)
        {
            uint32_t e = s + 1, rn = tab.len[s];
            for (; e < n && tab.tok[e] == tab.tok[s] + rn; e++)
                rn += tab.len[e];
            const size_t t = tab.tok[s];
            const uint64_t lr = QML_CAST(uint64_t, rn) * p->l2_heads;
            l2norm_k<<<QML_CAST(unsigned, (lr + 7) / 8), 256, 0, st>>>(p->out + t * p->out_ts, p->out_ts, rn, p->l2_heads, CT, p->l2_eps,
                                                                     p->l2_q + t * p->l2_heads * CT);
            l2norm_k<<<QML_CAST(unsigned, (lr + 7) / 8), 256, 0, st>>>(p->out + t * p->out_ts + QML_CAST(size_t, p->l2_heads) * CT, p->out_ts, rn,
                                                                     p->l2_heads, CT, p->l2_eps, p->l2_k + t * p->l2_heads * CT);
            s = e;
        }
        conv_state_k<<<dim3(n, cbk), CT, 0, st>>>(p->x, p->x_ts, p->state_in, p->state_out, p->ch, p->K, dil, tab, p->slot_dev,
                                                  p->slot_dev_stride, p->slot_dev ? p->slot_out_dev : nullptr);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_l2norm
//  in: x, x_ts, n, heads, d, eps, out, st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_l2norm(const float * x, uint64_t x_ts, uint32_t n, uint32_t heads, uint32_t d, float eps, float * out,
                              cudaStream_t st)
{
    if (!x || !out || n == 0 || heads == 0 || d == 0 || d > 1024 || x_ts < QML_CAST(uint64_t, heads) * d)
        return QML_TENSOR_E_ARG;
    if (out == x && x_ts != QML_CAST(uint64_t, heads) * d)
        return QML_TENSOR_E_ARG;
    const uint64_t rows = QML_CAST(uint64_t, n) * heads;
    l2norm_k<<<QML_CAST(unsigned, (rows + 7) / 8), 256, 0, st>>>(x, x_ts, n, heads, d, eps, out);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_rmsnorm
//  in: x, x_rs, rows, d, w, eps, out, out_rs, out_type, st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_rmsnorm(const float * x, uint64_t x_rs, uint32_t rows, uint32_t d, const float * w, float eps,
                               void * out, uint64_t out_rs, int out_type, cudaStream_t st)
{
    const bool bf = out_type == QML_TENSOR_T_BF16;
    if (!x || !out || rows == 0 || d == 0 || d > 8192 || x_rs < d || out_rs < d || (out == x && (bf || out_rs != x_rs)) ||
        (!bf && out_type != QML_TENSOR_T_F32))
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(rmsnorm_k, dim3(rows), dim3(256), 0, st, x, x_rs, d, w, eps, out, out_rs, bf ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_norm_blend
//  in: x, x_rs, xw, h, h_rs, c, rows, d, eps, w2, out2, out2_rs, a, a_rs, aw, st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_norm_blend(float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * c, uint32_t rows,
                                          uint32_t d, float eps, const float * w2, float * out2, uint64_t out2_rs, float * a, uint64_t a_rs,
                                          const float * aw, cudaStream_t st)
{
    if (!x || !h || !c || rows == 0 || d == 0 || d > 256 * k_norm_vals || x_rs < d || h_rs < d || x == h ||
        (out2 && (out2_rs < d || out2 == x || out2 == h)) || (a && (a_rs < d || a == x || a == h || a == out2)))
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(norm_blend_k, dim3(rows), dim3(256), 0, st, x, x_rs, xw, h, h_rs, c, d, eps, w2, out2, out2_rs, a, a_rs, aw);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_post_add_rmsnorm
//  in: x, x_rs, xw, h, h_rs, scale, rows, d, w, eps, out, out_rs, out_type, st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_post_add_rmsnorm(const float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * scale,
                                        uint32_t rows, uint32_t d, const float * w, float eps, void * out, uint64_t out_rs, int out_type,
                                        cudaStream_t st)
{
    const bool bf = out_type == QML_TENSOR_T_BF16;
    if (!x || !xw || !h || rows == 0 || d == 0 || d > 256 * k_norm_vals || x_rs < d || h_rs < d || QML_PTR_CAST(const void *, x) == QML_PTR_CAST(const void *, h) ||
        (out && (out_rs < d || out == QML_PTR_CAST(const void *, x) || out == QML_PTR_CAST(void *, h))) || (!bf && out_type != QML_TENSOR_T_F32))
        return QML_TENSOR_E_ARG;
    // float4 rows, x and h read at once (sums in another order; H200 Gemma 4 31B: 8,131 rows 386 us a call with post_add_rmsnorm_k,
    // 2 blocks an SM at 123 registers; a decode step of 32 rows 13.1 -> 6.8 us)
    const bool by4 = d % 4 == 0 && d <= 1024 * k_pan4 && x_rs % 4 == 0 && h_rs % 4 == 0 && out_rs % 4 == 0 &&
                     (QML_PTR_CAST(uintptr_t, x) | QML_PTR_CAST(uintptr_t, h) | QML_PTR_CAST(uintptr_t, xw) | QML_PTR_CAST(uintptr_t, w) | QML_PTR_CAST(uintptr_t, out)) % 16 == 0;
    if (by4)
        qml_tensor_launch(post_add_rmsnorm4_k, dim3(rows), dim3(256), 0, st, x, x_rs, xw, h, h_rs, scale, d, w, eps, out, out_rs, bf ? 1 : 0);
    else
        qml_tensor_launch(post_add_rmsnorm_k, dim3(rows), dim3(256), 0, st, x, x_rs, xw, h, h_rs, scale, d, w, eps, out, out_rs, bf ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_gated_rmsnorm
//  in: o, z, rows, d, w, eps, gate, out, out_type, st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gated_rmsnorm(const float * o, const float * z, uint32_t rows, uint32_t d, const float * w, float eps,
                                     int gate, void * out, int out_type, cudaStream_t st)
{
    if (!o || !z || !w || !out || rows == 0 || d == 0 || d > 1024 || gate < 0 || gate > 1 || (out_type != QML_TENSOR_T_F32 && out_type != QML_TENSOR_T_BF16))
        return QML_TENSOR_E_ARG;
    const bool by4 = d == 128 && (QML_PTR_CAST(uintptr_t, o) | QML_PTR_CAST(uintptr_t, z) | QML_PTR_CAST(uintptr_t, w) | QML_PTR_CAST(uintptr_t, out)) % 16 == 0;
    if (by4 && out_type == QML_TENSOR_T_BF16)
        qml_tensor_launch(gated_rmsnorm4_k<1>, dim3((rows + 7) / 8), dim3(256), 0, st, o, z, rows, w, eps, gate, out);
    else if (by4)
        qml_tensor_launch(gated_rmsnorm4_k<0>, dim3((rows + 7) / 8), dim3(256), 0, st, o, z, rows, w, eps, gate, out);
    else
        qml_tensor_launch(gated_rmsnorm_k, dim3((rows + 7) / 8), dim3(256), 0, st, o, z, rows, d, w, eps, gate, out, out_type == QML_TENSOR_T_BF16 ? 1 : 0);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

namespace
{
//------------------------------------------------------------
//Func : gates_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//one thread per (row, value head)
//  in: alpha, beta_in, ts, dt_bias, a, rows, Hv; g, beta (out)
// out: none
//------------------------------------------------------------
__global__ void gates_k(const float * alpha, const float * beta_in, uint64_t ts, const float * dt_bias, const float * a, uint32_t rows,
                        uint32_t Hv, float * g, float * beta)
{
    qml_tensor_griddep_wait();
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= QML_CAST(uint64_t, rows) * Hv)
        return;
    const uint32_t r = QML_CAST(uint32_t, i / Hv), h = QML_CAST(uint32_t, i % Hv);
    const float x = alpha[QML_CAST(size_t, r) * ts + h] + dt_bias[h];
    const float sp = x > 20.0f ? x : logf(1.0f + expf(x));   // softplus as ggml computes it
    g[i] = sp * a[h];
    beta[i] = 1.0f / (1.0f + expf(-beta_in[QML_CAST(size_t, r) * ts + h]));
}

//------------------------------------------------------------
//Func : gates_ch_k
//a decay per key channel: one thread per (row, value head, key channel); channel 0's thread also writes the head's beta and
//write / erase ratio
//  in: alpha — [rows][Hv Sk]; beta_in, write_in — [rows][Hv] at row stride ts; dt_bias — [Hv Sk]; a — [Hv]; floor
//  in: g (out) — [rows][Hv Sk]; beta, v_scale (out) — [rows][Hv]
// out: none
//------------------------------------------------------------
__global__ void gates_ch_k(const float * alpha, const float * beta_in, const float * write_in, uint64_t ts, const float * dt_bias, const float * a,
                           uint32_t rows, uint32_t Hv, uint32_t Sk, float floor, float * g, float * beta, float * v_scale)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t per = QML_CAST(uint64_t, Hv) * Sk;
    if (i >= QML_CAST(uint64_t, rows) * per)
        return;
    const uint32_t r = QML_CAST(uint32_t, i / per), c = QML_CAST(uint32_t, i % per), h = c / Sk;
    const float x = -a[h] * (alpha[i] + dt_bias[c]);
    g[i] = floor / (1.0f + expf(-x));
    if (c % Sk == 0)
    {
        const float b = beta_in[QML_CAST(size_t, r) * ts + h], w = b + write_in[QML_CAST(size_t, r) * ts + h];
        const float sb = 1.0f / (1.0f + expf(-b)), sw = 1.0f / (1.0f + expf(-w));
        beta[QML_CAST(size_t, r) * Hv + h] = sb;
        v_scale[QML_CAST(size_t, r) * Hv + h] = sw / sb;
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_gdn_gates
//  in: alpha, beta_in, ts, dt_bias, a, rows, Hv, Sk, floor, write_in; g, beta, v_scale (out); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_gates(const float * alpha, const float * beta_in, uint64_t ts, const float * dt_bias, const float * a,
                                 uint32_t rows, uint32_t Hv, uint32_t Sk, float floor, const float * write_in, float * g, float * beta,
                                 float * v_scale, cudaStream_t st)
{
    if (!alpha || !beta_in || !dt_bias || !a || !g || !beta || !rows || !Hv || ts < Hv)
        return QML_TENSOR_E_ARG;
    if (Sk)
    {
        if (!write_in || !v_scale || !(floor < 0.0f))
            return QML_TENSOR_E_ARG;
        const uint64_t nc = QML_CAST(uint64_t, rows) * Hv * Sk;
        gates_ch_k<<<QML_CAST(unsigned, (nc + 255) / 256), 256, 0, st>>>(alpha, beta_in, write_in, ts, dt_bias, a, rows, Hv, Sk, floor, g, beta, v_scale);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    const uint64_t n = QML_CAST(uint64_t, rows) * Hv;
    qml_tensor_launch(gates_k, dim3(QML_CAST(unsigned, (n + 255) / 256)), dim3(256), 0, st, alpha, beta_in, ts, dt_bias, a, rows, Hv, g, beta);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
