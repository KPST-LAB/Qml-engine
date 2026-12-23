// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_pass.cu — small kernels of the runner's prefill pass (runner qml_runner_prefill): the
// residual add with the next RMS norm, and the expert router of a pass's rows. Every sum runs in an order set by the
// shapes only, so a row's bits do not depend on the other rows.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_act.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace
{
constexpr int k_norm_threads = 256;
constexpr int k_norm_ahead = 8;                      // rounds of a thread loaded before their sums (add_rmsnorm_k)
constexpr int k_route_threads = 256;
constexpr int k_route_max_expert = 512;
constexpr int k_route_tok = 4;                       // tokens per logits warp
constexpr int k_route_exp = 8;                       // experts per logits warp
constexpr int k_logits_threads = 32;                 // threads of a route_logits_k block (a warp: blocks spread over the SMs)
constexpr int k_route_ahead = 16;                    // columns of a lane loaded ahead of their products
constexpr uint32_t k_routew_max_t = 64;              // passes of up to this many tokens: a warp per (expert, token)
constexpr uint32_t k_route1_max_e = 12288;            // one-token logits: rows up to this long in shared memory (48 KiB)
constexpr int k_route1_pre = 64;                      // decode logits (route_logits1_k, route_logitsw_k): router columns a lane loads before the wait
constexpr uint32_t k_routeb_tok = 4;                  // tokens of a route_logitsb_k block (their rows in shared memory)
constexpr uint32_t k_routeb_max_e = 12288;            // route_logitsb_k: rows up to this long (4 rows: 192 KiB of shared memory)
// route_logitst_k: experts and tokens of a warp (their sums in registers), warps of a block each way, columns of a stage, stages
constexpr int k_routet_ge = 16, k_routet_gt = 8, k_routet_we = 2, k_routet_wt = 4, k_routet_cols = 128, k_routet_st = 3;
constexpr int k_routet_ne = k_routet_ge * k_routet_we, k_routet_nt = k_routet_gt * k_routet_wt, k_routet_threads = k_routet_we * k_routet_wt * 32;
constexpr int k_routet_smem = (k_routet_ne + k_routet_nt) * k_routet_cols * 4 * k_routet_st;   // (80 KiB: every device takes it)

//------------------------------------------------------------
//Func : block_sum
//the block's sum of one value per thread: each warp by a shuffle tree, then the warps' sums in warp order by thread 0
//  in: v; sh — shared scratch [blockDim / 32 + 1]
// out: the sum (every thread)
//------------------------------------------------------------
__device__ float block_sum(float v, float * sh)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0)
        sh[w] = v;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float s = sh[0];
        for (int i = 1; i < nw; i++)
            s = __fadd_rn(s, sh[i]);
        sh[nw] = s;
    }
    __syncthreads();
    const float s = sh[nw];
    __syncthreads();
    return s;
}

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
//Func : add_rmsnorm_k
//one row: h += a (when a), out = h * rsqrt(mean(h^2) + eps) * w; a thread's values of k_norm_ahead rounds loaded before
//their sums (the same values and the same order of adds as a load per round)
//  in: h (in/out), a, d, w, eps, out; row strides in floats (out_rs in values of the output type); bf — 1: bf16 output
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_norm_threads) add_rmsnorm_k(float * h, const float * a, uint32_t d, const float * w, float eps, void * out,
                                                                 uint64_t h_rs, uint64_t a_rs, uint64_t out_rs, int bf)
{
    __shared__ float sh[k_norm_threads / 32 + 1];
    qml_tensor_griddep_wait();
    float * hr = h + blockIdx.x * h_rs;
    const float * ar = a ? a + blockIdx.x * a_rs : nullptr;
    float ss = 0.f;
    if (d <= blockDim.x * k_norm_ahead)                 // one round: the thread's values and weights stay in registers (no
    {                                                   //   second read of h; the same values and the same order of adds)
        float v[k_norm_ahead], av[k_norm_ahead], wv[k_norm_ahead];
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = threadIdx.x + q * blockDim.x;
            v[q] = i < d ? hr[i] : 0.f, av[q] = ar && i < d ? ar[i] : 0.f, wv[q] = out && w && i < d ? w[i] : 0.f;
        }
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = threadIdx.x + q * blockDim.x;
            if (i < d)
            {
                if (ar)
                    v[q] = __fadd_rn(v[q], av[q]), hr[i] = v[q];
                ss = __fadd_rn(ss, __fmul_rn(v[q], v[q]));
            }
        }
        ss = block_sum(ss, sh);
        if (!out)
            return;
        const float sc = rsqrtf(__fadd_rn(__fdiv_rn(ss, QML_CAST(float, d)), eps));
        void * orow = QML_PTR_CAST(char *, out) + blockIdx.x * out_rs * (bf ? 2 : 4);
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = threadIdx.x + q * blockDim.x;
            if (i < d)
                norm_put(orow, i, w ? __fmul_rn(__fmul_rn(v[q], sc), wv[q]) : __fmul_rn(v[q], sc), bf);
        }
        return;
    }
    for (uint32_t i0 = threadIdx.x; i0 < d; i0 += blockDim.x * k_norm_ahead)
    {
        float v[k_norm_ahead], av[k_norm_ahead];
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = i0 + q * blockDim.x;
            v[q] = i < d ? hr[i] : 0.f, av[q] = ar && i < d ? ar[i] : 0.f;
        }
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = i0 + q * blockDim.x;
            if (i < d)
            {
                if (ar)
                    v[q] = __fadd_rn(v[q], av[q]), hr[i] = v[q];
                ss = __fadd_rn(ss, __fmul_rn(v[q], v[q]));
            }
        }
    }
    ss = block_sum(ss, sh);
    if (!out)
        return;
    const float sc = rsqrtf(__fadd_rn(__fdiv_rn(ss, QML_CAST(float, d)), eps));
    void * orow = QML_PTR_CAST(char *, out) + blockIdx.x * out_rs * (bf ? 2 : 4);
    for (uint32_t i0 = threadIdx.x; i0 < d; i0 += blockDim.x * k_norm_ahead)
    {
        float v[k_norm_ahead], wv[k_norm_ahead];
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = i0 + q * blockDim.x;
            v[q] = i < d ? hr[i] : 0.f, wv[q] = w && i < d ? w[i] : 0.f;
        }
#pragma unroll
        for (int q = 0; q < k_norm_ahead; q++)
        {
            const uint32_t i = i0 + q * blockDim.x;
            if (i < d)
                norm_put(orow, i, w ? __fmul_rn(__fmul_rn(v[q], sc), wv[q]) : __fmul_rn(v[q], sc), bf);
        }
    }
}

//------------------------------------------------------------
//Func : tree_half
//one step of the lanes' sum tree over 2 O values a lane, of which it keeps O: of each two it gives one to the lane O apart and adds
//what it gets to the other
//  in: a [2 O] (the first O out); lane
// out: none
//------------------------------------------------------------
template <int O> __device__ __forceinline__ void tree_half(float * a, int lane)
{
#pragma unroll
    for (int i = 0; i < O; i++)
    {
        const float x = a[2 * i], y = a[2 * i + 1];
        a[i] = __fadd_rn(lane & O ? y : x, __shfl_xor_sync(0xffffffffu, lane & O ? x : y, O));
    }
}

//------------------------------------------------------------
//Func : tree_mine
//which of 32 values a lane holds the sum of after tree_half's steps 16, 8, .. 1 (the lane's bits in reverse)
//  in: lane
// out: 0 .. 31
//------------------------------------------------------------
__device__ __forceinline__ int tree_mine(int lane)
{
    return (lane >> 4 & 1) | (lane >> 2 & 2) | (lane & 4) | (lane << 2 & 8) | (lane << 4 & 16);
}

//------------------------------------------------------------
//Func : route_logits_k
//router logits of k_route_exp experts times k_route_tok tokens per warp (lanes over the row in order, then a shuffle tree):
//a lane's router value of an expert and its value of a token loaded once per column for all their products, the values
//of k_route_ahead columns loaded before their products (the wait for a load is longer than the products of a column);
//the same products and the same order of adds per (expert, token) as one warp each.
//H200, 128 experts, logits + top-k: 818 rows 95.2 -> 44.3 us, 2,440 rows 256.1 -> 108.3 us (a warp per (expert, 8 tokens)
//with a load per column before)
//  in: p
// out: none (p.logits [T][n_expert])
//------------------------------------------------------------
__global__ void __launch_bounds__(k_logits_threads) route_logits_k(qml_tensor_route_t p)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const uint32_t e0 = (blockIdx.x * (k_logits_threads / 32) + w) * k_route_exp, t0 = blockIdx.y * k_route_tok;
    if (e0 >= p.n_expert)
        return;
    const uint32_t ne = min(QML_CAST(uint32_t, k_route_exp), p.n_expert - e0), nt = min(QML_CAST(uint32_t, k_route_tok), p.T - t0);
    const float * r = p.router + QML_CAST(uint64_t, e0) * p.E;
    const float * xb = p.x + QML_CAST(uint64_t, t0) * p.x_rs;
    float s[k_route_exp][k_route_tok];
#pragma unroll
    for (int u = 0; u < k_route_exp; u++)
#pragma unroll
        for (int t = 0; t < k_route_tok; t++)
            s[u][t] = 0.f;
    uint32_t i = lane;
    for (; i + 32 * (k_route_ahead - 1) < p.E; i += 32 * k_route_ahead)
    {
        // the values of k_route_ahead columns are loaded before their products: the wait for the loads is once per group
        float rv[k_route_ahead][k_route_exp], xv[k_route_ahead][k_route_tok];
#pragma unroll
        for (int q = 0; q < k_route_ahead; q++)
#pragma unroll
            for (int u = 0; u < k_route_exp; u++)
                rv[q][u] = u < QML_CAST(int, ne) ? __ldg(r + QML_CAST(uint64_t, u) * p.E + i + 32 * q) : 0.f;
#pragma unroll
        for (int q = 0; q < k_route_ahead; q++)
#pragma unroll
            for (int t = 0; t < k_route_tok; t++)
                xv[q][t] = t < QML_CAST(int, nt) ? __ldg(xb + QML_CAST(uint64_t, t) * p.x_rs + i + 32 * q) : 0.f;
#pragma unroll
        for (int q = 0; q < k_route_ahead; q++)
#pragma unroll
            for (int u = 0; u < k_route_exp; u++)
#pragma unroll
                for (int t = 0; t < k_route_tok; t++)
                    s[u][t] = __fadd_rn(s[u][t], __fmul_rn(rv[q][u], xv[q][t]));
    }
    for (; i < p.E; i += 32)
    {
        float rv[k_route_exp], xv[k_route_tok];
#pragma unroll
        for (int u = 0; u < k_route_exp; u++)
            rv[u] = u < QML_CAST(int, ne) ? __ldg(r + QML_CAST(uint64_t, u) * p.E + i) : 0.f;
#pragma unroll
        for (int t = 0; t < k_route_tok; t++)
            xv[t] = t < QML_CAST(int, nt) ? __ldg(xb + QML_CAST(uint64_t, t) * p.x_rs + i) : 0.f;
#pragma unroll
        for (int u = 0; u < k_route_exp; u++)
#pragma unroll
            for (int t = 0; t < k_route_tok; t++)
                s[u][t] = __fadd_rn(s[u][t], __fmul_rn(rv[u], xv[t]));
    }
    // the tree (lanes 16 apart, then 8, .. 1): a lane ends with one of the 32 sums (tree_half)
    static_assert(k_route_exp * k_route_tok == 32, "a sum per lane");
    float a[32];
#pragma unroll
    for (int g = 0; g < 32; g++)
        a[g] = s[g / k_route_tok][g % k_route_tok];
    tree_half<16>(a, lane), tree_half<8>(a, lane), tree_half<4>(a, lane), tree_half<2>(a, lane), tree_half<1>(a, lane);
    const int mine = tree_mine(lane), u = mine / k_route_tok, t = mine % k_route_tok;
    if (u < QML_CAST(int, ne) && t < QML_CAST(int, nt))
        p.logits[QML_CAST(uint64_t, t0 + t) * p.n_expert + e0 + u] = a[0];
}

//------------------------------------------------------------
//Func : route_logitst_k
//route_logits_k for long passes: a block takes k_routet_ne experts times k_routet_nt tokens, their rows k_routet_cols columns at
//a time through a ring of k_routet_st stages in shared memory (cp.async), each warp k_routet_ge experts times k_routet_gt tokens
//with its sums in registers: a value of a row is read from global memory once per 32 or 48 products (route_logits_k: 4 or 8).
//Per (expert, token) the same products and the same order of adds (the lane's columns in order, then the tree), so the same bits
//  in: p (E a multiple of k_routet_cols, x_rs of 4, x and router 16-byte aligned)
// out: none (p.logits [T][n_expert])
//------------------------------------------------------------
__global__ void __launch_bounds__(k_routet_threads, 1) route_logitst_k(qml_tensor_route_t p)
{
    extern __shared__ __align__(16) float sm[];
    constexpr int NE = k_routet_ne, NT = k_routet_nt, C = k_routet_cols, ST = k_routet_st, GE = k_routet_ge, GT = k_routet_gt, st_n = (NE + NT) * C,
                  per = st_n / 4 / k_routet_threads;
    static_assert(st_n / 4 % k_routet_threads == 0, "the stage's copies per thread");
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, wu = w % k_routet_we * GE, wt = w / k_routet_we * GT, nk = QML_CAST(int, p.E) / C;
    const uint32_t e0 = blockIdx.x * NE, t0 = blockIdx.y * NT, ne = min(QML_CAST(uint32_t, NE), p.n_expert - e0), nt = min(QML_CAST(uint32_t, NT), p.T - t0);
    // this thread's 16-byte pieces of a stage: row (first the experts', then the tokens'; a row past the tile's last reads its
    // first, its sums are not stored) and column
    const float * src[per];
    float * dst[per];
#pragma unroll
    for (int n = 0; n < per; n++)
    {
        const int j = t + n * k_routet_threads, row = j / (C / 4), c = j % (C / 4) * 4;
        const uint32_t u = row < NE ? row : row - NE;
        src[n] = (row < NE ? p.router + QML_CAST(uint64_t, e0 + (u < ne ? u : 0)) * p.E : p.x + QML_CAST(uint64_t, t0 + (u < nt ? u : 0)) * p.x_rs) + c;
        dst[n] = sm + row * C + c;
    }
    auto load = [&](int k) {
        if (k < nk)
#pragma unroll
            for (int n = 0; n < per; n++)
            {
                const unsigned d = QML_CAST(unsigned, __cvta_generic_to_shared(dst[n] + k % ST * st_n));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src[n] + k * C) : "memory");
            }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    float s[GE][GT];
#pragma unroll
    for (int u = 0; u < GE; u++)
#pragma unroll
        for (int v = 0; v < GT; v++)
            s[u][v] = 0.f;
#pragma unroll
    for (int k = 0; k < ST - 1; k++)
        load(k);
    for (int k = 0; k < nk; k++)
    {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
        __syncthreads();
        const float * rs = sm + k % ST * st_n + wu * C + lane, * xs = sm + k % ST * st_n + (NE + wt) * C + lane;
#pragma unroll
        for (int q = 0; q < C / 32; q++)
        {
            float rv[GE], xv[GT];
#pragma unroll
            for (int u = 0; u < GE; u++)
                rv[u] = rs[u * C + 32 * q];
#pragma unroll
            for (int v = 0; v < GT; v++)
                xv[v] = xs[v * C + 32 * q];
#pragma unroll
            for (int u = 0; u < GE; u++)
#pragma unroll
                for (int v = 0; v < GT; v++)
                    s[u][v] = __fadd_rn(s[u][v], __fmul_rn(rv[u], xv[v]));
        }
        __syncthreads();                                      // every warp is through with the stage before it is written again
        load(k + ST - 1);
    }
    // the tree (lanes 16 apart, then 8, .. 1) of 32 sums at a time: of each two a lane gives one and keeps the other, so a step
    // moves and adds half as many as the one before (a + b is b + a) and every lane ends with one of the 32
    static_assert(GE * GT % 32 == 0, "sums per lane");
    const int mine = tree_mine(lane);
#pragma unroll
    for (int g = 0; g < GE * GT; g += 32)
    {
        float a[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            a[i] = s[(g + i) / GT][(g + i) % GT];
        tree_half<16>(a, lane), tree_half<8>(a, lane), tree_half<4>(a, lane), tree_half<2>(a, lane), tree_half<1>(a, lane);
        const int u = wu + (g + mine) / GT, v = wt + (g + mine) % GT;
        if (u < QML_CAST(int, ne) && v < QML_CAST(int, nt))
            p.logits[QML_CAST(uint64_t, t0 + v) * p.n_expert + e0 + u] = a[0];
    }
}

//------------------------------------------------------------
//Func : route_logits1_k
//route_logits_k for one token (decode): each lane's first k_route1_pre router columns are loaded before the wait for the
//previous kernel (the router is a weight no kernel of the step writes), then the token's row goes to shared memory and the
//rest of the columns are loaded 32 at a time before they are added; the same products and the same order of adds (lane's
//columns in order, then the tree)
//  in: p
// out: none (p.logits [1][n_expert])
//------------------------------------------------------------
__global__ void __launch_bounds__(k_route_threads) route_logits1_k(qml_tensor_route_t p)
{
    extern __shared__ float xs[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const uint32_t e = blockIdx.x * (k_route_threads / 32) + w;
    const float * r = p.router + QML_CAST(uint64_t, e < p.n_expert ? e : 0) * p.E;
    // the columns of the first k_route1_pre / 32 runs of the loop below (a run = 32 columns a lane, lane + 32 u)
    float pre[k_route1_pre];
#pragma unroll
    for (int u = 0; u < k_route1_pre; u++)
    {
        const uint32_t i = lane + 32 * (u & 31) + 32 * 32 * (u >> 5);
        pre[u] = i + 32 * 31 - 32 * (u & 31) < p.E ? __ldg(r + i) : 0.f;
    }
    qml_tensor_griddep_wait();
    for (uint32_t i = threadIdx.x; i < p.E; i += blockDim.x)
        xs[i] = p.x[i];
    __syncthreads();
    if (e >= p.n_expert)
        return;
    float s = 0.f;
    uint32_t i = lane;
#pragma unroll
    for (int g = 0; g < k_route1_pre / 32; g++)
        if (i + 32 * 31 < p.E)
        {
#pragma unroll
            for (int u = 0; u < 32; u++)
                s = __fadd_rn(s, __fmul_rn(pre[32 * g + u], xs[i + 32 * u]));
            i += 32 * 32;
        }
    for (; i + 32 * 31 < p.E; i += 32 * 32)
    {
        float rv[32];
#pragma unroll
        for (int u = 0; u < 32; u++)
            rv[u] = __ldg(r + i + 32 * u);
#pragma unroll
        for (int u = 0; u < 32; u++)
            s = __fadd_rn(s, __fmul_rn(rv[u], xs[i + 32 * u]));
    }
    for (; i < p.E; i += 32)
        s = __fadd_rn(s, __fmul_rn(__ldg(r + i), xs[i]));
    for (int o = 16; o > 0; o >>= 1)
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0)
        p.logits[e] = s;
}

//------------------------------------------------------------
//Func : route_logitsw_k
//route_logits_k with one warp per (expert, token) for passes of up to k_routew_max_t tokens (decode steps): many more warps
//than 8-token blocks; each lane's first k_route1_pre router columns loaded before the wait for the previous kernel, the rest
//and the token's values 16 at a time before they are added, the same products and the same order of adds (the lane's columns
//in order, then the tree), so the same bits
//  in: p
// out: none (p.logits [T][n_expert])
//------------------------------------------------------------
__global__ void __launch_bounds__(k_route_threads) route_logitsw_k(qml_tensor_route_t p)
{
    const int lane = threadIdx.x & 31;
    const uint32_t wid = blockIdx.x * (k_route_threads / 32) + (threadIdx.x >> 5), e = wid % p.n_expert, t = wid / p.n_expert;
    if (t >= p.T)
        return;
    const float * r = p.router + QML_CAST(uint64_t, e) * p.E, * x = p.x + QML_CAST(uint64_t, t) * p.x_rs;
    // the router columns of the first k_route1_pre / 16 runs of the loop below (a run = 16 columns a lane, lane + 32 u), loaded
    // before the wait for the previous kernel (the router is a weight no kernel of the step writes)
    float pre[k_route1_pre];
#pragma unroll
    for (int u = 0; u < k_route1_pre; u++)
    {
        const uint32_t i = lane + 32 * (u & 15) + 32 * 16 * (u >> 4);
        pre[u] = i + 32 * 15 - 32 * (u & 15) < p.E ? __ldg(r + i) : 0.f;
    }
    qml_tensor_griddep_wait();
    float s = 0.f;
    uint32_t i = lane;
#pragma unroll
    for (int g = 0; g < k_route1_pre / 16; g++)
        if (i + 32 * 15 < p.E)
        {
            float xv[16];
#pragma unroll
            for (int u = 0; u < 16; u++)
                xv[u] = __ldg(x + i + 32 * u);
#pragma unroll
            for (int u = 0; u < 16; u++)
                s = __fadd_rn(s, __fmul_rn(pre[16 * g + u], xv[u]));
            i += 32 * 16;
        }
    for (; i + 32 * 15 < p.E; i += 32 * 16)
    {
        float rv[16], xv[16];
#pragma unroll
        for (int u = 0; u < 16; u++)
            rv[u] = __ldg(r + i + 32 * u), xv[u] = __ldg(x + i + 32 * u);
#pragma unroll
        for (int u = 0; u < 16; u++)
            s = __fadd_rn(s, __fmul_rn(rv[u], xv[u]));
    }
    for (; i < p.E; i += 32)
        s = __fadd_rn(s, __fmul_rn(__ldg(r + i), __ldg(x + i)));
    for (int o = 16; o > 0; o >>= 1)
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0)
        p.logits[QML_CAST(uint64_t, t) * p.n_expert + e] = s;
}

//------------------------------------------------------------
//Func : route_logitsb_k
//route_logitsw_k for passes of k_routeb_tok tokens per block: the block's token rows in shared memory once, a warp per expert
//of the block, each lane's router columns loaded 32 at a time and used for all the block's tokens (the router read once per
//k_routeb_tok tokens, not once per token); per (expert, token) the same products and the same order of adds (the lane's
//columns in order, then the tree), so the same bits
//  in: p (E <= k_routeb_max_e)
// out: none (p.logits [T][n_expert])
//------------------------------------------------------------
__global__ void __launch_bounds__(k_route_threads) route_logitsb_k(qml_tensor_route_t p)
{
    extern __shared__ float xs[];                                     // [k_routeb_tok][E]
    qml_tensor_griddep_wait();
    const int lane = threadIdx.x & 31;
    const uint32_t E = p.E, t0 = blockIdx.y * k_routeb_tok, nt = min(k_routeb_tok, p.T - t0);
    if ((E & 3) == 0 && (p.x_rs & 3) == 0 && (QML_PTR_CAST(uintptr_t, p.x) & 15) == 0)
    {
        // all the block's 16-byte pieces issued as asynchronous copies before one wait (a load per round waited for each)
        const uint32_t q = E >> 2;
        for (uint32_t j = threadIdx.x; j < nt * q; j += blockDim.x)
        {
            const uint32_t t = j / q, c = j % q;
            const unsigned d = QML_CAST(unsigned, __cvta_generic_to_shared(xs + 4 * j));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(p.x + QML_CAST(uint64_t, t0 + t) * p.x_rs + 4 * c));
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
    }
    else
        for (uint32_t j = threadIdx.x; j < nt * E; j += blockDim.x)
            xs[j] = __ldg(p.x + QML_CAST(uint64_t, t0 + j / E) * p.x_rs + j % E);
    __syncthreads();
    const uint32_t e = blockIdx.x * (k_route_threads / 32) + (threadIdx.x >> 5);
    if (e >= p.n_expert)
        return;
    const float * r = p.router + QML_CAST(uint64_t, e) * E;
    float s[k_routeb_tok];
#pragma unroll
    for (int t = 0; t < QML_CAST(int, k_routeb_tok); t++)
        s[t] = 0.f;
    uint32_t i = lane;
    for (; i + 32 * 31 < E; i += 32 * 32)
    {
        float rv[32];
#pragma unroll
        for (int u = 0; u < 32; u++)
            rv[u] = __ldg(r + i + 32 * u);
#pragma unroll
        for (int u = 0; u < 32; u++)
#pragma unroll
            for (int t = 0; t < QML_CAST(int, k_routeb_tok); t++)
                s[t] = __fadd_rn(s[t], __fmul_rn(rv[u], xs[t * E + i + 32 * u]));
    }
    for (; i < E; i += 32)
    {
        const float rv = __ldg(r + i);
#pragma unroll
        for (int t = 0; t < QML_CAST(int, k_routeb_tok); t++)
            s[t] = __fadd_rn(s[t], __fmul_rn(rv, xs[t * E + i]));
    }
#pragma unroll
    for (int t = 0; t < QML_CAST(int, k_routeb_tok); t++)
    {
        float v = s[t];
        for (int o = 16; o > 0; o >>= 1)
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0 && t < QML_CAST(int, nt))
            p.logits[QML_CAST(uint64_t, t0 + t) * p.n_expert + e] = v;
    }
}

//------------------------------------------------------------
//Func : route_topk_k
//one warp per token, the values of a lane's NE experts (lane, lane + 32, ...) in registers: the router bias added to the
//logits (gpt-oss), softmax over all experts (maximum and sum of each lane's experts in order, then a shuffle tree), the top_k
//largest probabilities one round each (the warp's maximum by a shuffle tree, the expert from the lane that holds it; ties:
//the lower expert); lane j keeps the j-th choice. With QML_TENSOR_MOE_SOFTMAX_SELECTED the top_k largest logits, then the
//softmax over them (as qml_tensor_moe_decode); with QML_TENSOR_MOE_SIGMOID the sigmoid of each logit, the top_k largest of it
//plus sel_bias, weighted by the sigmoid; optionally divided by their sum (at least 2^-14), times w_scale
//  in: p (n_expert <= NE * 32)
// out: none (ids, weights)
//------------------------------------------------------------
template <int NE>
__global__ void __launch_bounds__(k_route_threads) route_topk_k(qml_tensor_route_t p)
{
    __shared__ float cvs[k_route_threads / 32][NE * 32];             // group-limited routing only: the choice values by expert
    qml_tensor_griddep_wait();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const uint32_t t = blockIdx.x * (k_route_threads / 32) + w;
    if (t >= p.T)
        return;
    const bool selected = p.gating == QML_TENSOR_MOE_SOFTMAX_SELECTED;
    const bool sigm = p.gating == QML_TENSOR_MOE_SIGMOID;
    const float * lr = p.logits + QML_CAST(uint64_t, t) * p.n_expert;
    float cv[NE], pr[NE];                                             // the values chosen by (-inf past n_expert); sigmoid: the probabilities
    float mx = -INFINITY;
#pragma unroll
    for (int u = 0; u < NE; u++)
    {
        const uint32_t e = lane + 32 * u;
        cv[u] = -INFINITY, pr[u] = 0.f;
        if (e < p.n_expert)
        {
            const float v = lr[e];
            cv[u] = p.router_b ? __fadd_rn(v, p.router_b[e]) : v;
            mx = fmaxf(mx, cv[u]);
        }
    }
    if (sigm)
    {
        // sigmoid per expert and the choice scores, as qml_tensor_moe_decode's route_token
#pragma unroll
        for (int u = 0; u < NE; u++)
        {
            const uint32_t e = lane + 32 * u;
            if (e < p.n_expert)
            {
                pr[u] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-cv[u])));
                cv[u] = p.sel_bias ? __fadd_rn(pr[u], p.sel_bias[e]) : pr[u];
            }
        }
    }
    else if (!selected)
    {
        for (int o = 16; o > 0; o >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.f;
#pragma unroll
        for (int u = 0; u < NE; u++)
            if (QML_CAST(uint32_t, lane + 32 * u) < p.n_expert)
            {
                cv[u] = expf(__fsub_rn(cv[u], mx));
                sum = __fadd_rn(sum, cv[u]);
            }
        for (int o = 16; o > 0; o >>= 1)
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
        const float inv = __frcp_rn(sum);
#pragma unroll
        for (int u = 0; u < NE; u++)
            if (QML_CAST(uint32_t, lane + 32 * u) < p.n_expert)
                cv[u] = __fmul_rn(cv[u], inv);
    }
    if (p.n_expert_groups > 1)
    {
        // group-limited routing (as qml_tensor_moe_decode's route_token): lane g scores group g by its two largest choice
        // values, the n_group_used best groups (ties: the lower group) keep their experts
        float * cs = cvs[w];
#pragma unroll
        for (int u = 0; u < NE; u++)
            if (QML_CAST(uint32_t, lane + 32 * u) < p.n_expert)
                cs[lane + 32 * u] = cv[u];
        __syncwarp();
        const uint32_t G = p.n_expert_groups, per_g = p.n_expert / G;
        float gs = -INFINITY;
        if (QML_CAST(uint32_t, lane) < G)
        {
            float a = -INFINITY, b = -INFINITY;
            for (uint32_t e = lane * per_g; e < (lane + 1) * per_g; e++)
                if (cs[e] > a)
                    b = a, a = cs[e];
                else if (cs[e] > b)
                    b = cs[e];
            gs = __fadd_rn(a, b);
        }
        uint32_t keep = 0;
        for (uint32_t k = 0; k < p.n_group_used && k < G; k++)
        {
            float best = QML_CAST(uint32_t, lane) < G && !(keep >> lane & 1u) ? gs : -INFINITY;
            uint32_t bi = QML_CAST(uint32_t, lane) < G && !(keep >> lane & 1u) ? QML_CAST(uint32_t, lane) : 0xffffffffu;
            for (int o = 16; o > 0; o >>= 1)
            {
                const float ob = __shfl_xor_sync(0xffffffffu, best, o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ob > best || (ob == best && oi < bi))
                    best = ob, bi = oi;
            }
            if (bi < 32)
                keep |= 1u << bi;
        }
#pragma unroll
        for (int u = 0; u < NE; u++)
            if (QML_CAST(uint32_t, lane + 32 * u) < p.n_expert && !(keep >> ((lane + 32 * u) / per_g) & 1u))
                cv[u] = -INFINITY;
    }
    float sv = 0.f, ws = 0.f;                                         // lane j: the j-th choice
    int32_t si = 0;
    for (uint32_t j = 0; j < p.top_k; j++)
    {
        // this lane's best (the lower expert first among equals), then the warp's
        float bv = -INFINITY;
        int be = 0x7fffffff;
#pragma unroll
        for (int u = 0; u < NE; u++)
            if (cv[u] > bv)
                bv = cv[u], be = lane + 32 * u;
        float m = bv;
        for (int o = 16; o > 0; o >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const uint32_t eq = __ballot_sync(0xffffffffu, bv == m);
        int bw;
        float wv = m;                                     // one lane holds the maximum: m is its value bit for bit
        if (eq & (eq - 1))
        {
            // several lanes hold the maximum: the lowest expert among them, and that lane's value (+0 and -0 are equal)
            bw = bv == m ? be : 0x7fffffff;
            for (int o = 16; o > 0; o >>= 1)
                bw = min(bw, __shfl_xor_sync(0xffffffffu, bw, o));
            if (bw == 0x7fffffff)
                bw = 0;                                   // no number left (NaN rows): a valid expert, never past the table
            wv = __shfl_sync(0xffffffffu, bv, bw & 31);
        }
        else
            bw = __shfl_sync(0xffffffffu, be, __ffs(eq) - 1);
        if (sigm)
        {
            // the weight is the probability without the selection bias
            float pu = pr[0];
#pragma unroll
            for (int u = 1; u < NE; u++)
                if ((bw >> 5) == u)
                    pu = pr[u];
            wv = __shfl_sync(0xffffffffu, pu, bw & 31);
        }
        if (lane == QML_CAST(int, j))
            sv = wv, si = bw;
        ws = __fadd_rn(ws, wv);
#pragma unroll
        for (int u = 0; u < NE; u++)
            if (bw == lane + 32 * u)
                cv[u] = -INFINITY;                        // taken
    }
    if (selected)
    {
        // the softmax over the selected logits (summed in slot order, as qml_tensor_moe_decode's route_token)
        float m2 = QML_CAST(uint32_t, lane) < p.top_k ? sv : -INFINITY;
        for (int o = 16; o > 0; o >>= 1)
            m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
        sv = expf(__fsub_rn(sv, m2));
        float sum = 0.f;
        for (uint32_t j = 0; j < p.top_k; j++)
            sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, sv, j));
        sv = __fdiv_rn(sv, sum);
        ws = 0.f;
        for (uint32_t j = 0; j < p.top_k; j++)
            ws = __fadd_rn(ws, __shfl_sync(0xffffffffu, sv, j));
    }
    if (QML_CAST(uint32_t, lane) < p.top_k)
    {
        const float wsc = p.w_scale != 0.f ? p.w_scale : 1.f;
        const float d = fmaxf(ws, 6.103515625e-5f);
        const float v = p.norm_topk ? __fdiv_rn(sv, d) : sv;
        float wt = wsc != 1.f ? __fmul_rn(v, wsc) : v;
        if (p.exp_scale)
            wt = __fmul_rn(wt, p.exp_scale[si]);
        p.ids[QML_CAST(uint64_t, t) * p.top_k + lane] = si;
        p.weights[QML_CAST(uint64_t, t) * p.top_k + lane] = wt;
    }
}
//------------------------------------------------------------
//Func : swiglu_k
//o[t][f] = silu(g[t][f]) * u[t][f], as ggml_swiglu (one value per thread)
//  in: g, u; n — values; F — row width; ld — row stride of both (floats); o, o_rs — fp32 out (may be g with o_rs ld)
// out: none
//------------------------------------------------------------
__global__ void swiglu_k(const float * g, const float * u, uint64_t n, uint32_t F, uint64_t ld, float * o, uint64_t o_rs)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint64_t at = i / F * ld + i % F;
    const float gv = g[at];
    o[i / F * o_rs + i % F] = __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), u[at]);
}

//------------------------------------------------------------
//Func : swiglu_bf_k
//o[t][f] = bf16(silu(g[t][f]) * u[t][f]) (swiglu_k's value rounded as rows_bf16_k), one block per row in pieces of
//blockDim.x values: every read of a piece before its writes, so o may be g with o_rs 2 * ld (piece c's bf16 values lie over
//g values below c + blockDim.x, all read by then)
//  in: g, u — rows ld floats apart; F; ld; o, o_rs — bf16 rows o_rs values apart
// out: none
//------------------------------------------------------------
__global__ void swiglu_bf_k(const float * g, const float * u, uint32_t F, uint64_t ld, __nv_bfloat16 * o, uint64_t o_rs)
{
    const float * gr = g + QML_CAST(uint64_t, blockIdx.x) * ld, * ur = u + QML_CAST(uint64_t, blockIdx.x) * ld;
    __nv_bfloat16 * orow = o + QML_CAST(uint64_t, blockIdx.x) * o_rs;
    for (uint32_t c = 0; c < F; c += blockDim.x)
    {
        const uint32_t f = c + threadIdx.x;
        float v = 0.0f;
        if (f < F)
        {
            const float gv = gr[f];
            v = __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), ur[f]);
        }
        __syncthreads();
        if (f < F)
            orow[f] = __float2bfloat16_rn(v);
    }
}

//------------------------------------------------------------
//Func : ew_val / ew_of
//one value of an eltwise operation: a op f(b) for b's value / with b at bi (eltwise_k's, eltwise4_k's and eltwise8_k's formula)
//  in: p — operation; a; b — b's value / bi — b's index
// out: the value
//------------------------------------------------------------
__device__ __forceinline__ float ew_val(const qml_tensor_eltwise_t & p, float a, float b)
{
    if (p.f == QML_TENSOR_EW_F_SIGMOID)
        b = __frcp_rn(__fadd_rn(1.f, expf(-b)));
    else if (p.f == QML_TENSOR_EW_F_SILU)
        b = silu_of(b);                                  // qml_tensor_act.cuh: the gated matvec ops use the same definitions
    else if (p.f == QML_TENSOR_EW_F_GELU)
        b = gelu_of(b);
    else if (p.f == QML_TENSOR_EW_F_SITU)
        b = situ_of(b, p.act_beta);
    else if (p.f == QML_TENSOR_EW_F_RELU)
        b = fmaxf(b, 0.0f);
    if (p.f == QML_TENSOR_EW_F_SITU)
        a = soft_cap_of(a, p.act_value_beta);
    return p.op == QML_TENSOR_EW_MUL ? __fmul_rn(a, b) : __fadd_rn(a, b);
}
__device__ __forceinline__ float ew_of(const qml_tensor_eltwise_t & p, float a, uint64_t bi)
{
    const float b = p.b_type == QML_TENSOR_T_BF16 ? __bfloat162float((QML_PTR_CAST(const __nv_bfloat16 *, p.b))[bi])
                                                 : p.b_type == QML_TENSOR_T_F16 ? __half2float((QML_PTR_CAST(const __half *, p.b))[bi]) : (QML_PTR_CAST(const float *, p.b))[bi];
    return ew_val(p, a, b);
}

// regions a launch of zero_regions_k and the bytes a block of it writes
constexpr uint32_t k_zero_regions = 64, k_zero_block = 65536;
struct zero_regions_t
{
    uint8_t * p[k_zero_regions];
    uint32_t  nb[k_zero_regions];
};

//------------------------------------------------------------
//Func : zero_regions_k
//block (x, y): bytes [x k_zero_block, (x + 1) k_zero_block) of region y, a thread every 256th word of it: 4-byte words where
//the region's address and bytes are multiples of 4, else 2-byte words
//  in: r — the regions of this launch (by value)
// out: none
//------------------------------------------------------------
__global__ void zero_regions_k(zero_regions_t r)
{
    uint8_t * p = r.p[blockIdx.y];
    const uint64_t nb = r.nb[blockIdx.y], b0 = QML_CAST(uint64_t, blockIdx.x) * k_zero_block, b1 = b0 + k_zero_block < nb ? b0 + k_zero_block : nb;
    if ((QML_PTR_CAST(uintptr_t, p) | nb) % 4 == 0)
        for (uint64_t o = b0 + 4 * threadIdx.x; o < b1; o += 4 * 256)
            *QML_CAST(uint32_t *, QML_CAST(void *, p + o)) = 0u;
    else
        for (uint64_t o = b0 + 2 * threadIdx.x; o < b1; o += 2 * 256)
            *QML_CAST(uint16_t *, QML_CAST(void *, p + o)) = 0;
}

//------------------------------------------------------------
//Func : eltwise_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//out[t][i] = a[t][i] op f(b(t, i)) (one value per thread); sigmoid as the attention kernel's output gate (fattn finish1)
//  in: p — operation (by value); n — values
// out: none
//------------------------------------------------------------
__global__ void eltwise_k(qml_tensor_eltwise_t p, uint64_t n)
{
    qml_tensor_griddep_wait();
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint64_t t = i / p.N, c = i % p.N;
    const float a = p.a_type == QML_TENSOR_T_BF16 ? __bfloat162float((QML_PTR_CAST(const __nv_bfloat16 *, p.a))[t * p.a_rs + c]) : p.a[t * p.a_rs + c];
    const float o = ew_of(p, a, t * p.b_rs + c * p.b_cs);
    if (p.out_type == QML_TENSOR_T_BF16)
        (QML_PTR_CAST(__nv_bfloat16 *, p.out))[t * p.out_rs + c] = __float2bfloat16_rn(o);
    else
        p.out[t * p.out_rs + c] = o;
}

//------------------------------------------------------------
//Func : eltwise4_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//eltwise_k with block rows (blockIdx.y = row) and 4 values a thread (16-byte loads and stores of fp32 rows, 8-byte of bf16
//rows; no 64-bit division a value); the same formula, the same bits
//  in: p — operation (N, a_rs, out_rs multiples of 4; a, out aligned to 4 values)
// out: none
//------------------------------------------------------------
__global__ void eltwise4_k(qml_tensor_eltwise_t p)
{
    qml_tensor_griddep_wait();
    const uint32_t t = blockIdx.y, c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= p.N)
        return;
    float4 av;
    if (p.a_type == QML_TENSOR_T_BF16)
    {
        const uint2 u = *QML_PTR_CAST(const uint2 *, QML_PTR_CAST(const __nv_bfloat16 *, p.a) + QML_CAST(uint64_t, t) * p.a_rs + c);
        const float2 lo = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.x)), hi = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.y));
        av = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    else
        av = *QML_PTR_CAST(const float4 *, p.a + QML_CAST(uint64_t, t) * p.a_rs + c);
    const uint64_t b0 = QML_CAST(uint64_t, t) * p.b_rs + QML_CAST(uint64_t, c) * p.b_cs;
    float4 o;
    o.x = ew_of(p, av.x, b0), o.y = ew_of(p, av.y, b0 + p.b_cs), o.z = ew_of(p, av.z, b0 + 2 * p.b_cs), o.w = ew_of(p, av.w, b0 + 3 * p.b_cs);
    if (p.out_type == QML_TENSOR_T_BF16)
    {
        uint2 u;
        *QML_PTR_CAST(__nv_bfloat162 *, &u.x) = __floats2bfloat162_rn(o.x, o.y), *QML_PTR_CAST(__nv_bfloat162 *, &u.y) = __floats2bfloat162_rn(o.z, o.w);
        *QML_PTR_CAST(uint2 *, QML_PTR_CAST(__nv_bfloat16 *, p.out) + QML_CAST(uint64_t, t) * p.out_rs + c) = u;
    }
    else
        *QML_PTR_CAST(float4 *, p.out + QML_CAST(uint64_t, t) * p.out_rs + c) = o;
}

//------------------------------------------------------------
//Func : eltwise8_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//eltwise4_k with a, b and out all bf16 rows (b along the row, b_cs 1) and 8 values a thread (16-byte loads and stores; H200
//Gemma 4 31B GELU gate of 8,131 x 21,504 values: 480 us with 4 a thread, 8-byte loads); the same formula, the same bits
//  in: p — operation (N, a_rs, b_rs, out_rs multiples of 8; a, b, out 16-byte aligned)
// out: none
//------------------------------------------------------------
__global__ void eltwise8_k(qml_tensor_eltwise_t p)
{
    qml_tensor_griddep_wait();
    const uint32_t t = blockIdx.y, c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c >= p.N)
        return;
    const uint4 av = *QML_PTR_CAST(const uint4 *, QML_PTR_CAST(const __nv_bfloat16 *, p.a) + QML_CAST(uint64_t, t) * p.a_rs + c);
    const uint4 bv = *QML_PTR_CAST(const uint4 *, QML_PTR_CAST(const __nv_bfloat16 *, p.b) + QML_CAST(uint64_t, t) * p.b_rs + c);
    const __nv_bfloat162 * ap = QML_PTR_CAST(const __nv_bfloat162 *, &av), * bp = QML_PTR_CAST(const __nv_bfloat162 *, &bv);
    uint4 o;
    __nv_bfloat162 * op = QML_PTR_CAST(__nv_bfloat162 *, &o);
#pragma unroll
    for (int j = 0; j < 4; j++)
    {
        const float2 a2 = __bfloat1622float2(ap[j]), b2 = __bfloat1622float2(bp[j]);
        op[j] = __floats2bfloat162_rn(ew_val(p, a2.x, b2.x), ew_val(p, a2.y, b2.y));
    }
    *QML_PTR_CAST(uint4 *, QML_PTR_CAST(__nv_bfloat16 *, p.out) + QML_CAST(uint64_t, t) * p.out_rs + c) = o;
}

//------------------------------------------------------------
//Func : eltwise_bf_k
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//eltwise_k with bf16 results over fp32 rows of a or b (out at twice that row's stride in values): one block per row in pieces
//of blockDim.x values, every read of a piece before its writes (piece c's bf16 values lie over fp32 values below c +
//blockDim.x, all read by then; as swiglu_bf_k)
//  in: p — operation (out_type QML_TENSOR_T_BF16)
// out: none
//------------------------------------------------------------
__global__ void eltwise_bf_k(qml_tensor_eltwise_t p)
{
    qml_tensor_griddep_wait();
    const uint64_t t = blockIdx.x;
    __nv_bfloat16 * orow = QML_PTR_CAST(__nv_bfloat16 *, p.out) + t * p.out_rs;
    for (uint32_t c0 = 0; c0 < p.N; c0 += blockDim.x)
    {
        const uint32_t c = c0 + threadIdx.x;
        float v = 0.f;
        if (c < p.N)
        {
            const float a = p.a_type == QML_TENSOR_T_BF16 ? __bfloat162float((QML_PTR_CAST(const __nv_bfloat16 *, p.a))[t * p.a_rs + c]) : p.a[t * p.a_rs + c];
            v = ew_of(p, a, t * p.b_rs + c * p.b_cs);
        }
        __syncthreads();
        if (c < p.N)
            orow[c] = __float2bfloat16_rn(v);
    }
}

//------------------------------------------------------------
//Func : softcap_k
//x[t][i] = tanh(x[t][i] * inv) * cap (one value per thread)
//  in: x (in/out); x_rs; n — values; N — row width; inv — 1 / cap as a float; cap
// out: none
//------------------------------------------------------------
__global__ void softcap_k(float * x, uint64_t x_rs, uint64_t n, uint32_t N, float inv, float cap)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float * v = x + (i / N) * x_rs + i % N;
    *v = __fmul_rn(tanhf(__fmul_rn(*v, inv)), cap);
}

//------------------------------------------------------------
//Func : bias_k
//x[t][i] += b[i] (one value per thread)
//  in: x (in/out); b; n — values; N — row width; ld — row stride (floats)
// out: none
//------------------------------------------------------------
__global__ void bias_k(float * x, const float * b, uint64_t n, uint32_t N, uint64_t ld)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint64_t at = i / N * ld + i % N;
    x[at] = __fadd_rn(x[at], b[i % N]);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_swiglu_rows
//  in: g, u; rows; F; ld; out, out_rs, out_type; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_swiglu_rows(float * g, const float * u, uint32_t rows, uint32_t F, uint64_t ld, void * out, uint64_t out_rs, int out_type,
                                   cudaStream_t st)
{
    const bool bf = out_type == QML_TENSOR_T_BF16;
    if (!out)
        out = g, out_rs = bf ? 2 * ld : ld;
    if (!g || !u || !rows || !F || ld < F || (out_type != QML_TENSOR_T_F32 && !bf) || out_rs < F || out == QML_PTR_CAST(const void *, u) ||
        (out == QML_PTR_CAST(void *, g) && out_rs != (bf ? 2 * ld : ld)))
        return QML_TENSOR_E_ARG;
    if (bf)   // a block per row: few rows (a decode step's) with 1024 threads a block, the same values
        swiglu_bf_k<<<rows, rows <= 256 ? 1024 : 256, 0, st>>>(g, u, F, ld, QML_PTR_CAST(__nv_bfloat16 *, out), out_rs);
    else
    {
        const uint64_t n = QML_CAST(uint64_t, rows) * F;
        swiglu_k<<<QML_CAST(unsigned, (n + 255) / 256), 256, 0, st>>>(g, u, n, F, ld, QML_PTR_CAST(float *, out), out_rs);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_bias_rows
//  in: x (in/out); b; rows; N; ld; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_bias_rows(float * x, const float * b, uint32_t rows, uint32_t N, uint64_t ld, cudaStream_t st)
{
    if (!x || !b || !rows || !N || ld < N)
        return QML_TENSOR_E_ARG;
    const uint64_t n = QML_CAST(uint64_t, rows) * N;
    bias_k<<<QML_CAST(unsigned, (n + 255) / 256), 256, 0, st>>>(x, b, n, N, ld);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_eltwise
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_eltwise(const qml_tensor_eltwise_t * p, cudaStream_t st)
{
    if (!p || !p->a || !p->b || !p->out || !p->rows || !p->N || p->a_rs < p->N || p->out_rs < p->N || p->op > QML_TENSOR_EW_MUL ||
        (p->b_type != QML_TENSOR_T_F32 && p->b_type != QML_TENSOR_T_F16 && p->b_type != QML_TENSOR_T_BF16) ||
        p->f > QML_TENSOR_EW_F_RELU || (p->f == QML_TENSOR_EW_F_SITU && (!(p->act_beta > 0.0f) || !(p->act_value_beta > 0.0f))) ||
        (p->a_type != QML_TENSOR_T_F32 && p->a_type != QML_TENSOR_T_BF16) || (p->out_type != QML_TENSOR_T_F32 && p->out_type != QML_TENSOR_T_BF16))
        return QML_TENSOR_E_ARG;
    const uintptr_t al = (p->a_type == QML_TENSOR_T_BF16 ? 8 : 16), ol = (p->out_type == QML_TENSOR_T_BF16 ? 8 : 16);
    // bf16 results over fp32 rows of a or b: at twice that row stride (in values), a block per row (eltwise_bf_k)
    const bool over_a = p->out_type == QML_TENSOR_T_BF16 && p->a_type == QML_TENSOR_T_F32 && QML_PTR_CAST(const void *, p->out) == QML_PTR_CAST(const void *, p->a);
    const bool over_b = p->out_type == QML_TENSOR_T_BF16 && p->b_type == QML_TENSOR_T_F32 && QML_PTR_CAST(const void *, p->out) == p->b;
    if (over_a || over_b)
    {
        if ((over_a && p->out_rs != 2 * p->a_rs) || (over_b && (p->out_rs != 2 * p->b_rs || p->b_cs != 1)))
            return QML_TENSOR_E_ARG;
        qml_tensor_launch(eltwise_bf_k, dim3(p->rows), dim3(p->rows <= 256 ? 1024 : 256), 0, st, *p);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    // passes of many rows, a, b and out all bf16: 8 values a thread
    if (p->rows > 64 && p->rows <= 65535 && p->a_type == QML_TENSOR_T_BF16 && p->b_type == QML_TENSOR_T_BF16 && p->out_type == QML_TENSOR_T_BF16 && p->b_cs == 1 &&
        p->N % 8 == 0 && p->a_rs % 8 == 0 && p->b_rs % 8 == 0 && p->out_rs % 8 == 0 &&
        (QML_PTR_CAST(uintptr_t, p->a) | QML_PTR_CAST(uintptr_t, p->b) | QML_PTR_CAST(uintptr_t, p->out)) % 16 == 0)
    {
        qml_tensor_launch(eltwise8_k, dim3((p->N / 8 + 255) / 256, p->rows), dim3(256), 0, st, *p);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    // passes of many rows: 4 values a thread (the shared expert's scale at 8,162 rows 87 -> 40 us a layer); a decode step's
    // few rows keep one value a thread (more threads hide the latency: 2.8 vs 3.7 us at 32 rows)
    if (p->rows > 64 && p->N % 4 == 0 && p->a_rs % 4 == 0 && p->out_rs % 4 == 0 && p->rows <= 65535 && QML_PTR_CAST(uintptr_t, p->a) % al == 0 &&
        QML_PTR_CAST(uintptr_t, p->out) % ol == 0)
        qml_tensor_launch(eltwise4_k, dim3((p->N / 4 + 255) / 256, p->rows), dim3(256), 0, st, *p);
    else
    {
        const uint64_t n = QML_CAST(uint64_t, p->rows) * p->N;
        qml_tensor_launch(eltwise_k, dim3(QML_CAST(unsigned, (n + 255) / 256)), dim3(256), 0, st, *p, n);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_zero_regions
//  in: regions; n_bytes; n; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_zero_regions(void * const * regions, const uint64_t * n_bytes, uint32_t n, cudaStream_t st)
{
    if (n && (!regions || !n_bytes))
        return QML_TENSOR_E_ARG;
    for (uint32_t i = 0; i < n; i++)
        if (!regions[i] || n_bytes[i] >= (1ull << 32) || (QML_PTR_CAST(uintptr_t, regions[i]) | n_bytes[i]) % 2)
            return QML_TENSOR_E_ARG;
    for (uint32_t o = 0; o < n; o += k_zero_regions)
    {
        zero_regions_t r{};
        const uint32_t c = n - o < k_zero_regions ? n - o : k_zero_regions;
        uint32_t most = 0;
        for (uint32_t i = 0; i < c; i++)
        {
            r.p[i] = QML_CAST(uint8_t *, regions[o + i]), r.nb[i] = QML_CAST(uint32_t, n_bytes[o + i]);
            most = r.nb[i] > most ? r.nb[i] : most;
        }
        if (most)
            zero_regions_k<<<dim3((most - 1) / k_zero_block + 1, c), 256, 0, st>>>(r);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_softcap
//  in: x, x_rs; rows; n; cap; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_softcap(float * x, uint64_t x_rs, uint32_t rows, uint32_t n, float cap, cudaStream_t st)
{
    if (!x || !rows || !n || x_rs < n || !(cap > 0.0f))
        return QML_TENSOR_E_ARG;
    const uint64_t all = QML_CAST(uint64_t, rows) * n;
    softcap_k<<<QML_CAST(unsigned, (all + 255) / 256), 256, 0, st>>>(x, x_rs, all, n, 1.0f / cap, cap);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_add_rmsnorm
//  in: h, h_rs; a, a_rs; rows; d; w; eps; out, out_rs; out_type; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_add_rmsnorm(float * h, uint64_t h_rs, const float * a, uint64_t a_rs, uint32_t rows, uint32_t d, const float * w, float eps,
                                   void * out, uint64_t out_rs, int out_type, cudaStream_t st)
{
    const bool bf = out_type == QML_TENSOR_T_BF16;
    if (!h || !rows || !d || (!bf && out_type != QML_TENSOR_T_F32) || (bf && out && (out == QML_PTR_CAST(void *, h) || out == QML_PTR_CAST(const void *, a))))
        return QML_TENSOR_E_ARG;
    return qml_tensor_launch(add_rmsnorm_k, dim3(rows), dim3(k_norm_threads), 0, st, h, a, d, w, eps, out, h_rs, a_rs, out_rs, bf ? 1 : 0) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}

namespace
{
//------------------------------------------------------------
//Func : route_b_smem
//the dynamic shared memory route_logitsb_k may use on the current device: k_routeb_tok rows of k_routeb_max_e values, or the
//device's opt-in limit when that is less (RTX 4090: 99 KB); set on the kernel once
// out: bytes (0: the attribute could not be set)
//------------------------------------------------------------
int route_b_smem()
{
    static const int n = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
            return 0;
        const int b = std::min(QML_CAST(int, k_routeb_tok * k_routeb_max_e * 4), v);
        return cudaFuncSetAttribute(route_logitsb_k, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess ? b : 0;
    }();
    return n;
}

//------------------------------------------------------------
//Func : route_t_takes
//whether route_logitst_k takes a pass: its alignment, and tiles enough for every SM of the current device to have one (fewer:
//route_logits_k's small blocks spread over the SMs)
//  in: p
// out: true when it does
//------------------------------------------------------------
bool route_t_takes(const qml_tensor_route_t & p)
{
    const uint32_t sms = qml_tensor_per_device<uint32_t>([] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncSetAttribute(route_logitst_k, cudaFuncAttributeMaxDynamicSharedMemorySize, k_routet_smem) == cudaSuccess
                   ? QML_CAST(uint32_t, v)
                   : 0u;
    });
    return sms && p.E % k_routet_cols == 0 && p.x_rs % 4 == 0 && ((QML_PTR_CAST(uintptr_t, p.x) | QML_PTR_CAST(uintptr_t, p.router)) & 15) == 0 &&
           (p.n_expert + k_routet_ne - 1) / k_routet_ne * ((p.T + k_routet_nt - 1) / k_routet_nt) >= sms;
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_route
//route_logits1_k and route_logitsw_k (after their first router loads) and route_topk_k wait (qml_tensor_griddep_wait) before
//they read anything an earlier kernel writes, and are launched by qml_tensor_launch (PDL)
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_route(const qml_tensor_route_t * p, cudaStream_t st)
{
    if (!p || !p->x || !p->router || !p->ids || !p->weights || !p->logits || !p->T || !p->E || !p->n_expert || p->n_expert > QML_CAST(uint32_t, k_route_max_expert) ||
        !p->top_k || p->top_k > 32 || p->top_k > p->n_expert ||
        (p->n_expert_groups > 1 && (p->n_expert_groups > 32 || p->n_expert % p->n_expert_groups)))
        return QML_TENSOR_E_ARG;
    const uint32_t wpb = k_route_threads / 32;
    if (!p->logits_ready && p->T == 1 && p->E <= k_route1_max_e)
        qml_tensor_launch(route_logits1_k, dim3((p->n_expert + wpb - 1) / wpb), dim3(k_route_threads), QML_CAST(size_t, p->E) * 4, st, *p);
    else if (!p->logits_ready && p->T > k_routeb_tok && p->T <= k_routew_max_t && p->E <= k_routeb_max_e &&
             QML_CAST(int, k_routeb_tok * p->E * 4) <= route_b_smem())
    {
        // passes of more than k_routeb_tok tokens: the router read once per k_routeb_tok tokens (route_logitsb_k, the same bits);
        // rows longer than the device's shared memory takes (RTX 4090: 99 KB) go to route_logitsw_k below
        qml_tensor_launch(route_logitsb_k, dim3((p->n_expert + wpb - 1) / wpb, (p->T + k_routeb_tok - 1) / k_routeb_tok), dim3(k_route_threads),
                          QML_CAST(size_t, k_routeb_tok) * p->E * 4, st, *p);
    }
    else if (!p->logits_ready && p->T <= k_routew_max_t)
        qml_tensor_launch(route_logitsw_k, dim3((p->n_expert * p->T + wpb - 1) / wpb), dim3(k_route_threads), 0, st, *p);
    else if (!p->logits_ready && route_t_takes(*p))
        route_logitst_k<<<dim3((p->n_expert + k_routet_ne - 1) / k_routet_ne, (p->T + k_routet_nt - 1) / k_routet_nt), k_routet_threads, k_routet_smem, st>>>(*p);
    else if (!p->logits_ready)
        route_logits_k<<<dim3((p->n_expert + k_logits_threads / 32 * k_route_exp - 1) / (k_logits_threads / 32 * k_route_exp),
                              (p->T + k_route_tok - 1) / k_route_tok), k_logits_threads, 0, st>>>(*p);
    // a lane's experts in registers: 4 for up to 128 experts, 8 for up to 256, else as many as k_route_max_expert needs (a
    // lane's values past n_expert take no part: every instance chooses the same ids and weights; B200 Qwen4, 256 experts at
    // 32 rows: the instance of 16 kept 79 registers a thread)
    if (p->n_expert <= 128)
        qml_tensor_launch(route_topk_k<4>, dim3((p->T + wpb - 1) / wpb), dim3(k_route_threads), 0, st, *p);
    else if (p->n_expert <= 256)
        qml_tensor_launch(route_topk_k<8>, dim3((p->T + wpb - 1) / wpb), dim3(k_route_threads), 0, st, *p);
    else
        qml_tensor_launch(route_topk_k<k_route_max_expert / 32>, dim3((p->T + wpb - 1) / wpb), dim3(k_route_threads), 0, st, *p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
