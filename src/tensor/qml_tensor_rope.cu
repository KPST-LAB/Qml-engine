// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_rope.cu — the per-head step between the Q | K | V projection and the attention, for prefill
// passes and decode steps of the runner: RMS norm of Q / K with their head weights (or of each half of
// the head with its own weights, RoPE THW), RoPE
// (NEOX pairs (k, k + n_rot / 2) or (2 k, 2 k + 1), optional frequency factors, as ggml_rope_ext without YaRN), Q as f16
// into the attention input, K and V as f16 into the KV pool rows of each token's slot and row. The slot, row and RoPE
// position of each token are read on the device, so a decode step can be captured once for every position.

#include "qml/qml_platform.h"
#include "qml/qml_types.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include <cuda_fp16.h>

namespace
{
constexpr uint32_t k_rope_all_heads_rows = 1024;   // passes of at least this many tokens: one block per token (H200, 40 heads
                                                  // of 128: heads spread over blocks 14.7 us at 804 tokens, 28.7 at 1,598;
                                                  // one block 15.9, 25.1)


//------------------------------------------------------------
//Func : rope_dim
//dim j of a rotated head row, with the token's cos and sin per pair from rope_table
//  in: x — the head row; j; cs, sn — cos and sin of pair k; a — RoPE settings
// out: rotated value
//------------------------------------------------------------
__device__ __forceinline__ float rope_dim(const float * x, uint32_t j, const float * cs, const float * sn, const qml_tensor_rope_kv_t & a)
{
    const uint32_t nr = a.n_rot;
    if (j >= nr && !(a.pos_hw && a.theta_scale_hw > 0.f))
        return x[j];
    uint32_t k, p0, p1;
    bool first;
    if (j >= nr)
    {
        // RoPE THW: quarter q (0: h, 1: w) of the dims past n_rot, NEOX pairs inside it; its pairs follow the n_rot / 2 of t
        const uint32_t qw = (a.d - nr) / 2, half = qw / 2, q = (j - nr) / qw, r = (j - nr) % qw;
        first = r < half, k = r % half, p0 = nr + q * qw + k, p1 = p0 + half;
        const uint32_t e = nr / 2 + q * half + k;
        return first ? __fmaf_rn(x[p0], cs[e], -__fmul_rn(x[p1], sn[e])) : __fmaf_rn(x[p0], sn[e], __fmul_rn(x[p1], cs[e]));
    }
    if (a.neox)
        first = j < nr / 2, k = first ? j : j - nr / 2, p0 = k, p1 = k + nr / 2;
    else
        first = (j & 1) == 0, k = j / 2, p0 = 2 * k, p1 = 2 * k + 1;
    // the roundings written out as the compiler contracted the earlier per-thread form (first dim: the cos product fused; second: the sin product)
    return first ? __fmaf_rn(x[p0], cs[k], -__fmul_rn(x[p1], sn[k])) : __fmaf_rn(x[p0], sn[k], __fmul_rn(x[p1], cs[k]));
}

//------------------------------------------------------------
//Func : rope_table
//cos and sin of every pair k at position pos (ggml_rope_ext without the YaRN ramp: theta = pos * theta_scale^k /
//freq_factor[k] * freq_scale; cos and sin times mscale as ggml's attn_factor); threads 0 .. n_rot / 2 - 1 each write one
//  in: k; pos; a; cs, sn (out)
// out: cs[k], sn[k]
//------------------------------------------------------------
__device__ __forceinline__ void rope_table(uint32_t k, float pos, const qml_tensor_rope_kv_t & a, float * cs, float * sn)
{
    float theta = pos * powf(a.theta_scale, QML_CAST(float, k));
    if (a.freq_factors)
        theta /= a.freq_factors[k];
    theta *= a.freq_scale;
    float c = cosf(theta), s = sinf(theta);
    if (a.mscale > 0.f && a.mscale != 1.f)
        c *= a.mscale, s *= a.mscale;
    cs[k] = c;
    sn[k] = s;
}

//------------------------------------------------------------
//Func : imrope_pos
//the position pair k of an interleaved M-RoPE token turns by (k mod the sections' sum, every third pair to t, h, w while
//their section lasts, the rest to t: HF apply_interleaved_mrope. ggml gives the rest the fourth section (0); Qwen3-VL's pairs
//61 and 62 of 64, whose angles are below 3e-5 per position). M-RoPE in sections (a.mrope, ggml GGML_ROPE_TYPE_MROPE): the
//first s0 pairs t, the next s1 h, the next s2 w, the rest t (Qwen2-VL's fourth section is 0)
//  in: k; t, h, w — the token's positions; a — sections
// out: position
//------------------------------------------------------------
__device__ __forceinline__ int32_t imrope_pos(uint32_t k, int32_t t, int32_t h, int32_t w, const qml_tensor_rope_kv_t & a)
{
    const int32_t n = a.sections[0] + a.sections[1] + a.sections[2] + a.sections[3];
    const int32_t sec = n > 0 ? QML_CAST(int32_t, k) % n : QML_CAST(int32_t, k);
    if (a.mrope)
        return sec < a.sections[0] ? t : sec < a.sections[0] + a.sections[1] ? h : sec < a.sections[0] + a.sections[1] + a.sections[2] ? w : t;
    if (sec % 3 == 1 && sec < 3 * a.sections[1])
        return h;
    if (sec % 3 == 2 && sec < 3 * a.sections[2])
        return w;
    return t;
}

//------------------------------------------------------------
//Func : post_k
//one block per (token, head range): 8 warps, one head each, over the heads blockIdx.y * 8 + warp, then every
//gridDim.y * 8 further; lane l holds the dims l + 32 w and l + 32 w + d / 2 (w < NW = d / 64) of its head: RMS norm (Q, K
//with their weights; V without one when v_norm; the sums in the order of a tree over the 32 lanes of each w, then over
//the w), RoPE (Q, K; the token's cos and sin computed once per block), f16 to the attention input (Q) or the pool rows
//(K, V; kv_dtype QML_DTYPE_I8: the head's f16 values as uint8 codes and one f16 scale, the absmax over the warp's lanes).
//No barrier after the cos and sin table: a head's row stays in its warp
//  in: a (a.d = NW * 64)
// out: qh, pool
//------------------------------------------------------------
template <int NW>
__global__ void __launch_bounds__(256) post_k(const qml_tensor_rope_kv_t a)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t d = NW * 64, half_d = d / 2;
    const uint32_t t = blockIdx.x, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint32_t nh = a.hq + 2 * a.hkv, nc = a.v_is_k ? a.hq + a.hkv : nh;   // heads written, head rows in c per token
    const int32_t slot = a.tok[3 * t], prow = a.tok[3 * t + 1], ppos = a.tok[3 * t + 2];
    __shared__ float cs[256], sn[256], buf[8 * d];   // buf: a head row per warp
    float * hb = buf + QML_CAST(size_t, wi) * d;
    const bool thw = a.pos_hw && a.theta_scale_hw > 0.f;
    if (threadIdx.x < a.n_rot / 2)
        rope_table(threadIdx.x, QML_CAST(float, a.pos_hw && !thw ? imrope_pos(threadIdx.x, ppos, a.pos_hw[2 * t], a.pos_hw[2 * t + 1], a) : ppos), a, cs, sn);
    else if (thw && threadIdx.x < d / 2)
    {
        // RoPE THW: the h quarter's pairs, then the w quarter's (theta_scale_hw ^ k, no frequency factors or scale)
        const uint32_t half = (d - a.n_rot) / 4, e = threadIdx.x - a.n_rot / 2, q = e / half, k = e % half;
        const float theta = QML_CAST(float, a.pos_hw[2 * t + q]) * powf(a.theta_scale_hw, QML_CAST(float, k));
        cs[threadIdx.x] = cosf(theta), sn[threadIdx.x] = sinf(theta);
    }
    __syncthreads();
    for (uint32_t h = blockIdx.y * 8 + wi; h < nh; h += gridDim.y * 8)
    {
        const bool is_q = h < a.hq, is_k = !is_q && h < a.hq + a.hkv;
        // q_gate: the token's Q part is [hq][2][d] (query, then its output gate), K and V follow it
        const float * row = !a.q_gate ? a.c + (QML_CAST(size_t, t) * nc + (h < nc ? h : h - a.hkv)) * d
                                      : a.c + QML_CAST(size_t, t) * (nh + a.hq) * d + (is_q ? QML_CAST(size_t, h) * 2 * d : (QML_CAST(size_t, 2) * a.hq + (h - a.hq)) * d);
        float v0[NW], v1[NW];
#pragma unroll
        for (int w = 0; w < NW; w++)
            v0[w] = row[lane + 32 * w], v1[w] = row[lane + 32 * w + half_d];
        if (a.q_gate && is_q)
        {
            // the gate's values read before any of them is stored (the stores may alias row for the compiler: each load
            // would wait for the store before it)
            __half * gd = QML_PTR_CAST(__half *, a.gate) + (QML_CAST(size_t, t) * a.hq + h) * d;
            float g0[NW], g1[NW];
#pragma unroll
            for (int w = 0; w < NW; w++)
                g0[w] = row[d + lane + 32 * w], g1[w] = row[d + lane + 32 * w + half_d];
#pragma unroll
            for (int w = 0; w < NW; w++)
            {
                gd[lane + 32 * w] = __float2half_rn(g0[w]);
                gd[lane + 32 * w + half_d] = __float2half_rn(g1[w]);
            }
        }
        // RMS norm over the head (Q, K with a weight); with a second-half weight (RoPE THW) each half over itself: v0 holds the first
        // half, v1 the second
        const float * w_n = is_q ? a.q_norm : is_k ? a.k_norm : nullptr;
        const float * w_hw = is_q ? a.q_norm_hw : is_k ? a.k_norm_hw : nullptr;
        if (w_n && w_hw)
        {
            float r0 = 0.0f, r1 = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; w++)
            {
                float s0 = __fmul_rn(v0[w], v0[w]), s1 = __fmul_rn(v1[w], v1[w]);
                for (int o = 16; o > 0; o >>= 1)
                {
                    s0 += __shfl_xor_sync(0xffffffff, s0, o);
                    s1 += __shfl_xor_sync(0xffffffff, s1, o);
                }
                r0 += s0, r1 += s1;
            }
            const float sc0 = rsqrtf(r0 / QML_CAST(float, half_d) + a.eps), sc1 = rsqrtf(r1 / QML_CAST(float, half_d) + a.eps);
#pragma unroll
            for (int w = 0; w < NW; w++)
            {
                v0[w] = __fmul_rn(__fmul_rn(v0[w], sc0), w_n[lane + 32 * w]);
                v1[w] = __fmul_rn(__fmul_rn(v1[w], sc1), w_hw[lane + 32 * w]);
            }
        }
        else if (w_n || (a.v_norm && !is_q && !is_k))
        {
            float r[8];
#pragma unroll
            for (int w = 0; w < 8; w++)
            {
                r[w] = 0.0f;
                if (w < NW)
                {
                    float s = __fmaf_rn(v0[w], v0[w], __fmul_rn(v1[w], v1[w]));
                    for (int o = 16; o > 0; o >>= 1)
                        s += __shfl_xor_sync(0xffffffff, s, o);
                    r[w] = s;
                }
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1)
            {
                float n[8];
#pragma unroll
                for (int x = 0; x < 8; x++)
                    n[x] = r[x] + r[x ^ o];
#pragma unroll
                for (int x = 0; x < 8; x++)
                    r[x] = n[x];
            }
            const float scale = rsqrtf(r[0] / QML_CAST(float, d) + a.eps);
#pragma unroll
            for (int w = 0; w < NW; w++)
                if (w_n)
                {
                    v0[w] = __fmul_rn(__fmul_rn(v0[w], scale), w_n[lane + 32 * w]);
                    v1[w] = __fmul_rn(__fmul_rn(v1[w], scale), w_n[lane + 32 * w + half_d]);
                }
                else
                {
                    v0[w] = __fmul_rn(v0[w], scale);
                    v1[w] = __fmul_rn(v1[w], scale);
                }
        }
        // RoPE: NEOX rotates the pairs (k, k + n_rot / 2), the other mode (2 k, 2 k + 1); dims past n_rot stay. Each
        // lane writes its dims from the warp's row
        if (is_q || is_k)
        {
#pragma unroll
            for (int w = 0; w < NW; w++)
                hb[lane + 32 * w] = v0[w], hb[lane + 32 * w + half_d] = v1[w];
            __syncwarp();
#pragma unroll
            for (int w = 0; w < NW; w++)
            {
                v0[w] = rope_dim(hb, lane + 32 * w, cs, sn, a);
                v1[w] = rope_dim(hb, lane + 32 * w + half_d, cs, sn, a);
            }
            __syncwarp();   // hb is used again by the next head
        }
        __half * dst;
        if (is_q)
            dst = QML_PTR_CAST(__half *, a.qh) + (QML_CAST(size_t, t) * a.hq + h) * d;
        else
        {
            const uint64_t r = a.ring ? QML_CAST(uint64_t, QML_CAST(uint32_t, prow)) % a.ring : QML_CAST(uint64_t, prow);   // sliding-window ring: row mod ring
            uint8_t * pb = QML_PTR_CAST(uint8_t *, !is_k && a.v_pool ? a.v_pool : a.pool);
            const uint64_t at = a.blk && !a.ring ? (QML_CAST(uint64_t, a.blk[QML_CAST(uint64_t, slot) * a.blk_per_slot + r / 256]) + r % 256) * a.bpt
                                                 : QML_CAST(uint64_t, slot) * a.span + r * a.bpt;   // identity blocks: the slot's block table
            if (a.kv_dtype == QML_DTYPE_I8)
            {
                // codes and scale of the head (qml_tensor_rope_kv_t.kv_dtype): the values as f16 would hold them, scale = absmax /
                // 127 as f16, code = round(value / scale) + 128; a head of zeros (or a scale f16 does not hold) is codes 128, scale 0
                const uint32_t hk = h - a.hq - (is_k ? 0 : a.hkv);
                uint8_t * cd = pb + at + (is_k ? a.k_off : a.v_off) + QML_CAST(size_t, hk) * d;
                __half * sp = QML_PTR_CAST(__half *, pb + at + a.v_off + QML_CAST(size_t, a.hkv) * d + (is_k ? 0 : 16)) + hk;   // the scales' block
                float am = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; w++)
                {
                    v0[w] = __half2float(__float2half_rn(v0[w])), v1[w] = __half2float(__float2half_rn(v1[w]));
                    am = fmaxf(am, fmaxf(fabsf(v0[w]), fabsf(v1[w])));
                }
                for (int o = 16; o > 0; o >>= 1)
                    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
                const __half sh = __float2half_rn(am / 127.0f);
                const float sc = __half2float(sh);
                const bool ok = sc > 0.0f && !isinf(sc);
#pragma unroll
                for (int w = 0; w < NW; w++)
                {
                    cd[lane + 32 * w] = QML_CAST(uint8_t, ok ? QML_CAST(int, fminf(fmaxf(rintf(v0[w] / sc), -127.0f), 127.0f)) + 128 : 128);
                    cd[lane + 32 * w + half_d] = QML_CAST(uint8_t, ok ? QML_CAST(int, fminf(fmaxf(rintf(v1[w] / sc), -127.0f), 127.0f)) + 128 : 128);
                }
                if (lane == 0)
                    *sp = ok ? sh : __float2half_rn(0.0f);
                continue;
            }
            dst = QML_PTR_CAST(__half *, pb + at + (is_k ? a.k_off : a.v_off)) + QML_CAST(size_t, h - a.hq - (is_k ? 0 : a.hkv)) * d;
        }
#pragma unroll
        for (int w = 0; w < NW; w++)
        {
            dst[lane + 32 * w] = __float2half_rn(v0[w]);
            dst[lane + 32 * w + half_d] = __float2half_rn(v1[w]);
        }
    }
}

//------------------------------------------------------------
//Func : shift_k
//one block (n_rot / 2 threads) per (row, head): the pair of thread k turned by delta positions
//  in: a
// out: a.k rows
//------------------------------------------------------------
__global__ void shift_k(const qml_tensor_rope_shift_t a)
{
    const uint32_t r = blockIdx.x, h = blockIdx.y, k = threadIdx.x;
    __half * row = QML_PTR_CAST(__half *, QML_PTR_CAST(char *, a.k) + QML_CAST(uint64_t, r) * a.row_stride) + QML_CAST(size_t, h) * a.d;
    const uint32_t p0 = a.neox ? k : 2 * k, p1 = a.neox ? k + a.n_rot / 2 : 2 * k + 1;
    float theta = QML_CAST(float, a.delta) * powf(a.theta_scale, QML_CAST(float, k));
    if (a.freq_factors)
        theta /= a.freq_factors[k];
    theta *= a.freq_scale;
    const float cs = cosf(theta), sn = sinf(theta), x0 = __half2float(row[p0]), x1 = __half2float(row[p1]);
    row[p0] = __float2half_rn(x0 * cs - x1 * sn);
    row[p1] = __float2half_rn(x0 * sn + x1 * cs);
}

//------------------------------------------------------------
//Func : shift_i8_k
//shift_k for rows of codes and scales (qml_tensor_rope_shift_t.kv_dtype QML_DTYPE_I8): one block of d / 2 threads per (row,
//head); thread j holds a rotated pair (j < n_rot / 2) or two of the dims past n_rot: the values from the codes and the
//head's scale, the pair turned, each value as f16 would hold it, the head's new absmax over the block, the new scale and codes
//  in: a (d a multiple of 64, at most 512; hkv at most 8)
// out: a.k rows
//------------------------------------------------------------
__global__ void __launch_bounds__(256) shift_i8_k(const qml_tensor_rope_shift_t a)
{
    const uint32_t r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, np = a.n_rot / 2;
    uint8_t * part = QML_PTR_CAST(uint8_t *, a.k) + QML_CAST(uint64_t, r) * a.row_stride, * cd = part + QML_CAST(size_t, h) * a.d;
    __half * sp = QML_PTR_CAST(__half *, part + QML_CAST(size_t, 2) * a.hkv * a.d) + h;   // the K scales, behind the V codes
    __shared__ float wm[8];
    const float s0 = __half2float(*sp);
    const bool rot = j < np;
    const uint32_t p0 = rot ? (a.neox ? j : 2 * j) : a.n_rot + 2 * (j - np), p1 = rot ? (a.neox ? j + np : 2 * j + 1) : p0 + 1;
    float x0 = QML_CAST(float, QML_CAST(int, cd[p0]) - 128) * s0, x1 = QML_CAST(float, QML_CAST(int, cd[p1]) - 128) * s0;
    if (rot)
    {
        float theta = QML_CAST(float, a.delta) * powf(a.theta_scale, QML_CAST(float, j));
        if (a.freq_factors)
            theta /= a.freq_factors[j];
        theta *= a.freq_scale;
        const float cs = cosf(theta), sn = sinf(theta), y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
        x0 = y0, x1 = y1;
    }
    x0 = __half2float(__float2half_rn(x0)), x1 = __half2float(__float2half_rn(x1));
    float am = fmaxf(fabsf(x0), fabsf(x1));
    for (int o = 16; o > 0; o >>= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
    if ((j & 31) == 0)
        wm[j >> 5] = am;
    __syncthreads();                                            // every thread has read the old scale and its codes
    am = 0.0f;
    for (uint32_t w = 0; w < blockDim.x / 32; w++)
        am = fmaxf(am, wm[w]);
    const __half sh = __float2half_rn(am / 127.0f);
    const float sc = __half2float(sh);
    const bool ok = sc > 0.0f && !isinf(sc);
    cd[p0] = QML_CAST(uint8_t, ok ? QML_CAST(int, fminf(fmaxf(rintf(x0 / sc), -127.0f), 127.0f)) + 128 : 128);
    cd[p1] = QML_CAST(uint8_t, ok ? QML_CAST(int, fminf(fmaxf(rintf(x1 / sc), -127.0f), 127.0f)) + 128 : 128);
    if (j == 0)
        *sp = ok ? sh : __float2half_rn(0.0f);
}

//------------------------------------------------------------
//Func : kv_f16_k
//one block per row of out: the K and V values of a pool row of codes and scales as f16 (value = (code - 128) scale)
//  in: a
// out: out rows (K [hkv][d], then V [hkv][d])
//------------------------------------------------------------
__global__ void __launch_bounds__(256) kv_f16_k(const qml_tensor_kv_f16_t a)
{
    const uint32_t b = blockIdx.x / 256, r = blockIdx.x % 256;
    const uint32_t slot = a.tab[3 * b], kb = a.tab[3 * b + 1], rows = a.tab[3 * b + 2];
    if (r >= rows)
        return;
    const uint64_t at = a.blk ? (QML_CAST(uint64_t, a.blk[QML_CAST(uint64_t, slot) * a.blk_per_slot + kb]) + r) * a.bpt
                              : QML_CAST(uint64_t, slot) * a.span + (QML_CAST(uint64_t, kb) * 256 + r) * a.bpt;
    const uint8_t * row = QML_PTR_CAST(const uint8_t *, a.pool) + at;
    __half * out = QML_PTR_CAST(__half *, a.out) + QML_CAST(uint64_t, blockIdx.x) * 2 * a.hkv * a.d;
    const uint32_t n = a.hkv * a.d;
    for (uint32_t e = threadIdx.x; e < 2 * n; e += blockDim.x)
    {
        const bool v = e >= n;
        const uint32_t i = v ? e - n : e;
        const uint8_t * part = row + (v ? a.v_off : a.k_off);
        const float sc = __half2float((QML_PTR_CAST(const __half *, row + a.v_off + n + (v ? 16 : 0)))[i / a.d]);
        out[e] = __float2half_rn(QML_CAST(float, QML_CAST(int, part[i]) - 128) * sc);
    }
}

//------------------------------------------------------------
//Func : mla_pair
//the rotated pair k of a rope part (the arithmetic of rope_dim)
//  in: x — the rope part; k; neox; n_rot; cs, sn — the token's cos and sin; p0, p1, r0, r1 (out) — the pair's dims and values
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mla_pair(const float * x, uint32_t k, int neox, uint32_t n_rot, const float * cs, const float * sn, uint32_t & p0,
                                         uint32_t & p1, float & r0, float & r1)
{
    p0 = neox ? k : 2 * k, p1 = neox ? k + n_rot / 2 : 2 * k + 1;
    r0 = __fmaf_rn(x[p0], cs[k], -__fmul_rn(x[p1], sn[k]));
    r1 = __fmaf_rn(x[p0], sn[k], __fmul_rn(x[p1], cs[k]));
}

//------------------------------------------------------------
//Func : mla_post_k
//block (token, part of the heads): the RoPE table; part 0 the latent's RMS norm (block sum) and the K row latent | rope part
//to the pool; each head of the part its absorbed Q | rope part to qh
//  in: a
// out: qh, pool
//------------------------------------------------------------
__global__ void mla_post_k(const qml_tensor_mla_post_t a)
{
    qml_tensor_griddep_wait();
    const uint32_t t = blockIdx.x, tid = threadIdx.x, nh = a.n_rot / 2, lat = a.lat, w = lat + a.n_rot;
    const int32_t slot = a.tok[3 * t], prow = a.tok[3 * t + 1], ppos = a.tok[3 * t + 2];
    const uint32_t h0 = a.hq * blockIdx.y / gridDim.y, h1 = a.hq * (blockIdx.y + 1) / gridDim.y;
    __shared__ float cs[128], sn[128], red[32];
    if (tid < nh)
    {
        float theta = QML_CAST(float, ppos) * powf(a.theta_scale, QML_CAST(float, tid));
        if (a.freq_factors)
            theta /= a.freq_factors[tid];
        theta *= a.freq_scale;
        float c = cosf(theta), sv = sinf(theta);
        if (a.mscale > 0.f && a.mscale != 1.f)
            c *= a.mscale, sv *= a.mscale;
        cs[tid] = c, sn[tid] = sv;
    }
    if (blockIdx.y == 0)
    {
        const float * kv = a.kv + QML_CAST(size_t, t) * a.kv_rs;
        float s = 0.f;
        for (uint32_t j = tid; j < lat; j += blockDim.x)
            s = __fmaf_rn(kv[j], kv[j], s);
        for (int o = 16; o > 0; o >>= 1)
            s += __shfl_xor_sync(0xffffffff, s, o);
        if ((tid & 31) == 0)
            red[tid >> 5] = s;
        __syncthreads();
        if (tid < 32)
        {
            float r = tid < blockDim.x / 32 ? red[tid] : 0.f;
            for (int o = 16; o > 0; o >>= 1)
                r += __shfl_xor_sync(0xffffffff, r, o);
            if (tid == 0)
                red[0] = r;
        }
        __syncthreads();
        const float scale = rsqrtf(red[0] / QML_CAST(float, lat) + a.eps);
        const uint64_t r = QML_CAST(uint64_t, QML_CAST(uint32_t, prow));
        const uint64_t at = a.blk ? (QML_CAST(uint64_t, a.blk[QML_CAST(uint64_t, slot) * a.blk_per_slot + r / 256]) + r % 256) * a.bpt : QML_CAST(uint64_t, slot) * a.span + r * a.bpt;
        __half * kr = QML_PTR_CAST(__half *, QML_PTR_CAST(uint8_t *, a.pool) + at + a.k_off);
        for (uint32_t j = tid; j < lat; j += blockDim.x)
            kr[j] = __float2half_rn(__fmul_rn(__fmul_rn(kv[j], scale), a.kv_norm[j]));
        if (tid < nh)
        {
            uint32_t p0, p1;
            float r0, r1;
            mla_pair(kv + lat, tid, a.neox, a.n_rot, cs, sn, p0, p1, r0, r1);
            kr[lat + p0] = __float2half_rn(r0);
            kr[lat + p1] = __float2half_rn(r1);
        }
    }
    else
        __syncthreads();                                       // cs, sn
    const uint32_t per = lat + nh;                             // per head: lat copies, then nh pairs
    for (uint32_t e = h0 * per + tid; e < h1 * per; e += blockDim.x)
    {
        const uint32_t h = e / per, j = e % per;
        __half * dst = QML_PTR_CAST(__half *, a.qh) + (QML_CAST(size_t, t) * a.hq + h) * w;
        if (j < lat)
            dst[j] = __float2half_rn(a.qa[QML_CAST(size_t, t) * a.qa_rs + QML_CAST(size_t, h) * lat + j]);
        else
        {
            uint32_t p0, p1;
            float r0, r1;
            mla_pair(a.q + QML_CAST(size_t, t) * a.q_rs + QML_CAST(size_t, h) * a.q_hs + a.q_pe, j - lat, a.neox, a.n_rot, cs, sn, p0, p1, r0, r1);
            dst[lat + p0] = __float2half_rn(r0);
            dst[lat + p1] = __float2half_rn(r1);
        }
    }
}

//------------------------------------------------------------
//Func : is_cc80
// out: true when the current device is of compute capability 8.0 (A100)
//------------------------------------------------------------
bool is_cc80()
{
    return qml_tensor_per_device<uint32_t>([] {
               int dev = 0, major = 0, minor = 0;
               if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                   cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
                   return cudaGetLastError(), 0u;
               return major == 8 && minor == 0 ? 1u : 0u;
           }) != 0;
}

} // namespace

//------------------------------------------------------------
//Func : qml_tensor_rope_kv
//blocks of 256 threads (8 heads at a time); short passes spread a token's heads over blocks, long passes take all heads
//of a token in one block (its cos and sin once)
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_rope_kv(const qml_tensor_rope_kv_t * p, cudaStream_t st)
{
    if (!p || !p->c || !p->tok || !p->qh || !p->pool || !p->T || !p->hq || p->d % 64 || p->d > 512 || !p->n_rot || p->n_rot % 2 ||
        p->n_rot > p->d || (p->q_gate && !p->gate) || (p->q_gate && p->v_is_k) || (p->q_norm_hw && !p->q_norm) || (p->k_norm_hw && !p->k_norm) ||
        (p->theta_scale_hw > 0.f && ((p->d - p->n_rot) % 4 || !p->neox)) ||
        (p->kv_dtype == QML_DTYPE_I8 && (p->ring || p->v_pool || p->hkv > 8)))
        return QML_TENSOR_E_ARG;
    const dim3 grid(p->T, p->T >= k_rope_all_heads_rows ? 1 : (p->hq + 2 * p->hkv + 7) / 8);
    switch (p->d)
    {
        case 64: qml_tensor_launch(post_k<1>, grid, dim3(256), 0, st, *p); break;
        case 128: qml_tensor_launch(post_k<2>, grid, dim3(256), 0, st, *p); break;
        case 256: qml_tensor_launch(post_k<4>, grid, dim3(256), 0, st, *p); break;
        case 512: qml_tensor_launch(post_k<8>, grid, dim3(256), 0, st, *p); break;
        default: return QML_TENSOR_E_ARG;
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_rope_shift
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_rope_shift(const qml_tensor_rope_shift_t * p, cudaStream_t st)
{
    if (!p || !p->k || !p->hkv || !p->n_rot || p->n_rot % 2 || p->n_rot > p->d || p->n_rot / 2 > 1024)
        return QML_TENSOR_E_ARG;
    if (!p->n_rows || !p->delta)
        return QML_TENSOR_OK;
    if (p->kv_dtype == QML_DTYPE_I8)
    {
        if (p->d % 64 || p->d > 512 || p->hkv > 8)
            return QML_TENSOR_E_ARG;
        shift_i8_k<<<dim3(p->n_rows, p->hkv), p->d / 2, 0, st>>>(*p);
    }
    else
        shift_k<<<dim3(p->n_rows, p->hkv), p->n_rot / 2, 0, st>>>(*p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_kv_f16
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_kv_f16(const qml_tensor_kv_f16_t * p, cudaStream_t st)
{
    if (!p || !p->pool || !p->out || !p->tab || !p->hkv || p->hkv > 8 || !p->d || !p->bpt || (p->blk && !p->blk_per_slot))
        return QML_TENSOR_E_ARG;
    if (!p->n)
        return QML_TENSOR_OK;
    kv_f16_k<<<p->n * 256, 256, 0, st>>>(*p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_mla_post
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_mla_post(const qml_tensor_mla_post_t * p, cudaStream_t st)
{
    if (!p || !p->q || !p->qa || !p->kv || !p->kv_norm || !p->tok || !p->qh || !p->pool || !p->T || !p->hq || !p->lat || p->lat % 8 || !p->n_rot ||
        p->n_rot % 2 || p->n_rot > 256 || p->q_pe + p->n_rot > p->q_hs || (p->blk && !p->blk_per_slot))
        return QML_TENSOR_E_ARG;
    // compute capability 8.0: short passes spread a token's heads over blocks, one each (A100 PCIe, GLM-4.7-Flash, 20 heads,
    // one token: 19.4 -> 5.7 us a layer, the same bits)
    const uint32_t parts = is_cc80() && p->T < k_rope_all_heads_rows ? p->hq : 1;
    qml_tensor_launch(mla_post_k, dim3(p->T, parts), dim3(256), 0, st, *p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

namespace
{
//------------------------------------------------------------
//Func : mla_expand_k
//one thread per output value of qml_tensor_mla_expand (per head value of D)
//  in: p — the call
// out: none
//------------------------------------------------------------
__global__ void mla_expand_k(const qml_tensor_mla_expand_t p, uint64_t total)
{
    const uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total)
        return;
    const uint64_t c = e % p.D, ih = e / p.D, h = ih % p.hq, i = ih / p.hq;
    const __half * row = QML_PTR_CAST(const __half *, QML_PTR_CAST(const char *, p.rows) + i * p.rows_rs);
    float k;
    if (c < p.nope)
        k = p.a[i * p.a_rs + h * p.a_hs + c];
    else if (c < p.nope + p.n_rot)
        k = __half2float(p.kind == QML_TENSOR_MLA_EXPAND_KV ? row[p.lat + (c - p.nope)] : row[h * (p.lat + p.n_rot) + p.lat + (c - p.nope)]);
    else
        k = 0.f;
    QML_PTR_CAST(__half *, p.out)[e] = __float2half(k);
    if (p.kind == QML_TENSOR_MLA_EXPAND_KV)
        QML_PTR_CAST(__half *, p.out2)[e] = __float2half(c < p.dv ? p.b[i * p.b_rs + h * p.b_hs + c] : 0.f);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_mla_expand
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_mla_expand(const qml_tensor_mla_expand_t * p, cudaStream_t st)
{
    if (!p || !p->n || !p->hq || !p->lat || !p->rows || !p->out || p->kind < QML_TENSOR_MLA_EXPAND_KV || p->kind > QML_TENSOR_MLA_EXPAND_Q ||
        (!p->a || !p->D || p->nope + p->n_rot > p->D || (p->kind == QML_TENSOR_MLA_EXPAND_KV && (!p->b || !p->out2 || !p->dv || p->dv > p->D))))
        return QML_TENSOR_E_ARG;
    const uint64_t total = QML_CAST(uint64_t, p->n) * p->hq * p->D;
    mla_expand_k<<<QML_CAST(uint32_t, (total + 255) / 256), 256, 0, st>>>(*p, total);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
