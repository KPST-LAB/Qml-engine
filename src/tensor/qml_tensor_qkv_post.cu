// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_qkv_post.cu — QKV post-processing in one kernel.
//
// One warp per (token, head row) of Q, K or V: read the projection row once (fp32), RMS norm with the head's weight
// (Q, K), NEOX partial RoPE on the first n_rot dims (Q, K), attn_scale (Q), then write once: Q as f16 [token][HQ][D],
// K and V as f16 into the KV pool at the sequence's own slot and position rows, in the layout sessions are stored in.
// The math is the ggml path's, in its order: x * rsqrt(mean(x^2) + eps), then * w; theta = freq_scale * pos *
// base^(-2i / n_rot) computed as pos * powf(theta_scale, i); x0' = x0 cos - x1 sin, x1' = x0 sin + x1 cos.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

namespace
{
constexpr int MAXS = 128;     // sequences per launch (more run in groups)
constexpr int WPB = 8;        // warps per block

//------------------------------------------------------------
//Type : ptab_t — checked sequences of a launch with their first positions, passed by value
//------------------------------------------------------------
struct ptab_t
{
    uint32_t n;
    uint32_t tok[MAXS], slot[MAXS], pos0[MAXS];
    uint32_t cum[MAXS + 1];      // tokens before each sequence (over the launch)
};

//------------------------------------------------------------
//Func : qkv_post_k
//one warp per (token, Q / K / V head row)
//  in: p — call; tab — sequences; theta_scale — base^(-2 / n_rot)
// out: none
//------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(WPB * 32) qkv_post_k(const qml_tensor_qkv_t p, const ptab_t tab, float theta_scale)
{
    constexpr int M = D / 32;
    __shared__ float row[WPB][D];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint32_t R = p.HQ + 2 * p.HKV;
    const uint64_t w = QML_CAST(uint64_t, blockIdx.x) * WPB + wi;
    if (w >= QML_CAST(uint64_t, tab.cum[tab.n]) * R)
        return;
    const uint32_t j = QML_CAST(uint32_t, w / R), r = QML_CAST(uint32_t, w % R);
    uint32_t lo = 0, hi = tab.n - 1;
    while (lo < hi)
    {
        const uint32_t mid = (lo + hi + 1) / 2;
        if (tab.cum[mid] <= j)
            lo = mid;
        else
            hi = mid - 1;
    }
    const uint32_t i = j - tab.cum[lo], tok = tab.tok[lo] + i, pos = tab.pos0[lo] + i;
    const float * src;
    const float * nw = nullptr;
    bool norm = false, rot = false;
    float scale = 1.0f;
    __half * dst;
    if (r < p.HQ)
    {
        src = p.q + QML_CAST(uint64_t, tok) * p.q_ts + QML_CAST(uint64_t, r) * (p.q_gate ? 2 * D : D);
        nw = p.q_norm;
        norm = nw != nullptr;
        rot = true;
        scale = p.attn_scale;
        dst = QML_PTR_CAST(__half *, p.q_out) + (QML_CAST(uint64_t, tok) * p.HQ + r) * D;
    }
    else if (r < p.HQ + p.HKV)
    {
        const uint32_t h = r - p.HQ;
        src = p.k + QML_CAST(uint64_t, tok) * p.k_ts + QML_CAST(uint64_t, h) * D;
        nw = p.k_norm;
        norm = nw != nullptr;
        rot = true;
        dst = QML_PTR_CAST(__half *, QML_PTR_CAST(char *, p.pool) + tab.slot[lo] * p.span + QML_CAST(uint64_t, pos) * p.bpt + p.k_off) + QML_CAST(uint64_t, h) * D;
    }
    else
    {
        const uint32_t h = r - p.HQ - p.HKV;
        src = p.v + QML_CAST(uint64_t, tok) * p.v_ts + QML_CAST(uint64_t, h) * D;
        norm = p.v_norm != 0;
        dst = QML_PTR_CAST(__half *, QML_PTR_CAST(char *, p.pool) + tab.slot[lo] * p.span + QML_CAST(uint64_t, pos) * p.bpt + p.v_off) + QML_CAST(uint64_t, h) * D;
    }
    float x[M];
    for (int m = 0; m < M; m++)
        x[m] = src[lane + 32 * m];
    if (norm)
    {
        float ss = 0.f;
        for (int m = 0; m < M; m++)
            ss += x[m] * x[m];
        const float sc = rsqrtf(warp_sum(ss) / QML_CAST(float, D) + p.eps);
        for (int m = 0; m < M; m++)
        {
            x[m] = x[m] * sc;
            if (nw)
                x[m] = x[m] * nw[lane + 32 * m];
        }
    }
    if (rot)
    {
        for (int m = 0; m < M; m++)
            row[wi][lane + 32 * m] = x[m];
        __syncwarp();
        const int half = QML_CAST(int, p.n_rot) / 2;
        for (int m = 0; m < M; m++)
        {
            const int e = lane + 32 * m;
            if (e >= QML_CAST(int, p.n_rot))
                continue;
            const int ip = e < half ? e : e - half;
            const float theta = p.rope_freq_scale * (QML_CAST(float, pos) * powf(theta_scale, QML_CAST(float, ip)));
            const float c = cosf(theta), sn = sinf(theta);
            const float x0 = row[wi][ip], x1 = row[wi][ip + half];
            x[m] = e < half ? x0 * c - x1 * sn : x0 * sn + x1 * c;
        }
    }
    for (int m = 0; m < M; m++)
        dst[lane + 32 * m] = __float2half_rn(x[m] * scale);
}

//------------------------------------------------------------
//Func : qkv_ok
//  in: p; seqs, n_seqs
// out: true when the call may run (dims, alignment, every write inside the pool and the sequence's own slot rows)
//------------------------------------------------------------
bool qkv_ok(const qml_tensor_qkv_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!p || !p->q || !p->k || !p->v || !p->q_out || !p->pool || !seqs || n_seqs == 0 || n_seqs > p->n_slots)
        return false;
    if (p->D != 64 && p->D != 128 && p->D != 256 && p->D != 512)
        return false;
    if (p->HQ == 0 || p->HKV == 0 || p->n_rot == 0 || p->n_rot % 2 || p->n_rot > p->D)
        return false;
    if (p->q_ts < QML_CAST(uint64_t, p->HQ) * p->D * (p->q_gate ? 2 : 1) || p->k_ts < QML_CAST(uint64_t, p->HKV) * p->D || p->v_ts < QML_CAST(uint64_t, p->HKV) * p->D)
        return false;
    const uint64_t kv = QML_CAST(uint64_t, p->HKV) * p->D * 2;          // bytes of one layer's K (or V) in a token row
    if (p->bpt == 0 || p->span < p->bpt || p->k_off + kv > p->bpt || p->v_off + kv > p->bpt || p->k_off % 2 || p->v_off % 2 ||
        (p->k_off < p->v_off + kv && p->v_off < p->k_off + kv) || p->bpt % 2 || p->span % 2)
        return false;
    if (QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes)
        return false;
    const uint64_t rows = p->span / p->bpt;
    std::vector<std::pair<uint64_t, uint64_t>> r(n_seqs);
    std::vector<uint32_t> slots(n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const uint64_t b = seqs[s].tok_offset, e = b + seqs[s].n_tokens;
        if (seqs[s].n_tokens == 0 || e > p->n_all || seqs[s].slot >= p->n_slots || QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens > rows)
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
//Func : qml_tensor_qkv_post
//  in: p; seqs, n_seqs; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_qkv_post(const qml_tensor_qkv_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    if (!qkv_ok(p, seqs, n_seqs))
        return QML_TENSOR_E_ARG;
    const float theta_scale = powf(p->rope_base, -2.0f / QML_CAST(float, p->n_rot));
    for (uint32_t s0 = 0; s0 < n_seqs; s0 += MAXS)
    {
        const uint32_t n = std::min<uint32_t>(MAXS, n_seqs - s0);
        ptab_t tab{};
        tab.n = n;
        for (uint32_t s = 0; s < n; s++)
        {
            tab.tok[s] = seqs[s0 + s].tok_offset;
            tab.slot[s] = seqs[s0 + s].slot;
            tab.pos0[s] = seqs[s0 + s].pos0;
            tab.cum[s + 1] = tab.cum[s] + seqs[s0 + s].n_tokens;
        }
        const uint64_t warps = QML_CAST(uint64_t, tab.cum[n]) * (p->HQ + 2 * p->HKV);
        const unsigned blocks = QML_CAST(unsigned, (warps + WPB - 1) / WPB);
        switch (p->D)
        {
            case 64: qkv_post_k<64><<<blocks, WPB * 32, 0, st>>>(*p, tab, theta_scale); break;
            case 128: qkv_post_k<128><<<blocks, WPB * 32, 0, st>>>(*p, tab, theta_scale); break;
            case 256: qkv_post_k<256><<<blocks, WPB * 32, 0, st>>>(*p, tab, theta_scale); break;
            default: qkv_post_k<512><<<blocks, WPB * 32, 0, st>>>(*p, tab, theta_scale); break;
        }
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}
