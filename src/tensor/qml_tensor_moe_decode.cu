// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_moe_decode.cu — the mixture-of-experts block of a decode step, on the
// GGUF expert blocks as loaded, in three kernels:
//   1. router_k: one block per expert: its router row times every token's row in fp32 (with the block's own RMS norm of
//      the rows when norm_w is set; block 0 keeps each token's normed row as int8 codes per 32-value group)
//      The block that finishes last routes every token — gating (softmax, softmax over the selected, sigmoid), top-k
//      (ties: the lower expert), weights normalized and scaled, as llama.cpp build_moe_ffn
//   2. gateup_k: one block per (token, selected expert, 32 rows), a warp per row: both sums on the int8 codes of the
//      normed row and SwiGLU; the block's 32 activations become one int8 group (mixed precision)
//   3. down_k: one block per (token, 2 output rows), a warp per selected expert (k = warp, warp + 4, ...): the down rows on the
//      int8 activations, then h += w_0 y_0 + w_1 y_1 + ... in that order
// Every sum has an order set by the shapes alone (lane / thread slices, butterflies, warps in order): a token's bits do
// not depend on the other tokens of the step. The expert ids stay on the device, so
// the block can be captured in a CUDA graph.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "device/qml_device.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_math.h"
#include "tensor/qml_tensor_decode.cuh"
#include "tensor/qml_tensor_act.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <algorithm>

namespace
{
constexpr int k_threads = 128;
constexpr int k_warps = k_threads / 32;
constexpr uint32_t k_lst_seg = 8;   // segments of the pairs in expert_lists
constexpr int k_rt = 8;            // router_k: tokens whose router sums a block makes together
constexpr uint32_t k_max_k = 32;           // selected experts per token (8 or fewer: the expert lists and down_k instances for 8)
constexpr uint32_t k_pairs_long = 16384;   // (token, k) pairs a long call's lists hold (8,192)
constexpr uint32_t k_max_expert = 512;
constexpr uint32_t k_max_s_long = 2048;    // tokens of a call with the caller's logits on the grouped matmuls (1,024)
constexpr int k_grp_rows = 64;             // pairs of one group of the grouped matmuls (qml_device_i8_group_t.max_rows)
constexpr int k_lists_long = 1024;         // lists_k threads for long calls

__device__ __forceinline__ float warp_max(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

//------------------------------------------------------------
//Func : load8
//  in: x — 8 fp32 at a 32-byte aligned address; v (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void load8(const float * x, float * v)
{
    const float4 a = __ldg(QML_PTR_CAST(const float4 *, x)), b = __ldg(QML_PTR_CAST(const float4 *, x) + 1);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

//------------------------------------------------------------
//Func : ordered_sum
//  in: v — this lane's value; n — lanes summed (<= 32)
// out: v of lane 0 + v of lane 1 + ... + v of lane n - 1, added in that order (every lane)
//------------------------------------------------------------
__device__ __forceinline__ float ordered_sum(float v, uint32_t n)
{
    float s = 0.0f;
#pragma unroll 1
    for (uint32_t k = 0; k < n; k++)
        s = __fadd_rn(s, __shfl_sync(0xffffffffu, v, QML_CAST(int, k)));
    return s;
}

//------------------------------------------------------------
//Func : route_token
//one warp: gating, top-k and weights of one token from its logits (llama.cpp build_moe_ffn order), lane k writing the k-th
//  in: NP — experts per lane (n_expert <= 32 NP); p (top_k <= 32); l — the token's logits [n_expert]; ids, wts (out) — [top_k];
//      lane
// out: none
//------------------------------------------------------------
template <int NP> __device__ void route_token(const qml_tensor_moe_dec_t & p, const float * l, int32_t * ids, float * wts, int lane)
{
    constexpr uint32_t per = NP;
    const uint32_t np = (p.n_expert + 31) / 32;
    float pr[per], sel[per];
    float mx = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < per; i++)
    {
        const uint32_t e = lane + 32 * i;
        pr[i] = i < np && e < p.n_expert ? __ldcg(l + e) : -INFINITY;
        mx = fmaxf(mx, pr[i]);
    }
    const bool logit_bias = p.gating == QML_TENSOR_MOE_SIGMOID_LOGIT;   // Mistral 5: the choice by logit + bias
#pragma unroll
    for (uint32_t i = 0; i < per && logit_bias; i++)
    {
        const uint32_t e = lane + 32 * i;
        sel[i] = i < np && e < p.n_expert ? (p.sel_bias ? __fadd_rn(pr[i], p.sel_bias[e]) : pr[i]) : -INFINITY;
    }
    if (p.gating == QML_TENSOR_MOE_SOFTMAX)
    {
        mx = warp_max(mx);
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < per; i++)
        {
            pr[i] = i < np && lane + 32 * i < p.n_expert ? expf(__fsub_rn(pr[i], mx)) : 0.0f;
            sum = __fadd_rn(sum, pr[i]);
        }
        sum = warp_sum(sum);
#pragma unroll
        for (uint32_t i = 0; i < per; i++)
            pr[i] = __fdiv_rn(pr[i], sum);
    }
    else if (p.gating == QML_TENSOR_MOE_SIGMOID || logit_bias)
    {
#pragma unroll
        for (uint32_t i = 0; i < per; i++)
            pr[i] = i < np && lane + 32 * i < p.n_expert ? __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-pr[i]))) : -INFINITY;
    }
#pragma unroll
    for (uint32_t i = 0; i < per && !logit_bias; i++)
    {
        const uint32_t e = lane + 32 * i;
        sel[i] = i < np && e < p.n_expert ? (p.sel_bias ? __fadd_rn(pr[i], p.sel_bias[e]) : pr[i]) : -INFINITY;
    }
    if (p.n_expert_groups > 1)
    {
        // group-limited routing (llama.cpp build_moe_ffn): each group's score is the sum of its two largest choice scores
        // (largest first); the n_group_used best groups (ties: the lower group) keep their experts, the others leave the choice
        const uint32_t G = p.n_expert_groups, per_g = p.n_expert / G;
        float gs = -INFINITY;                                   // lane g: group g's score
#pragma unroll 1
        for (uint32_t g = 0; g < G; g++)
        {
            float a = -INFINITY, b = -INFINITY;                 // this lane's two largest of group g
#pragma unroll
            for (uint32_t i = 0; i < per; i++)
            {
                const uint32_t e = lane + 32 * i;
                if (i < np && e < p.n_expert && e / per_g == g)
                {
                    if (sel[i] > a)
                        b = a, a = sel[i];
                    else if (sel[i] > b)
                        b = sel[i];
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                const float oa = __shfl_xor_sync(0xffffffffu, a, o), ob = __shfl_xor_sync(0xffffffffu, b, o);
                const float hi = fmaxf(a, oa), lo = fmaxf(fminf(a, oa), fmaxf(b, ob));
                a = hi, b = lo;
            }
            if (QML_CAST(uint32_t, lane) == g)
                gs = __fadd_rn(a, b);
        }
        uint32_t keep = 0;                                      // bit g: group g kept
#pragma unroll 1
        for (uint32_t k = 0; k < p.n_group_used && k < G; k++)
        {
            float best = QML_CAST(uint32_t, lane) < G && !(keep >> lane & 1u) ? gs : -INFINITY;
            uint32_t bi = QML_CAST(uint32_t, lane) < G && !(keep >> lane & 1u) ? QML_CAST(uint32_t, lane) : 0xffffffffu;
#pragma unroll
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
        for (uint32_t i = 0; i < per; i++)
        {
            const uint32_t e = lane + 32 * i;
            if (i < np && e < p.n_expert && !(keep >> (e / per_g) & 1u))
                sel[i] = -INFINITY;
        }
    }
    // lane k keeps the k-th selected expert (top_k <= 32); the selection loop stays rolled: unrolled for 32 experts the
    // routing block ran 16,280 instructions and took about 2.6 us per selected expert
    int32_t my_id = 0;
    float my_w = 0.0f;
#pragma unroll 1
    for (uint32_t k = 0; k < p.top_k; k++)
    {
        float best = -INFINITY;
        uint32_t bi = 0xffffffffu;
#pragma unroll
        for (uint32_t i = 0; i < per; i++)
        {
            const uint32_t e = lane + 32 * i;
            if (i < np && e < p.n_expert && (sel[i] > best || (sel[i] == best && e < bi)))
                best = sel[i], bi = e;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ob > best || (ob == best && oi < bi))
                best = ob, bi = oi;
        }
        float pv = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < per; i++)
            if (lane + 32 * i == bi)
                pv = pr[i], sel[i] = -INFINITY;
        const float wk = __shfl_sync(0xffffffffu, pv, QML_CAST(int, bi & 31));
        if (QML_CAST(uint32_t, lane) == k)
            my_id = QML_CAST(int32_t, bi), my_w = wk;
    }
    const bool mine = QML_CAST(uint32_t, lane) < p.top_k;
    if (p.gating == QML_TENSOR_MOE_SOFTMAX_SELECTED)
    {
        const float m2 = warp_max(mine ? my_w : -INFINITY);
        my_w = mine ? expf(__fsub_rn(my_w, m2)) : 0.0f;
        my_w = __fdiv_rn(my_w, ordered_sum(my_w, p.top_k));
    }
    if (p.norm_topk)
        my_w = __fdiv_rn(my_w, fmaxf(ordered_sum(my_w, p.top_k), 6.103515625e-5f));
    if (p.w_scale != 0.0f && p.w_scale != 1.0f)
        my_w = __fmul_rn(my_w, p.w_scale);
    if (p.exp_scale && mine)
        my_w = __fmul_rn(my_w, p.exp_scale[my_id]);
    if (mine)
        ids[lane] = my_id, wts[lane] = my_w;
}

//------------------------------------------------------------
//Type : ws_t — the workspace parts
//------------------------------------------------------------
struct ws_t
{
    unsigned int * ticket;   // router blocks finished (0 between calls)
    float *        sc;       // [S] RMS norm scale of each token
    int8_t *       xq;       // [S][E] the normed rows as int8 codes per 32-value group
    float *        xd, * xs; // [S][E / 32] their scales and code sums times the scales
    int8_t *       aq;       // [S][top_k][F] the expert activations as int8 codes
    float *        ad, * as; // [S][top_k][F / 32]
    float *        logits;   // [S][n_expert]
    int32_t *      ids;      // [S][top_k]
    float *        wts;      // [S][top_k]
    float *        act;      // [S][top_k][F]
    int32_t *      nu;       // expert-major: used experts
    int32_t *      eu;       // [n_expert + S top_k / 64] the groups' experts (increasing; an expert's pairs in groups of 64)
    int32_t *      eo;       // [n_expert + S top_k / 64 + 1] their first entry in ep
    int32_t *      ep;       // [S * top_k] (token, k) pairs of each used expert, in pair order
    float *        yb;       // [S * top_k][E] each pair's down output
    float *        ysc;      // [S * top_k] exp_out_norm: each pair's RMS scale of yb (ybnorm_k; wsum_k applies it)
    // grouped int8 matmuls (qml_tensor_moe_dec_t.i8_group_gemm): the pairs in expert-major order (ep)
    int8_t *       gq;       // [S * top_k][E] their tokens' input codes
    float *        gd, * gs; // [S * top_k][E / 32]
    float *        gg, * gu; // [S * top_k][F] gate and up sums
    int8_t *       gaq;      // [S * top_k][F] the activations as int8 codes
    float *        gad, * gas; // [S * top_k][F / 32]
    // expert cache (qml_tensor_moe_dec_t.cache_slot): the experts cache_k put into slots, copied by copy_k
    int32_t *      cl;       // [S * top_k][2] expert, slot (exclusive tiers: [S * top_k][4], cache_k)
    uint32_t *     cl_n;     // the list's length
    uint32_t *     cm;       // [n_expert / 32] the experts cache_k put on the copy list, a bit each (qml_tensor_moe_decode_split)
};

//------------------------------------------------------------
//Func : em_of
//whether a call runs expert-major: from em_min_s tokens up (exp_out_norm either way: token-major down_k then puts each pair's
//output row in yb for ybnorm_k and wsum_k)
//  in: p
// out: true when it does
//------------------------------------------------------------
__host__ __device__ __forceinline__ bool em_of(const qml_tensor_moe_dec_t & p)
{
    return p.em_min_s && p.S >= p.em_min_s;
}


//------------------------------------------------------------
//Func : expert_lists
//expert-major lists from the routing (one block of any warp count): the used experts in increasing order, each in
//groups of at most k_grp_rows pairs (eu, nu: an expert with more pairs takes several groups in a row), and each group's
//(token, k) pairs in pair order (ep from eo[i])
//  in: CAP — pairs the block holds (S top_k at most); p; w; tid
// out: none
//------------------------------------------------------------
template <uint32_t CAP> __device__ void expert_lists(const qml_tensor_moe_dec_t & p, const ws_t & w, uint32_t tid)
{
    __shared__ int cnt[k_max_expert], base[k_max_expert];
    __shared__ short sid[CAP];                                         // experts below k_max_expert
    const uint32_t np = p.S * p.top_k, lane = tid & 31, nt = blockDim.x;
    for (uint32_t e = tid; e < p.n_expert; e += nt)
        cnt[e] = 0;
    for (uint32_t i = tid; i < np; i += nt)                             // the pairs' experts read once (the scans below
        sid[i] = QML_CAST(short, __ldcg(w.ids + i));                   //   walk them for every expert)
    __syncthreads();
    for (uint32_t i = tid; i < np; i += nt)
        atomicAdd(&cnt[sid[i]], 1);
    __syncthreads();
    if (tid < 32)
    {
        // lane l: experts [l per, (l + 1) per); prefix sums of the pairs and of the groups over the lanes
        const uint32_t per = (p.n_expert + 31) / 32, e0 = lane * per, e1 = min(e0 + per, p.n_expert);
        int pairs = 0, used = 0;
        for (uint32_t e = e0; e < e1; e++)
            pairs += cnt[e], used += (cnt[e] + k_grp_rows - 1) / k_grp_rows;
        int ip = pairs, iu = used;
        for (int o = 1; o < 32; o <<= 1)
        {
            const int a = __shfl_up_sync(0xffffffffu, ip, o), b = __shfl_up_sync(0xffffffffu, iu, o);
            if (QML_CAST(int, lane) >= o)
                ip += a, iu += b;
        }
        int off = ip - pairs, u = iu - used;
        for (uint32_t e = e0; e < e1; e++)
            if (cnt[e])
            {
                base[e] = off;
                for (int c = 0; c < cnt[e]; c += k_grp_rows)
                    w.eu[u] = QML_CAST(int32_t, e), w.eo[u] = off + c, u++;
                off += cnt[e];
            }
        if (lane == 31)
            *w.nu = iu, w.eo[iu] = ip;
    }
    // each expert's pairs in pair order: the pairs in k_lst_seg segments of whole 32-pair steps, a warp per segment; per
    // segment and expert the count (a match per 32 pairs), then each segment's start in the expert's list, then the
    // pairs placed (rank among the step's pairs of the same expert). The same lists as one scan of all pairs per expert
    // (which took about 92 us for 8,192 pairs, RTX 4090)
    __shared__ unsigned short seg_at[k_lst_seg][k_max_expert];
    const uint32_t nw = nt >> 5, wi = tid >> 5, sl = (np + 32 * k_lst_seg - 1) / (32 * k_lst_seg) * 32;
    for (uint32_t i = tid; i < k_lst_seg * p.n_expert; i += nt)
        seg_at[i / p.n_expert][i % p.n_expert] = 0;
    __syncthreads();
    for (uint32_t sg = wi; sg < k_lst_seg; sg += nw)
        for (uint32_t i0 = sg * sl; i0 < min((sg + 1) * sl, np); i0 += 32)
        {
            const uint32_t i = i0 + lane;
            const int e = i < np ? sid[i] : -1;
            const unsigned m = __match_any_sync(0xffffffffu, e);
            if (e >= 0 && (m & ((1u << lane) - 1u)) == 0)                 // the lowest lane of its expert in the step
                seg_at[sg][e] = QML_CAST(unsigned short, seg_at[sg][e] + __popc(m));
        }
    __syncthreads();
    for (uint32_t e = tid; e < p.n_expert; e += nt)
        if (cnt[e])
        {
            int at = base[e];
            for (uint32_t sg = 0; sg < k_lst_seg; sg++)
            {
                const int c = seg_at[sg][e];
                seg_at[sg][e] = QML_CAST(unsigned short, at - base[e]);
                at += c;
            }
        }
    __syncthreads();
    for (uint32_t sg = wi; sg < k_lst_seg; sg += nw)
        for (uint32_t i0 = sg * sl; i0 < min((sg + 1) * sl, np); i0 += 32)
        {
            const uint32_t i = i0 + lane;
            const int e = i < np ? sid[i] : -1;
            const unsigned m = __match_any_sync(0xffffffffu, e);
            const int at = e >= 0 ? seg_at[sg][e] : 0;
            if (e >= 0)
                w.ep[base[e] + at + __popc(m & ((1u << lane) - 1u))] = QML_CAST(int32_t, i);
            __syncwarp();
            if (e >= 0 && (m & ((1u << lane) - 1u)) == 0)
                seg_at[sg][e] = QML_CAST(unsigned short, at + __popc(m));
            __syncwarp();
        }
}

//------------------------------------------------------------
//Func : router_k
//block e: logits[s][e] for every token (with the block's own RMS norm of the rows when norm_w is set); the blocks also
//write the normed rows as int8 codes, 4 groups per block at a time; ROUTE: the block that finishes last (a ticket in the
//workspace, zero between calls) routes every token (else route_k and lists_k)
//  in: NP — as route_token; KM — selected experts per token the expert lists hold (top_k <= KM); p; w — workspace
// out: none
//------------------------------------------------------------
template <int NP, bool ROUTE, uint32_t KM> __global__ void __launch_bounds__(k_threads) router_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_prefetch_l2(p.router + QML_CAST(uint64_t, blockIdx.x) * p.E, QML_CAST(uint64_t, p.E) * 4, threadIdx.x, k_threads);   // the block's router row
    qml_tensor_griddep_wait();
    __shared__ float part[k_warps][QML_TENSOR_MV_MAX_S], part_ss[k_warps][QML_TENSOR_MV_MAX_S], sc_sh[QML_TENSOR_MV_MAX_S];
    __shared__ bool last;
    const uint32_t e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const bool norm = p.norm_w != nullptr;
    const float * rw = p.router + QML_CAST(uint64_t, e) * p.E;
    // k_rt tokens at a time (their row loads in flight together, the router row read once for them); each token's sums in
    // the same order as one at a time
    for (uint32_t s0 = 0; s0 < p.S; s0 += k_rt)
    {
        float acc[k_rt], ss[k_rt];
#pragma unroll
        for (int q = 0; q < k_rt; q++)
            acc[q] = 0.0f, ss[q] = 0.0f;
        for (uint32_t j = tid; j < p.E / 8; j += k_threads)
        {
            float rv[8], g[8];
            load8(rw + j * 8, rv);
            if (norm)
                load8(p.norm_w + j * 8, g);
#pragma unroll
            for (int q = 0; q < k_rt; q++)
            {
                if (s0 + q >= p.S)
                    break;
                float xv[8];
                load8(p.x + QML_CAST(uint64_t, s0 + q) * p.x_rs + j * 8, xv);
                if (norm)
                {
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        ss[q] = __fmaf_rn(xv[i], xv[i], ss[q]), xv[i] = __fmul_rn(xv[i], g[i]);
                }
#pragma unroll
                for (int i = 0; i < 8; i++)
                    acc[q] = __fmaf_rn(rv[i], xv[i], acc[q]);
            }
        }
#pragma unroll
        for (int q = 0; q < k_rt; q++)
        {
            if (s0 + q >= p.S)
                break;
            const float a = warp_sum(acc[q]), t = warp_sum(ss[q]);
            if (lane == 0)
                part[wi][s0 + q] = a, part_ss[wi][s0 + q] = t;
        }
    }
    __syncthreads();
    if (tid < p.S)
    {
        float o = part[0][tid], t = part_ss[0][tid];
#pragma unroll
        for (int q = 1; q < k_warps; q++)
            o = __fadd_rn(o, part[q][tid]), t = __fadd_rn(t, part_ss[q][tid]);
        const float c = norm ? rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p.E)), p.norm_eps)) : 1.0f;
        o = __fmul_rn(o, c);
        if (p.router_b)
            o = __fadd_rn(o, p.router_b[e]);
        w.logits[QML_CAST(uint64_t, tid) * p.n_expert + e] = o;
        sc_sh[tid] = c;
    }
    // the normed rows for the experts as int8 codes per 32-value group, xn = x * scale * g (as ggml: the scale first):
    // block e takes the groups e, e + n_expert, ..., a warp per (token, group)
    __syncthreads();
    const uint32_t G = p.E / 32;
    for (uint32_t s = 0; s < p.S; s++)
    {
        const float c = sc_sh[s];
        for (uint32_t g = e * k_warps + wi; g < G; g += gridDim.x * k_warps)
        {
            const uint32_t k = g * 32 + lane;
            const float v = p.x[QML_CAST(uint64_t, s) * p.x_rs + k];
            int8_t q;
            float d, sum;
            quant32(norm ? __fmul_rn(__fmul_rn(v, c), p.norm_w[k]) : v, QML_CAST(int, lane), q, d, sum);
            w.xq[QML_CAST(uint64_t, s) * p.E + k] = q;
            if (lane == 0)
                w.xd[QML_CAST(uint64_t, s) * G + g] = d, w.xs[QML_CAST(uint64_t, s) * G + g] = sum;
        }
    }
    if constexpr (!ROUTE)
        return;                                                            // route_k and lists_k route the tokens
    // the block that finishes last routes every token (a warp per token): the logits are all written then
    __threadfence();
    __syncthreads();
    if (tid == 0)
        last = atomicAdd(w.ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last)
        return;
    __threadfence();
    for (uint32_t s = wi; s < p.S; s += k_warps)
        route_token<NP>(p, w.logits + QML_CAST(uint64_t, s) * p.n_expert, w.ids + QML_CAST(uint64_t, s) * p.top_k, w.wts + QML_CAST(uint64_t, s) * p.top_k, QML_CAST(int, lane));
    if (tid == 0)
        *w.ticket = 0;
    if (em_of(p))
    {
        __syncthreads();                                                   // every token routed
        expert_lists<QML_TENSOR_MV_MAX_S * KM>(p, w, tid);
    }
}

//------------------------------------------------------------
//Func : router1_k
//router_k for one token with E = 1,024 KS: the token's row (normed by norm_w: the same x * g and sum of squares) held in
//registers once per block, the blocks taking the experts blockIdx.x, + gridDim.x, ... (the next expert's router row loaded
//before this one's sums are reduced; the first before the wait for the kernel before: weights only). Per expert the same
//products, sums, butterfly and warp order as router_k; then router_k's int8 rows (each group as before, the groups spread
//over this grid) and, with ROUTE, the last block's routing (the same bits)
//  in: NP, ROUTE, KM — as router_k; KS — E / 1024; p (S 1); w
// out: none
//------------------------------------------------------------
template <int NP, bool ROUTE, uint32_t KM, uint32_t KS> __global__ void __launch_bounds__(k_threads) router1_k(qml_tensor_moe_dec_t p, ws_t w)
{
    const uint32_t tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    float4 rc[2 * KS], rn[2 * KS];
    const auto load = [&](uint32_t e, float4 * dst) {
        const float4 * r = QML_PTR_CAST(const float4 *, p.router + QML_CAST(uint64_t, e) * p.E);
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            dst[2 * k] = __ldg(r + 2 * (tid + k * k_threads)), dst[2 * k + 1] = __ldg(r + 2 * (tid + k * k_threads) + 1);
    };
    uint32_t e = blockIdx.x;
    if (e < p.n_expert)
        load(e, rc);
    qml_tensor_griddep_wait();
    __shared__ float part[2][k_warps], part_ss[k_warps];
    __shared__ bool last;
    const bool norm = p.norm_w != nullptr;
    float xv[KS][8], ss = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < KS; k++)
    {
        const uint32_t j = tid + k * k_threads;
        load8(p.x + j * 8, xv[k]);
        if (norm)
        {
            float g[8];
            load8(p.norm_w + j * 8, g);
#pragma unroll
            for (int i = 0; i < 8; i++)
                ss = __fmaf_rn(xv[k][i], xv[k][i], ss), xv[k][i] = __fmul_rn(xv[k][i], g[i]);
        }
    }
    float c = 1.0f;
    if (norm)
    {
        const float t = warp_sum(ss);
        if (lane == 0)
            part_ss[wi] = t;
        __syncthreads();
        float u = part_ss[0];
#pragma unroll
        for (int q = 1; q < k_warps; q++)
            u = __fadd_rn(u, part_ss[q]);
        c = rsqrtf(__fadd_rn(__fdiv_rn(u, QML_CAST(float, p.E)), p.norm_eps));
    }
    for (uint32_t buf = 0; e < p.n_expert; e += gridDim.x, buf ^= 1u)
    {
        if (e + gridDim.x < p.n_expert)
            load(e + gridDim.x, rn);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
        {
            const float rv[8] = { rc[2 * k].x, rc[2 * k].y, rc[2 * k].z, rc[2 * k].w, rc[2 * k + 1].x, rc[2 * k + 1].y, rc[2 * k + 1].z, rc[2 * k + 1].w };
#pragma unroll
            for (int i = 0; i < 8; i++)
                acc = __fmaf_rn(rv[i], xv[k][i], acc);
        }
        const float a = warp_sum(acc);
        if (lane == 0)
            part[buf][wi] = a;
        __syncthreads();                                               // part[buf] of this expert (the one two back read already)
        if (tid == 0)
        {
            float o = part[buf][0];
#pragma unroll
            for (int q = 1; q < k_warps; q++)
                o = __fadd_rn(o, part[buf][q]);
            o = __fmul_rn(o, c);
            if (p.router_b)
                o = __fadd_rn(o, p.router_b[e]);
            w.logits[e] = o;
        }
#pragma unroll
        for (uint32_t k = 0; k < 2 * KS; k++)
            rc[k] = rn[k];
    }
    // the normed row as int8 codes per 32-value group (router_k's: xn = x * scale * g), the groups over this grid
    const uint32_t G = p.E / 32;
    for (uint32_t g = blockIdx.x * k_warps + wi; g < G; g += gridDim.x * k_warps)
    {
        const uint32_t k = g * 32 + lane;
        const float v = p.x[k];
        int8_t q;
        float d, sum;
        quant32(norm ? __fmul_rn(__fmul_rn(v, c), p.norm_w[k]) : v, QML_CAST(int, lane), q, d, sum);
        w.xq[k] = q;
        if (lane == 0)
            w.xd[g] = d, w.xs[g] = sum;
    }
    if constexpr (!ROUTE)
        return;
    __threadfence();
    __syncthreads();
    if (tid == 0)
        last = atomicAdd(w.ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last)
        return;
    __threadfence();
    if (wi == 0)
        route_token<NP>(p, w.logits, w.ids, w.wts, QML_CAST(int, lane));
    if (tid == 0)
        *w.ticket = 0;
    if (em_of(p))
    {
        __syncthreads();
        expert_lists<QML_TENSOR_MV_MAX_S * KM>(p, w, tid);
    }
}

//------------------------------------------------------------
//Func : route_k
//expert-major passes and calls with the caller's logits: block s (one warp) routes token s from its logits (route_token,
//as router_k's last block)
//  in: NP — as route_token; p; w
// out: none
//------------------------------------------------------------
template <int NP> __global__ void __launch_bounds__(32) route_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t s = blockIdx.x;
    route_token<NP>(p, (p.logits ? p.logits : w.logits) + QML_CAST(uint64_t, s) * p.n_expert, w.ids + QML_CAST(uint64_t, s) * p.top_k, w.wts + QML_CAST(uint64_t, s) * p.top_k, QML_CAST(int, threadIdx.x));
}

//------------------------------------------------------------
//Func : route_rank_k
//route_k's routing of the caller's logits by a block of a thread per expert (sigmoid gatings and the logits' own top-k, no
//expert groups, n_expert <= 1,024): thread e computes its expert's weight and choice score as route_token does, its rank is
//the experts before it in route_token's order (a larger score, or the same score and a lower expert), ranks below top_k
//are the choice in order, and warp 0 finishes the weights as route_token's lanes (the same bits). The one warp of route_k
//took about 15.5 us a token on H200 (Mistral 5: 512 experts, top 10, a dependent chain of the 10 rounds). The rank is taken
//first within the thread's warp: an expert with top_k or more before it in its warp is not chosen, and every expert before a
//chosen one keeps a warp rank below top_k, so the ranks among those candidates alone are the full ranks of the chosen experts
//(Mistral 5 on H200: 10.6 us with the full rank by every thread)
//  in: p; w
// out: none (w.ids, w.wts)
//------------------------------------------------------------
__global__ void __launch_bounds__(1024) route_rank_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    __shared__ __align__(16) float sel_sh[1024], cs_sh[1024], cp_sh[1024];
    __shared__ __align__(16) uint32_t ci_sh[1024];
    __shared__ float pr_sh[32];
    __shared__ int32_t id_sh[32];
    __shared__ uint32_t cnt_sh[32];
    const uint32_t s = blockIdx.x, e = threadIdx.x, n = p.n_expert, el = e & 31, wi = e >> 5;
    const float * l = (p.logits ? p.logits : w.logits) + QML_CAST(uint64_t, s) * n;
    const bool logit_bias = p.gating == QML_TENSOR_MOE_SIGMOID_LOGIT, sig = p.gating == QML_TENSOR_MOE_SIGMOID || logit_bias;
    float pr = e < n ? __ldcg(l + e) : -INFINITY, sel = -INFINITY;
    if (e < n && logit_bias)
        sel = p.sel_bias ? __fadd_rn(pr, p.sel_bias[e]) : pr;
    if (e < n && sig)
        pr = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-pr)));
    if (e < n && !logit_bias)
        sel = p.sel_bias ? __fadd_rn(pr, p.sel_bias[e]) : pr;
    sel_sh[e] = sel;
    __syncthreads();
    uint32_t r = 0;
    if (e < n)
    {
#pragma unroll
        for (uint32_t j4 = 0; j4 < 8; j4++)                            // the rank within the warp (padding: never before e)
        {
            const uint32_t j = (e & ~31u) + j4 * 4;
            const float4 v = QML_PTR_CAST(const float4 *, sel_sh)[j / 4];
            r += (v.x > sel || (v.x == sel && j < e)) + (v.y > sel || (v.y == sel && j + 1 < e)) + (v.z > sel || (v.z == sel && j + 2 < e)) +
                 (v.w > sel || (v.w == sel && j + 3 < e));
        }
    }
    const bool cand = e < n && r < p.top_k;
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, cand);
    if (el == 0)
        cnt_sh[wi] = __popc(bal);
    __syncthreads();
    uint32_t off = 0, nc = 0;
    for (uint32_t k = 0; k < blockDim.x / 32; k++)
    {
        const uint32_t c = cnt_sh[k];
        off += k < wi ? c : 0u, nc += c;
    }
    if (cand)
    {
        const uint32_t at = off + __popc(bal & ((1u << el) - 1u));
        cs_sh[at] = sel, cp_sh[at] = pr, ci_sh[at] = e;
    }
    __syncthreads();
    if (e < nc)                                                        // candidate e: its rank among the candidates
    {
        const float cs = cs_sh[e];
        const uint32_t ce = ci_sh[e];
        uint32_t cr = 0;
        const uint32_t n4 = nc / 4;
#pragma unroll 2
        for (uint32_t k4 = 0; k4 < n4; k4++)
        {
            const float4 v = QML_PTR_CAST(const float4 *, cs_sh)[k4];
            const uint4 j = QML_PTR_CAST(const uint4 *, ci_sh)[k4];
            cr += (v.x > cs || (v.x == cs && j.x < ce)) + (v.y > cs || (v.y == cs && j.y < ce)) + (v.z > cs || (v.z == cs && j.z < ce)) +
                  (v.w > cs || (v.w == cs && j.w < ce));
        }
        for (uint32_t k = n4 * 4; k < nc; k++)
            cr += cs_sh[k] > cs || (cs_sh[k] == cs && ci_sh[k] < ce);
        if (cr < p.top_k && !isnan(cs))                                // (route_token never takes a NaN score)
            id_sh[cr] = QML_CAST(int32_t, ce), pr_sh[cr] = cp_sh[e];
    }
    __syncthreads();
    if (e >= 32)
        return;
    const int lane = QML_CAST(int, e);
    const bool mine = e < p.top_k;
    int32_t my_id = mine ? id_sh[e] : 0;
    float my_w = mine ? pr_sh[e] : 0.0f;
    if (p.gating == QML_TENSOR_MOE_SOFTMAX_SELECTED)
    {
        const float m2 = warp_max(mine ? my_w : -INFINITY);
        my_w = mine ? expf(__fsub_rn(my_w, m2)) : 0.0f;
        my_w = __fdiv_rn(my_w, ordered_sum(my_w, p.top_k));
    }
    if (p.norm_topk)
        my_w = __fdiv_rn(my_w, fmaxf(ordered_sum(my_w, p.top_k), 6.103515625e-5f));
    if (p.w_scale != 0.0f && p.w_scale != 1.0f)
        my_w = __fmul_rn(my_w, p.w_scale);
    if (p.exp_scale && mine)
        my_w = __fmul_rn(my_w, p.exp_scale[my_id]);
    if (mine)
        w.ids[QML_CAST(uint64_t, s) * p.top_k + lane] = my_id, w.wts[QML_CAST(uint64_t, s) * p.top_k + lane] = my_w;
}

//------------------------------------------------------------
//Func : route_rank_ok
//whether route_rank_k routes a call (route_k otherwise)
//  in: p
// out: true when it does
//------------------------------------------------------------
bool route_rank_ok(const qml_tensor_moe_dec_t & p)
{
    return (p.gating == QML_TENSOR_MOE_SIGMOID || p.gating == QML_TENSOR_MOE_SIGMOID_LOGIT || p.gating == QML_TENSOR_MOE_SOFTMAX_SELECTED) &&
           p.n_expert_groups <= 1 && p.n_expert >= 32 && p.n_expert <= 1024 && p.top_k >= 1 && p.top_k <= 32;
}

//------------------------------------------------------------
//Func : lists_k
//expert-major passes: the expert-major lists after route_k (one block of NT threads holding CAP pairs)
//  in: p; w
// out: none
//------------------------------------------------------------
template <uint32_t CAP, int NT> __global__ void __launch_bounds__(NT) lists_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    expert_lists<CAP>(p, w, threadIdx.x);
}

//------------------------------------------------------------
//Func : rows_k
//calls with the caller's logits: blocks (s, y) write token s's row as int8 codes per 32-value group (as router_k without a
//norm), a warp per group (block y the groups y k_warps ..; one block a token took 6.2 us for Mistral 5's 48 groups on H200)
//  in: p; w
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_threads) rows_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t s = blockIdx.x, lane = threadIdx.x & 31, G = p.E / 32;
    for (uint32_t g = blockIdx.y * k_warps + (threadIdx.x >> 5); g < G; g += gridDim.y * k_warps)
    {
        const uint32_t k = g * 32 + lane;
        int8_t q;
        float d, sum;
        quant32(p.x[QML_CAST(uint64_t, s) * p.x_rs + k], QML_CAST(int, lane), q, d, sum);
        w.xq[QML_CAST(uint64_t, s) * p.E + k] = q;
        if (lane == 0)
            w.xd[QML_CAST(uint64_t, s) * G + g] = d, w.xs[QML_CAST(uint64_t, s) * G + g] = sum;
    }
}

//------------------------------------------------------------
//Func : glu
//the expert activation of a (gate, up) pair after their biases: SwiGLU as ggml_swiglu, or gpt-oss's (ggml swiglu_oai)
//  in: p; e — expert; r — row of F; g, u — the sums
// out: activation
//------------------------------------------------------------
template <bool CPU = false> __device__ __forceinline__ float glu(const qml_tensor_moe_dec_t & p, uint32_t e, uint32_t r, float g, float u)
{
    if (p.exp_gscale)                                                // NVFP4: the expert's global scales of gate and up
        g = __fmul_rn(g, p.exp_gscale[e]), u = __fmul_rn(u, p.exp_gscale[p.n_expert + e]);
    if (p.gate_b)
        g = __fadd_rn(g, p.gate_b[QML_CAST(uint64_t, e) * p.F + r]);
    if (p.up_b)
        u = __fadd_rn(u, p.up_b[QML_CAST(uint64_t, e) * p.F + r]);
    if constexpr (CPU)
        return glu_portable(p.act, p.act_alpha, p.act_limit, p.act_beta, p.act_value_beta, g, u);
    if (p.act == 1)
    {
        g = fminf(g, p.act_limit);
        u = fmaxf(fminf(u, p.act_limit), -p.act_limit);
        return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(__fmul_rn(-g, p.act_alpha)))), __fadd_rn(1.0f, u));
    }
    if (p.act == 4)                                                  // ReLU^2 of u, no gate (Amazon Ergo); act_limit > 0: of
    {                                                                //   act_limit tanh(u / act_limit) (Mistral 5)
        const float t = fmaxf(p.act_limit > 0.0f ? __fmul_rn(p.act_limit, tanhf(__fdiv_rn(u, p.act_limit))) : u, 0.0f);
        return __fmul_rn(t, t);
    }
    if (p.act == 3)                                                  // SiTU-GLU (Raon-1 mini)
        return __fmul_rn(situ_of(g, p.act_beta), soft_cap_of(u, p.act_value_beta));
    if (p.act == 2)                                                  // GELU (tanh form, ggml_gelu) of g times u (Gemma 4)
        return __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))), u);
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);   // SwiGLU as ggml_swiglu
}

//------------------------------------------------------------
//Func : exp_gate / exp_up / exp_down
//an expert's matrix: its copy in the cache's pool where the cache holds it (qml_tensor_moe_dec_t.cache_slot), else where
//gate / up / down keep it
//  in: p; e — expert
// out: the matrix's first row
//------------------------------------------------------------
__host__ __device__ __forceinline__ uint64_t pool_gate(const qml_tensor_moe_dec_t & p)
{
    return p.cache_gate_nb2 ? p.cache_gate_nb2 : QML_CAST(uint64_t, p.F) * p.gate_nb1;
}
__host__ __device__ __forceinline__ uint64_t pool_up(const qml_tensor_moe_dec_t & p)
{
    return p.cache_up_nb2 ? p.cache_up_nb2 : QML_CAST(uint64_t, p.F) * p.up_nb1;
}
__host__ __device__ __forceinline__ uint64_t pool_down(const qml_tensor_moe_dec_t & p)
{
    return p.cache_down_nb2 ? p.cache_down_nb2 : QML_CAST(uint64_t, p.E) * p.down_nb1;
}
//------------------------------------------------------------
//Func : host_index
//where in gate / up / down an expert the cache lacks is: RAM slot -c - 2 with exclusive tiers (c <= -2), else the expert itself
//  in: c — its cache_slot entry (< 0); e — expert
// out: the index times gate_nb2 / up_nb2 / down_nb2
//------------------------------------------------------------
__device__ __forceinline__ uint64_t host_index(int32_t c, uint32_t e)
{
    return c < -1 ? QML_CAST(uint64_t, -(c + 2)) : QML_CAST(uint64_t, e);
}
__device__ __forceinline__ int32_t exp_slot(const qml_tensor_moe_dec_t & p, uint32_t e)
{
    return p.cache_slot ? __ldcg(p.cache_slot + e) : -1;
}
__device__ __forceinline__ const uint8_t * exp_gate(const qml_tensor_moe_dec_t & p, uint32_t e)
{
    const int32_t c = exp_slot(p, e);
    return c >= 0 ? QML_PTR_CAST(const uint8_t *, p.cache_gate) + QML_CAST(uint64_t, c) * pool_gate(p)
                  : QML_PTR_CAST(const uint8_t *, p.gate) + host_index(c, e) * p.gate_nb2;
}
__device__ __forceinline__ const uint8_t * exp_up(const qml_tensor_moe_dec_t & p, uint32_t e)
{
    const int32_t c = exp_slot(p, e);
    return c >= 0 ? QML_PTR_CAST(const uint8_t *, p.cache_up) + QML_CAST(uint64_t, c) * pool_up(p)
                  : QML_PTR_CAST(const uint8_t *, p.up) + host_index(c, e) * p.up_nb2;
}
__device__ __forceinline__ const uint8_t * exp_down(const qml_tensor_moe_dec_t & p, uint32_t e)
{
    const int32_t c = exp_slot(p, e);
    return c >= 0 ? QML_PTR_CAST(const uint8_t *, p.cache_down) + QML_CAST(uint64_t, c) * pool_down(p)
                  : QML_PTR_CAST(const uint8_t *, p.down) + host_index(c, e) * p.down_nb2;
}

//------------------------------------------------------------
//Func : cpu_pair
//whether the CPU computes expert e's pairs of the call (qml_tensor_moe_dec_t.cpu_job: an expert the cache does not hold after
//cache_k)
//  in: p; e — expert
// out: true when it does
//------------------------------------------------------------
__device__ __forceinline__ bool cpu_pair(const qml_tensor_moe_dec_t & p, uint32_t e)
{
    return p.cpu_job && exp_slot(p, e) < 0;
}

// --expert-peer board (qml_tensor_moe_dec_t.peer_board): calls posted, next piece, pieces done, pieces of the call, calls the
// other GPU served, its blocks finished; copies in pieces of k_piece_bytes, k_peer_blocks blocks on each GPU: an expert (35.65 MB,
// Amazon Ergo) is ~540 pieces, so the GPU that starts first leaves most of them to take (512 KB pieces and 128 blocks: the first
// GPU took a whole expert's ~70 pieces at once); 16 blocks already reach one PCIe link's 51.7 GB/s (B200)
constexpr uint32_t k_pb_seq = 0, k_pb_next = 1, k_pb_done = 2, k_pb_total = 3, k_pb_served = 4, k_pb_blocks = 5;
constexpr uint64_t k_piece_bytes = 64 * 1024;
constexpr uint32_t k_peer_blocks = 32;

//------------------------------------------------------------
//Func : copy_per
//bytes of one expert's copy (gate, up and down rows; act 4: no gate rows)
//  in: p
// out: bytes
//------------------------------------------------------------
__device__ __forceinline__ uint64_t copy_per(const qml_tensor_moe_dec_t & p)
{
    return (p.act == 4 ? 0 : QML_CAST(uint64_t, p.F) * p.gate_nb1) + QML_CAST(uint64_t, p.F) * p.up_nb1 + QML_CAST(uint64_t, p.E) * p.down_nb1;
}

constexpr uint32_t k_spare_stamp = 0xffffffffu;   // exclusive tiers: a spare pool slot's stamp (never evicted)

//------------------------------------------------------------
//Func : cache_k
//the expert cache's step (qml_tensor_moe_dec_t.cache_slot), one block after the routing: the call count goes up by one;
//every expert the call uses that the cache holds gets its slot stamped with it; then, experts in increasing order, each one
//the cache lacks takes the slot of the least recent stamp (lowest slot on a tie) among the slots this call does not use
//(none left: the expert stays uncached and is read where gate / up / down keep it); the slot's former expert (key
//cache_expert[slot], in the table cache_slot - cache_key0 of every layer sharing the slots) leaves the cache. The experts taken
//go to the copy list (w.cl, w.cl_n) for copy_k, and their bits to w.cm. X (exclusive tiers, qml_tensor_moe_dec_t.cache_ram): up to cache_spare[0] of
//them swap through the spares (list entries: RAM slot, pool slot, evicted pool slot, RAM slot it goes to) for copy_x_k
//  in: p; w — ids of the routing
// out: none (cache_slot / cache_expert / cache_stamp, the copy list)
//------------------------------------------------------------
template <bool CPU, bool X> __global__ void __launch_bounds__(1024) cache_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    __shared__ uint32_t need[k_max_expert / 32], taken[k_max_expert / 32], lack[k_max_expert / 32];
    __shared__ uint32_t clock, n_miss, miss[k_max_expert];
    __shared__ uint64_t red[32];
    const uint32_t tid = threadIdx.x, np = p.S * p.top_k, lane = tid & 31, wi = tid >> 5, nw = blockDim.x >> 5;
    for (uint32_t i = tid; i < k_max_expert / 32; i += blockDim.x)
        need[i] = 0, taken[i] = 0, lack[i] = 0;
    if (tid == 0)
        clock = p.cache_stamp[p.n_cache] + 1, n_miss = 0;
    __syncthreads();
    for (uint32_t i = tid; i < np; i += blockDim.x)
    {
        const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + i));
        atomicOr(&need[e >> 5], 1u << (e & 31));
    }
    __syncthreads();
    // hits stamped; the experts the cache lacks as bits (every thread its experts at once: warp 0 read cache_slot 32 experts a
    // step before, a chain of dependent reads, B200 Amazon Ergo about 8 us a call)
    for (uint32_t e = tid; e < p.n_expert; e += blockDim.x)
        if ((need[e >> 5] >> (e & 31)) & 1u)
        {
            const int32_t c = p.cache_slot[e];
            if (c >= 0)
                p.cache_stamp[c] = clock;
            else
                atomicOr(&lack[e >> 5], 1u << (e & 31));
        }
    __syncthreads();
    // the misses in expert order (warp 0, 32 experts a ballot)
    if (wi == 0)
    {
        uint32_t n = 0;
        for (uint32_t e0 = 0; e0 < p.n_expert; e0 += 32)
        {
            const uint32_t me = e0 + lane;
            const bool m = me < p.n_expert && ((lack[me >> 5] >> (me & 31)) & 1u);
            const uint32_t b = __ballot_sync(0xffffffffu, m);
            if (m)
                miss[n + __popc(b & ((1u << lane) - 1))] = me;
            n += __popc(b);
        }
        if (lane == 0)
            n_miss = n;
    }
    __syncthreads();
    int32_t * const table = p.cache_slot - p.cache_key0;                // the table of every layer on these slots
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_miss; i++)
    {
        if constexpr (CPU)
            if (i >= p.cpu_swap)
                break;                                                   // with the CPU: the rest stay uncached (its pairs)
        if constexpr (X)
            if (n >= QML_CAST(uint32_t, p.cache_spare[0]))
                break;                                                   // exclusive tiers: the rest read from their RAM slots
        // the least recent slot this call does not use: the whole block over the slots
        uint64_t best = ~0ull;
        for (uint32_t j = tid; j < p.n_cache; j += blockDim.x)
        {
            const uint32_t st = p.cache_stamp[j];
            if (st != clock && (!X || st != k_spare_stamp))
                best = min(best, (QML_CAST(uint64_t, st) << 32) | j);
        }
        for (int o = 16; o; o >>= 1)
            best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
        if (lane == 0)
            red[wi] = best;
        __syncthreads();
        if (wi == 0)
        {
            best = lane < nw ? red[lane] : ~0ull;
            for (int o = 16; o; o >>= 1)
                best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (lane == 0 && best != ~0ull)
            {
                const uint32_t v = QML_CAST(uint32_t, best & 0xffffffffu), e = miss[i];
                const int32_t old = p.cache_expert[v];
                if constexpr (X)
                {
                    // the expert from its RAM slot r into spare pool slot g; the evicted one from pool slot v into spare RAM slot s;
                    // then v and r are the spares (a slot that held no expert takes the expert itself: r stays unused)
                    const int32_t ns = p.cache_spare[0], r = -p.cache_slot[e] - 2;
                    int32_t * const sg = p.cache_spare + 1, * const sr = sg + ns;
                    if (r < 0)
                        __trap();                                        // not in a RAM slot: the tables are broken
                    int32_t g = QML_CAST(int32_t, v), s = -1;
                    if (old >= 0)
                    {
                        g = sg[n], s = sr[n];
                        table[old] = -(s + 2), p.cache_expert[v] = -1, p.cache_stamp[v] = k_spare_stamp;
                        sg[n] = QML_CAST(int32_t, v), sr[n] = r;
                    }
                    p.cache_expert[g] = QML_CAST(int32_t, p.cache_key0 + e), p.cache_slot[e] = g, p.cache_stamp[g] = clock;
                    w.cl[4 * n] = r, w.cl[4 * n + 1] = g, w.cl[4 * n + 2] = old >= 0 ? QML_CAST(int32_t, v) : -1, w.cl[4 * n + 3] = s;
                }
                else
                {
                    if (old >= 0)
                        table[old] = -1;
                    p.cache_expert[v] = QML_CAST(int32_t, p.cache_key0 + e), p.cache_slot[e] = QML_CAST(int32_t, v), p.cache_stamp[v] = clock;
                    w.cl[2 * n] = QML_CAST(int32_t, e), w.cl[2 * n + 1] = QML_CAST(int32_t, v);
                    taken[e >> 5] |= 1u << (e & 31);
                }
            }
            if (lane == 0)
                red[0] = best;
        }
        __syncthreads();
        if (red[0] == ~0ull)
            break;                                                       // every slot holds an expert of this call
        n++;
        __syncthreads();
    }
    __syncthreads();
    for (uint32_t i = tid; i < (p.n_expert + 31) / 32; i += blockDim.x)
        w.cm[i] = taken[i];
    if (tid == 0)
    {
        *w.cl_n = n, p.cache_stamp[p.n_cache] = clock;
        if (p.peer_board)
        {
            // --expert-peer: the copies' pieces for both GPUs, then the call's number (the other GPU waits for it)
            uint32_t * pb = p.peer_board;
            pb[k_pb_next] = 0, pb[k_pb_done] = 0, pb[k_pb_total] = QML_CAST(uint32_t, (n * copy_per(p) + k_piece_bytes - 1) / k_piece_bytes);
            __threadfence_system();
            atomicAdd(pb + k_pb_seq, 1u);
        }
    }
}

//------------------------------------------------------------
//Func : copy_k
//the experts of cache_k's list into their slots: gate, up and down rows from where gate / up / down keep them (host memory
//over PCIe) into the pools, 16 bytes a piece, k_copy_u pieces a thread in flight at once (their reads all issued, then the
//stores): a small grid keeps as many host reads going as a grid of a block per 256 pieces, and a call that copies nothing
//costs a small grid's launch (RTX 4090: 4,096 blocks took 15.5 us a call with nothing to copy, 128 blocks 2.2 us)
//NG: no gate rows (act 4, Amazon Ergo) as a template argument: a run-time test of p.act made the kernel of every other model
//slower (RTX 4070 Laptop, Qwen4-35B-A3B Q4_K_XL, --expert-host lend: 90 -> 80 registers and a 16-byte stack, decode 31.0 ->
//32.9 ms/token)
//FS: the list as cache_fetch leaves it (qml_tensor_moe_dec_t; 4 words an entry): the rows from a slot of cache_fetch_stage, and
//first the pool slot's former expert, piece by piece, to another slot there (a slot: the pools' gate, up and down slot bytes in a row)
//  in: p; w — the copy list
// out: none (the pools)
//------------------------------------------------------------
constexpr uint32_t k_copy_u = 8;
template <bool NG, bool FS> __global__ void __launch_bounds__(256) copy_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t n = __ldcg(w.cl_n);
    // (FS: whole slots of the pools, the largest layer's rows: the former expert may be of a layer with larger rows than this one's)
    const uint64_t g = NG ? 0 : FS ? pool_gate(p) : QML_CAST(uint64_t, p.F) * p.gate_nb1, u = FS ? pool_up(p) : QML_CAST(uint64_t, p.F) * p.up_nb1;
    const uint64_t d = FS ? pool_down(p) : QML_CAST(uint64_t, p.E) * p.down_nb1, per = g + u + d;
    const uint64_t total = n * per / 16, step = QML_CAST(uint64_t, gridDim.x) * blockDim.x;
    for (uint64_t i0 = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i0 < total; i0 += k_copy_u * step)
    {
        int4 v4[k_copy_u], o4[FS ? k_copy_u : 1];
        uint8_t * dst[k_copy_u], * back[FS ? k_copy_u : 1];
#pragma unroll
        for (uint32_t q = 0; q < k_copy_u; q++)
        {
            const uint64_t i = i0 + q * step;
            dst[q] = nullptr;
            if constexpr (FS)
                back[q] = nullptr;
            if (i >= total)
                continue;
            const uint64_t b = i * 16, k = b / per;
            uint64_t o = b - k * per;
            constexpr uint32_t W = FS ? 4 : 2;                           // words an entry
            const uint32_t e = QML_CAST(uint32_t, __ldcg(w.cl + W * k)), v = QML_CAST(uint32_t, __ldcg(w.cl + W * k + 1));
            const uint8_t * src;
            if (o < g)
                src = QML_PTR_CAST(const uint8_t *, p.gate) + e * p.gate_nb2 + o, dst[q] = QML_PTR_CAST(uint8_t *, p.cache_gate) + v * pool_gate(p) + o;
            else if ((o -= g) < u)
                src = QML_PTR_CAST(const uint8_t *, p.up) + e * p.up_nb2 + o, dst[q] = QML_PTR_CAST(uint8_t *, p.cache_up) + v * pool_up(p) + o;
            else
                o -= u, src = QML_PTR_CAST(const uint8_t *, p.down) + e * p.down_nb2 + o, dst[q] = QML_PTR_CAST(uint8_t *, p.cache_down) + v * pool_down(p) + o;
            if constexpr (FS)
            {
                src = p.cache_fetch_stage + e * p.cache_fetch_nb + (b - k * per);   // the slot the host gave: gate, up, down in a row
                const int32_t bs = __ldcg(w.cl + W * k + 2);
                if (bs >= 0)
                    back[q] = p.cache_fetch_stage + QML_CAST(uint64_t, bs) * p.cache_fetch_nb + (b - k * per),
                    o4[q] = *QML_PTR_CAST(const int4 *, dst[q]);
            }
            v4[q] = *QML_PTR_CAST(const int4 *, src);
        }
        // (the former experts' pieces go out while the host reads are on their way: both PCIe directions at once)
        if constexpr (FS)
        {
#pragma unroll
            for (uint32_t q = 0; q < k_copy_u; q++)
                if (back[q])
                    *QML_PTR_CAST(int4 *, back[q]) = o4[q];
        }
#pragma unroll
        for (uint32_t q = 0; q < k_copy_u; q++)
            if (dst[q])
                *QML_PTR_CAST(int4 *, dst[q]) = v4[q];
    }
}

//------------------------------------------------------------
//Func : copy_x_k
//exclusive tiers: cache_k's swaps, both PCIe directions in one grid as copy_k's pieces: each entry's expert from its RAM slot
//(gate / up / down are the RAM pools) into its pool slot, and the evicted expert from its pool slot into its RAM slot (none
//when the pool slot held no expert)
//  in: p; w — the swap list (4 words an entry)
// out: none (the pools, the RAM pools)
//------------------------------------------------------------
template <bool NG> __global__ void __launch_bounds__(256) copy_x_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t n = __ldcg(w.cl_n);
    const uint64_t g = NG ? 0 : QML_CAST(uint64_t, p.F) * p.gate_nb1, u = QML_CAST(uint64_t, p.F) * p.up_nb1, d = QML_CAST(uint64_t, p.E) * p.down_nb1, per = g + u + d;
    const uint64_t total = 2 * n * per / 16, step = QML_CAST(uint64_t, gridDim.x) * blockDim.x;
    uint8_t * const hg = QML_CONST_CAST(uint8_t *, QML_PTR_CAST(const uint8_t *, p.gate)), * const hu = QML_CONST_CAST(uint8_t *, QML_PTR_CAST(const uint8_t *, p.up));
    uint8_t * const hd = QML_CONST_CAST(uint8_t *, QML_PTR_CAST(const uint8_t *, p.down));
    for (uint64_t i0 = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i0 < total; i0 += k_copy_u * step)
    {
        int4 v4[k_copy_u];
        uint8_t * dst[k_copy_u];
#pragma unroll
        for (uint32_t q = 0; q < k_copy_u; q++)
        {
            const uint64_t i = i0 + q * step;
            dst[q] = nullptr;
            if (i >= total)
                continue;
            const uint64_t b = i * 16, k2 = b / per, k = k2 >> 1;
            uint64_t o = b - k2 * per;
            const int32_t * const ent = w.cl + 4 * k;
            const bool out = k2 & 1;                             // even: RAM -> pool, odd: pool -> RAM
            const int32_t hs = __ldcg(ent + (out ? 3 : 0)), ps = __ldcg(ent + (out ? 2 : 1));
            if (ps < 0)
                continue;
            uint8_t * h;
            uint8_t * c;
            if (o < g)
                h = hg + QML_CAST(uint64_t, hs) * p.gate_nb2 + o, c = QML_PTR_CAST(uint8_t *, p.cache_gate) + QML_CAST(uint64_t, ps) * pool_gate(p) + o;
            else if ((o -= g) < u)
                h = hu + QML_CAST(uint64_t, hs) * p.up_nb2 + o, c = QML_PTR_CAST(uint8_t *, p.cache_up) + QML_CAST(uint64_t, ps) * pool_up(p) + o;
            else
                o -= u, h = hd + QML_CAST(uint64_t, hs) * p.down_nb2 + o, c = QML_PTR_CAST(uint8_t *, p.cache_down) + QML_CAST(uint64_t, ps) * pool_down(p) + o;
            dst[q] = out ? h : c;
            v4[q] = *QML_PTR_CAST(const int4 *, out ? c : h);
        }
#pragma unroll
        for (uint32_t q = 0; q < k_copy_u; q++)
            if (dst[q])
                *QML_PTR_CAST(int4 *, dst[q]) = v4[q];
    }
}

//------------------------------------------------------------
//Func : copy_range
//16-byte pieces [i0, i1) of the copy list (cl: expert, slot) into the pools, as copy_k (k_copy_u reads a thread in flight);
//the block's threads
//  in: p; cl; i0, i1
// out: none (the pools)
//------------------------------------------------------------
__device__ void copy_range(const qml_tensor_moe_dec_t & p, const int32_t * cl, uint64_t i0, uint64_t i1)
{
    const uint64_t g = p.act == 4 ? 0 : QML_CAST(uint64_t, p.F) * p.gate_nb1, u = QML_CAST(uint64_t, p.F) * p.up_nb1, per = copy_per(p);
    const uint64_t step = blockDim.x;
    for (uint64_t j0 = i0 + threadIdx.x; j0 < i1; j0 += k_copy_u * step)
    {
        int4 v4[k_copy_u];
        uint8_t * dst[k_copy_u];
#pragma unroll
        for (uint32_t q = 0; q < k_copy_u; q++)
        {
            const uint64_t i = j0 + q * step;
            dst[q] = nullptr;
            if (i >= i1)
                continue;
            const uint64_t b = i * 16, k = b / per;
            uint64_t o = b - k * per;
            const uint32_t e = QML_CAST(uint32_t, __ldcg(cl + 2 * k)), v = QML_CAST(uint32_t, __ldcg(cl + 2 * k + 1));
            const uint8_t * src;
            if (o < g)
                src = QML_PTR_CAST(const uint8_t *, p.gate) + e * p.gate_nb2 + o, dst[q] = QML_PTR_CAST(uint8_t *, p.cache_gate) + v * pool_gate(p) + o;
            else if ((o -= g) < u)
                src = QML_PTR_CAST(const uint8_t *, p.up) + e * p.up_nb2 + o, dst[q] = QML_PTR_CAST(uint8_t *, p.cache_up) + v * pool_up(p) + o;
            else
                o -= u, src = QML_PTR_CAST(const uint8_t *, p.down) + e * p.down_nb2 + o, dst[q] = QML_PTR_CAST(uint8_t *, p.cache_down) + v * pool_down(p) + o;
            v4[q] = *QML_PTR_CAST(const int4 *, src);
        }
#pragma unroll
        for (uint32_t q = 0; q < k_copy_u; q++)
            if (dst[q])
                *QML_PTR_CAST(int4 *, dst[q]) = v4[q];
    }
}

//------------------------------------------------------------
//Func : take_pieces
//the block takes pieces of the call on the board (k_pb_next) and copies them until none are left, each counted done after
//its writes are visible to both GPUs
//  in: p; cl — the copy list; pb — the board; total — pieces of the call
// out: none
//------------------------------------------------------------
__device__ void take_pieces(const qml_tensor_moe_dec_t & p, const int32_t * cl, uint32_t * pb, uint32_t total, uint64_t n16)
{
    __shared__ uint32_t c;
    for (;;)
    {
        if (threadIdx.x == 0)
            c = atomicAdd(pb + k_pb_next, 1u);
        __syncthreads();
        const uint32_t pc = c;
        __syncthreads();
        if (pc >= total)
            break;
        const uint64_t i0 = QML_CAST(uint64_t, pc) * (k_piece_bytes / 16);
        copy_range(p, cl, i0, min(i0 + k_piece_bytes / 16, n16));
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0)
            atomicAdd(pb + k_pb_done, 1u);
    }
}

//------------------------------------------------------------
//Func : copyp_k
//copy_k with --expert-peer (qml_tensor_moe_dec_t.peer_board): the pieces this GPU takes, then block 0 waits until every
//piece is done (the other GPU's too) before the call goes on
//  in: p; w — the copy list
// out: none (the pools)
//------------------------------------------------------------
__global__ void __launch_bounds__(256) copyp_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    uint32_t * pb = p.peer_board;
    const uint32_t total = *QML_PTR_CAST(volatile uint32_t *, pb + k_pb_total);
    const uint64_t n16 = __ldcg(w.cl_n) * copy_per(p) / 16;
    take_pieces(p, w.cl, pb, total, n16);
    if (blockIdx.x == 0 && threadIdx.x == 0)
        while (*QML_PTR_CAST(volatile uint32_t *, pb + k_pb_done) < total)
            __nanosleep(200);
    __threadfence();
}

//------------------------------------------------------------
//Func : peer_k
//qml_tensor_moe_peer_copy on the other GPU: waits (at most about 2 s) until the calling GPU posted the call after the last
//one served, takes pieces as copyp_k, and the last block marks the call served
//  in: p; cl, cl_n — the call's copy list and its length (the calling GPU's workspace)
// out: none (the calling GPU's pools)
//------------------------------------------------------------
__global__ void __launch_bounds__(256) peer_k(qml_tensor_moe_dec_t p, const int32_t * cl, const uint32_t * cl_n)
{
    uint32_t * pb = p.peer_board;
    volatile uint32_t * vb = pb;
    const uint32_t want = vb[k_pb_served] + 1;
    __shared__ int ok;
    if (threadIdx.x == 0)
    {
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        ok = 1;
        while (QML_CAST(int32_t, vb[k_pb_seq] - want) < 0)
        {
            __nanosleep(500);
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            if (t1 - t0 > 2000000000ull)
            {
                ok = 0;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (ok)
        take_pieces(p, cl, pb, vb[k_pb_total], QML_CAST(uint64_t, *QML_PTR_CAST(const volatile uint32_t *, cl_n)) * copy_per(p) / 16);
    if (threadIdx.x == 0)
    {
        __threadfence_system();
        if (atomicAdd(pb + k_pb_blocks, 1u) == gridDim.x - 1)
        {
            pb[k_pb_blocks] = 0;
            vb[k_pb_served] = want;
            __threadfence_system();
        }
    }
}

//------------------------------------------------------------
//Func : xrow_bytes
//shared-memory bytes of one token's int8 row with its group scales and sums (gateup_k reads them from there: every warp of
//every block reads the whole row, and from L2 those reads all fall on the same lines; RTX 4090 Qwen3.5-35B-A3B, one token:
//gateup_k 46)
//  in: E — values of the row
// out: bytes (a multiple of 16)
//------------------------------------------------------------
__host__ __device__ constexpr size_t xrow_bytes(uint32_t E)
{
    return (QML_CAST(size_t, E) + QML_CAST(size_t, E) / 32 * 8 + 15) / 16 * 16;
}

//------------------------------------------------------------
//Func : stage_xrow
//one token's int8 row, group scales and sums into shared memory by cp.async (the whole block; the caller waits for its
//copies, stage_wait<0>, then syncs)
//  in: xq, xd, xs — the row; E; dst (16-byte aligned, xrow_bytes(E))
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void stage_xrow(const int8_t * xq, const float * xd, const float * xs, uint32_t E, uint8_t * dst)
{
    const uint32_t G = E / 32;
    for (uint32_t i = threadIdx.x; i < E / 16; i += blockDim.x)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(dst + 16u * i))), "l"(xq + 16u * i) : "memory");
    float * d = QML_PTR_CAST(float *, dst + E);
    if (G % 4 == 0 && QML_PTR_CAST(uintptr_t, xd) % 16 == 0 && QML_PTR_CAST(uintptr_t, xs) % 16 == 0)
        for (uint32_t i = threadIdx.x; i < G / 2; i += blockDim.x)
        {
            const float * src = i < G / 4 ? xd + 4 * i : xs + 4 * (i - G / 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(d + 4 * i))), "l"(src) : "memory");
        }
    else
        for (uint32_t i = threadIdx.x; i < G; i += blockDim.x)
            d[i] = __ldcg(xd + i), d[G + i] = __ldcg(xs + i);
}

//------------------------------------------------------------
//Func : gateup_k
//block (pair, 32 rows), a warp per row (1,024 threads): the pair's expert from the routing, stages its gate and up rows in shared memory (16-byte loads
//of the aligned span around them, W16), then silu(gate_e[r] . xn) * (up_e[r] . xn) on the int8 codes of the normed row
//(gdot, lane l taking the groups l, l + 32, ...), plus the expert biases and the activation (glu); warp 0 turns the
//block's 32 activations into one int8 group for down_k
//  in: p; w — workspace
// out: none
//------------------------------------------------------------
template <int T, bool W16, bool CPU> __global__ void __launch_bounds__(1024) gateup_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float a_sh[32];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint32_t rb = p.F / 32, pair = blockIdx.x / rb, gr = blockIdx.x % rb, s = pair / p.top_k;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + pair)), G = p.E / 32, r = gr * 32 + wi, rowb = p.E / bv * bb;
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;                                                    // the CPU's pair (cpu_wait_k gives its down rows)
    // the token's row in shared memory past the staged rows (xrow_bytes); act 4 stages the up row alone
    const uint32_t nr = p.act == 4 ? 1u : 2u;
    uint8_t * xrow = sm + (W16 ? QML_CAST(size_t, 32) * nr * stage_bytes(rowb) : 0);
    stage_xrow(w.xq + QML_CAST(uint64_t, s) * p.E, w.xd + QML_CAST(uint64_t, s) * G, w.xs + QML_CAST(uint64_t, s) * G, p.E, xrow);
    stage_commit();                                                    // group 1: the token's row (the whole block's)
    const int8_t * xq = QML_PTR_CAST(const int8_t *, xrow);
    const float * xd = QML_PTR_CAST(const float *, xrow + p.E), * xs = xd + G;
    const uint8_t * urow = exp_up(p, e) + QML_CAST(uint64_t, r) * p.up_nb1;
    const uint8_t * grow = p.act == 4 ? urow : exp_gate(p, e) + QML_CAST(uint64_t, r) * p.gate_nb1;   // act 4: no gate rows
    const bool ng = p.act == 4;                                        // act 4: up rows only (no gate dot)
    if constexpr (W16)
    {
        uint8_t * gs = sm + QML_CAST(size_t, wi) * nr * stage_bytes(rowb), * us = gs + (nr - 1) * stage_bytes(rowb);
        if (!ng)
            grow = stage_row_async(grow, gs, rowb, lane);
        urow = stage_row_async(urow, us, rowb, lane);
    }
    stage_commit();                                                    // group 2: the warp's rows
    // the token's row for every warp, then each warp on as soon as its own rows are in (not after the whole block's)
    stage_wait<1>();
    __syncthreads();
    stage_wait<0>();
    __syncwarp();
    float g = 0.0f, u = 0.0f;
    for (uint32_t q = lane; q < G; q += 32)
    {
        const uint32_t k0 = q * 32;
        const int4 a = QML_PTR_CAST(const int4 *, xq + k0)[0], b = QML_PTR_CAST(const int4 *, xq + k0)[1];
        const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const float dx = xd[q], sx = xs[q];
        if (!ng)
            g = __fadd_rn(g, gdot<T, !W16>(grow + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv, xv, dx, sx));
        u = __fadd_rn(u, gdot<T, !W16>(urow + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv, xv, dx, sx));
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0)
        a_sh[wi] = glu<CPU>(p, e, r, g, u);
    __syncthreads();
    if (wi == 0)
    {
        int8_t q;
        float d, sum;
        quant32(a_sh[lane], QML_CAST(int, lane), q, d, sum);
        w.aq[QML_CAST(uint64_t, pair) * p.F + gr * 32 + lane] = q;
        if (lane == 0)
            w.ad[QML_CAST(uint64_t, pair) * rb + gr] = d, w.as[QML_CAST(uint64_t, pair) * rb + gr] = sum;
    }
}

//------------------------------------------------------------
//Func : down_k
//block (rows r0 .. r0 + R - 1, token s): warp q takes the selected experts k = q, q + 4, ... (at most KW; lane l the groups
//l, l + 32, ... of F).
//W16: the warp's rows (R per expert) staged to shared memory first, 16-byte loads all in flight, then decoded from there;
//otherwise each step decodes the group of all R rows of the warp's experts first (KW R loads in flight). gdotc on the int8
//activations, then h[s][r] += w_0 y_0 + w_1 y_1 + ... (each product rounded, the sums in k order, as ggml's mul by the
//weights and its adds). Per row the same sums as one block per row: R rows per block cut the block count (the dispatch
//of E blocks per token took about half the kernel) and put more loads in flight per warp
//  in: KW — selected experts per warp (top_k <= 4 KW); p; w — workspace
// out: none
//------------------------------------------------------------
template <int T, int R, bool W16, uint32_t KW, bool CPU> __global__ void __launch_bounds__(k_threads) down_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    extern __shared__ __align__(16) uint8_t dsm[];
    __shared__ float y[R][k_warps * KW];
    const uint32_t r0 = blockIdx.x * R, s = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, G = p.F / 32;
    const uint32_t nk = p.top_k > wi ? min(KW, (p.top_k - wi + k_warps - 1) / k_warps) : 0;
    uint32_t pair[KW] = {}, e[KW] = {};
    bool cp[KW] = {};                                                   // the CPU's pairs: their rows from yb (cpu_wait_k)
    const uint8_t * row[KW][R];                                         // rows past E read row E - 1, not stored
    for (uint32_t kk = 0; kk < nk; kk++)
    {
        pair[kk] = s * p.top_k + wi + kk * k_warps;
        e[kk] = QML_CAST(uint32_t, __ldcg(w.ids + pair[kk]));
        if constexpr (CPU)
            cp[kk] = cpu_pair(p, e[kk]);
#pragma unroll
        for (int rr = 0; rr < R; rr++)
            row[kk][rr] = exp_down(p, e[kk]) + QML_CAST(uint64_t, min(r0 + rr, p.E - 1)) * p.down_nb1;
    }
    // the token's pairs' int8 activations, scales and sums in shared memory past the staged rows (xrow_bytes each; every
    // block reads all of them)
    const size_t ab = xrow_bytes(p.F);
    uint8_t * arow = dsm + (W16 ? QML_CAST(size_t, k_warps) * ((p.top_k + k_warps - 1) / k_warps) * R * stage_bytes(p.F / bv * bb) : 0);
    for (uint32_t k = 0; k < p.top_k; k++)
    {
        const uint64_t pk = QML_CAST(uint64_t, s) * p.top_k + k;
        stage_xrow(w.aq + pk * p.F, w.ad + pk * G, w.as + pk * G, p.F, arow + k * ab);
    }
    stage_commit();                                                    // group 1: the activations (the whole block's)
    if constexpr (W16)
    {
        const uint32_t rowb = p.F / bv * bb, sb = stage_bytes(rowb), nkw = (p.top_k + k_warps - 1) / k_warps;
        for (uint32_t kk = 0; kk < nk; kk++)
            if (!CPU || !cp[kk])
#pragma unroll
                for (int rr = 0; rr < R; rr++)
                    row[kk][rr] = stage_row_async(row[kk][rr], dsm + QML_CAST(size_t, (wi * nkw + kk) * R + rr) * sb, rowb, lane);
    }
    stage_commit();                                                    // group 2: the warp's rows
    // the activations for every warp, then each warp on as soon as its own rows are in
    stage_wait<1>();
    __syncthreads();
    stage_wait<0>();
    __syncwarp();
    float acc[KW][R];
#pragma unroll
    for (uint32_t kk = 0; kk < KW; kk++)
#pragma unroll
        for (int rr = 0; rr < R; rr++)
            acc[kk][rr] = 0.0f;
    for (uint32_t q = lane; q < G; q += 32)
    {
        const uint32_t k0 = q * 32;
        const uint64_t go = QML_CAST(uint64_t, k0 / bv) * bb;
        gw_t wd[KW][W16 ? 1 : R];
        if constexpr (!W16)
#pragma unroll
            for (uint32_t kk = 0; kk < KW; kk++)
                if (kk < nk && (!CPU || !cp[kk]))
#pragma unroll
                    for (int rr = 0; rr < R; rr++)
                        wd[kk][rr] = gdec<T>(row[kk][rr] + go, k0 % bv);
#pragma unroll
        for (uint32_t kk = 0; kk < KW; kk++)
            if (kk < nk && (!CPU || !cp[kk]))
            {
                const uint8_t * ak = arow + (pair[kk] - s * p.top_k) * ab;
                const int4 a = QML_PTR_CAST(const int4 *, ak + k0)[0], b = QML_PTR_CAST(const int4 *, ak + k0)[1];
                const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                const float dx = QML_PTR_CAST(const float *, ak + p.F)[q], sx = QML_PTR_CAST(const float *, ak + p.F)[G + q];
#pragma unroll
                for (int rr = 0; rr < R; rr++)
                    if constexpr (W16)
                        acc[kk][rr] = __fadd_rn(acc[kk][rr], gdotc<T>(gdec<T, false>(row[kk][rr] + go, k0 % bv), xv, dx, sx));
                    else
                        acc[kk][rr] = __fadd_rn(acc[kk][rr], gdotc<T>(wd[kk][rr], xv, dx, sx));
            }
    }
#pragma unroll
    for (uint32_t kk = 0; kk < KW; kk++)
        if (kk < nk)
#pragma unroll
            for (int rr = 0; rr < R; rr++)
            {
                const float v = warp_sum(acc[kk][rr]);
                const uint32_t r = min(r0 + rr, p.E - 1);
                if constexpr (CPU)
                {
                    if (lane == 0)
                        y[rr][wi + kk * k_warps] = cp[kk] ? __ldcg(w.yb + QML_CAST(uint64_t, pair[kk]) * p.E + r)
                                                          : p.down_b ? __fadd_rn(v, p.down_b[QML_CAST(uint64_t, e[kk]) * p.E + r]) : v;
                }
                else if (lane == 0)
                    y[rr][wi + kk * k_warps] = p.down_b ? __fadd_rn(v, p.down_b[QML_CAST(uint64_t, e[kk]) * p.E + r]) : v;
            }
    __syncthreads();
    const uint32_t r = r0 + threadIdx.x;
    if (threadIdx.x < R && r < p.E && p.exp_out_norm)
    {
        // each pair's row whole first (ybnorm_k, then wsum_k adds the weighted sum)
        for (uint32_t k = 0; k < p.top_k; k++)
            w.yb[(QML_CAST(uint64_t, s) * p.top_k + k) * p.E + r] = y[threadIdx.x][k];
    }
    else if (threadIdx.x < R && r < p.E)
    {
        float o = 0.0f;
        for (uint32_t k = 0; k < p.top_k; k++)
        {
            const float t = __fmul_rn(y[threadIdx.x][k], __ldcg(w.wts + QML_CAST(uint64_t, s) * p.top_k + k));
            o = k ? __fadd_rn(o, t) : t;
        }
        float * h = p.h + QML_CAST(uint64_t, s) * p.h_rs + r;
        *h = __fadd_rn(*h, o);
    }
}

//------------------------------------------------------------
//Func : down_pipe_k
//token-major down of the devices with moe_down_pipe (down_pipe_ok), top_k K: no more blocks than the SMs hold at once. Warp k
//takes the selected expert k and walks the block's rows H a step: H 2 (F 512) lanes 0 - 15 the first row, 16 - 31 the second,
//lane l the group l % 16; H 1 one row, lane l the group l (NG 2, F up to 2,048: l + 32 too). The rows are staged by cp.async k_pipe steps ahead (each row at its own offset within 16 bytes: rows of any
//length, Q6_K's 420 bytes too); the pair's int8 activations stay in registers. Then
//h += w_0 y_0 + w_1 y_1 + ... as down_k. The same bits as down_k: a group's sum a lane, the same butterfly. down_k on 20 SMs
//ran its 512 blocks in three waves, each staging all activations and waiting for its rows before any product
//  in: H — rows a step; K — selected experts; NG — most groups a lane takes of a row; p; w
// out: none
//------------------------------------------------------------
constexpr uint32_t k_pipe = 4;             // steps of rows in flight or in use
constexpr uint32_t k_pipe_rows = 64;       // most rows a block takes
constexpr uint32_t k_pipe_blocks = 5;      // most blocks an SM (shared memory K x 4 x H rows each); fewer where a block would take under k_pipe steps
template <int T, uint32_t H, uint32_t K, uint32_t NG> __global__ void __launch_bounds__(32 * K) down_pipe_k(qml_tensor_moe_dec_t p, ws_t w)
{
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float y[k_pipe_rows][K];
    __shared__ float wt[K];
    const uint32_t lane = threadIdx.x & 31, k = threadIdx.x >> 5, g = H == 2 ? lane & 15 : lane, half = H == 2 ? lane >> 4 : 0, G = p.F / 32;
    const uint32_t rowb = p.F / bv * bb, sb = stage_bytes(rowb), T1 = p.E / H;       // T1: steps of a token
    const uint32_t per = gridDim.x / p.S, s = blockIdx.x / per, b = blockIdx.x % per;   // block b of token s
    const uint32_t n0 = b * T1 / per, n1 = (b + 1) * T1 / per;                       // steps n: rows H n .. H n + H - 1
    uint8_t * ring = sm + QML_CAST(size_t, k) * k_pipe * H * sb;
    // before the wait: the routing's ids (written two or more kernels back in this stream, done before the kernel ahead let
    // this one start) and the weights; the activations and the routing weights after it
    const uint32_t pair = s * p.top_k + k, e = QML_CAST(uint32_t, __ldcg(w.ids + pair));
    const uint8_t * base = exp_down(p, e);
    auto ra = [&](uint32_t r) {                                       // row r's offset within 16 bytes
        return QML_CAST(uint32_t, (QML_PTR_CAST(uintptr_t, base) + QML_CAST(uint64_t, r) * p.down_nb1) & 15u);
    };
    auto fetch = [&](uint32_t n) {
        const uint32_t a0 = ra(H * n), a1 = H == 2 ? ra(H * n + 1) : 0u, m0 = (a0 + rowb + 15u) / 16u, m1 = H == 2 ? (a1 + rowb + 15u) / 16u : 0u;
        const uint8_t * src0 = base + QML_CAST(uint64_t, H * n) * p.down_nb1 - a0, * src1 = src0 + a0 + p.down_nb1 - a1;
        uint8_t * dst = ring + ((n - n0) % k_pipe) * H * sb;
        for (uint32_t i = lane; i < m0 + m1; i += 32)
        {
            const uint32_t h = i >= m0, c = i - h * m0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(dst + h * sb + 16u * c))), "l"((h ? src1 : src0) + 16u * c) : "memory");
        }
    };
    for (uint32_t n = n0; n < n0 + k_pipe - 1; n++)
    {
        if (n < n1)
            fetch(n);
        stage_commit();
    }
    qml_tensor_griddep_wait();
    bool on[NG];                                                       // the lane has a q-th group
    int xv[NG][8];
    float dx[NG], sx[NG];
#pragma unroll
    for (uint32_t q = 0; q < NG; q++)
    {
        on[q] = H == 2 || g + 32 * q < G;
        const uint32_t gx = on[q] ? g + 32 * q : 0;
        const int4 * aq = QML_PTR_CAST(const int4 *, w.aq + QML_CAST(uint64_t, pair) * p.F + gx * 32);
        const int4 xa = aq[0], xb = aq[1];
        xv[q][0] = xa.x, xv[q][1] = xa.y, xv[q][2] = xa.z, xv[q][3] = xa.w, xv[q][4] = xb.x, xv[q][5] = xb.y, xv[q][6] = xb.z, xv[q][7] = xb.w;
        dx[q] = w.ad[QML_CAST(uint64_t, pair) * G + gx], sx[q] = w.as[QML_CAST(uint64_t, pair) * G + gx];
    }
    if (lane == 0)
        wt[k] = __ldcg(w.wts + pair);
    for (uint32_t n = n0; n < n1; n++)
    {
        if (n + k_pipe - 1 < n1)
            fetch(n + k_pipe - 1);
        stage_commit();
        stage_wait<k_pipe - 1>();
        __syncwarp();
        const uint8_t * row = ring + (((n - n0) % k_pipe) * H + half) * sb + ra(H * n + half);
        float v = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < NG; q++)
            if (on[q])
                v = __fadd_rn(v, gdotc<T>(gdec<T, false>(row + (g + 32 * q) * 32 / bv * bb, (g + 32 * q) * 32 % bv), xv[q], dx[q], sx[q]));
#pragma unroll
        for (int o = H == 2 ? 8 : 16; o > 0; o >>= 1)                  // warp_sum (H 2: of 16 groups)
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (g == 0)
            y[(n - n0) * H + half][k] = v;
        __syncwarp();                                                  // the step's rows read before the next copies land there
    }
    __syncthreads();
    const uint32_t r = threadIdx.x;
    if (r < H * (n1 - n0))
    {
        float o = __fmul_rn(y[r][0], wt[0]);
#pragma unroll
        for (uint32_t c = 1; c < K; c++)
            o = __fadd_rn(o, __fmul_rn(y[r][c], wt[c]));
        float * h = p.h + QML_CAST(uint64_t, s) * p.h_rs + n0 * H + r;
        *h = __fadd_rn(*h, o);
    }
}

//------------------------------------------------------------
//Func : down_pair_k
//token-major down with exp_out_norm: block (pair, 32 rows), a warp per row: the pair's activations staged once in shared
//memory, the warp's row staged (16-byte loads), the sum of down_k's warp for that row (lane groups l, l + 32, ..., a
//butterfly) into yb for ybnorm_k and wsum_k (the same bits as down_k's rows; the CPU's pairs: their rows in yb already)
//  in: p; w
// out: none (w.yb)
//------------------------------------------------------------
template <int T, bool CPU> __global__ void __launch_bounds__(1024) down_pair_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    extern __shared__ __align__(16) uint8_t sm[];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, G = p.F / 32, rowb = p.F / bv * bb, sb = stage_bytes(rowb);
    const uint32_t rb = p.E / 32, pair = blockIdx.x / rb, r = (blockIdx.x % rb) * 32 + wi;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + pair));
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;
    uint8_t * arow = sm + QML_CAST(size_t, 32) * sb;
    stage_xrow(w.aq + QML_CAST(uint64_t, pair) * p.F, w.ad + QML_CAST(uint64_t, pair) * G, w.as + QML_CAST(uint64_t, pair) * G, p.F, arow);
    stage_commit();                                                    // group 1: the pair's activations
    const uint8_t * dr = stage_row_async(exp_down(p, e) + QML_CAST(uint64_t, r) * p.down_nb1, sm + QML_CAST(size_t, wi) * sb, rowb, lane);
    stage_commit();                                                    // group 2: the warp's row
    stage_wait<1>();
    __syncthreads();
    stage_wait<0>();
    __syncwarp();
    const float * af = QML_PTR_CAST(const float *, arow + p.F);
    float acc = 0.0f;
    for (uint32_t q = lane; q < G; q += 32)
    {
        const uint32_t k0 = q * 32;
        const int4 a = QML_PTR_CAST(const int4 *, arow + k0)[0], b = QML_PTR_CAST(const int4 *, arow + k0)[1];
        const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        acc = __fadd_rn(acc, gdotc<T>(gdec<T, false>(dr + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv), xv, af[q], af[G + q]));
    }
    const float v = warp_sum(acc);
    if (lane == 0)
        w.yb[QML_CAST(uint64_t, pair) * p.E + r] = p.down_b ? __fadd_rn(v, p.down_b[QML_CAST(uint64_t, e) * p.E + r]) : v;
}

//------------------------------------------------------------
//Func : mx4_perm
//PTX prmt in its default mode: byte n of the result is the byte of { 0x0C080604, 0x03020100 } picked by bits 0..2 of selector
//nibble n, or that byte's sign spread over the byte when bit 3 is set (0 here: the table holds the doubled E2M1 magnitudes
//{ 0, 1, 2, 3, 4, 6, 8, 12 }, all positive); __byte_perm ignores bit 3 and costs a mask of the selector
//  in: sel — four E2M1 codes in the low 16 bits
// out: the magnitudes of the codes without the sign bit, 0 for the others
//------------------------------------------------------------
__device__ __forceinline__ uint32_t mx4_perm(uint32_t sel)
{
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(0x03020100u), "r"(0x0C080604u), "r"(sel));
    return d;
}

//------------------------------------------------------------
//Func : mx4_x
//a 32-value group of int8 inputs (xv: values 4 i .. 4 i + 3 in word i, 16 + 4 i .. in word 4 + i) in the nibble order of an
//MXFP4 block's code words: word 2 i the values 4 i, 16 + 4 i, 4 i + 1, 17 + 4 i, word 2 i + 1 the values 4 i + 2, 18 + 4 i,
//4 i + 3, 19 + 4 i (bytes 0, 1 and 2, 3 of code word i, low nibble first)
//  in: xv; xp (out) — 8 words
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mx4_x(const int * xv, uint32_t * xp)
{
#pragma unroll
    for (int i = 0; i < 4; i++)
        xp[2 * i] = __byte_perm(QML_CAST(uint32_t, xv[i]), QML_CAST(uint32_t, xv[4 + i]), 0x5140u),
        xp[2 * i + 1] = __byte_perm(QML_CAST(uint32_t, xv[i]), QML_CAST(uint32_t, xv[4 + i]), 0x7362u);
}

//------------------------------------------------------------
//Func : mx4_dot
//one MXFP4 block (17 bytes at any alignment: the 5 aligned words around it, as gdec reads it) times a 32-value group of int8
//inputs in the codes' order (mx4_x): mx4_perm of the codes gives the magnitudes of the positive values, of the codes with bit 3
//flipped those of the negative values, so the exact integer sum is pos . x - neg . x without decoding the signs; then gscale's
//fp32 steps (the same bits as gdotc(gdec): 7 operations a code word where e2m1x8 took 13 and a mask a permute)
//  in: G — loads through the read-only path (global memory only); blk; xp; dx — the inputs' scale
// out: sum of w_i x_i over the group
//------------------------------------------------------------
template <bool G> __device__ __forceinline__ float mx4_dot(const uint8_t * blk, const uint32_t * xp, float dx)
{
    const uintptr_t ad = QML_PTR_CAST(uintptr_t, blk);
    const uint32_t * w4 = QML_PTR_CAST(const uint32_t *, ad & ~QML_CAST(uintptr_t, 3));
    const uint32_t sh = QML_CAST(uint32_t, ad & 3u) * 8u;
    uint32_t wv[5];
#pragma unroll
    for (int i = 0; i < 5; i++)
        wv[i] = G ? __ldg(w4 + i) : w4[i];
    int sp = 0, sn = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const uint32_t v = __funnelshift_rc(wv[i], wv[i + 1], sh + 8u), vn = v ^ 0x88888888u;
        sp = __dp4a(QML_CAST(int, mx4_perm(v)), QML_CAST(int, xp[2 * i]), sp);
        sn = __dp4a(QML_CAST(int, mx4_perm(vn)), QML_CAST(int, xp[2 * i]), sn);
        sp = __dp4a(QML_CAST(int, mx4_perm(v >> 16)), QML_CAST(int, xp[2 * i + 1]), sp);
        sn = __dp4a(QML_CAST(int, mx4_perm(vn >> 16)), QML_CAST(int, xp[2 * i + 1]), sn);
    }
    const float a = e8m0_half(QML_CAST(uint8_t, __funnelshift_rc(wv[0], wv[1], sh) & 0xFFu));
    return __fmul_rn(__fmul_rn(a, dx), QML_CAST(float, sp - sn));
}

//------------------------------------------------------------
//Func : gateup_rows_k
//token-major gate and up in small blocks: block (pair, 32 rows) of 8 warps, warp w the rows 4 w .. 4 w + 3: the token's row
//staged once in shared memory, the weight rows read straight from memory (their loads issued together), many blocks on an SM
//hiding the reads; per row the same sums as gateup_k (lane groups l, l + 32, ..., a butterfly), the activation and the int8
//group of the 32 rows (the same bits). PART (qml_tensor_moe_decode_split): 0 every pair; 1 the pairs of experts the cache had
//(not on cache_k's copy list); 2 the pairs of the copied experts only, the grid looping over the blocks
//  in: p; w
// out: none (w.aq / ad / as)
//------------------------------------------------------------
constexpr uint32_t k_rows_warp = 4;
template <int T, bool CPU> __device__ __forceinline__ void gateup_rows_one(const qml_tensor_moe_dec_t & p, const ws_t & w, uint32_t blk, int part)
{
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv, RW = k_rows_warp;
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float a_sh[32];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint32_t rb = p.F / 32, pair = blk / rb, gr = blk % rb, s = pair / p.top_k, G = p.E / 32;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + pair));
    if (part && ((__ldcg(w.cm + (e >> 5)) >> (e & 31)) & 1u) != QML_CAST(uint32_t, part == 2))
        return;                                                        // part 1: the copied experts' pairs later; part 2: only those
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;
    stage_xrow(w.xq + QML_CAST(uint64_t, s) * p.E, w.xd + QML_CAST(uint64_t, s) * G, w.xs + QML_CAST(uint64_t, s) * G, p.E, sm);
    stage_commit();
    const bool ng = p.act == 4;                                        // act 4: up rows only
    const uint8_t * urow[RW], * grow[RW];
#pragma unroll
    for (uint32_t c = 0; c < RW; c++)
    {
        const uint32_t r = gr * 32 + wi * RW + c;
        urow[c] = exp_up(p, e) + QML_CAST(uint64_t, r) * p.up_nb1;
        grow[c] = ng ? urow[c] : exp_gate(p, e) + QML_CAST(uint64_t, r) * p.gate_nb1;
    }
    stage_wait<0>();
    __syncthreads();
    const int8_t * xq = QML_PTR_CAST(const int8_t *, sm);
    const float * xd = QML_PTR_CAST(const float *, sm + p.E), * xs = xd + G;
    float g[RW], u[RW];
#pragma unroll
    for (uint32_t c = 0; c < RW; c++)
        g[c] = 0.0f, u[c] = 0.0f;
    for (uint32_t q = lane; q < G; q += 32)
    {
        const uint32_t k0 = q * 32;
        const uint64_t go = QML_CAST(uint64_t, k0 / bv) * bb;
        gw_t wu[RW];
#pragma unroll
        for (uint32_t c = 0; c < RW; c++)
            wu[c] = gdec<T>(urow[c] + go, k0 % bv);
        const int4 a = QML_PTR_CAST(const int4 *, xq + k0)[0], b = QML_PTR_CAST(const int4 *, xq + k0)[1];
        const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const float dx = xd[q], sx = xs[q];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800                     // small_blocks: MXFP4 by mx4_dot (the same bits)
        if constexpr (T == QML_TENSOR_T_MXFP4)
        {
            uint32_t xp[8];
            mx4_x(xv, xp);
#pragma unroll
            for (uint32_t c = 0; c < RW; c++)
            {
                if (!ng)
                    g[c] = __fadd_rn(g[c], mx4_dot<true>(grow[c] + go, xp, dx));
                u[c] = __fadd_rn(u[c], mx4_dot<true>(urow[c] + go, xp, dx));
            }
            continue;
        }
#endif
#pragma unroll
        for (uint32_t c = 0; c < RW; c++)
        {
            if (!ng)
                g[c] = __fadd_rn(g[c], gdot<T>(grow[c] + go, k0 % bv, xv, dx, sx));
            u[c] = __fadd_rn(u[c], gdotc<T>(wu[c], xv, dx, sx));
        }
    }
#pragma unroll
    for (uint32_t c = 0; c < RW; c++)
    {
        const float gs = warp_sum(g[c]), us = warp_sum(u[c]);
        if (lane == 0)
            a_sh[wi * RW + c] = glu<CPU>(p, e, gr * 32 + wi * RW + c, gs, us);
    }
    __syncthreads();
    if (wi == 0)
    {
        int8_t q;
        float d, sum;
        quant32(a_sh[lane], QML_CAST(int, lane), q, d, sum);
        w.aq[QML_CAST(uint64_t, pair) * p.F + gr * 32 + lane] = q;
        if (lane == 0)
            w.ad[QML_CAST(uint64_t, pair) * rb + gr] = d, w.as[QML_CAST(uint64_t, pair) * rb + gr] = sum;
    }
}
template <int T, bool CPU, int PART> __global__ void __launch_bounds__(256) gateup_rows_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    if constexpr (PART < 2)
        gateup_rows_one<T, CPU>(p, w, blockIdx.x, PART);
    else
        for (uint32_t b = blockIdx.x; b < p.S * p.top_k * (p.F / 32); b += gridDim.x)
        {
            gateup_rows_one<T, CPU>(p, w, b, PART);
            __syncthreads();                                           // the staged row and a_sh before the next block's
        }
}

//------------------------------------------------------------
//Func : gateup_half_k
//token-major up rows of short rows without a gate (act 4, E / 32 a multiple of 16, E up to 2,048: Mistral 5's 1,536-value latent
//rows) as gateup_rows_k but a half warp a row: block (pair, 32 rows) of 8 warps, warp w the rows 4 w .. 4 w + 3, half warp h the
//rows 4 w + h and 4 w + 2 + h, its 16 lanes the groups l, l + 16, ... (every lane the same count: 3 of 48, where 32 lanes a row
//left half of them idle on the second group); per row the sum of the 16 lanes by a butterfly, the activation and the int8 group
//of the 32 rows as gateup_rows_k (the sums in another order than gateup_rows_k's)
//  in: p; w
// out: none (w.aq / ad / as)
//------------------------------------------------------------
template <int T, bool CPU, uint32_t RH> __global__ void __launch_bounds__(512 / RH) gateup_half_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;              // RH rows a half warp, 16 / RH warps the block's 32 rows
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float a_sh[32];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, hl = lane & 15, hw = lane >> 4;
    const uint32_t rb = p.F / 32, blk = blockIdx.x, pair = blk / rb, gr = blk % rb, s = pair / p.top_k, G = p.E / 32;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + pair));
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;
    stage_xrow(w.xq + QML_CAST(uint64_t, s) * p.E, w.xd + QML_CAST(uint64_t, s) * G, w.xs + QML_CAST(uint64_t, s) * G, p.E, sm);
    stage_commit();
    const uint8_t * urow[RH];
    uint32_t rr[RH];
#pragma unroll
    for (uint32_t c = 0; c < RH; c++)
    {
        rr[c] = gr * 32 + wi * 2 * RH + 2 * c + hw;
        urow[c] = exp_up(p, e) + QML_CAST(uint64_t, rr[c]) * p.up_nb1;
    }
    stage_wait<0>();
    __syncthreads();
    const int8_t * xq = QML_PTR_CAST(const int8_t *, sm);
    const float * xd = QML_PTR_CAST(const float *, sm + p.E), * xs = xd + G;
    float u[RH];
#pragma unroll
    for (uint32_t c = 0; c < RH; c++)
        u[c] = 0.0f;
    for (uint32_t q = hl; q < G; q += 16)
    {
        const uint32_t k0 = q * 32;
        const uint64_t go = QML_CAST(uint64_t, k0 / bv) * bb;
        const int4 a = QML_PTR_CAST(const int4 *, xq + k0)[0], b = QML_PTR_CAST(const int4 *, xq + k0)[1];
        const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        const float dx = xd[q], sx = xs[q];
        if constexpr (T == QML_TENSOR_T_MXFP4)
        {
            uint32_t xp[8];
            mx4_x(xv, xp);
#pragma unroll
            for (uint32_t c = 0; c < RH; c++)
                u[c] = __fadd_rn(u[c], mx4_dot<true>(urow[c] + go, xp, dx));
        }
        else
        {
            gw_t wu[RH];
#pragma unroll
            for (uint32_t c = 0; c < RH; c++)
                wu[c] = gdec<T>(urow[c] + go, k0 % bv);
#pragma unroll
            for (uint32_t c = 0; c < RH; c++)
                u[c] = __fadd_rn(u[c], gdotc<T>(wu[c], xv, dx, sx));
        }
    }
    // the half warp's row sums by one tree (warp_sums: the bits of a butterfly each), then row c's activation on lane c 16 / RH
    // of the half warp
    const float v = warp_sums<16>(u);
    if (hl % (16 / RH) == 0)
    {
        const uint32_t r = gr * 32 + wi * 2 * RH + 2 * (hl / (16 / RH)) + hw;
        a_sh[r - gr * 32] = glu<CPU>(p, e, r, 0.0f, v);
    }
    __syncthreads();
    if (wi == 0)
    {
        int8_t q;
        float d, sum;
        quant32(a_sh[lane], QML_CAST(int, lane), q, d, sum);
        w.aq[QML_CAST(uint64_t, pair) * p.F + gr * 32 + lane] = q;
        if (lane == 0)
            w.ad[QML_CAST(uint64_t, pair) * rb + gr] = d, w.as[QML_CAST(uint64_t, pair) * rb + gr] = sum;
    }
}

//------------------------------------------------------------
//Func : down_rows_k
//token-major down with exp_out_norm in small blocks: block (pair, 32 rows) of 8 warps, warp w the rows 4 w .. 4 w + 3: the
//pair's activations staged once in shared memory, the weight rows read straight from memory; per row the sum of down_k's warp
//(lane groups l, l + 32, ..., a butterfly) into yb for ybnorm_k and wsum_k (the same bits; the CPU's pairs: in yb already).
//PART as gateup_rows_k
//  in: p; w
// out: none (w.yb)
//------------------------------------------------------------
template <int T, bool CPU> __device__ __forceinline__ void down_rows_one(const qml_tensor_moe_dec_t & p, const ws_t & w, uint32_t blk, int part)
{
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv, RW = k_rows_warp;
    extern __shared__ __align__(16) uint8_t sm[];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, G = p.F / 32;
    const uint32_t rb = p.E / 32, pair = blk / rb, r0 = (blk % rb) * 32 + wi * RW;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + pair));
    if (part && ((__ldcg(w.cm + (e >> 5)) >> (e & 31)) & 1u) != QML_CAST(uint32_t, part == 2))
        return;
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;
    stage_xrow(w.aq + QML_CAST(uint64_t, pair) * p.F, w.ad + QML_CAST(uint64_t, pair) * G, w.as + QML_CAST(uint64_t, pair) * G, p.F, sm);
    stage_commit();
    const uint8_t * row[RW];
#pragma unroll
    for (uint32_t c = 0; c < RW; c++)
        row[c] = exp_down(p, e) + QML_CAST(uint64_t, r0 + c) * p.down_nb1;
    stage_wait<0>();
    __syncthreads();
    const float * af = QML_PTR_CAST(const float *, sm + p.F);
    float acc[RW];
#pragma unroll
    for (uint32_t c = 0; c < RW; c++)
        acc[c] = 0.0f;
    for (uint32_t q = lane; q < G; q += 32)
    {
        const uint32_t k0 = q * 32;
        const uint64_t go = QML_CAST(uint64_t, k0 / bv) * bb;
        const int4 a = QML_PTR_CAST(const int4 *, sm + k0)[0], b = QML_PTR_CAST(const int4 *, sm + k0)[1];
        const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
        if constexpr (T == QML_TENSOR_T_MXFP4)
        {
            uint32_t xp[8];
            mx4_x(xv, xp);
            const float dx = af[q];
#pragma unroll
            for (uint32_t c = 0; c < RW; c++)
                acc[c] = __fadd_rn(acc[c], mx4_dot<true>(row[c] + go, xp, dx));
        }
        else
        {
            gw_t wd[RW];
#pragma unroll
            for (uint32_t c = 0; c < RW; c++)
                wd[c] = gdec<T>(row[c] + go, k0 % bv);
#pragma unroll
            for (uint32_t c = 0; c < RW; c++)
                acc[c] = __fadd_rn(acc[c], gdotc<T>(wd[c], xv, af[q], af[G + q]));
        }
    }
    const float v = warp_sums(acc);                                    // the rows' sums by one tree (the bits of warp_sum each)
    if (lane % (32 / RW) == 0)
    {
        const uint32_t c = lane / (32 / RW);
        w.yb[QML_CAST(uint64_t, pair) * p.E + r0 + c] = p.down_b ? __fadd_rn(v, p.down_b[QML_CAST(uint64_t, e) * p.E + r0 + c]) : v;
    }
}
template <int T, bool CPU, int PART> __global__ void __launch_bounds__(256) down_rows_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    if constexpr (PART < 2)
        down_rows_one<T, CPU>(p, w, blockIdx.x, PART);
    else
        for (uint32_t b = blockIdx.x; b < p.S * p.top_k * (p.E / 32); b += gridDim.x)
        {
            down_rows_one<T, CPU>(p, w, b, PART);
            __syncthreads();                                           // the staged activations before the next block's
        }
}

//------------------------------------------------------------
//Func : gateup_em_k
//expert-major gate and up: block (used expert i, 32 rows), a warp per row: the rows staged as in gateup_k, each 32-value
//group decoded once (gdec) and used for every (token, k) pair of the expert, 4 pairs at a time; per pair the same sums,
//SwiGLU and int8 group as gateup_k (the same bits)
//  in: p; w — workspace (expert lists)
// out: none
//------------------------------------------------------------
template <int T, bool W16, bool CPU> __global__ void __launch_bounds__(1024) gateup_em_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    constexpr int PJ = 4;
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float a_sh[PJ][32];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint32_t rb = p.F / 32, i = blockIdx.x / rb, gr = blockIdx.x % rb;
    if (QML_CAST(int, i) >= __ldcg(w.nu))
        return;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.eu + i)), j0 = QML_CAST(uint32_t, __ldcg(w.eo + i)), j1 = QML_CAST(uint32_t, __ldcg(w.eo + i + 1));
    const uint32_t G = p.E / 32, r = gr * 32 + wi, rowb = p.E / bv * bb;
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;                                                    // the CPU's expert
    const uint8_t * urow = exp_up(p, e) + QML_CAST(uint64_t, r) * p.up_nb1;
    const uint8_t * grow = p.act == 4 ? urow : exp_gate(p, e) + QML_CAST(uint64_t, r) * p.gate_nb1;   // act 4: no gate rows
    if constexpr (W16)
    {
        uint8_t * gs = sm + QML_CAST(size_t, wi) * 2 * stage_bytes(rowb), * us = gs + stage_bytes(rowb);
        grow = stage_row(grow, gs, rowb, lane);
        urow = stage_row(urow, us, rowb, lane);
        __syncwarp();
    }
    for (uint32_t c0 = j0; c0 < j1; c0 += PJ)
    {
        const uint32_t nj = min(QML_CAST(uint32_t, PJ), j1 - c0);
        uint32_t pr[PJ];
        float g[PJ], u[PJ];
#pragma unroll
        for (int j = 0; j < PJ; j++)
            pr[j] = j < QML_CAST(int, nj) ? QML_CAST(uint32_t, __ldcg(w.ep + c0 + j)) : 0u, g[j] = 0.0f, u[j] = 0.0f;
        for (uint32_t q = lane; q < G; q += 32)
        {
            const uint32_t k0 = q * 32;
            const gw_t wg = gdec<T, !W16>(grow + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv), wu = gdec<T, !W16>(urow + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv);
#pragma unroll
            for (int j = 0; j < PJ; j++)
            {
                if (j >= QML_CAST(int, nj))
                    break;
                const uint32_t s = pr[j] / p.top_k;
                const int8_t * xq = w.xq + QML_CAST(uint64_t, s) * p.E;
                const int4 a = __ldcg(QML_PTR_CAST(const int4 *, xq + k0)), b = __ldcg(QML_PTR_CAST(const int4 *, xq + k0) + 1);
                const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                const float dx = __ldcg(w.xd + QML_CAST(uint64_t, s) * G + q), sx = __ldcg(w.xs + QML_CAST(uint64_t, s) * G + q);
                g[j] = __fadd_rn(g[j], gdotc<T>(wg, xv, dx, sx));
                u[j] = __fadd_rn(u[j], gdotc<T>(wu, xv, dx, sx));
            }
        }
#pragma unroll
        for (int j = 0; j < PJ; j++)
        {
            if (j >= QML_CAST(int, nj))
                break;
            const float gs = warp_sum(g[j]), us = warp_sum(u[j]);
            if (lane == 0)
                a_sh[j][wi] = glu<CPU>(p, e, r, gs, us);
        }
        __syncthreads();
        if (wi < nj)
        {
            int8_t q;
            float d, sum;
            quant32(a_sh[wi][lane], QML_CAST(int, lane), q, d, sum);
            w.aq[QML_CAST(uint64_t, pr[wi]) * p.F + gr * 32 + lane] = q;
            if (lane == 0)
                w.ad[QML_CAST(uint64_t, pr[wi]) * rb + gr] = d, w.as[QML_CAST(uint64_t, pr[wi]) * rb + gr] = sum;
        }
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : down_em_k
//expert-major down: block (used expert i, 4 rows), a warp per row: each 32-value group of the row decoded once and used
//for every pair of the expert, 8 at a time; per pair the sum of down_k (lane groups in order, a butterfly) into yb
//  in: p; w
// out: none
//------------------------------------------------------------
template <int T, bool CPU> __global__ void __launch_bounds__(k_threads) down_em_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    constexpr int PJ = 8;
    const uint32_t i = blockIdx.x, lane = threadIdx.x & 31, r = blockIdx.y * k_warps + (threadIdx.x >> 5), G = p.F / 32;
    if (QML_CAST(int, i) >= __ldcg(w.nu))
        return;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.eu + i)), j0 = QML_CAST(uint32_t, __ldcg(w.eo + i)), j1 = QML_CAST(uint32_t, __ldcg(w.eo + i + 1));
    if constexpr (CPU)
        if (cpu_pair(p, e))
            return;                                                    // the CPU's expert: its rows in yb (cpu_wait_k)
    const uint8_t * dr = exp_down(p, e) + QML_CAST(uint64_t, r) * p.down_nb1;
    for (uint32_t c0 = j0; c0 < j1; c0 += PJ)
    {
        const uint32_t nj = min(QML_CAST(uint32_t, PJ), j1 - c0);
        uint32_t pr[PJ];
        float acc[PJ];
#pragma unroll
        for (int j = 0; j < PJ; j++)
            pr[j] = j < QML_CAST(int, nj) ? QML_CAST(uint32_t, __ldcg(w.ep + c0 + j)) : 0u, acc[j] = 0.0f;
        for (uint32_t q = lane; q < G; q += 32)
        {
            const uint32_t k0 = q * 32;
            const gw_t wd = gdec<T>(dr + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv);
#pragma unroll
            for (int j = 0; j < PJ; j++)
            {
                if (j >= QML_CAST(int, nj))
                    break;
                const int8_t * aq = w.aq + QML_CAST(uint64_t, pr[j]) * p.F;
                const int4 a = __ldcg(QML_PTR_CAST(const int4 *, aq + k0)), b = __ldcg(QML_PTR_CAST(const int4 *, aq + k0) + 1);
                const int xv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                acc[j] = __fadd_rn(acc[j], gdotc<T>(wd, xv, __ldcg(w.ad + QML_CAST(uint64_t, pr[j]) * G + q), __ldcg(w.as + QML_CAST(uint64_t, pr[j]) * G + q)));
            }
        }
#pragma unroll
        for (int j = 0; j < PJ; j++)
        {
            if (j >= QML_CAST(int, nj))
                break;
            const float y = warp_sum(acc[j]);
            if (lane == 0)
                w.yb[QML_CAST(uint64_t, pr[j]) * p.E + r] = p.down_b ? __fadd_rn(y, p.down_b[QML_CAST(uint64_t, e) * p.E + r]) : y;
        }
    }
}

//------------------------------------------------------------
//Func : em_mma_k
//gateup_em_k (act 4: up alone) or down_em_k (DN) on tensor cores for the groups of a long_em call, the same bits: block (64 rows of
//the used expert's matrix, a group of at most k_grp_rows pairs), 256 threads. The 32-value groups' sums are integers (exact in any
//order: mma.sync m16n8k32 s32 += s8 x s8, one fresh sum a group), scaled and added in fp32 as the lanes of those kernels do: lane
//l's groups l, l + 32, .. in order, then warp_sum's tree. The tree joins the lanes l and l + 16 first, then those 8, 4, 2 and 1
//apart: the steps take the pairs (l, l + 16) in the bit-reversed order of l, so one value a level waits for its other half.
//A step's codes of the weight rows and of the pairs' inputs lie in shared memory (rows k_mma_sp bytes apart); warp (wm, wn) takes
//the weight rows 16 wm .. and the pairs 32 wn ..
//  in: T (Q4_0, Q8_0), DN; p; w — workspace (expert lists)
// out: none (up: w.aq, w.ad, w.as; DN: w.yb)
//------------------------------------------------------------
constexpr int k_mma_sp = 272;       // 8 groups of 32 codes + 16
template <int T, bool DN> __global__ void __launch_bounds__(256, 2) em_mma_k(qml_tensor_moe_dec_t p, ws_t w)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800                    // (sm_61 has no tensor cores: em_mma_ok refuses there)
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb;
    constexpr int NT = 4;                                              // 8-pair tiles of a warp
    __shared__ __align__(16) uint8_t as[64 * k_mma_sp];
    __shared__ __align__(16) uint8_t xs[k_grp_rows * k_mma_sp];
    __shared__ float wa[64 * 8], xd[k_grp_rows * 8];
    __shared__ uint32_t prs[k_grp_rows];
    const int i = QML_CAST(int, blockIdx.y), t = QML_CAST(int, threadIdx.x), lane = t & 31, wm = (t >> 5) & 3, wn = t >> 7;
    if (i >= __ldcg(w.nu))
        return;
    const uint32_t e = QML_CAST(uint32_t, __ldcg(w.eu + i)), K = DN ? p.F : p.E, G = K / 32, o0 = blockIdx.x * 64;
    const int j0 = __ldcg(w.eo + i), tv = __ldcg(w.eo + i + 1) - j0;
    if (t < tv)
        prs[t] = QML_CAST(uint32_t, __ldcg(w.ep + j0 + t));
    const uint64_t nb1 = DN ? p.down_nb1 : p.up_nb1;
    const uint8_t * base = (DN ? exp_down(p, e) : exp_up(p, e)) + QML_CAST(uint64_t, o0) * nb1;
    const int8_t * xq = DN ? w.aq : w.xq;
    const float * xdg = DN ? w.ad : w.xd;
    const int J = QML_CAST(int, (G + 31) / 32), ng = 2 * J;            // a step's groups: (l, l + 16) + 32 j
    const auto group_of = [](int n, int g) {
        const int l = ((n & 1) << 3) | ((n & 2) << 1) | ((n & 4) >> 1) | ((n & 8) >> 3);
        return QML_CAST(uint32_t, l + 16 * (g & 1) + 32 * (g >> 1));
    };
    const auto prefetch = [&](int n) {
        for (int c = t; c < 64 * ng; c += 256)
            if (const uint32_t q = group_of(n, c >> 6); q < G)
                asm volatile("prefetch.global.L1 [%0];\n" ::"l"(base + QML_CAST(uint64_t, c & 63) * nb1 + QML_CAST(uint64_t, q) * bb));
    };
    float st[4][NT][4], v[NT][4];
    prefetch(0);
    __syncthreads();
    for (int n = 0; n < 16; n++)
    {
        if (n + 1 < 16)
            prefetch(n + 1);
        for (int c = t; c < k_grp_rows * ng * 2; c += 256)
        {
            const int r = c & 63, g = (c >> 6) >> 1, h = (c >> 6) & 1;
            const uint32_t q = group_of(n, g);
            if (r >= tv || q >= G)
                continue;
            const uint32_t row = DN ? prs[r] : prs[r] / p.top_k;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(xs + r * k_mma_sp + g * 32 + h * 16))),
                         "l"(xq + QML_CAST(uint64_t, row) * K + QML_CAST(uint64_t, q) * 32 + h * 16));
            if (h == 0)
                xd[r * 8 + g] = __ldcg(xdg + QML_CAST(uint64_t, row) * G + q);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        for (int c = t; c < 64 * ng; c += 256)
        {
            const int r = c & 63, g = c >> 6;
            const uint32_t q = group_of(n, g);
            if (q >= G)
                continue;
            const gw_t gw = gdec<T, true>(base + QML_CAST(uint64_t, r) * nb1 + QML_CAST(uint64_t, q) * bb, 0);
            uint4 * at = QML_PTR_CAST(uint4 *, as + r * k_mma_sp + g * 32);
            at[0] = make_uint4(gw.c[0], gw.c[1], gw.c[2], gw.c[3]);
            at[1] = make_uint4(gw.c[4], gw.c[5], gw.c[6], gw.c[7]);
            wa[r * 8 + g] = gw.a;
        }
        asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();
        if (wn * 32 < tv)
        {
            float a2[2][NT][4];                                        // lanes l and l + 16
#pragma unroll
            for (int j = 0; j < NT * 8; j++)
                a2[j >> 4][(j >> 2) & 3][j & 3] = 0.0f;
            const int ra = wm * 16 + (lane >> 2);
#pragma unroll 1
            for (int jj = 0; jj < J; jj++)
#pragma unroll
                for (int side = 0; side < 2; side++)
                {
                    const int g = jj * 2 + side;
                    if (group_of(n, g) >= G)
                        continue;
                    uint32_t a[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                                 : "r"(QML_CAST(uint32_t, __cvta_generic_to_shared(as + (wm * 16 + (lane & 15)) * k_mma_sp + g * 32 + (lane >> 4) * 16))));
                    const float w0 = wa[ra * 8 + g], w1 = wa[(ra + 8) * 8 + g];
                    int d[NT][4];
#pragma unroll
                    for (int j = 0; j < NT; j++)
                    {
                        uint32_t b[2];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                     : "=r"(b[0]), "=r"(b[1])
                                     : "r"(QML_CAST(uint32_t, __cvta_generic_to_shared(xs + (wn * 32 + j * 8 + (lane & 7)) * k_mma_sp + g * 32 + ((lane >> 3) & 1) * 16))));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                                     : "=r"(d[j][0]), "=r"(d[j][1]), "=r"(d[j][2]), "=r"(d[j][3])
                                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
                    }
#pragma unroll
                    for (int j = 0; j < NT; j++)
                    {
                        const int c = wn * 32 + j * 8 + 2 * (lane & 3);
                        const float x0 = xd[c * 8 + g], x1 = xd[(c + 1) * 8 + g];
#pragma unroll
                        for (int o = 0; o < 4; o++)                    // gscale: (a dx) sum, the sum below 2^22 as fp32 exactly
                        {
                            const float f = __fsub_rn(__int_as_float(d[j][o] + 0x4B400000), 12582912.0f);
                            a2[side][j][o] = __fadd_rn(a2[side][j][o], __fmul_rn(__fmul_rn((o & 2) ? w1 : w0, (o & 1) ? x1 : x0), f));
                        }
                    }
                }
#pragma unroll
            for (int j = 0; j < NT * 4; j++)
                v[j >> 2][j & 3] = __fadd_rn(a2[0][j >> 2][j & 3], a2[1][j >> 2][j & 3]);
            // the tree: a level whose first half waits takes this one, else this one waits there
            bool up = true;
#pragma unroll
            for (int k = 0; k < 4; k++)
            {
                const bool join = (n >> k) & 1;
#pragma unroll
                for (int j = 0; j < NT * 4; j++)
                {
                    float & x = st[k][j >> 2][j & 3], & y = v[j >> 2][j & 3];
                    if (up && join)
                        y = __fadd_rn(x, y);
                    else if (up)
                        x = y;
                }
                up = up && join;
            }
        }
        __syncthreads();
    }
    // v: the sums of the warp's 16 rows and 32 pairs
    float * sh = QML_PTR_CAST(float *, as);                            // up: [pair][64] (its codes are read)
    if (wn * 32 < tv)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int o = 0; o < 4; o++)
            {
                const int c = wn * 32 + j * 8 + 2 * (lane & 3) + (o & 1), r = wm * 16 + (lane >> 2) + ((o & 2) ? 8 : 0);
                if (c >= tv)
                    continue;
                if constexpr (DN)
                    w.yb[QML_CAST(uint64_t, prs[c]) * p.E + o0 + r] = p.down_b ? __fadd_rn(v[j][o], p.down_b[QML_CAST(uint64_t, e) * p.E + o0 + r]) : v[j][o];
                else
                    sh[c * 64 + r] = v[j][o];
            }
    if constexpr (!DN)
    {
        __syncthreads();
        for (int c2 = t >> 5; c2 < 2 * tv; c2 += 8)
        {
            const int c = c2 >> 1, h = c2 & 1;
            const uint32_t gr = o0 / 32 + QML_CAST(uint32_t, h), rb = p.F / 32;
            int8_t q;
            float d, sum;
            quant32(glu(p, e, gr * 32 + lane, 0.0f, sh[c * 64 + h * 32 + lane]), lane, q, d, sum);
            w.aq[QML_CAST(uint64_t, prs[c]) * p.F + gr * 32 + lane] = q;
            if (lane == 0)
                w.ad[QML_CAST(uint64_t, prs[c]) * rb + gr] = d, w.as[QML_CAST(uint64_t, prs[c]) * rb + gr] = sum;
        }
    }
#endif
}

//------------------------------------------------------------
//Func : cpu_post_k
//the call's pairs of the experts the cache does not hold after cache_k (cpu_pair) onto the CPU's board with the call's int8
//rows, then seq + 1 (one block; nothing posted when there are none: n = 0)
//  in: p; w
// out: none (the board)
//------------------------------------------------------------
__global__ void __launch_bounds__(256) cpu_post_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    qml_tensor_cpu_job_t * j = p.cpu_job;
    uint8_t * b = QML_PTR_CAST(uint8_t *, j);
    __shared__ uint32_t n_s;
    __shared__ uint64_t o_s[4];
    if (threadIdx.x == 0)
    {
        int32_t * jp = QML_PTR_CAST(int32_t *, b + j->o_pair);
        uint32_t n = 0;
        for (uint32_t i = 0; i < p.S * p.top_k; i++)
        {
            const uint32_t e = QML_CAST(uint32_t, __ldcg(w.ids + i));
            if (exp_slot(p, e) < 0)
                jp[n++] = QML_CAST(int32_t, i | (e << 16));
        }
        n_s = n, o_s[0] = j->o_xq, o_s[1] = j->o_xd, o_s[2] = j->o_xs, o_s[3] = j->e_max;
    }
    __syncthreads();
    if (!n_s)
    {
        if (threadIdx.x == 0)
            j->n = 0;
        return;
    }
    const uint32_t G = p.E / 32, em = QML_CAST(uint32_t, o_s[3]);
    for (uint32_t i = threadIdx.x; i < p.S * (p.E / 16); i += blockDim.x)
    {
        const uint32_t s = i / (p.E / 16), c = i % (p.E / 16);
        QML_PTR_CAST(int4 *, b + o_s[0] + QML_CAST(uint64_t, s) * em)[c] = __ldcg(QML_PTR_CAST(const int4 *, w.xq + QML_CAST(uint64_t, s) * p.E) + c);
    }
    for (uint32_t i = threadIdx.x; i < p.S * G; i += blockDim.x)
    {
        const uint32_t s = i / G, q = i % G;
        QML_PTR_CAST(float *, b + o_s[1])[QML_CAST(uint64_t, s) * (em / 32) + q] = __ldcg(w.xd + i);
        QML_PTR_CAST(float *, b + o_s[2])[QML_CAST(uint64_t, s) * (em / 32) + q] = __ldcg(w.xs + i);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        j->n = n_s, j->S = p.S, j->top_k = p.top_k, j->E = p.E, j->key0 = p.cache_key0;
        __threadfence_system();
        j->seq = j->seq + 1;
    }
}

//------------------------------------------------------------
//Func : cpu_wait_k
//waits for the CPU's rows of the job cpu_post_k posted (done = seq; 10 s without them trap) and copies them into the pairs'
//down outputs yb (a block per pair, k = blockIdx.x, blockIdx.x + gridDim.x, ...)
//  in: p; w
// out: none (yb)
//------------------------------------------------------------
__global__ void __launch_bounds__(256) cpu_wait_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    qml_tensor_cpu_job_t * j = p.cpu_job;
    const uint8_t * b = QML_PTR_CAST(const uint8_t *, j);
    __shared__ uint32_t n_s;
    __shared__ uint64_t o_s[3];
    if (threadIdx.x == 0)
    {
        n_s = j->n, o_s[0] = j->o_pair, o_s[1] = j->o_y, o_s[2] = j->e_max;
        if (n_s)
        {
            unsigned long long t0, t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            while (j->done != j->seq)
            {
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
                if (t1 - t0 > 10000000000ull)
                    __trap();
            }
        }
    }
    __syncthreads();
    const int32_t * jp = QML_PTR_CAST(const int32_t *, b + o_s[0]);
    for (uint32_t k = blockIdx.x; k < n_s; k += gridDim.x)
    {
        const uint32_t pr = QML_CAST(uint32_t, jp[k]) & 0xFFFFu;
        const float4 * src = QML_PTR_CAST(const float4 *, b + o_s[1] + QML_CAST(uint64_t, k) * o_s[2] * 4);
        float4 * dst = QML_PTR_CAST(float4 *, w.yb + QML_CAST(uint64_t, pr) * p.E);
        for (uint32_t i = threadIdx.x; i < p.E / 4; i += blockDim.x)
            dst[i] = __ldcv(src + i);
    }
}

//------------------------------------------------------------
//Func : gather_k
//grouped path: block j (a pair in expert-major order) copies its token's input codes, scales and sums to row j
//  in: p; w
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_threads) gather_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t j = blockIdx.x, s = QML_CAST(uint32_t, __ldcg(w.ep + j)) / p.top_k, G = p.E / 32;
    const int4 * src = QML_PTR_CAST(const int4 *, w.xq + QML_CAST(uint64_t, s) * p.E);
    int4 * dst = QML_PTR_CAST(int4 *, w.gq + QML_CAST(uint64_t, j) * p.E);
    for (uint32_t i = threadIdx.x; i < p.E / 16; i += k_threads)
        dst[i] = __ldcg(src + i);
    for (uint32_t i = threadIdx.x; i < G; i += k_threads)
        w.gd[QML_CAST(uint64_t, j) * G + i] = __ldcg(w.xd + QML_CAST(uint64_t, s) * G + i), w.gs[QML_CAST(uint64_t, j) * G + i] = __ldcg(w.xs + QML_CAST(uint64_t, s) * G + i);
}

//------------------------------------------------------------
//Func : gluq_k
//grouped path: row j's SwiGLU of its gate and up sums as int8 groups (as gateup_em_k), in expert-major order (gaq, for the
//grouped down) and at its pair (aq, for down_em_k); NG: act 4 of the up sums alone (no gate sums, both matmuls grouped: no aq)
//  in: NG; p; w
// out: none
//------------------------------------------------------------
template <bool NG> __global__ void __launch_bounds__(k_threads) gluq_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t j = blockIdx.x, lane = threadIdx.x & 31, G = p.F / 32, pr = QML_CAST(uint32_t, __ldcg(w.ep + j));
    for (uint32_t g = threadIdx.x >> 5; g < G; g += k_warps)
    {
        const uint32_t r = g * 32 + lane;
        const float a = glu(p, 0, r, NG ? 0.0f : __ldcg(w.gg + QML_CAST(uint64_t, j) * p.F + r), __ldcg(w.gu + QML_CAST(uint64_t, j) * p.F + r));
        int8_t q;
        float d, sum;
        quant32(a, QML_CAST(int, lane), q, d, sum);
        w.gaq[QML_CAST(uint64_t, j) * p.F + r] = q;
        if (lane == 0)
            w.gad[QML_CAST(uint64_t, j) * G + g] = d, w.gas[QML_CAST(uint64_t, j) * G + g] = sum;
        if constexpr (NG)
            continue;
        w.aq[QML_CAST(uint64_t, pr) * p.F + r] = q;
        if (lane == 0)
            w.ad[QML_CAST(uint64_t, pr) * G + g] = d, w.as[QML_CAST(uint64_t, pr) * G + g] = sum;
    }
}

//------------------------------------------------------------
//Func : ybnorm_k
//qml_tensor_moe_dec_t.exp_out_norm (Amazon Ergo): block = one pair (token s, k): the RMS scale of its expert's output row
//yb [pair][E], rsqrt(mean(x^2) + eps), into ysc (the sum of squares in a fixed order: each thread its strided part, then the
//block's tree); wsum_k multiplies each value by it and by the expert's weight row as it adds the pairs (x * scale * w, the
//same products as the row normed in place before: the second pass over yb is gone). Each thread's E / 128 values are read
//k_ahead at a time before their squares are added in order
//  in: p; w
// out: none (w.ysc)
//------------------------------------------------------------
__global__ void __launch_bounds__(k_threads) ybnorm_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    __shared__ float part[k_warps];
    const uint32_t pair = blockIdx.x, tid = threadIdx.x;
    const float * y = w.yb + QML_CAST(uint64_t, pair) * p.E;
    float ss = 0.0f;
    constexpr uint32_t k_ahead = 32;
    uint32_t r0 = tid;
    for (; r0 + (k_ahead - 1) * k_threads < p.E; r0 += k_ahead * k_threads)
    {
        float v[k_ahead];
#pragma unroll
        for (uint32_t j = 0; j < k_ahead; j++)
            v[j] = __ldcg(y + r0 + j * k_threads);
#pragma unroll
        for (uint32_t j = 0; j < k_ahead; j++)
            ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
    }
    for (uint32_t r = r0; r < p.E; r += k_threads)
    {
        const float v = __ldcg(y + r);
        ss = __fadd_rn(ss, __fmul_rn(v, v));
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0)
        part[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32)
    {
        float t = tid < k_warps ? part[tid] : 0.0f;
        t = warp_sum(t);
        if (tid == 0)
            w.ysc[pair] = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p.E)), p.norm_eps));
    }
}

//------------------------------------------------------------
//Func : wsum_k
//expert-major end: h[s][r] += w_0 y_0 + w_1 y_1 + ... in k order (each product rounded), as down_k; with exp_out_norm each y is
//first multiplied by its pair's ybnorm_k scale and its expert's weight (the normed value as before)
//  in: p; w
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_threads) wsum_k(qml_tensor_moe_dec_t p, ws_t w)
{
    qml_tensor_griddep_wait();
    const uint32_t r = blockIdx.x * k_threads + threadIdx.x, s = blockIdx.y;
    if (r >= p.E)
        return;
    float o = 0.0f;
    for (uint32_t k = 0; k < p.top_k; k++)
    {
        const uint32_t pair = s * p.top_k + k;
        float y = __ldcg(w.yb + QML_CAST(uint64_t, pair) * p.E + r);
        if (p.exp_out_norm)                                            // ybnorm_k's scale, then the expert's weight
            y = __fmul_rn(__fmul_rn(y, __ldcg(w.ysc + pair)), __ldg(p.exp_out_norm + QML_CAST(uint64_t, __ldcg(w.ids + pair)) * p.E + r));
        const float t = __fmul_rn(y, __ldcg(w.wts + pair));
        o = k ? __fadd_rn(o, t) : t;
    }
    float * h = p.h + QML_CAST(uint64_t, s) * p.h_rs + r;
    *h = __fadd_rn(*h, o);
}

//------------------------------------------------------------
//Func : type_ok
//  in: type; K
// out: true when the type is a quantized one gdot reads and K holds whole 32-value groups and whole blocks of it
//------------------------------------------------------------
bool type_ok(int type, uint32_t K)
{
    uint32_t bytes = 0, values = 0;
    return type != QML_TENSOR_T_F32 && type != QML_TENSOR_T_F16 && type != QML_TENSOR_T_BF16 && qml_tensor_decode_block(type, &bytes, &values) && K &&
           K % 32 == 0 && K % values == 0;
}

//------------------------------------------------------------
//Func : align_ok
//  in: type; base, nb1, nb2 — an expert tensor
// out: true when gdot can read it (Q4_K / Q5_K: 16-byte aligned rows)
//------------------------------------------------------------
bool align_ok(int type, const void * base, uint64_t nb1, uint64_t nb2)
{
    return (type != QML_TENSOR_T_Q4_K && type != QML_TENSOR_T_Q5_K) || (QML_PTR_CAST(uintptr_t, base) % 16 == 0 && nb1 % 16 == 0 && nb2 % 16 == 0);
}

//------------------------------------------------------------
//Func : grouped_ng
//whether a call is act 4 on the grouped int8 matmuls, up and down both (Mistral 5's prefill; Amazon Ergo's exp_out_norm keeps the
//decode kernels): only their parts of the workspace
//  in: p
// out: true when it is
//------------------------------------------------------------
bool grouped_ng(const qml_tensor_moe_dec_t & p)
{
    return p.act == 4 && p.i8_group_gemm && !p.exp_out_norm;
}

//------------------------------------------------------------
//Func : long_em
//whether a call past QML_TENSOR_MV_MAX_S tokens runs on the expert-major decode kernels (Nemotron-H's prefill): act 4, the kernel's
//own router, no cache, no CPU. The router goes in pieces of QML_TENSOR_MV_MAX_S tokens, then one set of lists for all tokens: each
//pair's sums as in a call of its token alone (the same bits), the experts' rows read once instead of once a piece. Only the parts
//of the workspace such a call uses
//  in: p
// out: true when it does
//------------------------------------------------------------
bool long_em(const qml_tensor_moe_dec_t & p)
{
    return p.S > QML_TENSOR_MV_MAX_S && p.S <= k_max_s_long && p.S * p.top_k <= k_pairs_long && p.act == 4 && em_of(p) && !p.i8_group_gemm && !p.logits &&
           !p.norm_w && !p.exp_out_norm && !p.cache_slot && !p.cpu_job;
}

//------------------------------------------------------------
//Func : ws_parts
//workspace layout (each part 256-byte aligned): ticket, sc [S], logits [S][n_expert], ids [S][top_k], wts [S][top_k],
//act [S][top_k][F], the int8 rows xq / xd / xs and activations aq / ad / as, the expert-major lists nu / eu / eo / ep and
//the pairs' down outputs yb (and their RMS scales ysc), the cache's copy list and the mask of its experts (cm). grouped_ng:
//no act, aq / ad / as and gg (Mistral 5, 1,024 rows: 1.2 GB -> 0.5)
//  in: p; w (out, may be NULL) — the parts at base
//  in: base — workspace or NULL
// out: total bytes
//------------------------------------------------------------
size_t ws_parts(const qml_tensor_moe_dec_t * p, void * base, ws_t * w)
{
    const auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t U = grouped_ng(*p) ? 0 : QML_CAST(size_t, p->S) * p->top_k;   // pairs of the parts left out
    const bool lem = long_em(*p);                                        // no act, no parts of the grouped matmuls
    size_t off[6];
    off[0] = 256;                                                        // after the ticket
    off[1] = off[0] + al(QML_CAST(size_t, p->S) * 4);
    off[2] = off[1] + al(QML_CAST(size_t, p->S) * p->n_expert * 4);
    off[3] = off[2] + al(QML_CAST(size_t, p->S) * p->top_k * 4);
    off[4] = off[3] + al(QML_CAST(size_t, p->S) * p->top_k * 4);
    off[5] = off[4] + al(lem ? 0 : U * p->F * 4);
    const size_t o_xd = off[5] + al(QML_CAST(size_t, p->S) * p->E), o_xs = o_xd + al(QML_CAST(size_t, p->S) * p->E / 32 * 4);
    const size_t o_aq = o_xs + al(QML_CAST(size_t, p->S) * p->E / 32 * 4), o_ad = o_aq + al(U * p->F);
    const size_t o_as = o_ad + al(U * p->F / 32 * 4);
    const size_t o_nu = o_as + al(U * p->F / 32 * 4), o_eu = o_nu + 256;
    const size_t n_grp = p->n_expert + QML_CAST(size_t, p->S) * p->top_k / k_grp_rows, o_eo = o_eu + al(n_grp * 4);
    const size_t o_ep = o_eo + al((n_grp + 1) * 4), o_yb = o_ep + al(QML_CAST(size_t, p->S) * p->top_k * 4);
    const size_t np = QML_CAST(size_t, p->S) * p->top_k, ng = lem ? 0 : np;
    const size_t o_gq = o_yb + al(np * p->E * 4), o_gd = o_gq + al(ng * p->E), o_gs = o_gd + al(ng * p->E / 32 * 4);
    const size_t o_gg = o_gs + al(ng * p->E / 32 * 4), o_gu = o_gg + al(lem ? 0 : U * p->F * 4), o_gaq = o_gu + al(ng * p->F * 4);
    const size_t o_gad = o_gaq + al(ng * p->F), o_gas = o_gad + al(ng * p->F / 32 * 4);
    const size_t o_cl = o_gas + al(ng * p->F / 32 * 4), o_cn = o_cl + al(np * 16), o_ysc = o_cn + 256;
    const size_t o_cm = o_ysc + al(np * 4), total = o_cm + al((QML_CAST(size_t, p->n_expert) + 31) / 32 * 4);
    if (w && base)
    {
        uint8_t * b = QML_PTR_CAST(uint8_t *, base);
        w->ticket = QML_CAST(unsigned int *, QML_CAST(void *, b)), w->sc = QML_CAST(float *, QML_CAST(void *, b + off[0])), w->logits = QML_CAST(float *, QML_CAST(void *, b + off[1])), w->ids = QML_CAST(int32_t *, QML_CAST(void *, b + off[2]));
        w->wts = QML_CAST(float *, QML_CAST(void *, b + off[3])), w->act = QML_CAST(float *, QML_CAST(void *, b + off[4])), w->xq = QML_CAST(int8_t *, QML_CAST(void *, b + off[5]));
        w->xd = QML_CAST(float *, QML_CAST(void *, b + o_xd)), w->xs = QML_CAST(float *, QML_CAST(void *, b + o_xs)), w->aq = QML_CAST(int8_t *, QML_CAST(void *, b + o_aq)), w->ad = QML_CAST(float *, QML_CAST(void *, b + o_ad));
        w->as = QML_CAST(float *, QML_CAST(void *, b + o_as));
        w->nu = QML_CAST(int32_t *, QML_CAST(void *, b + o_nu)), w->eu = QML_CAST(int32_t *, QML_CAST(void *, b + o_eu)), w->eo = QML_CAST(int32_t *, QML_CAST(void *, b + o_eo)), w->ep = QML_CAST(int32_t *, QML_CAST(void *, b + o_ep));
        w->yb = QML_CAST(float *, QML_CAST(void *, b + o_yb));
        w->gq = QML_CAST(int8_t *, QML_CAST(void *, b + o_gq)), w->gd = QML_CAST(float *, QML_CAST(void *, b + o_gd)), w->gs = QML_CAST(float *, QML_CAST(void *, b + o_gs)), w->gg = QML_CAST(float *, QML_CAST(void *, b + o_gg));
        w->gu = QML_CAST(float *, QML_CAST(void *, b + o_gu)), w->gaq = QML_CAST(int8_t *, QML_CAST(void *, b + o_gaq)), w->gad = QML_CAST(float *, QML_CAST(void *, b + o_gad)), w->gas = QML_CAST(float *, QML_CAST(void *, b + o_gas));
        w->cl = QML_CAST(int32_t *, QML_CAST(void *, b + o_cl)), w->cl_n = QML_CAST(uint32_t *, QML_CAST(void *, b + o_cn));
        w->ysc = QML_CAST(float *, QML_CAST(void *, b + o_ysc)), w->cm = QML_CAST(uint32_t *, QML_CAST(void *, b + o_cm));
    }
    return total;
}

//------------------------------------------------------------
//Func : router1_ok / router1_blocks
//whether router1_k takes the router of a call: one token, E 8,192 (KS 8), the rows and the router 16-byte aligned, compute
//capability 10 (B200, where it was measured: Amazon Ergo router 19.1 -> 11.4 us, the same bits); and its grid: two
//blocks an SM
//  in: p
// out: true when it does; blocks
//------------------------------------------------------------
uint32_t router1_blocks()
{
    return qml_tensor_per_device<uint32_t>([] {
        int dev = 0, sms = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || major != 10)
        {
            cudaGetLastError();
            return 0u;
        }
        // two blocks an SM (206 registers a thread, 128 threads): Amazon Ergo's 256 experts one each, no block taking a second
        return QML_CAST(uint32_t, 2 * sms);
    });
}
bool router1_ok(const qml_tensor_moe_dec_t & p)
{
    return p.S == 1 && p.E == 8192 && QML_PTR_CAST(uintptr_t, p.x) % 16 == 0 && QML_PTR_CAST(uintptr_t, p.router) % 16 == 0 &&
           (!p.norm_w || QML_PTR_CAST(uintptr_t, p.norm_w) % 16 == 0) && router1_blocks() != 0;
}

//------------------------------------------------------------
//Func : em_groups
//the most groups the expert-major lists of a call hold (expert_lists): the used experts, one more for each further k_grp_rows
//pairs (none at QML_TENSOR_MV_MAX_S tokens or fewer)
//  in: p
// out: groups
//------------------------------------------------------------
uint32_t em_groups(const qml_tensor_moe_dec_t & p)
{
    const uint32_t np = p.S * p.top_k;
    return std::min(p.n_expert, np) + (p.S > QML_TENSOR_MV_MAX_S ? np / k_grp_rows : 0);
}

//------------------------------------------------------------
//Func : em_mma_ok
//whether em_mma_k takes a matrix of a long_em call: codes of one scale a 32-value group, whole 64-row tiles, at most 128 groups a
//row, compute capability 8.0 or later
//  in: T; p; rows, K — the matrix
// out: true when it does
//------------------------------------------------------------
template <int T> bool em_mma_ok(const qml_tensor_moe_dec_t & p, uint32_t rows, uint32_t K)
{
    if constexpr (T != QML_TENSOR_T_Q4_0 && T != QML_TENSOR_T_Q8_0)
        return false;
    else
        return long_em(p) && !p.exp_gscale && rows % 64 == 0 && K % 32 == 0 && K <= 4096 && qml_tensor_per_device<uint32_t>([] {
                   int dev = 0, major = 0;
                   if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
                       return cudaGetLastError(), 0u;
                   return major >= 8 ? 1u : 0u;
               }) != 0;
}

//------------------------------------------------------------
//Func : stage_limit
//dynamic shared memory a staging kernel may take: 200 KiB, or the device's opt-in limit less the kernel's static shared
//memory when that is lower, set on the kernel once. RTX 4090 (sm_89, 101,376 B opt-in): asking for 200 KiB failed, the
//launch then asked for more than the default 48 KiB, and the failed attribute call's error stayed behind and failed the
//decode step's graph even for the launches without staging (every decode step refused on sm_89)
//  in: k — the kernel
// out: bytes it may be launched with (0: none beyond the default; the attribute call's error is cleared)
//------------------------------------------------------------
template <class K> size_t stage_limit(K k)
{
    int dev = 0, optin = 0;
    cudaFuncAttributes fa{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        cudaFuncGetAttributes(&fa, k) != cudaSuccess || QML_CAST(size_t, optin) <= fa.sharedSizeBytes)
    {
        cudaGetLastError();
        return 0;
    }
    const size_t lim = std::min<size_t>(200 * 1024, QML_CAST(size_t, optin) - fa.sharedSizeBytes);
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, lim)) != cudaSuccess)
    {
        cudaGetLastError();
        return 0;
    }
    return lim;
}

//------------------------------------------------------------
//Func : launch_down_k
//one down_k instance of KW selected experts per warp, its rows staged when sm bytes fit
//  in: T, R, KW; p; w; grid; sm — staging bytes; st
// out: none
//------------------------------------------------------------
template <int T, int R, uint32_t KW, bool CPU> void launch_down_k(const qml_tensor_moe_dec_t & p, const ws_t & w, dim3 grid, size_t sm, cudaStream_t st)
{
    // per device (qml_serve --gpus: the limit is a setting of each device's context)
    const size_t lim = qml_tensor_per_device<size_t>([] { return stage_limit(down_k<T, R, true, KW, CPU>); });
    const size_t lim0 = qml_tensor_per_device<size_t>([] { return stage_limit(down_k<T, R, false, KW, CPU>); });    // (the activations past 48 KiB: DBRX's 4 x 10,752)
    const size_t ab = p.top_k * xrow_bytes(p.F);                          // the pairs' activations (down_k)
    QML_CAST(void, lim0);
    if (sm + ab <= lim)
        qml_tensor_launch((down_k<T, R, true, KW, CPU>), grid, dim3(k_threads), sm + ab, st, p, w);
    else
        qml_tensor_launch((down_k<T, R, false, KW, CPU>), grid, dim3(k_threads), ab, st, p, w);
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

//------------------------------------------------------------
//Func : down_pipe_ok
//  in: p; cpu — the call has CPU pairs
// out: the device's SMs when down_pipe_k takes the call (p.down_pipe_sms, the device's value: Jetson AGX Thor, 20 SMs, expert
//      block of Qwen4 Q8_0 156.7 -> 135.7 us; F past 512 on compute capability 8.0 only, where it was measured: A100 PCIe,
//      Gemma 4 26B-A4B Q8_0, F 704, 7.46 -> 6.83 ms a decode step, 8 users 335 -> 385 tok/s; Qwen3-30B-A3B Q8_0, F 768, 5.98 -> 5.41,
//      419 -> 476; GLM-4.7-Flash Q8_0, F 1536 and top_k 4, 9.12 -> 8.80, 338 -> 353), else 0
//------------------------------------------------------------
uint32_t down_pipe_ok(const qml_tensor_moe_dec_t & p, bool cpu)
{
    const bool shape = (p.F == 512 && p.top_k == 8) || (is_cc80() && p.F > 512 && ((p.F <= 1024 && p.top_k == 8) || (p.F <= 2048 && p.top_k == 4)));
    return !cpu && shape && p.E % 64 == 0 && !p.down_b && !p.exp_out_norm ? p.down_pipe_sms : 0u;
}

//------------------------------------------------------------
//Func : small_blocks
//whether the token-major gate / up and down of MXFP4 experts run in small blocks (gateup_rows_k, down_rows_k) on every call:
//compute capability 8.0. gateup_k stages 64 rows before any product, one block an SM. A100 PCIe, gpt-oss-20b, the same bits:
//one token 4.27 -> 3.76 ms a decode step, 8 users 441 -> 580 tok/s (32 pairs: gate and up 333 -> 239 us, down 198 -> 99).
//Q8_0 (Qwen4, 512 rows) was 2-3% slower that way
//  in: T template
// out: true when they do
//------------------------------------------------------------
template <int T> bool small_blocks()
{
    return T == QML_TENSOR_T_MXFP4 && is_cc80();
}

//------------------------------------------------------------
//Func : launch_gateup / launch_down
//  in: p; w; st
// out: none
//------------------------------------------------------------
template <int T, bool CPU> void launch_gateup(const qml_tensor_moe_dec_t & p, const ws_t & w, cudaStream_t st)
{
    const uint32_t rowb = p.E / fmt<T>::bv * fmt<T>::bb;
    const bool em = em_of(p);
    const unsigned blocks = (em ? em_groups(p) : p.S * p.top_k) * (p.F / 32);
    // shared-memory staging (rows at any alignment: the aligned span around each) when 32 warps' rows fit
    // (gateup_k: the token's row past the staged rows, xrow_bytes)
    const size_t sm = QML_CAST(size_t, 32) * (em || p.act != 4 ? 2 : 1) * stage_bytes(rowb), xb = xrow_bytes(p.E);   // gateup_k act 4: one row a warp
    const size_t lim = qml_tensor_per_device<size_t>([] { return std::min(stage_limit(gateup_k<T, true, CPU>), stage_limit(gateup_em_k<T, true, CPU>)); });
    if (!em && (p.act == 4 || p.exp_out_norm || small_blocks<T>()) && xb <= 48 * 1024)
    {
        // small blocks (gateup_rows_k): Amazon Ergo's shapes on B200 1 token, us: gateup_k 85 (rows staged, a block of 32
        // warps an SM at a time), the rows read straight by blocks of 8 warps far less
        // short rows without a gate (Mistral 5's 1,536-value latent rows: 48 groups, 32 lanes a row left half of them idle on the
        // second): a half warp a row (gateup_half_k)
        if (p.act == 4 && !p.up_b && p.E <= 2048 && (p.E / 32) % 16 == 0)
        {
            // 8 rows a half warp (2 warps a block) when that grid fills the device at least twice (more rows a lane keep more
            // reads in flight: 2 x H200 Mistral 5, 80 pairs, 9.7 times, 149.3 -> 139.8 us), else 4 (a grid near one fill
            // ends with SMs idle on big blocks: 10 pairs, 1.2 times, 22.7 against 25.5 us)
            const uint32_t held = qml_tensor_per_device<uint32_t>([] {
                int dev = 0, sms = 0, per = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, gateup_half_k<T, CPU, 8>, 64, xrow_bytes(2048)) != cudaSuccess)
                {
                    cudaGetLastError();
                    return ~0u;
                }
                return QML_CAST(uint32_t, sms * per);
            });
            if (blocks >= 2ull * held)
                qml_tensor_launch((gateup_half_k<T, CPU, 8>), dim3(blocks), dim3(64), xb, st, p, w);
            else
                qml_tensor_launch((gateup_half_k<T, CPU, 4>), dim3(blocks), dim3(128), xb, st, p, w);
        }
        else
            qml_tensor_launch((gateup_rows_k<T, CPU, 0>), dim3(blocks), dim3(256), xb, st, p, w);
        return;
    }
    if (em)
    {
        if constexpr (!CPU && (T == QML_TENSOR_T_Q4_0 || T == QML_TENSOR_T_Q8_0))
            if (em_mma_ok<T>(p, p.F, p.E))
            {
                qml_tensor_launch((em_mma_k<T, false>), dim3(p.F / 64, em_groups(p)), dim3(256), 0, st, p, w);
                return;
            }
        if (sm <= lim)
            qml_tensor_launch((gateup_em_k<T, true, CPU>), dim3(blocks), dim3(1024), sm, st, p, w);
        else
            qml_tensor_launch((gateup_em_k<T, false, CPU>), dim3(blocks), dim3(1024), 0, st, p, w);
    }
    else if (sm + xb <= lim)
        qml_tensor_launch((gateup_k<T, true, CPU>), dim3(blocks), dim3(1024), sm + xb, st, p, w);
    else
        qml_tensor_launch((gateup_k<T, false, CPU>), dim3(blocks), dim3(1024), xb, st, p, w);   // xb below 48 KiB (E up to 39,000)
}
template <int T, bool CPU> void launch_down(const qml_tensor_moe_dec_t & p, const ws_t & w, cudaStream_t st)
{
    if (em_of(p))
    {
        bool mma = false;
        if constexpr (!CPU && (T == QML_TENSOR_T_Q4_0 || T == QML_TENSOR_T_Q8_0))
            if ((mma = em_mma_ok<T>(p, p.E, p.F)))
                qml_tensor_launch((em_mma_k<T, true>), dim3(p.E / 64, em_groups(p)), dim3(256), 0, st, p, w);
        if (!mma)
            qml_tensor_launch((down_em_k<T, CPU>), dim3(em_groups(p), p.E / k_warps), dim3(k_threads), 0, st, p, w);
        if (p.exp_out_norm)
            qml_tensor_launch(ybnorm_k, dim3(p.S * p.top_k), dim3(k_threads), 0, st, p, w);
        qml_tensor_launch(wsum_k, dim3((p.E + k_threads - 1) / k_threads, p.S), dim3(k_threads), 0, st, p, w);
    }
    else
    {
        // exp_out_norm: a block per (pair, 32 rows) with the pair's activations staged once (down_pair_k), when it fits; so too
        // act 4 without it (Mistral 5: 1,536 output rows of 7,168 values, the per-token blocks of down_k left most SMs idle)
        // (small_blocks: with an expert bias too, down_rows_k adds it)
        if ((p.exp_out_norm || (p.act == 4 && !p.down_b) || small_blocks<T>()) && p.E % 32 == 0 && xrow_bytes(p.F) <= 48 * 1024)
        {
            qml_tensor_launch((down_rows_k<T, CPU, 0>), dim3(p.S * p.top_k * (p.E / 32)), dim3(256), xrow_bytes(p.F), st, p, w);
            if (p.exp_out_norm)
                qml_tensor_launch(ybnorm_k, dim3(p.S * p.top_k), dim3(k_threads), 0, st, p, w);
            qml_tensor_launch(wsum_k, dim3((p.E + k_threads - 1) / k_threads, p.S), dim3(k_threads), 0, st, p, w);
            return;
        }
        if (p.exp_out_norm && p.E % 32 == 0)
        {
            const size_t smp = QML_CAST(size_t, 32) * stage_bytes(p.F / fmt<T>::bv * fmt<T>::bb) + xrow_bytes(p.F);
            const size_t limp = qml_tensor_per_device<size_t>([] { return stage_limit(down_pair_k<T, CPU>); });
            if (smp <= limp)
            {
                qml_tensor_launch((down_pair_k<T, CPU>), dim3(p.S * p.top_k * (p.E / 32)), dim3(1024), smp, st, p, w);
                qml_tensor_launch(ybnorm_k, dim3(p.S * p.top_k), dim3(k_threads), 0, st, p, w);
                qml_tensor_launch(wsum_k, dim3((p.E + k_threads - 1) / k_threads, p.S), dim3(k_threads), 0, st, p, w);
                return;
            }
        }
        if (const uint32_t sms = down_pipe_ok(p, CPU))
        {
            const uint32_t H = p.F == 512 ? 2 : 1, steps = p.E / H;
            const size_t smp = QML_CAST(size_t, p.top_k) * k_pipe * H * stage_bytes(p.F / fmt<T>::bv * fmt<T>::bb);
            const size_t limp = qml_tensor_per_device<size_t>([] { return std::min({stage_limit(down_pipe_k<T, 1, 8, 1>), stage_limit(down_pipe_k<T, 2, 8, 1>), stage_limit(down_pipe_k<T, 1, 4, 2>)}); });
            // whole blocks an SM such that a block takes k_pipe row pairs or more, else nothing is staged ahead (A100, 108 SMs, one
            // token, ms a decode step by blocks an SM 1 / 2 / 3 / 4 / 5: 7.18 / 7.18 / 7.22 / 7.24 / 7.29; Thor, 20 SMs: 5)
            const uint32_t bs = std::min(k_pipe_blocks, std::max(1u, p.S * (p.E / 2) / k_pipe / sms));
            const uint32_t per = std::min(steps, std::max((sms * bs + p.S - 1) / p.S, (p.E + k_pipe_rows - 1) / k_pipe_rows));   // blocks a token
            if (smp <= limp)
            {
                if (p.top_k == 4)
                    qml_tensor_launch((down_pipe_k<T, 1, 4, 2>), dim3(p.S * per), dim3(128), smp, st, p, w);
                else if (H == 2)
                    qml_tensor_launch((down_pipe_k<T, 2, 8, 1>), dim3(p.S * per), dim3(256), smp, st, p, w);
                else
                    qml_tensor_launch((down_pipe_k<T, 1, 8, 1>), dim3(p.S * per), dim3(256), smp, st, p, w);
                return;
            }
        }
        // rows per block: 4 since the activations are staged in shared memory (RTX 4090, weights not in L2, us R 2 / 4 / 8:
        // Q4_K / Q5_K 1 token 14.9 / 13.4 / 16.0, 4 tokens 39.5 / 31.5 / 46.7; IQ4_XS 1 token 15.8 / 13.7 / 15.6; the same bits;
        // H200 before the staging: 2 best at 1..8 tokens)
        constexpr int R = 4;
        const dim3 grid((p.E + R - 1) / R, p.S);
        // each warp's rows (R per expert it takes) staged when they fit
        const uint32_t nkw = (p.top_k + k_warps - 1) / k_warps;
        const size_t sm = QML_CAST(size_t, k_warps) * nkw * R * stage_bytes(p.F / fmt<T>::bv * fmt<T>::bb);
        if (nkw <= 2)
            launch_down_k<T, R, 2, CPU>(p, w, grid, sm, st);
        else if (nkw <= 4)
            launch_down_k<T, R, 4, CPU>(p, w, grid, sm, st);
        else
            launch_down_k<T, R, k_max_k / k_warps, CPU>(p, w, grid, sm, st);
        if (p.exp_out_norm)
        {
            qml_tensor_launch(ybnorm_k, dim3(p.S * p.top_k), dim3(k_threads), 0, st, p, w);
            qml_tensor_launch(wsum_k, dim3((p.E + k_threads - 1) / k_threads, p.S), dim3(k_threads), 0, st, p, w);
        }
    }
}

//------------------------------------------------------------
//Func : split_ok
//whether qml_tensor_moe_decode_split runs a call in parts: the expert cache without the RAM tier or the CPU, token-major,
//exp_out_norm (the pairs' rows through yb: gateup_rows_k and down_rows_k take PART), compute capability 10 (B200, where it was
//measured: router1_blocks), two tokens or more (one token's kernels take as long for one pair as for eight: a block's
//latency; the parts only added launches there, B200 Amazon Ergo 1 user 30.48 -> 31.07 ms a token without --expert-peer,
//4 users 81.29 -> 77.35)
//  in: p
// out: true when it does
//------------------------------------------------------------
bool split_ok(const qml_tensor_moe_dec_t & p)
{
    return p.S >= 2 && p.cache_slot && !p.cache_ram && !p.cpu_job && !em_of(p) && p.exp_out_norm && p.E % 32 == 0 && xrow_bytes(p.E) <= 48 * 1024 &&
           xrow_bytes(p.F) <= 48 * 1024 && router1_blocks() != 0;
}

//------------------------------------------------------------
//Func : launch_gu_part / launch_dn_part
//gateup_rows_k / down_rows_k of one part (1: the cached experts' pairs, a block each; 2: the copied experts' pairs, at most
//cap blocks looping)
//  in: p; w; part; cap; st
// out: none
//------------------------------------------------------------
template <int T> void launch_gu_part(const qml_tensor_moe_dec_t & p, const ws_t & w, int part, uint32_t cap, cudaStream_t st)
{
    const uint32_t blocks = p.S * p.top_k * (p.F / 32);
    if (part == 1)
        qml_tensor_launch((gateup_rows_k<T, false, 1>), dim3(blocks), dim3(256), xrow_bytes(p.E), st, p, w);
    else
        qml_tensor_launch((gateup_rows_k<T, false, 2>), dim3(std::min(blocks, cap)), dim3(256), xrow_bytes(p.E), st, p, w);
}
template <int T> void launch_dn_part(const qml_tensor_moe_dec_t & p, const ws_t & w, int part, uint32_t cap, cudaStream_t st)
{
    const uint32_t blocks = p.S * p.top_k * (p.E / 32);
    if (part == 1)
        qml_tensor_launch((down_rows_k<T, false, 1>), dim3(blocks), dim3(256), xrow_bytes(p.F), st, p, w);
    else
        qml_tensor_launch((down_rows_k<T, false, 2>), dim3(std::min(blocks, cap)), dim3(256), xrow_bytes(p.F), st, p, w);
}

#define QML_MOE_BY_TYPE(type, call)                       \
    switch (type)                                         \
    {                                                     \
    case QML_TENSOR_T_Q4_0: call(QML_TENSOR_T_Q4_0); break;       \
    case QML_TENSOR_T_Q8_0: call(QML_TENSOR_T_Q8_0); break;       \
    case QML_TENSOR_T_MXFP4: call(QML_TENSOR_T_MXFP4); break;     \
    case QML_TENSOR_T_NVFP4: call(QML_TENSOR_T_NVFP4); break;     \
    case QML_TENSOR_T_Q3_K: call(QML_TENSOR_T_Q3_K); break;       \
    case QML_TENSOR_T_Q4_K: call(QML_TENSOR_T_Q4_K); break;       \
    case QML_TENSOR_T_Q5_K: call(QML_TENSOR_T_Q5_K); break;       \
    case QML_TENSOR_T_Q6_K: call(QML_TENSOR_T_Q6_K); break;       \
    case QML_TENSOR_T_Q3_KR: call(QML_TENSOR_T_Q3_KR); break;     \
    case QML_TENSOR_T_IQ2_XXS: call(QML_TENSOR_T_IQ2_XXS); break; \
    case QML_TENSOR_T_IQ3_XXS: call(QML_TENSOR_T_IQ3_XXS); break; \
    case QML_TENSOR_T_IQ3_S: call(QML_TENSOR_T_IQ3_S); break;     \
    case QML_TENSOR_T_IQ4_XS: call(QML_TENSOR_T_IQ4_XS); break;   \
    default: break;                                       \
    }
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_moe_decode_ws_bytes
//  in: p — call (shapes: S, n_expert, top_k, E, F)
// out: workspace bytes qml_tensor_moe_decode needs (its first 256 bytes zero before the first call; calls leave them zero)
//------------------------------------------------------------
size_t qml_tensor_moe_decode_ws_bytes(const qml_tensor_moe_dec_t * p)
{
    return p ? ws_parts(p, nullptr, nullptr) : 0;
}

namespace
{
//------------------------------------------------------------
//Func : router_piece
//the router's call for the tokens s0 .. of a long_em call: the rows and the workspace parts router_k and route_k write, from s0
//  in: p; w; s0; q, v (out) — the piece's call and workspace
// out: none
//------------------------------------------------------------
void router_piece(const qml_tensor_moe_dec_t & p, const ws_t & w, uint32_t s0, qml_tensor_moe_dec_t & q, ws_t & v)
{
    const size_t s = s0;
    q = p, v = w;
    q.S = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, p.S - s0), q.x = p.x + s * p.x_rs;
    v.sc = w.sc + s, v.logits = w.logits + s * p.n_expert, v.ids = w.ids + s * p.top_k, v.wts = w.wts + s * p.top_k;
    v.xq = w.xq + s * p.E, v.xd = w.xd + s * (p.E / 32), v.xs = w.xs + s * (p.E / 32);
}

//------------------------------------------------------------
//Func : decode_run
//qml_tensor_moe_decode; with cst (split_ok) the cache's copies and then the copied experts' pairs on cst after the cache step
//(ev_fork on st), the cached experts' pairs on st meanwhile, then (ev_join on cst) ybnorm_k and wsum_k on st
//  in: p; st; cst, ev_fork, ev_join — the copies' stream and events (NULL: one stream)
// out: as qml_tensor_moe_decode
//------------------------------------------------------------
qml_tensor_status_t decode_run(const qml_tensor_moe_dec_t * p, cudaStream_t st, cudaStream_t cst, cudaEvent_t ev_fork, cudaEvent_t ev_join)
{
    // the CPU's experts only on the cache and within the board's capacity (otherwise the call as without them)
    qml_tensor_moe_dec_t pc;
    if (p && p->cpu_job && (p->exp_gscale || !p->cache_slot || p->S > p->cpu_rows_max || p->S * p->top_k > p->cpu_pairs_max || p->E > p->cpu_e_max || p->E % 16))
    {
        pc = *p;
        pc.cpu_job = nullptr;
        p = &pc;
    }
    // expert-major passes on the device set's grouped int8 matmuls where it takes the types: gate and up from the pairs'
    // gathered rows, their activations, down into the pairs' outputs; a type it does not take keeps the decode kernels
    // (the experts' matrices one after another: the grouped call reads them as one map)
    const bool em = p && em_of(*p), plain = p && p->i8_group_gemm && !p->exp_gscale && !p->gate_b && !p->up_b && !p->down_b && (p->act == 0 || p->act == 4) && !p->exp_out_norm &&
                                                                    !p->cache_slot;   // the grouped matmuls read one map of all experts
    const bool ng = p && grouped_ng(*p);                               // no gate; ws_parts then has the grouped parts only
    const bool g_gu = em && plain && p->i8_group_supported(p->gate_type, p->F, p->E) && p->i8_group_supported(p->up_type, p->F, p->E) &&
                      p->gate_nb2 == QML_CAST(uint64_t, p->F) * p->gate_nb1 && p->up_nb2 == QML_CAST(uint64_t, p->F) * p->up_nb1;
    const bool g_dn = g_gu && p->i8_group_supported(p->down_type, p->E, p->F) && p->down_nb2 == QML_CAST(uint64_t, p->E) * p->down_nb1;
    if (ng && !g_dn)
        return QML_TENSOR_E_ARG;
    // past QML_TENSOR_MV_MAX_S tokens: the caller's logits of the rows as given, both grouped matmuls
    const bool long_ok = p && p->S <= k_max_s_long && p->S * p->top_k <= k_pairs_long && p->logits && !p->norm_w && g_dn;
    if (!p || !p->S || (p->S > QML_TENSOR_MV_MAX_S && !long_ok && !long_em(*p)) || (p->logits && p->norm_w) || !p->n_expert || p->n_expert > k_max_expert || !p->top_k || p->top_k > k_max_k ||
        p->top_k > p->n_expert || p->gating > QML_TENSOR_MOE_SIGMOID_LOGIT || !p->router || !p->gate || !p->up || !p->down || !p->x || !p->h ||
        p->gate_type != p->up_type || !type_ok(p->gate_type, p->E) || !type_ok(p->down_type, p->F) || p->x_rs < p->E || p->h_rs < p->E ||
        p->x_rs % 4 || QML_PTR_CAST(uintptr_t, p->x) % 16 || p->F % 32 || p->E % 32 || !align_ok(p->gate_type, p->gate, p->gate_nb1, p->gate_nb2) ||
        !align_ok(p->up_type, p->up, p->up_nb1, p->up_nb2) || !align_ok(p->down_type, p->down, p->down_nb1, p->down_nb2) || p->act > 4 || (p->act == 3 && (!(p->act_beta > 0.0f) || !(p->act_value_beta > 0.0f))) ||
        (p->act == 1 && !(p->act_limit > 0.0f)) || (p->n_expert_groups > 1 && (p->n_expert_groups > 32 || p->n_expert % p->n_expert_groups)))
        return QML_TENSOR_E_ARG;
    if (p->peer_board && (!p->cache_slot || p->cpu_job))
        return QML_TENSOR_E_ARG;
    if (p->cache_ram && (!p->cache_slot || !p->cache_spare || p->cpu_job || p->peer_board))
        return QML_TENSOR_E_ARG;
    if (p->cache_fetch && (!p->cache_slot || p->cache_ram || p->cpu_job || p->peer_board || !p->cache_fetch_list || !p->cache_fetch_stage || p->cache_fetch_nb % 16 ||
                           p->n_cache <= std::min(p->n_expert, p->S * p->top_k)))   // a slot for every expert of the call
        return QML_TENSOR_E_ARG;
    if (p->cache_slot)
    {
        // the cache's copies go 16 bytes at a time (copy_k)
        const uint64_t g = QML_CAST(uint64_t, p->F) * p->gate_nb1, u = QML_CAST(uint64_t, p->F) * p->up_nb1, dn = QML_CAST(uint64_t, p->E) * p->down_nb1;
        const auto a16 = [](const void * a) { return QML_PTR_CAST(uintptr_t, a) % 16 == 0; };
        if (!p->cache_expert || !p->cache_stamp || !p->cache_gate || !p->cache_up || !p->cache_down || !p->n_cache || g % 16 || u % 16 || dn % 16 ||
            pool_gate(*p) < g || pool_up(*p) < u || pool_down(*p) < dn || pool_gate(*p) % 16 || pool_up(*p) % 16 || pool_down(*p) % 16 ||
            p->gate_nb2 % 16 || p->up_nb2 % 16 || p->down_nb2 % 16 || !a16(p->gate) || !a16(p->up) || !a16(p->down) || !a16(p->cache_gate) ||
            !a16(p->cache_up) || !a16(p->cache_down))
            return QML_TENSOR_E_ARG;
    }
    ws_t w{};
    if (!p->ws || p->ws_bytes < ws_parts(p, p->ws, &w))
        return QML_TENSOR_E_SPACE;
    const bool parts = cst && ev_fork && ev_join && split_ok(*p);
    // expert-major passes route their tokens in parallel (a warp each) and build the lists after; one-token steps in the
    // router's last block (the same routing either way); the caller's logits: the rows' codes, then the same routing
    const bool split = em;
#define QML_RT(NPE, KM)                                                                                \
    {                                                                                              \
        if (p->logits)                                                                             \
        {                                                                                          \
            qml_tensor_launch(rows_k, dim3(p->S, (p->E / 32 + k_warps - 1) / k_warps), dim3(k_threads), 0, st, *p, w); \
            if (route_rank_ok(*p))                                                                 \
                qml_tensor_launch(route_rank_k, dim3(p->S), dim3((p->n_expert + 31) / 32 * 32), 0, st, *p, w); \
            else                                                                                   \
                qml_tensor_launch((route_k<NPE>), dim3(p->S), dim3(32), 0, st, *p, w);                   \
            if (split && p->S > QML_TENSOR_MV_MAX_S)                                                   \
                qml_tensor_launch((lists_k<k_pairs_long, k_lists_long>), dim3(1), dim3(k_lists_long), 0, st, *p, w); \
            else if (split)                                                                        \
                qml_tensor_launch((lists_k<QML_TENSOR_MV_MAX_S * KM, k_threads>), dim3(1), dim3(k_threads), 0, st, *p, w); \
        }                                                                                          \
        else if (!split && router1_ok(*p))                                                         \
            qml_tensor_launch((router1_k<NPE, true, KM, 8>), dim3(std::min(p->n_expert, router1_blocks())), dim3(k_threads), 0, st, *p, w); \
        else if (!split)                                                                           \
            qml_tensor_launch((router_k<NPE, true, KM>), dim3(p->n_expert), dim3(k_threads), 0, st, *p, w);  \
        else if (p->S > QML_TENSOR_MV_MAX_S)                                                       \
        {                                                                                          \
            for (uint32_t s0 = 0; s0 < p->S; s0 += QML_TENSOR_MV_MAX_S)                            \
            {                                                                                      \
                qml_tensor_moe_dec_t q;                                                            \
                ws_t v;                                                                            \
                router_piece(*p, w, s0, q, v);                                                     \
                qml_tensor_launch((router_k<NPE, false, KM>), dim3(p->n_expert), dim3(k_threads), 0, st, q, v); \
                qml_tensor_launch((route_k<NPE>), dim3(q.S), dim3(32), 0, st, q, v);               \
            }                                                                                      \
            qml_tensor_launch((lists_k<k_pairs_long, k_lists_long>), dim3(1), dim3(k_lists_long), 0, st, *p, w); \
        }                                                                                          \
        else                                                                                       \
        {                                                                                          \
            qml_tensor_launch((router_k<NPE, false, KM>), dim3(p->n_expert), dim3(k_threads), 0, st, *p, w); \
            qml_tensor_launch((route_k<NPE>), dim3(p->S), dim3(32), 0, st, *p, w);                       \
            qml_tensor_launch((lists_k<QML_TENSOR_MV_MAX_S * KM, k_threads>), dim3(1), dim3(k_threads), 0, st, *p, w); \
        }                                                                                          \
    }
#define QML_RT_NP(KM)        \
    if (p->n_expert <= 64)   \
        QML_RT(2, KM)        \
    else if (p->n_expert <= 128) \
        QML_RT(4, KM)        \
    else if (p->n_expert <= 256) \
        QML_RT(8, KM)        \
    else                     \
        QML_RT(16, KM)
    if (p->top_k <= 8)
    {
        QML_RT_NP(8)
    }
    else
    {
        QML_RT_NP(k_max_k)
    }
#undef QML_RT_NP
#undef QML_RT
    // the expert cache: slots for the call's experts, then their copies. The count is on the device: reads of host memory over
    // PCIe go faster the more are in flight at once (RTX 4070 Laptop, three 2.09 MB experts: 128 blocks of one 16-byte read a
    // thread 10.2 GB/s, 2,048 or more 11.7 GB/s, the copy engine 10.7), and a grid sized for
    // the most misses costs every call that copies nothing (most of them: RTX 4090 Qwen4 Q8_0, 15.5 us a call at 4,096 blocks;
    // 6.193): 128 blocks, k_copy_u reads a thread in flight (as many as 1,024 blocks of one)
    if (p->cache_slot)
    {
        if (p->cache_ram)
            qml_tensor_launch((cache_k<false, true>), dim3(1), dim3(1024), 0, st, *p, w);
        else if (p->cpu_job)
            qml_tensor_launch((cache_k<true, false>), dim3(1), dim3(1024), 0, st, *p, w);
        else
            qml_tensor_launch((cache_k<false, false>), dim3(1), dim3(1024), 0, st, *p, w);
        if (parts && (cudaEventRecord(ev_fork, st) != cudaSuccess || cudaStreamWaitEvent(cst, ev_fork, 0) != cudaSuccess))
            return QML_TENSOR_E_CUDA;
        const cudaStream_t cs = parts ? cst : st;
        if (p->cache_ram)
            p->act == 4 ? qml_tensor_launch(copy_x_k<true>, dim3(128), dim3(256), 0, st, *p, w)
                        : qml_tensor_launch(copy_x_k<false>, dim3(128), dim3(256), 0, st, *p, w);
        else if (p->peer_board)
            qml_tensor_launch(copyp_k, dim3(k_peer_blocks), dim3(256), 0, cs, *p, w);
        else if (p->cache_fetch)
        {
            // experts in the model file: the list to the host, the host puts the listed experts in the stage and their slots in the list, the copy from there
            const size_t nl = std::min<size_t>(QML_CAST(size_t, p->S) * p->top_k, p->n_expert);
            if (cudaMemcpyAsync(p->cache_fetch_list, w.cl_n, 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaMemcpyAsync(p->cache_fetch_list + 1, w.cl, nl * 8, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                cudaLaunchHostFunc(cs, p->cache_fetch, p->cache_fetch_ctx) != cudaSuccess ||
                cudaMemcpyAsync(w.cl, p->cache_fetch_list + 1, nl * 16, cudaMemcpyHostToDevice, cs) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            p->act == 4 ? qml_tensor_launch(copy_k<true, true>, dim3(128), dim3(256), 0, cs, *p, w)
                        : qml_tensor_launch(copy_k<false, true>, dim3(128), dim3(256), 0, cs, *p, w);
        }
        else
            p->act == 4 ? qml_tensor_launch(copy_k<true, false>, dim3(128), dim3(256), 0, cs, *p, w)
                        : qml_tensor_launch(copy_k<false, false>, dim3(128), dim3(256), 0, cs, *p, w);
    }
    if (parts)
    {
        // the copied experts' pairs on cst after the copies (a grid of a few blocks an SM looping; a call that copies nothing
        // passes them beside the rest), the cached experts' pairs on st meanwhile, then the end on st
        const uint32_t cap = router1_blocks() / 2 * 8;                 // 8 blocks an SM (router1_blocks: two an SM)
#define QML_GU1(T) launch_gu_part<T>(*p, w, 1, cap, st)
#define QML_DN1(T) launch_dn_part<T>(*p, w, 1, cap, st)
#define QML_GU2(T) launch_gu_part<T>(*p, w, 2, cap, cst)
#define QML_DN2(T) launch_dn_part<T>(*p, w, 2, cap, cst)
        QML_MOE_BY_TYPE(p->gate_type, QML_GU2)
        QML_MOE_BY_TYPE(p->down_type, QML_DN2)
        if (cudaEventRecord(ev_join, cst) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        QML_MOE_BY_TYPE(p->gate_type, QML_GU1)
        QML_MOE_BY_TYPE(p->down_type, QML_DN1)
        if (cudaStreamWaitEvent(st, ev_join, 0) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
#undef QML_GU1
#undef QML_DN1
#undef QML_GU2
#undef QML_DN2
        qml_tensor_launch(ybnorm_k, dim3(p->S * p->top_k), dim3(k_threads), 0, st, *p, w);
        qml_tensor_launch(wsum_k, dim3((p->E + k_threads - 1) / k_threads, p->S), dim3(k_threads), 0, st, *p, w);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    // the CPU's pairs posted before the gate / up step (it computes them meanwhile), its rows taken before the down step
    if (p->cpu_job)
        qml_tensor_launch(cpu_post_k, dim3(1), dim3(256), 0, st, *p, w);
    // groups: the used experts, one more for each further 64 pairs of an expert (none at QML_TENSOR_MV_MAX_S tokens or fewer)
    const uint32_t np = p->S * p->top_k;
    qml_device_i8_group_t g{};
    g.n_group = p->n_expert, g.rows = np, g.nu = w.nu, g.eu = w.eu, g.eo = w.eo;
    g.max_groups = std::min(p->n_expert, np) + (p->S > QML_TENSOR_MV_MAX_S ? np / k_grp_rows : 0), g.max_rows = std::min<uint32_t>(p->S, k_grp_rows);
    if (g_gu)
    {
        qml_tensor_launch(gather_k, dim3(np), dim3(k_threads), 0, st, *p, w);
        g.n_rows = p->F, g.K = p->E, g.xq = w.gq, g.xd = w.gd, g.xs = w.gs, g.out_ld = p->F;
        g.w_type = p->gate_type, g.w = p->gate, g.w_nb1 = p->gate_nb1, g.out = w.gg;
        qml_tensor_status_t r = ng ? QML_TENSOR_OK : p->i8_group_gemm(&g, st);
        g.w_type = p->up_type, g.w = p->up, g.w_nb1 = p->up_nb1, g.out = w.gu;
        if (r != QML_TENSOR_OK || (r = p->i8_group_gemm(&g, st)) != QML_TENSOR_OK)
            return r;
        ng ? qml_tensor_launch(gluq_k<true>, dim3(np), dim3(k_threads), 0, st, *p, w) : qml_tensor_launch(gluq_k<false>, dim3(np), dim3(k_threads), 0, st, *p, w);
    }
    else
    {
#define QML_GU(T) (p->cpu_job ? launch_gateup<T, true>(*p, w, st) : launch_gateup<T, false>(*p, w, st))
        QML_MOE_BY_TYPE(p->gate_type, QML_GU)
#undef QML_GU
    }
    if (p->cpu_job)
        qml_tensor_launch(cpu_wait_k, dim3(64), dim3(256), 0, st, *p, w);
    if (g_dn)
    {
        g.w_type = p->down_type, g.w = p->down, g.w_nb1 = p->down_nb1, g.n_rows = p->E, g.K = p->F, g.xq = w.gaq, g.xd = w.gad, g.xs = w.gas;
        g.out = w.yb, g.out_ld = p->E, g.out_row = w.ep;
        const qml_tensor_status_t r = p->i8_group_gemm(&g, st);
        if (r != QML_TENSOR_OK)
            return r;
        qml_tensor_launch(wsum_k, dim3((p->E + k_threads - 1) / k_threads, p->S), dim3(k_threads), 0, st, *p, w);
    }
    else
    {
#define QML_DN(T) (p->cpu_job ? launch_down<T, true>(*p, w, st) : launch_down<T, false>(*p, w, st))
        QML_MOE_BY_TYPE(p->down_type, QML_DN)
#undef QML_DN
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_moe_decode
//h[s] += sum over the token's top-k experts of w_k * down_k(silu(gate_k xn_s) * up_k xn_s), xn the normed rows
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch, nothing written), QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_decode(const qml_tensor_moe_dec_t * p, cudaStream_t st)
{
    return decode_run(p, st, nullptr, nullptr, nullptr);
}

//------------------------------------------------------------
//Func : qml_tensor_moe_decode_split
//qml_tensor_moe_decode with the expert cache's copies on cst beside the pairs of the experts the cache holds (decode_run)
//  in: p; st; cst — another stream of the same device; ev_fork, ev_join — two events
// out: as qml_tensor_moe_decode
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_decode_split(const qml_tensor_moe_dec_t * p, cudaStream_t st, cudaStream_t cst, cudaEvent_t ev_fork, cudaEvent_t ev_join)
{
    return decode_run(p, st, cst, ev_fork, ev_join);
}

//------------------------------------------------------------
//Func : qml_tensor_moe_peer_copy
//  in: p — the qml_tensor_moe_decode call (peer_board set); st — a stream of the current (other) device
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_peer_copy(const qml_tensor_moe_dec_t * p, cudaStream_t st)
{
    if (!p || !p->peer_board || !p->cache_slot || p->cpu_job)
        return QML_TENSOR_E_ARG;
    ws_t w{};
    if (!p->ws || p->ws_bytes < ws_parts(p, p->ws, &w))
        return QML_TENSOR_E_SPACE;
    peer_k<<<k_peer_blocks, 256, 0, st>>>(*p, w.cl, w.cl_n);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
