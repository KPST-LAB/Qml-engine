// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_sample.cu — the next token of each logits row chosen on the GPU (tensor/qml_tensor.h,
// qml_tensor_sample). One block of 1,024 threads per row:
//   0. ignore_eog rows: the end-of-generation ids' logits set to -inf (bit 0), the ban_ids' logits (bits 1 - 4: the ranges of
//      block_char_china; bit 5: the last n_ban_other, block_char_other)
//   1. the largest logit and its id (the lowest id on ties), and whether the row holds a NaN or +inf
//   2. greedy (temperature <= 0): that id
//   3. otherwise the kept set by order keys of the logits (a float's bits mapped so that the integer order is the value
//      order): top-k = the keys whose count of larger keys is below k (a binary search over the key range), top-p = the
//      keys whose probability mass above them (over the top-k set, softmax(logit / temperature)) is below p (a binary
//      search again), min-p = probability at least min-p times the largest; then a Gumbel-max draw over the kept set: the
//      largest (logit - max) / temperature - log(-log(u)), u from a hash of (seed, position, token id), all in double
//   With 0 < top-k <= k_cand (gather_top): one pass counts the keys at or above k_thr thresholds below the largest logit
//   (up to k_refine more passes split the range below the nearest one holding k when it holds more than k_cand),
//   one pass gathers the ids at or above the nearest threshold holding k (at most k_cand) into shared memory, and the
//   k-th largest key, the top-p bound (searched over the gathered keys in order) and the draw are found there. Each sum
//   is taken by the same thread over the same ids in the same order as the scans over the row, so the token is the same
//   bits; more ids than k_cand at every threshold left (ties, a flat row) takes the scans over the row.
//   With 0 <= top-p < 1 and no top-k (top-k <= 0 or >= n_vocab): the row's mass and the counts at k_thr thresholds in one
//   pass (refined up to k_refine times), the ids at or above the farthest threshold holding at most k_cand gathered; when
//   their mass is at least top-p times the row's, the scans' top-p bound is one of their keys (any key below them leaves
//   more mass above it), so the search over the gathered keys, min-p and the draw give the same token; otherwise the scans.
// Every sum is per thread over the ids t, t + 1,024, ... in order, then a fixed tree: a row's token depends on its logits,
// seed and position alone (batch invariant), as SGLang's deterministic sampling (seeded hash, Gumbel-max), written here
// for the engine.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"

#include <cstdint>

namespace
{
constexpr int k_threads = 1024;
constexpr int k_warps = k_threads / 32;
constexpr uint32_t k_cand = 1024;       // gathered ids of the top-k search at most
constexpr int k_thr = 16;               // thresholds below the largest logit: 2^-10 .. 2^5
constexpr int k_refine = 3;            // passes that split a gap range holding more than k_cand keys

//------------------------------------------------------------
//Func : key_of
//  in: v — a logit
// out: an integer whose unsigned order is the order of the values (-inf lowest)
//------------------------------------------------------------
__device__ __forceinline__ uint32_t key_of(float v)
{
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

//------------------------------------------------------------
//Func : mix64
//the splitmix64 finalizer
//  in: z
// out: mixed bits
//------------------------------------------------------------
__device__ __forceinline__ uint64_t mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

//------------------------------------------------------------
//Func : block_sum_d / block_count
//sum of every thread's value: warp butterflies, then the warp sums in warp order (every thread gets the result)
//  in: v; sh — shared scratch of k_warps doubles
// out: the sum
//------------------------------------------------------------
__device__ double block_sum_d(double v, double * sh)
{
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        sh[threadIdx.x >> 5] = v;
    __syncthreads();
    double s = 0.0;
    for (int w = 0; w < k_warps; w++)
        s += sh[w];
    return s;
}
__device__ uint32_t block_count(uint32_t v, uint32_t * sh)
{
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        sh[threadIdx.x >> 5] = v;
    __syncthreads();
    uint32_t s = 0;
    for (int w = 0; w < k_warps; w++)
        s += sh[w];
    return s;
}

//------------------------------------------------------------
//Func : better
//  in: v, i — a candidate; bv, bi — the best so far
// out: true when the candidate wins (larger value, or the same value and a lower id)
//------------------------------------------------------------
template <class T> __device__ __forceinline__ bool better(T v, int32_t i, T bv, int32_t bi)
{
    return v > bv || (v == bv && i < bi);
}

//------------------------------------------------------------
//Func : block_best
//the winning (value, id) of every thread's candidate (better), every thread gets it
//  in: v, i; shv, shi — shared scratch of k_warps entries
// out: v, i (in/out)
//------------------------------------------------------------
template <class T> __device__ void block_best(T & v, int32_t & i, T * shv, int32_t * shi)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        const T ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (better(ov, oi, v, i))
            v = ov, i = oi;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        shv[threadIdx.x >> 5] = v, shi[threadIdx.x >> 5] = i;
    __syncthreads();
    v = shv[0], i = shi[0];
    for (int w = 1; w < k_warps; w++)
        if (better(shv[w], shi[w], v, i))
            v = shv[w], i = shi[w];
}

//------------------------------------------------------------
//Func : sample_k
//see the file comment; block = row
//  in: p
// out: p.out[row]
//------------------------------------------------------------
__global__ void __launch_bounds__(k_threads) sample_k(const qml_tensor_sample_t p)
{
    __shared__ double shd[k_warps];
    __shared__ float shf[k_warps];
    __shared__ uint32_t shu[k_warps];
    __shared__ int32_t shi[k_warps];
    __shared__ int32_t cj[k_cand];
    __shared__ float cv[k_cand];
    __shared__ uint32_t cs[k_cand];                 // the gathered keys in increasing order (with repeats)
    __shared__ uint32_t shc[k_warps][k_thr];
    __shared__ float shm[k_warps][k_thr];          // top-p without top-k: the mass at or above each gap (a bound, float)
    __shared__ uint32_t sh_n, sh_k, sh_t;          // top-p without top-k: the key of the gap gathered
    __shared__ float sh_gap, sh_lo, sh_hi;         // gather_top: the chosen gap below the largest logit; a gap range to refine
    const uint32_t row = blockIdx.x, V = p.n_vocab, tid = threadIdx.x;
    const float * l = p.logits + QML_CAST(uint64_t, row) * p.logits_rs;
    // ignore_eog: the end-of-generation ids (bit 0) and the ban_ids (bit 1) leave the row before anything reads it (as the
    // host's masks of the logits)
    const int32_t mask = p.ignore_eog ? p.ignore_eog[row] : 0;
    if ((mask & 1) && p.n_eog)
        for (uint32_t j = tid; j < p.n_eog; j += k_threads)
            (QML_CONST_CAST(float *, l))[p.eog_ids[j]] = -__int_as_float(0x7f800000);   // the step's own logits buffer
    // ban_ids[ban0 .. ban1 - 1] of the first n_ban - n_ban_other (block_char_china): all (bit 1), the kana (bit 2), kana and
    // simplified-only (bit 3), simplified-only (bit 4); the last n_ban_other (block_char_other) with bit 5
    const uint32_t nc = p.n_ban - min(p.n_ban_other, p.n_ban);
    const uint32_t kana = min(p.n_ban_first, nc), simp = min(p.n_ban_first + p.n_ban_simplified, nc);
    const uint32_t ban0 = (mask & 16) && !(mask & 14) ? kana : 0u;
    const uint32_t ban1 = (mask & 2) ? nc : (mask & 8) ? simp : (mask & 4) ? kana : (mask & 16) ? simp : 0u;
    for (uint32_t j = ban0 + tid; j < ban1; j += k_threads)
        (QML_CONST_CAST(float *, l))[p.ban_ids[j]] = -__int_as_float(0x7f800000);
    const uint32_t oth1 = (mask & 32) ? p.n_ban : nc;
    for (uint32_t j = nc + tid; j < oth1; j += k_threads)
        (QML_CONST_CAST(float *, l))[p.ban_ids[j]] = -__int_as_float(0x7f800000);
    if (((mask & 1) && p.n_eog) || ban1 > ban0 || oth1 > nc)
        __syncthreads();
    // 1. the largest logit and its id; NaN or +inf
    float bv = -__int_as_float(0x7f800000);
    int32_t bi = INT32_MAX;
    uint32_t bad = 0;
    for (uint32_t j = tid; j < V; j += k_threads)
    {
        const float v = l[j];
        if (v != v || v == __int_as_float(0x7f800000))
            bad = 1;
        else if (better(v, QML_CAST(int32_t, j), bv, bi))
            bv = v, bi = QML_CAST(int32_t, j);
    }
    bad = block_count(bad, shu);
    block_best(bv, bi, shf, shi);
    if (bad || bi == INT32_MAX)
    {
        if (tid == 0)
            p.out[row] = -1;
        return;
    }
    const float T = p.temperature[row];
    if (!(T > 0.0f))
    {
        if (tid == 0)
            p.out[row] = bi;
        return;
    }
    const double m = QML_CAST(double, bv), Td = QML_CAST(double, T);
    // 3. top-k: the smallest key b with fewer than k keys above it; keep keys >= b
    uint32_t kmin = 0;
    const int32_t k = p.top_k[row];
    const float tp = p.top_p[row];
    const double mp = QML_CAST(double, p.min_p[row]);
    const uint64_t base = mix64(p.seed[row] ^ mix64(QML_CAST(uint64_t, QML_CAST(uint32_t, p.pos[row]))));
    if (k > 0 && QML_CAST(uint32_t, k) < V && QML_CAST(uint32_t, k) <= k_cand)
    {
        // 3a. keys at or above m - g for k_thr gaps g: first 2^(i - 10), i = 0 .. k_thr - 1; when the first gap holding k keys
        //     holds more than k_cand, k_thr gaps between it and the gap before it (up to k_refine times: the counts of the
        //     doubling gaps often jump from below k to thousands, and the scans over the row took 1.9 ms on B200 for about a
        //     third of Qwen4's sampled steps). Any gap whose keys are k to k_cand holds the top-k: the same token
        float gl = 0.f, gh = 0.f;
        for (int round = 0; round <= k_refine; round++)
        {
            uint32_t thr[k_thr], c[k_thr];
            for (int i = 0; i < k_thr; i++)
                thr[i] = key_of(bv - (round ? gl + (gh - gl) * QML_CAST(float, i + 1) / k_thr : ldexpf(1.0f, i - 10))), c[i] = 0;
            for (uint32_t j = tid; j < V; j += k_threads)
            {
                const uint32_t key = key_of(l[j]);
                for (int i = 0; i < k_thr; i++)
                    c[i] += key >= thr[i];
            }
            for (int i = 0; i < k_thr; i++)
                for (int o = 16; o > 0; o >>= 1)
                    c[i] += __shfl_xor_sync(0xffffffffu, c[i], o);
            if ((tid & 31) == 0)
                for (int i = 0; i < k_thr; i++)
                    shc[tid >> 5][i] = c[i];
            __syncthreads();
            if (tid == 0)
            {
                // the nearest gap with at least k keys: at most k_cand -> gather (sh_k 0); more -> refine between it and
                // the gap before it (sh_k 1); none -> the scans over the row (sh_k 2)
                uint32_t res = 2;
                for (int i = 0; i < k_thr && res == 2; i++)
                {
                    uint32_t t = 0;
                    for (int w = 0; w < k_warps; w++)
                        t += shc[w][i];
                    if (t >= QML_CAST(uint32_t, k))
                    {
                        const float g = round ? gl + (gh - gl) * QML_CAST(float, i + 1) / k_thr : ldexpf(1.0f, i - 10);
                        const float gb = i ? (round ? gl + (gh - gl) * QML_CAST(float, i) / k_thr : ldexpf(1.0f, i - 11)) : (round ? gl : 0.f);
                        res = t <= k_cand ? 0u : 1u;
                        sh_gap = g, sh_lo = gb, sh_hi = g;
                    }
                }
                sh_k = res, sh_n = 0;
            }
            __syncthreads();
            if (sh_k != 1)
                break;
            gl = sh_lo, gh = sh_hi;
            __syncthreads();                                   // every thread read them before thread 0 writes them again
        }
        if (sh_k == 0)
        {
            // 3b. gather: each id by the thread that owns it in the scans (j % k_threads), in increasing order
            const uint32_t t0 = key_of(bv - sh_gap);
            for (uint32_t j = tid; j < V; j += k_threads)
            {
                const float v = l[j];
                if (key_of(v) >= t0)
                {
                    const uint32_t s = atomicAdd(&sh_n, 1u);
                    cj[s] = QML_CAST(int32_t, j), cv[s] = v;
                }
            }
            if (tid == 0)
                sh_k = 0xFFFFFFFFu;
            __syncthreads();
            const uint32_t n = sh_n;
            // 3c. the k-th largest key = the least key with fewer than k keys above it; the keys in order (rank, then slot)
            for (uint32_t i = tid; i < n; i += k_threads)
            {
                const uint32_t ki = key_of(cv[i]);
                uint32_t above = 0, below = 0;
                for (uint32_t q = 0; q < n; q++)
                {
                    const uint32_t kq = key_of(cv[q]);
                    above += kq > ki;
                    below += kq < ki || (kq == ki && q < i);
                }
                if (above < QML_CAST(uint32_t, k))
                    atomicMin(&sh_k, ki);
                cs[below] = ki;
            }
            __syncthreads();
            kmin = sh_k;
            const double z0 = 0.0;
            // 3d. top-p: the least gathered key b >= kmin whose mass above it is below p (the same sums as the search over
            // the key range: the mass only changes at a key)
            if (tp < 1.0f)
            {
                double z = z0;
                for (uint32_t i = 0; i < n; i++)
                    if ((QML_CAST(uint32_t, cj[i]) & (k_threads - 1)) == tid && key_of(cv[i]) >= kmin)
                        z += exp((QML_CAST(double, cv[i]) - m) / Td);
                z = block_sum_d(z, shd);
                const double lim = QML_CAST(double, tp > 0.0f ? tp : 0.0f) * z;
                uint32_t lo = 0, hi = n;
                while (lo < n && cs[lo] < kmin)
                    lo++;
                while (lo < hi)
                {
                    const uint32_t mid = lo + (hi - lo) / 2, b = cs[mid];
                    double sm = 0.0;
                    for (uint32_t i = 0; i < n; i++)
                        if ((QML_CAST(uint32_t, cj[i]) & (k_threads - 1)) == tid && key_of(cv[i]) > b)
                            sm += exp((QML_CAST(double, cv[i]) - m) / Td);
                    if (block_sum_d(sm, shd) < lim)
                        hi = mid;
                    else
                        lo = mid + 1;
                }
                kmin = lo < n ? cs[lo] : 0xFFFFFFFFu;
            }
            // 3e. min-p and the draw over the gathered ids
            double best = -1.0e300;
            int32_t bj = INT32_MAX;
            for (uint32_t i = tid; i < n; i += k_threads)
            {
                const float v = cv[i];
                if (key_of(v) < kmin)
                    continue;
                const double x = (QML_CAST(double, v) - m) / Td;
                if (mp > 0.0 && exp(x) < mp)
                    continue;
                const uint32_t j = QML_CAST(uint32_t, cj[i]);
                const uint64_t h = mix64(base ^ (QML_CAST(uint64_t, j) * 0xD1B54A32D192ED03ull));
                const double u = (QML_CAST(double, h >> 11) + 0.5) * 0x1.0p-53;
                const double sc = x - log(-log(u));
                if (better(sc, QML_CAST(int32_t, j), best, bj))
                    best = sc, bj = QML_CAST(int32_t, j);
            }
            block_best(best, bj, shd, shi);
            if (tid == 0)
                p.out[row] = bj == INT32_MAX ? bi : bj;
            return;
        }
        // no threshold with k to k_cand keys (ties, a flat row): the scans over the row
    }
    double z_row = -1.0;                               // top-p without top-k: the row's mass, as the scans sum it (-1: not yet)
    if (tp < 1.0f && !(k > 0 && QML_CAST(uint32_t, k) < V))
    {
        // 4a. top-p without top-k: the row's mass z (the scans' sum: every id, kmin 0) and the keys at or above m - g for
        //     k_thr gaps g (2^-10 .. 2^5); the farthest gap holding at most k_cand keys, refined (up to k_refine times)
        //     towards the next gap when that one holds more. The model's sampling of Ergo (top-p 0.99, no top-k) took the
        //     scans over the row: 4.5 ms a step on B200. The first pass also sums the mass at or above each gap (float): when
        //     even the gap after the farthest one holding at most k_cand keys has less than top-p of the row's mass, no
        //     gather can hold the bound and the scans follow at once (this only picks the path: the token stays the scans')
        double z = 0.0;
        float gl = 0.f, gh = 0.f;
        for (int round = 0; round <= k_refine; round++)
        {
            uint32_t thr[k_thr], c[k_thr];
            float ms[k_thr];
            for (int i = 0; i < k_thr; i++)
                thr[i] = key_of(bv - (round ? gl + (gh - gl) * QML_CAST(float, i + 1) / k_thr : ldexpf(1.0f, i - 10))), c[i] = 0, ms[i] = 0.f;
            for (uint32_t j = tid; j < V; j += k_threads)
            {
                const float v = l[j];
                const uint32_t key = key_of(v);
                if (round == 0)
                {
                    const double e = exp((QML_CAST(double, v) - m) / Td);
                    z += e;
                    for (int i = 0; i < k_thr; i++)
                        ms[i] += key >= thr[i] ? QML_CAST(float, e) : 0.f;
                }
                for (int i = 0; i < k_thr; i++)
                    c[i] += key >= thr[i];
            }
            for (int i = 0; i < k_thr; i++)
                for (int o = 16; o > 0; o >>= 1)
                    c[i] += __shfl_xor_sync(0xffffffffu, c[i], o), ms[i] += __shfl_xor_sync(0xffffffffu, ms[i], o);
            if ((tid & 31) == 0)
                for (int i = 0; i < k_thr; i++)
                    shc[tid >> 5][i] = c[i], shm[tid >> 5][i] = ms[i];
            if (round == 0)
                z = block_sum_d(z, shd);                       // (its barriers also order the shc / shm writes)
            __syncthreads();
            if (tid == 0)
            {
                // the counts grow with the gap: a = the last gap with at most k_cand keys. None in the first round (a flat
                // row) -> the scans (sh_k 2); none in a refining round -> the gap below the range (gl); a gap before one
                // holding more -> refine between them (sh_k 1) unless this was the last round
                int a = -1;
                for (int i = 0; i < k_thr; i++)
                {
                    uint32_t t = 0;
                    for (int w = 0; w < k_warps; w++)
                        t += shc[w][i];
                    if (t > k_cand)
                        break;
                    a = i;
                }
                uint32_t res = 0;
                if (a < 0)
                    res = round ? 0u : 2u, sh_t = round ? key_of(bv - gl) : 0u;
                else
                {
                    sh_t = thr[a];
                    float ub = 0.f;
                    const int ib = a < k_thr - 1 ? a + 1 : a;
                    for (int w = 0; w < k_warps; w++)
                        ub += shm[w][ib];
                    if (round == 0 && QML_CAST(double, ub) < 0.999 * QML_CAST(double, tp) * z)
                        res = 2;
                    else if (a < k_thr - 1 && round < k_refine)
                    {
                        res = 1;
                        sh_lo = round ? gl + (gh - gl) * QML_CAST(float, a + 1) / k_thr : ldexpf(1.0f, a - 10);
                        sh_hi = round ? gl + (gh - gl) * QML_CAST(float, a + 2) / k_thr : ldexpf(1.0f, a - 9);
                    }
                }
                sh_k = res, sh_n = 0;
            }
            __syncthreads();
            if (sh_k != 1)
                break;
            gl = sh_lo, gh = sh_hi;
            __syncthreads();                                   // every thread read them before thread 0 writes them again
        }
        z_row = z;
        if (sh_k == 0)
        {
            // 4b. gather the keys at or above sh_t (the same ids and order per thread as the scans); their keys in order
            const uint32_t t0 = sh_t;
            for (uint32_t j = tid; j < V; j += k_threads)
            {
                const float v = l[j];
                if (key_of(v) >= t0)
                {
                    const uint32_t s = atomicAdd(&sh_n, 1u);
                    if (s < k_cand)
                        cj[s] = QML_CAST(int32_t, j), cv[s] = v;
                }
            }
            __syncthreads();
            const uint32_t n = sh_n;
            if (n <= k_cand)
            {
                for (uint32_t i = tid; i < n; i += k_threads)
                {
                    const uint32_t ki = key_of(cv[i]);
                    uint32_t below = 0;
                    for (uint32_t q = 0; q < n; q++)
                    {
                        const uint32_t kq = key_of(cv[q]);
                        below += kq < ki || (kq == ki && q < i);
                    }
                    cs[below] = ki;
                }
                // 4c. the gathered mass (the scans' sum above any key below the gathered ones): at least p * z puts the
                //     scans' bound (the least key whose mass above it is below p * z) among the gathered keys; else the scans
                double sg = 0.0;
                for (uint32_t i = 0; i < n; i++)
                    if ((QML_CAST(uint32_t, cj[i]) & (k_threads - 1)) == tid)
                        sg += exp((QML_CAST(double, cv[i]) - m) / Td);
                const double lim = QML_CAST(double, tp > 0.0f ? tp : 0.0f) * z;
                if (block_sum_d(sg, shd) >= lim)
                {
                    uint32_t lo = 0, hi = n;
                    while (lo < hi)
                    {
                        const uint32_t mid = lo + (hi - lo) / 2, b = cs[mid];
                        double s = 0.0;
                        for (uint32_t i = 0; i < n; i++)
                            if ((QML_CAST(uint32_t, cj[i]) & (k_threads - 1)) == tid && key_of(cv[i]) > b)
                                s += exp((QML_CAST(double, cv[i]) - m) / Td);
                        if (block_sum_d(s, shd) < lim)
                            hi = mid;
                        else
                            lo = mid + 1;
                    }
                    const uint32_t kp = lo < n ? cs[lo] : 0xFFFFFFFFu;
                    // 4d. min-p and the draw over the gathered ids
                    double best = -1.0e300;
                    int32_t bj = INT32_MAX;
                    for (uint32_t i = tid; i < n; i += k_threads)
                    {
                        const float v = cv[i];
                        if (key_of(v) < kp)
                            continue;
                        const double x = (QML_CAST(double, v) - m) / Td;
                        if (mp > 0.0 && exp(x) < mp)
                            continue;
                        const uint32_t j = QML_CAST(uint32_t, cj[i]);
                        const uint64_t h = mix64(base ^ (QML_CAST(uint64_t, j) * 0xD1B54A32D192ED03ull));
                        const double u = (QML_CAST(double, h >> 11) + 0.5) * 0x1.0p-53;
                        const double sc = x - log(-log(u));
                        if (better(sc, QML_CAST(int32_t, j), best, bj))
                            best = sc, bj = QML_CAST(int32_t, j);
                    }
                    block_best(best, bj, shd, shi);
                    if (tid == 0)
                        p.out[row] = bj == INT32_MAX ? bi : bj;
                    return;
                }
            }
        }
        // a flat row, more than k_cand keys or too little mass gathered: the scans over the row
    }
    if (k > 0 && QML_CAST(uint32_t, k) < V)
    {
        uint32_t lo = 0, hi = 0xFFFFFFFFu;
        while (lo < hi)
        {
            const uint32_t mid = lo + (hi - lo) / 2;
            uint32_t c = 0;
            for (uint32_t j = tid; j < V; j += k_threads)
                c += key_of(l[j]) > mid;
            if (block_count(c, shu) < QML_CAST(uint32_t, k))
                hi = mid;
            else
                lo = mid + 1;
        }
        kmin = lo;
    }
    // top-p over the top-k set: the smallest key b >= kmin whose mass above it is below p; keep keys >= b
    if (tp < 1.0f)
    {
        double z = z_row;
        if (z < 0.0)
        {
            z = 0.0;
            for (uint32_t j = tid; j < V; j += k_threads)
            {
                const float v = l[j];
                if (key_of(v) >= kmin)
                    z += exp((QML_CAST(double, v) - m) / Td);
            }
            z = block_sum_d(z, shd);
        }
        const double lim = QML_CAST(double, tp > 0.0f ? tp : 0.0f) * z;
        uint32_t lo = kmin, hi = 0xFFFFFFFFu;
        while (lo < hi)
        {
            const uint32_t mid = lo + (hi - lo) / 2;
            double s = 0.0;
            for (uint32_t j = tid; j < V; j += k_threads)
            {
                const float v = l[j];
                if (key_of(v) > mid)
                    s += exp((QML_CAST(double, v) - m) / Td);
            }
            if (block_sum_d(s, shd) < lim)
                hi = mid;
            else
                lo = mid + 1;
        }
        kmin = lo;
    }
    // min-p and the draw over the kept set
    double best = -1.0e300;
    int32_t bj = INT32_MAX;
    for (uint32_t j = tid; j < V; j += k_threads)
    {
        const float v = l[j];
        if (key_of(v) < kmin)
            continue;
        const double x = (QML_CAST(double, v) - m) / Td;
        if (mp > 0.0 && exp(x) < mp)
            continue;
        const uint64_t h = mix64(base ^ (QML_CAST(uint64_t, j) * 0xD1B54A32D192ED03ull));
        const double u = (QML_CAST(double, h >> 11) + 0.5) * 0x1.0p-53;
        const double sc = x - log(-log(u));
        if (better(sc, QML_CAST(int32_t, j), best, bj))
            best = sc, bj = QML_CAST(int32_t, j);
    }
    block_best(best, bj, shd, shi);
    if (tid == 0)
        p.out[row] = bj == INT32_MAX ? bi : bj;
}

//------------------------------------------------------------
//Func : mtp_next_k
//one thread per sequence of the next MTP check step: its token and draft from the step before's ids, its rows one further
//and its state rows from rows_held where that step's draft held
//  in: p
// out: none
//------------------------------------------------------------
__global__ void mtp_next_k(const qml_tensor_mtp_next_t p)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.V)
        return;
    const uint32_t a = QML_CAST(uint32_t, p.from[i]), W = p.V_prev, j = p.V + i;
    const int32_t g0 = p.got[a];
    const bool held = g0 >= 0 && g0 == p.draft_prev[i];
    int32_t t = held ? p.got[W + a] : g0;
    t = t < 0 ? 0 : t;                                            // a row with NaN or +inf: any id (that call fails, this step is not served)
    const int32_t q = p.prop[held ? W + a : a];
    bool e = q < 0;
    for (uint32_t k = 0; k < p.n_eog && !e; k++)
        e = p.eog_ids[k] == q;
    p.tok[i] = t, p.tok[j] = e ? t : q;                           // an end-of-generation proposal: the sequence's own token checked
    if (!held)
        return;
    p.rope[3 * i + 1]++, p.rope[3 * i + 2]++, p.rope[3 * j + 1]++, p.rope[3 * j + 2]++;
    p.attn[2 * i + 1]++, p.attn[2 * j + 1]++;
    p.pos[i]++, p.pos[j]++;
    p.rows[2 * i] = p.rows_held[4 * i], p.rows[2 * i + 1] = p.rows_held[4 * i + 1];
    p.rows[2 * j] = p.rows_held[4 * i + 2], p.rows[2 * j + 1] = p.rows_held[4 * i + 3];
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_sample
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_sample(const qml_tensor_sample_t * p, cudaStream_t st)
{
    if (!p || !p->logits || !p->S || !p->n_vocab || p->logits_rs < p->n_vocab || !p->temperature || !p->top_k || !p->top_p || !p->min_p ||
        !p->seed || !p->pos || !p->out || p->n_vocab > QML_CAST(uint32_t, INT32_MAX) || (p->ignore_eog && p->n_eog && !p->eog_ids) ||
        (p->ignore_eog && p->n_ban && !p->ban_ids))
        return QML_TENSOR_E_ARG;
    sample_k<<<p->S, k_threads, 0, st>>>(*p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_mtp_next
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_mtp_next(const qml_tensor_mtp_next_t * p, cudaStream_t st)
{
    if (!p || !p->V || !p->V_prev || !p->from || !p->draft_prev || !p->got || !p->prop || (p->n_eog && !p->eog_ids) || !p->tok || !p->rope ||
        !p->attn || !p->pos || !p->rows || !p->rows_held)
        return QML_TENSOR_E_ARG;
    mtp_next_k<<<(p->V + 63) / 64, 64, 0, st>>>(*p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
