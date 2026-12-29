// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_gdn.cu — gated delta net (the linear attention of Qwen3.5 / Qwen3-Next), the qml kernels.
//
// Per value head, with S the Sk x Sv state, for each token t (decay before the delta rule, as the model defines it):
//   a = exp(g_t);  delta = beta_t * (v_t - a * S^T k_t);  S = a * S + k_t delta^T;  o_t = scale * S^T q_t
// scale = 1 / sqrt(Sk); q, k arrive L2-normalized.
//
// The recurrent kernel runs that loop: one warp per state column, the column's rows in registers.
// The chunked kernel cuts each sequence into 64-token chunks. Inside a chunk, with G the running sum of g and S0 the
// state at the chunk start (WY form of the delta rule):
//   A[i][j] = beta_i exp(G_i - G_j) k_i.k_j (j < i);  T = (I + A)^-1
//   W = T diag(beta exp(G)) K;  U = T diag(beta) V;  Delta = U - W S0
//   O = diag(exp(G)) Q S0 + P Delta,  P[i][j] = exp(G_i - G_j) q_i.k_j (j <= i)
//   S_end = exp(G_C) S0 + (diag(exp(G_C - G)) K)^T Delta
// prep (every chunk at once, no state): W, U, P, exp(G) Q, exp(G_C - G) K; T by 16 x 16 blocks.
// scan (per sequence, in chunk order, 16 state columns per block): Delta and the state at each chunk start.
// out (every chunk at once): O from the chunk's start state and Delta.
// A long pass runs in windows of chunks that fit the workspace; the state between windows goes through state_out in
// fp32, so the window size changes no bit. The sequence table goes to the GPU as a kernel argument (checked on the host,
// copied by value): no host copies, so a call can be captured in a CUDA graph.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_gpu.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"
#include "common/qml_env.h"

#include <cuda_pipeline.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : read_state
//  in: p — slot pool (fp32, or bf16 values at the same indices: qml_tensor_gdn_t.state_type); i — value; bf — 1: bf16
// out: the value
//------------------------------------------------------------
__device__ __forceinline__ float read_state(const float * p, size_t i, uint32_t bf)
{
    return bf ? __bfloat162float(QML_PTR_CAST(const __nv_bfloat16 *, p)[i]) : p[i];
}

//------------------------------------------------------------
//Func : round_state
//the state a chunk kernel carries to its next chunk: with a bf16 pool every chunk starts from stored values, so the result
//does not depend on where a pass or a window of chunks ends
//  in: v; bf — 1: bf16 pool
// out: v, or v rounded to bf16
//------------------------------------------------------------
__device__ __forceinline__ float round_state(float v, uint32_t bf)
{
    return bf ? __bfloat162float(__float2bfloat16_rn(v)) : v;
}

//------------------------------------------------------------
//Func : write_state
//  in: p — slot pool; i — value; v; bf — 1: bf16 (v rounded to nearest even)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void write_state(float * p, size_t i, float v, uint32_t bf)
{
    if (bf)
        QML_PTR_CAST(__nv_bfloat16 *, p)[i] = __float2bfloat16_rn(v);
    else
        p[i] = v;
}

constexpr int C = 64;          // chunk tokens
constexpr int D = 128;         // Sk of the chunked kernel, and Sv at most (64: Mistral 5; the records keep D columns)
constexpr int LD = D + 1;      // shared-memory row stride of [64][128] tiles
constexpr int LS = D + 4;      // row stride of the scan's staged tiles (16-byte rows for async copies)
constexpr int CB = 16;         // state columns per tensor-core scan block
constexpr int NT = 256;        // threads per block
constexpr int MAXS = 128;      // sequences per launch (more are run in groups)
// per (chunk, head) record, floats
constexpr size_t R_W = 0, R_U = QML_CAST(size_t, C) * D, R_QG = 2 * QML_CAST(size_t, C) * D, R_KT = 3 * QML_CAST(size_t, C) * D;
constexpr size_t R_P = 4 * QML_CAST(size_t, C) * D, R_GC = R_P + QML_CAST(size_t, C) * C;
constexpr size_t R_DL = R_GC + 4, R_H = R_DL + QML_CAST(size_t, C) * D;   // SIMT path only: Delta and chunk start states
constexpr size_t REC = R_H + QML_CAST(size_t, D) * D;
constexpr size_t PREP_SMEM = (2 * QML_CAST(size_t, C) * LD + 2 * QML_CAST(size_t, C) * (C + 1) + 3 * C) * sizeof(float);   // < 99 KiB (sm_89)
constexpr int CBS = 32;        // state columns per SIMT scan block
constexpr size_t SCAN_SMEM_S = (2 * QML_CAST(size_t, C) * LS + QML_CAST(size_t, D) * CBS + 2 * QML_CAST(size_t, C) * CBS + 4) * sizeof(float);
constexpr int OC = 64;         // output columns per SIMT out block
constexpr size_t OUT_SMEM = (QML_CAST(size_t, C) * LD + QML_CAST(size_t, D) * OC + QML_CAST(size_t, C) * (C + 1) + QML_CAST(size_t, C) * OC) * sizeof(float);
constexpr int SCS = CB + 8;    // row stride of the scan's state and Delta tiles (conflict-free mma fragments)
constexpr size_t SCAN_SMEM = (2 * QML_CAST(size_t, C) * LS + QML_CAST(size_t, D) * SCS + QML_CAST(size_t, C) * SCS + 4) * sizeof(float);   // < 99 KiB

//------------------------------------------------------------
//Type : seqtab_t — the checked sequences of a launch, passed by value
//------------------------------------------------------------
struct seqtab_t
{
    uint32_t n;
    uint32_t tok[MAXS], len[MAXS], slot[MAXS];
    uint32_t c0[MAXS + 1];      // first chunk of each sequence (chunked kernel), c0[n] = all chunks
};

//------------------------------------------------------------
//Func : chunk_of
//  in: t — table; gc — chunk index over the launch
// out: sequence index; tok, len (out) — the chunk's first token row and rows
//------------------------------------------------------------
__device__ inline uint32_t chunk_of(const seqtab_t & t, uint32_t gc, uint32_t & tok, uint32_t & len)
{
    uint32_t lo = 0, hi = t.n - 1;
    while (lo < hi)
    {
        const uint32_t mid = (lo + hi + 1) / 2;
        if (t.c0[mid] <= gc)
            lo = mid;
        else
            hi = mid - 1;
    }
    const uint32_t o = (gc - t.c0[lo]) * C;
    tok = t.tok[lo] + o;
    len = min(QML_CAST(uint32_t, C), t.len[lo] - o);
    return lo;
}

//------------------------------------------------------------
//Func : split_tf32
//x = hi + lo with both parts in tf32 (the 3xTF32 scheme: products close to fp32 on tensor cores)
//  in: x; hi, lo (out)
// out: none
//------------------------------------------------------------
__device__ inline void split_tf32(float x, uint32_t & hi, uint32_t & lo)
{
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi) : "f"(x));
    const float r = x - __uint_as_float(hi);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo) : "f"(r));
}

//------------------------------------------------------------
//Func : mma_tf32
//one m16n8k8 tensor-core product, fp32 accumulate
//  in: c (in/out) — accumulator fragment; a — A fragment; b — B fragment
// out: none
//------------------------------------------------------------
__device__ inline void mma_tf32(float c[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

//------------------------------------------------------------
//Func : warp_mma3
//C[16 x 8] += A[16 x k_end] B[k_end x 8] for one warp, 3xTF32 (small terms first, fixed order); the accumulator
//element e of lane (g = lane / 4, t = lane % 4) is row g + 8 * (e / 2), column 2 t + e % 2
//  in: c (in/out); a, a_r, a_k — A(r, k) at a[r * a_r + k * a_k]; b, b_k, b_n — B(k, n) at b[k * b_k + n * b_n];
//      k_end — multiple of 8; lane
// out: none
//------------------------------------------------------------
__device__ inline void warp_mma3(float c[4], const float * a, int a_r, int a_k, const float * b, int b_k, int b_n, int k_end, int lane)
{
    const int g = lane >> 2, t = lane & 3;
    for (int k0 = 0; k0 < k_end; k0 += 8)
    {
        uint32_t ah[4], al[4], bh[2], bl[2];
        split_tf32(a[g * a_r + (k0 + t) * a_k], ah[0], al[0]);
        split_tf32(a[(g + 8) * a_r + (k0 + t) * a_k], ah[1], al[1]);
        split_tf32(a[g * a_r + (k0 + t + 4) * a_k], ah[2], al[2]);
        split_tf32(a[(g + 8) * a_r + (k0 + t + 4) * a_k], ah[3], al[3]);
        split_tf32(b[(k0 + t) * b_k + g * b_n], bh[0], bl[0]);
        split_tf32(b[(k0 + t + 4) * b_k + g * b_n], bh[1], bl[1]);
        mma_tf32(c, al, bh);
        mma_tf32(c, ah, bl);
        mma_tf32(c, ah, bh);
    }
}

//------------------------------------------------------------
//Func : gdn_prep
//one block per (chunk of the window, value head)
//  in: inputs and strides; Hk, Hv, head_map, scale; tab — sequences; cb — first chunk of the window
//  in: ws (out) — records: W, U, exp(G) Q scale, exp(G_C - G) K, P scale, exp(G_C)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) gdn_prep(const float * q, const float * k, const float * v, const float * g, const float * beta,
                                              uint64_t q_ts, uint64_t k_ts, uint64_t v_ts, uint32_t Hk, uint32_t Hv,
                                              uint32_t head_map, float scale, const seqtab_t tab, uint32_t cb, float * ws, uint32_t Sv)
{
    extern __shared__ float sm[];
    float * Ks = sm;                       // [C][LD]
    float * Xs = Ks + C * LD;              // [C][LD] Q, later V
    float * A = Xs + C * LD;               // [C][C+1]
    float * T = A + C * (C + 1);           // [C][C+1]
    float * X3 = Xs;                       // [3][16][16] block products, in the query tile once it is no longer read
    float * G = T + C * (C + 1);
    float * B = G + C;
    float * EB = B + C;
    constexpr int LA = C + 1;
    const uint32_t c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    uint32_t tok, len;
    chunk_of(tab, cb + c, tok, len);
    const uint32_t kh = head_map ? h / (Hv / Hk) : h % Hk;
    float * rec = ws + (QML_CAST(size_t, c) * Hv + h) * REC;

    for (int e = tid; e < C * D / 4; e += NT)
    {
        const int i = e / (D / 4), l = (e % (D / 4)) * 4;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
        if (QML_CAST(uint32_t, i) < len)
        {
            const size_t t = QML_CAST(size_t, tok) + i;
            const float * kp = k + t * k_ts + QML_CAST(size_t, kh) * D + l;
            const float * qp = q + t * q_ts + QML_CAST(size_t, kh) * D + l;
            kv = make_float4(kp[0], kp[1], kp[2], kp[3]);
            qv = make_float4(qp[0], qp[1], qp[2], qp[3]);
        }
        float * kd = Ks + i * LD + l;
        float * qd = Xs + i * LD + l;
        kd[0] = kv.x; kd[1] = kv.y; kd[2] = kv.z; kd[3] = kv.w;
        qd[0] = qv.x; qd[1] = qv.y; qd[2] = qv.z; qd[3] = qv.w;
    }
    if (tid < C)
    {
        const bool ok = tid < len;
        const size_t t = QML_CAST(size_t, tok) + tid;
        G[tid] = ok ? g[t * Hv + h] : 0.f;          // rows past the chunk end: no decay, no update
        B[tid] = ok ? beta[t * Hv + h] : 0.f;
    }
    __syncthreads();
    if (tid < 32)
    {
        // running sum of g, lane by lane over two halves (fixed order)
        float a0 = G[tid], a1 = G[tid + 32];
        for (int o = 1; o < 32; o <<= 1)
        {
            const float b0 = __shfl_up_sync(0xffffffffu, a0, o), b1 = __shfl_up_sync(0xffffffffu, a1, o);
            if (tid >= o)
            {
                a0 += b0;
                a1 += b1;
            }
        }
        const float tot = __shfl_sync(0xffffffffu, a0, 31);
        G[tid] = a0;
        G[tid + 32] = a1 + tot;
    }
    __syncthreads();
    if (tid < C)
        EB[tid] = B[tid] * expf(G[tid]);
    // K K^T and Q K^T on 4 x 4 tiles of the lower triangle (136 tiles)
    if (tid < 136)
    {
        int ti = 0, r = tid;
        while (r > ti)
        {
            r -= ti + 1;
            ti++;
        }
        const int i0 = ti * 4, j0 = r * 4;
        float kk[4][4] = {}, qk[4][4] = {};
        for (int l = 0; l < D; l++)
        {
            float ki[4], qi[4], kj[4];
            for (int a = 0; a < 4; a++)
            {
                ki[a] = Ks[(i0 + a) * LD + l];
                qi[a] = Xs[(i0 + a) * LD + l];
                kj[a] = Ks[(j0 + a) * LD + l];
            }
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                {
                    kk[a][b] += ki[a] * kj[b];
                    qk[a][b] += qi[a] * kj[b];
                }
        }
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
            {
                const int i = i0 + a, j = j0 + b;
                const float dec = j <= i ? expf(G[i] - G[j]) : 0.f;
                A[i * LA + j] = j < i ? B[i] * dec * kk[a][b] : 0.f;
                rec[R_P + i * C + j] = j <= i ? scale * dec * qk[a][b] : 0.f;
            }
    }
    for (int e = tid; e < C * C; e += NT)
    {
        const int i = e / C, j = e % C;
        if ((j >> 2) > (i >> 2))
        {
            A[i * LA + j] = 0.f;
            rec[R_P + e] = 0.f;
        }
        T[i * LA + j] = 0.f;
    }
    for (int e = tid; e < C * D; e += NT)
    {
        const int i = e / D, l = e % D;
        rec[R_QG + e] = scale * expf(G[i]) * Xs[i * LD + l];
    }
    __syncthreads();
    // T = (I + A)^-1 by 16 x 16 blocks: the four diagonal blocks by substitution (one column per thread),
    // then T_ij = -T_ii (sum_{k=j..i-1} A_ik T_kj) block distance by block distance
    if (tid < C)
    {
        const int b0 = (tid / 16) * 16, j = tid;
        for (int i = b0; i < b0 + 16; i++)
        {
            float s = i == j ? 1.f : 0.f;
            for (int m = j; m < i; m++)
                s -= A[i * LA + m] * T[m * LA + j];
            if (j <= i)
                T[i * LA + j] = s;
        }
    }
    __syncthreads();
    for (int d = 1; d < 4; d++)
    {
        const int nb = 4 - d;
        for (int e = tid; e < nb * 256; e += NT)
        {
            const int bj = e / 256, bi = bj + d, r = (e % 256) / 16, cc = e % 16;
            const int i = bi * 16 + r, j = bj * 16 + cc;
            float s = 0.f;
            for (int m = bj * 16; m < bi * 16; m++)
                s += A[i * LA + m] * T[m * LA + j];
            X3[e] = s;
        }
        __syncthreads();
        for (int e = tid; e < nb * 256; e += NT)
        {
            const int bj = e / 256, bi = bj + d, r = (e % 256) / 16, cc = e % 16;
            const int i = bi * 16 + r;
            float s = 0.f;
            for (int m = 0; m < 16; m++)
                s += T[i * LA + bi * 16 + m] * X3[bj * 256 + m * 16 + cc];
            T[i * LA + bj * 16 + cc] = -s;
        }
        __syncthreads();
    }
    // W = T diag(beta exp(G)) K and the decayed keys; 4 rows x 8 columns per thread, columns 16 apart
    const float GC = G[C - 1];
    {
        const int i0 = (tid / 16) * 4, l1 = tid % 16;
        float acc[4][8] = {};
        for (int j = 0; j <= i0 + 3; j++)
        {
            float t4[4], k8[8];
            for (int a = 0; a < 4; a++)
                t4[a] = T[(i0 + a) * LA + j] * EB[j];
            for (int b = 0; b < 8; b++)
                k8[b] = Ks[j * LD + l1 + 16 * b];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 8; b++)
                    acc[a][b] += t4[a] * k8[b];
        }
        for (int a = 0; a < 4; a++)
        {
            float * w = rec + R_W + QML_CAST(size_t, i0 + a) * D + l1;
            float * kt = rec + R_KT + QML_CAST(size_t, i0 + a) * D + l1;
            const float dk = expf(GC - G[i0 + a]);
            for (int b = 0; b < 8; b++)
            {
                w[16 * b] = acc[a][b];
                kt[16 * b] = dk * Ks[(i0 + a) * LD + l1 + 16 * b];
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < C * D / 4; e += NT)
    {
        const int i = e / (D / 4), l = (e % (D / 4)) * 4;
        float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (QML_CAST(uint32_t, i) < len && QML_CAST(uint32_t, l) < Sv)
        {
            const float * vp = v + (QML_CAST(size_t, tok) + i) * v_ts + QML_CAST(size_t, h) * Sv + l;
            vv = make_float4(vp[0], vp[1], vp[2], vp[3]);
        }
        float * vd = Xs + i * LD + l;
        vd[0] = vv.x; vd[1] = vv.y; vd[2] = vv.z; vd[3] = vv.w;
    }
    __syncthreads();
    {
        const int i0 = (tid / 16) * 4, l1 = tid % 16;
        float acc[4][8] = {};
        for (int j = 0; j <= i0 + 3; j++)
        {
            float t4[4], v8[8];
            for (int a = 0; a < 4; a++)
                t4[a] = T[(i0 + a) * LA + j] * B[j];
            for (int b = 0; b < 8; b++)
                v8[b] = Xs[j * LD + l1 + 16 * b];
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 8; b++)
                    acc[a][b] += t4[a] * v8[b];
        }
        for (int a = 0; a < 4; a++)
        {
            float * u = rec + R_U + QML_CAST(size_t, i0 + a) * D + l1;
            for (int b = 0; b < 8; b++)
                u[16 * b] = acc[a][b];
        }
    }
    if (tid == 0)
        rec[R_GC] = expf(GC);
}

//------------------------------------------------------------
//Func : stage_tile
//async copy of a [C][D] record tile into shared memory rows of LS floats
//  in: dst — shared tile; src — record tile; tid
// out: none (the caller commits and waits)
//------------------------------------------------------------
__device__ inline void stage_tile(float * dst, const float * src, int tid)
{
    for (int e = tid; e < C * D / 4; e += NT)
    {
        const int i = e / (D / 4), l = (e % (D / 4)) * 4;
        __pipeline_memcpy_async(dst + i * LS + l, src + QML_CAST(size_t, i) * D + l, 16);
    }
}

//------------------------------------------------------------
//Func : gdn_scan
//one block per (sequence of the window, value head, 16 state columns); walks the sequence's chunks in order. Per chunk,
//on tensor cores (3xTF32): Delta = U - W S, the outputs O = exp(G) Q S + P Delta of its columns, then the state update;
//the next chunk's W is copied in while the block updates the state (async copies, single buffers).
//  in: ws — records; tab; cb, ce — window chunks; s_lo — first sequence of the window; Hv; state_in, state_out — slot
//      pools; out (out) — outputs
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) gdn_scan(const float * ws, const seqtab_t tab, uint32_t cb, uint32_t ce, uint32_t s_lo, uint32_t Hv,
                                              const float * state_in, float * state_out, float * out, uint32_t sbf, uint32_t Sv)
{
    extern __shared__ __align__(16) float sm[];
    float * Ws = sm;                       // [C][LS]
    float * Kt = Ws + C * LS;              // [C][LS]
    float * Sc = Kt + C * LS;              // [D][SCS]
    float * Dl = Sc + D * SCS;             // [C][SCS]
    float * Gc = Dl + C * SCS;             // exp(G_C) of the chunk
    const uint32_t s = s_lo + blockIdx.x, h = blockIdx.y, c0 = blockIdx.z * CB, tid = threadIdx.x;
    const int lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t g0 = max(tab.c0[s], cb), g1 = min(tab.c0[s + 1], ce);
    const size_t sbase = (QML_CAST(size_t, tab.slot[s]) * Hv + h) * D * Sv;
    const float * sin = g0 == tab.c0[s] ? state_in : state_out;   // values from sbase (read_state: the pool's value size)
    auto stage_w = [&](uint32_t gc) {
        const float * r = ws + (QML_CAST(size_t, gc - cb) * Hv + h) * REC;
        stage_tile(Ws, r + R_W, tid);
        if (tid == 0)
            __pipeline_memcpy_async(Gc, r + R_GC, 4);
    };
    stage_w(g0);
    __pipeline_commit();
    for (int e = tid; e < D * CB; e += NT)
    {
        const int cc = e / D, l = e % D;
        Sc[l * SCS + cc] = read_state(sin, sbase + QML_CAST(size_t, c0 + cc) * D + l, sbf);
    }
    for (uint32_t gc = g0; gc < g1; gc++)
    {
        const float * rec = ws + (QML_CAST(size_t, gc - cb) * Hv + h) * REC;
        uint32_t tok, len;
        chunk_of(tab, gc, tok, len);
        stage_tile(Kt, rec + R_KT, tid);
        __pipeline_commit();
        __pipeline_wait_prior(1);                             // W of this chunk is in
        __syncthreads();
        {
            // Delta = U - W S: 64 x 16, warp wp takes rows 16 (wp / 2), columns 8 (wp % 2)
            const int mt = wp >> 1, nt = wp & 1;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            warp_mma3(c, Ws + mt * 16 * LS, LS, 1, Sc + nt * 8, SCS, 1, D, lane);
            for (int e = 0; e < 4; e++)
            {
                const int r = mt * 16 + g + 8 * (e >> 1), col = nt * 8 + 2 * t + (e & 1);
                const float d = rec[R_U + QML_CAST(size_t, r) * D + c0 + col] - c[e];
                Dl[r * SCS + col] = d;
            }
        }
        __syncthreads();                                      // W no longer read, Delta complete
        const float gc_now = Gc[0];
        stage_tile(Ws, rec + R_QG, tid);                      // exp(G) Q into the W tile
        __pipeline_commit();
        __pipeline_wait_prior(0);                             // keys and queries are in
        __syncthreads();
        {
            // O = exp(G) Q S + P Delta for this block's 16 columns: warp wp takes rows 16 (wp / 2), columns 8 (wp % 2)
            const int mt = wp >> 1, nt = wp & 1;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            warp_mma3(acc, Ws + mt * 16 * LS, LS, 1, Sc + nt * 8, SCS, 1, D, lane);
            warp_mma3(acc, rec + R_P + QML_CAST(size_t, mt) * 16 * C, C, 1, Dl + nt * 8, SCS, 1, mt * 16 + 16, lane);   // P is zero above the diagonal
            for (int hh = 0; hh < 2; hh++)
            {
                const int r = mt * 16 + g + 8 * hh;
                if (QML_CAST(uint32_t, r) < len)
                    *QML_PTR_CAST(float2 *, out + (QML_CAST(size_t, tok + r) * Hv + h) * Sv + c0 + nt * 8 + 2 * t) = make_float2(acc[2 * hh], acc[2 * hh + 1]);
            }
        }
        __syncthreads();                                      // queries and exp(G_C) no longer read
        if (gc + 1 < g1)
        {
            stage_w(gc + 1);                                  // lands while the state is updated
            __pipeline_commit();
        }
        {
            // S = exp(G_C) S + Kt^T Delta: 128 x 32, warp wp takes rows 16 wp and all four 8-column tiles;
            // each lane reads and writes only its own entries of S
            for (int nt = 0; nt < 2; nt++)
            {
                float c[4];
                for (int e = 0; e < 4; e++)
                    c[e] = gc_now * Sc[(wp * 16 + g + 8 * (e >> 1)) * SCS + nt * 8 + 2 * t + (e & 1)];
                warp_mma3(c, Kt + wp * 16, 1, LS, Dl + nt * 8, SCS, 1, C, lane);
                for (int e = 0; e < 4; e++)
                    Sc[(wp * 16 + g + 8 * (e >> 1)) * SCS + nt * 8 + 2 * t + (e & 1)] = round_state(c[e], sbf);
            }
        }
        __syncthreads();                                      // S updated, keys no longer read
    }
    float * so = state_out;
    for (int e = tid; e < D * CB; e += NT)
    {
        const int cc = e / D, l = e % D;
        write_state(so, sbase + QML_CAST(size_t, c0 + cc) * D + l, Sc[l * SCS + cc], sbf);
    }
}

//------------------------------------------------------------
//Func : gdn_scan_simt
//SIMT path (GPUs before sm_100): one block per (sequence of the window, value head, 32 state columns); walks the sequence's chunks in order. The next
//chunk's W and this chunk's decayed keys are copied in while the block computes (async copies, single buffers).
//  in: ws (in/out) — records (writes Delta and the start state of each chunk); tab; cb, ce — window chunks; s_lo —
//      first sequence of the window; Hv; state_in, state_out — slot pools
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) gdn_scan_simt(float * ws, const seqtab_t tab, uint32_t cb, uint32_t ce, uint32_t s_lo, uint32_t Hv,
                                              const float * state_in, float * state_out, uint32_t sbf, uint32_t Sv)
{
    extern __shared__ __align__(16) float sm[];
    float * Ws = sm;                       // [C][LS]
    float * Kt = Ws + C * LS;              // [C][LS]
    float * Sc = Kt + C * LS;              // [D][CBS]
    float * Dl = Sc + D * CBS;              // [C][CBS]
    float * Us = Dl + C * CBS;              // [C][CBS] this block's columns of U
    float * Gc = Us + C * CBS;              // exp(G_C) of the chunk
    const uint32_t s = s_lo + blockIdx.x, h = blockIdx.y, c0 = blockIdx.z * CBS, tid = threadIdx.x;
    const uint32_t g0 = max(tab.c0[s], cb), g1 = min(tab.c0[s + 1], ce);
    // W, U columns and exp(G_C) of a chunk, as one async group
    auto stage_w = [&](uint32_t gc) {
        const float * r = ws + (QML_CAST(size_t, gc - cb) * Hv + h) * REC;
        stage_tile(Ws, r + R_W, tid);
        for (int e = tid; e < C * CBS / 4; e += NT)
            __pipeline_memcpy_async(Us + (e / (CBS / 4)) * CBS + (e % (CBS / 4)) * 4, r + R_U + QML_CAST(size_t, e / (CBS / 4)) * D + c0 + (e % (CBS / 4)) * 4, 16);
        if (tid == 0)
            __pipeline_memcpy_async(Gc, r + R_GC, 4);
    };
    const size_t sbase = (QML_CAST(size_t, tab.slot[s]) * Hv + h) * D * Sv;
    const float * sin = g0 == tab.c0[s] ? state_in : state_out;   // values from sbase (read_state: the pool's value size)
    stage_w(g0);
    __pipeline_commit();
    for (int e = tid; e < D * CBS; e += NT)
    {
        const int cc = e / D, l = e % D;
        Sc[l * CBS + cc] = read_state(sin, sbase + QML_CAST(size_t, c0 + cc) * D + l, sbf);
    }
    for (uint32_t gc = g0; gc < g1; gc++)
    {
        float * rec = ws + (QML_CAST(size_t, gc - cb) * Hv + h) * REC;
        stage_tile(Kt, rec + R_KT, tid);
        __pipeline_commit();
        __pipeline_wait_prior(1);                             // W of this chunk is in
        __syncthreads();
        for (int e = tid; e < D * CBS; e += NT)               // the start state, for the output kernel
        {
            const int l = e / CBS, cc = e % CBS;
            rec[R_H + QML_CAST(size_t, l) * D + c0 + cc] = Sc[e];
        }
        {
            // Delta = U - W S: rows i and i + 32, columns cq..cq+3 per thread (each W and S value read once, used 4 / 2 times)
            const int i = tid / 8, cq = (tid % 8) * 4;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll 8
            for (int l = 0; l < D; l++)
            {
                const float w = Ws[i * LS + l], w2 = Ws[(i + 32) * LS + l];
                const float4 sv = *QML_PTR_CAST(const float4 *, Sc + l * CBS + cq);
                a0 += w * sv.x; a1 += w * sv.y; a2 += w * sv.z; a3 += w * sv.w;
                b0 += w2 * sv.x; b1 += w2 * sv.y; b2 += w2 * sv.z; b3 += w2 * sv.w;
            }
            const float4 u = *QML_PTR_CAST(const float4 *, Us + i * CBS + cq), u2 = *QML_PTR_CAST(const float4 *, Us + (i + 32) * CBS + cq);
            const float4 da = make_float4(u.x - a0, u.y - a1, u.z - a2, u.w - a3);
            const float4 db = make_float4(u2.x - b0, u2.y - b1, u2.z - b2, u2.w - b3);
            *QML_PTR_CAST(float4 *, Dl + i * CBS + cq) = da;
            *QML_PTR_CAST(float4 *, Dl + (i + 32) * CBS + cq) = db;
            *QML_PTR_CAST(float4 *, rec + R_DL + QML_CAST(size_t, i) * D + c0 + cq) = da;
            *QML_PTR_CAST(float4 *, rec + R_DL + QML_CAST(size_t, i + 32) * D + c0 + cq) = db;
        }
        __syncthreads();                                      // W, U no longer read, Delta complete
        const float gc_now = Gc[0];
        const bool more = gc + 1 < g1;
        if (more)
        {
            __syncthreads();                                  // every thread has read exp(G_C)
            stage_w(gc + 1);
            __pipeline_commit();
            __pipeline_wait_prior(1);                         // this chunk's keys are in
        }
        else
            __pipeline_wait_prior(0);
        __syncthreads();
        {
            // S = exp(G_C) S + Kt^T Delta: rows l and l + 64, columns cq..cq+7 per thread; each thread reads and writes
            // only its own entries of S
            const int l = tid / 4, cq = (tid % 4) * 8;
            const float gcv = gc_now;
            float acc[2][8];
            for (int r = 0; r < 2; r++)
                for (int b2 = 0; b2 < 8; b2++)
                    acc[r][b2] = gcv * Sc[(l + 64 * r) * CBS + cq + b2];
#pragma unroll 8
            for (int j = 0; j < C; j++)
            {
                const float k0 = Kt[j * LS + l], k1 = Kt[j * LS + l + 64];
                const float4 x = *QML_PTR_CAST(const float4 *, Dl + j * CBS + cq), y = *QML_PTR_CAST(const float4 *, Dl + j * CBS + cq + 4);
                acc[0][0] += k0 * x.x; acc[0][1] += k0 * x.y; acc[0][2] += k0 * x.z; acc[0][3] += k0 * x.w;
                acc[0][4] += k0 * y.x; acc[0][5] += k0 * y.y; acc[0][6] += k0 * y.z; acc[0][7] += k0 * y.w;
                acc[1][0] += k1 * x.x; acc[1][1] += k1 * x.y; acc[1][2] += k1 * x.z; acc[1][3] += k1 * x.w;
                acc[1][4] += k1 * y.x; acc[1][5] += k1 * y.y; acc[1][6] += k1 * y.z; acc[1][7] += k1 * y.w;
            }
            for (int r = 0; r < 2; r++)
                for (int b2 = 0; b2 < 8; b2++)
                    Sc[(l + 64 * r) * CBS + cq + b2] = round_state(acc[r][b2], sbf);
        }
        __syncthreads();                                      // S updated, keys no longer read
    }
    float * so = state_out;
    for (int e = tid; e < D * CBS; e += NT)
    {
        const int cc = e / D, l = e % D;
        write_state(so, sbase + QML_CAST(size_t, c0 + cc) * D + l, Sc[l * CBS + cc], sbf);
    }
}

//------------------------------------------------------------
//Func : gdn_out
//SIMT path: one block per (chunk of the window, value head, 64 output columns): O = exp(G) Q S_start + P Delta
//  in: ws — records; tab; cb; Hv; out (out)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(NT) gdn_out(const float * ws, const seqtab_t tab, uint32_t cb, uint32_t Hv, float * out, uint32_t Sv)
{
    extern __shared__ __align__(16) float sm[];
    float * Qs = sm;                       // [C][LD]
    float * Hs = Qs + C * LD;              // [D][OC]
    float * Ps = Hs + D * OC;              // [C][C+1]
    float * Ds = Ps + C * (C + 1);         // [C][OC]
    const uint32_t c = blockIdx.x, h = blockIdx.y, hf = blockIdx.z * OC, tid = threadIdx.x;
    uint32_t tok, len;
    chunk_of(tab, cb + c, tok, len);
    const float * rec = ws + (QML_CAST(size_t, c) * Hv + h) * REC;
    for (int e = tid; e < C * D / 4; e += NT)
    {
        const int i = e / (D / 4), l = (e % (D / 4)) * 4;
        const float4 qv = *QML_PTR_CAST(const float4 *, rec + R_QG + QML_CAST(size_t, i) * D + l);
        float * qd = Qs + i * LD + l;
        qd[0] = qv.x; qd[1] = qv.y; qd[2] = qv.z; qd[3] = qv.w;
    }
    for (int e = tid; e < D * OC / 4; e += NT)
    {
        const int l2 = e / (OC / 4), cq = (e % (OC / 4)) * 4;
        *QML_PTR_CAST(float4 *, Hs + l2 * OC + cq) = *QML_PTR_CAST(const float4 *, rec + R_H + QML_CAST(size_t, l2) * D + hf + cq);
    }
    for (int e = tid; e < C * C; e += NT)
        Ps[(e / C) * (C + 1) + e % C] = rec[R_P + e];
    for (int e = tid; e < C * OC / 4; e += NT)
    {
        const int i = e / (OC / 4), cq = (e % (OC / 4)) * 4;
        *QML_PTR_CAST(float4 *, Ds + i * OC + cq) = *QML_PTR_CAST(const float4 *, rec + R_DL + QML_CAST(size_t, i) * D + hf + cq);
    }
    __syncthreads();
    // 64 x 64 outputs: 4 rows x 4 columns per thread
    const int i0 = (tid / 16) * 4, cq = (tid % 16) * 4;
    float acc[4][4] = {};
    for (int l = 0; l < D; l++)
    {
        const float4 hv = *QML_PTR_CAST(const float4 *, Hs + l * OC + cq);
        for (int a = 0; a < 4; a++)
        {
            const float qv = Qs[(i0 + a) * LD + l];
            acc[a][0] += qv * hv.x; acc[a][1] += qv * hv.y; acc[a][2] += qv * hv.z; acc[a][3] += qv * hv.w;
        }
    }
    for (int j = 0; j <= i0 + 3; j++)
    {
        const float4 dv = *QML_PTR_CAST(const float4 *, Ds + j * OC + cq);
        for (int a = 0; a < 4; a++)
        {
            const float pv = Ps[(i0 + a) * (C + 1) + j];      // zero above the diagonal
            acc[a][0] += pv * dv.x; acc[a][1] += pv * dv.y; acc[a][2] += pv * dv.z; acc[a][3] += pv * dv.w;
        }
    }
    for (int a = 0; a < 4; a++)
        if (QML_CAST(uint32_t, i0 + a) < len)
            *QML_PTR_CAST(float4 *, out + (QML_CAST(size_t, tok + i0 + a) * Hv + h) * Sv + hf + cq) = make_float4(acc[a][0], acc[a][1], acc[a][2], acc[a][3]);
}

constexpr int k_recur_cols = 4;   // state columns a warp of gdn_recur takes (Sk a multiple of 16)

//------------------------------------------------------------
//Func : ldf
//an input value as fp32 (fp32 or bf16 inputs: qml_tensor_gdn_t.in_type)
//  in: x
// out: the value
//------------------------------------------------------------
__device__ __forceinline__ float ldf(float x)
{
    return x;
}
__device__ __forceinline__ float ldf(__nv_bfloat16 x)
{
    return __bfloat162float(x);
}

//------------------------------------------------------------
//Func : gdn_recur
//token by token: one block per (sequence, value head, 4 k_recur_cols state columns), k_recur_cols columns per warp (their
//rows in registers, every column's loads issued before the first is used; a column's arithmetic is that of a warp of its own);
//waits first for the previous kernel (qml_tensor_griddep_wait; launched by qml_tensor_launch, PDL)
//  in: inputs and strides; Hk, Hv, head_map, scale; tab; state_in, state_out; out (out); slot_dev, slot_ds, slot_out_dev
//      (the slots read and written, or NULL); seq0; g_ch, v_scale; state_mid, tok_next (an MTP check); sbf; slot_mid_dev (the
//      slots state_mid is written at, or NULL: the slots read); chain (qml_tensor_gdn_t.chain)
// out: none
//------------------------------------------------------------
template <int S, typename TI = float>
__global__ void __launch_bounds__(128) gdn_recur(const TI * q, const TI * k, const TI * v, const float * g, const float * beta,
                                                uint64_t q_ts, uint64_t k_ts, uint64_t v_ts, uint32_t Hk, uint32_t Hv,
                                                uint32_t head_map, float scale, const seqtab_t tab, const float * state_in,
                                                float * state_out, float * out, const uint32_t * slot_dev, uint32_t slot_ds,
                                                const uint32_t * slot_out_dev, uint32_t seq0, uint32_t g_ch, const float * v_scale,
                                                float * state_mid, uint32_t tok_next, uint32_t sbf, const uint32_t * slot_mid_dev, uint32_t Sv, uint32_t chain)
{
    qml_tensor_griddep_wait();
    constexpr int R = S / 32, CW = k_recur_cols;
    const uint32_t sq = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, col0 = (blockIdx.z * 4 + threadIdx.y) * CW;
    const uint32_t kh = head_map ? h / (Hv / Hk) : h % Hk;
    const uint32_t slot = slot_dev ? slot_dev[QML_CAST(size_t, chain ? tab.tok[sq] : seq0 + sq) * slot_ds] : tab.slot[sq];
    // a value head's state: Sv columns (value channels) of S rows (key channels); column c at + c S
    const size_t sbase = (QML_CAST(size_t, slot) * Hv + h) * S * Sv + QML_CAST(size_t, col0) * S;
    float s[CW][R];
#pragma unroll
    for (int c = 0; c < CW; c++)
#pragma unroll
        for (int r = 0; r < R; r++)
            s[c][r] = read_state(state_in, sbase + QML_CAST(size_t, c) * S + lane + 32 * r, sbf);
    const uint32_t t0 = tab.tok[sq], n = tok_next ? 2u : tab.len[sq];
    for (uint32_t t = 0; t < n; t++)
    {
        const size_t tok = QML_CAST(size_t, t0) + (tok_next ? t * tok_next : t);
        if (t && (chain || (tok_next && t == 1)))
        {
            // the state after the first token (an MTP check), at slot_mid_dev's slot or the slot read; chain: after each token, at
            // its row's slot_out_dev
            const uint32_t ms = chain ? slot_out_dev[(tok - 1) * slot_ds] : slot_mid_dev ? slot_mid_dev[QML_CAST(size_t, seq0 + sq) * slot_ds] : slot;
            float * const mid = chain ? state_out : state_mid;
            const size_t mbase = (QML_CAST(size_t, ms) * Hv + h) * S * Sv + QML_CAST(size_t, col0) * S;
#pragma unroll
            for (int c = 0; c < CW; c++)
#pragma unroll
                for (int r = 0; r < R; r++)
                    write_state(mid, mbase + QML_CAST(size_t, c) * S + lane + 32 * r, s[c][r], sbf);
        }
        const TI * kp = k + tok * k_ts + QML_CAST(size_t, kh) * S;
        const TI * qp = q + tok * q_ts + QML_CAST(size_t, kh) * S;
        float kr[R], qr[R], ex[R];
#pragma unroll
        for (int r = 0; r < R; r++)
        {
            kr[r] = ldf(kp[lane + 32 * r]);
            qr[r] = ldf(qp[lane + 32 * r]);
            ex[r] = g_ch ? expf(g[(tok * Hv + h) * S + lane + 32 * r]) : 0.f;   // a decay per key channel
        }
        const float b = beta[tok * Hv + h], vs = v_scale ? v_scale[tok * Hv + h] : 1.f;
        const float a = g_ch ? 0.f : expf(g[tok * Hv + h]);
#pragma unroll
        for (int c = 0; c < CW; c++)
        {
            const float vv = ldf(v[tok * v_ts + QML_CAST(size_t, h) * Sv + col0 + c]) * vs;
            float o = 0.f;
            if (g_ch)
            {
                // each key row of the state decays by its own factor before the delta rule
                float kv = 0.f;
#pragma unroll
                for (int r = 0; r < R; r++)
                {
                    s[c][r] *= ex[r];
                    kv += s[c][r] * kr[r];
                }
                kv = warp_sum(kv);
                const float delta = (vv - kv) * b;
#pragma unroll
                for (int r = 0; r < R; r++)
                {
                    s[c][r] += kr[r] * delta;
                    o += s[c][r] * qr[r];
                }
            }
            else
            {
                float kv = 0.f;
#pragma unroll
                for (int r = 0; r < R; r++)
                    kv += s[c][r] * kr[r];
                kv = warp_sum(kv);
                const float delta = (vv - a * kv) * b;
#pragma unroll
                for (int r = 0; r < R; r++)
                {
                    s[c][r] = a * s[c][r] + kr[r] * delta;
                    o += s[c][r] * qr[r];
                }
            }
            o = warp_sum(o);
            if (lane == 0)
                out[(tok * Hv + h) * Sv + col0 + c] = o * scale;
#pragma unroll
            for (int r = 0; r < R; r++)                          // a bf16 pool: the next token starts from stored values
                s[c][r] = round_state(s[c][r], sbf);
        }
    }
    const uint32_t os = slot_out_dev ? slot_out_dev[QML_CAST(size_t, chain ? t0 + n - 1 : seq0 + sq) * slot_ds] : slot;
    const size_t obase = (QML_CAST(size_t, os) * Hv + h) * S * Sv + QML_CAST(size_t, col0) * S;
#pragma unroll
    for (int c = 0; c < CW; c++)
#pragma unroll
        for (int r = 0; r < R; r++)
            write_state(state_out, obase + QML_CAST(size_t, c) * S + lane + 32 * r, s[c][r], sbf);
}

//------------------------------------------------------------
//Func : gdn_recur_w
//loads its state (an earlier step's), then waits for the previous kernel (qml_tensor_griddep_wait; launched by
//qml_tensor_launch, PDL)
//gdn_recur for one-token sequences of a bf16 pool with qml_tensor_gdn_t.any_order: a lane holds S / 32 neighbouring rows of a column, read and
//written as one 4 or 8 byte value (a warp's load is a whole column: S * 2 bytes an instruction, against 64), 8 columns per
//warp. The same products per value; a column's two sums add a lane's rows first, so the bits differ from gdn_recur's
//  in: as gdn_recur (state pools bf16)
// out: none
//------------------------------------------------------------
template <int S, typename TI = float>
__global__ void __launch_bounds__(128) gdn_recur_w(const TI * q, const TI * k, const TI * v, const float * g, const float * beta,
                                                  uint64_t q_ts, uint64_t k_ts, uint64_t v_ts, uint32_t Hk, uint32_t Hv,
                                                  uint32_t head_map, float scale, const seqtab_t tab, const float * state_in,
                                                  float * state_out, float * out, const uint32_t * slot_dev, uint32_t slot_ds,
                                                  const uint32_t * slot_out_dev, uint32_t seq0, uint32_t g_ch, const float * v_scale,
                                                  float * state_mid, uint32_t tok_next, const uint32_t * slot_mid_dev, uint32_t chain)
{
    constexpr int R = S / 32, CW = 8;
    const uint32_t sq = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, col0 = (blockIdx.z * 4 + threadIdx.y) * CW;
    const uint32_t kh = head_map ? h / (Hv / Hk) : h % Hk;
    const uint32_t slot = slot_dev ? slot_dev[QML_CAST(size_t, chain ? tab.tok[sq] : seq0 + sq) * slot_ds] : tab.slot[sq];
    const size_t sbase = (QML_CAST(size_t, slot) * Hv + h) * S * S + QML_CAST(size_t, col0) * S + QML_CAST(size_t, R) * lane;   // column c: + c S
    // a lane's R rows of a column as one value (8 bytes for 4 rows, 4 for 2)
    const auto rd = [](const __nv_bfloat16 * at, float * o)
    {
        const unsigned long long w = R == 4 ? *QML_PTR_CAST(const unsigned long long *, at) : *QML_PTR_CAST(const uint32_t *, at);
#pragma unroll
        for (int r = 0; r < R; r++)
            o[r] = __uint_as_float(QML_CAST(uint32_t, (w >> (16 * r)) & 0xffffu) << 16);
    };
    const auto wr = [](__nv_bfloat16 * at, const float * o)
    {
        unsigned long long w = 0;
#pragma unroll
        for (int r = 0; r < R; r++)
            w |= QML_CAST(unsigned long long, __bfloat16_as_ushort(__float2bfloat16_rn(o[r]))) << (16 * r);
        if (R == 4)
            *QML_PTR_CAST(unsigned long long *, at) = w;
        else
            *QML_PTR_CAST(uint32_t *, at) = QML_CAST(uint32_t, w);
    };
    float s[CW][R];
#pragma unroll
    for (int c = 0; c < CW; c++)
        rd(QML_PTR_CAST(const __nv_bfloat16 *, state_in) + sbase + QML_CAST(size_t, c) * S, s[c]);
    qml_tensor_griddep_wait();                                    // the state is an earlier step's; q, k, v, g, beta this step's
    const uint32_t t0 = tab.tok[sq], n = tok_next ? 2u : tab.len[sq];
    for (uint32_t t = 0; t < n; t++)
    {
        const size_t tok = QML_CAST(size_t, t0) + (tok_next ? t * tok_next : t);
        if (t && (chain || (tok_next && t == 1)))
        {
            // the state after the first token (an MTP check), at slot_mid_dev's slot or the slot read; chain: after each token, at
            // its row's slot_out_dev
            const uint32_t ms = chain ? slot_out_dev[(tok - 1) * slot_ds] : slot_mid_dev ? slot_mid_dev[QML_CAST(size_t, seq0 + sq) * slot_ds] : slot;
            float * const mid = chain ? state_out : state_mid;
            const size_t mbase = (QML_CAST(size_t, ms) * Hv + h) * S * S + QML_CAST(size_t, col0) * S + QML_CAST(size_t, R) * lane;
#pragma unroll
            for (int c = 0; c < CW; c++)
                wr(QML_PTR_CAST(__nv_bfloat16 *, mid) + mbase + QML_CAST(size_t, c) * S, s[c]);
        }
        const TI * kp = k + tok * k_ts + QML_CAST(size_t, kh) * S + QML_CAST(size_t, R) * lane;
        const TI * qp = q + tok * q_ts + QML_CAST(size_t, kh) * S + QML_CAST(size_t, R) * lane;
        float kr[R], qr[R], ex[R];
#pragma unroll
        for (int r = 0; r < R; r++)
        {
            kr[r] = ldf(kp[r]);
            qr[r] = ldf(qp[r]);
            ex[r] = g_ch ? expf(g[(tok * Hv + h) * S + R * lane + r]) : 0.f;   // a decay per key channel
        }
        const float b = beta[tok * Hv + h], vs = v_scale ? v_scale[tok * Hv + h] : 1.f;
        const float a = g_ch ? 0.f : expf(g[tok * Hv + h]);
#pragma unroll
        for (int c = 0; c < CW; c++)
        {
            const float vv = ldf(v[tok * v_ts + QML_CAST(size_t, h) * S + col0 + c]) * vs;
            float o = 0.f, kv = 0.f;
#pragma unroll
            for (int r = 0; r < R; r++)
            {
                if (g_ch)
                    s[c][r] *= ex[r];
                kv += s[c][r] * kr[r];
            }
            kv = warp_sum(kv);
            const float delta = (vv - (g_ch ? kv : a * kv)) * b;
#pragma unroll
            for (int r = 0; r < R; r++)
            {
                s[c][r] = (g_ch ? s[c][r] : a * s[c][r]) + kr[r] * delta;
                o += s[c][r] * qr[r];
            }
            o = warp_sum(o);
            if (lane == 0)
                out[(tok * Hv + h) * S + col0 + c] = o * scale;
#pragma unroll
            for (int r = 0; r < R; r++)                          // the next token starts from stored values
                s[c][r] = round_state(s[c][r], 1);
        }
    }
    const uint32_t os = slot_out_dev ? slot_out_dev[QML_CAST(size_t, chain ? t0 + n - 1 : seq0 + sq) * slot_ds] : slot;
    const size_t obase = (QML_CAST(size_t, os) * Hv + h) * S * S + QML_CAST(size_t, col0) * S + QML_CAST(size_t, R) * lane;
#pragma unroll
    for (int c = 0; c < CW; c++)
        wr(QML_PTR_CAST(__nv_bfloat16 *, state_out) + obase + QML_CAST(size_t, c) * S, s[c]);
}

//------------------------------------------------------------
//Var : RL, RNT — the chunk kernels of a per-channel decay (Raon-1 RDA; state columns per scan block CB as gdn_scan): tokens
//per chunk (32, not C: the prep's tiles of 64 tokens would pass the 99 KiB of shared memory PREP_SMEM keeps to), threads;
//RREC — floats of one (chunk, value head) record in the workspace: W, U, QX, KL [RL][D] each, B [RL][RL], GL [D]
//------------------------------------------------------------
constexpr int RL = 32;
constexpr int RNT = 128;
constexpr size_t RREC = 4 * QML_CAST(size_t, RL) * D + QML_CAST(size_t, RL) * RL + D;
constexpr size_t RPREP_SMEM = (3 * QML_CAST(size_t, RL) * D + 3 * QML_CAST(size_t, RL) * RL + D) * sizeof(float);
constexpr size_t RSCAN_SMEM = (QML_CAST(size_t, CB) * D + 3 * QML_CAST(size_t, RL) * D + 2 * QML_CAST(size_t, RL) * CB +
                               QML_CAST(size_t, RL) * RL + D) * sizeof(float);

//------------------------------------------------------------
//Func : rda_prep_k
//what a chunk of a per-channel decay needs apart from the state, one block per (chunk, value head). With gamma_i the
//cumulative log decay of chunk token i (per key channel), every exponent at most 0:
//  A[i][j] = sum_d k_i k_j e^(gamma_i - gamma_j) (j < i), B[i][j] = sum_d q_i k_j e^(gamma_i - gamma_j) (j <= i),
//  T = (I + diag(beta) A)^-1 diag(beta), W = T (k e^gamma), U = T (v times its scale), QX = q e^gamma, KL = k e^(gamma_L - gamma)
//so that with the state S0 before the chunk: Delta = U - W S0, o = QX S0 + B Delta, S = e^gamma_L S0 + KL^T Delta (rda_scan_k):
//the recurrence of gdn_recur's per-channel branch
//  in: inputs (as gdn_recur); tok0 — first token row of the window; rec (out) — records [chunk][Hv]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(RNT) rda_prep_k(const float * q, const float * k, const float * v, const float * g, const float * beta,
                                                  uint64_t q_ts, uint64_t k_ts, uint64_t v_ts, uint32_t Hk, uint32_t Hv, uint32_t head_map,
                                                  const float * v_scale, uint32_t tok0, float * rec)
{
    extern __shared__ float sm[];
    float * K = sm;                                  // [RL][D]
    float * Q = K + RL * D;
    float * G = Q + RL * D;
    float * A = G + RL * D;                          // [RL][RL]
    float * B = A + RL * RL;
    float * T = B + RL * RL;
    float * gl = T + RL * RL;                        // [D]
    const uint32_t ch = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const uint32_t kh = head_map ? h / (Hv / Hk) : h % Hk;
    const size_t t0 = QML_CAST(size_t, tok0) + QML_CAST(size_t, ch) * RL;
    float * r = rec + (QML_CAST(size_t, ch) * Hv + h) * RREC;
    float * rW = r, * rU = r + RL * D, * rQ = r + 2 * RL * D, * rK = r + 3 * RL * D, * rB = r + 4 * RL * D, * rG = rB + RL * RL;
    for (uint32_t e = tid; e < RL * D; e += RNT)
    {
        const size_t tok = t0 + e / D;
        const uint32_t d = e % D;
        K[e] = k[tok * k_ts + QML_CAST(size_t, kh) * D + d];
        Q[e] = q[tok * q_ts + QML_CAST(size_t, kh) * D + d];
        G[e] = g[(tok * Hv + h) * D + d];
    }
    __syncthreads();
    {
        float acc = 0.f;                             // one thread per key channel
        for (uint32_t i = 0; i < RL; i++)
        {
            acc += G[i * D + tid];
            G[i * D + tid] = acc;
        }
        gl[tid] = acc;
        rG[tid] = acc;
    }
    __syncthreads();
    for (uint32_t pp = tid; pp < RL * RL; pp += RNT)
    {
        const uint32_t i = pp / RL, j = pp % RL;
        float a = 0.f, b = 0.f;
        if (j <= i)
            for (uint32_t dd = 0; dd < D; dd++)
            {
                const uint32_t d = (dd + tid) & (D - 1);   // rotated: the warp's rows on different banks
                const float x = __expf(G[i * D + d] - G[j * D + d]) * K[j * D + d];
                a += K[i * D + d] * x;
                b += Q[i * D + d] * x;
            }
        A[pp] = j < i ? a : 0.f;
        B[pp] = b;
        rB[pp] = b;
    }
    __syncthreads();
    if (tid < RL)                                    // T, one column per thread: T[i][j] = beta_i (delta_ij - sum_m<i A[i][m] T[m][j])
        for (uint32_t i = 0; i < RL; i++)
        {
            float x = i == tid ? 1.f : 0.f;
            for (uint32_t m2 = tid; m2 < i; m2++)
                x -= A[i * RL + m2] * T[m2 * RL + tid];
            T[i * RL + tid] = i < tid ? 0.f : x * beta[(t0 + i) * Hv + h];
        }
    for (uint32_t e = tid; e < RL * D; e += RNT)
    {
        const float gm = G[e], kk = K[e];
        rK[e] = kk * __expf(gl[e % D] - gm);
        rQ[e] = Q[e] * __expf(gm);
        G[e] = kk * __expf(gm);                      // k e^gamma, for W
    }
    __syncthreads();
    for (uint32_t e = tid; e < RL * D; e += RNT)     // v times its scale into K
    {
        const size_t tok = t0 + e / D;
        K[e] = v[tok * v_ts + QML_CAST(size_t, h) * D + e % D] * (v_scale ? v_scale[tok * Hv + h] : 1.f);
    }
    __syncthreads();
    for (uint32_t i = 0; i < RL; i++)                // one thread per channel d
    {
        float w = 0.f, u = 0.f;
        for (uint32_t j = 0; j <= i; j++)
        {
            const float t = T[i * RL + j];
            w += t * G[j * D + tid];
            u += t * K[j * D + tid];
        }
        rW[i * D + tid] = w;
        rU[i * D + tid] = u;
    }
}

//------------------------------------------------------------
//Func : rda_scan_k
//the state through a window's chunks in order, one block per (value head, CB state columns): Delta = U - W S0,
//o = QX S0 + B Delta, S = e^gamma_L S0 + KL^T Delta (rda_prep_k's records)
//  in: rec — records; n_ch — chunks; tok0 — first token row; Hv; scale; state_in — read at the start (slot); state_out; out
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(RNT) rda_scan_k(const float * rec, uint32_t n_ch, uint32_t tok0, uint32_t Hv, float scale, uint32_t slot,
                                                  const float * state_in, float * state_out, float * out, uint32_t sbf)
{
    extern __shared__ float sm[];
    float * S = sm;                                  // [CB][D]
    float * W = S + CB * D;                         // [RL][D]
    float * QX = W + RL * D;
    float * KL = QX + RL * D;
    float * U = KL + RL * D;                         // [RL][CB]
    float * DL = U + RL * CB;
    float * B = DL + RL * CB;                       // [RL][RL]
    float * gl = B + RL * RL;                        // [D]
    const uint32_t h = blockIdx.x, col0 = blockIdx.y * CB, tid = threadIdx.x;
    const size_t sbase = (QML_CAST(size_t, slot) * Hv + h) * D * D + QML_CAST(size_t, col0) * D;
    for (uint32_t e = tid; e < CB * D; e += RNT)
        S[e] = read_state(state_in, sbase + e, sbf);
    for (uint32_t ch = 0; ch < n_ch; ch++)
    {
        const float * r = rec + (QML_CAST(size_t, ch) * Hv + h) * RREC;
        __syncthreads();
        for (uint32_t e = tid; e < RL * D; e += RNT)
        {
            W[e] = r[e];
            QX[e] = r[2 * RL * D + e];
            KL[e] = r[3 * RL * D + e];
        }
        for (uint32_t e = tid; e < RL * CB; e += RNT)
            U[e] = r[RL * D + (e / CB) * D + col0 + e % CB];
        for (uint32_t e = tid; e < RL * RL; e += RNT)
            B[e] = r[4 * RL * D + e];
        gl[tid] = r[4 * RL * D + RL * RL + tid];
        __syncthreads();
        float pv[RL * CB / RNT];
        for (uint32_t k2 = 0; k2 < RL * CB / RNT; k2++)
        {
            const uint32_t pp = tid + k2 * RNT, i = pp / CB, c = pp % CB;
            float wsum = 0.f, o = 0.f;
            for (uint32_t dd = 0; dd < D; dd++)
            {
                const uint32_t d = (dd + tid) & (D - 1);
                wsum += W[i * D + d] * S[c * D + d];
                o += QX[i * D + d] * S[c * D + d];
            }
            DL[pp] = U[pp] - wsum;
            pv[k2] = o;
        }
        __syncthreads();
        for (uint32_t k2 = 0; k2 < RL * CB / RNT; k2++)
        {
            const uint32_t pp = tid + k2 * RNT, i = pp / CB, c = pp % CB;
            float o = pv[k2];
            for (uint32_t j = 0; j <= i; j++)
                o += B[i * RL + j] * DL[j * CB + c];
            out[((QML_CAST(size_t, tok0) + QML_CAST(size_t, ch) * RL + i) * Hv + h) * D + col0 + c] = o * scale;
        }
        for (uint32_t e = tid; e < CB * D; e += RNT)
        {
            const uint32_t c = e / D, d = e % D;
            float s = __expf(gl[d]) * S[e];
            for (uint32_t j = 0; j < RL; j++)
                s += KL[j * D + d] * DL[j * CB + c];
            S[e] = round_state(s, sbf);
        }
    }
    __syncthreads();
    for (uint32_t e = tid; e < CB * D; e += RNT)
        write_state(state_out, sbase + e, S[e], sbf);
}

//------------------------------------------------------------
//Func : seqs_ok
//the checks every pass makes before a launch: ranges inside n_all, no overlap, slot in range, one sequence per slot
//  in: seqs, n_seqs; n_all; n_slots
// out: true when the table may reach the GPU
//------------------------------------------------------------
bool seqs_ok(const qml_tensor_seq_t * seqs, uint32_t n_seqs, uint32_t n_all, uint32_t n_slots)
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

//------------------------------------------------------------
//Func : tc_path
//which chunked path runs: the device's generation table says (tensor: the tensor-core one with fused outputs on
//sm_100, the SIMT one on sm_89 where it measured faster); QML_NK_GDN_PATH=tc / simt overrides (tests run both). Both
//give the same result within rounding.
//  in: none
// out: true for the tensor-core path
//------------------------------------------------------------
bool tc_path()
{
    const char * e = qml_env_get(QML_ENV_NK_GDN_PATH);
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8)
        return false;                                         // no tf32 mma
    if (e && !strcmp(e, "tc"))
        return true;
    if (e && !strcmp(e, "simt"))
        return false;
    return qml_gpu_tune(dev)->gdn_tensor_core != 0;
}

//------------------------------------------------------------
//Func : make_tab
//  in: seqs — checked sequences; n — how many (<= MAXS)
// out: the table passed by value, chunk starts filled
//------------------------------------------------------------
seqtab_t make_tab(const qml_tensor_seq_t * seqs, uint32_t n)
{
    seqtab_t t{};
    t.n = n;
    t.c0[0] = 0;
    for (uint32_t s = 0; s < n; s++)
    {
        t.tok[s] = seqs[s].tok_offset;
        t.len[s] = seqs[s].n_tokens;
        t.slot[s] = seqs[s].slot;
        t.c0[s + 1] = t.c0[s] + (seqs[s].n_tokens + C - 1) / C;
    }
    return t;
}

//------------------------------------------------------------
//Func : rda_chunked
//whole chunks of sequences with a per-channel decay: per sequence, windows of as many chunks as the workspace holds,
//rda_prep_k over the window's chunks at once, then rda_scan_k through them in order
//  in: p — layer call (g_ch, Sk = Sv = 128); seqs, n_seqs — lengths multiples of RL; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t rda_chunked(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st)
{
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(rda_prep_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, RPREP_SMEM)) == cudaSuccess &&
                             cudaFuncSetAttribute(rda_scan_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, RSCAN_SMEM)) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    const size_t per = QML_CAST(size_t, p->Hv) * RREC * sizeof(float);
    if (!ws || ws_bytes < per)
        return QML_TENSOR_E_SPACE;
    const uint32_t wc = QML_CAST(uint32_t, std::min<size_t>(ws_bytes / per, 1u << 20));
    const float scale = 1.0f / sqrtf(QML_CAST(float, p->Sk));
    float * rec = QML_PTR_CAST(float *, ws);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const uint32_t n_ch = seqs[s].n_tokens / RL;
        for (uint32_t cb = 0; cb < n_ch; cb += wc)
        {
            const uint32_t nc = std::min(wc, n_ch - cb), tok0 = seqs[s].tok_offset + cb * RL;
            rda_prep_k<<<dim3(nc, p->Hv), RNT, RPREP_SMEM, st>>>(p->q, p->k, p->v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv,
                                                                 p->head_map, p->v_scale, tok0, rec);
            rda_scan_k<<<dim3(p->Hv, D / CB), RNT, RSCAN_SMEM, st>>>(rec, nc, tok0, p->Hv, scale, seqs[s].slot, cb ? p->state_out : p->state_in,
                                                                      p->state_out, p->out, p->state_type == QML_TENSOR_T_BF16 ? 1u : 0u);
            if (cudaGetLastError() != cudaSuccess)
                return QML_TENSOR_E_CUDA;
        }
    }
    return QML_TENSOR_OK;
}

}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_gdn_ws_bytes
//  in: Hv; window_chunks
// out: workspace bytes of one window
//------------------------------------------------------------
size_t qml_tensor_gdn_ws_bytes(uint32_t Hv, uint32_t window_chunks)
{
    return QML_CAST(size_t, window_chunks ? window_chunks : 1) * Hv * REC * sizeof(float);
}

//------------------------------------------------------------
//Func : qml_tensor_gdn_check
//  in: p; seqs, n_seqs; chunked
// out: QML_TENSOR_OK or QML_TENSOR_E_ARG
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_check(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, int chunked)
{
    if (!p || !p->q || !p->k || !p->v || !p->g || !p->beta || !p->state_in || !p->state_out || !p->out)
        return QML_TENSOR_E_ARG;
    if (QML_PTR_CAST(const float *, p->out) == p->q || QML_PTR_CAST(const float *, p->out) == p->k || QML_PTR_CAST(const float *, p->out) == p->v ||
        QML_PTR_CAST(const float *, p->state_out) == p->q || QML_PTR_CAST(const float *, p->state_out) == p->v || p->state_out == p->out)
        return QML_TENSOR_E_ARG;
    // key and value head widths 64 or 128, keys 128 on the chunked kernel; a decay per key channel: the same width for both
    if (p->Hk == 0 || p->Hv == 0 || p->Hv % p->Hk != 0 || p->head_map > 1 || (p->Sk != p->Sv && p->g_ch))
        return QML_TENSOR_E_ARG;
    if ((chunked ? p->Sk != D : (p->Sk != 64 && p->Sk != 128)) || (p->Sv != 64 && p->Sv != 128))
        return QML_TENSOR_E_ARG;
    if (chunked && (p->g_ch || p->v_scale))                    // the chunked kernel has one decay per head and no V scale
        return QML_TENSOR_E_ARG;
    if (p->q_ts < QML_CAST(uint64_t, p->Hk) * p->Sk || p->k_ts < QML_CAST(uint64_t, p->Hk) * p->Sk || p->v_ts < QML_CAST(uint64_t, p->Hv) * p->Sv)
        return QML_TENSOR_E_ARG;
    return seqs_ok(seqs, n_seqs, p->n_all, p->n_slots) ? QML_TENSOR_OK : QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : qml_tensor_gdn_recurrent
//  in: p; seqs, n_seqs; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_recurrent(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    if (p && p->in_type != QML_TENSOR_T_F32 && p->in_type != QML_TENSOR_T_BF16)
        return QML_TENSOR_E_ARG;
    const qml_tensor_status_t ok = qml_tensor_gdn_check(p, seqs, n_seqs, 0);
    if (ok != QML_TENSOR_OK)
        return ok;
    for (uint32_t s = 0; s < n_seqs && p->tok_next; s++)
        if (!p->state_mid || seqs[s].n_tokens != 1 || QML_CAST(uint64_t, seqs[s].tok_offset) + p->tok_next >= p->n_all)
            return QML_TENSOR_E_ARG;
    if (p->chain && (p->tok_next || !p->slot_dev || !p->slot_out_dev))
        return QML_TENSOR_E_ARG;
    const float scale = 1.0f / sqrtf(QML_CAST(float, p->Sk));
    for (uint32_t s0 = 0; s0 < n_seqs; s0 += MAXS)
    {
        const uint32_t n = std::min<uint32_t>(MAXS, n_seqs - s0);
        const seqtab_t tab = make_tab(seqs + s0, n);
        const dim3 grid(n, p->Hv, p->Sv / (4 * k_recur_cols)), blk(32, 4);
        // one-token sequences of a bf16 pool with any_order: whole columns a load (gdn_recur_w; other bits; over many
        // tokens its 8 columns a warp are slower: 16 x 448 tokens 1.027 against 0.809 ms)
        bool wide = p->any_order && p->state_type == QML_TENSOR_T_BF16 && p->Sk == p->Sv;
        for (uint32_t s = s0; s < s0 + n && wide; s++)
            wide = seqs[s].n_tokens == 1 || p->chain;
        const dim3 gw(n, p->Hv, p->Sk / 32);
        // fp32 or bf16 inputs (qml_tensor_gdn_t.in_type)
        auto run = [&](auto tag) {
            using TI = decltype(tag);
            const TI * q = QML_PTR_CAST(const TI *, p->q), * k = QML_PTR_CAST(const TI *, p->k), * v = QML_PTR_CAST(const TI *, p->v);
            if (wide && p->Sk == 128)
                qml_tensor_launch(gdn_recur_w<128, TI>, gw, blk, 0, st, q, k, v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv,
                                                     p->head_map, scale, tab, p->state_in, p->state_out, p->out, p->slot_dev,
                                                     p->slot_dev_stride, p->slot_dev ? p->slot_out_dev : nullptr, s0, p->g_ch, p->v_scale, p->state_mid, p->tok_next, p->slot_dev ? p->slot_mid_dev : nullptr, p->chain);
            else if (wide)
                qml_tensor_launch(gdn_recur_w<64, TI>, gw, blk, 0, st, q, k, v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv,
                                                     p->head_map, scale, tab, p->state_in, p->state_out, p->out, p->slot_dev,
                                                     p->slot_dev_stride, p->slot_dev ? p->slot_out_dev : nullptr, s0, p->g_ch, p->v_scale, p->state_mid, p->tok_next, p->slot_dev ? p->slot_mid_dev : nullptr, p->chain);
            else if (p->Sk == 128)
                qml_tensor_launch(gdn_recur<128, TI>, grid, blk, 0, st, q, k, v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv,
                                                     p->head_map, scale, tab, p->state_in, p->state_out, p->out, p->slot_dev,
                                                     p->slot_dev_stride, p->slot_dev ? p->slot_out_dev : nullptr, s0, p->g_ch, p->v_scale, p->state_mid, p->tok_next, p->state_type == QML_TENSOR_T_BF16 ? 1u : 0u,
                                                    p->slot_dev ? p->slot_mid_dev : nullptr, p->Sv, p->chain);
            else
                qml_tensor_launch(gdn_recur<64, TI>, grid, blk, 0, st, q, k, v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk, p->Hv,
                                                    p->head_map, scale, tab, p->state_in, p->state_out, p->out, p->slot_dev,
                                                    p->slot_dev_stride, p->slot_dev ? p->slot_out_dev : nullptr, s0, p->g_ch, p->v_scale, p->state_mid, p->tok_next, p->state_type == QML_TENSOR_T_BF16 ? 1u : 0u,
                                                    p->slot_dev ? p->slot_mid_dev : nullptr, p->Sv, p->chain);
        };
        if (p->in_type == QML_TENSOR_T_BF16)
            run(__nv_bfloat16{});
        else
            run(0.f);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_gdn_chunked
//  in: p; seqs, n_seqs; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_chunked(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, void * ws,
                                   size_t ws_bytes, cudaStream_t st)
{
    if (p && p->in_type != QML_TENSOR_T_F32)
        return QML_TENSOR_E_ARG;                                // fp32 inputs only (bf16: qml_tensor_gdn_recurrent)
    const qml_tensor_status_t ok = qml_tensor_gdn_check(p, seqs, n_seqs, 1);
    if (ok != QML_TENSOR_OK)
        return ok;
    if (!ws || ws_bytes < qml_tensor_gdn_ws_bytes(p->Hv, 1))
        return QML_TENSOR_E_SPACE;
    const uint32_t wc = QML_CAST(uint32_t, std::min<size_t>(ws_bytes / qml_tensor_gdn_ws_bytes(p->Hv, 1), 1u << 20));
    if (cudaFuncSetAttribute(gdn_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, PREP_SMEM)) != cudaSuccess ||
        cudaFuncSetAttribute(gdn_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, SCAN_SMEM)) != cudaSuccess ||
        cudaFuncSetAttribute(gdn_scan_simt, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, SCAN_SMEM_S)) != cudaSuccess ||
        cudaFuncSetAttribute(gdn_out, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, OUT_SMEM)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    const bool tc = tc_path();
    float * rec = QML_PTR_CAST(float *, ws);
    const float scale = 1.0f / sqrtf(QML_CAST(float, D));
    for (uint32_t s0 = 0; s0 < n_seqs; s0 += MAXS)
    {
        const uint32_t n = std::min<uint32_t>(MAXS, n_seqs - s0);
        const seqtab_t tab = make_tab(seqs + s0, n);
        const uint32_t all = tab.c0[n];
        uint32_t s_lo = 0;
        for (uint32_t cb = 0; cb < all; cb += wc)
        {
            const uint32_t ce = std::min(all, cb + wc);
            while (tab.c0[s_lo + 1] <= cb)
                s_lo++;
            uint32_t s_hi = s_lo;
            while (tab.c0[s_hi + 1] < ce)
                s_hi++;
            gdn_prep<<<dim3(ce - cb, p->Hv), NT, PREP_SMEM, st>>>(p->q, p->k, p->v, p->g, p->beta, p->q_ts, p->k_ts, p->v_ts, p->Hk,
                                                                  p->Hv, p->head_map, scale, tab, cb, rec, p->Sv);
            if (tc)
                gdn_scan<<<dim3(s_hi - s_lo + 1, p->Hv, p->Sv / CB), NT, SCAN_SMEM, st>>>(rec, tab, cb, ce, s_lo, p->Hv, p->state_in,
                                                                                      p->state_out, p->out, p->state_type == QML_TENSOR_T_BF16 ? 1u : 0u, p->Sv);
            else
            {
                gdn_scan_simt<<<dim3(s_hi - s_lo + 1, p->Hv, p->Sv / CBS), NT, SCAN_SMEM_S, st>>>(rec, tab, cb, ce, s_lo, p->Hv, p->state_in,
                                                                                             p->state_out, p->state_type == QML_TENSOR_T_BF16 ? 1u : 0u, p->Sv);
                gdn_out<<<dim3(ce - cb, p->Hv, p->Sv / OC), NT, OUT_SMEM, st>>>(rec, tab, cb, p->Hv, p->out, p->Sv);
            }
            if (cudaGetLastError() != cudaSuccess)
                return QML_TENSOR_E_CUDA;
        }
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_gdn
//each sequence on the kernel that is faster for its length: the recurrent one below QML_TENSOR_GDN_CHUNK_MIN tokens
//(decode steps, short turns), the chunked one above; both give the same state layout and the same result within
//rounding, and each sequence's result does not depend on which others share the call
//  in: p; seqs, n_seqs; ws, ws_bytes — chunked workspace (unused when every sequence is short); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes,
                           cudaStream_t st)
{
    const qml_tensor_status_t ok = qml_tensor_gdn_check(p, seqs, n_seqs, 0);
    if (ok != QML_TENSOR_OK)
        return ok;
    for (uint32_t s = 0; s < n_seqs && p->tok_next; s++)
        if (!p->state_mid || seqs[s].n_tokens != 1 || QML_CAST(uint64_t, seqs[s].tok_offset) + p->tok_next >= p->n_all)
            return QML_TENSOR_E_ARG;
    std::vector<qml_tensor_seq_t> shrt, lng;
    for (uint32_t s = 0; s < n_seqs; s++)
        (seqs[s].n_tokens < QML_TENSOR_GDN_CHUNK_MIN || p->Sk != D ? shrt : lng).push_back(seqs[s]);
    if (!lng.empty())
    {
        const qml_tensor_status_t r = qml_tensor_gdn_chunked(p, lng.data(), QML_CAST(uint32_t, lng.size()), ws, ws_bytes, st);
        if (r != QML_TENSOR_OK)
            return r;
    }
    return shrt.empty() ? QML_TENSOR_OK : qml_tensor_gdn_recurrent(p, shrt.data(), QML_CAST(uint32_t, shrt.size()), st);
}

//------------------------------------------------------------
//Func : qml_tensor_gdn_aligned
//chunk boundaries at absolute positions (multiples of 64): per sequence, the part before the first boundary and the part
//after the last one run token by token, the whole 64-token chunks between run chunked. A chunk's arithmetic then
//depends only on its own tokens and the state before it, so a sequence fed in passes cut at multiples of 64 gives the
//same bits as one pass, whatever the cut (the engine's scheduler cuts prefill there), and other sequences never matter.
//state_in is read only where a sequence starts; every later part continues from state_out.
//  in: p — layer call; seqs, n_seqs — sequences with their first positions; ws, ws_bytes — chunked workspace; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_aligned(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes,
                                   cudaStream_t st)
{
    if (p && p->in_type != QML_TENSOR_T_F32)
        return QML_TENSOR_E_ARG;                                // fp32 inputs only (bf16: qml_tensor_gdn_recurrent)
    if (!seqs || n_seqs == 0)
        return QML_TENSOR_E_ARG;
    std::vector<qml_tensor_seq_t> plain(n_seqs);
    for (uint32_t i = 0; i < n_seqs; i++)
        plain[i] = {seqs[i].tok_offset, seqs[i].n_tokens, seqs[i].slot};
    const qml_tensor_status_t ok = qml_tensor_gdn_check(p, plain.data(), n_seqs, 0);
    if (ok != QML_TENSOR_OK)
        return ok;
    const bool rda = p->g_ch && p->Sk == D && p->Sv == D;     // per-channel decay: whole chunks through rda_prep_k / rda_scan_k
    const bool chunk_ok = p->Sk == D && ((!p->g_ch && !p->v_scale) || rda);
    // per sequence: head [p0, h), body [h, b) (whole aligned chunks), tail [b, p1)
    std::vector<qml_tensor_seq_t> head, body_first, body_cont, tail_first, tail_cont;
    for (uint32_t i = 0; i < n_seqs; i++)
    {
        const uint64_t p0 = seqs[i].pos0, p1 = p0 + seqs[i].n_tokens;
        uint64_t h = std::min<uint64_t>(p1, (p0 + C - 1) / C * C), b = std::max<uint64_t>(h, p1 / C * C);
        if (!chunk_ok)
            h = b = p1;                                       // no chunked kernel for this head dim: all token by token
        const uint32_t t0 = seqs[i].tok_offset, sl = seqs[i].slot;
        if (h > p0)
            head.push_back({t0, QML_CAST(uint32_t, h - p0), sl});
        if (b > h)
            (h > p0 ? body_cont : body_first).push_back({t0 + QML_CAST(uint32_t, h - p0), QML_CAST(uint32_t, b - h), sl});
        if (p1 > b)
            (b > p0 ? tail_cont : tail_first).push_back({t0 + QML_CAST(uint32_t, b - p0), QML_CAST(uint32_t, p1 - b), sl});
    }
    qml_tensor_gdn_t cont = *p;
    cont.state_in = p->state_out;                             // later parts continue from what the earlier ones wrote
    qml_tensor_status_t r = QML_TENSOR_OK;
    if (!head.empty())
        r = qml_tensor_gdn_recurrent(p, head.data(), QML_CAST(uint32_t, head.size()), st);
    if (r == QML_TENSOR_OK && !body_first.empty())
        r = rda ? rda_chunked(p, body_first.data(), QML_CAST(uint32_t, body_first.size()), ws, ws_bytes, st)
                : qml_tensor_gdn_chunked(p, body_first.data(), QML_CAST(uint32_t, body_first.size()), ws, ws_bytes, st);
    if (r == QML_TENSOR_OK && !body_cont.empty())
        r = rda ? rda_chunked(&cont, body_cont.data(), QML_CAST(uint32_t, body_cont.size()), ws, ws_bytes, st)
                : qml_tensor_gdn_chunked(&cont, body_cont.data(), QML_CAST(uint32_t, body_cont.size()), ws, ws_bytes, st);
    if (r == QML_TENSOR_OK && !tail_first.empty())
        r = qml_tensor_gdn_recurrent(p, tail_first.data(), QML_CAST(uint32_t, tail_first.size()), st);
    if (r == QML_TENSOR_OK && !tail_cont.empty())
        r = qml_tensor_gdn_recurrent(&cont, tail_cont.data(), QML_CAST(uint32_t, tail_cont.size()), st);
    return r;
}
