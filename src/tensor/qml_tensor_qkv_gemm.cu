// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_qkv_gemm.cu — QKV projection with the post-processing in the epilogue.
//
// One block computes 32 tokens x one head's D columns (query, gate, K or V of one head) on tensor cores:
// mma.sync m16n8k16 bf16 x bf16 -> fp32, operands staged by cp.async in 3 stages, fragments by ldmatrix. The K loop runs
// in one fixed order with no split, so a token row's result does not depend on which other tokens share the pass
// (batch invariance). The fp32 tile then goes to shared memory and each warp finishes rows: RMS norm (weight), NEOX
// partial RoPE, attn_scale for the query, f16 written to Q / gate outputs or into the KV pool rows of the token's own
// slot and position. The projection itself is never written to memory.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

namespace
{
constexpr int BM = 32;        // tokens per block
constexpr int BK = 32;        // K per stage
constexpr int LDS = BK + 8;   // shared row stride in halves (80 bytes: conflict-free ldmatrix)
constexpr int STAGES = 3;
constexpr int NT = 256;
constexpr int MAXS = 128;

//------------------------------------------------------------
//Type : gtab_t — the sequences of the call sorted by first token, passed by value
//------------------------------------------------------------
struct gtab_t
{
    uint32_t n;
    uint32_t tok[MAXS], len[MAXS], slot[MAXS], pos0[MAXS];
};

//------------------------------------------------------------
//Func : cp_async16
//16-byte async copy global -> shared; src_bytes 0 fills zeros
//  in: dst (shared), src (global), src_bytes
// out: none
//------------------------------------------------------------
__device__ inline void cp_async16(void * dst, const void * src, int src_bytes)
{
    const unsigned d = QML_CAST(unsigned, __cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
}

//------------------------------------------------------------
//Func : ldsm_x4
//four 8x8 b16 matrices from shared memory (ldmatrix)
//  in: p — this lane's row address; r (out)
// out: none
//------------------------------------------------------------
__device__ inline void ldsm_x4(const void * p, uint32_t r[4])
{
    const unsigned a = QML_CAST(unsigned, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

//------------------------------------------------------------
//Func : mma_bf16
//m16n8k16 bf16 x bf16 -> fp32
//  in: c (in/out); a; b
// out: none
//------------------------------------------------------------
__device__ inline void mma_bf16(float c[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

//------------------------------------------------------------
//Func : qkv_gemm_k
//one block per (32 tokens, one head's D columns of query / gate / K / V)
//  in: p — call; tab — sequences; theta_scale
// out: none
//------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(NT) qkv_gemm_k(const qml_tensor_qkv_gemm_t p, const gtab_t tab, float theta_scale)
{
    constexpr int NTW = D / 64;                      // 8-column tiles per warp (8 warps over D columns)
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16 * As = QML_PTR_CAST(__nv_bfloat16 *, smem);                       // [STAGES][BM][LDS]
    __nv_bfloat16 * Bs = As + STAGES * BM * LDS;                       // [STAGES][D][LDS]
    float * Ct = QML_PTR_CAST(float *, smem);                                       // [BM][D + 4] after the K loop
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const uint32_t m0 = blockIdx.x * BM, cbk = blockIdx.y;
    const qml_tensor_qkv_t & q = p.post;
    const uint32_t nq = q.HQ * (q.q_gate ? 2 : 1);
    // which weight rows and what the epilogue does
    int kind;                                        // 0 query, 1 gate, 2 K, 3 V
    uint32_t head;
    const __nv_bfloat16 * W;
    if (cbk < q.HQ)
    {
        kind = 0;
        head = cbk;
        W = QML_PTR_CAST(const __nv_bfloat16 *, p.wq) + QML_CAST(uint64_t, head) * (q.q_gate ? 2 * D : D) * p.K;
    }
    else if (cbk < nq)
    {
        kind = 1;
        head = cbk - q.HQ;
        W = QML_PTR_CAST(const __nv_bfloat16 *, p.wq) + (QML_CAST(uint64_t, head) * 2 * D + D) * p.K;
    }
    else if (cbk < nq + q.HKV)
    {
        kind = 2;
        head = cbk - nq;
        W = QML_PTR_CAST(const __nv_bfloat16 *, p.wk) + QML_CAST(uint64_t, head) * D * p.K;
    }
    else
    {
        kind = 3;
        head = cbk - nq - q.HKV;
        W = QML_PTR_CAST(const __nv_bfloat16 *, p.wv) + QML_CAST(uint64_t, head) * D * p.K;
    }
    const __nv_bfloat16 * X = QML_PTR_CAST(const __nv_bfloat16 *, p.x);
    auto load_stage = [&](int s, uint32_t k0) {
        __nv_bfloat16 * a = As + s * BM * LDS;
        __nv_bfloat16 * b = Bs + s * D * LDS;
        for (int e = tid; e < BM * (BK / 8); e += NT)
        {
            const int r = e / (BK / 8), c = (e % (BK / 8)) * 8;
            const bool ok = m0 + r < q.n_all;
            cp_async16(a + r * LDS + c, X + QML_CAST(uint64_t, ok ? m0 + r : 0) * p.x_ts + k0 + c, ok ? 16 : 0);
        }
        for (int e = tid; e < D * (BK / 8); e += NT)
        {
            const int r = e / (BK / 8), c = (e % (BK / 8)) * 8;
            cp_async16(b + r * LDS + c, W + QML_CAST(uint64_t, r) * p.K + k0 + c, 16);
        }
    };
    float acc[2][NTW][4] = {};
    const uint32_t KT = p.K / BK;
    load_stage(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    if (KT > 1)
        load_stage(1, BK);
    asm volatile("cp.async.commit_group;\n" ::);
    const int n_w0 = wp * (D / 8);                   // this warp's first column
    for (uint32_t kt = 0; kt < KT; kt++)
    {
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (kt + 2 < KT)
            load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        asm volatile("cp.async.commit_group;\n" ::);
        const __nv_bfloat16 * a = As + (kt % STAGES) * BM * LDS;
        const __nv_bfloat16 * b = Bs + (kt % STAGES) * D * LDS;
        for (int kk = 0; kk < BK; kk += 16)
        {
            uint32_t af[2][4];
            for (int mt = 0; mt < 2; mt++)
                ldsm_x4(a + (mt * 16 + (lane & 15)) * LDS + kk + (lane >> 4) * 8, af[mt]);
            for (int np = 0; np < NTW / 2; np++)
            {
                uint32_t bf[4];
                const int n = n_w0 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldsm_x4(b + n * LDS + kk + ((lane >> 3) & 1) * 8, bf);
                const uint32_t b0[2] = {bf[0], bf[1]}, b1[2] = {bf[2], bf[3]};
                for (int mt = 0; mt < 2; mt++)
                {
                    mma_bf16(acc[mt][2 * np], af[mt], b0);
                    mma_bf16(acc[mt][2 * np + 1], af[mt], b1);
                }
            }
        }
    }
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    // the fp32 tile into shared memory
    {
        const int g = lane >> 2, t = lane & 3;
        for (int mt = 0; mt < 2; mt++)
            for (int nt = 0; nt < NTW; nt++)
                for (int e = 0; e < 4; e++)
                {
                    const int r = mt * 16 + g + 8 * (e >> 1), c = n_w0 + nt * 8 + 2 * t + (e & 1);
                    Ct[r * (D + 4) + c] = acc[mt][nt][e];
                }
    }
    __syncthreads();
    // rows: each warp four rows
    constexpr int M = D / 32;
    for (int rr = 0; rr < BM / 8; rr++)
    {
        const int r = wp * (BM / 8) + rr;
        const uint32_t tok = m0 + r;
        if (tok >= q.n_all)
            continue;
        // the sequence holding this token (tab sorted by first token)
        int sq = -1;
        {
            int lo = 0, hi = QML_CAST(int, tab.n) - 1;
            while (lo <= hi)
            {
                const int mid = (lo + hi) / 2;
                if (tab.tok[mid] > tok)
                    hi = mid - 1;
                else if (tok >= tab.tok[mid] + tab.len[mid])
                    lo = mid + 1;
                else
                {
                    sq = mid;
                    break;
                }
            }
        }
        if (sq < 0)
            continue;
        const uint32_t pos = tab.pos0[sq] + (tok - tab.tok[sq]);
        const float * src = Ct + r * (D + 4);
        float x[M];
        for (int m = 0; m < M; m++)
            x[m] = src[lane + 32 * m];
        const float * nw = kind == 0 ? q.q_norm : kind == 2 ? q.k_norm : nullptr;
        const bool norm = kind == 0 ? q.q_norm != nullptr : kind == 2 ? q.k_norm != nullptr : kind == 3 ? q.v_norm != 0 : false;
        if (norm)
        {
            float ss = 0.f;
            for (int m = 0; m < M; m++)
                ss += x[m] * x[m];
            const float sc = rsqrtf(warp_sum(ss) / QML_CAST(float, D) + q.eps);
            for (int m = 0; m < M; m++)
            {
                x[m] = x[m] * sc;
                if (nw)
                    x[m] = x[m] * nw[lane + 32 * m];
            }
        }
        if (kind == 0 || kind == 2)
        {
            // partner values: the row after norm, through the same shared row (each warp owns its rows)
            __syncwarp();
            float * rowp = Ct + r * (D + 4);
            for (int m = 0; m < M; m++)
                rowp[lane + 32 * m] = x[m];
            __syncwarp();
            const int half = QML_CAST(int, q.n_rot) / 2;
            for (int m = 0; m < M; m++)
            {
                const int e = lane + 32 * m;
                if (e >= QML_CAST(int, q.n_rot))
                    continue;
                const int ip = e < half ? e : e - half;
                const float theta = q.rope_freq_scale * (QML_CAST(float, pos) * powf(theta_scale, QML_CAST(float, ip)));
                const float c = cosf(theta), sn = sinf(theta);
                const float x0 = rowp[ip], x1 = rowp[ip + half];
                x[m] = e < half ? x0 * c - x1 * sn : x0 * sn + x1 * c;
            }
        }
        __half * dst;
        float scale = 1.0f;
        if (kind == 0)
        {
            dst = QML_PTR_CAST(__half *, q.q_out) + (QML_CAST(uint64_t, tok) * q.HQ + head) * D;
            scale = q.attn_scale;
        }
        else if (kind == 1)
            dst = QML_PTR_CAST(__half *, p.g_out) + (QML_CAST(uint64_t, tok) * q.HQ + head) * D;
        else
            dst = QML_PTR_CAST(__half *, QML_PTR_CAST(char *, q.pool) + tab.slot[sq] * q.span + QML_CAST(uint64_t, pos) * q.bpt + (kind == 2 ? q.k_off : q.v_off)) +
                  QML_CAST(uint64_t, head) * D;
        for (int m = 0; m < M; m++)
            dst[lane + 32 * m] = __float2half_rn(x[m] * scale);
    }
}

//------------------------------------------------------------
//Func : gemm_ok
//  in: p; seqs, n_seqs
// out: true when the call may run (dims, alignment, every write inside the pool and the sequence's own slot rows)
//------------------------------------------------------------
bool gemm_ok(const qml_tensor_qkv_gemm_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!p || !p->x || !p->wq || !p->wk || !p->wv || !seqs || n_seqs == 0 || n_seqs > MAXS)
        return false;
    const qml_tensor_qkv_t & q = p->post;
    if (!q.q_out || !q.pool || (q.q_gate && !p->g_out) || n_seqs > q.n_slots)
        return false;
    if ((q.D != 128 && q.D != 256) || q.HQ == 0 || q.HKV == 0 || q.n_rot == 0 || q.n_rot % 2 || q.n_rot > q.D)
        return false;
    if (p->K == 0 || p->K % BK || p->x_ts < p->K || p->x_ts % 8 || (QML_PTR_CAST(uintptr_t, p->x) | QML_PTR_CAST(uintptr_t, p->wq) | QML_PTR_CAST(uintptr_t, p->wk) |
                                                                     QML_PTR_CAST(uintptr_t, p->wv)) % 16)
        return false;
    const uint64_t kv = QML_CAST(uint64_t, q.HKV) * q.D * 2;
    if (q.bpt == 0 || q.span < q.bpt || q.k_off + kv > q.bpt || q.v_off + kv > q.bpt || q.k_off % 2 || q.v_off % 2 ||
        (q.k_off < q.v_off + kv && q.v_off < q.k_off + kv) || QML_CAST(uint64_t, q.n_slots) * q.span > q.pool_bytes)
        return false;
    const uint64_t rows = q.span / q.bpt;
    std::vector<std::pair<uint64_t, uint64_t>> r(n_seqs);
    std::vector<uint32_t> slots(n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const uint64_t b = seqs[s].tok_offset, e = b + seqs[s].n_tokens;
        if (seqs[s].n_tokens == 0 || e > q.n_all || seqs[s].slot >= q.n_slots || QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens > rows)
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
//Func : qml_tensor_qkv_gemm
//  in: p; seqs, n_seqs; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_qkv_gemm(const qml_tensor_qkv_gemm_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    if (!gemm_ok(p, seqs, n_seqs))
        return QML_TENSOR_E_ARG;
    const qml_tensor_qkv_t & q = p->post;
    std::vector<qml_tensor_seq_pos_t> s(seqs, seqs + n_seqs);
    std::sort(s.begin(), s.end(), [](const qml_tensor_seq_pos_t & a, const qml_tensor_seq_pos_t & b) { return a.tok_offset < b.tok_offset; });
    gtab_t tab{};
    tab.n = n_seqs;
    for (uint32_t i = 0; i < n_seqs; i++)
    {
        tab.tok[i] = s[i].tok_offset;
        tab.len[i] = s[i].n_tokens;
        tab.slot[i] = s[i].slot;
        tab.pos0[i] = s[i].pos0;
    }
    const float theta_scale = powf(q.rope_base, -2.0f / QML_CAST(float, q.n_rot));
    const uint32_t nblk_cols = q.HQ * (q.q_gate ? 2 : 1) + 2 * q.HKV;
    const dim3 grid((q.n_all + BM - 1) / BM, nblk_cols);
    if (q.D == 256)
    {
        const size_t sm = std::max(QML_CAST(size_t, STAGES) * (BM + 256) * LDS * 2, QML_CAST(size_t, BM) * (256 + 4) * 4);
        if (cudaFuncSetAttribute(qkv_gemm_k<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        qkv_gemm_k<256><<<grid, NT, sm, st>>>(*p, tab, theta_scale);
    }
    else
    {
        const size_t sm = std::max(QML_CAST(size_t, STAGES) * (BM + 128) * LDS * 2, QML_CAST(size_t, BM) * (128 + 4) * 4);
        if (cudaFuncSetAttribute(qkv_gemm_k<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        qkv_gemm_k<128><<<grid, NT, sm, st>>>(*p, tab, theta_scale);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
