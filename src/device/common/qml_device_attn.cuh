// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_attn.cuh — the parts of split-wide short-pass attention every generation shares
// (device/qml_device.h): tile tables of a launch, mbarrier and TMA helpers, the merge of the split records
// (merge_k, qml_attention_run's formula), tensor maps, and the host checks and setup. A generation's file adds its split kernel
// (S = Q K^T, the split's softmax in the definition, P V, the split record: tcgen05 on sm_100a, WGMMA on sm_90a); and the
// decode kernels in any order both kinds run (range_k, range_merge_k: mma.sync, TMA, mbarriers; their host side range_ok,
// range_ws, range_run). Included by one translation unit per generation (everything is in an anonymous namespace).

#pragma once

#include "qml/qml_platform.h"
#include "attention/qml_attention.h"
#include "tensor/qml_tensor_launch.cuh"

#include "qml/qml_types.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>

namespace
{
constexpr int D = 128;                              // head width of this kernel
constexpr int TM = 128;                             // rows per CTA (the MMA's M), one thread each
constexpr int SPLIT = 256;                          // keys per split at fixed positions (qml_attention_run's split: part of the definition)
constexpr int KT = 32;                              // keys per group
constexpr int MAXS = QML_ATTENTION_SEQS_MAX;        // sequences of a launch
constexpr uint32_t SPLIT_MAX = 1024;                // splits a merge holds at once (positions per chunk: 262,144)

//------------------------------------------------------------
//Type : atab_t — the sequences of a launch and the first row tile of each, passed by value
//------------------------------------------------------------
struct atab_t
{
    uint32_t n;
    uint32_t tok[MAXS], len[MAXS], slot[MAXS], pos0[MAXS];
    uint32_t tile0[MAXS + 1];
};

//------------------------------------------------------------
//Type : rows_t — what a block knows about its rows
//------------------------------------------------------------
struct rows_t
{
    uint32_t sq, i0, n_tok, pos_last;
};

//------------------------------------------------------------
//Func : make_tab
//  in: seqs, n_seqs; tpt — tokens per row tile
// out: the table
//------------------------------------------------------------
atab_t make_tab(const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, uint32_t tpt)
{
    atab_t tab{};
    tab.n = n_seqs;
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        tab.tok[s] = seqs[s].tok_offset, tab.len[s] = seqs[s].n_tokens, tab.slot[s] = seqs[s].slot, tab.pos0[s] = seqs[s].pos0;
        tab.tile0[s + 1] = tab.tile0[s] + (seqs[s].n_tokens + tpt - 1) / tpt;
    }
    return tab;
}

//------------------------------------------------------------
//Func : block_rows
//  in: tab; bt — row tile over the launch; G; rw_rows — rows per tile
// out: the tile's sequence, first token, tokens, last position
//------------------------------------------------------------
__device__ inline rows_t block_rows(const atab_t & tab, uint32_t bt, uint32_t G, uint32_t rw_rows)
{
    rows_t r;
    r.sq = 0;
    while (r.sq + 1 < tab.n && tab.tile0[r.sq + 1] <= bt)
        r.sq++;
    const uint32_t tpt = rw_rows / G;
    r.i0 = (bt - tab.tile0[r.sq]) * tpt;
    r.n_tok = min(tpt, tab.len[r.sq] - r.i0);
    r.pos_last = tab.pos0[r.sq] + r.i0 + r.n_tok - 1;
    return r;
}

//------------------------------------------------------------
//Func : merge_scale / merge1 / finish1 / sink_merge
//the merge formula of qml_attention_run (attention/qml_attention.cu): factors of merging a split (m) into a running total
//(M); x ca + y cb with pinned rounding; the output value (times the sigmoid gate when there is one); the sink merged last
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ inline float merge_scale(float M, float m, float & ca, float & cb)
{
    const float mn = fmaxf(M, m);
    ca = M == -INFINITY ? 0.f : exp2f(__fsub_rn(M, mn));
    cb = exp2f(__fsub_rn(m, mn));
    return mn;
}
__device__ inline float merge1(float x, float y, float ca, float cb)
{
    return __fadd_rn(__fmul_rn(x, ca), __fmul_rn(y, cb));
}
__device__ inline float finish1(float a, float inv, float g)
{
    float o = __fmul_rn(a, inv);
    if (!isnan(g))
        o = __fmul_rn(o, __frcp_rn(__fadd_rn(1.f, expf(-g))));
    return o;
}
__device__ inline void sink_merge(const qml_attention_t & p, uint32_t head, float M, float & L, float & ca, float & cb)
{
    const float s2 = __fmul_rn(p.sinks[head], 1.4426950408889634f);
    merge_scale(M, s2, ca, cb);
    L = merge1(L, 1.f, ca, cb);
}

//------------------------------------------------------------
//Func : sa / mbar_init / mbar_expect / mbar_arrive / mbar_wait / tma3d / pack_h2
//shared-memory address; mbarrier init, expected bytes, arrival, wait on a phase; a TMA 3D tile load; two floats as an f16
//pair
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void * p)
{
    return QML_CAST(uint32_t, __cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t * b, uint32_t n)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect(uint64_t * b, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t * b)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t * b, uint32_t ph)
{
    asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma3d(void * dst, const CUtensorMap * m, int c0, int c1, int c2, uint64_t * b)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(sa(dst)),
                 "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(sa(b))
                 : "memory");
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *QML_PTR_CAST(uint32_t *, &h);
}

//------------------------------------------------------------
//Func : merge_k
//the split records of a row merged in increasing order with qml_attention_run's formula: one warp per (row, KV head); the
//running maxima (a prefix maximum) and every split's factors first, 32 splits per step across the lanes, then each lane's 4
//columns through the splits in order
//  in: p; tab — 64-row tiles; n_split; ws; DD — head width (128, or 256 on the sm100 kind)
// out: none (the output rows)
//------------------------------------------------------------
template <int DD = D>
__global__ void __launch_bounds__(256) merge_k(const qml_attention_t p, const atab_t tab, uint32_t n_split, const float * ws)
{
    constexpr int D = DD, RW = 64, PL = D / 32;
    extern __shared__ float fsm[];                             // per warp: fa, fb, fl [n_split] each
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint64_t gw = QML_CAST(uint64_t, blockIdx.x) * 8 + wi;
    const uint32_t G = p.HQ / p.HKV;
    const uint32_t kvh = QML_CAST(uint32_t, gw % p.HKV), r = QML_CAST(uint32_t, (gw / p.HKV) % RW), bt = QML_CAST(uint32_t, gw / p.HKV / RW);
    if (bt >= tab.tile0[tab.n])
        return;
    const rows_t rw = block_rows(tab, bt, G, RW);
    const uint32_t ti = r / G;
    if (ti >= rw.n_tok)
        return;
    const uint32_t pos = tab.pos0[rw.sq] + rw.i0 + ti, head = kvh * G + r % G, nz = pos / SPLIT + 1;
    const uint64_t tok = tab.tok[rw.sq] + rw.i0 + ti;
    const float * rec0 = ws + (((QML_CAST(uint64_t, bt) * p.HKV + kvh) * n_split) * RW + r) * (D + 2);
    const uint64_t zs = QML_CAST(uint64_t, RW) * (D + 2);
    const uint32_t cap = min(n_split, SPLIT_MAX);
    float * fa = fsm + QML_CAST(size_t, wi) * 3 * cap, * fb = fa + cap, * fl = fb + cap;
    // the splits in chunks of SPLIT_MAX (the shared arrays), in order: the running maximum, L and the columns carried on
    float M = -INFINITY, L = 0.f;
    float A[PL];
#pragma unroll
    for (int j = 0; j < PL; j++)
        A[j] = 0.f;
    for (uint32_t cb = 0; cb < nz; cb += SPLIT_MAX)
    {
        const uint32_t ce = min(nz, cb + SPLIT_MAX);
        // factors: running maximum over the splits in order (exact as a scan), then fa (the total) and fb (the split)
        for (uint32_t c0 = cb; c0 < ce; c0 += 32)
        {
            const uint32_t z = c0 + lane;
            const float m = z < ce ? __ldcg(rec0 + z * zs) : -INFINITY;
            if (z < ce)
                fl[z - cb] = __ldcg(rec0 + z * zs + 1);
            float sc = m;
            for (int o = 1; o < 32; o <<= 1)
            {
                const float x = __shfl_up_sync(0xffffffffu, sc, o);
                if (lane >= o)
                    sc = fmaxf(sc, x);
            }
            sc = fmaxf(sc, M);                                 // the maximum up to z
            float before = __shfl_up_sync(0xffffffffu, sc, 1);
            if (lane == 0)
                before = M;
            if (z < ce)
            {
                fa[z - cb] = before == -INFINITY ? 0.f : exp2f(__fsub_rn(before, sc));
                fb[z - cb] = exp2f(__fsub_rn(m, sc));
            }
            M = __shfl_sync(0xffffffffu, sc, 31);
        }
        __syncwarp();
        if (lane == 0)
            for (uint32_t z = cb; z < ce; z++)
                L = merge1(L, fl[z - cb], fa[z - cb], fb[z - cb]);
        // this lane's columns lane * PL .. through the splits in order
        constexpr int ZB = 8;                                   // splits whose values are loaded before they are merged
        for (uint32_t z0 = cb; z0 < ce; z0 += ZB)
        {
            float2 va[ZB][PL / 2];                              // a record row is (D + 2) 4 bytes: 8-byte aligned pieces
#pragma unroll
            for (int k = 0; k < ZB; k++)
                if (z0 + k < ce)
                {
                    const float2 * q2 = QML_PTR_CAST(const float2 *, rec0 + (z0 + k) * zs + 2) + (PL / 2) * lane;
#pragma unroll
                    for (int j = 0; j < PL / 2; j++)
                        va[k][j] = __ldcg(q2 + j);
                }
#pragma unroll
            for (int k = 0; k < ZB; k++)
                if (z0 + k < ce)
                {
                    const float f1 = fa[z0 + k - cb], f2 = fb[z0 + k - cb];
#pragma unroll
                    for (int j = 0; j < PL / 2; j++)
                        A[2 * j] = merge1(A[2 * j], va[k][j].x, f1, f2), A[2 * j + 1] = merge1(A[2 * j + 1], va[k][j].y, f1, f2);
                }
        }
        __syncwarp();
    }
    L = __shfl_sync(0xffffffffu, L, 0);
    float ca = 1.f, cb = 0.f;
    if (p.sinks)
        sink_merge(p, head, M, L, ca, cb);
    const float inv = __frcp_rn(L);
    const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + (tok * p.HQ + head) * D : nullptr;
#pragma unroll
    for (int j = 0; j < PL; j++)
    {
        const int c = lane * PL + j;
        const float a = p.sinks ? merge1(A[j], 0.f, ca, cb) : A[j];
        const float o = finish1(a, inv, gt ? __half2float(gt[c]) : NAN);
        if (p.out_f32)
            (QML_PTR_CAST(float *, p.out))[(tok * p.HQ + head) * D + c] = o;
        else
            (QML_PTR_CAST(__nv_bfloat16 *, p.out))[(tok * p.HQ + head) * D + c] = __float2bfloat16_rn(o);
    }
}

//------------------------------------------------------------
//Func : tmap3
//an f16 3D tensor map with 128-byte swizzle, cuTensorMapEncodeTiled through the runtime's driver entry point (no link to
//libcuda)
//  in: m (out); base; d0, d1, d2 — dims; s1, s2 — strides of dims 1, 2 (bytes); b0, b1, b2 — box
// out: true when encoded
//------------------------------------------------------------
typedef CUresult (*encode_fn)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                              const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
bool tmap3(CUtensorMap * m, const void * base, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t s1, uint64_t s2, uint32_t b0, uint32_t b1, uint32_t b2)
{
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                       q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    if (!f)
        return false;
    const cuuint64_t dims[3] = { d0, d1, d2 }, strides[2] = { s1, s2 };
    const cuuint32_t box[3] = { b0, b1, b2 }, es[3] = { 1, 1, 1 };
    return f(m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, QML_CONST_CAST(void *, QML_CAST(const void *, base)), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : n_split_of
//  in: seqs, n_seqs
// out: splits up to the pass's last position
//------------------------------------------------------------
uint32_t n_split_of(const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    uint64_t maxpos = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
        maxpos = std::max<uint64_t>(maxpos, QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens - 1);
    return QML_CAST(uint32_t, maxpos / SPLIT + 1);
}

//------------------------------------------------------------
//Func : attn_shape_ok
//the shapes the split-wide kernels take (every generation): head width D (or 256 where the caller's kernel takes it),
//query heads a multiple of the KV heads with at most 64 per group, no window or ring, aligned pool rows and offsets, f16 rows
//  in: p; d256 — head width 256 taken too
// out: true when taken
//------------------------------------------------------------
bool attn_shape_ok(const qml_attention_t * p, bool d256 = false)
{
    return p && (p->D == QML_CAST(uint32_t, D) || (d256 && p->D == 256)) && p->HQ && p->HKV && p->HQ % p->HKV == 0 && 64 % (p->HQ / p->HKV) == 0 && !p->window && !p->ring && p->bpt &&
           p->span % p->bpt == 0 && p->bpt % 16 == 0 && !(p->blk && !p->blk_per_slot) && p->k_off % 16 == 0 && p->v_off % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, p->pool) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->q) % 16 == 0 && p->out && p->kv_dtype != QML_DTYPE_I8;
}

//------------------------------------------------------------
//Func : attn_ws_bytes
//the split records of a launch: 64-row tiles x KV heads x splits x 64 rows x (head width + 2) floats
//  in: p; seqs, n_seqs
// out: bytes
//------------------------------------------------------------
size_t attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!p || !seqs || !n_seqs || !p->HKV || !p->HQ)
        return 0;
    const uint32_t tpt = 64 / (p->HQ / p->HKV);
    uint64_t tiles = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
        tiles += (seqs[s].n_tokens + tpt - 1) / tpt;
    return QML_CAST(size_t, tiles * p->HKV * n_split_of(seqs, n_seqs) * 64 * (p->D + 2) * 4);
}

//------------------------------------------------------------
//Type : attn_launch_t — what a launch of the split kernel needs: the 128-row and 64-row tile tables, splits, tensor maps
//------------------------------------------------------------
struct attn_launch_t
{
    atab_t      tab, tab64;
    uint32_t    G, rows_per_slot, n_split;
    CUtensorMap tq, tk, tv;
};

//------------------------------------------------------------
//Func : attn_setup
//the checks of a launch and its tables and tensor maps (Q [n_all][HQ][D], K / V [pool rows][HKV][D], boxes of 256 keys)
//  in: p (shape checked by the caller); seqs, n_seqs; ws, ws_bytes; ws_need — bytes the launch's kernels write to ws (0: none,
//      ws may be null); a (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t attn_setup(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, size_t ws_need,
                               attn_launch_t * a)
{
    if (!seqs || !n_seqs || n_seqs > QML_CAST(uint32_t, MAXS))
        return QML_TENSOR_E_ARG;
    a->G = p->HQ / p->HKV, a->rows_per_slot = QML_CAST(uint32_t, p->span / p->bpt);
    for (uint32_t s = 0; s < n_seqs; s++)
        if (!seqs[s].n_tokens || seqs[s].slot >= p->n_slots || QML_CAST(uint64_t, seqs[s].tok_offset) + seqs[s].n_tokens > p->n_all ||
            QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens > a->rows_per_slot)
            return QML_TENSOR_E_ARG;
    a->n_split = n_split_of(seqs, n_seqs);
    if (ws_need && (!ws || ws_bytes < ws_need))
        return QML_TENSOR_E_SPACE;
    a->tab = make_tab(seqs, n_seqs, TM / a->G), a->tab64 = make_tab(seqs, n_seqs, 64 / a->G);
    const uint64_t prow = p->blk ? p->pool_bytes / p->bpt : QML_CAST(uint64_t, p->n_slots) * a->rows_per_slot;
    const uint32_t d = p->D;
    if (!tmap3(&a->tq, p->q, d, p->HQ, p->n_all, d * 2, QML_CAST(uint64_t, p->HQ) * d * 2, 64, a->G, TM / a->G) ||
        !tmap3(&a->tk, QML_PTR_CAST(const char *, p->pool) + p->k_off, d, p->HKV, prow, d * 2, p->bpt, 64, 1, SPLIT) ||
        !tmap3(&a->tv, QML_PTR_CAST(const char *, p->v_pool ? p->v_pool : p->pool) + p->v_off, d, p->HKV, prow, d * 2, p->bpt, 64, 1, SPLIT))
        return QML_TENSOR_E_ARG;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : attn_merge
//the merge launch after the split kernel
//  in: p; a; ws; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t attn_merge(const qml_attention_t * p, const attn_launch_t & a, void * ws, cudaStream_t st)
{
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(merge_k<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, 8 * 3 * SPLIT_MAX * 4)) == cudaSuccess &&
                             cudaFuncSetAttribute(merge_k<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, 8 * 3 * SPLIT_MAX * 4)) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    const unsigned nb = QML_CAST(unsigned, (QML_CAST(uint64_t, a.tab64.tile0[a.tab64.n]) * 64 * p->HKV + 7) / 8);
    const size_t sm = 8 * 3 * std::min(a.n_split, SPLIT_MAX) * 4;
    if (p->D == 256)
        merge_k<256><<<nb, 256, sm, st>>>(*p, a.tab64, a.n_split, QML_PTR_CAST(const float *, ws));
    else
        merge_k<D><<<nb, 256, sm, st>>>(*p, a.tab64, a.n_split, QML_PTR_CAST(const float *, ws));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
//------------------------------------------------------------
//Func : cp_async16 / ldsm_x4 / ldsm_x4_t / mma_f16
//16 bytes from global to shared memory in the thread's cp.async group; four 8 x 8 f16 fragments from shared memory as stored /
//transposed; the f16 tensor core step m16n8k16 onto an fp32 sum (qml_attention.cu has its own: another library)
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ void cp_async16(void * dst, const void * src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa(dst)), "l"(src));
}
__device__ __forceinline__ void ldsm_x4(const void * p, uint32_t r[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm_x4_t(const void * p, uint32_t r[4])
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa(p)));
}
__device__ __forceinline__ void mma_f16(float c[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

//------------------------------------------------------------
//Func : sm_count
// out: SMs of the current device (0: not known)
//------------------------------------------------------------
uint32_t sm_count()
{
    static const uint32_t n = [] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0 ? QML_CAST(uint32_t, v) : 0u;
    }();
    return n;
}

// decode steps in any order (range_k, range_merge_k: the H200 and B200 kinds)
constexpr int RT = 128;                             // range_k: keys per tile (half an identity block: a tile never crosses one)
constexpr int RNS = 3;                              // range_k: tiles of K and V in shared memory (one in work, two on their way)
constexpr int NTD = 288;                            // range_k: 8 compute warps + 1 loader warp
constexpr int RL = 8 * (D + 2);                     // range_k: floats of a part's record (per head D sums, the maximum, the sum of p)

//------------------------------------------------------------
//Func : tile_at
//  in: base — a tile's 64-dim boxes [boxes][rt][64] as TMA wrote them (128-byte swizzle); r — row; c — dim (a multiple of 8);
//      rt — rows of a box
// out: address of the row's 8 values from dim c
//------------------------------------------------------------
__device__ __forceinline__ const __half * tile_at(const __half * base, int r, int c, int rt = RT)
{
    return base + (c >> 6) * rt * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3);
}

//------------------------------------------------------------
//Type : cur_t — a tile of range_k's walk: sequence, KV head, tile of the sequence, the sequence's tiles and position
//------------------------------------------------------------
struct cur_t
{
    uint32_t sq, kvh, lt, nt, pos;
};

//------------------------------------------------------------
//Func : range_k
//any_order, decode steps (one-token sequences of a device table): the 128-key tiles of all units (sequence, KV head; units in
//sequence, KV head order) are shared by the blocks in equal ranges, one block per SM. A block walks its range: the loader
//warp keeps two tiles of K and V on their way by TMA (three slots, an mbarrier each), brings the Q rows of a unit whose part
//starts at a tile and zeroes the V rows past the sequence's position; 8 warps compute S = Q K^T of the tile that has
//arrived (mma m16n8k16, a warp per 16 keys), the running maximum, p = exp2(s - m) and P V (a warp per 16 output dims). A
//unit that lies in one block is written to the output; a unit cut by a range limit leaves a record (sums, maximum and sum
//of p of the part) at ws[block + unit] for range_merge_k, and the unit's first and last block behind the records.
//DD — head width: 128 (tiles of RT keys, a warp per 16 keys and per 16 output dims), 256 (tiles of RT / 2 keys so three
//tiles of K and V fit the block: warps 0 .. 3 a warp per 16 keys, every warp 32 output dims) or 512 (Gemma 4's full layers:
//tiles of RT / 4 keys, warps 0 .. 1 a warp per 16 keys, every warp 64 output dims). An output gate (p.gate) is
//applied where the output is written (here for a whole unit, in range_merge_k for a cut one)
//  in: tk, tv — tensor maps with boxes of RT rows; p; dev — [n][2] slot, position; n; rows_per_slot; ls2 — score scale times
//      log2 e; NB — blocks of the launch; ws — [NB + n HKV] records of RL floats, then [n HKV][2] first and last block
// out: none (output rows of whole units, records, block numbers)
//------------------------------------------------------------
template <int DD>
__global__ void __launch_bounds__(NTD) range_k(const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tv, const qml_attention_t p,
                                               const uint32_t * dev, uint32_t n, uint32_t rows_per_slot, float ls2, uint32_t NB, float * ws)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    constexpr int D = DD, DT = D / 16, T = DD == 128 ? RT : DD == 256 ? RT / 2 : RT / 4, KW = T / 16, OG = DD / 128, NBX = DD / 64, CT = 256, RL = 8 * (D + 2);
    extern __shared__ uint8_t dsm[];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t HKV = p.HKV, G = p.HQ / HKV, b = blockIdx.x;
    qml_tensor_griddep_wait();
    // [RNS] x NBX x [T][64] as TMA writes the boxes; aligned by an offset added to dsm (an integer mask made every pointer
    // below a generic one: their loads and stores as LD / ST behind the global stores, not LDS / STS; B200 Qwen4 32 rows, a
    // unit's Q into registers took 13k cycles of a block's 25k)
    __half * Ks = QML_PTR_CAST(__half *, dsm + ((1024u - (sa(dsm) & 1023u)) & 1023u));
    __half * Vs = Ks + RNS * T * D;                                          // likewise
    __half * sP = Vs + RNS * T * D;                                          // [T keys][8 heads] p of the tile
    float * sM = QML_PTR_CAST(float *, sP + T * 8), * sL = sM + 64;                     // [8 warps][8 heads] maxima, sums of p
    uint32_t * sT = QML_PTR_CAST(uint32_t *, sL + 64);                                  // [n + 1] tiles of the sequences before each one
    // [RNS][8][QP] Q rows of the unit whose part starts at the slot's tile, rows QP = D + 8 values apart: the 8 heads' rows in
    // different banks (D apart they were all in one: B200 Qwen4 32 rows, a unit's Q into registers took 5k cycles)
    constexpr int QP = D + 8;
    __half * sQ = QML_PTR_CAST(__half *, QML_PTR_CAST(uint8_t *, sT) + ((MAXS + 1) * 4 + 15) / 16 * 16);
    uint64_t * bar = QML_PTR_CAST(uint64_t *, sQ + RNS * 8 * QP);                       // [RNS] arrival of a slot's K and V
    // a sliding window: a sequence's tiles from its first visible key's (keys before it masked, their V rows zeroed)
    auto first_key = [&](uint32_t pos) { return p.window && pos + 1 > p.window ? pos + 1 - p.window : 0u; };
    if (tid < QML_CAST(int, n))
        sT[tid + 1] = dev[2 * tid + 1] / T - first_key(dev[2 * tid + 1]) / T + 1;
    __syncthreads();
    if (tid == 0)
    {
        for (int e = 0; e < RNS; e++)
            mbar_init(&bar[e], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        uint32_t a = 0;
        sT[0] = 0;
        for (uint32_t s = 1; s <= n; s++)
            a += sT[s], sT[s] = a;
    }
    __syncthreads();
    const uint64_t TT = QML_CAST(uint64_t, HKV) * sT[n];
    const uint32_t NBe = TT < NB ? QML_CAST(uint32_t, TT) : NB;                       // fewer tiles than blocks: one tile per block
    if (b >= NBe)
        return;
    const uint32_t lo = QML_CAST(uint32_t, b * TT / NBe), nb = QML_CAST(uint32_t, (b + 1) * TT / NBe) - lo;
    uint32_t * fl = QML_PTR_CAST(uint32_t *, ws + QML_CAST(uint64_t, NB + n * HKV) * RL);      // [unit][2] first, last block of the unit
    // the unit and tile of tile gt of the launch / the next tile
    auto cur_at = [&](uint32_t gt) {
        uint32_t a = 0, z = n;
        while (z - a > 1)
        {
            const uint32_t mid = (a + z) / 2;
            if (HKV * sT[mid] <= gt)
                a = mid;
            else
                z = mid;
        }
        cur_t c;
        c.sq = a, c.nt = sT[a + 1] - sT[a], c.pos = dev[2 * a + 1];
        const uint32_t r = gt - HKV * sT[a];
        c.kvh = r / c.nt, c.lt = r % c.nt;
        return c;
    };
    auto cur_next = [&](cur_t & c) {
        if (++c.lt < c.nt)
            return;
        c.lt = 0;
        if (++c.kvh < HKV)
            return;
        c.kvh = 0;
        if (++c.sq < n)
            c.nt = sT[c.sq + 1] - sT[c.sq], c.pos = dev[2 * c.sq + 1];
    };
    cur_t c = cur_at(lo);
    if (tid >= CT)
    {
        uint32_t zr[RNS], zs[RNS];                                           // first row past the position in the slot's tile (T: none);
                                                                             // rows before the window's first key (0: none)
        // the cursor's tile into slot i mod RNS, with the Q rows of a unit whose part starts there; the cursor moves on
        auto load = [&](uint32_t i) {
            const uint32_t sl = i % RNS, ks = first_key(c.pos);
            zr[sl] = c.lt + 1 == c.nt ? c.pos % T + 1 : QML_CAST(uint32_t, T);
            zs[sl] = c.lt == 0 ? ks % T : 0u;
            if (lane == 0)
            {
                const uint32_t slot = dev[2 * c.sq], k0 = (ks / T + c.lt) * T;
                // a ring (a multiple of T rows, range_ok): the tile's rows are k0 mod ring .. + T - 1 of the slot's ring
                const int row = p.ring ? QML_CAST(int, slot * rows_per_slot + k0 % p.ring)
                                       : p.blk ? QML_CAST(int, p.blk[QML_CAST(uint64_t, slot) * p.blk_per_slot + k0 / SPLIT] + k0 % SPLIT) : QML_CAST(int, slot * rows_per_slot + k0);
                mbar_expect(&bar[sl], 2 * NBX * T * 128);
                for (int h = 0; h < NBX; h++)
                {
                    tma3d(Ks + sl * T * D + h * T * 64, &tk, h * 64, QML_CAST(int, c.kvh), row, &bar[sl]);
                    tma3d(Vs + sl * T * D + h * T * 64, &tv, h * 64, QML_CAST(int, c.kvh), row, &bar[sl]);
                }
            }
            if (i == 0 || c.lt == 0)
            {
                const char * qs = QML_PTR_CAST(const char *, p.q) + (QML_CAST(uint64_t, c.sq) * p.HQ + c.kvh * G) * D * 2;
                for (int e = lane; e < QML_CAST(int, G) * (D / 8); e += 32)
                    cp_async16(sQ + sl * 8 * QP + (e / (D / 8)) * QP + (e % (D / 8)) * 8, qs + e * 16);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            cur_next(c);
        };
        uint32_t newest = 0;
        for (uint32_t i = 0; i < QML_CAST(uint32_t, RNS) && i < nb; i++)
            load(i), newest = i;
        for (uint32_t i = 0; i < nb; i++)
        {
            switch (newest - i)                                              // tile i has arrived (the later ones may be on their way)
            {
                case 0: asm volatile("cp.async.wait_group 0;\n" ::); break;
                case 1: asm volatile("cp.async.wait_group 1;\n" ::); break;
                default: asm volatile("cp.async.wait_group 2;\n" ::); break;
            }
            mbar_wait(&bar[i % RNS], (i / RNS) & 1);
            // V rows past the sequence's position and before its window (P is 0 there; whatever the pool holds must not reach
            // the sum as NaN)
            const uint32_t z = zr[i % RNS], z0 = zs[i % RNS];
            if (z < QML_CAST(uint32_t, T) || z0)
            {
                __half * Vt = Vs + (i % RNS) * T * D;
                for (uint32_t e = lane; e < (QML_CAST(uint32_t, T) - z) * 8 * NBX; e += 32)
                {
                    const uint32_t h = e / ((T - z) * 8), k = z + (e / 8) % (T - z), cc = e % 8;
                    (QML_PTR_CAST(uint4 *, Vt + h * T * 64 + k * 64))[cc] = make_uint4(0, 0, 0, 0);
                }
                for (uint32_t e = lane; e < z0 * 8 * NBX; e += 32)
                {
                    const uint32_t h = e / (z0 * 8), k = (e / 8) % z0, cc = e % 8;
                    (QML_PTR_CAST(uint4 *, Vt + h * T * 64 + k * 64))[cc] = make_uint4(0, 0, 0, 0);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
            __syncthreads();                                                 // tile i - 1 is worked through: its slot is free
            if (i >= 1 && i + RNS - 1 < nb)
                load(i + RNS - 1), newest = i + RNS - 1;
        }
        return;
    }
    uint32_t qb[DT][2], lt0 = 0;
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f }, o[4 * OG];
    for (int e = 0; e < 4 * OG; e++)
        o[e] = 0.f;
    bool head = true;
    for (uint32_t i = 0; i < nb; i++)
    {
        __syncthreads();
        const __half * Kt = Ks + (i % RNS) * T * D, * Vt = Vs + (i % RNS) * T * D;
        if (head)                                                            // a unit's part starts: its Q from the slot, empty sums
        {
            const __half * qh = sQ + (i % RNS) * 8 * QP + (g < QML_CAST(int, G) ? g : 0) * QP;
            for (int kk = 0; kk < DT; kk++)
            {
                qb[kk][0] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 2 * t) : 0u;
                qb[kk][1] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 8 + 2 * t) : 0u;
            }
            m[0] = m[1] = -INFINITY, l[0] = l[1] = 0.f;
            for (int e = 0; e < 4 * OG; e++)
                o[e] = 0.f;
            lt0 = c.lt, head = false;
        }
        const uint32_t pos = c.pos, ks = first_key(pos), k0 = (ks / T + c.lt) * T;
        // S of this warp's 16 keys (heads 2 t, 2 t + 1 of this lane), the warp's maximum per head (warps past KW have no keys)
        float s4[4] = { 0.f, 0.f, 0.f, 0.f };
        if (wi < KW)
        {
            for (int kk = 0; kk < DT; kk++)
            {
                uint32_t a[4];
                ldsm_x4(tile_at(Kt, wi * 16 + (lane & 15), kk * 16 + (lane >> 4) * 8, T), a);
                mma_f16(s4, a, qb[kk]);
            }
            float wm[2] = { -INFINITY, -INFINITY };
            for (int e = 0; e < 4; e++)
            {
                const uint32_t key = k0 + wi * 16 + g + 8 * (e >> 1);
                s4[e] = key > pos || key < ks ? -INFINITY : s4[e] * ls2;
                wm[e & 1] = fmaxf(wm[e & 1], s4[e]);
            }
            for (int hh = 0; hh < 2; hh++)
            {
                for (int x = 4; x < 32; x <<= 1)
                    wm[hh] = fmaxf(wm[hh], __shfl_xor_sync(0xffffffffu, wm[hh], x));
                if (g == 0)
                    sM[wi * 8 + 2 * t + hh] = wm[hh];
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::);
        // the new maximum, the factor of what was summed so far, p of this warp's keys and their sums
        float f[2], ps[2] = { 0.f, 0.f };
        for (int hh = 0; hh < 2; hh++)
        {
            float mn = m[hh];
            for (int w = 0; w < KW; w++)
                mn = fmaxf(mn, sM[w * 8 + 2 * t + hh]);
            const float d = m[hh] - mn;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(f[hh]) : "f"(d));
            m[hh] = mn;
        }
        if (wi < KW)
        {
            for (int e = 0; e < 4; e++)
            {
                float pv;
                const float d = s4[e] - m[e & 1];
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv) : "f"(d));
                sP[(wi * 16 + g + 8 * (e >> 1)) * 8 + 2 * t + (e & 1)] = __float2half_rn(pv);
                ps[e & 1] += pv;
            }
            for (int hh = 0; hh < 2; hh++)
            {
                for (int x = 4; x < 32; x <<= 1)
                    ps[hh] += __shfl_xor_sync(0xffffffffu, ps[hh], x);
                if (g == 0)
                    sL[wi * 8 + 2 * t + hh] = ps[hh];
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::);
        if (wi == 0 && g == 0)
            for (int hh = 0; hh < 2; hh++)
            {
                float a = 0.f;
                for (int w = 0; w < KW; w++)
                    a += sL[w * 8 + 2 * t + hh];
                l[hh] = l[hh] * f[hh] + a;
            }
        // P V: this warp's 16 OG output dims over the tile's keys in 16-key steps
        for (int e = 0; e < 4 * OG; e++)
            o[e] *= f[e & 1];
        for (int kt = 0; kt < T / 16; kt++)
        {
            const int kr = kt * 16 + 2 * t, j = lane >> 3, ii = lane & 7;
            const __half2 h0 = __halves2half2(sP[kr * 8 + g], sP[(kr + 1) * 8 + g]), h1 = __halves2half2(sP[(kr + 8) * 8 + g], sP[(kr + 9) * 8 + g]);
            const uint32_t pb[2] = { *QML_PTR_CAST(const uint32_t *, &h0), *QML_PTR_CAST(const uint32_t *, &h1) };
            for (int og = 0; og < OG; og++)
            {
                uint32_t a[4];
                ldsm_x4_t(tile_at(Vt, kt * 16 + ((j & 2) ? 8 : 0) + ii, (wi * OG + og) * 16 + (j & 1) * 8, T), a);
                mma_f16(o + 4 * og, a, pb);
            }
        }
        if (c.lt + 1 == c.nt || i + 1 == nb)                                 // the part ends: output of a whole unit, a record otherwise
        {
            const uint32_t u = c.sq * HKV + c.kvh;
            if (lt0 == 0 && c.lt + 1 == c.nt)
            {
                asm volatile("bar.sync 1, 256;\n" ::);
                if (wi == 0 && g == 0)
                    sL[2 * t] = l[0], sL[2 * t + 1] = l[1];
                asm volatile("bar.sync 1, 256;\n" ::);
                for (int e = 0; e < 4 * OG; e++)
                {
                    const int h = 2 * t + (e & 1);
                    if (h >= QML_CAST(int, G))
                        continue;
                    const uint64_t at = (QML_CAST(uint64_t, u) * G + h) * D + (wi * OG + (e >> 2)) * 16 + g + 8 * ((e >> 1) & 1);
                    float v = o[e] * __frcp_rn(sL[h]);
                    if (p.gate)
                        v *= __frcp_rn(1.f + __expf(-__half2float((QML_PTR_CAST(const __half *, p.gate))[at])));
                    if (p.out_f32)
                        (QML_PTR_CAST(float *, p.out))[at] = v;
                    else
                        (QML_PTR_CAST(__nv_bfloat16 *, p.out))[at] = __float2bfloat16_rn(v);
                }
            }
            else
            {
                float * r = ws + QML_CAST(uint64_t, b + u) * RL;
                for (int e = 0; e < 4 * OG; e++)
                    r[(2 * t + (e & 1)) * (D + 2) + (wi * OG + (e >> 2)) * 16 + g + 8 * ((e >> 1) & 1)] = o[e];
                if (wi == 0 && g == 0)
                    for (int hh = 0; hh < 2; hh++)
                        r[(2 * t + hh) * (D + 2) + D] = m[hh], r[(2 * t + hh) * (D + 2) + D + 1] = l[hh];
            }
            if (tid == 0)
            {
                if (lt0 == 0)
                    fl[2 * u] = b;
                if (c.lt + 1 == c.nt)
                    fl[2 * u + 1] = b;
            }
            head = true;
        }
        cur_next(c);
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : range_merge_k
//one block per unit, the 8 warps shared by its heads (8 / G warps a head, each a slice of the head's columns, at least 2
//values a lane): a unit cut over the blocks b0 .. b1 of range_k gets its output from their records ws[b + unit] (the maximum is
//a base-2 exponent); a unit inside one block was written by range_k. (A warp a head left 6 of 8 warps idle at 2 heads a KV
//head: H200 Gemma 4 31B, one sequence near position 600, 8.4 us a layer)
//  in: p; n — sequences; NB — range_k's blocks; ws — range_k's records and block numbers; DD — head width (128: also
//      range_i8_k's records; 256; 512)
// out: none (the output rows of the cut units, times the output gate where p.gate)
//------------------------------------------------------------
template <int DD>
__global__ void __launch_bounds__(256) range_merge_k(const qml_attention_t p, uint32_t n, uint32_t NB, const float * ws)
{
    constexpr int D = DD, DW = D / 32, RL = 8 * (D + 2);
    const uint32_t HKV = p.HKV, G = p.HQ / HKV, u = blockIdx.x, w = threadIdx.x >> 5;
    const uint32_t wph = min(8u / G, QML_CAST(uint32_t, D / 64)) > 0 ? min(8u / G, QML_CAST(uint32_t, D / 64)) : 1u;   // warps a head
    const uint32_t h = w / wph, per = D / (32 * wph), c0 = (w % wph) * (D / wph) + (threadIdx.x & 31) * per;
    qml_tensor_griddep_wait();
    const uint32_t * fl = QML_PTR_CAST(const uint32_t *, ws + QML_CAST(uint64_t, NB + n * HKV) * RL) + 2 * u;
    const uint32_t b0 = fl[0], b1 = fl[1];
    if (b0 == b1 || h >= G)
        return;
    const float * r = ws + QML_CAST(uint64_t, b0 + u) * RL + h * (D + 2);
    float M = -INFINITY, L = 0.f, a[DW];
    for (int j = 0; j < DW; j++)
        a[j] = 0.f;
    for (uint32_t k = 0; k <= b1 - b0; k++)
        M = fmaxf(M, r[QML_CAST(uint64_t, k) * RL + D]);
    for (uint32_t k = 0; k <= b1 - b0; k++)
    {
        const float * rk = r + QML_CAST(uint64_t, k) * RL;
        const float wk = exp2f(rk[D] - M);
        L += wk * rk[D + 1];
#pragma unroll
        for (int j = 0; j < DW; j++)
            if (QML_CAST(uint32_t, j) < per)
                a[j] += wk * rk[c0 + j];
    }
    const float inv = 1.f / L;
    const uint64_t at = (QML_CAST(uint64_t, u) * G + h) * D + c0;
    for (int j = 0; j < DW && QML_CAST(uint32_t, j) < per; j++)
    {
        float v = a[j] * inv;
        if (p.gate)
            v *= __frcp_rn(1.f + __expf(-__half2float((QML_PTR_CAST(const __half *, p.gate))[at + j])));
        if (p.out_f32)
            (QML_PTR_CAST(float *, p.out))[at + j] = v;
        else
            (QML_PTR_CAST(__nv_bfloat16 *, p.out))[at + j] = __float2bfloat16_rn(v);
    }
}

//------------------------------------------------------------
//Func : range_ok
//the f16 decode steps range_k takes: any_order with the split-wide shape (D 128, at most 8 query heads per KV head), K and V in
//one pool, no sinks, gate or int8 output; or D 256 / 512 f16 rows (range_k<256>, range_k<512>), with or without the output gate
//and whatever the split definition (sums in any order). The caller checks its device
//  in: p (kv_dtype f16); n_seqs; max_rows
// out: true when taken
//------------------------------------------------------------
bool range_ok(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    if (!p)
        return false;
    // a sliding window, with or without a ring of its own K and V pools (row = position mod ring): a ring a multiple of the
    // tile's keys (a tile never wraps) and longer than the window, no block table (Gemma 4's sliding layers: 50 of 60 took the
    // split kernel and its combine before, H200 32 rows 109 + 35 us a layer)
    const uint32_t T = p->D == 256 ? RT / 2 : p->D == 512 ? RT / 4 : RT;
    const bool win = p->window || p->ring, ring_ok = !p->ring || (p->window && p->ring > p->window && p->ring % T == 0 && !p->blk);
    const bool vp_ok = !p->v_pool || (QML_PTR_CAST(uintptr_t, p->v_pool) % 16 == 0 && p->ring);
    qml_attention_t f = *p;
    if (p->D == 256 || p->D == 512)                             // the shape checks with this file's head width
        f.D = D, f.split_wide = 1, f.gate = nullptr;
    if (win)
        f.split_wide = 1, f.window = 0, f.ring = 0;             // (the window and the ring checked above)
    const qml_attention_t * s = &f;
    return attn_shape_ok(s) && p->any_order && s->split_wide && p->HQ / p->HKV <= 8 && !p->sinks && !s->gate && !p->out_q && ring_ok && vp_ok && !p->Dv && n_seqs &&
           n_seqs <= QML_CAST(uint32_t, MAXS) && n_seqs <= 2 * p->n_slots && max_rows && (p->ring || max_rows <= p->span / p->bpt) && sm_count();
}

//------------------------------------------------------------
//Func : range_ws
//the records of a launch (a block's and a unit's worth) and the units' first and last blocks; from the heads alone, so a
//caller can size its workspace before the pool is known
//  in: p; n_seqs
// out: bytes (0: head width refused)
//------------------------------------------------------------
size_t range_ws(const qml_attention_t * p, uint32_t n_seqs)
{
    return p && (p->D == QML_CAST(uint32_t, D) || p->D == 256 || p->D == 512) && p->HKV && n_seqs
               ? (QML_CAST(size_t, sm_count()) + QML_CAST(size_t, n_seqs) * p->HKV) * 8 * (p->D + 2) * 4 + QML_CAST(size_t, n_seqs) * p->HKV * 8
               : 0;
}

//------------------------------------------------------------
//Func : range_wide
//range_k<D2> and range_merge_k<D2> for a head width past this file's (256: tiles of RT / 2 keys; 512: RT / 4)
//  in: p; n_seqs; dev; ws; prow — rows of the pool's tensor maps; st
// out: status
//------------------------------------------------------------
template <int D2>
qml_tensor_status_t range_wide(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, void * ws, uint64_t prow, cudaStream_t st)
{
    constexpr int T2 = D2 == 256 ? RT / 2 : RT / 4;
    const uint32_t NB = sm_count(), rows_per_slot = QML_CAST(uint32_t, p->span / p->bpt);
    CUtensorMap tk, tv;
    if (!tmap3(&tk, QML_PTR_CAST(const char *, p->pool) + p->k_off, D2, p->HKV, prow, D2 * 2, p->bpt, 64, 1, T2) ||
        !tmap3(&tv, QML_PTR_CAST(const char *, p->v_pool ? p->v_pool : p->pool) + p->v_off, D2, p->HKV, prow, D2 * 2, p->bpt, 64, 1, T2))
        return QML_TENSOR_E_ARG;
    const int smem = 2 * RNS * T2 * D2 * 2 + T2 * 8 * 2 + 2 * 64 * 4 + ((MAXS + 1) * 4 + 15) / 16 * 16 + RNS * 8 * (D2 + 8) * 2 + RNS * 8 + 1024;
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(range_k<D2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    if (qml_tensor_launch(range_k<D2>, dim3(NB), dim3(NTD), smem, st, tk, tv, *p, dev, n_seqs, rows_per_slot, p->scale * 1.4426950408889634f, NB,
                          QML_PTR_CAST(float *, ws)) != cudaSuccess ||
        qml_tensor_launch(range_merge_k<D2>, dim3(n_seqs * p->HKV), dim3(256), 0, st, *p, n_seqs, NB, QML_PTR_CAST(const float *, ws)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : range_run
//range_k and range_merge_k of an f16 decode step (range_ok; pool, workspace and sizes checked by the caller; V from p->v_pool
//when set: a sliding-window ring's own V pool)
//  in: p; n_seqs; dev; ws; prow — rows of the pool's tensor maps; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t range_run(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, void * ws, uint64_t prow, cudaStream_t st)
{
    const uint32_t NB = sm_count(), rows_per_slot = QML_CAST(uint32_t, p->span / p->bpt);
    if (p->D == 256)
        return range_wide<256>(p, n_seqs, dev, ws, prow, st);      // head width 256: tiles of RT / 2 keys
    if (p->D == 512)
        return range_wide<512>(p, n_seqs, dev, ws, prow, st);      // head width 512: tiles of RT / 4 keys
    CUtensorMap tk, tv;
    if (!tmap3(&tk, QML_PTR_CAST(const char *, p->pool) + p->k_off, D, p->HKV, prow, D * 2, p->bpt, 64, 1, RT) ||
        !tmap3(&tv, QML_PTR_CAST(const char *, p->v_pool ? p->v_pool : p->pool) + p->v_off, D, p->HKV, prow, D * 2, p->bpt, 64, 1, RT))
        return QML_TENSOR_E_ARG;
    const int smem = 2 * RNS * RT * D * 2 + RT * 8 * 2 + 2 * 64 * 4 + ((MAXS + 1) * 4 + 15) / 16 * 16 + RNS * 8 * (D + 8) * 2 + RNS * 8 + 1024;
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(range_k<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    if (qml_tensor_launch(range_k<128>, dim3(NB), dim3(NTD), smem, st, tk, tv, *p, dev, n_seqs, rows_per_slot, p->scale * 1.4426950408889634f, NB, QML_PTR_CAST(float *, ws)) !=
            cudaSuccess ||
        qml_tensor_launch(range_merge_k<128>, dim3(n_seqs * p->HKV), dim3(256), 0, st, *p, n_seqs, NB, QML_PTR_CAST(const float *, ws)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return QML_TENSOR_OK;
}

} // namespace
