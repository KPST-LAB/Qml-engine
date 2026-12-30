// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// attention/qml_attention.cu — causal attention reading the KV pool in its stored layout.
//
// Rows: (tokens of one sequence) x (the G = HQ / HKV query heads sharing one KV head), 64 per block (4 warps of 16 rows;
// D 256: 8 warps, 2 column halves per 16 rows) or 16 for decode-sized calls (4 warps sharing 16 rows); D 512 (Gemma 4's
// full layers) always 16 (the tiles of more rows do not fit the shared memory). Keys are split at
// fixed absolute positions (SPLIT = 256, the same for every call), and a split into four 64-key chunks. Within a chunk a
// row starts fresh and takes 32-key tiles upward with an online softmax (S = Q K^T scale on tensor cores, f16 -> fp32;
// masked outside the row's keys: past its position, or before its sliding window; a tile's row sum in a fixed order; P
// as f16 into P V). The chunks of a split the row sees are merged in increasing order, then the splits it sees, then the
// sink logit (gpt-oss) as one more record, with one merge formula whose rounding is pinned (__fmul_rn / __fadd_rn /
// exp2f): a row's bits depend only on its query and its keys — not on the other rows of the tile or the pass, where the
// prompt was cut, prefill or one-token decode, or which of the ways below ran:
//   in-block: one block walks every split of its rows and merges in shared memory (prefill, short contexts);
//   split blocks + combine: one block per (rows, split) writes the split's (m, l, acc) to the workspace, a second kernel
//   merges them per row in the same order with the same formula (decode over long contexts: all SMs busy);
//   swapped split blocks + combine (qml_attention_run_dev, G <= 8): one warp per chunk with the keys on the tensor core's
//   16-row axis and the G query heads on its 8-column axis (S^T = K Q^T, O^T += V^T P^T), the same arithmetic per value.
// Sliding-window layers may keep their KV in a ring (row = position mod ring); keys a row does not see are not read.
// Output: o = acc / l, times sigmoid(gate) for output-gate models, bf16 [token][HQ][D].

#include "qml/qml_platform.h"
#include "qml/qml_types.h"
#include "attention/qml_attention.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef QML_ATTENTION_PROF
__device__ unsigned long long * g_attention_prof;                 // profiling: per block 8 clock64 stamps of thread 0
#define QML_ATTENTION_STAMP(i) do { if (threadIdx.x == 0 && g_attention_prof) g_attention_prof[((QML_CAST(uint64_t, blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 8 + (i)] = clock64(); } while (0)
#define QML_ATTENTION_STAMPC(i) do { if (threadIdx.x == 0 && g_attention_prof) g_attention_prof[(QML_CAST(uint64_t, 65536) + blockIdx.x) * 8 + (i)] = clock64(); } while (0)
#else
#define QML_ATTENTION_STAMP(i) do { } while (0)
#define QML_ATTENTION_STAMPC(i) do { } while (0)
#endif

namespace
{
constexpr int ROWS = 64;      // rows per block (prefill); decode-sized calls use 16 (one warp): same bits, rows are independent
constexpr int KT = 32;        // keys per tile
constexpr int CK = 64;        // keys per chunk (a split's merge unit)
#ifndef QML_ATTENTION_SPLIT
#define QML_ATTENTION_SPLIT 256
#endif
constexpr int SPLIT = QML_ATTENTION_SPLIT;    // keys per split (fixed: part of the result's definition)
constexpr int MAXS = QML_ATTENTION_SEQS_MAX;
constexpr int SPLIT_MAX = 1024;                // splits a combine holds at once (positions per chunk: SPLIT_MAX * SPLIT = 262,144)

//------------------------------------------------------------
//Type : atab_t — the checked sequences of a launch and the first row tile of each, passed by value
//------------------------------------------------------------
struct atab_t
{
    uint32_t n;
    uint32_t tok[MAXS], len[MAXS], slot[MAXS], pos0[MAXS];
    uint32_t tile0[MAXS + 1];
    const uint32_t * dev;   // qml_attention_run_dev: [n][2] slot, position of each one-token sequence on the device (slot / pos0 unused)
};

//------------------------------------------------------------
//Func : slot_of / pos0_of
//  in: tab; sq — sequence
// out: its KV slot / the position of its first token (from the device table when there is one)
//------------------------------------------------------------
__device__ inline uint32_t slot_of(const atab_t & tab, uint32_t sq)
{
    return tab.dev ? tab.dev[2 * sq] : tab.slot[sq];
}
__device__ inline uint32_t pos0_of(const atab_t & tab, uint32_t sq)
{
    return tab.dev ? tab.dev[2 * sq + 1] : tab.pos0[sq];
}

__device__ inline void cp_async16(void * dst, const void * src, int src_bytes)
{
    const unsigned d = QML_CAST(unsigned, __cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ inline void ldsm_x4(const void * p, uint32_t r[4])
{
    const unsigned a = QML_CAST(unsigned, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ inline void ldsm_x4_t(const void * p, uint32_t r[4])
{
    const unsigned a = QML_CAST(unsigned, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ inline void mma_f16(float c[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ inline uint32_t pack_h2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *QML_PTR_CAST(uint32_t *, &h);
}

//------------------------------------------------------------
//Func : merge_scale
//the factors of merging a split (m) into a running total (M): returns the new maximum, ca for the total, cb for the split
//  in: M, m
// out: new maximum; ca, cb (out)
//------------------------------------------------------------
__device__ inline float merge_scale(float M, float m, float & ca, float & cb)
{
    const float mn = fmaxf(M, m);
    ca = M == -INFINITY ? 0.f : exp2f(__fsub_rn(M, mn));
    cb = exp2f(__fsub_rn(m, mn));
    return mn;
}

//------------------------------------------------------------
//Func : merge1
//  in: x — running value; y — split value; ca, cb
// out: x ca + y cb with pinned rounding
//------------------------------------------------------------
__device__ inline float merge1(float x, float y, float ca, float cb)
{
    return __fadd_rn(__fmul_rn(x, ca), __fmul_rn(y, cb));
}

//------------------------------------------------------------
//Func : finish1
//  in: a — merged numerator; inv — 1 / L; g — gate value or NAN for none
// out: the output value
//------------------------------------------------------------
__device__ inline float finish1(float a, float inv, float g)
{
    float o = __fmul_rn(a, inv);
    if (!isnan(g))
        o = __fmul_rn(o, __frcp_rn(__fadd_rn(1.f, expf(-g))));
    return o;
}

//------------------------------------------------------------
//Func : kv_row
//  in: p; key — position
// out: the key's KV row in its slot (sliding-window ring: position mod ring)
//------------------------------------------------------------
__device__ inline uint64_t kv_row(const qml_attention_t & p, uint32_t key)
{
    return p.ring ? key % p.ring : key;
}

//------------------------------------------------------------
//Func : kv_at
//  in: p; slot; key — position
// out: byte offset of the key's KV row from the pool (identity blocks: through the slot's block table; otherwise the slot's
//      span and kv_row)
//------------------------------------------------------------
__device__ inline uint64_t kv_at(const qml_attention_t & p, uint64_t slot, uint32_t key)
{
    return p.blk ? (QML_CAST(uint64_t, p.blk[slot * p.blk_per_slot + key / SPLIT]) + key % SPLIT) * p.bpt : slot * p.span + kv_row(p, key) * p.bpt;
}

//------------------------------------------------------------
//Func : key_lo
//  in: p; pos — a row's position
// out: the row's first visible key (0 without a window)
//------------------------------------------------------------
__device__ inline uint32_t key_lo(const qml_attention_t & p, uint32_t pos)
{
    return p.window && pos + 1 > p.window ? pos + 1 - p.window : 0u;
}

//------------------------------------------------------------
//Func : sink_merge
//the sink merged last as one more record (m = sink log2 e, l = 1, values 0) with the merge formula
//  in: p; head; M — merged maximum; L (in/out); ca, cb (out) — the factors for the values (value * ca + 0 * cb)
// out: none
//------------------------------------------------------------
__device__ inline void sink_merge(const qml_attention_t & p, uint32_t head, float M, float & L, float & ca, float & cb)
{
    const float s2 = __fmul_rn(p.sinks[head], 1.4426950408889634f);
    merge_scale(M, s2, ca, cb);
    L = merge1(L, 1.f, ca, cb);
}

//------------------------------------------------------------
//Type : rows_t — what a block knows about its rows
//------------------------------------------------------------
struct rows_t
{
    uint32_t sq, i0, n_tok, pos_last;
};

//------------------------------------------------------------
//Func : block_rows
//  in: tab; bt — row tile over the launch; G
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
    r.pos_last = pos0_of(tab, r.sq) + r.i0 + r.n_tok - 1;
    return r;
}

//------------------------------------------------------------
//Func : split_partial
//this warp's 16 rows over keys [kb, ke) of one split (kb a split start, ke 32-aligned, ke <= pos_last + 1 rounded up):
//every 64-key chunk from a fresh start, the chunks a row sees merged in order (a chunk with no key in [rlo, rpos] skipped);
//tiles below klo (no row sees them) are not loaded, keys no row sees are zero-filled. NS: K/V tile stages in shared memory
//(2: the next tile loads while this one computes; 1: load, then compute, for a device whose shared memory per block holds
//no second tile, RTX 4090 with D 512) — the same arithmetic in the same order either way
//SEL: one chunk, key i at the byte offset ra[i - kb]
//  in: p, sq, Qs, Ks, Vs, kbase, vbase, pos_last, klo — the tile's lowest visible key, rpos, rlo — the rows' visible keys,
//      ls2, kb, ke, lane, wp, tid; m, l, acc (out)
// out: none (ends with every async copy waited and the block synchronized)
//------------------------------------------------------------
template <int D, int CW, int DV = D, int NS = 2, bool SEL = false>
__device__ inline void split_partial(const qml_attention_t & p, uint32_t sq, const __half * Qs, __half * Ks, __half * Vs, const char * kbase, const char * vbase,
                                     uint64_t slot, uint32_t pos_last, uint32_t klo, const int rpos[2], const int rlo[2], float ls2, uint32_t kb, uint32_t ke,
                                     int lane, int wp, int tid, float m[2], float l[2], float acc[][4], const uint64_t * ra = nullptr)
{
    constexpr int LD = D + 8, ND = DV / 8, NDW = ND / CW;  // CW warps share 16 rows, each NDW 8-column output tiles
    constexpr bool VK = DV != D;                           // V = the first DV values of the K row (MLA): the K tile serves both
    const int t = lane & 3, rg = wp / CW, cg = wp % CW;
    m[0] = m[1] = -INFINITY;
    l[0] = l[1] = 0.f;
    for (int n = 0; n < NDW; n++)
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    auto load_kv = [&](int s, uint32_t key0) {
        for (int e = tid; e < KT * (D / 8); e += QML_CAST(int, blockDim.x))
        {
            const int r = e / (D / 8), c = (e % (D / 8)) * 8;
            const uint32_t key = key0 + r;
            const bool ok = key <= pos_last && key >= klo;
            const uint64_t at = !ok ? 0 : SEL ? ra[key - kb] : kv_at(p, slot, key);
            cp_async16(Ks + (s * KT + r) * LD + c, kbase + at + c * 2, ok ? 16 : 0);
            if (!VK)
                cp_async16(Vs + (s * KT + r) * LD + c, vbase + at + c * 2, ok ? 16 : 0);
        }
    };
    // the split so far (chunks merged). Kept in registers: in shared memory instead (B200, D 128 prefill 4K) one block fits
    // an SM and it took 1.77 ms, against 1.19 with registers (a few hundred bytes spill) and 0.92 before the chunks
    float Rm[2] = {-INFINITY, -INFINITY}, Rl[2] = {0.f, 0.f}, Ra[NDW][4];
    bool Rset[2] = {false, false};
    auto rv = [&](int n, int h, int j) -> float & { return Ra[n][2 * h + j]; };
    // fold the finished chunk c into the split (its first chunk the row sees is copied), then start the next one fresh
    auto fold = [&](uint32_t c) {
        for (int h = 0; h < 2; h++)
        {
            const int c0 = QML_CAST(int, kb + c * CK);
            if (rpos[h] < c0 || c0 + CK - 1 < rlo[h])
                continue;                                                  // the row sees no key of this chunk
            if (!Rset[h])
            {
                Rset[h] = true;
                Rm[h] = m[h], Rl[h] = l[h];
                for (int n = 0; n < NDW; n++)
                    rv(n, h, 0) = acc[n][2 * h], rv(n, h, 1) = acc[n][2 * h + 1];
            }
            else
            {
                float ca, cb;
                const float mn = merge_scale(Rm[h], m[h], ca, cb);
                Rl[h] = merge1(Rl[h], l[h], ca, cb);
                Rm[h] = mn;
                for (int n = 0; n < NDW; n++)
                {
                    rv(n, h, 0) = merge1(rv(n, h, 0), acc[n][2 * h], ca, cb);
                    rv(n, h, 1) = merge1(rv(n, h, 1), acc[n][2 * h + 1], ca, cb);
                }
            }
        }
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.f;
        for (int n = 0; n < NDW; n++)
            acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    };
    // tiles from the first one any row sees (the tiles before are masked for every row: skipping them changes no bit)
    const uint32_t nkt = (ke - kb) / KT, t0 = klo > kb ? min((klo - kb) / KT, nkt) : 0;
    if (NS == 2)
    {
        load_kv(0, kb + t0 * KT);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (uint32_t it = t0; it < nkt; it++)
    {
        if (it > t0 && it % (CK / KT) == 0)
            fold(it / (CK / KT) - 1);
        if (NS == 2)
        {
            if (it + 1 < nkt)
                load_kv((it + 1 - t0) & 1, kb + (it + 1) * KT);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 1;\n" ::);
        }
        else
        {
            load_kv(0, kb + it * KT);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const int sl = NS == 2 ? QML_CAST(int, (it - t0) & 1) : 0;
        const __half * K = Ks + sl * KT * LD;
        const __half * V = (VK ? Ks : Vs) + sl * KT * LD;
        float s[4][4];
        for (int n = 0; n < 4; n++)
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        for (int kk = 0; kk < D; kk += 16)
        {
            uint32_t a[4];
            ldsm_x4(Qs + (rg * 16 + (lane & 15)) * LD + kk + (lane >> 4) * 8, a);
            for (int np = 0; np < 2; np++)
            {
                uint32_t b[4];
                ldsm_x4(K + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * LD + kk + ((lane >> 3) & 1) * 8, b);
                const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
                mma_f16(s[2 * np], a, b0);
                mma_f16(s[2 * np + 1], a, b1);
            }
        }
        float mx[2] = {-INFINITY, -INFINITY};
        for (int n = 0; n < 4; n++)
            for (int e = 0; e < 4; e++)
            {
                const int h = e >> 1, key = QML_CAST(int, kb + it * KT) + n * 8 + 2 * t + (e & 1);
                float v = __fmul_rn(s[n][e], ls2);
                if (key > rpos[h] || key < rlo[h])
                    v = -INFINITY;
                s[n][e] = v;
                mx[h] = fmaxf(mx[h], v);
            }
        float corr[2];
        for (int h = 0; h < 2; h++)
        {
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 1));
            mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], 2));
            const float mn = fmaxf(m[h], mx[h]);
            corr[h] = mn == -INFINITY ? 1.f : exp2f(__fsub_rn(m[h], mn));
            m[h] = mn;
        }
        float rs[2] = {0.f, 0.f};
        for (int n = 0; n < 4; n++)
            for (int e = 0; e < 4; e++)
            {
                const int h = e >> 1;
                const float pv = m[h] == -INFINITY ? 0.f : exp2f(__fsub_rn(s[n][e], m[h]));
                s[n][e] = pv;
                rs[h] = __fadd_rn(rs[h], pv);
            }
        for (int h = 0; h < 2; h++)
        {
            rs[h] = __fadd_rn(rs[h], __shfl_xor_sync(0xffffffffu, rs[h], 1));
            rs[h] = __fadd_rn(rs[h], __shfl_xor_sync(0xffffffffu, rs[h], 2));
            l[h] = __fadd_rn(__fmul_rn(l[h], corr[h]), rs[h]);
        }
        for (int n = 0; n < NDW; n++)
        {
            acc[n][0] = __fmul_rn(acc[n][0], corr[0]);
            acc[n][1] = __fmul_rn(acc[n][1], corr[0]);
            acc[n][2] = __fmul_rn(acc[n][2], corr[1]);
            acc[n][3] = __fmul_rn(acc[n][3], corr[1]);
        }
        for (int j = 0; j < 2; j++)
        {
            const uint32_t a[4] = {pack_h2(s[2 * j][0], s[2 * j][1]), pack_h2(s[2 * j][2], s[2 * j][3]), pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]),
                                   pack_h2(s[2 * j + 1][2], s[2 * j + 1][3])};
            for (int np = 0; np < NDW / 2; np++)
            {
                uint32_t b[4];
                ldsm_x4_t(V + (j * 16 + (lane & 15)) * LD + (cg * NDW + np * 2) * 8 + (lane >> 4) * 8, b);
                const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
                mma_f16(acc[2 * np], a, b0);
                mma_f16(acc[2 * np + 1], a, b1);
            }
        }
        __syncthreads();
    }
    if (t0 < nkt)
        fold((nkt - 1) / (CK / KT));
    for (int h = 0; h < 2; h++)
    {
        m[h] = Rm[h], l[h] = Rl[h];
        for (int n = 0; n < NDW; n++)
            acc[n][2 * h] = rv(n, h, 0), acc[n][2 * h + 1] = rv(n, h, 1);
    }
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
}

//------------------------------------------------------------
//Func : fattn_k
//IN_BLOCK: one block per (row tile, KV head) walks every split and merges in shared memory, writes the output.
//otherwise: one block per (row tile, KV head, split) writes the split's (m, l, acc) per row to the workspace.
//SEL: a block per (row tile, KV head, chunk of 64 keys; the chosen rows' with qml_attention_t.sel), the chunk's record
//(combine_sel_k merges chunks, then splits)
//  in: p — call; tab; ls2 — scale x log2(e); n_split — splits per tile in the workspace layout; ws — partials
// out: none
//------------------------------------------------------------
template <int D, bool IN_BLOCK, int RW, int NW, int DV = D, int NS = 2, bool SEL = false>
__global__ void __launch_bounds__(NW * 32) fattn_k(const qml_attention_t p, const atab_t tab, float ls2, uint32_t n_split, float * ws)
{
    qml_tensor_griddep_wait();
    constexpr int LD = D + 8, ND = DV / 8, CW = NW * 16 / RW, NDW = ND / CW;  // NW warps: RW / 16 row groups x CW column groups
    constexpr bool VK = DV != D;              // V inside the K row (MLA): no V tiles
    extern __shared__ __align__(16) unsigned char smem[];
    __half * Qs = QML_PTR_CAST(__half *, smem);            // [RW][LD]
    __half * Ks = Qs + RW * LD;             // [NS][KT][LD]
    __half * Vs = Ks + NS * KT * LD;          // [NS][KT][LD] (none with VK)
    float * Ar = QML_PTR_CAST(float *, Vs + (VK ? 0 : NS * KT * LD));  // IN_BLOCK: [RW][DV] running numerators
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3, rg = wp / CW, cg = wp % CW;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.y;
    const rows_t rw = block_rows(tab, blockIdx.x, G, RW);
    const uint32_t z = IN_BLOCK ? 0 : blockIdx.z;
    constexpr uint32_t UNIT = SEL ? CK : SPLIT;                            // keys of a block
    const uint32_t klo = key_lo(p, pos0_of(tab, rw.sq) + rw.i0);           // the tile's first row sees the lowest keys
    if (!IN_BLOCK && (z * UNIT > rw.pos_last || (z + 1) * UNIT <= klo))
        return;                                                            // no row of the tile sees a key of this split
    const uint64_t slot = slot_of(tab, rw.sq);
    const char * kbase = QML_PTR_CAST(const char *, p.pool) + p.k_off + QML_CAST(uint64_t, kvh) * D * 2;
    const char * vbase = VK ? kbase : QML_PTR_CAST(const char *, p.v_pool ? p.v_pool : p.pool) + p.v_off + QML_CAST(uint64_t, kvh) * D * 2;
    for (int e = tid; e < RW * (D / 8); e += NW * 32)
    {
        const int r = e / (D / 8), c = (e % (D / 8)) * 8;
        const uint32_t ti = r / G;
        const bool ok = ti < rw.n_tok;
        const uint64_t tok = tab.tok[rw.sq] + rw.i0 + (ok ? ti : 0);
        cp_async16(Qs + r * LD + c, QML_PTR_CAST(const __half *, p.q) + (tok * p.HQ + kvh * G + r % G) * D + c, ok ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    __shared__ uint64_t ra[SEL ? CK : 1];                                  // the keys' byte offsets
    if (SEL)
    {
        const uint32_t key = z * UNIT + tid;
        if (tid < CK)
            ra[tid] = key <= rw.pos_last ? kv_at(p, slot, p.sel ? p.sel[QML_CAST(uint64_t, rw.sq) * p.n_sel + key] : key) : 0;
        __syncthreads();
    }
    int rpos[2], rlo[2];
    for (int h = 0; h < 2; h++)
    {
        const uint32_t r = rg * 16 + g + 8 * h, ti = r / G;
        rpos[h] = ti < rw.n_tok ? QML_CAST(int, pos0_of(tab, rw.sq) + rw.i0 + ti) : -1;
        rlo[h] = rpos[h] < 0 ? 0 : QML_CAST(int, key_lo(p, QML_CAST(uint32_t, rpos[h])));
    }
    float m[2], l[2], acc[NDW][4];
    if (!IN_BLOCK)
    {
        const uint32_t kb = z * UNIT, ke = min(QML_CAST(uint32_t, z + 1) * UNIT, (rw.pos_last + KT) / KT * KT);
        split_partial<D, CW, DV, NS, SEL>(p, rw.sq, Qs, Ks, Vs, kbase, vbase, slot, rw.pos_last, klo, rpos, rlo, ls2, kb, ke, lane, wp, tid, m, l, acc, ra);
        float * base = ws + (((QML_CAST(uint64_t, blockIdx.x) * p.HKV + kvh) * n_split + z) * RW) * (DV + 2);
        for (int h = 0; h < 2; h++)
        {
            const int r = rg * 16 + g + 8 * h;
            float * rec = base + QML_CAST(uint64_t, r) * (DV + 2);
            if (t == 0 && cg == 0)
            {
                rec[0] = m[h];
                rec[1] = l[h];
            }
            for (int n = 0; n < NDW; n++)
            {
                rec[2 + (cg * NDW + n) * 8 + 2 * t] = acc[n][2 * h];
                rec[2 + (cg * NDW + n) * 8 + 2 * t + 1] = acc[n][2 * h + 1];
            }
        }
        return;
    }
    // in-block: every split in order, merged into Ar / M / L
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.f, 0.f};
    for (int h = 0; h < 2; h++)
        for (int n = 0; n < NDW; n++)
        {
            const int r = rg * 16 + g + 8 * h, c = (cg * NDW + n) * 8 + 2 * t;
            Ar[r * DV + c] = 0.f;
            Ar[r * DV + c + 1] = 0.f;
        }
    const uint32_t kend = (rw.pos_last + KT) / KT * KT;
    for (uint32_t kb = klo / SPLIT * SPLIT; kb < kend; kb += SPLIT)
    {
        split_partial<D, CW, DV, NS>(p, rw.sq, Qs, Ks, Vs, kbase, vbase, slot, rw.pos_last, klo, rpos, rlo, ls2, kb, min(kb + SPLIT, kend), lane, wp, tid, m, l, acc);
        for (int h = 0; h < 2; h++)
        {
            if (rpos[h] < QML_CAST(int, kb) || QML_CAST(int, kb + SPLIT) - 1 < rlo[h])
                continue;                                                  // the row sees no key of this split
            float ca, cb;
            const float mn = merge_scale(M[h], m[h], ca, cb);
            L[h] = merge1(L[h], l[h], ca, cb);
            M[h] = mn;
            const int r = rg * 16 + g + 8 * h;
            for (int n = 0; n < NDW; n++)
            {
                float * a = Ar + r * DV + (cg * NDW + n) * 8 + 2 * t;
                a[0] = merge1(a[0], acc[n][2 * h], ca, cb);
                a[1] = merge1(a[1], acc[n][2 * h + 1], ca, cb);
            }
        }
    }
    for (int h = 0; h < 2; h++)
    {
        if (rpos[h] < 0)
            continue;
        const uint32_t r = rg * 16 + g + 8 * h, ti = r / G, head = kvh * G + r % G;
        const uint64_t tok = tab.tok[rw.sq] + rw.i0 + ti;
        float sa = 1.f, sb = 0.f;
        if (p.sinks)
        {
            sink_merge(p, head, M[h], L[h], sa, sb);
            for (int n = 0; n < NDW; n++)
            {
                float * a = Ar + r * DV + (cg * NDW + n) * 8 + 2 * t;
                a[0] = merge1(a[0], 0.f, sa, sb);
                a[1] = merge1(a[1], 0.f, sa, sb);
            }
        }
        const float inv = __frcp_rn(L[h]);
        __nv_bfloat16 * dst = QML_PTR_CAST(__nv_bfloat16 *, p.out) + (tok * p.HQ + head) * DV;
        float * dstf = QML_PTR_CAST(float *, p.out) + (tok * p.HQ + head) * DV;
        const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + (tok * p.HQ + head) * DV : nullptr;
        for (int n = 0; n < NDW; n++)
        {
            const int c = (cg * NDW + n) * 8 + 2 * t;
            const float o0 = finish1(Ar[r * DV + c], inv, gt ? __half2float(gt[c]) : NAN);
            const float o1 = finish1(Ar[r * DV + c + 1], inv, gt ? __half2float(gt[c + 1]) : NAN);
            if (p.out_f32)
                dstf[c] = o0, dstf[c + 1] = o1;
            else
                *QML_PTR_CAST(__nv_bfloat162 *, dst + c) = __floats2bfloat162_rn(o0, o1);
        }
    }
}

//------------------------------------------------------------
//Func : combine_k
//one block of D threads per (token, query head), thread = column: the row's split partials merged in increasing order
//with the in-block formula. The merge factors depend only on the splits' maxima: the running maximum is a prefix maximum
//(exact, computed as a scan), so every split's factors are computed at once; L and each column then take the splits in
//order (multiply-add only), the column's values loaded 32 splits at a time with the next 32 on their way (the first with
//the maxima)
//  in: p; tab; n_split; ws
// out: none
//------------------------------------------------------------
template <int D, int RW>
__global__ void __launch_bounds__(D) combine_k(const qml_attention_t p, const atab_t tab, uint32_t n_split, const float * ws)
{
    qml_tensor_griddep_wait();
    QML_ATTENTION_STAMPC(0);
    constexpr int ZB = 32;                              // splits' values loaded at once
    __shared__ float fm[SPLIT_MAX], fl[SPLIT_MAX], pm[SPLIT_MAX], fa[SPLIT_MAX], fb[SPLIT_MAX];
    __shared__ float sL, sA, sB, sM;
    const uint32_t G = p.HQ / p.HKV;
    const int tid = threadIdx.x, lane = tid & 31;
    const uint32_t kvh = blockIdx.x % p.HKV, r = (blockIdx.x / p.HKV) % RW, bt = blockIdx.x / p.HKV / RW;
    const rows_t rw = block_rows(tab, bt, G, RW);
    const uint32_t ti = r / G;
    if (ti >= rw.n_tok)
        return;
    const uint32_t pos = pos0_of(tab, rw.sq) + rw.i0 + ti, head = kvh * G + r % G, z0 = key_lo(p, pos) / SPLIT, nz = pos / SPLIT + 1 - z0;
    const uint64_t tok = tab.tok[rw.sq] + rw.i0 + ti;
    // the splits the row sees: z0 .. (z0 is past 0 only with a sliding window)
    const float * rec0 = ws + (((QML_CAST(uint64_t, bt) * p.HKV + kvh) * n_split + z0) * RW + r) * (D + 2);
    const uint64_t zs = QML_CAST(uint64_t, RW) * (D + 2);        // stride between splits
    if (tid == 0)
        sM = -INFINITY;
    // the splits in chunks of SPLIT_MAX (the shared arrays), in order: the running maximum carried from chunk to chunk
    // (sM), L and the column merged on through every chunk; one chunk up to 262,144 positions
    float A = 0.f, Lv = 0.f;
    for (uint32_t c0 = 0; c0 < nz; c0 += SPLIT_MAX)
    {
        const uint32_t nc = min(QML_CAST(uint32_t, SPLIT_MAX), nz - c0);
        const float * rc = rec0 + c0 * zs;
        // this thread's column values of the splits in batches of ZB, two batches in flight (the first two asked for with m and l)
        float va[ZB], vb[ZB];
        auto load_b = [&](float (&v)[ZB], uint32_t zb) {
#pragma unroll
            for (int j = 0; j < ZB; j++)
                if (zb + j < nc)
                    v[j] = rc[(zb + j) * zs + 2 + tid];
        };
        load_b(va, 0);
        load_b(vb, ZB);
        for (uint32_t z = tid; z < nc; z += D)
            fm[z] = rc[z * zs], fl[z] = rc[z * zs + 1];
        __syncthreads();
        QML_ATTENTION_STAMPC(1);
        const float carry = sM;                         // the maximum before the chunk
        // running maximum after each split (pm[z] = max of carry and m[0..z]): warp 0, lane i the splits i PB .. (PB = nc / 32
        // rounded up: an odd stride most of the time, few bank conflicts), then a scan over the lanes; max does not depend on order
        if (tid < 32)
        {
            const uint32_t PB = (nc + 31) / 32, zl = min(nc, lane * PB), zh = min(nc, zl + PB);
            float lm = -INFINITY;
            for (uint32_t z = zl; z < zh; z++)
                lm = fmaxf(lm, fm[z]);
            float sc = lm;
            for (int o = 1; o < 32; o <<= 1)
            {
                const float x = __shfl_up_sync(0xffffffffu, sc, o);
                if (lane >= o)
                    sc = fmaxf(sc, x);
            }
            float before = __shfl_up_sync(0xffffffffu, sc, 1);
            if (lane == 0)
                before = -INFINITY;
            before = fmaxf(before, carry);
            for (uint32_t z = zl; z < zh; z++)
                pm[z] = before = fmaxf(before, fm[z]);
        }
        __syncthreads();
        QML_ATTENTION_STAMPC(2);
        // the factors of each merge step (merge_scale with M = the maximum before the split)
        for (uint32_t z = tid; z < nc; z += D)
        {
            const float M = z ? pm[z - 1] : carry, mn = pm[z];
            fa[z] = M == -INFINITY ? 0.f : exp2f(__fsub_rn(M, mn));
            fb[z] = exp2f(__fsub_rn(fm[z], mn));
        }
        __syncthreads();
        QML_ATTENTION_STAMPC(3);
        if (tid == 0)
        {
            for (uint32_t z = 0; z < nc; z++)
                Lv = merge1(Lv, fl[z], fa[z], fb[z]);
            sM = pm[nc - 1];
        }
        // this thread's column over the splits in order (the next batch on its way while one is merged)
        auto merge_b = [&](const float (&v)[ZB], uint32_t zb) {
#pragma unroll
            for (int j = 0; j < ZB; j++)
                if (zb + j < nc)
                    A = merge1(A, v[j], fa[zb + j], fb[zb + j]);
        };
        for (uint32_t zb = 0; zb < nc; zb += 2 * ZB)
        {
            merge_b(va, zb);
            if (zb + 2 * ZB < nc)
                load_b(va, zb + 2 * ZB);
            if (zb + ZB < nc)
                merge_b(vb, zb + ZB);
            if (zb + 3 * ZB < nc)
                load_b(vb, zb + 3 * ZB);
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        float a = 1.f, b = 0.f;
        if (p.sinks)
            sink_merge(p, head, sM, Lv, a, b);
        sL = Lv, sA = a, sB = b;
    }
    __syncthreads();
    QML_ATTENTION_STAMPC(4);
    if (p.sinks)
        A = merge1(A, 0.f, sA, sB);
    const float inv = __frcp_rn(sL);
    const int c = tid;
    const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + (tok * p.HQ + head) * D : nullptr;
    const float o = finish1(A, inv, gt ? __half2float(gt[c]) : NAN);
    if (p.out_f32)
        (QML_PTR_CAST(float *, p.out))[(tok * p.HQ + head) * D + c] = o;
    else
        (QML_PTR_CAST(__nv_bfloat16 *, p.out))[(tok * p.HQ + head) * D + c] = __float2bfloat16_rn(o);
    if (p.out_q)
    {
        // the 32 values of this column group as int8 codes (the next projection's int8 inputs)
        const uint64_t at = (tok * p.HQ + head) * D + c;
        int8_t q;
        float d, sum;
        quant32(o, lane, q, d, sum);
        p.out_q[at] = q;
        if (lane == 0)
            p.out_d[at / 32] = d, p.out_s[at / 32] = sum;
    }
    QML_ATTENTION_STAMPC(7);
}

constexpr uint32_t k_sel_max = 8192;       // keys of a query row combine_sel_k takes

//------------------------------------------------------------
//Func : combine_sel_k
//combine_k for one-token rows whose blocks were chunks of 64 keys (fattn_k's SEL): a split's four chunks merged in order as
//split_partial's fold does (the first one copied), then the splits as combine_k does: the bits of split blocks. One block of D
//threads per (token, query head), thread = column
//  in: p; n_chunk — chunks a token in the workspace; dev — device [n][2]: slot, last key; ws
// out: none
//------------------------------------------------------------
template <int D, int RW>
__global__ void __launch_bounds__(D) combine_sel_k(const qml_attention_t p, const uint32_t * dev, uint32_t n_chunk, const float * ws)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t CS = SPLIT / CK, NC = k_sel_max / CK, NZ = NC / CS, ZB = 32;
    __shared__ float fm[NC], fl[NC], fa[NC], fb[NC], sm[NZ], sa[NZ], sb[NZ], sL;
    const uint32_t G = p.HQ / p.HKV, tid = threadIdx.x;
    const uint32_t kvh = blockIdx.x % p.HKV, r = (blockIdx.x / p.HKV) % RW;
    const uint64_t tok = blockIdx.x / p.HKV / RW;
    if (r >= G)
        return;
    const uint32_t nc = dev[2 * tok + 1] / CK + 1, nz = (nc + CS - 1) / CS, head = kvh * G + r;
    const float * rec = ws + ((tok * p.HKV + kvh) * n_chunk * RW + r) * (D + 2);
    const uint64_t zs = QML_CAST(uint64_t, RW) * (D + 2);        // stride between chunks
    float v[ZB];
    const auto load = [&](uint32_t c0) {
#pragma unroll
        for (uint32_t j = 0; j < ZB; j++)
            if (c0 + j < nc)
                v[j] = rec[(c0 + j) * zs + 2 + tid];
    };
    load(0);
    if (tid < nc)
        fm[tid] = rec[tid * zs], fl[tid] = rec[tid * zs + 1];
    __syncthreads();
    // the factors of every merge: they depend on the maxima alone, a running maximum on no order
    if (tid < nc)
    {
        const uint32_t j = tid % CS, c0 = tid - j;
        if (j)
        {
            float M = fm[c0];
            for (uint32_t i = 1; i < j; i++)
                M = fmaxf(M, fm[c0 + i]);
            merge_scale(M, fm[tid], fa[tid], fb[tid]);
        }
    }
    if (tid < nz)
    {
        float M = fm[tid * CS];
        for (uint32_t c = tid * CS + 1; c < min(tid * CS + CS, nc); c++)
            M = fmaxf(M, fm[c]);
        sm[tid] = M;
    }
    __syncthreads();
    if (tid < nz)
    {
        float M = -INFINITY;
        for (uint32_t z = 0; z < tid; z++)
            M = fmaxf(M, sm[z]);
        merge_scale(M, sm[tid], sa[tid], sb[tid]);
    }
    __syncthreads();
    float A = 0.f, S = 0.f;
    const auto add = [&](float & T, float & R, uint32_t c, float x) {     // chunk c's value into the split's (R), a split's last into the total
        R = c % CS ? merge1(R, x, fa[c], fb[c]) : x;
        if (c % CS == CS - 1 || c == nc - 1)
            T = merge1(T, R, sa[c / CS], sb[c / CS]);
    };
    if (tid == 0)
    {
        float L = 0.f, R = 0.f;
        for (uint32_t c = 0; c < nc; c++)
            add(L, R, c, fl[c]);
        sL = L;
    }
    for (uint32_t c0 = 0; c0 < nc; c0 += ZB)
    {
        if (c0)
            load(c0);
#pragma unroll
        for (uint32_t j = 0; j < ZB; j++)
            if (c0 + j < nc)
                add(A, S, c0 + j, v[j]);
    }
    __syncthreads();
    const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + (tok * p.HQ + head) * D : nullptr;
    const float o = finish1(A, __frcp_rn(sL), gt ? __half2float(gt[tid]) : NAN);
    if (p.out_f32)
        (QML_PTR_CAST(float *, p.out))[(tok * p.HQ + head) * D + tid] = o;
    else
        (QML_PTR_CAST(__nv_bfloat16 *, p.out))[(tok * p.HQ + head) * D + tid] = __float2bfloat16_rn(o);
}

//------------------------------------------------------------
//Func : combinew_k
//combine_k for one-token rows with one block per (row tile, KV head) and a warp per row (rows w, w + 8 ..): lane z holds
//split z's maximum and L (32 splits at a time, the running maximum carried on), the running maximum is a scan over the
//lanes, each split's factors go to every lane in split order and lane = columns lane + 32 j. Every value takes the same
//operations in the same order as in combine_k: same bits, no shared memory. Launched by launch_combine
//  in: p; tab; n_split; ws
// out: none
//------------------------------------------------------------
template <int D, int RW>
__global__ void __launch_bounds__(256) combinew_k(const qml_attention_t p, const atab_t tab, uint32_t n_split, const float * ws)
{
    constexpr int NC = D / 32;                          // columns per lane
    constexpr int ZB = 32 / NC;                         // splits' values loaded at once (32 values)
    const uint32_t G = p.HQ / p.HKV;
    const int lane = threadIdx.x & 31;
    const uint32_t kvh = blockIdx.x % p.HKV, bt = blockIdx.x / p.HKV;
    // the sequence of the tile (one-token sequences: tile = sequence) and its position (written before the step) before the wait
    rows_t rw;
    rw.sq = bt, rw.i0 = 0, rw.n_tok = 1;
    const uint32_t pos0 = pos0_of(tab, bt);
    rw.pos_last = pos0;
    qml_tensor_griddep_wait();
    for (uint32_t r = threadIdx.x >> 5; r < RW; r += 8)
    {
        const uint32_t ti = r / G;
        if (ti >= rw.n_tok)
            break;
        const uint32_t pos = pos0 + rw.i0 + ti, head = kvh * G + r % G, z0 = key_lo(p, pos) / SPLIT, nz = pos / SPLIT + 1 - z0;
        const uint64_t tok = tab.tok[rw.sq] + rw.i0 + ti;
        const float * rec0 = ws + (((QML_CAST(uint64_t, bt) * p.HKV + kvh) * n_split + z0) * RW + r) * (D + 2);
        const uint64_t zs = QML_CAST(uint64_t, RW) * (D + 2);    // stride between splits
        float A[NC], Lv = 0.f, M = -INFINITY;
#pragma unroll
        for (int j = 0; j < NC; j++)
            A[j] = 0.f;
        // the gate's values on their way beside the first splits'
        const __half * gt = p.gate ? QML_PTR_CAST(const __half *, p.gate) + (tok * p.HQ + head) * D : nullptr;
        __half gh[NC];
#pragma unroll
        for (int j = 0; j < NC; j++)
            if (gt)
                gh[j] = gt[32 * j + lane];
        for (uint32_t c0 = 0; c0 < nz; c0 += 32)
        {
            const uint32_t nc = min(32u, nz - c0);
            const float * rc = rec0 + c0 * zs;
            // this lane's column values of the splits in batches of ZB, two batches in flight (the first two asked for with m and l)
            float va[ZB][NC], vb[ZB][NC];
            auto load_b = [&](float (&v)[ZB][NC], uint32_t zb) {
#pragma unroll
                for (int i = 0; i < ZB; i++)
                    if (zb + i < nc)
                    {
#pragma unroll
                        for (int j = 0; j < NC; j++)
                            v[i][j] = rc[(zb + i) * zs + 2 + 32 * j + lane];
                    }
            };
            load_b(va, 0);
            load_b(vb, ZB);
            const bool in = QML_CAST(uint32_t, lane) < nc;
            const float m = in ? rc[lane * zs] : -INFINITY, l = in ? rc[lane * zs + 1] : 0.f;
            // running maximum after each split (max does not depend on order), the maximum before the chunk in M
            float sc = m;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                const float x = __shfl_up_sync(0xffffffffu, sc, o);
                if (lane >= o)
                    sc = fmaxf(sc, x);
            }
            float before = __shfl_up_sync(0xffffffffu, sc, 1);
            before = lane ? fmaxf(before, M) : M;
            sc = fmaxf(sc, M);
            // the factors of this lane's merge step (merge_scale with the maximum before the split)
            const float fa = before == -INFINITY ? 0.f : exp2f(__fsub_rn(before, sc)), fb = exp2f(__fsub_rn(m, sc));
            // L and the columns over the splits in order (the next batch on its way while one is merged)
            auto merge_b = [&](const float (&v)[ZB][NC], uint32_t zb) {
#pragma unroll
                for (int i = 0; i < ZB; i++)
                    if (zb + i < nc)
                    {
                        const float ca = __shfl_sync(0xffffffffu, fa, zb + i), cb = __shfl_sync(0xffffffffu, fb, zb + i);
                        Lv = merge1(Lv, __shfl_sync(0xffffffffu, l, zb + i), ca, cb);
#pragma unroll
                        for (int j = 0; j < NC; j++)
                            A[j] = merge1(A[j], v[i][j], ca, cb);
                    }
            };
            for (uint32_t zb = 0; zb < nc; zb += 2 * ZB)
            {
                merge_b(va, zb);
                if (zb + 2 * ZB < nc)
                    load_b(va, zb + 2 * ZB);
                if (zb + ZB < nc)
                    merge_b(vb, zb + ZB);
                if (zb + 3 * ZB < nc)
                    load_b(vb, zb + 3 * ZB);
            }
            M = __shfl_sync(0xffffffffu, sc, nc - 1);
        }
        if (p.sinks)
        {
            float a = 1.f, b = 0.f;
            sink_merge(p, head, M, Lv, a, b);
#pragma unroll
            for (int j = 0; j < NC; j++)
                A[j] = merge1(A[j], 0.f, a, b);
        }
        const float inv = __frcp_rn(Lv);
#pragma unroll
        for (int j = 0; j < NC; j++)
        {
            const int c = 32 * j + lane;
            const uint64_t at = (tok * p.HQ + head) * D + c;
            const float o = finish1(A[j], inv, gt ? __half2float(gh[j]) : NAN);
            if (p.out_f32)
                (QML_PTR_CAST(float *, p.out))[at] = o;
            else
                (QML_PTR_CAST(__nv_bfloat16 *, p.out))[at] = __float2bfloat16_rn(o);
            if (p.out_q)
            {
                // the 32 values of this column group as int8 codes (the next projection's int8 inputs)
                int8_t q;
                float d, sum;
                quant32(o, lane, q, d, sum);
                p.out_q[at] = q;
                if (lane == 0)
                    p.out_d[at / 32] = d, p.out_s[at / 32] = sum;
            }
        }
    }
}

//------------------------------------------------------------
//Func : swap_k
//decode split block with swapped operands: block = (one-token sequence, KV head, split), warp w = the split's chunk w
//(keys kb + 64 w ..), the keys on the mma's 16-row axis and the G (<= 8) query heads on its 8-column axis. Every value is
//computed as in split_partial (same products and chunks of 16 in the mma, same mask, the tile's row sum in its order:
//lane t of a row adds keys 2t, 2t+1, 2t+8, 2t+9, ... then (P0 + P1) + (P2 + P3)); the warps' chunks are merged in order
//into the split's (m, l, acc), written where fattn_k writes it (16-row tile layout), for combine_k
//  in: p — call; tab — one-token sequences (device positions); ls2; n_split; ws
// out: none
//------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(128) swap_k(const qml_attention_t p, const atab_t tab, float ls2, uint32_t n_split, float * ws)
{
    constexpr int LD = D + 8, DT = D / 16;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.y, sq = blockIdx.x, z = blockIdx.z;
    const uint32_t pos = pos0_of(tab, sq), kb = z * SPLIT;               // the device table is written before the step
    const uint32_t lo = key_lo(p, pos);
    // (no KV prefetch before the wait: at 20K it slowed the real path, 5.25 -> 5.4 .. 5.6 ms per token)
    if (kb > pos || kb + SPLIT <= lo)
        return;                                                            // the token sees no key of this split (reads nothing)
    qml_tensor_griddep_wait();
    // per warp one [KT][LD] tile: the keys, then (S taken into registers) the values in the same place: with a tile each
    // for keys and values a block took 135 KB at D 256, one block an SM
    __half * Ks = QML_PTR_CAST(__half *, smem) + QML_CAST(size_t, wi) * KT * LD;
    __half * Vs = Ks;
    float * ps = QML_PTR_CAST(float *, QML_PTR_CAST(__half *, smem) + QML_CAST(size_t, 4) * KT * LD) + wi * KT * 8;   // per warp P [key][8 heads]
    float * wst = QML_PTR_CAST(float *, smem);                                          // after the tiles: [4][8][D + 2] chunk records
    const uint64_t slot = slot_of(tab, sq);
    const char * kbase = QML_PTR_CAST(const char *, p.pool) + p.k_off + QML_CAST(uint64_t, kvh) * D * 2;
    const char * vbase = QML_PTR_CAST(const char *, p.v_pool ? p.v_pool : p.pool) + p.v_off + QML_CAST(uint64_t, kvh) * D * 2;
    // the query as the mma's B operand: head g of the group (zero past G), dims 2t, 2t+1 and 2t+8, 2t+9 of each 16
    uint32_t qb[DT][2];
    {
        const __half * qh = QML_PTR_CAST(const __half *, p.q) + (QML_CAST(uint64_t, tab.tok[sq]) * p.HQ + kvh * G + (g < QML_CAST(int, G) ? g : 0)) * D;
        for (int kk = 0; kk < DT; kk++)
        {
            qb[kk][0] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 2 * t) : 0u;
            qb[kk][1] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 8 + 2 * t) : 0u;
        }
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, o[DT][4];
    for (int dt = 0; dt < DT; dt++)
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    const uint32_t kc = kb + wi * CK;                                      // this warp's chunk, from its first tile the token sees
    for (uint32_t k0 = max(kc, lo / KT * KT); k0 < kc + CK && k0 <= pos; k0 += KT)
    {
        __syncwarp();
        for (int e = lane; e < KT * (D / 8); e += 32)
        {
            const int r = e / (D / 8), c = (e % (D / 8)) * 8;
            const uint32_t key = k0 + r;
            const bool ok = key <= pos && key >= lo;
            const uint64_t at = ok ? kv_at(p, slot, key) : 0;
            cp_async16(Ks + r * LD + c, kbase + at + c * 2, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncwarp();
        // S^T: lane holds keys g, g + 8 of each 16 (tt) x heads 2t, 2t + 1
        float s[2][4];
        for (int tt = 0; tt < 2; tt++)
        {
            s[tt][0] = s[tt][1] = s[tt][2] = s[tt][3] = 0.f;
            for (int kk = 0; kk < DT; kk++)
            {
                uint32_t a[4];
                ldsm_x4(Ks + (tt * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8, a);
                const uint32_t b[2] = {qb[kk][0], qb[kk][1]};
                mma_f16(s[tt], a, b);
            }
        }
        // the values over the keys' tile (their load runs beside the softmax arithmetic)
        __syncwarp();
        for (int e = lane; e < KT * (D / 8); e += 32)
        {
            const int r = e / (D / 8), c = (e % (D / 8)) * 8;
            const uint32_t key = k0 + r;
            const bool ok = key <= pos && key >= lo;
            const uint64_t at = ok ? kv_at(p, slot, key) : 0;
            cp_async16(Vs + r * LD + c, vbase + at + c * 2, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        float mx[2] = {-INFINITY, -INFINITY};
        for (int tt = 0; tt < 2; tt++)
            for (int e = 0; e < 4; e++)
            {
                const uint32_t key = k0 + tt * 16 + g + 8 * (e >> 1);
                float v = __fmul_rn(s[tt][e], ls2);
                if (key > pos || key < lo)
                    v = -INFINITY;
                s[tt][e] = v;
                mx[e & 1] = fmaxf(mx[e & 1], v);
            }
        float corr[2], rs[2];
        for (int h = 0; h < 2; h++)
        {
            for (int x = 4; x < 32; x <<= 1)
                mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], x));
            const float mn = fmaxf(m[h], mx[h]);
            corr[h] = mn == -INFINITY ? 1.f : exp2f(__fsub_rn(m[h], mn));
            m[h] = mn;
        }
        for (int tt = 0; tt < 2; tt++)
            for (int e = 0; e < 4; e++)
            {
                const int h = e & 1;
                const float pv = m[h] == -INFINITY ? 0.f : exp2f(__fsub_rn(s[tt][e], m[h]));
                s[tt][e] = pv;
                ps[(tt * 16 + g + 8 * (e >> 1)) * 8 + 2 * t + h] = pv;
            }
        // the row sum in split_partial's order: lane g = 2u adds its keys and lane g + 1's alternately (keys 2u, 2u + 1,
        // 2u + 8, ...), then (P0 + P1) + (P2 + P3) over u, read back from lane g = 0
        for (int h = 0; h < 2; h++)
        {
            const float a4[4] = {s[0][h], s[0][2 + h], s[1][h], s[1][2 + h]};
            float b4[4];
            for (int i = 0; i < 4; i++)
                b4[i] = __shfl_xor_sync(0xffffffffu, a4[i], 4);
            float P = a4[0];
            P = __fadd_rn(P, b4[0]);
            for (int i = 1; i < 4; i++)
                P = __fadd_rn(__fadd_rn(P, a4[i]), b4[i]);
            P = __fadd_rn(P, __shfl_xor_sync(0xffffffffu, P, 8));
            P = __fadd_rn(P, __shfl_xor_sync(0xffffffffu, P, 16));
            rs[h] = __shfl_sync(0xffffffffu, P, t);
            l[h] = __fadd_rn(__fmul_rn(l[h], corr[h]), rs[h]);
        }
        for (int dt = 0; dt < DT; dt++)
            for (int e = 0; e < 4; e++)
                o[dt][e] = __fmul_rn(o[dt][e], corr[e & 1]);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncwarp();
        // O^T += V^T P^T, keys 0..15 then 16..31 (split_partial's order)
        for (int ks = 0; ks < 2; ks++)
        {
            const int kr = ks * 16 + 2 * t;
            const uint32_t b[2] = {pack_h2(ps[kr * 8 + g], ps[(kr + 1) * 8 + g]), pack_h2(ps[(kr + 8) * 8 + g], ps[(kr + 9) * 8 + g])};
            for (int dt = 0; dt < DT; dt++)
            {
                uint32_t a[4];
                const int j = lane >> 3, i = lane & 7;
                ldsm_x4_t(Vs + (ks * 16 + ((j & 2) ? 8 : 0) + i) * LD + dt * 16 + (j & 1) * 8, a);
                mma_f16(o[dt], a, b);
            }
        }
    }
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();                                                       // tiles done: the record area reuses them
    float * my = wst + QML_CAST(size_t, wi) * 8 * (D + 2);
    if (lane < 4)
        for (int h = 0; h < 2; h++)
            my[(2 * t + h) * (D + 2)] = m[h], my[(2 * t + h) * (D + 2) + 1] = l[h];
    for (int dt = 0; dt < DT; dt++)
        for (int e = 0; e < 4; e++)
            my[(2 * t + (e & 1)) * (D + 2) + 2 + dt * 16 + g + 8 * (e >> 1)] = o[dt][e];
    __syncthreads();
    // the chunks the token sees (w0 .. nw - 1) merged in order: factors per (head, chunk), then every value
    __shared__ float fa[8][4], fb[8][4];
    const uint32_t nw = min(4u, (pos - kb) / CK + 1), w0 = lo > kb ? (lo - kb) / CK : 0;
    float * rec = ws + (((QML_CAST(uint64_t, sq) * p.HKV + kvh) * n_split + z) * 16) * (D + 2);
    if (tid < QML_CAST(int, G))
    {
        float M = wst[(QML_CAST(size_t, w0) * 8 + tid) * (D + 2)], L = wst[(QML_CAST(size_t, w0) * 8 + tid) * (D + 2) + 1];
        for (uint32_t w = w0 + 1; w < nw; w++)
        {
            const float * r = wst + (QML_CAST(size_t, w) * 8 + tid) * (D + 2);
            float ca, cb;
            const float mn = merge_scale(M, r[0], ca, cb);
            L = merge1(L, r[1], ca, cb);
            M = mn;
            fa[tid][w] = ca, fb[tid][w] = cb;
        }
        rec[QML_CAST(size_t, tid) * (D + 2)] = M, rec[QML_CAST(size_t, tid) * (D + 2) + 1] = L;
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < G * D; idx += 128)
    {
        const uint32_t h = idx / D, d = idx % D;
        float A = wst[(QML_CAST(size_t, w0) * 8 + h) * (D + 2) + 2 + d];
        for (uint32_t w = w0 + 1; w < nw; w++)
            A = merge1(A, wst[(QML_CAST(size_t, w) * 8 + h) * (D + 2) + 2 + d], fa[h][w], fb[h][w]);
        rec[QML_CAST(size_t, h) * (D + 2) + 2 + d] = A;
    }
}

//------------------------------------------------------------
//Func : swapw_k
//decode split block in the split-wide definition (sm100_attn): block = (one-token
//sequence, KV head, split), the keys on the mma's 16-row axis and the G (<= 8) query heads on its 8-column axis. Warp w
//computes S of keys kb + 64 w .. (scaled to log2 units, masked past the token) into shared memory and its maximum per head
//(the split's maximum: of the 4 warps' after one barrier), p = exp2(s - m) once (f16 for the MMA), the row sum per 32-key group as four partial sums (keys k mod
//4, each in key order) added (s0 + s1) + (s2 + s3), the groups in order; then P V as one chain over the split's keys in
//16-key steps, each warp its own output dims, the values in 64-key quarters through two slots (the next one loading while
//one is worked on). The split's (m, l, acc) goes where swap_k writes it, for combine_k
//  in: p — call; tab — one-token sequences (device positions); ls2; n_split; ws
// out: none
//------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(128) swapw_k(const qml_attention_t p, const atab_t tab, float ls2, uint32_t n_split, float * ws)
{
    constexpr int LD = D + 8, DT = D / 16, DTW = DT / 4;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.y, sq = blockIdx.x, z = blockIdx.z;
    const uint32_t pos = pos0_of(tab, sq), kb = z * SPLIT;
    if (kb > pos)
        return;                                                            // the token sees no key of this split
    QML_ATTENTION_STAMP(0);
    qml_tensor_griddep_wait();
    QML_ATTENTION_STAMP(1);
    const uint32_t nk = min(QML_CAST(uint32_t, SPLIT), (pos - kb) / KT * KT + KT);  // keys run: a multiple of 32
    __half * Kw = QML_PTR_CAST(__half *, smem) + QML_CAST(size_t, wi) * KT * LD;                 // per warp [KT][LD] keys (S)
    __half * Vs = QML_PTR_CAST(__half *, smem);                                         // then [128][LD] values (P V, half a split at a time)
    float * sS = QML_PTR_CAST(float *, QML_PTR_CAST(__half *, smem) + QML_CAST(size_t, 4) * KT * LD);       // [SPLIT][8] scores
    __half * sP = QML_PTR_CAST(__half *, sS);                                         // [SPLIT][8][2] p (f16) in its score's place, first half
    float * gs = sS + SPLIT * 8;                                                      // [8 groups][8 heads] group sums
    float * sM = gs + 64;                                                  // [4 warps][8] partial maxima
    const uint64_t slot = slot_of(tab, sq);
    const char * kbase = QML_PTR_CAST(const char *, p.pool) + p.k_off + QML_CAST(uint64_t, kvh) * D * 2;
    const char * vbase = QML_PTR_CAST(const char *, p.v_pool ? p.v_pool : p.pool) + p.v_off + QML_CAST(uint64_t, kvh) * D * 2;
    // the split's 256 keys share one identity block (and no ring here): its rows follow the first key's, so the block table is
    // read once per split instead of once per copy (a load the copy waited on)
    const uint64_t at0 = kv_at(p, slot, kb);
    uint32_t qb[DT][2];
    {
        const __half * qh = QML_PTR_CAST(const __half *, p.q) + (QML_CAST(uint64_t, tab.tok[sq]) * p.HQ + kvh * G + (g < QML_CAST(int, G) ? g : 0)) * D;
        for (int kk = 0; kk < DT; kk++)
        {
            qb[kk][0] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 2 * t) : 0u;
            qb[kk][1] = g < QML_CAST(int, G) ? *QML_PTR_CAST(const uint32_t *, qh + kk * 16 + 8 + 2 * t) : 0u;
        }
    }
    // values of the 64 keys of quarter q into its slot of Vs (q mod 2: rows (k - kb) mod 128 as before; rows past the token
    // zero), one cp.async group per quarter
    auto load_q = [&](uint32_t q) {
        for (int e = tid; e < 64 * (D / 8); e += 128)
        {
            const int r = e / (D / 8), c = (e % (D / 8)) * 8;
            const uint32_t key = kb + q * 64 + r;
            if (key >= kb + nk)
                break;
            const bool ok = key <= pos;
            cp_async16(Vs + ((q & 1) * 64 + r) * LD + c, vbase + (ok ? at0 + QML_CAST(uint64_t, key - kb) * p.bpt : 0) + c * 2, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // S of this warp's keys (tiles of 32), scaled and masked as sm100_attn's scores_of; the warp's maximum per head as it
    // goes (heads 2 t, 2 t + 1 of this lane), so no pass over the scores for the split's maximum
    float wm[2] = { -INFINITY, -INFINITY };
    for (uint32_t k0 = kb + wi * 64; k0 < kb + wi * 64 + 64 && k0 < kb + nk; k0 += KT)
    {
        __syncwarp();
        for (int e = lane; e < KT * (D / 8); e += 32)
        {
            const int r = e / (D / 8), c = (e % (D / 8)) * 8;
            const uint32_t key = k0 + r;
            const bool ok = key <= pos;
            cp_async16(Kw + r * LD + c, kbase + (ok ? at0 + QML_CAST(uint64_t, key - kb) * p.bpt : 0) + c * 2, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncwarp();
        for (int tt = 0; tt < 2; tt++)
        {
            float s4[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kk = 0; kk < DT; kk++)
            {
                uint32_t a[4];
                ldsm_x4(Kw + (tt * 16 + (lane & 15)) * LD + kk * 16 + (lane >> 4) * 8, a);
                const uint32_t b[2] = {qb[kk][0], qb[kk][1]};
                mma_f16(s4, a, b);
            }
            for (int e = 0; e < 4; e++)
            {
                const uint32_t key = k0 + tt * 16 + g + 8 * (e >> 1);
                const float v = key > pos ? -INFINITY : __fmul_rn(s4[e], ls2);
                sS[(key - kb) * 8 + 2 * t + (e & 1)] = v;
                wm[e & 1] = fmaxf(wm[e & 1], v);
            }
        }
    }
    // lanes of one t hold the same two heads: their maximum (order does not matter), one per warp into sM
#pragma unroll
    for (int hh = 0; hh < 2; hh++)
    {
        for (int o = 4; o < 32; o <<= 1)
            wm[hh] = fmaxf(wm[hh], __shfl_xor_sync(0xffffffffu, wm[hh], o));
        if (g == 0)
            sM[wi * 8 + 2 * t + hh] = wm[hh];
    }
    QML_ATTENTION_STAMP(2);
    __syncthreads();
    QML_ATTENTION_STAMP(3);
    const uint32_t nq = (nk + 63) / 64;                                    // quarters of the keys run
    load_q(0);                                                             // the first two quarters arrive meanwhile
    if (nq > 1)
        load_q(1);
    // p once (exp2f, equal to ex2.approx.ftz on [-126, 0]) and the group sums in the definition's order: thread = (part j =
    // key mod 4, head, group pair); s_j adds its 8 keys in key order, then (s0 + s1) + (s2 + s3) through the lanes
    {
        const int j = tid & 3, h = (tid >> 2) & 7;
        const float m = fmaxf(fmaxf(sM[h], sM[8 + h]), fmaxf(sM[16 + h], sM[24 + h]));
        for (int gi = tid >> 5; gi < 8; gi += 4)
        {
            if (QML_CAST(uint32_t, gi) * 32 >= nk)
                break;
            // ex2.approx.ftz for the 8 values (exp2f's value on [-126, 0] and at -inf) unless one may fall below -126 (exp2f's
            // denormals): then exp2f there, as before; one branch per group instead of one per value
            float x[8];
            bool den = false;
            for (int k = 0; k < 8; k++)
            {
                x[k] = sS[(gi * 32 + j + 4 * k) * 8 + h];
                den |= m != -INFINITY && x[k] != -INFINITY && __fsub_rn(x[k], m) < -126.f;
            }
            float sj = 0.f;
            for (int k = 0; k < 8; k++)
            {
                float pv = 0.f;
                if (m != -INFINITY)
                {
                    const float d = __fsub_rn(x[k], m);
                    if (!den || d >= -126.f)
                        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv) : "f"(d));
                    else
                        pv = exp2f(d);
                }
                sP[((gi * 32 + j + 4 * k) * 8 + h) * 2] = __float2half_rn(pv);   // (this thread's own scores, read above)
                sj = __fadd_rn(sj, pv);
            }
            const float pair = __fadd_rn(sj, __shfl_xor_sync(0xffffffffu, sj, 1));    // s0 + s1 (lanes j 0, 1), s2 + s3
            const float tot = __fadd_rn(pair, __shfl_xor_sync(0xffffffffu, pair, 2));
            if (j == 0)
                gs[gi * 8 + h] = tot;
        }
    }
    __syncthreads();
    QML_ATTENTION_STAMP(4);
    // P V: one chain over the keys run in 16-key steps; warp w the output dims of tiles w DTW .. (w + 1) DTW - 1
    float o[DTW][4];
    for (int d = 0; d < DTW; d++)
        o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    for (uint32_t k0 = kb; k0 < kb + nk; k0 += KT)
    {
        if ((k0 - kb) % 64 == 0)
        {
            const uint32_t q = (k0 - kb) / 64;
            if (q >= 1 && q + 1 < nq)
            {
                __syncthreads();                                           // quarter q - 1 is read: quarter q + 1 takes its slot
                load_q(q + 1);
            }
            if (q + 1 < nq)
                asm volatile("cp.async.wait_group 1;\n" ::);              // quarter q has arrived (q + 1 may still be on its way)
            else
                asm volatile("cp.async.wait_all;\n" ::);
            __syncthreads();
        }
        for (int ks = 0; ks < 2; ks++)
        {
            const uint32_t kr = k0 - kb + ks * 16 + 2 * t;
            const __half * pk = sP + (kr * 8 + g) * 2;                     // key kr; a key further: 16 values on
            __half2 h0 = __halves2half2(pk[0], pk[16]), h1 = __halves2half2(pk[8 * 16], pk[9 * 16]);
            const uint32_t b[2] = {*QML_PTR_CAST(uint32_t *, &h0), *QML_PTR_CAST(uint32_t *, &h1)};
            for (int d = 0; d < DTW; d++)
            {
                const int dt = wi * DTW + d;
                uint32_t a[4];
                const int j = lane >> 3, i = lane & 7;
                ldsm_x4_t(Vs + ((k0 - kb) % 128 + ks * 16 + ((j & 2) ? 8 : 0) + i) * LD + dt * 16 + (j & 1) * 8, a);
                mma_f16(o[d], a, b);
            }
        }
    }
    QML_ATTENTION_STAMP(5);
    // the split's record (combine_k's 16-row tile layout)
    float * rec = ws + (((QML_CAST(uint64_t, sq) * p.HKV + kvh) * n_split + z) * 16) * (D + 2);
    if (tid < QML_CAST(int, G))
    {
        float l = 0.f;
        for (uint32_t gi = 0; gi * 32 < nk; gi++)
            l = __fadd_rn(l, gs[gi * 8 + tid]);
        rec[QML_CAST(size_t, tid) * (D + 2)] = fmaxf(fmaxf(sM[tid], sM[8 + tid]), fmaxf(sM[16 + tid], sM[24 + tid])), rec[QML_CAST(size_t, tid) * (D + 2) + 1] = l;
    }
    for (int d = 0; d < DTW; d++)
        for (int e = 0; e < 4; e++)
        {
            const int h = 2 * t + (e & 1);
            if (h < QML_CAST(int, G))
                rec[QML_CAST(size_t, h) * (D + 2) + 2 + (wi * DTW + d) * 16 + g + 8 * (e >> 1)] = o[d][e];
        }
    QML_ATTENTION_STAMP(6);
}

//------------------------------------------------------------
//Func : shape_ok
//  in: p
// out: true for a head width, V width and query heads per KV head the kernels take (MLA: D 576 with V the first 512 of the K
//      row, up to 32 heads per KV head on 32-row tiles; no V buffer of its own, ring or split-wide definition)
//------------------------------------------------------------
bool shape_ok(const qml_attention_t * p)
{
    if (p->HQ == 0 || p->HKV == 0 || p->HQ % p->HKV || p->kv_dtype == QML_DTYPE_I8)   // f16 rows only
        return false;
    if (p->D == 576)
        return p->Dv == 512 && p->HQ / p->HKV <= 32 && !p->v_pool && !p->ring && !p->split_wide;
    return (p->D == 64 || p->D == 128 || p->D == 256 || p->D == 512) && !p->Dv && p->HQ / p->HKV <= 16;
}

//------------------------------------------------------------
//Func : dec_rows
//  in: p (shape_ok)
// out: rows of a decode tile: 32 when the query heads of a KV head are more than 16, else 16
//------------------------------------------------------------
uint32_t dec_rows(const qml_attention_t * p)
{
    return p->HQ / p->HKV > 16 ? 32 : 16;
}

//------------------------------------------------------------
//Func : attn_ok
//  in: p; seqs, n_seqs
// out: true when the call may run
//------------------------------------------------------------
bool attn_ok(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!p || !p->q || !p->pool || !p->out || !seqs || n_seqs == 0 || n_seqs > MAXS || n_seqs > p->n_slots)
        return false;
    if (!shape_ok(p) || (p->ring && (!p->window || p->ring <= p->window)) || (p->blk && (p->ring || !p->blk_per_slot)))
        return false;
    const uint64_t kv = QML_CAST(uint64_t, p->HKV) * p->D * 2;
    if (p->bpt == 0 || p->bpt % 16 || p->k_off % 16 || p->v_off % 16 || p->span < p->bpt || p->k_off + kv > p->bpt || (!p->Dv && p->v_off + kv > p->bpt) ||
        QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes || (QML_PTR_CAST(uintptr_t, p->pool) | QML_PTR_CAST(uintptr_t, p->q) | QML_PTR_CAST(uintptr_t, p->v_pool)) % 16)
        return false;
    const uint64_t rows = p->span / p->bpt;
    std::vector<std::pair<uint64_t, uint64_t>> r(n_seqs);
    std::vector<uint32_t> slots(n_seqs);
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        const uint64_t b = seqs[s].tok_offset, e = b + seqs[s].n_tokens;
        if (seqs[s].n_tokens == 0 || e > p->n_all || seqs[s].slot >= p->n_slots ||
            (p->ring ? QML_CAST(uint64_t, p->ring) > rows || QML_CAST(uint64_t, p->window) + seqs[s].n_tokens > p->ring : QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens > rows))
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
//Func : launch
//64-row tiles of D 256 run 8 warps (2 column groups: the chunk merge's second accumulator stays in registers; B200 prefill
//4K 1.97 ms with 32-row tiles -> 1.67), the others 4 (D 128 with 8 warps repeats QK per column group: 1.19 -> 1.60 ms)
//  in: D, RW templates; in_block; p; tab; ls2; n_split; ws; st
// out: status
//------------------------------------------------------------
//------------------------------------------------------------
//Func : smem_of
//  in: D, DV — head widths of K and V; rw — rows per tile; in_block — the one-block way; ns — K/V tile stages (2 or 1)
// out: fattn_k's dynamic shared memory bytes for that launch
//------------------------------------------------------------
size_t smem_of(uint32_t D, uint32_t DV, uint32_t rw, bool in_block, uint32_t ns = 2)
{
    const size_t base = QML_CAST(size_t, rw + (DV != D ? 1 : 2) * ns * KT) * (D + 8) * 2;
    return in_block ? base + QML_CAST(size_t, rw) * DV * 4 : base;
}

template <int D, int RW, int DV = D, int NS = 2>
qml_tensor_status_t launch(bool in_block, const qml_attention_t * p, const atab_t & tab, float ls2, uint32_t n_split, float * ws, cudaStream_t st)
{
    constexpr int NW = (RW == 64 && D == 256) || (RW == 32 && D == 576) ? 8 : 4;   // D 576 on 32 rows: 4 column groups as on 16
    const size_t base = smem_of(D, DV, RW, false, NS);
    if (in_block)
    {
        const size_t sm = smem_of(D, DV, RW, true, NS);
        if (cudaFuncSetAttribute(fattn_k<D, true, RW, NW, DV, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        qml_tensor_launch(fattn_k<D, true, RW, NW, DV, NS>, dim3(dim3(tab.tile0[tab.n], p->HKV)), dim3(NW * 32), sm, st, *p, tab, ls2, 1, nullptr);
    }
    else
    {
        if (cudaFuncSetAttribute(fattn_k<D, false, RW, NW, DV, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, base)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        qml_tensor_launch(fattn_k<D, false, RW, NW, DV, NS>, dim3(dim3(tab.tile0[tab.n], p->HKV, n_split)), dim3(NW * 32), base, st, *p, tab, ls2, n_split, ws);
        qml_tensor_launch(combine_k<DV, RW>, dim3(QML_CAST(unsigned, QML_CAST(uint64_t, tab.tile0[tab.n]) * RW * p->HKV)), dim3(DV), 0, st, *p, tab, n_split, ws);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : launch_combine
//the combine of one-token rows (16-row tiles), the same bits either way: combinew_k for sequences whose splits all fit its
//two batches in flight (B200, D 256 with the split blocks, one sequence of 760 keys: 15.9 -> 15.3 us), combine_k otherwise (its many blocks read a long row's splits faster). H200 D 128 with the
//split blocks: 32 sequences near position 1,000 27.5 -> 22.3 us, 64 sequences 54.0 -> 39.3; one sequence at 20K would go
//17.7 -> 22.8
//  in: D template; p; tab — one-token sequences; n_split; ws; st
// out: none
//------------------------------------------------------------
template <int D>
void launch_combine(const qml_attention_t * p, const atab_t & tab, uint32_t n_split, const float * ws, cudaStream_t st)
{
    if (n_split <= 2 * (32 / (D / 32)))
        qml_tensor_launch(combinew_k<D, 16>, dim3(tab.n * p->HKV), dim3(256), 0, st, *p, tab, n_split, ws);
    else
        qml_tensor_launch(combine_k<D, 16>, dim3(QML_CAST(unsigned, QML_CAST(uint64_t, tab.n) * 16 * p->HKV)), dim3(D), 0, st, *p, tab, n_split, ws);
}

//------------------------------------------------------------
//Func : launch_swapw
//  in: D template; p; tab — one-token sequences; ls2; n_split; ws; st
// out: status (QML_TENSOR_E_SPACE: the device lacks the shared memory, nothing launched)
//------------------------------------------------------------
template <int D>
qml_tensor_status_t launch_swapw(const qml_attention_t * p, const atab_t & tab, float ls2, uint32_t n_split, float * ws, cudaStream_t st)
{
    // D 256: 76,160 bytes, three blocks an SM (B200; 80,256 bytes with the p of their own: two, and 64 sequences x 2 KV heads x
    // 3 splits ran in two waves)
    const size_t sm = QML_CAST(size_t, 4) * KT * (D + 8) * 2 + QML_CAST(size_t, SPLIT) * 8 * 4 + (64 + 32) * 4;
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (sm > QML_CAST(size_t, optin))
        return QML_TENSOR_E_SPACE;
    if (cudaFuncSetAttribute(swapw_k<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_launch(swapw_k<D>, dim3(tab.n, p->HKV, n_split), dim3(128), sm, st, *p, tab, ls2, n_split, ws);
    launch_combine<D>(p, tab, n_split, ws, st);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : launch_swap
//  in: D template; p; tab — one-token sequences; ls2; n_split; ws; st
// out: status (QML_TENSOR_E_SPACE: the device lacks the shared memory, nothing launched)
//------------------------------------------------------------
template <int D>
qml_tensor_status_t launch_swap(const qml_attention_t * p, const atab_t & tab, float ls2, uint32_t n_split, float * ws, cudaStream_t st)
{
    const size_t sm = QML_CAST(size_t, 4) * KT * (D + 8) * 2 + QML_CAST(size_t, 4) * KT * 8 * 4;   // a tile per warp (keys, then values), P
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (sm + 2 * 8 * 4 * 4 > QML_CAST(size_t, optin))
        return QML_TENSOR_E_SPACE;
    if (cudaFuncSetAttribute(swap_k<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_launch(swap_k<D>, dim3(tab.n, p->HKV, n_split), dim3(128), sm, st, *p, tab, ls2, n_split, ws);
    launch_combine<D>(p, tab, n_split, ws, st);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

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
        tab.tok[s] = seqs[s].tok_offset;
        tab.len[s] = seqs[s].n_tokens;
        tab.slot[s] = seqs[s].slot;
        tab.pos0[s] = seqs[s].pos0;
        tab.tile0[s + 1] = tab.tile0[s] + (seqs[s].n_tokens + tpt - 1) / tpt;
    }
    return tab;
}

//------------------------------------------------------------
//Func : ws_need
//  in: p; seqs, n_seqs; rw — rows per tile
// out: partials bytes for that tile size
//------------------------------------------------------------
size_t ws_need(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, uint32_t rw)
{
    const uint32_t tpt = rw / (p->HQ / p->HKV);
    uint64_t tiles = 0, maxpos = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        tiles += (seqs[s].n_tokens + tpt - 1) / tpt;
        maxpos = std::max<uint64_t>(maxpos, QML_CAST(uint64_t, seqs[s].pos0) + seqs[s].n_tokens - 1);
    }
    return QML_CAST(size_t, tiles * p->HKV * (maxpos / SPLIT + 1) * rw * ((p->Dv ? p->Dv : p->D) + 2) * 4);
}

//------------------------------------------------------------
//Func : run_pieces
//D 512 / 576 where one block does not fit the device's shared memory even with one K / V tile stage and the workspace does
//not hold the whole call's partials (long prefill passes on an RTX 4090): split blocks + combine over pieces of each
//sequence's tokens whose partials fit the workspace, one after the other on the stream; a query's bits do not depend on
//where the pass is cut
//  in: p; seqs, n_seqs; rw — rows per tile; ns — K / V tile stages; ws, ws_bytes; st
// out: QML_TENSOR_OK, QML_TENSOR_E_SPACE (one row tile's partials do not fit), the first failing launch's status
//------------------------------------------------------------
qml_tensor_status_t run_pieces(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, uint32_t rw, uint32_t ns, void * ws,
                               size_t ws_bytes, cudaStream_t st)
{
    const uint32_t tpt = rw / (p->HQ / p->HKV);
    const float ls2 = p->scale * 1.4426950408889634f;
    float * w = QML_PTR_CAST(float *, ws);
    for (uint32_t s = 0; s < n_seqs; s++)
        for (uint32_t i = 0; i < seqs[s].n_tokens;)
        {
            qml_tensor_seq_pos_t e = seqs[s];
            e.tok_offset += i, e.pos0 += i, e.n_tokens -= i;
            while (e.n_tokens > tpt && ws_need(p, &e, 1, rw) > ws_bytes)
                e.n_tokens = std::max(tpt, e.n_tokens / 2 / tpt * tpt);
            if (!ws || ws_need(p, &e, 1, rw) > ws_bytes)
                return QML_TENSOR_E_SPACE;
            const atab_t tab = make_tab(&e, 1, tpt);
            const uint32_t n_split = (e.pos0 + e.n_tokens - 1) / SPLIT + 1;
            const qml_tensor_status_t r =
                p->D == 576 ? (ns == 1 ? (rw == 32 ? launch<576, 32, 512, 1>(false, p, tab, ls2, n_split, w, st) : launch<576, 16, 512, 1>(false, p, tab, ls2, n_split, w, st))
                                       : rw == 32 ? launch<576, 32, 512>(false, p, tab, ls2, n_split, w, st) : launch<576, 16, 512>(false, p, tab, ls2, n_split, w, st))
                            : ns == 1 ? launch<512, 16, 512, 1>(false, p, tab, ls2, n_split, w, st) : launch<512, 16>(false, p, tab, ls2, n_split, w, st);
            if (r != QML_TENSOR_OK)
                return r;
            i += e.n_tokens;
        }
    return QML_TENSOR_OK;
}
}   // namespace

//------------------------------------------------------------
//Func : qml_attention_ws_bytes
//  in: p — call (dims); seqs, n_seqs
// out: workspace bytes for the split-block way of this call (0 when it would not use it)
//------------------------------------------------------------
size_t qml_attention_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    if (!p || !seqs || !n_seqs || !shape_ok(p))
        return 0;
    if (p->D == 576)
        return ws_need(p, seqs, n_seqs, dec_rows(p));
    return std::max({ws_need(p, seqs, n_seqs, 16), ws_need(p, seqs, n_seqs, 32), ws_need(p, seqs, n_seqs, ROWS)});
}

//------------------------------------------------------------
//Func : qml_attention_run
//the split-block way when there are few row blocks for long contexts and the workspace holds the partials (or
//QML_NK_ATTN_WAY=split / block forces one); both ways give the same bits
//  in: p; seqs, n_seqs; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_run(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st)
{
    if (!attn_ok(p, seqs, n_seqs))
        return QML_TENSOR_E_ARG;
    const uint32_t G = p->HQ / p->HKV;
    uint32_t maxpos = 0, maxlen = 0;
    for (uint32_t s = 0; s < n_seqs; s++)
    {
        maxpos = std::max(maxpos, seqs[s].pos0 + seqs[s].n_tokens - 1);
        maxlen = std::max(maxlen, seqs[s].n_tokens);
    }
    // decode-sized calls (every sequence fits one 16-row tile) use 16-row tiles; the bits are the same for every tile size
    const char * rws = qml_env_get(QML_ENV_NK_ATTN_ROWS);
    uint32_t rw = p->D == 576 ? dec_rows(p) : p->D == 512 ? 16 : rws ? (atoi(rws) == 16 ? 16 : atoi(rws) == 32 ? 32 : ROWS) : (maxlen * G <= 16 ? 16 : ROWS);
    atab_t tab = make_tab(seqs, n_seqs, rw / G);
    const uint32_t n_split = maxpos / SPLIT + 1;
    size_t need = ws_need(p, seqs, n_seqs, rw);
    int dev = 0, sms = 0, smem_max = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    // compute capability 8.x, D 128: a short call whose 64-row tiles fill under half the SMs takes 16-row tiles (the same bits;
    // RTX 4090 Muse Glimmer, 16 rows x 16 query heads a KV head: 18 -> 13 us a layer)
    if (!rws && major == 8 && p->D == 128 && rw == ROWS && QML_CAST(uint64_t, tab.tile0[n_seqs]) * p->HKV * 2 < QML_CAST(uint64_t, sms))
    {
        rw = 16;
        tab = make_tab(seqs, n_seqs, rw / G);
        need = ws_need(p, seqs, n_seqs, rw);
    }
    bool split = n_split > 1 && n_split <= SPLIT_MAX && QML_CAST(uint64_t, tab.tile0[n_seqs]) * p->HKV < QML_CAST(uint64_t, sms) && ws && ws_bytes >= need;
    const char * way = qml_env_get(QML_ENV_NK_ATTN_WAY);
    if (way && !strcmp(way, "block"))
        split = false;
    else if (way && !strcmp(way, "split"))
        split = ws && ws_bytes >= need && n_split <= SPLIT_MAX;
    // a device with less shared memory per block (RTX 4090: 99 KB; D 256 in one block needs 117 KB at 32 rows, 167 KB at 64)
    // takes smaller tiles; the bits are the same for every tile size, the way stays as chosen above
    if (p->D == 128 || p->D == 256 || p->D == 64)
    {
        const uint32_t rw0 = rw;
        while (rw > 16 && smem_of(p->D, p->D, rw, !split) > QML_CAST(size_t, smem_max))
            rw /= 2;
        if (rw != rw0)
        {
            tab = make_tab(seqs, n_seqs, rw / G);
            need = ws_need(p, seqs, n_seqs, rw);
            if (split && ws_bytes < need)
                return QML_TENSOR_E_SPACE;
        }
    }
    // D 512 / 576 on such a device (RTX 4090: D 512 needs 178 KB in one block, 146 KB in split blocks; MLA at 32 rows 140 /
    // 110 KB): the split blocks (the one block also holds the running numerators), then one K / V tile stage; the rows per
    // tile stay (MLA past 16 heads per KV head needs 32), the bits are the same either way
    uint32_t ns = 2;
    if (p->D == 512 || p->D == 576)
    {
        if (!split && smem_of(p->D, 512, rw, true) > QML_CAST(size_t, smem_max) && ws && ws_bytes >= need)
            split = true;
        if (smem_of(p->D, 512, rw, !split) > QML_CAST(size_t, smem_max))
            ns = 1;
        if (!split && smem_of(p->D, 512, rw, true, ns) > QML_CAST(size_t, smem_max))
            return run_pieces(p, seqs, n_seqs, rw, ns, ws, ws_bytes, st);
    }
    const float ls2 = p->scale * 1.4426950408889634f;
    float * w = QML_PTR_CAST(float *, ws);
    if (p->D == 576)
        return ns == 1 ? (rw == 32 ? launch<576, 32, 512, 1>(!split, p, tab, ls2, n_split, w, st) : launch<576, 16, 512, 1>(!split, p, tab, ls2, n_split, w, st))
             : rw == 32 ? launch<576, 32, 512>(!split, p, tab, ls2, n_split, w, st) : launch<576, 16, 512>(!split, p, tab, ls2, n_split, w, st);
    if (p->D == 512)
        return ns == 1 ? launch<512, 16, 512, 1>(!split, p, tab, ls2, n_split, w, st) : launch<512, 16>(!split, p, tab, ls2, n_split, w, st);
    if (p->D == 64)
        return rw == 16 ? launch<64, 16>(!split, p, tab, ls2, n_split, w, st)
             : rw == 32 ? launch<64, 32>(!split, p, tab, ls2, n_split, w, st) : launch<64, ROWS>(!split, p, tab, ls2, n_split, w, st);
    if (p->D == 256)
        return rw == 16 ? launch<256, 16>(!split, p, tab, ls2, n_split, w, st)
             : rw == 32 ? launch<256, 32>(!split, p, tab, ls2, n_split, w, st) : launch<256, ROWS>(!split, p, tab, ls2, n_split, w, st);
    return rw == 16 ? launch<128, 16>(!split, p, tab, ls2, n_split, w, st)
         : rw == 32 ? launch<128, 32>(!split, p, tab, ls2, n_split, w, st) : launch<128, ROWS>(!split, p, tab, ls2, n_split, w, st);
}

namespace
{
//------------------------------------------------------------
//Func : mla_chunks
//whether a decode call of MLA rows (D 576) takes a block a chunk of 64 keys, the bits of a block a split: compute capability
//8.0 with few chunks to cover. A split of 256 keys is one block, so a short context left most SMs idle (A100 PCIe,
//GLM-4.7-Flash, one token 8.79 -> 7.80 ms a decode step,
//8 users 353 -> 369 tok/s, the same bits)
//  in: p; n_seqs — one-token sequences; max_rows — KV rows the launch covers
// out: true when it does
//------------------------------------------------------------
bool mla_chunks(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    if (p->D != 576 || p->window || p->ring || p->sinks || p->out_q || max_rows > k_sel_max ||
        QML_CAST(uint64_t, n_seqs) * p->HKV * ((max_rows - 1) / CK + 1) > 512)
        return false;
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return cudaGetLastError(), false;
    return major == 8 && minor == 0;
}

//------------------------------------------------------------
//Func : dev_ws_need
//  in: p; n_seqs; max_rows; unit — keys of a block (CK or SPLIT)
// out: bytes of the blocks' records
//------------------------------------------------------------
size_t dev_ws_need(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows, uint32_t unit)
{
    return QML_CAST(size_t, n_seqs) * p->HKV * ((max_rows - 1) / unit + 1) * dec_rows(p) * ((p->Dv ? p->Dv : p->D) + 2) * 4;
}

//------------------------------------------------------------
//Func : launch_mla_chunks
//  in: RW — rows a tile; p; tab; ls2; n_chunk — chunks a token; recs — workspace; st
// out: status
//------------------------------------------------------------
template <int RW> qml_tensor_status_t launch_mla_chunks(const qml_attention_t * p, const atab_t & tab, float ls2, uint32_t n_chunk, float * recs, cudaStream_t st)
{
    constexpr int NW = RW == 32 ? 8 : 4;
    const size_t sm = smem_of(576, 512, RW, false);
    if (cudaFuncSetAttribute(fattn_k<576, false, RW, NW, 512, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    qml_tensor_launch(fattn_k<576, false, RW, NW, 512, 2, true>, dim3(dim3(tab.n, p->HKV, n_chunk)), dim3(NW * 32), sm, st, *p, tab, ls2, n_chunk, recs);
    qml_tensor_launch(combine_sel_k<512, RW>, dim3(tab.n * RW * p->HKV), dim3(512), 0, st, *p, tab.dev, n_chunk, recs);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

} // namespace

//------------------------------------------------------------
//Func : qml_attention_dev_ws_bytes
//  in: p — call (dims); n_seqs — one-token sequences; max_rows — KV rows a slot can hold
// out: workspace bytes qml_attention_run_dev needs (0: the shape is refused)
//------------------------------------------------------------
size_t qml_attention_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    if (!p || !n_seqs || !max_rows || !shape_ok(p))
        return 0;
    return dev_ws_need(p, n_seqs, max_rows, p->n_sel || mla_chunks(p, n_seqs, max_rows) ? CK : SPLIT);   // a block a chunk
}

//------------------------------------------------------------
//Func : qml_attention_run_dev
//decode attention of n_seqs one-token sequences (token s of the call is sequence s) whose slots and positions are read on
//the device from dev[s][2] = { slot, position }: the launch depends only on n_seqs and max_rows, so one captured CUDA
//graph serves every context below max_rows. Split blocks over every split of max_rows (those past a token's position end
//at once) and the combine; the same bits as qml_attention_run for the same keys. G <= 8 with the shared memory for it: swapped
//split blocks (swap_k); otherwise, or QML_NK_ATTN_DEC=split: fattn_k split blocks
//  in: p — call (p->n_all = n_seqs); n_seqs (<= 128); dev — device [n_seqs][2], checked by the caller (slot < n_slots, one
//      sequence per slot, position < max_rows, KV rows 0 .. position written); max_rows — the rows the launch covers, at
//      most the slots' KV rows; ws, ws_bytes
//      (qml_attention_dev_ws_bytes); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_attention_run_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                cudaStream_t st)
{
    // rows may share a slot at distinct positions (an MTP draft's row after its token's; --draft-model's proposals after it):
    // every row's K and V stored before this reads them
    if (!p || !p->q || !p->pool || !p->out || !dev || !n_seqs || n_seqs > MAXS || p->n_all != n_seqs || !max_rows)
        return QML_TENSOR_E_ARG;
    if (!shape_ok(p) || (p->ring && (!p->window || p->ring <= p->window)) || (p->blk && (p->ring || !p->blk_per_slot)))
        return QML_TENSOR_E_ARG;
    const uint64_t kv = QML_CAST(uint64_t, p->HKV) * p->D * 2;
    if (p->bpt == 0 || p->bpt % 16 || p->k_off % 16 || p->v_off % 16 || p->span < p->bpt || p->k_off + kv > p->bpt || (!p->Dv && p->v_off + kv > p->bpt) ||
        QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes || (QML_PTR_CAST(uintptr_t, p->pool) | QML_PTR_CAST(uintptr_t, p->q) | QML_PTR_CAST(uintptr_t, p->v_pool)) % 16 ||
        (p->ring ? p->ring > p->span / p->bpt : max_rows > p->span / p->bpt))
        return QML_TENSOR_E_ARG;
    const uint32_t n_split = (max_rows - 1) / SPLIT + 1;
    if (!ws || ws_bytes < dev_ws_need(p, n_seqs, max_rows, p->n_sel ? CK : SPLIT))
        return QML_TENSOR_E_SPACE;
    atab_t tab{};
    tab.n = n_seqs;
    for (uint32_t s = 0; s < n_seqs; s++)
        tab.tok[s] = s, tab.len[s] = 1, tab.tile0[s + 1] = s + 1;
    tab.dev = dev;
    const float ls2 = p->scale * 1.4426950408889634f;
    const char * way = qml_env_get(QML_ENV_NK_ATTN_DEC);
    float * recs = QML_PTR_CAST(float *, ws);
    // 16-row tiles with a block a chunk of 64 keys, the same bits as a block a split: chosen KV rows (Mistral 5), their keys through
    // the table (B200, 2,048 of 4,400 rows, one query row: 33.5 -> 7.0 us), and few query rows of a call whose workspace holds the
    // chunks' records
    const uint64_t chunk_recs = QML_CAST(uint64_t, n_seqs) * p->HKV * ((max_rows - 1) / CK + 1);
    if (p->sel || (p->D == 256 && p->HQ / p->HKV > 8 && p->HQ / p->HKV <= 16 && !p->window && !p->ring && !p->sinks && !p->out_q &&
                   max_rows <= k_sel_max && chunk_recs <= 512 && ws_bytes >= chunk_recs * 16 * (256 + 2) * 4 && !(way && !strcmp(way, "split"))))
    {
        if (max_rows > k_sel_max || p->out_q || p->D != 256 || p->HQ / p->HKV <= 8 || p->HQ / p->HKV > 16 || p->window || p->ring || p->sinks || (p->sel && max_rows > p->n_sel))
            return QML_TENSOR_E_ARG;
        const size_t sm = smem_of(256, 256, 16, false, 2);
        if (cudaFuncSetAttribute(fattn_k<256, false, 16, 4, 256, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        const uint32_t n_chunk = (max_rows - 1) / CK + 1;
        qml_tensor_launch(fattn_k<256, false, 16, 4, 256, 2, true>, dim3(dim3(n_seqs, p->HKV, n_chunk)), dim3(128), sm, st, *p, tab, ls2, n_chunk, recs);
        qml_tensor_launch(combine_sel_k<256, 16>, dim3(n_seqs * 16 * p->HKV), dim3(256), 0, st, *p, dev, n_chunk, recs);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (mla_chunks(p, n_seqs, max_rows) && ws_bytes >= dev_ws_need(p, n_seqs, max_rows, CK))
        return dec_rows(p) == 32 ? launch_mla_chunks<32>(p, tab, ls2, (max_rows - 1) / CK + 1, recs, st)
                                 : launch_mla_chunks<16>(p, tab, ls2, (max_rows - 1) / CK + 1, recs, st);
    if (p->D == 576 || p->D == 512)
    {
        // one K / V tile stage where two do not fit the device's shared memory per block (RTX 4090), as qml_attention_run
        int dev_id = 0, smem_max = 0;
        cudaGetDevice(&dev_id);
        cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id);
        const uint32_t rw = p->D == 576 ? dec_rows(p) : 16;
        const bool one = smem_of(p->D, 512, rw, false) > QML_CAST(size_t, smem_max);
        if (p->D == 576)                                                  // MLA: split blocks, 32-row tiles past 16 heads per KV head
            return one ? (rw == 32 ? launch<576, 32, 512, 1>(false, p, tab, ls2, n_split, recs, st) : launch<576, 16, 512, 1>(false, p, tab, ls2, n_split, recs, st))
                       : rw == 32 ? launch<576, 32, 512>(false, p, tab, ls2, n_split, recs, st) : launch<576, 16, 512>(false, p, tab, ls2, n_split, recs, st);
        if (p->split_wide)                                                // split blocks only (swap_k's tiles do not fit)
            return QML_TENSOR_E_ARG;
        return one ? launch<512, 16, 512, 1>(false, p, tab, ls2, n_split, recs, st) : launch<512, 16>(false, p, tab, ls2, n_split, recs, st);
    }
    if (p->split_wide && p->HQ / p->HKV <= 8 && !p->window && !p->ring && p->D >= 64)
    {
        // the split-wide definition (sm100_attn's bits)
        const qml_tensor_status_t r = p->D == 256 ? launch_swapw<256>(p, tab, ls2, n_split, recs, st)
                                : p->D == 64  ? launch_swapw<64>(p, tab, ls2, n_split, recs, st) : launch_swapw<128>(p, tab, ls2, n_split, recs, st);
        if (r != QML_TENSOR_E_SPACE)
            return r;
        return QML_TENSOR_E_ARG;                                               // no other kernel computes this definition
    }
    if (p->HQ / p->HKV <= 8 && !(way && !strcmp(way, "split")))
    {
        const qml_tensor_status_t r = p->D == 256 ? launch_swap<256>(p, tab, ls2, n_split, recs, st)
                                : p->D == 64  ? launch_swap<64>(p, tab, ls2, n_split, recs, st) : launch_swap<128>(p, tab, ls2, n_split, recs, st);
        if (r != QML_TENSOR_E_SPACE)
            return r;                                                      // E_SPACE: not enough shared memory, split blocks
    }
    return p->D == 256 ? launch<256, 16>(false, p, tab, ls2, n_split, recs, st)
         : p->D == 64  ? launch<64, 16>(false, p, tab, ls2, n_split, recs, st) : launch<128, 16>(false, p, tab, ls2, n_split, recs, st);
}
