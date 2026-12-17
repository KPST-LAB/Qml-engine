// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_attn.cu — attention of short passes on B200 tensor cores (tcgen05, Tensor Memory, TMA),
// split-wide definition (qml_device_sm100.h; checked against a double
// reference, for repeat bits and for the same rows inside a larger pass).
//   split_k: CTA = (128 rows = 128 / G tokens x G heads, KV head, split of 256 keys), 6 warps, 2 CTAs per SM. Warp 0
//   lane 0 loads Q and K (TMA), issues S = Q K^T (one MMA chain, N = the split's keys run), loads V into the K buffer once
//   S has read it, and issues P V; warp 1 zero-fills V rows past the tile's last position; warps 2-5 one thread per row:
//   the row's maximum over the split, p = exp2(s - m) once, the row sum, P as f16 into the S columns already read. The
//   split record (m, l, acc) of each row is staged in shared memory and written as 64-row tiles.
//   merge_k: one warp per (row, KV head) merges the records in position order with qml_attention_run's formula.
// The parts every generation shares (tile tables, merge_k, tensor maps, host setup) are in qml_device_attn.cuh.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_attn.cuh"

namespace
{
constexpr int NT = 192;                             // 6 warps: 0 loads + MMA, 1 V zero-fill, 2-5 rows (warp % 4 = lane quarter)
constexpr uint32_t C_S = 0, C_P = 0;                // Tensor Memory: S; P (f16 pairs) over S columns already read; acc at
                                                    // C_O (head width 128: 256 columns, acc over the columns of keys
                                                    // 128 .. 255; 256: 512 columns, acc at 256 .. 511, P at 0 .. 127)


//------------------------------------------------------------
//Func : desc_k / desc_mn / umma_ss / umma_ts / umma_commit
//the 128-byte swizzle descriptors of a K-major operand and of an MN-major operand (64-column blocks lbo bytes apart);
//tcgen05.mma f16 with A in shared memory or in Tensor Memory; tcgen05.commit to an mbarrier
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ uint64_t desc_k(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint64_t desc_mn(const void * p, uint32_t lbo)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (QML_CAST(uint64_t, lbo >> 4) << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void umma_ss(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc)
{
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}" ::"r"(d), "l"(a), "l"(b),
                 "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void umma_ts(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc)
{
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}" ::"r"(d), "r"(a), "l"(b),
                 "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void umma_commit(uint64_t * b)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(b)) : "memory");
}
#define TLD32(r, a)                                                                                                                     \
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22," \
                 "%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"                                                                         \
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),  \
                   "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),    \
                   "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]),    \
                   "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])                                                                   \
                 : "r"(a))
#define TST16(a, r)                                                                                                                     \
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(a), "r"(r[0]), \
                 "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]),     \
                 "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])                                                                         \
                 : "memory")

//------------------------------------------------------------
//Func : ex2_row
//exp2 of one 32-key group of a row: ex2.approx.ftz when every argument of the warp's group is at least -126 (equal to
//exp2f there, checked for every float on B200), exp2f otherwise
//  in: v (in/out) — scores (log2 units; masked = -inf); m — the row's maximum (-inf: nothing seen)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void ex2_row(float v[32], float m)
{
    float t[16];
#pragma unroll
    for (int k = 0; k < 16; k++)
        t[k] = fminf(v[k], v[k + 16]);
#pragma unroll
    for (int w = 8; w > 0; w >>= 1)
#pragma unroll
        for (int k = 0; k < w; k++)
            t[k] = fminf(t[k], t[k + w]);
    const float lo = t[0];
    const bool fast = __all_sync(0xffffffffu, m == -INFINITY || __fsub_rn(lo, m) >= -126.f);
    if (fast)
    {
#pragma unroll
        for (int k = 0; k < 32; k++)
            if (m == -INFINITY)
                v[k] = 0.f;
            else
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(v[k]) : "f"(__fsub_rn(v[k], m)));
    }
    else
#pragma unroll
        for (int k = 0; k < 32; k++)
            v[k] = m == -INFINITY ? 0.f : exp2f(__fsub_rn(v[k], m));
}

//------------------------------------------------------------
//Func : group_sum
//the sum of a 32-key group in the definition's order: four partial sums over the keys k = 0, 1, 2, 3 (mod 4), each in key
//order, then (s0 + s1) + (s2 + s3)
//  in: v — the group's p values
// out: the sum
//------------------------------------------------------------
__device__ __forceinline__ float group_sum(const float v[32])
{
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int k = 0; k < 32; k += 4)
        s0 = __fadd_rn(s0, v[k]), s1 = __fadd_rn(s1, v[k + 1]), s2 = __fadd_rn(s2, v[k + 2]), s3 = __fadd_rn(s3, v[k + 3]);
    return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
}

//------------------------------------------------------------
//Func : scores_of
//one 32-key group already loaded from Tensor Memory: scaled to log2 units, masked only when some row of the warp has keys of
//the group it does not see (rows past the sequence's tokens, rpos < 0, are not written anywhere and take no mask)
//  in: r — raw S; key0; rpos; ls2; v (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void scores_of(const uint32_t r[32], int key0, int rpos, float ls2, float v[32])
{
#pragma unroll
    for (int k = 0; k < 32; k++)
        v[k] = __fmul_rn(__uint_as_float(r[k]), ls2);
    if (!__all_sync(0xffffffffu, rpos < 0 || key0 + 31 <= rpos))
#pragma unroll
        for (int k = 0; k < 32; k++)
            if (key0 + k > rpos)
                v[k] = -INFINITY;
}

//------------------------------------------------------------
//Func : split_k
//one split of one 128-row tile of one KV head: S, the split's softmax, P V; writes the split record of each row
//  in: tq, tk, tv — tensor maps (Q [n_all][HQ][D], K / V [pool rows][HKV][D], boxes of 256 keys); p; tab — 128-row tiles;
//      tab64 — 64-row tiles (the record layout); rows_per_slot; ls2 — score scale times log2 e; n_split; ws; DD — head width
//      (128: 2 CTAs an SM; 256: Q 64 KB + K / V 128 KB, one CTA an SM)
// out: none
//------------------------------------------------------------
template <int DD>
__global__ void __launch_bounds__(NT, DD == 128 ? 2 : 1) split_k(const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tk,
                                                                 const __grid_constant__ CUtensorMap tv, const qml_attention_t p, const atab_t tab,
                                                                 const atab_t tab64, uint32_t rows_per_slot, float ls2, uint32_t n_split, float * ws)
{
    constexpr int D = DD, DH = D / 64;
    constexpr uint32_t C_O = DD == 128 ? 128u : 256u, TC = DD == 128 ? 256u : 512u;
    extern __shared__ uint8_t dsm[];
    __half * sQ = QML_PTR_CAST(__half *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));   // DH x [128][64]
    __half * sK = sQ + DH * TM * 64;                                         // DH x [256][64]: K, then V once S is done
    __half * sV = sK;
    __shared__ __align__(8) uint64_t bar_ld, bar_s, bar_v, bar_vz, bar_p, bar_o;
    __shared__ uint32_t tbase;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.y, z = blockIdx.z;
    const rows_t rw = block_rows(tab, blockIdx.x, G, TM);
    if (z * SPLIT > rw.pos_last)
        return;                                                           // no row of the tile sees a key of this split
    const uint32_t kb = z * SPLIT, ke = min(kb + SPLIT, (rw.pos_last + KT) / KT * KT), nk = ke - kb;   // keys run: a multiple of 32
    if (tid == 0)
    {
        mbar_init(&bar_ld, 1), mbar_init(&bar_s, 1), mbar_init(&bar_v, 1), mbar_init(&bar_vz, 1), mbar_init(&bar_p, 4), mbar_init(&bar_o, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbase)), "r"(TC));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbase;
    // the split's first KV row in the pool: identity blocks through the slot's block table, otherwise the slot's span
    const int row0 = p.blk ? QML_CAST(int, p.blk[QML_CAST(uint64_t, tab.slot[rw.sq]) * p.blk_per_slot + z]) : QML_CAST(int, tab.slot[rw.sq] * rows_per_slot + kb);
    if (tid == 0)
    {
        const int tok0 = QML_CAST(int, tab.tok[rw.sq] + rw.i0);
        mbar_expect(&bar_ld, DH * (TM * 128 + SPLIT * 128));
        for (int h = 0; h < DH; h++)
        {
            tma3d(sQ + h * TM * 64, &tq, h * 64, QML_CAST(int, kvh * G), tok0, &bar_ld);
            tma3d(sK + h * SPLIT * 64, &tk, h * 64, QML_CAST(int, kvh), row0, &bar_ld);
        }
        mbar_wait(&bar_ld, 0);
        // S = Q K^T over the split's keys run: one MMA chain, N = nk
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t idesc = (1u << 4) | ((nk >> 3) << 17) | (QML_CAST(uint32_t, TM >> 4) << 24);
        for (int k = 0; k < D / 16; k++)
            umma_ss(tb + C_S, desc_k(sQ + (k / 4) * TM * 64) + 2 * (k % 4), desc_k(sK + (k / 4) * SPLIT * 64) + 2 * (k % 4), idesc, k != 0);
        umma_commit(&bar_s);
        // V into the K buffer once S has read K
        mbar_wait(&bar_s, 0);
        mbar_expect(&bar_v, DH * SPLIT * 128);
        for (int h = 0; h < DH; h++)
            tma3d(sV + h * SPLIT * 64, &tv, h * 64, QML_CAST(int, kvh), row0, &bar_v);
    }
    const uint32_t zk = rw.pos_last + 1 - kb;
    if (warp == 1)
    {
        // V rows past the tile's last position inside the keys run: zero (P is 0 there; whatever the pool holds must not
        // reach the sum as NaN)
        mbar_wait(&bar_v, 0);
        if (zk < nk)
        {
            for (uint32_t e = lane; e < (nk - zk) * 8 * DH; e += 32)
            {
                const uint32_t h = e / ((nk - zk) * 8), k = zk + (e / 8) % (nk - zk), c = e % 8;
                (QML_PTR_CAST(uint4 *, sV + h * SPLIT * 64 + k * 64))[c] = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncwarp();
        if (lane == 0)
            mbar_arrive(&bar_vz);
    }
    if (warp >= 2)
    {
        const int wq = warp & 3, row = wq * 32 + lane;
        const uint32_t tl = tb + (QML_CAST(uint32_t, wq * 32) << 16), ti = row / G;
        const int rpos = ti < rw.n_tok ? QML_CAST(int, tab.pos0[rw.sq] + rw.i0 + ti) : -1;
        mbar_wait(&bar_s, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // the row's maximum over the split; Tensor Memory loads one group ahead (tcgen05.wait::ld waits for every earlier
        // load, so the next group's load goes out after the wait and runs while this group is worked on)
        const uint32_t ng = nk / 32;
        uint32_t rb[2][32];
        float m = -INFINITY;
        TLD32(rb[0], tl + C_S);
#pragma unroll
        for (uint32_t g = 0; g < 8; g++)
        {
            if (g >= ng)
                break;
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (g + 1 < ng)
                TLD32(rb[(g + 1) & 1], tl + C_S + (g + 1) * 32);
            float v[32];
            scores_of(rb[g & 1], QML_CAST(int, kb + g * 32), rpos, ls2, v);
#pragma unroll
            for (int k = 0; k < 16; k++)
                v[k] = fmaxf(v[k], v[k + 16]);
#pragma unroll
            for (int w = 8; w > 0; w >>= 1)
#pragma unroll
                for (int k = 0; k < w; k++)
                    v[k] = fmaxf(v[k], v[k + w]);
            m = fmaxf(m, v[0]);
        }
        // p once, the sum (group_sum, groups in order), P as f16 pairs at columns 16 g .. 16 g + 15 (S columns of group g / 2
        // <= g, already read by this thread)
        float l = 0.f;
        TLD32(rb[0], tl + C_S);
#pragma unroll
        for (uint32_t g = 0; g < 8; g++)
        {
            if (g >= ng)
                break;
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (g + 1 < ng)
                TLD32(rb[(g + 1) & 1], tl + C_S + (g + 1) * 32);
            float v[32];
            scores_of(rb[g & 1], QML_CAST(int, kb + g * 32), rpos, ls2, v);
            ex2_row(v, m);
            l = __fadd_rn(l, group_sum(v));
            uint32_t pk[16];
#pragma unroll
            for (int k = 0; k < 16; k++)
                pk[k] = pack_h2(v[2 * k], v[2 * k + 1]);
            TST16(tl + C_P + g * 16, pk);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (lane == 0)
            mbar_arrive(&bar_p);
        mbar_wait(&bar_o, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // the split record of this row, staged in shared memory (Q and K / V are free now) as the 64-row tile layout
        // ([row][2 + D] floats), then copied out by every thread in 16-byte pieces
        const bool sees = rpos >= QML_CAST(int, kb);
        float * stage = QML_PTR_CAST(float *, sQ) + QML_CAST(size_t, row) * (D + 2);
        stage[0] = sees ? m : -INFINITY;
        stage[1] = sees ? l : 0.f;
#pragma unroll
        for (int cc = 0; cc < D; cc += 32)
        {
            uint32_t o[32];
            TLD32(o, tl + C_O + cc);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
            for (int j = 0; j < 32; j++)
                stage[2 + cc + j] = sees ? __uint_as_float(o[j]) : 0.f;
        }
    }
    else if (tid == 0)
    {
        // P V over the keys run: K = nk in 16-key steps (P after S was read; V MN-major as stored)
        const uint32_t idesc_o = (1u << 4) | (1u << 16) | (QML_CAST(uint32_t, D >> 3) << 17) | (QML_CAST(uint32_t, TM >> 4) << 24);
        mbar_wait(&bar_p, 0);
        mbar_wait(&bar_vz, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (uint32_t k = 0; k < nk / 16; k++)
            umma_ts(tb + C_O, tb + C_P + k * 8, desc_mn(sV + k * 16 * 64, SPLIT * 128), idesc_o, k != 0);
        umma_commit(&bar_o);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    const uint32_t tpt64 = 64 / G;
    for (uint32_t half = 0; half < 2; half++)
        if (half * tpt64 < rw.n_tok)
        {
            const uint64_t bt = tab64.tile0[rw.sq] + rw.i0 / tpt64 + half;
            float4 * dst = QML_PTR_CAST(float4 *, ws + ((QML_CAST(uint64_t, bt) * p.HKV + kvh) * n_split + z) * 64 * (D + 2));
            const float4 * src = QML_PTR_CAST(const float4 *, QML_PTR_CAST(const float *, sQ) + QML_CAST(size_t, half) * 64 * (D + 2));
            for (uint32_t i = tid; i < 64 * (D + 2) / 4; i += NT)
                dst[i] = src[i];
        }
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(TC));
}

//------------------------------------------------------------
//Func : flash256_k
//head width 256 with sums in any order (qml_attention_t.any_order): one 128-row tile of one KV head walks all its splits of
//256 keys in one CTA, the running maximum and sum per row as an online softmax (the acc in Tensor Memory scaled by
//exp2(m_old - m_new) before each split's P V adds), and writes the output rows at the end: no split records and no merge
//(split_k's records were 258 MB a 7,800-token pass at head width 256). Warp 0 lane 0 loads (TMA) and issues the MMAs, warp
//1 zero-fills V rows past the tile's last position, warps 2-5 one thread per row. Tensor Memory 512 columns: S at 0 .. 255
//(P over its first 128), acc at 256 .. 511
//  in: tq, tk, tv — tensor maps as split_k's (D 256); p; tab — 128-row tiles; rows_per_slot; ls2 — score scale times log2 e
// out: none (the output rows)
//------------------------------------------------------------
__global__ void __launch_bounds__(NT, 1) flash256_k(const __grid_constant__ CUtensorMap tq, const __grid_constant__ CUtensorMap tk,
                                                    const __grid_constant__ CUtensorMap tv, const qml_attention_t p, const atab_t tab,
                                                    uint32_t rows_per_slot, float ls2)
{
    constexpr int D = 256, DH = D / 64;
    constexpr uint32_t C_O = 256, TC = 512;
    extern __shared__ uint8_t dsm[];
    __half * sQ = QML_PTR_CAST(__half *, dsm + ((1024u - (sa(dsm) & 1023u)) & 1023u));   // DH x [128][64]
    __half * sK = sQ + DH * TM * 64;                                         // DH x [256][64]: K, then V once S is done
    __half * sV = sK;
    __shared__ __align__(8) uint64_t bar_ld, bar_s, bar_v, bar_vz, bar_p, bar_o;
    __shared__ uint32_t tbase;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t G = p.HQ / p.HKV, kvh = blockIdx.y;
    const rows_t rw = block_rows(tab, blockIdx.x, G, TM);
    const uint32_t nz = rw.pos_last / SPLIT + 1;
    if (tid == 0)
    {
        mbar_init(&bar_ld, 1), mbar_init(&bar_s, 1), mbar_init(&bar_v, 1), mbar_init(&bar_vz, 1), mbar_init(&bar_p, 4), mbar_init(&bar_o, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbase)), "r"(TC));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbase;
    auto keys_of = [&](uint32_t z, uint32_t & kb, uint32_t & nk) {
        kb = z * SPLIT;
        nk = min(kb + SPLIT, (rw.pos_last + KT) / KT * KT) - kb;      // keys run: a multiple of 32
    };
    auto row_of = [&](uint32_t z) {
        return p.blk ? QML_CAST(int, p.blk[QML_CAST(uint64_t, tab.slot[rw.sq]) * p.blk_per_slot + z]) : QML_CAST(int, tab.slot[rw.sq] * rows_per_slot + z * SPLIT);
    };
    if (warp == 0)
    {
        if (lane == 0)
        {
            const int tok0 = QML_CAST(int, tab.tok[rw.sq] + rw.i0);
            const uint32_t idesc_o = (1u << 4) | (1u << 16) | (QML_CAST(uint32_t, D >> 3) << 17) | (QML_CAST(uint32_t, TM >> 4) << 24);
            for (uint32_t z = 0; z < nz; z++)
            {
                uint32_t kb, nk;
                keys_of(z, kb, nk);
                const int row0 = row_of(z);
                if (z)
                    mbar_wait(&bar_o, (z - 1) & 1);                  // the last P V read V: the buffer takes K again
                mbar_expect(&bar_ld, DH * ((z ? 0 : TM * 128) + SPLIT * 128));
                for (int h = 0; h < DH; h++)
                {
                    if (!z)
                        tma3d(sQ + h * TM * 64, &tq, h * 64, QML_CAST(int, kvh * G), tok0, &bar_ld);
                    tma3d(sK + h * SPLIT * 64, &tk, h * 64, QML_CAST(int, kvh), row0, &bar_ld);
                }
                mbar_wait(&bar_ld, z & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const uint32_t idesc = (1u << 4) | ((nk >> 3) << 17) | (QML_CAST(uint32_t, TM >> 4) << 24);
                for (int k = 0; k < D / 16; k++)
                    umma_ss(tb + C_S, desc_k(sQ + (k / 4) * TM * 64) + 2 * (k % 4), desc_k(sK + (k / 4) * SPLIT * 64) + 2 * (k % 4), idesc, k != 0);
                umma_commit(&bar_s);
                mbar_wait(&bar_s, z & 1);                            // S has read K: V into the buffer
                mbar_expect(&bar_v, DH * SPLIT * 128);
                for (int h = 0; h < DH; h++)
                    tma3d(sV + h * SPLIT * 64, &tv, h * 64, QML_CAST(int, kvh), row0, &bar_v);
                mbar_wait(&bar_p, z & 1);
                mbar_wait(&bar_vz, z & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                for (uint32_t k = 0; k < nk / 16; k++)
                    umma_ts(tb + C_O, tb + C_P + k * 8, desc_mn(sV + k * 16 * 64, SPLIT * 128), idesc_o, (z | k) != 0);
                umma_commit(&bar_o);
            }
        }
    }
    else if (warp == 1)
    {
        for (uint32_t z = 0; z < nz; z++)
        {
            uint32_t kb, nk;
            keys_of(z, kb, nk);
            const uint32_t zk = rw.pos_last + 1 - kb;
            mbar_wait(&bar_v, z & 1);
            if (zk < nk)
            {
                for (uint32_t e = lane; e < (nk - zk) * 8 * DH; e += 32)
                {
                    const uint32_t h = e / ((nk - zk) * 8), k = zk + (e / 8) % (nk - zk), c = e % 8;
                    (QML_PTR_CAST(uint4 *, sV + h * SPLIT * 64 + k * 64))[c] = make_uint4(0, 0, 0, 0);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
            __syncwarp();
            if (lane == 0)
                mbar_arrive(&bar_vz);
        }
    }
    float l_run = 0.f;
    const int wq = warp & 3, row = wq * 32 + lane;
    const uint32_t ti = QML_CAST(uint32_t, row) / G;
    if (warp >= 2)
    {
        const uint32_t tl = tb + (QML_CAST(uint32_t, wq * 32) << 16);
        const int rpos = ti < rw.n_tok ? QML_CAST(int, tab.pos0[rw.sq] + rw.i0 + ti) : -1;
        float m_run = -INFINITY;
        for (uint32_t z = 0; z < nz; z++)
        {
            uint32_t kb, nk;
            keys_of(z, kb, nk);
            const uint32_t ng = nk / 32;
            mbar_wait(&bar_s, z & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            uint32_t rb[2][32];
            float m = m_run;
            TLD32(rb[0], tl + C_S);
#pragma unroll
            for (uint32_t g = 0; g < 8; g++)
            {
                if (g >= ng)
                    break;
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (g + 1 < ng)
                    TLD32(rb[(g + 1) & 1], tl + C_S + (g + 1) * 32);
                float v[32];
                scores_of(rb[g & 1], QML_CAST(int, kb + g * 32), rpos, ls2, v);
#pragma unroll
                for (int k = 0; k < 16; k++)
                    v[k] = fmaxf(v[k], v[k + 16]);
#pragma unroll
                for (int w = 8; w > 0; w >>= 1)
#pragma unroll
                    for (int k = 0; k < w; k++)
                        v[k] = fmaxf(v[k], v[k + w]);
                m = fmaxf(m, v[0]);
            }
            float l = 0.f;
            TLD32(rb[0], tl + C_S);
#pragma unroll
            for (uint32_t g = 0; g < 8; g++)
            {
                if (g >= ng)
                    break;
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (g + 1 < ng)
                    TLD32(rb[(g + 1) & 1], tl + C_S + (g + 1) * 32);
                float v[32];
                scores_of(rb[g & 1], QML_CAST(int, kb + g * 32), rpos, ls2, v);
                ex2_row(v, m);
                l = __fadd_rn(l, group_sum(v));
                uint32_t pk[16];
#pragma unroll
                for (int k = 0; k < 16; k++)
                    pk[k] = pack_h2(v[2 * k], v[2 * k + 1]);
                TST16(tl + C_P + g * 16, pk);
            }
            // the acc so far to the new maximum (after the last P V added to it)
            const float f = m_run == -INFINITY ? 0.f : exp2f(__fsub_rn(m_run, m));
            l_run = __fadd_rn(__fmul_rn(l_run, f), l);
            if (z)
            {
                mbar_wait(&bar_o, (z - 1) & 1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
                for (int cc = 0; cc < D; cc += 32)
                {
                    uint32_t o[32];
                    TLD32(o, tl + C_O + cc);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    uint32_t a[16], b[16];
#pragma unroll
                    for (int j = 0; j < 16; j++)
                        a[j] = __float_as_uint(__fmul_rn(__uint_as_float(o[j]), f)), b[j] = __float_as_uint(__fmul_rn(__uint_as_float(o[16 + j]), f));
                    TST16(tl + C_O + cc, a);
                    TST16(tl + C_O + cc + 16, b);
                }
            }
            m_run = m;
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (lane == 0)
                mbar_arrive(&bar_p);
        }
        // the output row: acc / l, staged in shared memory (Q and K / V are free once the last P V is done)
        mbar_wait(&bar_o, (nz - 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const float inv = __frcp_rn(l_run);
        float * stage = QML_PTR_CAST(float *, sQ) + QML_CAST(size_t, row) * D;
#pragma unroll
        for (int cc = 0; cc < D; cc += 32)
        {
            uint32_t o[32];
            TLD32(o, tl + C_O + cc);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
            for (int j = 0; j < 32; j++)
                stage[cc + j] = __fmul_rn(__uint_as_float(o[j]), inv);
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    // the rows of the tile's tokens, 4 values a thread along a row (the output gate where p.gate)
    for (uint32_t i = tid; i < TM * (D / 4); i += NT)
    {
        const uint32_t r = i / (D / 4), c4 = (i % (D / 4)) * 4, t = r / G;
        if (t >= rw.n_tok)
            continue;
        const float * rs = QML_PTR_CAST(const float *, sQ) + QML_CAST(size_t, r) * D + c4;
        const uint64_t at = ((QML_CAST(uint64_t, tab.tok[rw.sq]) + rw.i0 + t) * p.HQ + kvh * G + r % G) * D + c4;
        float v[4] = { rs[0], rs[1], rs[2], rs[3] };
        if (p.gate)
#pragma unroll
            for (int j = 0; j < 4; j++)
                v[j] = __fmul_rn(v[j], __frcp_rn(__fadd_rn(1.f, expf(-__half2float((QML_PTR_CAST(const __half *, p.gate))[at + j])))));
        if (p.out_f32)
            *QML_PTR_CAST(float4 *, QML_PTR_CAST(float *, p.out) + at) = make_float4(v[0], v[1], v[2], v[3]);
        else
        {
            const __nv_bfloat162 a0 = __floats2bfloat162_rn(v[0], v[1]), a1 = __floats2bfloat162_rn(v[2], v[3]);
            uint2 w;
            w.x = *QML_PTR_CAST(const uint32_t *, &a0), w.y = *QML_PTR_CAST(const uint32_t *, &a1);
            *QML_PTR_CAST(uint2 *, QML_PTR_CAST(__nv_bfloat16 *, p.out) + at) = w;
        }
    }
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(TC));
}

//------------------------------------------------------------
//Func : device_ok
// out: the current device is compute capability 10.0 (the sm_100a code of this file)
//------------------------------------------------------------
bool device_ok()
{
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    return ma == 10 && mi == 0;
}

} // namespace

//------------------------------------------------------------
//Func : sm100_attn_supported
//  in: p
// out: 1 / 0
//------------------------------------------------------------
int sm100_attn_supported(const qml_attention_t * p)
{
    static const bool dev = device_ok();
    // head width 256 (Qwen4's attention layers) where the sums may take another order than qml_attention_run's: batch-invariant
    // on keeps its replies
    return dev && attn_shape_ok(p, p && p->any_order) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm100_attn_ws_bytes
//  in: p; seqs, n_seqs
// out: bytes
//------------------------------------------------------------
size_t sm100_attn_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs)
{
    return attn_ws_bytes(p, seqs, n_seqs);
}

//------------------------------------------------------------
//Func : sm100_attn
//  in: p; seqs, n_seqs; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_attn(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st)
{
    if (!sm100_attn_supported(p))
        return QML_TENSOR_E_ARG;
    attn_launch_t a;
    const bool fl = p->D == 256 && p->any_order;               // flash256_k: no records (any order)
    qml_tensor_status_t r = attn_setup(p, seqs, n_seqs, ws, ws_bytes, fl ? 0 : sm100_attn_ws_bytes(p, seqs, n_seqs), &a);
    if (r != QML_TENSOR_OK)
        return r;
    if (fl)
    {
        constexpr int fsm = 4 * (TM + SPLIT) * 128 + 1024;
        const bool fattr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(flash256_k, cudaFuncAttributeMaxDynamicSharedMemorySize, fsm) == cudaSuccess; });
        if (!fattr)
            return QML_TENSOR_E_CUDA;
        flash256_k<<<dim3(a.tab.tile0[n_seqs], p->HKV), NT, fsm, st>>>(a.tq, a.tk, a.tv, *p, a.tab, a.rows_per_slot, p->scale * 1.4426950408889634f);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    constexpr int smem = (D / 64) * (TM + SPLIT) * 128 + 1024, smem2 = (256 / 64) * (TM + SPLIT) * 128 + 1024;
    const bool attr = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(split_k<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
                             cudaFuncSetAttribute(split_k<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem2) == cudaSuccess; });
    if (!attr)
        return QML_TENSOR_E_CUDA;
    if (p->D == 256)
        split_k<256><<<dim3(a.tab.tile0[n_seqs], p->HKV, a.n_split), NT, smem2, st>>>(a.tq, a.tk, a.tv, *p, a.tab, a.tab64, a.rows_per_slot,
                                                                                    p->scale * 1.4426950408889634f, a.n_split, QML_PTR_CAST(float *, ws));
    else
        split_k<D><<<dim3(a.tab.tile0[n_seqs], p->HKV, a.n_split), NT, smem, st>>>(a.tq, a.tk, a.tv, *p, a.tab, a.tab64, a.rows_per_slot,
                                                                                  p->scale * 1.4426950408889634f, a.n_split, QML_PTR_CAST(float *, ws));
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return attn_merge(p, a, ws, st);
}

//------------------------------------------------------------
//Func : sm100_attn_dev_supported
//the decode steps range_k takes on this device (range_ok: f16 rows only, no int8 codes)
//  in: p; n_seqs; max_rows
// out: 1 / 0
//------------------------------------------------------------
int sm100_attn_dev_supported(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    static const bool dev = device_ok();
    return dev && p && p->kv_dtype != QML_DTYPE_I8 && range_ok(p, n_seqs, max_rows) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm100_attn_dev_ws_bytes
//  in: p; n_seqs; max_rows
// out: bytes (range_ws)
//------------------------------------------------------------
size_t sm100_attn_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows)
{
    QML_CAST(void, max_rows);
    return range_ws(p, n_seqs);
}

//------------------------------------------------------------
//Func : sm100_attn_dev
//  in: p; n_seqs; dev; max_rows; ws, ws_bytes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_attn_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                   cudaStream_t st)
{
    if (!dev || !sm100_attn_dev_supported(p, n_seqs, max_rows) || !p->q || !p->pool || p->n_all != n_seqs)
        return QML_TENSOR_E_ARG;
    const uint64_t kv = QML_CAST(uint64_t, p->HKV) * p->D * 2;
    if (p->k_off + kv > p->bpt || p->v_off + kv > p->bpt || QML_CAST(uint64_t, p->n_slots) * p->span > p->pool_bytes)
        return QML_TENSOR_E_ARG;
    if (!ws || ws_bytes < sm100_attn_dev_ws_bytes(p, n_seqs, max_rows))
        return QML_TENSOR_E_SPACE;
    const uint64_t prow = p->blk ? p->pool_bytes / p->bpt : QML_CAST(uint64_t, p->n_slots) * (p->span / p->bpt);
    return range_run(p, n_seqs, dev, ws, prow, st);
}
