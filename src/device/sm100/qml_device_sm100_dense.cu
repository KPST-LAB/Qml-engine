// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_dense.cu — the B200 module's dense product of a decode step's few token rows (the device
// set's dense entries; arguments as qml_tensor_dense_call_t): bf16 weight, bf16 token rows, fp32 results. The H200 module's
// layout (device/qml_device_sm90_dense.cu, after the reference engine's 32-row GEMM) on tcgen05: a CTA takes 128
// weight rows (the MMA's M, Tensor Memory lanes) and all token rows (16 or 32, the MMA's N), K in steps of 64 through a
// TMA pipeline of k_stages stages (weight box 64 x 128, token box 64 x NT, 128-byte swizzle). Warp 4 the copies (the first
// stages' weight tiles before the wait for the previous kernel: nothing in the step writes the weights), warp 0 lane 0 the
// MMAs, warps 0 - 3 the epilogue (thread = weight row: its NT sums from Tensor Memory into out[token][row]). A weight of few
// row blocks splits K over split CTAs: an adding call with fp32 atomic adds into the output (sums in any order: the decode
// step's batch-invariance-off mode only), a storing call over the CTAs of a cluster, which sum their parts in rank order
// through distributed shared memory (no zeroed output before it: the PDL chain stays whole). A storing call is taken where
// it was faster than the tensor library's GEMM alone (k_store_rows, k_store_tokens). Two storing calls on the same token rows
// run as one launch (sm100_dense_set: the row blocks of the second weight follow the first's; each CTA reads its own weight's
// map and writes its own call's output), so the second product does not run beside the kernels after the first.
// A call of fixed_order 1 (batch_invariant 1) is taken at 1 .. k_fixed_tokens token rows (past k_one_tokens in tiles of 128 rows): each output is the MMA's sum over its CTA's
// K part, the parts added in rank order over a cluster (an adding call too), their number from the weight's shape alone. In a set
// whose CTAs take all of K, a CTA keeps its weight's parts as that many accumulators and adds them in the same order. So a row's
// bits depend neither on the rows beside it, nor on their number, nor on the launch form.
#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm100/qml_device_sm100.h"
#include "device/common/qml_device_moe.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

namespace
{
template <int NT> constexpr int k_stages = NT > 32 ? 6 : 8;   // dense_k: pipeline stages (16 KB + NT x 128 bytes each; 64 rows: 4 / 6 / 8 stages
                                                              // 14.4 / 12.8 / 13.0 us, B200 12,288 x 2,048)
// stages of a call in clusters of k_split_max CTAs: two CTAs fit an SM, so 16 clusters are resident at once (with 8 stages part of them
// waited for the others: B200 2,048 x 4,096 adding at 1 / 32 / 64 rows 10.4 / 13.5 / 16.4 -> 6.4 / 8.0 / 10.3 us)
constexpr int k_few_stages = 4;
constexpr uint32_t k_fixed_tokens = 4096;  // sm100_dense_supported: most token rows of a fixed_order call (a prompt pass's round)
constexpr uint32_t k_one_tokens = 64;    // above this many token rows a fixed_order call takes tiles of k_tile_tokens rows (grid z), in
constexpr uint32_t k_tile_tokens = 128;  //   k_tile_stages stages of 32 KB (two CTAs an SM)
constexpr int k_tile_stages = 3;
constexpr uint32_t k_rows = 128;        // dense_k: weight rows a CTA (the MMA's M)
constexpr uint32_t k_ctas = 148;        // dense_split: CTAs a call aims at when the SM count cannot be read (B200: 148 SMs)
constexpr uint32_t k_parts_max = 4;     // dense_k: accumulators of a CTA (K parts of a fixed_order set's weight)
constexpr uint32_t k_split_max = 8;     // dense_split: largest split of a storing call (portable cluster size)
constexpr uint32_t k_store_rows = 6144;  // sm100_dense_supported: a storing call of this many weight rows is taken at any token count,
constexpr uint32_t k_store_low = 4096;   //   one of k_store_low rows or more up to k_store_tokens token rows
constexpr uint32_t k_store_tokens = 16;
constexpr uint32_t k_set_rows = 16384;   // sm100_dense_set_supported: most weight rows of the two calls (128 row blocks: one CTA an SM)
constexpr uint32_t k_max_tokens = 32;   // sm100_dense_supported: most token rows (above it the tensor library's GEMM was faster)

//------------------------------------------------------------
//Func : ddesc
//the tcgen05 descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned atom base plus the k offset)
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t ddesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

//------------------------------------------------------------
//Func : cluster_sync
//all threads of all CTAs of the cluster: arrive (release) and wait (acquire)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cluster_sync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

//------------------------------------------------------------
//Func : cluster_arrive
//the arrive half of cluster_sync (release)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cluster_arrive()
{
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

//------------------------------------------------------------
//Func : cluster_wait
//the wait half of cluster_sync (acquire)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cluster_wait()
{
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

//------------------------------------------------------------
//Func : cluster_addr
//  in: a — a shared address of this CTA; q — a CTA rank in the cluster
// out: the same address in CTA q's shared memory
//------------------------------------------------------------
__device__ __forceinline__ uint32_t cluster_addr(uint32_t a, uint32_t q)
{
    uint32_t r;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(q));
    return r;
}

//------------------------------------------------------------
//Func : tm_ld16
//16 columns of the warp's 32 Tensor Memory rows into registers; the values stand after tm_wait, so several loads go out before one wait
//  in: a — Tensor Memory address
// out: r — the thread's 16 values
//------------------------------------------------------------
__device__ __forceinline__ void tm_ld16(uint32_t * r, uint32_t a)
{
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]), "=r"(r[9]),
                   "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(a));
}

//------------------------------------------------------------
//Func : tm_wait
//the warp's Tensor Memory loads are done
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void tm_wait()
{
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

//------------------------------------------------------------
//Func : clus_rows
//the 4-row groups of the output one thread of a cluster's CTA adds up: CTA q takes rows q * rs .. q * rs + rs - 1 (rs = 128 / SP) of the
//block for every token, thread t the groups t, t + 128 ..
//  in: SP — CTAs of the cluster; q — this CTA's rank; e — group
// out: token, first row of the group in the block
//------------------------------------------------------------
template <uint32_t SP> __device__ __forceinline__ void clus_rows(uint32_t q, uint32_t e, uint32_t & tok, uint32_t & rr)
{
    constexpr uint32_t rs = k_rows / SP;
    tok = e / (rs / 4), rr = q * rs + e % (rs / 4) * 4;
}

//------------------------------------------------------------
//Func : clus_old
//an adding call's old values of one group: one 16-byte load where the output's rows allow it
//  in: o — the group's first output; left — output rows from it on (0: none); al — the outputs of every group 16-byte aligned
// out: the 4 values (0 past the last row)
//------------------------------------------------------------
__device__ __forceinline__ float4 clus_old(const float * o, uint32_t left, bool al)
{
    if (al && left >= 4)
        return *QML_PTR_CAST(const float4 *, o);
    return make_float4(left > 0 ? o[0] : 0.f, left > 1 ? o[1] : 0.f, left > 2 ? o[2] : 0.f, left > 3 ? o[3] : 0.f);
}

//------------------------------------------------------------
//Func : clus_group
//one group's sums: each output's parts, which the cluster's CTAs wrote into this CTA's shared memory, added in rank order, then to its
//old value
//  in: SP — CTAs of the cluster; e — group; q — this CTA's rank; red — the parts [rank][token][128 / SP rows]; n_tokens; n; r0 — the
//      block's first row; add — an adding call; al — clus_old's; known — old holds the old values; out, out_ld
// out: none
//------------------------------------------------------------
template <uint32_t SP> __device__ __forceinline__ void clus_group(uint32_t e, uint32_t q, const float * red, uint32_t n_tokens, uint32_t n, uint32_t r0, bool add, bool al,
                                                                  bool known, float4 old, float * out, size_t out_ld)
{
    uint32_t tok, rr;
    clus_rows<SP>(q, e, tok, rr);
    const float4 * v = QML_PTR_CAST(const float4 *, red) + e;
    float4 s = v[0];
#pragma unroll
    for (uint32_t p = 1; p < SP; p++)
    {
        const float4 w = v[p * (n_tokens * (k_rows / SP) / 4)];
        s.x = __fadd_rn(s.x, w.x), s.y = __fadd_rn(s.y, w.y), s.z = __fadd_rn(s.z, w.z), s.w = __fadd_rn(s.w, w.w);
    }
    float * o = out + tok * out_ld + r0 + rr;
    const uint32_t left = r0 + rr < n ? n - r0 - rr : 0u;
    if (add)
    {
        if (!known)
            old = clus_old(o, left, al);
        s.x = __fadd_rn(old.x, s.x), s.y = __fadd_rn(old.y, s.y), s.z = __fadd_rn(old.z, s.z), s.w = __fadd_rn(old.w, s.w);
    }
    if (al && left >= 4)
        *QML_PTR_CAST(float4 *, o) = s;
    else
    {
        const float sv[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
        for (uint32_t j = 0; j < 4; j++)
            if (j < left)
                o[j] = sv[j];
    }
}

//------------------------------------------------------------
//Func : clus_reduce
//the sums of one thread's groups t, t + 128 .. (clus_group)
//  in: t — thread; old — the first 8 groups' old values; the others as clus_group's
// out: none
//------------------------------------------------------------
template <uint32_t SP> __device__ __forceinline__ void clus_reduce(uint32_t t, uint32_t q, const float * red, uint32_t n_tokens, uint32_t n, uint32_t r0, bool add, bool al,
                                                                   const float4 (&old)[8], float * out, size_t out_ld)
{
    const uint32_t cnt = k_rows / SP / 4 * n_tokens;
#pragma unroll
    for (uint32_t i = 0; i < 8; i++)
        if (t + i * k_rows < cnt)
            clus_group<SP>(t + i * k_rows, q, red, n_tokens, n, r0, add, al, true, old[i], out, out_ld);
    for (uint32_t e = t + 8 * k_rows; e < cnt; e += k_rows)
        clus_group<SP>(e, q, red, n_tokens, n, r0, add, al, false, old[0], out, out_ld);
}

//------------------------------------------------------------
//Func : dense_k
//see the file comment. NT — token tile; ST — stages; PM — accumulators (k_parts_max, or 1). Grid (weight row blocks of 128, split, token tiles of NT rows); 160 threads. Split s takes K steps s * per .. (s + 1) * per - 1
//  in: tw — weight (bf16, box 64 x 128); tx — token rows (bf16, box 64 x NT); n, k; n_tokens; split (> 1: a cluster of split CTAs along
//      y, or with atom atomic adds for QML_TENSOR_MV_ADD); atom — sums in any order; op — QML_TENSOR_MV_STORE or ADD; out, out_ld (floats);
//      parts, parts2 — with split 1: K parts of the first / second weight, each an accumulator, added in order (1: one sum);
//      tw2, n2, out2, out2_ld — a second weight on the same token rows (sm100_dense_set; n a multiple of 128 then): the row
//      blocks from n / 128 on take its rows; n2 0: none
// out: none
//------------------------------------------------------------
template <int NT, int ST, int PM>
__global__ void __launch_bounds__(160, 1) dense_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, uint32_t n, uint32_t k,
                                                 uint32_t n_tokens, uint32_t split, bool atom, uint32_t op, float * out, size_t out_ld,
                                                 uint32_t parts, const __grid_constant__ CUtensorMap tw2, uint32_t n2, float * out2, size_t out2_ld, uint32_t parts2)
{
    constexpr uint32_t WB = k_rows * 64 * 2, XB = NT * 64 * 2, SB = WB + XB, TC = NT * PM < 32 ? 32 : NT * PM;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[ST], empty[ST], done;
    __shared__ uint32_t tbs;
    const bool sec = n2 && blockIdx.x * k_rows >= n;              // this CTA's rows are the second weight's
    const CUtensorMap * const mw = sec ? &tw2 : &tw;
    const int t = QML_CAST(int, threadIdx.x), r0 = QML_CAST(int, blockIdx.x * k_rows - (sec ? n : 0u)), warp = t >> 5;
    if (sec)
        n = n2, out = out2, out_ld = out2_ld, parts = parts2;
    const uint32_t t0 = blockIdx.z * NT;                          // this CTA's token rows
    out += t0 * out_ld, n_tokens = min(n_tokens - t0, QML_CAST(uint32_t, NT));
    const int nk_all = QML_CAST(int, k / 64), per = (nk_all + QML_CAST(int, split) - 1) / QML_CAST(int, split);
    const int k0 = QML_CAST(int, blockIdx.y) * per, nks = max(0, min(per, nk_all - k0));
    const int pk = PM > 1 ? (nks + QML_CAST(int, parts) - 1) / QML_CAST(int, parts) : max(nks, 1);   // K steps of a part
    const bool clus = split > 1 && !atom;                         // the split CTAs are a cluster, which adds the parts in rank order
    float4 old4[8];                                               // clus_reduce's old values
    const bool al = QML_PTR_CAST(uintptr_t, out) % 16 == 0 && out_ld % 4 == 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        old4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t == 0)
    {
        for (int s = 0; s < ST; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 1);
        mbar_init(&done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbs)), "r"(TC));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbs;
    if (warp == 4)
    {
        if (t == 128)
        {
            // the first stages' weight tiles before the wait (weights: nothing in the step writes them), then the token tiles
            const int pre = min(nks, ST);
            for (int ks = 0; ks < pre; ks++)
            {
                mbar_expect(&full[ks], SB);
                tma2d(base + ks * SB, mw, (k0 + ks) * 64, r0, &full[ks]);
            }
            qml_tensor_griddep_wait();
            for (int ks = 0; ks < pre; ks++)
                tma2d(base + ks * SB + WB, &tx, (k0 + ks) * 64, QML_CAST(int, t0), &full[ks]);
            for (int ks = pre; ks < nks; ks++)
            {
                const int s = ks % ST;
                mbar_wait(&empty[s], ((ks / ST) - 1) & 1);
                mbar_expect(&full[s], SB);
                tma2d(base + s * SB, mw, (k0 + ks) * 64, r0, &full[s]);
                tma2d(base + s * SB + WB, &tx, (k0 + ks) * 64, QML_CAST(int, t0), &full[s]);
            }
        }
        if (clus)
            cluster_arrive(), cluster_wait();
    }
    else
    {
        if (warp == 0)
        {
            // bf16 A (weight rows) and B (token rows), fp32 sums, M 128, N NT. The warp's lanes run the loop together and elect.sync names
            // the one that issues: the products then follow each other without a lane-election loop around each (117 -> 70 clocks a product)
            const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((QML_CAST(uint32_t, NT) >> 3) << 17) | ((k_rows >> 4) << 24);
            uint32_t ta = tb;
            for (int ks = 0, kp = 0, s = 0; ks < nks; ks++)
            {
                mbar_wait(&full[s], (ks / ST) & 1);
                if (sm100_elect())
                {
                    const uint64_t a = ddesc(base + s * SB), x = ddesc(base + s * SB + WB);        // 32 bytes on: 2 in the address field
#pragma unroll
                    for (int kk = 0; kk < 4; kk++)
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                     ::"r"(ta), "l"(a + 2 * kk), "l"(x + 2 * kk), "r"(idesc), "r"((kp | kk) != 0 ? 1u : 0u));
                    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&empty[s])) : "memory");
                }
                s = s + 1 == ST ? 0 : s + 1;
                if (++kp == pk && PM > 1)
                    kp = 0, ta += NT;                                    // the next part's accumulator
            }
            if (sm100_elect())
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&done)) : "memory");
        }
        qml_tensor_griddep_wait();                                   // before the output is read or written
        // a cluster's adding call: the old values of this thread's first groups on their way beside the products
        if (clus && op == QML_TENSOR_MV_ADD)
#pragma unroll
            for (uint32_t i = 0; i < 8; i++)
            {
                const uint32_t e = QML_CAST(uint32_t, t) + i * k_rows, rs = k_rows / split;
                if (e < rs / 4 * n_tokens)
                {
                    const uint32_t at = QML_CAST(uint32_t, r0) + blockIdx.y * rs + e % (rs / 4) * 4;
                    old4[i] = clus_old(out + e / (rs / 4) * out_ld + at, at < n ? n - at : 0u, al);
                }
            }
        if (nks > 0)
        {
            mbar_wait(&done, 0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
        if (clus)
            cluster_arrive();                                        // this CTA's stages are free for the other CTAs' parts
        const uint32_t row = QML_CAST(uint32_t, r0 + t), tl = tb + (QML_CAST(uint32_t, warp * 32) << 16);
        // a cluster: row t's sums go to the CTA that adds its rows, at [this rank][token][row of its share]
        const uint32_t rs = k_rows / split;
        uint32_t to = clus ? cluster_addr(sa(base), QML_CAST(uint32_t, t) / rs) + (blockIdx.y * n_tokens * rs + QML_CAST(uint32_t, t) % rs) * 4 : 0u;
        constexpr int CG = NT < 32 ? NT : 32;                        // columns read at once (64: 255 registers, one CTA an SM)
#pragma unroll
        for (int c0 = 0; c0 < NT; c0 += CG)
        {
            uint32_t r[CG];
#pragma unroll
            for (int j = 0; j < CG; j++)
                r[j] = 0;
            if (nks > 0)
            {
#pragma unroll
                for (int g = 0; g < CG; g += 16)
                    tm_ld16(r + g, tl + c0 + g);
                tm_wait();
                for (uint32_t p = 1; PM > 1 && p < parts; p++)
                {
                    uint32_t q[CG];
#pragma unroll
                    for (int g = 0; g < CG; g += 16)
                        tm_ld16(q + g, tl + p * NT + c0 + g);
                    tm_wait();
#pragma unroll
                    for (int j = 0; j < CG; j++)
                        r[j] = __float_as_uint(__fadd_rn(__uint_as_float(r[j]), __uint_as_float(q[j])));
                }
            }
            if (clus)
            {
                if (c0 == 0)
                    cluster_wait();                                  // every CTA's stages are free
#pragma unroll
                for (int j = 0; j < CG; j++)
                {
                    if (QML_CAST(uint32_t, c0 + j) >= n_tokens)
                        break;
                    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(to), "f"(__uint_as_float(r[j])) : "memory");
                    to += rs * 4;
                }
                continue;
            }
            if (op != QML_TENSOR_MV_ADD && r0 + QML_CAST(int, k_rows) <= QML_CAST(int, n))
            {
                // a storing call's full row block: nothing but the stores, one warp's 32 rows each (a test a value: 0.5 us for 32 tokens)
                float * o = out + QML_CAST(size_t, c0) * out_ld + row;
                const uint32_t m = n_tokens > QML_CAST(uint32_t, c0) ? n_tokens - c0 : 0u;
#pragma unroll
                for (int j = 0; j < CG; j++)
                {
                    if (QML_CAST(uint32_t, j) < m)
                        *o = __uint_as_float(r[j]);
                    o += out_ld;
                }
                continue;
            }
#pragma unroll
            for (int g = 0; g < CG; g += 16)
            {
                float old[16];
#pragma unroll
                for (int j = 0; j < 16; j++)                         // an adding call's old values, all loads issued first
                    old[j] = split == 1 && op == QML_TENSOR_MV_ADD && row < n && QML_CAST(uint32_t, c0 + g + j) < n_tokens
                                 ? out[QML_CAST(uint32_t, c0 + g + j) * out_ld + row] : 0.f;
#pragma unroll
                for (int j = 0; j < 16; j++)
                {
                    const uint32_t col = QML_CAST(uint32_t, c0 + g + j);
                    if (col >= n_tokens || row >= n)
                        break;
                    const float v = __uint_as_float(r[g + j]);
                    if (atom)
                        atomicAdd(out + col * out_ld + row, v);
                    else
                        out[col * out_ld + row] = op == QML_TENSOR_MV_ADD ? __fadd_rn(old[j], v) : v;
                }
            }
        }
    }
    if (clus)
    {
        cluster_sync();                                              // every part is here; no CTA reads another's shared memory
        if (t < QML_CAST(int, k_rows))
        {
            const float * red = QML_PTR_CAST(const float *, base);
            const bool add = op == QML_TENSOR_MV_ADD;
            if (split == 2)
                clus_reduce<2>(t, blockIdx.y, red, n_tokens, n, r0, add, al, old4, out, out_ld);
            else if (split == 4)
                clus_reduce<4>(t, blockIdx.y, red, n_tokens, n, r0, add, al, old4, out, out_ld);
            else
                clus_reduce<8>(t, blockIdx.y, red, n_tokens, n, r0, add, al, old4, out, out_ld);
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(TC));
}

//------------------------------------------------------------
//Func : nt_of
//  in: n_tokens (1 .. k_fixed_tokens)
// out: dense_k's token tile: 16, 32, 64 or k_tile_tokens (the MMA's N for M 128 is a multiple of 16)
//------------------------------------------------------------
uint32_t nt_of(uint32_t n_tokens)
{
    return n_tokens <= 16 ? 16u : n_tokens <= 32 ? 32u : n_tokens <= k_one_tokens ? 64u : k_tile_tokens;
}

//------------------------------------------------------------
//Func : dense_split
//  in: n, k — the weight's rows and values a row; atom — an adding call of any order
// out: CTAs a row block splits K over, doubled while the call stays within one CTA an SM and each split keeps 2 K steps; a
//      cluster's at most k_split_max
//------------------------------------------------------------
uint32_t dense_split(uint32_t n, uint32_t k, bool atom)
{
    // one GPU generation a build, every GPU the same: B200 148 SMs, Jetson AGX Thor 20
    static const uint32_t sms = [] {
        int dv = 0, c = 0;
        return cudaGetDevice(&dv) == cudaSuccess && cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dv) == cudaSuccess && c > 0 ? QML_CAST(uint32_t, c) : k_ctas;
    }();
    const uint32_t blocks = (n + k_rows - 1) / k_rows;
    uint32_t split = 1;
    while ((atom || split < k_split_max) && blocks * split * 2 <= sms && (k / 64) / (split * 2) >= 2)
        split *= 2;
    return split;
}

//------------------------------------------------------------
//Func : set_parts
//  in: c — a fixed_order storing call
// out: the K parts its sums have in a launch of its own (dense_split), which a set keeps
//------------------------------------------------------------
uint32_t set_parts(const qml_tensor_dense_call_t & c)
{
    return dense_split(c.n, c.k, false);
}

//------------------------------------------------------------
//Func : any_add
//  in: c — a call
// out: true for an adding call without fixed_order: its split parts are added by atomics
//------------------------------------------------------------
bool any_add(const qml_tensor_dense_call_t * c)
{
    return c->op == QML_TENSOR_MV_ADD && !c->fixed_order;
}

//------------------------------------------------------------
//Func : dense_launch
//dense_k<NT> with its shared memory (set once per instance), the split CTAs launched as a cluster (any_add: apart), with PDL
//  in: grid; tw, tx; c; split; out_ld; st; tw2, c2 — the second weight's map and call (sm100_dense_set), or null; parts, parts2 — dense_k's
// out: CUDA status
//------------------------------------------------------------
template <int NT, int ST = k_stages<NT>, int PM = 1>
cudaError_t dense_launch(dim3 grid, const CUtensorMap & tw, const CUtensorMap & tx, const qml_tensor_dense_call_t * c, uint32_t split, size_t out_ld,
                         cudaStream_t st, const CUtensorMap * tw2 = nullptr, const qml_tensor_dense_call_t * c2 = nullptr, uint32_t parts = 1, uint32_t parts2 = 1)
{
    constexpr size_t smem = ST * (k_rows * 64 * 2 + NT * 64 * 2) + 1024;
    const cudaError_t set = qml_tensor_per_device<cudaError_t>([&] { return cudaFuncSetAttribute(dense_k<NT, ST, PM>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, smem)); });
    if (set != cudaSuccess)
        return set;
    cudaLaunchConfig_t lc{};
    lc.gridDim = grid, lc.blockDim = dim3(160), lc.dynamicSmemBytes = smem, lc.stream = st;
    cudaLaunchAttribute a[2];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = 1, a[0].val.clusterDim.y = any_add(c) ? 1 : split, a[0].val.clusterDim.z = 1;
    a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = a, lc.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    return cudaLaunchKernelEx(&lc, dense_k<NT, ST, PM>, tw, tx, c->n, c->k, c->n_tokens, split, split > 1 && any_add(c), c->op, c->out, out_ld, parts, tw2 ? *tw2 : tw, c2 ? c2->n : 0u,
                              c2 ? c2->out : nullptr, c2 ? c2->out_nb1 / 4 : QML_CAST(size_t, 0), parts2);
}

//------------------------------------------------------------
//Func : dense_form
//  in: c — a call
// out: true when dense_k can read and write it: bf16 weight of packed rows (16-byte aligned), bf16 token rows (1 .. k_max_tokens,
//      rows 16-byte aligned), k a multiple of 64, fp32 results, op ADD or STORE
//------------------------------------------------------------
bool dense_form(const qml_tensor_dense_call_t * c)
{
    return c && c->w && c->in && c->out && c->w_type == QML_TENSOR_T_BF16 && c->in_type == QML_TENSOR_T_BF16 && c->out_type == QML_TENSOR_T_F32 &&
           (c->op == QML_TENSOR_MV_ADD || c->op == QML_TENSOR_MV_STORE) && c->n && c->k && c->k % 64 == 0 && c->n_tokens >= 1 &&
           c->n_tokens <= (c->fixed_order ? k_fixed_tokens : k_max_tokens) && c->w_nb1 == QML_CAST(size_t, c->k) * 2 && QML_PTR_CAST(uintptr_t, c->w) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, c->in) % 16 == 0 && c->in_nb1 % 16 == 0 && c->in_nb1 >= QML_CAST(size_t, c->k) * 2 && c->out_nb1 % 4 == 0 &&
           c->out_nb1 / 4 >= c->n;
}
}   // namespace

//------------------------------------------------------------
//Func : sm100_dense_supported
//  in: c — the call
// out: 1 when dense_k takes it: bf16 weight of packed rows (16-byte aligned), bf16 token rows (1 .. k_max_tokens, rows 16-byte aligned),
//      k a multiple of 64, fp32 results, op ADD, or STORE of k_store_rows weight rows or more, or of k_store_low rows or more and up
//      to k_store_tokens token rows, or any fixed_order call of up to k_fixed_tokens token rows; 0 otherwise
//------------------------------------------------------------
extern "C" int sm100_dense_supported(const qml_tensor_dense_call_t * c)
{
    return dense_form(c) && (c->fixed_order || c->op == QML_TENSOR_MV_ADD || c->n >= k_store_rows || (c->n >= k_store_low && c->n_tokens <= k_store_tokens)) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm100_dense_set_supported
//  in: c, n — calls
// out: 1 when one dense_k launch takes them: one call sm100_dense_supported takes, or two storing calls on the same token rows
//      (more than k_store_tokens: up to there the two calls apart were as fast, B200 Qwen4 at 1 / 8 / 16 rows), the first of
//      a multiple of 128 weight rows that sm100_dense_supported takes, the second in dense_k's form with the same k, both
//      within k_set_rows weight rows; fixed_order calls where the set's CTAs take all of K and keep each weight's parts (k_parts_max); 0
//      otherwise
//------------------------------------------------------------
extern "C" int sm100_dense_set_supported(const qml_tensor_dense_call_t * c, uint32_t n)
{
    if (!c || n == 0 || n > 2 || !sm100_dense_supported(&c[0]))
        return 0;
    if (n == 1)
        return 1;
    return dense_form(&c[1]) && c[0].op == QML_TENSOR_MV_STORE && c[1].op == QML_TENSOR_MV_STORE && c[0].n % k_rows == 0 && c[1].in == c[0].in &&
                   c[1].in_nb1 == c[0].in_nb1 && c[1].k == c[0].k && c[1].n_tokens == c[0].n_tokens && c[0].fixed_order == c[1].fixed_order && c[0].n_tokens <= k_one_tokens &&
                   (!c[0].fixed_order || set_parts(c[0]) <= k_parts_max) && (!c[0].fixed_order || set_parts(c[1]) <= k_parts_max) &&
                   (!c[0].fixed_order || (dense_split(c[0].n + c[1].n, c[0].k, false) == 1)) && c[0].n_tokens > k_store_tokens &&
                   c[0].n + c[1].n <= k_set_rows
               ? 1
               : 0;
}

//------------------------------------------------------------
//Func : sm100_dense
//the call on dense_k (sm100_dense_supported): the two tensor maps, the split
//  in: c; st
// out: status (QML_TENSOR_E_ARG: not supported or a map refused; QML_TENSOR_E_CUDA)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm100_dense(const qml_tensor_dense_call_t * c, cudaStream_t st)
{
    if (!sm100_dense_supported(c))
        return QML_TENSOR_E_ARG;
    const uint32_t nt = nt_of(c->n_tokens), split = dense_split(c->n, c->k, any_add(c));
    CUtensorMap tw, tx;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->w), c->k, c->n, c->w_nb1, 64, k_rows, true) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->in), c->k, c->n_tokens, c->in_nb1, 64, nt, true))
        return QML_TENSOR_E_ARG;
    const size_t out_ld = c->out_nb1 / 4;
    const dim3 grid((c->n + k_rows - 1) / k_rows, split, (c->n_tokens + nt - 1) / nt);
    const bool few = split == k_split_max && !any_add(c);            // clusters of 8: two CTAs an SM (k_few_stages)
    const cudaError_t e = nt == k_tile_tokens ? dense_launch<k_tile_tokens, k_tile_stages>(grid, tw, tx, c, split, out_ld, st)
                          : nt == 16 ? (few ? dense_launch<16, k_few_stages>(grid, tw, tx, c, split, out_ld, st) : dense_launch<16>(grid, tw, tx, c, split, out_ld, st))
                          : nt == 32 ? (few ? dense_launch<32, k_few_stages>(grid, tw, tx, c, split, out_ld, st) : dense_launch<32>(grid, tw, tx, c, split, out_ld, st))
                                     : (few ? dense_launch<64, k_few_stages>(grid, tw, tx, c, split, out_ld, st) : dense_launch<64>(grid, tw, tx, c, split, out_ld, st));
    return e == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : sm100_dense_set
//the calls in one dense_k launch (sm100_dense_set_supported): the second weight's row blocks after the first's, K split as one
//call of both weights' rows (B200 Qwen4-35B-A3B, 32 rows: a recurrent layer's Q | K | V 8,192 x 2,048 and output gate
//4,096 x 2,048; the layer's part before the expert block 75.5 -> 70.9 us, decode at 32 concurrent 3,854 -> 3,913 tok/s)
//  in: c, n; st
// out: status (QML_TENSOR_E_ARG: not supported or a map refused; QML_TENSOR_E_CUDA)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm100_dense_set(const qml_tensor_dense_call_t * c, uint32_t n, cudaStream_t st)
{
    if (!sm100_dense_set_supported(c, n))
        return QML_TENSOR_E_ARG;
    if (n == 1)
        return sm100_dense(c, st);
    const uint32_t nt = nt_of(c->n_tokens), rows = c[0].n + c[1].n, split = dense_split(rows, c->k, false);
    const uint32_t p0 = c->fixed_order ? set_parts(c[0]) : 1, p1 = c->fixed_order ? set_parts(c[1]) : 1;
    CUtensorMap tw, tw2, tx;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c[0].w), c->k, c[0].n, c[0].w_nb1, 64, k_rows, true) ||
        !encode(&tw2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c[1].w), c->k, c[1].n, c[1].w_nb1, 64, k_rows, true) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->in), c->k, c->n_tokens, c->in_nb1, 64, nt, true))
        return QML_TENSOR_E_ARG;
    const dim3 grid(c[0].n / k_rows + (c[1].n + k_rows - 1) / k_rows, split);
    const size_t old = c->out_nb1 / 4;
    const cudaError_t e = p0 > 1 || p1 > 1 ? (nt == 32 ? dense_launch<32, k_stages<32>, k_parts_max>(grid, tw, tx, c, split, old, st, &tw2, &c[1], p0, p1)
                                                       : dense_launch<64, k_stages<64>, k_parts_max>(grid, tw, tx, c, split, old, st, &tw2, &c[1], p0, p1))
                          : nt == 16 ? dense_launch<16>(grid, tw, tx, c, split, old, st, &tw2, &c[1])
                          : nt == 32 ? dense_launch<32>(grid, tw, tx, c, split, old, st, &tw2, &c[1])
                                     : dense_launch<64>(grid, tw, tx, c, split, old, st, &tw2, &c[1]);
    return e == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
