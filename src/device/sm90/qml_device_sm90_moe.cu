// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_moe.cu — the H200 module's expert block (device/qml_device_sm90.h): the whole
// expert block of a pass on Hopper tensor cores (WGMMA, TMA; built for sm_90a only). Routing, gathering, the GGUF block
// decode, the weighted sum and the host flow are qml_device_moe.cuh's (the B200 module's too); this file has the MMAs:
//   moe_k   CTA = (chunk, 128 or 256 weight rows), 288 threads: warp 8 lane 0 issues the TMA loads (weight bytes of a K step,
//           the gathered rows' 64-value quarters, 128-byte swizzle); warpgroups 0 and 1 each own 64 rows of both parts
//           (gate and up, or the two 128-row halves of down): each thread decodes one of its warpgroup's rows per K step to
//           bf16 quarters written into a shared-memory slot in the 128-byte swizzle layout, then the warpgroup issues
//           WGMMA m64nNPk16 over the quarter (A = its decoded rows, B = the gathered rows, fp32 accumulators in registers).
//           A warpgroup reads only rows it wrote, so slots are reused after its own wgmma.wait_group. Epilogue as on B200:
//           silu(g) u -> act bf16, or the two halves -> y fp32.
// Every output value's sums run over K in order (16-value MMA steps): the same bits for any routing, chunking or pass size.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm90/qml_device_sm90.h"
#include "device/common/qml_device_moe.cuh"

#include <algorithm>

namespace
{
//------------------------------------------------------------
//Func : wdesc
//the WGMMA descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned atom base plus the k offset)
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t wdesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

//------------------------------------------------------------
//Func : wg_mma
//one wgmma.mma_async m64nNk16 f32 += bf16 x bf16 (A and B from shared memory, both K-major); scale 0 starts the sum
//  in: d (in/out) — N / 2 accumulators; da, db — descriptors; scale
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void wg_mma(float * d, uint64_t da, uint64_t db, uint32_t scale);
template <> __device__ __forceinline__ void wg_mma<16>(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}
template <> __device__ __forceinline__ void wg_mma<32>(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}
template <> __device__ __forceinline__ void wg_mma<64>(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
                 "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                   "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                   "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}

template <> __device__ __forceinline__ void wg_mma<128>(float * d, uint64_t da, uint64_t db, uint32_t scale)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
                 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
                 "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,"
                 "%57,%58,%59,%60,%61,%62,%63"
                 "}, %64, %65, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
                   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
                   "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
                   "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
                   "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
                   "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]),
                   "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]),
                   "+f"(d[63])
                 : "l"(da), "l"(db), "r"(scale));
#endif
}

//------------------------------------------------------------
//Func : wg_fence / wg_commit / wg_wait
//wgmma.fence before the first MMA on registers / shared memory others wrote; close the issued MMAs as a group; wait until
//at most W groups are pending
//  in: none (W template)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void wg_fence()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int W> __device__ __forceinline__ void wg_wait()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(W) : "memory");
#endif
}

//------------------------------------------------------------
//Func : moe_k
//see the file comment. Shared memory (1024-byte aligned): xs — 2 steps x QPS quarters x NP rows x 128 bytes (TMA, swizzled);
//A — NSL slots x 2 parts x 128 rows x 128 bytes (decoded quarters, swizzled); raw — 2 steps x 2 parts x 128 rows x pitch
//  in: tx — gathered rows (bf16, box 64 x NP); tw0, tw1 — weight bytes (u8, box pitch x 128); rows_e — weight rows per
//      expert; K; tiles — CTAs per chunk; chunks, meta (meta[0] chunks); act, y
// out: none
//------------------------------------------------------------
template <int T, bool GU, int NP, int NSL>
__global__ void __launch_bounds__(288, 1) moe_k(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw0,
                                               const __grid_constant__ CUtensorMap tw1, int rows_e, int K, int tiles, const chunk_t * chunks,
                                               const int * meta, __nv_bfloat16 * act, float * y)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr uint32_t STEP = step_t<T>::step, SB = step_t<T>::sb, PITCH = step_t<T>::pitch, QPS = STEP / 64;
    constexpr uint32_t raw_b = 2 * BM * PITCH, xb_b = QPS * NP * BK * 2, slot_b = 2 * BM * 128;
    const int c = blockIdx.x / tiles;
    if (c >= __ldg(meta))
        return;
    const chunk_t ck = chunks[c];
    const int r0 = (blockIdx.x % tiles) * (GU ? BM : 2 * BM);
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint8_t * xs = base, * as = xs + 2 * xb_b, * raw = as + NSL * slot_b;
    __shared__ __align__(8) uint64_t full[2], rfree[2], xfree[2];
    const int t = threadIdx.x, nks = K / QML_CAST(int, STEP);
    if (t == 0)
    {
        for (int s = 0; s < 2; s++)
            mbar_init(&full[s], 1), mbar_init(&rfree[s], 256), mbar_init(&xfree[s], 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int grow0 = ck.e * rows_e + r0;
#define QML_SM90_ISSUE(KS)                                                                                              \
    do                                                                                                                \
    {                                                                                                                 \
        const int s_ = (KS) & 1, c_ = (KS) * QML_CAST(int, SB) / 16 * 16;                                                       \
        mbar_expect(&full[s_], raw_b + xb_b);                                                                         \
        tma2d(raw + s_ * raw_b, &tw0, c_, grow0, &full[s_]);                                                          \
        tma2d(raw + s_ * raw_b + BM * PITCH, &tw1, c_, GU ? grow0 : grow0 + BM, &full[s_]);                           \
        for (int q_ = 0; q_ < QML_CAST(int, QPS); q_++)                                                                        \
            tma2d(xs + s_ * xb_b + q_ * NP * BK * 2, &tx, (KS) * QML_CAST(int, STEP) + q_ * 64, ck.p0, &full[s_]);             \
    } while (0)
    if (t >= 256)
    {
        if (t == 256)
        {
            QML_SM90_ISSUE(0);
            if (nks > 1)
                QML_SM90_ISSUE(1);
            for (int ks = 0; ks + 2 < nks; ks++)
            {
                const int s = ks & 1;
                mbar_wait(&rfree[s], (ks >> 1) & 1);                       // every row's step read
                mbar_wait(&xfree[s], (ks >> 1) & 1);                       // the step's gathered rows read by the MMAs
                QML_SM90_ISSUE(ks + 2);
            }
        }
        return;
    }
#undef QML_SM90_ISSUE
    // warpgroup w: rows w * 64 .. w * 64 + 63 of part 0 and part 1; thread i of it decodes part i / 64, row w * 64 + i % 64
    const int w = t >> 7, i = t & 127, m = i >> 6, r = w * 64 + (i & 63);
    float acc0[NP / 2], acc1[NP / 2];
#pragma unroll
    for (int j = 0; j < NP / 2; j++)
        acc0[j] = 0.0f, acc1[j] = 0.0f;
    int qi = 0, freed = 0;
    for (int ks = 0; ks < nks; ks++)
    {
        const int s = ks & 1;
        mbar_wait(&full[s], (ks >> 1) & 1);
        blk_t<T> bk;
        bk.load(raw + s * raw_b + m * BM * PITCH + r * PITCH + (ks * SB) % 16);
        mbar_arrive(&rfree[s]);
#pragma unroll
        for (int q = 0; q < QML_CAST(int, QPS); q++, qi++)
        {
            uint32_t o[32];
            bk.quarter(q, o);
            // the row's 64 values (8 chunks of 16 bytes) into its slot, chunk c at c ^ (row & 7)
            uint8_t * rowp = as + (qi % NSL) * slot_b + m * BM * 128 + r * 128;
#pragma unroll
            for (int cc = 0; cc < 8; cc++)
                *QML_PTR_CAST(uint4 *, rowp + ((cc ^ (r & 7)) << 4)) = make_uint4(o[4 * cc], o[4 * cc + 1], o[4 * cc + 2], o[4 * cc + 3]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");     // the warpgroup's 128 rows written
            wg_fence();
            const uint8_t * a0 = as + (qi % NSL) * slot_b + w * 64 * 128, * a1 = a0 + BM * 128;
            const uint8_t * b = xs + s * xb_b + q * NP * BK * 2;
#pragma unroll
            for (int k = 0; k < BK / 16; k++)
            {
                const uint32_t sc = QML_CAST(uint32_t, (ks | q | k) != 0);
                wg_mma<NP>(acc0, wdesc(a0 + 32 * k), wdesc(b + 32 * k), sc);
                wg_mma<NP>(acc1, wdesc(a1 + 32 * k), wdesc(b + 32 * k), sc);
            }
            wg_commit();
            wg_wait<NSL - 1>();                                              // the slot NSL quarters back is free
            // a step's gathered rows are free once its last quarter's group is done (groups up to qi - (NSL - 1))
            while (freed < nks && (freed + 1) * QML_CAST(int, QPS) - 1 <= qi - (NSL - 1))
                mbar_arrive(&xfree[freed & 1]), freed++;
        }
    }
    wg_wait<0>();
    // epilogue: accumulator j of a warpgroup thread is row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), column 8 (j / 4) + 2 (lane % 4) + j % 2
    const int lane = t & 31, wr = (t >> 5) & 3, rbase = w * 64 + wr * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < NP / 2; j++)
    {
        const int row = rbase + ((j & 2) ? 8 : 0), col = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
        if (col >= ck.n)
            continue;
        const uint64_t at = QML_CAST(uint64_t, ck.p0 + col) * rows_e + r0 + row;
        const float gv = acc0[j], uv = acc1[j];
        if (GU)
            act[at] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv));   // as ggml_swiglu
        else
            y[at] = gv, y[at + BM] = uv;
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : bf16_k
//moe_k for BF16 weights without the decode: CTA = (chunk, 128 weight rows of both parts), 288 threads; warp 8 lane 0 loads
//each 64-value K step by TMA straight into the MMA's layout (the weight rows of both parts as bf16 boxes with 128-byte swizzle,
//the gathered rows) through an NST-stage ring; warpgroups 0 and 1 each own 64 rows of both parts and issue WGMMA m64nNPk16
//over the step as moe_k does (the same instructions over K in the same order: the same bits as moe_k's BF16 rows), freeing a
//stage once its MMAs are done. Epilogue as moe_k
//  in: tx — gathered rows (bf16, box 64 x NP); tw0, tw1 — weights (bf16, box 64 x 128); rows_e; K; tiles; chunks, meta; act
//      (GU out); y (down out)
// out: none
//------------------------------------------------------------
template <bool GU, int NP, int NST>
__global__ void __launch_bounds__(288, 1) bf16_k(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw0,
                                                const __grid_constant__ CUtensorMap tw1, int rows_e, int K, int tiles, const chunk_t * chunks,
                                                const int * meta, __nv_bfloat16 * act, float * y)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr uint32_t a_b = BM * 128, st_b = 2 * a_b + NP * BK * 2;
    qml_tensor_griddep_wait();
    const int c = blockIdx.x / tiles;
    if (c >= __ldg(meta))
        return;
    const chunk_t ck = chunks[c];
    const int r0 = (blockIdx.x % tiles) * (GU ? BM : 2 * BM);
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[NST], empty[NST];
    const int t = threadIdx.x, nks = K / BK;
    if (t == 0)
    {
        for (int s = 0; s < NST; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 2);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int grow0 = ck.e * rows_e + r0;
    if (t >= 256)
    {
        if (t == 256)
            for (int ks = 0; ks < nks; ks++)
            {
                const int s = ks % NST;
                if (ks >= NST)
                    mbar_wait(&empty[s], (ks / NST - 1) & 1);
                uint8_t * sb = base + s * st_b;
                mbar_expect(&full[s], st_b);
                tma2d(sb, &tw0, ks * BK, grow0, &full[s]);
                tma2d(sb + a_b, &tw1, ks * BK, GU ? grow0 : grow0 + BM, &full[s]);
                tma2d(sb + 2 * a_b, &tx, ks * BK, ck.p0, &full[s]);
            }
        return;
    }
    const int w = t >> 7;
    float acc0[NP / 2], acc1[NP / 2];
#pragma unroll
    for (int j = 0; j < NP / 2; j++)
        acc0[j] = 0.0f, acc1[j] = 0.0f;
    for (int ks = 0; ks < nks; ks++)
    {
        const int s = ks % NST;
        mbar_wait(&full[s], (ks / NST) & 1);
        const uint8_t * a0 = base + s * st_b + w * 64 * 128, * a1 = a0 + a_b, * b = base + s * st_b + 2 * a_b;
        wg_fence();
#pragma unroll
        for (int k = 0; k < BK / 16; k++)
        {
            const uint32_t sc = QML_CAST(uint32_t, (ks | k) != 0);
            wg_mma<NP>(acc0, wdesc(a0 + 32 * k), wdesc(b + 32 * k), sc);
            wg_mma<NP>(acc1, wdesc(a1 + 32 * k), wdesc(b + 32 * k), sc);
        }
        wg_commit();
        wg_wait<1>();                                                    // the step before is done: its stage is free
        if (ks && (t & 127) == 0)
            mbar_arrive(&empty[(ks - 1) % NST]);
    }
    wg_wait<0>();
    // epilogue: accumulator j of a warpgroup thread is row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), column 8 (j / 4) + 2 (lane % 4) + j % 2
    const int lane = t & 31, wr = (t >> 5) & 3, rbase = w * 64 + wr * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < NP / 2; j++)
    {
        const int row = rbase + ((j & 2) ? 8 : 0), col = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
        if (col >= ck.n)
            continue;
        const uint64_t at = QML_CAST(uint64_t, ck.p0 + col) * rows_e + r0 + row;
        const float gv = acc0[j], uv = acc1[j];
        if (GU)
            act[at] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv))), uv));   // as ggml_swiglu
        else
            y[at] = gv, y[at + BM] = uv;
    }
#else
    __trap();
#endif
}

// wide_k's tile counters (next tile, CTAs done) per instance: the last CTA of a launch sets them back to 0. One launch of an
// instance at a time per device (calls of the expert block are on one stream)
__device__ int wide_ctr[3][2];                                       // [GU, or 2 for the down of bf16 values] next tile, CTAs done

//------------------------------------------------------------
//Func : wide_k
//BF16 weights with the gathered rows on the MMA's M side, persistent with tiles taken in order from a counter: a tile is
//(chunk of up to 128 gathered rows, 128 weight rows of both parts), 288 threads; warp 8 lane 0 takes the next tile, hands its
//number to the warpgroups through a two-slot ring and loads each 64-value K step by TMA (the weight rows of both parts and the
//chunk's gathered rows, 128-byte swizzle) through an NST-stage ring that runs on across tiles (the next tile's steps load during
//this tile's epilogue); warpgroup w owns the chunk's rows 64 w .. 64 w + 63 and issues WGMMA m64n128k16 over the step for each
//part (A = its gathered rows, B = the 128 weight rows; the products and their order over K as bf16_k's: the same bits); a
//warpgroup without rows in a tile only frees its stages. Epilogue as bf16_k, two adjacent weight rows per store
//  in: tx — gathered rows (bf16, box 64 x 128); tw0, tw1 — weights (bf16, box 64 x 128); rows_e; K; tiles; chunks, meta; act
//      (GU out); y (down out, fp32); yb (down out as bf16 values, YB)
// out: none
//------------------------------------------------------------
template <bool GU, int NST, bool YB = false>
__global__ void __launch_bounds__(288, 1) wide_k(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw0,
                                                 const __grid_constant__ CUtensorMap tw1, int rows_e, int K, int tiles, const chunk_t * chunks,
                                                 const int * meta, __nv_bfloat16 * act, float * y, __nv_bfloat16 * yb)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr uint32_t w_b = BM * 128, st_b = 3 * w_b;
    qml_tensor_griddep_wait();
    const int n_tiles = __ldg(meta) * tiles;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[NST], empty[NST], tfull[2], tfree[2];
    __shared__ int tq[2];
    const int t = threadIdx.x, nks = K / BK;
    if (t == 0)
    {
        for (int s = 0; s < NST; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 2);
        for (int q = 0; q < 2; q++)
            mbar_init(&tfull[q], 1), mbar_init(&tfree[q], 2);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (t >= 256)
    {
        if (t == 256)
        {
            int it = 0;                                                  // K steps loaded so far (ring position and phase)
            for (int n = 0;; n++)
            {
                const int q = n & 1, tile = atomicAdd(&wide_ctr[GU ? 1 : YB ? 2 : 0][0], 1);
                if (n >= 2)
                    mbar_wait(&tfree[q], (n / 2 - 1) & 1);
                tq[q] = tile < n_tiles ? tile : -1;
                mbar_arrive(&tfull[q]);
                if (tile >= n_tiles)
                    break;
                const chunk_t ck = chunks[tile / tiles];
                const int r0 = (tile % tiles) * (GU ? BM : 2 * BM), grow0 = ck.e * rows_e + r0;
                for (int ks = 0; ks < nks; ks++, it++)
                {
                    const int s = it % NST;
                    if (it >= NST)
                        mbar_wait(&empty[s], (it / NST - 1) & 1);
                    uint8_t * sb = base + s * st_b;
                    mbar_expect(&full[s], st_b);
                    tma2d(sb, &tw0, ks * BK, grow0, &full[s]);
                    tma2d(sb + w_b, &tw1, ks * BK, GU ? grow0 : grow0 + BM, &full[s]);
                    tma2d(sb + 2 * w_b, &tx, ks * BK, ck.p0, &full[s]);
                }
            }
        }
        return;
    }
    const int w = t >> 7, lane = t & 31, wr = (t >> 5) & 3;
    const bool lead = (t & 127) == 0;
    int it = 0;
    for (int n = 0;; n++)
    {
        const int q = n & 1;
        mbar_wait(&tfull[q], (n / 2) & 1);
        const int tile = tq[q];
        asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");     // every thread of the warpgroup has the tile number
        if (lead)
            mbar_arrive(&tfree[q]);
        if (tile < 0)
            break;
        const chunk_t ck = chunks[tile / tiles];
        const int r0 = (tile % tiles) * (GU ? BM : 2 * BM);
        if (w * 64 >= ck.n)
        {
            // no rows of this warpgroup in the tile: each step's stage freed once it is full
            for (int ks = 0; ks < nks; ks++, it++)
            {
                const int s = it % NST;
                mbar_wait(&full[s], (it / NST) & 1);
                if (lead)
                    mbar_arrive(&empty[s]);
            }
            continue;
        }
        float acc0[64], acc1[64];
#pragma unroll
        for (int j = 0; j < 64; j++)
            acc0[j] = 0.0f, acc1[j] = 0.0f;
        for (int ks = 0; ks < nks; ks++, it++)
        {
            const int s = it % NST;
            mbar_wait(&full[s], (it / NST) & 1);
            const uint8_t * b0 = base + s * st_b, * b1 = b0 + w_b, * a = b0 + 2 * w_b + w * 64 * 128;
            wg_fence();
#pragma unroll
            for (int k = 0; k < BK / 16; k++)
            {
                const uint32_t sc = QML_CAST(uint32_t, (ks | k) != 0);
                wg_mma<128>(acc0, wdesc(a + 32 * k), wdesc(b0 + 32 * k), sc);
                wg_mma<128>(acc1, wdesc(a + 32 * k), wdesc(b1 + 32 * k), sc);
            }
            wg_commit();
            wg_wait<1>();                                                // the step before is done: its stage is free
            if (ks && lead)
                mbar_arrive(&empty[(it - 1) % NST]);
        }
        wg_wait<0>();
        if (lead)
            mbar_arrive(&empty[(it - 1) % NST]);                         // the tile's last step
        // epilogue: accumulator j of a warpgroup thread is gathered row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), weight row
        // 8 (j / 4) + 2 (lane % 4) + j % 2
        const int mbase = w * 64 + wr * 16 + (lane >> 2);
#pragma unroll
        for (int j = 0; j < 64; j += 2)
        {
            const int m = mbase + ((j & 2) ? 8 : 0), n2 = 8 * (j >> 2) + 2 * (lane & 3);
            if (m >= ck.n)
                continue;
            const uint64_t at = QML_CAST(uint64_t, ck.p0 + m) * rows_e + r0 + n2;
            if (GU)
            {
                const float g0 = acc0[j], g1 = acc0[j + 1];
                *QML_PTR_CAST(uint32_t *, act + at) = pk(__fmul_rn(__fdiv_rn(g0, __fadd_rn(1.0f, expf(-g0))), acc1[j]),       // as ggml_swiglu
                                              __fmul_rn(__fdiv_rn(g1, __fadd_rn(1.0f, expf(-g1))), acc1[j + 1]));
            }
            else if (YB)
                *QML_PTR_CAST(uint32_t *, yb + at) = pk(acc0[j], acc0[j + 1]), *QML_PTR_CAST(uint32_t *, yb + at + BM) = pk(acc1[j], acc1[j + 1]);
            else
                *QML_PTR_CAST(float2 *, y + at) = make_float2(acc0[j], acc0[j + 1]), *QML_PTR_CAST(float2 *, y + at + BM) = make_float2(acc1[j], acc1[j + 1]);
        }
    }
    // the last CTA out sets the counters back (every producer has taken its last tile by now)
    if (t == 0)
    {
        __threadfence();
        if (atomicAdd(&wide_ctr[GU ? 1 : YB ? 2 : 0][1], 1) == QML_CAST(int, gridDim.x) - 1)
            wide_ctr[GU ? 1 : YB ? 2 : 0][0] = 0, wide_ctr[GU ? 1 : YB ? 2 : 0][1] = 0, __threadfence();
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : gu_k
//moe_run_long's gate.up with the rows copied in the kernel (FlashInfer's gather fusion): wide_k's tiles, ring and MMAs, 384
//threads. Warpgroup 2 loads (40 registers a thread by setmaxnreg): its thread 0 takes the next tile from the counter and hands it
//to the warpgroup (named barrier 3) and to the computing warpgroups (two-slot ring), loads each step's weight rows of both
//parts by TMA; thread i copies the 16-byte piece i % 8 of the chunk rows i / 8 + 16 j (their tokens' bf16 rows) by cp.async in
//the 128-byte swizzle and arrives on the step's barrier when its copies land (129 arrivals a step). Warpgroups 0 and 1 (232 registers)
//compute as wide_k's (the same products in the same order over K); epilogue silu(g) u (FlashInfer's silu: fast exp, approximate
//reciprocal) -> act bf16 through each warp's 4 KB of shared memory after the ring (16-byte row stores)
//  in: tw0, tw1 — gate / up weights (bf16, box 64 x 128); rows_e; K; tiles; chunks, meta; act (out); xb — token rows bf16
//      [n_tok][K]; rowtok — each gathered row's token
// out: none
//------------------------------------------------------------
__device__ int gu_ctr[2];                                            // next tile, CTAs done (the last CTA sets them back)

template <int NST>
__global__ void __launch_bounds__(384, 1) gu_k(const __grid_constant__ CUtensorMap tw0, const __grid_constant__ CUtensorMap tw1, int rows_e, int K,
                                               int tiles, const chunk_t * chunks, const int * meta, __nv_bfloat16 * act,
                                               const __nv_bfloat16 * xb, const int * rowtok)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr uint32_t w_b = BM * 128, st_b = 3 * w_b;
    qml_tensor_griddep_wait();
    const int n_tiles = __ldg(meta) * tiles;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[NST], empty[NST], tfull[2], tfree[2];
    __shared__ int tq[2], ptile;
    const int t = threadIdx.x, nks = K / BK;
    if (t == 0)
    {
        for (int s = 0; s < NST; s++)
            mbar_init(&full[s], 129), mbar_init(&empty[s], 2);
        for (int q = 0; q < 2; q++)
            mbar_init(&tfull[q], 1), mbar_init(&tfree[q], 2);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (t >= 256)
    {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        const int pt = t - 256;
        int it = 0;
        for (int n = 0;; n++)
        {
            const int q = n & 1;
            if (pt == 0)
            {
                const int tile = atomicAdd(&gu_ctr[0], 1);
                ptile = tile;
                if (n >= 2)
                    mbar_wait(&tfree[q], (n / 2 - 1) & 1);
                tq[q] = tile < n_tiles ? tile : -1;
                mbar_arrive(&tfull[q]);
            }
            asm volatile("bar.sync 3, 128;" ::: "memory");
            const int tile = ptile;
            asm volatile("bar.sync 3, 128;" ::: "memory");             // ptile read by all before thread 0 writes the next
            if (tile >= n_tiles)
                break;
            const chunk_t ck = chunks[tile / tiles];
            const int r0 = (tile % tiles) * BM, grow0 = ck.e * rows_e + r0;
            // thread pt: 16-byte piece pt % 8 of the rows pt / 8 + 16 i (a warp's copy covers 4 whole 128-byte rows, as FlashInfer's)
            const int pc = pt & 7, pr = pt >> 3;
            int tok[8];
#pragma unroll
            for (int i = 0; i < 8; i++)
                tok[i] = pr + 16 * i < ck.n ? rowtok[ck.p0 + pr + 16 * i] : -1;  // a padding row: not copied (its values are not stored)
            for (int ks = 0; ks < nks; ks++, it++)
            {
                const int s = it % NST;
                if (it >= NST)
                    mbar_wait(&empty[s], (it / NST - 1) & 1);
                uint8_t * sb = base + s * st_b;
                if (pt == 0)
                {
                    mbar_expect(&full[s], 2 * w_b);
                    tma2d(sb, &tw0, ks * BK, grow0, &full[s]);
                    tma2d(sb + w_b, &tw1, ks * BK, grow0, &full[s]);
                }
                const uint32_t a = sa(sb + 2 * w_b);
#pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    const int m = pr + 16 * i;
                    if (tok[i] >= 0)
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a + m * 128 + ((pc ^ (m & 7)) << 4)),
                                     "l"(xb + QML_CAST(size_t, tok[i]) * K + ks * BK + pc * 8) : "memory");
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(sa(&full[s])) : "memory");
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int w = t >> 7, lane = t & 31, wr = (t >> 5) & 3;
    const bool lead = (t & 127) == 0;
    int it = 0;
    for (int n = 0;; n++)
    {
        const int q = n & 1;
        mbar_wait(&tfull[q], (n / 2) & 1);
        const int tile = tq[q];
        asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");     // every thread of the warpgroup has the tile number
        if (lead)
            mbar_arrive(&tfree[q]);
        if (tile < 0)
            break;
        const chunk_t ck = chunks[tile / tiles];
        const int r0 = (tile % tiles) * BM;
        if (w * 64 >= ck.n)
        {
            for (int ks = 0; ks < nks; ks++, it++)
            {
                const int s = it % NST;
                mbar_wait(&full[s], (it / NST) & 1);
                if (lead)
                    mbar_arrive(&empty[s]);
            }
            continue;
        }
        float acc0[64], acc1[64];
#pragma unroll
        for (int j = 0; j < 64; j++)
            acc0[j] = 0.0f, acc1[j] = 0.0f;
        for (int ks = 0; ks < nks; ks++, it++)
        {
            const int s = it % NST;
            mbar_wait(&full[s], (it / NST) & 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // rows written by cp.async, read by WGMMA
            const uint8_t * b0 = base + s * st_b, * b1 = b0 + w_b, * a = b0 + 2 * w_b + w * 64 * 128;
            wg_fence();
#pragma unroll
            for (int k = 0; k < BK / 16; k++)
            {
                const uint32_t sc = QML_CAST(uint32_t, (ks | k) != 0);
                wg_mma<128>(acc0, wdesc(a + 32 * k), wdesc(b0 + 32 * k), sc);
                wg_mma<128>(acc1, wdesc(a + 32 * k), wdesc(b1 + 32 * k), sc);
            }
            wg_commit();
            wg_wait<1>();
            if (ks && lead)
                mbar_arrive(&empty[(it - 1) % NST]);
        }
        wg_wait<0>();
        if (lead)
            mbar_arrive(&empty[(it - 1) % NST]);
        // the warp's 16 rows x 128 columns go through its 4 KB of shared memory (16-byte pieces swizzled by row) and leave as
        // 16-byte stores of whole rows; silu as FlashInfer's (fast exp, approximate reciprocal)
        uint8_t * stg = base + NST * st_b + (t >> 5) * 4096;
#pragma unroll
        for (int j = 0; j < 64; j += 2)
        {
            const int rr = (lane >> 2) + ((j & 2) ? 8 : 0), q = j >> 2;
            const float g0 = acc0[j], g1 = acc0[j + 1];
            float e0, e1;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(1.0f + __expf(-g0)));
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(1.0f + __expf(-g1)));
            *QML_PTR_CAST(uint32_t *, stg + rr * 256 + ((q ^ (rr & 7)) << 4) + (lane & 3) * 4) = pk(g0 * e0 * acc1[j], g1 * e1 * acc1[j + 1]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const int rr = 2 * i + (lane >> 4), q = lane & 15, m = w * 64 + wr * 16 + rr;
            if (m < ck.n)
                *QML_PTR_CAST(uint4 *, act + QML_CAST(uint64_t, ck.p0 + m) * rows_e + r0 + q * 8) =
                    *QML_PTR_CAST(const uint4 *, stg + rr * 256 + ((q ^ (rr & 7)) << 4));
        }
        __syncwarp();
    }
    if (t == 0)
    {
        __threadfence();
        if (atomicAdd(&gu_ctr[1], 1) == QML_CAST(int, gridDim.x) - 1)
            gu_ctr[0] = 0, gu_ctr[1] = 0, __threadfence();
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : dn_k
//moe_run_long's down (CUTLASS's epilogue by TMA store): wide_k's down tiles (chunk rows x 256 output columns of both 128-row
//parts), counter and NST-stage ring, 288 threads; warpgroup w writes its 64 rows x 256 columns as bf16 into its 32 KB staging
//buffer in the 128-byte swizzle (four 64-column boxes), then its thread 0 issues the four TMA stores to yb and the warpgroup
//goes on with the next tile while they drain (the buffer is written again once the stores have read it). Padding rows of the
//chunk are stored too (they are the chunk's own rows; no one reads them). Products and their order over K as wide_k's
//  in: tw — down weights (bf16, box 64 x 128); ty — yb (bf16, box 64 x 64, 128-byte swizzle); rows_e; K; tiles; chunks, meta
// out: none
//------------------------------------------------------------
__device__ int dn_ctr[2];                                            // next tile, CTAs done (the last CTA sets them back)

template <int NST>
__global__ void __launch_bounds__(288, 1) dn_k(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap ty, int rows_e, int K, int tiles, const chunk_t * chunks,
                                               const int * meta)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr uint32_t w_b = BM * 128, st_b = 3 * w_b, y_b = 64 * 256 * 2;
    qml_tensor_griddep_wait();
    const int n_tiles = __ldg(meta) * tiles;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[NST], empty[NST], tfull[2], tfree[2];
    __shared__ int tq[2];
    const int t = threadIdx.x, nks = K / BK;
    if (t == 0)
    {
        for (int s = 0; s < NST; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 2);
        for (int q = 0; q < 2; q++)
            mbar_init(&tfull[q], 1), mbar_init(&tfree[q], 2);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (t >= 256)
    {
        if (t == 256)
        {
            int it = 0;
            for (int n = 0;; n++)
            {
                const int q = n & 1, tile = atomicAdd(&dn_ctr[0], 1);
                if (n >= 2)
                    mbar_wait(&tfree[q], (n / 2 - 1) & 1);
                tq[q] = tile < n_tiles ? tile : -1;
                mbar_arrive(&tfull[q]);
                if (tile >= n_tiles)
                    break;
                const chunk_t ck = chunks[tile / tiles];
                const int grow0 = ck.e * rows_e + (tile % tiles) * 2 * BM;
                for (int ks = 0; ks < nks; ks++, it++)
                {
                    const int s = it % NST;
                    if (it >= NST)
                        mbar_wait(&empty[s], (it / NST - 1) & 1);
                    uint8_t * sb = base + s * st_b;
                    mbar_expect(&full[s], st_b);
                    tma2d(sb, &tw, ks * BK, grow0, &full[s]);
                    tma2d(sb + w_b, &tw, ks * BK, grow0 + BM, &full[s]);
                    tma2d(sb + 2 * w_b, &tx, ks * BK, ck.p0, &full[s]);
                }
            }
        }
        return;
    }
    const int w = t >> 7, lane = t & 31, wr = (t >> 5) & 3;
    const bool lead = (t & 127) == 0;
    uint8_t * yst = base + NST * st_b + w * y_b;                     // the warpgroup's staging buffer: 4 boxes of 64 rows x 128 bytes
    int it = 0;
    for (int n = 0;; n++)
    {
        const int q = n & 1;
        mbar_wait(&tfull[q], (n / 2) & 1);
        const int tile = tq[q];
        asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");
        if (lead)
            mbar_arrive(&tfree[q]);
        if (tile < 0)
            break;
        const chunk_t ck = chunks[tile / tiles];
        const int r0 = (tile % tiles) * 2 * BM;
        if (w * 64 >= ck.n)
        {
            for (int ks = 0; ks < nks; ks++, it++)
            {
                const int s = it % NST;
                mbar_wait(&full[s], (it / NST) & 1);
                if (lead)
                    mbar_arrive(&empty[s]);
            }
            continue;
        }
        float acc0[64], acc1[64];
#pragma unroll
        for (int j = 0; j < 64; j++)
            acc0[j] = 0.0f, acc1[j] = 0.0f;
        for (int ks = 0; ks < nks; ks++, it++)
        {
            const int s = it % NST;
            mbar_wait(&full[s], (it / NST) & 1);
            const uint8_t * b0 = base + s * st_b, * b1 = b0 + w_b, * a = b0 + 2 * w_b + w * 64 * 128;
            wg_fence();
#pragma unroll
            for (int k = 0; k < BK / 16; k++)
            {
                const uint32_t sc = QML_CAST(uint32_t, (ks | k) != 0);
                wg_mma<128>(acc0, wdesc(a + 32 * k), wdesc(b0 + 32 * k), sc);
                wg_mma<128>(acc1, wdesc(a + 32 * k), wdesc(b1 + 32 * k), sc);
            }
            wg_commit();
            wg_wait<1>();
            if (ks && lead)
                mbar_arrive(&empty[(it - 1) % NST]);
        }
        wg_wait<0>();
        if (lead)
        {
            mbar_arrive(&empty[(it - 1) % NST]);
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the last tile's stores have read the buffer
        }
        asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");
        // accumulator j: row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), column 8 (j / 4) + 2 (lane % 4) (+ 128 for the second
        // part); box b = column / 64, in it row r at r 128 bytes, 16-byte piece (column % 64 / 8) ^ (r % 8)
#pragma unroll
        for (int j = 0; j < 64; j += 2)
        {
            const int r = wr * 16 + (lane >> 2) + ((j & 2) ? 8 : 0), c = 8 * (j >> 2) + 2 * (lane & 3);
#pragma unroll
            for (int part = 0; part < 2; part++)
            {
                const int col = c + part * 128, b = col >> 6, cc = col & 63;
                *QML_PTR_CAST(uint32_t *, yst + b * 8192 + r * 128 + ((((cc >> 3) ^ (r & 7))) << 4) + (cc & 7) * 2) =
                    part ? pk(acc1[j], acc1[j + 1]) : pk(acc0[j], acc0[j + 1]);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");
        if (lead)
        {
#pragma unroll
            for (int b = 0; b < 4; b++)
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(&ty), "r"(r0 + 64 * b),
                             "r"(ck.p0 + 64 * w), "r"(sa(yst + b * 8192)) : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }
    if (lead)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");     // every store done before the CTA leaves
    if (t == 0)
    {
        __threadfence();
        if (atomicAdd(&dn_ctr[1], 1) == QML_CAST(int, gridDim.x) - 1)
            dn_ctr[0] = 0, dn_ctr[1] = 0, __threadfence();
    }
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : smem_of
//dynamic shared memory of a kernel instance (with the 1024-byte alignment slack)
//  in: T, NP, NSL templates
// out: bytes
//------------------------------------------------------------
template <int T, int NP, int NSL> constexpr size_t smem_of()
{
    return 2 * (step_t<T>::step / 64) * NP * BK * 2 + NSL * (2 * BM * 128) + 2 * (2 * BM * step_t<T>::pitch) + 1024;
}

//------------------------------------------------------------
//Func : launch_t
//one kernel instance; NSL is the largest of 3, 2, 1 slots that fits the device's shared memory (3 only with two or more
//quarters per step)
//  in: GU, NP, T; as moe_launch_fn
// out: status (QML_TENSOR_E_SPACE: does not fit even with one slot)
//------------------------------------------------------------
template <bool GU, int NP, int T, int NSL>
qml_tensor_status_t launch_nsl(const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K, int tiles, int n_ctas,
                           const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    constexpr size_t sm = smem_of<T, NP, NSL>();
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(moe_k<T, GU, NP, NSL>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
    {
        cudaGetLastError();
        return QML_TENSOR_E_SPACE;
    }
    moe_k<T, GU, NP, NSL><<<QML_CAST(unsigned, n_ctas), 288, sm, st>>>(tx, tw0, tw1, rows_e, K, tiles, chunks, meta, act, y);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
//------------------------------------------------------------
//Func : launch_bf16
//one bf16_k instance with 4 stages
//  in: GU, NP; as moe_launch_fn
// out: status
//------------------------------------------------------------
template <bool GU, int NP>
qml_tensor_status_t launch_bf16(const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K, int tiles, int n_ctas,
                            const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    constexpr int NST = 4;
    constexpr size_t sm = NST * (2 * BM * 128 + NP * BK * 2) + 1024;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(bf16_k<GU, NP, NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
    {
        cudaGetLastError();
        return QML_TENSOR_E_SPACE;
    }
    return qml_tensor_launch(bf16_k<GU, NP, NST>, dim3(QML_CAST(unsigned, n_ctas)), dim3(288), sm, st, tx, tw0, tw1, rows_e, K, tiles, chunks, meta, act, y) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}
//------------------------------------------------------------
//Func : launch_wide
//one wide_k instance with 4 stages (H200 time_moe, ms per layer at 2,454 rows, 4 / 3 / 2 stages: 0.757 / 0.795 / 0.963)
//  in: GU; as moe_launch_fn
// out: status
//------------------------------------------------------------
template <bool GU, bool YB = false>
qml_tensor_status_t launch_wide(const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K, int tiles, int n_ctas,
                            const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st, __nv_bfloat16 * yb = nullptr)
{
    constexpr int NST = 4;
    constexpr size_t sm = NST * (3 * BM * 128) + 1024;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(wide_k<GU, NST, YB>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
    {
        cudaGetLastError();
        return QML_TENSOR_E_SPACE;
    }
    // persistent: one CTA an SM at most (the tiles in use are known on the device only)
    static const int sms = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 1;
    }();
    return qml_tensor_launch(wide_k<GU, NST, YB>, dim3(QML_CAST(unsigned, std::min(n_ctas, sms))), dim3(288), sm, st, tx, tw0, tw1, rows_e, K, tiles, chunks, meta, act, y, yb) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}
template <bool GU, int NP, int T>
qml_tensor_status_t launch_t(const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K, int tiles, int n_ctas,
                         const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
    static const size_t limit = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        return QML_CAST(size_t, v);
    }();
    // a step's gathered rows are freed NSL - 1 quarters after its last one: with fewer quarters per step than that the
    // producer waits for a step the MMAs cannot reach (BF16: one quarter per step, at most 2 slots)
    if (step_t<T>::step / 64 >= 2 && smem_of<T, NP, 3>() + 1024 <= limit)
        return launch_nsl<GU, NP, T, 3>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
    if (smem_of<T, NP, 2>() + 1024 <= limit)
        return launch_nsl<GU, NP, T, 2>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
    if (smem_of<T, NP, 1>() + 1024 <= limit)
        return launch_nsl<GU, NP, T, 1>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
    return QML_TENSOR_E_SPACE;
}

//------------------------------------------------------------
//Func : launch_np
//moe_run's launcher: the weight type's and chunk width's kernel
//  in: as moe_launch_fn
// out: status
//------------------------------------------------------------
qml_tensor_status_t launch_np(bool gu, int np, int type, const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1, int rows_e, int K,
                          int tiles, int n_ctas, const chunk_t * chunks, const int * meta, __nv_bfloat16 * act, float * y, cudaStream_t st)
{
#define QML_SM90_T(GU, NP, TT) \
    case TT: return launch_t<GU, NP, TT>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
#define QML_SM90_TYPES(GU, NP)       \
    switch (type)                  \
    {                              \
        QML_SM90_T(GU, NP, QML_TENSOR_T_Q3_K) \
        QML_SM90_T(GU, NP, QML_TENSOR_T_Q4_K) \
        QML_SM90_T(GU, NP, QML_TENSOR_T_Q5_K) \
        QML_SM90_T(GU, NP, QML_TENSOR_T_Q6_K) \
        QML_SM90_T(GU, NP, QML_TENSOR_T_Q4_0) \
        QML_SM90_T(GU, NP, QML_TENSOR_T_Q8_0) \
    case QML_TENSOR_T_BF16: return launch_bf16<GU, NP>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st); \
    default: return QML_TENSOR_E_ARG;  \
    }
    if (np == 128)   // BF16 only (sm90_moe_ffn)
        return type != QML_TENSOR_T_BF16 ? QML_TENSOR_E_ARG
               : gu ? launch_wide<true>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st)
                    : launch_wide<false>(tx, tw0, tw1, rows_e, K, tiles, n_ctas, chunks, meta, act, y, st);
    if (gu)
    {
        if (np == 16)
            QML_SM90_TYPES(true, 16)
        if (np == 32)
            QML_SM90_TYPES(true, 32)
        QML_SM90_TYPES(true, 64)
    }
    if (np == 16)
        QML_SM90_TYPES(false, 16)
    if (np == 32)
        QML_SM90_TYPES(false, 32)
    QML_SM90_TYPES(false, 64)
#undef QML_SM90_TYPES
#undef QML_SM90_T
}

//------------------------------------------------------------
//Func : wsum_b_k
//wsum_k over down values stored as bf16 (moe_run_long): sum[t][i] = w[t][0] y[row(t, 0)][i] + ... (each product rounded,
//slot order)
//  in: yb [rows][hidden] bf16 (8-byte aligned rows); gidx; k; wsum, wsum_nb1, wsum_nb2 (bytes); hidden (a multiple of 4); sum,
//      sum_nb1 (bytes)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) wsum_b_k(const __nv_bfloat16 * yb, const int * gidx, int k, const float * wsum, size_t wsum_nb1, size_t wsum_nb2,
                                                int hidden, float * sum, size_t sum_nb1)
{
    qml_tensor_griddep_wait();
    const int t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i >= hidden)
        return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = 0; j0 < k; j0 += k_wsum_ahead)
    {
        float wv[k_wsum_ahead];
        uint2 yv[k_wsum_ahead];
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
        {
            const int j = j0 + q < k ? j0 + q : j0;   // past the last slot: slot j0 again (not used)
            wv[q] = *QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, wsum) + QML_CAST(size_t, t) * wsum_nb2 + QML_CAST(size_t, j) * wsum_nb1);
            yv[q] = *QML_PTR_CAST(const uint2 *, yb + QML_CAST(size_t, gidx[t * k + j]) * hidden + i);
        }
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
            if (j0 + q < k)
            {
                const float y4[4] = {__uint_as_float(yv[q].x << 16), __uint_as_float(yv[q].x & 0xffff0000u), __uint_as_float(yv[q].y << 16),
                                     __uint_as_float(yv[q].y & 0xffff0000u)};
#pragma unroll
                for (int c = 0; c < 4; c++)
                    s[c] = j0 + q ? __fadd_rn(s[c], __fmul_rn(wv[q], y4[c])) : __fmul_rn(wv[q], y4[c]);
            }
    }
    *QML_PTR_CAST(float4 *, QML_PTR_CAST(float *, QML_PTR_CAST(char *, sum) + QML_CAST(size_t, t) * sum_nb1) + i) = make_float4(s[0], s[1], s[2], s[3]);
}

//------------------------------------------------------------
//Func : rank_k
//moe_run_long's routing, step 1: each entry's (token t, slot j) rank among its expert's entries. A block takes k_rank_per
//entries: ranks inside the block by shared-memory atomics, then one global atomic on cnt (zero before) per expert the block
//has (FlashInfer / TensorRT-LLM routingIndicesCoop's counting; a thread per entry on global atomics took 23 us for 81,620
//entries). The order of an expert's rows is free: a row's values do not depend on it
//  in: ids, ids_nb1 (bytes); k; n — entries; n_expert (at most k_max_expert); cnt [n_expert]; gidx (out) [n]: the ranks
// out: none
//------------------------------------------------------------
constexpr int k_rank_threads = 512, k_rank_each = 4, k_rank_per = k_rank_threads * k_rank_each;
__global__ void __launch_bounds__(k_rank_threads) rank_k(const int32_t * ids, size_t ids_nb1, int k, int n, int n_expert, int * cnt, int * gidx)
{
    __shared__ int lc[k_max_expert];
    qml_tensor_griddep_wait();
    for (int e = threadIdx.x; e < n_expert; e += k_rank_threads)
        lc[e] = 0;
    __syncthreads();
    int ex[k_rank_each], lr[k_rank_each];
#pragma unroll
    for (int j = 0; j < k_rank_each; j++)
    {
        const int i = blockIdx.x * k_rank_per + j * k_rank_threads + threadIdx.x;
        ex[j] = -1;
        if (i < n)
        {
            ex[j] = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4);
            lr[j] = atomicAdd(&lc[ex[j]], 1);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += k_rank_threads)
        if (lc[e])
            lc[e] = atomicAdd(&cnt[e], lc[e]);                  // the block's first rank in the expert
    __syncthreads();
#pragma unroll
    for (int j = 0; j < k_rank_each; j++)
        if (ex[j] >= 0)
            gidx[blockIdx.x * k_rank_per + j * k_rank_threads + threadIdx.x] = lc[ex[j]] + lr[j];
}

//------------------------------------------------------------
//Func : chunks_k
//step 2 (one CTA, thread per expert): route_k's padded rows (multiples of np), chunk table and meta from the counts
//  in: n_expert (at most the CTA's threads); np; cnt; base (out) [n_expert]: each expert's first row; chunks (out);
//      meta (out): chunks, gathered rows
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(1024) chunks_k(int n_expert, int np, const int * cnt, int * base, chunk_t * chunks, int * meta)
{
    __shared__ int wsum[32][2];
    qml_tensor_griddep_wait();
    const int e = threadIdx.x, lane = e & 31, wi = e >> 5;
    const int c = e < n_expert ? cnt[e] : 0, nch = (c + np - 1) / np;
    int r = nch * np, q = nch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        const int r2 = __shfl_up_sync(0xffffffffu, r, o), q2 = __shfl_up_sync(0xffffffffu, q, o);
        if (lane >= o)
            r += r2, q += q2;
    }
    if (lane == 31)
        wsum[wi][0] = r, wsum[wi][1] = q;
    __syncthreads();
    int ro = 0, qo = 0;
    for (int w = 0; w < wi; w++)
        ro += wsum[w][0], qo += wsum[w][1];
    if (e < n_expert)
    {
        const int b = ro + r - nch * np, cb = qo + q - nch;
        base[e] = b;
        for (int j = 0; j < nch; j++)
            chunks[cb + j] = { e, b + j * np, min(np, c - j * np), 0 };
    }
    if (e == QML_CAST(int, blockDim.x) - 1)
        meta[0] = qo + q, meta[1] = ro + r;
}

//------------------------------------------------------------
//Func : row_k
//step 3 (thread per entry): the entry's gathered row = its expert's first row + its rank, and that row's token
//  in: ids, ids_nb1; k; n; base; gidx (in: ranks, out: rows); rowtok (out) [rows]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) row_k(const int32_t * ids, size_t ids_nb1, int k, int n, const int * base, int * gidx, int * rowtok)
{
    qml_tensor_griddep_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        const int r = gidx[i] + base[*QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4)];
        gidx[i] = r, rowtok[r] = i / k;
    }
}

//------------------------------------------------------------
//Func : tob_k
//block t: token t's input row as bf16 (the values gather_k writes into each of the token's gathered rows)
//  in: in, in_nb2 (bytes); hidden (a multiple of 4); xb (out) [n_tok][hidden]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) tob_k(const float * in, size_t in_nb2, int hidden, __nv_bfloat16 * xb)
{
    qml_tensor_griddep_wait();
    const float4 * x = QML_PTR_CAST(const float4 *, QML_PTR_CAST(const char *, in) + QML_CAST(size_t, blockIdx.x) * in_nb2);
    uint2 * o = QML_PTR_CAST(uint2 *, xb + QML_CAST(size_t, blockIdx.x) * hidden);
    for (int i = threadIdx.x; i < hidden / 4; i += blockDim.x)
    {
        const float4 v = x[i];
        o[i] = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
    }
}

//------------------------------------------------------------
//Func : moe_run_long
//moe_run for BF16 experts with the GEMM results as bf16 values (c_type QML_TENSOR_T_BF16: the long passes without batch
//invariance; other bits than moe_run's fp32 down values): route into chunks of 128 rows, gather, gate.up and down on wide_k
//(gate.up on gu_k, which copies each chunk row from its token's row; down into bf16 values), the weighted sum (wsum_b_k)
//  in: m; f (BF16 weights, at least 64 rows an expert on average); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t moe_run_long(moe_state * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st)
{
    const int E = QML_CAST(int, f->hidden), F = QML_CAST(int, f->width), NE = QML_CAST(int, f->n_expert), k = QML_CAST(int, f->k_used), T = QML_CAST(int, f->n_tokens);
    constexpr int NP = 128;
    // bf16 input rows (in_type) are the token rows gu_k copies from as they are
    const bool in_bf = f->in_type == QML_TENSOR_T_BF16;
    if ((in_bf && f->in_nb2 != QML_CAST(size_t, E) * 2) || (!in_bf && f->in_type != QML_TENSOR_T_F32))
        return QML_TENSOR_E_ARG;
    const int rows_cap = T * k + NE * NP, chunks_cap = (T * k + NP - 1) / NP + NE;
    // workspace: gidx [T k], chunks, meta, counts and first rows [NE], each row's token [rows_cap], the token rows bf16 [T][E],
    // act bf16 [rows_cap][F], yb bf16 [rows_cap][E]
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t o_chunks = al(QML_CAST(size_t, T) * QML_CAST(size_t, k) * 4), o_meta = o_chunks + al(QML_CAST(size_t, chunks_cap) * sizeof(chunk_t)),
                 o_cnt = o_meta + 256, o_base = o_cnt + al(QML_CAST(size_t, NE) * 4), o_tok = o_base + al(QML_CAST(size_t, NE) * 4),
                 o_xb = o_tok + al(QML_CAST(size_t, rows_cap) * 4), o_act = o_xb + al(QML_CAST(size_t, T) * QML_CAST(size_t, E) * 2),
                 o_yb = o_act + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, F) * 2),
                 need = o_yb + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, E) * 2);
    std::lock_guard<std::mutex> lk(m->mu);
    if (m->ws_bytes < need)
    {
        if (m->ws)
            cudaFree(m->ws);
        m->ws = nullptr, m->ws_bytes = 0;
        if (cudaMalloc(&m->ws, need) != cudaSuccess)
        {
            cudaGetLastError();
            m->ws = nullptr;
            return QML_TENSOR_E_SPACE;
        }
        m->ws_bytes = need;
    }
    uint8_t * w = QML_PTR_CAST(uint8_t *, m->ws);
    int * gidx = QML_CAST(int *, QML_CAST(void *, w)), * meta = QML_CAST(int *, QML_CAST(void *, w + o_meta));
    int * cnt = QML_CAST(int *, QML_CAST(void *, w + o_cnt)), * ebase = QML_CAST(int *, QML_CAST(void *, w + o_base));
    if (cudaMemsetAsync(cnt, 0, QML_CAST(size_t, NE) * 4, st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    chunk_t * chunks = QML_CAST(chunk_t *, QML_CAST(void *, w + o_chunks));
    int * rowtok = QML_CAST(int *, QML_CAST(void *, w + o_tok));
    __nv_bfloat16 * xb = in_bf ? QML_CAST(__nv_bfloat16 *, QML_CAST(void *, QML_CONST_CAST(float *, f->in))) : QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_xb));
    __nv_bfloat16 * act = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_act));
    __nv_bfloat16 * yb = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_yb));
    CUtensorMap ta, ty;
    if (!encode(&ta, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, act, QML_CAST(uint64_t, F), QML_CAST(uint64_t, rows_cap), QML_CAST(uint64_t, F) * 2, BK, NP, true) ||
        !encode(&ty, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, yb, QML_CAST(uint64_t, E), QML_CAST(uint64_t, rows_cap), QML_CAST(uint64_t, E) * 2, BK, 64, true))
        return QML_TENSOR_E_CUDA;
    auto wmap = [&](const void * p, uint64_t nb1, uint64_t rows, const CUtensorMap ** out) {
        const auto key = std::make_tuple(p, nb1, QML_CAST(uint32_t, rows) | 0x80000000u);
        auto it = m->wmaps.find(key);
        if (it == m->wmaps.end())
        {
            CUtensorMap tm;
            if (!encode(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, QML_CAST(const void *, p)), nb1 / 2, rows, nb1, BK, BM, true))
                return false;
            it = m->wmaps.emplace(key, tm).first;
        }
        *out = &it->second;
        return true;
    };
    const CUtensorMap * tg = nullptr, * tu = nullptr, * td = nullptr;
    if (!wmap(f->gate, f->gate_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, F), &tg) || !wmap(f->up, f->up_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, F), &tu) ||
        !wmap(f->down, f->down_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, E), &td))
        return QML_TENSOR_E_CUDA;
    const int n = T * k;
    if (qml_tensor_launch(rank_k, dim3(QML_CAST(unsigned, (n + k_rank_per - 1) / k_rank_per)), dim3(k_rank_threads), 0, st, f->ids, f->ids_nb1, k, n, NE, cnt,
                          gidx) != cudaSuccess ||
        qml_tensor_launch(chunks_k, dim3(1), dim3(1024), 0, st, NE, NP, QML_CAST(const int *, cnt), ebase, chunks, meta) != cudaSuccess ||
        qml_tensor_launch(row_k, dim3(QML_CAST(unsigned, (n + 255) / 256)), dim3(256), 0, st, f->ids, f->ids_nb1, k, n, QML_CAST(const int *, ebase), gidx,
                          rowtok) != cudaSuccess ||
        (!in_bf && qml_tensor_launch(tob_k, dim3(QML_CAST(unsigned, T)), dim3(256), 0, st, f->in, f->in_nb2, E, xb) != cudaSuccess))
        return QML_TENSOR_E_CUDA;
    const int tg_n = F / BM, td_n = E / (2 * BM);
    constexpr int NST = 4;
    constexpr size_t sm = NST * (3 * BM * 128) + 8 * 4096 + 1024;    // ring, the warps' epilogue buffers, alignment
    const bool gu_set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(gu_k<NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    static const int sms = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 1;
    }();
    if (!gu_set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    qml_tensor_status_t r = qml_tensor_launch(gu_k<NST>, dim3(QML_CAST(unsigned, std::min(chunks_cap * tg_n, sms))), dim3(384), sm, st, *tg, *tu, F, E, tg_n,
                                              QML_CAST(const chunk_t *, chunks), QML_CAST(const int *, meta), act, QML_CAST(const __nv_bfloat16 *, xb),
                                              QML_CAST(const int *, rowtok)) == cudaSuccess
                                ? QML_TENSOR_OK
                                : QML_TENSOR_E_CUDA;
    // down (dn_k: 3 stages and the two staging buffers in 227 KB)
    constexpr int DST = 3;
    constexpr size_t dsm_b = DST * (3 * BM * 128) + 2 * (64 * 256 * 2) + 1024;
    const bool dn_set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(dn_k<DST>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, dsm_b)) == cudaSuccess; });
    if (r != QML_TENSOR_OK)
        return r;
    if (!dn_set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    if (qml_tensor_launch(dn_k<DST>, dim3(QML_CAST(unsigned, std::min(chunks_cap * td_n, sms))), dim3(288), dsm_b, st, ta, *td, ty, E, F, td_n,
                          QML_CAST(const chunk_t *, chunks), QML_CAST(const int *, meta)) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return qml_tensor_launch(wsum_b_k, dim3(QML_CAST(unsigned, T), QML_CAST(unsigned, (E / 4 + 255) / 256)), dim3(256), 0, st, QML_CAST(const __nv_bfloat16 *, yb),
                             QML_CAST(const int *, gidx), k, f->wsum, f->wsum_nb1, f->wsum_nb2, E, f->sum, f->sum_nb1) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : device_ok
// out: the current device is compute capability 9.0 (the sm_90a code of this file)
//------------------------------------------------------------
bool device_ok()
{
    int dev = 0, ma = 0, mi = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    return ma == 9 && mi == 0;
}

} // namespace

//------------------------------------------------------------
//Func : sm90_moe_create / sm90_moe_destroy / sm90_moe_supported / sm90_moe_ffn
//  in: as qml_device_sm90.h
// out: as qml_device_sm90.h
//------------------------------------------------------------
qml_tensor_status_t sm90_moe_create(void ** out)
{
    if (!out)
        return QML_TENSOR_E_ARG;
    *out = new moe_state();
    return QML_TENSOR_OK;
}
void sm90_moe_destroy(void * p)
{
    moe_state * m = QML_PTR_CAST(moe_state *, p);
    if (!m)
        return;
    if (m->ws)
        cudaFree(m->ws);
    delete m;
}
int sm90_moe_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width, int quant)
{
    static const bool dev = device_ok();
    return dev && quant == 0 && moe_types_ok(gate_type, up_type, down_type, hidden, width) ? 1 : 0;
}
qml_tensor_status_t sm90_moe_ffn(void * m, const qml_tensor_moe_ffn_t * f, int quant, cudaStream_t st)
{
    if (!m || !moe_args_ok(f) || !sm90_moe_supported(f->gate_type, f->up_type, f->down_type, f->hidden, f->width, quant))
        return QML_TENSOR_E_ARG;
    // chunks of 128 rows (wide_k) only when every weight is BF16
    const bool bf16 = f->gate_type == QML_TENSOR_T_BF16 && f->up_type == QML_TENSOR_T_BF16 && f->down_type == QML_TENSOR_T_BF16;
    // bf16 GEMM results asked for (no batch invariance) and chunks of 128 rows on average: the long-pass flow (bf16 input rows
    // too: in_type); moe_run reads fp32 rows
    if (bf16 && f->c_type == QML_TENSOR_T_BF16 && f->n_tokens * f->k_used >= 64 * f->n_expert && f->hidden % (2 * BM) == 0 && f->width % BM == 0)
        return moe_run_long(QML_PTR_CAST(moe_state *, m), f, st);
    if (f->in_type != QML_TENSOR_T_F32)
        return QML_TENSOR_E_ARG;
    return moe_run(QML_PTR_CAST(moe_state *, m), f, launch_np, st, true, bf16 ? 128 : 64);
}
