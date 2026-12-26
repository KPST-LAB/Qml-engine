// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_dense.cu — the H200 module's dense product of a decode step's few token rows (the device
// set's dense entries; arguments as qml_tensor_dense_call_t): bf16 weight, bf16 token rows, fp32 results. The layout of the
// reference engine's 32-row GEMM (cuBLAS nvjet on sm_90, vLLM F.linear): a CTA takes 64
// weight rows and all token rows (8 / 16 / 32 / 64), K in steps of 64 through a TMA pipeline of k_stages stages (weight box
// 64 x 64, token box 64 x NT, 128-byte swizzle), one consumer warpgroup with WGMMA m64nNTk16 (fp32 sums), one producer warp.
// The producer issues the first stages' weight tiles before the wait for the previous kernel (weights: nothing in the step
// writes them), the token tiles after it. A weight of few row blocks splits K over split CTAs (sums in any order: the decode
// step's any_order mode only): fp32 atomic adds into the output, a storing call of fewer than k_store_blocks row blocks zeroing
// its output first (taken only for more than k_store_tokens token rows); a storing call of more row blocks sums its parts in a
// cluster (dense_k). Past 32 token rows, and for 16,384 .. 256 x SMs weight rows, dense_swap_k: the token rows are the MMA's M
// and a tile of weight rows its N, sized so the tiles fill the SMs (the GEMM library's small-batch layout). H200 Qwen4, the router's 256 x
// 2048 (4 blocks), graph us against the tensor library's plan, alternating A/B pairs: 32 concurrent -592 / -588, and on top
// of z and the attention output on this kernel -315 / -415; 16 concurrent +181 / +81, +86 / +225 (the zeroing pass ends
// the step's PDL chain at every layer); a cluster adding up in rank order instead: 32 -224 / -212, 16 +268 / +211.
// H200 alone, 32 rows, us (this / tensor library plan /
// cuBLAS): 8192 x 2048 10.4 / 15.6 / 10.8, 2048 x 4096 (adding, 4 splits) 7.7 / 10.0 / 8.5.
#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm90/qml_device_sm90.h"
#include "device/common/qml_device_moe.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

namespace
{
constexpr int k_stages = 8;           // dense_k: pipeline stages (8 x (8 KB + NT x 128 bytes))
constexpr uint32_t k_rows = 64;       // dense_k: weight rows a CTA
constexpr uint32_t k_ctas = 128;      // dense_split: CTAs an adding call aims at (132 SMs)
constexpr uint32_t k_store_blocks = 32; // sm90_dense_supported: a storing call of fewer row blocks is taken above k_store_tokens
constexpr uint32_t k_store_tokens = 16; //   token rows
constexpr uint32_t k_split_max = 8;   // dense_split: most CTAs of a storing call's cluster (K parts summed through shared memory)

//------------------------------------------------------------
//Func : cluster_sync / ld_cluster4
//all threads of all CTAs of the cluster: arrive (release) and wait (acquire); the 4 floats at a shared address (16-byte
//aligned) of CTA q
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ void cluster_sync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ float4 ld_cluster4(uint32_t a, uint32_t q)
{
    uint32_t r;
    float4 v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(q));
    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r) : "memory");
    return v;
}

//------------------------------------------------------------
//Func : dwdesc
//the WGMMA descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned atom base plus the k offset)
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t dwdesc(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

//------------------------------------------------------------
//Func : dwg_mma
//one wgmma.mma_async m64nNk16 f32 += bf16 x bf16 (A and B from shared memory, both K-major); scale 0 starts the sum
//  in: d (in/out) — N / 2 accumulators; da, db — descriptors; sc
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void dwg_mma(float * d, uint64_t da, uint64_t db, uint32_t sc);
template <> __device__ __forceinline__ void dwg_mma<8>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void dwg_mma<16>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void dwg_mma<32>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void dwg_mma<64>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,"
                 "%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
                   "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
                   "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                   "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}

//------------------------------------------------------------
//Func : dwg_fence / dwg_commit / dwg_wait
//wgmma.fence before the first MMA on shared memory others wrote; close the issued MMAs as a group; wait until at most W
//groups are pending
//  in: none (W template)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void dwg_fence()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void dwg_commit()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
template <int W> __device__ __forceinline__ void dwg_wait()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(W) : "memory");
#endif
}

//------------------------------------------------------------
//Func : dense_k
//see the file comment. Grid (weight row blocks of 64, split); 160 threads: warps 0-3 the consumer warpgroup, warp 4 the
//producer. Split s takes K steps s * per .. (s + 1) * per - 1 of 64 values. A storing call of k_store_blocks row blocks or more:
//the split CTAs are a cluster along y, each leaves its sums in its shared memory, then CTA q sums the groups of 4 rows q, q +
//split, .. of the block over the CTAs in rank order (distributed shared memory) and stores them (no zeroed output, no atomics:
//the PDL chain stays whole; B200's form); fewer row blocks: atomic adds into the output the caller zeroed
//  in: tw — weight (bf16, box 64 x 64); tx — token rows (bf16, box 64 x NT); n, k; n_tokens; split (> 1: the cluster for a
//      storing call of k_store_blocks row blocks or more, else atomic adds); op — QML_TENSOR_MV_STORE or ADD; out, out_ld (floats)
// out: none
//------------------------------------------------------------
template <int NT>
__global__ void __launch_bounds__(160, 1) dense_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, uint32_t n, uint32_t k,
                                                 uint32_t n_tokens, uint32_t split, uint32_t op, float * out, size_t out_ld)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr uint32_t RB = k_rows, WB = RB * 64 * 2, XB = NT * 64 * 2, SB = WB + XB, NC = 128;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[k_stages], empty[k_stages];
    const int t = QML_CAST(int, threadIdx.x), r0 = QML_CAST(int, blockIdx.x * RB);
    const int nk_all = QML_CAST(int, k / 64), per = (nk_all + QML_CAST(int, split) - 1) / QML_CAST(int, split);
    const int k0 = QML_CAST(int, blockIdx.y) * per, nks = max(0, min(per, nk_all - k0));
    if (t == 0)
    {
        for (int s = 0; s < k_stages; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    float acc[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; j++)
        acc[j] = 0.0f;
    const int lane = t & 31, wr = t >> 5;
    const bool clus = split > 1 && op == QML_TENSOR_MV_STORE && n >= k_store_blocks * k_rows;
    if (t >= QML_CAST(int, NC))
    {
        if (t == QML_CAST(int, NC))
        {
            // the first stages' weight tiles before the wait (weights: nothing in the step writes them), then the token tiles
            const int pre = min(nks, k_stages);
            for (int ks = 0; ks < pre; ks++)
            {
                mbar_expect(&full[ks], SB);
                tma2d(base + ks * SB, &tw, (k0 + ks) * 64, r0, &full[ks]);
            }
            qml_tensor_griddep_wait();
            for (int ks = 0; ks < pre; ks++)
                tma2d(base + ks * SB + WB, &tx, (k0 + ks) * 64, 0, &full[ks]);
            for (int ks = pre; ks < nks; ks++)
            {
                const int s = ks % k_stages;
                mbar_wait(&empty[s], ((ks / k_stages) - 1) & 1);
                mbar_expect(&full[s], SB);
                tma2d(base + s * SB, &tw, (k0 + ks) * 64, r0, &full[s]);
                tma2d(base + s * SB + WB, &tx, (k0 + ks) * 64, 0, &full[s]);
            }
        }
        if (!clus)
            return;
    }
    else
    {
        qml_tensor_griddep_wait();                                       // before the output is read or written
        for (int ks = 0; ks < nks; ks++)
        {
            const int s = ks % k_stages;
            mbar_wait(&full[s], (ks / k_stages) & 1);
            dwg_fence();
            const uint8_t * a = base + s * SB, * b = a + WB;
#pragma unroll
            for (int kk = 0; kk < 4; kk++)
                dwg_mma<NT>(acc, dwdesc(a + 32 * kk), dwdesc(b + 32 * kk), QML_CAST(uint32_t, (ks | kk) != 0));
            dwg_commit();
            dwg_wait<1>();
            if (ks > 0 && lane == 0)
                mbar_arrive(&empty[(ks - 1) % k_stages]);
        }
        dwg_wait<0>();
        // accumulator j of a warpgroup thread: weight row 16 warp + lane / 4 (+ 8 for j % 4 >= 2), token 8 (j / 4) + 2 (lane % 4) + j % 2
        const int rl = wr * 16 + (lane >> 2);
        float * red = QML_PTR_CAST(float *, base);                       // clus: this CTA's sums [token][RB rows] (the stages are done)
#pragma unroll
        for (int j = 0; j < NT / 2; j++)
        {
            const uint32_t rb = QML_CAST(uint32_t, rl + ((j & 2) ? 8 : 0)), row = QML_CAST(uint32_t, r0) + rb, col = QML_CAST(uint32_t, 8 * (j >> 2) + 2 * (lane & 3) + (j & 1));
            if (col >= n_tokens)
                continue;
            if (clus)
                red[col * RB + rb] = nks > 0 ? acc[j] : 0.f;
            else if (nks > 0 && row < n)
            {
                float * o = out + col * out_ld + row;
                if (split > 1)
                    atomicAdd(o, acc[j]);
                else
                    *o = op == QML_TENSOR_MV_ADD ? __fadd_rn(*o, acc[j]) : acc[j];
            }
        }
        if (!clus)
            return;
    }
    // the cluster's CTAs (one per K part): CTA q sums the groups of 4 rows g = q, q + split, .. of the block for every token, the
    // parts' values all asked for first, then added in rank order
    cluster_sync();
    if (t < QML_CAST(int, NC))
    {
        const uint32_t q = blockIdx.y, own = sa(base), cnt = RB / 4 * n_tokens;
        for (uint32_t g = QML_CAST(uint32_t, t) * split + q; g < cnt; g += NC * split)
        {
            const uint32_t tok = g / (RB / 4), rb = g % (RB / 4) * 4;
            float4 v[k_split_max];
#pragma unroll
            for (uint32_t p = 0; p < k_split_max; p++)
                if (p < split)
                    v[p] = ld_cluster4(own + (tok * RB + rb) * 4, p);
            float4 sm = v[0];
#pragma unroll
            for (uint32_t p = 1; p < k_split_max; p++)
                if (p < split)
                    sm.x = __fadd_rn(sm.x, v[p].x), sm.y = __fadd_rn(sm.y, v[p].y), sm.z = __fadd_rn(sm.z, v[p].z), sm.w = __fadd_rn(sm.w, v[p].w);
            const float sv[4] = { sm.x, sm.y, sm.z, sm.w };
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (QML_CAST(uint32_t, r0) + rb + j < n)
                    out[tok * out_ld + r0 + rb + j] = sv[j];
        }
    }
    cluster_sync();                                                  // the other CTAs' reads of this CTA's sums are done
#endif
}

//------------------------------------------------------------
//Func : nt_of
//  in: n_tokens (1 .. 64)
// out: dense_k's token tile: 8, 16, 32 or 64
//------------------------------------------------------------
uint32_t nt_of(uint32_t n_tokens)
{
    return n_tokens <= 8 ? 8u : n_tokens <= 16 ? 16u : n_tokens <= 32 ? 32u : 64u;
}

//------------------------------------------------------------
//Func : dense_split
//  in: n, k — the weight's rows and values a row; op; sms — the device's SMs
// out: CTAs a row block splits K over. Adding, or storing fewer than k_store_blocks row blocks (atomic adds): doubled while the
//      call stays within k_ctas CTAs and each split keeps 2 K steps (2048 x 4096 adding: 2; 256 x 2048 storing: 16). Storing more
//      (a cluster, rows of 5,120 values or more): the most parts (up to k_split_max, 4 K steps a part) that keep blocks x parts within the device's SMs (one SM
//      streams about 33 - 43 GB/s: a call of few row blocks leaves SMs idle; Gemma 4 31B at 32 rows, us: its 4,096-row K / V 2
//      parts 15.6 -> 11.9, its full layers' 2,048-row K 4 parts 14.6 -> 9.6; a second wave of CTAs was slower)
//------------------------------------------------------------
uint32_t dense_split(uint32_t n, uint32_t k, uint32_t op, uint32_t sms)
{
    const uint32_t blocks = (n + k_rows - 1) / k_rows;
    uint32_t split = 1;
    if (op == QML_TENSOR_MV_ADD || blocks < k_store_blocks)
    {
        // atomic adds (a storing call's output zeroed first): doubled while the call stays within k_ctas CTAs
        while (blocks * split * 2 <= k_ctas && (k / 64) / (split * 2) >= 2)
            split *= 2;
        return split;
    }
    // the most parts that keep the call within one CTA an SM (a second wave of CTAs or cluster parts left SMs idle: H200 Gemma
    // 4 31B's 5,376 x 21,504 at 64 rows 83 -> 93 us in 3 parts, 252 CTAs); rows of 5,120 values or more (Qwen4's rows of 2,048
    // in parts: 32 concurrent 3,265 -> 3,227 tok/s)
    if (k < 5120)
        return 1;
    while (split < k_split_max && blocks * (split + 1) <= sms && (k / 64) / (split + 1) >= 4)
        split++;
    return split;
}

//------------------------------------------------------------
//Func : dense_launch
//dense_k<NT> with its shared memory (set once per instance), launched with PDL
//  in: grid; tw, tx; c; split; out_ld; st
// out: CUDA status
//------------------------------------------------------------
template <int NT>
cudaError_t dense_launch(dim3 grid, const CUtensorMap & tw, const CUtensorMap & tx, const qml_tensor_dense_call_t * c, uint32_t split, size_t out_ld,
                         cudaStream_t st)
{
    constexpr size_t smem = k_stages * (k_rows * 64 * 2 + NT * 64 * 2) + 1024;
    const cudaError_t set = qml_tensor_per_device<cudaError_t>([&] { return cudaFuncSetAttribute(dense_k<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, smem)); });
    if (set != cudaSuccess)
        return set;
    if (split == 1 || c->op != QML_TENSOR_MV_STORE || c->n < k_store_blocks * k_rows)
        return qml_tensor_launch(dense_k<NT>, grid, dim3(160), smem, st, tw, tx, c->n, c->k, c->n_tokens, split, c->op, c->out, out_ld);
    cudaLaunchConfig_t lc{};
    lc.gridDim = grid, lc.blockDim = dim3(160), lc.dynamicSmemBytes = smem, lc.stream = st;
    cudaLaunchAttribute a[2];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = 1, a[0].val.clusterDim.y = split, a[0].val.clusterDim.z = 1;
    a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = a, lc.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    return cudaLaunchKernelEx(&lc, dense_k<NT>, tw, tx, c->n, c->k, c->n_tokens, split, c->op, c->out, out_ld);
}

//------------------------------------------------------------
//Func : swap_mma
//one wgmma.mma_async m64nNk16 f32 += bf16 x bf16, A (64 token rows) and B (N weight rows) from shared memory, both K-major
//  in: d (in/out) — N / 2 accumulators; da, db; sc — 0 starts the sum
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void swap_mma(float * d, uint64_t da, uint64_t db, uint32_t sc);
template <> __device__ __forceinline__ void swap_mma<32>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<48>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<64>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<96>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<128>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<144>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<168>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %86, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83}, %84, %85, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}
template <> __device__ __forceinline__ void swap_mma<256>(float * d, uint64_t da, uint64_t db, uint32_t sc)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
                 : "l"(da), "l"(db), "r"(sc));
#endif
}

constexpr uint32_t k_swap_nb[] = { 32, 48, 64, 96, 128, 144, 168, 256 };   // dense_swap_k's tile rows

//------------------------------------------------------------
//Func : swap_stages
//  in: NB — weight rows a tile
// out: dense_swap_k's pipeline stages (8 KB of token rows + NB x 128 bytes of weights each, within 200 KB)
//------------------------------------------------------------
__host__ __device__ constexpr int swap_stages(int NB)
{
    return 200 * 1024 / (8192 + NB * 128) < 8 ? 200 * 1024 / (8192 + NB * 128) : 8;
}

//------------------------------------------------------------
//Type : swap_set_t — the weights of one dense_swap_k launch: up to 3 calls on the same token rows, their row tiles one after
//the other (segment j's tiles tile0[j] .. tile0[j + 1] - 1)
//------------------------------------------------------------
struct swap_set_t
{
    uint32_t n_seg;
    uint32_t tile0[4];
    uint32_t n[3];          // weight rows of each call
    float *  out[3];
    uint32_t out_ld[3];     // floats
};

//------------------------------------------------------------
//Func : dense_swap_k
//a decode step's dense product with the roles of the H200 GEMM library's small-batch kernels: the token rows (up to 64) are
//the MMA's M, a tile of NB weight rows its N (m64nNBk16), so a CTA's weight rows can be sized to fill the SMs and its token
//tile is 8 KB a stage whatever NB. Grid (CTAs over the tiles, K parts): CTA x takes tiles x, x + gridDim.x, ..; K part y of each.
//A storing call's K parts are a cluster along y that sums its parts in rank order through distributed shared memory (as
//dense_k); an adding call's parts add atomically. Several calls on the same token rows (Q, K and V; gate and up) are segments
//of one launch: a tile reads its segment's weight and writes its output. 160 threads: warps 0-3 the consumers, warp 4 the producer
//  in: tw0, tw1, tw2 — the segments' weights (bf16, box 64 x NB); tx — token rows (bf16, box 64 x 64); set; k; n_tokens; split;
//      op
// out: none
//------------------------------------------------------------
template <int NB>
__global__ void __launch_bounds__(160, 1) dense_swap_k(const __grid_constant__ CUtensorMap tw0, const __grid_constant__ CUtensorMap tw1,
                                                      const __grid_constant__ CUtensorMap tw2, const __grid_constant__ CUtensorMap tx,
                                                      const swap_set_t set, uint32_t k, uint32_t n_tokens, uint32_t split, uint32_t op)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int ST = swap_stages(NB);
    constexpr uint32_t XB = 64 * 64 * 2, WB = NB * 64 * 2, SB = XB + WB;
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    __shared__ __align__(8) uint64_t full[ST], empty[ST];
    const int t = QML_CAST(int, threadIdx.x);
    const int nk_all = QML_CAST(int, k / 64), per = (nk_all + QML_CAST(int, split) - 1) / QML_CAST(int, split);
    const int k0 = QML_CAST(int, blockIdx.y) * per, nks = max(0, min(per, nk_all - k0));
    const uint32_t tiles = set.tile0[set.n_seg];
    const uint32_t my_tiles = blockIdx.x < tiles ? (tiles - 1 - blockIdx.x) / gridDim.x + 1 : 0;
    // tile g: its segment and first weight row there
    auto seg_of = [&](uint32_t g) { return set.n_seg > 2 && g >= set.tile0[2] ? 2u : set.n_seg > 1 && g >= set.tile0[1] ? 1u : 0u; };
    if (t == 0)
    {
        for (int s = 0; s < ST; s++)
            mbar_init(&full[s], 1), mbar_init(&empty[s], 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int lane = t & 31, wr = t >> 5;
    const bool clus = split > 1 && op == QML_TENSOR_MV_STORE;
    if (t >= 128)
    {
        if (t == 128)
        {
            // stage u (over all tiles): tile i = u / nks, K step k0 + u % nks; the first stages' weights before the wait
            const int all = QML_CAST(int, my_tiles) * nks, pre = min(all, ST);
            auto load_w = [&](int u, int s) {
                const uint32_t g = blockIdx.x + QML_CAST(uint32_t, u / nks) * gridDim.x, j = seg_of(g);
                const CUtensorMap * tw = j == 0 ? &tw0 : j == 1 ? &tw1 : &tw2;
                tma2d(base + s * SB + XB, tw, (k0 + u % nks) * 64, QML_CAST(int, (g - set.tile0[j]) * NB), &full[s]);
            };
            for (int u = 0; u < pre; u++)
            {
                mbar_expect(&full[u], SB);
                load_w(u, u);
            }
            qml_tensor_griddep_wait();
            for (int u = 0; u < pre; u++)
                tma2d(base + u * SB, &tx, (k0 + u % nks) * 64, 0, &full[u]);
            for (int u = pre; u < all; u++)
            {
                const int s = u % ST;
                mbar_wait(&empty[s], ((u / ST) - 1) & 1);
                mbar_expect(&full[s], SB);
                load_w(u, s);
                tma2d(base + s * SB, &tx, (k0 + u % nks) * 64, 0, &full[s]);
            }
        }
        if (!clus)
            return;
    }
    else
    {
        qml_tensor_griddep_wait();                                   // before the output is read or written
        float acc[NB / 2];
        int u = 0;
        for (uint32_t i = 0; i < my_tiles; i++)
        {
            const uint32_t g = blockIdx.x + i * gridDim.x, j = seg_of(g), r0 = (g - set.tile0[j]) * NB, n = set.n[j];
            float * out = set.out[j];
            const size_t out_ld = set.out_ld[j];
            for (int ks = 0; ks < nks; ks++, u++)
            {
                const int s = u % ST;
                mbar_wait(&full[s], (u / ST) & 1);
                dwg_fence();
                const uint8_t * a = base + s * SB, * b = a + XB;
#pragma unroll
                for (int kk = 0; kk < 4; kk++)
                    swap_mma<NB>(acc, dwdesc(a + 32 * kk), dwdesc(b + 32 * kk), QML_CAST(uint32_t, (ks | kk) != 0));
                dwg_commit();
                dwg_wait<1>();
                if (u > 0 && lane == 0)
                    mbar_arrive(&empty[(u - 1) % ST]);
            }
            dwg_wait<0>();
            // accumulator 4 j + e: token 16 warp + lane / 4 (+ 8 for e >= 2), weight row r0 + 8 j + 2 (lane % 4) + e % 2
            const uint32_t m0 = QML_CAST(uint32_t, wr * 16 + (lane >> 2));
            float * red = QML_PTR_CAST(float *, base);               // clus: this CTA's sums [64 tokens][NB] (one tile a CTA)
#pragma unroll
            for (int jj = 0; jj < NB / 8; jj++)
#pragma unroll
                for (int h = 0; h < 2; h++)
                {
                    const uint32_t m = m0 + 8 * h, c = QML_CAST(uint32_t, 8 * jj + 2 * (lane & 3));
                    if (m >= n_tokens)
                        continue;
                    const float v0 = nks > 0 ? acc[4 * jj + 2 * h] : 0.f, v1 = nks > 0 ? acc[4 * jj + 2 * h + 1] : 0.f;
                    if (clus)
                        *QML_PTR_CAST(float2 *, red + m * NB + c) = make_float2(v0, v1);
                    else if (nks > 0)
                    {
                        float * o = out + m * out_ld + r0 + c;
                        if (split > 1)
                        {
                            if (r0 + c < n)
                                atomicAdd(o, v0);
                            if (r0 + c + 1 < n)
                                atomicAdd(o + 1, v1);
                        }
                        else if (r0 + c + 1 < n)
                        {
                            const float2 w = op == QML_TENSOR_MV_ADD ? make_float2(__fadd_rn(o[0], v0), __fadd_rn(o[1], v1)) : make_float2(v0, v1);
                            *QML_PTR_CAST(float2 *, o) = w;
                        }
                        else if (r0 + c < n)
                            o[0] = op == QML_TENSOR_MV_ADD ? __fadd_rn(o[0], v0) : v0;
                    }
                }
        }
        if (!clus)
            return;
    }
    // one tile a CTA: CTA q sums the groups of 4 weight rows g = q, q + split, .. for every token, parts in rank order
    cluster_sync();
    if (t < 128 && my_tiles)
    {
        const uint32_t j = seg_of(blockIdx.x), q = blockIdx.y, own = sa(base), cnt = NB / 4 * n_tokens, r0 = (blockIdx.x - set.tile0[j]) * NB, n = set.n[j];
        float * out = set.out[j];
        const size_t out_ld = set.out_ld[j];
        for (uint32_t g = QML_CAST(uint32_t, t) * split + q; g < cnt; g += 128 * split)
        {
            const uint32_t m = g / (NB / 4), c = g % (NB / 4) * 4;
            float4 v[k_split_max];
#pragma unroll
            for (uint32_t p = 0; p < k_split_max; p++)
                if (p < split)
                    v[p] = ld_cluster4(own + (m * NB + c) * 4, p);
            float4 sm = v[0];
#pragma unroll
            for (uint32_t p = 1; p < k_split_max; p++)
                if (p < split)
                    sm.x = __fadd_rn(sm.x, v[p].x), sm.y = __fadd_rn(sm.y, v[p].y), sm.z = __fadd_rn(sm.z, v[p].z), sm.w = __fadd_rn(sm.w, v[p].w);
            if (r0 + c + 3 < n)
                *QML_PTR_CAST(float4 *, out + m * out_ld + r0 + c) = sm;
            else
            {
                const float sv[4] = { sm.x, sm.y, sm.z, sm.w };
                for (int e = 0; e < 4; e++)
                    if (r0 + c + e < n)
                        out[m * out_ld + r0 + c + e] = sv[e];
            }
        }
    }
    cluster_sync();
#endif
}

//------------------------------------------------------------
//Func : swap_plan
//dense_swap_k's tile rows and K parts for a call (H200, every NB of k_swap_nb with 1 and 2 parts measured on Gemma 4 31B's
//shapes at 16 / 32 / 64 token rows): the smallest tile whose tiles fit the SMs; two K parts, each
//tile the smallest whose tiles twice fit them, where that tile is below 64 rows (few rows: 4,096 / 2,048) or K is 8,192 or
//more (5,376-row outputs: 96 rows x 2 parts, 112 CTAs); past the SMs at 256 rows a tile 168 rows over the SMs in turns
//  in: n — the weight rows of each segment; n_seg; k; sms; nb, split (out)
// out: none
//------------------------------------------------------------
void swap_plan(const uint32_t * n, uint32_t n_seg, uint32_t k, uint32_t sms, uint32_t & nb, uint32_t & split)
{
    auto tiles_of = [&](uint32_t b) {
        uint32_t t = 0;
        for (uint32_t j = 0; j < n_seg; j++)
            t += (n[j] + b - 1) / b;
        return t;
    };
    nb = 0, split = 1;
    for (uint32_t b : k_swap_nb)
        if (tiles_of(b) <= sms)
        {
            nb = b;
            break;
        }
    if (!nb)
    {
        nb = 168;
        return;
    }
    if (nb >= 64 && k < 8192)
        return;
    for (uint32_t b : k_swap_nb)
        if (2 * tiles_of(b) <= sms && (k / 64) / 2 >= 4)
        {
            nb = b, split = 2;
            return;
        }
}
//------------------------------------------------------------
//Func : swap_launch
//dense_swap_k<NB> with its shared memory (set once per instance), a storing call's K parts launched as a cluster, with PDL
//  in: grid; tw — the segments' tensor maps (3); tx; set; c — the first call (k, token rows, op); split; st
// out: CUDA status
//------------------------------------------------------------
template <int NB>
cudaError_t swap_launch(dim3 grid, const CUtensorMap * tw, const CUtensorMap & tx, const swap_set_t & set, const qml_tensor_dense_call_t * c, uint32_t split,
                        cudaStream_t st)
{
    constexpr size_t smem = swap_stages(NB) * (8192 + NB * 128) + 1024;
    const cudaError_t attr = qml_tensor_per_device<cudaError_t>([&] { return cudaFuncSetAttribute(dense_swap_k<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, smem)); });
    if (attr != cudaSuccess)
        return attr;
    cudaLaunchConfig_t lc{};
    lc.gridDim = grid, lc.blockDim = dim3(160), lc.dynamicSmemBytes = smem, lc.stream = st;
    cudaLaunchAttribute a[2];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = 1, a[0].val.clusterDim.y = split > 1 && c->op == QML_TENSOR_MV_STORE ? split : 1, a[0].val.clusterDim.z = 1;
    a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = a, lc.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    return cudaLaunchKernelEx(&lc, dense_swap_k<NB>, tw[0], tw[1], tw[2], tx, set, c->k, c->n_tokens, split, c->op);
}

//------------------------------------------------------------
//Func : sms_of
// out: the current device's SMs (0: not known)
//------------------------------------------------------------
uint32_t sms_of()
{
    static const uint32_t n = [] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0 ? QML_CAST(uint32_t, v) : 0u;
    }();
    return n;
}

//------------------------------------------------------------
//Func : swap_run
//dense_swap_k over n calls (1 .. 3) on the same token rows, rows of k values, op: the plan of their weight rows, the tensor maps,
//the launch
//  in: c, n; sms; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t swap_run(const qml_tensor_dense_call_t * c, uint32_t n, uint32_t sms, cudaStream_t st)
{
    uint32_t rows[3], nb, split;
    for (uint32_t j = 0; j < n; j++)
        rows[j] = c[j].n;
    swap_plan(rows, n, c[0].k, sms, nb, split);
    swap_set_t set{};
    set.n_seg = n;
    CUtensorMap tw[3], tx;
    for (uint32_t j = 0; j < n; j++)
    {
        set.tile0[j + 1] = set.tile0[j] + (c[j].n + nb - 1) / nb, set.n[j] = c[j].n, set.out[j] = c[j].out, set.out_ld[j] = QML_CAST(uint32_t, c[j].out_nb1 / 4);
        if (!encode(&tw[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c[j].w), c[j].k, c[j].n, c[j].w_nb1, 64, nb, true))
            return QML_TENSOR_E_ARG;
    }
    for (uint32_t j = n; j < 3; j++)
        tw[j] = tw[0];
    if (!encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c[0].in), c[0].k, c[0].n_tokens, c[0].in_nb1, 64, 64, true))
        return QML_TENSOR_E_ARG;
    const uint32_t tiles = set.tile0[n];
    const dim3 grid(split == 1 && tiles > sms ? sms : tiles, split);
    cudaError_t e = cudaErrorInvalidValue;
    switch (nb)
    {
    case 32: e = swap_launch<32>(grid, tw, tx, set, c, split, st); break;
    case 48: e = swap_launch<48>(grid, tw, tx, set, c, split, st); break;
    case 64: e = swap_launch<64>(grid, tw, tx, set, c, split, st); break;
    case 96: e = swap_launch<96>(grid, tw, tx, set, c, split, st); break;
    case 128: e = swap_launch<128>(grid, tw, tx, set, c, split, st); break;
    case 144: e = swap_launch<144>(grid, tw, tx, set, c, split, st); break;
    case 168: e = swap_launch<168>(grid, tw, tx, set, c, split, st); break;
    case 256: e = swap_launch<256>(grid, tw, tx, set, c, split, st); break;
    }
    return e == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

}   // namespace

//------------------------------------------------------------
//Func : sm90_dense_supported
//  in: c — the call
// out: 1 when dense_k takes it: bf16 weight of packed rows (16-byte aligned), bf16 token rows (1 .. 64, rows 16-byte aligned),
//      k a multiple of 64, fp32 results, op ADD, or STORE of at least k_store_blocks row blocks or more than k_store_tokens
//      token rows; not fixed_order (dense_k's sums follow the tile and the split); 0 otherwise
//------------------------------------------------------------
extern "C" int sm90_dense_supported(const qml_tensor_dense_call_t * c)
{
    return c && !c->fixed_order && c->w && c->in && c->out && c->w_type == QML_TENSOR_T_BF16 && c->in_type == QML_TENSOR_T_BF16 && c->out_type == QML_TENSOR_T_F32 &&
                   (c->op == QML_TENSOR_MV_ADD ||
                    (c->op == QML_TENSOR_MV_STORE && (c->n >= k_store_blocks * k_rows || c->n_tokens > k_store_tokens))) && c->n && c->k && c->k % 64 == 0 && c->n_tokens >= 1 &&
                   c->n_tokens <= 64 && c->w_nb1 == QML_CAST(size_t, c->k) * 2 && QML_PTR_CAST(uintptr_t, c->w) % 16 == 0 &&
                   QML_PTR_CAST(uintptr_t, c->in) % 16 == 0 && c->in_nb1 % 16 == 0 && c->in_nb1 >= QML_CAST(size_t, c->k) * 2 && c->out_nb1 % 4 == 0 &&
                   c->out_nb1 / 4 >= c->n
               ? 1
               : 0;
}

//------------------------------------------------------------
//Func : sm90_dense
//the call on dense_k (sm90_dense_supported): the two tensor maps, the split, a split storing call's output zeroed first
//  in: c; st
// out: status (QML_TENSOR_E_ARG: not supported or a map refused; QML_TENSOR_E_CUDA)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm90_dense(const qml_tensor_dense_call_t * c, cudaStream_t st)
{
    if (!sm90_dense_supported(c))
        return QML_TENSOR_E_ARG;
    const uint32_t sms = sms_of();
    // rows of 5,120 values or more and more than 32 token rows, or 16,384 .. 256 x SMs weight rows: dense_swap_k (H200 Gemma 4
    // 31B at 64 rows, us dense_k -> dense_swap_k: 5,376 x 21,504 84.6 -> 65.6, 5,376 x 8,192 33.4 -> 28.5, 21,504 x 5,376 66.4 ->
    // 60.3, 262,144 x 5,376 737 -> 703; at 32 rows 21,504 x 5,376 63.9 -> 59.3, the others faster on dense_k; Qwen4-35B-A3B's
    // rows of 2,048 values at 64 rows: 5,016.6 -> 4,900.8 tok/s with it)
    if (c->k >= 5120 && (c->n_tokens > 32 || (c->n > 16384 && c->n <= 256 * sms)))
        return swap_run(c, 1, sms, st);
    const uint32_t nt = nt_of(c->n_tokens), split = dense_split(c->n, c->k, c->op, sms);
    CUtensorMap tw, tx;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->w), c->k, c->n, c->w_nb1, 64, k_rows, true) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, c->in), c->k, c->n_tokens, c->in_nb1, 64, nt, true))
        return QML_TENSOR_E_ARG;
    const size_t out_ld = c->out_nb1 / 4;
    if (split > 1 && c->op == QML_TENSOR_MV_STORE && c->n < k_store_blocks * k_rows &&
        cudaMemset2DAsync(c->out, c->out_nb1, 0, QML_CAST(size_t, c->n) * 4, c->n_tokens, st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    const dim3 grid((c->n + k_rows - 1) / k_rows, split);
    const cudaError_t e = nt == 8    ? dense_launch<8>(grid, tw, tx, c, split, out_ld, st)
                          : nt == 16 ? dense_launch<16>(grid, tw, tx, c, split, out_ld, st)
                          : nt == 32 ? dense_launch<32>(grid, tw, tx, c, split, out_ld, st)
                                     : dense_launch<64>(grid, tw, tx, c, split, out_ld, st);
    return e == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : sm90_dense_set_supported
//  in: c, n — calls
// out: 1 when dense_swap_k takes them in one launch: 1 .. 3 calls sm90_dense_supported takes on the same token rows (8 .. 64)
//      with rows of the same 5,120 or more values and the same op; 0 otherwise
//------------------------------------------------------------
extern "C" int sm90_dense_set_supported(const qml_tensor_dense_call_t * c, uint32_t n)
{
    if (!c || n == 0 || n > 3 || c[0].k < 5120 || c[0].n_tokens < 8)
        return 0;
    for (uint32_t j = 0; j < n; j++)
        if (!sm90_dense_supported(&c[j]) || c[j].in != c[0].in || c[j].in_nb1 != c[0].in_nb1 || c[j].k != c[0].k || c[j].n_tokens != c[0].n_tokens ||
            c[j].op != c[0].op)
            return 0;
    return 1;
}

//------------------------------------------------------------
//Func : sm90_dense_set
//the calls in one dense_swap_k launch (H200 Gemma 4 31B, us at 32 / 64 rows: Q | K | V 16,384 x 5,376 45.9 / 46.5 against
//48.6 / 53.0 as three calls; gate | up 43,008 x 5,376 114.6 / 117.0 against 118.6 / 121.2)
//  in: c, n; st
// out: status (QML_TENSOR_E_ARG: not supported)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm90_dense_set(const qml_tensor_dense_call_t * c, uint32_t n, cudaStream_t st)
{
    if (!sm90_dense_set_supported(c, n))
        return QML_TENSOR_E_ARG;
    return swap_run(c, n, sms_of(), st);
}
