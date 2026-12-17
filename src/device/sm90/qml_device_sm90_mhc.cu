// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_mhc.cu — the H200 module's read of a gated hyper-connection site of many rows (Qwen4; the
// device set's mhc_supported / mhc_route, device/qml_device.h; built for sm_90a only). The tensor library's GEMM path
// (tensor/qml_tensor_mhc.cu g_route_gemm) with W_up's product and the read in ONE kernel on Hopper tensor cores, the
// structure of vLLM's up-gate-mix kernel (vllm/models/qwen4_exp/nvidia/ops/hc.py): a round of at most k_rows rows is
//   mhc_scale_k  the streams' RMS, the normed streams rounded to bf16 at each workspace row's start and W_inj's products
//                (g_scale_k's formula, the same bits)
//   W_down       through qml_tensor_mhc_t.dense (qml_tensor_dense_matmul, as the tensor library)
//   mhc_silu_k   z = silu(d / n) as bf16, the inject weights into coef (g_silu_k's formula, the same bits)
//   mhc_up_k     g = W_up z by WGMMA (m64n128k16; block = 32 values of each of the 4 streams, their W_up rows read once,
//                over a range of 64-row tiles that its 2 warpgroups take in turn, the next tile's copies issued before a read),
//                then per row and value h = mean_i(n_i sigmoid(g_i)) into h, a and h_bf with the sigmoid of FlashInfer / vLLM
//                (fast exp, approximate reciprocal: other bits than g_term_k's exact form): W_up's fp32 output (32 KB a row)
//                never reaches memory
// The workspace rows keep the tensor library's layout (qml_tensor_mhc_t.ws).

#include "qml/qml_platform.h"
#include "device/sm90/qml_device_sm90.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>

namespace
{
constexpr uint32_t k_rows = 4096;      // rows a round (the dense plans' largest pass)
constexpr uint32_t k_sp = 32;          // warps of a row in mhc_scale_k (4 streams x 8): n E = 32 x 256 (8 values a lane)
constexpr size_t k_up_smem = 65536 + 2 * (32768 + 2 * 16384) + 1024;   // W rows, per warpgroup z rows and two normed-stream tiles, alignment

//------------------------------------------------------------
//Func : sa
//  in: p — shared memory
// out: its shared-window address
//------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void * p)
{
    return QML_CAST(uint32_t, __cvta_generic_to_shared(p));
}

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
//Func : wg_mma128
//one wgmma.mma_async m64n128k16 f32 += bf16 x bf16 (A and B from shared memory, both K-major); scale 0 starts the sum
//  in: d (in/out) — 64 accumulators; da, db — descriptors; scale
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void wg_mma128(float * d, uint64_t da, uint64_t db, uint32_t scale)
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
//Func : wg_fence / wg_commit / wg_wait0 / wg_wait1
//wgmma.fence before the first MMA; close the issued MMAs as a group; wait until none / at most one is pending
//  in: none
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
__device__ __forceinline__ void wg_wait0()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait1()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
}

//------------------------------------------------------------
//Func : cp16
//one 16-byte cp.async copy (global to shared, bypassing L1)
//  in: dst — shared memory; src — global memory (16-byte aligned both)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cp16(void * dst, const void * src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa(dst)), "l"(src) : "memory");
}

//------------------------------------------------------------
//Func : f8_of
//8 bf16 values (16 bytes) as floats
//  in: p — the 8 values' place (16-byte aligned); v (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void f8_of(const __nv_bfloat16 * p, float v[8])
{
    const uint4 u = *QML_PTR_CAST(const uint4 *, p);
    const float2 f0 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.x)), f1 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.y));
    const float2 f2 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.z)), f3 = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, &u.w));
    v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y, v[4] = f2.x, v[5] = f2.y, v[6] = f3.x, v[7] = f3.y;
}

//------------------------------------------------------------
//Func : mhc_scale_k
//the streams' norm of g_scale_k for bf16 streams, block per (stream i, row) of 256 threads (warp w8 sums the stream's values
//256 w8 .. 256 w8 + 255 as g_scale_k's warp i 8 + w8: the same bits); with mix (the previous site's write-back, g_mix8_k's
//formula and bits) first: o = h (+ add_a) (+ add_b) - a, x_i += coef_i o rounded to bf16 and stored. Then r_i = rsqrt of
//the stream's mean square (into the inject slot), n_i = x_i r_i norm_w_i rounded to bf16 at the row's workspace start, and
//with w_inj each warp's sum of W_inj row j times those values into the partials at op + 32 j + 8 i + w8 (mhc_silu_k adds
//the 32 in g_scale_k's order)
//  in: x — bf16 streams [rows][n][E] (mix: in / out); n, E (E / 256 = 8); norm_w; R; ws, wst; eps; w_inj (or NULL); op;
//      mix: mcoef (or NULL: no mix), h, h_rs, a, add_a, add_b (each or NULL)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) mhc_scale_k(__nv_bfloat16 * x, uint32_t n, uint32_t E, const float * norm_w, uint32_t R, float * ws, uint32_t wst,
                                                   float eps, const __nv_bfloat16 * w_inj, uint32_t op, const float * mcoef, const float * h,
                                                   uint64_t h_rs, const float * a, const float * add_a, const float * add_b)
{
    __shared__ float ss[8];
    const uint32_t i = blockIdx.x, row = blockIdx.y, w8 = threadIdx.x / 32, lane = threadIdx.x % 32, sp = i * 8 + w8;
    const uint32_t e = w8 * 256 + lane * 8;
    const size_t nE = QML_CAST(size_t, n) * E, k = QML_CAST(size_t, i) * E + e;   // values k .. k + 7 of the flattened streams
    const float4 ga = *QML_PTR_CAST(const float4 *, norm_w + k), gb = *QML_PTR_CAST(const float4 *, norm_w + k + 4);
    qml_tensor_griddep_wait();
    __nv_bfloat16 * xr = x + QML_CAST(size_t, row) * nE + k;
    float xv[8];
    f8_of(xr, xv);
    if (mcoef)
    {
        auto f8 = [](const float * q, float v[8]) {
            const float4 u0 = *QML_PTR_CAST(const float4 *, q), u1 = *QML_PTR_CAST(const float4 *, q + 4);
            v[0] = u0.x, v[1] = u0.y, v[2] = u0.z, v[3] = u0.w, v[4] = u1.x, v[5] = u1.y, v[6] = u1.z, v[7] = u1.w;
        };
        float o[8], t[8];
        f8(h + QML_CAST(size_t, row) * h_rs + e, o);
        if (add_a)
        {
            f8(add_a + QML_CAST(size_t, row) * E + e, t);
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j] = __fadd_rn(o[j], t[j]);
        }
        if (add_b)
        {
            f8(add_b + QML_CAST(size_t, row) * E + e, t);
#pragma unroll
            for (int j = 0; j < 8; j++)
                o[j] = __fadd_rn(o[j], t[j]);
        }
        f8(a + QML_CAST(size_t, row) * E + e, t);
        const float cr = mcoef[QML_CAST(size_t, row) * (2 * n + n * n) + i];
#pragma unroll
        for (int j = 0; j < 8; j++)
        {
            o[j] -= t[j];
            xv[j] += cr * o[j];
        }
        const __nv_bfloat162 q0 = __floats2bfloat162_rn(xv[0], xv[1]), q1 = __floats2bfloat162_rn(xv[2], xv[3]);
        const __nv_bfloat162 q2 = __floats2bfloat162_rn(xv[4], xv[5]), q3 = __floats2bfloat162_rn(xv[6], xv[7]);
        uint4 pk;
        pk.x = *QML_PTR_CAST(const uint32_t *, &q0), pk.y = *QML_PTR_CAST(const uint32_t *, &q1);
        pk.z = *QML_PTR_CAST(const uint32_t *, &q2), pk.w = *QML_PTR_CAST(const uint32_t *, &q3);
        *QML_PTR_CAST(uint4 *, xr) = pk;
        f8_of(QML_PTR_CAST(const __nv_bfloat16 *, &pk), xv);       // the stored values, as the next read sees them
    }
    const float4 a4 = make_float4(xv[0], xv[1], xv[2], xv[3]), b4 = make_float4(xv[4], xv[5], xv[6], xv[7]);
    float t = 0.f;
    t = __fmaf_rn(a4.x, a4.x, t), t = __fmaf_rn(a4.y, a4.y, t), t = __fmaf_rn(a4.z, a4.z, t), t = __fmaf_rn(a4.w, a4.w, t);
    t = __fmaf_rn(b4.x, b4.x, t), t = __fmaf_rn(b4.y, b4.y, t), t = __fmaf_rn(b4.z, b4.z, t), t = __fmaf_rn(b4.w, b4.w, t);
    t = warp_sum(t);
    if (!lane)
        ss[w8] = t;
    __syncthreads();
    float u = 0.f;
    for (uint32_t q = 0; q < 8; q++)
        u += ss[q];
    const float r = rsqrtf(u / QML_CAST(float, E) + eps);
    float * wr = ws + QML_CAST(size_t, row) * wst;
    if (!lane && !w8)
        wr[2 * nE + R + i] = r;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a4.x * r * ga.x, a4.y * r * ga.y), p1 = __floats2bfloat162_rn(a4.z * r * ga.z, a4.w * r * ga.w);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(b4.x * r * gb.x, b4.y * r * gb.y), p3 = __floats2bfloat162_rn(b4.z * r * gb.z, b4.w * r * gb.w);
    uint4 pk;
    pk.x = *QML_PTR_CAST(const uint32_t *, &p0), pk.y = *QML_PTR_CAST(const uint32_t *, &p1);
    pk.z = *QML_PTR_CAST(const uint32_t *, &p2), pk.w = *QML_PTR_CAST(const uint32_t *, &p3);
    *QML_PTR_CAST(uint4 *, QML_PTR_CAST(__nv_bfloat16 *, wr) + k) = pk;
    if (!w_inj)
        return;
    float v[8], dv[4];
    f8_of(QML_PTR_CAST(const __nv_bfloat16 *, &pk), v);
#pragma unroll
    for (uint32_t j = 0; j < 4; j++)                                  // n = 4 (sm90_mhc_supported)
    {
        float w[8], d = 0.f;
        f8_of(w_inj + j * nE + k, w);
#pragma unroll
        for (int q = 0; q < 8; q++)
            d = __fmaf_rn(v[q], w[q], d);
        dv[j] = d;
    }
    // the 4 warp sums together (6 shuffles, not 4 x 5): at level 16 a lane keeps product (lane bit 4) of the pairs (0, 1) and
    // (2, 3), at level 8 one of those two (lane bit 3), then warp_sum's levels 4, 2, 1. Every level adds the same two partial
    // sums as warp_sum's tree (a + b = b + a): the same bits. Lane 0 holds product 0, lane 16 product 1, 8 product 2, 24 product 3
    const bool l4 = lane & 16, l3 = lane & 8;
    const float p01 = __fadd_rn(l4 ? dv[1] : dv[0], __shfl_xor_sync(0xffffffffu, l4 ? dv[0] : dv[1], 16));
    const float p23 = __fadd_rn(l4 ? dv[3] : dv[2], __shfl_xor_sync(0xffffffffu, l4 ? dv[2] : dv[3], 16));
    float y = __fadd_rn(l3 ? p23 : p01, __shfl_xor_sync(0xffffffffu, l3 ? p01 : p23, 8));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
        y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, o));
    if ((lane & 7) == 0)
        wr[op + 32 * ((l3 ? 2u : 0u) + (l4 ? 1u : 0u)) + sp] = y;
}

//------------------------------------------------------------
//Func : mhc_silu_k
//g_silu_k (the same bits) for rank 256 and 4 streams, 8 rows a block of 256 threads (a block a row of one value a thread took
//38 us a layer for about 3 us of bytes): row q's 32 threads each make 8 neighbouring z = silu(d / n) of W_down's output (16-byte
//loads, one 16-byte bf16 store at oz), and its lanes 0 .. 3 the inject weights 2 sigmoid(j / n) into coef with j W_inj's product:
//the 32 warp partials of mhc_scale_k added in order (g_scale_k's)
//  in: rows; n; R (256); ws, wst; od, oz, op — float offsets of d, z and the partials in a workspace row; coef (or NULL: no inject)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) mhc_silu_k(uint32_t rows, uint32_t n, uint32_t R, float * ws, uint32_t wst, uint32_t od, uint32_t oz, uint32_t op,
                                                  float * coef)
{
    qml_tensor_griddep_wait();
    const uint32_t row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    float * wr = ws + QML_CAST(size_t, row) * wst;
    const float inv = 1.f / QML_CAST(float, n);
    const float4 d0 = *QML_PTR_CAST(const float4 *, wr + od + 8 * lane), d1 = *QML_PTR_CAST(const float4 *, wr + od + 8 * lane + 4);
    const float dv[8] = { d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w };
    __nv_bfloat16 zb[8];
#pragma unroll
    for (int q = 0; q < 8; q++)
    {
        const float s = dv[q] * inv;
        zb[q] = __float2bfloat16_rn(s / (1.f + expf(-s)));
    }
    *QML_PTR_CAST(uint4 *, QML_PTR_CAST(__nv_bfloat16 *, wr + oz) + 8 * lane) = *QML_PTR_CAST(const uint4 *, zb);
    if (coef && lane < n)
    {
        float d = 0.f;
        for (uint32_t q = 0; q < 32; q++)
            d += wr[op + 32 * lane + q];
        coef[QML_CAST(size_t, row) * (2 * n + n * n) + lane] = 2.f / (1.f + expf(-d * inv));
    }
}

//------------------------------------------------------------
//Func : mhc_up_k
//W_up's product and the read (see the file comment). Block = 32 values of every stream (W_up's 128 rows: row c = stream
//c / 32, value e0 + c % 32, read once) over a range of 64-row tiles; 256 threads = 2 warpgroups taking the range's tiles in
//turn (one's read overlaps the other's copies and products). A warpgroup: its tile's z rows and normed streams copied by TMA
//(its thread 0, on its mbarrier; cp.async by every thread took 168 against 155 us for 8,162 rows); 16 products m64n128k16;
//the next tile's copies issued; the read. Shared memory (1024-byte aligned): W [4 K groups][128][128 B], then per warpgroup
//z [4 K groups][64][128 B] (both 128-byte swizzle) and two normed-stream tiles of 4 streams [64][64 B] (64-byte swizzle). Accumulator j of a thread: column 8 (j / 4) + 2 (lane % 4) + j % 2 = stream j / 16, value
//8 (j % 16 / 4) + 2 (lane % 4) + j % 2; row 16 warp + lane / 4 (+ 8 when j % 4 >= 2)
//  in: tz, tx — the workspace rows as bf16 tensor maps (tile_maps); rows; E (a multiple of 32); w_up [4 E][256]; ws, wst; h,
//      h_rs; a (or NULL); hb (or NULL); tpb — tiles a block
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) mhc_up_k(const __grid_constant__ CUtensorMap tz, const __grid_constant__ CUtensorMap tx, uint32_t rows, uint32_t E, const __nv_bfloat16 * w_up, const float * ws, uint32_t wst, float * h,
                                                   uint64_t h_rs, float * a, __nv_bfloat16 * hb, uint32_t tpb)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    const uint32_t tid = threadIdx.x, w = tid / 128, wt = tid % 128, lane = tid % 32, wr = wt / 32;
    uint8_t * sw = base, * sz = base + 65536 + w * 32768, * sx = base + 131072 + w * 2 * 16384;
    __shared__ __align__(8) uint64_t tb[2];
    const uint32_t e0 = blockIdx.x * 32, n_t = (rows + 63) / 64, t0 = blockIdx.y * tpb, t1 = min(n_t, t0 + tpb);
    const size_t nE = 4 * QML_CAST(size_t, E);
    qml_tensor_griddep_wait();
    // W_up's rows of the block: 4 groups x 128 rows x 8 pieces, 16 a thread (one cp.async group, before the tiles')
#pragma unroll
    for (uint32_t u = 0; u < 16; u++)
    {
        const uint32_t pc = tid + u * 256, kb = pc / 1024, m = (pc / 8) % 128, q = pc % 8;
        cp16(sw + kb * 16384 + m * 128 + ((q ^ (m & 7)) << 4), w_up + (QML_CAST(size_t, m / 32) * E + e0 + m % 32) * 256 + kb * 64 + q * 8);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    // a tile's copies by thread 0 of its warpgroup: z as 4 boxes (64 values x 64 rows, 128-byte swizzle), the normed streams as
    // 4 boxes (stream i: 32 values x 64 rows, 64-byte swizzle) into tile buffer b, on the warpgroup's mbarrier; rows past the
    // call come as zeros (not stored)
    auto load = [&](uint32_t t, uint32_t b) {
        if (wt)
            return;
        const int r0 = (int) (t * 64);
        const uint32_t bar = (uint32_t) __cvta_generic_to_shared(&tb[w]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(32768u + 16384u) : "memory");
        for (int kb = 0; kb < 4; kb++)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         ::"r"((uint32_t) __cvta_generic_to_shared(sz + kb * 8192)), "l"(&tz), "r"((int) nE + kb * 64), "r"(r0), "r"(bar) : "memory");
        for (int i = 0; i < 4; i++)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         ::"r"((uint32_t) __cvta_generic_to_shared(sx + b * 16384 + i * 4096)), "l"(&tx), "r"(i * (int) E + (int) e0), "r"(r0), "r"(bar)
                         : "memory");
    };
    if (tid == 0 || tid == 128)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(&tb[w])) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    auto tile_wait = [&](uint32_t ph) {
        asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"((uint32_t) __cvta_generic_to_shared(&tb[w])),
                     "r"(ph) : "memory");
    };
    uint32_t t = t0 + w;
    if (t < t1)
        load(t, 0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // rows written by cp.async, read by WGMMA
    __syncthreads();                                               // W of every thread landed
    if (t < t1)
        tile_wait(0);
    const uint32_t cl = lane % 4;
    for (uint32_t it = 0; t < t1; it++, t += 2)
    {
        if (it)
        {
            tile_wait(it & 1);
            asm volatile("bar.sync %0, 128;" ::"r"(1 + w) : "memory");   // every warp past the last read before the next copies
        }
        float acc[64];
        wg_fence();
#pragma unroll
        for (uint32_t kb = 0; kb < 4; kb++)
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)
                wg_mma128(acc, wdesc(sz + kb * 8192 + 32 * k), wdesc(sw + kb * 16384 + 32 * k), (kb | k) != 0);
        wg_commit();
        wg_wait0();
        if (t + 2 < t1)
            load(t + 2, (it + 1) % 2);                             // z is free (products done); the other tile buffer was read last round
        const uint8_t * xs = sx + (it % 2) * 16384;
        const uint32_t r0 = t * 64;
#pragma unroll
        for (uint32_t jj = 0; jj < 16; jj += 2)
        {
            const uint32_t rl = wr * 16 + lane / 4 + ((jj & 2) ? 8 : 0), el = 8 * (jj / 4) + 2 * cl, r = r0 + rl;
            if (r >= rows)
                continue;
            const uint8_t * xrow = xs + rl * 64;                    // 64-byte swizzle: 16-byte piece ^ (row / 2) % 4
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (uint32_t i = 0; i < 4; i++)
            {
                // sigmoid as FlashInfer's / vLLM's (fast exp, approximate reciprocal): the exact form's expf and division
                // were half the kernel's time
                const float2 xv = __bfloat1622float2(*QML_PTR_CAST(const __nv_bfloat162 *, xrow + i * 4096 + ((((el * 2) >> 4) ^ ((rl >> 1) & 3)) << 4) + (el * 2) % 16));
                float q0, q1;
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q0) : "f"(1.f + __expf(-acc[16 * i + jj])));
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q1) : "f"(1.f + __expf(-acc[16 * i + jj + 1])));
                s0 = __fadd_rn(s0, xv.x * q0);
                s1 = __fadd_rn(s1, xv.y * q1);
            }
            const float2 o = make_float2(s0 * 0.25f, s1 * 0.25f);
            const uint32_t e = e0 + el;
            *QML_PTR_CAST(float2 *, h + QML_CAST(size_t, r) * h_rs + e) = o;
            if (a)
                *QML_PTR_CAST(float2 *, a + QML_CAST(size_t, r) * E + e) = o;
            if (hb)
                *QML_PTR_CAST(__nv_bfloat162 *, hb + QML_CAST(size_t, r) * E + e) = __floats2bfloat162_rn(o.x, o.y);
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#else
    __trap();
#endif
}
}   // namespace

//------------------------------------------------------------
//Func : sm90_mhc_supported
//  in: p — a site (qml_tensor_mhc_route's arguments)
// out: 1 when sm90_mhc_route takes it: the gated kind, more than 64 rows through dense, bf16 streams, 4 streams of E with
//      4 E = 32 x 256, rank 256, the rows and weights 16-byte aligned (h, a: 8-byte pairs)
//------------------------------------------------------------
int sm90_mhc_supported(const qml_tensor_mhc_t * p)
{
    return p && p->kind == QML_TENSOR_MHC_GATED && p->rows > 64 && p->dense && p->x_type == QML_TENSOR_T_BF16 && p->n == 4 && p->rank == 256 &&
           p->E * 4 == k_sp * 256 && p->h && p->a && p->ws && p->norm_w && p->w_down && p->w_up && p->h_rs % 2 == 0 &&
           QML_PTR_CAST(uintptr_t, p->x) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->ws) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->norm_w) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, p->w_up) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->w_down) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->h) % 8 == 0 &&
           QML_PTR_CAST(uintptr_t, p->a) % 8 == 0 && (!p->w_inj || QML_PTR_CAST(uintptr_t, p->w_inj) % 16 == 0) &&
           (!p->h_bf || QML_PTR_CAST(uintptr_t, p->h_bf) % 4 == 0);
}

namespace
{
//------------------------------------------------------------
//Func : tile_maps
//mhc_up_k's tensor maps of a round's workspace rows read as bf16: z (box 64 values x 64 rows, 128-byte swizzle) and the normed
//streams (box 32 values x 64 rows, 64-byte swizzle); rows past the round read as zeros
//  in: tz, tx (out); ws — the round's first row; wst — floats a row; S — rows
// out: true when encoded
//------------------------------------------------------------
bool tile_maps(CUtensorMap * tz, CUtensorMap * tx, const float * ws, uint32_t wst, uint32_t S)
{
    typedef CUresult (*encode_fn)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                                  const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    if (!f)
        return false;
    const cuuint64_t dims[2] = { QML_CAST(cuuint64_t, wst) * 2, S }, strides[1] = { QML_CAST(cuuint64_t, wst) * 4 };
    const cuuint32_t bz[2] = { 64, 64 }, bx[2] = { 32, 64 }, es[2] = { 1, 1 };
    void * p = QML_CONST_CAST(void *, QML_CAST(const void *, ws));
    return f(tz, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p, dims, strides, bz, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS &&
           f(tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p, dims, strides, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : route_of
//the read of a site sm90_mhc_supported takes, with mix (the previous site's write-back) first in mhc_scale_k or not.
//Workspace row: the normed streams (bf16 [n E]) at the start, z (bf16 [R]) at n E / 2 floats, W_down's output (fp32 [R])
//after it, r in the inject slot (the tensor library's layout); the 4 x 32 partials of W_inj's products at n E floats (the
//tensor library's W_up output, not written here)
//  in: p — the site; m — the mix (or NULL); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t route_of(const qml_tensor_mhc_t * p, const qml_tensor_mhc_t * m, cudaStream_t st)
{
    const uint32_t n = p->n, E = p->E, R = p->rank, nE = n * E, wst = 2 * nE + R + 4 * ((n + 3) / 4);
    const uint32_t OZ = nE / 2, OD = nE / 2 + R, OP = nE;
    const size_t row_b = QML_CAST(size_t, wst) * 4, cw = 2 * n + n * n;
    const bool up_set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(mhc_up_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_up_smem)) == cudaSuccess; });
    static const uint32_t sms = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? QML_CAST(uint32_t, v) : 1u;
    }();
    if (!up_set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    for (uint32_t r0 = 0; r0 < p->rows; r0 += k_rows)
    {
        const uint32_t S = std::min(k_rows, p->rows - r0);
        // blocks: E / 32 value ranges x rg row ranges of tpb 64-row tiles, at most one block an SM (one wave: k_up_smem allows one
        // a SM; rounding rg up gave 192 blocks on 132 SMs = 1.45 waves, the second with 60 of them)
        const uint32_t n_t = (S + 63) / 64, rg = std::max(1u, std::min(n_t, sms / (E / 32))), tpb = (n_t + rg - 1) / rg;
        float * ws = p->ws + QML_CAST(size_t, r0) * wst;
        float * coef = p->w_inj && p->coef ? p->coef + r0 * cw : nullptr;
        qml_tensor_dense_call_t c{};
        c.w_type = QML_TENSOR_T_BF16, c.w = p->w_down, c.w_nb1 = QML_CAST(size_t, nE) * 2, c.n = R, c.k = nE, c.in = ws, c.in_nb1 = row_b, c.n_tokens = S;
        c.out = ws + OD, c.out_nb1 = row_b, c.in_type = QML_TENSOR_T_BF16;
        qml_tensor_status_t q;
        if (qml_tensor_launch(mhc_scale_k, dim3(n, S), dim3(256), 0, st, QML_PTR_CAST(__nv_bfloat16 *, p->x) + QML_CAST(size_t, r0) * nE, n, E, p->norm_w, R,
                              ws, wst, p->eps, coef ? QML_PTR_CAST(const __nv_bfloat16 *, p->w_inj) : nullptr, OP,
                              m ? QML_CAST(const float *, m->coef + r0 * cw) : nullptr, m ? QML_CAST(const float *, m->h + QML_CAST(size_t, r0) * m->h_rs) : nullptr,
                              m ? m->h_rs : 0, m ? QML_CAST(const float *, m->a + QML_CAST(size_t, r0) * E) : nullptr,
                              m && m->add_a ? m->add_a + QML_CAST(size_t, r0) * E : nullptr, m && m->add_b ? m->add_b + QML_CAST(size_t, r0) * E : nullptr) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        if ((q = qml_tensor_dense_matmul(p->dense, &c, st)) != QML_TENSOR_OK)
            return q;
        CUtensorMap tz, tx;
        if (!tile_maps(&tz, &tx, ws, wst, S))
            return QML_TENSOR_E_CUDA;
        if (qml_tensor_launch(mhc_silu_k, dim3((S + 7) / 8), dim3(256), 0, st, S, n, R, ws, wst, OD, OZ, OP, coef) != cudaSuccess ||
            qml_tensor_launch(mhc_up_k, dim3(E / 32, rg), dim3(256), k_up_smem, st, tz, tx, S, E, QML_PTR_CAST(const __nv_bfloat16 *, p->w_up),
                              QML_PTR_CAST(const float *, ws), wst, p->h + QML_CAST(size_t, r0) * p->h_rs, p->h_rs,
                              p->w_inj ? p->a + QML_CAST(size_t, r0) * E : nullptr,
                              p->h_bf ? QML_PTR_CAST(__nv_bfloat16 *, p->h_bf) + QML_CAST(size_t, r0) * E : nullptr, tpb) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}
}   // namespace

//------------------------------------------------------------
//Func : sm90_mhc_route
//  in: p — a site sm90_mhc_supported takes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm90_mhc_route(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    return sm90_mhc_supported(p) ? route_of(p, nullptr, st) : QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : sm90_mhc_mix_route
//the previous site's mix (qml_tensor_mhc_mix's arguments: a gated site on the same streams and rows, its coef, h, a and adds)
//and this site's read in one pass over the streams
//  in: m — the mix; p — a site sm90_mhc_supported takes; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm90_mhc_mix_route(const qml_tensor_mhc_t * m, const qml_tensor_mhc_t * p, cudaStream_t st)
{
    if (!sm90_mhc_supported(p) || !m || m->kind != QML_TENSOR_MHC_GATED || m->x != p->x || m->x_type != p->x_type || m->n != p->n || m->E != p->E ||
        m->rows != p->rows || !m->coef || !m->h || !m->a || m->h_rs % 4 || QML_PTR_CAST(uintptr_t, m->h) % 16 || QML_PTR_CAST(uintptr_t, m->a) % 16 ||
        QML_PTR_CAST(uintptr_t, m->add_a) % 16 || QML_PTR_CAST(uintptr_t, m->add_b) % 16)
        return QML_TENSOR_E_ARG;
    return route_of(p, m, st);
}
