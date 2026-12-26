// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm100_mhc.cu — the B200 module's read of a gated hyper-connection site of many rows (Qwen4; the
// device set's mhc_supported / mhc_route, device/qml_device.h; built for sm_100a only). The H200 module's flow
// (device/qml_device_sm90_mhc.cu) with W_up's product and the read in ONE kernel on tcgen05: a round of at most k_rows
// rows is
//   mhc_scale_k  the streams' RMS, the normed streams rounded to bf16 at each workspace row's start and W_inj's products as
//                warp partials (the H200 module's kernel: g_scale_k's formula, the same bits)
//   W_down       through qml_tensor_mhc_t.dense (qml_tensor_dense_matmul, as the tensor library)
//   mhc_silu_k   z = silu(d / n) as bf16, the inject weights into coef (the H200 module's kernel)
//   mhc_up_k     g = W_up z by tcgen05.mma (M 128 rows, N 128 = 32 values of each of the 4 streams, K 256) into Tensor Memory,
//                then per row and value h = mean_i(n_i sigmoid(g_i)) into h, a and h_bf (the sigmoid of vLLM's B200 kernel:
//                0.5 tanh(0.5 g) + 0.5; other bits than g_term_k's exact form): W_up's output never reaches memory (the tensor
//                library's GEMM path writes it, 16 KB a row, and g_term_k reads it back); one block an SM over the jobs, the
//                normed streams in and the outputs out by TMA (vLLM's hc_up_gate_mix_kernel moves its data the same way)
// A decode step's 33 .. 128 rows (fp32 streams, with the previous site's mix or not) take two kernels (few_route): mhc_few_down_k
// (mix, RMS, W_down, SiLU) and mhc_few_up_k (W_up, the read).
// The workspace rows keep the tensor library's layout (qml_tensor_mhc_t.ws).

#include "qml/qml_platform.h"
#include "device/sm100/qml_device_sm100.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <type_traits>

namespace
{
constexpr uint32_t k_rows = 4096;      // rows a round (the dense plans' largest pass)
constexpr uint32_t k_sp = 32;          // warps of a row in mhc_scale_k (4 streams x 8): n E = 32 x 256 (8 values a lane)
constexpr uint32_t k_tm = 128;         // rows a tile of mhc_up_k (the MMA's M, Tensor Memory lanes)
constexpr uint32_t k_up_cv = 32;      // values of each stream a job of mhc_up_k (N = 4 x 32 = 128)
constexpr uint32_t k_up_zs = 4;       // z slots of mhc_up_k (a K group of 64 of a tile: 16 KB)
// mhc_up_k's shared memory: W 64 KB, the z ring, the normed streams 2 x 32 KB, the output stage 16 + 8 KB, its barriers and
// Tensor Memory address, alignment
constexpr size_t k_up_smem = 65536 + k_up_zs * 16384 + 65536 + 24576 + 256 + 1024;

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
//the H200 module's kernel without the mix: block per (stream i, row) of 256 threads (warp w8 sums the stream's values
//256 w8 .. 256 w8 + 255 as g_scale_k's warp i 8 + w8: the same bits); r_i = rsqrt of the stream's mean square (into the
//inject slot), n_i = x_i r_i norm_w_i rounded to bf16 at the row's workspace start, and with w_inj each warp's sum of W_inj
//row j times those values into the partials at op + 32 j + 8 i + w8 (mhc_silu_k adds the 32 in g_scale_k's order)
//  in: X — float or __nv_bfloat16; x — streams [rows][n][E]; n, E (E / 256 = 8); norm_w; R; ws, wst; eps; w_inj (or NULL); op
// out: none
//------------------------------------------------------------
template <class X>
__global__ void __launch_bounds__(256) mhc_scale_k(const X * x, uint32_t n, uint32_t E, const float * norm_w, uint32_t R, float * ws, uint32_t wst,
                                                   float eps, const __nv_bfloat16 * w_inj, uint32_t op)
{
    __shared__ float ss[8];
    const uint32_t i = blockIdx.x, row = blockIdx.y, w8 = threadIdx.x / 32, lane = threadIdx.x % 32, sp = i * 8 + w8;
    const uint32_t e = w8 * 256 + lane * 8;
    const size_t nE = QML_CAST(size_t, n) * E, k = QML_CAST(size_t, i) * E + e;   // values k .. k + 7 of the flattened streams
    const float4 ga = *QML_PTR_CAST(const float4 *, norm_w + k), gb = *QML_PTR_CAST(const float4 *, norm_w + k + 4);
    qml_tensor_griddep_wait();
    float xv[8];
    const X * xr = x + QML_CAST(size_t, row) * nE + k;
    if constexpr (sizeof(X) == 4)
    {
        const float4 f0 = *QML_PTR_CAST(const float4 *, xr), f1 = *QML_PTR_CAST(const float4 *, xr + 4);
        xv[0] = f0.x, xv[1] = f0.y, xv[2] = f0.z, xv[3] = f0.w, xv[4] = f1.x, xv[5] = f1.y, xv[6] = f1.z, xv[7] = f1.w;
    }
    else
        f8_of(xr, xv);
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
    for (uint32_t j = 0; j < 4; j++)                                  // n = 4 (sm100_mhc_supported)
    {
        float w[8], d = 0.f;
        f8_of(w_inj + j * nE + k, w);
#pragma unroll
        for (int q = 0; q < 8; q++)
            d = __fmaf_rn(v[q], w[q], d);
        dv[j] = d;
    }
    // the 4 warp sums together (the H200 module's 6 shuffles: the same two partial sums at every level as warp_sum's tree)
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
//the H200 module's kernel: 8 rows a block of 256 threads, row q's 32 threads each make 8 neighbouring z = silu(d / n) of
//W_down's output (one 16-byte bf16 store at oz), and its lanes 0 .. 3 the inject weights 2 sigmoid(j / n) into coef with j
//W_inj's product: the 32 warp partials of mhc_scale_k added in order (g_scale_k's), or with oj the GEMM's value there
//  in: rows; n; R (256); ws, wst; od, oz, op — float offsets of d, z and the partials in a workspace row; coef (or NULL);
//      oj — W_inj's products at this float offset (W_down's GEMM took them), or 0: the partials
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) mhc_silu_k(uint32_t rows, uint32_t n, uint32_t R, float * ws, uint32_t wst, uint32_t od, uint32_t oz, uint32_t op,
                                                  float * coef, uint32_t oj)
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
        if (oj)
            d = wr[oj + lane];
        else
            for (uint32_t q = 0; q < 32; q++)
                d += wr[op + 32 * lane + q];
        coef[QML_CAST(size_t, row) * (2 * n + n * n) + lane] = 2.f / (1.f + expf(-d * inv));
    }
}

//------------------------------------------------------------
//Func : desc_k / mbar_wait
//the K-major 128-byte swizzle descriptor of a tile (rows of 128 bytes, 8-row groups 1,024 bytes apart); a wait on an
//mbarrier's phase
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ uint64_t desc_k(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void mbar_wait(uint64_t * b, uint32_t ph)
{
    asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(b)), "r"(ph) : "memory");
}

#define TLD8(r, a)                                                                                                                      \
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"                                             \
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(a))

//------------------------------------------------------------
//Func : tma_st
//a TMA store of a 2D box from shared memory (bulk group)
//  in: m — the tensor map; s — the box in shared memory; x, y — its first element
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void tma_st(const CUtensorMap * m, const void * s, int x, int y)
{
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(m), "r"(sa(s)), "r"(x), "r"(y) : "memory");
}

//------------------------------------------------------------
//Func : mhc_up_k
//W_up's product and the read (see the file comment) with vLLM's way of moving data (hc_up_gate_mix_kernel on B200: one
//block an SM over the tiles, W resident, z through a ring, the normed streams in and the outputs out by TMA). Job = (32
//values of every stream: W_up's 128 rows, row c = stream c / 32, value 32 cb + c % 32; a 128-row tile t); block g takes jobs
//g J / G .. (g + 1) J / G - 1 in value-range order (W copied again only when the range changes). 576 threads: warps 0 - 15
//the read (warp w: Tensor Memory lanes 32 (w % 4) .. + 31 = the tile's rows, values 8 (w / 4) .. + 7 of each stream), warp
//16 lane 0 the copies (W; each job's z as 4 K groups of 64 into a ring of k_up_zs 16 KB slots and its normed streams into
//buffer i % 2), warp 17 lane 0 the products (16 of K 16, N 128, into accumulator i % 2). The read: per value the 4
//streams' n sigmoid(g) added in stream order, times 1 / 4, into the output stage (h fp32, h_bf bf16), written by TMA
//  in: tz — workspace rows as bf16 (box 64 x 128); tx — the same (box 32 x 128, 64-byte swizzle); tw — W_up (box 64 x
//      32); th, ta, tb2 — h, a, h_bf (boxes 32 x 128); rows; E (a multiple of 32); wr — written: 1 h, 2 a, 4 h_bf
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(576, 1) mhc_up_k(const __grid_constant__ CUtensorMap tz, const __grid_constant__ CUtensorMap tx,
                                                   const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap th,
                                                   const __grid_constant__ CUtensorMap ta, const __grid_constant__ CUtensorMap tb2, uint32_t rows,
                                                   uint32_t E, uint32_t wr)
{
    extern __shared__ uint8_t dsm[];
    uint8_t * base = dsm + ((1024u - (sa(dsm) & 1023u)) & 1023u);
    // W [4 K groups][128 rows][128 B] 64 KB, z slots 4 x 16 KB, normed streams 2 x [4][128][64 B], output stage h [128][128 B]
    // 16 KB (128-byte swizzle) and h_bf [128][64 B] 8 KB (64-byte swizzle)
    uint8_t * sw = base, * sz = base + 65536, * sx = sz + k_up_zs * 16384, * so = sx + 65536, * sob = so + 16384;
    // barriers: z slot full (0 .. 3) / free (4 .. 7), accumulator full (8, 9) / read (10, 11: 16 read warps), streams copied
    // (12, 13) / read (14, 15: 16), W copied (16), W free (17)
    uint64_t * bar = QML_PTR_CAST(uint64_t *, sob + 8192);
    uint32_t * tbp = QML_PTR_CAST(uint32_t *, bar + 18);
    const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const uint32_t n_t = (rows + k_tm - 1) / k_tm, J = (E / k_up_cv) * n_t;
    const uint32_t j0 = QML_CAST(uint32_t, QML_CAST(uint64_t, blockIdx.x) * J / gridDim.x), j1 = QML_CAST(uint32_t, QML_CAST(uint64_t, blockIdx.x + 1) * J / gridDim.x);
    if (!tid)
    {
        for (uint32_t q = 0; q < 18; q++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(bar + q)), "r"(q == 10 || q == 11 || q == 14 || q == 15 ? 16u : 1u) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(tbp)), "r"(256));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = *tbp;
    if (warp == 16)
    {
        if (lane == 0)
        {
            const int nE = QML_CAST(int, 4 * E);
            uint32_t cp = ~0u, wl = 0, q = 0, i = 0;
            for (uint32_t j = j0; j < j1; j++, i++)
            {
                const uint32_t cb = j / n_t, t = j % n_t, b = i & 1;
                const int r0 = QML_CAST(int, t * k_tm);
                if (cb != cp)
                {
                    // W_up's 128 rows of the range (static: the first copy before the wait), once the products on the last are done
                    if (wl)
                        mbar_wait(bar + 17, (wl - 1) & 1);
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(bar + 16)), "r"(65536u) : "memory");
                    for (int kb = 0; kb < 4; kb++)
                        for (int s = 0; s < 4; s++)
                            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                                         ::"r"(sa(sw + kb * 16384 + s * 4096)), "l"(&tw), "r"(kb * 64), "r"(s * QML_CAST(int, E) + QML_CAST(int, cb * k_up_cv)),
                                           "r"(sa(bar + 16)) : "memory");
                    if (!wl)
                        qml_tensor_griddep_wait();
                    wl++, cp = cb;
                }
                for (int kb = 0; kb < 4; kb++, q++)
                {
                    const uint32_t sl = q % k_up_zs;
                    if (q >= k_up_zs)
                        mbar_wait(bar + 4 + sl, ((q / k_up_zs) - 1) & 1);
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(bar + sl)), "r"(16384u) : "memory");
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                                 ::"r"(sa(sz + sl * 16384)), "l"(&tz), "r"(nE + kb * 64), "r"(r0), "r"(sa(bar + sl)) : "memory");
                }
                if (i >= 2)
                    mbar_wait(bar + 14 + b, ((i >> 1) - 1) & 1);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(bar + 12 + b)), "r"(32768u) : "memory");
                for (int s = 0; s < 4; s++)
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                                 ::"r"(sa(sx + b * 32768 + s * 8192)), "l"(&tx), "r"(s * QML_CAST(int, E) + QML_CAST(int, cb * k_up_cv)), "r"(r0),
                                   "r"(sa(bar + 12 + b)) : "memory");
            }
        }
    }
    else if (warp == 17)
    {
        qml_tensor_griddep_wait();
        if (lane == 0)
        {
            // bf16 A and B, fp32 sums, M 128, N 128
            const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((128u >> 3) << 17) | ((k_tm >> 4) << 24);
            uint32_t cp = ~0u, wl = 0, q = 0, i = 0;
            for (uint32_t j = j0; j < j1; j++, i++)
            {
                const uint32_t cb = j / n_t, b = i & 1;
                if (cb != cp)
                {
                    if (wl)
                        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(bar + 17)) : "memory");
                    mbar_wait(bar + 16, wl & 1);
                    wl++, cp = cb;
                }
                if (i >= 2)
                    mbar_wait(bar + 10 + b, ((i >> 1) - 1) & 1);            // accumulator b read
                for (uint32_t kb = 0; kb < 4; kb++, q++)
                {
                    const uint32_t sl = q % k_up_zs;
                    mbar_wait(bar + sl, (q / k_up_zs) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
                    for (uint32_t k = 0; k < 4; k++)
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                     ::"r"(tb + b * 128), "l"(desc_k(sz + sl * 16384) + 2 * k), "l"(desc_k(sw + kb * 16384) + 2 * k), "r"(idesc),
                                       "r"((kb | k) != 0 ? 1u : 0u));
                    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(bar + 4 + sl)) : "memory");
                }
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(bar + 8 + b)) : "memory");
            }
        }
    }
    else
    {
        qml_tensor_griddep_wait();
        const uint32_t qd = warp & 3, cg = warp >> 2, rl = qd * 32 + lane, tl = tb + ((qd * 32) << 16) + cg * 8;
        uint32_t i = 0;
        for (uint32_t j = j0; j < j1; j++, i++)
        {
            const uint32_t cb = j / n_t, t = j % n_t, b = i & 1;
            mbar_wait(bar + 8 + b, (i >> 1) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            uint32_t g[4][8];
#pragma unroll
            for (uint32_t s = 0; s < 4; s++)
                TLD8(g[s], tl + b * 128 + s * 32);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (lane == 0)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(bar + 10 + b)) : "memory");
            mbar_wait(bar + 12 + b, (i >> 1) & 1);
            float xf[4][8];
#pragma unroll
            for (uint32_t s = 0; s < 4; s++)                     // 64-byte swizzle: 16-byte piece ^ (row / 2) % 4
                f8_of(QML_PTR_CAST(const __nv_bfloat16 *, sx + b * 32768 + s * 8192 + rl * 64 + ((cg ^ ((rl >> 1) & 3)) << 4)), xf[s]);
            __syncwarp();
            if (lane == 0)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(bar + 14 + b)) : "memory");
            float o[8];
#pragma unroll
            for (uint32_t jj = 0; jj < 8; jj++)
            {
                float sm = 0.f;
#pragma unroll
                for (uint32_t s = 0; s < 4; s++)
                {
                    // sigmoid as vLLM's B200 kernel: 0.5 tanh(0.5 g) + 0.5 (one MUFU.TANH)
                    float th;
                    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * __uint_as_float(g[s][jj])));
                    sm = __fadd_rn(sm, xf[s][jj] * __fmaf_rn(0.5f, th, 0.5f));
                }
                o[jj] = sm * 0.25f;
            }
            // the stage is free once the last job's stores have read it
            if (tid == 0)
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            asm volatile("bar.sync 1, 512;" ::: "memory");
            {
                // h: row rl, 128 bytes, its 16-byte pieces cg * 2, cg * 2 + 1 ^ rl % 8; h_bf: 64 bytes, piece cg ^ (rl / 2) % 4
                uint8_t * hr = so + rl * 128;
                if (wr & 3)
                {
                    *QML_PTR_CAST(float4 *, hr + (((2 * cg) ^ (rl & 7)) << 4)) = make_float4(o[0], o[1], o[2], o[3]);
                    *QML_PTR_CAST(float4 *, hr + (((2 * cg + 1) ^ (rl & 7)) << 4)) = make_float4(o[4], o[5], o[6], o[7]);
                }
                if (wr & 4)
                {
                    __align__(16) __nv_bfloat16 bv[8];
#pragma unroll
                    for (uint32_t jj = 0; jj < 8; jj++)
                        bv[jj] = __float2bfloat16_rn(o[jj]);
                    *QML_PTR_CAST(uint4 *, sob + rl * 64 + ((cg ^ ((rl >> 1) & 3)) << 4)) = *QML_PTR_CAST(const uint4 *, bv);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("bar.sync 1, 512;" ::: "memory");
            if (tid == 0)
            {
                const int x0 = QML_CAST(int, cb * k_up_cv), y0 = QML_CAST(int, t * k_tm);
                if (wr & 1)
                    tma_st(&th, so, x0, y0);
                if (wr & 2)
                    tma_st(&ta, so, x0, y0);
                if (wr & 4)
                    tma_st(&tb2, sob, x0, y0);
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
        }
        if (tid == 0)
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(256));
}

//------------------------------------------------------------
//Func : cl_sync / cl_put
//every thread of the cluster's CTAs: arrive (release) and wait (acquire); a float to a shared address of this CTA in the shared
//memory of CTA q of the cluster (visible there after the next cl_sync)
//  in: as each
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cl_sync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cl_put(uint32_t a, uint32_t q, float v)
{
    uint32_t r;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(q));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(r), "f"(v) : "memory");
}

constexpr uint32_t k_few_nt = 32;      // token rows a CTA of the decode kernels takes (the MMA's N)
constexpr uint32_t k_few_rows = 128;   // rows of a decode step at most
constexpr uint32_t k_few_tg = 3;       // token groups of mhc_few_down_k: 2 x 3 clusters of 16 are resident at once on 148 SMs (8 are not)
constexpr uint32_t k_few_wide = 48;    // token rows a CTA of mhc_few_down_k takes for a step of more than 32 k_few_tg rows (else 32): three groups still
template <uint32_t DT> constexpr uint32_t k_few_tc = DT > 32 ? 128 : 64;   // its Tensor Memory columns (W_down's and W_inj's sums; a power of 2)
constexpr uint32_t k_few_cl = 16;      // CTAs of a cluster of mhc_few_down_k: 8,192 values of a flattened row in chunks of 512
constexpr uint32_t k_few_ck = 512;
constexpr uint32_t k_few_w = k_few_ck / 64 * 16384, k_few_wj = k_few_ck / 64 * 1024;
template <uint32_t DT> constexpr uint32_t k_few_x = k_few_ck / 64 * DT * 128;   // the rows' tiles
template <uint32_t DT> constexpr uint32_t k_few_jr = DT / k_few_cl;             // W_inj's token rows a CTA reduces
template <uint32_t DT> constexpr size_t k_few_down_smem = k_few_w + k_few_wj + k_few_x<DT> + k_few_cl * (DT * 10 + 4 * k_few_jr<DT>) * 4 + 1024;
constexpr size_t k_few_up_smem = 65536 + 4 * k_few_nt * 128 + 1024;

//------------------------------------------------------------
//Func : mhc_few_down_k
//a decode step's rows (fp32 streams): the previous site's mix, the streams' RMS, W_down and W_inj and the SiLU in one kernel.
//Grid (128 rows of W_down, 16 chunks of 512 values of the flattened streams, tr token rows), the 16 chunks one cluster; 544
//threads: warps 0 - 15 read x (with mc x_i + mc_i (mh - ma), written to xw by row block 0), stage x norm_w as bf16 (the
//MMA's N side) and sum its squares; warp 16 lane 0 the weight tiles (TMA, before the wait: nothing in the step writes them)
//and the products (M 128, N 32, K 512; row block 0 also W_inj's 4 rows into more columns). Every CTA puts its sums and squares into the shared memory
//of the CTA that finishes them (CTA q: outputs 8 q .. 8 q + 7), which adds the 4 chunks of a stream, times its r, over the streams:
//z = silu(d / 4) as bf16 at oz, the inject weights 2 sigmoid(j / 4) into coef, r into the inject slot
//  in: tw — W_down (box 64 x 128); tj — W_inj (box 64 x 8); x [rows][4][E]; E (2,048); norm_w; rows; tr — token rows a block (up to DT, 32 or 48); ws, wst; oz — float
//      offset of z in a workspace row; os — of r; coef (or NULL); eps; mc, mh, mh_rs, ma, xw — qml_tensor_mhc_t's mix (mc NULL: none)
// out: none
//------------------------------------------------------------
template <uint32_t DT>
__global__ void __launch_bounds__(544, 1) mhc_few_down_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tj, const float * x,
                                                         uint32_t E, const float * norm_w, uint32_t rows, uint32_t tr, float * ws, uint32_t wst, uint32_t oz, uint32_t os,
                                                         float * coef, float eps, const float * mc, const float * mh, uint64_t mh_rs, const float * ma, float * xw)
{
    extern __shared__ uint8_t dsm[];
    __shared__ __align__(8) uint64_t full, done;
    __shared__ uint32_t tbs;
    uint8_t * sw = dsm + ((1024u - (sa(dsm) & 1023u)) & 1023u), * sj = sw + k_few_w, * sx = sj + k_few_wj;
    // this CTA's outputs: [chunk][token row][8 sums of W_down], W_inj's sums [chunk][DT / 16 token rows][4], the squares [chunk][token row][2]
    float * red = QML_PTR_CAST(float *, sx + k_few_x<DT>), * rj = red + k_few_cl * DT * 8, * rq = rj + k_few_cl * 4 * k_few_jr<DT>;
    const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32, q = blockIdx.y, i = q / 4, e0 = (q % 4) * k_few_ck, r0 = blockIdx.z * tr;
    const uint32_t nr = min(rows - r0, tr), nE = 4 * E, cw = 24;
    const bool inj = coef && !blockIdx.x;
    if (!tid)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&full)));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&done)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbs)), "r"(k_few_tc<DT>));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbs;
    if (warp == 16)
    {
        if (!lane)
        {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(&full)), "r"(inj ? k_few_w + k_few_wj : k_few_w) : "memory");
            for (uint32_t kg = 0; kg < k_few_ck / 64; kg++)
            {
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             ::"r"(sa(sw + kg * 16384)), "l"(&tw), "r"(q * k_few_ck + kg * 64), "r"(blockIdx.x * 128), "r"(sa(&full)) : "memory");
                if (inj)
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                                 ::"r"(sa(sj + kg * 1024)), "l"(&tj), "r"(q * k_few_ck + kg * 64), "r"(0), "r"(sa(&full)) : "memory");
            }
        }
        qml_tensor_griddep_wait();
    }
    else
    {
        // (token row, half of the chunk) c = warp + 16 p, p 0 .. 3: 256 neighbouring values a warp
        float4 ga[2], gb[2];
#pragma unroll
        for (int hf = 0; hf < 2; hf++)
        {
            const float * g = norm_w + i * E + e0 + hf * 256 + lane * 8;
            ga[hf] = *QML_PTR_CAST(const float4 *, g), gb[hf] = *QML_PTR_CAST(const float4 *, g + 4);
        }
        qml_tensor_griddep_wait();
        // pieces a lane; NB of them read at once (six with the mix's rows do not fit a thread's registers: 544 threads, 120 each)
        constexpr int NP = DT / 8, NB = DT > 32 ? 3 : 4;
        float4 xa[NP], xb[NP];
#pragma unroll
        for (int p0 = 0; p0 < NP; p0 += NB)
        {
            float4 ha[NB], hb[NB], aa[NB], ab[NB];
            float mv[NB];
#pragma unroll
            for (int j = 0; j < NB; j++)
            {
                const int p = p0 + j;
                const uint32_t c = warp + 16 * p, tk = c / 2, e = e0 + (c & 1) * 256 + lane * 8;
                xa[p] = xb[p] = ha[j] = hb[j] = aa[j] = ab[j] = make_float4(0.f, 0.f, 0.f, 0.f), mv[j] = 0.f;
                if (tk >= nr)
                    continue;
                const size_t gr = r0 + tk;
                const float * xp = x + gr * nE + i * E + e;
                xa[p] = *QML_PTR_CAST(const float4 *, xp), xb[p] = *QML_PTR_CAST(const float4 *, xp + 4);
                if (mc)
                {
                    mv[j] = mc[gr * cw + i];
                    ha[j] = *QML_PTR_CAST(const float4 *, mh + gr * mh_rs + e), hb[j] = *QML_PTR_CAST(const float4 *, mh + gr * mh_rs + e + 4);
                    aa[j] = *QML_PTR_CAST(const float4 *, ma + gr * E + e), ab[j] = *QML_PTR_CAST(const float4 *, ma + gr * E + e + 4);
                }
            }
#pragma unroll
            for (int j = 0; j < NB; j++)
            {
                const int p = p0 + j;
                const uint32_t c = warp + 16 * p, tk = c / 2, hf = c & 1, e = hf * 256 + lane * 8;
                if (tk >= tr)                                        // no row there: the product's columns are not read
                    break;
                float4 u = xa[p], v = xb[p];
                if (mc)
                {
                    // the mix of the site before, as g_mix_k: x_i + coef_i (h - a)
                    const float m = mv[j];
                    u = make_float4(u.x + m * (ha[j].x - aa[j].x), u.y + m * (ha[j].y - aa[j].y), u.z + m * (ha[j].z - aa[j].z), u.w + m * (ha[j].w - aa[j].w));
                    v = make_float4(v.x + m * (hb[j].x - ab[j].x), v.y + m * (hb[j].y - ab[j].y), v.z + m * (hb[j].z - ab[j].z), v.w + m * (hb[j].w - ab[j].w));
                }
                xa[p] = u, xb[p] = v;
                const float4 a4 = ga[hf], b4 = gb[hf];
                const __nv_bfloat162 q0 = __floats2bfloat162_rn(u.x * a4.x, u.y * a4.y), q1 = __floats2bfloat162_rn(u.z * a4.z, u.w * a4.w);
                const __nv_bfloat162 q2 = __floats2bfloat162_rn(v.x * b4.x, v.y * b4.y), q3 = __floats2bfloat162_rn(v.z * b4.z, v.w * b4.w);
                uint4 k4;
                k4.x = *QML_PTR_CAST(const uint32_t *, &q0), k4.y = *QML_PTR_CAST(const uint32_t *, &q1);
                k4.z = *QML_PTR_CAST(const uint32_t *, &q2), k4.w = *QML_PTR_CAST(const uint32_t *, &q3);
                // K group e / 64, row tk, 16-byte piece ^ row % 8 (128-byte swizzle)
                *QML_PTR_CAST(uint4 *, sx + (e / 64) * (DT * 128) + tk * 128 + ((((e % 64) / 8) ^ (tk & 7)) << 4)) = k4;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        // while the products run: the mixed streams out, the chunk's squares to every CTA of the cluster
#pragma unroll
        for (int p = 0; p < NP; p++)
        {
            const uint32_t c = warp + 16 * p, tk = c / 2, hf = c & 1;
            if (tk >= nr)
                break;
            const float4 u = xa[p], v = xb[p];
            if (mc && !blockIdx.x)
            {
                float * xp = xw + QML_CAST(size_t, r0 + tk) * nE + i * E + e0 + hf * 256 + lane * 8;
                *QML_PTR_CAST(float4 *, xp) = u, *QML_PTR_CAST(float4 *, xp + 4) = v;
            }
            const float t = warp_sum(u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w + v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            if (lane < k_few_cl)
                cl_put(sa(rq + (q * DT + tk) * 2 + hf), lane, t);
        }
    }
    if (warp == 16)
    {
        __syncthreads();
        if (!lane)
        {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbar_wait(&full, 0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            // bf16 A (weight rows) and B (token rows), fp32 sums, M 128, N DT
            const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((DT >> 3) << 17) | ((128u >> 4) << 24);
            for (uint32_t kg = 0; kg < k_few_ck / 64; kg++)
#pragma unroll
                for (uint32_t k = 0; k < 4; k++)
                {
                    const uint64_t b = desc_k(sx + kg * (DT * 128)) + 2 * k;
                    const uint32_t ac = (kg | k) ? 1u : 0u;
                    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                 ::"r"(tb), "l"(desc_k(sw + kg * 16384) + 2 * k), "l"(b), "r"(idesc), "r"(ac));
                    if (inj)                                         // rows 4 .. 127 of this product: other tiles' bytes, not read
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                     ::"r"(tb + DT), "l"(desc_k(sj + kg * 1024) + 2 * k), "l"(b), "r"(idesc), "r"(ac));
                }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&done)) : "memory");
        }
    }
    if (warp < 4)
    {
        mbar_wait(&done, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        uint32_t g[DT], j[DT];
        const uint32_t tl = tb + ((warp * 32) << 16);
#pragma unroll
        for (uint32_t c = 0; c < DT; c += 8)
            TLD8((g + c), tl + c);
        if (inj && !warp)
#pragma unroll
            for (uint32_t c = 0; c < DT; c += 8)
                TLD8((j + c), tl + DT + c);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (uint32_t c = 0; c < DT; c++)
            if (c < nr)
                cl_put(sa(red + (q * DT + c) * 8 + tid % 8), tid / 8, __uint_as_float(g[c]));
        if (inj && tid < 4)
#pragma unroll
            for (uint32_t c = 0; c < DT; c++)
                if (c < nr)
                    cl_put(sa(rj + (q * k_few_jr<DT> + c / k_few_cl) * 4 + tid), c % k_few_cl, __uint_as_float(j[c]));
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    cl_sync();
    // CTA q: outputs 8 q .. + 7 of every token row (4 a thread), and W_inj's 4 of token rows q, q + 16, ..
    if (tid < 2 * DT + k_few_jr<DT>)
    {
        const bool jn = tid >= 2 * DT;
        const uint32_t w = tid - 2 * DT, tk = jn ? q + w * k_few_cl : tid / 2, o = jn ? 0u : q * 8 + (tid & 1) * 4;
        if (tk < nr && (!jn || inj))
        {
            float r[4];
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)                         // a stream: 4 chunks
            {
                float t = 0.f;
                float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (uint32_t c = 4 * k; c < 4 * k + 4; c++)
                {
                    const float2 e2 = *QML_PTR_CAST(const float2 *, rq + (c * DT + tk) * 2);
                    const float4 v = *QML_PTR_CAST(const float4 *, jn ? rj + (c * k_few_jr<DT> + w) * 4 : red + (c * DT + tk) * 8 + (tid & 1) * 4);
                    t += e2.x + e2.y, u.x += v.x, u.y += v.y, u.z += v.z, u.w += v.w;
                }
                r[k] = rsqrtf(t / QML_CAST(float, E) + eps);
                s.x += r[k] * u.x, s.y += r[k] * u.y, s.z += r[k] * u.z, s.w += r[k] * u.w;
            }
            if (!blockIdx.x && !q && !jn && !(tid & 1))
                *QML_PTR_CAST(float4 *, ws + QML_CAST(size_t, r0 + tk) * wst + os) = make_float4(r[0], r[1], r[2], r[3]);
            s.x *= 0.25f, s.y *= 0.25f, s.z *= 0.25f, s.w *= 0.25f;
            const float4 g = make_float4(1.f / (1.f + expf(-s.x)), 1.f / (1.f + expf(-s.y)), 1.f / (1.f + expf(-s.z)), 1.f / (1.f + expf(-s.w)));
            if (jn)
                *QML_PTR_CAST(float4 *, coef + QML_CAST(size_t, r0 + tk) * cw) = make_float4(2.f * g.x, 2.f * g.y, 2.f * g.z, 2.f * g.w);
            else
            {
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(s.x * g.x, s.y * g.y), p1 = __floats2bfloat162_rn(s.z * g.z, s.w * g.w);
                *QML_PTR_CAST(uint2 *, QML_PTR_CAST(__nv_bfloat16 *, ws + QML_CAST(size_t, r0 + tk) * wst + oz) + blockIdx.x * 128 + o) =
                    make_uint2(*QML_PTR_CAST(const uint32_t *, &p0), *QML_PTR_CAST(const uint32_t *, &p1));
            }
        }
    }
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(k_few_tc<DT>));
}

//------------------------------------------------------------
//Func : mhc_few_up_k
//the read after mhc_few_down_k: block per (32 values of every stream, 32 token rows), 160 threads. The MMA's 128 rows are
//W_up's in the order (8 values, stream, value): a warp holds 8 values of the 4 streams, so the mean over the streams stays
//inside it (tokens halved at each of the two exchanges, (0 + 2) + (1 + 3)). Warp 4 lane 0 the tiles (W_up before the wait)
//and the products (M 128, N 32, K 256); thread = Tensor Memory lane: its stream's x r norm_w sigmoid(g) (sigmoid as mhc_up_k)
//  in: tw — W_up (3D: 256 values, E, 4 streams; box 64 x 8 x 4); tz — workspace rows as bf16 (box 64 x 32); x; E; norm_w; rows;
//      ws, wst; oz, os — float offsets of z and r; h (or NULL), h_rs; a, hb (or NULL)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(160) mhc_few_up_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tz, const float * x, uint32_t E,
                                                    const float * norm_w, uint32_t rows, const float * ws, uint32_t wst, uint32_t oz, uint32_t os, float * h,
                                                    uint64_t h_rs, float * a, __nv_bfloat16 * hb)
{
    extern __shared__ uint8_t dsm[];
    __shared__ __align__(8) uint64_t full, done;
    __shared__ uint32_t tbs;
    __shared__ float rv[k_few_nt][4];
    uint8_t * sw = dsm + ((1024u - (sa(dsm) & 1023u)) & 1023u), * sz = sw + 65536;
    const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32, e0 = blockIdx.x * 32, r0 = blockIdx.y * k_few_nt, nr = min(rows - r0, k_few_nt);
    if (!tid)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&full)));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&done)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0)
    {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(&tbs)), "r"(32));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = tbs;
    if (warp == 4)
    {
        if (!lane)
        {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(&full)), "r"(65536u + 4 * k_few_nt * 128) : "memory");
            for (uint32_t kg = 0; kg < 4; kg++)
                for (uint32_t w = 0; w < 4; w++)
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                                 ::"r"(sa(sw + kg * 16384 + w * 4096)), "l"(&tw), "r"(kg * 64), "r"(e0 + w * 8), "r"(0), "r"(sa(&full)) : "memory");
        }
        qml_tensor_griddep_wait();
        if (!lane)
        {
            for (uint32_t kg = 0; kg < 4; kg++)
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             ::"r"(sa(sz + kg * (k_few_nt * 128))), "l"(&tz), "r"(oz * 2 + kg * 64), "r"(r0), "r"(sa(&full)) : "memory");
            mbar_wait(&full, 0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((k_few_nt >> 3) << 17) | ((128u >> 4) << 24);
            for (uint32_t kg = 0; kg < 4; kg++)
#pragma unroll
                for (uint32_t k = 0; k < 4; k++)
                    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                 ::"r"(tb), "l"(desc_k(sw + kg * 16384) + 2 * k), "l"(desc_k(sz + kg * (k_few_nt * 128)) + 2 * k), "r"(idesc),
                                   "r"((kg | k) ? 1u : 0u));
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(sa(&done)) : "memory");
        }
        __syncthreads();
    }
    else
    {
        const uint32_t s = lane / 8, e = e0 + warp * 8 + lane % 8;
        const float nw = norm_w[s * E + e];
        qml_tensor_griddep_wait();
        float v[k_few_nt];
#pragma unroll
        for (uint32_t c = 0; c < k_few_nt; c++)
            v[c] = c < nr ? x[(QML_CAST(size_t, r0 + c) * 4 + s) * E + e] : 0.f;
        rv[tid / 4][tid % 4] = tid / 4 < nr ? ws[QML_CAST(size_t, r0 + tid / 4) * wst + os + tid % 4] : 0.f;
        __syncthreads();
        mbar_wait(&done, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        uint32_t g[k_few_nt];
#pragma unroll
        for (uint32_t c = 0; c < k_few_nt; c += 8)
            TLD8((g + c), tb + ((warp * 32) << 16) + c);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (uint32_t c = 0; c < k_few_nt; c++)
        {
            float th;
            asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * __uint_as_float(g[c])));
            v[c] = v[c] * rv[c][s] * nw * __fmaf_rn(0.5f, th, 0.5f);
        }
        // tokens 2 c + (stream / 2), then 2 (2 c + stream % 2) + ..: 8 a thread
        const uint32_t b1 = lane >> 4, b0 = (lane >> 3) & 1;
#pragma unroll
        for (uint32_t c = 0; c < 16; c++)
            v[c] = (b1 ? v[2 * c + 1] : v[2 * c]) + __shfl_xor_sync(0xffffffffu, b1 ? v[2 * c] : v[2 * c + 1], 16);
#pragma unroll
        for (uint32_t c = 0; c < 8; c++)
            v[c] = ((b0 ? v[2 * c + 1] : v[2 * c]) + __shfl_xor_sync(0xffffffffu, b0 ? v[2 * c] : v[2 * c + 1], 8)) * 0.25f;
#pragma unroll
        for (uint32_t c = 0; c < 8; c++)
        {
            const uint32_t tk = 4 * c + 2 * b0 + b1;
            if (tk >= nr)
                continue;
            const size_t gr = r0 + tk;
            if (h)
                h[gr * h_rs + e] = v[c];
            if (a)
                a[gr * E + e] = v[c];
            if (hb)
                hb[gr * E + e] = __float2bfloat16_rn(v[c]);
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "r"(32));
}

typedef CUresult (*encode_fn)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                              const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

//------------------------------------------------------------
//Func : encode_of
//  in: none
// out: the driver's cuTensorMapEncodeTiled, or null
//------------------------------------------------------------
encode_fn encode_of()
{
    void * fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess
               ? QML_PTR_CAST(encode_fn, fn)
               : nullptr;
}

//------------------------------------------------------------
//Func : sm_count
//  in: none
// out: the GPU's SMs (one GPU generation a build)
//------------------------------------------------------------
uint32_t sm_count()
{
    static const uint32_t sms = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? QML_CAST(uint32_t, v) : 1u;
    }();
    return sms;
}

//------------------------------------------------------------
//Func : few_route
//the read of a decode step's rows (33 .. 128, fp32 streams; sm100_mhc_supported) with the previous site's mix or not:
//mhc_few_down_k and mhc_few_up_k. Workspace row: z (bf16 [R]) at its start, r in the inject slot
//  in: p — the site; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t few_route(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    static const encode_fn f = encode_of();
    const bool set = qml_tensor_per_device<bool>([&] {
        return cudaFuncSetAttribute(mhc_few_down_k<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_few_down_smem<32>)) == cudaSuccess &&
               cudaFuncSetAttribute(mhc_few_down_k<32>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
               cudaFuncSetAttribute(mhc_few_down_k<k_few_wide>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_few_down_smem<k_few_wide>)) == cudaSuccess &&
               cudaFuncSetAttribute(mhc_few_down_k<k_few_wide>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
               cudaFuncSetAttribute(mhc_few_up_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_few_up_smem)) == cudaSuccess;
    });
    if (!f || !set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    const uint32_t E = p->E, R = p->rank, nE = 4 * E, wst = 2 * nE + R + 4, OS = 2 * nE + R, tg = (p->rows + k_few_nt - 1) / k_few_nt;
    const bool wide = p->rows > 32 * k_few_tg;
    auto enc = [&](CUtensorMap * t, const void * d, uint32_t rank, const cuuint64_t * dims, const cuuint64_t * strides, const cuuint32_t * box) {
        const cuuint32_t es[3] = { 1, 1, 1 };
        return f(t, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, QML_CONST_CAST(void *, d), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    };
    const cuuint64_t ddw[2] = { nE, R }, ddj[2] = { nE, 4 }, ddz[2] = { QML_CAST(cuuint64_t, wst) * 2, p->rows }, ddu[3] = { R, E, 4 };
    const cuuint64_t sdw[1] = { QML_CAST(cuuint64_t, nE) * 2 }, sdz[1] = { QML_CAST(cuuint64_t, wst) * 4 }, sdu[2] = { QML_CAST(cuuint64_t, R) * 2, QML_CAST(cuuint64_t, E) * R * 2 };
    const cuuint32_t bw[2] = { 64, 128 }, bj[2] = { 64, 8 }, bz[2] = { 64, k_few_nt }, bu[3] = { 64, 8, 4 };
    CUtensorMap tw{}, tj{}, tz{}, tu{};
    float * coef = p->w_inj ? p->coef : nullptr;
    if (!enc(&tw, p->w_down, 2, ddw, sdw, bw) || (coef && !enc(&tj, p->w_inj, 2, ddj, sdw, bj)) || !enc(&tz, p->ws, 2, ddz, sdz, bz) || !enc(&tu, p->w_up, 3, ddu, sdu, bu))
        return QML_TENSOR_E_CUDA;
    cudaLaunchConfig_t lc{};
    lc.gridDim = dim3(R / 128, k_few_cl, k_few_tg), lc.blockDim = dim3(544), lc.dynamicSmemBytes = wide ? k_few_down_smem<k_few_wide> : k_few_down_smem<32>, lc.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1, at[0].val.clusterDim.y = k_few_cl, at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at, lc.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    if (cudaLaunchKernelEx(&lc, wide ? mhc_few_down_k<k_few_wide> : mhc_few_down_k<32>, tw, tj, p->x, E, p->norm_w, p->rows, (p->rows + k_few_tg - 1) / k_few_tg, p->ws, wst, 0u, OS, coef, p->eps, p->mix_coef, p->mix_h, p->mix_h_rs, p->mix_a,
                           p->x_out) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    return qml_tensor_launch(mhc_few_up_k, dim3(E / 32, tg), dim3(160), k_few_up_smem, st, tu, tz, p->mix_coef ? p->x_out : p->x, E, p->norm_w, p->rows, p->ws, wst, 0u, OS,
                             p->h, p->h_rs, p->w_inj && p->a != p->h ? p->a : nullptr, QML_PTR_CAST(__nv_bfloat16 *, p->h_bf)) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : few_supported
//  in: p — a site
// out: true when few_route takes it: the gated kind, bf16 weights, 33 .. 128 rows of fp32 streams, 4 streams of 2,048, rank 256, the
//      rows and weights 16-byte aligned, on a GPU whose SMs hold mhc_few_down_k's clusters at once
//------------------------------------------------------------
bool few_supported(const qml_tensor_mhc_t * p)
{
    const auto al = [](const void * q) { return QML_PTR_CAST(uintptr_t, q) % 16 == 0; };
    return !p->fixed_order && p->rows > k_few_nt && p->rows <= k_few_rows && p->x_type == QML_TENSOR_T_F32 && p->w_type != QML_TENSOR_T_Q8_0R && p->n == 4 && p->rank == 256 &&
           p->E * 4 == k_few_cl * k_few_ck && (p->h || p->h_bf) && p->ws && p->norm_w && p->w_down && p->w_up && p->h_rs % 4 == 0 && al(p->x) && al(p->ws) &&
           al(p->norm_w) && al(p->w_up) && al(p->w_down) && al(p->w_inj) && (!p->w_inj || (p->coef && al(p->coef))) && sm_count() >= 4 * k_few_cl &&
           (!p->mix_coef || (p->mix_h && p->mix_a && p->x_out && p->x_out != p->x && al(p->mix_h) && al(p->mix_a) && al(p->x_out) && p->mix_h_rs % 4 == 0));
}

//------------------------------------------------------------
//Func : tile_maps
//mhc_up_k's tensor maps: a round's workspace rows read as bf16 (z: box 64 values x 128 rows, 128-byte swizzle; the normed
//streams: box 32 x 128, 64-byte swizzle; rows past the round read as zeros), W_up [4 E][256] (box 64 x 32, 128-byte
//swizzle), and the outputs of the round's rows: h and a (fp32, box 32 x 128, 128-byte swizzle), h_bf (bf16, box 32 x 128,
//64-byte swizzle); rows past the round are not written
//  in: m (out) — tz, tx, tw, th, ta, tb; ws — the round's first row; wst — floats a row; S — rows; w_up; E; h, h_rs; a, hb;
//      h, a, hb NULL: not encoded
// out: true when encoded
//------------------------------------------------------------
bool tile_maps(CUtensorMap m[6], const float * ws, uint32_t wst, uint32_t S, const void * w_up, uint32_t E, const float * h, uint64_t h_rs, const float * a,
               const void * hb)
{
    static const encode_fn f = encode_of();
    if (!f)
        return false;
    auto enc = [&](CUtensorMap * t, CUtensorMapDataType ty, const void * p, cuuint64_t d0, cuuint64_t d1, cuuint64_t rb, cuuint32_t b0, cuuint32_t b1,
                   CUtensorMapSwizzle sz) {
        const cuuint64_t dims[2] = { d0, d1 }, strides[1] = { rb };
        const cuuint32_t box[2] = { b0, b1 }, es[2] = { 1, 1 };
        return f(t, ty, 2, QML_CONST_CAST(void *, p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    };
    const CUtensorMapDataType bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f32 = CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    const cuuint64_t wb = QML_CAST(cuuint64_t, wst) * 4;
    return enc(&m[0], bf, ws, QML_CAST(cuuint64_t, wst) * 2, S, wb, 64, k_tm, CU_TENSOR_MAP_SWIZZLE_128B) &&
           enc(&m[1], bf, ws, QML_CAST(cuuint64_t, wst) * 2, S, wb, 32, k_tm, CU_TENSOR_MAP_SWIZZLE_64B) &&
           enc(&m[2], bf, w_up, 256, 4 * QML_CAST(cuuint64_t, E), 512, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B) &&
           (!h || enc(&m[3], f32, h, E, S, h_rs * 4, 32, k_tm, CU_TENSOR_MAP_SWIZZLE_128B)) &&
           (!a || enc(&m[4], f32, a, E, S, QML_CAST(cuuint64_t, E) * 4, 32, k_tm, CU_TENSOR_MAP_SWIZZLE_128B)) &&
           (!hb || enc(&m[5], bf, hb, E, S, QML_CAST(cuuint64_t, E) * 2, 32, k_tm, CU_TENSOR_MAP_SWIZZLE_64B));
}
}   // namespace

//------------------------------------------------------------
//Func : sm100_mhc_supported
//  in: p — a site (qml_tensor_mhc_route's arguments)
// out: 1 when sm100_mhc_route takes it: the gated kind, more than 64 rows through dense, bf16 streams, no mix, 4 streams of E
//      with 4 E = 32 x 256, rank 256, the rows and weights 16-byte aligned; h or h_bf (h NULL: h_bf alone; a NULL: not written);
//      or few_supported's 33 .. 128 rows; with fixed_order any row count and fp32 or bf16 streams (dense: one plan)
//------------------------------------------------------------
int sm100_mhc_supported(const qml_tensor_mhc_t * p)
{
    if (p && p->kind == QML_TENSOR_MHC_GATED && few_supported(p))
        return 1;
    const bool fx = p && p->fixed_order && p->w_type != QML_TENSOR_T_Q8_0R && (p->x_type == QML_TENSOR_T_F32 || p->x_type == QML_TENSOR_T_BF16) && p->rows;
    return p && p->kind == QML_TENSOR_MHC_GATED && p->dense && (fx || (!p->fixed_order && p->rows > 64 && p->x_type == QML_TENSOR_T_BF16)) && !p->mix_coef && p->n == 4 && p->rank == 256 &&
           p->E * 4 == k_sp * 256 && (p->h || p->h_bf) && p->ws && p->norm_w && p->w_down && p->w_up && p->h_rs % 4 == 0 &&
           QML_PTR_CAST(uintptr_t, p->x) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->ws) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->norm_w) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, p->w_up) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->w_down) % 16 == 0 && QML_PTR_CAST(uintptr_t, p->h) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, p->a) % 16 == 0 && (!p->w_inj || QML_PTR_CAST(uintptr_t, p->w_inj) % 16 == 0) &&
           (!p->h_bf || QML_PTR_CAST(uintptr_t, p->h_bf) % 16 == 0);
}

//------------------------------------------------------------
//Func : sm100_mhc_route
//the read of a site sm100_mhc_supported takes. Workspace row: the normed streams (bf16 [n E]) at the start, z (bf16 [R]) at
//n E / 2 floats, W_down's output (fp32 [R]) after it, r in the inject slot (the tensor library's layout); the 4 x 32
//partials of W_inj's products at n E floats (the tensor library's W_up output, not written here)
//  in: p — the site; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t sm100_mhc_route(const qml_tensor_mhc_t * p, cudaStream_t st)
{
    if (!sm100_mhc_supported(p))
        return QML_TENSOR_E_ARG;
    if (few_supported(p))
        return few_route(p, st);
    const uint32_t n = p->n, E = p->E, R = p->rank, nE = n * E, wst = 2 * nE + R + 4 * ((n + 3) / 4);
    const uint32_t OZ = nE / 2, OD = nE / 2 + R, OP = nE;
    const size_t row_b = QML_CAST(size_t, wst) * 4, cw = 2 * n + n * n;
    const bool up_set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(mhc_up_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_up_smem)) == cudaSuccess; });
    const uint32_t sms = sm_count();
    if (!up_set)
        return cudaGetLastError(), QML_TENSOR_E_SPACE;
    for (uint32_t r0 = 0; r0 < p->rows; r0 += k_rows)
    {
        const uint32_t S = std::min(k_rows, p->rows - r0);
        // jobs: E / 32 value ranges x 128-row tiles over one block an SM (k_up_smem)
        const uint32_t J = (E / k_up_cv) * ((S + k_tm - 1) / k_tm), G = std::min(sms, J);
        float * ws = p->ws + QML_CAST(size_t, r0) * wst;
        float * coef = p->w_inj && p->coef ? p->coef + r0 * cw : nullptr;
        // W_inj's rows right after W_down's (one matrix, zero rows to a multiple of 16; qml_tensor_mhc_t.w_inj): its products as
        // more columns of W_down's GEMM at OD + R, in place of mhc_scale_k's dot products (4,096 rows: mhc_scale_k 47.3 -> 32.6 us)
        const uint32_t n_di = (R + n + 15) / 16 * 16;
        const bool inj_gemm = coef && QML_PTR_CAST(const char *, p->w_inj) == QML_PTR_CAST(const char *, p->w_down) + QML_CAST(size_t, R) * nE * 2 && OD + n_di <= OP;
        qml_tensor_dense_call_t c{};
        c.w_type = QML_TENSOR_T_BF16, c.w = p->w_down, c.w_nb1 = QML_CAST(size_t, nE) * 2, c.n = inj_gemm ? n_di : R, c.k = nE, c.in = ws, c.in_nb1 = row_b, c.n_tokens = S;
        c.out = ws + OD, c.out_nb1 = row_b, c.in_type = QML_TENSOR_T_BF16;
        qml_tensor_status_t q;
        auto scale = [&](auto * x) {
            return qml_tensor_launch(mhc_scale_k<std::remove_cv_t<std::remove_pointer_t<decltype(x)>>>, dim3(n, S), dim3(256), 0, st, x + QML_CAST(size_t, r0) * nE, n, E,
                                     p->norm_w, R, ws, wst, p->eps, coef && !inj_gemm ? QML_PTR_CAST(const __nv_bfloat16 *, p->w_inj) : nullptr, OP);
        };
        if ((p->x_type == QML_TENSOR_T_F32 ? scale(p->x) : scale(QML_PTR_CAST(const __nv_bfloat16 *, p->x))) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        if ((q = qml_tensor_dense_matmul(p->dense, &c, st)) != QML_TENSOR_OK)
            return q;
        float * h = p->h ? p->h + QML_CAST(size_t, r0) * p->h_rs : nullptr, * a = p->w_inj && p->a && p->a != p->h ? p->a + QML_CAST(size_t, r0) * E : nullptr;
        __nv_bfloat16 * hb = p->h_bf ? QML_PTR_CAST(__nv_bfloat16 *, p->h_bf) + QML_CAST(size_t, r0) * E : nullptr;
        CUtensorMap tm[6] = {};
        if (!tile_maps(tm, ws, wst, S, p->w_up, E, h, p->h_rs, a, hb))
            return QML_TENSOR_E_CUDA;
        if (qml_tensor_launch(mhc_silu_k, dim3((S + 7) / 8), dim3(256), 0, st, S, n, R, ws, wst, OD, OZ, OP, coef, inj_gemm ? OD + R : 0u) != cudaSuccess ||
            qml_tensor_launch(mhc_up_k, dim3(G), dim3(576), k_up_smem, st, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], S, E, (h ? 1u : 0u) | (a ? 2u : 0u) | (hb ? 4u : 0u)) !=
                cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}
