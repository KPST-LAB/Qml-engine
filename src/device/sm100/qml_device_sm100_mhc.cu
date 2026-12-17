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
// The workspace rows keep the tensor library's layout (qml_tensor_mhc_t.ws).

#include "qml/qml_platform.h"
#include "device/sm100/qml_device_sm100.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <cuda.h>
#include <cuda_bf16.h>

#include <algorithm>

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
//  in: x — bf16 streams [rows][n][E]; n, E (E / 256 = 8); norm_w; R; ws, wst; eps; w_inj (or NULL); op
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) mhc_scale_k(const __nv_bfloat16 * x, uint32_t n, uint32_t E, const float * norm_w, uint32_t R, float * ws, uint32_t wst,
                                                   float eps, const __nv_bfloat16 * w_inj, uint32_t op)
{
    __shared__ float ss[8];
    const uint32_t i = blockIdx.x, row = blockIdx.y, w8 = threadIdx.x / 32, lane = threadIdx.x % 32, sp = i * 8 + w8;
    const uint32_t e = w8 * 256 + lane * 8;
    const size_t nE = QML_CAST(size_t, n) * E, k = QML_CAST(size_t, i) * E + e;   // values k .. k + 7 of the flattened streams
    const float4 ga = *QML_PTR_CAST(const float4 *, norm_w + k), gb = *QML_PTR_CAST(const float4 *, norm_w + k + 4);
    qml_tensor_griddep_wait();
    float xv[8];
    f8_of(x + QML_CAST(size_t, row) * nE + k, xv);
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
//      with 4 E = 32 x 256, rank 256, the rows and weights 16-byte aligned; h or h_bf (h NULL: h_bf alone; a NULL: not written)
//------------------------------------------------------------
int sm100_mhc_supported(const qml_tensor_mhc_t * p)
{
    return p && p->kind == QML_TENSOR_MHC_GATED && p->rows > 64 && p->dense && p->x_type == QML_TENSOR_T_BF16 && !p->mix_coef && p->n == 4 && p->rank == 256 &&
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
        if (qml_tensor_launch(mhc_scale_k, dim3(n, S), dim3(256), 0, st, QML_PTR_CAST(const __nv_bfloat16 *, p->x) + QML_CAST(size_t, r0) * nE, n, E, p->norm_w, R,
                              ws, wst, p->eps, coef && !inj_gemm ? QML_PTR_CAST(const __nv_bfloat16 *, p->w_inj) : nullptr, OP) != cudaSuccess)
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
