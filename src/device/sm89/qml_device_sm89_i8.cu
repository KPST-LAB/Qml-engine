// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89_i8.cu — the RTX 4090 module's grouped int8 expert matmuls (device/qml_device.h
// qml_device_i8_group_t): out[j][n] = sum over K of W_e[n][k] x[j][k], W in its GGUF
// blocks, x from qml_tensor_quant_rows (32 int8 values, an fp32 scale and the group's input sum). sm_89 only.
//   i8g_k block = (64 weight rows, one group: a used expert's chunk of at most 64 input rows), 256 threads, two blocks per
//         SM. A K step is 256 values: the input rows' int8 values by cp.async into shared memory (rows 272 bytes apart, so
//         the eight rows an ldmatrix reads fall in different banks), and each thread decodes two (row, 32-value group) of
//         the weights with the decode path's gdec into int8 codes and the group's scale a and min b. Warp (wm, wn) takes
//         weight rows 16 wm .. 16 wm + 15 and input rows wn NP / 2 .. (wn + 1) NP / 2 - 1: per 32-value group one
//         mma.sync m16n8k32 s32 += s8 x s8 per 8 input rows starts a fresh integer sum, added in fp32 as
//         acc = fma(a dx, float(sum), acc), then for Q4_K / Q5_K acc = fma(-b, xs, acc) (float(sum) by small_float: no
//         conversion unit). Q6_K / Q3_K (a scale per 16 values): two m16n8k16, the sums ia s0 + ib s1 in int32, then the
//         same fma. The next step's weight bytes are prefetched into L1 while a step is decoded; a group's MMAs are all
//         issued before their sums are scaled; a warp whose input rows are all past the group's skips its MMAs.
// Every output value's sum runs over K in order: the same bits for any grouping of the rows.

#include "qml/qml_platform.h"
#include "device/sm89/qml_device_sm89.h"
#include "tensor/qml_tensor_decode.cuh"

#include <algorithm>

namespace
{
constexpr int k_wm = 64;      // weight rows of a block
constexpr int k_sp = 272;     // shared-memory row pitch in bytes (256 values + 16)

//------------------------------------------------------------
//Type : g89_t — one i8g_k launch's operands (qml_device_i8_group_t)
//------------------------------------------------------------
struct g89_t
{
    const uint8_t * w;
    uint64_t        w_nb1;
    uint32_t        n_rows, K;
    const int8_t *  xq;
    const float *   xd, * xs;
    const int32_t * nu, * eu, * eo, * out_row;   // nu NULL: one matrix, chunks of NP input rows (sm89_i8_gemm)
    float *         out;
    size_t          out_ld;
    uint32_t        rows;                       // input rows (nu NULL)
    uint64_t        part_stride;                // K in gridDim.z parts: part z writes out + z * part_stride (0: one part)
};

//------------------------------------------------------------
//Func : h16_of
//  in: T — QML_TENSOR_T_*
// out: whether the type has a scale per 16 values (Q6_K, Q3_K)
//------------------------------------------------------------
template <int T> __host__ __device__ constexpr bool h16_of()
{
    return T == QML_TENSOR_T_Q6_K || T == QML_TENSOR_T_Q3_K;
}

//------------------------------------------------------------
//Func : smem_addr
//  in: p — shared memory
// out: its 32-bit shared address
//------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_addr(const void * p)
{
    return QML_CAST(uint32_t, __cvta_generic_to_shared(p));
}

//------------------------------------------------------------
//Func : cp16
//one 16-byte cp.async (n 0: the 16 bytes zero)
//  in: dst — shared; src — global; n — 16 or 0
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cp16(void * dst, const void * src, uint32_t n)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(n));
}

//------------------------------------------------------------
//Func : ldsm_x4 / ldsm_x2
//ldmatrix of four / two 8 x 16-byte matrices
//  in: r (out); a — this lane's row address
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], uint32_t a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

//------------------------------------------------------------
//Func : mma_k32 / mma_k16
//mma.sync m16n8k32 / m16n8k16 s32 = s8 x s8, the sum started fresh
//  in: d (out); a; b
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_k32(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

//------------------------------------------------------------
//Func : small_float
//an int32 of magnitude below 2^22 as fp32 (exact) without the conversion unit (a quarter of the fp32 rate on sm_89): its
//bits added to those of 1.5 * 2^23, then that value subtracted
//  in: v
// out: float(v)
//------------------------------------------------------------
__device__ __forceinline__ float small_float(int v)
{
    return __fsub_rn(__int_as_float(v + 0x4B400000), 12582912.0f);
}

//------------------------------------------------------------
//Func : i8g_k
//one (64-row tile, group) of the grouped matmul (see the file comment)
//  in: T, NP templates (NP: input rows of a chunk, 16 / 32 / 64), ST (K in parts: Q4_K staged, two blocks an SM); p
// out: none
//------------------------------------------------------------
template <int T, int NP, bool ST = false> __global__ void __launch_bounds__(256, NP == 16 && !ST ? 4 : 2) i8g_k(const g89_t p)
{
    constexpr bool H16 = h16_of<T>();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv, SB = 256 / bv * bb;   // bytes of 256 values of a row
    constexpr int NW = NP / 2, NT = NW / 8;                                       // input rows of a warp; its 8-row tiles
    // short passes of Q4_K in K parts (ST; 16-byte aligned rows and steps; Q5_K's two buffers do not fit 48 KB; alone, two blocks
    // an SM made 8-row passes slower, 25.6 -> 27.3 ms on RTX 4090 Muse Glimmer): the tile's weight bytes of the
    // next step copied into shared memory (cp.async, two buffers) while this step is decoded from the other, instead of the L1
    // prefetch (the same values)
    constexpr bool STAGE = ST && NP == 16 && T == QML_TENSOR_T_Q4_K && SB % 16 == 0;
    __shared__ __align__(16) uint8_t wsm[STAGE ? 2 * k_wm * SB : 16];
    __shared__ __align__(16) uint8_t as[k_wm * k_sp];
    __shared__ __align__(16) uint8_t xs[NP * k_sp];
    __shared__ float wa[k_wm * 8], wb[k_wm * 8];
    __shared__ __align__(16) float xd[NP * 8], xsum[NP * 8];
    __shared__ int2 wi[H16 ? k_wm * 8 : 1];
    const int u = QML_CAST(int, blockIdx.y);
    if (p.nu && u >= __ldcg(p.nu))
        return;
    const int t0 = p.nu ? __ldcg(p.eo + u) : u * NP, tv = p.nu ? __ldcg(p.eo + u + 1) - t0 : min(NP, QML_CAST(int, p.rows) - t0);
    const int o0 = QML_CAST(int, blockIdx.x) * k_wm;
    const uint8_t * wbase = p.w + (QML_CAST(uint64_t, p.nu ? __ldcg(p.eu + u) : 0) * p.n_rows + QML_CAST(uint64_t, o0)) * p.w_nb1;
    const int t = QML_CAST(int, threadIdx.x), warp = t >> 5, lane = t & 31, wm = warp & 3, wn = warp >> 2;
    const uint32_t kg = p.K / 32;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    // the K steps of this block's part (gridDim.z parts, consecutive ranges)
    const int nks_all = QML_CAST(int, p.K / 256), per = (nks_all + QML_CAST(int, gridDim.z) - 1) / QML_CAST(int, gridDim.z);
    const int ks0 = QML_CAST(int, blockIdx.z) * per, nks = min(nks_all, ks0 + per);
    float * const pout = p.out + QML_CAST(uint64_t, blockIdx.z) * p.part_stride;
    // this thread's two (row, group) tasks: rows rr0 and rr0 + 32, group g; the lines of a row's next step prefetched into
    // L1 by its groups' threads (line g of the step's bytes)
    const int rr0 = t >> 3, g0 = t & 7;
    const auto prefetch = [&](int ks) {
#pragma unroll
        for (int it = 0; it < 2; it++)
            if (QML_CAST(uint32_t, g0) * 128 < SB + 127)
                asm volatile("prefetch.global.L1 [%0];\n" ::"l"(wbase + QML_CAST(uint64_t, rr0 + 32 * it) * p.w_nb1 + QML_CAST(uint64_t, ks) * SB + g0 * 128));
    };
    // STAGE: the tile's bytes of step ks into buffer b
    const auto stage = [&](int ks, int b) {
        for (int i = t; i < k_wm * QML_CAST(int, SB / 16); i += 256)
        {
            const int r = i / QML_CAST(int, SB / 16), c = i % QML_CAST(int, SB / 16);
            cp16(wsm + (b * k_wm + r) * SB + c * 16, wbase + QML_CAST(uint64_t, r) * p.w_nb1 + QML_CAST(uint64_t, ks) * SB + c * 16, 16u);
        }
    };
    if constexpr (STAGE)
    {
        stage(ks0, 0);
        asm volatile("cp.async.commit_group;\n" ::);
    }
    else
        prefetch(ks0);
    for (int ks = ks0; ks < nks; ks++)
    {
        if (!STAGE && ks + 1 < nks)
            prefetch(ks + 1);
        // the chunk's input rows, their scales and group sums (rows past the group: zeros)
        for (int i = t; i < NP * 16; i += 256)
        {
            const int r = i >> 4, c = i & 15;
            const bool ok = r < tv;
            cp16(xs + r * k_sp + c * 16, p.xq + QML_CAST(size_t, t0 + (ok ? r : 0)) * p.K + QML_CAST(size_t, ks) * 256 + c * 16, ok ? 16u : 0u);
        }
        if (t < NP * 4)
        {
            const int r = t >> 2, c = t & 1;
            const bool ok = r < tv;
            const size_t at = QML_CAST(size_t, t0 + (ok ? r : 0)) * kg + QML_CAST(size_t, ks) * 8 + c * 4;
            if (t & 2)
                cp16(xsum + r * 8 + c * 4, p.xs + at, ok ? 16u : 0u);
            else
                cp16(xd + r * 8 + c * 4, p.xd + at, ok ? 16u : 0u);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        if constexpr (STAGE)
        {
            // the next step's bytes in flight, this step's (and the inputs) waited for
            if (ks + 1 < nks)
                stage(ks + 1, (ks + 1 - ks0) & 1);
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            __syncthreads();
        }
        // the tile's 64 rows x 8 groups decoded, two per thread
#pragma unroll
        for (int it = 0; it < 2; it++)
        {
            const int rr = rr0 + 32 * it, g = g0;
            const uint32_t k0 = QML_CAST(uint32_t, g) * 32;
            gw_t gw;
            if constexpr (STAGE)
                gw = gdec<T, false>(wsm + (((ks - ks0) & 1) * k_wm + rr) * SB + (k0 / bv) * bb, k0 % bv);
            else
                gw = gdec<T, true>(wbase + QML_CAST(uint64_t, rr) * p.w_nb1 + QML_CAST(uint64_t, ks) * SB + (k0 / bv) * bb, k0 % bv);
            uint4 * row = QML_PTR_CAST(uint4 *, as + rr * k_sp + g * 32);
            row[0] = make_uint4(gw.c[0], gw.c[1], gw.c[2], gw.c[3]);
            row[1] = make_uint4(gw.c[4], gw.c[5], gw.c[6], gw.c[7]);
            wa[rr * 8 + g] = gw.a;
            if constexpr (H16)
                wi[rr * 8 + g] = make_int2(gw.ia, gw.ib);
            else
                wb[rr * 8 + g] = gw.b;
        }
        if constexpr (!STAGE)
            asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();
        const int ra = wm * 16 + (lane >> 2);
        // the warp's 8-row tiles that hold rows of the group (0: the warp only waits at the barriers)
        if (wn * NW < tv)
        {
#pragma unroll
            for (int g = 0; g < 8; g++)
            {
                uint32_t a[4];
                ldsm_x4(a, smem_addr(as + (wm * 16 + (lane & 15)) * k_sp + g * 32 + (lane >> 4) * 16));
                const float a0 = wa[ra * 8 + g], a1 = wa[(ra + 8) * 8 + g];
                // every tile's MMA first, then their sums scaled (the MMAs in flight together)
                float f[NT][4];
#pragma unroll
                for (int j = 0; j < NT; j++)
                {
                    uint32_t b[2];
                    ldsm_x2(b, smem_addr(xs + (wn * NW + j * 8 + (lane & 7)) * k_sp + g * 32 + ((lane >> 3) & 1) * 16));
                    if constexpr (H16)
                    {
                        int d[4], e[4];
                        mma_k16(d, a[0], a[1], b[0]);
                        mma_k16(e, a[2], a[3], b[1]);
                        const int2 i0 = wi[ra * 8 + g], i1 = wi[(ra + 8) * 8 + g];
                        f[j][0] = QML_CAST(float, i0.x * d[0] + i0.y * e[0]), f[j][1] = QML_CAST(float, i0.x * d[1] + i0.y * e[1]);
                        f[j][2] = QML_CAST(float, i1.x * d[2] + i1.y * e[2]), f[j][3] = QML_CAST(float, i1.x * d[3] + i1.y * e[3]);
                    }
                    else
                    {
                        int d[4];
                        mma_k32(d, a, b);
#pragma unroll
                        for (int i = 0; i < 4; i++)
                            f[j][i] = small_float(d[i]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; j++)
                {
                    const int c = wn * NW + j * 8 + 2 * (lane & 3);
                    const float x0 = xd[c * 8 + g], x1 = xd[(c + 1) * 8 + g];
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[j][i] = __fmaf_rn(__fmul_rn((i & 2) ? a1 : a0, (i & 1) ? x1 : x0), f[j][i], acc[j][i]);
                    if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
                    {
                        const float b0 = wb[ra * 8 + g], b1 = wb[(ra + 8) * 8 + g], s0 = xsum[c * 8 + g], s1 = xsum[(c + 1) * 8 + g];
#pragma unroll
                        for (int i = 0; i < 4; i++)
                            acc[j][i] = __fmaf_rn(-((i & 2) ? b1 : b0), (i & 1) ? s1 : s0, acc[j][i]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int c = wn * NW + j * 8 + 2 * (lane & 3) + (i & 1), row = o0 + wm * 16 + (lane >> 2) + ((i & 2) ? 8 : 0);
            if (c < tv)
                pout[QML_CAST(size_t, p.out_row ? __ldcg(p.out_row + t0 + c) : t0 + c) * p.out_ld + QML_CAST(size_t, row)] = acc[j][i];
        }
}

//------------------------------------------------------------
//Func : part_sum_k
//out[t][r] = the parts' sums ws[z][t][r] added in part order
//------------------------------------------------------------
__global__ void part_sum_k(const float * ws, uint32_t parts, uint32_t T, uint32_t n, float * out, size_t out_ld)
{
    const size_t all = QML_CAST(size_t, T) * n;
    for (size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x; i < all; i += QML_CAST(size_t, gridDim.x) * blockDim.x)
    {
        float s = ws[i];
        for (uint32_t z = 1; z < parts; z++)
            s = __fadd_rn(s, ws[z * all + i]);
        out[(i / n) * out_ld + i % n] = s;
    }
}

//------------------------------------------------------------
//Func : parts_of
//parts of K for a short pass's tiles: the count (1 .. 32, a divisor-friendly split of the K steps) whose blocks fill the SMs
//most evenly (blocks / (SMs x the most blocks an SM runs)); the fewest parts among equals
//  in: tiles; steps — K / 256
// out: parts
//------------------------------------------------------------
uint32_t parts_of(uint32_t tiles, uint32_t steps)
{
    static const uint32_t sms = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return QML_CAST(uint32_t, n > 0 ? n : 1);
    }();
    uint32_t best = 1;
    double be = 0.0;
    for (uint32_t s = 1; s <= 32 && s <= steps; s++)
    {
        if ((steps + s - 1) / s * (s - 1) >= steps)
            continue;                                                     // an empty last part
        const uint32_t units = tiles * s, per = (units + sms - 1) / sms;
        const double e = QML_CAST(double, units) / (QML_CAST(double, sms) * per);
        if (e > be + 0.02)
            be = e, best = s;
    }
    return best;
}

//------------------------------------------------------------
//Func : part_ws
//the device's workspace for the parts' sums, grown to n floats (not while the stream is captured: NULL then)
//  in: n; st
// out: workspace, or NULL
//------------------------------------------------------------
float * part_ws(size_t n, cudaStream_t st)
{
    static float * ws[16] = {};
    static size_t have[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16)
        return nullptr;
    if (have[dev] >= n)
        return ws[dev];
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone)
        return nullptr;
    cudaStreamSynchronize(st);
    cudaFree(ws[dev]);
    ws[dev] = nullptr, have[dev] = 0;
    if (cudaMalloc(&ws[dev], n * sizeof(float)) != cudaSuccess)
    {
        cudaGetLastError();
        return nullptr;
    }
    have[dev] = n;
    return ws[dev];
}

//------------------------------------------------------------
//Func : group_launch
//sm89_i8_group_gemm for one weight type
//  in: T template; g (checked); st
// out: status
//------------------------------------------------------------
template <int T> qml_tensor_status_t group_launch(const qml_device_i8_group_t * g, cudaStream_t st)
{
    const g89_t p{ QML_PTR_CAST(const uint8_t *, g->w), g->w_nb1, g->n_rows, g->K, g->xq, g->xd, g->xs, g->nu, g->eu, g->eo, g->out_row, g->out, g->out_ld, g->rows, 0 };
    const dim3 grid(g->n_rows / k_wm, g->max_groups, 1);
    if (g->max_rows <= 16)
        i8g_k<T, 16><<<grid, 256, 0, st>>>(p);
    else if (g->max_rows <= 32)
        i8g_k<T, 32><<<grid, 256, 0, st>>>(p);
    else
        i8g_k<T, 64><<<grid, 256, 0, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
//------------------------------------------------------------
//Func : gemm_launch
//sm89_i8_gemm for one weight type: block (64-row tile, chunk of 64 input rows; 32 / 16 for passes that short)
//  in: T template; g (checked); st
// out: status
//------------------------------------------------------------
template <int T> qml_tensor_status_t gemm_launch(const qml_device_i8_gemm_t * g, cudaStream_t st)
{
    g89_t p{ QML_PTR_CAST(const uint8_t *, g->w), g->w_nb1, g->n_rows, g->K, g->xq, g->xd, g->xs, nullptr, nullptr, nullptr, nullptr, g->out, g->out_ld, g->T, 0 };
    const unsigned tiles = g->n_rows / k_wm;
    const uint32_t parts = g->split && g->T <= 16 ? parts_of(tiles, g->K / 256) : 1u;
    if (parts > 1)
    {
        // K in parts: each part's sums into the workspace, then added in part order into out
        float * ws = part_ws(QML_CAST(size_t, parts) * g->T * g->n_rows, st);
        if (ws)
        {
            p.out = ws, p.out_ld = g->n_rows, p.part_stride = QML_CAST(uint64_t, g->T) * g->n_rows;
            i8g_k<T, 16, true><<<dim3(tiles, 1, parts), 256, 0, st>>>(p);
            const size_t n = QML_CAST(size_t, g->T) * g->n_rows;
            part_sum_k<<<QML_CAST(unsigned, std::min<size_t>(4096, (n + 255) / 256)), 256, 0, st>>>(ws, parts, g->T, g->n_rows, g->out, g->out_ld);
            return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
        }
    }
    if (g->T <= 16)
        i8g_k<T, 16><<<dim3(tiles, 1), 256, 0, st>>>(p);
    else if (g->T <= 32)
        i8g_k<T, 32><<<dim3(tiles, 1), 256, 0, st>>>(p);
    else
        i8g_k<T, 64><<<dim3(tiles, (g->T + 63) / 64), 256, 0, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : sm89_i8_supported
//  in: w_type; n_rows; K
// out: 1 when sm89_i8_gemm takes the shape (as sm89_i8_group_supported)
//------------------------------------------------------------
extern "C" int sm89_i8_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    return sm89_i8_group_supported(w_type, n_rows, K);
}

//------------------------------------------------------------
//Func : sm89_i8_rows
//  in: T — rows of a pass
// out: rows the x buffers of sm89_i8_gemm must hold: T (rows past it are not read)
//------------------------------------------------------------
extern "C" uint32_t sm89_i8_rows(uint32_t T)
{
    return T;
}

//------------------------------------------------------------
//Func : sm89_i8_gemm
//out[t][n] = W x[t] for a pass (i8g_k on one matrix, chunks of input rows; see the file comment)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st)
{
    if (!g || !g->w || !g->xq || !g->xd || !g->xs || !g->out || !g->T || !sm89_i8_supported(g->w_type, g->n_rows, g->K) || g->out_ld < g->n_rows ||
        g->w_nb1 % 2 || QML_PTR_CAST(uintptr_t, g->w) % 2 || QML_PTR_CAST(uintptr_t, g->xq) % 16 ||
        ((g->w_type == QML_TENSOR_T_Q4_K || g->w_type == QML_TENSOR_T_Q5_K) && (g->w_nb1 % 16 || QML_PTR_CAST(uintptr_t, g->w) % 16)))
        return QML_TENSOR_E_ARG;
    switch (g->w_type)
    {
    case QML_TENSOR_T_Q8_0: return gemm_launch<QML_TENSOR_T_Q8_0>(g, st);
    case QML_TENSOR_T_Q4_0: return gemm_launch<QML_TENSOR_T_Q4_0>(g, st);
    case QML_TENSOR_T_Q4_K: return gemm_launch<QML_TENSOR_T_Q4_K>(g, st);
    case QML_TENSOR_T_Q5_K: return gemm_launch<QML_TENSOR_T_Q5_K>(g, st);
    case QML_TENSOR_T_Q6_K: return gemm_launch<QML_TENSOR_T_Q6_K>(g, st);
    case QML_TENSOR_T_IQ3_XXS: return gemm_launch<QML_TENSOR_T_IQ3_XXS>(g, st);
    case QML_TENSOR_T_IQ3_S: return gemm_launch<QML_TENSOR_T_IQ3_S>(g, st);
    case QML_TENSOR_T_IQ4_XS: return gemm_launch<QML_TENSOR_T_IQ4_XS>(g, st);
    default: return gemm_launch<QML_TENSOR_T_Q3_K>(g, st);
    }
}

//------------------------------------------------------------
//Func : sm89_i8_group_supported
//  in: w_type; n_rows — rows of one matrix; K
// out: 1 when sm89_i8_group_gemm takes the shape (compute capability 8.9 or 8.6; Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS;
//      rows a multiple of 64, K of 256)
//------------------------------------------------------------
extern "C" int sm89_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    static const bool cc89 = [] {
        int dev = 0, major = 0, minor = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && (minor == 9 || minor == 6);
    }();
    const bool type_ok = w_type == QML_TENSOR_T_Q8_0 || w_type == QML_TENSOR_T_Q4_0 || w_type == QML_TENSOR_T_Q4_K || w_type == QML_TENSOR_T_Q5_K ||
                         w_type == QML_TENSOR_T_Q6_K || w_type == QML_TENSOR_T_Q3_K || w_type == QML_TENSOR_T_IQ3_XXS || w_type == QML_TENSOR_T_IQ3_S || w_type == QML_TENSOR_T_IQ4_XS;
    return cc89 && type_ok && n_rows && K && n_rows % k_wm == 0 && K % 256 == 0 ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm89_i8_group_gemm
//the groups' matmuls in one launch (i8g_k; see the file comment)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st)
{
    if (!g || !g->w || !g->xq || !g->xd || !g->xs || !g->nu || !g->eu || !g->eo || !g->out || !g->rows || !g->n_group || !g->max_groups ||
        !g->max_rows || g->max_rows > 64 || !sm89_i8_group_supported(g->w_type, g->n_rows, g->K) || g->out_ld < g->n_rows || g->w_nb1 % 2 ||
        QML_PTR_CAST(uintptr_t, g->w) % 2 || QML_PTR_CAST(uintptr_t, g->xq) % 16 ||
        ((g->w_type == QML_TENSOR_T_Q4_K || g->w_type == QML_TENSOR_T_Q5_K) && (g->w_nb1 % 16 || QML_PTR_CAST(uintptr_t, g->w) % 16)))
        return QML_TENSOR_E_ARG;
    switch (g->w_type)
    {
    case QML_TENSOR_T_Q8_0: return group_launch<QML_TENSOR_T_Q8_0>(g, st);
    case QML_TENSOR_T_Q4_0: return group_launch<QML_TENSOR_T_Q4_0>(g, st);
    case QML_TENSOR_T_Q4_K: return group_launch<QML_TENSOR_T_Q4_K>(g, st);
    case QML_TENSOR_T_Q5_K: return group_launch<QML_TENSOR_T_Q5_K>(g, st);
    case QML_TENSOR_T_Q6_K: return group_launch<QML_TENSOR_T_Q6_K>(g, st);
    case QML_TENSOR_T_IQ3_XXS: return group_launch<QML_TENSOR_T_IQ3_XXS>(g, st);
    case QML_TENSOR_T_IQ3_S: return group_launch<QML_TENSOR_T_IQ3_S>(g, st);
    case QML_TENSOR_T_IQ4_XS: return group_launch<QML_TENSOR_T_IQ4_XS>(g, st);
    default: return group_launch<QML_TENSOR_T_Q3_K>(g, st);
    }
}
