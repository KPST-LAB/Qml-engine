// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_mv.cu — the H200 module's int8-input matvec of several input rows with the one-row kernel's bits
// (device/qml_device.h mvq_rows): out[s][n] = W[n] x[s] for 3 <= S <= 16, W in Q4_K blocks, x from qml_tensor_quant_rows.
//   The one-row kernel (tensor/qml_tensor_matvec.cu mvq_rows) adds in lane l the terms of the 32-value groups l, l + 32,
//   l + 64, ... in group order, then the 32 lanes by warp_sum's tree. Here the 32 sums of an output are shared out over a
//   cluster of 2 blocks (4 where a half of the input rows does not fit into shared memory): a warp takes one tile of 16 weight
//   rows and the Q4_K blocks b (256 values, 8 groups) with b mod 4 = q, so its sums are the lanes 8 q .. 8 q + 7, each over
//   its groups in the same order. Within a round a warp waits for no other warp: the 144-byte blocks of its 16 rows come into
//   its own ring of shared memory by 16-byte copies, k_ahead pieces in flight, and the packed 4-bit codes go from there to the
//   tensor cores (a byte holds a value of one group and of the next: one ldmatrix gives two groups; the high nibbles stay in
//   place, 16 times as large, and their scale is a sixteenth). mma.sync m16n8k32 gives a group's exact integer sums as the
//   bits of 1.5 x 2^23 plus the sum, then gscale's fp32 terms follow. The input rows' codes and scales stay in shared memory
//   for all tiles. After a round the 8 sums of each output go to the block of the cluster that adds the 32.
//   H200, 16 rows, Muse Glimmer's matrices: gate and up 19,968 x 6,656 422 -> 99 us, down 6,656 x 19,968 476 -> 53, attention
//   output 6,656 x 4,096 70 -> 17, output layer 202,048 x 6,656 2,502 -> 466 (the decode matvec reads the weights every 8 rows).

#include "qml/qml_platform.h"
#include "device/sm90/qml_device_sm90.h"
#include "tensor/qml_tensor_decode.cuh"
#include "tensor/qml_tensor_reduce.cuh"
#include "tensor/qml_tensor_act.cuh"
#include "tensor/qml_tensor_launch.cuh"

#include <algorithm>
#include <type_traits>

namespace
{
constexpr uint32_t k_ns = 16;          // input rows of a call at most
// and at least: with 2 rows the decode matvec is as fast (H200, one layer of Muse Glimmer, 2 / 3 / 8 / 16 rows: 197 / 239 / 538 /
// 1,156 us there, 192 / 195 / 201 / 210 us here)
constexpr uint32_t k_min_s = 3;
constexpr uint32_t k_warps = 8;        // warps of a block (256 threads: one for each output of a tile)
constexpr uint32_t k_home = k_warps / 4;   // tiles whose sums a block adds at the end of a round
constexpr uint32_t k_ahead = 3;        // pieces (16 rows x one Q4_K block) of a warp's ring
constexpr uint32_t k_pb = 16 * 144;    // bytes of a piece
constexpr uint32_t k_xp = 336;         // an input row's 256 codes, 8 scales, 8 sums and 16 spare bytes (ldmatrix rows in other banks)
constexpr uint32_t k_part = 16 * k_ns * 128;   // bytes of a tile's sums: [16 rows x 16 input rows][32]
constexpr size_t k_smem_max = 227 * 1024;   // dynamic shared memory of a block at most (compute capability 9.0)

//------------------------------------------------------------
//Func : sa
//  in: p — shared memory
// out: its 32-bit shared address
//------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void * p) { return QML_CAST(uint32_t, __cvta_generic_to_shared(p)); }

//------------------------------------------------------------
//Func : cp16
//one 16-byte cp.async
//  in: dst — shared address; src — global memory
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cp16(uint32_t dst, const void * src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

//------------------------------------------------------------
//Func : cluster_sync
//all threads of all blocks of the cluster: arrive (release) and wait (acquire)
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cluster_sync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

//------------------------------------------------------------
//Func : ldm4
//ldmatrix m8n8.x4
//  in: f (out); a — the lane's shared address
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void ldm4(uint32_t (&f)[4], uint32_t a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(a));
}

//------------------------------------------------------------
//Func : mv_mma
//mma.sync m16n8k32 s32 = u8 x s8 of one 32-value group
//  in: d (out) — the bits of 1.5 x 2^23 plus the sum; a; b0, b1
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mv_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x4B400000));
}

//------------------------------------------------------------
//Func : mv_glu
//a gated op's output from its gate and up sums (qml_tensor_matvec.cu glu_of: the same functions in the same order)
//  in: OP; g; u; beta, vbeta
// out: the value
//------------------------------------------------------------
template <int OP> __device__ __forceinline__ float mv_glu(float g, float u, float beta, float vbeta)
{
    if constexpr (OP == QML_TENSOR_MV_SITUGLU)
        return __fmul_rn(situ_of(g, beta), soft_cap_of(u, vbeta));
    else
        return __fmul_rn(OP == QML_TENSOR_MV_GEGLU ? gelu_of(g) : silu_of(g), u);
}

//------------------------------------------------------------
//Func : byte_mul
//d times the 6-bit value v = byte I of w, rounded once: v 2^(8 I) sits in the low bits of the fp32 value 2^23 + v 2^(8 I); d is
//scaled by 2^-(8 I) and the 2^23 taken off in one fused step (that product is a power of two times d: exact)
//  in: I; w; d
// out: fmul_rn(d, float(v))
//------------------------------------------------------------
template <int I> __device__ __forceinline__ float byte_mul(uint32_t w, float d, uint32_t two23)
{
    constexpr float sc = I == 0 ? 1.0f : I == 1 ? 0x1p-8f : 0x1p-16f;
    const uint32_t v = I == 3 ? w >> 8 : w;
    const float e = __fmul_rn(d, sc);
    return __fmaf_rn(e, __uint_as_float((v & (0x3Fu << (I == 3 ? 16 : 8 * I))) | two23), __fmul_rn(e, -0x1p23f));
}

//------------------------------------------------------------
//Func : mv_static_for
//f(integral_constant<int, j>) for j = J .. N - 1
//  in: f
// out: none
//------------------------------------------------------------
template <int J, int N, class F> __device__ __forceinline__ void mv_static_for(F && f)
{
    if constexpr (J < N)
    {
        f(std::integral_constant<int, J>{});
        mv_static_for<J + 1, N>(f);
    }
}

//------------------------------------------------------------
//Func : tree_sum
//warp_sum's tree over the values its 32 lanes would hold
//  in: O — 16; v (overwritten)
// out: v[0]: the sum
//------------------------------------------------------------
template <int O> __device__ __forceinline__ void tree_sum(float (&v)[32])
{
#pragma unroll
    for (int l = 0; l < O; l++)
        v[l] = __fadd_rn(v[l], v[l + O]);
    if constexpr (O > 1)
        tree_sum<O / 2>(v);
}

//------------------------------------------------------------
//Func : mvr_k
//one block of a cluster of NC (see the file comment)
//  in: OP; NC; p — the call (Q4_K, int8 inputs, 3 <= S <= 16)
// out: none
//------------------------------------------------------------
template <int OP, uint32_t NC> __global__ void __launch_bounds__(k_warps * 32, 1) mvr_k(const qml_tensor_mv_t p, uint32_t two23)
{
    constexpr bool TWO = is_gated(OP);
    constexpr uint32_t TO = TWO ? 2 : 1;                               // weight tiles of 16 output rows
    constexpr uint32_t SETS = 4 / NC, WT = k_warps / SETS;                // warps of a block on one tile; tiles of a round
    extern __shared__ __align__(16) uint8_t smem[];
    const uint32_t t = threadIdx.x, wi = t >> 5, lane = t & 31, c = blockIdx.x % NC, cl = blockIdx.x / NC, ncl = gridDim.x / NC;
    const uint32_t part = sa(smem), xs0 = part + k_home * k_part, ring = xs0 + ((p.K / 256 + NC - 1) / NC) * k_ns * k_xp + wi * k_ahead * k_pb;
    const uint32_t nb = p.K / 256, set = SETS == 1 ? 0 : (wi ^ (wi >> 2)) & 1, ti = wi / SETS;
    const uint32_t gq = c + NC * set, np = (nb - gq + 3) / 4;           // the warp's lanes 8 gq .. 8 gq + 7; its pieces of a weight row
    const uint32_t ot = p.n_out / 16, G = p.K / 32, ns = p.S;
    // output tiles of the cluster: first .. first + mine (in turn over the clusters)
    const uint32_t mine = ot / ncl + (cl < ot % ncl ? 1 : 0), first = cl * (ot / ncl) + min(cl, ot % ncl);
    const uint32_t rounds = (mine * TO + WT - 1) / WT;
    // the lane's copies of a piece: from, to
    uint32_t so[5], ro[5];
#pragma unroll
    for (uint32_t z = 0; z < 4; z++)
    {
        const uint32_t r = z * 4 + (lane >> 3), o = 16 + (((lane ^ r) & 7) << 4);
        so[z] = QML_CAST(uint32_t, r * p.nb1) + o, ro[z] = ring + r * 144 + o;
    }
    so[4] = QML_CAST(uint32_t, (lane & 15) * p.nb1), ro[4] = ring + (lane & 15) * 144;
    const auto tile_at = [&](uint32_t rd) {
        const uint32_t wt = rd * WT + ti;                              // weight tile of the cluster
        return rd < rounds && wt < mine * TO ? QML_PTR_CAST(const uint8_t *, TWO && (wt & 1) ? p.w2 : p.w) + QML_CAST(uint64_t, (first + wt / TO) * 16) * p.nb1 + gq * 144 : nullptr;
    };
    uint32_t frd = 0, fi = 0;                                          // the next piece to fetch
    const uint8_t * fw = tile_at(0);
    const auto next = [&](uint32_t u) {
        if (fw)
        {
            const uint32_t d = u * k_pb;
#pragma unroll
            for (int z = 0; z < 4; z++)
                cp16(ro[z] + d, fw + so[z]);
            if (lane < 16)
                cp16(ro[4] + d, fw + so[4]);
            fw += 4 * 144;
        }
        asm volatile("cp.async.commit_group;\n" ::);
        if (++fi == np)
            fi = 0, frd++, fw = tile_at(frd);
    };
#pragma unroll
    for (uint32_t u = 0; u < k_ahead; u++)
        next(u);
    qml_tensor_griddep_wait();
    // the input rows' codes, scales and sums of this block's quarter of K: [piece][row][256 | 32 | 32]
    const uint32_t xn = (nb - c + NC - 1) / NC;                        // this block's Q4_K blocks of K
#pragma unroll 1
    for (uint32_t e = t; e < xn * ns * 20; e += k_warps * 32)
    {
        const uint32_t j = e % 20, s = (e / 20) % ns, i = e / (20 * ns), b = c + i * NC;
        const void * src = j < 16 ? QML_PTR_CAST(const void *, p.xq + QML_CAST(uint64_t, s) * p.K + b * 256 + j * 16)
                                  : QML_PTR_CAST(const void *, (j < 18 ? p.xd : p.xs) + QML_CAST(uint64_t, s) * G + b * 8 + (j & 1) * 4);
        cp16(xs0 + (i * k_ns + s) * k_xp + j * 16, src);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    uint32_t u = 0;
    for (uint32_t rd = 0; rd < rounds; rd++)
    {
        const uint32_t wt = rd * WT + ti;
        if (wt < mine * TO)
        {
            float acc[8][2][4];
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[j][n][i] = 0.0f;
#pragma unroll 1
            for (uint32_t i = 0; i < np; i++)
            {
                asm volatile("cp.async.wait_group 2;\n" ::: "memory");   // k_ahead - 1: this piece is there
                __syncwarp();
                const uint32_t d = ring + u * k_pb;
                uint32_t f[4][4];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    ldm4(f[j], d + (lane & 15) * 144 + 16 + j * 32 + (lane >> 4) * 16);
                uint32_t h[2][4];
#pragma unroll
                for (int r = 0; r < 2; r++)
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(h[r][0]), "=r"(h[r][1]), "=r"(h[r][2]), "=r"(h[r][3]) : "r"(d + ((lane >> 2) + r * 8) * 144));
                __syncwarp();
                next(u);                                               // the piece k_ahead further on takes this place
                u = u + 1 == k_ahead ? 0 : u + 1;
                // the 8 scales and mins (scale_min_k4) of the lane's two weight rows
                float wa[8][2], wb[8][2];
#pragma unroll
                for (int r = 0; r < 2; r++)
                {
                    __half_raw dr, mr;
                    dr.x = QML_CAST(unsigned short, h[r][0]), mr.x = QML_CAST(unsigned short, h[r][0] >> 16);
                    const float dv = __half2float(__half(dr)), mv = __half2float(__half(mr));
                    const uint32_t s1 = (h[r][3] & 0x0F0F0F0Fu) | ((h[r][1] >> 2) & 0x30303030u), m1 = ((h[r][3] >> 4) & 0x0F0F0F0Fu) | ((h[r][2] >> 2) & 0x30303030u);
                    // a group of high nibbles: its codes stay 16 times as large, its scale a sixteenth
                    mv_static_for<0, 4>([&](auto jc) {
                        constexpr int j = decltype(jc)::value;
                        const float dj = j & 1 ? dv * 0.0625f : dv;
                        wa[j][r] = byte_mul<j>(h[r][1], dj, two23), wb[j][r] = byte_mul<j>(h[r][2], mv, two23);
                        wa[4 + j][r] = byte_mul<j>(s1, dj, two23), wb[4 + j][r] = byte_mul<j>(m1, mv, two23);
                    });
                }
                const uint32_t x = xs0 + (i * SETS + set) * k_ns * k_xp;
#pragma unroll
                for (int n = 0; n < 2; n++)
                {
                    float dx[2][8], xs[2][8];
#pragma unroll
                    for (int s = 0; s < 2; s++)
#pragma unroll
                        for (int q = 0; q < 2; q++)
                        {
                            const uint32_t a = x + (n * 8 + 2 * (lane & 3) + s) * k_xp + 256 + q * 16;
                            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(dx[s][q * 4]), "=f"(dx[s][q * 4 + 1]), "=f"(dx[s][q * 4 + 2]), "=f"(dx[s][q * 4 + 3]) : "r"(a));
                            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(xs[s][q * 4]), "=f"(xs[s][q * 4 + 1]), "=f"(xs[s][q * 4 + 2]), "=f"(xs[s][q * 4 + 3]) : "r"(a + 32));
                        }
#pragma unroll
                    for (int j = 0; j < 4; j++)
                    {
                        uint32_t b[4];
                        ldm4(b, x + (n * 8 + (lane & 7)) * k_xp + j * 64 + (lane >> 3) * 16);
#pragma unroll
                        for (int g = 0; g < 2; g++)
                        {
                            uint32_t a[4];
#pragma unroll
                            for (int k = 0; k < 4; k++)
                                a[k] = f[j][k] & (g ? 0xF0F0F0F0u : 0x0F0F0F0Fu);
                            int e[4];
                            mv_mma(e, a, b[g * 2], b[g * 2 + 1]);
                            const int l = j * 2 + g;
#pragma unroll
                            for (int k = 0; k < 4; k++)
                            {
                                const float v = __fsub_rn(__int_as_float(e[k]), 12582912.0f);
                                const float y = __fsub_rn(__fmul_rn(__fmul_rn(wa[l][k >> 1], dx[k & 1][l]), v), __fmul_rn(wb[l][k >> 1], xs[k & 1][l]));
                                acc[l][n][k] = __fadd_rn(acc[l][n][k], y);
                            }
                        }
                    }
                }
            }
            // the 8 sums of each output to the block that adds the 32 (tile pairs of a gated op at one block)
            uint32_t home;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(home) : "r"(part + (ti % k_home) * k_part), "r"(ti / k_home));
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int k = 0; k < 4; k++)
                {
                    const uint32_t o = (((k & 2) * 4 + (lane >> 2)) * k_ns) + n * 8 + 2 * (lane & 3) + (k & 1);
                    const uint32_t sw = (o ^ (o >> 4)) & 7;
#pragma unroll
                    for (uint32_t q = 0; q < 2; q++)
                        asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(home + o * 128 + (((gq * 2 + q) ^ sw) << 4)), "f"(acc[q * 4][n][k]),
                                     "f"(acc[q * 4 + 1][n][k]), "f"(acc[q * 4 + 2][n][k]), "f"(acc[q * 4 + 3][n][k]) : "memory");
                }
        }
        // the thread's outputs of the round: places, and for an adding call the values there (on their way during the sums)
        constexpr uint32_t NT = k_home / TO;
        float * dst[NT], old[NT];
        uint32_t row[NT];
        const uint32_t s = t % k_ns;
#pragma unroll
        for (uint32_t tile = 0; tile < NT; tile++)
        {
            const uint32_t wt0 = rd * WT + c * k_home + tile * TO;
            row[tile] = (first + wt0 / TO) * 16 + t / k_ns;
            dst[tile] = wt0 < mine * TO && s < ns ? p.out + QML_CAST(uint64_t, s) * p.out_rs + row[tile] : nullptr;
            old[tile] = 0.0f;
            if (OP == QML_TENSOR_MV_ADD && dst[tile])
                old[tile] = *dst[tile];
        }
        cluster_sync();
        // this block's tiles: warp_sum's tree of the 32 sums of an output
        const auto tree = [&](uint32_t tile, uint32_t o) {
            const uint32_t sw = (o ^ (o >> 4)) & 7, a = part + tile * k_part + o * 128;
            float v[32];
#pragma unroll
            for (uint32_t q = 0; q < 8; q++)
                asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[q * 4]), "=f"(v[q * 4 + 1]), "=f"(v[q * 4 + 2]), "=f"(v[q * 4 + 3]) : "r"(a + ((q ^ sw) << 4)));
            tree_sum<16>(v);
            return v[0];
        };
#pragma unroll
        for (uint32_t tile = 0; tile < NT; tile++)
            if (dst[tile])
            {
                float v = tree(tile * TO, t);
                if constexpr (TWO)
                    v = mv_glu<OP>(v, tree(tile * TO + 1, t), p.act_beta, p.act_value_beta);
                else if (p.bias)
                    v = __fadd_rn(v, p.bias[row[tile]]);
                *dst[tile] = OP == QML_TENSOR_MV_ADD ? __fadd_rn(old[tile], v) : v;
            }
        if (rd + 1 < rounds)
            cluster_sync();                                            // the sums read before the next round's come
    }
}

//------------------------------------------------------------
//Func : mvr_smem
//  in: K; nc — blocks of a cluster
// out: shared memory of a block
//------------------------------------------------------------
constexpr size_t mvr_smem(uint32_t K, uint32_t nc)
{
    return QML_CAST(size_t, k_home) * k_part + QML_CAST(size_t, (K / 256 + nc - 1) / nc) * k_ns * k_xp + QML_CAST(size_t, k_warps) * k_ahead * k_pb;
}

//------------------------------------------------------------
//Func : mvr_go
//mvr_k on as many clusters as fit on the device at once
//  in: OP; NC; p; st
// out: status
//------------------------------------------------------------
template <int OP, uint32_t NC> qml_tensor_status_t mvr_go(const qml_tensor_mv_t & p, cudaStream_t st)
{
    const uint32_t fit = qml_tensor_per_device<uint32_t>([] {
        cudaLaunchConfig_t c{};
        c.gridDim = dim3(NC), c.blockDim = dim3(k_warps * 32), c.dynamicSmemBytes = k_smem_max;
        cudaLaunchAttribute a[1];
        a[0].id = cudaLaunchAttributeClusterDimension;
        a[0].val.clusterDim.x = NC, a[0].val.clusterDim.y = 1, a[0].val.clusterDim.z = 1;
        c.attrs = a, c.numAttrs = 1;
        int n = 0;
        if (cudaFuncSetAttribute(mvr_k<OP, NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem_max)) != cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&n, mvr_k<OP, NC>, &c) != cudaSuccess)
            {
            cudaGetLastError();
            return 0u;
        }
        return QML_CAST(uint32_t, n);
    });
    if (!fit)
        return QML_TENSOR_E_CUDA;
    cudaLaunchConfig_t c{};
    c.gridDim = dim3(std::min(p.n_out / 16, fit) * NC), c.blockDim = dim3(k_warps * 32), c.dynamicSmemBytes = mvr_smem(p.K, NC), c.stream = st;
    cudaLaunchAttribute a[2];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = NC, a[0].val.clusterDim.y = 1, a[0].val.clusterDim.z = 1;
    a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[1].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a, c.numAttrs = qml_tensor_pdl_on() ? 2 : 1;
    return cudaLaunchKernelEx(&c, mvr_k<OP, NC>, p, 0x4B000000u) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : mvr_launch
//  in: OP; p; st
// out: status
//------------------------------------------------------------
template <int OP> qml_tensor_status_t mvr_launch(const qml_tensor_mv_t & p, cudaStream_t st)
{
    return mvr_smem(p.K, 2) <= k_smem_max ? mvr_go<OP, 2>(p, st) : mvr_go<OP, 4>(p, st);
}
}   // namespace

//------------------------------------------------------------
//Func : sm90_mvq_rows_supported
//  in: p — a matvec call
// out: 1 when sm90_mvq_rows takes it: Q4_K weights (16-byte aligned rows), int8 inputs (xq, xd, xs, 16-byte aligned; no norm), 3 .. 16
//      input rows, op STORE / ADD / SWIGLU / GEGLU / SITUGLU, fp32 out, output rows a multiple of 16, K of 256 up to what fits
//------------------------------------------------------------
extern "C" int sm90_mvq_rows_supported(const qml_tensor_mv_t * p)
{
    if (!p || p->w_type != QML_TENSOR_T_Q4_K || !p->w || !p->xq || !p->xd || !p->xs || p->norm_w || !p->out || p->S < k_min_s || p->S > k_ns ||
        p->out_type != QML_TENSOR_T_F32 || p->K < 1024 || p->K % 256 || mvr_smem(p->K, 4) > k_smem_max || p->nb1 % 16 || QML_PTR_CAST(uintptr_t, p->w) % 16 ||
        QML_PTR_CAST(uintptr_t, p->xq) % 16 || QML_PTR_CAST(uintptr_t, p->xd) % 16 || QML_PTR_CAST(uintptr_t, p->xs) % 16 || p->out_rs < p->n_out || p->n_out % 16)
        return 0;
    const bool two = is_gated(p->op);
    return two ? (p->w2 && QML_PTR_CAST(uintptr_t, p->w2) % 16 == 0 && !p->bias) : (p->op <= QML_TENSOR_MV_ADD && !p->w2);
}

//------------------------------------------------------------
//Func : sm90_mvq_rows
//out[s] = W x[s] for each input row with the one-row matvec's bits (mvr_k)
//  in: p; st
// out: status (QML_TENSOR_E_ARG: refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm90_mvq_rows(const qml_tensor_mv_t * p, cudaStream_t st)
{
    if (!sm90_mvq_rows_supported(p))
        return QML_TENSOR_E_ARG;
    switch (p->op)
    {
    case QML_TENSOR_MV_STORE: return mvr_launch<QML_TENSOR_MV_STORE>(*p, st);
    case QML_TENSOR_MV_ADD: return mvr_launch<QML_TENSOR_MV_ADD>(*p, st);
    case QML_TENSOR_MV_SWIGLU: return mvr_launch<QML_TENSOR_MV_SWIGLU>(*p, st);
    case QML_TENSOR_MV_GEGLU: return mvr_launch<QML_TENSOR_MV_GEGLU>(*p, st);
    default: return mvr_launch<QML_TENSOR_MV_SITUGLU>(*p, st);
    }
}
