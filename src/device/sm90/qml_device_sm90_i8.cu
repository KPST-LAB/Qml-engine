// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm90_i8.cu — the H200 module's int8 weight matmul of prefill passes:
// out[t][n] = sum over K of W[n][k] x[t][k] with W in GGUF Q8_0 blocks (32 int8 values and one fp16 scale) read as they are,
// and x quantized the same way per row (qml_tensor_quant_rows: 32 int8 values and one fp32 scale). sm_90a only.
//   i8_k  CTA = (64 weight rows, a chunk of NP rows of x), 288 threads, two per SM: warp 8 lane 0 issues the TMA loads of a K
//         step (128 values: the weight rows' 4 blocks, x's 128 bytes in the 128-byte swizzle, x's 4 scales); the 256 threads of
//         warpgroups 0 and 1 copy the 64 rows' int8 values into a shared-memory slot (128-byte swizzle; one row's 8 chunks of
//         16 values on consecutive threads) and keep their scales; warpgroup w takes x rows w NP/2 .. (w + 1) NP/2 - 1 of the
//         chunk: per 32-value block one WGMMA m64n(NP/2)k32 s32 += s8 x s8 starts a fresh integer sum, added in fp32 as
//         acc += float(sum) * dw * dx, the next block's MMA running while one block's sums are added (two integer sums; one at
//         N 64, where two do not fit the register share of two CTAs per SM).
//         K is cut into S slices of equal length (S set by the weight's shape only: enough CTAs for the GPU on short passes);
//         slice z writes its partial sums, and sum_k adds the slices in order z = 0 .. S - 1.
// Every output value's sum runs over K in order (one block at a time, slices in order): the same bits for any chunking or
// pass size.
//   i8q_k the same for weights in other GGUF blocks (Q4_0, MXFP4, Q4_K, Q5_K, Q6_K, Q3_K, IQ3_XXS, IQ4_XS): a K step is 256
//         values (one super-block, eight Q4_0 / MXFP4 blocks), the raw bytes of the step's window by TMA; the copy threads decode
//         each (row, 32-value group) with the decode path's gdec into int8 codes (the slot as two 128-byte halves) and its
//         scale a and min b; per group one WGMMA k32 and acc += sum a dx - b xs (xs: the group's input sum). Q6_K / Q3_K
//         (a scale per 16 values): two WGMMA per group, values 0..15 and 16..31 each with the other half zero. Rows that are
//         not 16-byte multiples (Q6_K of 512 values: 420 bytes) take no TMA map: warp 8 copies each row's window.
//         With groups (an expert's few rows) both warpgroups take only the columns the chunk's rows need, in eights (cols_t):
//         the scaled fp32 adds of the unused columns were half of a call.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor_launch.cuh"
#include "device/sm90/qml_device_sm90.h"
#include "device/common/qml_device_moe.cuh"
#include "tensor/qml_tensor_decode.cuh"

#include <algorithm>

namespace
{
constexpr int k_i8_step = 128, k_i8_sb = 136, k_i8_pitch = 176, WM = 64;

//------------------------------------------------------------
//Func : wdesc_i8
//the WGMMA descriptor of a K-major tile in the 128-byte swizzle layout (rows 128 bytes apart, 8-row atoms 1024 bytes apart)
//  in: p — the tile's first row (1024-byte aligned atom base plus the k offset in bytes)
// out: descriptor
//------------------------------------------------------------
__device__ __forceinline__ uint64_t wdesc_i8(const void * p)
{
    return QML_CAST(uint64_t, (sa(p) >> 4) & 0x3FFF) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

//------------------------------------------------------------
//Func : wg_mma_i8
//one wgmma.mma_async m64nNk32 s32 = s8 x s8 (A and B from shared memory, both K-major), the sum started fresh
//  in: d (out) — N / 2 integer sums; da, db — descriptors
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void wg_mma_i8(int * d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wg_mma_i8<8>(int * d, uint64_t da, uint64_t db)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8 {%0,%1,%2,%3}, %4, %5, 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "l"(da), "l"(db));
#endif
}
template <> __device__ __forceinline__ void wg_mma_i8<16>(int * d, uint64_t da, uint64_t db)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
                 : "l"(da), "l"(db));
#endif
}
template <> __device__ __forceinline__ void wg_mma_i8<24>(int * d, uint64_t da, uint64_t db)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
                   "+r"(d[10]), "+r"(d[11])
                 : "l"(da), "l"(db));
#endif
}
template <> __device__ __forceinline__ void wg_mma_i8<32>(int * d, uint64_t da, uint64_t db)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
                   "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
                 : "l"(da), "l"(db));
#endif
}
template <> __device__ __forceinline__ void wg_mma_i8<48>(int * d, uint64_t da, uint64_t db)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
                   "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]),
                   "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23])
                 : "l"(da), "l"(db));
#endif
}
template <> __device__ __forceinline__ void wg_mma_i8<64>(int * d, uint64_t da, uint64_t db)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]),
                   "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]),
                   "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
                   "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
                 : "l"(da), "l"(db));
#endif
}

//------------------------------------------------------------
//Func : wg_fence_i8 / wg_commit_i8 / wg_wait1_i8 / wg_wait0_i8
//wgmma.fence; close the issued MMAs as a group; wait until at most one / none of them is pending
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void wg_fence_i8()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit_i8()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait1_i8()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait0_i8()
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}

//------------------------------------------------------------
//Func : smem_i8
//dynamic shared memory of a kernel instance (with the 1024-byte alignment slack): xs — 2 steps x NP rows x 128 bytes; A — 2
//slots x 64 rows x 128 bytes; raw — 2 steps x 64 rows x pitch; xd — 2 x NP x 4 scales; wd — 2 x 64 x 4 scales
//  in: NP template
// out: bytes
//------------------------------------------------------------
template <int NP> constexpr size_t smem_i8()
{
    return 1024 + 2 * (NP * 128) + 2 * (WM * 128) + 2 * (WM * k_i8_pitch) + 2 * NP * 16 + 2 * WM * 16;
}

//------------------------------------------------------------
//Func : i8_k
//see the file comment
//  in: tw — weight bytes (u8, box pitch x 64); tx — x int8 (box 128 x NP, swizzled); txd — x scales (f32, box 4 x NP); n_rows;
//      K; out, out_ld (floats); T
// out: none
//------------------------------------------------------------
template <int NP>
__global__ void __launch_bounds__(288, 2) i8_k(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
                                              const __grid_constant__ CUtensorMap txd, int n_rows, int K, float * out, size_t out_ld, int T)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int N = NP / 2;
    constexpr uint32_t raw_b = WM * k_i8_pitch, xb_b = NP * 128, xd_b = NP * 16, slot_b = WM * 128;
    const int r0 = blockIdx.x * WM, t0 = blockIdx.y * NP, ksl = K / QML_CAST(int, gridDim.z), kz0 = QML_CAST(int, blockIdx.z) * ksl / k_i8_step;
    out += QML_CAST(size_t, blockIdx.z) * T * out_ld;                                    // slice z's partial sums
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint8_t * xs = base, * as = xs + 2 * xb_b, * raw = as + 2 * slot_b;
    float * xd = QML_PTR_CAST(float *, raw + 2 * raw_b), * wd = xd + 2 * NP * 4;
    __shared__ __align__(8) uint64_t full[2], rfree[2], xfree[2];
    const int t = threadIdx.x, nks = ksl / k_i8_step;
    if (t == 0)
    {
        for (int s = 0; s < 2; s++)
            mbar_init(&full[s], 1), mbar_init(&rfree[s], 256), mbar_init(&xfree[s], 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
#define QML_I8_ISSUE(KS)                                                                                              \
    do                                                                                                                \
    {                                                                                                                 \
        const int s_ = (KS) & 1, c_ = (kz0 + (KS)) * k_i8_sb / 16 * 16;                                                \
        mbar_expect(&full[s_], raw_b + xb_b + xd_b);                                                                  \
        tma2d(raw + s_ * raw_b, &tw, c_, r0, &full[s_]);                                                              \
        tma2d(xs + s_ * xb_b, &tx, (kz0 + (KS)) * k_i8_step, t0, &full[s_]);                                          \
        tma2d(QML_PTR_CAST(uint8_t *, xd) + s_ * xd_b, &txd, (kz0 + (KS)) * 4, t0, &full[s_]);                                     \
    } while (0)
    if (t >= 256)
    {
        if (t == 256)
        {
            QML_I8_ISSUE(0);
            if (nks > 1)
                QML_I8_ISSUE(1);
            for (int ks = 0; ks + 2 < nks; ks++)
            {
                const int s = ks & 1;
                mbar_wait(&rfree[s], (ks >> 1) & 1);
                mbar_wait(&xfree[s], (ks >> 1) & 1);
                QML_I8_ISSUE(ks + 2);
            }
        }
        return;
    }
#undef QML_I8_ISSUE
    // warpgroup w: x rows w * N .. w * N + N - 1 of the chunk; accumulator j of a thread: weight row ra (+ 8 for j % 4 >= 2),
    // x row w * N + 8 (j / 4) + 2 (lane % 4) + j % 2
    const int w = t >> 7, lane = t & 31, wr = (t >> 5) & 3, ra = wr * 16 + (lane >> 2);
    float acc[N / 2];
#pragma unroll
    for (int j = 0; j < N / 2; j++)
        acc[j] = 0.0f;
    for (int ks = 0; ks < nks; ks++)
    {
        const int s = ks & 1;
        mbar_wait(&full[s], (ks >> 1) & 1);
        // the step's 4 blocks of 34 bytes (fp16 scale, 32 int8) per weight row, from offset (ks * 136) % 16 of the row's window:
        // 8 chunks of 16 values per row, consecutive threads on one row's chunks (rows 176 bytes apart share banks every 8
        // rows: a thread per row read with 4-way conflicts); chunk c of the row at c ^ (row & 7) of its slot row
        const int off = ((kz0 + ks) * k_i8_sb) % 16;
#pragma unroll
        for (int it = 0; it < 2; it++)
        {
            const int idx = it * 256 + t, rr = idx >> 3, c = idx & 7, b = c >> 1;
            const uint8_t * blk = raw + s * raw_b + rr * k_i8_pitch + off + 34 * b;
            if ((c & 1) == 0)
                wd[(s * WM + rr) * 4 + b] = __half2float(__ushort_as_half(*QML_PTR_CAST(const unsigned short *, blk)));
            const uint8_t * q0 = blk + 2 + 16 * (c & 1);
            const uint32_t * wp = QML_PTR_CAST(const uint32_t *, QML_PTR_CAST(uintptr_t, q0) & ~QML_CAST(uintptr_t, 3));
            const uint32_t sh = QML_CAST(uint32_t, QML_PTR_CAST(uintptr_t, q0) & 3) * 8;
            const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
            *QML_PTR_CAST(uint4 *, as + s * slot_b + rr * 128 + ((c ^ (rr & 7)) << 4)) =
                make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh), __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
        }
        mbar_arrive(&rfree[s]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");                          // the 64 rows and their scales written
        const uint8_t * a = as + s * slot_b, * bx = xs + s * xb_b + w * N * 128;
        const float * xds = xd + s * NP * 4 + w * N * 4, * wds = wd + s * WM * 4;
        // two integer sums: block kb + 1's MMA runs while block kb's sums are scaled and added (in block order)
        int d0[N / 2], d1[N < 64 ? N / 2 : 1];
#define QML_I8_MMA(D, KB)                                                                                             \
    do                                                                                                                \
    {                                                                                                                 \
        wg_fence_i8();                                                                                                \
        wg_mma_i8<N>(D, wdesc_i8(a + 32 * (KB)), wdesc_i8(bx + 32 * (KB)));                                           \
        wg_commit_i8();                                                                                               \
    } while (0)
#define QML_I8_ADD(D, KB)                                                                                             \
    do                                                                                                                \
    {                                                                                                                 \
        const float w0_ = wds[ra * 4 + (KB)], w1_ = wds[(ra + 8) * 4 + (KB)];                                         \
        _Pragma("unroll") for (int j = 0; j < N / 2; j++)                                                             \
        {                                                                                                             \
            const int col_ = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);                                                 \
            acc[j] = __fmaf_rn(QML_CAST(float, D[j]), __fmul_rn((j & 2) ? w1_ : w0_, xds[col_ * 4 + (KB)]), acc[j]);           \
        }                                                                                                             \
    } while (0)
        if constexpr (N < 64)
        {
            QML_I8_MMA(d0, 0);
            QML_I8_MMA(d1, 1);
            wg_wait1_i8();
            QML_I8_ADD(d0, 0);
            QML_I8_MMA(d0, 2);
            wg_wait1_i8();
            QML_I8_ADD(d1, 1);
            QML_I8_MMA(d1, 3);
            wg_wait1_i8();
            QML_I8_ADD(d0, 2);
            wg_wait0_i8();
            QML_I8_ADD(d1, 3);
        }
        else
        {
            // N 64: one integer sum at a time (two did not fit the register share of two CTAs per SM)
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
            {
                QML_I8_MMA(d0, kb);
                wg_wait0_i8();
                QML_I8_ADD(d0, kb);
            }
        }
#undef QML_I8_MMA
#undef QML_I8_ADD
        mbar_arrive(&xfree[s]);
        asm volatile("bar.sync 1, 256;" ::: "memory");                          // slot s read by both warpgroups before the next copy into it
    }
#pragma unroll
    for (int j = 0; j < N / 2; j++)
    {
        const int row = r0 + ra + ((j & 2) ? 8 : 0), col = t0 + w * N + 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
        if (col < T && row < n_rows)
            out[QML_CAST(size_t, col) * out_ld + row] = acc[j];
    }
#else
    __trap();
#endif
}


//------------------------------------------------------------
//Type : grp_t — i8q_k's groups (qml_device_i8_group_t), nu NULL: one matrix; and the weight rows by bulk copies
//------------------------------------------------------------
struct grp_t
{
    const int32_t * nu, * eu, * eo, * out_row;
    uint32_t        n_rows;            // rows of one matrix
    const uint8_t * wrow;              // the weights for a copy per row (rows not 16-byte multiples: no TMA map), or NULL
    uint64_t        w_nb1;
};

//------------------------------------------------------------
//Func : kq_sb / kq_pitch / kq_h16 / kq_nv
//  in: T — Q4_0, MXFP4, Q4_K, Q5_K, Q6_K, Q3_K, IQ3_XXS or IQ4_XS
// out: bytes of 256 values of a row; the window of a step (the bytes from the step's 16-byte aligned start); whether its
//      scales are per 16 values (each 32-value group then two MMAs: values 0..15 with 16..31 zero, and the other half);
//      MMAs per step
//------------------------------------------------------------
template <int T> __host__ __device__ constexpr uint32_t kq_sb()
{
    return 256 / fmt<T>::bv * fmt<T>::bb;
}
template <int T> __host__ __device__ constexpr uint32_t kq_pitch()
{
    return (kq_sb<T>() + 15 + 15) / 16 * 16;
}
template <int T> __host__ __device__ constexpr bool kq_h16()
{
    return T == QML_TENSOR_T_Q6_K || T == QML_TENSOR_T_Q3_K;
}
template <int T> __host__ __device__ constexpr int kq_nv()
{
    return kq_h16<T>() ? 16 : 8;
}

//------------------------------------------------------------
//Func : kq_min
//  in: T
// out: true when the type's blocks have a min term (gdec's b; 0 for the others)
//------------------------------------------------------------
template <int T> __host__ __device__ constexpr bool kq_min()
{
    return T != QML_TENSOR_T_MXFP4 && T != QML_TENSOR_T_Q4_0;
}

//------------------------------------------------------------
//Type : cols_t — columns of x a warpgroup of i8q_k takes, as a type
//------------------------------------------------------------
template <int M> struct cols_t
{
    static constexpr int value = M;
};

//------------------------------------------------------------
//Func : smem_q
//dynamic shared memory of i8q_k (1024-byte alignment slack): x — 2 steps x 2 halves x NP rows x 128 bytes; A — (2 for
//16-value scales) x 2 halves x 64 rows x 128 (one slot: a step's MMAs all end before the next step's decode writes it); raw —
//2 x 64 x pitch; xd, xs — 2 x NP x 8 each; wa, wb — 2 x 64 x MMAs each
//  in: NP, T templates
// out: bytes
//------------------------------------------------------------
template <int NP, int T> constexpr size_t smem_q()
{
    return 1024 + 2 * (2 * NP * 128) + (kq_h16<T>() ? 2 : 1) * (2 * WM * 128) + 2 * (WM * kq_pitch<T>()) + 2 * 2 * NP * 32 +
           2 * 2 * WM * 4 * kq_nv<T>();
}

//------------------------------------------------------------
//Func : bulk_row
//one row window to shared memory by a bulk copy (16-byte aligned ends), completing on bar
//  in: dst; src (16-byte aligned); bytes (multiple of 16); bar
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void bulk_row(void * dst, const void * src, uint32_t bytes, uint64_t * bar)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(bar)) : "memory");
}

//------------------------------------------------------------
//Func : i8q_k
//see the file comment
//  in: tw — weight bytes (u8, box pitch x 64; unused with gp.wrow); tx — x int8 (box 128 x NP, swizzled); txd, txs — x
//      scales and sums (f32, box 8 x NP); n_rows; K; out, out_ld (floats); T_rows; gp — groups (block (tile, group): the
//      group's matrix rows of the tile, its input rows from eo[group], its outputs at out_row), or nu NULL; the weight rows
//      by copies (wrow)
// out: none
//------------------------------------------------------------
template <int NP, int T>
__global__ void __launch_bounds__(288, smem_q<NP, T>() <= 113 * 1024 ? 2 : 1) i8q_k(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap txd,
                                               const __grid_constant__ CUtensorMap txs, int n_rows, int K, float * out, size_t out_ld,
                                               int T_rows, const grp_t gp)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int N = NP / 2, NV = kq_nv<T>();
    constexpr bool H16 = kq_h16<T>();
    constexpr uint32_t P = kq_pitch<T>(), SB = kq_sb<T>(), bb = fmt<T>::bb, bv = fmt<T>::bv;
    constexpr uint32_t raw_b = WM * P, xh_b = NP * 128, xb_b = 2 * xh_b, ah_b = WM * 128, set_b = 2 * ah_b, slot_b = (H16 ? 2 : 1) * set_b;
    constexpr uint32_t xd_b = NP * 32;
    // r0: the tile's first row of the weights; o0: its first output value; t0: the chunk's first input row; tv: its rows
    int r0 = blockIdx.x * WM, o0 = r0, t0 = blockIdx.y * NP, tv = T_rows - t0;
    if (gp.nu)
    {
        if (QML_CAST(int, blockIdx.y) >= __ldcg(gp.nu))
            return;
        t0 = __ldcg(gp.eo + blockIdx.y), tv = __ldcg(gp.eo + blockIdx.y + 1) - t0;
        r0 = __ldcg(gp.eu + blockIdx.y) * QML_CAST(int, gp.n_rows) + o0;
    }
    const int ksl = K / QML_CAST(int, gridDim.z), kz0 = QML_CAST(int, blockIdx.z) * ksl / 256;
    out += QML_CAST(size_t, blockIdx.z) * T_rows * out_ld;                               // slice z's partial sums
    extern __shared__ uint8_t dsm[];
    uint8_t * base = QML_PTR_CAST(uint8_t *, (QML_PTR_CAST(uintptr_t, dsm) + 1023) & ~QML_CAST(uintptr_t, 1023));
    uint8_t * xs = base, * as = xs + 2 * xb_b, * raw = as + slot_b;
    float * xd = QML_PTR_CAST(float *, raw + 2 * raw_b), * xsum = xd + 2 * NP * 8, * wa = xsum + 2 * NP * 8, * wb = wa + 2 * WM * NV;
    __shared__ __align__(8) uint64_t full[2], rfree[2], xfree[2];
    const int t = threadIdx.x, nks = ksl / 256;
    if (t == 0)
    {
        for (int s = 0; s < 2; s++)
            mbar_init(&full[s], 1), mbar_init(&rfree[s], 256), mbar_init(&xfree[s], 256);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (t >= 256)
    {
        // warp 8 loads: lane 0 the x tiles and (a TMA map) the weight window, or every lane its rows' windows (copies)
        const int l = t - 256;
        auto issue = [&](int ks) {
            const int s = ks & 1, k = (kz0 + ks) * 256;
            uint32_t wbytes = raw_b;
            if (gp.wrow)
            {
                wbytes = 0;
                for (int rr = 0; rr < WM; rr++)
                {
                    const uintptr_t a0 = QML_PTR_CAST(uintptr_t, gp.wrow + QML_CAST(uint64_t, r0 + rr) * gp.w_nb1 + QML_CAST(uint64_t, kz0 + ks) * SB);
                    wbytes += QML_CAST(uint32_t, ((a0 + SB + 15) & ~QML_CAST(uintptr_t, 15)) - (a0 & ~QML_CAST(uintptr_t, 15)));
                }
            }
            if (l == 0)
            {
                mbar_expect(&full[s], wbytes + xb_b + 2 * xd_b);
                if (!gp.wrow)
                    tma2d(raw + s * raw_b, &tw, QML_CAST(int, QML_CAST(uint64_t, kz0 + ks) * SB / 16 * 16), r0, &full[s]);
                tma2d(xs + s * xb_b, &tx, k, t0, &full[s]);
                tma2d(xs + s * xb_b + xh_b, &tx, k + 128, t0, &full[s]);
                tma2d(QML_PTR_CAST(uint8_t *, xd + s * NP * 8), &txd, k / 32, t0, &full[s]);
                tma2d(QML_PTR_CAST(uint8_t *, xsum + s * NP * 8), &txs, k / 32, t0, &full[s]);
            }
            __syncwarp();
            if (gp.wrow)
                for (int rr = l; rr < WM; rr += 32)
                {
                    const uintptr_t a0 = QML_PTR_CAST(uintptr_t, gp.wrow + QML_CAST(uint64_t, r0 + rr) * gp.w_nb1 + QML_CAST(uint64_t, kz0 + ks) * SB);
                    const uintptr_t st = a0 & ~QML_CAST(uintptr_t, 15), en = (a0 + SB + 15) & ~QML_CAST(uintptr_t, 15);
                    bulk_row(raw + s * raw_b + rr * P, QML_PTR_CAST(const void *, st), QML_CAST(uint32_t, en - st), &full[s]);
                }
        };
        issue(0);
        if (nks > 1)
            issue(1);
        for (int ks = 0; ks + 2 < nks; ks++)
        {
            const int s = ks & 1;
            mbar_wait(&rfree[s], (ks >> 1) & 1);
            mbar_wait(&xfree[s], (ks >> 1) & 1);
            issue(ks + 2);
        }
        return;
    }
    // as i8_k: warpgroup w takes x rows w N .. w N + N - 1 of the chunk; accumulator j: weight row ra (+ 8 for j % 4 >= 2),
    // x row w N + 8 (j / 4) + 2 (lane % 4) + j % 2
    const int w = t >> 7, lane = t & 31, wr = (t >> 5) & 3, ra = wr * 16 + (lane >> 2);
    // a group of fewer rows than the chunk: both warpgroups take M columns (8, 16, .. N), the fewest that hold its rows
    const auto cols = [&](auto mc) {
    constexpr int M = decltype(mc)::value;
    float acc[M / 2];
#pragma unroll
    for (int j = 0; j < M / 2; j++)
        acc[j] = 0.0f;
    for (int ks = 0; ks < nks; ks++)
    {
        const int s = ks & 1;
        mbar_wait(&full[s], (ks >> 1) & 1);
        // the step's 64 rows x 8 groups decoded (two per thread): group g's 32 codes at chunks 2 (g % 4), + 1 of half g / 4 of the
        // row's slot row (chunk c at c ^ (row & 7)), with 16-value scales values 0..15 in set 0 and 16..31 in set 1 (the other
        // chunk zero); the MMAs' scales and mins beside
        const uint32_t off_t = QML_CAST(uint32_t, QML_CAST(uint64_t, kz0 + ks) * SB % 16);
#pragma unroll
        for (int it = 0; it < 2; it++)
        {
            const int idx = it * 256 + t, rr = idx >> 3, g = idx & 7;
            const uint32_t k0 = QML_CAST(uint32_t, g) * 32;
            const uint32_t off = gp.wrow ? QML_CAST(uint32_t, QML_PTR_CAST(uintptr_t, gp.wrow + QML_CAST(uint64_t, r0 + rr) * gp.w_nb1 + QML_CAST(uint64_t, kz0 + ks) * SB) & 15) : off_t;
            const gw_t gw = gdec<T, false>(raw + s * raw_b + rr * P + off + (k0 / bv) * bb, k0 % bv);
            uint8_t * row = as + (g >> 2) * ah_b + rr * 128;
            const int c0 = 2 * (g & 3), x0 = (c0 ^ (rr & 7)) << 4, x1 = ((c0 + 1) ^ (rr & 7)) << 4;
            if constexpr (H16)
            {
                wa[(s * WM + rr) * NV + 2 * g] = __fmul_rn(gw.a, QML_CAST(float, gw.ia)), wa[(s * WM + rr) * NV + 2 * g + 1] = __fmul_rn(gw.a, QML_CAST(float, gw.ib));
                wb[(s * WM + rr) * NV + 2 * g] = 0.0f, wb[(s * WM + rr) * NV + 2 * g + 1] = 0.0f;
                *QML_PTR_CAST(uint4 *, row + x0) = make_uint4(gw.c[0], gw.c[1], gw.c[2], gw.c[3]);
                *QML_PTR_CAST(uint4 *, row + x1) = make_uint4(0u, 0u, 0u, 0u);
                *QML_PTR_CAST(uint4 *, row + set_b + x0) = make_uint4(0u, 0u, 0u, 0u);
                *QML_PTR_CAST(uint4 *, row + set_b + x1) = make_uint4(gw.c[4], gw.c[5], gw.c[6], gw.c[7]);
            }
            else
            {
                wa[(s * WM + rr) * NV + g] = gw.a, wb[(s * WM + rr) * NV + g] = gw.b;
                *QML_PTR_CAST(uint4 *, row + x0) = make_uint4(gw.c[0], gw.c[1], gw.c[2], gw.c[3]);
                *QML_PTR_CAST(uint4 *, row + x1) = make_uint4(gw.c[4], gw.c[5], gw.c[6], gw.c[7]);
            }
        }
        mbar_arrive(&rfree[s]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");                          // the 64 rows, scales and mins written
        const float * xds = xd + s * NP * 8 + w * M * 8, * xss = xsum + s * NP * 8 + w * M * 8;
        const float * was = wa + s * WM * NV, * wbs = wb + s * WM * NV;
        int d0[M / 2], d1[M < 64 ? M / 2 : 1];
        // MMA v: group g = v (v / 2 with 16-value scales, set v % 2)
#define QML_I8Q_MMA(D, V)                                                                                             \
    do                                                                                                                \
    {                                                                                                                 \
        const int g_ = H16 ? (V) >> 1 : (V), set_ = H16 ? (V) & 1 : 0;                                                \
        wg_fence_i8();                                                                                                \
        wg_mma_i8<M>(D, wdesc_i8(as + set_ * set_b + (g_ >> 2) * ah_b + 32 * (g_ & 3)),                  \
                     wdesc_i8(xs + s * xb_b + (g_ >> 2) * xh_b + w * M * 128 + 32 * (g_ & 3)));                       \
        wg_commit_i8();                                                                                               \
    } while (0)
#define QML_I8Q_ADD(D, V)                                                                                             \
    do                                                                                                                \
    {                                                                                                                 \
        const int g_ = H16 ? (V) >> 1 : (V);                                                                          \
        const float a0_ = was[ra * NV + (V)], a1_ = was[(ra + 8) * NV + (V)], b0_ = wbs[ra * NV + (V)], b1_ = wbs[(ra + 8) * NV + (V)]; \
        _Pragma("unroll") for (int j = 0; j < M / 2; j++)                                                             \
        {                                                                                                             \
            const int col_ = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);                                                 \
            const float ta_ = __fmul_rn(__fmul_rn((j & 2) ? a1_ : a0_, xds[col_ * 8 + g_]), QML_CAST(float, D[j]));            \
            acc[j] = H16 || !kq_min<T>() ? __fadd_rn(acc[j], ta_) : __fadd_rn(acc[j], __fsub_rn(ta_, __fmul_rn((j & 2) ? b1_ : b0_, xss[col_ * 8 + g_]))); \
        }                                                                                                             \
    } while (0)
        if constexpr (M < 64)
        {
            // two integer sums: MMA v + 1 runs while MMA v's sums are scaled and added (in order)
            QML_I8Q_MMA(d0, 0);
#pragma unroll
            for (int v = 0; v < NV; v++)
            {
                if (v + 1 < NV)
                {
                    if (v & 1)
                        QML_I8Q_MMA(d0, v + 1);
                    else
                        QML_I8Q_MMA(d1, v + 1);
                    wg_wait1_i8();
                }
                else
                    wg_wait0_i8();
                if (v & 1)
                    QML_I8Q_ADD(d1, v);
                else
                    QML_I8Q_ADD(d0, v);
            }
        }
        else
        {
#pragma unroll
            for (int v = 0; v < NV; v++)
            {
                QML_I8Q_MMA(d0, v);
                wg_wait0_i8();
                QML_I8Q_ADD(d0, v);
            }
        }
#undef QML_I8Q_MMA
#undef QML_I8Q_ADD
        mbar_arrive(&xfree[s]);
        asm volatile("bar.sync 1, 256;" ::: "memory");                          // slot s read by both warpgroups before the next copy into it
    }
#pragma unroll
    for (int j = 0; j < M / 2; j++)
    {
        const int row = o0 + ra + ((j & 2) ? 8 : 0), c = w * M + 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
        if (c < tv && row < n_rows)
            out[QML_CAST(size_t, gp.out_row ? __ldcg(gp.out_row + t0 + c) : t0 + c) * out_ld + row] = acc[j];
    }
    };
    if constexpr (N <= 32)
    {
        const int m = gp.nu ? (tv + 15) / 16 * 8 : N;
        if (m <= 8)
            cols(cols_t<8>{});
        else if (m <= 16 && N > 16)
            cols(cols_t<(N > 16 ? 16 : N)>{});
        else if (m <= 24 && N > 24)
            cols(cols_t<(N > 24 ? 24 : N)>{});
        else
            cols(cols_t<N>{});
    }
    else
        cols(cols_t<N>{});
#else
    __trap();
#endif
}

//------------------------------------------------------------
//Func : sum_k
//out[t][n] = the slices' partial sums added in order z = 0 .. S - 1
//  in: part — [S][T][ld]; S; T; n_rows; out, out_ld
// out: none
//------------------------------------------------------------
__global__ void sum_k(const float * part, int S, int T, int n_rows, size_t ld, float * out, size_t out_ld)
{
    const size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= QML_CAST(size_t, T) * n_rows)
        return;
    const size_t t = i / n_rows, n = i % n_rows;
    float v = part[t * ld + n];
    for (int z = 1; z < S; z++)
        v = __fadd_rn(v, part[(QML_CAST(size_t, z) * T + t) * ld + n]);
    out[t * out_ld + n] = v;
}

//------------------------------------------------------------
//Func : slices_of
//K slices of a weight shape: the fewest (a power of two) giving two CTAs per SM (four for K of 8,192 or more), each slice at
//least 512 values (H200, Qwen3-32B Q8_0 at 128 rows: ffn_down, K 25,600, wants the more slices, ffn_gate, 25,600 rows of K
//5,120, none)
//  in: n_rows; K; step — values of a K step (k_i8_step, 256 for i8q_k)
// out: S
//------------------------------------------------------------
int slices_of(uint32_t n_rows, uint32_t K, uint32_t step = k_i8_step)
{
    static const int sms = [] {
        int d = 0, n = 132;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
        return n;
    }();
    const int want = (K >= 8192 ? 4 : 2) * sms;
    int S = 1;
    while (QML_CAST(int, n_rows / WM) * S < want && K % (2 * QML_CAST(uint32_t, S) * step) == 0 && K / QML_CAST(uint32_t, 2 * S) >= 512)
        S *= 2;
    return S;
}

//------------------------------------------------------------
//Func : i8_np
//the chunk of x rows a CTA takes: the pass rounded up to 16 rows (to 96 or 128 past 64), at most 128 (one chunk reads the weights once; a chunk past
//the pass's rows computes rows nobody reads)
//  in: T
// out: rows
//------------------------------------------------------------
uint32_t i8_np(uint32_t T)
{
    // a warpgroup takes half the chunk: integer WGMMA takes N of 8, 16, 24, 32, 48, 64 here (not 40 or 56)
    return T > 96 ? 128 : T > 64 ? 96 : (T + 15) / 16 * 16;
}

//------------------------------------------------------------
//Func : i8_launch
//one kernel instance over the pass
//  in: NP template; maps; n_rows; K; out, out_ld; T; st
// out: status
//------------------------------------------------------------
template <int NP>
qml_tensor_status_t i8_launch(const CUtensorMap & tw, const CUtensorMap & tx, const CUtensorMap & txd, int n_rows, int K, float * out, size_t out_ld,
                          int T, cudaStream_t st)
{
    constexpr size_t sm = smem_i8<NP>();
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(i8_k<NP>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
        return QML_TENSOR_E_SPACE;
    const int S = slices_of(QML_CAST(uint32_t, n_rows), QML_CAST(uint32_t, K));
    float * dst = out;
    size_t ld = out_ld;
    if (S > 1)
    {
        // the slices' partial sums: a workspace kept per process (one stream at a time, as the prefill path)
        static float * ws_dev[16] = {};                                       // one a device (qml_serve --gpus)
        static size_t ws_n_dev[16] = {};
        int ws_d = 0;
        if (cudaGetDevice(&ws_d) != cudaSuccess || ws_d < 0 || ws_d >= 16)
            return QML_TENSOR_E_CUDA;
        float *& ws = ws_dev[ws_d];
        size_t & ws_n = ws_n_dev[ws_d];
        const size_t need = QML_CAST(size_t, S) * QML_CAST(size_t, T) * QML_CAST(size_t, n_rows);
        if (need > ws_n)
        {
            cudaFree(ws);
            ws = nullptr, ws_n = 0;
            if (cudaMalloc(&ws, need * 4) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            ws_n = need;
        }
        dst = ws, ld = QML_CAST(size_t, n_rows);
    }
    const dim3 grid(QML_CAST(unsigned, n_rows / WM), QML_CAST(unsigned, (T + NP - 1) / NP), QML_CAST(unsigned, S));
    i8_k<NP><<<grid, 288, sm, st>>>(tw, tx, txd, n_rows, K, dst, ld, T);
    if (S > 1)
    {
        const size_t n = QML_CAST(size_t, T) * QML_CAST(size_t, n_rows);
        sum_k<<<QML_CAST(unsigned, (n + 255) / 256), 256, 0, st>>>(dst, S, T, n_rows, ld, out, out_ld);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : i8q_launch
//one i8q_k instance over the pass (slices and their sum as i8_launch)
//  in: NP, T templates; maps; n_rows; K; out, out_ld; T_rows; gp (weight rows by copies, or none); st
// out: status
//------------------------------------------------------------
template <int NP, int T>
qml_tensor_status_t i8q_launch(const CUtensorMap & tw, const CUtensorMap & tx, const CUtensorMap & txd, const CUtensorMap & txs, int n_rows, int K,
                           float * out, size_t out_ld, int T_rows, const grp_t & gp, cudaStream_t st)
{
    constexpr size_t sm = smem_q<NP, T>();
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(i8q_k<NP, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (!set)
        return QML_TENSOR_E_SPACE;
    const int S = slices_of(QML_CAST(uint32_t, n_rows), QML_CAST(uint32_t, K), 256);
    float * dst = out;
    size_t ld = out_ld;
    if (S > 1)
    {
        static float * ws_dev[16] = {};                                       // one a device (qml_serve --gpus)
        static size_t ws_n_dev[16] = {};
        int ws_d = 0;
        if (cudaGetDevice(&ws_d) != cudaSuccess || ws_d < 0 || ws_d >= 16)
            return QML_TENSOR_E_CUDA;
        float *& ws = ws_dev[ws_d];
        size_t & ws_n = ws_n_dev[ws_d];
        const size_t need = QML_CAST(size_t, S) * QML_CAST(size_t, T_rows) * QML_CAST(size_t, n_rows);
        if (need > ws_n)
        {
            cudaFree(ws);
            ws = nullptr, ws_n = 0;
            if (cudaMalloc(&ws, need * 4) != cudaSuccess)
                return QML_TENSOR_E_CUDA;
            ws_n = need;
        }
        dst = ws, ld = QML_CAST(size_t, n_rows);
    }
    const dim3 grid(QML_CAST(unsigned, n_rows / WM), QML_CAST(unsigned, (T_rows + NP - 1) / NP), QML_CAST(unsigned, S));
    i8q_k<NP, T><<<grid, 288, sm, st>>>(tw, tx, txd, txs, n_rows, K, dst, ld, T_rows, gp);
    if (S > 1)
    {
        const size_t n = QML_CAST(size_t, T_rows) * QML_CAST(size_t, n_rows);
        sum_k<<<QML_CAST(unsigned, (n + 255) / 256), 256, 0, st>>>(dst, S, T_rows, n_rows, ld, out, out_ld);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : i8q_group
//sm90_i8_group_gemm for one weight type: block (64-row tile, group), the chunk the groups' largest rows round up to
//  in: T template; g (checked); st
// out: status
//------------------------------------------------------------
template <int T> qml_tensor_status_t i8q_group(const qml_device_i8_group_t * g, cudaStream_t st)
{
    const int NP = QML_CAST(int, i8_np(g->max_rows));
    CUtensorMap tw, tx, txd, txs;
    // the matrices as one map of n_group n_rows rows; the input rows' map ends at rows (a chunk past it reads zeros)
    // (rows not 16-byte multiples or not aligned: no TMA map, each row's window by a copy)
    const bool rows_cp = g->w_nb1 % 16 || QML_PTR_CAST(uintptr_t, g->w) % 16;
    tw = CUtensorMap{};
    if ((!rows_cp && !encode(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, g->w)), g->w_nb1, QML_CAST(uint64_t, g->n_group) * g->n_rows, g->w_nb1, kq_pitch<T>(), WM,
                             false)) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, g->xq)), g->K, g->rows, g->K, 128, QML_CAST(uint32_t, NP), true) ||
        !encode(&txd, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, QML_CONST_CAST(void *, QML_CAST(const void *, g->xd)), g->K / 32, g->rows, QML_CAST(uint64_t, g->K) / 32 * 4, 8, QML_CAST(uint32_t, NP), false) ||
        !encode(&txs, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, QML_CONST_CAST(void *, QML_CAST(const void *, g->xs)), g->K / 32, g->rows, QML_CAST(uint64_t, g->K) / 32 * 4, 8, QML_CAST(uint32_t, NP), false))
        return QML_TENSOR_E_CUDA;
    const grp_t gp{ g->nu, g->eu, g->eo, g->out_row, g->n_rows, rows_cp ? QML_PTR_CAST(const uint8_t *, g->w) : nullptr, g->w_nb1 };
    const dim3 grid(g->n_rows / WM, g->max_groups, 1);
#define QML_I8G_CASE(NN)                                                                                                     \
    case NN:                                                                                                                 \
    {                                                                                                                        \
        constexpr size_t sm = smem_q<NN, T>();                                                                               \
        const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(i8q_k<NN, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; }); \
        if (!set)                                                                                                            \
            return QML_TENSOR_E_SPACE;                                                                                           \
        i8q_k<NN, T><<<grid, 288, sm, st>>>(tw, tx, txd, txs, QML_CAST(int, g->n_rows), QML_CAST(int, g->K), g->out, g->out_ld, QML_CAST(int, g->rows), gp);   \
        break;                                                                                                               \
    }
    switch (NP)
    {
        QML_I8G_CASE(16)
        QML_I8G_CASE(32)
        QML_I8G_CASE(48)
        default: QML_I8G_CASE(64)
    }
#undef QML_I8G_CASE
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : i8q_gemm
//sm90_i8_gemm for Q4_0 / Q4_K / Q5_K weights (i8q_k)
//  in: T template; g (checked); NP; T_pad; st
// out: status
//------------------------------------------------------------
template <int T> qml_tensor_status_t i8q_gemm(const qml_device_i8_gemm_t * g, int NP, uint32_t T_pad, cudaStream_t st)
{
    CUtensorMap tw, tx, txd, txs;
    const bool rows_cp = g->w_nb1 % 16 || QML_PTR_CAST(uintptr_t, g->w) % 16;      // as i8q_group
    tw = CUtensorMap{};
    const grp_t gp{ nullptr, nullptr, nullptr, nullptr, 0, rows_cp ? QML_PTR_CAST(const uint8_t *, g->w) : nullptr, g->w_nb1 };
    if ((!rows_cp && !encode(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, g->w)), g->w_nb1, g->n_rows, g->w_nb1, kq_pitch<T>(), WM, false)) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, g->xq)), g->K, T_pad, g->K, 128, QML_CAST(uint32_t, NP), true) ||
        !encode(&txd, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, QML_CONST_CAST(void *, QML_CAST(const void *, g->xd)), g->K / 32, T_pad, QML_CAST(uint64_t, g->K) / 32 * 4, 8, QML_CAST(uint32_t, NP), false) ||
        !encode(&txs, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, QML_CONST_CAST(void *, QML_CAST(const void *, g->xs)), g->K / 32, T_pad, QML_CAST(uint64_t, g->K) / 32 * 4, 8, QML_CAST(uint32_t, NP), false))
        return QML_TENSOR_E_CUDA;
#define QML_I8Q_CASE(N) \
    case N: return i8q_launch<N, T>(tw, tx, txd, txs, QML_CAST(int, g->n_rows), QML_CAST(int, g->K), g->out, g->out_ld, QML_CAST(int, g->T), gp, st)
    switch (NP)
    {
        QML_I8Q_CASE(16);
        QML_I8Q_CASE(32);
        QML_I8Q_CASE(48);
        QML_I8Q_CASE(64);
        QML_I8Q_CASE(96);
    default: return i8q_launch<128, T>(tw, tx, txd, txs, QML_CAST(int, g->n_rows), QML_CAST(int, g->K), g->out, g->out_ld, QML_CAST(int, g->T), gp, st);
    }
#undef QML_I8Q_CASE
}
} // namespace

//------------------------------------------------------------
//Func : sm90_i8_supported
//  in: w_type; n_rows; K
// out: 1 when sm90_i8_gemm takes the shape
//------------------------------------------------------------
extern "C" int sm90_i8_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || major != 9 || minor != 0)
        return 0;
    if (w_type == QML_TENSOR_T_Q4_0 || w_type == QML_TENSOR_T_Q4_K || w_type == QML_TENSOR_T_Q5_K || w_type == QML_TENSOR_T_Q6_K || w_type == QML_TENSOR_T_Q3_K ||
        w_type == QML_TENSOR_T_IQ3_XXS || w_type == QML_TENSOR_T_IQ4_XS)   // i8q_k
        return n_rows && K && n_rows % WM == 0 && K % 256 == 0 ? 1 : 0;
    return w_type == QML_TENSOR_T_Q8_0 && n_rows && K && n_rows % WM == 0 && K % k_i8_step == 0 ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm90_i8_gemm
//out[t][n] = W x[t] for the pass (see the file comment); x from qml_tensor_quant_rows (xq [T][K] int8, xd [T][K / 32] fp32)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm90_i8_gemm(const qml_device_i8_gemm_t * g, cudaStream_t st)
{
    if (!g || !g->w || !g->xq || !g->xd || !g->out || !g->T || !sm90_i8_supported(g->w_type, g->n_rows, g->K) ||
        (g->w_type == QML_TENSOR_T_Q8_0 && (g->w_nb1 % 16 || QML_PTR_CAST(uintptr_t, g->w) % 16)) || g->out_ld < g->n_rows)
        return QML_TENSOR_E_ARG;
    const int NP = QML_CAST(int, i8_np(g->T));
    const uint32_t T_pad = (g->T + QML_CAST(uint32_t, NP) - 1) / QML_CAST(uint32_t, NP) * QML_CAST(uint32_t, NP);
    if (g->w_type != QML_TENSOR_T_Q8_0)
    {
        if (!g->xs || g->K % 256)
            return QML_TENSOR_E_ARG;
        switch (g->w_type)
        {
        case QML_TENSOR_T_Q4_0: return i8q_gemm<QML_TENSOR_T_Q4_0>(g, NP, T_pad, st);
        case QML_TENSOR_T_Q4_K: return i8q_gemm<QML_TENSOR_T_Q4_K>(g, NP, T_pad, st);
        case QML_TENSOR_T_Q5_K: return i8q_gemm<QML_TENSOR_T_Q5_K>(g, NP, T_pad, st);
        case QML_TENSOR_T_Q6_K: return i8q_gemm<QML_TENSOR_T_Q6_K>(g, NP, T_pad, st);
        case QML_TENSOR_T_IQ3_XXS: return i8q_gemm<QML_TENSOR_T_IQ3_XXS>(g, NP, T_pad, st);
        case QML_TENSOR_T_IQ4_XS: return i8q_gemm<QML_TENSOR_T_IQ4_XS>(g, NP, T_pad, st);
        default: return i8q_gemm<QML_TENSOR_T_Q3_K>(g, NP, T_pad, st);
        }
    }
    // the maps read past the pass's rows up to the chunk's end: the caller's buffers hold T_pad rows (sm90_i8_rows)
    CUtensorMap tw, tx, txd;
    if (!encode(&tw, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, g->w)), g->w_nb1, g->n_rows, g->w_nb1, k_i8_pitch, WM, false) ||
        !encode(&tx, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, g->xq)), g->K, T_pad, g->K, 128, QML_CAST(uint32_t, NP), true) ||
        !encode(&txd, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, QML_CONST_CAST(void *, QML_CAST(const void *, g->xd)), g->K / 32, T_pad, QML_CAST(uint64_t, g->K) / 32 * 4, 4, QML_CAST(uint32_t, NP), false))
        return QML_TENSOR_E_CUDA;
#define QML_I8_CASE(N) \
    case N: return i8_launch<N>(tw, tx, txd, QML_CAST(int, g->n_rows), QML_CAST(int, g->K), g->out, g->out_ld, QML_CAST(int, g->T), st)
    switch (NP)
    {
        QML_I8_CASE(16);
        QML_I8_CASE(32);
        QML_I8_CASE(48);
        QML_I8_CASE(64);
        QML_I8_CASE(96);
    default: return i8_launch<128>(tw, tx, txd, QML_CAST(int, g->n_rows), QML_CAST(int, g->K), g->out, g->out_ld, QML_CAST(int, g->T), st);
    }
#undef QML_I8_CASE
}

//------------------------------------------------------------
//Func : sm90_i8_rows
//  in: T — rows of a pass
// out: rows the x buffers of sm90_i8_gemm must hold (the pass rounded up to its chunk)
//------------------------------------------------------------
extern "C" uint32_t sm90_i8_rows(uint32_t T)
{
    const uint32_t NP = i8_np(T);
    return (T + NP - 1) / NP * NP;
}

//------------------------------------------------------------
//Func : sm90_i8_group_supported
//  in: w_type; n_rows — rows of one matrix; K
// out: 1 when sm90_i8_group_gemm takes the shape (the types of i8q_k)
//------------------------------------------------------------
extern "C" int sm90_i8_group_supported(int w_type, uint32_t n_rows, uint32_t K)
{
    if (w_type == QML_TENSOR_T_MXFP4)                                 // its doubled E2M1 values are int8 codes as they are (gdec)
        return sm90_i8_supported(QML_TENSOR_T_Q4_0, n_rows, K);
    return w_type != QML_TENSOR_T_Q8_0 && sm90_i8_supported(w_type, n_rows, K) ? 1 : 0;
}

//------------------------------------------------------------
//Func : sm90_i8_group_gemm
//the groups' matmuls in one launch (i8q_k with groups; see the file comment)
//  in: g; st
// out: status (QML_TENSOR_E_ARG: shape or type refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm90_i8_group_gemm(const qml_device_i8_group_t * g, cudaStream_t st)
{
    if (!g || !g->w || !g->xq || !g->xd || !g->xs || !g->nu || !g->eu || !g->eo || !g->out || !g->rows || !g->n_group || !g->max_groups ||
        !g->max_rows || g->max_rows > 64 || !sm90_i8_group_supported(g->w_type, g->n_rows, g->K) || g->out_ld < g->n_rows)
        return QML_TENSOR_E_ARG;
    switch (g->w_type)
    {
    case QML_TENSOR_T_Q4_0: return i8q_group<QML_TENSOR_T_Q4_0>(g, st);
    case QML_TENSOR_T_MXFP4: return i8q_group<QML_TENSOR_T_MXFP4>(g, st);
    case QML_TENSOR_T_Q4_K: return i8q_group<QML_TENSOR_T_Q4_K>(g, st);
    case QML_TENSOR_T_Q5_K: return i8q_group<QML_TENSOR_T_Q5_K>(g, st);
    case QML_TENSOR_T_Q6_K: return i8q_group<QML_TENSOR_T_Q6_K>(g, st);
    case QML_TENSOR_T_IQ3_XXS: return i8q_group<QML_TENSOR_T_IQ3_XXS>(g, st);
    case QML_TENSOR_T_IQ4_XS: return i8q_group<QML_TENSOR_T_IQ4_XS>(g, st);
    default: return i8q_group<QML_TENSOR_T_Q3_K>(g, st);
    }
}
