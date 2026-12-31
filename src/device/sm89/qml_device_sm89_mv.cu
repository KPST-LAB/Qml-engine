// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89_mv.cu — the RTX 4090 module's int8-input matvec of several input rows with the one-row kernel's
// bits (device/qml_device.h mvq_rows): out[s][n] = W[n] x[s] for s < S <= 16, W in Q4_K blocks, x from qml_tensor_quant_rows.
// sm_89 / sm_86 only.
//   The decode path's matvec (tensor/qml_tensor_matvec.cu mvq_rows) sums an output row in a fixed order: lane l of a warp
//   adds, in group order, the terms of the 32-value groups l, l + 32, l + 64, ... (each term: the group's integer sum
//   exact, then the block's and the input's scales in fp32, gscale), then a butterfly (warp_sum). Every input row reads
//   the weights again there (8 rows a launch). Here a block a SM takes tiles of 32 weight rows (gated ops: 16 gate and 16
//   up rows) with all input rows, 512 values (two Q4_K blocks) a step, the steps read ahead into k_nbuf buffers of shared
//   memory across the tiles: the next tile's bytes are on their way while a tile's sums are added. A warp takes 16 of the
//   weight rows and one pair of neighbouring groups of the step: the packed 4-bit codes go to the tensor cores as they are
//   (a byte holds a value of either group; the high nibbles stay in place, 16 times as large, and their scale is a
//   sixteenth), mma.sync m16n8k32 gives a group's exact integer sums as the bits of 1.5 x 2^23 plus the sum, and gscale's
//   terms are added with __fadd_rn. At the end the 32 sums of an output go through shared memory to one thread, which adds
//   them as the butterfly does. The same values in the same order: the one-row kernel's bits for every input row.
//   Q8_0 weights (mvr8_k, compute capability 8.0: its buffers pass the RTX 4090's shared memory a block): the same tiles and
//   sums, a step 16 blocks of 34 bytes, whose codes start at 2 past a multiple of 4 in every other block, so the tensor
//   cores' fragments are put together from 32-bit loads.
//   A100 PCIe, 8 users, 256-token answers, the same texts: Gemma 4 31B 102 -> 166 tok/s, Llama 3.1 8B 448 -> 741, GLM-4.7-Flash
//   370 -> 411; two rows no faster than the decode matvec there either (Llama 3.1 8B, 2 users 200 -> 196 tok/s).
//   RTX 4090, 16 rows, Muse Glimmer's matrices: gate and up 19,968 x 6,656 170 us (879 GB/s; 418 with the decode matvec),
//   down 6,656 x 19,968 80 (294), attention output 6,656 x 4,096 20 (60), output layer 202,048 x 6,656 851 (2,154).

#include "qml/qml_platform.h"
#include "device/sm89/qml_device_sm89.h"
#include "tensor/qml_tensor_decode.cuh"
#include "tensor/qml_tensor_reduce.cuh"
#include "tensor/qml_tensor_act.cuh"
#include "tensor/qml_tensor_launch.cuh"

#include <algorithm>
#include <type_traits>

namespace
{
constexpr int k_rows = 32;     // weight rows of a tile (gated ops: 16 gate and 16 up rows of 16 output rows)
constexpr int k_ns = 16;       // input rows of a call at most
// input rows of a call at least: with 2 rows the decode matvec is as fast (RTX 4090, one layer of Muse Glimmer, 2 / 3 / 8 / 16
// rows: 273 / 300 / 422 / 921 us there, 283 / 283 / 299 / 325 us here)
constexpr uint32_t k_min_s = 3;
constexpr int k_warps = 16;           // two halves of a tile's weight rows x 8 pairs of groups of a step
constexpr uint32_t k_step_v = 512;    // values of a step: two Q4_K blocks of every weight row
constexpr int k_step_b = 288;         // their bytes
constexpr int k_wp = k_step_b + 16;   // shared-memory pitch of a weight row's step (16-byte loads of 8 lanes in other banks)
constexpr int k_nbuf = 3;             // step buffers: the next two steps in flight while one is computed
constexpr int k_xp = k_step_v + 144;  // shared-memory pitch of an input row's codes, 16 scales, 16 sums
constexpr uint32_t k_buf = k_rows * k_wp + k_ns * k_xp;   // bytes of a step's buffer
constexpr uint32_t k_red = k_rows * 8 * 128;              // bytes of the sums of 8 input rows: [row x 8 inputs][32]
constexpr size_t k_smem = k_red + k_nbuf * k_buf;

//------------------------------------------------------------
//Func : mv_smem_addr
//  in: p — shared memory
// out: its 32-bit shared address
//------------------------------------------------------------
__device__ __forceinline__ uint32_t mv_smem_addr(const void * p)
{
    return QML_CAST(uint32_t, __cvta_generic_to_shared(p));
}

//------------------------------------------------------------
//Func : mv_cp16
//one 16-byte cp.async
//  in: dst — shared; src — global
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mv_cp16(void * dst, const void * src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(mv_smem_addr(dst)), "l"(src));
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
//Func : mv_scale
//d times the 6-bit value v of w's low byte, rounded once: v sits in the low bits of the fp32 value 2^23 + v, the 2^23 is
//taken off in one fused step (2^23 d is exact)
//  in: w; d
// out: fmul_rn(d, float(v))
//------------------------------------------------------------
__device__ __forceinline__ float mv_scale(uint32_t w, float d)
{
    return __fmaf_rn(d, __uint_as_float((w & 0x3Fu) | 0x4B000000u), __fmul_rn(d, -0x1p23f));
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
//Func : mvr_store
//the end of a tile: the 32 sums of each output to one thread, added as warp_sum does, then the op
//  in: OP; NN — 8-row halves of the input rows; p; acc — the thread's sums; smem — k_red bytes; tl — tile; t — thread
// out: none
//------------------------------------------------------------
template <int OP, int NN> __device__ __forceinline__ void mvr_store(const qml_tensor_mv_t & p, const float (&acc)[2][2][NN][4], uint8_t * smem, uint32_t tl, uint32_t t)
{
    constexpr bool TWO = is_gated(OP);
    constexpr uint32_t NO = TWO ? k_rows / 2 : k_rows;
    const uint32_t w = t >> 5, lane = t & 31, m = w >> 3, j = w & 7, ns = p.S;
    // the 32 sums of each output through shared memory, 8 input rows at a time: a thread an output, 256 threads for each half
    const uint32_t row = (t & 255) >> 3, s = (t & 7) + (t >> 8) * 8;
    float * const dst = row < NO && s < ns ? p.out + QML_CAST(uint64_t, s) * p.out_rs + tl * NO + row : nullptr;
    float old = 0.0f;
    if (OP == QML_TENSOR_MV_ADD && dst)
        old = *dst;                                             // on its way during the sums
    const auto tree = [&](uint32_t o) {
        const uint32_t sw = (o ^ (o >> 3)) & 7, a = mv_smem_addr(smem) + o * 128;
        float v[32];
#pragma unroll
        for (uint32_t q = 0; q < 8; q++)
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[q * 4]), "=f"(v[q * 4 + 1]), "=f"(v[q * 4 + 2]), "=f"(v[q * 4 + 3]) : "r"(a + ((q ^ sw) << 4)));
        tree_sum<16>(v);
        return v[0];
    };
#pragma unroll
    for (uint32_t h = 0; h < NN; h++)
    {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const uint32_t o = (m * 16 + (lane >> 2) + (i & 2) * 4) * 8 + 2 * (lane & 3) + (i & 1), sw = (o ^ (o >> 3)) & 7;
#pragma unroll
            for (uint32_t q = 0; q < 2; q++)
            {
                const uint32_t l = q * 16 + 2 * j;
                asm volatile("st.shared.v2.f32 [%0], {%1,%2};" ::"r"(mv_smem_addr(smem) + o * 128 + (((l >> 2) ^ sw) << 4) + (l & 3) * 4), "f"(acc[q][0][h][i]), "f"(acc[q][1][h][i]) : "memory");
            }
        }
        __syncthreads();
        if ((t >> 8) == h && dst)
        {
            float v = tree(row * 8 + (t & 7));
            if constexpr (TWO)
                v = mv_glu<OP>(v, tree((row + 16) * 8 + (t & 7)), p.act_beta, p.act_value_beta);
            else if (p.bias)
                v = __fadd_rn(v, p.bias[tl * NO + row]);
            *dst = OP == QML_TENSOR_MV_ADD ? __fadd_rn(old, v) : v;
        }
    }
}

//------------------------------------------------------------
//Func : mvr_k
//one block per SM, tiles of 32 weight rows (gated: 16 output rows' gate and up rows) one after another (see the file comment)
//  in: OP template; p — the call (Q4_K, int8 inputs, S <= 16)
// out: none
//------------------------------------------------------------
template <int OP> __global__ void __launch_bounds__(k_warps * 32, 1) mvr_k(const qml_tensor_mv_t p)
{
    constexpr bool TWO = is_gated(OP);
    constexpr uint32_t NO = TWO ? k_rows / 2 : k_rows;                 // output rows of a tile
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * const ring = smem + k_red;                            // [k_nbuf]: a step's weight bytes, then the inputs' codes, scales, sums
    const uint32_t t = threadIdx.x, w = t >> 5, lane = t & 31, m = w >> 3, j = w & 7;   // the warp's 16 weight rows, pair of groups
    const uint32_t G = p.K / 32, ns = p.S, steps = p.K / k_step_v, tiles = p.n_out / NO;
    // step st of tile tl into buffer bf
    const auto stage = [&](uint32_t tl, uint32_t st, uint32_t bf) {
        if (tl < tiles)
        {
            uint8_t * const d = ring + bf * k_buf;
#pragma unroll 1
            for (uint32_t i = t; i < k_rows * (k_step_b / 16); i += k_warps * 32)
            {
                const uint32_t r = i / (k_step_b / 16), c = i % (k_step_b / 16);
                const uint8_t * src = TWO ? QML_PTR_CAST(const uint8_t *, r < 16 ? p.w : p.w2) + QML_CAST(uint64_t, tl * NO + (r & 15)) * p.nb1
                                          : QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, tl * NO + r) * p.nb1;
                mv_cp16(d + r * k_wp + c * 16, src + QML_CAST(uint64_t, st) * k_step_b + c * 16);
            }
#pragma unroll 1
            for (uint32_t i = t; i < ns * 40; i += k_warps * 32)
            {
                const uint32_t r = i / 40, c = i % 40;
                const void * src = c < 32 ? QML_PTR_CAST(const void *, p.xq + QML_CAST(uint64_t, r) * p.K + st * k_step_v + c * 16)
                                          : QML_PTR_CAST(const void *, (c < 36 ? p.xd : p.xs) + QML_CAST(uint64_t, r) * G + st * 16 + (c & 3) * 4);
                mv_cp16(d + k_rows * k_wp + r * k_xp + c * 16, src);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    qml_tensor_griddep_wait();
    uint32_t ft = blockIdx.x, fs = 0, u = 0;                            // the next step to stage; the buffer in use
    const auto next = [&](uint32_t bf) {
        stage(ft, fs, bf);
        if (++fs == steps)
            fs = 0, ft += gridDim.x;
    };
#pragma unroll
    for (uint32_t i = 0; i + 1 < k_nbuf; i++)
        next(i);
    for (uint32_t tl = blockIdx.x; tl < tiles; tl += gridDim.x)
    {
        float acc[2][2][2][4];                                      // [step & 1][group of the pair][8 input rows][fragment]
#pragma unroll
        for (int q = 0; q < 2; q++)
#pragma unroll
            for (int g = 0; g < 2; g++)
#pragma unroll
                for (int n = 0; n < 2; n++)
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[q][g][n][i] = 0.0f;
        const auto step = [&](auto jc) {
            constexpr int J = decltype(jc)::value;
            asm volatile("cp.async.wait_group %0;\n" ::"n"(k_nbuf - 2) : "memory");   // this step is there
            __syncthreads();                                        // every warp past the step before, whose buffer is filled again
            next(u == 0 ? k_nbuf - 1 : u - 1);
            const uint32_t d = mv_smem_addr(ring) + u * k_buf, x = d + k_rows * k_wp, wd = d + m * 16 * k_wp + (j >> 2) * 144;
            u = u + 1 == k_nbuf ? 0 : u + 1;
            uint32_t f[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(wd + (lane & 15) * k_wp + 16 + (j & 3) * 32 + (lane >> 4) * 16));
            // the two groups' scales and mins of the lane's two weight rows (scale_min_k4); a group of high nibbles: its codes
            // stay 16 times as large, its scale a sixteenth
            float wa[2][2], wb[2][2];
#pragma unroll
            for (int r = 0; r < 2; r++)
            {
                uint32_t h[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(wd + ((lane >> 2) + r * 8) * k_wp));
                __half_raw dr, mr;
                dr.x = QML_CAST(unsigned short, h[0]), mr.x = QML_CAST(unsigned short, h[0] >> 16);
                const float dv = __half2float(__half(dr)), mv = __half2float(__half(mr));
                const uint32_t sh = (j & 1) * 16;
                const uint32_t s = (j & 2 ? (h[3] & 0x0F0F0F0Fu) | ((h[1] >> 2) & 0x30303030u) : h[1]) >> sh;
                const uint32_t mi = (j & 2 ? ((h[3] >> 4) & 0x0F0F0F0Fu) | ((h[2] >> 2) & 0x30303030u) : h[2]) >> sh;
                wa[0][r] = mv_scale(s, dv), wa[1][r] = mv_scale(s >> 8, dv * 0.0625f), wb[0][r] = mv_scale(mi, mv), wb[1][r] = mv_scale(mi >> 8, mv);
            }
#pragma unroll
            for (int n = 0; n < 2; n++)
            {
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(x + (n * 8 + (lane & 7)) * k_xp + j * 64 + (lane >> 3) * 16));
                float dx[2][2], xs[2][2];
#pragma unroll
                for (int s = 0; s < 2; s++)
                {
                    const uint32_t a = x + (n * 8 + 2 * (lane & 3) + s) * k_xp + k_step_v + j * 8;
                    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(dx[s][0]), "=f"(dx[s][1]) : "r"(a));
                    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(xs[s][0]), "=f"(xs[s][1]) : "r"(a + 64));
                }
#pragma unroll
                for (int g = 0; g < 2; g++)
                {
                    int e[4];
                    const uint32_t k = g ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                                 : "=r"(e[0]), "=r"(e[1]), "=r"(e[2]), "=r"(e[3])
                                 : "r"(f[0] & k), "r"(f[1] & k), "r"(f[2] & k), "r"(f[3] & k), "r"(b[g * 2]), "r"(b[g * 2 + 1]), "r"(0x4B400000));
#pragma unroll
                    for (int i = 0; i < 4; i++)
                    {
                        const float v = __fsub_rn(__int_as_float(e[i]), 12582912.0f);
                        acc[J][g][n][i] = __fadd_rn(acc[J][g][n][i], __fsub_rn(__fmul_rn(__fmul_rn(wa[g][i >> 1], dx[i & 1][g]), v), __fmul_rn(wb[g][i >> 1], xs[i & 1][g])));
                    }
                }
            }
        };
#pragma unroll 1
        for (uint32_t st = 0; st < steps; st += 2)
        {
            step(std::integral_constant<int, 0>{});
            if (st + 1 < steps)
                step(std::integral_constant<int, 1>{});
        }
        mvr_store<OP, 2>(p, acc, smem, tl, t);
    }
}

constexpr int k8_step_b = 544;        // bytes of a step of a Q8_0 row: 16 blocks of 34
constexpr int k8_wp = k8_step_b + 16; // shared-memory pitch of a weight row's step
constexpr uint32_t k8_buf = k_rows * k8_wp + k_ns * k_xp;   // bytes of a step's buffer
constexpr size_t k8_smem = k_red + k_nbuf * k8_buf;

//------------------------------------------------------------
//Func : mv8_word
//4 codes of a Q8_0 block in shared memory
//  in: a — shared address of the block's codes + 4 i (even)
// out: the word
//------------------------------------------------------------
__device__ __forceinline__ uint32_t mv8_word(uint32_t a)
{
    uint32_t lo, hi;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(lo) : "r"(a));
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hi) : "r"(a + 2));
    return lo | (hi << 16);
}

//------------------------------------------------------------
//Func : mvr8_k
//mvr_k for Q8_0 weights: a warp takes 16 of the tile's weight rows and two neighbouring blocks (groups) of the step; a group's
//exact integer sums from mma.sync, then gscale's product (scale of the block x scale of the input, x sum). K a multiple of
//256: the last step of a row may hold 8 groups
//  in: OP; NN — 8-row halves of the input rows (S <= 8 NN); p — the call (Q8_0, int8 inputs)
// out: none
//------------------------------------------------------------
template <int OP, int NN> __global__ void __launch_bounds__(k_warps * 32, 1) mvr8_k(const qml_tensor_mv_t p)
{
    constexpr bool TWO = is_gated(OP);
    constexpr uint32_t NO = TWO ? k_rows / 2 : k_rows;                 // output rows of a tile
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * const ring = smem + k_red;
    const uint32_t t = threadIdx.x, w = t >> 5, lane = t & 31, m = w >> 3, j = w & 7;   // the warp's 16 weight rows, pair of groups
    const uint32_t G = p.K / 32, ns = p.S, steps = (p.K + k_step_v - 1) / k_step_v, tiles = p.n_out / NO;
    const auto stage = [&](uint32_t tl, uint32_t st, uint32_t bf) {
        if (tl < tiles)
        {
            uint8_t * const d = ring + bf * k8_buf;
            const uint32_t half = (st + 1) * k_step_v > p.K, wc = half ? 17 : 34, xc = half ? 16 : 32;   // 16-byte pieces of the step
#pragma unroll 1
            for (uint32_t i = t; i < k_rows * wc; i += k_warps * 32)
            {
                const uint32_t r = i / wc, c = i % wc;
                const uint8_t * src = TWO ? QML_PTR_CAST(const uint8_t *, r < 16 ? p.w : p.w2) + QML_CAST(uint64_t, tl * NO + (r & 15)) * p.nb1
                                          : QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, tl * NO + r) * p.nb1;
                mv_cp16(d + r * k8_wp + c * 16, src + QML_CAST(uint64_t, st) * k8_step_b + c * 16);
            }
#pragma unroll 1
            for (uint32_t i = t; i < ns * 36; i += k_warps * 32)
            {
                const uint32_t r = i / 36, c = i % 36;
                if (c < 32 ? c >= xc : c - 32 >= xc / 8)
                    continue;
                const void * src = c < 32 ? QML_PTR_CAST(const void *, p.xq + QML_CAST(uint64_t, r) * p.K + st * k_step_v + c * 16)
                                          : QML_PTR_CAST(const void *, p.xd + QML_CAST(uint64_t, r) * G + st * 16 + (c - 32) * 4);
                mv_cp16(d + k_rows * k8_wp + r * k_xp + c * 16, src);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    qml_tensor_griddep_wait();
    uint32_t ft = blockIdx.x, fs = 0, u = 0;                            // the next step to stage; the buffer in use
    const auto next = [&](uint32_t bf) {
        stage(ft, fs, bf);
        if (++fs == steps)
            fs = 0, ft += gridDim.x;
    };
#pragma unroll
    for (uint32_t i = 0; i + 1 < k_nbuf; i++)
        next(i);
    for (uint32_t tl = blockIdx.x; tl < tiles; tl += gridDim.x)
    {
        float acc[2][2][NN][4];                                     // [step & 1][group of the pair][8 input rows][fragment]
#pragma unroll
        for (int q = 0; q < 2; q++)
#pragma unroll
            for (int g = 0; g < 2; g++)
#pragma unroll
                for (int n = 0; n < NN; n++)
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[q][g][n][i] = 0.0f;
        const auto step = [&](auto jc, bool on) {
            constexpr int J = decltype(jc)::value;
            asm volatile("cp.async.wait_group %0;\n" ::"n"(k_nbuf - 2) : "memory");   // this step is there
            __syncthreads();                                        // every warp past the step before, whose buffer is filled again
            next(u == 0 ? k_nbuf - 1 : u - 1);
            const uint32_t d = mv_smem_addr(ring) + u * k8_buf, x = d + k_rows * k8_wp;
            u = u + 1 == k_nbuf ? 0 : u + 1;
            if (!on)
                return;                                                // a last half step: no such groups
            uint32_t f[2][4];
            float wa[2][2];
#pragma unroll
            for (int r = 0; r < 2; r++)
            {
                const uint32_t b = d + (m * 16 + (lane >> 2) + r * 8) * k8_wp + j * 68, o = (lane & 3) * 4;   // the pair's blocks in the lane's row
#pragma unroll
                for (int g = 0; g < 2; g++)
                {
                    __half_raw h;
                    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h.x) : "r"(b + g * 34));
                    wa[g][r] = __half2float(__half(h));
                }
                f[0][r] = mv8_word(b + 2 + o), f[0][2 + r] = mv8_word(b + 18 + o);
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(f[1][r]) : "r"(b + 36 + o));
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(f[1][2 + r]) : "r"(b + 52 + o));
            }
#pragma unroll
            for (int n = 0; n < NN; n++)
            {
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(x + (n * 8 + (lane & 7)) * k_xp + j * 64 + (lane >> 3) * 16));
                float dx[2][2];
#pragma unroll
                for (int s = 0; s < 2; s++)
                    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(dx[s][0]), "=f"(dx[s][1]) : "r"(x + (n * 8 + 2 * (lane & 3) + s) * k_xp + k_step_v + j * 8));
#pragma unroll
                for (int g = 0; g < 2; g++)
                {
                    int e[4];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                                 : "=r"(e[0]), "=r"(e[1]), "=r"(e[2]), "=r"(e[3])
                                 : "r"(f[g][0]), "r"(f[g][1]), "r"(f[g][2]), "r"(f[g][3]), "r"(b[g * 2]), "r"(b[g * 2 + 1]), "r"(0x4B400000));
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        acc[J][g][n][i] = __fadd_rn(acc[J][g][n][i], __fmul_rn(__fmul_rn(wa[g][i >> 1], dx[i & 1][g]), __fsub_rn(__int_as_float(e[i]), 12582912.0f)));
                }
            }
        };
#pragma unroll 1
        for (uint32_t st = 0; st < steps; st += 2)
        {
            step(std::integral_constant<int, 0>{}, j < 4 || (st + 1) * k_step_v <= p.K);
            if (st + 1 < steps)
                step(std::integral_constant<int, 1>{}, j < 4 || (st + 2) * k_step_v <= p.K);
        }
        mvr_store<OP, NN>(p, acc, smem, tl, t);
    }
}

//------------------------------------------------------------
//Func : mvr_launch
//  in: OP template; p; st
// out: status
//------------------------------------------------------------
template <int OP> qml_tensor_status_t mvr_launch(const qml_tensor_mv_t & p, cudaStream_t st)
{
    const bool q8 = p.w_type == QML_TENSOR_T_Q8_0;
    // each kernel's attribute only when it is launched: k8_smem is over the limit of the devices that do not run mvr8_k, and the
    // error of the refused call would be taken for the launch's
    const auto set4 = [] { static const bool ok = cudaFuncSetAttribute(mvr_k<OP>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) == cudaSuccess; return ok; };
    const auto set8 = []
    {
        static const bool ok = cudaFuncSetAttribute(mvr8_k<OP, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k8_smem)) == cudaSuccess &&
                               cudaFuncSetAttribute(mvr8_k<OP, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k8_smem)) == cudaSuccess;
        return ok;
    };
    const bool set = q8 ? set8() : set4();
    if (!set)
        return QML_TENSOR_E_CUDA;
    const uint32_t no = is_gated(OP) ? k_rows / 2 : k_rows;
    // a block per SM at most, the tiles in turn over them
    const uint32_t sms = qml_tensor_per_device<uint32_t>([] {
        int dev = 0, n = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0 ? QML_CAST(uint32_t, n) : 1u;
    });
    const uint32_t nb = std::min(p.n_out / no, sms);
    if (!q8)
        mvr_k<OP><<<nb, k_warps * 32, k_smem, st>>>(p);
    else if (p.S <= 8)
        mvr8_k<OP, 1><<<nb, k_warps * 32, k8_smem, st>>>(p);
    else
        mvr8_k<OP, 2><<<nb, k_warps * 32, k8_smem, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : sm89_mvq_rows_supported
//  in: p — a matvec call
// out: 1 when sm89_mvq_rows takes it: compute capability 8.9 / 8.6 / 8.0, Q4_K or (8.0 only) Q8_0 weights (16-byte aligned rows), int8 inputs
//      (xq, xd, xs; no norm), 3 .. 16 input rows, op STORE / ADD / SWIGLU / GEGLU / SITUGLU, fp32 out, output rows a multiple
//      of 32 (gated: 16), K of 512 (Q8_0: 256)
//------------------------------------------------------------
extern "C" int sm89_mvq_rows_supported(const qml_tensor_mv_t * p)
{
    static const int cc = [] {                                         // 80, 86, 89; 0: another device
        int dev = 0, major = 0, minor = 0;
        const bool ok = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && (minor == 9 || minor == 6 || minor == 0);
        return ok ? 80 + minor : 0;
    }();
    const bool q8 = p && p->w_type == QML_TENSOR_T_Q8_0 && cc == 80;
    if (!cc || !p || (p->w_type != QML_TENSOR_T_Q4_K && !q8) || !p->w || !p->xq || !p->xd || !p->xs || p->norm_w || !p->out || p->S < k_min_s || p->S > k_ns ||
        p->out_type != QML_TENSOR_T_F32 || !p->K || p->K % (q8 ? 256u : k_step_v) || p->nb1 % 16 || QML_PTR_CAST(uintptr_t, p->w) % 16 || QML_PTR_CAST(uintptr_t, p->xq) % 16 ||
        p->out_rs < p->n_out)
        return 0;
    const bool two = is_gated(p->op);
    if (two ? (!p->w2 || QML_PTR_CAST(uintptr_t, p->w2) % 16 || p->bias || p->n_out % 16) : (p->op > QML_TENSOR_MV_ADD || p->w2 || p->n_out % 32))
        return 0;
    return 1;
}

//------------------------------------------------------------
//Func : sm89_mvq_rows
//out[s] = W x[s] for each input row with the one-row matvec's bits (mvr_k; see the file comment)
//  in: p; st
// out: status (QML_TENSOR_E_ARG: refused, nothing launched)
//------------------------------------------------------------
extern "C" qml_tensor_status_t sm89_mvq_rows(const qml_tensor_mv_t * p, cudaStream_t st)
{
    if (!sm89_mvq_rows_supported(p))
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
