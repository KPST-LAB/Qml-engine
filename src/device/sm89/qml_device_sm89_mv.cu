// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_sm89_mv.cu — the RTX 4090 module's int8-input matvec of several input rows with the one-row kernel's
// bits (device/qml_device.h mvq_rows): out[s][n] = W[n] x[s] for s < S <= 16, W in Q4_K blocks, x from qml_tensor_quant_rows.
// sm_89 / sm_86 only.
//   The decode path's matvec (tensor/qml_tensor_matvec.cu mvq_rows) sums an output row in a fixed order: lane l of a warp
//   adds, in group order, the terms of the 32-value groups l, l + 32, l + 64, ... (each term: the group's integer sum
//   exact, then the block's and the input's scales in fp32, gscale), then a butterfly (warp_sum). Every input row reads
//   the weights again there (8 rows a launch). Here a block takes 32 weight rows (16 gate and 16 up rows for the gated
//   ops) and all input rows: warp w (8 warps) takes the groups g with g mod 8 = w, so lane l's sum of the one-row kernel
//   (l = g mod 32) is the warp's slot (g / 8) mod 4, added in the same group order. Per group each lane decodes one weight
//   row (the next group's 48 bytes read ahead into registers), the input rows' codes go to shared memory, one mma.sync
//   m16n8k32 per (16 weight rows, 8 input rows) gives the integer sums (exact: the dp4a sums' values), and gscale's terms
//   are added with __fadd_rn. At the end the 32 slots of each output go through shared memory to one warp's lanes and the
//   same butterfly. The same values in the same order: the one-row kernel's bits for every input row.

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
constexpr int k_rows = 32;     // weight rows a block decodes (gated ops: 16 gate and 16 up rows of 16 output rows)
constexpr int k_ns = 16;       // input rows of a call at most
// input rows of a call at least: below, the decode matvec (8 input rows a launch) is as fast or faster (RTX 4090, Muse
// Glimmer's Q4_K matrices, sum of one layer's calls at 6 / 8 / 16 rows: 367 / 422 / 917 us there, 372 / 358 / 405 us here)
constexpr uint32_t k_min_s = 8;
constexpr int k_pitch = 48;    // shared-memory row pitch in bytes of a warp's codes (32 bytes + 16: ldmatrix rows in other banks)
constexpr int k_warps = 16;   // warp w takes the groups g with g mod 16 = w
constexpr int k_nsl = 32 / k_warps;   // slots of a warp (lanes of the one-row kernel)
constexpr uint32_t k_step_v = 512;    // values of a step: two Q4_K blocks of every weight row, a group for each warp
constexpr int k_step_b = 288;         // their bytes
constexpr int k_wp = k_step_b + 16;   // shared-memory pitch of a weight row's step (16-byte loads of 8 lanes in other banks)
constexpr int k_rp = 33;              // shared-memory pitch of an output's 32 slots (the 32 lanes' stores in other banks)
constexpr int k_nbuf = 3;             // step buffers: steps st + 1 and st + 2 in flight while st is computed
constexpr int k_xp = k_step_v + 16;   // shared-memory pitch of an input row's codes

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
//Func : mv_mma
//mma.sync m16n8k32 s32 = s8 x s8, the sum started fresh (ldmatrix'd fragments)
//  in: d (out); a; b
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mv_mma(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}

//------------------------------------------------------------
//Func : mv_cp16
//one 16-byte cp.async (n 0: the 16 bytes zero)
//  in: dst — shared; src — global; n — 16 or 0
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mv_cp16(void * dst, const void * src, uint32_t n)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(mv_smem_addr(dst)), "l"(src), "r"(n));
}

//------------------------------------------------------------
//Func : mv_term
//gscale<QML_TENSOR_T_Q4_K>'s value with the integer sum made fp32 without the conversion unit (a quarter of the fp32
//rate on sm_89): its bits added to those of 1.5 * 2^23, then that value subtracted (exact below 2^22: a group's sum is at
//most 32 * 15 * 128)
//  in: a, b — the group's scale and min; v — its integer sum; dx; xs
// out: d1 * sum q x - m1 * sum x, the same bits as gscale
//------------------------------------------------------------
__device__ __forceinline__ float mv_term(float a, float b, int v, float dx, float xs)
{
    const float f = __fsub_rn(__int_as_float(v + 0x4B400000), 12582912.0f);
    return __fsub_rn(__fmul_rn(__fmul_rn(a, dx), f), __fmul_rn(b, xs));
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
//Func : mvr_k
//one block: 32 weight rows (gated: 16 output rows' gate and up rows) x the call's input rows (see the file comment)
//  in: OP template; p — the call (Q4_K, int8 inputs, S <= 16)
// out: none
//------------------------------------------------------------
//------------------------------------------------------------
//Func : mv_static_for
//f(integral_constant<int, j>) for j = 0 .. N - 1
//------------------------------------------------------------
template <int J, int N, class F> __device__ __forceinline__ void mv_static_for(F && f)
{
    if constexpr (J < N)
    {
        f(std::integral_constant<int, J>{});
        mv_static_for<J + 1, N>(f);
    }
}

template <int OP> __global__ void __launch_bounds__(k_warps * 32, 1) mvr_k(const qml_tensor_mv_t p)
{
    constexpr bool TWO = is_gated(OP);
    constexpr int NO = TWO ? k_rows / 2 : k_rows;                 // output rows of a block
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * const wsm = smem;                                     // [k_nbuf][k_rows][k_step_b]: the step's weight bytes
    uint8_t * const xsm = wsm + k_nbuf * k_rows * k_wp;         // [k_nbuf][k_ns][k_xp]: the step's input codes
    float * const dsm = QML_PTR_CAST(float *, xsm + k_nbuf * k_ns * k_xp);   // [k_nbuf][2][k_ns][16]: their scales and sums
    uint8_t * const asm_ = QML_PTR_CAST(uint8_t *, dsm + k_nbuf * 2 * k_ns * 16);   // [k_warps][k_rows][k_pitch]: decoded codes
    const int t = QML_CAST(int, threadIdx.x), w = t >> 5, lane = t & 31;
    const uint32_t G = p.K / 32, ns = p.S, o0 = blockIdx.x * NO, steps = p.K / k_step_v;
    uint8_t * const as = asm_ + w * k_rows * k_pitch;
    float acc[k_nsl][2][2][4];                                      // [slot][16 weight rows][8 input rows][fragment]
#pragma unroll
    for (int j = 0; j < k_nsl; j++)
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[j][m][n][i] = 0.0f;
    // step st's bytes into buffer bf: the block's weight rows (gated: 16 gate, 16 up), the input rows' codes (rows past
    // the call: zeros), their scales and sums
    const auto stage = [&](uint32_t st, uint32_t bf) {
        for (int i = t; i < k_rows * (k_step_b / 16); i += k_warps * 32)
        {
            const int r = i / (k_step_b / 16), c = i % (k_step_b / 16);
            const uint8_t * src = TWO ? QML_PTR_CAST(const uint8_t *, r < 16 ? p.w : p.w2) + QML_CAST(uint64_t, o0 + (r & 15)) * p.nb1
                                      : QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, o0 + r) * p.nb1;
            mv_cp16(wsm + (bf * k_rows + r) * k_wp + c * 16, src + QML_CAST(uint64_t, st) * k_step_b + c * 16, 16u);
        }
        for (int i = t; i < k_ns * (k_step_v / 16); i += k_warps * 32)
        {
            const uint32_t r = QML_CAST(uint32_t, i) / (k_step_v / 16), c = QML_CAST(uint32_t, i) % (k_step_v / 16);
            const bool ok = r < ns;
            mv_cp16(xsm + (bf * k_ns + r) * k_xp + c * 16, p.xq + QML_CAST(uint64_t, ok ? r : 0) * p.K + QML_CAST(uint64_t, st) * k_step_v + c * 16, ok ? 16u : 0u);
        }
        if (t < 2 * k_ns * 4)
        {
            const uint32_t a = QML_CAST(uint32_t, t) / (k_ns * 4), r = (QML_CAST(uint32_t, t) / 4) % k_ns, c = QML_CAST(uint32_t, t) % 4;
            const bool ok = r < ns;
            mv_cp16(dsm + ((bf * 2 + a) * k_ns + r) * 16 + c * 4, (a ? p.xs : p.xd) + QML_CAST(uint64_t, ok ? r : 0) * G + st * 16 + c * 4, ok ? 16u : 0u);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    qml_tensor_griddep_wait();
    stage(0, 0);
    if (steps > 1)
        stage(1, 1);
    else
        asm volatile("cp.async.commit_group;\n" ::);
    // one step: warp w's group g = 16 st + w (block w / 8 of the step's two, values (w mod 8) 32 ..) into slot J (g / 16 mod 2)
    const auto step = [&](uint32_t st, auto jc) {
        constexpr int J = decltype(jc)::value;
        const uint32_t bf = st % k_nbuf;
        // step st's bytes waited for; every warp past step st - 1, whose buffer step st + 2 is staged into
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        if (st + 2 < steps)
            stage(st + 2, (st + 2) % k_nbuf);
        else
            asm volatile("cp.async.commit_group;\n" ::);
        // lane r decodes weight row r's group (gdec: the one-row kernel's codes and scales)
        const gw_t gw = gdec<QML_TENSOR_T_Q4_K, false>(wsm + (bf * k_rows + lane) * k_wp + (w / 8) * 144, (QML_CAST(uint32_t, w) % 8) * 32);
        uint4 * ar = QML_PTR_CAST(uint4 *, as + lane * k_pitch);
        __syncwarp();                                               // the previous step's fragments read
        ar[0] = make_uint4(gw.c[0], gw.c[1], gw.c[2], gw.c[3]);
        ar[1] = make_uint4(gw.c[4], gw.c[5], gw.c[6], gw.c[7]);
        __syncwarp();
        int d[2][2][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
        {
            uint32_t fa[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[0]), "=r"(fa[1]), "=r"(fa[2]), "=r"(fa[3])
                         : "r"(mv_smem_addr(as + (m * 16 + (lane & 15)) * k_pitch + (lane >> 4) * 16)));
#pragma unroll
            for (int n = 0; n < 2; n++)
            {
                uint32_t fb[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(fb[0]), "=r"(fb[1])
                             : "r"(mv_smem_addr(xsm + (bf * k_ns + n * 8 + (lane & 7)) * k_xp + w * 32 + ((lane >> 3) & 1) * 16)));
                mv_mma(d[m][n], fa, fb);
            }
        }
        // gscale's terms (the one-row kernel's per group) added to the slot
#pragma unroll
        for (int m = 0; m < 2; m++)
        {
            const int ra = m * 16 + (lane >> 2);
            const float a0 = __shfl_sync(0xffffffffu, gw.a, ra), b0 = __shfl_sync(0xffffffffu, gw.b, ra);
            const float a1 = __shfl_sync(0xffffffffu, gw.a, ra + 8), b1 = __shfl_sync(0xffffffffu, gw.b, ra + 8);
#pragma unroll
            for (int n = 0; n < 2; n++)
            {
                const int cc = n * 8 + 2 * (lane & 3);
                const float * dd = dsm + (bf * 2) * k_ns * 16, * ss = dsm + (bf * 2 + 1) * k_ns * 16;
                const float dx0 = dd[cc * 16 + w], dx1 = dd[(cc + 1) * 16 + w], xs0 = ss[cc * 16 + w], xs1 = ss[(cc + 1) * 16 + w];
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[J][m][n][i] = __fadd_rn(acc[J][m][n][i], mv_term((i & 2) ? a1 : a0, (i & 2) ? b1 : b0, d[m][n][i], (i & 1) ? dx1 : dx0, (i & 1) ? xs1 : xs0));
            }
        }
    };
    for (uint32_t st = 0; st < steps; st += 2)
    {
        step(st, std::integral_constant<int, 0>{});
        if (st + 1 < steps)
            step(st + 1, std::integral_constant<int, 1>{});
    }
    // the slots of each (weight row, input row) to shared memory, 8 input rows at a time: red[row][input][slot], slot =
    // w + 16 j; then a warp per (output row, input row): its lanes hold slots 0..31 and add them as warp_sum does
    float * red = QML_PTR_CAST(float *, smem);
#pragma unroll
    for (int h = 0; h < 2; h++)
    {
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int row = m * 16 + (lane >> 2) + ((i & 2) ? 8 : 0), col = 2 * (lane & 3) + (i & 1);
#pragma unroll
                for (int j = 0; j < k_nsl; j++)
                    red[(row * 8 + col) * k_rp + w + k_warps * j] = acc[j][m][h][i];
            }
        __syncthreads();
        for (int q = w; q < NO * 8; q += k_warps)
        {
            const int row = q / 8, col = q % 8, s = h * 8 + col;
            if (QML_CAST(uint32_t, s) >= ns)
                continue;
            float o = warp_sum(red[(row * 8 + col) * k_rp + lane]);
            if constexpr (TWO)
                o = mv_glu<OP>(o, warp_sum(red[((row + 16) * 8 + col) * k_rp + lane]), p.act_beta, p.act_value_beta);
            else if (p.bias)
                o = __fadd_rn(o, p.bias[o0 + row]);
            if (lane == 0)
            {
                float * dst = p.out + QML_CAST(uint64_t, s) * p.out_rs + o0 + row;
                *dst = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*dst, o) : o;
            }
        }
    }
}

constexpr size_t k_smem = std::max(QML_CAST(size_t, k_rows) * 8 * k_rp * 4,
                                   QML_CAST(size_t, k_nbuf) * k_rows * k_wp + QML_CAST(size_t, k_nbuf) * k_ns * k_xp + QML_CAST(size_t, k_nbuf) * 2 * k_ns * 16 * 4 +
                                       QML_CAST(size_t, k_warps) * k_rows * k_pitch);   // the slots of 8 input rows; the loop's buffers

//------------------------------------------------------------
//Func : mvr_launch
//  in: OP template; p; st
// out: status
//------------------------------------------------------------
template <int OP> qml_tensor_status_t mvr_launch(const qml_tensor_mv_t & p, cudaStream_t st)
{
    static const bool set = cudaFuncSetAttribute(mvr_k<OP>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) == cudaSuccess;
    if (!set)
        return QML_TENSOR_E_CUDA;
    const uint32_t no = is_gated(OP) ? k_rows / 2 : k_rows;
    mvr_k<OP><<<p.n_out / no, k_warps * 32, k_smem, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
}   // namespace

//------------------------------------------------------------
//Func : sm89_mvq_rows_supported
//  in: p — a matvec call
// out: 1 when sm89_mvq_rows takes it: compute capability 8.9 / 8.6, Q4_K weights (16-byte aligned rows), int8 inputs
//      (xq, xd, xs; no norm), 8 .. 16 input rows, op STORE / ADD / SWIGLU / GEGLU / SITUGLU, fp32 out, output rows a multiple
//      of 32 (gated: 16), K of 256
//------------------------------------------------------------
extern "C" int sm89_mvq_rows_supported(const qml_tensor_mv_t * p)
{
    static const bool cc = [] {
        int dev = 0, major = 0, minor = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && (minor == 9 || minor == 6);
    }();
    if (!cc || !p || p->w_type != QML_TENSOR_T_Q4_K || !p->w || !p->xq || !p->xd || !p->xs || p->norm_w || !p->out || p->S < k_min_s || p->S > k_ns ||
        p->out_type != QML_TENSOR_T_F32 || !p->K || p->K % k_step_v || p->nb1 % 16 || QML_PTR_CAST(uintptr_t, p->w) % 16 || QML_PTR_CAST(uintptr_t, p->xq) % 16 ||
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
