// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_matvec.cu — weight times a few rows for decode steps:
//   qml_tensor_matvec     out[s][r] (=, +=) W[r] . x[s] on the GGUF blocks as loaded (no conversion pass), fp32 activations
//   qml_tensor_embed_rows the embedding rows of token ids, decoded to fp32
// Optionally the RMS norm of the input rows (norm_w): each block sums x^2 over the slices it reads and scales its sums
// at the end, so no separate norm pass. A block of 4 warps computes 1, 2 or 4 output rows. Thread t takes the 8-value slices t, t + 128, ... of K (slice8: the
// integer codes and the slice's scale; the scale is applied once per slice), reads the slice of every input row once and multiplies it with each of the block's rows, keeping
// one fp32 sum per (row, input row); a butterfly per warp, then the 4 warp sums in warp order. Which lane adds which values, and in which order, depends only on K: a sequence's bits do not
// depend on the other sequences of the step (batch invariance), and the same input gives the same bits.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_e8fp4.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_act.cuh"
#include "tensor/qml_tensor_decode.cuh"
#include "tensor/qml_tensor_reduce.cuh"

#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace
{
constexpr int k_warps = 4;      // warps per block: they split K of the block's rows
constexpr int k_threads = 32 * k_warps;
constexpr uint32_t k_mv_ahead = 4;   // matvec_k, one input and one weight row a block: weight slices a thread loads ahead
// the read-ahead pays only on large BF16 weights: B200, one input row, best of two runs, the same bits — K >= 4096 with
// n_out >= 8192 and n_out * K >= 2^26 values 6-8% faster (8192 x 8192 34.16 -> 31.60 us, 262144 x 8192 938 -> 863), smaller
// ones up to 9% slower (8192 x 4096 15.12 -> 16.20, 4096 x 8192 14.64 -> 15.36); below K 4096 the loop never runs and the larger
// kernel alone cost up to 11% (262144 x 2048 319.7 -> 355.6: Qwen4 decode 4.44 -> 4.54 ms/token); quantized weights unmeasured
constexpr uint32_t k_mv_ahead_k = 4096, k_mv_ahead_rows = 8192;
constexpr uint64_t k_mv_ahead_values = 1ull << 26;
constexpr int k_chunk = 8;      // input rows per launch (registers: their values of a thread's 8-value slice)
constexpr uint32_t k_stage_values = 2048;   // values of a row an int8-input warp stages at a time when the row is long (two buffers)

//------------------------------------------------------------
//Func : act_of
//the gate's activation of a gated op (qml_tensor_act.cuh: the element-wise pass's definitions, the same bits)
//  in: OP — QML_TENSOR_MV_SWIGLU or GEGLU; a — the gate row's value
// out: silu(a) or gelu(a)
//------------------------------------------------------------
template <int OP> __device__ __forceinline__ float act_of(float a)
{
    return OP == QML_TENSOR_MV_GEGLU ? gelu_of(a) : silu_of(a);
}

//------------------------------------------------------------
//Func : glu_of
//a gated op's output from its gate and up sums: act(g) * u, or SiTU-GLU situ(g) * soft_cap(u) (QML_TENSOR_MV_SITUGLU)
//  in: OP; g, u — the sums; beta, vbeta — the call's act_beta / act_value_beta
// out: the value
//------------------------------------------------------------
template <int OP> __device__ __forceinline__ float glu_of(float g, float u, float beta, float vbeta)
{
    if constexpr (OP == QML_TENSOR_MV_SITUGLU)
        return __fmul_rn(situ_of(g, beta), soft_cap_of(u, vbeta));
    else
        return __fmul_rn(act_of<OP>(g), u);
}

//------------------------------------------------------------
//Func : matvec_k
//R output rows per block, NS input rows (ns of them live). Thread t takes the 8-value slices t, t + 128, ... of K: it
//reads the slice of every input row once and multiplies it with the slice of each of the block's rows, keeping one fp32
//sum per (row, input row); then a butterfly per warp and the 4 warp sums added in warp order. The values a thread adds
//and every order depend on K alone, not on R, NS or the other input rows.
//AH: the read-ahead of one input and one weight row (mv_ahead)
//  in: p — call (by value); s0 — first input row of this launch; ns — input rows of this launch (<= NS)
// out: none
//------------------------------------------------------------
template <int T, int NS, int OP, int R, bool AH = false>
__global__ void __launch_bounds__(k_threads) matvec_k(qml_tensor_mv_t p, uint32_t s0, uint32_t ns)
{
    // more than k_chunk input rows: block row y takes chunk y (s0 the call's first row: the same work as one launch a chunk)
    if (gridDim.y > 1)
    {
        s0 += blockIdx.y * k_chunk;
        ns = min(QML_CAST(uint32_t, k_chunk), p.S - s0);
    }
    constexpr bool two = is_gated(OP);
    constexpr int NW = two ? 2 : 1;                   // weights per row
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    {
        // the block's weight rows into L2 while the previous kernel runs
        const uint32_t r0 = blockIdx.x * R, nr = p.n_out > r0 && blockIdx.x < QML_TENSOR_PREFETCH_BLOCKS ? min(QML_CAST(uint32_t, R), p.n_out - r0) : 0;
        const uint64_t rb = QML_CAST(uint64_t, p.K / bv) * bb;
        for (uint32_t r = 0; r < nr; r++)
        {
            qml_tensor_prefetch_l2(QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, r0 + r) * p.nb1, rb, threadIdx.x, k_threads);
            if (two)
                qml_tensor_prefetch_l2(QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, r0 + r) * p.nb1, rb, threadIdx.x, k_threads);
        }
    }
    qml_tensor_griddep_wait();
    constexpr bool with_min = T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K;
    __shared__ float part[k_warps][R][NW][NS], part_ss[k_warps][NS];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const bool norm = p.norm_w != nullptr;
    float ss[NS];                                     // RMS norm: the input rows' sums of squares
#pragma unroll
    for (int s = 0; s < NS; s++)
        ss[s] = 0.0f;
    const uint32_t row0 = blockIdx.x * R;
    const float * x = p.x + QML_CAST(uint64_t, s0) * p.x_rs;
    float acc[R][NW][NS];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int w = 0; w < NW; w++)
#pragma unroll
            for (int s = 0; s < NS; s++)
                acc[r][w][s] = 0.0f;
    const uint32_t n8 = p.K / 8;
    // one input row and one weight row a block (decode steps of one sequence): the thread's next k_mv_ahead weight slices
    // loaded before their sums (the loads in flight together instead of one at a time), the same sums in the same order
    constexpr uint32_t U = AH && NS == 1 && R == 1 && !two ? k_mv_ahead : 1;
    uint32_t j_from = QML_CAST(uint32_t, tid);
    if constexpr (U > 1)
    {
        const uint8_t * wr = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, row0 < p.n_out ? row0 : p.n_out - 1) * p.nb1;
        for (; j_from + (U - 1) * k_threads < n8; j_from += U * k_threads)
        {
            float qa[U][8], da[U], ma[U];
#pragma unroll
            for (uint32_t u = 0; u < U; u++)
            {
                const uint32_t k0 = (j_from + u * k_threads) * 8;
                slice8<T>(wr + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv, qa[u], da[u], ma[u]);
            }
#pragma unroll
            for (uint32_t u = 0; u < U; u++)
            {
                const uint32_t k0 = (j_from + u * k_threads) * 8;
                float xv[8], xsum = 0.0f;
                if (ns > 0)
                {
                    const float4 a = __ldg(QML_PTR_CAST(const float4 *, x + k0));
                    const float4 b = __ldg(QML_PTR_CAST(const float4 *, x + k0) + 1);
                    xv[0] = a.x, xv[1] = a.y, xv[2] = a.z, xv[3] = a.w, xv[4] = b.x, xv[5] = b.y, xv[6] = b.z, xv[7] = b.w;
                }
                else
                {
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        xv[i] = 0.0f;
                }
                if (norm)
                {
                    const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0) + 1);
                    const float g[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
#pragma unroll
                    for (int i = 0; i < 8; i++)
                    {
                        ss[0] = __fmaf_rn(xv[i], xv[i], ss[0]);
                        xv[i] = __fmul_rn(xv[i], g[i]);
                    }
                }
                if constexpr (with_min)
                {
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        xsum = __fadd_rn(xsum, xv[i]);
                }
                float t = __fmul_rn(qa[u][0], xv[0]);
#pragma unroll
                for (int i = 1; i < 8; i++)
                    t = __fmaf_rn(qa[u][i], xv[i], t);
                float av = __fmaf_rn(da[u], t, acc[0][0][0]);
                if constexpr (with_min)
                    av = __fmaf_rn(-ma[u], xsum, av);
                acc[0][0][0] = av;
            }
        }
    }
    for (uint32_t j = j_from; j < n8; j += k_threads)
    {
        const uint32_t k0 = j * 8, blk = k0 / bv, p0 = k0 % bv;
        float xv[NS][8], xsum[NS];
#pragma unroll
        for (int s = 0; s < NS; s++)
        {
            if (s < QML_CAST(int, ns))
            {
                const float4 a = __ldg(QML_PTR_CAST(const float4 *, x + QML_CAST(uint64_t, s) * p.x_rs + k0));
                const float4 b = __ldg(QML_PTR_CAST(const float4 *, x + QML_CAST(uint64_t, s) * p.x_rs + k0) + 1);
                xv[s][0] = a.x, xv[s][1] = a.y, xv[s][2] = a.z, xv[s][3] = a.w;
                xv[s][4] = b.x, xv[s][5] = b.y, xv[s][6] = b.z, xv[s][7] = b.w;
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 8; i++)
                    xv[s][i] = 0.0f;
            }
            if (norm)
            {
                // the norm's scale goes on the sums at the end: here x * g and the sum of x^2
                const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0) + 1);
                const float g[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
#pragma unroll
                for (int i = 0; i < 8; i++)
                {
                    ss[s] = __fmaf_rn(xv[s][i], xv[s][i], ss[s]);
                    xv[s][i] = __fmul_rn(xv[s][i], g[i]);
                }
            }
            xsum[s] = 0.0f;
            if constexpr (with_min)   // the slice's input sum, for the offset of Q4_K / Q5_K
            {
#pragma unroll
                for (int i = 0; i < 8; i++)
                    xsum[s] = __fadd_rn(xsum[s], xv[s][i]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++)
        {
            const uint32_t row = row0 + r < p.n_out ? row0 + r : p.n_out - 1;   // a row past the end repeats the last (not written)
#pragma unroll
            for (int w = 0; w < NW; w++)
            {
                // the slice is d * q_i - m: acc += d * (sum q_i x_i) - m * (sum x_i)
                float q[8], d, m;
                slice8<T>(QML_PTR_CAST(const uint8_t *, w ? p.w2 : p.w) + QML_CAST(uint64_t, row) * p.nb1 + QML_CAST(uint64_t, blk) * bb, p0, q, d, m);
#pragma unroll
                for (int s = 0; s < NS; s++)
                {
                    float t = __fmul_rn(q[0], xv[s][0]);
#pragma unroll
                    for (int i = 1; i < 8; i++)
                        t = __fmaf_rn(q[i], xv[s][i], t);
                    float a = __fmaf_rn(d, t, acc[r][w][s]);
                    if constexpr (with_min)
                        a = __fmaf_rn(-m, xsum[s], a);
                    acc[r][w][s] = a;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int w = 0; w < NW; w++)
#pragma unroll
            for (int s = 0; s < NS; s++)
            {
                const float v = warp_sum(acc[r][w][s]);
                if (lane == 0)
                    part[wi][r][w][s] = v;
            }
    if (norm)
    {
#pragma unroll
        for (int s = 0; s < NS; s++)
        {
            const float v = warp_sum(ss[s]);
            if (lane == 0)
                part_ss[wi][s] = v;
        }
    }
    __syncthreads();
    if (tid >= R * NS)
        return;
    const int r = tid / NS, s = tid % NS;
    const uint32_t row = row0 + r;
    if (row >= p.n_out || s >= QML_CAST(int, ns))
        return;
    float o = part[0][r][0][s];
#pragma unroll
    for (int q = 1; q < k_warps; q++)
        o = __fadd_rn(o, part[q][r][0][s]);
    float sc = 1.0f;
    if (norm)
    {
        // x * rsqrt(mean(x^2) + eps), as ggml_rms_norm
        float t = part_ss[0][s];
#pragma unroll
        for (int q = 1; q < k_warps; q++)
            t = __fadd_rn(t, part_ss[q][s]);
        sc = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p.K)), p.norm_eps));
        o = __fmul_rn(o, sc);
    }
    if constexpr (two)
    {
        float u = part[0][r][NW - 1][s];
#pragma unroll
        for (int q = 1; q < k_warps; q++)
            u = __fadd_rn(u, part[q][r][NW - 1][s]);
        u = __fmul_rn(u, sc);
        // gated: act(gate) * up (SiLU as ggml_swiglu, GELU as ggml_geglu)
        o = glu_of<OP>(o, u, p.act_beta, p.act_value_beta);
    }
    else if (p.bias)
        o = __fadd_rn(o, p.bias[row]);
    float * d = p.out + QML_CAST(uint64_t, s0 + s) * p.out_rs + row;
    *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
}

//------------------------------------------------------------
//Func : h8_f
//8 F16 / BF16 values of a 16-byte load as fp32 (decode8's conversion: the same values)
//  in: T; q — the 16 bytes; v (out)
// out: none
//------------------------------------------------------------
template <int T> __device__ __forceinline__ void h8_f(const uint4 & q, float * v)
{
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const unsigned short h = QML_CAST(unsigned short, w[i / 2] >> (16 * (i & 1)));
        if constexpr (T == QML_TENSOR_T_F16)
        {
            __half_raw r;
            r.x = h;
            v[i] = __half2float(__half(r));
        }
        else
        {
            __nv_bfloat16_raw r;
            r.x = h;
            v[i] = __bfloat162float(__nv_bfloat16(r));
        }
    }
}

//------------------------------------------------------------
//Func : matvec_xr_k
//one input row's matvec_k (R 1, NS 1, not gated) for F16 / BF16 weights of K = 1,024 KS values a row, with the input held
//in registers: a block of the same 4 warps takes the rows blockIdx.x, + gridDim.x, ...; thread t reads its slices t,
//t + 128, ... of the input (normed by norm_w: the same x * g and sum of squares) once, then for each row only the weight
//slices, the next row's loaded before this row's sums are reduced. Per row the same products, sums, butterfly and warp
//order as matvec_k (the same bits); the input no longer read again for every row (matvec_k: 32 KB of fp32 input per 16 KB
//row of 8,192 BF16 values). The first row's weights are loaded before the wait for the kernel before (weights only)
//  in: p — call (S 1); KS — K / 1024
// out: none
//------------------------------------------------------------
template <int T, int OP, uint32_t KS> __global__ void __launch_bounds__(k_threads) matvec_xr_k(qml_tensor_mv_t p)
{
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    uint4 wc[KS], wn[KS];
    uint32_t row = blockIdx.x;
    const auto load = [&](uint32_t r, uint4 * dst) {
        const uint4 * wr = QML_PTR_CAST(const uint4 *, QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, r) * p.nb1);
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            dst[k] = __ldg(wr + tid + k * k_threads);
    };
    if (row < p.n_out)
        load(row, wc);
    qml_tensor_griddep_wait();
    __shared__ float part[2][k_warps], part_ss[k_warps];
    const bool norm = p.norm_w != nullptr;
    float xv[KS][8], ss = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < KS; k++)
    {
        const uint32_t k0 = (tid + k * k_threads) * 8;
        const float4 a = __ldg(QML_PTR_CAST(const float4 *, p.x + k0)), b = __ldg(QML_PTR_CAST(const float4 *, p.x + k0) + 1);
        xv[k][0] = a.x, xv[k][1] = a.y, xv[k][2] = a.z, xv[k][3] = a.w, xv[k][4] = b.x, xv[k][5] = b.y, xv[k][6] = b.z, xv[k][7] = b.w;
        if (norm)
        {
            const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0) + 1);
            const float g[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                ss = __fmaf_rn(xv[k][i], xv[k][i], ss);
                xv[k][i] = __fmul_rn(xv[k][i], g[i]);
            }
        }
    }
    float sc = 1.0f;
    if (norm)
    {
        const float v = warp_sum(ss);
        if (lane == 0)
            part_ss[wi] = v;
        __syncthreads();
        // x * rsqrt(mean(x^2) + eps), as ggml_rms_norm (matvec_k's order)
        float t = part_ss[0];
#pragma unroll
        for (int q = 1; q < k_warps; q++)
            t = __fadd_rn(t, part_ss[q]);
        sc = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p.K)), p.norm_eps));
    }
    for (uint32_t buf = 0; row < p.n_out; row += gridDim.x, buf ^= 1u)
    {
        if (row + gridDim.x < p.n_out)
            load(row + gridDim.x, wn);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
        {
            float q[8];
            h8_f<T>(wc[k], q);
            float t = __fmul_rn(q[0], xv[k][0]);
#pragma unroll
            for (int i = 1; i < 8; i++)
                t = __fmaf_rn(q[i], xv[k][i], t);
            acc = __fmaf_rn(1.0f, t, acc);
        }
        const float v = warp_sum(acc);
        if (lane == 0)
            part[buf][wi] = v;
        __syncthreads();                                               // part[buf] of this row (the row two back read already)
        if (tid == 0)
        {
            float o = part[buf][0];
#pragma unroll
            for (int q = 1; q < k_warps; q++)
                o = __fadd_rn(o, part[buf][q]);
            if (norm)
                o = __fmul_rn(o, sc);
            if (p.bias)
                o = __fadd_rn(o, p.bias[row]);
            if constexpr (OP == QML_TENSOR_MV_RELU2)
                o = __fmul_rn(o, fmaxf(o, 0.0f));                      // the element-wise MUL of the value and its ReLU
            float * d = p.out + row;
            *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
        }
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            wc[k] = wn[k];
    }
}

//------------------------------------------------------------
//Type : xr_parts_t — up to three one-row calls on the same input row (qml_tensor_matvec3): the parts' rows one after another
//------------------------------------------------------------
struct xr_parts_t
{
    qml_tensor_mv_t p[3];
    uint32_t        end[3];   // the end of part j's rows in the launch's row order
    uint32_t        n;
};

//------------------------------------------------------------
//Func : matvec_xr3_k
//matvec_xr_k over the rows of up to three weights with the same input row, K and norm (Q, K and V of an attention layer):
//row r of the launch is row r - end[j - 1] of part j. Per row the same loads, products, sums, butterfly, warp order, norm
//scale and bias as matvec_xr_k of that part alone (the same bits); one launch, so the small parts (K, V: 1,024 rows, B200
//6.5-6.8 us a call alone) run with the large one
//  in: c — parts (S 1, op STORE); KS — K / 1024
// out: none
//------------------------------------------------------------
template <int T, uint32_t KS> __global__ void __launch_bounds__(k_threads) matvec_xr3_k(xr_parts_t c)
{
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const uint32_t n_out = c.end[c.n - 1], e0 = c.end[0], e1 = c.end[1];
    // the parts' weights as one row order: part j's row r - end[j - 1] at w_j + (r - end[j - 1]) nb1 (one row stride, xr3_launch),
    // its base taken once here (a part picked from the parameters for every row: B200 8192 x 8192 23.9 -> 29.7 us)
    const uint64_t nb1 = c.p[0].nb1;
    const uint8_t * w0 = QML_PTR_CAST(const uint8_t *, c.p[0].w), * w1 = QML_PTR_CAST(const uint8_t *, c.p[1].w) - QML_CAST(uint64_t, e0) * nb1,
                  * w2 = QML_PTR_CAST(const uint8_t *, c.p[2].w) - QML_CAST(uint64_t, e1) * nb1;
    // outputs and biases the same way (indexed by the launch's row)
    float * o0 = c.p[0].out, * o1 = c.p[1].out - e0, * o2 = c.p[2].out - e1;
    const float * b0 = c.p[0].bias, * b1 = c.p[1].bias ? c.p[1].bias - e0 : nullptr, * b2 = c.p[2].bias ? c.p[2].bias - e1 : nullptr;
    uint4 wc[KS], wn[KS];
    uint32_t row = blockIdx.x;
    const auto part_of = [&](uint32_t r) { return r < e0 ? 0u : r < e1 ? 1u : 2u; };
    const auto load = [&](uint32_t r, uint4 * dst) {
        const uint8_t * base = r < e0 ? w0 : r < e1 ? w1 : w2;
        const uint4 * wr = QML_PTR_CAST(const uint4 *, base + QML_CAST(uint64_t, r) * nb1);
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            dst[k] = __ldg(wr + tid + k * k_threads);
    };
    if (row < n_out)
        load(row, wc);
    qml_tensor_griddep_wait();
    __shared__ float part[2][k_warps], part_ss[k_warps];
    const qml_tensor_mv_t & p0 = c.p[0];
    const bool norm = p0.norm_w != nullptr;
    float xv[KS][8], ss = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < KS; k++)
    {
        const uint32_t k0 = (tid + k * k_threads) * 8;
        const float4 a = __ldg(QML_PTR_CAST(const float4 *, p0.x + k0)), b = __ldg(QML_PTR_CAST(const float4 *, p0.x + k0) + 1);
        xv[k][0] = a.x, xv[k][1] = a.y, xv[k][2] = a.z, xv[k][3] = a.w, xv[k][4] = b.x, xv[k][5] = b.y, xv[k][6] = b.z, xv[k][7] = b.w;
        if (norm)
        {
            const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p0.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p0.norm_w + k0) + 1);
            const float g[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                ss = __fmaf_rn(xv[k][i], xv[k][i], ss);
                xv[k][i] = __fmul_rn(xv[k][i], g[i]);
            }
        }
    }
    float sc = 1.0f;
    if (norm)
    {
        const float v = warp_sum(ss);
        if (lane == 0)
            part_ss[wi] = v;
        __syncthreads();
        float t = part_ss[0];
#pragma unroll
        for (int q = 1; q < k_warps; q++)
            t = __fadd_rn(t, part_ss[q]);
        sc = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p0.K)), p0.norm_eps));
    }
    for (uint32_t buf = 0; row < n_out; row += gridDim.x, buf ^= 1u)
    {
        if (row + gridDim.x < n_out)
            load(row + gridDim.x, wn);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
        {
            float q[8];
            h8_f<T>(wc[k], q);
            float t = __fmul_rn(q[0], xv[k][0]);
#pragma unroll
            for (int i = 1; i < 8; i++)
                t = __fmaf_rn(q[i], xv[k][i], t);
            acc = __fmaf_rn(1.0f, t, acc);
        }
        const float v = warp_sum(acc);
        if (lane == 0)
            part[buf][wi] = v;
        __syncthreads();                                               // part[buf] of this row (the row two back read already)
        if (tid == 0)
        {
            const uint32_t j = part_of(row);
            float o = part[buf][0];
#pragma unroll
            for (int q = 1; q < k_warps; q++)
                o = __fadd_rn(o, part[buf][q]);
            if (norm)
                o = __fmul_rn(o, sc);
            const float * bias = j == 0 ? b0 : j == 1 ? b1 : b2;
            if (bias)
                o = __fadd_rn(o, bias[row]);
            (j == 0 ? o0 : j == 1 ? o1 : o2)[row] = o;
        }
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            wc[k] = wn[k];
    }
}

//------------------------------------------------------------
//Func : xr_blocks
//matvec_xr_k's grid for a device: the blocks of KS that fit on all its SMs at once (rows past them loop); only on compute
//capability 10 (B200, where it was measured: one input row, the same bits, 8192 x 8192 BF16 32.0 -> 23.2 us, with the norm
//42.7 -> 23.8, 1024 x 8192 5.8 -> 4.1, 262144 x 8192 862 -> 641, 512 x 4096 equal; other devices unmeasured)
//  in: T, OP, KS
// out: blocks (0: the kernel does not run here)
//------------------------------------------------------------
template <int T, int OP, uint32_t KS> uint32_t xr_blocks()
{
    return qml_tensor_per_device<uint32_t>([] {
        int dev = 0, sms = 0, per = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, matvec_xr_k<T, OP, KS>, k_threads, 0) != cudaSuccess)
        {
            cudaGetLastError();
            return 0u;
        }
        if (major != 10)
            return 0u;
        return QML_CAST(uint32_t, sms * per);
    });
}

//------------------------------------------------------------
//Func : xr_launch
//one input row by matvec_xr_k when it takes the call: F16 / BF16, K 4,096 or 8,192, ungated (store or add), the input,
//weights and rows 16-byte aligned, the output's row stride irrelevant (one row)
//  in: p; s0, ns — the launch's input rows; st
// out: true when launched
//------------------------------------------------------------
template <int T, int OP> bool xr_launch(const qml_tensor_mv_t & p, uint32_t s0, uint32_t ns, cudaStream_t st)
{
    if constexpr ((T != QML_TENSOR_T_BF16 && T != QML_TENSOR_T_F16) || is_gated(OP))
        return false;
    else
    {
        const auto a16 = [](uint64_t v) { return v % 16 == 0; };
        if (ns != 1 || s0 != 0 || p.S != 1 || (p.K != 4096 && p.K != 8192) || !a16(QML_PTR_CAST(uintptr_t, p.w)) || !a16(p.nb1) ||
            !a16(QML_PTR_CAST(uintptr_t, p.x)) || (p.norm_w && !a16(QML_PTR_CAST(uintptr_t, p.norm_w))))
            return false;
        const uint32_t b = p.K == 8192 ? xr_blocks<T, OP, 8>() : xr_blocks<T, OP, 4>();
        if (!b)
            return false;
        const dim3 g(std::min(b, p.n_out));
        if (p.K == 8192)
            qml_tensor_launch(matvec_xr_k<T, OP, 8>, g, dim3(k_threads), 0, st, p);
        else
            qml_tensor_launch(matvec_xr_k<T, OP, 4>, g, dim3(k_threads), 0, st, p);
        return true;
    }
}

//------------------------------------------------------------
//Func : xr3_blocks
//matvec_xr3_k's grid for a device, as xr_blocks: the blocks that fit on all its SMs at once; only on compute capability 10
//  in: T, KS
// out: blocks (0: the kernel does not run here)
//------------------------------------------------------------
template <int T, uint32_t KS> uint32_t xr3_blocks()
{
    return qml_tensor_per_device<uint32_t>([] {
        int dev = 0, sms = 0, per = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, matvec_xr3_k<T, KS>, k_threads, 0) != cudaSuccess)
        {
            cudaGetLastError();
            return 0u;
        }
        return major == 10 ? QML_CAST(uint32_t, sms * per) : 0u;
    });
}

//------------------------------------------------------------
//Func : xr3_launch
//up to three one-row calls by one matvec_xr3_k launch when matvec_xr_k would take each of them alone (xr_launch's conditions)
//and they share the input row, its norm, K and the weight type (op STORE)
//  in: parts; n; st
// out: true when launched
//------------------------------------------------------------
template <int T> bool xr3_launch(const qml_tensor_mv_t * parts, uint32_t n, cudaStream_t st)
{
    const auto a16 = [](uint64_t v) { return v % 16 == 0; };
    xr_parts_t c{};
    c.n = n;
    c.p[1].w = c.p[2].w = parts[0].w, c.p[1].out = c.p[2].out = parts[0].out;   // parts past n: never read (end[] past the rows)
    c.end[1] = c.end[2] = ~0u;
    for (uint32_t j = 0; j < n; j++)
    {
        const qml_tensor_mv_t & p = parts[j];
        if (!p.w || !p.x || !p.out || !p.n_out || p.xq || p.w2 || p.w_type != T || p.op != QML_TENSOR_MV_STORE || p.S != 1 || p.out_type != QML_TENSOR_T_F32 ||
            (p.mma_min_s && p.S >= p.mma_min_s) || (p.K != 4096 && p.K != 8192) || p.K != parts[0].K || p.x != parts[0].x || p.norm_w != parts[0].norm_w ||
            (p.norm_w && p.norm_eps != parts[0].norm_eps) || !a16(QML_PTR_CAST(uintptr_t, p.w)) || !a16(p.nb1) || !a16(QML_PTR_CAST(uintptr_t, p.x)) ||
            (p.norm_w && !a16(QML_PTR_CAST(uintptr_t, p.norm_w))) || p.nb1 != parts[0].nb1)
            return false;
        c.p[j] = p;
        c.end[j] = (j ? c.end[j - 1] : 0u) + p.n_out;
    }
    const uint32_t b = parts[0].K == 8192 ? xr3_blocks<T, 8>() : xr3_blocks<T, 4>();
    if (!b)
        return false;
    const dim3 g(std::min(b, c.end[n - 1]));
    if (parts[0].K == 8192)
        qml_tensor_launch(matvec_xr3_k<T, 8>, g, dim3(k_threads), 0, st, c);
    else
        qml_tensor_launch(matvec_xr3_k<T, 4>, g, dim3(k_threads), 0, st, c);
    return true;
}

//------------------------------------------------------------
//Func : matvec_q8r_k
//up to NS fp32 input rows times QML_TENSOR_T_Q8_0R rows (a row's K int8 values, then its K / 32 f16 scales) of up to three
//weights with the same input rows, K and norm (matvec_xr3_k's parts; one weight: n 1), by dp4a: thread t takes the 16-value
//slices t, t + 256, ... of the weight rows and of every input row; each input row (times norm_w when given; the norm's scale
//after the sums) as int8 codes per 32 values in registers (d = max |x| / 127, codes round(x / d), qml_tensor_quant_rows'
//codes); k_q8r_rows weight rows a step, the next step's loaded ahead; a warp's sums of the step's rows and input rows by one
//tree (warp_sums). A row's products and sums depend on neither the other
//input rows nor the launch (batch invariance). Not the bits of the BF16 weights' kernels: the weights' and the inputs' codes
//(B200, one input row, against matvec_xr_k on the BF16 weights the codes came from: 8192 x 8192 23.8 -> 15.7 us, 16384 x
//8192 43.4 -> 26.2, 262144 x 8192 642 -> 330; output difference 7.5e-3 of the output's rms)
//  in: c — parts (S, x, x_rs, K, norm of part 0; op of part 0: STORE, ADD or RELU2 with one part); s0, ns — input rows s0 ..
//      s0 + ns - 1 (ns <= NS); OP; KS — K / 4096 rounded up (a slice past K / 16 reads nothing and adds 0: K a multiple of 32
//      other than 4,096 or 8,192, Mistral 5's 1,536 / 2,560 / 7,168); NS
// out: none
//------------------------------------------------------------
constexpr int k_q8r_threads = 256, k_q8r_rows = 2;
// KS up to 6 (H200, 22,528 x 5,632, against the generic Q8_0 kernel at 1 / 2 / 4 rows: 73 / 92 / 130 -> 36 / 40 / 48 us)
constexpr uint32_t k_q8r_max_k = 24576;
template <int OP, uint32_t KS, uint32_t NS> __global__ void __launch_bounds__(k_q8r_threads) matvec_q8r_k(xr_parts_t c, uint32_t s0, uint32_t ns)
{
    constexpr int NT = k_q8r_threads, NW = NT / 32, RP = k_q8r_rows;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const uint32_t n_out = c.end[c.n - 1], e0 = c.end[0], e1 = c.end[1];
    const qml_tensor_mv_t & p0 = c.p[0];
    const uint64_t nb1 = p0.nb1;
    const uint32_t n_sl = p0.K / 16;                                   // 16-value slices of a row
    const uint8_t * w0 = QML_PTR_CAST(const uint8_t *, c.p[0].w), * w1 = QML_PTR_CAST(const uint8_t *, c.p[1].w) - QML_CAST(uint64_t, e0) * nb1,
                  * w2 = QML_PTR_CAST(const uint8_t *, c.p[2].w) - QML_CAST(uint64_t, e1) * nb1;
    uint4 wc[RP][KS], wn[RP][KS];
    unsigned short dc[RP][KS], dn[RP][KS];
    const auto load = [&](uint32_t r0, uint4 (*dst)[KS], unsigned short (*dd)[KS]) {
#pragma unroll
        for (int r = 0; r < RP; r++)
        {
            const uint32_t row = min(r0 + r, n_out - 1);
            const uint8_t * b = (row < e0 ? w0 : row < e1 ? w1 : w2) + QML_CAST(uint64_t, row) * nb1;
            const uint4 * wr = QML_PTR_CAST(const uint4 *, b);
            const unsigned short * ds = QML_PTR_CAST(const unsigned short *, b + p0.K);
#pragma unroll
            for (uint32_t k = 0; k < KS; k++)
            {
                const bool in = tid + k * NT < n_sl;
                dst[r][k] = in ? __ldg(wr + tid + k * NT) : make_uint4(0u, 0u, 0u, 0u);
                dd[r][k] = in ? __ldg(ds + ((tid + k * NT) >> 1)) : static_cast<unsigned short>(0);
            }
        }
    };
    uint32_t r0 = blockIdx.x * RP;
    if (r0 < n_out)
        load(r0, wc, dc);
    qml_tensor_griddep_wait();
    __shared__ float part[2][NW][RP][NS], part_ss[NW][NS];
    const bool norm = p0.norm_w != nullptr;
    int xi[NS][KS][4];
    float xd[NS][KS], sc[NS];
#pragma unroll
    for (uint32_t s = 0; s < NS; s++)
    {
        float ss = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
        {
            const uint32_t k0 = (tid + k * NT) * 16;
            const bool in = tid + k * NT < n_sl;
            float v[16], am = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const float4 a = s < ns && in ? __ldg(QML_PTR_CAST(const float4 *, p0.x + QML_CAST(uint64_t, s0 + s) * p0.x_rs + k0) + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float av[4] = { a.x, a.y, a.z, a.w };
                float gv[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                if (norm && in)
                {
                    const float4 g = __ldg(QML_PTR_CAST(const float4 *, p0.norm_w + k0) + j);
                    gv[0] = g.x, gv[1] = g.y, gv[2] = g.z, gv[3] = g.w;
                }
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    ss = __fmaf_rn(av[i], av[i], ss);
                    v[j * 4 + i] = norm ? __fmul_rn(av[i], gv[i]) : av[i];
                    am = fmaxf(am, fabsf(v[j * 4 + i]));
                }
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));       // the 32-value group: this slice and its neighbour's
            xd[s][k] = __fdiv_rn(am, 127.0f);
            const float id = am > 0.0f ? __fdiv_rn(127.0f, am) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++)
            {
                uint32_t u = 0;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    u |= (QML_CAST(uint32_t, __float2int_rn(__fmul_rn(v[j * 4 + i], id))) & 0xFFu) << (8 * i);
                xi[s][k][j] = QML_CAST(int, u);
            }
        }
        if (norm)
        {
            const float t = warp_sum(ss);
            if (lane == 0)
                part_ss[wi][s] = t;
        }
    }
    if (norm)
    {
        __syncthreads();
#pragma unroll
        for (uint32_t s = 0; s < NS; s++)
        {
            float t = part_ss[0][s];
#pragma unroll
            for (int q = 1; q < NW; q++)
                t = __fadd_rn(t, part_ss[q][s]);
            sc[s] = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p0.K)), p0.norm_eps));
        }
    }
    float * o0 = c.p[0].out, * o1 = c.p[1].out - e0, * o2 = c.p[2].out - e1;
    const float * b0 = c.p[0].bias, * b1 = c.p[1].bias ? c.p[1].bias - e0 : nullptr, * b2 = c.p[2].bias ? c.p[2].bias - e1 : nullptr;
    const uint64_t ors = p0.out_rs;
    for (uint32_t buf = 0; r0 < n_out; r0 += gridDim.x * RP, buf ^= 1u)
    {
        if (r0 + gridDim.x * RP < n_out)
            load(r0 + gridDim.x * RP, wn, dn);
        float acc[RP * NS];                                            // (NS 1: not used)
#pragma unroll
        for (int r = 0; r < RP; r++)
        {
            float dw[KS];
#pragma unroll
            for (uint32_t k = 0; k < KS; k++)
            {
                __half_raw h;
                h.x = dc[r][k];
                dw[k] = __half2float(__half(h));
            }
#pragma unroll
            for (uint32_t s = 0; s < NS; s++)
            {
                float a = 0.0f;
#pragma unroll
                for (uint32_t k = 0; k < KS; k++)
                {
                    int t = __dp4a(QML_CAST(int, wc[r][k].x), xi[s][k][0], 0);
                    t = __dp4a(QML_CAST(int, wc[r][k].y), xi[s][k][1], t);
                    t = __dp4a(QML_CAST(int, wc[r][k].z), xi[s][k][2], t);
                    t = __dp4a(QML_CAST(int, wc[r][k].w), xi[s][k][3], t);
                    a = __fmaf_rn(__fmul_rn(dw[k], xd[s][k]), QML_CAST(float, t), a);
                }
                if constexpr (NS == 1)                                 // two values: a tree each (one tree was 0.2 us slower)
                {
                    const float v = warp_sum(a);
                    if (lane == 0)
                        part[buf][wi][r][s] = v;
                }
                else
                    acc[r * NS + s] = a;
            }
        }
        if constexpr (NS > 1)
        {
            const float v = warp_sums(acc);
            if (lane % (32 / (RP * QML_CAST(int, NS))) == 0)
            {
                const int i = lane / (32 / (RP * QML_CAST(int, NS)));
                part[buf][wi][i / QML_CAST(int, NS)][i % QML_CAST(int, NS)] = v;
            }
        }
        __syncthreads();                                               // part[buf] of this step (the step two back read already)
        if (tid < RP * QML_CAST(int, NS))
        {
            const uint32_t r = QML_CAST(uint32_t, tid) / NS, s = QML_CAST(uint32_t, tid) % NS, row = r0 + r;
            if (row < n_out && s < ns)
            {
                float o = part[buf][0][r][s];
#pragma unroll
                for (int q = 1; q < NW; q++)
                    o = __fadd_rn(o, part[buf][q][r][s]);
                if (norm)
                {
                    float f = sc[0];
#pragma unroll
                    for (uint32_t i = 1; i < NS; i++)
                        f = s == i ? sc[i] : f;
                    o = __fmul_rn(o, f);
                }
                const uint32_t j = row < e0 ? 0u : row < e1 ? 1u : 2u;
                const float * bias = j == 0 ? b0 : j == 1 ? b1 : b2;
                if (bias)
                    o = __fadd_rn(o, bias[row]);
                if constexpr (OP == QML_TENSOR_MV_RELU2)
                    o = __fmul_rn(o, fmaxf(o, 0.0f));
                float * d = (j == 0 ? o0 : j == 1 ? o1 : o2) + QML_CAST(uint64_t, s0 + s) * ors + row;
                *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
            }
        }
#pragma unroll
        for (int r = 0; r < RP; r++)
#pragma unroll
            for (uint32_t k = 0; k < KS; k++)
                wc[r][k] = wn[r][k], dc[r][k] = dn[r][k];
    }
}

//------------------------------------------------------------
//Func : q8r_blocks
//matvec_q8r_k's grid for a device, as xr_blocks: the blocks that fit on all its SMs at once; on compute capability 10 and 9
//(H200: Mistral 5 with --image-dtype q8_0, the Q8_0 rows by the generic Q8_0 kernels before, 1 / 4 / 8 users 14.79 / 25.8 / 47.0 ->
//10.95 / 19.7 / 29.7 ms a step)
//  in: OP, KS, NS
// out: blocks (0: the kernel does not run here)
//------------------------------------------------------------
template <int OP, uint32_t KS, uint32_t NS> uint32_t q8r_blocks()
{
    return qml_tensor_per_device<uint32_t>([] {
        int dev = 0, sms = 0, per = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, matvec_q8r_k<OP, KS, NS>, k_q8r_threads, 0) != cudaSuccess)
        {
            cudaGetLastError();
            return 0u;
        }
        return major == 10 || major == 9 ? QML_CAST(uint32_t, sms * per) : 0u;
    });
}

//------------------------------------------------------------
//Func : q8r_rows
//one matvec_q8r_k launch of up to NS input rows
//  in: c; s0, ns; st
// out: true when launched
//------------------------------------------------------------
template <int OP, uint32_t KS, uint32_t NS> bool q8r_rows(const xr_parts_t & c, uint32_t s0, uint32_t ns, cudaStream_t st)
{
    const uint32_t b = q8r_blocks<OP, KS, NS>();
    if (!b)
        return false;
    const uint32_t steps = (c.end[c.n - 1] + k_q8r_rows - 1) / k_q8r_rows;
    qml_tensor_launch(matvec_q8r_k<OP, KS, NS>, dim3(std::min(b, steps)), dim3(k_q8r_threads), 0, st, c, s0, ns);
    return true;
}

//------------------------------------------------------------
//Func : device_sms
//  in: none
// out: the current device's streaming multiprocessors (0: not known)
//------------------------------------------------------------
uint32_t device_sms()
{
    return qml_tensor_per_device<uint32_t>([] {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 0u;
        return QML_CAST(uint32_t, sms);
    });
}

//------------------------------------------------------------
//Func : matvec_q8m_k
//matvec_q8r_k's product of up to 8 input rows on int8 tensor cores: the same bits. A tile is 16 weight rows; a task is one of
//matvec_q8r_k's warps (w: 16 groups of 32 values every 128 groups) for a tile, done by one warp here, which waits for no other
//warp: pieces of 16 rows x 128 values come into the warp's ring of shared memory by 16-byte copies (a copy instruction takes
//128 contiguous bytes of four rows; 32 bytes of eight rows, straight into registers, reached 1.7 TB/s on H200), k_q8m_ahead of
//them in flight across tasks. A group is two mma.sync m16n8k32, each with one 16-value slice's inputs and zeros for the
//other's: every slice's exact integer sum, then the fp32 products and sums in matvec_q8r_k's order (a lane's slices by k,
//the lanes by warp_sum's tree, the warps in order). The input rows' codes once a block in shared memory. H200, 8 input rows,
//5632 x 28160: matvec_q8r_k 106 us, mvb_k (Q8) 89, this 62; 5632 x 7168 35.7 -> 26.3
//  in: c, s0, ns, OP, KS as matvec_q8r_k (ns <= 8; K a multiple of 512, above 4,096); max_tiles — tiles between two outputs
// out: none
//------------------------------------------------------------
constexpr int k_q8m_threads = 256, k_q8m_ahead = 4;
constexpr uint32_t k_q8m_tiles = 8;                                    // tiles between two outputs, at most
struct q8m_task_t
{
    const uint8_t * a[4];                                              // weight rows 4 z + lane / 8, from the task's first value
    uint32_t        w, tile, nk;                                       // nk 0: no task
};
//------------------------------------------------------------
//Func : mma_s8k32
//mma.sync m16n8k32 s32 = s8 x s8 of one 32-value group
//  in: d (out) — the bits of 1.5 x 2^23 plus the sum; a0, a1 — the lane's 8 values of its rows g and g + 8; b0, b1 — of its input row
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mma_s8k32(int (&d)[4], uint2 a0, uint2 a1, uint32_t b0, uint32_t b1)
{
    // a's values 0 - 3 / 4 - 7 of the lane's 8 are columns 4 t .. and 4 t + 16 ..: the inputs in the same places. The sum starts
    // at the bits of 1.5 x 2^23: the result read as fp32, less that, is the sum (below 2^22) exactly
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0.x), "r"(a1.x), "r"(a0.y), "r"(a1.y), "r"(b0), "r"(b1), "r"(0x4B400000));
}
__host__ __device__ constexpr size_t q8m_ring(uint32_t KS) { return k_q8m_ahead * 2048 + 2 * KS * 512; }   // a warp's bytes: pieces, two tasks' scales
constexpr size_t q8m_smem(uint32_t K, uint32_t KS, uint32_t tiles)
{
    return QML_CAST(size_t, 8) * K + K / 32 * 32 + QML_CAST(size_t, k_q8m_threads / 32) * q8m_ring(KS) + QML_CAST(size_t, tiles) * 4096 + 256;
}
template <int OP, uint32_t KS> __global__ void __launch_bounds__(k_q8m_threads, 1) matvec_q8m_k(xr_parts_t c, uint32_t s0, uint32_t ns, uint32_t max_tiles)
{
    if constexpr (qml_dk_has_cluster)                                 // (a kind with these instructions; q8m_limit names the devices)
    {
    constexpr int NW = k_q8m_threads / 32, P = k_q8m_ahead;
    extern __shared__ __align__(16) uint8_t smem[];
    const uint32_t tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const uint32_t n_out = c.end[c.n - 1], e0 = c.end[0], e1 = c.end[1];
    const qml_tensor_mv_t & p0 = c.p[0];
    const uint32_t K = p0.K, n_sl = K / 16;
    const uint64_t nb1 = p0.nb1;
    uint8_t * xq = smem;                                               // [K / 128][8 rows][128]: 16-byte slice i of a row at i ^ row
    float * xd = QML_PTR_CAST(float *, smem + QML_CAST(size_t, 8) * K);   // [K / 32][8]
    uint8_t * rings = QML_PTR_CAST(uint8_t *, xd + K / 32 * 8), * ring = rings + wi * q8m_ring(KS), * sring = ring + P * 2048;
    float * part = QML_PTR_CAST(float *, rings + NW * q8m_ring(KS));     // [tiles][8 warps][16 rows][8]
    float * part_ss = part + QML_CAST(size_t, max_tiles) * 1024;       // [8 rows][8 warps]
    const uint8_t * w0 = QML_PTR_CAST(const uint8_t *, c.p[0].w), * w1 = QML_PTR_CAST(const uint8_t *, c.p[1].w) - QML_CAST(uint64_t, e0) * nb1,
                  * w2 = QML_PTR_CAST(const uint8_t *, c.p[2].w) - QML_CAST(uint64_t, e1) * nb1;
    const uint32_t tiles = (n_out + 15) / 16, mine = blockIdx.x < tiles ? (tiles - blockIdx.x + gridDim.x - 1) / gridDim.x : 0;
    const uint32_t units = K / 512, heavy = units - (KS - 1) * 8;      // warps w < heavy have KS slices a lane, the others KS - 1
    const auto row_at = [&](uint32_t tile, uint32_t r) {
        const uint32_t row = min((blockIdx.x + tile * gridDim.x) * 16 + r, n_out - 1);
        return (row < e0 ? w0 : row < e1 ? w1 : w2) + QML_CAST(uint64_t, row) * nb1;
    };
    const auto cp16 = [](void * d, const void * g) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(QML_CAST(uint32_t, __cvta_generic_to_shared(d))), "l"(g));
    };
    // task q of nt tiles from b0, its scales on their way to set par
    const auto task_at = [&](uint32_t b0, uint32_t nt, uint32_t q, uint32_t par) {
        q8m_task_t t{};
        if (q >= nt * 8)
            return t;
        t.w = q / nt, t.tile = q - t.w * nt, t.nk = t.w < heavy ? KS : KS - 1;
#pragma unroll
        for (uint32_t z = 0; z < 4; z++)
            t.a[z] = row_at(b0 + t.tile, z * 4 + (lane >> 3)) + t.w * 512;
        const uint8_t * b = row_at(b0 + t.tile, lane >> 1) + K + t.w * 32 + (lane & 1) * 16;
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            if (k < t.nk)
                cp16(sring + (par * KS + k) * 512 + lane * 16, b + k * 256);
        return t;
    };
    // piece s of a task (its 128 values m of 512, slices k) into place u
    const auto fetch = [&](int u, const q8m_task_t & t, uint32_t s) {
        if (t.nk)
        {
            const uint32_t i = s / t.nk, k = s - i * t.nk, m = (i & 1) << 1 | i >> 1, off = k * 4096 + m * 128 + (lane & 7) * 16;
#pragma unroll
            for (uint32_t z = 0; z < 4; z++)
            {
                const uint32_t r = z * 4 + (lane >> 3);
                cp16(ring + u * 2048 + r * 128 + (((lane ^ r) & 7) << 4), t.a[z] + off);
            }
        }
        asm volatile("cp.async.commit_group;" ::);
    };
    uint32_t nt = min(mine, max_tiles), par = 0;
    q8m_task_t cur = task_at(0, nt, wi, 0);
#pragma unroll
    for (int u = 0; u < P; u++)
        fetch(u, cur, QML_CAST(uint32_t, u));
    qml_tensor_griddep_wait();
    // the input rows' codes as matvec_q8r_k makes them (its thread vt of each row; a warp's jobs: row, warp of 8), the lines on their way first
    const bool norm = p0.norm_w != nullptr;
    const float * xr = p0.x + QML_CAST(uint64_t, s0) * p0.x_rs;
#pragma unroll 1
    for (uint32_t job = wi; job < ns * 8; job += NW)
#pragma unroll
        for (uint32_t k = 0; k < KS; k++)
            if ((job & 7) * 32 + lane + k * 256 < n_sl)
                asm volatile("prefetch.global.L1 [%0];" ::"l"(xr + (job >> 3) * p0.x_rs + ((job & 7) * 32 + lane + k * 256) * 16));
#pragma unroll 1
    for (uint32_t job = wi; job < ns * 8; job += NW)
    {
        const uint32_t s = job >> 3, vt = (job & 7) * 32 + lane;
        float ss = 0.0f;
#pragma unroll 1
        for (uint32_t k = 0; k < KS; k++)
        {
            const uint32_t sl = vt + k * 256, k0 = sl * 16;
            const bool in = sl < n_sl;
            float v[16], am = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const float4 a = in ? __ldg(QML_PTR_CAST(const float4 *, xr + s * p0.x_rs + k0) + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float av[4] = { a.x, a.y, a.z, a.w };
                float gv[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                if (norm && in)
                {
                    const float4 g = __ldg(QML_PTR_CAST(const float4 *, p0.norm_w + k0) + j);
                    gv[0] = g.x, gv[1] = g.y, gv[2] = g.z, gv[3] = g.w;
                }
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    ss = __fmaf_rn(av[i], av[i], ss);
                    v[j * 4 + i] = norm ? __fmul_rn(av[i], gv[i]) : av[i];
                    am = fmaxf(am, fabsf(v[j * 4 + i]));
                }
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const float id = am > 0.0f ? __fdiv_rn(127.0f, am) : 0.0f;
            if (in)
            {
                uint32_t q[4];
#pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    uint32_t b[4];                                     // round to nearest: the integer in the low bits of v id + 1.5 x 2^23
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        b[i] = __float_as_uint(__fadd_rn(__fmul_rn(v[j * 4 + i], id), 12582912.0f));
                    q[j] = __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410);
                }
                *QML_PTR_CAST(uint4 *, xq + (sl >> 3) * 1024 + s * 128 + (((sl ^ s) & 7) << 4)) = make_uint4(q[0], q[1], q[2], q[3]);
                if (!(sl & 1))
                    xd[(sl >> 1) * 8 + s] = __fdiv_rn(am, 127.0f);
            }
        }
        if (norm)
        {
            const float t = warp_sum(ss);
            if (lane == 0)
                part_ss[job] = t;
        }
    }
    __syncthreads();
    float * o0 = c.p[0].out, * o1 = c.p[1].out - e0, * o2 = c.p[2].out - e1;
    const float * b0 = c.p[0].bias, * b1 = c.p[1].bias ? c.p[1].bias - e0 : nullptr, * b2 = c.p[2].bias ? c.p[2].bias - e1 : nullptr;
    const uint32_t s_out = tid & 7;                                    // the input row this thread writes
    float sc = 1.0f;
    if (norm)
    {
        float t = part_ss[s_out * 8];
#pragma unroll
        for (int q = 1; q < 8; q++)
            t = __fadd_rn(t, part_ss[s_out * 8 + q]);
        sc = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, K)), p0.norm_eps));
    }
    const uint32_t me = t4 < 2 ? ~0u : 0u;                             // the lane's bytes are of a group's first slice, or of the second
    // one task with NK slices a lane; piece s of it is in place s % P, then taken by piece s + P (the next task's past the end)
    const auto run = [&](auto nk_c, const q8m_task_t & t, const q8m_task_t & nx) {
        constexpr uint32_t NK = decltype(nk_c)::value;
        const unsigned short * ds = QML_PTR_CAST(const unsigned short *, sring + par * KS * 512) + gid * 16;
        float st[2][4][8], a[4][8];
#pragma unroll
        for (uint32_t i = 0; i < 4; i++)
        {
            const uint32_t m = (i & 1) << 1 | i >> 1;
#pragma unroll
            for (uint32_t k = 0; k < NK; k++)
            {
                const uint32_t s = i * NK + k, u = s % P, g0 = t.w * 16 + k * 128 + m * 4;   // g0: the piece's first group
                asm volatile("cp.async.wait_group %0;" ::"n"(P - 1) : "memory");
                __syncwarp();
#pragma unroll
                for (uint32_t cg = 0; cg < 4; cg++)
                {
                    const uint32_t sl = cg * 2 + (t4 >> 1), at = (((sl ^ gid) & 7) << 4) + (t4 & 1) * 8;
                    const uint8_t * wp = ring + u * 2048 + gid * 128 + at;
                    const uint2 wa = *QML_PTR_CAST(const uint2 *, wp), wb = *QML_PTR_CAST(const uint2 *, wp + 1024);
                    const uint2 b = *QML_PTR_CAST(const uint2 *, xq + (g0 >> 2) * 1024 + gid * 128 + at);
                    const float2 x = *QML_PTR_CAST(const float2 *, xd + (g0 + cg) * 8 + t4 * 2);
                    const unsigned short * h = ds + k * 256 + m * 4 + cg;
                    const float d0 = __half2float(__ushort_as_half(h[0])), d1 = __half2float(__ushort_as_half(h[128]));
                    int e[4], o[4];
                    mma_s8k32(e, wa, wb, b.x & me, b.y & me);
                    mma_s8k32(o, wa, wb, b.x & ~me, b.y & ~me);
                    const float f[4] = { __fmul_rn(d0, x.x), __fmul_rn(d0, x.y), __fmul_rn(d1, x.x), __fmul_rn(d1, x.y) };
#pragma unroll
                    for (int z = 0; z < 4; z++)
                    {
                        a[cg][z] = __fmaf_rn(f[z], __fsub_rn(__int_as_float(e[z]), 12582912.0f), k ? a[cg][z] : 0.0f);
                        a[cg][z + 4] = __fmaf_rn(f[z], __fsub_rn(__int_as_float(o[z]), 12582912.0f), k ? a[cg][z + 4] : 0.0f);
                    }
                }
                __syncwarp();                                          // the piece read by every lane before the next into its place
                if (s + P < 4 * NK)
                    fetch(u, t, s + P);
                else
                    fetch(u, nx, s + P - 4 * NK);
            }
            // the tree over m (0 + 2) + (1 + 3)
#pragma unroll
            for (int cg = 0; cg < 4; cg++)
#pragma unroll
                for (int z = 0; z < 8; z++)
                    if (i == 0)
                        st[0][cg][z] = a[cg][z];
                    else if (i == 1)
                        st[0][cg][z] = __fadd_rn(st[0][cg][z], a[cg][z]);
                    else if (i == 2)
                        st[1][cg][z] = a[cg][z];
                    else
                        a[cg][z] = __fadd_rn(st[0][cg][z], __fadd_rn(st[1][cg][z], a[cg][z]));
        }
        float v[8];
#pragma unroll
        for (int z = 0; z < 8; z++)
            v[z] = __fadd_rn(__fadd_rn(a[0][z], a[2][z]), __fadd_rn(a[1][z], a[3][z]));
        float * o = part + (QML_CAST(size_t, t.tile) * 8 + t.w) * 128 + gid * 8 + t4 * 2;
        *QML_PTR_CAST(float2 *, o) = make_float2(__fadd_rn(v[0], v[4]), __fadd_rn(v[1], v[5]));
        *QML_PTR_CAST(float2 *, o + 64) = make_float2(__fadd_rn(v[2], v[6]), __fadd_rn(v[3], v[7]));
    };
#pragma unroll 1
    for (uint32_t t0 = 0; t0 < mine;)
    {
        const uint32_t t1 = t0 + nt, nt1 = min(mine - t1, max_tiles);
#pragma unroll 1
        for (uint32_t q = wi; cur.nk; q += NW)
        {
            // past this batch's last task: the first of the next batch
            const bool last = q + NW >= nt * 8;
            const q8m_task_t nx = !last ? task_at(t0, nt, q + NW, par ^ 1) : t1 < mine ? task_at(t1, nt1, wi, par ^ 1) : q8m_task_t{};
            if (cur.nk == KS)
                run(std::integral_constant<uint32_t, KS>{}, cur, nx);
            else
                run(std::integral_constant<uint32_t, KS - 1>{}, cur, nx);
            cur = nx, par ^= 1;
            if (last)
                break;
        }
        __syncthreads();
#pragma unroll 1
        for (uint32_t e = tid; e < nt * 128; e += k_q8m_threads)
        {
            const uint32_t tile = e >> 7, r = (e >> 3) & 15, row = (blockIdx.x + (t0 + tile) * gridDim.x) * 16 + r;
            if (row < n_out && s_out < ns)
            {
                const float * pp = part + QML_CAST(size_t, tile) * 1024 + r * 8 + s_out;
                float o = pp[0];
#pragma unroll
                for (int q = 1; q < 8; q++)
                    o = __fadd_rn(o, pp[q * 128]);
                if (norm)
                    o = __fmul_rn(o, sc);
                const uint32_t j = row < e0 ? 0u : row < e1 ? 1u : 2u;
                const float * bias = j == 0 ? b0 : j == 1 ? b1 : b2;
                if (bias)
                    o = __fadd_rn(o, bias[row]);
                if constexpr (OP == QML_TENSOR_MV_RELU2)
                    o = __fmul_rn(o, fmaxf(o, 0.0f));
                float * d = (j == 0 ? o0 : j == 1 ? o1 : o2) + QML_CAST(uint64_t, s0 + s_out) * p0.out_rs + row;
                *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
            }
        }
        __syncthreads();
        t0 = t1, nt = nt1;
    }
    }
}

//------------------------------------------------------------
//Func : q8m_limit
//the shared memory a matvec_q8m_k block may take, its limit set once a device; compute capability 9 only (measured there)
//  in: OP, KS
// out: bytes (0: the kernel does not run here)
//------------------------------------------------------------
template <int OP, uint32_t KS> uint32_t q8m_limit()
{
    return qml_tensor_per_device<uint32_t>([] {
        int dev = 0, major = 0, lim = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&lim, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || major != 9 ||
            cudaFuncSetAttribute(matvec_q8m_k<OP, KS>, cudaFuncAttributeMaxDynamicSharedMemorySize, lim) != cudaSuccess)
        {
            cudaGetLastError();
            return 0u;
        }
        return QML_CAST(uint32_t, lim);
    });
}

//------------------------------------------------------------
//Func : q8m_tiles
//whether matvec_q8m_k takes a product, and the tiles between two outputs: 5 .. 8 input rows (fewer: matvec_q8r_k as fast), K a
//multiple of 512 above 4,096 up to 8,192, two tiles an SM or more (fewer: slower than matvec_q8r_k)
//  in: OP; n_out — weight rows of the launch; K; ns — input rows
// out: tiles (0: not taken)
//------------------------------------------------------------
template <int OP> uint32_t q8m_tiles(uint32_t n_out, uint32_t K, uint32_t ns)
{
    if (ns < 5 || ns > 8 || K % 512 || K <= 4096 || K > 8192)
        return 0;
    const uint32_t sms = device_sms(), tiles = (n_out + 15) / 16, lim = q8m_limit<OP, 2>();
    const size_t fixed = q8m_smem(K, 2, 0);
    if (!sms || tiles < 2 * sms || lim < fixed + 4096)
        return 0;
    return std::min(std::min((tiles + sms - 1) / sms, k_q8m_tiles + 0u), QML_CAST(uint32_t, (lim - fixed) / 4096));
}

//------------------------------------------------------------
//Func : q8r_launch
//fp32 input rows times QML_TENSOR_T_Q8_0R weights by matvec_q8r_k (compute capability 10 or 9, K a multiple of 32 up to 24,576,
//ungated, 16-byte aligned): up to three parts with the same input rows, K and norm (op STORE), or one part (op STORE, ADD or RELU2); the input
//rows in launches of up to 8 (each launch reads the weights again), by matvec_q8m_k where q8m_tiles says so (the same bits)
//  in: parts; n; st
// out: true when launched
//------------------------------------------------------------
template <int OP> bool q8r_launch(const qml_tensor_mv_t * parts, uint32_t n, cudaStream_t st)
{
    const auto a16 = [](uint64_t v) { return v % 16 == 0; };
    const qml_tensor_mv_t & p0 = parts[0];
    xr_parts_t c{};
    c.n = n;
    c.p[1].w = c.p[2].w = p0.w, c.p[1].out = c.p[2].out = p0.out;     // parts past n: never read (end[] past the rows)
    c.end[1] = c.end[2] = ~0u;
    for (uint32_t j = 0; j < n; j++)
    {
        const qml_tensor_mv_t & p = parts[j];
        if (!p.w || !p.x || !p.out || !p.n_out || p.xq || p.w2 || p.w_type != QML_TENSOR_T_Q8_0R || p.op != QML_CAST(uint32_t, OP) || p.out_type != QML_TENSOR_T_F32 ||
            p.K % 32 || p.K > k_q8r_max_k || p.K != p0.K || p.S != p0.S || !p.S || p.x != p0.x || p.x_rs != p0.x_rs || p.out_rs != p0.out_rs ||
            p.norm_w != p0.norm_w || (p.norm_w && p.norm_eps != p0.norm_eps) || p.nb1 != p0.nb1 || p.nb1 < QML_CAST(uint64_t, p.K) / 32 * 34 ||
            !a16(QML_PTR_CAST(uintptr_t, p.w)) || !a16(p.nb1) || !a16(QML_PTR_CAST(uintptr_t, p.x)) || p.x_rs % 4 ||
            (p.norm_w && !a16(QML_PTR_CAST(uintptr_t, p.norm_w))))
            return false;
        c.p[j] = p;
        c.end[j] = (j ? c.end[j - 1] : 0u) + p.n_out;
    }
    const uint32_t ks = (p0.K + 4095) / 4096;                         // KS: 1 .. 4, 6 for 5 and 6
    const auto blocks_ok = [&] { return ks == 1 ? q8r_blocks<OP, 1, 1>() : ks == 2 ? q8r_blocks<OP, 2, 1>() : ks == 3 ? q8r_blocks<OP, 3, 1>()
                                          : ks == 4 ? q8r_blocks<OP, 4, 1>() : q8r_blocks<OP, 6, 1>(); };
    if ((n > 1 && OP != QML_TENSOR_MV_STORE) || !blocks_ok())
        return false;
    const auto rows = [&](auto ks_c, uint32_t s0, uint32_t ns) {
        constexpr uint32_t KS = decltype(ks_c)::value;
        return ns == 1 ? q8r_rows<OP, KS, 1>(c, s0, ns, st) : ns == 2 ? q8r_rows<OP, KS, 2>(c, s0, ns, st)
             : ns <= 4 ? q8r_rows<OP, KS, 4>(c, s0, ns, st) : q8r_rows<OP, KS, 8>(c, s0, ns, st);
    };
    for (uint32_t s0 = 0; s0 < p0.S;)
    {
        const uint32_t ns = std::min(p0.S - s0, 8u);
        if (const uint32_t mt = q8m_tiles<OP>(c.end[n - 1], p0.K, ns))
        {
            qml_tensor_launch(matvec_q8m_k<OP, 2>, dim3(device_sms()), dim3(k_q8m_threads), q8m_smem(p0.K, 2, mt), st, c, s0, ns, mt);
            s0 += ns;
            continue;
        }
        const bool ok = ks == 1 ? rows(std::integral_constant<uint32_t, 1>{}, s0, ns) : ks == 2 ? rows(std::integral_constant<uint32_t, 2>{}, s0, ns)
                      : ks == 3 ? rows(std::integral_constant<uint32_t, 3>{}, s0, ns) 
                      : ks == 4 ? rows(std::integral_constant<uint32_t, 4>{}, s0, ns) : rows(std::integral_constant<uint32_t, 6>{}, s0, ns);
        if (!ok)
            return false;
        s0 += ns;
    }
    return true;
}

//------------------------------------------------------------
//Func : matvec_xs_k
//2 .. 4 input rows' matvec_k (not gated) for F16 / BF16 weights of K = 1,024 KS values a row: two groups of 128 threads, group g
//the input rows 2 g and 2 g + 1, each thread with its slices t, t + 128, ... of both rows (normed by norm_w) in registers; the
//weight rows reach shared memory by bulk copies, k_xs_rows rows a step in k_xs_stages stages ahead (one block a SM, rows
//blockIdx.x * k_xs_rows + i * gridDim.x * k_xs_rows), and each group decodes a weight slice once for its two rows. Per
//(row, input row) the same products, sums, butterfly and warp order as matvec_k (the same bits). B200, 4 input rows, against
//matvec_k: 8192 x 8192 BF16 54.3 -> 27.2 us, with the norm 66.8 -> 27.9, 10240 x 8192 65.9 -> 33.1, 8192 x 4096 27.6 -> 17.4,
//262144 x 8192 1602 -> 727
//  in: p — call; s0 — first input row; ns — input rows (1 .. 4); KS — K / 1024
// out: none
//------------------------------------------------------------
constexpr uint32_t k_xs_rows = 4, k_xs_groups = 2, k_xs_per = 2;
template <uint32_t KS> __host__ __device__ constexpr uint32_t xs_stages() { return KS == 8 ? 2u : 4u; }
template <uint32_t KS> __host__ __device__ constexpr size_t xs_smem() { return QML_CAST(size_t, xs_stages<KS>()) * k_xs_rows * KS * 2048; }
template <int T, int OP, uint32_t KS> __global__ void __launch_bounds__(k_threads * k_xs_groups, 1) matvec_xs_k(qml_tensor_mv_t p, uint32_t s0, uint32_t ns)
{
    if constexpr (qml_dk_has_cluster)
    {
        constexpr uint32_t RP = k_xs_rows, ST = xs_stages<KS>(), GR = k_xs_per, RB = KS * 1024 * 2;
        extern __shared__ __align__(128) uint8_t wsm[];                // [ST][RP] weight rows
        __shared__ float part[2][k_xs_groups * k_xs_per][RP][k_warps], ssp[k_xs_groups * k_xs_per][k_warps];
        __shared__ uint64_t bar[ST];
        constexpr uint32_t NT = QML_CAST(uint32_t, k_threads);
        const uint32_t tid = threadIdx.x, g = tid / NT, vt = tid % NT, lane = vt & 31u, vw = vt >> 5;
        const uint32_t step_rows = gridDim.x * RP, first = blockIdx.x * RP;
        const uint32_t nsteps = first < p.n_out ? (p.n_out - first + step_rows - 1) / step_rows : 0;
        const auto issue = [&](uint32_t i) {
            const uint32_t r0 = first + i * step_rows, nr = min(RP, p.n_out - r0);
            uint8_t * dst = wsm + QML_CAST(size_t, i % ST) * RP * RB;
            for (uint32_t r = 0; r < nr; r++)                          // a bulk copy a row (the rows' stride nb1)
                qml_dk_bulk_load(dst + QML_CAST(size_t, r) * RB, QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, r0 + r) * p.nb1, RB, &bar[i % ST]);
        };
        if (tid == 0)
        {
            for (uint32_t i = 0; i < ST; i++)
                qml_dk_mbar_init(&bar[i], k_xs_rows);                  // one arrival a row copy (a last step's fewer rows: below)
            qml_dk_mbar_fence();
            for (uint32_t i = 0; i < ST && i < nsteps; i++)
                issue(i);
        }
        qml_tensor_griddep_wait();
        const bool norm = p.norm_w != nullptr;
        float xv[GR][KS][8], sc[GR];
#pragma unroll
        for (uint32_t u = 0; u < GR; u++)
        {
            const uint32_t s = g * GR + u;
            const float * x = p.x + QML_CAST(uint64_t, s0 + (s < ns ? s : 0)) * p.x_rs;
            float ss = 0.0f;
#pragma unroll
            for (uint32_t k = 0; k < KS; k++)
            {
                const uint32_t k0 = (vt + k * NT) * 8;
                const float4 a = __ldg(QML_PTR_CAST(const float4 *, x + k0)), b = __ldg(QML_PTR_CAST(const float4 *, x + k0) + 1);
                xv[u][k][0] = a.x, xv[u][k][1] = a.y, xv[u][k][2] = a.z, xv[u][k][3] = a.w, xv[u][k][4] = b.x, xv[u][k][5] = b.y, xv[u][k][6] = b.z, xv[u][k][7] = b.w;
                if (norm)
                {
                    const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0) + 1);
                    const float gg[8] = { ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w };
#pragma unroll
                    for (int i = 0; i < 8; i++)
                    {
                        ss = __fmaf_rn(xv[u][k][i], xv[u][k][i], ss);
                        xv[u][k][i] = __fmul_rn(xv[u][k][i], gg[i]);
                    }
                }
            }
            if (norm)
            {
                const float v = warp_sum(ss);
                if (lane == 0)
                    ssp[s][vw] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t u = 0; u < GR; u++)
        {
            sc[u] = 1.0f;
            if (norm)
            {
                // x * rsqrt(mean(x^2) + eps), as ggml_rms_norm (matvec_k's order)
                const uint32_t s = g * GR + u;
                float t = ssp[s][0];
#pragma unroll
                for (int q = 1; q < k_warps; q++)
                    t = __fadd_rn(t, ssp[s][q]);
                sc[u] = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p.K)), p.norm_eps));
            }
        }
        for (uint32_t i = 0; i < nsteps; i++)
        {
            const uint32_t r0 = first + i * step_rows, nr = min(RP, p.n_out - r0);
            if (tid == 0 && nr < RP)
                for (uint32_t r = nr; r < RP; r++)                     // the rows a last step does not copy: their arrivals
                    qml_dk_mbar_arrive(&bar[i % ST]);
            qml_dk_mbar_wait(&bar[i % ST], (i / ST) & 1u);
            const uint4 * ws = QML_PTR_CAST(const uint4 *, wsm + QML_CAST(size_t, i % ST) * RP * RB);
            float acc[RP][GR];
#pragma unroll
            for (uint32_t r = 0; r < RP; r++)
            {
#pragma unroll
                for (uint32_t u = 0; u < GR; u++)
                    acc[r][u] = 0.0f;
                if (r >= nr)
                    continue;
#pragma unroll
                for (uint32_t k = 0; k < KS; k++)
                {
                    float q[8];
                    h8_f<T>(ws[QML_CAST(size_t, r) * (RB / 16) + vt + k * NT], q);
#pragma unroll
                    for (uint32_t u = 0; u < GR; u++)
                    {
                        float t = __fmul_rn(q[0], xv[u][k][0]);
#pragma unroll
                        for (int j = 1; j < 8; j++)
                            t = __fmaf_rn(q[j], xv[u][k][j], t);
                        acc[r][u] = __fmaf_rn(1.0f, t, acc[r][u]);
                    }
                }
            }
#pragma unroll
            for (uint32_t r = 0; r < RP; r++)
#pragma unroll
                for (uint32_t u = 0; u < GR; u++)
                {
                    const float v = warp_sum(acc[r][u]);
                    if (lane == 0)
                        part[i & 1u][g * GR + u][r][vw] = v;
                }
            __syncthreads();                                           // stage i read by both groups, the parts written
            if (tid == 0 && i + ST < nsteps)
                issue(i + ST);
            if (vt < RP * GR)
            {
                const uint32_t r = vt / GR, u = vt % GR, s = g * GR + u, row = r0 + r;
                if (r < nr && s < ns)
                {
                    float o = part[i & 1u][s][r][0];
#pragma unroll
                    for (int q = 1; q < k_warps; q++)
                        o = __fadd_rn(o, part[i & 1u][s][r][q]);
                    if (norm)
                        o = __fmul_rn(o, sc[u]);
                    if (p.bias)
                        o = __fadd_rn(o, p.bias[row]);
                    float * d = p.out + QML_CAST(uint64_t, s0 + s) * p.out_rs + row;
                    *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
                }
            }
        }
    }
    else
    {
        QML_CAST(void, p), QML_CAST(void, s0), QML_CAST(void, ns);
        __trap();                                                      // not launched on a kind without bulk copies (xs_blocks)
    }
}

//------------------------------------------------------------
//Func : xs_blocks
//matvec_xs_k's grid for a device: one block a SM, its shared memory limit set once; only on compute capability 10 (B200, where
//it was measured) and a kind with bulk copies
//  in: T, OP, KS
// out: blocks (0: the kernel does not run here)
//------------------------------------------------------------
template <int T, int OP, uint32_t KS> uint32_t xs_blocks()
{
    if constexpr (!qml_dk_has_cluster)
        return 0u;
    else
        return qml_tensor_per_device<uint32_t>([] {
            int dev = 0, sms = 0, major = 0, lim = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&lim, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
            {
                cudaGetLastError();
                return 0u;
            }
            if (major != 10 || QML_CAST(size_t, lim) < xs_smem<KS>() + 8192 ||
                cudaFuncSetAttribute(matvec_xs_k<T, OP, KS>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, xs_smem<KS>())) != cudaSuccess)
            {
                cudaGetLastError();
                return 0u;
            }
            return QML_CAST(uint32_t, sms);
        });
}

//------------------------------------------------------------
//Func : xs_launch
//input rows s0 .. s0 + ns - 1 (1 .. 4) by matvec_xs_k when it takes the call: F16 / BF16, K 4,096 or 8,192, ungated (store
//or add), the input, weights, row stride and norm 16-byte aligned
//  in: p; s0, ns; st
// out: true when launched
//------------------------------------------------------------
template <int T, int OP> bool xs_launch(const qml_tensor_mv_t & p, uint32_t s0, uint32_t ns, cudaStream_t st)
{
    if constexpr ((T != QML_TENSOR_T_BF16 && T != QML_TENSOR_T_F16) || is_gated(OP))
        return false;
    else
    {
        const auto a16 = [](uint64_t v) { return v % 16 == 0; };
        if (ns < 1 || ns > k_xs_groups * k_xs_per || (p.K != 4096 && p.K != 8192) || !a16(QML_PTR_CAST(uintptr_t, p.w)) || !a16(p.nb1) ||
            !a16(QML_PTR_CAST(uintptr_t, p.x)) || !a16(p.x_rs * 4) || (p.norm_w && !a16(QML_PTR_CAST(uintptr_t, p.norm_w))))
            return false;
        const uint32_t b = p.K == 8192 ? xs_blocks<T, OP, 8>() : xs_blocks<T, OP, 4>();
        if (!b)
            return false;
        const dim3 g(std::min(b, (p.n_out + k_xs_rows - 1) / k_xs_rows)), blk(k_threads * k_xs_groups);
        if (p.K == 8192)
            qml_tensor_launch(matvec_xs_k<T, OP, 8>, g, blk, xs_smem<8>(), st, p, s0, ns);
        else
            qml_tensor_launch(matvec_xs_k<T, OP, 4>, g, blk, xs_smem<4>(), st, p, s0, ns);
        return true;
    }
}

//------------------------------------------------------------
//Func : mv_ahead
//whether one input row's matvec_k reads ahead (k_mv_ahead): BF16 weights of at least k_mv_ahead_k values a row, k_mv_ahead_rows
//rows and k_mv_ahead_values values (the shapes where it was measured faster)
//  in: p
// out: true = matvec_k<T, 1, OP, 1, true>
//------------------------------------------------------------
template <int T> bool mv_ahead(const qml_tensor_mv_t & p)
{
    return T == QML_TENSOR_T_BF16 && p.K >= k_mv_ahead_k && p.n_out >= k_mv_ahead_rows
           && QML_CAST(uint64_t, p.n_out) * p.K >= k_mv_ahead_values;
}

//------------------------------------------------------------
//Func : launch_ns
//launches matvec_k for the input rows s0 .. s0 + ns - 1: one row per block for one input row, two for two, four for more
//(the input slice read once for the block's rows)
//  in: p; s0; ns (1 .. k_chunk); st
// out: none
//------------------------------------------------------------
template <int T, int OP> void launch_ns(const qml_tensor_mv_t & p, uint32_t s0, uint32_t ns, cudaStream_t st)
{
    const dim3 g1(p.n_out), g2((p.n_out + 1) / 2), g4((p.n_out + 3) / 4), block(k_threads);
    if (xr_launch<T, OP>(p, s0, ns, st))
        return;
    // matvec_xs_k: K 8,192 from 2 input rows (four a launch); K 4,096 only 3 or 4 rows (B200: 2 rows 16.5 -> 19.4 us and 5 .. 8
    // rows 34-38 -> 39 us slower there, 3 and 4 rows 22.8 / 24.0 -> 19.6)
    if (ns >= 2 && (p.K == 8192 || ns == 3 || ns == 4) && xs_launch<T, OP>(p, s0, ns < 4 ? ns : 4, st))
    {
        if (ns > 4 && !xs_launch<T, OP>(p, s0 + 4, ns - 4, st))
            launch_ns<T, OP>(p, s0 + 4, ns - 4, st);
        return;
    }
    // fp32 weights of so few rows that four a block leave the device's SMs a block or none (a router: Mistral 5's 512 rows, 128
    // blocks on H200's 132 SMs): two rows a block (the sums do not depend on the block's rows: the same bits)
    if constexpr (T == QML_TENSOR_T_F32 && OP == QML_TENSOR_MV_STORE)
        if (ns > 2 && g4.x <= device_sms())
        {
            if (ns <= 4)
                qml_tensor_launch(matvec_k<T, 4, OP, 2>, dim3(g2), dim3(block), 0, st, p, s0, ns);
            else
                qml_tensor_launch(matvec_k<T, 8, OP, 2>, dim3(g2), dim3(block), 0, st, p, s0, ns);
            return;
        }
    if (ns == 1 && mv_ahead<T>(p))
        qml_tensor_launch(matvec_k<T, 1, OP, 1, true>, dim3(g1), dim3(block), 0, st, p, s0, ns);
    else if (ns == 1)
        qml_tensor_launch(matvec_k<T, 1, OP, 1>, dim3(g1), dim3(block), 0, st, p, s0, ns);
    else if (ns == 2)
        qml_tensor_launch(matvec_k<T, 2, OP, 2>, dim3(g2), dim3(block), 0, st, p, s0, ns);
    else if (ns <= 4)
        qml_tensor_launch(matvec_k<T, 4, OP, 4>, dim3(g4), dim3(block), 0, st, p, s0, ns);
    else
        qml_tensor_launch(matvec_k<T, 8, OP, 4>, dim3(g4), dim3(block), 0, st, p, s0, ns);
}

//------------------------------------------------------------
//Func : launch_type
//every chunk of up to k_chunk input rows of the call, for one weight type
//  in: p; st
// out: none
//------------------------------------------------------------
template <int T> void launch_type(const qml_tensor_mv_t & p, cudaStream_t st)
{
    // weights of few rows (a gate's one row): every chunk in one launch (block rows y), each chunk as its own launch computes it
    if (p.n_out <= 16 && p.S > QML_CAST(uint32_t, k_chunk))
    {
        const dim3 g4((p.n_out + 3) / 4, (p.S + k_chunk - 1) / k_chunk);
#define QML_MV_CH(OPV) qml_tensor_launch(matvec_k<T, 8, OPV, 4>, g4, dim3(k_threads), 0, st, p, 0u, QML_CAST(uint32_t, k_chunk))
        if (p.op == QML_TENSOR_MV_ADD)
            QML_MV_CH(QML_TENSOR_MV_ADD);
        else if (p.op == QML_TENSOR_MV_SWIGLU)
            QML_MV_CH(QML_TENSOR_MV_SWIGLU);
        else if (p.op == QML_TENSOR_MV_GEGLU)
            QML_MV_CH(QML_TENSOR_MV_GEGLU);
        else if (p.op == QML_TENSOR_MV_SITUGLU)
            QML_MV_CH(QML_TENSOR_MV_SITUGLU);
        else
            QML_MV_CH(QML_TENSOR_MV_STORE);
#undef QML_MV_CH
        return;
    }
    for (uint32_t s0 = 0; s0 < p.S; s0 += k_chunk)
    {
        const uint32_t ns = p.S - s0 < QML_CAST(uint32_t, k_chunk) ? p.S - s0 : QML_CAST(uint32_t, k_chunk);
        if (p.op == QML_TENSOR_MV_ADD)
            launch_ns<T, QML_TENSOR_MV_ADD>(p, s0, ns, st);
        else if (p.op == QML_TENSOR_MV_SWIGLU)
            launch_ns<T, QML_TENSOR_MV_SWIGLU>(p, s0, ns, st);
        else if (p.op == QML_TENSOR_MV_GEGLU)
            launch_ns<T, QML_TENSOR_MV_GEGLU>(p, s0, ns, st);
        else if (p.op == QML_TENSOR_MV_SITUGLU)
            launch_ns<T, QML_TENSOR_MV_SITUGLU>(p, s0, ns, st);
        else
            launch_ns<T, QML_TENSOR_MV_STORE>(p, s0, ns, st);
    }
}

//------------------------------------------------------------
//Func : mvq_rows
//one warp's output row of an int8-input call (the body of mvq_k and mvq3_k): lane l takes the 32-value groups l, l + 32,
//... of K, each group decoded once (gdec) for every input row, gdotc per input row (integer sums exact, the block's and
//the input's scales in fp32), one sum per input row in group order; a butterfly. Every order depends on K alone. W16:
//the row staged in shared memory first (16-byte loads of the aligned span around it), the same values; CV > 0: staged
//CV values at a time in two buffers (rows too long for 4 warps' whole rows in 48 KB), the same values and order
//  in: p — call; row — output row (< p.n_out); s0, ns — input rows; smw — the warp's staging place (W16); lane
// out: none (after qml_tensor_griddep_wait: the prefetch is the caller's)
//------------------------------------------------------------
template <int T, int NS, int OP, bool W16, uint32_t CV = 0>
__device__ __forceinline__ void mvq_rows(const qml_tensor_mv_t & p, uint32_t row, uint32_t s0, uint32_t ns, uint8_t * smw, uint32_t lane)
{
    constexpr bool two = is_gated(OP);
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    const uint8_t * w = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, row) * p.nb1;
    const uint8_t * w2 = two ? QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, row) * p.nb1 : nullptr;
    const uint32_t G = p.K / 32;
    if constexpr (W16 && CV == 0)
    {
        const uint32_t rowb = p.K / bv * bb;
        w = stage_row(w, smw, rowb, lane);
        if constexpr (two)
            w2 = stage_row(w2, smw + stage_bytes(rowb), rowb, lane);
        __syncwarp();
    }
    float acc[NS], acc2[NS];
#pragma unroll
    for (int s = 0; s < NS; s++)
        acc[s] = 0.0f, acc2[s] = 0.0f;
    // CV: the row staged CV values at a time in two buffers, the next piece copied (cp.async) while this one is used
    // (CV a multiple of 1024: every piece starts at a group of lane 0, so each lane takes the same groups in the same
    // order as with the whole row staged)
    const uint8_t * const wr = w, * const wr2 = w2;
    constexpr uint32_t CVd = CV ? CV : 1u;                             // CV as a divisor (CV 0: the piece code is not run)
    const uint32_t nb = stage_bytes(CV / bv * bb), nbuf = (two ? 2 : 1) * nb;
    auto piece = [&](uint32_t c) {
        const uint32_t n = min(CVd, p.K - c) / bv * bb;
        uint8_t * d = smw + QML_CAST(size_t, (c / CVd) & 1u) * nbuf;
        stage_row_async(wr + QML_CAST(uint64_t, c / bv) * bb, d, n, lane);
        if constexpr (two)
            stage_row_async(wr2 + QML_CAST(uint64_t, c / bv) * bb, d + nb, n, lane);
    };
    if constexpr (CV != 0)
    {
        piece(0);
        stage_commit();
    }
    for (uint32_t c0 = 0; c0 < (CV ? p.K : 1u); c0 += (CV ? CV : 1u))
    {
        uint32_t g1 = G, cb = 0;
        if constexpr (CV != 0)
        {
            cb = c0 / bv, g1 = (c0 + min(CVd, p.K - c0)) / 32;
            if (c0 + CV < p.K)
                piece(c0 + CV);
            stage_commit();
            stage_wait<1>();
            __syncwarp();
            const uint64_t at = QML_CAST(uint64_t, cb) * bb;
            uint8_t * d = smw + QML_CAST(size_t, (c0 / CVd) & 1u) * nbuf;
            w = d + (QML_PTR_CAST(uintptr_t, wr + at) & 15u);
            if constexpr (two)
                w2 = d + nb + (QML_PTR_CAST(uintptr_t, wr2 + at) & 15u);
        }
        for (uint32_t g = c0 / 32 + lane; g < g1; g += 32)
        {
            const uint32_t k0 = g * 32, blk = k0 / bv - cb, p0 = k0 % bv;
            // the weight group decoded once for every input row (the same values gdot uses)
            const gw_t wg = gdec<T, !W16>(w + QML_CAST(uint64_t, blk) * bb, p0);
            gw_t wg2;
            if constexpr (two)
                wg2 = gdec<T, !W16>(w2 + QML_CAST(uint64_t, blk) * bb, p0);
#pragma unroll
            for (int s = 0; s < NS; s++)
            {
                if (s >= QML_CAST(int, ns))
                    break;
                const uint64_t xr = QML_CAST(uint64_t, s0 + s);
                const int4 * xp = QML_PTR_CAST(const int4 *, p.xq + xr * p.K + k0);
                const int4 a = __ldg(xp), b = __ldg(xp + 1);
                const int xq[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                const float dx = __ldg(p.xd + xr * G + g), xs = __ldg(p.xs + xr * G + g);
                acc[s] = __fadd_rn(acc[s], gdotc<T>(wg, xq, dx, xs));
                if constexpr (two)
                    acc2[s] = __fadd_rn(acc2[s], gdotc<T>(wg2, xq, dx, xs));
            }
        }
        if constexpr (CV != 0)
            __syncwarp();                                              // the buffer is copied into again next piece
    }
#pragma unroll
    for (int s = 0; s < NS; s++)
    {
        if (s >= QML_CAST(int, ns))
            break;
        float o = warp_sum(acc[s]);
        if constexpr (two)
        {
            const float u = warp_sum(acc2[s]);
            o = glu_of<OP>(o, u, p.act_beta, p.act_value_beta);   // gated: act(gate) * up
        }
        else if (p.bias)
            o = __fadd_rn(o, p.bias[row]);
        if (lane == 0)
        {
            float * d = p.out + QML_CAST(uint64_t, s0 + s) * p.out_rs + row;
            *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
        }
    }
}

//------------------------------------------------------------
//Func : mvq_prefetch
//a warp's weight row (and the up row) into L2 while the previous kernel runs (first wave only)
//  in: p; row; lane; first — the block is in the first wave; two — the call has an up weight
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void mvq_prefetch(const qml_tensor_mv_t & p, uint32_t row, uint32_t lane, bool first, bool two, uint64_t rowb)
{
    if (row < p.n_out && first)
    {
        qml_tensor_prefetch_l2(QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, row) * p.nb1, rowb, lane, 32);
        if (two)
            qml_tensor_prefetch_l2(QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, row) * p.nb1, rowb, lane, 32);
    }
}

//------------------------------------------------------------
//Func : mvq_k
//int8 inputs (mixed precision): one warp per output row, 4 rows per block (mvq_rows)
//  in: p — call (xq, xd, xs set); s0 — first input row of this launch; ns — input rows (<= NS)
// out: none
//------------------------------------------------------------
template <int T, int NS, int OP, bool W16, uint32_t CV>
__global__ void __launch_bounds__(128) mvq_k(qml_tensor_mv_t p, uint32_t s0, uint32_t ns)
{
    constexpr bool two = is_gated(OP);
    const uint32_t lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    mvq_prefetch(p, row, lane, blockIdx.x < QML_TENSOR_PREFETCH_BLOCKS, two, QML_CAST(uint64_t, p.K / fmt<T>::bv) * fmt<T>::bb);
    qml_tensor_griddep_wait();
    if (row >= p.n_out)
        return;
    extern __shared__ __align__(16) uint8_t smw[];
    const size_t wb = CV ? 2 * stage_bytes(CV / fmt<T>::bv * fmt<T>::bb) : stage_bytes(p.K / fmt<T>::bv * fmt<T>::bb);
    mvq_rows<T, NS, OP, W16, CV>(p, row, s0, ns, smw + QML_CAST(size_t, threadIdx.x >> 5) * (two ? 2 : 1) * wb, lane);
}

//------------------------------------------------------------
//Func : mvq3_k
//up to three int8-input calls on the same input rows in one launch (an attention layer's Q, K and V): block b belongs to
//the part whose block range holds it, each part with its own weight type and staging (block-uniform branch); every row
//computed by mvq_rows as in mvq_k (the same bits), one launch instead of three
//  in: c — the parts; s0, ns — input rows (<= NS)
// out: none
//------------------------------------------------------------
struct mv3_t
{
    qml_tensor_mv_t part[3];
    uint32_t    n;              // parts
    uint32_t    staged;         // bit j: part j's rows staged in shared memory
    uint32_t    stage_stride;   // bytes of a warp's staging place
};

//------------------------------------------------------------
//Func : block_shape
//  in: type — QML_TENSOR_T_* (quantized)
// out: bb, bv — bytes and values of one block
//------------------------------------------------------------
__device__ __forceinline__ void block_shape(int type, uint32_t & bb, uint32_t & bv)
{
    switch (type)
    {
    case QML_TENSOR_T_Q4_0: bb = fmt<QML_TENSOR_T_Q4_0>::bb, bv = fmt<QML_TENSOR_T_Q4_0>::bv; break;
    case QML_TENSOR_T_Q8_0: bb = fmt<QML_TENSOR_T_Q8_0>::bb, bv = fmt<QML_TENSOR_T_Q8_0>::bv; break;
    case QML_TENSOR_T_MXFP4: bb = fmt<QML_TENSOR_T_MXFP4>::bb, bv = fmt<QML_TENSOR_T_MXFP4>::bv; break;
    case QML_TENSOR_T_Q3_K: bb = fmt<QML_TENSOR_T_Q3_K>::bb, bv = fmt<QML_TENSOR_T_Q3_K>::bv; break;
    case QML_TENSOR_T_Q4_K: bb = fmt<QML_TENSOR_T_Q4_K>::bb, bv = fmt<QML_TENSOR_T_Q4_K>::bv; break;
    case QML_TENSOR_T_Q5_K: bb = fmt<QML_TENSOR_T_Q5_K>::bb, bv = fmt<QML_TENSOR_T_Q5_K>::bv; break;
    case QML_TENSOR_T_Q3_KR: bb = fmt<QML_TENSOR_T_Q3_KR>::bb, bv = fmt<QML_TENSOR_T_Q3_KR>::bv; break;
    case QML_TENSOR_T_IQ2_XXS: bb = fmt<QML_TENSOR_T_IQ2_XXS>::bb, bv = fmt<QML_TENSOR_T_IQ2_XXS>::bv; break;
    case QML_TENSOR_T_IQ3_XXS: bb = fmt<QML_TENSOR_T_IQ3_XXS>::bb, bv = fmt<QML_TENSOR_T_IQ3_XXS>::bv; break;
    case QML_TENSOR_T_IQ3_S: bb = fmt<QML_TENSOR_T_IQ3_S>::bb, bv = fmt<QML_TENSOR_T_IQ3_S>::bv; break;
    case QML_TENSOR_T_IQ4_XS: bb = fmt<QML_TENSOR_T_IQ4_XS>::bb, bv = fmt<QML_TENSOR_T_IQ4_XS>::bv; break;
    default: bb = fmt<QML_TENSOR_T_Q6_K>::bb, bv = fmt<QML_TENSOR_T_Q6_K>::bv; break;
    }
}

template <int NS>
__global__ void __launch_bounds__(128) mvq3_k(mv3_t c, uint32_t s0, uint32_t ns)
{
    uint32_t j = 0, b0 = 0;
    while (j + 1 < c.n && blockIdx.x >= b0 + (c.part[j].n_out + 3) / 4)
        b0 += (c.part[j].n_out + 3) / 4, j++;
    const qml_tensor_mv_t & p = c.part[j];
    const uint32_t lane = threadIdx.x & 31, row = (blockIdx.x - b0) * 4 + (threadIdx.x >> 5);
    uint32_t bb = 0, bv = 1;
    block_shape(p.w_type, bb, bv);
    mvq_prefetch(p, row, lane, blockIdx.x < QML_TENSOR_PREFETCH_BLOCKS, false, QML_CAST(uint64_t, p.K / bv) * bb);
    qml_tensor_griddep_wait();
    if (row >= p.n_out)
        return;
    extern __shared__ __align__(16) uint8_t smw[];
    uint8_t * ws = smw + QML_CAST(size_t, threadIdx.x >> 5) * c.stage_stride;
    const bool st = (c.staged >> j) & 1u;
#define QML_MVQ3_T(TT)                                                                                     \
    case TT:                                                                                               \
        if (st)                                                                                            \
            mvq_rows<TT, NS, QML_TENSOR_MV_STORE, true>(p, row, s0, ns, ws, lane);                             \
        else                                                                                               \
            mvq_rows<TT, NS, QML_TENSOR_MV_STORE, false>(p, row, s0, ns, ws, lane);                            \
        break;
    switch (p.w_type)
    {
        QML_MVQ3_T(QML_TENSOR_T_Q4_0)
        QML_MVQ3_T(QML_TENSOR_T_Q8_0)
        QML_MVQ3_T(QML_TENSOR_T_MXFP4)
        QML_MVQ3_T(QML_TENSOR_T_Q3_K)
        QML_MVQ3_T(QML_TENSOR_T_Q4_K)
        QML_MVQ3_T(QML_TENSOR_T_Q5_K)
        QML_MVQ3_T(QML_TENSOR_T_Q6_K)
        QML_MVQ3_T(QML_TENSOR_T_Q3_KR)
        QML_MVQ3_T(QML_TENSOR_T_IQ2_XXS)
        QML_MVQ3_T(QML_TENSOR_T_IQ3_XXS)
        QML_MVQ3_T(QML_TENSOR_T_IQ3_S)
        QML_MVQ3_T(QML_TENSOR_T_IQ4_XS)
    default:
        break;
    }
#undef QML_MVQ3_T
}

//------------------------------------------------------------
//Func : imma16
//one m16n8k16 int8 tensor-core product added to c (16 rows x 8 input rows x 16 values; exact int32)
//  in: c — this lane's 4 sums; a0, a1 — A rows lane/4 and lane/4 + 8, values 4 (lane % 4) .. + 3; b0 — B column lane/4,
//      the same values
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void imma16(int c[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
    qml_dk_mma_s8(c, a0, a1, b0);                                    // the build's device kind (qml_device_kind.cuh)
}

//------------------------------------------------------------
//Func : mvm_stride
//  in: rowb — bytes of a weight row
// out: bytes between staged rows of mvm_k: stage_bytes, an odd number of 16-byte words (the 16 rows' same offsets fall in
//      different banks but for rows 8 apart)
//------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t mvm_stride(uint32_t rowb)
{
    const uint32_t sb = stage_bytes(rowb);
    return (sb / 16) % 2 ? sb : sb + 16;
}

//------------------------------------------------------------
//Func : mvm_k
//int8 inputs on tensor cores: block = 16 output rows x up to 8 input rows, 4 warps. The 16
//rows are staged in shared memory first (16-byte loads, all in flight); then per 32 groups (1,024 values) warp w decodes
//(gdec) the groups w, w + 4, ..., w + 28 for the 16 rows (lane: row lane % 16) and per group two mma (values 0..15,
//16..31) give the exact integer sums of 16 rows x 8 inputs.
//ORD 0: each group's term by gscale (the same as gdotc), group g added to chain g % 32 in group order (lane g % 32's sum
//of the dp4a path); the 32 chain sums then added as warp_sum's butterfly: the same bits as mvq_rows for any number of
//input rows.
//ORD 1: each group's term by gscale_int; warp w adds its groups w, w + 4, ... in order and the 4 warps' sums are added in
//warp order (own order, the same for any number of input rows)
//  in: p — call (xq, xd, xs; op STORE or ADD); s0 — first input row; ns — input rows (<= 8); dynamic shared memory
//      mvm_smem(rowb)
// out: none
//------------------------------------------------------------
template <int T, int OP, int ORD>
__global__ void __launch_bounds__(128) mvm_k(qml_tensor_mv_t p, uint32_t s0, uint32_t ns)
{
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    constexpr size_t tile_b = sizeof(gw_t) * 4 * 8 * 16, part_b = sizeof(float) * 16 * 8 * 32;
    __shared__ __align__(16) uint8_t tb[tile_b > part_b ? tile_b : part_b];   // decoded groups; at the end the sums
    __shared__ float xds[4][8][8], xss[4][8][8];                       // [warp][input row][group of the warp]
    __shared__ uint32_t off[16];
    extern __shared__ __align__(16) uint8_t stg[];                     // the 16 rows, stage_bytes(rowb) each
    gw_t (*tile)[8][16] = (gw_t (*)[8][16]) tb;                        // [warp][group of the warp][row]
    float (*part)[8][32] = (float (*)[8][32]) tb;                      // [row][input row][chain or warp]
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, r0 = blockIdx.x * 16, G = p.K / 32;
    const uint32_t gid = lane >> 2, tig = lane & 3, dr = lane & 15, half = lane >> 4;
    const uint32_t rowb = p.K / bv * bb, sb = mvm_stride(rowb);
    for (uint32_t i = wi; i < 16; i += 4)                               // the tile's rows into L2 (first wave)
        mvq_prefetch(p, r0 + i, lane, blockIdx.x < QML_TENSOR_PREFETCH_BLOCKS, false, rowb);
    qml_tensor_griddep_wait();
    for (uint32_t i = wi; i < 16; i += 4)
    {
        const uint8_t * src = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, min(r0 + i, p.n_out - 1)) * p.nb1;   // rows past n_out: not stored
        stage_row(src, stg + QML_CAST(size_t, i) * sb, rowb, lane);
        if (lane == 0)
            off[i] = QML_CAST(uint32_t, QML_PTR_CAST(uintptr_t, src) & 15u);
    }
    __syncthreads();
    const uint8_t * myrow = stg + QML_CAST(size_t, dr) * sb + off[dr];
    const bool bs = gid < ns;                                           // this lane's B column (input row) is live
    const int8_t * xb = p.xq + QML_CAST(uint64_t, s0 + (bs ? gid : 0)) * p.K;
    float acc[ORD == 0 ? 8 : 1][4] = {};                                // per chain (ORD 0) or warp: (gid, 2 tig) (gid, 2 tig + 1)
                                                                        // (gid + 8, 2 tig) (gid + 8, 2 tig + 1)
    for (uint32_t g0 = 0; g0 < G; g0 += 32)
    {
        const uint32_t ng = G - g0 < 32 ? G - g0 : 32;
        __syncwarp();                                                   // the previous chunk's tile and scales read
        for (uint32_t t = lane; t < 64; t += 32)
        {
            const uint32_t sx = t >> 3, j = t & 7, l = wi + 4 * j;
            const uint64_t xr = QML_CAST(uint64_t, s0 + (sx < ns ? sx : 0)) * G + g0 + (l < ng ? l : 0);
            xds[wi][sx][j] = __ldg(p.xd + xr), xss[wi][sx][j] = __ldg(p.xs + xr);
        }
#pragma unroll
        for (uint32_t jj = 0; jj < 4; jj++)
        {
            const uint32_t j = 2 * jj + half, l = wi + 4 * j;           // the warp's j-th group of the chunk
            if (l < ng)
            {
                const uint32_t k0 = (g0 + l) * 32;
                tile[wi][j][dr] = gdec<T, false>(myrow + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv);
            }
        }
        __syncwarp();
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
        {
            const uint32_t l = wi + 4 * j;
            if (l >= ng)
                break;
            const gw_t & wa = tile[wi][j][gid], & wb = tile[wi][j][gid + 8];
            const uint32_t * xw = QML_PTR_CAST(const uint32_t *, xb + QML_CAST(uint64_t, g0 + l) * 32);
            const uint32_t b0 = bs ? __ldg(xw + tig) : 0u, b1 = bs ? __ldg(xw + 4 + tig) : 0u;
            int c0[4] = { 0, 0, 0, 0 }, c1[4] = { 0, 0, 0, 0 };
            imma16(c0, wa.c[tig], wb.c[tig], b0);                       // values 0..15
            imma16(c1, wa.c[4 + tig], wb.c[4 + tig], b1);               // values 16..31
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const uint32_t sx = 2 * tig + (i & 1);
                float & a = acc[ORD == 0 ? j : 0][i];
                if (ORD == 0)
                    a = __fadd_rn(a, gscale<T>(i < 2 ? wa : wb, c0[i], c1[i], xds[wi][sx][j], xss[wi][sx][j]));
                else
                    a = __fadd_rn(a, gscale_int<T>(i < 2 ? wa : wb, c0[i], c1[i], xds[wi][sx][j], xss[wi][sx][j]));
            }
        }
    }
    __syncthreads();                                                    // the last tile read: its place holds the sums now
#pragma unroll
    for (uint32_t j = 0; j < (ORD == 0 ? 8u : 1u); j++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            part[gid + 8 * (i >> 1)][2 * tig + (i & 1)][ORD == 0 ? wi + 4 * j : wi] = acc[j][i];
    __syncthreads();
    // thread t: output row r0 + t / 8, input row t % 8
    const uint32_t r = threadIdx.x >> 3, sx = threadIdx.x & 7, row = r0 + r;
    if (sx >= ns || row >= p.n_out)
        return;
    float o;
    if (ORD == 0)
    {
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; i++)
            v[i] = part[r][sx][i];
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1)                             // warp_sum's pairs: lane i takes i + o
#pragma unroll
            for (int i = 0; i < o2; i++)
                v[i] = __fadd_rn(v[i], v[i + o2]);
        o = v[0];
    }
    else
        o = __fadd_rn(__fadd_rn(__fadd_rn(part[r][sx][0], part[r][sx][1]), part[r][sx][2]), part[r][sx][3]);
    if (p.bias)
        o = __fadd_rn(o, p.bias[row]);
    float * d = p.out + QML_CAST(uint64_t, s0 + sx) * p.out_rs + row;
    *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
}

//------------------------------------------------------------
//Func : mvm_smem
//  in: rowb — bytes of a weight row
// out: dynamic shared memory of mvm_k (its 16 rows staged)
//------------------------------------------------------------
static size_t mvm_smem(uint64_t rowb)
{
    return QML_CAST(size_t, 16) * mvm_stride(QML_CAST(uint32_t, rowb));
}

//------------------------------------------------------------
//Func : mvm_room
// out: dynamic shared memory mvm_k may take next to its static part (the device's opt-in limit, read once)
//------------------------------------------------------------
static size_t mvm_room()
{
    static const size_t room = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        return v > 32 * 1024 ? QML_CAST(size_t, v) - 32 * 1024 : 0;              // static part: tile, scales (< 32 KB)
    }();
    return room;
}

//------------------------------------------------------------
//Func : launch_m
//every chunk of up to k_chunk input rows of an int8-input call on tensor cores (mvm_k)
//  in: p (op STORE or ADD); st
// out: none
//------------------------------------------------------------
template <int T> void launch_m(const qml_tensor_mv_t & p, cudaStream_t st)
{
    const dim3 grid((p.n_out + 15) / 16), block(128);
    const size_t sm = mvm_smem(QML_CAST(uint64_t, p.K) / fmt<T>::bv * fmt<T>::bb);
    const bool set = qml_tensor_per_device<bool>([&] { return [] {
        const int v = QML_CAST(int, mvm_room());
        return cudaFuncSetAttribute(mvm_k<T, QML_TENSOR_MV_STORE, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, v) == cudaSuccess &&
               cudaFuncSetAttribute(mvm_k<T, QML_TENSOR_MV_STORE, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, v) == cudaSuccess &&
               cudaFuncSetAttribute(mvm_k<T, QML_TENSOR_MV_ADD, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, v) == cudaSuccess &&
               cudaFuncSetAttribute(mvm_k<T, QML_TENSOR_MV_ADD, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, v) == cudaSuccess;
    }(); });
    QML_CAST(void, set);
    for (uint32_t s0 = 0; s0 < p.S; s0 += k_chunk)
    {
        const uint32_t ns = p.S - s0 < QML_CAST(uint32_t, k_chunk) ? p.S - s0 : QML_CAST(uint32_t, k_chunk);
        if (p.op == QML_TENSOR_MV_ADD)
        {
            if (p.mma_order)
                qml_tensor_launch(mvm_k<T, QML_TENSOR_MV_ADD, 1>, grid, block, sm, st, p, s0, ns);
            else
                qml_tensor_launch(mvm_k<T, QML_TENSOR_MV_ADD, 0>, grid, block, sm, st, p, s0, ns);
        }
        else if (p.mma_order)
            qml_tensor_launch(mvm_k<T, QML_TENSOR_MV_STORE, 1>, grid, block, sm, st, p, s0, ns);
        else
            qml_tensor_launch(mvm_k<T, QML_TENSOR_MV_STORE, 0>, grid, block, sm, st, p, s0, ns);
    }
}

//------------------------------------------------------------
//Func : use_mma
//  in: p — an int8-input call
// out: the call runs on tensor cores (mma_min_s set and reached, op STORE or ADD (not gated), the 16 rows fit shared memory)
//------------------------------------------------------------
static bool use_mma(const qml_tensor_mv_t & p)
{
    uint32_t bytes = 0, values = 0;
    return p.mma_min_s && p.S >= p.mma_min_s && !is_gated(p.op) && p.xq && qml_tensor_decode_block(p.w_type, &bytes, &values) &&
           values && mvm_smem(QML_CAST(uint64_t, p.K) / values * bytes) <= mvm_room();
}

//------------------------------------------------------------
//Func : launch_qw
//every chunk of up to k_chunk input rows of an int8-input call
//  in: W16 — rows staged in shared memory; CV — values staged at a time (0: the whole row); p; sm — its bytes; st
// out: none
//------------------------------------------------------------
template <int T, bool W16, uint32_t CV = 0> void launch_qw(const qml_tensor_mv_t & p, size_t sm, cudaStream_t st)
{
    const dim3 grid((p.n_out + 3) / 4), block(128);
    for (uint32_t s0 = 0; s0 < p.S; s0 += k_chunk)
    {
        const uint32_t ns = p.S - s0 < QML_CAST(uint32_t, k_chunk) ? p.S - s0 : QML_CAST(uint32_t, k_chunk);
#define QML_MVQ(OP)                                                     \
        if (ns == 1)                                                    \
            qml_tensor_launch(mvq_k<T, 1, OP, W16, CV>, dim3(grid), dim3(block), sm, st, p, s0, ns);   \
        else if (ns <= 4)                                               \
            qml_tensor_launch(mvq_k<T, 4, OP, W16, CV>, dim3(grid), dim3(block), sm, st, p, s0, ns);   \
        else                                                            \
            qml_tensor_launch(mvq_k<T, 8, OP, W16, CV>, dim3(grid), dim3(block), sm, st, p, s0, ns);
        if (p.op == QML_TENSOR_MV_ADD)
        {
            QML_MVQ(QML_TENSOR_MV_ADD)
        }
        else if (p.op == QML_TENSOR_MV_SWIGLU)
        {
            QML_MVQ(QML_TENSOR_MV_SWIGLU)
        }
        else if (p.op == QML_TENSOR_MV_GEGLU)
        {
            QML_MVQ(QML_TENSOR_MV_GEGLU)
        }
        else if (p.op == QML_TENSOR_MV_SITUGLU)
        {
            QML_MVQ(QML_TENSOR_MV_SITUGLU)
        }
        else
        {
            QML_MVQ(QML_TENSOR_MV_STORE)
        }
#undef QML_MVQ
    }
}

//------------------------------------------------------------
//Func : launch_q
//every chunk of up to k_chunk input rows of an int8-input call; rows of blocks that are not 4-byte aligned (Q3_K, Q6_K,
//Q4_0, Q8_0, MXFP4) staged in shared memory (the aligned span around each row) when the call has one input row: whole
//rows when 4 warps' rows fit 48 KB, else k_stage_values at a time, double buffered (B200: output layer Q6_K 125 -> 97 us; with 8 rows
//slower, 11.2 -> 14.5 us for attn_q Q3_K; H200 Qwen3.5-27B Q8_0 ffn_down, K 17408, unstaged 60.6 us). Q4_K rows (4-byte aligned) staged too
//on compute capability 8.x (RTX 4090, Muse Glimmer 1.5 INT4 Q4_K, one row: decode 19.19 -> 17.84 ms a token, the same tokens;
//H100 / H200 and B200 not measured, unchanged)
//  in: p; st
// out: none
//------------------------------------------------------------
inline bool is_cc8();
inline bool is_cc80();

template <int T> void launch_q(const qml_tensor_mv_t & p, cudaStream_t st)
{
    if (use_mma(p))
    {
        launch_m<T>(p, st);
        return;
    }
    const uint64_t rowb = QML_CAST(uint64_t, p.K) / fmt<T>::bv * fmt<T>::bb;
    const bool two = is_gated(p.op);
    const size_t sm = QML_CAST(size_t, 4) * (two ? 2 : 1) * stage_bytes(QML_CAST(uint32_t, rowb));
    const bool stage_off = !qml_env_flag(QML_ENV_NK_MV_STAGE, 1);       // 0 (diagnosis): no staging, the same bits
    const bool w16 = (fmt<T>::bb % 4 != 0 || (T == QML_TENSOR_T_Q4_K && is_cc8())) && p.S == 1 && !stage_off && !is_cc80();
    const size_t smc = QML_CAST(size_t, 2) * 4 * (two ? 2 : 1) * stage_bytes(k_stage_values / fmt<T>::bv * fmt<T>::bb);
    if (w16 && sm <= 48 * 1024 && p.K <= k_stage_values)
        launch_qw<T, true>(p, sm, st);
    else if (w16)
        launch_qw<T, true, k_stage_values>(p, smc, st);                // longer rows: staged in pieces (the same bits)
    else
        launch_qw<T, false>(p, 0, st);
}

//------------------------------------------------------------
//Func : quant_k
//block (input row, 8 groups), a warp per 32-value group: optionally the row's RMS norm (every block sums the whole row
//the same way: threads, warps in order), then the group as int8 codes with its scale and sum (quant32)
//  in: p — call (by value)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) quant_k(qml_tensor_quant_t p)
{
    qml_tensor_griddep_wait();
    __shared__ float part[8];
    const uint32_t s = blockIdx.x, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, G = p.K / 32, g = blockIdx.y * 8 + wi;
    const float * x = p.x + QML_CAST(uint64_t, s) * p.x_rs;
    float sc = 1.0f;
    if (p.norm_w)
    {
        float ss = 0.0f;
        for (uint32_t k = threadIdx.x; k < p.K; k += 256)
            ss = __fmaf_rn(x[k], x[k], ss);
        ss = warp_sum(ss);
        if (lane == 0)
            part[wi] = ss;
        __syncthreads();
        float t = part[0];
#pragma unroll
        for (int q = 1; q < 8; q++)
            t = __fadd_rn(t, part[q]);
        sc = rsqrtf(__fadd_rn(__fdiv_rn(t, QML_CAST(float, p.K)), p.norm_eps));
    }
    if (g >= G)
        return;
    const uint32_t k = g * 32 + lane;
    float v = x[k];
    if (p.norm_w)
        v = __fmul_rn(__fmul_rn(v, sc), p.norm_w[k]);   // as ggml: the scale first, then g
    int8_t q;
    float d, sum;
    quant32(v, QML_CAST(int, lane), q, d, sum);
    p.q[QML_CAST(uint64_t, s) * p.K + k] = q;
    if (lane == 0)
        p.d[QML_CAST(uint64_t, s) * G + g] = d, p.s[QML_CAST(uint64_t, s) * G + g] = sum;
}

//------------------------------------------------------------
//Func : embed_k
//one block per id: its table row decoded to fp32 times scale (one-value formats: a value a thread over the row; blocks of
//32: a 32-value group per thread)
//  in: p — call (by value)
// out: none
//------------------------------------------------------------
template <int T> __global__ void embed_k(qml_tensor_embed_t p)
{
    qml_tensor_griddep_wait();
    constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
    const uint32_t i = blockIdx.x;
    const int32_t id = p.ids[i];
    float * o = p.out + QML_CAST(uint64_t, i) * p.E;
    const bool ok = id >= 0 && QML_CAST(uint32_t, id) < p.n_vocab;   // an id outside the table: a zero row, nothing read
    const uint8_t * r = QML_PTR_CAST(const uint8_t *, p.table) + QML_CAST(uint64_t, ok ? id : 0) * p.nb1;
    if constexpr (bv == 1)
    {
        // a value a thread, the block's threads over neighbouring values (each warp access one run of bytes), 8 values read
        // before any is stored (the stores may alias the table for the compiler); the same values (H200 Qwen4 BF16 table,
        // 8,177 rows: 32 values a thread read 2 bytes at a time across the row were 258 us)
        for (uint32_t k0 = threadIdx.x; k0 < p.E; k0 += 8 * blockDim.x)
        {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j++)
            {
                const uint32_t k = k0 + j * blockDim.x;
                v[j] = ok && k < p.E ? value_at<T>(r + QML_CAST(uint64_t, k) * bb, 0) : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 8; j++)
            {
                const uint32_t k = k0 + j * blockDim.x;
                if (k < p.E)
                    o[k] = __fmul_rn(v[j], p.scale);
            }
        }
        return;
    }
    for (uint32_t g = threadIdx.x; g < p.E / 32; g += blockDim.x)
    {
        const uint32_t k0 = g * 32;
        float v[32];
        if (!ok)
        {
#pragma unroll
            for (int j = 0; j < 32; j++)
                v[j] = 0.0f;
        }
        else
            decode32<T>(r + QML_CAST(uint64_t, k0 / bv) * bb, k0 % bv, v);
#pragma unroll
        for (int j = 0; j < 32; j++)
            o[k0 + j] = __fmul_rn(v[j], p.scale);
    }
}

//------------------------------------------------------------
//Func : bmma16
//one m16n8k16 bf16 tensor-core product added to c (16 weight rows x 8 input rows x 16 values, fp32 sums)
//  in: c — this lane's 4 sums; a — A rows lane/4 and lane/4 + 8 (a[0], a[1]: values 2 (lane % 4), + 1; a[2], a[3]: + 8, + 9);
//      b0, b1 — B column lane/4, the same values
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void bmma16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    qml_dk_mma_bf16(c, a0, a1, a2, a3, b0, b1);                      // the build's device kind (qml_device_kind.cuh)
}

//------------------------------------------------------------
//Func : bf2
//  in: lo, hi
// out: the two values as one bf16 pair (lo in the low half), rounded to nearest even
//------------------------------------------------------------
__device__ __forceinline__ uint32_t bf2(float lo, float hi)
{
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *QML_PTR_CAST(const uint32_t *, &v);
}

//------------------------------------------------------------
//Func : load_weight
//mvb_k's 16-byte weight load: read-only, not kept in L1 (each weight byte is read once) and with the L2 asked for the
//whole 128-byte line (the block's other warps read the rest of it). The same values as __ldg; only the caching differs.
//H200, 1 / 8 input rows, us, __ldg / this load: 5376 x 21504 80.3 / 71.2, 70.5; 21504 x 5376 68.2 / 58.5, 63.1;
//5376 x 8192 29.8 / 26.9; 151936 x 2048 159.1 / 146.7; L1 off alone 80.5, L2 256-byte lines alone 73.2
//Compute capability 9.0 and up only (8.x keeps __ldg: not measured there)
//  in: a — 16-byte aligned global address
// out: the 16 bytes
//------------------------------------------------------------
__device__ __forceinline__ uint4 load_weight(const uint8_t * a)
{
    return qml_dk_ld_stream(a);                                      // the build's device kind (qml_device_kind.cuh)
}

//------------------------------------------------------------
//Func : load_q8w
//mvb_k's weight load from QML_TENSOR_T_Q8_0R rows: values k1 .. k1 + 7 (8 int8 codes, 8-byte aligned) times the f16 scale of
//their 32-value group, each rounded to bf16, as the 16 bytes load_weight gives for BF16 rows (value 0 in the low half)
//  in: row — the row's first byte; k1 — the first value (a multiple of 8); K — the row's values
// out: the 8 bf16 values
//------------------------------------------------------------
__device__ __forceinline__ uint4 load_q8w(const uint8_t * row, uint32_t k1, uint32_t K)
{
    const uint2 q = __ldg(QML_PTR_CAST(const uint2 *, row + k1));
    __half_raw h;
    h.x = __ldg(QML_PTR_CAST(const unsigned short *, row + K) + k1 / 32);
    const float d = __half2float(__half(h));
    const uint32_t w[2] = { q.x, q.y };
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = __fmul_rn(d, QML_CAST(float, QML_CAST(int8_t, (w[i / 4] >> (8 * (i % 4))) & 0xFFu)));
    return make_uint4(bf2(v[0], v[1]), bf2(v[2], v[3]), bf2(v[4], v[5]), bf2(v[6], v[7]));
}

constexpr int k_brows = 16;             // mvb_k: weight rows per block
constexpr uint32_t k_bw16_blocks = 256; // mvb_k: a weight of fewer row blocks than this splits K over 16 warps, else 8

// mvb_k on compute capability 8.x: rows of fewer than this many values (fewer than 32 pieces per warp at 8 warps) split K
// over 16 warps whatever the weight's rows. RTX 4090, 1 row, us, 8 / 16 warps: gated 9728 x 2560 210.9 / 161.7, 14336 x 4096
// 423.9 / 342.0, 8192 x 3072 216.1 / 171.0, 12288 x 4096 380.9 / 302.0, 4096 x 2560 41.0 / 37.9, 4096 x 4096 58.4 / 58.4;
// longer rows lose (4096 x 14336 239.6 / 245.8). 8 rows the same. H100 / H200 and B200
// keep the rows rule (not measured there; their bits unchanged)
constexpr uint32_t k_bw16_k = 8192;

//------------------------------------------------------------
//Func : is_cc8
//  in: none (the current device)
// out: true on compute capability 8.x (RTX 4090: k_bw16_k)
//------------------------------------------------------------
inline bool is_cc8()
{
    static const bool on = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major == 8;
    }();
    return on;
}

//------------------------------------------------------------
//Func : is_cc80
//  in: none (the current device)
// out: true on compute capability 8.0 (A100): mvq_k and mvq3_k read a single row's weights straight, not staged in shared
//      memory (Qwen4 Q8_0, one user: 7.53 -> 7.44 ms a token, the same bits)
//------------------------------------------------------------
inline bool is_cc80()
{
    static const bool on = [] {
        int dev = 0, minor = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        return is_cc8() && minor == 0;
    }();
    return on;
}

//------------------------------------------------------------
//Func : bw_of
//  in: n_out — rows of the weight; K — values per row
// out: warps per block of mvb_k for it (by the weight's shape and the device alone, so a row's bits do not depend on the
//      call: a gated op and its two weights called apart take the same warps)
//------------------------------------------------------------
inline int bw_of(uint32_t n_out, uint32_t K)
{
    return (K < k_bw16_k && is_cc8()) || (n_out + k_brows - 1) / k_brows < k_bw16_blocks ? 16 : 8;
}

//------------------------------------------------------------
//Type : mvb_parts_t — up to three calls on the same input rows in one mvb_k launch (blocks b0[j] .. b0[j + 1] - 1: part j).
//is_half[j]: part j has 8-warp blocks (bw_of) and runs in a 16-warp launch, two of its blocks per launch block
//------------------------------------------------------------
struct mvb_parts_t
{
    qml_tensor_mv_t p[3];
    uint32_t        b0[4];
    uint32_t        n;
    uint32_t        is_half[3];
    uint64_t        pf_bytes;       // the launch's L2 prefetch: the first blocks' rows up to these bytes (pf_bytes_of)
};

//------------------------------------------------------------
//Func : mvb_k
//BF16 weights on mma.sync tensor cores (inputs rounded to bf16): block = 16 weight rows, warp w of KW takes the 32-value
//pieces w, w + KW, ... of K in that order, the weights of its next PD - 1 pieces loaded while it multiplies the current one. Lane
//(g = lane / 4, t = lane % 4) loads values 8t .. 8t + 7 of a piece for weight rows g and g + 8 and for input row g of each
//8-row tile; values 0-3 go to one mma and 4-7 to a second (the same value order for the weights and the inputs). The KW
//warp sums are added in warp order. KW comes from the weight's rows (bw_of) and every order from K: an input row's bits do
//not depend on the other input rows or their number (batch invariance). The RMS norm: x * g rounded, its scale on the sum.
//  in: c — calls of one KW (BF16, K a multiple of 32, 16-byte aligned rows; a block computes rows of its part only, so the
//      bits are those of the part alone); NT — 8-row tiles of input rows (S <= 8 NT); RG — 16-row groups per block (each
//      warp multiplies its input values with all of them; a row's arithmetic does not depend on RG); MIX (KW 16) — c may
//      hold 8-warp parts marked is_half: warps 0-7 and 8-15 of a launch block are two 8-warp blocks of the part, each
//      with the pieces, sums and orders of an 8-warp block, so 8-warp and 16-warp parts share one launch and no part
//      waits for another part's kernel; dynamic shared memory
//  in: PD — pieces in flight per warp (2, or 4 for long rows: depth_of); the same bits for every PD
//  in: Q8 — the parts' weights are QML_TENSOR_T_Q8_0R rows, read by load_q8w (their values rounded to bf16; not gated): an
//      instance of its own, so the BF16 instances hold none of its code (a branch in the loads made them 30-40% longer on H200)
// out: each part's out
//------------------------------------------------------------
template <int NT, int OP, int KW, int RG, bool MIX, int PD, bool Q8 = false>
__global__ void __launch_bounds__(32 * KW) mvb_k(const mvb_parts_t c)
{
    static_assert(!MIX || KW == 16, "mvb_k: MIX pairs 8-warp blocks in a 16-warp block");
    constexpr bool two = is_gated(OP);
    constexpr int NS = NT * 8;
    uint32_t part = 0;
    while (part + 1 < c.n && blockIdx.x >= c.b0[part + 1])
        part++;
    const qml_tensor_mv_t & p = c.p[part];
    const uint32_t bx = blockIdx.x - c.b0[part];
    // kw warps add up one block of the part: grp — the warp's group in the launch block, wl — the warp in its group
    const bool half = MIX && c.is_half[part];
    const int kw = half ? KW / 2 : KW, grp = half ? QML_CAST(int, threadIdx.x >> 8) : 0, wl = QML_CAST(int, threadIdx.x >> 5) - grp * 8;
    const uint32_t ng = half ? 2u : 1u;
    {
        // the block's weight rows into L2 while the previous kernel runs
        // (worked out here: with the count from the host the H200 build kept fewer loads in flight, 5376 x 21504 89.8 us
        // against 80.2)
        const uint32_t pf_blocks = QML_CAST(uint32_t, max(QML_CAST(uint64_t, 1), c.pf_bytes / (QML_CAST(uint64_t, k_brows) * RG * ng * p.K * 2 * (two ? 2 : 1))));
        const uint32_t r0 = bx * ng * k_brows * RG, nr = p.n_out > r0 && blockIdx.x < pf_blocks ? min(QML_CAST(uint32_t, k_brows * RG) * ng, p.n_out - r0) : 0;
        for (uint32_t r = 0; r < nr; r++)
        {
            qml_tensor_prefetch_l2(QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, r0 + r) * p.nb1, Q8 ? p.nb1 : QML_CAST(uint64_t, p.K) * 2,
                                   threadIdx.x, 32 * KW);
            if (two)
                qml_tensor_prefetch_l2(QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, r0 + r) * p.nb1, QML_CAST(uint64_t, p.K) * 2, threadIdx.x, 32 * KW);
        }
    }
    qml_tensor_griddep_wait();
    extern __shared__ float mvb_sh[];
    float * sums = mvb_sh, * part_ss = mvb_sh + KW * k_brows * NS;   // [KW][16][NS], [KW][NS]
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t row0 = (bx * ng + grp) * k_brows * RG;
    const bool norm = p.norm_w != nullptr;
    float acc[RG][NT][4], acc2[two ? RG : 1][two ? NT : 1][4], ss[NT];
#pragma unroll
    for (int n = 0; n < NT; n++)
        ss[n] = 0.0f;
#pragma unroll
    for (int r = 0; r < RG; r++)
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                acc[r][n][q] = 0.0f, acc2[two ? r : 0][two ? n : 0][q] = 0.0f;
    const uint8_t * wa[RG], * wb[RG], * ua[RG], * ub[RG];
#pragma unroll
    for (int r = 0; r < RG; r++)
    {
        const uint32_t ra = min(row0 + 16 * r + g, p.n_out - 1), rb = min(row0 + 16 * r + g + 8, p.n_out - 1);
        wa[r] = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, ra) * p.nb1, wb[r] = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, rb) * p.nb1;
        ua[r] = two ? QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, ra) * p.nb1 : nullptr, ub[r] = two ? QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, rb) * p.nb1 : nullptr;
    }
    const uint32_t n32 = p.K / 32;
    static_assert(!Q8 || !is_gated(OP), "mvb_k: Q8_0R rows only for one weight");
    // PD pieces of the warp's weights in flight: piece j is multiplied while pieces j + kw .. j + (PD - 1) kw load. Only
    // the time the loads are issued depends on PD; the values, the products and every order are the same (the same bits)
    uint4 A[PD][RG], B[PD][RG], U[PD][RG], V[PD][RG];
    auto load = [&](int sl, uint32_t j) {
#pragma unroll
        for (int r = 0; r < RG; r++)
        {
            A[sl][r] = B[sl][r] = U[sl][r] = V[sl][r] = uint4{};
            if (j < n32)
            {
                const uint32_t k1 = j * 32 + 8 * t;
                if constexpr (Q8)                                      // Q8_0R rows: their values rounded to bf16 (load_q8w)
                    A[sl][r] = load_q8w(wa[r], k1, p.K), B[sl][r] = load_q8w(wb[r], k1, p.K);
                else
                    A[sl][r] = load_weight(wa[r] + QML_CAST(uint64_t, k1) * 2), B[sl][r] = load_weight(wb[r] + QML_CAST(uint64_t, k1) * 2);
                if (two)
                    U[sl][r] = load_weight(ua[r] + QML_CAST(uint64_t, k1) * 2), V[sl][r] = load_weight(ub[r] + QML_CAST(uint64_t, k1) * 2);
            }
        }
    };
    auto piece = [&](int sl, uint32_t j) {
        const uint32_t k0 = j * 32 + 8 * t;
            float gw[8];
            if (norm)
            {
                const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0) + 1);
                gw[0] = ga.x, gw[1] = ga.y, gw[2] = ga.z, gw[3] = ga.w, gw[4] = gb.x, gw[5] = gb.y, gw[6] = gb.z, gw[7] = gb.w;
            }
    #pragma unroll
            for (int n = 0; n < NT; n++)
            {
                const uint32_t s = QML_CAST(uint32_t, n * 8 + g);
                float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                if (s < p.S)
                {
                    const float4 xa = __ldg(QML_PTR_CAST(const float4 *, p.x + QML_CAST(uint64_t, s) * p.x_rs + k0)), xb = __ldg(QML_PTR_CAST(const float4 *, p.x + QML_CAST(uint64_t, s) * p.x_rs + k0) + 1);
                    v[0] = xa.x, v[1] = xa.y, v[2] = xa.z, v[3] = xa.w, v[4] = xb.x, v[5] = xb.y, v[6] = xb.z, v[7] = xb.w;
                }
                if (norm)
                {
    #pragma unroll
                    for (int i = 0; i < 8; i++)
                    {
                        ss[n] = __fmaf_rn(v[i], v[i], ss[n]);
                        v[i] = __fmul_rn(v[i], gw[i]);
                    }
                }
                const uint32_t b0 = bf2(v[0], v[1]), b1 = bf2(v[2], v[3]), b2 = bf2(v[4], v[5]), b3 = bf2(v[6], v[7]);
    #pragma unroll
                for (int r = 0; r < RG; r++)
                {
                    bmma16(acc[r][n], A[sl][r].x, B[sl][r].x, A[sl][r].y, B[sl][r].y, b0, b1);
                    bmma16(acc[r][n], A[sl][r].z, B[sl][r].z, A[sl][r].w, B[sl][r].w, b2, b3);
                    if (two)
                    {
                        bmma16(acc2[two ? r : 0][two ? n : 0], U[sl][r].x, V[sl][r].x, U[sl][r].y, V[sl][r].y, b0, b1);
                        bmma16(acc2[two ? r : 0][two ? n : 0], U[sl][r].z, V[sl][r].z, U[sl][r].w, V[sl][r].w, b2, b3);
                    }
                }
            }
    };
#pragma unroll
    for (int i = 0; i + 1 < PD; i++)
        load(i, QML_CAST(uint32_t, wl) + QML_CAST(uint32_t, i) * kw);
    for (uint32_t j = QML_CAST(uint32_t, wl); j < n32; j += QML_CAST(uint32_t, PD) * kw)
    {
#pragma unroll
        for (int i = 0; i < PD; i++)
        {
            const uint32_t jj = j + QML_CAST(uint32_t, i) * kw;
            if (jj >= n32)
                break;
            load((i + PD - 1) % PD, jj + QML_CAST(uint32_t, PD - 1) * kw);
            piece(i, jj);
        }
    }
    // the norm's sums of squares: lanes t of a row in butterfly order, then per warp
    if (norm)
    {
#pragma unroll
        for (int n = 0; n < NT; n++)
        {
            float v = __fadd_rn(ss[n], __shfl_xor_sync(0xffffffffu, ss[n], 1));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            if (t == 0)
                part_ss[wi * NS + n * 8 + g] = v;
        }
    }
    // accumulator q of tile n: weight row g (+ 8 for q >= 2), input row 8 n + 2 t + q % 2; one 16-row group at a time
    float gate[(k_brows * NS + 32 * KW - 1) / (32 * KW)];
#pragma unroll
    for (int rg = 0; rg < RG; rg++)
        for (int pass = 0; pass < (two ? 2 : 1); pass++)
        {
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
                for (int q = 0; q < 4; q++)
                    sums[(wi * k_brows + g + (q >= 2 ? 8 : 0)) * NS + n * 8 + 2 * t + (q & 1)] = pass ? acc2[two ? rg : 0][two ? n : 0][q] : acc[rg][n][q];
            __syncthreads();
            int i = 0;
            for (int idx = tid - grp * 256; idx < k_brows * NS; idx += 32 * kw, i++)
            {
                const int r = idx / NS, s = idx % NS;
                const uint32_t row = row0 + 16 * rg + r;
                if (row >= p.n_out || s >= QML_CAST(int, p.S))
                    continue;
                float o = sums[(grp * 8 * k_brows + r) * NS + s];
#pragma unroll
                for (int q = 1; q < KW; q++)
                    if (q < kw)
                        o = __fadd_rn(o, sums[((grp * 8 + q) * k_brows + r) * NS + s]);
                if (norm)
                {
                    // x * rsqrt(mean(x^2) + eps), as ggml_rms_norm
                    float tt = part_ss[grp * 8 * NS + s];
#pragma unroll
                    for (int q = 1; q < KW; q++)
                        if (q < kw)
                            tt = __fadd_rn(tt, part_ss[(grp * 8 + q) * NS + s]);
                    o = __fmul_rn(o, rsqrtf(__fadd_rn(__fdiv_rn(tt, QML_CAST(float, p.K)), p.norm_eps)));
                }
                if (two && pass == 0)
                {
                    gate[i] = o;
                    continue;
                }
                if (two)
                    // gated: act(gate) * up (SiLU as ggml_swiglu, GELU as ggml_geglu)
                    o = glu_of<OP>(gate[i], o, p.act_beta, p.act_value_beta);
                else if (p.bias)
                    o = __fadd_rn(o, p.bias[row]);
                if (OP != QML_TENSOR_MV_ADD && p.out_type == QML_TENSOR_T_BF16)
                {
                    (QML_PTR_CAST(__nv_bfloat16 *, p.out))[QML_CAST(uint64_t, s) * p.out_rs + row] = __float2bfloat16_rn(o);
                    continue;
                }
                float * d = p.out + QML_CAST(uint64_t, s) * p.out_rs + row;
                *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
            }
            __syncthreads();
        }
}

//------------------------------------------------------------
//Func : mvb_split_k
//mvb_k for a storing call of up to 8 input rows (one tile, no norm, not gated) with K split over a cluster of k_mv_split CTAs:
//block = 16 weight rows, the cluster's k_mv_split x KW warps take the 32-value pieces of K by turns (CTA q's warp w the pieces
//q KW + w, + k_mv_split KW, ..), each CTA keeps its warps' sums in shared memory, then CTA 0 adds them CTA by CTA in warp order
//(distributed shared memory) and writes the outputs. Twice the warps on a row block keep more weight loads in flight (H200,
//5,376 x 21,504 at 8 rows: mvb_k 70.3 us, 16 warps in one CTA 92.4, split over 2 CTAs of 8 warps 63.5; any_order only: the
//sums differ from mvb_k's)
//  in: p (any_order; BF16, K a multiple of 32, 16-byte aligned rows, S <= 8)
// out: p.out
//------------------------------------------------------------
constexpr uint32_t k_mv_split = 2;
template <int KW, int PD>
__global__ void __launch_bounds__(32 * KW) mvb_split_k(const qml_tensor_mv_t p)
{
    // (clusters: the kind's qml_dk_has_cluster, compute capability 9.0 and up; split_gain picks this kernel only on 9.x, a kind
    // without clusters keeps an empty body)
    if constexpr (qml_dk_has_cluster)
    {
        constexpr int NS = 8, CS = QML_CAST(int, k_mv_split);
        const uint32_t rank = blockIdx.x % CS, bx = blockIdx.x / CS, row0 = bx * k_brows;
        qml_tensor_griddep_wait();
        extern __shared__ float mvs_sh[];
        float * sums = mvs_sh;                                           // [KW][16][NS]
        const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const uint32_t ra = min(row0 + g, p.n_out - 1), rb = min(row0 + g + 8, p.n_out - 1);
        const uint8_t * wa = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, ra) * p.nb1, * wb = QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, rb) * p.nb1;
        const uint32_t n32 = p.K / 32, vw = rank * KW + QML_CAST(uint32_t, wi), VW = QML_CAST(uint32_t, CS * KW);
        uint4 A[PD], B[PD];
        auto load = [&](int sl, uint32_t j) {
            A[sl] = B[sl] = uint4{};
            if (j < n32)
            {
                const uint32_t k1 = j * 32 + 8 * t;
                A[sl] = load_weight(wa + QML_CAST(uint64_t, k1) * 2), B[sl] = load_weight(wb + QML_CAST(uint64_t, k1) * 2);
            }
        };
        auto piece = [&](int sl, uint32_t j) {
            const uint32_t k0 = j * 32 + 8 * t, s = QML_CAST(uint32_t, g);
            float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            if (s < p.S)
            {
                const float4 xa = __ldg(QML_PTR_CAST(const float4 *, p.x + QML_CAST(uint64_t, s) * p.x_rs + k0)), xb = __ldg(QML_PTR_CAST(const float4 *, p.x + QML_CAST(uint64_t, s) * p.x_rs + k0) + 1);
                v[0] = xa.x, v[1] = xa.y, v[2] = xa.z, v[3] = xa.w, v[4] = xb.x, v[5] = xb.y, v[6] = xb.z, v[7] = xb.w;
            }
            const uint32_t b0 = bf2(v[0], v[1]), b1 = bf2(v[2], v[3]), b2 = bf2(v[4], v[5]), b3 = bf2(v[6], v[7]);
            bmma16(acc, A[sl].x, B[sl].x, A[sl].y, B[sl].y, b0, b1);
            bmma16(acc, A[sl].z, B[sl].z, A[sl].w, B[sl].w, b2, b3);
        };
#pragma unroll
        for (int i = 0; i + 1 < PD; i++)
            load(i, vw + QML_CAST(uint32_t, i) * VW);
        for (uint32_t j = vw; j < n32; j += QML_CAST(uint32_t, PD) * VW)
        {
#pragma unroll
            for (int i = 0; i < PD; i++)
            {
                const uint32_t jj = j + QML_CAST(uint32_t, i) * VW;
                if (jj >= n32)
                    break;
                load((i + PD - 1) % PD, jj + QML_CAST(uint32_t, PD - 1) * VW);
                piece(i, jj);
            }
        }
        // accumulator q: weight row g (+ 8 for q >= 2), input row 2 t + q % 2
#pragma unroll
        for (int q = 0; q < 4; q++)
            sums[(wi * k_brows + g + (q >= 2 ? 8 : 0)) * NS + 2 * t + (q & 1)] = acc[q];
        __syncthreads();
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (rank == 0)
            for (int idx = tid; idx < k_brows * NS; idx += 32 * KW)
            {
                const int r = idx / NS, sidx = idx % NS;
                const uint32_t row = row0 + QML_CAST(uint32_t, r);
                if (row >= p.n_out || sidx >= QML_CAST(int, p.S))
                    continue;
                float o = 0.0f;
                bool first = true;
                for (uint32_t c = 0; c < QML_CAST(uint32_t, CS); c++)
#pragma unroll
                    for (int q = 0; q < KW; q++)
                    {
                        uint32_t ra2;
                        float v;
                        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra2) : "r"(QML_CAST(uint32_t, __cvta_generic_to_shared(sums + (q * k_brows + r) * NS + sidx))), "r"(c));
                        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(ra2) : "memory");
                        o = first ? v : __fadd_rn(o, v), first = false;
                    }
                if (p.bias)
                    o = __fadd_rn(o, p.bias[row]);
                if (p.out_type == QML_TENSOR_T_BF16)
                    (QML_PTR_CAST(__nv_bfloat16 *, p.out))[QML_CAST(uint64_t, sidx) * p.out_rs + row] = __float2bfloat16_rn(o);
                else
                    p.out[QML_CAST(uint64_t, sidx) * p.out_rs + row] = o;
            }
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    else
        (void)p;
}

//------------------------------------------------------------
//Func : launch_split
//mvb_split_k<KW, PD> as a cluster of k_mv_split CTAs a row block, without PDL: launched early beside the previous kernel the
//clusters cost the step more than their weight prefetch saved (H200 Gemma 4 31B, 1 / 8 / 32 concurrent, with the step overlap:
//57.0 / 419.3 / 1,521.4 tok/s with PDL, 58.6 / 439.1 / 1,525.1 without; every kernel without PDL 57.8 / 434.6 / 1,528.1)
//  in: p; st
// out: none
//------------------------------------------------------------
template <int KW, int PD> void launch_split(const qml_tensor_mv_t & p, cudaStream_t st)
{
    constexpr size_t sm = QML_CAST(size_t, KW) * k_brows * 8 * 4;
    cudaLaunchConfig_t lc{};
    lc.gridDim = dim3((p.n_out + k_brows - 1) / k_brows * k_mv_split), lc.blockDim = dim3(32 * KW), lc.dynamicSmemBytes = sm, lc.stream = st;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = k_mv_split, a[0].val.clusterDim.y = 1, a[0].val.clusterDim.z = 1;
    lc.attrs = a, lc.numAttrs = 1;
    cudaLaunchKernelEx(&lc, mvb_split_k<KW, PD>, p);
}

//------------------------------------------------------------
//Func : split_gain
//  in: p — a storing call of up to 8 rows (any_order)
// out: true when mvb_split_k is used: clusters on the device, long rows (K >= 8,192) and at least a row block an SM (H200,
//      5,376 rows at 8 rows, us, mvb_k / split: K 8,192 28.2 / 26.3, 16,384 53.9 / 48.0, 21,504 70.2 / 63.5)
//------------------------------------------------------------
bool split_gain(const qml_tensor_mv_t & p)
{
    static const uint32_t sms = [] {
        int dev = 0, v = 0, cc = 0;
        // compute capability 9.x (measured on H200 only; clusters need 9.x or later)
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && cc == 9 && v > 0
                   ? QML_CAST(uint32_t, v) : 0u;
    }();
    if (!sms)
        return false;
    return p.K >= 8192 && (p.n_out + k_brows - 1) / k_brows >= sms;
}

//------------------------------------------------------------
//Func : launch_bk
//one mvb_k instance with its dynamic shared memory (set once per instance)
//  in: c; st; MIX — the instance that takes parts marked is_half; Q8 — Q8_0R parts (mvb_k's)
// out: none
//------------------------------------------------------------
template <int NT, int OP, int KW, int RG, bool MIX, int PD = 2, bool Q8 = false> void launch_bk(const mvb_parts_t & c, cudaStream_t st)
{
    constexpr size_t sm = QML_CAST(size_t, KW) * (k_brows + 1) * NT * 8 * 4;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(mvb_k<NT, OP, KW, RG, MIX, PD, Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (set) qml_tensor_launch(mvb_k<NT, OP, KW, RG, MIX, PD, Q8>, dim3(c.b0[c.n]), dim3(32 * KW), sm, st, c);
}

//------------------------------------------------------------
//Func : cp16 / cp_commit / cp_wait
//cp.async of 16 bytes past L1 (src_bytes 0: zeros), the group's commit, and the wait until at most N groups are in flight
//  in: dst (shared), src (global), src_bytes; N
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void cp16(void * dst, const void * src, uint32_t src_bytes)
{
    const uint32_t d = QML_CAST(uint32_t, __cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N> __device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// mvs_k: bytes between two weight rows of a stage in shared memory (a row's KW pieces + 16: the 16-byte reads of lanes
// g = 0 .. 7 then fall on different banks)
template <int KW> __host__ __device__ constexpr uint32_t mvs_row_bytes()
{
    return KW * 64 + 16;
}

//------------------------------------------------------------
//Func : mvs_k
//mvb_k's arithmetic with the weights staged through shared memory: stage s holds pieces s KW .. s KW + KW - 1 of the
//block's 16 rows, copied by the whole block with cp.async in 16-byte pieces so that each warp instruction reads 512
//contiguous bytes of one row (mvb_k's own loads read 64 bytes of 8 rows per instruction: RTX 4090, plain reads of
//9728 x 2560, 754 against 923 GB/s); PD stages in flight. Warp w then takes piece s KW + w from the stage (the piece
//mvb_k's warp w takes there) and every lane gives the mma the values mvb_k's lane gives, tile by tile: the same bits as
//mvb_k. One 16-row group (mvb_k's RG 1), no mixed parts; the warp sums use the stage memory once the stages are done
//  in: c — calls of one KW (as mvb_k's); NT — 8-row tiles of input rows (S <= 8 NT); PD — stages in flight; dynamic
//      shared memory (launch_bs)
// out: each part's out
//------------------------------------------------------------
template <int NT, int OP, int KW, int PD>
__global__ void __launch_bounds__(32 * KW) mvs_k(const mvb_parts_t c)
{
    constexpr bool two = is_gated(OP);
    constexpr int NS = NT * 8;
    constexpr uint32_t RB = mvs_row_bytes<KW>(), WB = k_brows * RB, SB = WB * (two ? 2 : 1);
    uint32_t part = 0;
    while (part + 1 < c.n && blockIdx.x >= c.b0[part + 1])
        part++;
    const qml_tensor_mv_t & p = c.p[part];
    const uint32_t bx = blockIdx.x - c.b0[part];
    qml_tensor_griddep_wait();
    extern __shared__ float mvb_sh[];
    uint8_t * stg = QML_PTR_CAST(uint8_t *, mvb_sh);                              // [PD][weights][16 rows][RB]; then:
    float * sums = mvb_sh, * part_ss = mvb_sh + KW * k_brows * NS;   // [KW][16][NS], [KW][NS] (after the last stage)
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint32_t row0 = bx * k_brows, n32 = p.K / 32, nst = (n32 + KW - 1) / KW;
    const bool norm = p.norm_w != nullptr;
    // the block's copy of stage s into buffer b: 16 rows x KW pieces of 64 bytes, two 16-byte copies per thread
    auto issue = [&](uint32_t s, uint32_t b) {
#pragma unroll
        for (int k = 0; k < 2; k++)
        {
            const uint32_t q = QML_CAST(uint32_t, tid) + QML_CAST(uint32_t, k) * 32 * KW, r = q / (KW * 4), c16 = q % (KW * 4);
            const uint32_t piece = s * KW + c16 / 4, row = min(row0 + r, p.n_out - 1);
            const uint64_t off = QML_CAST(uint64_t, piece) * 64 + (c16 % 4) * 16;
            const uint32_t n = piece < n32 ? 16u : 0u;
            uint8_t * d = stg + b * SB + r * RB + c16 * 16;
            cp16(d, QML_PTR_CAST(const uint8_t *, p.w) + QML_CAST(uint64_t, row) * p.nb1 + (n ? off : 0), n);
            if (two)
                cp16(d + WB, QML_PTR_CAST(const uint8_t *, p.w2) + QML_CAST(uint64_t, row) * p.nb1 + (n ? off : 0), n);
        }
        cp_commit();
    };
    float acc[NT][4], acc2[two ? NT : 1][4], ss[NT];
#pragma unroll
    for (int n = 0; n < NT; n++)
    {
        ss[n] = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; q++)
            acc[n][q] = 0.0f, acc2[two ? n : 0][q] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i + 1 < PD; i++)
        if (QML_CAST(uint32_t, i) < nst)
            issue(QML_CAST(uint32_t, i), QML_CAST(uint32_t, i));
        else
            cp_commit();
    for (uint32_t s = 0; s < nst; s++)
    {
        if (s + PD - 1 < nst)
            issue(s + PD - 1, (s + PD - 1) % PD);
        else
            cp_commit();                                          // an empty group: the wait below counts the same
        cp_wait<PD - 1>();
        __syncthreads();
        const uint32_t j = s * KW + QML_CAST(uint32_t, wi);
        if (j < n32)
        {
            const uint8_t * sb = stg + (s % PD) * SB + QML_CAST(uint32_t, wi) * 64 + 16 * t;
            const uint4 A = *QML_PTR_CAST(const uint4 *, sb + g * RB), B = *QML_PTR_CAST(const uint4 *, sb + (g + 8) * RB);
            uint4 U{}, V{};
            if (two)
                U = *QML_PTR_CAST(const uint4 *, sb + WB + g * RB), V = *QML_PTR_CAST(const uint4 *, sb + WB + (g + 8) * RB);
            const uint32_t k0 = j * 32 + 8 * t;
            float gw[8];
            if (norm)
            {
                const float4 ga = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0)), gb = __ldg(QML_PTR_CAST(const float4 *, p.norm_w + k0) + 1);
                gw[0] = ga.x, gw[1] = ga.y, gw[2] = ga.z, gw[3] = ga.w, gw[4] = gb.x, gw[5] = gb.y, gw[6] = gb.z, gw[7] = gb.w;
            }
#pragma unroll
            for (int n = 0; n < NT; n++)
            {
                const uint32_t sr = QML_CAST(uint32_t, n * 8 + g);
                float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                if (sr < p.S)
                {
                    const float4 xa = __ldg(QML_PTR_CAST(const float4 *, p.x + QML_CAST(uint64_t, sr) * p.x_rs + k0)), xb = __ldg(QML_PTR_CAST(const float4 *, p.x + QML_CAST(uint64_t, sr) * p.x_rs + k0) + 1);
                    v[0] = xa.x, v[1] = xa.y, v[2] = xa.z, v[3] = xa.w, v[4] = xb.x, v[5] = xb.y, v[6] = xb.z, v[7] = xb.w;
                }
                if (norm)
                {
#pragma unroll
                    for (int i = 0; i < 8; i++)
                    {
                        ss[n] = __fmaf_rn(v[i], v[i], ss[n]);
                        v[i] = __fmul_rn(v[i], gw[i]);
                    }
                }
                const uint32_t b0 = bf2(v[0], v[1]), b1 = bf2(v[2], v[3]), b2 = bf2(v[4], v[5]), b3 = bf2(v[6], v[7]);
                bmma16(acc[n], A.x, B.x, A.y, B.y, b0, b1);
                bmma16(acc[n], A.z, B.z, A.w, B.w, b2, b3);
                if (two)
                {
                    bmma16(acc2[two ? n : 0], U.x, V.x, U.y, V.y, b0, b1);
                    bmma16(acc2[two ? n : 0], U.z, V.z, U.w, V.w, b2, b3);
                }
            }
        }
        __syncthreads();                                          // the buffer is copied into again PD - 1 stages on
    }
    cp_wait<0>();                                                 // the empty groups: none in flight over the sums
    if (norm)
    {
#pragma unroll
        for (int n = 0; n < NT; n++)
        {
            float v = __fadd_rn(ss[n], __shfl_xor_sync(0xffffffffu, ss[n], 1));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            if (t == 0)
                part_ss[wi * NS + n * 8 + g] = v;
        }
    }
    float gate[(k_brows * NS + 32 * KW - 1) / (32 * KW)];
    for (int pass = 0; pass < (two ? 2 : 1); pass++)
    {
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                sums[(wi * k_brows + g + (q >= 2 ? 8 : 0)) * NS + n * 8 + 2 * t + (q & 1)] = pass ? acc2[two ? n : 0][q] : acc[n][q];
        __syncthreads();
        int i = 0;
        for (int idx = tid; idx < k_brows * NS; idx += 32 * KW, i++)
        {
            const int r = idx / NS, sc = idx % NS;
            const uint32_t row = row0 + r;
            if (row >= p.n_out || sc >= QML_CAST(int, p.S))
                continue;
            float o = sums[r * NS + sc];
#pragma unroll
            for (int q = 1; q < KW; q++)
                o = __fadd_rn(o, sums[(q * k_brows + r) * NS + sc]);
            if (norm)
            {
                float tt = part_ss[sc];
#pragma unroll
                for (int q = 1; q < KW; q++)
                    tt = __fadd_rn(tt, part_ss[q * NS + sc]);
                o = __fmul_rn(o, rsqrtf(__fadd_rn(__fdiv_rn(tt, QML_CAST(float, p.K)), p.norm_eps)));
            }
            if (two && pass == 0)
            {
                gate[i] = o;
                continue;
            }
            if (two)
                o = glu_of<OP>(gate[i], o, p.act_beta, p.act_value_beta);
            else if (p.bias)
                o = __fadd_rn(o, p.bias[row]);
            if (OP != QML_TENSOR_MV_ADD && p.out_type == QML_TENSOR_T_BF16)
            {
                (QML_PTR_CAST(__nv_bfloat16 *, p.out))[QML_CAST(uint64_t, sc) * p.out_rs + row] = __float2bfloat16_rn(o);
                continue;
            }
            float * d = p.out + QML_CAST(uint64_t, sc) * p.out_rs + row;
            *d = OP == QML_TENSOR_MV_ADD ? __fadd_rn(*d, o) : o;
        }
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : launch_bs
//one mvs_k instance with its dynamic shared memory (set once per instance): the larger of the stages and the warp sums
//  in: c; st
// out: false when the device does not give the shared memory (the caller runs mvb_k)
//------------------------------------------------------------
template <int NT, int OP, int KW, int PD> bool launch_bs(const mvb_parts_t & c, cudaStream_t st)
{
    constexpr size_t stages = QML_CAST(size_t, PD) * k_brows * mvs_row_bytes<KW>() * (is_gated(OP) ? 2 : 1), sums = QML_CAST(size_t, KW) * (k_brows + 1) * NT * 8 * 4;
    constexpr size_t sm = stages > sums ? stages : sums;
    const bool set = qml_tensor_per_device<bool>([&] { return cudaFuncSetAttribute(mvs_k<NT, OP, KW, PD>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, sm)) == cudaSuccess; });
    if (set)
        qml_tensor_launch(mvs_k<NT, OP, KW, PD>, dim3(c.b0[c.n]), dim3(32 * KW), sm, st, c);
    return set;
}

//------------------------------------------------------------
//Func : launch_bs_nt
//mvs_k for 1 or 2 tiles of 8 input rows (4 tiles lost: RTX 4090, 32 rows, mvb_k / mvs_k, 9728 x 2560 gated 125.3 / 132.7 us)
//  in: c; st; S — input rows (at most 16)
// out: as launch_bs
//------------------------------------------------------------
template <int OP, int KW> bool launch_bs_nt(const mvb_parts_t & c, cudaStream_t st, uint32_t S)
{
    return S <= 8 ? launch_bs<1, OP, KW, 2>(c, st) : launch_bs<2, OP, KW, 2>(c, st);
}

// mvb_k: a warp with at least this many 32-value pieces of K (rows of 8,192 values and more at 8 warps) keeps 3 pieces in
// flight instead of 1; up to 8 input rows (the decode steps). The same bits (only the load times change). H200, 1 row, us,
// 2 / 4 in flight (the L2 prefetch capped): 5376 x 8192 32.7 / 29.2, 5376 x 16384 62.9 / 58.7, 5376 x 21504 83.3 / 78.9;
// rows of 5,376 values (21 pieces) lose: 21504 x 5376 72.4 / 76.1, 8192 x 5376 27.1 / 35.4
constexpr uint32_t k_deep_pieces = 32;

// mvb_k's L2 prefetch: the blocks of a launch pull their weight rows into L2 up to this share of the device's L2 (1 / 8).
// Prefetching every block's rows (QML_TENSOR_PREFETCH_BLOCKS) overflowed L2 for weights of more than its size and loaded
// them twice: H200, 1 row, us, every block / 4 MB / 8 MB / none: 21504 x 5376 92.5 / 70.8 / 71.4 / 76.1, 5376 x 21504
// 110.6 / 80.0 / 80.1 / 78.9, 151936 x 2048 171.0 / 158.9 / 159.0 / 164.8
constexpr uint32_t k_pf_l2_share = 8;

//------------------------------------------------------------
//Func : pf_bytes_of
//  in: none (the current device)
// out: bytes a launch may pull into L2 ahead (its L2 / k_pf_l2_share)
//------------------------------------------------------------
inline uint64_t pf_bytes_of()
{
    static const uint64_t bytes = [] {
        int dev = 0, l2 = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        return QML_CAST(uint64_t, l2 > 0 ? l2 : 0) / k_pf_l2_share;
    }();
    return bytes;
}

//------------------------------------------------------------
//Func : depth_of
//  in: K — values per row; kw — warps that split K (8 for a part of a mixed launch); S — input rows
// out: mvb_k's pieces in flight per warp (PD): 4 for long rows of a decode-sized call, else 2
//------------------------------------------------------------
inline int depth_of(uint32_t K, uint32_t kw, uint32_t S)
{
    return S <= 8 && (K / 32 + kw - 1) / kw >= k_deep_pieces ? 4 : 2;
}

//------------------------------------------------------------
//Func : launch_b
//mvb_k for every input row of the calls in one launch (tiles of 8 rows: 1, 2, 4 or 8), its parts of one bw_of or, with
//is_half set on the 8-warp parts, of both (op QML_TENSOR_MV_STORE only)
//  in: c — parts with their block ranges set here; st
// out: none
//------------------------------------------------------------
template <int OP, bool Q8 = false> void launch_b(mvb_parts_t & c, cudaStream_t st)
{
    // more than 8 input rows (one tile): two 16-row groups per block, the input values read once for both, when that leaves
    // at least k_rg2_blocks blocks (not gated: its two weights double the registers). H200 matvec_check time_bf16, 64 rows:
    // attn_q 4096 x 2048 21.7 -> 16.6 us, output 151936 x 2048 764 -> 582 us; attn_out 2048 x 4096 (64 blocks) 21.4 -> 25.5
    constexpr uint32_t k_rg2_blocks = 128;
    const uint32_t S = c.p[0].S;
    uint32_t blocks2 = 0;
    for (uint32_t j = 0; j < c.n; j++)
        blocks2 += (c.p[j].n_out + 2 * k_brows - 1) / (2 * k_brows);
    // (from 9 to 16 rows the halved block count costs more than the shared input reads save: H200 Qwen4 decode, 16 rows,
    // 8192 x 2048 130 blocks 18.3 us against 260 blocks at 8 rows 11.9 us; output 248320 x 2048 306 against 245 us)
    const int RG = S > 16 && !is_gated(OP) && blocks2 >= k_rg2_blocks ? 2 : 1;
    c.b0[0] = 0;
    for (uint32_t j = 0; j < c.n; j++)
    {
        const uint32_t rows = QML_CAST(uint32_t, k_brows * RG * (c.is_half[j] ? 2 : 1));
        c.b0[j + 1] = c.b0[j] + (c.p[j].n_out + rows - 1) / rows;
    }
    constexpr bool can_mix = OP == QML_TENSOR_MV_STORE;
    const bool mix = can_mix && (c.is_half[0] | c.is_half[1] | c.is_half[2]);
    c.pf_bytes = pf_bytes_of();   // the L2 prefetch of the first blocks only, within the device's share
    const int KW = mix ? 16 : bw_of(c.p[0].n_out, c.p[0].K);
#define QML_MVB_NT(NT)                                                                                                         \
    (mix ? (RG == 2 ? launch_bk<NT, OP, 16, 2, can_mix, 2, Q8>(c, st) : launch_bk<NT, OP, 16, 1, can_mix, 2, Q8>(c, st))       \
     : RG == 2 ? (KW == 16 ? launch_bk<NT, OP, 16, 2, false, 2, Q8>(c, st) : launch_bk<NT, OP, 8, 2, false, 2, Q8>(c, st))     \
               : (KW == 16 ? launch_bk<NT, OP, 16, 1, false, 2, Q8>(c, st) : launch_bk<NT, OP, 8, 1, false, 2, Q8>(c, st)))
    // compute capability 8.x, calls of up to 16 input rows of one kind of part: the weights staged through shared memory (mvs_k, the
    // same bits; RTX 4090 GDDR6X reads 512-byte runs of a row faster than mvb_k's 64-byte pieces of 8 rows), two stages in
    // flight (about 42 KB a block: two blocks per SM). RTX 4090, us at 1 / 8 rows, mvb_k / mvs_k: 9728 x 2560 gated
    // 116.4 / 108.2, 118.9 / 110.1; 2560 x 9728 60.0 / 55.3, 63.5 / 56.4; 6144 x 2560 37.2 / 36.0, 38.4 / 36.5; 2560 x 4096
    // 24.6 / 24.9, 24.7 / 25.8 (three stages lost there: one block per SM)
    if (!Q8 && S <= 16 && RG == 1 && !mix && is_cc8() && (KW == 16 ? launch_bs_nt<OP, 16>(c, st, S) : launch_bs_nt<OP, 8>(c, st, S)))
        return;                                                    // (mvs_k reads BF16 rows only)
    // decode-sized calls (one 8-row tile, RG 1) with long rows: more pieces in flight (depth_of)
    const bool deep = RG == 1 && depth_of(c.p[0].K, mix ? 8u : QML_CAST(uint32_t, KW), S) == 4;
    if (S <= 8 && deep)
        mix ? launch_bk<1, OP, 16, 1, can_mix, 4, Q8>(c, st)
            : KW == 16 ? launch_bk<1, OP, 16, 1, false, 4, Q8>(c, st) : launch_bk<1, OP, 8, 1, false, 4, Q8>(c, st);
    else if (S <= 8)
        QML_MVB_NT(1);
    else if (S <= 16)
        QML_MVB_NT(2);
    else if (S <= 32)
        QML_MVB_NT(4);
    else
        QML_MVB_NT(8);
#undef QML_MVB_NT
}

//------------------------------------------------------------
//Func : type_ok
//  in: type; K — values per row
// out: true when the type is decoded here (fp32 path or int8 path) and K holds whole 32-value groups of it
//------------------------------------------------------------
bool type_ok(int type, uint32_t K)
{
    uint32_t bytes = 0, values = 0;
    if (!qml_tensor_dequant_block(type, &bytes, &values) && !qml_tensor_decode_block(type, &bytes, &values))
        return false;
    return K && K % 32 == 0 && K % values == 0;
}
//------------------------------------------------------------
//Func : head_mv_k
//block = 8 weight rows of one head (blockIdx.y), a warp each: lane l keeps values l, l + 32, ... of its row (Q8_0: value l of
//each 32-value block), then for every input row the products, the warp's butterfly sum, lane 0 writes
//  in: p
// out: p.out
//------------------------------------------------------------
__global__ void __launch_bounds__(256) head_mv_k(const qml_tensor_head_mv_t p)
{
    qml_tensor_griddep_wait();
    const uint32_t lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), h = blockIdx.y, nk = p.K / 32;
    if (row >= p.n_out)
        return;
    const uint8_t * wr = QML_PTR_CAST(const uint8_t *, p.w) + h * p.nb2 + row * p.nb1;
    float wv[16];
#pragma unroll
    for (uint32_t i = 0; i < 16; i++)
    {
        float v = 0.f;
        if (i < nk)
        {
            const uint32_t k = i * 32 + lane;
            switch (p.w_type)
            {
            case QML_TENSOR_T_F32: v = (QML_PTR_CAST(const float *, wr))[k]; break;
            case QML_TENSOR_T_F16: v = __half2float((QML_PTR_CAST(const __half *, wr))[k]); break;
            case QML_TENSOR_T_BF16: v = __uint_as_float(QML_CAST(uint32_t, (QML_PTR_CAST(const uint16_t *, wr))[k]) << 16); break;
            default:                                           // Q8_0: 34-byte blocks, f16 scale then 32 int8 codes
            {
                const uint8_t * b = wr + i * 34;
                v = __half2float(*QML_PTR_CAST(const __half *, b)) * QML_CAST(float, QML_CAST(int8_t, b[2 + lane]));
            }
            }
        }
        wv[i] = v;
    }
    for (uint32_t s = 0; s < p.S; s++)
    {
        const float * x = p.x + s * p.x_rs + h * p.x_hs;
        float acc = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 16; i++)
            if (i < nk)
                acc = __fmaf_rn(wv[i], x[i * 32 + lane], acc);
        acc = warp_sum(acc);
        if (lane == 0)
            p.out[s * p.out_rs + h * p.out_hs + row] = acc;
    }
}

} // namespace

//------------------------------------------------------------
//Func : qml_tensor_matvec
//out[s] (=, +=) W x[s] (+ bias), or silu(W x[s]) * (W2 x[s]), for S input rows on the GGUF blocks of W
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch, nothing written), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_matvec(const qml_tensor_mv_t * p, cudaStream_t st)
{
    if (!p || !p->w || (!p->x && !p->xq) || !p->out || !p->n_out || !p->S || p->S > QML_TENSOR_MV_MAX_S || !type_ok(p->w_type, p->K) ||
        p->op > QML_TENSOR_MV_RELU2 || (p->op == QML_TENSOR_MV_SITUGLU && (!(p->act_beta > 0.0f) || !(p->act_value_beta > 0.0f))) || (is_gated(p->op) && (!p->w2 || p->bias)) || (!p->xq && p->x_rs < p->K) || p->out_rs < p->n_out ||
        (!p->xq && (p->x_rs % 4 || (QML_PTR_CAST(uintptr_t, p->x)) % 16)) || p->K % 8 || (p->xq && p->norm_w) || p->mma_order > 1 ||
        (p->out_type != QML_TENSOR_T_F32 && (p->out_type != QML_TENSOR_T_BF16 || p->op == QML_TENSOR_MV_ADD || p->xq || p->w_type != QML_TENSOR_T_BF16 ||
                                          !p->mma_min_s || p->S < p->mma_min_s)))
        return QML_TENSOR_E_ARG;
    if (p->w_type == QML_TENSOR_T_E8FP4)
        return e8fp4_matvec(p, st);
    if (p->w_type == QML_TENSOR_T_NVFP4_LR)
        return nvfp4_lr_matvec(p, st);
    if (p->op == QML_TENSOR_MV_RELU2)
    {
        // ReLU^2 on the one-row kernel only (matvec_xr_k's store) and on matvec_q8r_k; refused before any launch elsewhere
        if (p->xq || p->w2 || p->out_type != QML_TENSOR_T_F32 || (p->mma_min_s && p->S >= p->mma_min_s) ||
            !(p->w_type == QML_TENSOR_T_BF16  ? xr_launch<QML_TENSOR_T_BF16, QML_TENSOR_MV_RELU2>(*p, 0, 1, st)
              : p->w_type == QML_TENSOR_T_Q8_0R ? q8r_launch<QML_TENSOR_MV_RELU2>(p, 1, st)
                                                : p->w_type == QML_TENSOR_T_F16 && xr_launch<QML_TENSOR_T_F16, QML_TENSOR_MV_RELU2>(*p, 0, 1, st)))
            return QML_TENSOR_E_ARG;
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (p->xq)
    {
        // int8 inputs: the quantized types (the 16-byte loads of Q4_K / Q5_K need 16-byte aligned rows)
        if (!p->xd || !p->xs || QML_PTR_CAST(uintptr_t, p->xq) % 16 || ((p->w_type == QML_TENSOR_T_Q4_K || p->w_type == QML_TENSOR_T_Q5_K) && (p->nb1 % 16 || QML_PTR_CAST(uintptr_t, p->w) % 16)))
            return QML_TENSOR_E_ARG;
        switch (p->w_type)
        {
        case QML_TENSOR_T_Q4_0: launch_q<QML_TENSOR_T_Q4_0>(*p, st); break;
        case QML_TENSOR_T_Q8_0: launch_q<QML_TENSOR_T_Q8_0>(*p, st); break;
        case QML_TENSOR_T_MXFP4: launch_q<QML_TENSOR_T_MXFP4>(*p, st); break;
        case QML_TENSOR_T_Q3_K: launch_q<QML_TENSOR_T_Q3_K>(*p, st); break;
        case QML_TENSOR_T_Q4_K: launch_q<QML_TENSOR_T_Q4_K>(*p, st); break;
        case QML_TENSOR_T_Q5_K: launch_q<QML_TENSOR_T_Q5_K>(*p, st); break;
        case QML_TENSOR_T_Q6_K: launch_q<QML_TENSOR_T_Q6_K>(*p, st); break;
        case QML_TENSOR_T_Q3_KR: launch_q<QML_TENSOR_T_Q3_KR>(*p, st); break;
        case QML_TENSOR_T_IQ2_XXS: launch_q<QML_TENSOR_T_IQ2_XXS>(*p, st); break;
        case QML_TENSOR_T_IQ3_XXS: launch_q<QML_TENSOR_T_IQ3_XXS>(*p, st); break;
        case QML_TENSOR_T_IQ3_S: launch_q<QML_TENSOR_T_IQ3_S>(*p, st); break;
        case QML_TENSOR_T_IQ4_XS: launch_q<QML_TENSOR_T_IQ4_XS>(*p, st); break;
        default: return QML_TENSOR_E_ARG;
        }
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    // Q8_0R from mma_min_s rows (the caller's choice: batch invariance off) on the BF16 tensor-core path, the weights' values
    // rounded to bf16 as they load (mvb_k with load_q8w); storing or adding, not gated, no second weight
    const bool q8_mma = p->w_type == QML_TENSOR_T_Q8_0R && p->mma_min_s && p->S >= p->mma_min_s && !p->w2 &&
                        (p->op == QML_TENSOR_MV_STORE || p->op == QML_TENSOR_MV_ADD) && p->K % 32 == 0 &&
                        !q8m_tiles<QML_TENSOR_MV_STORE>(p->n_out, p->K, p->S);   // (matvec_q8m_k: faster, and matvec_q8r_k's bits)
    if (p->w_type == QML_TENSOR_T_Q8_0R && !q8_mma)
    {
        // fp32 rows times the decode copy of Q8_0 by dp4a (matvec_q8r_k); refused before any launch where it does not run
        if (!(p->op == QML_TENSOR_MV_ADD ? q8r_launch<QML_TENSOR_MV_ADD>(p, 1, st) : p->op == QML_TENSOR_MV_STORE && q8r_launch<QML_TENSOR_MV_STORE>(p, 1, st)))
            return QML_TENSOR_E_ARG;
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if ((p->w_type == QML_TENSOR_T_BF16 && p->mma_min_s && p->S >= p->mma_min_s) || q8_mma)
    {
        // BF16 weights on tensor cores: whole 16-byte pieces of every row
        if (p->nb1 % 16 || QML_PTR_CAST(uintptr_t, p->w) % 16 || (p->w2 && QML_PTR_CAST(uintptr_t, p->w2) % 16))
            return QML_TENSOR_E_ARG;
        // batch_invariant 0, a storing call of up to 8 rows without norm on long rows: K split over a cluster (mvb_split_k)
        if (!q8_mma && p->any_order && p->op == QML_TENSOR_MV_STORE && p->S <= 8 && !p->norm_w && !p->w2 && p->K % 32 == 0 && split_gain(*p))
        {
            // 8 warps a CTA, 2 pieces in flight (16 warps, 4 pieces, 3 or 4 CTAs: 1 to 14 us slower at these sizes)
            launch_split<8, 2>(*p, st);
            return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
        }
        mvb_parts_t c{};
        c.p[0] = *p, c.n = 1;
        if (q8_mma)                                                    // Q8_0R rows: mvb_k's Q8 instances (storing or adding)
            p->op == QML_TENSOR_MV_ADD ? launch_b<QML_TENSOR_MV_ADD, true>(c, st) : launch_b<QML_TENSOR_MV_STORE, true>(c, st);
        else if (p->op == QML_TENSOR_MV_ADD)
            launch_b<QML_TENSOR_MV_ADD>(c, st);
        else if (p->op == QML_TENSOR_MV_SWIGLU)
            launch_b<QML_TENSOR_MV_SWIGLU>(c, st);
        else if (p->op == QML_TENSOR_MV_GEGLU)
            launch_b<QML_TENSOR_MV_GEGLU>(c, st);
        else if (p->op == QML_TENSOR_MV_SITUGLU)
            launch_b<QML_TENSOR_MV_SITUGLU>(c, st);
        else
            launch_b<QML_TENSOR_MV_STORE>(c, st);
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    switch (p->w_type)
    {
    case QML_TENSOR_T_F32: launch_type<QML_TENSOR_T_F32>(*p, st); break;
    case QML_TENSOR_T_F16: launch_type<QML_TENSOR_T_F16>(*p, st); break;
    case QML_TENSOR_T_BF16: launch_type<QML_TENSOR_T_BF16>(*p, st); break;
    case QML_TENSOR_T_Q4_0: launch_type<QML_TENSOR_T_Q4_0>(*p, st); break;
    case QML_TENSOR_T_Q8_0: launch_type<QML_TENSOR_T_Q8_0>(*p, st); break;
    case QML_TENSOR_T_MXFP4: launch_type<QML_TENSOR_T_MXFP4>(*p, st); break;
    case QML_TENSOR_T_Q3_K: launch_type<QML_TENSOR_T_Q3_K>(*p, st); break;
    case QML_TENSOR_T_Q4_K: launch_type<QML_TENSOR_T_Q4_K>(*p, st); break;
    case QML_TENSOR_T_Q5_K: launch_type<QML_TENSOR_T_Q5_K>(*p, st); break;
    case QML_TENSOR_T_Q6_K: launch_type<QML_TENSOR_T_Q6_K>(*p, st); break;
    default: return QML_TENSOR_E_ARG;
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_matvec3
//up to three int8-input calls on the same input rows in one launch per chunk of input rows (mvq3_k): each part's rows the
//same bits as qml_tensor_matvec of that part alone
//  in: parts — n calls with the same S, K, xq / xd / xs, op QML_TENSOR_MV_STORE, quantized types; n — 1 .. 3; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_matvec3(const qml_tensor_mv_t * parts, uint32_t n, cudaStream_t st)
{
    if (!parts || n < 1 || n > 3)
        return QML_TENSOR_E_ARG;
    for (uint32_t j = 0; j < n; j++)
        if (parts[j].out_type != QML_TENSOR_T_F32)    // fp32 rows only
            return QML_TENSOR_E_ARG;
    // one fp32 input row of F16 / BF16 weights (matvec_xr_k's calls): one matvec_xr3_k launch over the parts' rows
    if (!parts[0].xq && parts[0].S == 1 &&
        (parts[0].w_type == QML_TENSOR_T_BF16 ? xr3_launch<QML_TENSOR_T_BF16>(parts, n, st)
                                              : parts[0].w_type == QML_TENSOR_T_F16 && xr3_launch<QML_TENSOR_T_F16>(parts, n, st)))
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    // fp32 rows of QML_TENSOR_T_Q8_0R weights: one matvec_q8r_k launch over the parts' rows per 8 input rows (from mma_min_s rows
    // the tensor-core path below)
    uint32_t rows = 0;
    for (uint32_t j = 0; j < n; j++)
        rows += parts[j].n_out;
    if (!parts[0].xq && parts[0].w_type == QML_TENSOR_T_Q8_0R &&
        (!(parts[0].mma_min_s && parts[0].S >= parts[0].mma_min_s) || q8m_tiles<QML_TENSOR_MV_STORE>(rows, parts[0].K, parts[0].S)))
        return q8r_launch<QML_TENSOR_MV_STORE>(parts, n, st) ? (cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA) : QML_TENSOR_E_ARG;
    if (!parts[0].xq && (parts[0].w_type == QML_TENSOR_T_BF16 || parts[0].w_type == QML_TENSOR_T_Q8_0R) && parts[0].mma_min_s && parts[0].S >= parts[0].mma_min_s)
    {
        // BF16 weights (or Q8_0R rows rounded to bf16 as they load) on tensor cores: fp32 rows, the norm and op of part 0 for all
        for (uint32_t j = 0; j < n; j++)
        {
            const qml_tensor_mv_t & p = parts[j];
            if (!p.w || !p.out || p.xq || p.w2 || p.w_type != parts[0].w_type || p.op != QML_TENSOR_MV_STORE || !p.n_out || p.S != parts[0].S ||
                p.S > QML_TENSOR_MV_MAX_S || p.K != parts[0].K || !p.K || p.K % 32 || p.x != parts[0].x || p.x_rs != parts[0].x_rs ||
                p.x_rs < p.K || p.x_rs % 4 || QML_PTR_CAST(uintptr_t, p.x) % 16 || p.norm_w != parts[0].norm_w || p.out_rs < p.n_out || p.nb1 % 16 ||
                QML_PTR_CAST(uintptr_t, p.w) % 16 || p.mma_min_s != parts[0].mma_min_s)
                return QML_TENSOR_E_ARG;
        }
        const bool q8 = parts[0].w_type == QML_TENSOR_T_Q8_0R;          // (every part the same type: checked above)
        // parts of both warp counts at up to k_mix_rows input rows: one 16-warp launch with the 8-warp parts' blocks in
        // pairs (is_half), so no part waits for another part's kernel; each part's bits stay those of the part alone
        constexpr uint32_t k_mix_rows = 32;
        bool has_w8 = false, has_w16 = false;
        for (uint32_t j = 0; j < n; j++)
            (bw_of(parts[j].n_out, parts[j].K) == 8 ? has_w8 : has_w16) = true;
        if (has_w8 && has_w16 && parts[0].S <= k_mix_rows)
        {
            mvb_parts_t c{};
            for (uint32_t j = 0; j < n; j++)
                c.is_half[c.n] = bw_of(parts[j].n_out, parts[j].K) == 8, c.p[c.n++] = parts[j];
            q8 ? launch_b<QML_TENSOR_MV_STORE, true>(c, st) : launch_b<QML_TENSOR_MV_STORE>(c, st);
        }
        else
            // one launch per warp count (bw_of of each part's rows)
            for (int kw : { 8, 16 })
            {
                mvb_parts_t c{};
                for (uint32_t j = 0; j < n; j++)
                    if (bw_of(parts[j].n_out, parts[j].K) == kw)
                        c.p[c.n++] = parts[j];
                if (c.n)
                    q8 ? launch_b<QML_TENSOR_MV_STORE, true>(c, st) : launch_b<QML_TENSOR_MV_STORE>(c, st);
            }
        return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
    }
    if (use_mma(parts[0]))
    {
        // tensor cores: each part its own launch (the same bits as qml_tensor_matvec of that part)
        for (uint32_t j = 0; j < n; j++)
        {
            if (parts[j].op != QML_TENSOR_MV_STORE || parts[j].S != parts[0].S)
                return QML_TENSOR_E_ARG;
            const qml_tensor_status_t r = qml_tensor_matvec(&parts[j], st);
            if (r != QML_TENSOR_OK)
                return r;
        }
        return QML_TENSOR_OK;
    }
    mv3_t c{};
    c.n = n;
    const bool stage_off = !qml_env_flag(QML_ENV_NK_MV_STAGE, 1) || is_cc80();
    uint64_t blocks = 0;
    for (uint32_t j = 0; j < n; j++)
    {
        const qml_tensor_mv_t & p = parts[j];
        uint32_t bytes = 0, values = 0;
        if (!p.w || !p.out || !p.xq || !p.xd || !p.xs || p.w2 || p.op != QML_TENSOR_MV_STORE || p.norm_w || !p.n_out || !p.S ||
            p.S > QML_TENSOR_MV_MAX_S || !p.K || p.K % 32 || p.S != parts[0].S || p.K != parts[0].K || p.xq != parts[0].xq ||
            p.xd != parts[0].xd || p.xs != parts[0].xs || p.w_type == QML_TENSOR_T_F32 || p.w_type == QML_TENSOR_T_F16 || p.w_type == QML_TENSOR_T_BF16 ||
            !qml_tensor_decode_block(p.w_type, &bytes, &values) || p.K % values || p.out_rs < p.n_out || QML_PTR_CAST(uintptr_t, p.xq) % 16 ||
            ((p.w_type == QML_TENSOR_T_Q4_K || p.w_type == QML_TENSOR_T_Q5_K) && (QML_PTR_CAST(uintptr_t, p.w) % 16 || p.nb1 % 16)))
            return QML_TENSOR_E_ARG;
        const uint32_t rowb = p.K / values * bytes;
        const size_t sb = stage_bytes(rowb);
        // (Q4_K not staged here: RTX 4090 Muse Glimmer Q | gate, K, V staged 18.03 against 17.84 ms a token)
        if (bytes % 4 != 0 && 4 * sb <= 48 * 1024 && p.S == 1 && !stage_off)
            c.staged |= 1u << j, c.stage_stride = std::max<uint32_t>(c.stage_stride, QML_CAST(uint32_t, sb));
        c.part[j] = p;
        blocks += (p.n_out + 3) / 4;
    }
    const uint32_t S = parts[0].S;
    for (uint32_t s0 = 0; s0 < S; s0 += k_chunk)
    {
        const uint32_t ns = S - s0 < QML_CAST(uint32_t, k_chunk) ? S - s0 : QML_CAST(uint32_t, k_chunk);
        const size_t sm = QML_CAST(size_t, 4) * c.stage_stride;
        if (ns == 1)
            qml_tensor_launch(mvq3_k<1>, dim3(QML_CAST(unsigned, blocks)), dim3(128), sm, st, c, s0, ns);
        else if (ns <= 4)
            qml_tensor_launch(mvq3_k<4>, dim3(QML_CAST(unsigned, blocks)), dim3(128), sm, st, c, s0, ns);
        else
            qml_tensor_launch(mvq3_k<8>, dim3(QML_CAST(unsigned, blocks)), dim3(128), sm, st, c, s0, ns);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_embed_rows
//the table rows of n token ids (device), decoded to fp32 and scaled
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_embed_rows(const qml_tensor_embed_t * p, cudaStream_t st)
{
    if (!p || !p->table || !p->ids || !p->out || !p->n_vocab ||
        !(type_ok(p->table_type, p->E) || (p->table_type == QML_TENSOR_T_IQ4_NL && p->E && p->E % 32 == 0)))
        return QML_TENSOR_E_ARG;
    if (!p->n)
        return QML_TENSOR_OK;
    const dim3 grid(p->n), block(128);
    switch (p->table_type)
    {
    case QML_TENSOR_T_F32: qml_tensor_launch(embed_k<QML_TENSOR_T_F32>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_F16: qml_tensor_launch(embed_k<QML_TENSOR_T_F16>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_BF16: qml_tensor_launch(embed_k<QML_TENSOR_T_BF16>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_Q4_0: qml_tensor_launch(embed_k<QML_TENSOR_T_Q4_0>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_Q8_0: qml_tensor_launch(embed_k<QML_TENSOR_T_Q8_0>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_IQ4_NL: qml_tensor_launch(embed_k<QML_TENSOR_T_IQ4_NL>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_MXFP4: qml_tensor_launch(embed_k<QML_TENSOR_T_MXFP4>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_Q3_K: qml_tensor_launch(embed_k<QML_TENSOR_T_Q3_K>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_Q4_K: qml_tensor_launch(embed_k<QML_TENSOR_T_Q4_K>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_Q5_K: qml_tensor_launch(embed_k<QML_TENSOR_T_Q5_K>, dim3(grid), dim3(block), 0, st, *p); break;
    case QML_TENSOR_T_Q6_K: qml_tensor_launch(embed_k<QML_TENSOR_T_Q6_K>, dim3(grid), dim3(block), 0, st, *p); break;
    default: return QML_TENSOR_E_ARG;
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_quant_rows
//S rows of K fp32 values (optionally RMS-normed first) as int8 codes per 32-value group with the group's scale and sum
//(the inputs of qml_tensor_matvec's int8 path)
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_quant_rows(const qml_tensor_quant_t * p, cudaStream_t st)
{
    if (!p || !p->x || !p->q || !p->d || !p->s || !p->S || !p->K || p->K % 32 || p->x_rs < p->K)
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(quant_k, dim3(dim3(p->S, (p->K / 32 + 7) / 8)), dim3(256), 0, st, *p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_head_mv
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_head_mv(const qml_tensor_head_mv_t * p, cudaStream_t st)
{
    if (!p || !p->w || !p->x || !p->out || !p->H || !p->n_out || !p->S || !p->K || p->K % 32 || p->K > 512 || p->H > 65535 ||
        (p->w_type != QML_TENSOR_T_F32 && p->w_type != QML_TENSOR_T_F16 && p->w_type != QML_TENSOR_T_BF16 && p->w_type != QML_TENSOR_T_Q8_0) ||
        (p->w_type == QML_TENSOR_T_Q8_0 && p->nb1 < QML_CAST(uint64_t, p->K) / 32 * 34))
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(head_mv_k, dim3((p->n_out + 7) / 8, p->H), dim3(256), 0, st, *p);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
