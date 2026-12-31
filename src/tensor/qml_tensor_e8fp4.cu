// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_e8fp4.cu — QML_TENSOR_T_E8FP4 weights (SubFP4 checkpoints: 16-bit E8 lattice codes of 8 values, a 2-bit
// scale per 16 values, an fp32 scale per row, the input rotated by signs and a Hadamard transform per 128 values): the decode
// step's matvec and the conversion to bf16 rows. A code times 8 input values is two table reads and two 4-way byte dot
// products: the bits 7 .. 15 of the code pick 8 signed bytes that do not depend on the input, the bits 0 .. 6 and 15 pick 8
// bytes made of the input's int8 codes (256 entries a code column), and the dot product of both is the exact product.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_e8fp4.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>

namespace
{
constexpr uint32_t k_col = 128;               // values of a column chunk: one Hadamard block, 16 codes
constexpr uint32_t k_codes = k_col / 8;
constexpr uint32_t k_unit = 512;              // rows a work unit = threads of a block
constexpr uint32_t k_blocks = 160;             // at most this many blocks (cores used) of a run
constexpr uint32_t k_pair_cost = 4;            // a pair of Q8_0 rows in quarters of a work unit (split_units)
constexpr uint32_t k_stages = 5;               // products of a run
constexpr int k_e0 = -23;                     // the row sums' unit is 2 ^ k_e0 (int64; an input scale m 2 ^ e, m 128 .. 255)
constexpr int k_e_max = 4;                    // e <= k_e_max: 80 x 127 x 128 values x 255 x 2 ^ 27 x 156 chunks < 2 ^ 63

// the input-free factors of a code, 4 signed bits each (values 0 .. 3 in the bytes' high halves, 4 .. 7 in the low ones): entry (bits 7 .. 14) << 1 | bit 15
__device__ const uint32_t k_code_tab[512] = {
    0x11181211u, 0x00000000u, 0xf1181e1fu, 0x22020200u, 0xf1181231u, 0x22020002u, 0x11181e3fu, 0x22000202u, 0xf11812f1u, 0x02220200u,
    0x11181effu, 0x02220002u, 0x111812d1u, 0x22200200u, 0xf1181edfu, 0x02020202u, 0xf1183211u, 0x02200202u, 0x11183e1fu, 0x22220202u,
    0x11183231u, 0x22e20202u, 0xf1183e3fu, 0x2222020eu, 0x111832f1u, 0x22e2020eu, 0xf1183effu, 0x22022202u, 0xf11832d1u, 0x2202e202u,
    0x11183edfu, 0x2202220eu, 0xf118f211u, 0x2202e20eu, 0x1118fe1fu, 0x02222202u, 0x1118f231u, 0x0222e202u, 0xf118fe3fu, 0x0222220eu,
    0x1118f2f1u, 0x0222e20eu, 0xf118feffu, 0x222222e2u, 0xf118f2d1u, 0x24020202u, 0x1118fedfu, 0x2402020eu, 0x1118d211u, 0x22040202u,
    0xf118de1fu, 0x2204020eu, 0xf118d231u, 0x22020402u, 0x1118de3fu, 0x2202040eu, 0xf118d2f1u, 0x22020204u, 0x1118deffu, 0x2202020cu,
    0x1118d2d1u, 0x42020202u, 0xf118dedfu, 0x4202020eu, 0xf1381211u, 0x04220202u, 0x11381e1fu, 0x0422020eu, 0x11381231u, 0x02240202u,
    0xf1381e3fu, 0x0224020eu, 0x113812f1u, 0x02220402u, 0xf1381effu, 0x0222040eu, 0xf13812d1u, 0x02220204u, 0x11381edfu, 0x0222020cu,
    0x11383211u, 0x24220200u, 0xf1383e1fu, 0x24e20200u, 0xf1383231u, 0x22240200u, 0x11383e3fu, 0x22e40200u, 0xf13832f1u, 0x22220400u,
    0x11383effu, 0x22e20400u, 0x113832d1u, 0x24220002u, 0xf1383edfu, 0x24e20002u, 0x1138f211u, 0x22240002u, 0xf138fe1fu, 0x22e40002u,
    0xf138f231u, 0x24200202u, 0x1138fe3fu, 0x24e00202u, 0xf138f2f1u, 0x22200402u, 0x1138feffu, 0x22e00402u, 0x1138f2d1u, 0x22220004u,
    0xf138fedfu, 0x22e20004u, 0xf138d211u, 0x22200204u, 0x1138de1fu, 0x22e00204u, 0x1138d231u, 0x42220200u, 0xf138de3fu, 0x42e20200u,
    0x1138d2f1u, 0x42220002u, 0xf138deffu, 0x42e20002u, 0xf138d2d1u, 0x42200202u, 0x1138dedfu, 0x42e00202u, 0xf1f81211u, 0x02420202u,
    0x11f81e1fu, 0x0242020eu, 0x11f81231u, 0x22420200u, 0xf1f81e3fu, 0x22c20200u, 0x11f812f1u, 0x22420002u, 0xf1f81effu, 0x22c20002u,
    0xf1f812d1u, 0x22400202u, 0x11f81edfu, 0x22c00202u, 0x11f83211u, 0x24022200u, 0xf1f83e1fu, 0x2402e200u, 0xf1f83231u, 0x22042200u,
    0x11f83e3fu, 0x2204e200u, 0xf1f832f1u, 0x22022400u, 0x11f83effu, 0x2202e400u, 0x11f832d1u, 0x24022002u, 0xf1f83edfu, 0x2402e002u,
    0x11f8f211u, 0x22042002u, 0xf1f8fe1fu, 0x2204e002u, 0xf1f8f231u, 0x24002202u, 0x11f8fe3fu, 0x2400e202u, 0xf1f8f2f1u, 0x22022004u,
    0x11f8feffu, 0x2202e004u, 0x11f8f2d1u, 0x42022200u, 0xf1f8fedfu, 0x4202e200u, 0xf1f8d211u, 0x42022002u, 0x11f8de1fu, 0x4202e002u,
    0x11f8d231u, 0x04202202u, 0xf1f8de3fu, 0x24222202u, 0x11f8d2f1u, 0x2422e202u, 0xf1f8deffu, 0x24e22202u, 0xf1f8d2d1u, 0x24e2e202u,
    0x11f8dedfu, 0x2422220eu, 0x11d81211u, 0x2422e20eu, 0xf1d81e1fu, 0x24e2220eu, 0xf1d81231u, 0x24e2e20eu, 0x11d81e3fu, 0x22242202u,
    0xf1d812f1u, 0x2224e202u, 0x11d81effu, 0x22e42202u, 0x11d812d1u, 0x22e4e202u, 0xf1d81edfu, 0x2224220eu, 0xf1d83211u, 0x2224e20eu,
    0x11d83e1fu, 0x22e4220eu, 0x11d83231u, 0x22e4e20eu, 0xf1d83e3fu, 0x22222402u, 0x11d832f1u, 0x2222e402u, 0xf1d83effu, 0x22e22402u,
    0xf1d832d1u, 0x22e2e402u, 0x11d83edfu, 0x2222240eu, 0xf1d8f211u, 0x2222e40eu, 0x11d8fe1fu, 0x22e2240eu, 0x11d8f231u, 0x22e2e40eu,
    0xf1d8fe3fu, 0x22222204u, 0x11d8f2f1u, 0x2222e204u, 0xf1d8feffu, 0x22e22204u, 0xf1d8f2d1u, 0x22e2e204u, 0x11d8fedfu, 0x2222220cu,
    0x11d8d211u, 0x2222e20cu, 0xf1d8de1fu, 0x22e2220cu, 0xf1d8d231u, 0x22e2e20cu, 0x11d8de3fu, 0x42222202u, 0xf1d8d2f1u, 0x4222e202u,
    0x11d8deffu, 0x42e22202u, 0x11d8d2d1u, 0x42e2e202u, 0xf1d8dedfu, 0x4222220eu, 0xd1181211u, 0x4222e20eu, 0x31181e1fu, 0x42e2220eu,
    0x31181231u, 0x42e2e20eu, 0xd1181e3fu, 0x22422202u, 0x311812f1u, 0x2242e202u, 0xd1181effu, 0x22c22202u, 0xd11812d1u, 0x22c2e202u,
    0x31181edfu, 0x2242220eu, 0x31183211u, 0x2242e20eu, 0xd1183e1fu, 0x22c2220eu, 0xd1183231u, 0x22c2e20eu, 0x31183e3fu, 0x22224202u,
    0xd11832f1u, 0x2222c202u, 0x31183effu, 0x22e24202u, 0x311832d1u, 0x22e2c202u, 0xd1183edfu, 0x2222420eu, 0x3118f211u, 0x2222c20eu,
    0xd118fe1fu, 0x22e2420eu, 0xd118f231u, 0x22e2c20eu, 0x3118fe3fu, 0x24040200u, 0xd118f2f1u, 0x24020400u, 0x3118feffu, 0x22040400u,
    0x3118f2d1u, 0x24040002u, 0xd118fedfu, 0x24000402u, 0xd118d211u, 0x24020004u, 0x3118de1fu, 0x22040004u, 0x3118d231u, 0x24000204u,
    0xd118de3fu, 0x22000404u, 0x3118d2f1u, 0x44020200u, 0xd118deffu, 0x42040200u, 0xd118d2d1u, 0x42020400u, 0x3118dedfu, 0x44020002u,
    0x31381211u, 0x42040002u, 0xd1381e1fu, 0x44000202u, 0xd1381231u, 0x42000402u, 0x31381e3fu, 0x42020004u, 0xd13812f1u, 0x42000204u,
    0x31381effu, 0x04240200u, 0x313812d1u, 0x04220400u, 0xd1381edfu, 0x02240400u, 0xd1383211u, 0x04240002u, 0x31383e1fu, 0x04220004u,
    0x31383231u, 0x02240004u, 0xd1383e3fu, 0x24200400u, 0x313832f1u, 0x24200004u, 0xd1383effu, 0x44200200u, 0xd13832d1u, 0x42200400u,
    0x31383edfu, 0x44200002u, 0xd138f211u, 0x02420400u, 0x3138fe1fu, 0x04420002u, 0x3138f231u, 0x02440002u, 0xd138fe3fu, 0x02420004u,
    0x3138f2f1u, 0x24400200u, 0xd138feffu, 0x22400400u, 0xd138f2d1u, 0x42400200u, 0x3138fedfu, 0x22222200u, 0x3138d211u, 0x2222e200u,
    0xd138de1fu, 0x22e22200u, 0xd138d231u, 0x22e2e200u, 0x3138de3fu, 0x04020200u, 0xd138d2f1u, 0x02040200u, 0x3138deffu, 0x02020400u,
    0x3138d2d1u, 0x04020002u, 0xd138dedfu, 0x02040002u, 0x31f81211u, 0x04000202u, 0xd1f81e1fu, 0x02000402u, 0xd1f81231u, 0x02020004u,
    0x31f81e3fu, 0x02000204u, 0xd1f812f1u, 0x24020000u, 0x31f81effu, 0x22040000u, 0x31f812d1u, 0x24000200u, 0xd1f81edfu, 0x22000400u,
    0xd1f83211u, 0x24000002u, 0x31f83e1fu, 0x22000004u, 0x31f83231u, 0x42020000u, 0xd1f83e3fu, 0x42000200u, 0x31f832f1u, 0x42000002u,
    0xd1f83effu, 0x04200200u, 0xd1f832d1u, 0x02200400u, 0x31f83edfu, 0x04200002u, 0xd1f8f211u, 0x02020000u, 0x31f8fe1fu, 0x02000200u,
    0x31f8f231u, 0x02000002u, 0xd1f8fe3fu, 0x04040202u, 0x31f8f2f1u, 0x04020402u, 0xd1f8feffu, 0x02040402u, 0xd1f8f2d1u, 0x04020204u,
    0x31f8fedfu, 0x02040204u, 0x31f8d211u, 0x02020404u, 0xd1f8de1fu, 0x04200402u, 0xd1f8d231u, 0x04200204u, 0x31f8de3fu, 0x02200404u,
    0xd1f8d2f1u, 0x04400202u, 0x31f8deffu, 0x02400402u, 0x31f8d2d1u, 0x02400204u, 0xd1f8dedfu, 0x24240202u, 0xd1d81211u, 0x24e40202u,
    0x31d81e1fu, 0x2424020eu, 0x31d81231u, 0x24e4020eu, 0xd1d81e3fu, 0x24220402u, 0x31d812f1u, 0x24e20402u, 0xd1d81effu, 0x2422040eu,
    0xd1d812d1u, 0x24e2040eu, 0x31d81edfu, 0x22240402u, 0x31d83211u, 0x22e40402u, 0xd1d83e1fu, 0x2224040eu, 0xd1d83231u, 0x22e4040eu,
    0x31d83e3fu, 0x24220204u, 0xd1d832f1u, 0x24e20204u, 0x31d83effu, 0x2422020cu, 0x31d832d1u, 0x24e2020cu, 0xd1d83edfu, 0x22240204u,
    0x31d8f211u, 0x22e40204u, 0xd1d8fe1fu, 0x2224020cu, 0xd1d8f231u, 0x22e4020cu, 0x31d8fe3fu, 0x22220404u, 0xd1d8f2f1u, 0x22e20404u,
    0x31d8feffu, 0x2222040cu, 0x31d8f2d1u, 0x22e2040cu, 0xd1d8fedfu, 0x44220202u, 0xd1d8d211u, 0x44e20202u, 0x31d8de1fu, 0x4422020eu,
    0x31d8d231u, 0x44e2020eu, 0xd1d8de3fu, 0x42240202u, 0x31d8d2f1u, 0x42e40202u, 0xd1d8deffu, 0x4224020eu, 0xd1d8d2d1u, 0x42e4020eu,
    0x31d8dedfu, 0x42220402u,
};
// sign words of the codes with bit 15 set: bit i set, value i negative
__constant__ const uint8_t k_sign_tab[16] = { 0, 255, 170, 85, 204, 51, 102, 153, 240, 15, 90, 165, 60, 195, 150, 105 };

//------------------------------------------------------------
//Type : e8_mat_t — the sections of a weight of n rows of k values (tensor/qml_tensor_e8fp4.h)
//------------------------------------------------------------
struct e8_mat_t
{
    const uint4 *              code;      // [chunk][rows / 32][2][32 lanes]: 8 codes a uint4
    const uint16_t *           scale;     // [chunk][row]: 8 x 2 bits
    const float *              alpha;     // [row]
    unsigned long long *       sum;       // [row]: the matvec's int64 sums, 0 between two calls
    const uint32_t *           sign;      // bit per column: 1 negative
    float *                    seg;       // [2][n / 32]: sums of squares of 32 rows each: the results', then those of the h they went into
    uint32_t *                 bar;       // the blocks' arrivals of a run (all_blocks), 0 between two runs
};

//------------------------------------------------------------
//Func : mat_of
//  in: w — weight; n, k
// out: its sections
//------------------------------------------------------------
__host__ __device__ __forceinline__ e8_mat_t mat_of(const void * w, uint32_t n, uint32_t k)
{
    const char * p = QML_CAST(const char *, w);
    const size_t c = QML_CAST(size_t, n) * (k / 4), s = QML_CAST(size_t, n) * (k / 64);
    e8_mat_t m;
    m.code = QML_PTR_CAST(const uint4 *, p), m.scale = QML_PTR_CAST(const uint16_t *, p + c), m.alpha = QML_PTR_CAST(const float *, p + c + s);
    m.sum = QML_PTR_CAST(unsigned long long *, QML_CONST_CAST(char *, p + c + s + QML_CAST(size_t, n) * 4));
    m.sign = QML_PTR_CAST(const uint32_t *, p + c + s + QML_CAST(size_t, n) * 12);
    m.seg = QML_PTR_CAST(float *, QML_CONST_CAST(char *, p + c + s + QML_CAST(size_t, n) * 12 + (k / 8 + 63) / 64 * 64)), m.bar = QML_PTR_CAST(uint32_t *, m.seg + n / 16);
    return m;
}

//------------------------------------------------------------
//Func : hadamard_round
//one of the two rounds (16 x 8) of the unnormalized Sylvester transform of 128 shared values
//  in: x; t — output index (< 128); R — radix, sh — its first bit
// out: value t after the round
//------------------------------------------------------------
template <uint32_t R, uint32_t SH> __device__ __forceinline__ float hadamard_round(const float * x, uint32_t t)
{
    const uint32_t at = t & ~((R - 1) << SH), me = t >> SH;
    float v = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < R; j++)
        v += __uint_as_float(__float_as_uint(x[at | j << SH]) ^ (__popc(j & me) << 31));
    return v;
}

//------------------------------------------------------------
//Func : chunk_scale
//  in: am — a chunk's largest magnitude; e, mul (out) — its scale mul x 2 ^ e >= am / 127, mul 1 .. 255
// out: 1 / the scale
//------------------------------------------------------------
__device__ __forceinline__ float chunk_scale(float am, int & e, int & mul)
{
    const float d = am * (1.0f / 127.0f);
    e = QML_CAST(int, __float_as_uint(d) >> 23) - 127 - 7;               // d in [128, 256) 2 ^ e
    e = e < k_e0 ? k_e0 : e > k_e_max ? k_e_max : e;
    mul = QML_CAST(int, ceilf(d * __uint_as_float(QML_CAST(uint32_t, 127 - e) << 23)));
    if (mul > 255 && e < k_e_max)
        mul = 128, e++;
    mul = mul < 1 ? 1 : mul > 255 ? 255 : mul;
    return __uint_as_float(QML_CAST(uint32_t, 127 - e) << 23) / QML_CAST(float, mul);
}

//------------------------------------------------------------
//Func : neg4
//  in: x — 4 bytes in -127 .. 127; s — 0 / 1 a byte
// out: x with the bytes negated where s is 1
//------------------------------------------------------------
__device__ __forceinline__ uint32_t neg4(uint32_t x, uint32_t s)
{
    const uint32_t y = x ^ (s * 255u), h = 0x80808080u;
    return ((y & ~h) + s) ^ (y & h);
}

//------------------------------------------------------------
//Type : e8_call_t — one matvec launch: one or two weights of the same shape and signs times one input row
//------------------------------------------------------------
struct e8_call_t
{
    e8_mat_t      m[2];
    uint32_t      nm, n, k;
    const float * x, * norm;             // x NULL: the input is silu(g[0]'s results) x g[1]'s, read from their sums
    float         eps;
    const float * ms;                    // [k / 32]: x's sums of squares of 32 values each when known, or NULL
    e8_mat_t      g[2];
    uint32_t      g_n;                   // g's rows (their sums go back to 0 after this product), 0 without g
    const uint8_t * q8[2];               // Q8_0 weights of q8_rows rows of k values times the same normed input (NULL: none)
    uint64_t      q8_nb1;
    uint32_t      q8_rows;
    float *       q8_out[2];
};

//------------------------------------------------------------
//Func : result_of
//  in: m; r — row
// out: the row's result from its sum
//------------------------------------------------------------
__device__ __forceinline__ float result_of(const e8_mat_t & m, uint32_t r)
{
    return QML_CAST(float, QML_CAST(long long, m.sum[r])) * (1.0f / QML_CAST(float, 1u << -k_e0)) * m.alpha[r];
}

//------------------------------------------------------------
//Func : block_sum
//  in: s — a value a thread; buf — shared, a float per warp; t, nt — thread, threads of the block
// out: the block's sum, the same in every thread
//------------------------------------------------------------
__device__ __forceinline__ float block_sum(float s, float * buf, uint32_t t, uint32_t nt)
{
    for (uint32_t o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    __syncthreads();
    if (t % 32 == 0)
        buf[t / 32] = s;
    __syncthreads();
    s = 0.0f;
    for (uint32_t i = 0; i < nt / 32; i++)
        s += buf[i];
    return s;
}

//------------------------------------------------------------
//Type : e8_in_t — a value of the input as read from memory: the numbers it is made of stay apart until value(), so the reads of
//a chunk can be under way while the thread goes on
//------------------------------------------------------------
struct e8_in_t
{
    float     x, a0, a1, norm;            // the value, or the two weights' row scales; the norm's weight
    long long s0, s1;                     // the two weights' row sums
    uint32_t  sign;                       // bit 0

    __device__ __forceinline__ void ask(const e8_call_t & p, uint32_t i)
    {
        if (p.x)
            x = p.x[i];
        else
            s0 = QML_CAST(long long, p.g[0].sum[i]), s1 = QML_CAST(long long, p.g[1].sum[i]), a0 = p.g[0].alpha[i], a1 = p.g[1].alpha[i];
        if (p.norm)
            norm = p.norm[i];
        sign = p.m[0].sign[i / 32] >> (i % 32);
    }
    __device__ __forceinline__ float value(const e8_call_t & p) const
    {
        if (p.x)
            return x;
        const float u = 1.0f / QML_CAST(float, 1u << -k_e0), v = QML_CAST(float, s0) * u * a0;
        return v / (1.0f + expf(-v)) * (QML_CAST(float, s1) * u * a1);
    }
};

//------------------------------------------------------------
//Type : e8_stage_t — a product of a run and what follows it: op 0 the row sums stay (the next stage's g), else out = results
//(QML_TENSOR_MV_STORE, ADD, SWIGLU; + 1), or h: h += the results RMS-normed with post, g's sums back to 0
//------------------------------------------------------------
struct e8_stage_t
{
    e8_call_t     c;
    uint32_t      op;
    float *       out, * h;
    const float * post;
    uint16_t      from[k_blocks + 1];    // the work units of block b: from[b] .. from[b + 1]
};
struct e8_run_t
{
    uint32_t      n, arrivals;            // stages; the arrivals of all blocks at all_blocks (e8_arrivals)
    uint32_t *    bar;
    e8_stage_t    st[k_stages];
    uint16_t      rows[k_blocks + 1];     // the pairs of Q8_0 rows of block b in the products that have them (all the same number)
};
static_assert(sizeof(e8_run_t) <= 4096, "a kernel's parameters");

//------------------------------------------------------------
//Func : split_units
//shares a product's work out so that the blocks finish together: its pairs of Q8_0 rows first, then its chunks x nu work units in order.
//Costs in quarters of a unit: 4 a unit, k_pair_cost a pair
//  in: chunks, nu — column chunks, units of each; rows — pairs (0: rfrom not used); grid — blocks
// out: from, rfrom [grid + 1]: block b's units and rows
//------------------------------------------------------------
void split_units(uint32_t chunks, uint32_t nu, uint32_t rows, uint32_t grid, uint16_t * from, uint16_t * rfrom)
{
    const uint32_t units = chunks * nu;
    const auto fill = [&](uint32_t t)                                    // blocks of at most cost t each: true when they take all
    {
        uint32_t u = 0, r = 0;
        for (uint32_t b = 0; b < grid; b++)
        {
            from[b] = QML_CAST(uint16_t, u);
            if (rows)
                rfrom[b] = QML_CAST(uint16_t, r);
            uint32_t cost = 0;
            for (; r < rows && cost + k_pair_cost <= t; r++)
                cost += k_pair_cost;
            for (; u < units && cost + 4 <= t; u++)
                cost += 4;
        }
        from[grid] = QML_CAST(uint16_t, units);
        if (rows)
            rfrom[grid] = QML_CAST(uint16_t, rows);
        return u == units && r == rows;
    };
    uint32_t t = std::max<uint32_t>(4, (units * 4 + rows * k_pair_cost) / grid);
    while (!fill(t))
        t++;
}

//------------------------------------------------------------
//Func : e8_arrivals
//  in: r
// out: times each block of a run calls all_blocks
//------------------------------------------------------------
uint32_t e8_arrivals(const e8_run_t & r)
{
    uint32_t n = 1;
    for (uint32_t i = 0; i < r.n; i++)
        n += (r.st[i].h ? 2 : 1) + (i + 1 < r.n && (r.st[i].h || r.st[i].op) ? 1 : 0);
    return n;
}

//------------------------------------------------------------
//Func : all_blocks
//every block of the run waits here for the others (cooperative launch: they are all resident); what they wrote before is seen
//after. The counter wraps to 0 with the last arrival of the run, which nobody waits for
//  in: r; t — thread; at (in / out) — the block's arrivals; wait — false for the run's last
//------------------------------------------------------------
__device__ __forceinline__ void all_blocks(const e8_run_t & r, uint32_t t, uint32_t & at, bool wait)
{
    __syncthreads();
    at++;
    if (t == 0)
    {
        uint32_t n;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicInc(r.bar, r.arrivals * gridDim.x - 1);
        do
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(n) : "l"(r.bar) : "memory");
        while (wait && n < at * gridDim.x);
    }
    __syncthreads();
}

//------------------------------------------------------------
//Func : seg_sum
//  in: a — [n] sums of 32 rows; n; buf — shared; t
// out: their sum in one order, the same in every thread and whatever the number of blocks that wrote them
//------------------------------------------------------------
__device__ __forceinline__ float seg_sum(const float * a, uint32_t n, float * buf, uint32_t t)
{
    float s = 0.0f;
    for (uint32_t i = t; i < n; i += k_unit)
        s += a[i];
    return block_sum(s, buf, t, k_unit);
}
__device__ __forceinline__ float warp_sum(float s)
{
    for (uint32_t o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

//------------------------------------------------------------
//Func : e8_run_k
//the stages of a run one after another over the same blocks. A product: work units of 512 rows of a weight and one column chunk,
//split evenly; at a new chunk a block makes the chunk's tables (norm, signs, transform, int8 with the chunk's own scale); int64
//row sums in the weight. The blocks meet after a product and after what follows it; before that each has asked for its next
//weight codes, so the memory works while they wait
//  in: run
//------------------------------------------------------------
__global__ void __launch_bounds__(k_unit) e8_run_k(const e8_run_t run)
{
    extern __shared__ uint64_t sh[];
    uint32_t * const a_tab = QML_PTR_CAST(uint32_t *, sh);
    uint64_t (* const b_tab)[256] = QML_PTR_CAST(uint64_t (*)[256], sh + 256);
    float * const xf = QML_PTR_CAST(float *, sh + 256 + k_codes * 256);
    float * const xg = xf + k_col;
    int8_t * const q = QML_PTR_CAST(int8_t *, xg + k_col);
    __shared__ float ws[k_unit / 32];
    uint4 * const raw = QML_PTR_CAST(uint4 *, q + k_col);               // [2 rows]: Q8_0 blocks
    float * const xn = QML_PTR_CAST(float *, b_tab);                     // [k], with the tables not in use
    const uint32_t t = threadIdx.x, l = t % 32, wp = t / 32;
    uint4 n0{}, n1{};
    uint32_t ns = 0, at = 0;
    // the codes and scales of unit a of a stage
    const auto ask = [&](const e8_call_t & p, uint32_t a)
    {
        const uint32_t nw = (p.n + k_unit - 1) / k_unit, nu = nw * p.nm, c = a / nu, um = a % nu, r = um % nw * k_unit + t;
        if (r >= p.n)
            return;
        const e8_mat_t & m = p.m[um / nw];
        const uint4 * cp = m.code + (QML_CAST(size_t, c) * (p.n / 32) + r / 32) * 64 + r % 32;
        n0 = cp[0], n1 = cp[32], ns = m.scale[QML_CAST(size_t, c) * p.n + r];
    };
    ask(run.st[0].c, run.st[0].from[blockIdx.x]);
    a_tab[t] = k_code_tab[t];
    // a thread's entry of the tables: its sign word's bytes, and for the low code t % 128 the weights of values 0 .. 2, the sign of
    // value 7, whether bit 6 is set
    const uint32_t sw = (t & 1 ? 255 : 0) ^ (t & 2 ? 170 : 0) ^ (t & 4 ? 204 : 0) ^ (t & 8 ? 240 : 0), sg0 = ((sw & 15) * 0x00204081u) & 0x01010101u, sg1 = ((sw >> 4) * 0x00204081u) & 0x01010101u;
    const uint32_t lc = t & 127, lo_n = (__popc(lc) & 1) << 24, lo_6 = lc & 64 ? 255 : 0;
    int lo_w = 0;
#pragma unroll
    for (uint32_t j = 0; j < 3; j++)
        lo_w |= (((lc >> (2 * j)) & 1 ? 3 : 1) * ((lc >> (2 * j + 1)) & 1 ? -1 : 1) & 255) << (8 * j);
    for (uint32_t k = 0; k < run.n; k++)
    {
        const e8_stage_t & g = run.st[k];
        const e8_call_t & p = g.c;
        const bool more = k + 1 < run.n;
        const uint32_t nw = (p.n + k_unit - 1) / k_unit, nu = nw * p.nm;
        uint32_t u = g.from[blockIdx.x];
        const uint32_t u1 = g.from[blockIdx.x + 1];
        e8_in_t in{};
        if (t < k_col && u < u1)
            in.ask(p, u / nu * k_col + t);
        // rs: 1 / sqrt(mean(x ^ 2) + eps) of the whole row, by every block: this thread's part of the sum here, the rest beside the
        // first chunk's transform (which does not depend on it)
        float rs = 1.0f, ss = 0.0f;
        bool rs_open = p.norm != nullptr;
        const auto rs_part = [&]() { ss = warp_sum(ss); if (l == 0) ws[wp] = ss; };
        const auto rs_done = [&]()
        {
            ss = 0.0f;
            for (uint32_t i = 0; i < k_unit / 32; i++)
                ss += ws[i];
            rs = 1.0f / sqrtf(ss / QML_CAST(float, p.k) + p.eps), rs_open = false;
        };
        if (p.norm)
        {
            if (!p.ms)
            {
                for (uint32_t i = t; i < p.k; i += k_unit)
                {
                    const float v = warp_sum(p.x[i] * p.x[i]);
                    if (l == 0)
                        xn[i / 32] = v;
                }
                __syncthreads();
            }
            for (uint32_t i = t; i < p.k / 32; i += k_unit)
                ss += (p.ms ? p.ms : xn)[i];
        }
        uint32_t have = 0xffffffffu;
        int mul = 0, shl = 0;
        if (u >= u1 && more)
            ask(run.st[k + 1].c, run.st[k + 1].from[blockIdx.x]);
        for (; u < u1; u++)
        {
            const uint32_t c = u / nu, um = u % nu, w = um / nw, r = um % nw * k_unit + t;
            if (c != have)
            {
                have = c;
                __syncthreads();
                float v = 0.0f;
                if (t < k_col)
                {
                    v = in.value(p);
                    xf[t] = __uint_as_float(__float_as_uint(p.norm ? v * in.norm : v) ^ in.sign << 31);
                }
                if (rs_open)
                    rs_part();
                __syncthreads();
                if (rs_open)
                    rs_done();
                if (t < k_col)
                    xg[t] = hadamard_round<16, 0>(xf, t);
                __syncthreads();
                if (t < k_col)
                {
                    v = hadamard_round<8, 4>(xg, t) * rs;
                    float am = fabsf(v);
                    for (uint32_t o = 16; o; o >>= 1)
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (t % 32 == 0)
                        xf[t / 32] = am;
                }
                __syncthreads();
                int e;
                const float id = chunk_scale(fmaxf(fmaxf(xf[0], xf[1]), fmaxf(xf[2], xf[3])), e, mul);
                shl = e - k_e0;
                if (t < k_col)
                    q[t] = QML_CAST(int8_t, QML_CAST(int, fminf(fmaxf(rintf(v * id), -127.0f), 127.0f)));
                __syncthreads();
                // bit 15 set: the 8 codes with the 16 sign words, each in the 8 rotations (four a thread)
                {
                    const uint32_t g = (t >> 4) & 15, i0 = t >> 8 << 2;
                    const uint2 z = QML_PTR_CAST(const uint2 *, q)[g];
                    const uint32_t a0 = neg4(z.x, sg0), b0 = neg4(z.y, sg1);
                    uint32_t a = i0 ? b0 : a0, b = i0 ? a0 : b0;
#pragma unroll
                    for (uint32_t i = 0; i < 4; i++)
                    {
                        *QML_PTR_CAST(uint2 *, &b_tab[g][128 | (i0 + i) << 4 | (t & 15)]) = make_uint2(a, b);
                        const uint32_t a2 = __funnelshift_r(a, b, 8);
                        b = __funnelshift_r(b, a, 8), a = a2;
                    }
                }
                // bit 15 clear: the 128 low codes
#pragma unroll
                for (uint32_t i = 0; i < k_codes / 4; i++)
                {
                    const uint32_t g = (t >> 7) + i * 4;
                    const uint2 z = QML_PTR_CAST(const uint2 *, q)[g];
                    const int a = __dp4a(QML_CAST(int, z.x), lo_w, 0), h0 = (a + 4) >> 3, h = h0 > 127 ? 127 : h0 < -127 ? -127 : h0;
                    const uint32_t z3 = z.x >> 24, lo = neg4(z.y, lo_n);
                    *QML_PTR_CAST(uint2 *, &b_tab[g][t & 127]) = make_uint2(lo, z3 | (z3 & lo_6) << 8 | (QML_CAST(uint32_t, -h) & 255) << 16 | QML_CAST(uint32_t, a - 8 * h) << 24);
                }
                __syncthreads();
            }
            const uint4 c0 = n0, c1 = n1;
            uint32_t s = ns;
            if (u + 1 < u1)
            {
                ask(p, u + 1);
                if ((u + 1) / nu != c && t < k_col)
                    in.ask(p, (u + 1) / nu * k_col + t);
            }
            else if (more)
                ask(run.st[k + 1].c, run.st[k + 1].from[blockIdx.x]);
            if (r >= p.n)
                continue;
            int sum = 0;
#pragma unroll
            for (uint32_t i = 0; i < 2; i++)
            {
                const uint4 v = i ? c1 : c0;
                const uint32_t f[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (uint32_t j = 0; j < 4; j++)
                {
                    const uint32_t g = i * 8 + j * 2, z = f[j];
                    const char * at = QML_PTR_CAST(const char *, a_tab);
                    const uint32_t a0 = *QML_PTR_CAST(const uint32_t *, at + ((z >> 5) & 0x7FC)), a1 = *QML_PTR_CAST(const uint32_t *, at + ((z >> 21) & 0x7FC));
                    const uint2 b0 = *QML_PTR_CAST(const uint2 *, QML_PTR_CAST(const char *, b_tab[g]) + ((z << 3) & 0x7F8));
                    const uint2 b1 = *QML_PTR_CAST(const uint2 *, QML_PTR_CAST(const char *, b_tab[g + 1]) + ((z >> 13) & 0x7F8));
                    int d = __dp4a(QML_CAST(int, a0 & 0xF0F0F0F0u), QML_CAST(int, b0.x), 0);
                    d = __dp4a(QML_CAST(int, (a0 << 4) & 0xF0F0F0F0u), QML_CAST(int, b0.y), d);
                    d = __dp4a(QML_CAST(int, a1 & 0xF0F0F0F0u), QML_CAST(int, b1.x), d);
                    d = __dp4a(QML_CAST(int, (a1 << 4) & 0xF0F0F0F0u), QML_CAST(int, b1.y), d);
                    sum += d * QML_CAST(int, (0x14120F0Du >> ((s & 3) * 8)) & 255);
                    s >>= 2;
                }
            }
            atomicAdd(p.m[w].sum + r, QML_CAST(unsigned long long, QML_CAST(long long, sum >> 4) * mul << shl));
        }
        if (p.q8_rows && run.rows[blockIdx.x] < run.rows[blockIdx.x + 1])
        {
            if (rs_open)
                rs_part();
            __syncthreads();
            if (rs_open)
                rs_done();
            // the row times the norm's weight, in the tables' place (k <= 8192)
            {
                float4 v[4], g4[4];
#pragma unroll
                for (uint32_t i = 0; i < 4; i++)
                    if (t + i * k_unit < p.k / 4)
                        v[i] = QML_PTR_CAST(const float4 *, p.x)[t + i * k_unit], g4[i] = QML_PTR_CAST(const float4 *, p.norm)[t + i * k_unit];
#pragma unroll
                for (uint32_t i = 0; i < 4; i++)
                    if (t + i * k_unit < p.k / 4)
                        QML_PTR_CAST(float4 *, xn)[t + i * k_unit] = make_float4(v[i].x * g4[i].x, v[i].y * g4[i].y, v[i].z * g4[i].z, v[i].w * g4[i].w);
            }
            __syncthreads();
            // the Q8_0 rows (first weight's, then the second's) in pairs: a pair read whole, the next one while it is computed; a
            // warp a sixteenth of each row
            const uint32_t r0 = run.rows[blockIdx.x], r1 = run.rows[blockIdx.x + 1], nq = QML_CAST(uint32_t, p.q8_nb1 / 16);
            uint4 v[3] = {};
            const auto ask_pair = [&](uint32_t r)
            {
                const uint32_t w = 2 * r >= p.q8_rows;
                const uint4 * a = QML_PTR_CAST(const uint4 *, p.q8[w] + (2 * r - w * p.q8_rows) * p.q8_nb1);
#pragma unroll
                for (uint32_t i = 0; i < 3; i++)
                    if (r < r1 && t + i * k_unit < 2 * nq)
                        v[i] = a[t + i * k_unit];
            };
            ask_pair(r0);
            for (uint32_t r = r0; r < r1; r++)
            {
#pragma unroll
                for (uint32_t i = 0; i < 3; i++)
                    if (t + i * k_unit < 2 * nq)
                        raw[t + i * k_unit] = v[i];
                ask_pair(r + 1);
                __syncthreads();
                const uint32_t ri = (r - r0) % 8 * 2;
#pragma unroll
                for (uint32_t j = 0; j < 2; j++)
                {
                    const char * a = QML_PTR_CAST(const char *, raw + j * nq);
                    float s = 0.0f;
                    for (uint32_t b = wp; b < p.k / 32; b += 16)
                    {
                        __half_raw h;
                        h.x = *QML_PTR_CAST(const unsigned short *, a + b * 34);
                        s += QML_CAST(float, QML_CAST(int8_t, a[b * 34 + 2 + l])) * __half2float(h) * xn[b * 32 + l];
                    }
                    s = warp_sum(s);
                    if (l == 0)
                        xf[(ri + j) * 16 + wp] = s;
                }
                __syncthreads();
                if (ri != 14 && r + 1 != r1)
                    continue;
                // up to 16 rows' sixteenths into their sums, a warp a row
                if (l == 0 && wp < ri + 2)
                {
                    float s = 0.0f;
                    for (uint32_t i = 0; i < 16; i++)
                        s += xf[wp * 16 + i];
                    const uint32_t ra = 2 * r - ri + wp, w = ra >= p.q8_rows;
                    p.q8_out[w][ra - w * p.q8_rows] = s * rs;
                }
                __syncthreads();
            }
        }
        // what follows the product
        const e8_mat_t & m = p.m[0];
        if (g.h)
        {
            // block b: the rows b, b + grid, ... in 32s, a warp each (n / 32 <= 16 grid)
            const uint32_t sg = blockIdx.x + gridDim.x * wp, r = sg * 32 + l;
            const bool mine = sg < p.n / 32;
            float o = 0.0f, pv = 0.0f, v = 0.0f;
            if (mine)
                o = g.h[r], pv = g.post[r];
            all_blocks(run, t, at, true);
            if (mine)
            {
                v = result_of(m, r), m.sum[r] = 0;
                const float s2 = warp_sum(v * v);
                if (l == 0)
                    m.seg[sg] = s2;
            }
            for (uint32_t i = blockIdx.x * k_unit + t; i < 2 * p.g_n; i += gridDim.x * k_unit)
                (i < p.g_n ? p.g[0].sum : p.g[1].sum)[i < p.g_n ? i : i - p.g_n] = 0;
            all_blocks(run, t, at, true);
            const float rp = 1.0f / sqrtf(seg_sum(m.seg, p.n / 32, xf, t) / QML_CAST(float, p.n) + p.eps);
            if (mine)
            {
                o += v * rp * pv, g.h[r] = o;
                const float s2 = warp_sum(o * o);
                if (l == 0)
                    m.seg[p.n / 32 + sg] = s2;
            }
        }
        else
        {
            all_blocks(run, t, at, true);
            for (uint32_t r = blockIdx.x * k_unit + t; r < p.n && g.op; r += gridDim.x * k_unit)
            {
                float v = result_of(m, r);
                m.sum[r] = 0;
                if (g.op == QML_TENSOR_MV_SWIGLU + 1)
                {
                    const float v2 = result_of(p.m[1], r);
                    p.m[1].sum[r] = 0;
                    v = v / (1.0f + expf(-v)) * v2;
                }
                g.out[r] = g.op == QML_TENSOR_MV_ADD + 1 ? g.out[r] + v : v;
            }
        }
        if (more && (g.h || g.op))
            all_blocks(run, t, at, true);
    }
    all_blocks(run, t, at, false);
}

//------------------------------------------------------------
//Func : e8_bf16_k
//rows as bf16 in the plain domain: per 128 values the codes times their scales (integers), the Hadamard transform, the row
//scale and the column signs
//  in: m, n, k
// out: dst [n][k]
//------------------------------------------------------------
__global__ void __launch_bounds__(128) e8_bf16_k(const e8_mat_t m, uint32_t n, uint32_t k, __nv_bfloat16 * dst)
{
    __shared__ float x[k_col], x1[k_col];
    const uint32_t t = threadIdx.x, nc = k / k_col, total = n * nc;
    for (uint32_t u = blockIdx.x; u < total; u += gridDim.x)
    {
        const uint32_t r = u / nc, c = u % nc, i = t / 8, j = t % 8;     // code i of the chunk, its value j
        const uint16_t * cp = QML_PTR_CAST(const uint16_t *, m.code + (QML_CAST(size_t, c) * (n / 32) + r / 32) * 64 + r % 32 + i / 8 * 32);
        const uint32_t z = cp[i % 8], s = (m.scale[QML_CAST(size_t, c) * n + r] >> (i / 2 * 2)) & 3;
        int v;
        if (z & 128)
        {
            const uint32_t b = k_code_tab[z >> 8 << 1 | 1];
            const uint32_t q = (j - ((z >> 4) & 7)) & 7;
            v = QML_CAST(int, b << (28 - 8 * (q & 3) - (q < 4 ? 4 : 0))) >> 28;
            v = (k_sign_tab[z & 15] >> j) & 1 ? -v : v;
        }
        else
        {
            uint32_t b = (z & 127) | (z >> 8) << 7;
            b |= (__popc(b) & 1) << 15;
            v = 1 + 2 * ((b >> (2 * j)) & 1);
            v = (b >> (2 * j + 1)) & 1 ? -v : v;
        }
        x[t] = QML_CAST(float, v * QML_CAST(int, (0x14120F0Du >> (s * 8)) & 255));
        __syncthreads();
        x1[t] = hadamard_round<16, 0>(x, t);
        __syncthreads();
        const uint32_t col = c * k_col + t;
        const float y = hadamard_round<8, 4>(x1, t) * m.alpha[r];
        dst[QML_CAST(size_t, r) * k + col] = __float2bfloat16((m.sign[col / 32] >> (col % 32)) & 1 ? -y : y);
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : run_launch
//  in: r — its stages; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t run_launch(e8_run_t & r, cudaStream_t st)
{
    constexpr size_t k_smem = 2048 + k_codes * 2048 + k_col * 9 + 2 * k_codes * 544;
    static std::atomic<uint32_t> set{ 0 };                               // a bit per device
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    if (!(set.load() >> (dev & 31) & 1))
    {
        if (cudaFuncSetAttribute(e8_run_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        set |= 1u << (dev & 31);
    }
    const uint32_t grid = std::min(QML_CAST(uint32_t, sms), k_blocks);
    for (uint32_t i = 0; i < r.n; i++)
    {
        e8_call_t & c = r.st[i].c;
        const uint32_t nu = (c.n + k_unit - 1) / k_unit * c.nm;
        if (QML_CAST(uint64_t, c.k / k_col) * nu >= 65536)
            return QML_TENSOR_E_ARG;
        split_units(c.k / k_col, nu, c.q8_rows, grid, r.st[i].from, r.rows);
        if (r.st[i].h && c.n / 32 > grid * 16)
            return QML_TENSOR_E_ARG;
    }
    r.arrivals = e8_arrivals(r), r.bar = r.st[0].c.m[0].bar;
    void * args[] = { &r };
    return cudaLaunchCooperativeKernel(e8_run_k, dim3(grid), dim3(k_unit), args, k_smem, st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

#include "tensor/qml_tensor_e8fp4_rows.cuh"

//------------------------------------------------------------
//Type : nl_mat_t — a QML_TENSOR_T_NVFP4_LR weight's sections (qml_tensor_e8fp4.h)
//------------------------------------------------------------
struct nl_mat_t
{
    const uint4 *  code;                  // [n / 32][k / 128][4][32]
    const uint2 *  scale;                 // [n / 32][k / 128][32]
    const uint4 *  a;                     // [n / 32][8][32]
    const float *  alpha;                 // [n]
    const uint4 *  b;                     // [64][k / 8]
    const float *  mul;
    float *        z, * cs;               // [64], [k / 128]
    int8_t *       q;                     // [k]
};
nl_mat_t nl_mat_of(const void * w, uint64_t n, uint32_t k)
{
    nl_mat_t m{};
    char * p = QML_PTR_CAST(char *, QML_CONST_CAST(void *, w));
    m.code = QML_PTR_CAST(const uint4 *, p), p += n * (k / 2);
    m.scale = QML_PTR_CAST(const uint2 *, p), p += n * (k / 16);
    m.a = QML_PTR_CAST(const uint4 *, p), p += n * 128;
    m.alpha = QML_PTR_CAST(const float *, p), p += n * 4;
    m.b = QML_PTR_CAST(const uint4 *, p), p += 128ull * k;
    m.mul = QML_PTR_CAST(const float *, p), p += 16;
    m.z = QML_PTR_CAST(float *, p), m.cs = m.z + 64, m.q = QML_PTR_CAST(int8_t *, m.cs + k / k_col);
    return m;
}

//------------------------------------------------------------
//Func : nl_row
//  in: m; k; s — input row of a call
// out: m with that row's z, cs and q
//------------------------------------------------------------
__host__ __device__ __forceinline__ nl_mat_t nl_row(nl_mat_t m, uint32_t k, uint32_t s)
{
    const size_t o = QML_CAST(size_t, s) * (256 + k / 32 + k);
    m.z = QML_PTR_CAST(float *, QML_PTR_CAST(char *, m.z) + o), m.cs = QML_PTR_CAST(float *, QML_PTR_CAST(char *, m.cs) + o), m.q += o;
    return m;
}

//------------------------------------------------------------
//Func : nl_in_k
//what the rows of a call share: block j < 64: z[j] = factor x B[j] x; the blocks after them: two column chunks of x each in
//int8 with their scales; the blocks of an input row one after another
//  in: m; k; x [rows][k], x_rs apart
//------------------------------------------------------------
__global__ void __launch_bounds__(256) nl_in_k(const nl_mat_t m0, uint32_t k, const float * x0, uint32_t x_rs)
{
    const uint32_t blocks = 64 + k / 256, s = blockIdx.x / blocks, bx = blockIdx.x % blocks;
    const nl_mat_t m = nl_row(m0, k, s);
    const float * const x = x0 + QML_CAST(size_t, s) * x_rs;
    __shared__ float buf[8];
    const uint32_t t = threadIdx.x;
    float v = 0.0f;
    if (bx < 64)
    {
        for (uint32_t i = t; i < k / 8; i += 256)
        {
            const uint4 b = m.b[bx * (k / 8) + i];
            const float4 x0 = QML_PTR_CAST(const float4 *, x)[2 * i], x1 = QML_PTR_CAST(const float4 *, x)[2 * i + 1];
            v += __uint_as_float(b.x << 16) * x0.x + __uint_as_float(b.x & 0xFFFF0000u) * x0.y + __uint_as_float(b.y << 16) * x0.z + __uint_as_float(b.y & 0xFFFF0000u) * x0.w;
            v += __uint_as_float(b.z << 16) * x1.x + __uint_as_float(b.z & 0xFFFF0000u) * x1.y + __uint_as_float(b.w << 16) * x1.z + __uint_as_float(b.w & 0xFFFF0000u) * x1.w;
        }
        for (uint32_t o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, o);
        if (t % 32 == 0)
            buf[t / 32] = v;
        __syncthreads();
        if (t == 0)
            m.z[bx] = ((buf[0] + buf[1]) + (buf[2] + buf[3]) + ((buf[4] + buf[5]) + (buf[6] + buf[7]))) * *m.mul;
        return;
    }
    const uint32_t i = (bx - 64) * 256 + t, h = t / 128 * 4;
    v = x[i];
    float am = fabsf(v);
    for (uint32_t o = 16; o; o >>= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (t % 32 == 0)
        buf[t / 32] = am;
    __syncthreads();
    am = fmaxf(fmaxf(buf[h], buf[h + 1]), fmaxf(buf[h + 2], buf[h + 3]));
    const float d = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
    m.q[i] = QML_CAST(int8_t, QML_CAST(int, rintf(v / d)));
    if (t % 128 == 0)
        m.cs[i / 128] = d;
}

//------------------------------------------------------------
//Func : e2m1_pos
//  in: s — four E2M1 values in the low 16 bits
// out: twice the values that are >= 0 as bytes, 0 for the others (prmt: a selector's bit 3 repeats the byte's sign)
//------------------------------------------------------------
__device__ __forceinline__ int e2m1_pos(uint32_t s)
{
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(0x03020100u), "r"(0x0C080604u), "r"(s));
    return QML_CAST(int, r);
}

//------------------------------------------------------------
//Func : nl_mv_k
//the rows, 32 a warp, read once for S input rows: the int8 sums of 16 values times their scales, plus the low-rank part; after
//nl_in_k
//  in: S; m; n, k; out [S][n], out_rs apart
//------------------------------------------------------------
template <int S> __global__ void __launch_bounds__(512) nl_mv_k(const nl_mat_t m, uint32_t n, uint32_t k, float * out, uint32_t out_rs)
{
    extern __shared__ uint64_t sh[];
    const uint32_t t = threadIdx.x, l = t % 32, nc = k / k_col, per = k / 16 + 16 + nc / 4;      // uint4s of an input row: q, z, cs
    uint4 * const qs = QML_PTR_CAST(uint4 *, sh);
    for (uint32_t s = 0; s < S; s++)
    {
        const nl_mat_t a = nl_row(m, k, s);
        for (uint32_t i = t; i < k / 16; i += 512)
            qs[s * per + i] = QML_PTR_CAST(const uint4 *, a.q)[i];
        for (uint32_t i = t; i < 64 + nc; i += 512)
            QML_PTR_CAST(float *, qs + s * per + k / 16)[i] = a.z[i];
    }
    __syncthreads();
    const float * const z = QML_PTR_CAST(const float *, qs + k / 16), * const cs = z + 64;
    for (uint32_t g = blockIdx.x * 16 + t / 32; g < n / 32; g += gridDim.x * 16)
    {
        float y[S] = {};
        for (uint32_t c = 0; c < nc; c++)
        {
            const uint4 * cp = m.code + (QML_CAST(size_t, g) * nc + c) * 128 + l;
            const uint4 v[4] = { cp[0], cp[32], cp[64], cp[96] };
            const uint2 e = m.scale[(QML_CAST(size_t, g) * nc + c) * 32 + l];
            float yc[S] = {};
#pragma unroll
            for (uint32_t i = 0; i < 8; i++)
            {
                const uint32_t w[2] = { i & 1 ? v[i / 2].z : v[i / 2].x, i & 1 ? v[i / 2].w : v[i / 2].y };
                int wp[4], wn[4];
#pragma unroll
                for (uint32_t j = 0; j < 4; j++)
                {
                    const uint32_t h = w[j / 2] >> (16 * (j & 1));
                    wp[j] = e2m1_pos(h), wn[j] = e2m1_pos(h ^ 0x8888u);
                }
                // an E4M3 scale's bits 20 up are its value times 2 ^ -120
                const float f = __uint_as_float((((i < 4 ? e.x : e.y) >> (8 * (i & 3))) & 255) << 20);
#pragma unroll
                for (int s = 0; s < S; s++)
                {
                    const uint4 q = qs[s * per + c * 8 + i];
                    const uint32_t p[4] = { q.x, q.y, q.z, q.w };
                    int a = 0, b = 0;
#pragma unroll
                    for (uint32_t j = 0; j < 4; j++)
                        a = __dp4a(wp[j], QML_CAST(int, p[j]), a), b = __dp4a(wn[j], QML_CAST(int, p[j]), b);
                    yc[s] += QML_CAST(float, a - b) * f;
                }
            }
#pragma unroll
            for (int s = 0; s < S; s++)
                y[s] += yc[s] * (cs[s * per * 4 + c] * 0x1p119f);
        }
        const uint32_t r = g * 32 + l;
        const float al = m.alpha[r];
        const uint4 * ap = m.a + QML_CAST(size_t, g) * 256 + l;
        uint4 a[8];
#pragma unroll
        for (uint32_t i = 0; i < 8; i++)
            a[i] = ap[i * 32];
#pragma unroll
        for (int s = 0; s < S; s++)
        {
            y[s] *= al;
#pragma unroll
            for (uint32_t i = 0; i < 8; i++)
            {
                const uint32_t w[4] = { a[i].x, a[i].y, a[i].z, a[i].w };
                const float * const zs = z + s * per * 4 + i * 8;
#pragma unroll
                for (uint32_t j = 0; j < 4; j++)
                    y[s] += __uint_as_float(w[j] << 16) * zs[j * 2] + __uint_as_float(w[j] & 0xFFFF0000u) * zs[j * 2 + 1];
            }
            out[QML_CAST(size_t, s) * out_rs + r] = y[s];
        }
    }
}

//------------------------------------------------------------
//Func : shape_ok
//  in: w; n, k; nb1
// out: true for a weight of the layout
//------------------------------------------------------------
bool shape_ok(const void * w, uint32_t n, uint32_t k, uint64_t nb1)
{
    return w && n && n % 32 == 0 && k && k % k_col == 0 && nb1 == e8fp4_row_bytes(k) && e8fp4_shape(n, k) && QML_PTR_CAST(uintptr_t, w) % 16 == 0;
}

//------------------------------------------------------------
//Func : call_of
//  in: a — a product
// out: its launch part
//------------------------------------------------------------
e8_call_t call_of(const qml_tensor_e8fp4_step_t & a)
{
    e8_call_t c{};
    c.nm = a.w2 ? 2 : 1, c.n = a.n_out, c.k = a.K, c.x = a.x, c.norm = a.norm_w, c.eps = a.eps;
    if (a.ms_w)
        c.ms = mat_of(a.ms_w, a.K, a.ms_K).seg + a.K / 32;
    c.m[0] = mat_of(a.w, a.n_out, a.K), c.m[1] = a.w2 ? mat_of(a.w2, a.n_out, a.K) : c.m[0];
    c.g[0] = c.g[1] = c.m[0];
    if (a.glu_w)
        c.g[0] = mat_of(a.glu_w, a.K, a.glu_K), c.g[1] = mat_of(a.glu_w2, a.K, a.glu_K), c.g_n = a.K;
    c.q8_rows = a.q8_rows, c.q8_nb1 = a.q8_nb1;
    for (int j = 0; j < 2; j++)
        c.q8[j] = QML_PTR_CAST(const uint8_t *, a.q8[j]), c.q8_out[j] = a.q8_out[j];
    return c;
}
}   // namespace

//------------------------------------------------------------
//Func : e8fp4_matvec
//  in: p — a call of fp32 input rows with QML_TENSOR_T_E8FP4 weights (op STORE, ADD or SWIGLU, no bias); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t e8fp4_matvec(const qml_tensor_mv_t * p, cudaStream_t st)
{
    if (!p->x || p->xq || p->bias || p->out_type != QML_TENSOR_T_F32 || (p->op != QML_TENSOR_MV_STORE && p->op != QML_TENSOR_MV_ADD && p->op != QML_TENSOR_MV_SWIGLU) ||
        (p->op == QML_TENSOR_MV_SWIGLU) != (p->w2 != nullptr) || !shape_ok(p->w, p->n_out, p->K, p->nb1) || (p->w2 && !shape_ok(p->w2, p->n_out, p->K, p->nb1)))
        return QML_TENSOR_E_ARG;
    e8_run_t r{};
    r.n = 1, r.st[0].op = QML_CAST(uint32_t, p->op) + 1;
    e8_call_t & c = r.st[0].c;
    c.nm = p->w2 ? 2 : 1, c.n = p->n_out, c.k = p->K, c.norm = p->norm_w, c.eps = p->norm_eps;
    c.m[0] = mat_of(p->w, p->n_out, p->K), c.m[1] = p->w2 ? mat_of(p->w2, p->n_out, p->K) : c.m[0];
    for (uint32_t s = 0; s < p->S; s++)
    {
        c.x = p->x + s * p->x_rs, r.st[0].out = p->out + s * p->out_rs;
        const qml_tensor_status_t e = run_launch(r, st);
        if (e != QML_TENSOR_OK)
            return e;
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : nvfp4_lr_matvec
//  in: p — a call of fp32 input rows with a QML_TENSOR_T_NVFP4_LR weight (op STORE, no bias, no norm); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t nvfp4_lr_matvec(const qml_tensor_mv_t * p, cudaStream_t st)
{
    const uint32_t n = p->n_out, k = p->K;
    if (!p->x || p->xq || p->bias || p->norm_w || p->w2 || p->out_type != QML_TENSOR_T_F32 || p->op != QML_TENSOR_MV_STORE || !p->w || !n || n % 32 || !k || k % 256 ||
        k > 16384 || p->nb1 != nvfp4_lr_row_bytes(k) || 128ull * k + 272 + k / 32 + k > 8ull * n)
        return QML_TENSOR_E_ARG;
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    const nl_mat_t m = nl_mat_of(p->w, n, k);
    // 8, 4, 2 or 1 input rows a launch: as many as their numbers find room in the weight's tail and in a core's shared memory
    const uint32_t row = 256 + k / 32 + k;
    const uint64_t room = std::min<uint64_t>((8ull * n - 128ull * k - 16) / row, 96 * 1024 / row);
    for (uint32_t s = 0, a; s < p->S; s += a)
    {
        for (a = 8; a > 1 && (a > p->S - s || a > room); a /= 2)
            ;
        float * const out = p->out + QML_CAST(size_t, s) * p->out_rs;
        nl_in_k<<<(64 + k / 256) * a, 256, 0, st>>>(m, k, p->x + QML_CAST(size_t, s) * p->x_rs, QML_CAST(uint32_t, p->x_rs));
        const auto run = [&](auto kernel)
        {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, a * row)) == cudaSuccess)
                kernel<<<QML_CAST(uint32_t, sms), 512, a * row, st>>>(m, n, k, out, QML_CAST(uint32_t, p->out_rs));
        };
        if (a == 8)
            run(nl_mv_k<8>);
        else if (a == 4)
            run(nl_mv_k<4>);
        else if (a == 2)
            run(nl_mv_k<2>);
        else
            run(nl_mv_k<1>);
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_e8fp4_step
//  in: p [n] — the products in order; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_e8fp4_step(const qml_tensor_e8fp4_step_t * p, uint32_t n, cudaStream_t st)
{
    for (uint32_t i = 0; i < n; i++)
    {
        const qml_tensor_e8fp4_step_t & a = p[i];
        if (!shape_ok(a.w, a.n_out, a.K, a.nb1) || (a.w2 && !shape_ok(a.w2, a.n_out, a.K, a.nb1)) || !a.x == !a.glu_w || (a.glu_w && !a.glu_w2) ||
            (a.glu_w && !shape_ok(a.glu_w, a.K, a.glu_K, e8fp4_row_bytes(a.glu_K))) || (a.norm_w && !a.x) ||
            (a.q8_rows && (!a.x || !a.norm_w || !a.q8[0] || !a.q8[1] || a.K % 256 || a.K > k_codes * 512)) || (a.out && a.h) || (a.h && (!a.post_w || a.w2 || a.n_out > k_unit * 32)) || (a.out && a.w2))
            return QML_TENSOR_E_ARG;
        if (a.S != p[0].S || a.work != p[0].work || a.work_rs != p[0].work_rs || (a.S > 1 && (!a.work || a.work_rs / 24 / 128 * 128 < std::max(a.n_out, a.K))))
            return QML_TENSOR_E_ARG;
    }
    // several input rows: 16 at a time through all the products
    for (uint32_t s = 0; n && p[0].S > 1 && s < p[0].S; s += k_rows_max)
        for (uint32_t i = 0; i < n; i++)
        {
            const qml_tensor_e8fp4_step_t & a = p[i];
            e8_rows_t r{};
            r.S = std::min(k_rows_max, a.S - s), r.x_rs = a.x_rs, r.h_rs = a.h_rs, r.out_rs = a.out_rs;
            r.w = work_of(QML_CAST(char *, a.work) + QML_CAST(size_t, s) * a.work_rs, a.work_rs / 24 / 128 * 128);
            r.c = call_of(a), r.c.x = a.x ? a.x + QML_CAST(size_t, s) * a.x_rs : nullptr;
            for (int j = 0; j < 2; j++)
                r.c.q8_out[j] = a.q8_out[j] ? a.q8_out[j] + QML_CAST(size_t, s) * a.out_rs : nullptr;
            r.out = a.out ? a.out + QML_CAST(size_t, s) * a.out_rs : nullptr, r.h = a.h ? a.h + QML_CAST(size_t, s) * a.h_rs : nullptr;
            r.post = a.post_w, r.op = a.out ? 1 : 0;
            const qml_tensor_status_t e = rows_launch(r, a.ms_w != nullptr, st);
            if (e != QML_TENSOR_OK)
                return e;
        }
    if (n && p[0].S > 1)
        return QML_TENSOR_OK;
    e8_run_t r{};
    for (uint32_t i = 0; i < n; i++)
    {
        const qml_tensor_e8fp4_step_t & a = p[i];
        e8_stage_t & g = r.st[r.n++];
        g = {};
        g.c = call_of(a);
        g.h = a.h, g.post = a.post_w, g.out = a.out, g.op = a.out ? QML_CAST(uint32_t, QML_TENSOR_MV_STORE) + 1 : 0;
        if (r.n < sizeof r.st / sizeof r.st[0] && i + 1 < n)
            continue;
        const qml_tensor_status_t e = run_launch(r, st);
        if (e != QML_TENSOR_OK)
            return e;
        r.n = 0;
    }
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : e8fp4_bf16
//  in: src — weight; nb1; n, k; dst — [n][k] bf16; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t e8fp4_bf16(const void * src, size_t nb1, uint64_t n, uint32_t k, void * dst, cudaStream_t st)
{
    if (n >= (1ull << 31) || !shape_ok(src, QML_CAST(uint32_t, n), k, nb1) || n * (k / k_col) >= (1ull << 31))
        return QML_TENSOR_E_ARG;
    const uint32_t total = QML_CAST(uint32_t, n * (k / k_col));
    e8_bf16_k<<<std::min<uint32_t>(total, 65535), 128, 0, st>>>(mat_of(src, QML_CAST(uint32_t, n), k), QML_CAST(uint32_t, n), k, QML_PTR_CAST(__nv_bfloat16 *, dst));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
