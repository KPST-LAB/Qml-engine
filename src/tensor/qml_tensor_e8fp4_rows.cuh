// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_e8fp4_rows.cuh — a decode step's products of 2 .. 16 input rows with QML_TENSOR_T_E8FP4 weights, the bits of
// the one-row kernel (e8_run_k) in every row. The weights are read and decoded once: a code's 8 values are at most 4 (in halves),
// times their scale (at most 20 sixteenths) they are int8, and mma.sync multiplies 32 rows of them by 8 input rows at once. The
// int64 row sums lie in the caller's work memory. Included by qml_tensor_e8fp4.cu only.
#ifndef QML_TENSOR_E8FP4_ROWS_CUH
#define QML_TENSOR_E8FP4_ROWS_CUH

constexpr uint32_t k_rows_max = 16;            // input rows of a launch

//------------------------------------------------------------
//Type : e8_work_t — the work memory of up to 16 input rows, f values the longest row or column
//------------------------------------------------------------
struct e8_work_t
{
    uint32_t             f;
    unsigned long long * sum;             // [16][2][f]: row sums of the two weights, 0 between two calls
    float *              seg;             // [16][2][f / 32]: sums of squares of 32 values each: of the results, of h
    float *              v;               // [16][f]: results waiting for their norm
    int4 *               scale;           // [f / 128][2][8]: an input row's chunk (e8_in_k)
    int8_t *             q;               // [f / 128][2][32 lanes][32]: the inputs' codes in the order the lanes multiply them
};
__host__ __device__ __forceinline__ e8_work_t work_of(void * p, uint32_t f)
{
    e8_work_t w;
    char * a = QML_CAST(char *, p);
    w.f = f, w.sum = QML_PTR_CAST(unsigned long long *, a), a += QML_CAST(size_t, f) * 256;
    w.q = QML_PTR_CAST(int8_t *, a), a += QML_CAST(size_t, f) * 16;
    w.v = QML_PTR_CAST(float *, a), a += QML_CAST(size_t, f) * 64;
    w.seg = QML_PTR_CAST(float *, a), a += QML_CAST(size_t, f) * 4;
    w.scale = QML_PTR_CAST(int4 *, a);
    return w;
}

//------------------------------------------------------------
//Type : e8_rows_t — one product of S input rows
//------------------------------------------------------------
struct e8_rows_t
{
    e8_call_t c;                           // x, h, out: input row 0's
    e8_work_t w;
    uint32_t  S, x_rs, h_rs, out_rs, op;
    float *   out, * h;
    const float * post;
};

//------------------------------------------------------------
//Func : e8_seg_k
//the sums of squares of 32 values each of the input rows (when no call left them)
//  in: x, rs, k; w
//------------------------------------------------------------
__global__ void __launch_bounds__(k_unit) e8_seg_k(const float * x, uint32_t rs, uint32_t k, uint32_t blocks, const e8_work_t w)
{
    const uint32_t s = blockIdx.x / blocks, i = blockIdx.x % blocks * k_unit + threadIdx.x;
    if (i >= k)
        return;
    const float v = x[QML_CAST(size_t, s) * rs + i], a = warp_sum(v * v);
    if (i % 32 == 0)
        w.seg[(s * 2 + 1) * (w.f / 32) + i / 32] = a;
}

//------------------------------------------------------------
//Func : e8_in_k
//the inputs' int8 codes: a block four column chunks of one input row (norm, signs, transform, int8 with the chunk's scale: the
//arithmetic of e8_run_k)
//  in: r; blocks — of an input row
//------------------------------------------------------------
__global__ void __launch_bounds__(k_unit) e8_in_k(const e8_rows_t r, uint32_t blocks)
{
    __shared__ float xf[k_unit], xg[k_unit], ws[k_unit / 32];
    const e8_call_t & p = r.c;
    const uint32_t t = threadIdx.x, s = blockIdx.x / blocks, i = blockIdx.x % blocks * k_unit + t, c = i / k_col, tc = t % k_col, b = t / k_col * k_col;
    const bool mine = i < p.k;
    float v = 0.0f, norm = 1.0f;
    uint32_t sign = 0;
    if (mine)
    {
        sign = p.m[0].sign[i / 32] >> (i % 32);
        if (p.x)
            v = p.x[QML_CAST(size_t, s) * r.x_rs + i];
        else
        {
            unsigned long long * const s0 = r.w.sum + (QML_CAST(size_t, s) * 2) * r.w.f + i, * const s1 = s0 + r.w.f;
            const float u = 1.0f / QML_CAST(float, 1u << -k_e0), g = QML_CAST(float, QML_CAST(long long, *s0)) * u * p.g[0].alpha[i];
            v = g / (1.0f + expf(-g)) * (QML_CAST(float, QML_CAST(long long, *s1)) * u * p.g[1].alpha[i]);
            *s0 = 0, *s1 = 0;
        }
        if (p.norm)
            norm = p.norm[i];
    }
    float rs = 1.0f;
    if (p.norm)
        rs = 1.0f / sqrtf(seg_sum(r.w.seg + (s * 2 + 1) * (r.w.f / 32), p.k / 32, ws, t) / QML_CAST(float, p.k) + p.eps);
    xf[t] = __uint_as_float(__float_as_uint(p.norm ? v * norm : v) ^ sign << 31);
    __syncthreads();
    xg[t] = hadamard_round<16, 0>(xf + b, tc);
    __syncthreads();
    v = hadamard_round<8, 4>(xg + b, tc) * rs;
    float am = fabsf(v);
    for (uint32_t o = 16; o; o >>= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    __syncthreads();
    if (t % 32 == 0)
        ws[t / 32] = am;
    __syncthreads();
    int e, mul;
    const float id = chunk_scale(fmaxf(fmaxf(ws[b / 32], ws[b / 32 + 1]), fmaxf(ws[b / 32 + 2], ws[b / 32 + 3])), e, mul);
    // input row n of its 8, column tc: lane n * 4 + (tc % 16) / 4, word tc / 16, byte tc % 4
    const uint32_t g = c * 2 + s / 8, n = s % 8;
    const int qv = QML_CAST(int, fminf(fmaxf(rintf(v * id), -127.0f), 127.0f));
    if (mine)
        r.w.q[QML_CAST(size_t, g) * 1024 + (n * 4 + (tc % 16) / 4) * 32 + tc / 16 * 4 + tc % 4] = QML_CAST(int8_t, qv);
    int sum = qv;
    for (uint32_t o = 16; o; o >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();
    if (t % 32 == 0)
        QML_PTR_CAST(int *, xf)[t / 32] = sum;
    __syncthreads();
    sum = QML_PTR_CAST(const int *, xf)[b / 32] + QML_PTR_CAST(const int *, xf)[b / 32 + 1] + QML_PTR_CAST(const int *, xf)[b / 32 + 2] + QML_PTR_CAST(const int *, xf)[b / 32 + 3];
    // what e8_rows_k makes of a sum with the weights + 128: + x, x y, x z the int64 term: y z the scale in units of 2 ^ k_e0 (y < 2 ^ 30)
    if (mine && tc == 0)
        r.w.scale[g * 8 + n] = make_int4(-128 * sum, mul << (e - k_e0 > 22 ? 22 : e - k_e0), 1 << (e - k_e0 > 22 ? e - k_e0 - 22 : 0), 0);
}

//------------------------------------------------------------
//Func : pick4
//  in: v — 8 bytes below 128; s — four 4-bit picks in the low half: a byte's number, + 8: 0 instead
// out: the 4 bytes (prmt repeats the sign bit of a byte picked with bit 3)
//------------------------------------------------------------
__device__ __forceinline__ uint32_t pick4(uint2 v, uint32_t s)
{
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(v.x), "r"(v.y), "r"(s));
    return r;
}

//------------------------------------------------------------
//Func : e8_rows_k
//the row sums of G x 8 input rows: work units of 32 weight rows x one column chunk, shared out evenly over all warps in the order
//weight, rows, chunk; a warp decodes a unit's codes into its shared memory (value x scale + 128 as bytes, 144 bytes a row),
//multiplies them by the inputs' codes and adds its sums to the row sums where its part of a row ends
//  in: G — 8s of input rows; r
//------------------------------------------------------------
template <int G> __global__ void __launch_bounds__(k_unit) e8_rows_k(const e8_rows_t r)
{
    extern __shared__ uint64_t sh[];
    uint32_t * const a_tab = QML_PTR_CAST(uint32_t *, sh);              // [512]
    uint32_t * const l_tab = a_tab + 512;                               // [256]
    const e8_call_t & p = r.c;
    const uint32_t t = threadIdx.x, l = t % 32, wp = t / 32;
    const uint32_t mem = QML_CAST(uint32_t, __cvta_generic_to_shared(l_tab + 256)) + wp * 32 * 144;
    // a_tab: the 8 values a code's values are picked from (bit 15 clear: values 4 .. 7, value 3 for bit 6 clear / set, 1, 3), times the
    // scale, + 128
    {
        const uint32_t z = k_code_tab[t], x = ((z >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u, y0 = (z & 0x0F0F0F0Fu) ^ 0x08080808u;
        const uint32_t y = t & 1 ? y0 : (y0 & 255) | (((y0 & 255) + ((y0 >> 8) & 255) - 8) & 255) << 8 | 9u << 16 | 11u << 24;
        a_tab[t] = x | y << 4;
    }
    // l_tab: for a low code the picks of values 0 .. 3 and 4 .. 7 (4 bits each), 255 in the bytes of the negative ones
    if (t < 256)
    {
        uint32_t pick = 0, neg = 0;
        if (t & 128)
        {
            neg = k_sign_tab[t & 15];
            for (uint32_t j = 0; j < 8; j++)
                pick |= ((j - (t >> 4)) & 7) << (4 * j);
        }
        else
        {
            for (uint32_t j = 0; j < 3; j++)
                pick |= ((t >> (2 * j)) & 1 ? 7u : 6u) << (4 * j), neg |= ((t >> (2 * j + 1)) & 1) << j;
            pick |= (t & 64 ? 5u : 4u) << 12 | 0x32100000u, neg |= (__popc(t) & 1) << 7;
        }
        for (uint32_t j = 0; j < 8; j++)
            pick |= ((neg >> j) & 1) << (4 * j + 3);
        l_tab[t] = pick;
    }
    __syncthreads();
    const uint32_t nc = p.k / k_col, nt = p.n / 32, me = blockIdx.x * (k_unit / 32) + wp, all = gridDim.x * (k_unit / 32);
    const uint64_t units = QML_CAST(uint64_t, nc) * nt * p.nm;
    const uint32_t u0 = QML_CAST(uint32_t, units * me / all), u1 = QML_CAST(uint32_t, units * (me + 1) / all);
    struct raw_t
    {
        uint4    c[2];
        uint32_t s;
    };
    // the unit asked for next: its chunk, the row's place in it and the weight
    uint32_t left = u1 - u0, c = u0 % nc, row = u0 / nc % nt * 32 + l, w = u0 / nc / nt;
    const auto ask = [&](raw_t & a)
    {
        const uint4 * cp = p.m[w].code + (QML_CAST(size_t, c) * nt + row / 32) * 64 + l;
        a.c[0] = cp[0], a.c[1] = cp[32], a.s = p.m[w].scale[QML_CAST(size_t, c) * p.n + row];
        if (++c == nc)
        {
            c = 0, row += 32;
            if (row >= p.n)
                row -= p.n, w++;
        }
    };
    long long acc[2][G][4] = {};
    raw_t a, b;
    if (!left)
        return;
    uint32_t cn = c, rn = row, wn = w;                                   // the unit computed next
    ask(a);
    if (left > 1)
        ask(b);
    const char * const at = QML_PTR_CAST(const char *, a_tab), * const lt = QML_PTR_CAST(const char *, l_tab);
    for (; left; left--)
    {
        const raw_t n = a;
        a = b;
        if (left > 2)
            ask(b);
        // the inputs' codes and scales of the chunk (there when the codes are decoded)
        uint4 q[G][2];
        int4 m[G][2];
#pragma unroll
        for (int g = 0; g < G; g++)
        {
            const uint4 * qp = QML_PTR_CAST(const uint4 *, r.w.q) + ((QML_CAST(size_t, cn) * 2 + g) * 32 + l) * 2;
            const int4 * mp = r.w.scale + (cn * 2 + g) * 8 + l % 4 * 2;
            q[g][0] = qp[0], q[g][1] = qp[1], m[g][0] = mp[0], m[g][1] = mp[1];
        }
        uint32_t s = n.s;
#pragma unroll
        for (uint32_t i = 0; i < 8; i++)
        {
            const uint4 v = n.c[i / 4];
            const uint32_t z = i % 4 == 0 ? v.x : i % 4 == 1 ? v.y : i % 4 == 2 ? v.z : v.w;
            const uint32_t f16 = (0x14120F0Du >> ((s & 3) * 8)) & 255, b0 = 0x80808080u - 0x08080808u * f16;
            uint32_t o[4];
#pragma unroll
            for (uint32_t j = 0; j < 2; j++)
            {
                const uint32_t ea = *QML_PTR_CAST(const uint32_t *, at + ((j ? z >> 21 : z >> 5) & 0x7FC));
                const uint2 e = make_uint2(ea & 0x0F0F0F0Fu, (ea >> 4) & 0x0F0F0F0Fu);
                const uint32_t f = *QML_PTR_CAST(const uint32_t *, lt + ((j ? z >> 14 : z << 2) & 0x3FC)), f1 = f ^ 0x88888888u;
                const uint2 g = make_uint2(0x10101010u - e.x, 0x10101010u - e.y);      // the negated values
                o[j * 2] = (pick4(e, f) + pick4(g, f1)) * f16 + b0;
                o[j * 2 + 1] = (pick4(e, f >> 16) + pick4(g, f1 >> 16)) * f16 + b0;
            }
            s >>= 2;
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(mem + l * 144 + i * 16), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
#pragma unroll
        for (uint32_t h = 0; h < 2; h++)
        {
            int e[G][4];
#pragma unroll
            for (int g = 0; g < G; g++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    e[g][i] = m[g][i & 1].x;
#pragma unroll
            for (uint32_t k = 0; k < 4; k++)
            {
                uint32_t f[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(mem + (h * 16 + (l & 15)) * 144 + k * 32 + (l >> 4) * 16) : "memory");
#pragma unroll
                for (int g = 0; g < G; g++)
                {
                    const uint4 qk = q[g][k / 2];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(e[g][0]), "+r"(e[g][1]), "+r"(e[g][2]), "+r"(e[g][3])
                                 : "r"(f[0]), "r"(f[1]), "r"(f[2]), "r"(f[3]), "r"(k % 2 ? qk.z : qk.x), "r"(k % 2 ? qk.w : qk.y));
                }
            }
#pragma unroll
            for (int g = 0; g < G; g++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[h][g][i] += QML_CAST(long long, e[g][i] * m[g][i & 1].z) * m[g][i & 1].y;
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (++cn != nc && left > 1)
            continue;
#pragma unroll
        for (uint32_t h = 0; h < 2; h++)
#pragma unroll
            for (int g = 0; g < G; g++)
#pragma unroll
                for (uint32_t i = 0; i < 4; i++)
                {
                    const uint32_t in = g * 8 + l % 4 * 2 + (i & 1);
                    if (in < r.S)
                        atomicAdd(r.w.sum + (in * 2 + wn) * r.w.f + rn - l + l / 4 + h * 16 + i / 2 * 8, QML_CAST(unsigned long long, acc[h][g][i]));
                    acc[h][g][i] = 0;
                }
        cn = 0, rn += 32;
        if (rn >= p.n)
            rn -= p.n, wn++;
    }
}

//------------------------------------------------------------
//Func : e8_out_k
//the results from the row sums, which go back to 0: to out, or (h) to the work memory with their sums of squares
//  in: r; blocks — of an input row
//------------------------------------------------------------
__global__ void __launch_bounds__(k_unit) e8_out_k(const e8_rows_t r, uint32_t blocks)
{
    const e8_call_t & p = r.c;
    const uint32_t s = blockIdx.x / blocks, i = blockIdx.x % blocks * k_unit + threadIdx.x;
    if (i >= p.n)
        return;
    unsigned long long * const a = r.w.sum + (QML_CAST(size_t, s) * 2) * r.w.f + i;
    const float v = QML_CAST(float, QML_CAST(long long, *a)) * (1.0f / QML_CAST(float, 1u << -k_e0)) * p.m[0].alpha[i];
    *a = 0;
    if (!r.h)
    {
        r.out[QML_CAST(size_t, s) * r.out_rs + i] = v;
        return;
    }
    r.w.v[QML_CAST(size_t, s) * r.w.f + i] = v;
    const float a2 = warp_sum(v * v);
    if (i % 32 == 0)
        r.w.seg[s * 2 * (r.w.f / 32) + i / 32] = a2;
}

//------------------------------------------------------------
//Func : e8_post_k
//h += the results RMS-normed with post, after e8_out_k; h's sums of squares for the next norm
//  in: r; blocks — of an input row
//------------------------------------------------------------
__global__ void __launch_bounds__(k_unit) e8_post_k(const e8_rows_t r, uint32_t blocks)
{
    __shared__ float ws[k_unit / 32];
    const e8_call_t & p = r.c;
    const uint32_t t = threadIdx.x, s = blockIdx.x / blocks, i = blockIdx.x % blocks * k_unit + t;
    const bool mine = i < p.n;
    float o = 0.0f, pv = 0.0f, v = 0.0f;
    float * const h = r.h + QML_CAST(size_t, s) * r.h_rs + i;
    if (mine)
        o = *h, pv = r.post[i], v = r.w.v[QML_CAST(size_t, s) * r.w.f + i];
    const float rp = 1.0f / sqrtf(seg_sum(r.w.seg + s * 2 * (r.w.f / 32), p.n / 32, ws, t) / QML_CAST(float, p.n) + p.eps);
    if (!mine)
        return;
    o += v * rp * pv, *h = o;
    const float a2 = warp_sum(o * o);
    if (i % 32 == 0)
        r.w.seg[(s * 2 + 1) * (r.w.f / 32) + i / 32] = a2;
}

//------------------------------------------------------------
//Func : e8_kv_k
//the Q8_0 rows (first weight's, then the second's), up to R a block, read once for all input rows: a thread keeps its values
//(times their block's scale: exact in fp32) in registers; the sums in e8_run_k's order
//  in: N — values of a row a thread: k <= N x 512; R; r
//------------------------------------------------------------
template <int N, int R> __global__ void __launch_bounds__(k_unit) e8_kv_k(const e8_rows_t r)
{
    __shared__ float ws[k_unit / 32], ps[R][16];
    const e8_call_t & p = r.c;
    const uint32_t t = threadIdx.x, l = t % 32, wp = t / 32;
    const uint32_t r0 = 2 * p.q8_rows * blockIdx.x / gridDim.x, nr = 2 * p.q8_rows * (blockIdx.x + 1) / gridDim.x - r0;
    float w[R][N];
#pragma unroll
    for (uint32_t j = 0; j < R; j++)
    {
        const uint32_t a = r0 + j, m = a >= p.q8_rows;
        const char * c = QML_PTR_CAST(const char *, p.q8[m]) + (a - m * p.q8_rows) * p.q8_nb1 + wp * 34;
        int8_t q[N];
        __half_raw h[N];
#pragma unroll
        for (uint32_t i = 0; i < N; i++)
        {
            const bool in = j < nr && i * k_unit + t < p.k;
            q[i] = in ? QML_CAST(int8_t, c[i * 544 + 2 + l]) : 0, h[i].x = in ? *QML_PTR_CAST(const unsigned short *, c + i * 544) : 0;
        }
#pragma unroll
        for (uint32_t i = 0; i < N; i++)
            w[j][i] = QML_CAST(float, q[i]) * __half2float(h[i]);
    }
    float g[N];
#pragma unroll
    for (uint32_t i = 0; i < N; i++)
        g[i] = i * k_unit + t < p.k ? p.norm[i * k_unit + t] : 0.0f;
    for (uint32_t s = 0; s < r.S; s++)
    {
        const float * const xs = p.x + QML_CAST(size_t, s) * r.x_rs + t;
        float x[N];
#pragma unroll
        for (uint32_t i = 0; i < N; i++)
            x[i] = i * k_unit + t < p.k ? xs[i * k_unit] : 0.0f;
        const float rs = 1.0f / sqrtf(seg_sum(r.w.seg + (s * 2 + 1) * (r.w.f / 32), p.k / 32, ws, t) / QML_CAST(float, p.k) + p.eps);
#pragma unroll
        for (uint32_t i = 0; i < N; i++)
            x[i] *= g[i];
#pragma unroll
        for (uint32_t j = 0; j < R; j++)
        {
            float y = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < N; i++)
                y += w[j][i] * x[i];
            y = warp_sum(y);
            if (l == 0)
                ps[j][wp] = y;
        }
        __syncthreads();
        if (t < nr)
        {
            float v = 0.0f;
            for (uint32_t i = 0; i < 16; i++)
                v += ps[t][i];
            const uint32_t a = r0 + t, m = a >= p.q8_rows;
            (p.q8_out[m] + QML_CAST(size_t, s) * r.out_rs)[a - m * p.q8_rows] = v * rs;
        }
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : rows_launch
//  in: r — a product; ms — the work memory has the input's sums of squares; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t rows_launch(const e8_rows_t & r, bool ms, cudaStream_t st)
{
    constexpr size_t k_smem = 3072 + k_unit * 144;
    static std::atomic<uint32_t> set{ 0 };                               // a bit per device
    const e8_call_t & c = r.c;
    int dev = 0, n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    if (!(set.load() >> (dev & 31) & 1))
    {
        if (cudaFuncSetAttribute(e8_rows_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) != cudaSuccess ||
            cudaFuncSetAttribute(e8_rows_k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        set |= 1u << (dev & 31);
    }
    const uint32_t sms = QML_CAST(uint32_t, n), kb = (c.k + k_unit - 1) / k_unit, nb = (c.n + k_unit - 1) / k_unit;
    if (c.norm && !ms)
        e8_seg_k<<<kb * r.S, k_unit, 0, st>>>(c.x, r.x_rs, c.k, kb, r.w);
    e8_in_k<<<kb * r.S, k_unit, 0, st>>>(r, kb);
    if (r.S <= 8)
        e8_rows_k<1><<<sms, k_unit, k_smem, st>>>(r);
    else
        e8_rows_k<2><<<sms, k_unit, k_smem, st>>>(r);
    if (c.q8_rows)
    {
        if (c.k <= 13 * k_unit)
            e8_kv_k<13, 7><<<std::max(sms, (2 * c.q8_rows + 6) / 7), k_unit, 0, st>>>(r);
        else
            e8_kv_k<16, 4><<<std::max(sms, (2 * c.q8_rows + 3) / 4), k_unit, 0, st>>>(r);
    }
    if (r.op || r.h)
        e8_out_k<<<nb * r.S, k_unit, 0, st>>>(r, nb);
    if (r.h)
        e8_post_k<<<nb * r.S, k_unit, 0, st>>>(r, nb);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
#endif // QML_TENSOR_E8FP4_ROWS_CUH
