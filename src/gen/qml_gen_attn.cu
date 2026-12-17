// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_attn.cu — int8 Q K^T attention (qml_gen_attn.h): the key mean (two passes, a fixed order), the int8
// quantization of Q and K with per-block scales, then attn_i8_k: per CTA 192 query rows of one head (12 warps of 16 rows),
// 64-key tiles double-buffered with cp.async, scores by mma.sync m16n8k32 s8 (fragments by ldmatrix), online softmax with
// exp2 in fp32, P V by mma.sync m16n8k16 f16 with fp32 sums (V fragments by ldmatrix.trans).
#include "gen/qml_gen_attn.h"
#include "qml/qml_platform.h"

#include <algorithm>
#include <cmath>

namespace
{
constexpr uint32_t k_d = 128;              // head width
constexpr uint32_t k_nw = 12;              // warps of a CTA (16 query rows each; 12 measured best on the RTX A6000: 8 warps read K / V from
                                           // DRAM 1.5 x as often, 16 spill)
constexpr uint32_t k_bq = 16 * k_nw, k_bk = 64;   // query rows of a CTA, keys of a tile
constexpr uint32_t k_qld = k_d + 16;       // int8 row stride in shared memory (bytes): ldmatrix rows on other banks
constexpr uint32_t k_vld = k_d + 8;        // f16 row stride of V in shared memory (elements)
constexpr uint32_t k_chunks = 64;          // key-mean partial sums per head
constexpr size_t   k_smem = k_bq * k_qld + 2 * k_bk * k_qld + 2 * k_bk * k_vld * 2;

//------------------------------------------------------------
//Func : cp16 / ldsm4 / ldsm4t / mma_i8 / mma_f16
//cp.async of 16 bytes (zero fill when src_bytes is 0); ldmatrix x4 (.trans); the two tensor-core products
//------------------------------------------------------------
__device__ __forceinline__ void cp16(void * dst, const void * src, int src_bytes)
{
    const uint32_t d = QML_CAST(uint32_t, __cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void ldsm4(uint32_t r[4], const void * p)
{
    const uint32_t a = QML_CAST(uint32_t, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t r[4], const void * p)
{
    const uint32_t a = QML_CAST(uint32_t, __cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_i8(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b)
{
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

//------------------------------------------------------------
//Func : kpart_k
//partial key sums: part[h][c][d] = the sum of k over keys c x chunk .. (c + 1) x chunk (in order, fp32)
//  in: k; L; row; chunk; part [heads][k_chunks][128]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_d) kpart_k(const __half * k, uint32_t L, int64_t row, uint32_t chunk, float * part)
{
    const uint32_t h = blockIdx.x, c = blockIdx.y, d = threadIdx.x;
    const uint32_t r0 = c * chunk, r1 = min(L, r0 + chunk);
    float s = 0.f;
    for (uint32_t r = r0; r < r1; r++)
        s += __half2float(k[QML_CAST(int64_t, r) * row + h * k_d + d]);
    part[(QML_CAST(size_t, h) * k_chunks + c) * k_d + d] = s;
}

//------------------------------------------------------------
//Func : kmean_k
//  in: part; L; mean [heads][128] (out)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_d) kmean_k(const float * part, uint32_t L, float * mean)
{
    const uint32_t h = blockIdx.x, d = threadIdx.x;
    float s = 0.f;
    for (uint32_t c = 0; c < k_chunks; c++)
        s += part[(QML_CAST(size_t, h) * k_chunks + c) * k_d + d];
    mean[h * k_d + d] = s / QML_CAST(float, L);
}

//------------------------------------------------------------
//Func : quant_k
//one block of blk rows of one head to int8: v = (x - mean) x mul, scale = max |v| / 127 (1 when all zero), round to nearest;
//rows past L zero
//  in: x; L; row; blk; mean (or NULL); mul; out [heads][L padded to blk][128]; sc [heads][blocks]; nb — blocks
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) quant_k(const __half * x, uint32_t L, int64_t row, uint32_t blk, const float * mean, float mul, int8_t * out, float * sc,
                                               uint32_t nb)
{
    __shared__ float red[8];
    const uint32_t b = blockIdx.x, h = blockIdx.y, n = blk * k_d;
    float mx = 0.f;
    for (uint32_t i = threadIdx.x; i < n; i += 256)
    {
        const uint32_t r = b * blk + i / k_d, d = i % k_d;
        if (r < L)
        {
            const float v = (__half2float(x[QML_CAST(int64_t, r) * row + h * k_d + d]) - (mean ? mean[h * k_d + d] : 0.f)) * mul;
            mx = fmaxf(mx, fabsf(v));
        }
    }
    for (int o = 16; o > 0; o >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (threadIdx.x % 32 == 0)
        red[threadIdx.x / 32] = mx;
    __syncthreads();
    mx = 0.f;
    for (int i = 0; i < 8; i++)
        mx = fmaxf(mx, red[i]);
    const float s = mx > 0.f ? mx / 127.f : 1.f;
    if (threadIdx.x == 0)
        sc[h * nb + b] = s;
    for (uint32_t i = threadIdx.x; i < n; i += 256)
    {
        const uint32_t r = b * blk + i / k_d, d = i % k_d;
        int q = 0;
        if (r < L)
        {
            const float v = (__half2float(x[QML_CAST(int64_t, r) * row + h * k_d + d]) - (mean ? mean[h * k_d + d] : 0.f)) * mul;
            q = max(-127, min(127, __float2int_rn(v / s)));
        }
        out[(QML_CAST(size_t, h) * nb * blk + QML_CAST(size_t, b) * blk + i / k_d) * k_d + d] = QML_CAST(int8_t, q);
    }
}

//------------------------------------------------------------
//Func : attn_i8_k
//192 query rows of head blockIdx.y against all keys (see the file comment)
//  in: qq [heads][nqp][128], sq [heads][nqp / 192]; kq [heads][nkp][128], sk [heads][nkp / 64]; v, o (f16, row elements apart);
//      n, L — real query rows and keys; nqp, nkp — padded
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nw * 32, 1) attn_i8_k(const int8_t * qq, const float * sq, const int8_t * kq, const float * sk, const __half * v, __half * o,
                                                         int64_t row, uint32_t n, uint32_t L, uint32_t nqp, uint32_t nkp)
{
    extern __shared__ __align__(16) uint8_t sm[];
    int8_t * Qs = QML_PTR_CAST(int8_t *, sm);
    int8_t * Ks = Qs + k_bq * k_qld;
    __half * Vs = QML_PTR_CAST(__half *, QML_PTR_CAST(void *, Ks + 2 * k_bk * k_qld));
    const uint32_t qb = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, w = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const uint32_t nt = nkp / k_bk;
    const int8_t * qg = qq + (QML_CAST(size_t, h) * nqp + QML_CAST(size_t, qb) * k_bq) * k_d;
    for (uint32_t i = tid; i < k_bq * k_d / 16; i += k_nw * 32)
        cp16(Qs + (i / 8) * k_qld + (i % 8) * 16, qg + QML_CAST(size_t, i / 8) * k_d + (i % 8) * 16, 16);
    auto load_kv = [&](uint32_t j, uint32_t s) {
        const int8_t * kg = kq + (QML_CAST(size_t, h) * nkp + QML_CAST(size_t, j) * k_bk) * k_d;
        for (uint32_t i = tid; i < k_bk * k_d / 16; i += k_nw * 32)
            cp16(Ks + (s * k_bk + i / 8) * k_qld + (i % 8) * 16, kg + QML_CAST(size_t, i / 8) * k_d + (i % 8) * 16, 16);
        for (uint32_t i = tid; i < k_bk * k_d / 8; i += k_nw * 32)
        {
            const uint32_t r = i / 16, c = (i % 16) * 8, key = j * k_bk + r;
            const bool ok = key < L;
            cp16(Vs + (s * k_bk + r) * k_vld + c, v + QML_CAST(int64_t, ok ? key : 0) * row + h * k_d + c, ok ? 16 : 0);
        }
    };
    load_kv(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    uint32_t qa[4][4];
    for (uint32_t ks = 0; ks < 4; ks++)
        ldsm4(qa[ks], Qs + (w * 16 + (lane % 8) + ((lane / 8) % 2) * 8) * k_qld + ks * 32 + (lane / 16) * 16);
    float oa[16][4];
    for (uint32_t i = 0; i < 16; i++)
        oa[i][0] = oa[i][1] = oa[i][2] = oa[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const float sqv = sq[h * (nqp / k_bq) + qb];
    for (uint32_t j = 0; j < nt; j++)
    {
        const uint32_t s = j & 1;
        if (j + 1 < nt)
            load_kv(j + 1, s ^ 1);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        // scores: 16 rows x 64 keys of this warp
        int acc[8][4];
        for (uint32_t i = 0; i < 8; i++)
            acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0;
        const int8_t * kt = Ks + s * k_bk * k_qld;
        for (uint32_t ks = 0; ks < 4; ks++)
            for (uint32_t np = 0; np < 4; np++)
            {
                uint32_t r[4];
                ldsm4(r, kt + (np * 16 + (lane % 8) + (lane / 16) * 8) * k_qld + ks * 32 + ((lane / 8) % 2) * 16);
                mma_i8(acc[2 * np], qa[ks], r[0], r[1]);
                mma_i8(acc[2 * np + 1], qa[ks], r[2], r[3]);
            }
        // the int32 sums as floats without I2F (|sum| < 2^22: 127 x 127 x 128): add to the bits of 1.5 x 2^23, subtract it as a float
        const float scl = sqv * sk[h * nt + j];
        const bool tail = (j + 1) * k_bk > L;
        float sf[8][4], mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (uint32_t i = 0; i < 8; i++)
#pragma unroll
            for (uint32_t e = 0; e < 4; e++)
            {
                float x = __int_as_float(acc[i][e] + 0x4B400000) - 12582912.f;
                if (tail && j * k_bk + i * 8 + 2 * t + (e & 1) >= L)
                    x = -INFINITY;
                sf[i][e] = x;
                if (e < 2)
                    mx0 = fmaxf(mx0, x);
                else
                    mx1 = fmaxf(mx1, x);
            }
#pragma unroll
        for (int d = 1; d <= 2; d <<= 1)
        {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, d));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, d));
        }
        // scores in log2 units: the sum x the tile's scale (positive: the maximum of the sums gives the maximum score)
        const float n0 = fmaxf(m0, mx0 * scl), n1 = fmaxf(m1, mx1 * scl);
        const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 8; i++)
        {
            sf[i][0] = exp2f(fmaf(sf[i][0], scl, -n0)), sf[i][1] = exp2f(fmaf(sf[i][1], scl, -n0));
            sf[i][2] = exp2f(fmaf(sf[i][2], scl, -n1)), sf[i][3] = exp2f(fmaf(sf[i][3], scl, -n1));
            s0 += sf[i][0] + sf[i][1], s1 += sf[i][2] + sf[i][3];
        }
        l0 = l0 * a0 + s0, l1 = l1 * a1 + s1, m0 = n0, m1 = n1;
        for (uint32_t i = 0; i < 16; i++)
            oa[i][0] *= a0, oa[i][1] *= a0, oa[i][2] *= a1, oa[i][3] *= a1;
        // P V
        const __half * vt = Vs + s * k_bk * k_vld;
        for (uint32_t kk = 0; kk < 4; kk++)
        {
            const uint32_t pa[4] = { pack_h2(sf[2 * kk][0], sf[2 * kk][1]), pack_h2(sf[2 * kk][2], sf[2 * kk][3]), pack_h2(sf[2 * kk + 1][0], sf[2 * kk + 1][1]),
                                     pack_h2(sf[2 * kk + 1][2], sf[2 * kk + 1][3]) };
            for (uint32_t dp = 0; dp < 8; dp++)
            {
                uint32_t r[4];
                ldsm4t(r, vt + (kk * 16 + (lane % 8) + ((lane / 8) % 2) * 8) * k_vld + dp * 16 + (lane / 16) * 8);
                mma_f16(oa[2 * dp], pa, r[0], r[1]);
                mma_f16(oa[2 * dp + 1], pa, r[2], r[3]);
            }
        }
        __syncthreads();
    }
    for (int d = 1; d <= 2; d <<= 1)
    {
        l0 += __shfl_xor_sync(0xffffffffu, l0, d);
        l1 += __shfl_xor_sync(0xffffffffu, l1, d);
    }
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    const uint32_t r0 = qb * k_bq + w * 16 + g, r1 = r0 + 8;
    for (uint32_t dt = 0; dt < 16; dt++)
    {
        const uint32_t c = h * k_d + dt * 8 + 2 * t;
        if (r0 < n)
            *QML_PTR_CAST(__half2 *, o + QML_CAST(int64_t, r0) * row + c) = __floats2half2_rn(oa[dt][0] * i0, oa[dt][1] * i0);
        if (r1 < n)
            *QML_PTR_CAST(__half2 *, o + QML_CAST(int64_t, r1) * row + c) = __floats2half2_rn(oa[dt][2] * i1, oa[dt][3] * i1);
    }
}
} // namespace

//------------------------------------------------------------
//Type : gattn — the buffers of a largest call
//------------------------------------------------------------
struct gattn
{
    uint32_t heads = 0, max_q = 0, max_kv = 0;
    int8_t * qq = nullptr, * kq = nullptr;
    float *  sq = nullptr, * sk = nullptr, * part = nullptr, * mean = nullptr;
};

//------------------------------------------------------------
//Func : gattn_create
//  in: heads; max_q, max_kv; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string gattn_create(uint32_t heads, uint32_t max_q, uint32_t max_kv, gattn ** out)
{
    *out = nullptr;
    if (!heads || !max_q || !max_kv)
        return "arguments";
    gattn * a = new gattn();
    a->heads = heads, a->max_q = max_q, a->max_kv = max_kv;
    const size_t nqp = (max_q + k_bq - 1) / k_bq * k_bq, nkp = (max_kv + k_bk - 1) / k_bk * k_bk;
    if (cudaMalloc(&a->qq, heads * nqp * k_d) != cudaSuccess || cudaMalloc(&a->kq, heads * nkp * k_d) != cudaSuccess ||
        cudaMalloc(&a->sq, heads * (nqp / k_bq) * 4) != cudaSuccess || cudaMalloc(&a->sk, heads * (nkp / k_bk) * 4) != cudaSuccess ||
        cudaMalloc(&a->part, QML_CAST(size_t, heads) * k_chunks * k_d * 4) != cudaSuccess || cudaMalloc(&a->mean, QML_CAST(size_t, heads) * k_d * 4) != cudaSuccess ||
        cudaFuncSetAttribute(attn_i8_k, cudaFuncAttributeMaxDynamicSharedMemorySize, QML_CAST(int, k_smem)) != cudaSuccess)
    {
        gattn_destroy(a);
        return "int8 attention buffers (device memory)";
    }
    *out = a;
    return "";
}

//------------------------------------------------------------
//Func : gattn_run
//  in: a; q, k, v, o; n, n_kv; row; scale; st
// out: empty, or what failed
//------------------------------------------------------------
std::string gattn_run(gattn * a, const __half * q, const __half * k, const __half * v, __half * o, uint32_t n, uint32_t n_kv, int64_t row, float scale,
                      cudaStream_t st)
{
    if (!a || !q || !k || !v || !o || !n || !n_kv || n > a->max_q || n_kv > a->max_kv || row < QML_CAST(int64_t, a->heads) * k_d)
        return "arguments";
    const uint32_t nqp = (n + k_bq - 1) / k_bq * k_bq, nkp = (n_kv + k_bk - 1) / k_bk * k_bk, H = a->heads;
    const uint32_t chunk = (n_kv + k_chunks - 1) / k_chunks;
    kpart_k<<<dim3(H, k_chunks), k_d, 0, st>>>(k, n_kv, row, chunk, a->part);
    kmean_k<<<H, k_d, 0, st>>>(a->part, n_kv, a->mean);
    quant_k<<<dim3(nkp / k_bk, H), 256, 0, st>>>(k, n_kv, row, k_bk, a->mean, 1.f, a->kq, a->sk, nkp / k_bk);
    quant_k<<<dim3(nqp / k_bq, H), 256, 0, st>>>(q, n, row, k_bq, nullptr, scale * 1.4426950408889634f, a->qq, a->sq, nqp / k_bq);
    attn_i8_k<<<dim3(nqp / k_bq, H), k_nw * 32, k_smem, st>>>(a->qq, a->sq, a->kq, a->sk, v, o, row, n, n_kv, nqp, nkp);
    return cudaGetLastError() == cudaSuccess ? "" : "int8 attention kernels";
}

//------------------------------------------------------------
//Func : gattn_destroy
//  in: a
// out: none
//------------------------------------------------------------
void gattn_destroy(gattn * a)
{
    if (!a)
        return;
    for (void * p : { QML_PTR_CAST(void *, a->qq), QML_PTR_CAST(void *, a->kq), QML_PTR_CAST(void *, a->sq), QML_PTR_CAST(void *, a->sk), QML_PTR_CAST(void *, a->part),
                      QML_PTR_CAST(void *, a->mean) })
        cudaFree(p);
    delete a;
}
