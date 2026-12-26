// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
// engine/deepseek41/qml_deepseek41_kern.cuh — DeepSeek-V4.1-Flash separate test: device kernels (first version: plain CUDA, written to
// follow the official inference code's numerics — inference/model.py and kernel.py — step by step, not for speed).
// Activations of fp8 / fp4 linears are quantized as the reference does (fp8 e4m3, one power-of-two scale per 32 values),
// weights stay as stored (fp8 e4m3 with ue8m0 scales per 32 x 32 block, fp4 e2m1 with ue8m0 scales per 32 along K).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "qml_device_kind.cuh"           // the build's device kind (src/device/<kind>/)
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

namespace ds41
{
// the backbone's window keys per sequence: 128 + room for the rows of a verification pass, so rows of rejected drafts
// overwrite only positions no later row reads (position % RING)
constexpr int RING = 136;
// programmatic dependent launch: wait for the kernels before on the stream (their writes visible), and let the next kernel
// start (its blocks wait in their own gd_wait)
__device__ __forceinline__ void gd_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void gd_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
// L2 prefetch of bytes [p, p + n) by the block's threads (128-byte lines)
__device__ __forceinline__ void l2_prefetch(const void * p, size_t n)
{
    const char * c = (const char *)p;
    for (size_t o = (size_t)threadIdx.x * 128; o < n; o += (size_t)blockDim.x * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o));
}
// weights pulled into L2 ahead of their linears, from a side stream: up to three byte ranges in 4 KB bulk prefetches
// spread over the grid (cp.async.bulk.prefetch.L2; the data is not changed)
__global__ void pf_l2_k(const uint8_t * a, long na, const uint8_t * b, long nb_, const uint8_t * c, long nc)
{
    const uint8_t * p[3] = {a, b, c};
    long n[3] = {na, nb_, nc};
    long th = (long)blockIdx.x * blockDim.x + threadIdx.x, st = (long)gridDim.x * blockDim.x;
    for (int r = 0; r < 3; r++) {
        if (!p[r]) continue;
        for (long o = th * 4096; o < n[r]; o += st * 4096) {
            unsigned sz = (unsigned)(n[r] - o < 4096 ? ((n[r] - o) & ~15L) : 4096);
            if (sz) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p[r] + o), "r"(sz) : "memory");
        }
    }
}
//------------------------------------------------------------
// number formats
//------------------------------------------------------------
__device__ __forceinline__ float e8m0_f(uint8_t b)
{
    return b == 0 ? 5.877471754111438e-39f : __int_as_float((int)b << 23);
}
__device__ __forceinline__ float fp8_f(uint8_t b)
{
    __nv_fp8_e4m3 t;
    t.__x = b;
    return float(t);
}
__device__ __forceinline__ uint8_t f_fp8(float x)
{
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
// e2m1 code -> float built in registers (a table here becomes local memory)
__device__ __forceinline__ float fp4_f(uint32_t n)
{
    uint32_t e = (n >> 1) & 3, m = n & 1;
    uint32_t b = e ? ((e + 126u) << 23) | (m << 22) : (m ? 0x3F000000u : 0u);
    return __uint_as_float(b | ((n & 8u) << 28));
}
// pair decoders (hardware cvt): two e4m3 values from 16 bits, two e2m1 values from 8 bits (low nibble first)
__device__ __forceinline__ float2 fp8x2_f(uint32_t v)
{
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
    return __half22float2(*(__half2 *)&h);
}
// e2m1 pair (low nibble first) -> raw half2 bits. Compute capability 10.x: the hardware cvt; sm_90 has none (the library's
// software path is slow): the 3 magnitude bits go to half bits 9..11 (exponent e, mantissa m: 2^(e-15) (1 + m/2), e = 0 the
// subnormal m 2^-15) and a multiply by 2^14 (exact) gives 2^(e-1) (1 + m/2) / 0.5 / 0 — the e2m1 values
// (the build's device kind: the hardware cvt on 10.x, integer operations on sm_90, qml_device_kind.cuh)
__device__ __forceinline__ uint32_t fp4x2_bits(uint32_t v)
{
    return qml_dk_fp4x2_bits(v);
}
__device__ __forceinline__ float2 fp4x2_f(uint32_t v)
{
    return qml_dk_fp4x2_f(v);
}
// sum of 32 products: x 32 e4m3 (x0, x1) times w 32 e2m1 (16 bytes), fp32 (every product is exact)
__device__ __forceinline__ float dot32_f8f4(uint4 x0, uint4 x1, uint4 w)
{
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float d = 0.f;
#pragma unroll
    for (int b = 0; b < 16; b++) {
        float2 xv = fp8x2_f(xw[b >> 1] >> (16 * (b & 1)));
        float2 wv = fp4x2_f(ww[b >> 2] >> (8 * (b & 3)));
        d = fmaf(xv.x, wv.x, d);
        d = fmaf(xv.y, wv.y, d);
    }
    return d;
}
// the dot of 32 e4m3 activations (decoded once into xf: pairs of values 2b, 2b + 1) with 32 e2m1 weights; the same
// order of products as dot32_f8f4
__device__ __forceinline__ void x32_dec(uint4 x0, uint4 x1, float2 * xf)
{
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int b = 0; b < 16; b++) xf[b] = fp8x2_f(xw[b >> 1] >> (16 * (b & 1)));
}
__device__ __forceinline__ float dot32_xf4(const float2 * xf, uint4 w)
{
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float d = 0.f;
#pragma unroll
    for (int b = 0; b < 16; b++) {
        float2 wv = fp4x2_f(ww[b >> 2] >> (8 * (b & 3)));
        d = fmaf(xf[b].x, wv.x, d);
        d = fmaf(xf[b].y, wv.y, d);
    }
    return d;
}
// a 3-bit block of the store format ds41-expert-3bit-1 (12 bytes: sign bits, 2-bit levels of values 0..15, of 16..31) as
// the 32 e2m1 codes dot32_xf4 reads (value i in nibble i, low nibble first): level m -> code {0, 1, 2, 4} [m] = m + (m & m >> 1
// & 1), sign in bit 3
__device__ __forceinline__ uint32_t w3_word(uint32_t m8, uint32_t s8)
{
    uint32_t x = m8 & 0xffffu;
    x = (x | (x << 8)) & 0x00ff00ffu;
    x = (x | (x << 4)) & 0x0f0f0f0fu;
    x = (x | (x << 2)) & 0x33333333u;
    x += (x >> 1) & x & 0x11111111u;
    uint32_t g = s8 & 0xffu;
    g = (g | (g << 12)) & 0x000f000fu;
    g = (g | (g << 6)) & 0x03030303u;
    g = (g | (g << 3)) & 0x11111111u;
    return x | (g << 3);
}
__device__ __forceinline__ uint4 w3_nib(const uint8_t * p)
{
    const uint32_t sg = *(const uint32_t *)p, m0 = *(const uint32_t *)(p + 4), m1 = *(const uint32_t *)(p + 8);
    return make_uint4(w3_word(m0, sg), w3_word(m0 >> 16, sg >> 8), w3_word(m1, sg >> 16), w3_word(m1 >> 16, sg >> 24));
}
// round to the e2m1 grid, nearest, ties to the even code (x already in [-6, 6])
__device__ __forceinline__ float fp4_round(float x)
{
    float a = fabsf(x), r;
    if (a <= 0.25f) r = 0.f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.f;
    else if (a < 3.5f) r = 3.f;
    else if (a <= 5.f) r = 4.f;
    else r = 6.f;
    return copysignf(r, x);
}
// the reference's fast_round_scale: 2 ^ ceil(log2(amax * inv))
__device__ __forceinline__ float round_scale(float amax, float inv)
{
    uint32_t b = __float_as_uint(amax * inv);
    int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) ? 1 : 0);
    return __int_as_float((e + 127) << 23);
}
__device__ __forceinline__ float warp_sum(float v)
{
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v)
{
    for (int o = 16; o; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float bfr(float x)
{
    return __bfloat162float(__float2bfloat16(x));
}

//------------------------------------------------------------
// activation quantization: one thread per 32 values
//------------------------------------------------------------
// fp8 e4m3 with a power-of-two scale (act_quant, scale_fmt ue8m0); x [T][K] bf16 (row stride ldx) -> q [T][K], s [T][K/32]
// act_q_k with one warp per 32-value block and one lane per value (the same values)
__global__ void act_qw_k(const bf16 * x, int ldx, int T, int K, uint8_t * q, float * s)
{
    gd_wait();
    gd_launch();
    int nb = K / 32;
    long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (i >= (long)T * nb) return;
    int t = i / nb, b = i % nb;
    float v = __bfloat162float(x[(long)t * ldx + b * 32 + lane]), amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    q[(long)t * K + b * 32 + lane] = f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f));
    if (lane == 0) s[i] = sc;
}
__global__ void act_q_k(const bf16 * x, int ldx, int T, int K, uint8_t * q, float * s)
{
    gd_wait();
    gd_launch();
    int nb = K / 32;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * nb) return;
    int t = i / nb, b = i % nb;
    const bf16 * p = x + (long)t * ldx + b * 32;
    float v[32], amax = 0.f;
    for (int j = 0; j < 32; j++) { v[j] = __bfloat162float(p[j]); amax = fmaxf(amax, fabsf(v[j])); }
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    uint8_t * o = q + (long)t * K + b * 32;
    for (int j = 0; j < 32; j++) o[j] = f_fp8(fminf(fmaxf(v[j] / sc, -448.f), 448.f));
    s[i] = sc;
}
// in place quantize-dequantize: mode 0 fp8 e4m3 / ue8m0 block 32, 1 fp4 / ue8m0 block 32, 2 fp4 / e4m3 scale block 16
__global__ void qdq_k(bf16 * x, int ldx, int T, int K, int mode)
{
    gd_wait();
    gd_launch();
    int bs = mode == 2 ? 16 : 32, nb = K / bs;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * nb) return;
    int t = i / nb, b = i % nb;
    bf16 * p = x + (long)t * ldx + b * bs;
    // the block's values read and written 16 bytes at a time (its start is 32-byte aligned: rows and blocks of 16 / 32 bf16)
    __align__(16) bf16 e[32];
    for (int j = 0; j < bs / 8; j++) ((uint4 *)e)[j] = ((const uint4 *)p)[j];
    float v[32], amax = 0.f;
    for (int j = 0; j < bs; j++) { v[j] = __bfloat162float(e[j]); amax = fmaxf(amax, fabsf(v[j])); }
    if (mode == 0) {
        float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
        for (int j = 0; j < bs; j++) e[j] = __float2bfloat16(fp8_f(f_fp8(fminf(fmaxf(v[j] / sc, -448.f), 448.f))) * sc);
    } else if (mode == 1) {
        float sc = round_scale(fmaxf(amax, 6.f * 1.1754943508222875e-38f), 1.f / 6.f);
        for (int j = 0; j < bs; j++) e[j] = __float2bfloat16(fp4_round(fminf(fmaxf(v[j] / sc, -6.f), 6.f)) * sc);
    } else {
        float sc = fp8_f(f_fp8(fmaxf(amax, 6.f * 0.001953125f) / 6.f));
        for (int j = 0; j < bs; j++) e[j] = __float2bfloat16(fp4_round(fminf(fmaxf(v[j] / sc, -6.f), 6.f)) * sc);
    }
    for (int j = 0; j < bs / 8; j++) ((uint4 *)p)[j] = ((const uint4 *)e)[j];
}

//------------------------------------------------------------
// linears. One warp per output column n and 8 rows; lanes walk the 32-value K blocks.
//------------------------------------------------------------
// fp8 activations x fp8 (WT 0: scales [ceil(N/32)][K/32]) or fp4 (WT 1: packed [N][K/2], scales [N][K/32]) weights.
// gn > 0: grouped (block-diagonal) weight — column n reads the activations at (n / gn) * K (wo_a).
// out: yb bf16 [T][ldy] (or yf fp32 when yb is NULL)
// LQ_CN output columns per warp (their weight loads issued together); per column the same sum order as one column per warp
constexpr int LQ_CN = 4;
template <int WT>
__global__ void lin_q_k(const uint8_t * xq, const float * xs, int ldxq, int T, int K, const uint8_t * W, const uint8_t * Ws,
                        int N, int gn, bf16 * yb, float * yf, int ldy)
{
    gd_wait();
    gd_launch();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * 8 + warp) * LQ_CN;
    int t0 = blockIdx.y * 8;
    if (n0 >= N) return;
    int nb = K / 32;
    long xoff = gn > 0 ? (long)(n0 / gn) * K : 0;
    float acc[8][LQ_CN];
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < LQ_CN; c++) acc[r][c] = 0.f;
    for (int kb = lane; kb < nb; kb += 32) {
        uint4 wa[LQ_CN], wb[LQ_CN];
        float sw[LQ_CN];
#pragma unroll
        for (int c = 0; c < LQ_CN; c++) {
            int n = n0 + c;
            if (WT == 0) {
                const uint4 * wp = (const uint4 *)(W + (long)n * K + kb * 32);
                wa[c] = wp[0];
                wb[c] = wp[1];
                sw[c] = e8m0_f(Ws[(long)(n / 32) * nb + kb]);
            } else {
                wa[c] = *(const uint4 *)(W + (long)n * (K / 2) + kb * 16);
                sw[c] = e8m0_f(Ws[(long)n * nb + kb]);
            }
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            int t = t0 + r;
            if (t >= T) continue;
            const uint4 * xp = (const uint4 *)(xq + (long)t * ldxq + xoff + kb * 32);
            uint4 a = xp[0], b = xp[1];
            const uint32_t xw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float sx = xs[(long)t * (ldxq / 32) + (xoff / 32) + kb];
#pragma unroll
            for (int c = 0; c < LQ_CN; c++) {
                float d = 0.f;
                if (WT == 0) {
                    const uint32_t ww[8] = {wa[c].x, wa[c].y, wa[c].z, wa[c].w, wb[c].x, wb[c].y, wb[c].z, wb[c].w};
#pragma unroll
                    for (int j = 0; j < 16; j++) {
                        float2 f = fp8x2_f(xw[j >> 1] >> (16 * (j & 1)));
                        float2 w = fp8x2_f(ww[j >> 1] >> (16 * (j & 1)));
                        d += f.x * w.x;
                        d += f.y * w.y;
                    }
                } else {
                    const uint32_t ww[4] = {wa[c].x, wa[c].y, wa[c].z, wa[c].w};
#pragma unroll
                    for (int j = 0; j < 16; j++) {
                        float2 f = fp8x2_f(xw[j >> 1] >> (16 * (j & 1)));
                        float2 w = fp4x2_f(ww[j >> 2] >> (8 * (j & 3)));
                        d += f.x * w.x;
                        d += f.y * w.y;
                    }
                }
                acc[r][c] += d * sx * sw[c];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
        int t = t0 + r;
        if (t >= T) continue;
#pragma unroll
        for (int c = 0; c < LQ_CN; c++) {
            float v = warp_sum(acc[r][c]);
            if (lane == 0) {
                if (yb) yb[(long)t * ldy + n0 + c] = __float2bfloat16(v);
                else yf[(long)t * ldy + n0 + c] = v;
            }
        }
    }
}
// e2m1 x 8 (one word, low nibble first) -> e4m3 x 8 (lo: elements 0..3, hi: 4..7); exact (every e2m1 value is an e4m3 value)
__device__ __forceinline__ void fp4x8_e4m3(uint32_t w, uint32_t & lo, uint32_t & hi)
{
    const uint32_t T0 = 0x3C383000u, T1 = 0x4C484440u;   // e4m3 of 0, 0.5, 1, 1.5 | 2, 3, 4, 6
    uint32_t a = w & 0xffffu, b = w >> 16;
    lo = __byte_perm(T0, T1, a & 0x7777u) | ((a & 0x8u) << 4) | ((a & 0x80u) << 8) | ((a & 0x800u) << 12) | ((a & 0x8000u) << 16);
    hi = __byte_perm(T0, T1, b & 0x7777u) | ((b & 0x8u) << 4) | ((b & 0x80u) << 8) | ((b & 0x800u) << 12) | ((b & 0x8000u) << 16);
}
// d = A (16 x 32 e4m3) * B (32 x 8 e4m3), fp32, C = 0
__device__ __forceinline__ void mma_e4m3(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float * d)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
// weights of lin_mma_k in mma order: tile (n / 16, K block kb) at (n / 16 * nb + kb) * TB bytes (TB 512 fp8, 256 fp4);
// in a tile lane L (g = L / 4, q = L % 4) holds TB / 32 bytes: the half of its bytes from row g, then from row g + 8
// (fp8: bytes q * 8 .. q * 8 + 7 of the block; fp4: bytes q * 4 .. q * 4 + 3). Rows of K values (fp8 K bytes, fp4 K / 2)
__global__ void repack_mma_k(const uint8_t * W, uint8_t * O, int N, int K, int fp4)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 32;
    if (i >= (long)(N / 16) * nb * 32) return;
    long tile = i / 32;
    int L = i % 32, g = L >> 2, q = L & 3;
    long n16 = tile / nb;
    int kb = tile % nb;
    long r0 = n16 * 16 + g, r1 = r0 + 8;
    if (!fp4) {
        uint8_t * o = O + tile * 512 + L * 16;
        for (int j = 0; j < 8; j++) { o[j] = W[r0 * K + kb * 32 + q * 8 + j]; o[8 + j] = W[r1 * K + kb * 32 + q * 8 + j]; }
    } else {
        uint8_t * o = O + tile * 256 + L * 8;
        for (int j = 0; j < 4; j++) { o[j] = W[r0 * (K / 2) + kb * 16 + q * 4 + j]; o[4 + j] = W[r1 * (K / 2) + kb * 16 + q * 4 + j]; }
    }
}
// repack_mma_k's fp8 order back to rows of K bytes (lin_tc_k)
__global__ void unpack_mma_k(const uint8_t * O, uint8_t * W, int N, int K)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = K / 32, L = i % 32, g = L >> 2, q = L & 3;
    const long tile = i / 32;
    if (tile >= (long)(N / 16) * nb) return;
    const long r0 = tile / nb * 16 + g, c0 = tile % nb * 32 + q * 8;
    const uint4 v = *(const uint4 *)(O + tile * 512 + L * 16);
    *(uint2 *)(W + r0 * K + c0) = make_uint2(v.x, v.y);
    *(uint2 *)(W + (r0 + 8) * K + c0) = make_uint2(v.z, v.w);
}
// the lin_q_k linear on tensor cores (weights in repack_mma_k order): a block of WPB warps makes WPB / KS tiles of 16
// output columns x 8 rows; the KS warps of a tile each take a contiguous run of the 32-value K blocks; one mma per K block (A = 16 weight rows, B = 8 activation rows), then * x scale * w scale.
// Within a K block lane (g = lane / 4, q = lane % 4) holds the bytes q * 8 .. q * 8 + 7 of weight rows g, g + 8 and of
// activation row g (the same k order on both sides, so the block's dot product is the same set of products).
template <int WT, int KS, int WPB>
__global__ void __launch_bounds__(WPB * 32) lin_mma_k(const uint8_t * xq, const float * xs, int ldxq, int T, int K, const uint8_t * W,
                                                     const uint8_t * Ws, int N, int gn, bf16 * yb, float * yf, int ldy)
{
    constexpr int RT = WPB / KS;   // 16-row tiles per block; KS warps share one tile's K blocks
    __shared__ float red[WPB][32][4];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    int rt = warp / KS, ks = warp % KS;
    int nb = K / 32;
    {   // this block's weight tiles into L2 before the wait (weights do not depend on the kernels before)
        size_t tb = WT == 0 ? 512 : 256;
        int nt = min(RT, N / 16 - (int)blockIdx.x * RT);
        if (nt > 0) l2_prefetch(W + (size_t)blockIdx.x * RT * nb * tb, (size_t)nt * nb * tb);
    }
    gd_wait();
    gd_launch();
    int n0 = (blockIdx.x * RT + rt) * 16, t0 = blockIdx.y * 8;
    bool nv = n0 < N;
    long xoff = gn > 0 ? (long)(min(n0, N - 16) / gn) * K : 0;
    int tb = t0 + g;   // the activation row this lane loads
    bool tbv = tb < T;
    int tc0 = t0 + 2 * q, tc1 = tc0 + 1;   // the rows of this lane's results
    const float * xs0 = xs + (long)min(tc0, T - 1) * (ldxq / 32) + xoff / 32;
    const float * xs1 = xs + (long)min(tc1, T - 1) * (ldxq / 32) + xoff / 32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    // warp ks of a tile takes the contiguous K blocks [ks nb / KS, (ks + 1) nb / KS), LM_U blocks' loads issued before
    // their products
    constexpr int LM_U = 8;
    int kb0 = ks * nb / KS, kb1 = nv ? (ks + 1) * nb / KS : kb0;
    const uint8_t * wt = W + (long)(n0 / 16) * nb * (WT == 0 ? 512 : 256);   // this tile's K blocks (repack_mma_k order)
    const uint8_t * xr = xq + (long)tb * ldxq + xoff;
    for (int kc = kb0; kc < kb1; kc += LM_U) {
        uint2 r0[LM_U], r1[LM_U], xb[LM_U];
        float sw0[LM_U], sw1[LM_U], sx0[LM_U], sx1[LM_U];
#pragma unroll
        for (int u = 0; u < LM_U; u++) {
            int kb = kc + u;
            r0[u] = r1[u] = xb[u] = make_uint2(0u, 0u);
            sw0[u] = sw1[u] = sx0[u] = sx1[u] = 0.f;
            if (kb < kb1) {
                if (WT == 0) {
                    uint4 v = *(const uint4 *)(wt + (long)kb * 512 + lane * 16);
                    r0[u] = make_uint2(v.x, v.y);
                    r1[u] = make_uint2(v.z, v.w);
                    sw0[u] = sw1[u] = e8m0_f(Ws[(long)(n0 / 32) * nb + kb]);
                } else {
                    uint2 v = *(const uint2 *)(wt + (long)kb * 256 + lane * 8);
                    r0[u].x = v.x;
                    r1[u].x = v.y;
                    sw0[u] = e8m0_f(Ws[(long)(n0 + g) * nb + kb]);
                    sw1[u] = e8m0_f(Ws[(long)(n0 + g + 8) * nb + kb]);
                }
                if (tbv) xb[u] = *(const uint2 *)(xr + kb * 32 + q * 8);
                sx0[u] = xs0[kb];
                sx1[u] = xs1[kb];
            }
        }
#pragma unroll
        for (int u = 0; u < LM_U; u++) {
            uint32_t a0, a1, a2, a3;
            if (WT == 0) { a0 = r0[u].x; a2 = r0[u].y; a1 = r1[u].x; a3 = r1[u].y; }
            else { fp4x8_e4m3(r0[u].x, a0, a2); fp4x8_e4m3(r1[u].x, a1, a3); }
            float d[4];
            mma_e4m3(a0, a1, a2, a3, xb[u].x, xb[u].y, d);
            acc[0] += d[0] * sx0[u] * sw0[u];
            acc[1] += d[1] * sx1[u] * sw0[u];
            acc[2] += d[2] * sx0[u] * sw1[u];
            acc[3] += d[3] * sx1[u] * sw1[u];
        }
    }
    if (KS > 1) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
        __syncthreads();
        if (ks != 0) return;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[i] = 0.f;
            for (int w = 0; w < KS; w++) acc[i] += red[rt * KS + w][lane][i];
        }
    }
    if (!nv) return;
    int nr[2] = {n0 + g, n0 + g + 8}, tr[2] = {tc0, tc1};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int n = nr[i >> 1], t = tr[i & 1];
        if (t < T) {
            if (yb) yb[(long)t * ldy + n] = __float2bfloat16(acc[i]);
            else yf[(long)t * ldy + n] = acc[i];
        }
    }
}
// lin_mma_k's K split for a shape: KS warps per 16-row tile (up to 16, each warp at least 8 K blocks) so the GPU has
// about 2,400 warps and a warp at most 64 K blocks
static inline int lin_mma_ks(int N, int K, int lim = 1600)   // lim 2400 before 12-11, 1200 until b60 (1600: wo_b ks 4 -> 8, pass bench verification 8.41 -> 8.33 ms)
{
    int tiles = N / 16, nb = K / 32, ks = 1;
    while (ks < 16 && nb / (ks * 2) >= 8 && (tiles * ks < lim || nb / ks > 64)) ks *= 2;
    return ks;
}
// bf16 weights [N][K] in tile order for lin_bmma_k: tile (n / 16, K block of 16) at (n / 16 * K / 16 + kb) * 512 bytes;
// in a tile lane L (g = L / 4, q = L % 4) holds 8 bf16: row g's values q * 4 .. q * 4 + 3, then row g + 8's
__global__ void repack_bmma_k(const bf16 * W, bf16 * O, int N, int K)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int nb = K / 16;
    if (i >= (long)(N / 16) * nb * 32) return;
    long tile = i / 32;
    int L = i % 32, g = L >> 2, q = L & 3;
    long n16 = tile / nb;
    int kb = tile % nb;
    long r0 = n16 * 16 + g, r1 = r0 + 8;
    bf16 * o = O + tile * 256 + L * 8;
    for (int j = 0; j < 4; j++) { o[j] = W[r0 * K + kb * 16 + q * 4 + j]; o[4 + j] = W[r1 * K + kb * 16 + q * 4 + j]; }
}
// d += A (16 x 16 bf16) * B (16 x 8 bf16), fp32
__device__ __forceinline__ void mma_bf16(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float * d)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// y [T][ldy] (fp32 yf or bf16 yb) = x (bf16 [T][ldx]) . W^T on tensor cores, W in repack_bmma_k order (N, K multiples of 16);
// as lin_mma_k: WPB / KS 16-row tiles per block, KS warps split a tile's K blocks, 8 rows of x per mma; fp32 sums
template <int KS, int WPB>
__global__ void __launch_bounds__(WPB * 32) lin_bmma_k(const bf16 * x, int ldx, int T, int K, const bf16 * W, int N, float * yf,
                                                       bf16 * yb, int ldy)
{
    constexpr int RT = WPB / KS;
    __shared__ float red[WPB][32][4];
    gd_wait();
    gd_launch();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    int rt = warp / KS, ks = warp % KS;
    int nb = K / 16;
    int n0 = (blockIdx.x * RT + rt) * 16, t0 = blockIdx.y * 8;
    bool nv = n0 < N;
    int tb = t0 + g;
    bool tbv = tb < T;
    const bf16 * wt = W + (long)(n0 / 16) * nb * 256;
    const bf16 * xr = x + (long)tb * ldx;
    int kb0 = ks * nb / KS, kb1 = nv ? (ks + 1) * nb / KS : kb0;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr int U = 8;
    for (int kc = kb0; kc < kb1; kc += U) {
        uint4 a[U];
        uint2 b[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int kb = kc + u;
            a[u] = make_uint4(0u, 0u, 0u, 0u);
            b[u] = make_uint2(0u, 0u);
            if (kb < kb1) {
                a[u] = *(const uint4 *)(wt + (long)kb * 256 + lane * 8);
                if (tbv) b[u] = *(const uint2 *)(xr + kb * 16 + q * 4);
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) mma_bf16(a[u].x, a[u].z, a[u].y, a[u].w, b[u].x, b[u].y, acc);
    }
    if (KS > 1) {
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
        __syncthreads();
        if (ks != 0) return;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[i] = 0.f;
            for (int w = 0; w < KS; w++) acc[i] += red[rt * KS + w][lane][i];
        }
    }
    if (!nv) return;
    int nr[2] = {n0 + g, n0 + g + 8}, tr[2] = {t0 + 2 * q, t0 + 2 * q + 1};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int n = nr[i >> 1], t = tr[i & 1];
        if (t < T) {
            if (yb) yb[(long)t * ldy + n] = __float2bfloat16(acc[i]);
            else yf[(long)t * ldy + n] = acc[i];
        }
    }
}
// lin_bmma_k's K split: as lin_mma_ks for K blocks of 16
static inline int lin_bmma_ks(int N, int K)
{
    int tiles = N / 16, nb = K / 16, ks = 1;
    while (ks < 16 && nb / (ks * 2) >= 8 && (tiles * ks < 2400 || nb / ks > 64)) ks *= 2;
    return ks;
}
// float math linear: x (XT bf16 or fp32) [T][ldx] times W (WT bf16 or fp32) [N][K]; fp32 sums; out fp32 or bf16
template <typename XT, typename WT>
__global__ void lin_f_k(const XT * x, int ldx, int T, int K, const WT * W, int N, float * yf, bf16 * yb, int ldy)
{
    gd_wait();
    gd_launch();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp;
    int t0 = blockIdx.y * 8;
    if (n >= N) return;
    float acc[8];
    for (int r = 0; r < 8; r++) acc[r] = 0.f;
    const WT * wr = W + (long)n * K;
    if constexpr (sizeof(WT) == 2 && sizeof(XT) == 2) {
        if (K % 256 == 0) {   // bf16 x bf16: 16-byte loads, 8 values per lane
            for (int k = lane * 8; k < K; k += 256) {
                uint4 wv = *(const uint4 *)(wr + k);
                const __nv_bfloat162 * w2 = (const __nv_bfloat162 *)&wv;
                float2 w[4];
#pragma unroll
                for (int j = 0; j < 4; j++) w[j] = __bfloat1622float2(w2[j]);
                for (int r = 0; r < 8; r++) {
                    int t = t0 + r;
                    if (t >= T) break;
                    uint4 xv = *(const uint4 *)(x + (long)t * ldx + k);
                    const __nv_bfloat162 * x2 = (const __nv_bfloat162 *)&xv;
                    float d = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) { float2 f = __bfloat1622float2(x2[j]); d += f.x * w[j].x + f.y * w[j].y; }
                    acc[r] += d;
                }
            }
            goto done;
        }
    }
    for (int k = lane * 4; k < K; k += 128) {
        float w[4];
        for (int j = 0; j < 4; j++) w[j] = (float)wr[k + j];
        for (int r = 0; r < 8; r++) {
            int t = t0 + r;
            if (t >= T) break;
            const XT * xr = x + (long)t * ldx + k;
            acc[r] += (float)xr[0] * w[0] + (float)xr[1] * w[1] + (float)xr[2] * w[2] + (float)xr[3] * w[3];
        }
    }
done:
    for (int r = 0; r < 8; r++) {
        int t = t0 + r;
        if (t >= T) break;
        float v = warp_sum(acc[r]);
        if (lane == 0) {
            if (yb) yb[(long)t * ldy + n] = __float2bfloat16(v);
            else yf[(long)t * ldy + n] = v;
        }
    }
}

//------------------------------------------------------------
// norms, rope, hyper-connections
//------------------------------------------------------------
// RMSNorm: out = bf16(w * (x * rsqrt(mean(x^2) + eps))); one block per row; x bf16 or fp32
template <typename XT>
__global__ void rmsnorm_k(const XT * x, int ldx, int D, const bf16 * w, float eps, bf16 * y, int ldy)
{
    gd_wait();
    gd_launch();
    __shared__ float red[32];
    int t = blockIdx.x;
    const XT * xr = x + (long)t * ldx;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = (float)xr[i]; s += v * v; }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    float r = rsqrtf(red[0] / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        y[(long)t * ldy + i] = __float2bfloat16(__bfloat162float(w[i]) * ((float)xr[i] * r));
}
// after the joint wq_a | wkv linear (row [QL | HD] of qkv): q part (qn values, when qw is given) rmsnorm into qr and its
// fp8 values into q8 / qs (as rmsnorm_q_k); kv part (kn values) rmsnorm, rope of its last 64 values, fp8 quantize-dequantize
// into kvp (as rmsnorm_k, rope_k, qdq_k mode 0). One block of 1024 threads per row; the same sums in the same order
__global__ void __launch_bounds__(1024) qkv_post_k(const bf16 * qkv, int ld, int qn, int kn, const bf16 * qw, const bf16 * kw,
                                                   float eps, const int * pos, const float2 * tab, bf16 * qr, uint8_t * q8,
                                                   float * qs, bf16 * kvp)
{
    gd_wait();
    gd_launch();
    __shared__ float rq[32], rk[8];
    int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bf16 * xq = qkv + (long)t * ld, * xk = xq + qn;
    // sums of squares: q over 1024 threads (rmsnorm_q_k), kv over the first 256 (rmsnorm_k)
    float sq = 0.f, sk = 0.f;
    if (qw) for (int i = threadIdx.x; i < qn; i += 1024) { float v = __bfloat162float(xq[i]); sq += v * v; }
    if (threadIdx.x < 256) for (int i = threadIdx.x; i < kn; i += 256) { float v = __bfloat162float(xk[i]); sk += v * v; }
    sq = warp_sum(sq);
    sk = warp_sum(sk);
    if (lane == 0) { rq[warp] = sq; if (warp < 8) rk[warp] = sk; }
    __syncthreads();
    if (warp == 0) {
        float v = rq[lane];
        v = warp_sum(v);
        float u = lane < 8 ? rk[lane] : 0.f;
        u = warp_sum(u);
        if (lane == 0) { rq[0] = v; rk[0] = u; }
    }
    __syncthreads();
    float rqs = rsqrtf(rq[0] / qn + eps), rks = rsqrtf(rk[0] / kn + eps);
    int nbq = qw ? qn / 32 : 0, nbk = kn / 32;
    for (int b = blockIdx.y * 32 + warp; b < nbq + nbk; b += 32 * gridDim.y) {   // grid (rows, parts): every part sums the same way
        if (b < nbq) {   // q: y, then the block's fp8 values and scale
            int i = b * 32 + lane;
            bf16 yv = __float2bfloat16(__bfloat162float(qw[i]) * (__bfloat162float(xq[i]) * rqs));
            qr[(long)t * qn + i] = yv;
            float v = __bfloat162float(yv), amax = fabsf(v);
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
            q8[(long)t * qn + i] = f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f));
            if (lane == 0) qs[(long)t * nbq + b] = sc;
        } else {         // kv: norm, rope of the last 64 values (pairs 2j, 2j + 1), fp8 quantize-dequantize
            int i = (b - nbq) * 32 + lane;
            float v = __bfloat162float(__float2bfloat16(__bfloat162float(kw[i]) * (__bfloat162float(xk[i]) * rks)));
            if (i >= kn - 64 && pos[t] >= 0) {   // (a row at a negative position: not rotated, as rope_k)
                int j = (i - (kn - 64)) >> 1;
                float other = __shfl_xor_sync(0xffffffffu, v, 1);
                float2 cs = tab[(long)pos[t] * 32 + j];
                float a = (lane & 1) ? other : v, c = (lane & 1) ? v : other;
                v = __bfloat162float(__float2bfloat16((lane & 1) ? a * cs.y + c * cs.x : a * cs.x - c * cs.y));
            }
            float amax = fabsf(v);
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
            kvp[(long)t * kn + i] = __float2bfloat16(fp8_f(f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f))) * sc);
        }
    }
}
// rmsnorm_k, then the act_q_k quantization of its output row (one block per row): y bf16 and q / s as act_q_k writes them
__global__ void rmsnorm_q_k(const bf16 * x, int ldx, int D, const bf16 * w, float eps, bf16 * y, int ldy, uint8_t * q,
                            float * s)
{
    gd_wait();
    gd_launch();
    __shared__ float red[32];
    int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const bf16 * xr = x + (long)t * ldx;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = __bfloat162float(xr[i]); ss += v * v; }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = lane < nw ? red[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float r = rsqrtf(red[0] / D + eps);
    // one warp per 32-value block, one lane per value: y, then the block's fp8 values and scale as act_q_k
    int nb = D / 32;
    for (int b = warp; b < nb; b += nw) {
        int i = b * 32 + lane;
        bf16 yv = __float2bfloat16(__bfloat162float(w[i]) * (__bfloat162float(xr[i]) * r));
        y[(long)t * ldy + i] = yv;
        float v = __bfloat162float(yv), amax = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
        q[(long)t * D + i] = f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f));
        if (lane == 0) s[(long)t * nb + b] = sc;
    }
}
// rotary on the last 64 values of each head (adjacent pairs): x [T][ldx], heads of hd values; position of row t =
// pos[t] + pos_add; tab [pos][32] cos, sin; inv conjugates
__global__ void rope_k(bf16 * x, int ldx, int T, int nh, int hd, const int * pos, int pos_add, const float2 * tab, int inv)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * nh * 32) return;
    int t = i / (nh * 32), h = (i / 32) % nh, j = i % 32;
    bf16 * p = x + (long)t * ldx + (long)h * hd + hd - 64 + 2 * j;
    int pp = pos[t] + pos_add;
    if (pp < 0) return;   // a compressor row before its group's first position: its value is not used
    float2 cs = tab[(long)pp * 32 + j];
    float sn = inv ? -cs.y : cs.y;
    float a = __bfloat162float(p[0]), b = __bfloat162float(p[1]);
    p[0] = __float2bfloat16(a * cs.x - b * sn);
    p[1] = __float2bfloat16(a * sn + b * cs.x);
}
// hyper-connection coefficients, first half: partial sums of (h · fn^T) and h^2 over HC_NC chunks of the row
// (grid (HC_NC, T)); part [T][HC_NC][25] (24 mixes, then the sum of squares)
constexpr int HC_NC = 40;
__global__ void hc_part_k(const bf16 * h, int HD, const float * fn, float * part)
{
    gd_wait();
    gd_launch();
    __shared__ float red[25][8];
    int c = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int len = HD / HC_NC, i0 = c * len;
    const bf16 * hr = h + (long)t * HD;
    float acc[24], s2 = 0.f;
    for (int m = 0; m < 24; m++) acc[m] = 0.f;
    for (int i = i0 + threadIdx.x; i < i0 + len; i += blockDim.x) {
        float v = __bfloat162float(hr[i]);
        s2 += v * v;
        for (int m = 0; m < 24; m++) acc[m] += v * fn[(long)m * HD + i];
    }
    for (int m = 0; m < 24; m++) { float v = warp_sum(acc[m]); if (lane == 0) red[m][warp] = v; }
    s2 = warp_sum(s2);
    if (lane == 0) red[24][warp] = s2;
    __syncthreads();
    if (threadIdx.x < 25) {
        float v = 0.f;
        for (int w = 0; w < 8; w++) v += red[threadIdx.x][w];
        part[((long)t * HC_NC + c) * 25 + threadIdx.x] = v;
    }
}
// second half (one block of 32 per row): mixes = sums * rsqrt(mean(h^2) + eps); then the reference's
// hc_split_sinkhorn: pre [T][4], post [T][4], comb [T][4][4]
// the hc_mix_k computation of row t by one warp (tot: 25 floats of shared memory)
__device__ __forceinline__ void hc_mix_dev(const float * part, int HD, const float * scale, const float * base, float norm_eps,
                                           float hc_eps, int iters, float * pre, float * post, float * comb, int t, float * tot)
{
    int lane = threadIdx.x & 31;   // any one warp of the block
    if (lane < 25) {
        float v = 0.f;
        for (int c = 0; c < HC_NC; c++) v += part[((long)t * HC_NC + c) * 25 + lane];
        tot[lane] = v;
    }
    __syncwarp();
    // lane j * 4 + k holds comb[j][k]; row / column sums gathered by shuffles and added in the reference's order
    float r = rsqrtf(tot[24] / HD + norm_eps);
    if (lane < 4) pre[t * 4 + lane] = 1.f / (1.f + expf(-(tot[lane] * r * scale[0] + base[lane]))) + hc_eps;
    else if (lane < 8) post[t * 4 + lane - 4] = 2.f / (1.f + expf(-(tot[lane] * r * scale[1] + base[lane])));
    int j = (lane >> 2) & 3, k = lane & 3;
    float c = tot[lane % 16 + 8] * r * scale[2] + base[lane % 16 + 8];
    auto row4 = [&](float v, float & a0, float & a1, float & a2, float & a3) {
        a0 = __shfl_sync(0xffffffffu, v, (lane & ~3) + 0); a1 = __shfl_sync(0xffffffffu, v, (lane & ~3) + 1);
        a2 = __shfl_sync(0xffffffffu, v, (lane & ~3) + 2); a3 = __shfl_sync(0xffffffffu, v, (lane & ~3) + 3);
    };
    auto col4 = [&](float v, float & a0, float & a1, float & a2, float & a3) {
        int b = lane & ~15;
        a0 = __shfl_sync(0xffffffffu, v, b + 0 + k); a1 = __shfl_sync(0xffffffffu, v, b + 4 + k);
        a2 = __shfl_sync(0xffffffffu, v, b + 8 + k); a3 = __shfl_sync(0xffffffffu, v, b + 12 + k);
    };
    float a0, a1, a2, a3;
    row4(c, a0, a1, a2, a3);
    float mx = fmaxf(fmaxf(fmaxf(a0, a1), a2), a3);
    c = expf(c - mx);
    row4(c, a0, a1, a2, a3);
    c = c / (a0 + a1 + a2 + a3) + hc_eps;
    col4(c, a0, a1, a2, a3);
    c = c / (a0 + a1 + a2 + a3 + hc_eps);
    for (int it = 0; it < iters - 1; it++) {
        row4(c, a0, a1, a2, a3);
        c = c / (a0 + a1 + a2 + a3 + hc_eps);
        col4(c, a0, a1, a2, a3);
        c = c / (a0 + a1 + a2 + a3 + hc_eps);
    }
    if (lane < 16) comb[t * 16 + j * 4 + k] = c;
}
__global__ void hc_mix_k(const float * part, int HD, const float * scale, const float * base, float norm_eps,
                         float hc_eps, int iters, float * pre, float * post, float * comb)
{
    gd_wait();
    gd_launch();
    __shared__ float tot[25];
    hc_mix_dev(part, HD, scale, base, norm_eps, hc_eps, iters, pre, post, comb, blockIdx.x, tot);
}
// one hyper-connection site in two kernels (the same values as hc_post_k, hc_part_k, hc_pre_k, then hc_mix_k and
// rmsnorm_q_k): hc_site_k with grid (HC_NC = D / 128, T) and 512 threads: thread (j = stream, d) updates h[j][d] from
// the branch output bo with post / comb (skipped when bo is NULL), writes x[d] = bf16(sum_j pre[j] h[j][d]) and the
// chunk's partial sums of h . fn (24) and h^2 into part [T][HC_NC][25]
// TP (smode 1, 2): the branch output is formed here from the two GPUs' parts, as tp_sum_attn_k / tp_sum_moe_k do:
// smode 1: bf16(q0 + q1); smode 2: bf16((q0 + q1) + bf16(q2 + q3)); smode 0: bo (bf16) or no update when bo is NULL
__global__ void __launch_bounds__(512) hc_site_k(bf16 * h, int D, const bf16 * bo, const float * post, const float * comb,
                                                 const float * pre, bf16 * x, const float * fn, float * part, int smode,
                                                 const float * q0, const float * q1, const float * q2, const float * q3,
                                                 bf16 * mh, int mh_ld)
{
    gd_wait();
    gd_launch();
    __shared__ float hs[4][128];
    __shared__ float red[16][25];
    int c = blockIdx.x, t = blockIdx.y, j = threadIdx.x >> 7, i = threadIdx.x & 127, d = c * 128 + i;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    bf16 * hr = h + (long)t * 4 * D;
    float v;
    if (bo || smode) {
        long od = (long)t * D + d;
        float r[4], xv;
        if (smode == 1) xv = __bfloat162float(__float2bfloat16(q0[od] + q1[od]));
        else if (smode == 2) xv = __bfloat162float(__float2bfloat16((q0[od] + q1[od]) + __bfloat162float(__float2bfloat16(q2[od] + q3[od]))));
        else xv = __bfloat162float(bo[od]);
        for (int k = 0; k < 4; k++) r[k] = __bfloat162float(hr[(long)k * D + d]);
        __syncthreads();   // every stream of d read (by the threads of the other streams too) before any is written
        float y = post[t * 4 + j] * xv;
        for (int k = 0; k < 4; k++) y += comb[t * 16 + k * 4 + j] * r[k];
        bf16 yb = __float2bfloat16(y);
        hr[(long)j * D + d] = yb;
        v = __bfloat162float(yb);
    } else {
        v = __bfloat162float(hr[(long)j * D + d]);
    }
    hs[j][i] = v;
    // partial sums over this block's 512 values (fn NULL: left to hc_fn_k on another stream)
    if (fn) {
        float acc[24];
        long e = (long)j * D + d;
#pragma unroll
        for (int m = 0; m < 24; m++) acc[m] = v * fn[(long)m * 4 * D + e];
        float s2 = v * v;
#pragma unroll
        for (int m = 0; m < 24; m++) { float w = warp_sum(acc[m]); if (lane == 0) red[warp][m] = w; }
        s2 = warp_sum(s2);
        if (lane == 0) red[warp][24] = s2;
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        float y = 0.f;
        for (int k = 0; k < 4; k++) y += pre[t * 4 + k] * hs[k][threadIdx.x];
        x[(long)t * D + c * 128 + threadIdx.x] = __float2bfloat16(y);
        // the layer input's mean over the four streams (DSpark's main hidden), when asked
        if (mh) mh[(long)t * mh_ld + c * 128 + threadIdx.x] = __float2bfloat16((hs[0][threadIdx.x] + hs[1][threadIdx.x] + hs[2][threadIdx.x] + hs[3][threadIdx.x]) / 4.f);
    }
    if (fn && threadIdx.x < 25) {
        float w = 0.f;
        for (int k = 0; k < 16; k++) w += red[k][threadIdx.x];
        part[((long)t * HC_NC + c) * 25 + threadIdx.x] = w;
    }
}
// hc_site_k without the partial sums, for TP passes of many rows (smode 1, 2: the same bits): a warp takes 256 values of d of one row, a
// lane 8 of them in all four streams. grid ceil(T D / 2048), 256 threads
__global__ void hc_site_rows_k(bf16 * h, int D, int T, const float * post, const float * comb, const float * pre, bf16 * x, int smode,
                               const float * q0, const float * q1, const float * q2, const float * q3)
{
    gd_wait();
    gd_launch();
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x, od = i * 8;
    const int t = od / D, d = od % D;
    if (t >= T) return;
    bf16 * hr = h + (long)t * 4 * D + d;
    uint4 v[4];
    float4 a[2], b[2], c[2], e[2];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = *(const uint4 *)(hr + (long)k * D);
#pragma unroll
    for (int u = 0; u < 2; u++) {
        a[u] = ((const float4 *)(q0 + od))[u], b[u] = ((const float4 *)(q1 + od))[u];
        if (smode == 2) c[u] = ((const float4 *)(q2 + od))[u], e[u] = ((const float4 *)(q3 + od))[u];
    }
    float po[4], co[16], pr[4];
#pragma unroll
    for (int k = 0; k < 4; k++) po[k] = post[t * 4 + k], pr[k] = pre[t * 4 + k];
#pragma unroll
    for (int k = 0; k < 16; k++) co[k] = comb[t * 16 + k];
    uint4 o[4], xo;
#pragma unroll
    for (int m = 0; m < 8; m++) {
        const float s0 = ((float *)a)[m] + ((float *)b)[m];
        const float xv = smode == 1 ? bfr(s0) : bfr(s0 + bfr(((float *)c)[m] + ((float *)e)[m]));
        float r[4], xs = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) r[k] = __bfloat162float(((bf16 *)&v[k])[m]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float y = po[j] * xv;
#pragma unroll
            for (int k = 0; k < 4; k++) y += co[k * 4 + j] * r[k];
            const bf16 yb = __float2bfloat16(y);
            ((bf16 *)&o[j])[m] = yb;
            xs += pr[j] * __bfloat162float(yb);
        }
        ((bf16 *)&xo)[m] = __float2bfloat16(xs);
    }
#pragma unroll
    for (int k = 0; k < 4; k++) *(uint4 *)(hr + (long)k * D) = o[k];
    *(uint4 *)(x + od) = xo;
}
// hc_site_k's partial sums of h . fn and h^2 alone, from the updated h, in the same order (the same bits): grid (HC_NC, T),
// 512 threads; for the TP sites' side stream (the main stream goes on with x)
__global__ void __launch_bounds__(512) hc_fn_k(const bf16 * h, int D, const float * fn, float * part)
{
    gd_wait();
    gd_launch();
    __shared__ float red[16][25];
    int c = blockIdx.x, t = blockIdx.y, j = threadIdx.x >> 7, i = threadIdx.x & 127, d = c * 128 + i;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v = __bfloat162float(h[(long)t * 4 * D + (long)j * D + d]);
    float acc[24];
    long e = (long)j * D + d;
#pragma unroll
    for (int m = 0; m < 24; m++) acc[m] = v * fn[(long)m * 4 * D + e];
    float s2 = v * v;
#pragma unroll
    for (int m = 0; m < 24; m++) { float w = warp_sum(acc[m]); if (lane == 0) red[warp][m] = w; }
    s2 = warp_sum(s2);
    if (lane == 0) red[warp][24] = s2;
    __syncthreads();
    if (threadIdx.x < 25) {
        float w = 0.f;
        for (int k = 0; k < 16; k++) w += red[k][threadIdx.x];
        part[((long)t * HC_NC + c) * 25 + threadIdx.x] = w;
    }
}
// hc_fn_k for passes of many rows: a block takes chunk c of HF_R rows, so fn is read once for all of them; the 25 sums of a warp are
// halved together (each exchange leaves a lane half of its sums), in warp_sum's order: hc_fn_k's bits. grid (HC_NC, T / HF_R)
constexpr int HF_R = 8;
__global__ void __launch_bounds__(512) hc_fn_rows_k(const bf16 * h, int D, int T, const float * fn, float * part)
{
    gd_wait();
    gd_launch();
    __shared__ float red[HF_R][16][32];
    const int c = blockIdx.x, t0 = blockIdx.y * HF_R, j = threadIdx.x >> 7, i = threadIdx.x & 127, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long e = (long)j * D + c * 128 + i;
    float f[24], v[HF_R];
#pragma unroll
    for (int m = 0; m < 24; m++) f[m] = fn[(long)m * 4 * D + e];
#pragma unroll
    for (int r = 0; r < HF_R; r++) v[r] = t0 + r < T ? __bfloat162float(h[(long)(t0 + r) * 4 * D + e]) : 0.f;
#pragma unroll
    for (int r = 0; r < HF_R; r++) {
        float a[32];
#pragma unroll
        for (int m = 0; m < 32; m++) a[m] = m < 24 ? v[r] * f[m] : m == 24 ? v[r] * v[r] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const bool up = lane & o;
#pragma unroll
            for (int m = 0; m < o; m++) {
                const float g = __shfl_xor_sync(0xffffffffu, up ? a[m] : a[m + o], o);
                a[m] = (up ? a[m + o] : a[m]) + g;
            }
        }
        red[r][warp][lane] = a[0];
    }
    __syncthreads();
    const int r = threadIdx.x / 25, m = threadIdx.x % 25;
    if (r < HF_R && t0 + r < T) {
        float w = 0.f;
        for (int k = 0; k < 16; k++) w += red[r][k][m];
        part[((long)(t0 + r) * HC_NC + c) * 25 + m] = w;
    }
}
// rmsnorm_q_k with the site's hc_mix_k (from hc_site_k's partial sums) done first by warp 0
// hc_site_k and hc_norm_k in one kernel (--hc-fuse; not measured yet): the blocks of row t do hc_site_k's work; the last of them
// to finish (cnt [t], reset by it) does hc_norm_k's for the row: the mix from the row's partial sums in chunk order (last
// warp), the RMS norm of x, y and its fp8 values
__global__ void __launch_bounds__(512) hc_site_norm_k(bf16 * h, int D, const bf16 * bo, const float * post, const float * comb,
                                                      const float * pre, bf16 * x, const float * fn, float * part, int smode,
                                                      const float * q0, const float * q1, const float * q2, const float * q3,
                                                      bf16 * mh, int mh_ld, const bf16 * nwt, float eps, bf16 * y, uint8_t * q,
                                                      float * s, const float * hscale, const float * hbase, float * pre_o,
                                                      float * post_o, float * comb_o, unsigned * cnt)
{
    gd_wait();
    gd_launch();
    __shared__ float hs[4][128];
    __shared__ float red[16][25];
    __shared__ float tot[25];
    __shared__ int last;
    int c = blockIdx.x, t = blockIdx.y, j = threadIdx.x >> 7, i = threadIdx.x & 127, d = c * 128 + i;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    bf16 * hr = h + (long)t * 4 * D;
    float v;
    if (bo || smode) {
        long od = (long)t * D + d;
        float r[4], xv;
        if (smode == 1) xv = __bfloat162float(__float2bfloat16(q0[od] + q1[od]));
        else if (smode == 2) xv = __bfloat162float(__float2bfloat16((q0[od] + q1[od]) + __bfloat162float(__float2bfloat16(q2[od] + q3[od]))));
        else xv = __bfloat162float(bo[od]);
        for (int k = 0; k < 4; k++) r[k] = __bfloat162float(hr[(long)k * D + d]);
        __syncthreads();
        float yy = post[t * 4 + j] * xv;
        for (int k = 0; k < 4; k++) yy += comb[t * 16 + k * 4 + j] * r[k];
        bf16 yb = __float2bfloat16(yy);
        hr[(long)j * D + d] = yb;
        v = __bfloat162float(yb);
    } else {
        v = __bfloat162float(hr[(long)j * D + d]);
    }
    hs[j][i] = v;
    float acc[24];
    long e = (long)j * D + d;
#pragma unroll
    for (int m = 0; m < 24; m++) acc[m] = v * fn[(long)m * 4 * D + e];
    float s2 = v * v;
#pragma unroll
    for (int m = 0; m < 24; m++) { float w = warp_sum(acc[m]); if (lane == 0) red[warp][m] = w; }
    s2 = warp_sum(s2);
    if (lane == 0) red[warp][24] = s2;
    __syncthreads();
    if (threadIdx.x < 128) {
        float yy = 0.f;
        for (int k = 0; k < 4; k++) yy += pre[t * 4 + k] * hs[k][threadIdx.x];
        x[(long)t * D + c * 128 + threadIdx.x] = __float2bfloat16(yy);
        if (mh) mh[(long)t * mh_ld + c * 128 + threadIdx.x] = __float2bfloat16((hs[0][threadIdx.x] + hs[1][threadIdx.x] + hs[2][threadIdx.x] + hs[3][threadIdx.x]) / 4.f);
    }
    if (threadIdx.x < 25) {
        float w = 0.f;
        for (int k = 0; k < 16; k++) w += red[k][threadIdx.x];
        part[((long)t * HC_NC + c) * 25 + threadIdx.x] = w;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&cnt[t], 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) cnt[t] = 0u;
    // hc_norm_k for row t with 16 warps: warp 15 the mix, warps 0..14 the norm
    const int nw = 15;
    bool mixw = warp == nw;
    if (mixw) hc_mix_dev(part, 4 * D, hscale, hbase, 1e-20f, 1e-6f, 20, pre_o, post_o, comb_o, t, tot);
    const bf16 * xr = x + (long)t * D;
    float ss = 0.f;
    if (!mixw)
        for (int k = threadIdx.x; k < D; k += nw * 32) { float xv = __bfloat162float(__ldcg((const __nv_bfloat16 *)xr + k)); ss += xv * xv; }
    ss = warp_sum(ss);
    __syncthreads();
    if (lane == 0 && !mixw) red[warp][0] = ss;
    __syncthreads();
    if (warp == 0) {
        float vv = lane < nw ? red[lane][0] : 0.f;
        vv = warp_sum(vv);
        if (lane == 0) red[0][1] = vv;
    }
    __syncthreads();
    float r = rsqrtf(red[0][1] / D + eps);
    int nb = D / 32;
    for (int b = warp; b < nb && !mixw; b += nw) {
        int k = b * 32 + lane;
        bf16 yv = __float2bfloat16(__bfloat162float(nwt[k]) * (__bfloat162float(__ldcg((const __nv_bfloat16 *)xr + k)) * r));
        y[(long)t * D + k] = yv;
        float vv = __bfloat162float(yv), amax = fabsf(vv);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
        q[(long)t * D + k] = f_fp8(fminf(fmaxf(vv / sc, -448.f), 448.f));
        if (lane == 0) s[(long)t * nb + b] = sc;
    }
}
__global__ void hc_norm_k(const bf16 * x, int ldx, int D, const bf16 * w, float eps, bf16 * y, int ldy, uint8_t * q, float * s,
                          const float * part, const float * hscale, const float * hbase, float * pre, float * post, float * comb)
{
    gd_wait();
    gd_launch();
    __shared__ float red[32];
    __shared__ float tot[25];
    // the last warp computes the mix while the others do the norm; it stays for every barrier (no early exit)
    // grid (T, parts): every part block sums the row's squares the same way (the same bits), then takes the 32-value
    // blocks part, part + parts, .. of its warps; the mix only in part 0
    int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = (blockDim.x >> 5) - 1;
    bool mixw = warp == nw;   // (hscale NULL: the mix is done elsewhere, hc_mix_k; the warp stays idle)
    if (mixw && hscale && blockIdx.y == 0) hc_mix_dev(part, 4 * D, hscale, hbase, 1e-20f, 1e-6f, 20, pre, post, comb, t, tot);
    const bf16 * xr = x + (long)t * ldx;
    float ss = 0.f;
    if (!mixw)
        for (int i = threadIdx.x; i < D; i += nw * 32) { float v = __bfloat162float(xr[i]); ss += v * v; }
    ss = warp_sum(ss);
    if (lane == 0 && !mixw) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = lane < nw ? red[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    float r = rsqrtf(red[0] / D + eps);
    // one warp per 32-value block, one lane per value: y, then the block's fp8 values and scale as act_q_k
    int nb = D / 32;
    for (int b = blockIdx.y * nw + warp; b < nb && !mixw; b += nw * gridDim.y) {
        int i = b * 32 + lane;
        bf16 yv = __float2bfloat16(__bfloat162float(w[i]) * (__bfloat162float(xr[i]) * r));
        y[(long)t * ldy + i] = yv;
        float v = __bfloat162float(yv), amax = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
        q[(long)t * D + i] = f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f));
        if (lane == 0) s[(long)t * nb + b] = sc;
    }
}
// x [T][D] = bf16(sum_c pre[t][c] * h[t][c][:])
__global__ void hc_pre_k(const bf16 * h, int D, int T, const float * pre, bf16 * x)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * D) return;
    int t = i / D, d = i % D;
    const bf16 * hr = h + (long)t * 4 * D + d;
    float y = 0.f;
    for (int c = 0; c < 4; c++) y += pre[t * 4 + c] * __bfloat162float(hr[(long)c * D]);
    x[i] = __float2bfloat16(y);
}
// in place: h[t][j][d] = bf16(post[t][j] * x[t][d] + sum_i comb[t][i][j] * h[t][i][d])
__global__ void hc_post_k(bf16 * h, int D, int T, const bf16 * x, const float * post, const float * comb)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * D) return;
    int t = i / D, d = i % D;
    bf16 * hr = h + (long)t * 4 * D + d;
    float r[4], xv = __bfloat162float(x[i]);
    for (int c = 0; c < 4; c++) r[c] = __bfloat162float(hr[(long)c * D]);
    for (int j = 0; j < 4; j++) {
        float y = post[t * 4 + j] * xv;
        for (int c = 0; c < 4; c++) y += comb[t * 16 + c * 4 + j] * r[c];
        hr[(long)j * D] = __float2bfloat16(y);
    }
}
// embedding into the 4 copies: h [T][4][D]
__global__ void embed_k(const bf16 * E, const int * tok, int T, int D, bf16 * h)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * D) return;
    int t = i / D, d = i % D;
    bf16 v = E[(long)tok[t] * D + d];
    for (int c = 0; c < 4; c++) h[(long)t * 4 * D + (long)c * D + d] = v;
}
__global__ void ident_pre_k(float * pre, int T)
{
    gd_wait();
    gd_launch();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * 4) pre[i] = (i % 4) == 0 ? 1.f : 0.f;
}

//------------------------------------------------------------
// engram
//------------------------------------------------------------
// rows of the host table (fp8 [rows][256], ue8m0 [rows][8]) -> e [T][24][256] bf16
__global__ void engram_gather_k(const uint8_t * tab, const uint8_t * tsc, const long long * ids, int T, bf16 * e)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 32 values
    if (i >= (long)T * 24 * 8) return;
    long r = i / 8;
    int b = i % 8;
    long long row = ids[r];
    const uint8_t * p = tab + row * 256 + b * 32;
    float sc = e8m0_f(tsc[row * 8 + b]);
    uint4 a = ((const uint4 *)p)[0], c = ((const uint4 *)p)[1];
    const uint8_t * pa = (const uint8_t *)&a, * pc = (const uint8_t *)&c;
    bf16 * o = e + r * 256 + b * 32;
    for (int j = 0; j < 16; j++) o[j] = __float2bfloat16(fp8_f(pa[j]) * sc);
    for (int j = 0; j < 16; j++) o[16 + j] = __float2bfloat16(fp8_f(pc[j]) * sc);
}
// gate and add: kv [T][5*D] bf16 (4 keys then the value); one block per (t, copy)
__global__ void engram_add_k(bf16 * h, int D, const bf16 * kv, const bf16 * qw, const bf16 * kw, float eps)
{
    gd_wait();
    gd_launch();
    __shared__ float red[3][32];
    __shared__ float gate;
    int t = blockIdx.x / 4, c = blockIdx.x % 4;
    bf16 * hr = h + (long)t * 4 * D + (long)c * D;
    const bf16 * key = kv + (long)t * 5 * D + (long)c * D;
    const bf16 * val = kv + (long)t * 5 * D + 4L * D;
    float a = 0.f, b = 0.f, d = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float hv = __bfloat162float(hr[i]), kv_ = __bfloat162float(key[i]);
        float w = __bfloat162float(qw[c * D + i]) * __bfloat162float(kw[c * D + i]);
        a += hv * hv; b += kv_ * kv_; d += hv * w * kv_;
    }
    a = warp_sum(a); b = warp_sum(b); d = warp_sum(d);
    int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { red[0][warp] = a; red[1][warp] = b; red[2][warp] = d; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float A = 0, B = 0, Dd = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) { A += red[0][w]; B += red[1][w]; Dd += red[2][w]; }
        float rstd = rsqrtf(A / D + eps) * rsqrtf(B / D + eps);
        float dot = Dd * rstd * rsqrtf((float)D);
        float sq = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        gate = 1.f / (1.f + expf(-copysignf(sq, dot)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        hr[i] = __float2bfloat16(__bfloat162float(hr[i]) + gate * __bfloat162float(val[i]));
}

//------------------------------------------------------------
// attention
//------------------------------------------------------------
// Row metadata of a pass. Rows of one sequence are contiguous and in position order.
struct rows_t
{
    const int * slot;    // [T] cache slot
    const int * pos;     // [T] position
    const int * first;   // [T] row index of the sequence's first row in this pass
    const int * last;    // [T] row index of the sequence's last row in this pass
};
// sparse attention with sink (the reference's sparse_attn; K = V = the 512-value kv vector): one block per (row, 8 heads),
// one warp per head. The keys are taken in the reference's list order, in blocks of 64 list entries: per block the
// running max over the block's scores, then the block's weights exp(s - max) rounded to bf16 for the weighted sum of
// the values (the sum of weights stays fp32), as the reference kernel does.
// Window list: a pass that starts its sequence at position 0 (prefill) lists min(S, 128) entries, positions
// max(0, p - 127) .. p then -1; otherwise (decode) 128 ring entries oldest first, -1 for slots not yet filled, i.e.
// 128 - nwin times -1 then positions max(0, p - 127) .. p. Window keys come from this pass's kv rows or the slot's ring.
// Compressed list: comp_idx [T][ntop] in ascending order then -1, of which the first min(ntop, (last pos + 1) / ratio)
// entries are listed; the keys are ccache[slot][j].
__global__ void attn_k(const bf16 * q, const bf16 * kvp, const bf16 * ring, rows_t R, const bf16 * ccache, long cslot,
                       const int * comp_idx, int ntop, int ratio, const float * sink, float scale, bf16 * o)
{
    gd_wait();
    gd_launch();
    __shared__ __align__(16) bf16 ks[512];
    __shared__ float sc[8][64];
    int t = blockIdx.x / 8, hg = blockIdx.x % 8, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int h = hg * 8 + warp;
    int p = R.pos[t], f = R.first[t], fp = R.pos[f], slot = R.slot[t];
    int lp = R.pos[R.last[t]];
    float qv[16], acc[16];
    const bf16 * qr = q + (long)t * 64 * 512 + (long)h * 512 + lane * 16;
    for (int j = 0; j < 16; j++) { qv[j] = __bfloat162float(qr[j]); acc[j] = 0.f; }
    float mx = -1e30f, sum = 0.f;
    int w0 = p - 127 < 0 ? 0 : p - 127;
    int nwin = p - w0 + 1;
    bool prefill = fp == 0;
    int S = lp + 1;
    int lw = prefill ? (S < 128 ? S : 128) : 128;
    int lead = prefill ? 0 : 128 - nwin;          // decode: leading -1 entries
    int lc = 0;
    if (comp_idx) { lc = (lp + 1) / ratio; if (lc > ntop) lc = ntop; }
    int n = lw + lc;
    // key source of list entry e, or nullptr for -1
    auto key_of = [&](int e) -> const bf16 * {
        if (e < lw) {
            int i = e - lead;
            if (i < 0 || i >= nwin) return nullptr;
            int pp = w0 + i;
            return pp >= fp ? kvp + (long)(f + pp - fp) * 512 : ring + ((long)slot * RING + pp % RING) * 512;
        }
        int j = comp_idx[(long)t * ntop + e - lw];
        return j < 0 ? nullptr : ccache + (long)slot * cslot + (long)j * 512;
    };
    for (int b0 = 0; b0 < n; b0 += 64) {
        int nb = n - b0 < 64 ? n - b0 : 64;
        float bm = mx;
        for (int e = 0; e < nb; e++) {
            const bf16 * src = key_of(b0 + e);   // the same for every thread of the block
            if (!src) { if (lane == 0) sc[warp][e] = -INFINITY; continue; }
            __syncthreads();
            if (threadIdx.x < 64) ((uint4 *)ks)[threadIdx.x] = ((const uint4 *)src)[threadIdx.x];
            __syncthreads();
            float d = 0.f;
            for (int j = 0; j < 16; j++) d += qv[j] * __bfloat162float(ks[lane * 16 + j]);
            d = warp_sum(d) * scale;
            if (lane == 0) sc[warp][e] = d;
            bm = fmaxf(bm, d);
        }
        __syncwarp();
        float a = expf(mx - bm), bs = 0.f;
        for (int j = 0; j < 16; j++) acc[j] *= a;
        for (int e = 0; e < nb; e++) {
            const bf16 * src = key_of(b0 + e);
            if (!src) continue;
            __syncthreads();
            if (threadIdx.x < 64) ((uint4 *)ks)[threadIdx.x] = ((const uint4 *)src)[threadIdx.x];
            __syncthreads();
            float w = expf(sc[warp][e] - bm);
            bs += w;
            float wb = __bfloat162float(__float2bfloat16(w));
            for (int j = 0; j < 16; j++) acc[j] += wb * __bfloat162float(ks[lane * 16 + j]);
        }
        sum = sum * a + bs;
        mx = bm;
        __syncwarp();
    }
    sum += expf(sink[h] - mx);
    bf16 * orow = o + (long)t * 64 * 512 + (long)h * 512 + lane * 16;
    for (int j = 0; j < 16; j++) orow[j] = __float2bfloat16(acc[j] / sum);
}
// The same attention split over chunks of 64 list entries (decode has few rows, so one block per row was serial):
// attn_score_k writes every score, attn_pv_k takes per chunk the running max over chunks 0..c (the reference's max at
// that block) and the chunk's bf16-rounded weights times the values, attn_comb_k rescales the chunks to the final max
// (the product of the reference's per-block rescales) and adds the sink. AN = list entries at most (128 + ntop).
struct attn_list_t
{
    int lw, lead, lc, n, w0, nwin, f, fp, slot;
};
// dmode (DSpark block): the window of the main model's keys in ring slot order (min(128, position of the block's first row)
// entries, the reference's window cache), then every row of the block (rows first .. last of the pass)
__device__ inline attn_list_t attn_list(const rows_t & R, int t, const int * comp_idx, int ntop, int ratio, int dmode = 0)
{
    attn_list_t a;
    if (dmode) {
        a.f = R.first[t]; a.fp = R.pos[a.f]; a.slot = R.slot[t];
        a.lw = a.fp < 128 ? a.fp : 128;
        a.lead = 0; a.w0 = 0; a.nwin = a.lw;
        a.lc = R.last[t] - a.f + 1;
        a.n = a.lw + a.lc;
        return a;
    }
    int p = R.pos[t];
    a.f = R.first[t]; a.fp = R.pos[a.f]; a.slot = R.slot[t];
    int lp = R.pos[R.last[t]];
    a.w0 = p - 127 < 0 ? 0 : p - 127;
    a.nwin = p - a.w0 + 1;
    bool prefill = a.fp == 0;
    int S = lp + 1;
    a.lw = prefill ? (S < 128 ? S : 128) : 128;
    a.lead = prefill ? 0 : 128 - a.nwin;
    a.lc = 0;
    if (comp_idx) { a.lc = (lp + 1) / ratio; if (a.lc > ntop) a.lc = ntop; }
    a.n = a.lw + a.lc;
    return a;
}
__device__ inline const bf16 * attn_key(const attn_list_t & a, int t, int e, const bf16 * kvp, const bf16 * ring,
                                        const bf16 * ccache, long cslot, const int * comp_idx, int ntop, int dmode = 0)
{
    if (dmode) return e < a.lw ? ring + ((long)a.slot * 128 + e) * 512 : kvp + (long)(a.f + e - a.lw) * 512;   // drafter window: 128 slots
    if (e < a.lw) {
        int i = e - a.lead;
        if (i < 0 || i >= a.nwin) return nullptr;
        int pp = a.w0 + i;
        return pp >= a.fp ? kvp + (long)(a.f + pp - a.fp) * 512 : ring + ((long)a.slot * RING + pp % RING) * 512;
    }
    int j = comp_idx[(long)t * ntop + e - a.lw];
    return j < 0 ? nullptr : ccache + (long)a.slot * cslot + (long)j * 512;
}
// grid (chunk, row * 8 + head group), 256 threads; one warp per head; chunks of ch entries (64, or 16 for short passes:
// more blocks; the running max still per 64 entries as the reference); sc [T][64][AN]
__global__ void attn_score_k(const bf16 * q, const bf16 * kvp, const bf16 * ring, rows_t R, const bf16 * ccache, long cslot,
                             const int * comp_idx, int ntop, int ratio, float scale, int AN, int ch, int nh, float * sc, int dmode,
                             const float2 * tab)
{
    gd_wait();
    gd_launch();
    int c = blockIdx.x, t = blockIdx.y / (nh / 8), hg = blockIdx.y % (nh / 8), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    attn_list_t a = attn_list(R, t, comp_idx, ntop, ratio, dmode);
    if (c * ch >= a.n) return;
    int h = hg * 8 + warp;
    float qv[16];
    const bf16 * qr = q + (long)t * nh * 512 + (long)h * 512 + lane * 16;
    for (int j = 0; j < 16; j++) qv[j] = __bfloat162float(qr[j]);
    // q's rope here (as rope_k on the head's last 64 values: lanes 28..31, pairs 2j, 2j + 1 within the lane)
    if (lane >= 28 && R.pos[t] >= 0)
        for (int k = 0; k < 8; k++) {
            float2 cs = tab[(long)R.pos[t] * 32 + (lane - 28) * 8 + k];
            float a = qv[2 * k], b = qv[2 * k + 1];
            qv[2 * k] = __bfloat162float(__float2bfloat16(a * cs.x - b * cs.y));
            qv[2 * k + 1] = __bfloat162float(__float2bfloat16(a * cs.y + b * cs.x));
        }
    float * so = sc + ((long)t * nh + h) * AN;
    int nb = a.n - c * ch < ch ? a.n - c * ch : ch;
#pragma unroll 4
    for (int e = 0; e < nb; e++) {
        const bf16 * src = attn_key(a, t, c * ch + e, kvp, ring, ccache, cslot, comp_idx, ntop, dmode);
        float d = -INFINITY;
        if (src) {
            uint4 u0 = ((const uint4 *)(src + lane * 16))[0], u1 = ((const uint4 *)(src + lane * 16))[1];
            const bf16 * kv = (const bf16 *)&u0;
            const bf16 * kv1 = (const bf16 *)&u1;
            float s = 0.f;
            for (int j = 0; j < 8; j++) s += qv[j] * __bfloat162float(kv[j]);
            for (int j = 0; j < 8; j++) s += qv[8 + j] * __bfloat162float(kv1[j]);
            d = warp_sum(s) * scale;
        }
        if (lane == 0) so[c * ch + e] = d;
    }
}
// grid (chunk, row * 8 + head group); pa [T][64][NCH][512] fp32, pm / ps [T][64][NCH]
__global__ void attn_pv_k(const bf16 * kvp, const bf16 * ring, rows_t R, const bf16 * ccache, long cslot, const int * comp_idx,
                          int ntop, int ratio, int AN, int ch, int nh, const float * sc, float * pa, float * pm, float * ps, int dmode)
{
    gd_wait();
    gd_launch();
    int c = blockIdx.x, t = blockIdx.y / (nh / 8), hg = blockIdx.y % (nh / 8), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    attn_list_t a = attn_list(R, t, comp_idx, ntop, ratio, dmode);
    if (c * ch >= a.n) return;
    int h = hg * 8 + warp, NCH = (AN + ch - 1) / ch;
    const float * si = sc + ((long)t * nh + h) * AN;
    int nb = a.n - c * ch < ch ? a.n - c * ch : ch;
    int e64 = (c * ch / 64 + 1) * 64;   // the running max up to the end of this chunk's 64-entry block
    if (e64 > a.n) e64 = a.n;
    float m = -1e30f;
    for (int e = lane; e < e64; e += 32) m = fmaxf(m, si[e]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float acc[16], bs = 0.f;
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    for (int e = 0; e < nb; e++) {
        const bf16 * src = attn_key(a, t, c * ch + e, kvp, ring, ccache, cslot, comp_idx, ntop, dmode);
        if (!src) continue;
        float w = expf(si[c * ch + e] - m);
        bs += w;
        float wb = __bfloat162float(__float2bfloat16(w));
        uint4 u0 = ((const uint4 *)(src + lane * 16))[0], u1 = ((const uint4 *)(src + lane * 16))[1];
        const bf16 * kv = (const bf16 *)&u0;
        const bf16 * kv1 = (const bf16 *)&u1;
        for (int j = 0; j < 8; j++) acc[j] += wb * __bfloat162float(kv[j]);
        for (int j = 0; j < 8; j++) acc[8 + j] += wb * __bfloat162float(kv1[j]);
    }
    long b = ((long)t * nh + h) * NCH + c;
    float4 * po = (float4 *)(pa + b * 512 + lane * 16);
    for (int j = 0; j < 4; j++) po[j] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    if (lane == 0) { pm[b] = m; ps[b] = bs; }
}
// one block per (row, head group), one warp per head
__global__ void attn_comb_k(rows_t R, const int * comp_idx, int ntop, int ratio, int AN, int ch, int nh, const float * pa, const float * pm,
                            const float * ps, const float * sink, bf16 * o, int dmode, const float2 * tab, uint8_t * q8, float * qs)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.x / (nh / 8), hg = blockIdx.x % (nh / 8), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int h = hg * 8 + warp, NCH = (AN + ch - 1) / ch;
    attn_list_t a = attn_list(R, t, comp_idx, ntop, ratio, dmode);
    int nc = (a.n + ch - 1) / ch;
    long b0 = ((long)t * nh + h) * NCH;
    float mf = pm[b0 + nc - 1];   // running max of the last chunk = the max over all
    float acc[16], sum = 0.f;
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    for (int c = 0; c < nc; c++) {
        float r = expf(pm[b0 + c] - mf);
        sum += ps[b0 + c] * r;
        const float4 * pi = (const float4 *)(pa + (b0 + c) * 512 + lane * 16);
        for (int j = 0; j < 4; j++) {
            float4 v = pi[j];
            acc[4 * j] += v.x * r; acc[4 * j + 1] += v.y * r; acc[4 * j + 2] += v.z * r; acc[4 * j + 3] += v.w * r;
        }
    }
    sum += expf(sink[h] - mf);
    bf16 * orow = o + (long)t * nh * 512 + (long)h * 512 + lane * 16;
    float v[16];
    for (int j = 0; j < 16; j++) { v[j] = __bfloat162float(__float2bfloat16(acc[j] / sum)); orow[j] = __float2bfloat16(v[j]); }
    if (!q8) return;
    // as rope_k (inverse) on the head's last 64 values (lanes 28..31: pairs 2j, 2j + 1 within the lane), then act_qw_k:
    // o's fp8 values and the scale of each 32 values (lanes 2m, 2m + 1)
    if (lane >= 28) {
        int p = R.pos[t];
        if (p >= 0)
            for (int k = 0; k < 8; k++) {
                int j = (lane - 28) * 8 + k;
                float2 cs = tab[(long)p * 32 + j];
                float sn = -cs.y, a = v[2 * k], b = v[2 * k + 1];
                v[2 * k] = __bfloat162float(__float2bfloat16(a * cs.x - b * sn));
                v[2 * k + 1] = __bfloat162float(__float2bfloat16(a * sn + b * cs.x));
            }
    }
    float amax = 0.f;
    for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    long base = (long)t * nh * 512 + (long)h * 512 + lane * 16;
    for (int j = 0; j < 16; j++) q8[base + j] = f_fp8(fminf(fmaxf(v[j] / sc, -448.f), 448.f));
    if ((lane & 1) == 0) qs[base / 32] = sc;
}
// attn_score_k + attn_pv_k + attn_comb_k in one kernel (--attn-fuse): grid (chunk of AC keys, row * (nh / 8) + head group),
// one warp per head; the chunk's keys in shared memory once for the 8 heads (one KV head); each chunk's softmax with its own
// max (bf16 weights as attn_pv_k), its partial sums in pa / pm / ps; the last chunk block of a (row, head group) (counter
// cnt, reset by it) adds them in chunk order with the sink, then o, its inverse rope and fp8 values as attn_comb_k
constexpr int AC = 64;
__global__ void __launch_bounds__(256) attn_fused_k(const bf16 * q, const bf16 * kvp, const bf16 * ring, rows_t R, const bf16 * ccache,
                                                    long cslot, const int * comp_idx, int ntop, int ratio, float scale, int nh,
                                                    int NCH, float * pa, float * pm, float * ps, unsigned * cnt, const float * sink,
                                                    bf16 * o, int dmode, const float2 * tab, uint8_t * q8, float * qs)
{
    gd_wait();
    gd_launch();
    extern __shared__ __align__(16) uint8_t asm_[];
    bf16 * ks = (bf16 *)asm_;   // [AC][512]
    __shared__ int ok[AC];
    __shared__ int last;
    int c = blockIdx.x, t = blockIdx.y / (nh / 8), hg = blockIdx.y % (nh / 8), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    attn_list_t a = attn_list(R, t, comp_idx, ntop, ratio, dmode);
    int nc = (a.n + AC - 1) / AC;
    if (c >= nc) return;
    int h = hg * 8 + warp;
    int nb = a.n - c * AC < AC ? a.n - c * AC : AC;
    __shared__ const bf16 * kp[AC];
    if (threadIdx.x < nb) {   // each key's place once
        const bf16 * src = attn_key(a, t, c * AC + threadIdx.x, kvp, ring, ccache, cslot, comp_idx, ntop, dmode);
        kp[threadIdx.x] = src;
        ok[threadIdx.x] = src != nullptr;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nb * 64; i += blockDim.x) {
        int e = i >> 6, p = i & 63;
        const bf16 * src = kp[e];
        if (src) ((uint4 *)(ks + e * 512))[p] = ((const uint4 *)src)[p];
    }
    float qv[16];
    const bf16 * qr = q + (long)t * nh * 512 + (long)h * 512 + lane * 16;
    for (int j = 0; j < 16; j++) qv[j] = __bfloat162float(qr[j]);
    if (lane >= 28 && R.pos[t] >= 0)
        for (int k = 0; k < 8; k++) {
            float2 cs = tab[(long)R.pos[t] * 32 + (lane - 28) * 8 + k];
            float x = qv[2 * k], y = qv[2 * k + 1];
            qv[2 * k] = __bfloat162float(__float2bfloat16(x * cs.x - y * cs.y));
            qv[2 * k + 1] = __bfloat162float(__float2bfloat16(x * cs.y + y * cs.x));
        }
    __syncthreads();
    float sv0 = -INFINITY, sv1 = -INFINITY;
    // four keys at a time: their warp sums interleaved (the same sum order per key as one at a time)
    for (int e0 = 0; e0 < nb; e0 += 4) {
        float sum[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            sum[u] = 0.f;
            int e = e0 + u;
            if (e < nb && ok[e]) {
                const uint4 * kv4 = (const uint4 *)(ks + e * 512 + lane * 16);
                uint4 k0 = kv4[0], k1 = kv4[1];
                const bf16 * a0 = (const bf16 *)&k0, * a1 = (const bf16 *)&k1;
                for (int j = 0; j < 8; j++) sum[u] += qv[j] * __bfloat162float(a0[j]);
                for (int j = 0; j < 8; j++) sum[u] += qv[8 + j] * __bfloat162float(a1[j]);
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < 4; u++) sum[u] += __shfl_xor_sync(0xffffffffu, sum[u], o);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int e = e0 + u;
            if (e >= nb) break;
            float d = ok[e] ? sum[u] * scale : -INFINITY;
            if ((e & 31) == lane) { if (e < 32) sv0 = d; else sv1 = d; }
        }
    }
    float m = fmaxf(sv0, sv1);
    for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    if (m == -INFINITY) m = -1e30f;
    float acc[16], bs = 0.f;
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    for (int e = 0; e < nb; e++) {
        float sc_ = __shfl_sync(0xffffffffu, e < 32 ? sv0 : sv1, e & 31);
        if (!ok[e]) continue;
        float w = expf(sc_ - m);
        bs += w;
        float wb = __bfloat162float(__float2bfloat16(w));
        const uint4 * kv4 = (const uint4 *)(ks + e * 512 + lane * 16);
        uint4 k0 = kv4[0], k1 = kv4[1];
        const bf16 * a0 = (const bf16 *)&k0, * a1 = (const bf16 *)&k1;
        for (int j = 0; j < 8; j++) acc[j] += wb * __bfloat162float(a0[j]);
        for (int j = 0; j < 8; j++) acc[8 + j] += wb * __bfloat162float(a1[j]);
    }
    long b = ((long)t * nh + h) * NCH + c;
    float4 * po = (float4 *)(pa + b * 512 + lane * 16);
    for (int j = 0; j < 4; j++) po[j] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    if (lane == 0) { pm[b] = m; ps[b] = bs; }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&cnt[blockIdx.y], 1u) == (unsigned)(nc - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) cnt[blockIdx.y] = 0u;
    long b0 = ((long)t * nh + h) * NCH;
    // every chunk's max and weight sum first (lane k holds chunk k's), then the partial sums two chunks at a time
    float pmk = lane < nc ? __ldcg(&pm[b0 + lane]) : -1e30f, psk = lane < nc ? __ldcg(&ps[b0 + lane]) : 0.f;
    float mf = -1e30f;
    for (int k = 0; k < nc; k++) mf = fmaxf(mf, __shfl_sync(0xffffffffu, pmk, k));
    float sum = 0.f;
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    for (int k = 0; k < nc; k += 2) {
        float4 va[4], vb[4];
        const float4 * pi = (const float4 *)(pa + (b0 + k) * 512 + lane * 16);
        for (int j = 0; j < 4; j++) va[j] = __ldcg(&pi[j]);
        if (k + 1 < nc) for (int j = 0; j < 4; j++) vb[j] = __ldcg(&pi[128 + j]);
        float ra = expf(__shfl_sync(0xffffffffu, pmk, k) - mf);
        sum += __shfl_sync(0xffffffffu, psk, k) * ra;
        for (int j = 0; j < 4; j++) {
            acc[4 * j] += va[j].x * ra; acc[4 * j + 1] += va[j].y * ra; acc[4 * j + 2] += va[j].z * ra; acc[4 * j + 3] += va[j].w * ra;
        }
        float pk1 = __shfl_sync(0xffffffffu, pmk, (k + 1) & 31), sk1 = __shfl_sync(0xffffffffu, psk, (k + 1) & 31);
        if (k + 1 < nc) {
            float rb = expf(pk1 - mf);
            sum += sk1 * rb;
            for (int j = 0; j < 4; j++) {
                acc[4 * j] += vb[j].x * rb; acc[4 * j + 1] += vb[j].y * rb; acc[4 * j + 2] += vb[j].z * rb; acc[4 * j + 3] += vb[j].w * rb;
            }
        }
    }
    sum += expf(sink[h] - mf);
    bf16 * orow = o + (long)t * nh * 512 + (long)h * 512 + lane * 16;
    float v[16];
    for (int j = 0; j < 16; j++) { v[j] = __bfloat162float(__float2bfloat16(acc[j] / sum)); orow[j] = __float2bfloat16(v[j]); }
    if (!q8) return;
    if (lane >= 28) {
        int p = R.pos[t];
        if (p >= 0)
            for (int k = 0; k < 8; k++) {
                int j = (lane - 28) * 8 + k;
                float2 cs = tab[(long)p * 32 + j];
                float sn = -cs.y, x = v[2 * k], y = v[2 * k + 1];
                v[2 * k] = __bfloat162float(__float2bfloat16(x * cs.x - y * sn));
                v[2 * k + 1] = __bfloat162float(__float2bfloat16(x * sn + y * cs.x));
            }
    }
    float amax = 0.f;
    for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    long base = (long)t * nh * 512 + (long)h * 512 + lane * 16;
    for (int j = 0; j < 16; j++) q8[base + j] = f_fp8(fminf(fmaxf(v[j] / sc, -448.f), 448.f));
    if ((lane & 1) == 0) qs[base / 32] = sc;
}
// attention on tensor cores (attn-mma): grid (chunk of AC keys, row x group of 32 heads), 256 threads; the group's query heads
// (after q's rope, bf16 as attn_score_k rounds it) and the chunk's keys in shared memory; S = Q K^T by mma m16n8k16 (warp w:
// tiles w, w + 8, .. of 2 head tiles x MC / 8 key tiles), scaled; a softmax per head with the chunk's max (bf16 weights as attn_pv_k,
// the weight sum of the unrounded values); O = P V by mma (warp w: key-dim tiles 8 w .. 8 w + 7 of both head tiles); the
// chunk's partial sums to pa / pm / ps; the last chunk block of the row (counter cnt [row]) combines as attn_fused_k.
// ldmatrix: four 8 x 8 bf16 matrices from shared memory (each lane gives one row address: lanes 8 m .. 8 m + 7 the rows of
// matrix m), in the mma fragment layout; _t: transposed (for a B operand stored [k][n])
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4_t(uint32_t a, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
constexpr int AMS = 520;   // shared row stride (bf16) of Q and K rows: 512 + 8 against bank conflicts
template <int MC, int HH = 32>
__global__ void __launch_bounds__(256) attn_mma_k(const bf16 * q, const bf16 * kvp, const bf16 * ring, rows_t R, const bf16 * ccache,
                                                  long cslot, const int * comp_idx, int ntop, int ratio, float scale, int nh,
                                                  int NCH, float * pa, float * pm, float * ps, int dmode, const float2 * tab)
{
    gd_wait();
    gd_launch();
    extern __shared__ __align__(16) uint8_t amsm_[];
    bf16 * Qs = (bf16 *)amsm_;                    // [HH][AMS]
    bf16 * Ks = Qs + HH * AMS;                    // [MC][AMS]
    float * Sm = (float *)(Ks + MC * AMS);        // [HH][MC]
    bf16 * Pm = (bf16 *)(Sm + HH * MC);           // [HH][MC + 8]
    constexpr int NMT = HH / 16;                  // 16-head tiles
    __shared__ const bf16 * kp[MC];
    __shared__ int ok[MC];
    const int c = blockIdx.x, t = blockIdx.y / (nh / HH), hb = blockIdx.y % (nh / HH) * HH, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
    attn_list_t a = attn_list(R, t, comp_idx, ntop, ratio, dmode);
    const int nc = (a.n + MC - 1) / MC;
    if (c >= nc) return;
    const int nb = a.n - c * MC < MC ? a.n - c * MC : MC;
    if (threadIdx.x < MC) {
        const bf16 * src = threadIdx.x < nb ? attn_key(a, t, c * MC + threadIdx.x, kvp, ring, ccache, cslot, comp_idx, ntop, dmode) : nullptr;
        kp[threadIdx.x] = src;
        ok[threadIdx.x] = src != nullptr;
    }
    // q rows (HH heads) with the rope on the last 64 values of each head (pairs 2j, 2j + 1, rounded to bf16 as before)
    const int p = R.pos[t];
    for (int i = threadIdx.x; i < HH * 64; i += blockDim.x) {
        int h = i >> 6, piece = i & 63;
        const bf16 * qr = q + (long)t * nh * 512 + (long)(hb + h) * 512 + piece * 8;
        uint4 v = *(const uint4 *)qr;
        if (piece >= 56 && p >= 0) {
            bf16 * e = (bf16 *)&v;
            for (int k = 0; k < 4; k++) {
                int j = (piece - 56) * 4 + k;
                float2 cs = tab[(long)p * 32 + j];
                float x = __bfloat162float(e[2 * k]), y = __bfloat162float(e[2 * k + 1]);
                e[2 * k] = __float2bfloat16(x * cs.x - y * cs.y);
                e[2 * k + 1] = __float2bfloat16(x * cs.y + y * cs.x);
            }
        }
        *(uint4 *)(Qs + h * AMS + piece * 8) = v;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < MC * 64; i += blockDim.x) {
        int e = i >> 6, piece = i & 63;
        const bf16 * src = kp[e];
        uint32_t dst = (uint32_t)__cvta_generic_to_shared(Ks + e * AMS + piece * 8);
        if (src) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src + piece * 8) : "memory");
        else *(uint4 *)(Ks + e * AMS + piece * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    // S = Q K^T: tiles (mt = tile / (MC / 8), nt = tile % (MC / 8)) for tile = warp, warp + 8, ..
    for (int tile = warp; tile < NMT * (MC / 8); tile += 8) {
        int mt = tile / (MC / 8), nt = tile % (MC / 8);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        // ldmatrix rows: A lane l -> head mt * 16 + (l / 8 % 2) * 8 + l % 8, values + (l / 16) * 8; B lane l -> key nt * 8 + l % 8,
        // values + (l / 8) * 8 (two K steps per load)
        const int lm = lane >> 3, lr = lane & 7;
        const uint32_t qa = (uint32_t)__cvta_generic_to_shared(Qs + (mt * 16 + (lm & 1) * 8 + lr) * AMS + (lm >> 1) * 8);
        const uint32_t kb = (uint32_t)__cvta_generic_to_shared(Ks + (nt * 8 + lr) * AMS + lm * 8);
#pragma unroll 4
        for (int k0 = 0; k0 < 512; k0 += 32) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldsm4(kb + k0 * 2, b0, b1, b2, b3);
            ldsm4(qa + k0 * 2, a0, a1, a2, a3);
            mma_bf16(a0, a1, a2, a3, b0, b1, d);
            ldsm4(qa + (k0 + 16) * 2, a0, a1, a2, a3);
            mma_bf16(a0, a1, a2, a3, b2, b3, d);
        }
        int h0 = mt * 16 + g, key = nt * 8 + qd * 2;
        Sm[h0 * MC + key] = d[0] * scale; Sm[h0 * MC + key + 1] = d[1] * scale;
        Sm[(h0 + 8) * MC + key] = d[2] * scale; Sm[(h0 + 8) * MC + key + 1] = d[3] * scale;
    }
    __syncthreads();
    // softmax per head with the chunk's max: warp w heads (HH / 8) w .., lane keys lane, lane + 32, ..
    for (int hh = 0; hh < HH / 8; hh++) {
        int h = warp * (HH / 8) + hh;
        float sv[MC / 32], m = -INFINITY;
#pragma unroll
        for (int u = 0; u < MC / 32; u++) {
            int e = lane + 32 * u;
            sv[u] = (e < nb && ok[e]) ? Sm[h * MC + e] : -INFINITY;
            m = fmaxf(m, sv[u]);
        }
        for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
        if (m == -INFINITY) m = -1e30f;
        float bs = 0.f;
#pragma unroll
        for (int u = 0; u < MC / 32; u++) {
            float w = sv[u] == -INFINITY ? 0.f : expf(sv[u] - m);
            bs += w;
            Pm[h * (MC + 8) + lane + 32 * u] = __float2bfloat16(w);
        }
        for (int k = 16; k; k >>= 1) bs += __shfl_xor_sync(0xffffffffu, bs, k);
        if (lane == 0) { long b = ((long)t * nh + hb + h) * NCH + c; pm[b] = m; ps[b] = bs; }
    }
    __syncthreads();
    // O = P V: warp w: key-dim tiles nt = 8 w .. 8 w + 7, both head tiles; k = the chunk's 64 keys in 4 steps
    {
        float acc[NMT][8][4];
#pragma unroll
        for (int mt = 0; mt < NMT; mt++)
#pragma unroll
            for (int j = 0; j < 8; j++) acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < MC; k0 += 16) {
            uint32_t af[NMT][4];
            const int lm = lane >> 3, lr = lane & 7;
#pragma unroll
            for (int mt = 0; mt < NMT; mt++)
                ldsm4((uint32_t)__cvta_generic_to_shared(Pm + (mt * 16 + (lm & 1) * 8 + lr) * (MC + 8) + k0 + (lm >> 1) * 8),
                      af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                // V transposed: matrices (keys k0 .. + 7 | k0 + 8 .., dims of tile j | j + 1)
                uint32_t b0, b1, c0, c1;
                ldsm4_t((uint32_t)__cvta_generic_to_shared(Ks + (k0 + (lm & 1) * 8 + lr) * AMS + (warp * 8 + j + (lm >> 1)) * 8), b0, b1, c0, c1);
#pragma unroll
                for (int mt = 0; mt < NMT; mt++) mma_bf16(af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, acc[mt][j]);
#pragma unroll
                for (int mt = 0; mt < NMT; mt++) mma_bf16(af[mt][0], af[mt][1], af[mt][2], af[mt][3], c0, c1, acc[mt][j + 1]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < NMT; mt++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int h0 = mt * 16 + g, dd = (warp * 8 + j) * 8 + qd * 2;
                float * r0 = pa + (((long)t * nh + hb + h0) * NCH + c) * 512 + dd, * r1 = pa + (((long)t * nh + hb + h0 + 8) * NCH + c) * 512 + dd;
                *(float2 *)r0 = make_float2(acc[mt][j][0], acc[mt][j][1]);
                *(float2 *)r1 = make_float2(acc[mt][j][2], acc[mt][j][3]);
            }
    }
}
// the chunks (mc keys each) of attn_mma_k combined: grid T * (nh / 8), one warp per head (lane: values lane * 16 ..): the max over the
// chunks' maxima, each chunk's sums scaled by exp(max_c - max), the sink, then o, its inverse rope and fp8 values
__global__ void attn_mcomb_k(rows_t R, const int * comp_idx, int ntop, int ratio, int nh, int NCH, int mc, const float * pa, const float * pm,
                             const float * ps, const float * sink, bf16 * o, int dmode, const float2 * tab, uint8_t * q8, float * qs)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.x / (nh / 8), h = (blockIdx.x % (nh / 8)) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const float sk = sink[h];   // issued first: it does not depend on the row list
    attn_list_t a = attn_list(R, t, comp_idx, ntop, ratio, dmode);
    const int nc = (a.n + mc - 1) / mc, p = R.pos[t];
    long b0 = ((long)t * nh + h) * NCH;
    float pmk = lane < nc ? pm[b0 + lane] : -1e30f, psk = lane < nc ? ps[b0 + lane] : 0.f;
    float2 ct[8];
    if (lane >= 28 && p >= 0)
        for (int k = 0; k < 8; k++) ct[k] = tab[(long)p * 32 + (lane - 28) * 8 + k];
    float mf = -1e30f;
    for (int k = 0; k < nc; k++) mf = fmaxf(mf, __shfl_sync(0xffffffffu, pmk, k));
    float sum = 0.f, acc[16];
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    for (int k = 0; k < nc; k++) {
        const float4 * pi = (const float4 *)(pa + (b0 + k) * 512 + lane * 16);
        float4 v4[4];
        for (int j = 0; j < 4; j++) v4[j] = pi[j];
        float r = expf(__shfl_sync(0xffffffffu, pmk, k) - mf);
        sum += __shfl_sync(0xffffffffu, psk, k) * r;
        for (int j = 0; j < 4; j++) {
            acc[4 * j] += v4[j].x * r; acc[4 * j + 1] += v4[j].y * r; acc[4 * j + 2] += v4[j].z * r; acc[4 * j + 3] += v4[j].w * r;
        }
    }
    sum += expf(sk - mf);
    bf16 * orow = o + (long)t * nh * 512 + (long)h * 512 + lane * 16;
    float v[16];
    __align__(16) bf16 ob[16];
    for (int j = 0; j < 16; j++) { ob[j] = __float2bfloat16(acc[j] / sum); v[j] = __bfloat162float(ob[j]); }
    ((uint4 *)orow)[0] = ((const uint4 *)ob)[0];
    ((uint4 *)orow)[1] = ((const uint4 *)ob)[1];
    if (!q8) return;
    if (lane >= 28 && p >= 0)
#pragma unroll
        for (int k = 0; k < 8; k++) {
            float2 cs = ct[k];
            float sn = -cs.y, x = v[2 * k], y = v[2 * k + 1];
            v[2 * k] = __bfloat162float(__float2bfloat16(x * cs.x - y * sn));
            v[2 * k + 1] = __bfloat162float(__float2bfloat16(x * sn + y * cs.x));
        }
    float amax = 0.f;
    for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    long base = (long)t * nh * 512 + (long)h * 512 + lane * 16;
    __align__(16) uint8_t qb[16];
    for (int j = 0; j < 16; j++) qb[j] = f_fp8(fminf(fmaxf(v[j] / sc, -448.f), 448.f));
    *(uint4 *)(q8 + base) = *(const uint4 *)qb;
    if ((lane & 1) == 0) qs[base / 32] = sc;
}
template <int MC, int HH = 32> inline size_t attn_mma_smem() { return (size_t)(HH + MC) * AMS * 2 + HH * MC * 4 + HH * (MC + 8) * 2; }
// the window ring after a pass: rows whose position is within 128 of the sequence's last row write ring[slot][pos % 128]
// rs: slots per sequence (RING for the backbone, 128 for the drafter window)
__global__ void ring_put_k(const bf16 * kvp, bf16 * ring, rows_t R, int T, int rs)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.x;
    if (t >= T) return;
    int p = R.pos[t], lp = R.pos[R.last[t]];
    if (p <= lp - 128) return;
    const uint4 * s = (const uint4 *)(kvp + (long)t * 512);
    uint4 * d = (uint4 *)(ring + ((long)R.slot[t] * rs + p % rs) * 512);
    if (threadIdx.x < 64) d[threadIdx.x] = s[threadIdx.x];
}

//------------------------------------------------------------
// compressor (ratio 2: softmax-gated pair pooling in fp32; ratio 1 handled by the caller as a plain linear)
//------------------------------------------------------------
// kv, sc [T][512] fp32; state kv / score of a pending even position per slot (st_kv, st_sc [slots][512]).
// Rows at odd positions complete a group: lat[t] = bf16(sum softmax(score) * kv) and done[t] = 1. Rows at the last even
// position of their sequence store the state.
__global__ void comp2_k(const float * kv, const float * sc, rows_t R, float * st_kv, float * st_sc, bf16 * lat, int * done)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.x, i = threadIdx.x;   // 512 threads
    int p = R.pos[t], slot = R.slot[t], f = R.first[t];
    if (p & 1) {
        float k0, s0, k1 = kv[(long)t * 512 + i], s1 = sc[(long)t * 512 + i];
        // the even position before: in this pass, or the state kept for it (8 per slot by position, so a position
        // processed again, as after a rejected draft, finds its own)
        long sb = ((long)slot * 8 + ((p - 1) >> 1) % 8) * 512 + i;
        if (t > f) { k0 = kv[(long)(t - 1) * 512 + i]; s0 = sc[(long)(t - 1) * 512 + i]; }
        else { k0 = st_kv[sb]; s0 = st_sc[sb]; }
        float m = fmaxf(s0, s1), e0 = expf(s0 - m), e1 = expf(s1 - m), z = e0 + e1;
        lat[(long)t * 512 + i] = __float2bfloat16(k0 * (e0 / z) + k1 * (e1 / z));
        if (i == 0) done[t] = 1;
    } else {
        if (i == 0) done[t] = 0;
        // only the last 16 rows of a sequence keep their state (8 places by position: an earlier row would share one)
        if (t + 16 > R.last[t]) {
            long sb = ((long)slot * 8 + (p >> 1) % 8) * 512 + i;
            st_kv[sb] = kv[(long)t * 512 + i];
            st_sc[sb] = sc[(long)t * 512 + i];
        }
    }
}
// write rows with done[t] (or all rows when done is NULL) to cache[slot][(pos + 1) / ratio - 1] (width values)
__global__ void cache_put_k(const bf16 * src, int width, rows_t R, const int * done, int ratio, bf16 * cache, long cslot)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.x;
    if (done && !done[t]) return;
    int j = (R.pos[t] + 1) / ratio - 1;
    bf16 * d = cache + (long)R.slot[t] * cslot + (long)j * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = src[(long)t * width + i];
}

//------------------------------------------------------------
// indexer
//------------------------------------------------------------
// score[t][j] for j < n_t = (pos + 1) / ratio: bf16(sum_h bf16(bf16(relu(bf16(q_h · k_j))) * w_h)) as the reference's bf16
// einsum / relu / multiply / sum; -inf for j >= n_t up to ncol. One warp per (t, j); q [T][32][128], kc [slot][j][128]
__global__ void idx_score_k(const bf16 * q, const bf16 * w, const bf16 * kc, long kslot, rows_t R, int ratio, int ncol,
                            float * score)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.y, lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (j >= ncol) return;
    int n = (R.pos[t] + 1) / ratio;
    if (j >= n) { if (lane == 0) score[(long)t * ncol + j] = -INFINITY; return; }
    const bf16 * k = kc + (long)R.slot[t] * kslot + (long)j * 128 + lane * 4;
    float kv[4];
    for (int i = 0; i < 4; i++) kv[i] = __bfloat162float(k[i]);
    float tot = 0.f;
    for (int h = 0; h < 32; h++) {
        const bf16 * qh = q + (long)t * 32 * 128 + h * 128 + lane * 4;
        float d = 0.f;
        for (int i = 0; i < 4; i++) d += __bfloat162float(qh[i]) * kv[i];
        d = warp_sum(d);
        float r = fmaxf(bfr(d), 0.f);
        tot += bfr(r * __bfloat162float(w[t * 32 + h]));
    }
    if (lane == 0) score[(long)t * ncol + j] = bfr(tot);
}
// idx_score_k for a pass of many rows of one sequence, on tensor cores: a block = IS_R rows x IS_K keys; warp w: row w / 2, its heads 16 (w % 2)
// .. + 15; d by mma m16n8k16 (fp32 sums in another order than warp_sum's), each rounded, relu, weighted and rounded as there, the
// heads' sum over the lanes. grid (ceil(columns / IS_K), ceil(T / IS_R)); k: the slot's keys
constexpr int IS_R = 4, IS_K = 128, IS_S = 136;   // IS_S: bf16 from a row to the next in shared memory (128 + 8 against bank conflicts)
inline size_t idx_mma_smem() { return (size_t)(IS_R * 32 + IS_K) * IS_S * 2 + IS_R * 2 * IS_K * 4; }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3);
__global__ void __launch_bounds__(256) idx_mma_k(const bf16 * q, const bf16 * w, const bf16 * k, const int * pos, int T, int ratio, int ncol, float * score)
{
    extern __shared__ __align__(16) uint8_t ixsm_[];
    gd_wait();
    gd_launch();
    bf16 * Q = (bf16 *)ixsm_, * K = Q + IS_R * 32 * IS_S;
    float * red = (float *)(K + IS_K * IS_S);   // [row][half of the heads][key]
    const int t0 = blockIdx.y * IS_R, j0 = blockIdx.x * IS_K, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    uint4 a[8], b[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {   // 2,048 pieces of 8 values each
        const int i = tid + u * 256, r = i >> 4, c = i & 15;
        a[u] = b[u] = make_uint4(0u, 0u, 0u, 0u);
        if (t0 + r / 32 < T) a[u] = *(const uint4 *)(q + (long)(t0 * 32 + r) * 128 + c * 8);
        if (j0 + r < ncol) b[u] = *(const uint4 *)(k + (long)(j0 + r) * 128 + c * 8);
    }
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const int i = tid + u * 256, r = i >> 4, c = i & 15;
        *(uint4 *)(Q + r * IS_S + c * 8) = a[u];
        *(uint4 *)(K + r * IS_S + c * 8) = b[u];
    }
    const int row = warp >> 1, h0 = (warp & 1) * 16 + g, t = t0 + row;
    float w0 = 0.f, w1 = 0.f;
    if (t < T) w0 = __bfloat162float(w[t * 32 + h0]), w1 = __bfloat162float(w[t * 32 + h0 + 8]);
    __syncthreads();
    const int lm = lane >> 3, lr = lane & 7;
    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(Q + (row * 32 + (warp & 1) * 16 + (lm & 1) * 8 + lr) * IS_S + (lm >> 1) * 8);
    for (int nt = 0; nt < IS_K / 8 && t < T; nt++) {
        const uint32_t kb = (uint32_t)__cvta_generic_to_shared(K + (nt * 8 + lr) * IS_S + lm * 8);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 32) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldsm4(kb + k0 * 2, b0, b1, b2, b3);
            ldsm4(qa + k0 * 2, a0, a1, a2, a3);
            mma_bf16(a0, a1, a2, a3, b0, b1, d);
            ldsm4(qa + (k0 + 16) * 2, a0, a1, a2, a3);
            mma_bf16(a0, a1, a2, a3, b2, b3, d);
        }
        float s0 = bfr(fmaxf(bfr(d[0]), 0.f) * w0) + bfr(fmaxf(bfr(d[2]), 0.f) * w1), s1 = bfr(fmaxf(bfr(d[1]), 0.f) * w0) + bfr(fmaxf(bfr(d[3]), 0.f) * w1);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o), s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        if (g == 0) red[warp * IS_K + nt * 8 + qd * 2] = s0, red[warp * IS_K + nt * 8 + qd * 2 + 1] = s1;
    }
    __syncthreads();
    for (int i = tid; i < IS_R * IS_K; i += 256) {
        const int r = i / IS_K, j = i % IS_K;
        if (t0 + r >= T || j0 + j >= ncol) continue;
        const bool on = j0 + j < (pos[t0 + r] + 1) / ratio;
        score[(long)(t0 + r) * ncol + j0 + j] = on ? bfr(red[2 * r * IS_K + j] + red[(2 * r + 1) * IS_K + j]) : -INFINITY;
    }
}
// candidate blocks (select_candidate_blocks): per row the best `topb` blocks of `bs` positions by their max score, the
// block of the newest position pinned in; keep[t][b] = 1 for kept blocks. One block of threads per row.
__global__ void cand_k(const float * score, int ncol, rows_t R, int ratio, int bs, int topb, uint8_t * keep, int nblk_max)
{
    gd_wait();
    gd_launch();
    extern __shared__ float bsc[];
    int t = blockIdx.x;
    int n = (R.pos[t] + 1) / ratio;
    int nb = (n + bs - 1) / bs;
    for (int b = threadIdx.x; b < nblk_max; b += blockDim.x) keep[(long)t * nblk_max + b] = 0;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float m = -INFINITY;
        for (int i = 0; i < bs && b * bs + i < ncol; i++) m = fmaxf(m, score[(long)t * ncol + b * bs + i]);
        bsc[b] = m;
    }
    __syncthreads();
    if (n == 0) return;
    if (threadIdx.x == 0) bsc[(n - 1) / bs] = INFINITY;
    __syncthreads();
    if (nb <= topb) {
        for (int b = threadIdx.x; b < nb; b += blockDim.x) keep[(long)t * nblk_max + b] = bsc[b] > -INFINITY;
        return;
    }
    // rank of each block: count of blocks strictly better, ties broken by index (first index wins)
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float v = bsc[b];
        int r = 0;
        for (int c = 0; c < nb && r < topb; c++) r += (bsc[c] > v) || (bsc[c] == v && c < b);
        keep[(long)t * nblk_max + b] = (r < topb) && v > -INFINITY;
    }
}
__global__ void cand_mask_k(float * score, int ncol, int T, const uint8_t * keep, int bs, int nblk_max)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * ncol) return;
    int t = i / ncol, j = i % ncol;
    if (!keep[(long)t * nblk_max + j / bs]) score[i] = -INFINITY;
}
__device__ __forceinline__ uint32_t f_key(float f)
{
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// top-k per row (k <= 1024 values): radix select of the k-th largest key, then every index above it and ties in index
// order; out [T][k]: the selected positions in ascending order, then -1 (the reference's order, which sets attention's
// blocks of 64).
// Only positions j < n_t = (pos + 1) / ratio take part.
__global__ void topk_k(const float * score, int ncol, rows_t R, int ratio, int k, int * out)
{
    gd_wait();
    gd_launch();
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s, cnt_hi, cnt_eq;
    int t = blockIdx.x;
    int n = (R.pos[t] + 1) / ratio;
    const float * s = score + (long)t * ncol;
    int * o = out + (long)t * k;
    if (n <= k) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = i < n ? i : -1;
        return;
    }
    uint32_t prefix = 0, mask = 0;
    int need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            uint32_t key = f_key(s[j]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, b = 255;
            for (; b > 0; b--) { if (acc + hist[b] >= need) break; acc += hist[b]; }
            need_s = need - acc;
            prefix_s = prefix | ((uint32_t)b << shift);
        }
        __syncthreads();
        need = need_s;
        prefix = prefix_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix = key of the k-th largest; `need` of the equal keys are taken
    if (threadIdx.x == 0) { cnt_hi = 0; cnt_eq = 0; }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        uint32_t key = f_key(s[j]);
        if (key > prefix) o[atomicAdd(&cnt_hi, 1)] = j;
    }
    __syncthreads();
    int base = cnt_hi;
    // ties in index order: one thread (rare and short)
    if (threadIdx.x == 0) {
        int c = 0;
        for (int j = 0; j < n && c < need; j++)
            if (f_key(s[j]) == prefix) o[base + c++] = j;
        for (int i = base + c; i < k; i++) o[i] = -1;
    }
    __syncthreads();
    // ascending position order (the reference sorts its top-k): rank of each selected index among the selected
    __shared__ int tmp[1024];
    for (int i = threadIdx.x; i < k; i += blockDim.x) tmp[i] = o[i];
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        int v = tmp[i];
        if (v < 0) continue;
        int r = 0;
        for (int j = 0; j < k; j++) { int w = tmp[j]; r += w >= 0 && w < v; }
        o[r] = v;
    }
}

//------------------------------------------------------------
// MoE
//------------------------------------------------------------
// routing: sqrt(softplus(logit)), top 6 of score + bias, weights from the raw scores normalized and * route_scale
// one block of 128 threads per row; ties go to the lower expert id (as the sequential scan did)
__global__ void route_k(const float * logit, const float * bias, int T, int E, int K, float rs, int * idx, float * wt)
{
    gd_wait();
    gd_launch();
    __shared__ float bvw[4];
    __shared__ int biw[4];
    __shared__ int sel[8];
    __shared__ float sv[8];
    int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float * l = logit + (long)t * E;
    float v[4];   // E <= 512
    for (int j = 0; j < 4; j++) {
        int e = threadIdx.x + j * 128;
        if (e < E) { float x = l[e]; v[j] = sqrtf(x > 20.f ? x : log1pf(expf(x))) + bias[e]; }
        else v[j] = -INFINITY;
    }
    for (int k = 0; k < K; k++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int j = 0; j < 4; j++) {
            int e = threadIdx.x + j * 128;
            if (v[j] > bv) { bv = v[j]; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { bvw[warp] = bv; biw[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = bvw[0];
            int i = biw[0];
            for (int w = 1; w < 4; w++)
                if (bvw[w] > b || (bvw[w] == b && biw[w] < i)) { b = bvw[w]; i = biw[w]; }
            sel[k] = i;
            float x = l[i];
            sv[k] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
        }
        __syncthreads();
        int s = sel[k];
        for (int j = 0; j < 4; j++) if (s == threadIdx.x + j * 128) v[j] = -INFINITY;
    }
    if (threadIdx.x == 0) {
        float z = 0.f;
        for (int k = 0; k < K; k++) z += sv[k];
        for (int k = 0; k < K; k++) { idx[t * K + k] = sel[k]; wt[t * K + k] = sv[k] / (z + 1e-20f) * rs; }
    }
}
// expert scales (ue8m0 per 32 values along K) are stored in 512-byte atoms, the order tcgen05.cp 32x128b.warpx4 copies to
// tensor memory: atom (row tile n / 128, K blocks kb / 4) holds the byte of (n, kb) at (n % 32) * 16 + (n % 128) / 32 * 4 +
// kb % 4 (rows a multiple of 128, K blocks of 4) — repacked once at load (sf_perm_k)
__host__ __device__ __forceinline__ long sf_at(long n, int kb, int nb)
{
    return (((n >> 7) * (nb >> 2) + (kb >> 2)) << 9) + ((n & 31) << 4) + (((n >> 5) & 3) << 2) + (kb & 3);
}
// row-major scales [N][nb] of each expert (base + e * estride + off) -> sf_at order; grid (blocks over N * nb, experts)
__global__ void sf_perm_k(uint8_t * base, long estride, long off, int N, int nb, uint8_t * tmp)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * nb) return;
    uint8_t * s = base + (long)blockIdx.y * estride + off;
    tmp[(long)blockIdx.y * N * nb + sf_at(i / nb, (int)(i % nb), nb)] = s[i];
}
__global__ void sf_back_k(uint8_t * base, long estride, long off, long n, const uint8_t * tmp)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) base[(long)blockIdx.y * estride + off + i] = tmp[(long)blockIdx.y * n + i];
}
// one expert of one (row, slot) pair: gate / up (fp4, [inter][dim]) and the SwiGLU with clamps and the route weight.
// grid (inter / 8, T * K); xq / xs the row's fp8 activations. Expert e's block at base + e * estride:
// w1 [I][D/2], s1 [I][D/32], w3 [I][D/2], s3 [I][D/32], w2 [D][I/2], s2 [D][I/32]
struct expw_t
{
    const uint8_t * base;
    long estride;
    long o_w1, o_s1, o_w3, o_s3, o_w2, o_s2;
};
// EU_CN gate / up column pairs per warp, ED_CN down columns per warp (loads issued together; per column the same sum order)
#ifndef QML_EU_CN
#define QML_EU_CN 1
#endif
#ifndef QML_ED_CN
#define QML_ED_CN 2   // H200 down 42.2 / 34.8 / 32.3 us at 8 / 4 / 2 (6 experts, one row)
#endif
constexpr int EU_CN = QML_EU_CN, ED_CN = QML_ED_CN;
// ord (pair_ord_k, a pass of more pairs than experts): grid (pairs, inter / 8), block x the pair ord[x], so the pairs of one
// expert run one after another and read its rows from L2 once (a pair's sums unchanged); NULL: grid (inter / 8, pairs)
// B3: matrices of the 3-bit store format (rows of K / 32 blocks of 12 bytes, w3_nib)
template <int B3>
__global__ void exp_up_k(const uint8_t * xq, const float * xs, int D, int I, expw_t ew, const int * idx, const float * wt,
                         int K, float limit, bf16 * act, int elo, int ehi, const int * ord)
{
    gd_wait();
    gd_launch();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n0 = ((ord ? blockIdx.y : blockIdx.x) * 8 + warp) * EU_CN;
    int pr = ord ? ord[blockIdx.x] : blockIdx.y, t = pr / K;
    int e = idx[pr];
    if (e < elo || e >= ehi) return;
    e -= elo;
    const uint8_t * eb = ew.base + (long)e * ew.estride;
    int nb = D / 32;
    float g[EU_CN], u[EU_CN];
#pragma unroll
    for (int c = 0; c < EU_CN; c++) g[c] = u[c] = 0.f;
    // the K loop with a fixed trip count (D 5120 -> 5 rounds of 32 blocks), fully unrolled so every round's loads
    // are issued before the sums (a runtime count kept one DRAM round trip per round); the same order of sums per lane
    constexpr int NIT_UP = (5120 / 32 + 31) / 32;
    if (nb > 32 * NIT_UP) __trap();
#pragma unroll
    for (int it = 0; it < NIT_UP; it++) {
        const int kb = lane + 32 * it;
        if (kb >= nb) break;
        uint4 a[EU_CN], b[EU_CN];
        float s1[EU_CN], s3[EU_CN];
#pragma unroll
        for (int c = 0; c < EU_CN; c++) {
            long n = n0 + c;
            if (B3) {
                a[c] = w3_nib(eb + ew.o_w1 + n * (D / 32 * 12) + kb * 12);
                b[c] = w3_nib(eb + ew.o_w3 + n * (D / 32 * 12) + kb * 12);
            } else {
                a[c] = *(const uint4 *)(eb + ew.o_w1 + n * (D / 2) + kb * 16);
                b[c] = *(const uint4 *)(eb + ew.o_w3 + n * (D / 2) + kb * 16);
            }
            s1[c] = e8m0_f(eb[ew.o_s1 + sf_at(n, kb, nb)]);
            s3[c] = e8m0_f(eb[ew.o_s3 + sf_at(n, kb, nb)]);
        }
        uint4 x0 = *(const uint4 *)(xq + (long)t * D + kb * 32), x1 = *(const uint4 *)(xq + (long)t * D + kb * 32 + 16);
        float sx = xs[(long)t * nb + kb];
        float2 xf[16];
        x32_dec(x0, x1, xf);
#pragma unroll
        for (int c = 0; c < EU_CN; c++) {
            float dg = dot32_xf4(xf, a[c]), du = dot32_xf4(xf, b[c]);
            g[c] += dg * sx * s1[c];
            u[c] += du * sx * s3[c];
        }
    }
#pragma unroll
    for (int c = 0; c < EU_CN; c++) {
        float gs = warp_sum(g[c]), us = warp_sum(u[c]);
        if (lane == 0) {
            float gf = bfr(gs), uf = bfr(us);
            if (limit > 0.f) { uf = fminf(fmaxf(uf, -limit), limit); gf = fminf(gf, limit); }
            float y = gf / (1.f + expf(-gf)) * uf;
            if (wt) y *= wt[pr];
            act[(long)pr * I + n0 + c] = __float2bfloat16(y);
        }
    }
}
// down projection of a (row, slot) pair: out [T * K][D] bf16; aq / as the act's fp8 values; ord, B3 as exp_up_k
template <int B3>
__global__ void exp_down_k(const uint8_t * aq, const float * as, int D, int I, expw_t ew, const int * idx, bf16 * out, int elo, int ehi,
                           const int * ord)
{
    gd_wait();
    gd_launch();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n0 = ((ord ? blockIdx.y : blockIdx.x) * 8 + warp) * ED_CN;
    int pr = ord ? ord[blockIdx.x] : blockIdx.y;
    int e = idx[pr];
    if (e < elo || e >= ehi) return;
    e -= elo;
    const uint8_t * eb = ew.base + (long)e * ew.estride;
    int nb = I / 32;
    float acc[ED_CN];
#pragma unroll
    for (int c = 0; c < ED_CN; c++) acc[c] = 0.f;
    constexpr int NIT_DN = (2304 / 32 + 31) / 32;   // I 2304 -> 3 rounds (see exp_up_k)
    if (nb > 32 * NIT_DN) __trap();
#pragma unroll
    for (int it = 0; it < NIT_DN; it++) {
        const int kb = lane + 32 * it;
        if (kb >= nb) break;
        uint4 a[ED_CN];
        float s2[ED_CN];
#pragma unroll
        for (int c = 0; c < ED_CN; c++) {
            long n = n0 + c;
            a[c] = B3 ? w3_nib(eb + ew.o_w2 + n * (I / 32 * 12) + kb * 12) : *(const uint4 *)(eb + ew.o_w2 + n * (I / 2) + kb * 16);
            s2[c] = e8m0_f(eb[ew.o_s2 + sf_at(n, kb, nb)]);
        }
        uint4 x0 = *(const uint4 *)(aq + (long)pr * I + kb * 32), x1 = *(const uint4 *)(aq + (long)pr * I + kb * 32 + 16);
        float sa = as[(long)pr * nb + kb];
        float2 xf[16];
        x32_dec(x0, x1, xf);
#pragma unroll
        for (int c = 0; c < ED_CN; c++) acc[c] += dot32_xf4(xf, a[c]) * sa * s2[c];
    }
#pragma unroll
    for (int c = 0; c < ED_CN; c++) {
        float v = warp_sum(acc[c]);
        if (lane == 0) out[(long)pr * D + n0 + c] = __float2bfloat16(v);
    }
}
// the pairs of a pass ordered by their expert (key: id or GPU slot), stable: ord[rank] = pair; one block, n <= 4096
__global__ void __launch_bounds__(1024) pair_ord_k(const int * key, int n, int * ord)
{
    gd_wait();
    gd_launch();
    __shared__ int k[4096];
    for (int i = threadIdx.x; i < n; i += blockDim.x) k[i] = key[i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int ki = k[i];
        int r = 0;
        for (int j = 0; j < n; j++) r += k[j] < ki || (k[j] == ki && j < i);
        ord[r] = i;
    }
}
// the pairs of a pass ordered by their key (expert id or GPU slot, 0 .. nk - 1), stable, each key's cut into chunks of up to TN
// pairs, for exp_tc_k: ord [o] pair, ue [c] key, np [c] pairs, cb [c] the first one's place in ord; *nu chunks. One block of 1,024 threads, a counting sort in
// shared memory (pair_chunks_smem). B200, 3,072 pairs: in place of pair_ord_k (every pair against every pair) and a serial cut
inline size_t pair_chunks_smem(int n, int nk) { return ((size_t)2 * n + 3 * (size_t)(nk + 1) + 2 * (size_t)(nk / 32 + 1)) * 4; }
template <int TN>
__global__ void __launch_bounds__(1024) pair_chunks_k(const int * key, int n, int nk, int * ord, int * ue, int * np, int * cb, int * nu)
{
    extern __shared__ int sm[];
    gd_wait();
    gd_launch();
    int * k = sm, * o = k + n, * cnt = o + n, * st = cnt + nk + 1, * cs = st + nk + 1;   // st / cs: pairs / chunks of the keys below
    int * gp = cs + nk + 1, * gc = gp + nk / 32 + 1;                                      // the same totals per group of 32 keys
    const int tid = threadIdx.x, lane = tid & 31;
    for (int i = tid; i < n; i += blockDim.x) k[i] = key[i];
    for (int e = tid; e <= nk; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) atomicAdd(&cnt[k[i]], 1);
    __syncthreads();
    for (int e = tid; e - lane <= nk; e += blockDim.x) {
        int a = e < nk ? cnt[e] : 0, c = (a + TN - 1) / TN;
        const int a0 = a, c0 = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, a, d), c1 = __shfl_up_sync(0xffffffffu, c, d);
            if (lane >= d) a += a1, c += c1;
        }
        if (e <= nk) st[e] = a - a0, cs[e] = c - c0;
        if (lane == 31) gp[e >> 5] = a, gc[e >> 5] = c;
    }
    __syncthreads();
    for (int e = tid; e <= nk; e += blockDim.x) {
        int a = 0, c = 0;
        for (int i = 0; i < e >> 5; i++) a += gp[i], c += gc[i];
        st[e] += a, cs[e] += c;
    }
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) o[st[k[i]] + atomicAdd(&cnt[k[i]], -1) - 1] = i;
    __syncthreads();
    for (int x = tid; x < n; x += blockDim.x) {
        const int i = o[x], e = k[i], b = st[e], m = st[e + 1] - b;
        int r = 0;   // the pairs of the key before this one
        for (int y = 0; y < m; y++) r += o[b + y] < i;
        ord[b + r] = i;
        if (r % TN) continue;
        const int c = cs[e] + r / TN;
        ue[c] = e, np[c] = min(TN, m - r), cb[c] = b + r;
    }
    if (tid == 0) *nu = cs[nk];
}
// the activation rows of the pairs in their order (ord from pair_chunks_k): xg [o][D] = row ord [o] / K of xq, sg the scales alike;
// exp_tc_k then copies a chunk's rows at once (one copy a row: about 38 ns each, one after another)
__global__ void order_rows_k(const uint8_t * xq, const float * xs, int D, int K, const int * ord, int n, uint8_t * xg, float * sg)
{
    gd_wait();
    gd_launch();
    const int nx = D / 16, ns = D / 128;   // pieces of 16 bytes a row: values, scales
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int o = i / (nx + ns), j = i % (nx + ns);
    if (o >= n) return;
    const int row = ord[o] / K;
    if (j < nx) ((uint4 *)(xg + (long)o * D))[j] = ((const uint4 *)(xq + (long)row * D))[j];
    else ((uint4 *)(sg + (long)o * (D / 32)))[j - nx] = ((const uint4 *)(xs + (long)row * (D / 32)))[j - nx];
}
// y [n] bf16 = x [n] fp32 rounded
__global__ void f32_bf16_k(const float * x, long n, bf16 * y)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}
// raw half2 words (hardware cvt): two e2m1 (low nibble first) / two e4m3 (low byte first)
__device__ __forceinline__ uint32_t fp4x2_h2(uint32_t v) { return fp4x2_bits(v); }
__device__ __forceinline__ uint32_t fp8x2_h2(uint32_t v)
{
    __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3);
    return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
// d += A (16 x 16 f16) * B (16 x 8 f16), fp32 (products of e2m1 and e4m3 values are exact)
__device__ __forceinline__ void mma_f16(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float * d)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one 32-value K block: lane's 8 weight values of rows g (w0) and g + 8 (w1) as fp4 words, its 8 activation values xb
// (e4m3, the same k); two f16 mma (values 0..3, then 4..7 of each lane), C = 0
__device__ __forceinline__ void blk_f4f8(uint32_t w0, uint32_t w1, uint2 xb, float * d)
{
    d[0] = d[1] = d[2] = d[3] = 0.f;
    mma_f16(fp4x2_h2(w0), fp4x2_h2(w1), fp4x2_h2(w0 >> 8), fp4x2_h2(w1 >> 8), fp8x2_h2(xb.x), fp8x2_h2(xb.x >> 16), d);
    mma_f16(fp4x2_h2(w0 >> 16), fp4x2_h2(w1 >> 16), fp4x2_h2(w0 >> 24), fp4x2_h2(w1 >> 24), fp8x2_h2(xb.y), fp8x2_h2(xb.y >> 16), d);
}
// tensor-core versions of exp_up_k / exp_down_k: a block of 8 warps makes 16 output rows of one (row, slot) pair; warp w
// takes the K block pairs w, w + 8, ...; B = the pair's activation row in column 0 (other columns zero), results of column 0
// in lanes with q == 0 (rows g and g + 8). A pair of K blocks is 32 contiguous fp4 bytes per weight row: lane q loads
// bytes q * 8 .. q * 8 + 7 and one shuffle with lane q ^ 2 gives each lane 4 bytes of each block: lanes q = 0, 1, 2, 3 hold
// the values {0..7, 16..23, 8..15, 24..31} of the block (the activations loaded at the same offsets).
__device__ __forceinline__ void fp4_pair_split(uint2 r, int q, uint32_t & wa, uint32_t & wb)
{
    uint32_t o = __shfl_xor_sync(0xffffffffu, q < 2 ? r.y : r.x, 2);
    wa = q < 2 ? r.x : o;
    wb = q < 2 ? o : r.y;
}
__global__ void __launch_bounds__(256) exp_up_mma_k(const uint8_t * xq, const float * xs, int D, int I, expw_t ew,
                                                    const int * idx, const float * wt, int K, float limit, bf16 * act)
{
    gd_wait();
    gd_launch();
    __shared__ float red[8][32][4];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int xo = (q & 1) * 16 + (q >> 1) * 8;   // value offset of this lane's 8 values in a block
    int n0 = blockIdx.x * 16;
    int pr = blockIdx.y, t = pr / K;
    int e = idx[pr];
    const uint8_t * eb = ew.base + (long)e * ew.estride;
    int nb = D / 32;
    const uint8_t * w1r0 = eb + ew.o_w1 + (long)(n0 + g) * (D / 2), * w1r1 = w1r0 + 8 * (D / 2);
    const uint8_t * w3r0 = eb + ew.o_w3 + (long)(n0 + g) * (D / 2), * w3r1 = w3r0 + 8 * (D / 2);
    const uint8_t * s1r0 = eb + ew.o_s1 + (long)(n0 + g) * nb, * s1r1 = s1r0 + 8 * nb;
    const uint8_t * s3r0 = eb + ew.o_s3 + (long)(n0 + g) * nb, * s3r1 = s3r0 + 8 * nb;
    const uint8_t * xr = xq + (long)t * D;
    float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
#pragma unroll 2
    for (int kp = warp; kp < nb / 2; kp += 8) {
        int kb = kp * 2;
        uint2 rg0 = *(const uint2 *)(w1r0 + kb * 16 + q * 8), rg1 = *(const uint2 *)(w1r1 + kb * 16 + q * 8);
        uint2 ru0 = *(const uint2 *)(w3r0 + kb * 16 + q * 8), ru1 = *(const uint2 *)(w3r1 + kb * 16 + q * 8);
        uint2 x0 = make_uint2(0u, 0u), x1 = make_uint2(0u, 0u);
        if (g == 0) { x0 = *(const uint2 *)(xr + kb * 32 + xo); x1 = *(const uint2 *)(xr + kb * 32 + 32 + xo); }
        uint32_t g0[2], g1[2], u0[2], u1[2];
        fp4_pair_split(rg0, q, g0[0], g0[1]);
        fp4_pair_split(rg1, q, g1[0], g1[1]);
        fp4_pair_split(ru0, q, u0[0], u0[1]);
        fp4_pair_split(ru1, q, u1[0], u1[1]);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            uint2 xb = h ? x1 : x0;
            float dg[4], du[4];
            blk_f4f8(g0[h], g1[h], xb, dg);
            blk_f4f8(u0[h], u1[h], xb, du);
            float sx = xs[(long)t * nb + kb + h];
            ag0 += dg[0] * sx * e8m0_f(s1r0[kb + h]);
            ag1 += dg[2] * sx * e8m0_f(s1r1[kb + h]);
            au0 += du[0] * sx * e8m0_f(s3r0[kb + h]);
            au1 += du[2] * sx * e8m0_f(s3r1[kb + h]);
        }
    }
    red[warp][lane][0] = ag0; red[warp][lane][1] = ag1; red[warp][lane][2] = au0; red[warp][lane][3] = au1;
    __syncthreads();
    if (warp == 0 && q == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < 8; w++)
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] += red[w][lane][i];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float gf = bfr(v[h]), uf = bfr(v[2 + h]);
            if (limit > 0.f) { uf = fminf(fmaxf(uf, -limit), limit); gf = fminf(gf, limit); }
            float y = gf / (1.f + expf(-gf)) * uf;
            if (wt) y *= wt[pr];
            act[(long)pr * I + n0 + g + 8 * h] = __float2bfloat16(y);
        }
    }
}
__global__ void __launch_bounds__(256) exp_down_mma_k(const uint8_t * aq, const float * as, int D, int I, expw_t ew,
                                                      const int * idx, bf16 * out)
{
    gd_wait();
    gd_launch();
    __shared__ float red[8][32][2];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int xo = (q & 1) * 16 + (q >> 1) * 8;
    int n0 = blockIdx.x * 16;
    int pr = blockIdx.y;
    int e = idx[pr];
    const uint8_t * eb = ew.base + (long)e * ew.estride;
    int nb = I / 32;
    const uint8_t * w0r = eb + ew.o_w2 + (long)(n0 + g) * (I / 2), * w1r = w0r + 8 * (I / 2);
    const uint8_t * s0r = eb + ew.o_s2 + (long)(n0 + g) * nb, * s1r = s0r + 8 * nb;
    const uint8_t * xr = aq + (long)pr * I;
    float a0s = 0.f, a1s = 0.f;
#pragma unroll 2
    for (int kp = warp; kp < nb / 2; kp += 8) {
        int kb = kp * 2;
        uint2 r0 = *(const uint2 *)(w0r + kb * 16 + q * 8), r1 = *(const uint2 *)(w1r + kb * 16 + q * 8);
        uint2 x0 = make_uint2(0u, 0u), x1 = make_uint2(0u, 0u);
        if (g == 0) { x0 = *(const uint2 *)(xr + kb * 32 + xo); x1 = *(const uint2 *)(xr + kb * 32 + 32 + xo); }
        uint32_t w0[2], w1[2];
        fp4_pair_split(r0, q, w0[0], w0[1]);
        fp4_pair_split(r1, q, w1[0], w1[1]);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            uint2 xb = h ? x1 : x0;
            float d[4];
            blk_f4f8(w0[h], w1[h], xb, d);
            float sa = as[(long)pr * nb + kb + h];
            a0s += d[0] * sa * e8m0_f(s0r[kb + h]);
            a1s += d[2] * sa * e8m0_f(s1r[kb + h]);
        }
    }
    red[warp][lane][0] = a0s; red[warp][lane][1] = a1s;
    __syncthreads();
    if (warp == 0 && q == 0) {
        float v0 = 0.f, v1 = 0.f;
        for (int w = 0; w < 8; w++) { v0 += red[w][lane][0]; v1 += red[w][lane][1]; }
        out[(long)pr * D + n0 + g] = __float2bfloat16(v0);
        out[(long)pr * D + n0 + g + 8] = __float2bfloat16(v1);
    }
}
// per-row e8m0 scales [N][nb] into tile order: tile (n / 16, kb) holds the 16 rows' bytes at (n / 16 * nb + kb) * 16
__global__ void repack_scale_k(const uint8_t * S, uint8_t * O, int N, int nb)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * nb) return;
    long n = i / nb;
    int kb = i % nb;
    O[((n / 16) * nb + kb) * 16 + n % 16] = S[i];
}
// expert matrices in repack_mma_k (fp4) / repack_scale_k order: one (row, slot) pair per blockIdx.y; a block of WPB warps
// makes WPB / KS tiles of 16 output rows; the KS warps of a tile each take a contiguous run of K blocks. B = the pair's
// activation row in column 0, results in lanes with q == 0 (rows g, g + 8).
// UP 1: gate (w1) and up (w3) of D values -> SwiGLU with the clamps and the route weight -> act [pair][I] bf16
// UP 0: down (w2) of I values -> out [pair][D] bf16
template <int UP, int KS, int WPB>
__global__ void __launch_bounds__(WPB * 32) exp_mma_k(const uint8_t * xq, const float * xs, int D, int I, expw_t ew,
                                                     const int * idx, const float * wt, int K, float limit, bf16 * out)
{
    constexpr int RT = WPB / KS;
    __shared__ float red[WPB][32][4];
    gd_wait();
    gd_launch();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    int rt = warp / KS, ks = warp % KS;
    int pr = blockIdx.y, t = UP ? pr / K : pr;
    int NR = UP ? I : D, KD = UP ? D : I, nb = KD / 32;
    int n0 = (blockIdx.x * RT + rt) * 16;
    bool nv = n0 < NR;
    const uint8_t * eb = ew.base + (long)idx[pr] * ew.estride;
    const uint8_t * wa = eb + (UP ? ew.o_w1 : ew.o_w2) + (long)(n0 / 16) * nb * 256;
    const uint8_t * sa = eb + (UP ? ew.o_s1 : ew.o_s2) + (long)(n0 / 16) * nb * 16;
    const uint8_t * wb = eb + ew.o_w3 + (long)(n0 / 16) * nb * 256;
    const uint8_t * sb = eb + ew.o_s3 + (long)(n0 / 16) * nb * 16;
    const uint8_t * xr = xq + (long)t * KD;
    const float * xsr = xs + (long)t * nb;
    int kb0 = ks * nb / KS, kb1 = nv ? (ks + 1) * nb / KS : kb0;
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    constexpr int U = 16;
    for (int kc = kb0; kc < kb1; kc += U) {
        uint2 va[U], vb[U], xb[U];
        uint32_t ssa[U], ssb[U];
        float sx[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            int kb = kc + u;
            va[u] = vb[u] = xb[u] = make_uint2(0u, 0u);
            ssa[u] = ssb[u] = 0u;
            sx[u] = 0.f;
            if (kb < kb1) {
                va[u] = *(const uint2 *)(wa + (long)kb * 256 + lane * 8);
                ssa[u] = sa[kb * 16 + g] | ((uint32_t)sa[kb * 16 + g + 8] << 8);
                if (UP) {
                    vb[u] = *(const uint2 *)(wb + (long)kb * 256 + lane * 8);
                    ssb[u] = sb[kb * 16 + g] | ((uint32_t)sb[kb * 16 + g + 8] << 8);
                }
                if (g == 0) xb[u] = *(const uint2 *)(xr + kb * 32 + q * 8);
                sx[u] = xsr[kb];
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            float d[4];
            blk_f4f8(va[u].x, va[u].y, xb[u], d);   // f16 mma on hardware-converted values (products exact)
            a0 += d[0] * sx[u] * e8m0_f(ssa[u] & 0xff);
            a1 += d[2] * sx[u] * e8m0_f(ssa[u] >> 8);
            if (UP) {
                blk_f4f8(vb[u].x, vb[u].y, xb[u], d);
                b0 += d[0] * sx[u] * e8m0_f(ssb[u] & 0xff);
                b1 += d[2] * sx[u] * e8m0_f(ssb[u] >> 8);
            }
        }
    }
    if (KS > 1) {
        red[warp][lane][0] = a0; red[warp][lane][1] = a1; red[warp][lane][2] = b0; red[warp][lane][3] = b1;
        __syncthreads();
        if (ks != 0) return;
        a0 = a1 = b0 = b1 = 0.f;
        for (int w = 0; w < KS; w++) {
            a0 += red[rt * KS + w][lane][0]; a1 += red[rt * KS + w][lane][1];
            b0 += red[rt * KS + w][lane][2]; b1 += red[rt * KS + w][lane][3];
        }
    }
    if (!nv || q != 0) return;
    if (UP) {
        float gv[2] = {a0, a1}, uv[2] = {b0, b1};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float gf = bfr(gv[h]), uf = bfr(uv[h]);
            if (limit > 0.f) { uf = fminf(fmaxf(uf, -limit), limit); gf = fminf(gf, limit); }
            float y = gf / (1.f + expf(-gf)) * uf;
            if (wt) y *= wt[pr];
            out[(long)pr * I + n0 + g + 8 * h] = __float2bfloat16(y);
        }
    } else {
        out[(long)pr * D + n0 + g] = __float2bfloat16(a0);
        out[(long)pr * D + n0 + g + 8] = __float2bfloat16(a1);
    }
}
// L2 prefetch of the chosen experts' blocks (estride bytes each, 64 KiB bulk prefetches): blockIdx.x = (row, slot) pair
__global__ void exp_prefetch_k(const uint8_t * base, long estride, const int * idx)
{
    gd_wait();
    gd_launch();
    long c = (long)blockIdx.y * blockDim.x + threadIdx.x, off = c * 65536;
    if (off >= estride) return;
    long n = estride - off < 65536 ? estride - off : 65536;
    const uint8_t * p = base + (long)idx[blockIdx.x] * estride + off;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"((unsigned)(n & ~15L)));
}
// shared expert SwiGLU: g, u bf16 [T][I] -> act bf16
// shared expert: gu rows [T][2 si] = (gate | up) -> act = bf16(silu(min(g, lim)) * clamp(u)) quantized as act_qw_k into
// q [T][si] / s; one warp per 32 values
__global__ void swiglu_q_k(const bf16 * gu, int si, int T, float limit, uint8_t * q, float * s)
{
    gd_wait();
    gd_launch();
    int nb = si / 32;
    long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (i >= (long)T * nb) return;
    int t = i / nb, b = i % nb;
    const bf16 * r = gu + (long)t * 2 * si + b * 32 + lane;
    float gf = __bfloat162float(r[0]), uf = __bfloat162float(r[si]);
    if (limit > 0.f) { uf = fminf(fmaxf(uf, -limit), limit); gf = fminf(gf, limit); }
    float v = __bfloat162float(__float2bfloat16(gf / (1.f + expf(-gf)) * uf)), amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    q[(long)t * si + b * 32 + lane] = f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f));
    if (lane == 0) s[i] = sc;
}
__global__ void swiglu_k(const bf16 * g, const bf16 * u, long n, float limit, bf16 * act)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gf = __bfloat162float(g[i]), uf = __bfloat162float(u[i]);
    if (limit > 0.f) { uf = fminf(fmaxf(uf, -limit), limit); gf = fminf(gf, limit); }
    act[i] = __float2bfloat16(gf / (1.f + expf(-gf)) * uf);
}
// y[t] = bf16(sum of the routed outputs in ascending expert id, then the shared output), fp32 sums
__global__ void moe_sum_k(const bf16 * eo, const int * idx, int K, const bf16 * so, int T, int D, bf16 * y)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * D) return;
    int t = i / D, d = i % D;
    int ord[8];
    for (int k = 0; k < K; k++) ord[k] = k;
    for (int a = 1; a < K; a++)
        for (int b = a; b > 0 && idx[t * K + ord[b]] < idx[t * K + ord[b - 1]]; b--) { int x = ord[b]; ord[b] = ord[b - 1]; ord[b - 1] = x; }
    float s = 0.f;
    for (int k = 0; k < K; k++) s += __bfloat162float(eo[((long)t * K + ord[k]) * D + d]);
    s += __bfloat162float(so[i]);
    y[i] = __float2bfloat16(s);
}
// TP: the local experts' part of moe_sum_k (ascending expert id, fp32) -> p [T][D]
__global__ void moe_part_k(const bf16 * eo, const int * idx, int K, int elo, int ehi, int T, int D, float * p)
{
    gd_wait();
    gd_launch();
    __shared__ int ord[8];
    int t = blockIdx.y;
    if (threadIdx.x == 0) {
        for (int k = 0; k < K; k++) ord[k] = k;
        for (int a = 1; a < K; a++)
            for (int b = a; b > 0 && idx[t * K + ord[b]] < idx[t * K + ord[b - 1]]; b--) { int x = ord[b]; ord[b] = ord[b - 1]; ord[b - 1] = x; }
    }
    __syncthreads();
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.f;
    for (int k = 0; k < K; k++) {
        int e = idx[t * K + ord[k]];
        if (e >= elo && e < ehi) s += __bfloat162float(eo[((long)t * K + ord[k]) * D + d]);
    }
    p[(long)t * D + d] = s;
}
// moe_part_k on the tensor-core experts' fp32 sums (each rounded to bf16 as eo is)
__global__ void moe_part32_k(const float * eo, const int * idx, int K, int elo, int ehi, int T, int D, float * p)
{
    gd_wait();
    gd_launch();
    __shared__ int ord[8];
    int t = blockIdx.y;
    if (threadIdx.x == 0) {
        for (int k = 0; k < K; k++) ord[k] = k;
        for (int a = 1; a < K; a++)
            for (int b = a; b > 0 && idx[t * K + ord[b]] < idx[t * K + ord[b - 1]]; b--) { int x = ord[b]; ord[b] = ord[b - 1]; ord[b - 1] = x; }
    }
    __syncthreads();
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.f;
    for (int k = 0; k < K; k++) {
        int e = idx[t * K + ord[k]];
        if (e >= elo && e < ehi) s += bfr(eo[((long)t * K + ord[k]) * D + d]);
    }
    p[(long)t * D + d] = s;
}
// TP hand-over without events (--tp-flag): each GPU pushes its part into the other GPU's receive buffer (tp_push_k), whose
// last block adds 1 to the other GPU's flag of the site over NVLink (release, system scope); the other GPU's stream waits
// in tp_wait_k until its flag passes its own count, then reads only local memory
// push for --tp-flag: this GPU's part(s) a [na] (and b [nb]) into the other GPU's receive buffers over NVLink, then the
// last block to finish (cnt: a counter in this GPU's memory, reset by that block) adds 1 to the other GPU's flag
__global__ void tp_push_k(const float * a, float * ra, long na, const float * b, float * rb, long nb, unsigned * peer_flag,
                          unsigned * cnt)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x, st = (long)gridDim.x * blockDim.x;
    for (long j = i; j < na / 4; j += st) ((float4 *)ra)[j] = ((const float4 *)a)[j];
    if (b)
        for (long j = i; j < nb / 4; j += st) ((float4 *)rb)[j] = ((const float4 *)b)[j];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned v = atomicAdd(cnt, 1u);
        if (v == gridDim.x - 1) {
            *cnt = 0u;
            __threadfence_system();
            asm volatile("red.release.sys.global.add.u32 [%0], 1;" ::"l"(peer_flag) : "memory");
        }
    }
}
__global__ void tp_signal_k(unsigned * peer_flag)
{
    gd_wait();
    gd_launch();
    if (threadIdx.x == 0) {
        __threadfence_system();
        asm volatile("red.release.sys.global.add.u32 [%0], 1;" ::"l"(peer_flag) : "memory");
    }
}
__global__ void tp_wait_k(const unsigned * flag, unsigned * cnt)
{
    gd_wait();
    gd_launch();
    unsigned c = *cnt + 1, v;
    do asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
    while ((int)(v - c) < 0);
    *cnt = c;
    __threadfence_system();
}
// each row's largest logit and its first index (+ vlo) over this GPU's vn vocabulary rows: grid rows, 1024 threads
// grid (rows, parts): part y scans values [y vn / parts, (y + 1) vn / parts) of the row and writes its largest value and
// first index (+ vlo) to mv / mi [row * parts + y]; row_max2_k takes the parts' largest, the first index of equal values
__global__ void row_max_k(const float * lg, int vn, int vlo, float * mv, int * mi)
{
    gd_wait();
    gd_launch();
    __shared__ float sv[32];
    __shared__ int si[32];
    const float * r = lg + (long)blockIdx.x * vn;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int i0 = (int)((long)blockIdx.y * vn / gridDim.y), i1 = (int)((long)(blockIdx.y + 1) * vn / gridDim.y);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        float v = r[i];
        if (v > bv) { bv = v; bi = i; }   // a thread's indices rise: the first of equal values stays
    }
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bv = lane < (int)(blockDim.x >> 5) ? sv[lane] : -INFINITY;
        bi = lane < (int)(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { mv[blockIdx.x * gridDim.y + blockIdx.y] = bv; mi[blockIdx.x * gridDim.y + blockIdx.y] = bi + vlo; }
    }
}
__global__ void row_max2_k(const float * pv, const int * pi, int parts, float * mv, int * mi)
{
    gd_wait();
    gd_launch();
    int lane = threadIdx.x;
    float bv = lane < parts ? pv[blockIdx.x * parts + lane] : -INFINITY;
    int bi = lane < parts ? pi[blockIdx.x * parts + lane] : 0x7fffffff;
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { mv[blockIdx.x] = bv; mi[blockIdx.x] = bi; }
}
// TP sums (the same on both GPUs: GPU 0's part first): attention y = bf16(a0 + a1); MoE y = bf16((p0 + p1) + bf16(s0 + s1))
__global__ void tp_sum_attn_k(const float * a0, const float * a1, long n, bf16 * y)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(a0[i] + a1[i]);
}
__global__ void tp_sum_moe_k(const float * p0, const float * p1, const float * s0, const float * s1, long n, bf16 * y)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16((p0[i] + p1[i]) + __bfloat162float(__float2bfloat16(s0[i] + s1[i])));
}
// DSpark: one row of a bf16 table [V][w] -> x [w] (the token tok[i])
__global__ void row_gather_k(const bf16 * tab, int w, const int * tok, int i, bf16 * x)
{
    gd_wait();
    gd_launch();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < w) x[j] = tab[(long)tok[i] * w + j];
}
// tok[i + 1] = argmax over the vocabulary of lg[i] + bias (the first index of the largest value): grid parts, block y
// scans [y V / parts, (y + 1) V / parts) and writes its largest value / first index to pv / pi [y]; argmax_join_k picks
__global__ void argmax_bias_k(const float * lg, const float * bias, int V, float * pv, int * pi, int i)
{
    gd_wait();
    gd_launch();
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float * r = lg + (long)i * V;
    const int v0 = (int)((long)blockIdx.x * V / gridDim.x), v1 = (int)((long)(blockIdx.x + 1) * V / gridDim.x);
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
        float x = r[v] + (bias ? bias[v] : 0.f);
        if (x > m) { m = x; mi = v; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, o);
        int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
    }
    int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { bv[w] = m; bi[w] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); k++)
            if (bv[k] > m || (bv[k] == m && bi[k] < mi)) { m = bv[k]; mi = bi[k]; }
        pv[blockIdx.x] = m; pi[blockIdx.x] = mi;
    }
}
__global__ void argmax_join_k(const float * pv, const int * pi, int parts, int * tok, int i)
{
    gd_wait();
    gd_launch();
    int lane = threadIdx.x;
    float m = -INFINITY;
    int mi = 0x7fffffff;
    for (int k = lane; k < parts; k += 32)
        if (pv[k] > m || (pv[k] == m && pi[k] < mi)) { m = pv[k]; mi = pi[k]; }
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, o);
        int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
    }
    if (lane == 0) tok[i + 1] = mi;
}
// engram hash ids on the device (the host's eng_hash_t::ids) for a one-sequence pass: one thread per row t; the tokens of
// positions pos - s from the pass (rows t - s >= 0) or h3 (the three tokens before row 0, oldest first); out [T][24]
struct eng_par_t
{
    long long mult[2][4], prime[2][3][8], off[2][24];
    int pad;
};
__global__ void eng_ids_k(const int * tok, const int * h3, const int * pos, int T, const int * tmap, eng_par_t P, int li, long long * out)
{
    gd_wait();
    gd_launch();
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    long long tk[4];
    bool blocked = false;
    for (int s = 0; s < 4; s++) {
        blocked = blocked || pos[t] < s;
        int v = t - s >= 0 ? tok[t - s] : h3[3 + t - s];
        tk[s] = blocked ? P.pad : tmap[v];
    }
    long long roll = tk[0] * P.mult[li][0];
    for (int i = 1; i < 4; i++) {
        roll ^= tk[i] * P.mult[li][i];
        for (int h = 0; h < 8; h++) {
            int c = (i - 1) * 8 + h;
            out[(long)t * 24 + c] = roll % P.prime[li][i - 1][h] + P.off[li][c];
        }
    }
}
// dst [i] = src [i], i < n (src may be the other GPU's memory)
__global__ void tok_from_k(const int * src, int n, int * dst)
{
    gd_wait();
    gd_launch();
    if ((int)threadIdx.x < n) dst[threadIdx.x] = src[threadIdx.x];
}
__global__ void scale_bf16_k(bf16 * x, long n, float s)
{
    gd_wait();
    gd_launch();
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16(__bfloat162float(x[i]) * s);
}
//------------------------------------------------------------
// experts on tensor cores (tcgen05.mma kind::mxf8f6f4 block_scale): e2m1 weights (TMA with 4-bit values unpacked to one
// byte in shared memory) times the pairs' e4m3 activations, ue8m0 scales of both in tensor memory. One block = one
// expert x 128 output rows (x one part of K); the pairs (row, slot) that chose the expert are the columns (up to TN).
// Unit check: tc_exp_test.cu.
//------------------------------------------------------------
namespace tcx
{
constexpr int TN = 8;          // columns (pairs) per block
constexpr int TL = 32;         // the same for passes of more pairs than experts (exp_tc_k's TC)
constexpr int KC = 128;        // K values per stage (one 128-byte swizzle row of unpacked fp4 / fp8)
constexpr int NST = 4;         // stages (two blocks per SM)
constexpr int ABYTES = 128 * KC;   // one weight tile in shared memory (unpacked: one byte per value)

__device__ __forceinline__ uint32_t sa(const void * p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n)); }
__device__ __forceinline__ void mb_expect(uint32_t a, int bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t ph)
{
    asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}" ::"r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap * m, int c0, int c1, int c2, uint32_t mb)
{
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 ::"r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(mb) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap * m, int c0, int c1, uint32_t mb)
{
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void * src, int bytes, uint32_t mb)
{
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
// shared memory matrix descriptors: K-major 128-byte swizzle (8 rows x 128 B atoms, 1024 B apart), and no swizzle for the
// 32 x 16-byte scale atoms
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a)
{
    return (uint64_t)((a & 0x3ffff) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint64_t desc_sf(uint32_t a, int lbo, int sbo)
{
    return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 46);
}
// instruction descriptor: kind::mxf8f6f4 block scaled, A e2m1, B e4m3, K-major both, ue8m0 scales, M 128, N TN;
// scale factor IDs (byte of the 32-bit scale word) of A and B
__device__ __forceinline__ uint32_t idesc(int sfa, int sfb, int n = TN)
{
    return ((uint32_t)sfb << 4) | (5u << 7) | (0u << 10) | ((uint32_t)(n >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) | ((uint32_t)sfa << 29);
}
__device__ __forceinline__ void mma(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t sfa, uint32_t sfb, int acc)
{
    if constexpr (qml_dk_has_tcgen05)   // tcgen05: the kind's (compute capability 10.x; sm_90 builds trap)
    {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n}"
                     ::"r"(d), "l"(a), "l"(b), "r"(id), "r"(sfa), "r"(sfb), "r"(acc) : "memory");
    }
    else
        __trap();
}
__device__ __forceinline__ void tcp(uint32_t taddr, uint64_t sdesc)
{
    if constexpr (qml_dk_has_tcgen05)   // tcgen05: the kind's (compute capability 10.x; sm_90 builds trap)
    {
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
    }
    else
        __trap();
}
__device__ __forceinline__ void commit(uint32_t mb)
{
    if constexpr (qml_dk_has_tcgen05)   // tcgen05: the kind's (compute capability 10.x; sm_90 builds trap)
    {
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mb) : "memory");
    }
    else
        __trap();
}
__device__ __forceinline__ void ld8(uint32_t taddr, float * v)
{
    if constexpr (qml_dk_has_tcgen05)   // tcgen05: the kind's (compute capability 10.x; sm_90 builds trap)
    {
        uint32_t r[8];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(taddr));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __uint_as_float(r[i]);
    }
    else
        __trap();
}
__device__ __forceinline__ uint8_t f_e8(float s) { return (uint8_t)((__float_as_uint(s) >> 23) & 0xff); }

// the experts chosen by the pairs (row, slot), in expert order: ue [u] local expert, np [u] pairs, pp [u * TN + j] pair
// one block of 256 threads; pairs whose expert is outside [elo, ehi) skipped
__global__ void exp_list_k(const int * idx, int npair, int elo, int ehi, int * ue, int * np, int * pp, int * nu)
{
    gd_wait();
    gd_launch();
    __shared__ int ix[TN * 8], cnt[512], rk[512];
    const int ne = ehi - elo;
    for (int p = threadIdx.x; p < npair; p += blockDim.x) ix[p] = idx[p] - elo;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < npair; p += blockDim.x)
        if (ix[p] >= 0 && ix[p] < ne) atomicAdd(&cnt[ix[p]], 1);
    __syncthreads();
    // rank of each chosen expert = chosen experts below it (expert order: deterministic): ballot counts per 32 experts,
    // then a prefix over the groups
    __shared__ int gc[16];
    for (int e0 = (threadIdx.x >> 5) * 32; e0 < ne; e0 += blockDim.x) {
        int e = e0 + (threadIdx.x & 31);
        unsigned m = __ballot_sync(0xffffffffu, e < ne && cnt[e] > 0);
        if (e < ne) rk[e] = __popc(m & ((1u << (threadIdx.x & 31)) - 1u));
        if ((threadIdx.x & 31) == 0) gc[e0 >> 5] = __popc(m);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        int r = rk[e];
        for (int gi = 0; gi < (e >> 5); gi++) r += gc[gi];
        rk[e] = r;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        if (!cnt[e]) continue;
        int r = rk[e], j = 0;
        ue[r] = e;
        np[r] = cnt[e];
        for (int p = 0; p < npair; p++) if (ix[p] == e) pp[r * TN + j++] = p;
    }
    if (threadIdx.x == blockDim.x - 1) *nu = ne ? rk[ne - 1] + (cnt[ne - 1] > 0) : 0;
}

// one weight matrix per block: UP 1: gate (w1, blockIdx.x < I / 128) or up (w3), K = D -> raw sums, fp32
// gu [pair][2 I] (gate then up); UP 0: down (w2), K = I -> out [pair][D] bf16.
// xq / xs: activations (UP: row t = pair / K of [T][D]; down: row = pair of [pairs][I]); scales in sf_at order.
// TC > TN (pair_chunks_k): pp the pairs in order, cb [u] the chunk's first; the activation rows and gu lie in that order
// (order_rows_k, swiglu_qw_k), the down sums by pair
struct tcarg_t
{
    const uint8_t * sbase;   // expert blocks (scales read from here)
    long estride, o_sa, o_sb;   // scales of matrix 0 / 1
    int D, I, K;
    long pst;   // elements of one K part's output (grid z = K parts; part z covers chunks [z nch / KS, (z + 1) nch / KS))
};
// B3: weights of the 3-bit store format; ma / mb are byte maps of the 3-bit matrices (tc_map3: 128 rows x 48 bytes, the
// stage's 128 values) the producer copies into the last 6 KB of the stage's A tile; 256 threads, warps 4..7 unpack it in
// place (thread r: row r; every row read before any is written) into the layout the fp4 tensor map writes (16-byte pieces
// of 8 code bytes and 8 zero bytes, 128-byte swizzle). Shared memory as the fp4 kernel's (3 blocks an SM; a separate raw
// buffer: 2). Plain loads by the unpacking threads instead: 27.7 against 12.5 ms with no load at all (gate / up, 512 rows,
// 100 experts)
__host__ __device__ constexpr int tc_threads(int b3, int tc = TN) { return b3 ? 256 : tc > TN ? 320 : 128; }   // tc > TN: six more warps for B's scale words
constexpr int RAWB = 128 * 48;   // one stage's raw 3-bit tile, at ABYTES - RAWB in the stage
__host__ __device__ constexpr int tc_sbs(int tc) { return (tc < 32 ? tc : 32) * 16; }   // bytes from one chunk's B scale atoms to the next
template <int UP, int B3 = 0, int TC = TN>
__global__ void __launch_bounds__(tc_threads(B3, TC)) exp_tc_k(const __grid_constant__ CUtensorMap ma, const __grid_constant__ CUtensorMap mb,
                                                   const __grid_constant__ CUtensorMap mx, tcarg_t g, const float * xs,
                                                   const int * ue, const int * np, const int * pp, const int * nu, void * out, const int * cb)
{
    if constexpr (qml_dk_has_tcgen05)   // tcgen05: the kind's (compute capability 10.x; sm_90 builds trap)
    {
        extern __shared__ __align__(1024) uint8_t sm[];
        gd_wait();
        gd_launch();
        const int KD = UP ? g.D : g.I, NR = UP ? g.I : g.D, nbk = KD / 32, nch = KD / KC;
        const int u = blockIdx.y;
        constexpr bool ORD = TC > TN;
        if (u >= *nu) return;
        const int mat = UP && (int)blockIdx.x >= NR / 128;
        const int e = ue[u], cnum = np[u], ob = ORD ? cb[u] : 0, n0 = (blockIdx.x - mat * (NR / 128)) * 128;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int c0 = blockIdx.z * nch / gridDim.z, c1 = (blockIdx.z + 1) * nch / gridDim.z;
        // stage s (1024-byte aligned): A (128 rows x 128 B, unpacked fp4) | B (8 rows x 128 B fp8), both 128-byte swizzle;
        // SFA [NST][512]; SFB: the scale atoms of every chunk of this K part, written once before the products, SBS bytes apart (atom i: row i, and
        // row 32 + i in its second word; a copy takes 512 bytes: the atoms past TC and the columns past the pairs hold any value,
        // their sums are not read); barriers full [NST], empty [NST], SFB ready, done; TMEM slot
        constexpr int STB = ABYTES + TC * 128, TMC = TC == 8 ? 32 : 2 * TC;   // TMC: tensor memory columns
        uint8_t * stg = sm;
        uint8_t * sfa = sm + NST * STB;
        uint8_t * sfb = sfa + NST * 512;
        constexpr int SBS = tc_sbs(TC);
        uint64_t * bar = (uint64_t *)(sfb + (nch + (int)gridDim.z - 1) / (int)gridDim.z * SBS + 512 - SBS);
        uint32_t * tslot = (uint32_t *)(bar + 2 * NST + 2);
        uint64_t * rbar = (uint64_t *)(tslot + 2);   // B3: raw tile of stage s copied
        int * pr = (int *)(rbar + NST);   // the chunk's pairs (pp's row), read once
        const uint32_t B_SFB = 2 * NST, B_DONE = 2 * NST + 1;
        if ((int)threadIdx.x < cnum) pr[threadIdx.x] = pp[ORD ? ob + threadIdx.x : u * TC + threadIdx.x];
        if (threadIdx.x == 0) {
            for (int s = 0; s < NST; s++) { mb_init(sa(&bar[s]), B3 ? 2 : 1); mb_init(sa(&bar[NST + s]), 1); }
            if (B3) for (int s = 0; s < NST; s++) mb_init(sa(&rbar[s]), 1);
            mb_init(sa(&bar[B_SFB]), !B3 && TC > TN ? 8 : 2);
            mb_init(sa(&bar[B_DONE]), 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        if (warp == 0) {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(sa(tslot)), "n"(TMC));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t tb = *tslot;
        // TMEM columns: acc [0, TC); the stage's scales past them: A at TC + 4 (i % 2), B at TC + 8 + 4 (i % 2)
        const uint8_t * eb = g.sbase + (long)e * g.estride;
        const int nbt = nbk >> 2;
        if (warp == 0) {
            if (lane == 0) {   // producer: weight tile, its scales, the pairs' activation rows
                int rows[TN];
                for (int j = 0; !ORD && j < cnum; j++) { int p = pr[j]; rows[j] = UP ? p / g.K : p; }
                for (int c = c0; c < c1; c++) {
                    int i = c - c0, s = i % NST;
                    if (i >= NST) mb_wait(sa(&bar[NST + s]), ((i / NST) - 1) & 1);
                    uint32_t fb = sa(&bar[s]);
                    uint8_t * st = stg + s * STB;
                    mb_expect(fb, (B3 ? 0 : ABYTES / 2) + 512 + (ORD ? TC : cnum) * 128);
                    if (B3) {
                        mb_expect(sa(&rbar[s]), RAWB);
                        tma3(sa(st + ABYTES - RAWB), mat ? &mb : &ma, c * 48, n0, e, sa(&rbar[s]));
                    } else
                        tma3(sa(st), mat ? &mb : &ma, c * KC, n0, e, fb);
                    bulk(sa(sfa + s * 512), eb + (mat ? g.o_sb : g.o_sa) + (((long)(n0 >> 7) * nbt + c) << 9), 512, fb);
                    if (ORD) tma2(sa(st + ABYTES), &mx, c * KC, ob, fb);   // rows past the chunk's: the next one's, not read
                    else for (int j = 0; j < cnum; j++) tma2(sa(st + ABYTES + j * 128), &mx, c * KC, rows[j], fb);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {   // MMA issuer
                mb_wait(sa(&bar[B_SFB]), 0);
                for (int c = c0; c < c1; c++) {
                    int i = c - c0, s = i % NST;
                    mb_wait(sa(&bar[s]), (i / NST) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    uint8_t * st = stg + s * STB;
                    uint32_t ta = tb + TC + (i & 1) * 4, tsb = tb + TC + 8 + (i & 1) * 4;
                    tcp(ta, desc_sf(sa(sfa + s * 512), 128, 128));
                    tcp(tsb, desc_sf(sa(sfb + i * SBS), 128, 128));
                    uint64_t da = desc_sw128(sa(st)), dbb = desc_sw128(sa(st + ABYTES));
#pragma unroll
                    for (int k = 0; k < 4; k++) mma(tb, da + 2 * k, dbb + 2 * k, idesc(k, k, TC), ta, tsb, i | k);
                    commit(sa(&bar[NST + s]));
                }
                commit(sa(&bar[B_DONE]));
            }
        } else if (warp < 4 || (!B3 && TC > TN)) {   // the B scale words of every chunk (K blocks 4 c .. 4 c + 3 of pair row r), SU loads issued together
            constexpr int SU = 8, NS = (tc_threads(B3, TC) - 64) - (B3 ? 128 : 0);
            const int i = threadIdx.x - 64;
            for (int w0 = i; w0 < (c1 - c0) * TC; w0 += SU * NS) {
                float4 v[SU];
#pragma unroll
                for (int y = 0; y < SU; y++) {
                    const int w = w0 + y * NS, c = w / TC, r = w % TC;
                    v[y] = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (w < (c1 - c0) * TC && r < cnum) {
                        const int p = ORD ? 0 : pr[r], row = ORD ? ob + r : UP ? p / g.K : p;
                        v[y] = *(const float4 *)(xs + (long)row * nbk + (c0 + c) * 4);
                    }
                }
#pragma unroll
                for (int y = 0; y < SU; y++) {
                    const int w = w0 + y * NS;
                    const int c = w / TC, r = w % TC;
                    if (w < (c1 - c0) * TC && r < cnum)
                        ((uint32_t *)(sfb + c * SBS))[4 * (r & 31) + (r >> 5)] =
                            (uint32_t)f_e8(v[y].x) | (uint32_t)f_e8(v[y].y) << 8 | (uint32_t)f_e8(v[y].z) << 16 | (uint32_t)f_e8(v[y].w) << 24;
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(&bar[B_SFB])) : "memory");
        } else if (B3) {   // warps 4..7: the 3-bit tiles, from the raw buffer (its copy came after the stage's MMAs were done)
            const int r = threadIdx.x - 128;
            for (int c = c0; c < c1; c++) {
                const int it = c - c0, s = it % NST;
                mb_wait(sa(&rbar[s]), (it / NST) & 1);
                const uint4 * src = (const uint4 *)(stg + s * STB + ABYTES - RAWB + r * 48);
                const uint4 q0 = src[0], q1 = src[1], q2 = src[2];
                asm volatile("bar.sync 1, 128;" ::: "memory");   // every raw row read: the tile is written over it
                const uint32_t v[12] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w};
                uint8_t * row = stg + s * STB + r * 128;
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const uint32_t sg = v[3 * b], m0 = v[3 * b + 1], m1 = v[3 * b + 2];
                    *(uint4 *)(row + (((2 * b) ^ (r & 7)) << 4)) = make_uint4(w3_word(m0, sg), w3_word(m0 >> 16, sg >> 8), 0u, 0u);
                    *(uint4 *)(row + (((2 * b + 1) ^ (r & 7)) << 4)) = make_uint4(w3_word(m1, sg >> 16), w3_word(m1 >> 16, sg >> 24), 0u, 0u);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("bar.sync 1, 128;" ::: "memory");
                if (r == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(&bar[s])) : "memory");
            }
        }
        __syncwarp();
        mb_wait(sa(&bar[B_DONE]), 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (warp < 4) {   // TMEM lanes 32 w .. 32 w + 31: the tile's rows
            float a0[8];
            int m = n0 + warp * 32 + lane;
            for (int j = 0; j < cnum; j++) {
                if (j % 8 == 0) ld8(tb + ((uint32_t)(warp * 32) << 16) + j, a0);
                int p = ORD && UP ? ob + j : pr[j];
                if (UP) ((float *)out)[blockIdx.z * g.pst + (long)p * 2 * g.I + mat * g.I + m] = a0[j % 8];
                else ((float *)out)[blockIdx.z * g.pst + (long)p * g.D + m] = a0[j % 8];
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb), "n"(TMC));
    }
    else
        __trap();
}
inline int tc_smem(int KD, int b3 = 0, int tc = TN, int ks = 1) { return NST * (ABYTES + tc * 128 + 512) + (KD / KC + ks - 1) / ks * tc_sbs(tc) + 512 - tc_sbs(tc) + (2 * NST + 2) * 8 + 16 + NST * 8 + tc * 4; }

//------------------------------------------------------------
// lin_mma_k's linear for passes of many rows: one block = 128 output features x 128 rows (tcgen05.mma kind::mxf8f6f4
// block_scale, e4m3 x e4m3), so the weights are read once per 128 rows (lin_mma_k: per 8). mw: the weights row major (K bytes a
// row), mx: the activation rows; box {128, 128} both. x0: first activation column of this block's group. Weight scales Ws
// [N / 32][K / 32] (ue8m0 bytes), row scales xs (powers of two). Warp 0 copies, warp 1 issues the products, warps 2.. write the
// scales of every chunk into shared memory first. nst stages (LT_ST bytes each)
//------------------------------------------------------------
constexpr int LT_M = 128, LT_ST = 2 * LT_M * KC, LT_WARPS = 10;
inline int lt_smem(int K, int nst) { return nst * LT_ST + K / KC * 1024 + (2 * nst + 2) * 8 + 16; }
__global__ void __launch_bounds__(LT_WARPS * 32) lin_tc_k(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx, const uint8_t * Ws,
                                                        const float * xs, int ldxs, int T, int K, int gn, int nst, bf16 * yb, float * yf, int ldy)
{
    if constexpr (qml_dk_has_tcgen05)   // tcgen05: the kind's (compute capability 10.x; sm_90 builds trap)
    {
        extern __shared__ __align__(1024) uint8_t sm[];
        gd_wait();
        gd_launch();
        const int nch = K / KC, nb = K / 32, n0 = blockIdx.x * LT_M, t0 = blockIdx.y * LT_M, x0 = gn > 0 ? n0 / gn * K : 0;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        // stage: A (128 weight rows x 128 B) | B (128 activation rows x 128 B), 128-byte swizzle; the scale atoms of every chunk:
        // sfa [nch][512], sfb [nch][512] (word r of atom i: row 32 r + i, a byte per K block of 32)
        uint8_t * sfa = sm + nst * LT_ST, * sfb = sfa + nch * 512;
        uint64_t * bar = (uint64_t *)(sfb + nch * 512);   // full [nst], empty [nst], scales ready, done
        uint32_t * tslot = (uint32_t *)(bar + 2 * nst + 2);
        const int B_SF = 2 * nst, B_DONE = 2 * nst + 1;
        if (threadIdx.x == 0) {
            for (int s = 0; s < 2 * nst; s++) mb_init(sa(&bar[s]), 1);
            mb_init(sa(&bar[B_SF]), LT_WARPS - 2);
            mb_init(sa(&bar[B_DONE]), 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        if (warp == 0) {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" ::"r"(sa(tslot)));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t tb = *tslot;   // columns: sums 0 .. 127, the stage's scales at 128 + 4 (i % 2) (A) and 136 + 4 (i % 2) (B)
        if (warp == 0) {
            if (lane == 0)
                for (int c = 0, s = 0, ph = 1; c < nch; c++) {   // ph: the parity of stage s's empty barrier to wait for
                    if (c >= nst) mb_wait(sa(&bar[nst + s]), ph);
                    const uint32_t fb = sa(&bar[s]);
                    mb_expect(fb, LT_ST);
                    tma2(sa(sm + s * LT_ST), &mw, c * KC, n0, fb);
                    tma2(sa(sm + s * LT_ST + LT_M * KC), &mx, x0 + c * KC, t0, fb);
                    if (++s == nst) s = 0, ph ^= 1;
                }
        } else if (warp == 1) {
            if (lane == 0) {
                mb_wait(sa(&bar[B_SF]), 0);
                for (int c = 0, s = 0, ph = 0; c < nch; c++) {
                    mb_wait(sa(&bar[s]), ph);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    const uint32_t ta = tb + 128 + (c & 1) * 4, tsb = tb + 136 + (c & 1) * 4;
                    tcp(ta, desc_sf(sa(sfa + c * 512), 128, 128));
                    tcp(tsb, desc_sf(sa(sfb + c * 512), 128, 128));
                    const uint64_t da = desc_sw128(sa(sm + s * LT_ST)), dbb = desc_sw128(sa(sm + s * LT_ST + LT_M * KC));
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        mma(tb, da + 2 * k, dbb + 2 * k, (idesc(k, k) & ~((7u << 7) | (63u << 17))) | ((uint32_t)(LT_M >> 3) << 17), ta, tsb, c | k);
                    commit(sa(&bar[nst + s]));
                    if (++s == nst) s = 0, ph ^= 1;
                }
                commit(sa(&bar[B_DONE]));
            }
        } else {
            // weights: 4 words a chunk, each lane its atom
            for (int c = warp - 2; c < nch; c += LT_WARPS - 2) {
                uint4 v;
                const uint32_t * w = (const uint32_t *)(Ws + (long)(n0 / 32) * nb + c * 4);
                v.x = w[0], v.y = w[nb / 4], v.z = w[2 * (nb / 4)], v.w = w[3 * (nb / 4)];
                *(uint4 *)(sfa + c * 512 + lane * 16) = v;
            }
            // rows: word (row, chunk) from 4 powers of two; U loads issued before their stores
            constexpr int U = 8, NT = (LT_WARPS - 2) * 32;
            const int i0 = threadIdx.x - 64;
            for (int i = i0; i < nch * LT_M; i += U * NT) {
                float4 v[U];
#pragma unroll
                for (int u = 0; u < U; u++) {
                    const int j = i + u * NT, r = t0 + (j & (LT_M - 1)), c = j / LT_M;
                    v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (j < nch * LT_M && r < T) v[u] = *(const float4 *)(xs + (long)r * ldxs + x0 / 32 + c * 4);
                }
#pragma unroll
                for (int u = 0; u < U; u++) {
                    const int j = i + u * NT, r = j & (LT_M - 1), c = j / LT_M;
                    if (j < nch * LT_M)
                        ((uint32_t *)(sfb + c * 512))[(r & 31) * 4 + (r >> 5)] =
                            (uint32_t)f_e8(v[u].x) | (uint32_t)f_e8(v[u].y) << 8 | (uint32_t)f_e8(v[u].z) << 16 | (uint32_t)f_e8(v[u].w) << 24;
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(&bar[B_SF])) : "memory");
        }
        __syncwarp();
        mb_wait(sa(&bar[B_DONE]), 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (warp < 4) {   // lanes 32 w .. 32 w + 31: the features, columns: the rows
            const int n = n0 + warp * 32 + lane;
#pragma unroll 1
            for (int c = 0; c < LT_M && t0 + c < T; c += 8) {
                float v[8];
                ld8(tb + ((uint32_t)(warp * 32) << 16) + c, v);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int t = t0 + c + j;
                    if (t >= T) continue;
                    if (yb) yb[(long)t * ldy + n] = __float2bfloat16(v[j]);
                    else yf[(long)t * ldy + n] = v[j];
                }
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" ::"r"(tb));
    }
    else
        __trap();
}

// SwiGLU of the raw gate / up sums (bf16 rounding, clamps, route weight) -> bf16 act values -> fp8 with a power-of-two
// scale per 32 (as act_qw_k on the act): one warp per 32-value block, one lane per value; act (bf16) optional; ord: gu's rows are the
// pairs in that order (else nullptr: by pair)
__global__ void swiglu_qw_k(const float * gu, int KS, long pst, int I, int npair, const float * wt, float limit, uint8_t * q, float * s, bf16 * act, const int * ord)
{
    gd_wait();
    gd_launch();
    int nb = I / 32;
    long i = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (i >= (long)npair * nb) return;
    int p = i / nb, b = i % nb, n = b * 32 + lane;
    float ga = 0.f, ua = 0.f;
    for (int z = 0; z < KS; z++) { ga += gu[z * pst + (long)p * 2 * I + n]; ua += gu[z * pst + (long)p * 2 * I + I + n]; }
    float gf = bfr(ga), uf = bfr(ua);
    if (limit > 0.f) { uf = fminf(fmaxf(uf, -limit), limit); gf = fminf(gf, limit); }
    float y = gf / (1.f + expf(-gf)) * uf;
    if (wt) y *= wt[ord ? ord[p] : p];
    float v = bfr(y), amax = fabsf(v);
    if (act) act[(long)p * I + n] = __float2bfloat16(y);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float sc = round_scale(fmaxf(amax, 1e-4f), 1.f / 448.f);
    q[(long)p * I + n] = f_fp8(fminf(fmaxf(v / sc, -448.f), 448.f));
    if (lane == 0) s[i] = sc;
}
}   // namespace tcx

} // namespace ds41
