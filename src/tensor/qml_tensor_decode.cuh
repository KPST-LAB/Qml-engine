// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_decode.cuh — GGUF block formats decoded on the GPU, value by value (value_at) or 32 at a time
// (decode32), for the kernels that read quantized weights (qml_tensor_dequant.cu, qml_tensor_moe_small.cu). The block layouts
// are the GGUF ones (QK_K = 256 super-blocks for the K types); each value is computed in fp32 in the order the reference
// CPU code uses, without contraction (__fmul_rn / __fsub_rn); they are compared with ggml's CPU
// conversion.
#ifndef QML_TENSOR_DECODE_CUH
#define QML_TENSOR_DECODE_CUH

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace
{
constexpr uint32_t QK_K = 256;

//------------------------------------------------------------
//Func : h2f
//  in: p — little-endian f16 at a byte address
// out: its value
//------------------------------------------------------------
__device__ __forceinline__ float h2f(const uint8_t * p)
{
    __half_raw r;
    r.x = QML_CAST(unsigned short, p[0] | (p[1] << 8));
    return __half2float(__half(r));
}

//------------------------------------------------------------
//Func : e8m0_half
//half the E8M0 scale of an MXFP4 block: 2^(x - 128), as ggml_e8m0_to_fp32_half (denormal for x < 2)
//  in: x
// out: value
//------------------------------------------------------------
__device__ __forceinline__ float e8m0_half(uint8_t x)
{
    const uint32_t bits = x < 2 ? 0x00200000u << x : QML_CAST(uint32_t, x - 1) << 23;
    return __uint_as_float(bits);
}

//------------------------------------------------------------
//Func : e8m0_full
//the E8M0 scale of an MXFP8 block: 2^(x - 127) (denormal for x = 0)
//  in: x
// out: value
//------------------------------------------------------------
__device__ __forceinline__ float e8m0_full(uint8_t x)
{
    return __uint_as_float(x ? QML_CAST(uint32_t, x) << 23 : 0x00400000u);
}

//------------------------------------------------------------
//Func : e4m3_half
//half the E4M3 (fn) scale of an NVFP4 half block (the sign bit ignored: the scales are positive), exact in fp32: as fp4_value's
//doubled values take half the scale
//  in: x
// out: value
//------------------------------------------------------------
__device__ __forceinline__ float e4m3_half(uint8_t x)
{
    const uint32_t e = (x >> 3) & 15u, m = x & 7u;
    return e ? __uint_as_float(((e + 119u) << 23) | (m << 20)) : __fmul_rn(QML_CAST(float, m), 0.0009765625f);
}

//------------------------------------------------------------
//Func : fp4_value
//  in: c — 4-bit E2M1 code
// out: its value times 2 (the kvalues_fp4 table { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, ... -12 }: the block scale is halved to
//      match), computed: a table indexed per value goes to local memory (MXFP4 conversion 20 times slower)
//------------------------------------------------------------
__device__ __forceinline__ int fp4_value(uint32_t c)
{
    const int m = QML_CAST(int, c & 7), e = m >> 1;
    const int a = e ? (2 + (m & 1)) << (e - 1) : m;
    return (c & 8) ? -a : a;
}

//------------------------------------------------------------
//Func : e2m1x4
//four E2M1 codes (the low nibble of each byte of v) to their doubled values as int8 bytes, as fp4_value: the magnitudes
//{ 0, 1, 2, 3, 4, 6, 8, 12 } picked by one byte permute (index = code & 7, packed to the selector's nibbles), the bytes
//with the sign bit negated (two's complement per byte)
//  in: v
// out: four int8 values (byte i from byte i of v)
//------------------------------------------------------------
__device__ __forceinline__ uint32_t e2m1x4(uint32_t v)
{
    const uint32_t sel = (v & 0x7u) | ((v >> 4) & 0x70u) | ((v >> 8) & 0x700u) | ((v >> 12) & 0x7000u);
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = ((v >> 3) & 0x01010101u) * 0xFFu;            // 0xFF in the negative bytes
    return __vadd4(mag ^ neg, neg & 0x01010101u);
}

//------------------------------------------------------------
//Func : e2m1x8
//the 8 E2M1 codes of a word (both nibbles of its 4 bytes) as doubled int8 values, 8 at a time: each nibble's low 3 bits pick
//the magnitude from the positive and from the negative table (two byte permutes per half word), its sign bit picks between
//them (a third), and two permutes part the low nibbles from the high ones (the same values as e2m1x4s of v and of v >> 4,
//in 13 operations instead of 23)
//  in: v — 8 E2M1 codes; lo (out) — the low nibbles' values (bytes 0..3 in order); hi (out) — the high nibbles'
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void e2m1x8(uint32_t v, uint32_t & lo, uint32_t & hi)
{
    const uint32_t s = 0x32103210u | ((v & 0x88888888u) >> 1);         // nibble n: byte n of the positive or the negative pick
    const uint32_t a = __byte_perm(__byte_perm(0x03020100u, 0x0C080604u, v), __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, v), s);
    const uint32_t b = __byte_perm(__byte_perm(0x03020100u, 0x0C080604u, v >> 16), __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, v >> 16), s >> 16);
    lo = __byte_perm(a, b, 0x6420u), hi = __byte_perm(a, b, 0x7531u);   // a, b: the nibbles of bytes 0, 1 and of 2, 3 in order
}

//------------------------------------------------------------
//Func : e2m1x4s
//e2m1x4 by two byte permutes: the code's low 3 bits pick the magnitude from the positive and from the negative table, its sign
//bit (bit 3 of each byte, the other bits of v ignored: v may hold the high nibbles too) chooses between them (the same values)
//  in: v — E2M1 codes in bits 0..3 of each byte
// out: four int8 values
//------------------------------------------------------------
__device__ __forceinline__ uint32_t e2m1x4s(uint32_t v)
{
    const uint32_t x = v & 0x07070707u, y = x | (x >> 4);
    const uint32_t sel = (y & 0xFFu) | ((y >> 8) & 0xFF00u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);   // 0, -1, -2, -3, -4, -6, -8, -12
    const uint32_t m = ((v >> 3) & 0x01010101u) * 0xFFu;               // 0xFF in the bytes whose bit 3 is set
    return (pos & ~m) | (neg & m);
}

//------------------------------------------------------------
//Func : scale_min_k4
//the 6-bit scale and min of sub-block j (0 .. 7) packed in 12 bytes (Q4_K, Q5_K)
//  in: j; q — the 12 bytes; d, m (out)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m)
{
    if (j < 4)
    {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    }
    else
    {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

//------------------------------------------------------------
//Func : q3k_scale
//the 6-bit scale (biased by 32) of sub-block is (0 .. 15) of a Q3_K block, from its 12 packed bytes
//  in: s — 12 bytes; is
// out: scale - 32
//------------------------------------------------------------
__device__ __forceinline__ int q3k_scale(const uint8_t * s, int is)
{
    const int lo = is < 8 ? (s[is & 7] & 0xF) : (s[is & 7] >> 4);
    const int hi = (s[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

//------------------------------------------------------------
//Func : iq4nl_level
//IQ4_NL / IQ4_XS level of a 4-bit index (ggml-common.h kvalues_iq4nl)
//  in: q — 0..15
// out: the level
//------------------------------------------------------------
__device__ __forceinline__ int iq4nl_level(uint32_t q)
{
    constexpr int8_t k[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return k[q & 15];
}

//------------------------------------------------------------
//Func : value_at
//element p of row-block blk of a type (fp32, the reference order)
//  in: T — QML_TENSOR_T_*; blk — the block's bytes; p — element within the block
// out: value
//------------------------------------------------------------
template <int T> __device__ __forceinline__ float value_at(const uint8_t * blk, uint32_t p)
{
    switch (T)
    {
    case QML_TENSOR_T_F32:
        return *QML_PTR_CAST(const float *, blk);
    case QML_TENSOR_T_F16:
        return h2f(blk);
    case QML_TENSOR_T_BF16:
    {
        __nv_bfloat16_raw r;
        r.x = QML_CAST(unsigned short, blk[0] | (blk[1] << 8));
        return __bfloat162float(__nv_bfloat16(r));
    }
    case QML_TENSOR_T_Q4_0:   // { f16 d; u8 qs[16] }: 32 values
    {
        const uint8_t b = blk[2 + (p & 15)];
        const int q = (p < 16 ? (b & 0xF) : (b >> 4)) - 8;
        return __fmul_rn(QML_CAST(float, q), h2f(blk));
    }
    case QML_TENSOR_T_Q8_0:   // { f16 d; i8 qs[32] }
        return __fmul_rn(QML_CAST(float, QML_CAST(int8_t, blk[2 + p])), h2f(blk));
    case QML_TENSOR_T_IQ4_NL: // { f16 d; u8 qs[16] }: 32 values, Q4_0's order, levels for codes
    {
        const uint8_t b = blk[2 + (p & 15)];
        return __fmul_rn(QML_CAST(float, iq4nl_level(p < 16 ? (b & 0xF) : (b >> 4))), h2f(blk));
    }
    case QML_TENSOR_T_MXFP4:  // { u8 e (E8M0); u8 qs[16] }: 32 values, low nibbles first
    {
        const uint8_t b = blk[1 + (p & 15)];
        return __fmul_rn(QML_CAST(float, fp4_value(p < 16 ? (b & 0xF) : (b >> 4))), e8m0_half(blk[0]));
    }
    case QML_TENSOR_T_NVFP4:  // { u8 s0, s1 (E4M3 scales of values 0..15 and 16..31); u8 qs[16] }: low nibbles first
    {
        const uint8_t b = blk[2 + (p & 15)];
        return __fmul_rn(QML_CAST(float, fp4_value(p < 16 ? (b & 0xF) : (b >> 4))), e4m3_half(blk[p < 16 ? 0 : 1]));
    }
    case QML_TENSOR_T_Q3_K:   // { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }
    {
        const uint32_t n = p / 128, j = (p % 128) / 32, s = (p % 32) / 16, l = p % 16;
        const uint8_t * hm = blk, * qs = blk + 32, * sc = blk + 96;
        const float dl = __fmul_rn(h2f(blk + 108), QML_CAST(float, q3k_scale(sc, QML_CAST(int, n * 8 + j * 2 + s))));
        const uint32_t i = s * 16 + l;
        const int q = QML_CAST(int, (qs[n * 32 + i] >> (2 * j)) & 3) - ((hm[i] & (1u << (n * 4 + j))) ? 0 : 4);
        return __fmul_rn(dl, QML_CAST(float, q));
    }
    case QML_TENSOR_T_Q4_K:   // { f16 d; f16 dmin; u8 scales[12]; u8 qs[128] }
    {
        const uint32_t j = p / 64, hi = (p % 64) / 32, l = p % 32;
        uint8_t sc, m;
        scale_min_k4(QML_CAST(int, 2 * j + hi), blk + 4, sc, m);
        const uint8_t b = blk[16 + j * 32 + l];
        const float d1 = __fmul_rn(h2f(blk), QML_CAST(float, sc)), m1 = __fmul_rn(h2f(blk + 2), QML_CAST(float, m));
        return __fsub_rn(__fmul_rn(d1, QML_CAST(float, hi ? (b >> 4) : (b & 0xF))), m1);
    }
    case QML_TENSOR_T_Q5_K:   // { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }
    {
        const uint32_t j = p / 64, hi = (p % 64) / 32, l = p % 32;
        uint8_t sc, m;
        scale_min_k4(QML_CAST(int, 2 * j + hi), blk + 4, sc, m);
        const uint8_t b = blk[48 + j * 32 + l], h = blk[16 + l];
        const int q = (hi ? (b >> 4) : (b & 0xF)) + ((h & (1u << (2 * j + hi))) ? 16 : 0);
        const float d1 = __fmul_rn(h2f(blk), QML_CAST(float, sc)), m1 = __fmul_rn(h2f(blk + 2), QML_CAST(float, m));
        return __fsub_rn(__fmul_rn(d1, QML_CAST(float, q)), m1);
    }
    case QML_TENSOR_T_Q6_K:   // { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }
    {
        const uint32_t n = p / 128, r = p % 128, g = r / 32, l = r % 32;
        const uint8_t * ql = blk + n * 64, * qh = blk + 128 + n * 32;
        const int8_t * sc = QML_PTR_CAST(const int8_t *, blk + 192) + n * 8;
        const uint8_t lo = (g & 1) ? ql[l + 32] : ql[l];
        const int q = QML_CAST(int, ((g < 2) ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
        const float ds = __fmul_rn(h2f(blk + 208), QML_CAST(float, sc[l / 16 + 2 * g]));
        return __fmul_rn(ds, QML_CAST(float, q));
    }
    default:
        return 0.0f;
    }
}

//------------------------------------------------------------
//Type : fmt — block bytes and values of a type (compile time)
//------------------------------------------------------------
template <int T> struct fmt;
template <> struct fmt<QML_TENSOR_T_F32> { static constexpr uint32_t bb = 4, bv = 1; };
template <> struct fmt<QML_TENSOR_T_F16> { static constexpr uint32_t bb = 2, bv = 1; };
template <> struct fmt<QML_TENSOR_T_BF16> { static constexpr uint32_t bb = 2, bv = 1; };
template <> struct fmt<QML_TENSOR_T_Q4_0> { static constexpr uint32_t bb = 18, bv = 32; };
template <> struct fmt<QML_TENSOR_T_Q8_0> { static constexpr uint32_t bb = 34, bv = 32; };
template <> struct fmt<QML_TENSOR_T_MXFP4> { static constexpr uint32_t bb = 17, bv = 32; };
template <> struct fmt<QML_TENSOR_T_NVFP4> { static constexpr uint32_t bb = 18, bv = 32; };
template <> struct fmt<QML_TENSOR_T_Q3_K> { static constexpr uint32_t bb = 110, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_Q4_K> { static constexpr uint32_t bb = 144, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_Q5_K> { static constexpr uint32_t bb = 176, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_Q6_K> { static constexpr uint32_t bb = 210, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_Q3_KR> { static constexpr uint32_t bb = 20, bv = 32; };
template <> struct fmt<QML_TENSOR_T_IQ2_XXS> { static constexpr uint32_t bb = 66, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_IQ3_XXS> { static constexpr uint32_t bb = 98, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_IQ3_S> { static constexpr uint32_t bb = 110, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_IQ4_XS> { static constexpr uint32_t bb = 136, bv = QK_K; };
template <> struct fmt<QML_TENSOR_T_IQ4_NL> { static constexpr uint32_t bb = 18, bv = 32; };


//------------------------------------------------------------
//Func : decode32
//32 consecutive values of a block starting at p0 (a multiple of 32): the scales they share decoded once
//  in: T; blk; p0; v (out)
// out: none
//------------------------------------------------------------
template <int T> __device__ __forceinline__ void decode32(const uint8_t * blk, uint32_t p0, float * v)
{
    if constexpr (T == QML_TENSOR_T_Q3_K)
    {
        const uint32_t n = p0 / 128, j = (p0 % 128) / 32, is = n * 8 + j * 2, bit = 1u << (n * 4 + j);
        const float d = h2f(blk + 108);
        const float dl0 = __fmul_rn(d, QML_CAST(float, q3k_scale(blk + 96, QML_CAST(int, is)))), dl1 = __fmul_rn(d, QML_CAST(float, q3k_scale(blk + 96, QML_CAST(int, is) + 1)));
        const uint8_t * qs = blk + 32 + n * 32;
#pragma unroll
        for (int i = 0; i < 32; i++)
        {
            const int q = QML_CAST(int, (qs[i] >> (2 * j)) & 3) - ((blk[i] & bit) ? 0 : 4);
            v[i] = __fmul_rn(i < 16 ? dl0 : dl1, QML_CAST(float, q));
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
    {
        const uint32_t j = p0 / 64, hi = (p0 % 64) / 32;
        uint8_t sc, m;
        scale_min_k4(QML_CAST(int, 2 * j + hi), blk + 4, sc, m);
        const float d1 = __fmul_rn(h2f(blk), QML_CAST(float, sc)), m1 = __fmul_rn(h2f(blk + 2), QML_CAST(float, m));
        const uint8_t * qs = blk + (T == QML_TENSOR_T_Q4_K ? 16 : 48) + j * 32;
#pragma unroll
        for (int i = 0; i < 32; i++)
        {
            int q = hi ? (qs[i] >> 4) : (qs[i] & 0xF);
            if (T == QML_TENSOR_T_Q5_K)
                q += (blk[16 + i] & (1u << (2 * j + hi))) ? 16 : 0;
            v[i] = __fsub_rn(__fmul_rn(d1, QML_CAST(float, q)), m1);
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q6_K)
    {
        const uint32_t n = p0 / 128, g = (p0 % 128) / 32;
        const uint8_t * ql = blk + n * 64 + ((g & 1) ? 32 : 0), * qh = blk + 128 + n * 32;
        const int8_t * sc = QML_PTR_CAST(const int8_t *, blk + 192) + n * 8 + 2 * g;
        const float d = h2f(blk + 208), ds0 = __fmul_rn(d, QML_CAST(float, sc[0])), ds1 = __fmul_rn(d, QML_CAST(float, sc[1]));
#pragma unroll
        for (int i = 0; i < 32; i++)
        {
            const int q = QML_CAST(int, ((g < 2) ? (ql[i] & 0xF) : (ql[i] >> 4)) | (((qh[i] >> (2 * g)) & 3) << 4)) - 32;
            v[i] = __fmul_rn(i < 16 ? ds0 : ds1, QML_CAST(float, q));
        }
    }
    else if constexpr (T == QML_TENSOR_T_MXFP4)
    {
        const float d = e8m0_half(blk[0]);
#pragma unroll
        for (int i = 0; i < 32; i++)
            v[i] = __fmul_rn(QML_CAST(float, fp4_value(i < 16 ? (blk[1 + i] & 0xF) : (blk[1 + i - 16] >> 4))), d);
    }
    else if constexpr (T == QML_TENSOR_T_NVFP4)
    {
        const float d0 = e4m3_half(blk[0]), d1 = e4m3_half(blk[1]);
#pragma unroll
        for (int i = 0; i < 32; i++)
            v[i] = __fmul_rn(QML_CAST(float, fp4_value(i < 16 ? (blk[2 + i] & 0xF) : (blk[2 + i - 16] >> 4))), i < 16 ? d0 : d1);
    }

    else if constexpr (T == QML_TENSOR_T_IQ4_NL)
    {
        const float d = h2f(blk);
#pragma unroll
        for (int i = 0; i < 32; i++)
            v[i] = __fmul_rn(QML_CAST(float, iq4nl_level(i < 16 ? (blk[2 + i] & 0xF) : (blk[2 + i - 16] >> 4))), d);
    }
    else if constexpr (T == QML_TENSOR_T_Q8_0 || T == QML_TENSOR_T_Q4_0)
    {
        const float d = h2f(blk);
#pragma unroll
        for (int i = 0; i < 32; i++)
            v[i] = T == QML_TENSOR_T_Q8_0 ? __fmul_rn(QML_CAST(float, QML_CAST(int8_t, blk[2 + i])), d)
                                      : __fmul_rn(QML_CAST(float, (i < 16 ? (blk[2 + i] & 0xF) : (blk[2 + i - 16] >> 4)) - 8), d);
    }
    else
    {
#pragma unroll
        for (int i = 0; i < 32; i++)
            v[i] = value_at<T>(blk + i * fmt<T>::bb, 0);
    }
}
//------------------------------------------------------------
//Func : ldx
//  in: G — true: a read-only global load (__ldg), false: a plain load (shared memory); p
// out: the value
//------------------------------------------------------------
template <bool G, class X> __device__ __forceinline__ X ldx(const X * p)
{
    if constexpr (G)
        return __ldg(p);
    else
        return *p;
}

//------------------------------------------------------------
//Func : ld8x2 / ld8x4
//8 consecutive bytes as 2-byte loads (address even) / 4-byte loads (address a multiple of 4)
//  in: p; b (out)
// out: none
//------------------------------------------------------------
template <bool G = true> __device__ __forceinline__ void ld8x2(const uint8_t * p, uint8_t * b)
{
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const uint32_t w = ldx<G>(QML_PTR_CAST(const unsigned short *, p) + i);
        b[2 * i] = QML_CAST(uint8_t, w), b[2 * i + 1] = QML_CAST(uint8_t, w >> 8);
    }
}
template <bool G = true> __device__ __forceinline__ void ld8x4(const uint8_t * p, uint8_t * b)
{
#pragma unroll
    for (int i = 0; i < 2; i++)
    {
        const uint32_t w = ldx<G>(QML_PTR_CAST(const unsigned int *, p) + i);
        b[4 * i] = QML_CAST(uint8_t, w), b[4 * i + 1] = QML_CAST(uint8_t, w >> 8), b[4 * i + 2] = QML_CAST(uint8_t, w >> 16), b[4 * i + 3] = QML_CAST(uint8_t, w >> 24);
    }
}

//------------------------------------------------------------
//Func : ldf16
//  in: p — f16 at an even address
// out: its value
//------------------------------------------------------------
template <bool G = true> __device__ __forceinline__ float ldf16(const uint8_t * p)
{
    __half_raw r;
    r.x = ldx<G>(QML_PTR_CAST(const unsigned short *, p));
    return __half2float(__half(r));
}

//------------------------------------------------------------
//Func : decode8
//8 consecutive values of a block starting at p0 (a multiple of 8), the same values as value_at, read from global
//memory with the widest loads the block layout allows (blocks of K types other than Q4_K / Q5_K, Q8_0 and Q4_0 start on
//even addresses; Q4_K / Q5_K on multiples of 16; rows of F16 / BF16 / F32 on multiples of 16 when K is a multiple of 8)
//  in: T; blk; p0; v (out)
// out: none
//------------------------------------------------------------
template <int T, bool G = true> __device__ __forceinline__ void decode8(const uint8_t * blk, uint32_t p0, float * v)
{
    if constexpr (T == QML_TENSOR_T_Q3_K)
    {
        const uint32_t n = p0 / 128, j = (p0 % 128) / 32, s = (p0 % 32) / 16, i0 = p0 % 32;
        const uint32_t bit = 1u << (n * 4 + j);
        const int is = QML_CAST(int, n * 8 + j * 2 + s);
        const int lo = is < 8 ? (ldx<G>(blk + 96 + (is & 7)) & 0xF) : (ldx<G>(blk + 96 + (is & 7)) >> 4);
        const int hi = (ldx<G>(blk + 104 + (is & 3)) >> (2 * (is >> 2))) & 3;
        const float dl = __fmul_rn(ldf16<G>(blk + 108), QML_CAST(float, (lo | (hi << 4)) - 32));
        uint8_t qs[8], hm[8];
        ld8x2<G>(blk + 32 + n * 32 + i0, qs);
        ld8x2<G>(blk + i0, hm);
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __fmul_rn(dl, QML_CAST(float, QML_CAST(int, (qs[i] >> (2 * j)) & 3) - ((hm[i] & bit) ? 0 : 4)));
    }
    else if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
    {
        const uint32_t j = p0 / 64, hi = (p0 % 64) / 32, l0 = p0 % 32;
        const uint32_t hd = ldx<G>(QML_PTR_CAST(const unsigned int *, blk));                     // d, dmin
        uint8_t scb[12];
#pragma unroll
        for (int i = 0; i < 3; i++)
        {
            const uint32_t w = ldx<G>(QML_PTR_CAST(const unsigned int *, blk + 4) + i);
            scb[4 * i] = QML_CAST(uint8_t, w), scb[4 * i + 1] = QML_CAST(uint8_t, w >> 8), scb[4 * i + 2] = QML_CAST(uint8_t, w >> 16), scb[4 * i + 3] = QML_CAST(uint8_t, w >> 24);
        }
        uint8_t sc, m;
        scale_min_k4(QML_CAST(int, 2 * j + hi), scb, sc, m);
        __half_raw dr, mr;
        dr.x = QML_CAST(unsigned short, hd), mr.x = QML_CAST(unsigned short, hd >> 16);
        const float d1 = __fmul_rn(__half2float(__half(dr)), QML_CAST(float, sc)), m1 = __fmul_rn(__half2float(__half(mr)), QML_CAST(float, m));
        uint8_t qs[8], qh[8];
        ld8x4<G>(blk + (T == QML_TENSOR_T_Q4_K ? 16 : 48) + j * 32 + l0, qs);
        if constexpr (T == QML_TENSOR_T_Q5_K)
            ld8x4<G>(blk + 16 + l0, qh);
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            int q = hi ? (qs[i] >> 4) : (qs[i] & 0xF);
            if constexpr (T == QML_TENSOR_T_Q5_K)
                q += (qh[i] & (1u << (2 * j + hi))) ? 16 : 0;
            v[i] = __fsub_rn(__fmul_rn(d1, QML_CAST(float, q)), m1);
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q6_K)
    {
        const uint32_t n = p0 / 128, g = (p0 % 128) / 32, l0 = p0 % 32;
        const int8_t sc = QML_CAST(int8_t, ldx<G>(blk + 192 + n * 8 + 2 * g + l0 / 16));
        const float ds = __fmul_rn(ldf16<G>(blk + 208), QML_CAST(float, sc));
        uint8_t ql[8], qh[8];
        ld8x2<G>(blk + n * 64 + ((g & 1) ? 32 : 0) + l0, ql);
        ld8x2<G>(blk + 128 + n * 32 + l0, qh);
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __fmul_rn(ds, QML_CAST(float, QML_CAST(int, ((g < 2) ? (ql[i] & 0xF) : (ql[i] >> 4)) | (((qh[i] >> (2 * g)) & 3) << 4)) - 32));
    }
    else if constexpr (T == QML_TENSOR_T_Q4_0)
    {
        const uint32_t i0 = p0 % 32;
        const float d = ldf16<G>(blk);
        uint8_t qs[8];
        ld8x2<G>(blk + 2 + (i0 & 15), qs);
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __fmul_rn(QML_CAST(float, QML_CAST(int, i0 < 16 ? (qs[i] & 0xF) : (qs[i] >> 4)) - 8), d);
    }
    else if constexpr (T == QML_TENSOR_T_MXFP4)
    {
        const uint32_t i0 = p0 % 32;
        const float d = e8m0_half(ldx<G>(blk));
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint8_t b = ldx<G>(blk + 1 + (i0 & 15) + i);
            v[i] = __fmul_rn(QML_CAST(float, fp4_value(i0 < 16 ? (b & 0xF) : (b >> 4))), d);
        }
    }
    else if constexpr (T == QML_TENSOR_T_NVFP4)
    {
        const uint32_t i0 = p0 % 32;
        const float d = e4m3_half(ldx<G>(blk + (i0 < 16 ? 0 : 1)));
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint8_t b = ldx<G>(blk + 2 + (i0 & 15) + i);
            v[i] = __fmul_rn(QML_CAST(float, fp4_value(i0 < 16 ? (b & 0xF) : (b >> 4))), d);
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q8_0)
    {
        const float d = ldf16<G>(blk);
        uint8_t qs[8];
        ld8x2<G>(blk + 2 + p0, qs);
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = __fmul_rn(QML_CAST(float, QML_CAST(int8_t, qs[i])), d);
    }
    else if constexpr (T == QML_TENSOR_T_F32)
    {
        const float4 a = ldx<G>(QML_PTR_CAST(const float4 *, blk)), b = ldx<G>(QML_PTR_CAST(const float4 *, blk) + 1);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
    else
    {
        const uint4 q = ldx<G>(QML_PTR_CAST(const uint4 *, blk));                              // 8 f16 / bf16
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
}
//------------------------------------------------------------
//Func : int_f
//r - off as fp32 for 0 <= r < 2^23 without an int-to-float instruction (exact: 2^23 + r has r in its low mantissa bits)
//  in: r; off — 0 .. 255
// out: r - off
//------------------------------------------------------------
__device__ __forceinline__ float int_f(uint32_t r, float off)
{
    return __fsub_rn(__uint_as_float(0x4B000000u | r), __fadd_rn(8388608.0f, off));
}

//------------------------------------------------------------
//Func : ld8w2 / ld8w4
//8 consecutive bytes as two little-endian words, by 2-byte loads (address even) / 4-byte loads (multiple of 4)
//  in: p; w (out)
// out: none
//------------------------------------------------------------
template <bool G = true> __device__ __forceinline__ void ld8w2(const uint8_t * p, uint32_t * w)
{
    const unsigned short * h = QML_PTR_CAST(const unsigned short *, p);
    w[0] = QML_CAST(uint32_t, ldx<G>(h)) | (QML_CAST(uint32_t, ldx<G>(h + 1)) << 16);
    w[1] = QML_CAST(uint32_t, ldx<G>(h + 2)) | (QML_CAST(uint32_t, ldx<G>(h + 3)) << 16);
}
template <bool G = true> __device__ __forceinline__ void ld8w4(const uint8_t * p, uint32_t * w)
{
    w[0] = ldx<G>(QML_PTR_CAST(const unsigned int *, p));
    w[1] = ldx<G>(QML_PTR_CAST(const unsigned int *, p) + 1);
}

//------------------------------------------------------------
//Func : bytes_f
//the 4 bytes of a word (each 0 .. 255) minus off as fp32, exact: each byte placed in the low mantissa bits of 2^23
//  in: r — 4 codes; off; q (out) — 4 values
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void bytes_f(uint32_t r, float off, float * q)
{
    const float base = __fadd_rn(8388608.0f, off);
    q[0] = __fsub_rn(__uint_as_float(__byte_perm(r, 0x4B000000u, 0x7440)), base);
    q[1] = __fsub_rn(__uint_as_float(__byte_perm(r, 0x4B000000u, 0x7441)), base);
    q[2] = __fsub_rn(__uint_as_float(__byte_perm(r, 0x4B000000u, 0x7442)), base);
    q[3] = __fsub_rn(__uint_as_float(__byte_perm(r, 0x4B000000u, 0x7443)), base);
}

//------------------------------------------------------------
//Func : slice8
//8 consecutive values of a block starting at p0 (a multiple of 8) as v_i = d * q_i - m: the integer codes q_i as fp32
//(exact) and the slice's scale d and offset m (m = 0 except Q4_K / Q5_K). The codes of 4 values are taken from one word
//at a time. F32 / F16 / BF16: q_i the values, d = 1
//  in: T; blk; p0; q, d, m (out)
// out: none
//------------------------------------------------------------
template <int T, bool G = true> __device__ __forceinline__ void slice8(const uint8_t * blk, uint32_t p0, float * q, float & d, float & m)
{
    m = 0.0f;
    if constexpr (T == QML_TENSOR_T_Q3_K)
    {
        const uint32_t n = p0 / 128, j = (p0 % 128) / 32, s = (p0 % 32) / 16, i0 = p0 % 32;
        const uint32_t hb = n * 4 + j;
        const int is = QML_CAST(int, n * 8 + j * 2 + s);
        const int lo = is < 8 ? (ldx<G>(blk + 96 + (is & 7)) & 0xF) : (ldx<G>(blk + 96 + (is & 7)) >> 4);
        const int hi = (ldx<G>(blk + 104 + (is & 3)) >> (2 * (is >> 2))) & 3;
        d = __fmul_rn(ldf16<G>(blk + 108), QML_CAST(float, (lo | (hi << 4)) - 32));
        uint32_t qs[2], hm[2];
        ld8w2<G>(blk + 32 + n * 32 + i0, qs);
        ld8w2<G>(blk + i0, hm);
        // q = low 2 bits - (high bit clear ? 4 : 0) = (low | high << 2) - 4
#pragma unroll
        for (int w = 0; w < 2; w++)
            bytes_f(((qs[w] >> (2 * j)) & 0x03030303u) | (((hm[w] >> hb) & 0x01010101u) << 2), 4.0f, q + 4 * w);
    }
    else if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
    {
        const uint32_t j = p0 / 64, hi = (p0 % 64) / 32, l0 = p0 % 32;
        const uint32_t hd = ldx<G>(QML_PTR_CAST(const unsigned int *, blk));                     // d, dmin
        uint8_t scb[12];
#pragma unroll
        for (int i = 0; i < 3; i++)
        {
            const uint32_t w = ldx<G>(QML_PTR_CAST(const unsigned int *, blk + 4) + i);
            scb[4 * i] = QML_CAST(uint8_t, w), scb[4 * i + 1] = QML_CAST(uint8_t, w >> 8), scb[4 * i + 2] = QML_CAST(uint8_t, w >> 16), scb[4 * i + 3] = QML_CAST(uint8_t, w >> 24);
        }
        uint8_t sc, mn;
        scale_min_k4(QML_CAST(int, 2 * j + hi), scb, sc, mn);
        __half_raw dr, mr;
        dr.x = QML_CAST(unsigned short, hd), mr.x = QML_CAST(unsigned short, hd >> 16);
        d = __fmul_rn(__half2float(__half(dr)), QML_CAST(float, sc));
        m = __fmul_rn(__half2float(__half(mr)), QML_CAST(float, mn));
        uint32_t qs[2], qh[2];
        ld8w4<G>(blk + (T == QML_TENSOR_T_Q4_K ? 16 : 48) + j * 32 + l0, qs);
        if constexpr (T == QML_TENSOR_T_Q5_K)
            ld8w4<G>(blk + 16 + l0, qh);
#pragma unroll
        for (int w = 0; w < 2; w++)
        {
            uint32_t r = (qs[w] >> (hi ? 4 : 0)) & 0x0F0F0F0Fu;
            if constexpr (T == QML_TENSOR_T_Q5_K)
                r |= ((qh[w] >> (2 * j + hi)) & 0x01010101u) << 4;
            bytes_f(r, 0.0f, q + 4 * w);
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q6_K)
    {
        const uint32_t n = p0 / 128, g = (p0 % 128) / 32, l0 = p0 % 32;
        const int8_t sc = QML_CAST(int8_t, ldx<G>(blk + 192 + n * 8 + 2 * g + l0 / 16));
        d = __fmul_rn(ldf16<G>(blk + 208), QML_CAST(float, sc));
        uint32_t ql[2], qh[2];
        ld8w2<G>(blk + n * 64 + ((g & 1) ? 32 : 0) + l0, ql);
        ld8w2<G>(blk + 128 + n * 32 + l0, qh);
#pragma unroll
        for (int w = 0; w < 2; w++)
            bytes_f(((ql[w] >> (g < 2 ? 0 : 4)) & 0x0F0F0F0Fu) | (((qh[w] >> (2 * g)) & 0x03030303u) << 4), 32.0f, q + 4 * w);
    }
    else if constexpr (T == QML_TENSOR_T_Q4_0)
    {
        const uint32_t i0 = p0 % 32;
        d = ldf16<G>(blk);
        uint32_t qs[2];
        ld8w2<G>(blk + 2 + (i0 & 15), qs);
#pragma unroll
        for (int w = 0; w < 2; w++)
            bytes_f((qs[w] >> (i0 < 16 ? 0 : 4)) & 0x0F0F0F0Fu, 8.0f, q + 4 * w);
    }
    else if constexpr (T == QML_TENSOR_T_MXFP4)
    {
        const uint32_t i0 = p0 % 32;
        d = e8m0_half(ldx<G>(blk));
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint8_t b = ldx<G>(blk + 1 + (i0 & 15) + i);
            q[i] = int_f(QML_CAST(uint32_t, fp4_value(i0 < 16 ? (b & 0xF) : (b >> 4)) + 16), 16.0f);
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q8_0)
    {
        d = ldf16<G>(blk);
        uint32_t qs[2];
        ld8w2<G>(blk + 2 + p0, qs);
#pragma unroll
        for (int w = 0; w < 2; w++)
            bytes_f(qs[w] ^ 0x80808080u, 128.0f, q + 4 * w);   // int8 + 128
    }
    else
    {
        d = 1.0f;
        decode8<T, G>(blk, p0, q);
    }
}
//------------------------------------------------------------
//Func : ld32w2
//32 consecutive bytes as 8 little-endian words by 2-byte loads (address even)
//  in: p; w (out)
// out: none
//------------------------------------------------------------
template <bool G = true> __device__ __forceinline__ void ld32w2(const uint8_t * p, uint32_t * w)
{
    const unsigned short * h = QML_PTR_CAST(const unsigned short *, p);
#pragma unroll
    for (int i = 0; i < 8; i++)
        w[i] = QML_CAST(uint32_t, ldx<G>(h + 2 * i)) | (QML_CAST(uint32_t, ldx<G>(h + 2 * i + 1)) << 16);
}

//------------------------------------------------------------
//Func : dot8
//  in: w, x — 2 words of 4 int8 codes each
// out: their dot product (exact)
//------------------------------------------------------------
__device__ __forceinline__ int dot8(const uint32_t * w, const int * x)
{
    return __dp4a(QML_CAST(int, w[1]), x[1], __dp4a(QML_CAST(int, w[0]), x[0], 0));
}

//------------------------------------------------------------
//Func : stage_row
//n bytes of a weight row at any alignment to shared memory by one warp: the 16-byte aligned span around them with
//16-byte loads (rows of 17-, 18-, 34-, 110-, 210-byte blocks start anywhere); dst holds n + 32 bytes, 16-byte aligned
//  in: src; dst; n; lane
// out: where the row starts in dst (the same offset within 16 bytes as src: aligned loads of the decoder stay aligned)
//------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t stage_bytes(uint32_t n)
{
    return (n + 32u + 15u) / 16u * 16u;                               // a row's place: a whole number of 16-byte words
}

__device__ __forceinline__ const uint8_t * stage_row(const uint8_t * src, uint8_t * dst, uint32_t n, uint32_t lane)
{
    const uint32_t a = QML_CAST(uint32_t, QML_PTR_CAST(uintptr_t, src) & 15u), m = (a + n + 15u) / 16u;
    const uint4 * s4 = QML_PTR_CAST(const uint4 *, src - a);
    for (uint32_t i = lane; i < m; i += 32)
        (QML_PTR_CAST(uint4 *, dst))[i] = __ldg(s4 + i);
    return dst + a;
}

//------------------------------------------------------------
//Func : stage_row_async
//stage_row with cp.async (16-byte copies that do not wait): the piece arrives after stage_commit and stage_wait
//  in: src; dst (16-byte aligned, n + 32 bytes); n; lane
// out: where the row starts in dst (as stage_row)
//------------------------------------------------------------
__device__ __forceinline__ const uint8_t * stage_row_async(const uint8_t * src, uint8_t * dst, uint32_t n, uint32_t lane)
{
    const uint32_t a = QML_CAST(uint32_t, QML_PTR_CAST(uintptr_t, src) & 15u), m = (a + n + 15u) / 16u;
    const uint8_t * s = src - a;
    for (uint32_t i = lane; i < m; i += 32)
    {
        const uint32_t d = QML_CAST(uint32_t, __cvta_generic_to_shared(dst + 16u * i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s + 16u * i) : "memory");
    }
    return dst + a;
}

//------------------------------------------------------------
//Func : stage_commit
//close the group of this thread's cp.async copies issued so far
//  in: none
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void stage_commit()
{
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

//------------------------------------------------------------
//Func : stage_wait
//wait until at most N of this thread's committed cp.async groups are still in flight
//  in: N
// out: none
//------------------------------------------------------------
template <int N> __device__ __forceinline__ void stage_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

//------------------------------------------------------------
//IQ3_S's grid (ggml-common.h iq3s_grid): 4 magnitudes per 9-bit index, one per byte
//------------------------------------------------------------
__device__ const uint32_t k_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

//------------------------------------------------------------
//IQ2_XXS's grid (ggml-common.h iq2xxs_grid): 8 magnitudes per 8-bit index, one per byte: words 2 i (values 0..3) and 2 i + 1
//------------------------------------------------------------
__device__ const uint32_t k_iq2xxs_grid[512] = {
    0x08080808, 0x08080808, 0x0808082b, 0x08080808, 0x08081919, 0x08080808, 0x08082b08, 0x08080808,
    0x08082b2b, 0x08080808, 0x08190819, 0x08080808, 0x08191908, 0x08080808, 0x082b0808, 0x08080808,
    0x082b082b, 0x08080808, 0x082b2b08, 0x08080808, 0x082b2b2b, 0x08080808, 0x19080819, 0x08080808,
    0x19081908, 0x08080808, 0x19190808, 0x08080808, 0x19192b08, 0x08080808, 0x192b0819, 0x08080808,
    0x192b1908, 0x08080808, 0x2b080808, 0x08080808, 0x2b08082b, 0x08080808, 0x2b082b2b, 0x08080808,
    0x2b2b082b, 0x08080808, 0x08080819, 0x08080819, 0x08081908, 0x08080819, 0x08190808, 0x08080819,
    0x08191919, 0x08080819, 0x19080808, 0x08080819, 0x2b081908, 0x08080819, 0x2b192b08, 0x08080819,
    0x08080808, 0x0808082b, 0x0808082b, 0x0808082b, 0x082b082b, 0x0808082b, 0x2b08082b, 0x0808082b,
    0x08080819, 0x08081908, 0x08081908, 0x08081908, 0x08190808, 0x08081908, 0x082b0819, 0x08081908,
    0x082b1908, 0x08081908, 0x19080808, 0x08081908, 0x1908082b, 0x08081908, 0x19082b08, 0x08081908,
    0x192b0808, 0x08081908, 0x2b080819, 0x08081908, 0x2b081908, 0x08081908, 0x2b190808, 0x08081908,
    0x2b2b1908, 0x08081908, 0x08080808, 0x08081919, 0x0808082b, 0x08081919, 0x08082b08, 0x08081919,
    0x082b0808, 0x08081919, 0x1908192b, 0x08081919, 0x192b2b19, 0x08081919, 0x2b080808, 0x08081919,
    0x2b190819, 0x08081919, 0x08082b19, 0x0808192b, 0x08190808, 0x0808192b, 0x19080808, 0x0808192b,
    0x2b081908, 0x0808192b, 0x2b2b1908, 0x0808192b, 0x08080808, 0x08082b08, 0x08081919, 0x08082b08,
    0x08082b08, 0x08082b08, 0x08191908, 0x08082b08, 0x082b2b08, 0x08082b08, 0x19080819, 0x08082b08,
    0x19081908, 0x08082b08, 0x19190808, 0x08082b08, 0x1919082b, 0x08082b08, 0x2b082b08, 0x08082b08,
    0x08081908, 0x08082b19, 0x19080808, 0x08082b19, 0x0808082b, 0x08082b2b, 0x08191908, 0x08082b2b,
    0x08080819, 0x08190808, 0x08081908, 0x08190808, 0x08190808, 0x08190808, 0x082b0819, 0x08190808,
    0x19080808, 0x08190808, 0x192b0808, 0x08190808, 0x2b081908, 0x08190808, 0x2b190808, 0x08190808,
    0x2b191919, 0x08190808, 0x08080808, 0x08190819, 0x08082b08, 0x08190819, 0x082b0808, 0x08190819,
    0x19190808, 0x08190819, 0x19192b2b, 0x08190819, 0x2b080808, 0x08190819, 0x082b1908, 0x0819082b,
    0x19081919, 0x0819082b, 0x08080808, 0x08191908, 0x08082b08, 0x08191908, 0x082b0808, 0x08191908,
    0x082b1919, 0x08191908, 0x19082b19, 0x08191908, 0x2b080808, 0x08191908, 0x08192b08, 0x08191919,
    0x192b082b, 0x08191919, 0x08080808, 0x0819192b, 0x0819192b, 0x0819192b, 0x08080819, 0x08192b08,
    0x08081908, 0x08192b08, 0x08190808, 0x08192b08, 0x19080808, 0x08192b08, 0x2b080819, 0x08192b08,
    0x08080808, 0x08192b19, 0x08081919, 0x08192b19, 0x2b2b0808, 0x08192b19, 0x19190819, 0x08192b2b,
    0x08080808, 0x082b0808, 0x0808082b, 0x082b0808, 0x08082b2b, 0x082b0808, 0x19081908, 0x082b0808,
    0x192b0819, 0x082b0808, 0x2b080808, 0x082b0808, 0x2b08082b, 0x082b0808, 0x082b2b19, 0x082b0819,
    0x19082b08, 0x082b0819, 0x08080808, 0x082b082b, 0x0808082b, 0x082b082b, 0x08080819, 0x082b1908,
    0x08081908, 0x082b1908, 0x08190808, 0x082b1908, 0x19080808, 0x082b1908, 0x1919192b, 0x082b1908,
    0x08080808, 0x082b1919, 0x19080819, 0x082b1919, 0x192b1908, 0x082b1919, 0x2b190808, 0x082b192b,
    0x08082b08, 0x082b2b08, 0x082b0808, 0x082b2b08, 0x2b191908, 0x082b2b08, 0x19081908, 0x082b2b2b,
    0x08080819, 0x19080808, 0x08081908, 0x19080808, 0x08190808, 0x19080808, 0x08192b08, 0x19080808,
    0x082b0819, 0x19080808, 0x082b1908, 0x19080808, 0x19080808, 0x19080808, 0x19082b08, 0x19080808,
    0x1919192b, 0x19080808, 0x192b0808, 0x19080808, 0x2b080819, 0x19080808, 0x2b081908, 0x19080808,
    0x2b190808, 0x19080808, 0x08080808, 0x19080819, 0x082b0808, 0x19080819, 0x192b0819, 0x19080819,
    0x2b080808, 0x19080819, 0x2b081919, 0x19080819, 0x08080819, 0x1908082b, 0x08190808, 0x1908082b,
    0x19082b08, 0x1908082b, 0x1919192b, 0x1908082b, 0x192b2b08, 0x1908082b, 0x08080808, 0x19081908,
    0x08082b08, 0x19081908, 0x082b0808, 0x19081908, 0x2b080808, 0x19081908, 0x2b192b19, 0x19081908,
    0x0819082b, 0x19081919, 0x082b1908, 0x19081919, 0x08080808, 0x1908192b, 0x08080819, 0x19082b08,
    0x08081908, 0x19082b08, 0x08190808, 0x19082b08, 0x19080808, 0x19082b08, 0x19081919, 0x19082b08,
    0x08080808, 0x19082b19, 0x19192b08, 0x19082b19, 0x192b0819, 0x19082b19, 0x2b08082b, 0x19082b19,
    0x19081919, 0x19082b2b, 0x2b190808, 0x19082b2b, 0x08080808, 0x19190808, 0x08082b08, 0x19190808,
    0x08190819, 0x19190808, 0x08192b19, 0x19190808, 0x082b0808, 0x19190808, 0x2b080808, 0x19190808,
    0x2b082b08, 0x19190808, 0x08081908, 0x19190819, 0x1908082b, 0x19190819, 0x2b2b1908, 0x19190819,
    0x2b190819, 0x1919082b, 0x2b190808, 0x19191908, 0x2b19082b, 0x19191908, 0x08082b2b, 0x19191919,
    0x08080819, 0x1919192b, 0x19191908, 0x1919192b, 0x08080808, 0x19192b08, 0x08190819, 0x19192b08,
    0x08192b19, 0x19192b08, 0x192b1908, 0x19192b08, 0x19080808, 0x19192b19, 0x08082b08, 0x19192b2b,
    0x08081908, 0x192b0808, 0x08190808, 0x192b0808, 0x19080808, 0x192b0808, 0x192b2b08, 0x192b0808,
    0x08080808, 0x192b0819, 0x19191919, 0x192b0819, 0x08192b08, 0x192b082b, 0x192b0808, 0x192b082b,
    0x08080808, 0x192b1908, 0x08081919, 0x192b1908, 0x08190808, 0x192b1919, 0x0819082b, 0x192b1919,
    0x2b081908, 0x192b1919, 0x1908082b, 0x192b2b08, 0x08080808, 0x2b080808, 0x0808082b, 0x2b080808,
    0x08082b2b, 0x2b080808, 0x19080819, 0x2b080808, 0x2b08082b, 0x2b080808, 0x08081908, 0x2b080819,
    0x08192b08, 0x2b080819, 0x19080808, 0x2b080819, 0x08190819, 0x2b08082b, 0x08080819, 0x2b081908,
    0x08081908, 0x2b081908, 0x08190808, 0x2b081908, 0x08191919, 0x2b081908, 0x19080808, 0x2b081908,
    0x192b0808, 0x2b081908, 0x08080808, 0x2b081919, 0x1908192b, 0x2b081919, 0x2b191908, 0x2b081919,
    0x08082b19, 0x2b08192b, 0x19080808, 0x2b08192b, 0x192b0808, 0x2b08192b, 0x0808082b, 0x2b082b08,
    0x08081908, 0x2b082b19, 0x08190819, 0x2b082b2b, 0x08081908, 0x2b190808, 0x08190808, 0x2b190808,
    0x082b1908, 0x2b190808, 0x19080808, 0x2b190808, 0x2b2b0819, 0x2b190808, 0x0819192b, 0x2b190819,
    0x2b080808, 0x2b190819, 0x19081919, 0x2b19082b, 0x08080808, 0x2b191908, 0x082b082b, 0x2b191908,
    0x19081908, 0x2b191908, 0x19190819, 0x2b191919, 0x2b080819, 0x2b192b08, 0x082b0808, 0x2b192b19,
    0x0808082b, 0x2b2b0808, 0x19190808, 0x2b2b0808, 0x2b081919, 0x2b2b0808, 0x08082b19, 0x2b2b0819,
    0x08080808, 0x2b2b082b, 0x08192b08, 0x2b2b1908, 0x19190808, 0x2b2b2b08, 0x08081908, 0x2b2b2b19,
};

//------------------------------------------------------------
//IQ3_XXS's grid (ggml-common.h iq3xxs_grid): 4 magnitudes per 8-bit index, one per byte
//------------------------------------------------------------
__device__ const uint32_t k_iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

//------------------------------------------------------------
//Func : iq4nl_x4
//4 indices (bytes 0..15) as IQ4_XS's levels (ggml-common.h kvalues_iq4nl: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13,
//25, 38, 53, 69, 89, 113), 4 at a time
//  in: v — 4 indices, one per byte
// out: the 4 levels as int8, one per byte
//------------------------------------------------------------
__device__ __forceinline__ uint32_t iq4nl_x4(uint32_t v)
{
    // bit 3 of an index picks the last 8 levels, bits 0..2 the byte within them
    const uint32_t s = (v & 0x7u) | ((v >> 4) & 0x70u) | ((v >> 8) & 0x700u) | ((v >> 12) & 0x7000u);
    const uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, s), hi = __byte_perm(0x26190D01u, 0x71594535u, s);
    const uint32_t m = ((v >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

//------------------------------------------------------------
//Type : gw_t — one 32-value group of a block row, decoded: int8 codes (4 per word) and the block's scales
//------------------------------------------------------------
struct gw_t
{
    uint32_t c[8];   // codes; Q4_0 / MXFP4: words 0..3 low nibbles (values 0..15), 4..7 high nibbles (16..31)
    float a, b;      // Q8_0, Q4_0, MXFP4, Q6_K, Q3_K: a = d; NVFP4: a, b = the scales of values 0..15, 16..31; Q4_K, Q5_K: a = d1, b = m1; IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS: a = the group's scale
    int ia, ib;      // Q6_K, Q3_K: the scales of values 0..15 and 16..31
};

//------------------------------------------------------------
//Func : gdec
//decode one 32-value group of a block row (depends on the weights alone: decoded once, used for every input row)
//  in: T — QML_TENSOR_T_* (quantized types); blk; p0 — first value in the block (multiple of 32)
// out: the group
//------------------------------------------------------------
template <int T, bool G = true> __device__ __forceinline__ gw_t gdec(const uint8_t * blk, uint32_t p0)
{
    gw_t w;
    w.b = 0.f, w.ia = w.ib = 0;
    if constexpr (T == QML_TENSOR_T_Q3_KR)
    {
        // the copy of Q3_K's decoded group: 4 words of nibbles (code + 4), d, the two 16-value scales
        const uint32_t * q = QML_PTR_CAST(const uint32_t *, blk);
        uint32_t bt[5];
#pragma unroll
        for (int i = 0; i < 5; i++)
            bt[i] = G ? __ldg(q + i) : q[i];
#pragma unroll
        for (int i = 0; i < 4; i++)
            w.c[i] = __vsubss4(bt[i] & 0x0F0F0F0Fu, 0x04040404u), w.c[4 + i] = __vsubss4((bt[i] >> 4) & 0x0F0F0F0Fu, 0x04040404u);
        __half_raw d;
        d.x = QML_CAST(unsigned short, bt[4] & 0xFFFFu);
        w.a = __half2float(__half(d));
        w.ia = QML_CAST(int8_t, bt[4] >> 16), w.ib = QML_CAST(int8_t, bt[4] >> 24);
        QML_CAST(void, p0);
    }
    else if constexpr (T == QML_TENSOR_T_Q8_0)
    {
        ld32w2<G>(blk + 2, w.c);
        w.a = ldf16<G>(blk);
    }
    else if constexpr (T == QML_TENSOR_T_NVFP4)
    {
        // the 18-byte block (even address): the 5 aligned words around it, the two scale bytes and the 4 words of codes
        // shifted out of them (as MXFP4's 17-byte block); low nibbles are values 0 .. 15 (scale s0), high nibbles 16 .. 31 (s1)
        const uintptr_t ad = QML_PTR_CAST(uintptr_t, blk);
        const uint32_t * w4 = QML_PTR_CAST(const uint32_t *, ad & ~QML_CAST(uintptr_t, 3));
        const uint32_t sh = QML_CAST(uint32_t, ad & 3u) * 8u;
        uint32_t wv[5];
#pragma unroll
        for (int i = 0; i < 5; i++)
            wv[i] = G ? __ldg(w4 + i) : w4[i];
#pragma unroll
        for (int i = 0; i < 4; i++)
            e2m1x8(__funnelshift_rc(wv[i], wv[i + 1], sh + 16u), w.c[i], w.c[4 + i]);
        const uint32_t sc = __funnelshift_rc(wv[0], wv[1], sh);
        w.a = e4m3_half(QML_CAST(uint8_t, sc & 0xFFu)), w.b = e4m3_half(QML_CAST(uint8_t, (sc >> 8) & 0xFFu));
        QML_CAST(void, p0);
    }
    else if constexpr (T == QML_TENSOR_T_Q4_0 || T == QML_TENSOR_T_MXFP4)
    {
        // 16 bytes: low nibbles are values 0 .. 15, high nibbles 16 .. 31
        uint32_t bt[4];
        const uint8_t * qs = blk + (T == QML_TENSOR_T_MXFP4 ? 1 : 2);
        if constexpr (T == QML_TENSOR_T_MXFP4)
        {
            // the 17-byte block at any alignment: the 5 aligned words around it, the scale byte and the 4 words of codes
            // shifted out of them (the same bytes as single-byte loads, 5 loads instead of 17)
            const uintptr_t ad = QML_PTR_CAST(uintptr_t, blk);
            const uint32_t * w4 = QML_PTR_CAST(const uint32_t *, ad & ~QML_CAST(uintptr_t, 3));
            const uint32_t sh = QML_CAST(uint32_t, ad & 3u) * 8u;
            uint32_t wv[5];
#pragma unroll
            for (int i = 0; i < 5; i++)
                wv[i] = G ? __ldg(w4 + i) : w4[i];
#pragma unroll
            for (int i = 0; i < 4; i++)
                bt[i] = __funnelshift_rc(wv[i], wv[i + 1], sh + 8u);
#pragma unroll
            for (int i = 0; i < 4; i++)
                e2m1x8(bt[i], w.c[i], w.c[4 + i]);                    // E2M1 codes to the doubled values
            w.a = e8m0_half(QML_CAST(uint8_t, __funnelshift_rc(wv[0], wv[1], sh) & 0xFFu));
            return w;
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
            bt[i] = QML_CAST(uint32_t, qs[4 * i]) | (QML_CAST(uint32_t, qs[4 * i + 1]) << 8) | (QML_CAST(uint32_t, qs[4 * i + 2]) << 16) | (QML_CAST(uint32_t, qs[4 * i + 3]) << 24);
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            uint32_t lo = bt[i] & 0x0F0F0F0Fu, hi = (bt[i] >> 4) & 0x0F0F0F0Fu;
            if constexpr (T == QML_TENSOR_T_Q4_0)
                lo = __vsubss4(lo, 0x08080808u), hi = __vsubss4(hi, 0x08080808u);
            else
                lo = e2m1x4(lo), hi = e2m1x4(hi);                    // E2M1 codes to the doubled values, 4 at a time
            w.c[i] = lo, w.c[4 + i] = hi;
        }
        w.a = T == QML_TENSOR_T_MXFP4 ? e8m0_half(blk[0]) : ldf16<G>(blk);
    }
    else if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
    {
        const uint32_t j = p0 / 64, hi = (p0 % 64) / 32;
        const uint32_t hd = ldx<G>(QML_PTR_CAST(const unsigned int *, blk));
        uint8_t scb[12];
#pragma unroll
        for (int i = 0; i < 3; i++)
        {
            const uint32_t x = ldx<G>(QML_PTR_CAST(const unsigned int *, blk + 4) + i);
            scb[4 * i] = QML_CAST(uint8_t, x), scb[4 * i + 1] = QML_CAST(uint8_t, x >> 8), scb[4 * i + 2] = QML_CAST(uint8_t, x >> 16), scb[4 * i + 3] = QML_CAST(uint8_t, x >> 24);
        }
        uint8_t sc, mn;
        scale_min_k4(QML_CAST(int, 2 * j + hi), scb, sc, mn);
        __half_raw dr, mr;
        dr.x = QML_CAST(unsigned short, hd), mr.x = QML_CAST(unsigned short, hd >> 16);
        w.a = __fmul_rn(__half2float(__half(dr)), QML_CAST(float, sc)), w.b = __fmul_rn(__half2float(__half(mr)), QML_CAST(float, mn));
        const uint4 * qp = QML_PTR_CAST(const uint4 *, blk + (T == QML_TENSOR_T_Q4_K ? 16 : 48) + j * 32);
        const uint4 qa = ldx<G>(qp), qb = ldx<G>(qp + 1);
        const uint32_t qs[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
        uint32_t qh[8];
        if constexpr (T == QML_TENSOR_T_Q5_K)
        {
            const uint4 * hp = QML_PTR_CAST(const uint4 *, blk + 16);
            const uint4 ha = ldx<G>(hp), hb = ldx<G>(hp + 1);
            qh[0] = ha.x, qh[1] = ha.y, qh[2] = ha.z, qh[3] = ha.w, qh[4] = hb.x, qh[5] = hb.y, qh[6] = hb.z, qh[7] = hb.w;
        }
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            uint32_t c = (qs[i] >> (hi ? 4 : 0)) & 0x0F0F0F0Fu;
            if constexpr (T == QML_TENSOR_T_Q5_K)
                c |= ((qh[i] >> (2 * j + hi)) & 0x01010101u) << 4;
            w.c[i] = c;
        }
    }
    else if constexpr (T == QML_TENSOR_T_Q6_K)
    {
        const uint32_t n = p0 / 128, g = (p0 % 128) / 32;
        const int8_t * sc = QML_PTR_CAST(const int8_t *, blk + 192) + n * 8 + 2 * g;
        uint32_t ql[8], qh[8];
        ld32w2<G>(blk + n * 64 + ((g & 1) ? 32 : 0), ql);
        ld32w2<G>(blk + 128 + n * 32, qh);
#pragma unroll
        for (int i = 0; i < 8; i++)
            w.c[i] = __vsubss4(((ql[i] >> (g < 2 ? 0 : 4)) & 0x0F0F0F0Fu) | (((qh[i] >> (2 * g)) & 0x03030303u) << 4), 0x20202020u);
        w.a = ldf16<G>(blk + 208), w.ia = sc[0], w.ib = sc[1];
    }
    else if constexpr (T == QML_TENSOR_T_IQ4_XS)
    {
        // d f16, scales_h (2 high bits per group), scales_l (4 low bits per group), then 16 bytes per group: low nibbles are
        // values 0 .. 15, high nibbles 16 .. 31, each an index into the 16 levels; the group's scale d (ls - 32)
        const uint32_t ib = p0 / 32;
        const uint32_t sh = ldx<G>(QML_PTR_CAST(const unsigned short *, blk + 2)), sl = ldx<G>(blk + 4 + ib / 2);
        const int ls = QML_CAST(int, ((sl >> (4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
        const unsigned int * qs = QML_PTR_CAST(const unsigned int *, blk + 8 + ib * 16);
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const uint32_t q = ldx<G>(qs + i);
            w.c[i] = iq4nl_x4(q & 0x0F0F0F0Fu), w.c[4 + i] = iq4nl_x4((q >> 4) & 0x0F0F0F0Fu);
        }
        w.a = __fmul_rn(ldf16<G>(blk), QML_CAST(float, ls - 32));
    }
    else if constexpr (T == QML_TENSOR_T_IQ2_XXS)
    {
        // d f16, then 8 bytes per group: 4 grid indices (8 values each) and one word of 4 x 7 sign bits (the eighth sign of each 8
        // values makes their count of minus signs even) and the 4-bit scale s: the group's scale d (0.5 + s) 0.25
        const unsigned short * qp = QML_PTR_CAST(const unsigned short *, blk + 2 + p0 / 4);
        const uint32_t gi = QML_CAST(uint32_t, ldx<G>(qp)) | (QML_CAST(uint32_t, ldx<G>(qp + 1)) << 16);
        const uint32_t aux = QML_CAST(uint32_t, ldx<G>(qp + 2)) | (QML_CAST(uint32_t, ldx<G>(qp + 3)) << 16);
#pragma unroll
        for (int l = 0; l < 4; l++)
        {
            uint32_t sg = (aux >> (7 * l)) & 127u;
            sg |= (QML_CAST(uint32_t, __popc(sg)) & 1u) << 7;
            const uint32_t at = 2u * ((gi >> (8 * l)) & 255u);
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // minus where the value's sign bit is set: (g ^ m) - m per byte
                const uint32_t g = __ldg(k_iq2xxs_grid + at + h);
                const uint32_t m = __vcmpne4(((sg >> (4 * h)) * 0x01010101u) & 0x08040201u, 0u);
                w.c[2 * l + h] = __vsub4(g ^ m, m);
            }
        }
        w.a = __fmul_rn(__fmul_rn(ldf16<G>(blk), __fadd_rn(0.5f, QML_CAST(float, aux >> 28))), 0.25f);
    }
    else if constexpr (T == QML_TENSOR_T_IQ3_XXS)
    {
        // d f16, 64 bytes of grid indices (8 per group, 4 values each), then one word per group: 4 x 7 sign bits (the eighth
        // sign of each 8 values makes their count of minus signs even) and the 4-bit scale s: the group's scale d (0.5 + s) 0.5
        const uint32_t ib = p0 / 32;
        uint8_t gi[8];
        ld8x2<G>(blk + 2 + ib * 8, gi);
        const unsigned short * ss = QML_PTR_CAST(const unsigned short *, blk + 66 + ib * 4);
        const uint32_t aux = QML_CAST(uint32_t, ldx<G>(ss)) | (QML_CAST(uint32_t, ldx<G>(ss + 1)) << 16);
#pragma unroll
        for (int l = 0; l < 4; l++)
        {
            uint32_t sg = (aux >> (7 * l)) & 127u;
            sg |= (QML_CAST(uint32_t, __popc(sg)) & 1u) << 7;
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // minus where the value's sign bit is set: (g ^ m) - m per byte
                const uint32_t g = __ldg(k_iq3xxs_grid + gi[2 * l + h]);
                const uint32_t m = __vcmpne4(((sg >> (4 * h)) * 0x01010101u) & 0x08040201u, 0u);
                w.c[2 * l + h] = __vsub4(g ^ m, m);
            }
        }
        w.a = __fmul_rn(__fmul_rn(ldf16<G>(blk), __fadd_rn(0.5f, QML_CAST(float, aux >> 28))), 0.5f);
    }
    else if constexpr (T == QML_TENSOR_T_IQ3_S)
    {
        // d f16, 64 bytes of grid indices (8 per group: the low 8 bits, 4 values each), 8 bytes with the groups' ninth index bits,
        // 32 sign bytes (4 per group, one bit per value), 4 bytes of 4-bit scales s (one per group): the group's scale d (1 + 2 s)
        const uint32_t ib = p0 / 32;
        uint8_t gi[8];
        ld8x2<G>(blk + 2 + ib * 8, gi);
        const uint32_t qh = ldx<G>(blk + 66 + ib);
        const unsigned short * ss = QML_PTR_CAST(const unsigned short *, blk + 74 + ib * 4);
        const uint32_t sgn = QML_CAST(uint32_t, ldx<G>(ss)) | (QML_CAST(uint32_t, ldx<G>(ss + 1)) << 16);
#pragma unroll
        for (int l = 0; l < 4; l++)
        {
            const uint32_t sg = (sgn >> (8 * l)) & 255u;
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                // minus where the value's sign bit is set: (g ^ m) - m per byte
                const uint32_t g = __ldg(k_iq3s_grid + (gi[2 * l + h] | ((qh << (8 - 2 * l - h)) & 256u)));
                const uint32_t m = __vcmpne4(((sg >> (4 * h)) * 0x01010101u) & 0x08040201u, 0u);
                w.c[2 * l + h] = __vsub4(g ^ m, m);
            }
        }
        const uint32_t sc = (QML_CAST(uint32_t, ldx<G>(blk + 106 + ib / 2)) >> (4 * (ib % 2))) & 0xFu;
        w.a = __fmul_rn(ldf16<G>(blk), QML_CAST(float, 1 + 2 * QML_CAST(int, sc)));
    }
    else   // QML_TENSOR_T_Q3_K
    {
        const uint32_t n = p0 / 128, j = (p0 % 128) / 32, hb = n * 4 + j;
        int sc[2];
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int is = QML_CAST(int, n * 8 + j * 2 + h);
            const int lo = is < 8 ? (ldx<G>(blk + 96 + (is & 7)) & 0xF) : (ldx<G>(blk + 96 + (is & 7)) >> 4);
            const int hi = (ldx<G>(blk + 104 + (is & 3)) >> (2 * (is >> 2))) & 3;
            sc[h] = (lo | (hi << 4)) - 32;
        }
        uint32_t qs[8], hm[8];
        ld32w2<G>(blk + 32 + n * 32, qs);
        ld32w2<G>(blk, hm);
#pragma unroll
        for (int i = 0; i < 8; i++)
            // q = (low 2 bits | high bit << 2) - 4
            w.c[i] = __vsubss4(((qs[i] >> (2 * j)) & 0x03030303u) | (((hm[i] >> hb) & 0x01010101u) << 2), 0x04040404u);
        w.a = ldf16<G>(blk + 108), w.ia = sc[0], w.ib = sc[1];
    }
    return w;
}

//------------------------------------------------------------
//Func : gscale
//a decoded group's integer sums times the scales in fp32 in a fixed order (gdotc's end; the tensor-core matvec's too)
//  in: w — gdec of the group (scales); s0, s1 — exact sums of values 0..15 and 16..31 times the inputs' codes; dx; xs
// out: sum of w_i x_i over the group
//------------------------------------------------------------
template <int T> __device__ __forceinline__ float gscale(const gw_t & w, int s0, int s1, float dx, float xs)
{
    if constexpr (T == QML_TENSOR_T_Q6_K || T == QML_TENSOR_T_Q3_K || T == QML_TENSOR_T_Q3_KR)
    {
        const float d = __fmul_rn(w.a, dx);
        return __fadd_rn(__fmul_rn(__fmul_rn(d, QML_CAST(float, w.ia)), QML_CAST(float, s0)), __fmul_rn(__fmul_rn(d, QML_CAST(float, w.ib)), QML_CAST(float, s1)));
    }
    else if constexpr (T == QML_TENSOR_T_NVFP4)
        // the two 16-value scales (a: values 0..15, b: 16..31)
        return __fadd_rn(__fmul_rn(__fmul_rn(w.a, dx), QML_CAST(float, s0)), __fmul_rn(__fmul_rn(w.b, dx), QML_CAST(float, s1)));
    else if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
        // d1 * sum q x - m1 * sum x: sum x = xs (the group's input codes times dx)
        return __fsub_rn(__fmul_rn(__fmul_rn(w.a, dx), QML_CAST(float, s0 + s1)), __fmul_rn(w.b, xs));
    else
        return __fmul_rn(__fmul_rn(w.a, dx), QML_CAST(float, s0 + s1));
}

//------------------------------------------------------------
//Func : gscale_int
//gscale with the 16-value scales of Q3_K / Q6_K applied to the integer sums first (ia s0 + ib s1, exact in int32), then
//one fp32 product: fewer fp32 steps, other rounding than gscale (the tensor-core path's own order)
//  in: w; s0, s1; dx; xs
// out: sum of w_i x_i over the group
//------------------------------------------------------------
template <int T> __device__ __forceinline__ float gscale_int(const gw_t & w, int s0, int s1, float dx, float xs)
{
    if constexpr (T == QML_TENSOR_T_Q6_K || T == QML_TENSOR_T_Q3_K || T == QML_TENSOR_T_Q3_KR)
        return __fmul_rn(__fmul_rn(w.a, dx), QML_CAST(float, w.ia * s0 + w.ib * s1));
    else
        return gscale<T>(w, s0, s1, dx, xs);
}

//------------------------------------------------------------
//Func : gdotc
//a decoded group times a 32-value group of int8 inputs (one scale dx; xs = dx * sum of the codes): the integer sums exact
//(dp4a, any order), then the block's scales in fp32 in a fixed order (gscale)
//  in: w — gdec of the group; xq — 8 words of int8 inputs; dx; xs
// out: sum of w_i x_i over the group
//------------------------------------------------------------
template <int T> __device__ __forceinline__ float gdotc(const gw_t & w, const int * xq, float dx, float xs)
{
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++)
        s0 = __dp4a(QML_CAST(int, w.c[i]), xq[i], s0), s1 = __dp4a(QML_CAST(int, w.c[4 + i]), xq[4 + i], s1);
    return gscale<T>(w, s0, s1, dx, xs);
}

//------------------------------------------------------------
//Func : gdot
//one 32-value group of a block row times a 32-value group of int8 inputs: gdotc(gdec(...))
//  in: T — QML_TENSOR_T_* (quantized types); blk; p0 — first value in the block (multiple of 32); xq — 8 words of int8 inputs;
//      dx; xs
// out: sum of w_i x_i over the group
//------------------------------------------------------------
template <int T, bool G = true> __device__ __forceinline__ float gdot(const uint8_t * blk, uint32_t p0, const int * xq, float dx, float xs)
{
    return gdotc<T>(gdec<T, G>(blk, p0), xq, dx, xs);
}

//------------------------------------------------------------
//Func : quant32
//one 32-value group of fp32 inputs as int8 codes, as ggml's q8_1: d = max |x| / 127, q = round(x / d), s = d * sum q
//(called by the 32 lanes of a warp, one value each)
//  in: v — this lane's value; lane; q (out) — this lane's code; d, s (out) — the group's scale and sum (every lane)
// out: none
//------------------------------------------------------------
__device__ __forceinline__ void quant32(float v, int lane, int8_t & q, float & d, float & s)
{
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    d = a / 127.0f;
    const int qi = a == 0.0f ? 0 : QML_CAST(int, roundf(v / d));
    q = QML_CAST(int8_t, qi);
    int sum = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    s = __fmul_rn(d, QML_CAST(float, sum));
    QML_CAST(void, lane);
}
} // namespace

#endif // QML_TENSOR_DECODE_CUH
