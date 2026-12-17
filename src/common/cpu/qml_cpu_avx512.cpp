// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu_avx512.cpp — AVX-512 tier (built when the compiler accepts
// avx512f,avx512bw,avx512vl,vpclmulqdq; chosen on Sapphire Rapids / Granite
// Rapids class CPUs, e.g. the H200 and B200 hosts)
//
// CRC-32C by carry-less folding (Intel, "Fast CRC Computation for Generic
// Polynomials Using PCLMULQDQ"), 4 zmm = 16 lanes of 128 bits = 256 bytes per
// step. Reflected bit order: a 64-bit lane r stands for R(x) = sum r_i x^(63-i),
// and clmul(r, s) stands for x * R * S. A 128-bit block followed by D more bits
// contributes (A x^64 + B) x^D (A = first 8 bytes); folding it into a 128-bit
// value at the end is clmul(A, x^(64+D-1)) ^ clmul(B, x^(D-1)) with the
// constants x^e mod P as reflected 32-bit values placed in bits 32..63
// (computed at first use from qml_cpu_crc32c_xpow, no hand-written constants).
// The folded 16 bytes have the CRC of everything folded, so the crc32
// instruction over them gives the state; the tail (< 256 B) and short inputs
// go through the SSE4.2 tier.

#include "common/cpu/qml_cpu_internal.h"

#include <cstring>
#include <immintrin.h>

namespace
{
//------------------------------------------------------------
//Type : fold_k_t — 128-bit folding constants, as lanes
//------------------------------------------------------------
struct fold_k_t
{
    uint64_t k256[2];      // D = 2048 bits: a zmm lane folded one 256-byte step forward
    uint64_t k64[2];       // D = 512 bits: one zmm into the next
    uint64_t kred[8];      // lanes 0..2 of the last zmm folded by 384 / 256 / 128 bits; lane 3 kept (0)
};

//------------------------------------------------------------
//Func : kpair
//  in: d — fold distance in bits; out (out) — lane {x^(64+d-1), x^(d-1)} mod P in bits 32..63
// out: none
//------------------------------------------------------------
void kpair(uint64_t d, uint64_t * out)
{
    out[0] = QML_CAST(uint64_t, qml_cpu_crc32c_xpow(64 + d - 1)) << 32;
    out[1] = QML_CAST(uint64_t, qml_cpu_crc32c_xpow(d - 1)) << 32;
}

//------------------------------------------------------------
//Func : fold_k
//folding constants, computed once
//  in: (none)
// out: constants
//------------------------------------------------------------
const fold_k_t * fold_k()
{
    static const fold_k_t k = [] {
        fold_k_t f;
        memset(&f, 0, sizeof f);
        kpair(2048, f.k256);
        kpair(512, f.k64);
        kpair(384, f.kred + 0);
        kpair(256, f.kred + 2);
        kpair(128, f.kred + 4);
        return f;
    }();
    return &k;
}

__attribute__((target("avx512f,avx512bw,avx512vl,vpclmulqdq,pclmul,sse4.2")))
//------------------------------------------------------------
//Func : fold
//  in: x — 4 lanes; k — constants per lane; d — data the folded lanes land on
// out: clmul(x.lo, k.lo) ^ clmul(x.hi, k.hi) ^ d, per lane
//------------------------------------------------------------
inline __m512i fold(__m512i x, __m512i k, __m512i d)
{
    return _mm512_ternarylogic_epi64(_mm512_clmulepi64_epi128(x, k, 0x00), _mm512_clmulepi64_epi128(x, k, 0x11), d, 0x96);
}

__attribute__((target("avx512f,avx512bw,avx512vl,vpclmulqdq,pclmul,sse4.2")))
//------------------------------------------------------------
//Func : crc_fold
//folds >= 256 bytes (whole 256-byte steps); copies them to dst too when dst is set
//  in: state — running state; src — bytes; steps — 256-byte steps (>= 1); dst — copy target or NULL
// out: running state after steps * 256 bytes
//------------------------------------------------------------
uint32_t crc_fold(uint32_t state, const uint8_t * src, size_t steps, uint8_t * dst)
{
    const fold_k_t * k = fold_k();
    __m512i x0 = _mm512_loadu_si512(src), x1 = _mm512_loadu_si512(src + 64), x2 = _mm512_loadu_si512(src + 128),
            x3 = _mm512_loadu_si512(src + 192);
    if (dst)
    {
        _mm512_storeu_si512(dst, x0);
        _mm512_storeu_si512(dst + 64, x1);
        _mm512_storeu_si512(dst + 128, x2);
        _mm512_storeu_si512(dst + 192, x3);
        dst += 256;
    }
    // the running state enters as the first 32 bits of the message
    x0 = _mm512_xor_si512(x0, _mm512_castsi128_si512(_mm_cvtsi32_si128(QML_CAST(int, state))));
    src += 256;
    const __m512i k256 = _mm512_broadcast_i32x4(_mm_loadu_si128(QML_CAST(const __m128i *, QML_CAST(const void *, k->k256))));
    for (size_t s = 1; s < steps; s++)
    {
        const __m512i d0 = _mm512_loadu_si512(src), d1 = _mm512_loadu_si512(src + 64), d2 = _mm512_loadu_si512(src + 128),
                      d3 = _mm512_loadu_si512(src + 192);
        if (dst)
        {
            _mm512_storeu_si512(dst, d0);
            _mm512_storeu_si512(dst + 64, d1);
            _mm512_storeu_si512(dst + 128, d2);
            _mm512_storeu_si512(dst + 192, d3);
            dst += 256;
        }
        x0 = fold(x0, k256, d0);
        x1 = fold(x1, k256, d1);
        x2 = fold(x2, k256, d2);
        x3 = fold(x3, k256, d3);
        src += 256;
    }
    // 16 lanes -> 4 (each zmm 64 bytes ahead of the previous one) -> 1
    const __m512i k64 = _mm512_broadcast_i32x4(_mm_loadu_si128(QML_CAST(const __m128i *, QML_CAST(const void *, k->k64))));
    x1 = fold(x0, k64, x1);
    x2 = fold(x1, k64, x2);
    x3 = fold(x2, k64, x3);
    const __m512i kred = _mm512_loadu_si512(k->kred);
    const __m512i t = fold(x3, kred, _mm512_maskz_mov_epi64(0xC0, x3));      // lane 3 enters unfolded
    const __m256i h = _mm256_xor_si256(_mm512_castsi512_si256(t), _mm512_extracti64x4_epi64(t, 1));
    const __m128i f = _mm_xor_si128(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    uint64_t c = _mm_crc32_u64(0, QML_CAST(uint64_t, _mm_cvtsi128_si64(f)));
    c = _mm_crc32_u64(c, QML_CAST(uint64_t, _mm_extract_epi64(f, 1)));
    return QML_CAST(uint32_t, c);
}

//------------------------------------------------------------
//Func : crc32c_avx512
//  in: state — running state; data, n — bytes
// out: running state (folding for 256-byte steps when n >= 1 KiB, SSE4.2 tier for the rest)
//------------------------------------------------------------
uint32_t crc32c_avx512(uint32_t state, const void * data, size_t n)
{
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    if (n < 1024)
        return qml_cpu_crc32c_sse42(state, p, n);
    const size_t steps = n / 256;
    state = crc_fold(state, p, steps, nullptr);
    return qml_cpu_crc32c_sse42(state, p + steps * 256, n - steps * 256);
}

//------------------------------------------------------------
//Func : copy_crc32c_avx512
//one pass: every 64-byte load is stored to dst and folded into the CRC
//  in: state; dst, src, n — copy
// out: running state over the copied bytes
//------------------------------------------------------------
uint32_t copy_crc32c_avx512(uint32_t state, void * dst, const void * src, size_t n)
{
    const uint8_t * s = QML_PTR_CAST(const uint8_t *, src);
    uint8_t * d = QML_PTR_CAST(uint8_t *, dst);
    if (n < 1024)
    {
        memcpy(d, s, n);
        return qml_cpu_crc32c_sse42(state, d, n);
    }
    const size_t steps = n / 256, done = steps * 256;
    state = crc_fold(state, s, steps, d);
    memcpy(d + done, s + done, n - done);
    return qml_cpu_crc32c_sse42(state, d + done, n - done);
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
//------------------------------------------------------------
//Func : argmax_avx512
//two passes: 16-wide maximum (4 accumulators), then the first lane equal to it
//  in: v, n — values (finite)
// out: index of the largest (first on ties)
//------------------------------------------------------------
int32_t argmax_avx512(const float * v, uint32_t n)
{
    uint32_t i = 0;
    float m = v[0];
    if (n >= 64)
    {
        __m512 a = _mm512_loadu_ps(v), b = _mm512_loadu_ps(v + 16), c = _mm512_loadu_ps(v + 32), d = _mm512_loadu_ps(v + 48);
        for (i = 64; i + 64 <= n; i += 64)
        {
            a = _mm512_max_ps(a, _mm512_loadu_ps(v + i));
            b = _mm512_max_ps(b, _mm512_loadu_ps(v + i + 16));
            c = _mm512_max_ps(c, _mm512_loadu_ps(v + i + 32));
            d = _mm512_max_ps(d, _mm512_loadu_ps(v + i + 48));
        }
        const float r = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(a, b), _mm512_max_ps(c, d)));
        m = r > m ? r : m;
    }
    for (; i < n; i++)
        m = v[i] > m ? v[i] : m;
    const __m512 mv = _mm512_set1_ps(m);
    for (i = 0; i + 16 <= n; i += 16)
    {
        const __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(v + i), mv, _CMP_EQ_OQ);
        if (k)
            return QML_CAST(int32_t, i + QML_CAST(uint32_t, __builtin_ctz(QML_CAST(unsigned, k))));
    }
    for (; i < n; i++)
        if (QML_FLOAT_EQ(v[i], m))
            return QML_CAST(int32_t, i);
    return 0;
}

__attribute__((target("avx512f,avx512bw")))
//------------------------------------------------------------
//Func : ascii_run_avx512
//all-ASCII prefix, 64 bytes per step (sign bits as a mask)
//  in: s, n — bytes
// out: prefix length
//------------------------------------------------------------
size_t ascii_run_avx512(const uint8_t * s, size_t n)
{
    size_t i = 0;
    while (i + 64 <= n)
    {
        const uint64_t m = QML_CAST(uint64_t, _mm512_movepi8_mask(_mm512_loadu_si512(s + i)));
        if (m)
            return i + QML_CAST(size_t, __builtin_ctzll(m));
        i += 64;
    }
    return i + qml_cpu_ascii_run_scalar(s + i, n - i);
}
__attribute__((target("avx512f,avx512bw,avx512vl,vpclmulqdq")))
//------------------------------------------------------------
//Func : exp_sum_avx512
//16 lanes of the scalar tier's e^x (same polynomial, no FMA); sums in double
//  in: v, n; vmax; inv_t; out (out)
// out: sum of out
//------------------------------------------------------------
double exp_sum_avx512(const float * v, uint32_t n, float vmax, float inv_t, float * out)
{
    const __m512 vm = _mm512_set1_ps(vmax), it = _mm512_set1_ps(inv_t), lo = _mm512_set1_ps(-87.0f),
                 l2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c5 = _mm512_set1_ps(1.8775767e-3f), c4 = _mm512_set1_ps(8.9893397e-3f), c3 = _mm512_set1_ps(5.5826318e-2f),
                 c2 = _mm512_set1_ps(2.4015361e-1f), c1 = _mm512_set1_ps(6.9315308e-1f), c0 = _mm512_set1_ps(9.9999994e-1f);
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        const __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + i), vm), it);
        const __mmask16 keep = _mm512_cmp_ps_mask(x, lo, _CMP_GE_OQ);
        const __m512 t = _mm512_mul_ps(_mm512_max_ps(x, lo), l2e);
        const __m512 fl = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __m512 f = _mm512_sub_ps(t, fl);
        __m512 q = _mm512_add_ps(_mm512_mul_ps(c5, f), c4);
        q = _mm512_add_ps(_mm512_mul_ps(q, f), c3);
        q = _mm512_add_ps(_mm512_mul_ps(q, f), c2);
        q = _mm512_add_ps(_mm512_mul_ps(q, f), c1);
        q = _mm512_add_ps(_mm512_mul_ps(q, f), c0);
        const __m512i e = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(fl), _mm512_set1_epi32(127)), 23);
        const __m512 r = _mm512_maskz_mul_ps(keep, q, _mm512_castsi512_ps(e));
        _mm512_storeu_ps(out + i, r);
        s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(r)));
        s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(r), 1))));
    }
    double s = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    if (i < n)
        s += qml_cpu_exp_sum_scalar(v + i, n - i, vmax, inv_t, out + i);
    return s;
}
//------------------------------------------------------------
//Func : dot_avx512
//  in: a, b, n — vectors
// out: dot product: the eight lanes in one register, products in double (exact), the tail in its lanes
//------------------------------------------------------------
__attribute__((target("avx512f"))) double dot_avx512(const float * a, const float * b, uint32_t n)
{
    __m512d acc = _mm512_setzero_pd();
    uint32_t k = 0;
    for (; k + 8 <= n; k += 8)
        acc = _mm512_add_pd(acc, _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + k)), _mm512_cvtps_pd(_mm256_loadu_ps(b + k))));
    double l[8];
    _mm512_storeu_pd(l, acc);
    for (; k < n; k++)
        l[k % 8] += QML_CAST(double, a[k]) * QML_CAST(double, b[k]);
    return qml_cpu_reduce8(l);
}

//------------------------------------------------------------
//Func : hamming_vpopcnt
//  in: codes, n_rows, words (a multiple of 8), q; out (out) — distances (VPOPCNTQ, 8 words per step)
// out: none
//------------------------------------------------------------
__attribute__((target("avx512f,avx512vpopcntdq"))) void hamming_vpopcnt(const uint64_t * codes, size_t n_rows, uint32_t words,
                                                                        const uint64_t * q, uint32_t * out)
{
    for (size_t r = 0; r < n_rows; r++)
    {
        const uint64_t * c = codes + r * words;
        __m512i acc = _mm512_setzero_si512();
        for (uint32_t w = 0; w < words; w += 8)
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(c + w), _mm512_loadu_si512(q + w))));
        out[r] = QML_CAST(uint32_t, _mm512_reduce_add_epi64(acc));
    }
}

//------------------------------------------------------------
//Func : hamming_avx512
//VPOPCNTQ when the CPU has it (Ice Lake and later) and the codes are whole registers, otherwise POPCNT
//  in: codes, n_rows, words, q; out (out) — distances
// out: none
//------------------------------------------------------------
void hamming_avx512(const uint64_t * codes, size_t n_rows, uint32_t words, const uint64_t * q, uint32_t * out)
{
    static const bool vpop = __builtin_cpu_supports("avx512vpopcntdq");
    if (vpop && words % 8 == 0)
        hamming_vpopcnt(codes, n_rows, words, q, out);
    else
        qml_cpu_hamming_rows_popcnt(codes, n_rows, words, q, out);
}

} // namespace

extern const qml_cpu_ops_t k_qml_cpu_avx512 = {
    "avx512", QML_CPU_AVX512, crc32c_avx512, copy_crc32c_avx512, argmax_avx512, ascii_run_avx512, exp_sum_avx512,
    qml_cpu_kv_int8_enc_avx2, qml_cpu_kv_int8_dec_avx2, dot_avx512, hamming_avx512,
};
