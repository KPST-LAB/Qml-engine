// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu_avx2.cpp — AVX2 tier: 8-wide argmax, 32-byte ASCII scan, 8-wide exp + sum, 8-wide stored-KV
// int8 encode / decode (F16C);
// vpshufb Hamming distances; CRC from the SSE4.2 tier (built when the compiler accepts avx2, and the SSE4.2 tier is built)

#include "common/cpu/qml_cpu_internal.h"

#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace
{
__attribute__((target("avx2")))
//------------------------------------------------------------
//Func : argmax_avx2
//two passes: maximum with 8-wide max (4 accumulators), then the first lane equal to it
//  in: v, n — values (finite)
// out: index of the largest (first on ties)
//------------------------------------------------------------
int32_t argmax_avx2(const float * v, uint32_t n)
{
    uint32_t i = 0;
    float m = v[0];
    if (n >= 32)
    {
        __m256 a = _mm256_loadu_ps(v), b = _mm256_loadu_ps(v + 8), c = _mm256_loadu_ps(v + 16), d = _mm256_loadu_ps(v + 24);
        for (i = 32; i + 32 <= n; i += 32)
        {
            a = _mm256_max_ps(a, _mm256_loadu_ps(v + i));
            b = _mm256_max_ps(b, _mm256_loadu_ps(v + i + 8));
            c = _mm256_max_ps(c, _mm256_loadu_ps(v + i + 16));
            d = _mm256_max_ps(d, _mm256_loadu_ps(v + i + 24));
        }
        a = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
        float lanes[8];
        _mm256_storeu_ps(lanes, a);
        for (float x : lanes)
            m = x > m ? x : m;
    }
    for (; i < n; i++)
        m = v[i] > m ? v[i] : m;
    const __m256 mv = _mm256_set1_ps(m);
    for (i = 0; i + 8 <= n; i += 8)
    {
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), mv, _CMP_EQ_OQ));
        if (mask)
            return QML_CAST(int32_t, i + QML_CAST(uint32_t, __builtin_ctz(QML_CAST(unsigned, mask))));
    }
    for (; i < n; i++)
        if (QML_FLOAT_EQ(v[i], m))
            return QML_CAST(int32_t, i);
    return 0;
}

//------------------------------------------------------------
//Func : copy_crc32c_avx2
//copy in 64 KiB steps (glibc memcpy), CRC of each step while it is in cache. A one-pass loop (three 4 KiB streams, each
//32-byte load stored and its words fed to three crc32 chains) was slower on the i7-5820K: 64 MiB 5.5 against 6.1 GB/s
//(lane extracts or L1 reloads), 256 KiB 9.0 - 11.4 against 10.0 (2026-11-19)
//  in: state; dst, src, n — copy
// out: running state
//------------------------------------------------------------
uint32_t copy_crc32c_avx2(uint32_t state, void * dst, const void * src, size_t n)
{
    uint32_t c = state;
    const size_t step = 64 * 1024;
    for (size_t off = 0; off < n; off += step)
    {
        const size_t k = n - off < step ? n - off : step;
        memcpy(QML_PTR_CAST(uint8_t *, dst) + off, QML_PTR_CAST(const uint8_t *, src) + off, k);
        c = qml_cpu_crc32c_sse42(c, QML_PTR_CAST(const uint8_t *, dst) + off, k);
    }
    return c;
}

__attribute__((target("avx2,popcnt")))
//------------------------------------------------------------
//Func : hamming_avx2
//rows of four words and more: xor with q, popcount per byte by two 16-entry lookups (vpshufb on the low and high
//nibbles), byte sums per 64-bit lane (vpsadbw), the lanes added at the end; other widths on the POPCNT tier's loop
//  in: codes, n_rows, words, q; out (out) — distances
// out: none
//------------------------------------------------------------
void hamming_avx2(const uint64_t * codes, size_t n_rows, uint32_t words, const uint64_t * q, uint32_t * out)
{
    if (words < 4)
        return qml_cpu_hamming_rows_popcnt(codes, n_rows, words, q, out);
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0f), zero = _mm256_setzero_si256();
    const uint32_t w4 = words / 4 * 4;
    for (size_t r = 0; r < n_rows; r++)
    {
        const uint64_t * row = codes + r * words;
        __m256i acc = zero;
        for (uint32_t w = 0; w < w4; w += 4)
        {
            const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(QML_CAST(const __m256i *, QML_CAST(const void *, row + w))), _mm256_loadu_si256(QML_CAST(const __m256i *, QML_CAST(const void *, q + w))));
            const __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, low)),
                                                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, zero));
        }
        uint32_t dsum = QML_CAST(uint32_t, _mm256_extract_epi64(acc, 0) + _mm256_extract_epi64(acc, 1) + _mm256_extract_epi64(acc, 2) +
                                    _mm256_extract_epi64(acc, 3));
        for (uint32_t w = w4; w < words; w++)
            dsum += QML_CAST(uint32_t, __builtin_popcountll(row[w] ^ q[w]));
        out[r] = dsum;
    }
}
//------------------------------------------------------------
//Func : dot_avx2
//  in: a, b, n — vectors
// out: dot product: lanes 0-3 and 4-7 in two registers, products in double (exact), the tail in its lanes
//------------------------------------------------------------
__attribute__((target("avx2"))) double dot_avx2(const float * a, const float * b, uint32_t n)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    uint32_t k = 0;
    for (; k + 8 <= n; k += 8)
    {
        const __m256 x = _mm256_loadu_ps(a + k), y = _mm256_loadu_ps(b + k);
        lo = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(x)), _mm256_cvtps_pd(_mm256_castps256_ps128(y))));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(y, 1))));
    }
    double l[8];
    _mm256_storeu_pd(l, lo);
    _mm256_storeu_pd(l + 4, hi);
    for (; k < n; k++)
        l[k % 8] += QML_CAST(double, a[k]) * QML_CAST(double, b[k]);
    return qml_cpu_reduce8(l);
}

} // namespace

__attribute__((target("avx2")))
//------------------------------------------------------------
//Func : qml_cpu_ascii_run_avx2
//length of the all-ASCII prefix, 32 bytes per step (vpmovmskb of the sign bits)
//  in: s, n — bytes
// out: bytes before the first non-ASCII byte
//------------------------------------------------------------
size_t qml_cpu_ascii_run_avx2(const uint8_t * s, size_t n)
{
    size_t i = 0;
    while (i + 32 <= n)
    {
        __m256i v = _mm256_loadu_si256(QML_CAST(const __m256i *, QML_CAST(const void *, s + i)));
        uint32_t m = QML_CAST(uint32_t, _mm256_movemask_epi8(v));
        if (m)
            return i + QML_CAST(size_t, __builtin_ctz(m));
        i += 32;
    }
    return i + qml_cpu_ascii_run_scalar(s + i, n - i);
}

__attribute__((target("avx2")))
//------------------------------------------------------------
//Func : exp_sum_avx2
//8 lanes of the scalar tier's e^x (same polynomial, no FMA so the results equal it within rounding);
//sums in double, two accumulators
//  in: v, n; vmax; inv_t; out (out)
// out: sum of out
//------------------------------------------------------------
static double exp_sum_avx2(const float * v, uint32_t n, float vmax, float inv_t, float * out)
{
    const __m256 vm = _mm256_set1_ps(vmax), it = _mm256_set1_ps(inv_t), lo = _mm256_set1_ps(-87.0f),
                 l2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c5 = _mm256_set1_ps(1.8775767e-3f), c4 = _mm256_set1_ps(8.9893397e-3f), c3 = _mm256_set1_ps(5.5826318e-2f),
                 c2 = _mm256_set1_ps(2.4015361e-1f), c1 = _mm256_set1_ps(6.9315308e-1f), c0 = _mm256_set1_ps(9.9999994e-1f);
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
    {
        const __m256 x = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + i), vm), it);
        const __m256 keep = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
        const __m256 t = _mm256_mul_ps(_mm256_max_ps(x, lo), l2e);
        const __m256 fl = _mm256_floor_ps(t);
        const __m256 f = _mm256_sub_ps(t, fl);
        __m256 q = _mm256_add_ps(_mm256_mul_ps(c5, f), c4);
        q = _mm256_add_ps(_mm256_mul_ps(q, f), c3);
        q = _mm256_add_ps(_mm256_mul_ps(q, f), c2);
        q = _mm256_add_ps(_mm256_mul_ps(q, f), c1);
        q = _mm256_add_ps(_mm256_mul_ps(q, f), c0);
        const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fl), _mm256_set1_epi32(127)), 23);
        const __m256 r = _mm256_and_ps(_mm256_mul_ps(q, _mm256_castsi256_ps(e)), keep);
        _mm256_storeu_ps(out + i, r);
        s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(r)));
        s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1)));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(s0, s1));
    double s = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    if (i < n)
        s += qml_cpu_exp_sum_scalar(v + i, n - i, vmax, inv_t, out + i);
    return s;
}

//------------------------------------------------------------
//Func : qml_cpu_kv_int8_enc_avx2
//absmax over 8 values per step, then round(x * (1 / scale)) to nearest even, clamped, packed to int8; the tail and
//the scale as the scalar tier computes them
//  in: x, w; q (out), scale (out)
// out: none
//------------------------------------------------------------
__attribute__((target("avx2,f16c")))
void qml_cpu_kv_int8_enc_avx2(const uint16_t * x, uint32_t w, int8_t * q, uint16_t * scale)
{
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vm = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= w; i += 8)
        vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_cvtph_ps(_mm_loadu_si128(QML_CAST(const __m128i *, QML_CAST(const void *, x + i)))), absm));
    float lanes[8];
    _mm256_storeu_ps(lanes, vm);
    float a = 0.0f;
    for (int k = 0; k < 8; k++)
        a = lanes[k] > a ? lanes[k] : a;
    for (; i < w; i++)
    {
        const float v = std::fabs(qml_cpu_f16_to_f32(x[i]));
        a = v > a ? v : a;
    }
    const uint16_t s16 = qml_cpu_f32_to_f16(a / 127.0f);
    const float s = qml_cpu_f16_to_f32(s16);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    const __m256 vi = _mm256_set1_ps(inv), hi = _mm256_set1_ps(127.0f), lo = _mm256_set1_ps(-127.0f);
    i = 0;
    for (; i + 8 <= w; i += 8)
    {
        __m256 v = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(QML_CAST(const __m128i *, QML_CAST(const void *, x + i)))), vi);
        v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
        const __m256i n32 = _mm256_cvtps_epi32(v);
        const __m128i n16 = _mm_packs_epi32(_mm256_castsi256_si128(n32), _mm256_extracti128_si256(n32, 1));
        _mm_storel_epi64(QML_CAST(__m128i *, QML_CAST(void *, q + i)), _mm_packs_epi16(n16, n16));
    }
    for (; i < w; i++)
    {
        float v = std::nearbyint(qml_cpu_f16_to_f32(x[i]) * inv);
        v = v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v;
        q[i] = QML_CAST(int8_t, v);
    }
    *scale = s16;
}

//------------------------------------------------------------
//Func : qml_cpu_kv_int8_dec_avx2
//  in: q, w; scale; x (out)
// out: none
//------------------------------------------------------------
__attribute__((target("avx2,f16c")))
void qml_cpu_kv_int8_dec_avx2(const int8_t * q, uint32_t w, uint16_t scale, uint16_t * x)
{
    const float s = qml_cpu_f16_to_f32(scale);
    const __m256 vs = _mm256_set1_ps(s);
    uint32_t i = 0;
    for (; i + 8 <= w; i += 8)
    {
        const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(QML_CAST(const __m128i *, QML_CAST(const void *, q + i))))), vs);
        _mm_storeu_si128(QML_CAST(__m128i *, QML_CAST(void *, x + i)), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    for (; i < w; i++)
        x[i] = qml_cpu_f32_to_f16(QML_CAST(float, q[i]) * s);
}

extern const qml_cpu_ops_t k_qml_cpu_avx2 = {
    "avx2", QML_CPU_AVX2, qml_cpu_crc32c_sse42, copy_crc32c_avx2, argmax_avx2, qml_cpu_ascii_run_avx2, exp_sum_avx2,
    qml_cpu_kv_int8_enc_avx2, qml_cpu_kv_int8_dec_avx2, dot_avx2, hamming_avx2,
};
