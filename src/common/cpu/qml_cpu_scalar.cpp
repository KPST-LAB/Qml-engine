// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu_scalar.cpp — scalar tier: the reference every wider tier must equal

#include "common/cpu/qml_cpu_internal.h"

#include <cmath>
#include <cstring>

namespace
{
uint32_t g_crc_table[256];

//------------------------------------------------------------
//Func : crc_table_init
//fills the CRC-32C byte table (Castagnoli, reflected 0x82F63B78)
//  in: (none)
// out: none (g_crc_table)
//------------------------------------------------------------
void crc_table_init()
{
    for (uint32_t i = 0; i < 256; i++)
    {
        uint32_t c = i;
        for (int k = 0; k < 8; k++)
            c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;
        g_crc_table[i] = c;
    }
}

//------------------------------------------------------------
//Func : crc32c_scalar
//CRC-32C by byte table
//  in: state — running state; data, n — bytes
// out: running state
//------------------------------------------------------------
uint32_t crc32c_scalar(uint32_t state, const void * data, size_t n)
{
    static bool init = (crc_table_init(), true);
    (void) init;
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    for (size_t i = 0; i < n; i++)
        state = g_crc_table[(state ^ p[i]) & 0xff] ^ (state >> 8);
    return state;
}

//------------------------------------------------------------
//Func : copy_crc32c_scalar
//  in: state; dst, src, n — copy
// out: running state over the copied bytes
//------------------------------------------------------------
uint32_t copy_crc32c_scalar(uint32_t state, void * dst, const void * src, size_t n)
{
    memcpy(dst, src, n);
    return crc32c_scalar(state, dst, n);
}

//------------------------------------------------------------
//Func : crc32c_mulmod
//product of two polynomials modulo the CRC-32C polynomial (bit-reflected,
//bit 31 = x^0), zlib multmodp
//  in: a, b — reflected polynomials
// out: a * b mod P
//------------------------------------------------------------
uint32_t crc32c_mulmod(uint32_t a, uint32_t b)
{
    uint32_t m = 1u << 31, p = 0;
    for (;;)
    {
        if (a & m)
        {
            p ^= b;
            if ((a & (m - 1)) == 0)
                break;
        }
        m >>= 1;
        b = (b & 1) ? (b >> 1) ^ 0x82F63B78u : b >> 1;
    }
    return p;
}
} // namespace

//------------------------------------------------------------
//Func : qml_cpu_crc32c_xpow
//  in: n — exponent
// out: x^n mod P (reflected)
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_xpow(uint64_t n)
{
    uint32_t r = 1u << 31, sq = 1u << 30;   // x^0, x^1
    while (n)
    {
        if (n & 1)
            r = crc32c_mulmod(r, sq);
        sq = crc32c_mulmod(sq, sq);
        n >>= 1;
    }
    return r;
}

//------------------------------------------------------------
//Func : qml_cpu_crc32c_combine
//the running state over A followed by B from the state over A and B's state started from 0 (the raw state is
//linear: state(A B) = state(A) x^(8 |B|) + state0(B))
//  in: a — running state over A; b0 — state over B from 0; len_b — bytes of B
// out: running state over A then B
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_combine(uint32_t a, uint32_t b0, uint64_t len_b)
{
    return (a ? crc32c_mulmod(a, qml_cpu_crc32c_xpow(8 * len_b)) : 0) ^ b0;
}

//------------------------------------------------------------
//Func : qml_cpu_argmax_scalar
//  in: v, n — values
// out: index of the largest (first on ties)
//------------------------------------------------------------
int32_t qml_cpu_argmax_scalar(const float * v, uint32_t n)
{
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return QML_CAST(int32_t, b);
}

//------------------------------------------------------------
//Func : qml_cpu_ascii_run_scalar
//  in: s, n — bytes
// out: all-ASCII prefix length
//------------------------------------------------------------
size_t qml_cpu_ascii_run_scalar(const uint8_t * s, size_t n)
{
    size_t i = 0;
    while (i < n && s[i] < 0x80)
        i++;
    return i;
}

//------------------------------------------------------------
//Func : qml_cpu_exp_sum_scalar
//e^x for x <= 0 as 2^(x log2 e): exponent bits plus a degree-5 polynomial for 2^f, f in [0, 1)
//(relative error below 2e-6 for x >= -30, mostly the float rounding of x log2 e); four sums in
//flight so the additions do not wait on each other
//  in: v, n; vmax; inv_t; out (out)
// out: sum of out
//------------------------------------------------------------
double qml_cpu_exp_sum_scalar(const float * v, uint32_t n, float vmax, float inv_t, float * out)
{
    auto fexp = [](float x) {
        if (!(x >= -87.0f))
            return 0.0f;
        const float t = x * 1.44269504088896341f;
        int32_t i = QML_CAST(int32_t, t);
        i -= t < QML_CAST(float, i);
        const float f = t - QML_CAST(float, i);
        float q = 1.8775767e-3f;
        q = q * f + 8.9893397e-3f;
        q = q * f + 5.5826318e-2f;
        q = q * f + 2.4015361e-1f;
        q = q * f + 6.9315308e-1f;
        q = q * f + 9.9999994e-1f;
        const int32_t e = (i + 127) << 23;
        float sc;
        memcpy(&sc, &e, sizeof sc);
        return q * sc;
    };
    double s[4] = { 0, 0, 0, 0 };
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        for (int j = 0; j < 4; j++)
        {
            out[i + QML_CAST(uint32_t, j)] = fexp((v[i + QML_CAST(uint32_t, j)] - vmax) * inv_t);
            s[j] += QML_CAST(double, out[i + QML_CAST(uint32_t, j)]);
        }
    for (; i < n; i++)
    {
        out[i] = fexp((v[i] - vmax) * inv_t);
        s[0] += QML_CAST(double, out[i]);
    }
    return (s[0] + s[1]) + (s[2] + s[3]);
}

//------------------------------------------------------------
//Func : qml_cpu_f16_to_f32
//  in: h — fp16 bits
// out: value (exact)
//------------------------------------------------------------
float qml_cpu_f16_to_f32(uint16_t h)
{
    const uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0x1F)
        bits = sign | 0x7F800000u | (man << 13);                     // inf / NaN
    else if (exp)
        bits = sign | ((exp + 112) << 23) | (man << 13);             // normal: exponent bias 15 -> 127
    else if (!man)
        bits = sign;                                                 // zero
    else
    {
        // subnormal: normalize
        uint32_t e = 113, m = man;
        while (!(m & 0x400u))
        {
            m <<= 1;
            e--;
        }
        bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

//------------------------------------------------------------
//Func : qml_cpu_f32_to_f16
//  in: f — value
// out: fp16 bits, round to nearest even (overflow: inf; NaN: quiet NaN)
//------------------------------------------------------------
uint16_t qml_cpu_f32_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint16_t sign = QML_CAST(uint16_t, (x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u)
        return QML_CAST(uint16_t, sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u | ((ax >> 13) & 0x3FFu) : 0));
    if (ax >= 0x477FF000u)
        return QML_CAST(uint16_t, sign | 0x7C00u);                          // rounds past 65504: inf
    if (ax < 0x38800000u)
    {
        // fp16 subnormal or zero: the value in units of 2^-24, rounded to nearest even
        if (ax < 0x33000000u)
            return sign;                                             // below half of the smallest subnormal
        const uint32_t e = ax >> 23, m = (ax & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126 - e;                              // 2^(e-127) * m/2^23 / 2^-24 = m >> (126 - e)
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1)))
            r++;
        return QML_CAST(uint16_t, sign | r);
    }
    // normal: rebias the exponent, round the 13 dropped mantissa bits to nearest even (a carry may raise the exponent)
    uint32_t r = ((ax >> 13) - (112u << 10));
    const uint32_t rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1)))
        r++;
    return QML_CAST(uint16_t, sign | r);
}

//------------------------------------------------------------
//Func : qml_cpu_kv_int8_enc_scalar
//  in: x, w — fp16 values; q (out), scale (out)
// out: none
//------------------------------------------------------------
void qml_cpu_kv_int8_enc_scalar(const uint16_t * x, uint32_t w, int8_t * q, uint16_t * scale)
{
    float a = 0.0f;
    for (uint32_t i = 0; i < w; i++)
        a = std::fmax(a, std::fabs(qml_cpu_f16_to_f32(x[i])));
    // the scale as stored quantizes: decoding then encoding again gives the same bytes
    const uint16_t s16 = qml_cpu_f32_to_f16(a / 127.0f);
    const float s = qml_cpu_f16_to_f32(s16);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (uint32_t i = 0; i < w; i++)
    {
        float v = std::nearbyint(qml_cpu_f16_to_f32(x[i]) * inv);
        v = v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v;
        q[i] = QML_CAST(int8_t, v);
    }
    *scale = s16;
}

//------------------------------------------------------------
//Func : qml_cpu_kv_int8_dec_scalar
//  in: q, w; scale; x (out)
// out: none
//------------------------------------------------------------
void qml_cpu_kv_int8_dec_scalar(const int8_t * q, uint32_t w, uint16_t scale, uint16_t * x)
{
    const float s = qml_cpu_f16_to_f32(scale);
    for (uint32_t i = 0; i < w; i++)
        x[i] = qml_cpu_f32_to_f16(QML_CAST(float, q[i]) * s);
}

//------------------------------------------------------------
//Func : qml_cpu_dot_f32_scalar
//  in: a, b, n — vectors
// out: dot product, lanes as the vector tiers
//------------------------------------------------------------
double qml_cpu_dot_f32_scalar(const float * a, const float * b, uint32_t n)
{
    double l[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint32_t k = 0; k < n; k++)
        l[k % 8] += QML_CAST(double, a[k]) * QML_CAST(double, b[k]);
    return qml_cpu_reduce8(l);
}

//------------------------------------------------------------
//Func : qml_cpu_hamming_rows_scalar
//  in: codes, n_rows, words, q; out (out) — distances
// out: none
//------------------------------------------------------------
void qml_cpu_hamming_rows_scalar(const uint64_t * codes, size_t n_rows, uint32_t words, const uint64_t * q, uint32_t * out)
{
    for (size_t r = 0; r < n_rows; r++)
    {
        uint32_t d = 0;
        for (uint32_t w = 0; w < words; w++)
            d += QML_CAST(uint32_t, __builtin_popcountll(codes[r * words + w] ^ q[w]));
        out[r] = d;
    }
}

extern const qml_cpu_ops_t k_qml_cpu_scalar = {
    "scalar", QML_CPU_SCALAR, crc32c_scalar, copy_crc32c_scalar, qml_cpu_argmax_scalar, qml_cpu_ascii_run_scalar,
    qml_cpu_exp_sum_scalar, qml_cpu_kv_int8_enc_scalar, qml_cpu_kv_int8_dec_scalar, qml_cpu_dot_f32_scalar,
    qml_cpu_hamming_rows_scalar,
};
