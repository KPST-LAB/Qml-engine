// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu_sse42.cpp — SSE4.2 tier: crc32 instruction in three
// streams merged with PCLMULQDQ (built when the compiler accepts sse4.2,pclmul)

#include "common/cpu/qml_cpu_internal.h"

#include <cstring>
#include <nmmintrin.h>
#include <wmmintrin.h>

namespace
{
//------------------------------------------------------------
//Type : crc_block_t — block length of the 3-stream loop and its shift constants
//------------------------------------------------------------
struct crc_block_t
{
    size_t   len;      // bytes per stream
    uint64_t k1;       // x^(8*len - 33)  : shifts a state over len bytes
    uint64_t k2;       // x^(16*len - 33) : shifts a state over 2*len bytes
};

//------------------------------------------------------------
//Func : crc_blocks
//shift constants for the two block lengths, computed once
//  in: (none)
// out: blocks, longest first
//------------------------------------------------------------
const crc_block_t * crc_blocks()
{
    static const crc_block_t t[2] = {
        { 4096, qml_cpu_crc32c_xpow(8 * 4096 - 33), qml_cpu_crc32c_xpow(16 * 4096 - 33) },
        { 256,  qml_cpu_crc32c_xpow(8 * 256 - 33),  qml_cpu_crc32c_xpow(16 * 256 - 33) },
    };
    return t;
}

__attribute__((target("sse4.2,pclmul")))
//------------------------------------------------------------
//Func : crc32c_shift
//state advanced over zero bytes: clmul by x^(8L-33) gives c*x^(8L-32) as a
//64-bit reflected value; one crc32 step multiplies by x^32 and reduces
//  in: c — state; k — x^(8L-33) mod P
// out: c * x^(8L) mod P
//------------------------------------------------------------
inline uint32_t crc32c_shift(uint32_t c, uint64_t k)
{
    __m128i p = _mm_clmulepi64_si128(_mm_cvtsi32_si128(QML_CAST(int, c)), _mm_cvtsi64_si128(QML_CAST(long long, k)), 0x00);
    return QML_CAST(uint32_t, _mm_crc32_u64(0, QML_CAST(uint64_t, _mm_cvtsi128_si64(p))));
}

//------------------------------------------------------------
//Func : copy_crc32c_sse42
//  in: state; dst, src, n — copy
// out: running state over the copied bytes (copy, then CRC of the copy while it is in cache)
//------------------------------------------------------------
uint32_t copy_crc32c_sse42(uint32_t state, void * dst, const void * src, size_t n)
{
    uint32_t c = state;
    const size_t step = 64 * 1024;                          // stays in L2 between the copy and the CRC
    for (size_t off = 0; off < n; off += step)
    {
        const size_t k = n - off < step ? n - off : step;
        memcpy(QML_PTR_CAST(uint8_t *, dst) + off, QML_PTR_CAST(const uint8_t *, src) + off, k);
        c = qml_cpu_crc32c_sse42(c, QML_PTR_CAST(const uint8_t *, dst) + off, k);
    }
    return c;
}
} // namespace

__attribute__((target("sse4.2,pclmul")))
//------------------------------------------------------------
//Func : qml_cpu_crc32c_sse42
//CRC-32C with the crc32 instruction. Large inputs run three independent
//crc32q chains over three blocks (the instruction has 3-cycle latency and
//1-cycle throughput) and merge them with crc32c_shift; Linux
//crc32c-pcl-intel-asm_64.S uses the same scheme.
//  in: state — running state; data, n — bytes
// out: running state
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_sse42(uint32_t state, const void * data, size_t n)
{
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    uint64_t c = state;
    while (n && (QML_PTR_CAST(uintptr_t, p) & 7))
    {
        c = _mm_crc32_u8(QML_CAST(uint32_t, c), *p++);
        n--;
    }
    const crc_block_t * blocks = crc_blocks();
    for (int ti = 0; ti < 2; ti++)
    {
        const crc_block_t & t = blocks[ti];
        while (n >= 3 * t.len)
        {
            const uint8_t * p1 = p + t.len;
            const uint8_t * p2 = p + 2 * t.len;
            uint64_t c1 = 0, c2 = 0;
            for (size_t i = 0; i < t.len; i += 8)
            {
                uint64_t v0, v1, v2;
                memcpy(&v0, p + i, 8);
                memcpy(&v1, p1 + i, 8);
                memcpy(&v2, p2 + i, 8);
                c = _mm_crc32_u64(c, v0);
                c1 = _mm_crc32_u64(c1, v1);
                c2 = _mm_crc32_u64(c2, v2);
            }
            c = crc32c_shift(QML_CAST(uint32_t, c), t.k2) ^ crc32c_shift(QML_CAST(uint32_t, c1), t.k1) ^ QML_CAST(uint32_t, c2);
            p += 3 * t.len;
            n -= 3 * t.len;
        }
    }
    while (n >= 8)
    {
        uint64_t v;
        memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
        p += 8;
        n -= 8;
    }
    while (n--)
        c = _mm_crc32_u8(QML_CAST(uint32_t, c), *p++);
    return QML_CAST(uint32_t, c);
}

//------------------------------------------------------------
//Func : qml_cpu_hamming_rows_popcnt
//  in: codes, n_rows, words, q; out (out) — distances (POPCNT instruction)
// out: none
//------------------------------------------------------------
__attribute__((target("popcnt"))) void qml_cpu_hamming_rows_popcnt(const uint64_t * codes, size_t n_rows, uint32_t words,
                                                                   const uint64_t * q, uint32_t * out)
{
    for (size_t r = 0; r < n_rows; r++)
    {
        uint32_t d = 0;
        for (uint32_t w = 0; w < words; w++)
            d += QML_CAST(uint32_t, __builtin_popcountll(codes[r * words + w] ^ q[w]));
        out[r] = d;
    }
}

extern const qml_cpu_ops_t k_qml_cpu_sse42 = {
    "sse42", QML_CPU_SSE42, qml_cpu_crc32c_sse42, copy_crc32c_sse42, qml_cpu_argmax_scalar, qml_cpu_ascii_run_scalar,
    qml_cpu_exp_sum_scalar, qml_cpu_kv_int8_enc_scalar, qml_cpu_kv_int8_dec_scalar, qml_cpu_dot_f32_scalar,
    qml_cpu_hamming_rows_popcnt,
};
