// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu_armv8.cpp — ARMv8 tier (aarch64: Jetson AGX Orin): the CRC32C instruction in three streams merged
// with the PMULL carry-less multiply, the same scheme and the same bits as the SSE4.2 tier (built when the compiler
// accepts +crc+aes; the tier's place is QML_CPU_SSE42's, QML_CPU_ARMV8). The other kernels are the scalar tier's.

#include "common/cpu/qml_cpu_internal.h"

#include <arm_acle.h>
#include <arm_neon.h>
#include <cstring>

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

__attribute__((target("+crc+aes")))
//------------------------------------------------------------
//Func : crc32c_shift
//state advanced over zero bytes: PMULL by x^(8L-33) gives c*x^(8L-32) as a 64-bit reflected value (as PCLMULQDQ in the
//SSE4.2 tier); one crc32cx step multiplies by x^32 and reduces
//  in: c — state; k — x^(8L-33) mod P
// out: c * x^(8L) mod P
//------------------------------------------------------------
inline uint32_t crc32c_shift(uint32_t c, uint64_t k)
{
    const poly128_t p = vmull_p64(QML_CAST(poly64_t, c), QML_CAST(poly64_t, k));
    uint64_t lo;
    memcpy(&lo, &p, 8);
    return __crc32cd(0, lo);
}
} // namespace

__attribute__((target("+crc+aes")))
//------------------------------------------------------------
//Func : qml_cpu_crc32c_armv8
//CRC-32C with the CRC32C instruction. Large inputs run three independent chains over three blocks and merge them with
//crc32c_shift (qml_cpu_crc32c_sse42's scheme)
//  in: state — running state; data, n — bytes
// out: running state
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_armv8(uint32_t state, const void * data, size_t n)
{
    const uint8_t * p = QML_PTR_CAST(const uint8_t *, data);
    uint32_t c = state;
    while (n && (QML_PTR_CAST(uintptr_t, p) & 7))
    {
        c = __crc32cb(c, *p++);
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
            uint32_t c1 = 0, c2 = 0;
            for (size_t i = 0; i < t.len; i += 8)
            {
                uint64_t v0, v1, v2;
                memcpy(&v0, p + i, 8);
                memcpy(&v1, p1 + i, 8);
                memcpy(&v2, p2 + i, 8);
                c = __crc32cd(c, v0);
                c1 = __crc32cd(c1, v1);
                c2 = __crc32cd(c2, v2);
            }
            c = crc32c_shift(c, t.k2) ^ crc32c_shift(c1, t.k1) ^ c2;
            p += 3 * t.len;
            n -= 3 * t.len;
        }
    }
    while (n >= 8)
    {
        uint64_t v;
        memcpy(&v, p, 8);
        c = __crc32cd(c, v);
        p += 8;
        n -= 8;
    }
    while (n--)
        c = __crc32cb(c, *p++);
    return c;
}

namespace
{
//------------------------------------------------------------
//Func : copy_crc32c_armv8
//  in: state; dst, src, n — copy
// out: running state over the copied bytes (copy, then CRC of the copy while it is in cache)
//------------------------------------------------------------
uint32_t copy_crc32c_armv8(uint32_t state, void * dst, const void * src, size_t n)
{
    uint32_t c = state;
    const size_t step = 64 * 1024;                          // stays in L2 between the copy and the CRC
    for (size_t off = 0; off < n; off += step)
    {
        const size_t k = n - off < step ? n - off : step;
        memcpy(QML_PTR_CAST(uint8_t *, dst) + off, QML_PTR_CAST(const uint8_t *, src) + off, k);
        c = qml_cpu_crc32c_armv8(c, QML_PTR_CAST(const uint8_t *, dst) + off, k);
    }
    return c;
}
} // namespace

extern const qml_cpu_ops_t k_qml_cpu_armv8 = {
    "armv8", QML_CPU_ARMV8, qml_cpu_crc32c_armv8, copy_crc32c_armv8, qml_cpu_argmax_scalar, qml_cpu_ascii_run_scalar,
    qml_cpu_exp_sum_scalar, qml_cpu_kv_int8_enc_scalar, qml_cpu_kv_int8_dec_scalar, qml_cpu_dot_f32_scalar,
    qml_cpu_hamming_rows_scalar,
};
