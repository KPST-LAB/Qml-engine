// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu.h
//
// CPU extension interface. Byte-stream kernels (CRC-32C, copy + CRC, argmax,
// ASCII run) are implemented once per instruction-set tier, each tier in its
// own file, and called through one table chosen at run time:
//
//   tier     file                 instructions                         built when
//   scalar   qml_cpu_scalar.cpp   none (byte table, plain loops)        always
//   sse42    qml_cpu_sse42.cpp    SSE4.2 crc32, PCLMULQDQ              compiler accepts them (CMake check)
//   avx2     qml_cpu_avx2.cpp     + AVX2, BMI2, F16C                   compiler accepts them
//   avx512   qml_cpu_avx512.cpp   + AVX-512 F/BW/VL, VPCLMULQDQ        compiler accepts them
//   armv8    qml_cpu_armv8.cpp    aarch64 CRC32C, PMULL (sse42's place) compiler accepts +crc+aes (aarch64 builds)
//
// Compile time: CMake compiles a probe per tier and defines QML_CPU_HAVE_SSE42 /
// _AVX2 / _AVX512 only for the tiers the compiler can build; the other files
// are left out of the build. Functions carry target("...") attributes instead
// of file-wide -m flags, so no inline function from a shared header is ever
// compiled for a wider tier than the CPU that runs it.
// Run time: qml_cpu_ops() takes the widest built tier the CPU (and the OS,
// for the AVX-512 register state) supports. QML_CPU=scalar|sse42|avx2|avx512
// lowers the choice (tests, measurements); it never raises it past the CPU. On aarch64
// the tiers are scalar and armv8 (QML_CPU=scalar|armv8), armv8 in the place of sse42.
// Every tier computes bit-identical results; tests/test_cpu.cpp compares each
// built and supported tier with scalar.

#ifndef QML_CPU_H
#define QML_CPU_H

#include "qml/qml_types.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_cpu_tier_t
//------------------------------------------------------------
typedef enum
{
    QML_CPU_SCALAR = 0,
    QML_CPU_SSE42  = 1,
    QML_CPU_AVX2   = 2,
    QML_CPU_AVX512 = 3,
    QML_CPU_ARMV8  = 1,   // aarch64 builds: the tier in sse42's place (qml_cpu_armv8.cpp)
    QML_CPU_N_TIERS = 4
} qml_cpu_tier_t;

//------------------------------------------------------------
//Type : qml_cpu_ops_t — kernels of one tier
//------------------------------------------------------------
typedef struct
{
    const char * name;
    uint8_t      tier;   // qml_cpu_tier_t
    // CRC-32C (Castagnoli, reflected) running state: state already inverted, no final inversion
    uint32_t (*crc32c)(uint32_t state, const void * data, size_t n);
    // copy src -> dst (no overlap) and update the CRC-32C state over the copied bytes in the same pass
    uint32_t (*copy_crc32c)(uint32_t state, void * dst, const void * src, size_t n);
    // index of the largest float, first one on ties (finite values, n >= 1)
    int32_t  (*argmax_f32)(const float * v, uint32_t n);
    // length of the all-ASCII prefix (bytes < 0x80)
    size_t   (*ascii_run)(const uint8_t * s, size_t n);
    // softmax numerators: out[i] = e^((v[i] - vmax) * inv_t) (0 below e^-87; v[i] <= vmax), returns
    // their sum (double accumulation)
    double   (*exp_sum_f32)(const float * v, uint32_t n, float vmax, float inv_t, float * out);
    // one head of stored KV (engine/materializer/qml_kv_codec.h, INT8_ABSMAX): w fp16 values -> int8 values and an
    // fp16 scale (absmax / 127, rounded to fp16, then round(x / scale) to nearest even, clamped to +-127)
    void     (*kv_int8_enc)(const uint16_t * x, uint32_t w, int8_t * q, uint16_t * scale);
    // the inverse: fp16(q * scale), rounded to nearest even
    void     (*kv_int8_dec)(const int8_t * q, uint32_t w, uint16_t scale, uint16_t * x);
    // dot product in double: element k goes to lane k mod 8 (each product is exact in double), the eight lanes are summed
    // in one fixed order (qml_cpu_reduce8), so every tier gives the same bits (RIG cosine)
    double   (*dot_f32)(const float * a, const float * b, uint32_t n);
    // Hamming distances: out[r] = popcount(codes[r * words ..] xor q) for n_rows codes of `words` 64-bit words
    // (RIG sign-bit prefilter)
    void     (*hamming_rows)(const uint64_t * codes, size_t n_rows, uint32_t words, const uint64_t * q, uint32_t * out);
} qml_cpu_ops_t;

//------------------------------------------------------------
//Type : qml_cpu_info_t — what was detected and chosen
//------------------------------------------------------------
typedef struct
{
    uint8_t built[QML_CPU_N_TIERS];      // 1 = tier compiled into this binary
    uint8_t supported[QML_CPU_N_TIERS];  // 1 = this CPU / OS can run it
    uint8_t chosen;                      // qml_cpu_tier_t of qml_cpu_ops()
    uint8_t has_vaes;                    // informative (OpenSSL uses these by itself)
    uint8_t has_sha_ni;
    uint8_t has_amx;
} qml_cpu_info_t;

//------------------------------------------------------------
//Func : qml_cpu_ops
//kernels of the widest tier that is built and supported (QML_CPU may lower it); chosen once
// out: table (never NULL)
//------------------------------------------------------------
QML_API const qml_cpu_ops_t * qml_cpu_ops(void);

//------------------------------------------------------------
//Func : qml_cpu_ops_tier
//kernels of one tier (tests and measurements)
//  in: tier — qml_cpu_tier_t
// out: table, NULL when the tier is not built or this CPU cannot run it
//------------------------------------------------------------
const qml_cpu_ops_t * qml_cpu_ops_tier(int tier);

//------------------------------------------------------------
//Func : qml_cpu_crc32c_combine
//joins two CRC-32C running states: pieces checksummed in parallel
//  in: a — running state over A; b0 — state over B started from 0; len_b — bytes of B
// out: running state over A then B
//------------------------------------------------------------
QML_API uint32_t qml_cpu_crc32c_combine(uint32_t a, uint32_t b0, uint64_t len_b);

//------------------------------------------------------------
//Func : qml_cpu_info
//  in: out (out) — detection and choice
// out: none
//------------------------------------------------------------
void qml_cpu_info(qml_cpu_info_t * out);

//------------------------------------------------------------
//Func : qml_cpu_pause
//spin-wait hint inside a busy loop: x86 pause, aarch64 yield (Jetson), nothing elsewhere
//  in: none
// out: none
//------------------------------------------------------------
static inline void qml_cpu_pause(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

QML_EXTERN_C_END

#endif // QML_CPU_H
