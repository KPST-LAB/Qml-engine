// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/cpu/qml_cpu_internal.h — shared between the tier files only

#ifndef QML_CPU_INTERNAL_H
#define QML_CPU_INTERNAL_H

#include "common/cpu/qml_cpu.h"

QML_EXTERN_C_BEGIN

// tier tables (a table exists only when its file is built: QML_CPU_HAVE_*)
extern const qml_cpu_ops_t k_qml_cpu_scalar;
extern const qml_cpu_ops_t k_qml_cpu_sse42;
extern const qml_cpu_ops_t k_qml_cpu_avx2;
extern const qml_cpu_ops_t k_qml_cpu_avx512;
extern const qml_cpu_ops_t k_qml_cpu_armv8;

//------------------------------------------------------------
//Func : qml_cpu_crc32c_xpow
//x^n modulo the CRC-32C polynomial, bit-reflected (bit 31 = x^0), as zlib x2nmodp
//  in: n — exponent
// out: x^n mod P
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_xpow(uint64_t n);

//------------------------------------------------------------
//Func : qml_cpu_crc32c_sse42
//the SSE4.2 tier's CRC (3 crc32q streams merged with PCLMULQDQ); wider tiers use it for short inputs and tails
//  in: state — running state; p, n — bytes
// out: running state
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_sse42(uint32_t state, const void * p, size_t n);

//------------------------------------------------------------
//Func : qml_cpu_crc32c_armv8
//the ARMv8 tier's CRC (3 crc32cx streams merged with PMULL; the same bits as the SSE4.2 tier's)
//  in: state — running state; p, n — bytes
// out: running state
//------------------------------------------------------------
uint32_t qml_cpu_crc32c_armv8(uint32_t state, const void * p, size_t n);

//------------------------------------------------------------
//Func : qml_cpu_argmax_scalar
//  in: v, n — values
// out: index of the largest (first on ties)
//------------------------------------------------------------
QML_API int32_t qml_cpu_argmax_scalar(const float * v, uint32_t n);

//------------------------------------------------------------
//Func : qml_cpu_exp_sum_scalar
//  in: v, n — values; vmax — their maximum; inv_t — 1 / temperature; out (out) — e^((v - vmax) inv_t)
// out: sum of out
//------------------------------------------------------------
double qml_cpu_exp_sum_scalar(const float * v, uint32_t n, float vmax, float inv_t, float * out);

//------------------------------------------------------------
//Func : qml_cpu_ascii_run_scalar
//  in: s, n — bytes
// out: all-ASCII prefix length
//------------------------------------------------------------
size_t qml_cpu_ascii_run_scalar(const uint8_t * s, size_t n);

//------------------------------------------------------------
//Func : qml_cpu_ascii_run_avx2
//  in: s, n — bytes
// out: all-ASCII prefix length (32 bytes per step)
//------------------------------------------------------------
size_t qml_cpu_ascii_run_avx2(const uint8_t * s, size_t n);

//------------------------------------------------------------
//Func : qml_cpu_f16_to_f32 / qml_cpu_f32_to_f16
//IEEE binary16 <-> binary32, round to nearest even (as F16C vcvtps2ph with round-to-nearest)
//  in: h / f — value
// out: converted value (bits for fp16)
//------------------------------------------------------------
QML_API float    qml_cpu_f16_to_f32(uint16_t h);
QML_API uint16_t qml_cpu_f32_to_f16(float f);

//------------------------------------------------------------
//Func : qml_cpu_reduce8
//the eight lanes of a dot product summed in the one order every tier uses
//  in: l — lanes 0..7
// out: ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
//------------------------------------------------------------
static inline double qml_cpu_reduce8(const double * l)
{
    return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}

//------------------------------------------------------------
//Func : qml_cpu_dot_f32_scalar
//  in: a, b, n — vectors
// out: dot product (qml_cpu_ops_t dot_f32)
//------------------------------------------------------------
double qml_cpu_dot_f32_scalar(const float * a, const float * b, uint32_t n);

//------------------------------------------------------------
//Func : qml_cpu_hamming_rows_scalar / qml_cpu_hamming_rows_popcnt
//the scalar tier's (software bit count) and the SSE4.2 tier's (POPCNT instruction); wider tiers use the second
//  in: codes, n_rows, words, q — codes and query; out (out) — distances
// out: none
//------------------------------------------------------------
void qml_cpu_hamming_rows_scalar(const uint64_t * codes, size_t n_rows, uint32_t words, const uint64_t * q, uint32_t * out);
void qml_cpu_hamming_rows_popcnt(const uint64_t * codes, size_t n_rows, uint32_t words, const uint64_t * q, uint32_t * out);

//------------------------------------------------------------
//Func : qml_cpu_kv_int8_enc_scalar / qml_cpu_kv_int8_dec_scalar
//  in: see qml_cpu_ops_t kv_int8_enc / kv_int8_dec
// out: none
//------------------------------------------------------------
void qml_cpu_kv_int8_enc_scalar(const uint16_t * x, uint32_t w, int8_t * q, uint16_t * scale);
void qml_cpu_kv_int8_dec_scalar(const int8_t * q, uint32_t w, uint16_t scale, uint16_t * x);

//------------------------------------------------------------
//Func : qml_cpu_kv_int8_enc_avx2 / qml_cpu_kv_int8_dec_avx2
//8 values per step (F16C conversions); the AVX-512 tier uses them too
//  in: see qml_cpu_ops_t kv_int8_enc / kv_int8_dec
// out: none
//------------------------------------------------------------
void qml_cpu_kv_int8_enc_avx2(const uint16_t * x, uint32_t w, int8_t * q, uint16_t * scale);
void qml_cpu_kv_int8_dec_avx2(const int8_t * q, uint32_t w, uint16_t scale, uint16_t * x);

QML_EXTERN_C_END

#endif // QML_CPU_INTERNAL_H
