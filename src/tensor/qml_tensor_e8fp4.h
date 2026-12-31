// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_e8fp4.h — QML_TENSOR_T_E8FP4 weights inside libqml_tensor (the callers use qml_tensor_matvec and
// qml_tensor_dequant_bf16) and their layout.
//
// A weight of N rows (a multiple of 32) of K values (a multiple of 128), N x e8fp4_row_bytes(K) bytes, its sections in order:
//   codes   [K / 128][N / 32][2][32 rows][8] uint16: code k of a chunk's 16 at [k / 8][k % 8]; bits 0 .. 6 the lattice code's
//           bits 0 .. 6, bit 7 its bit 15, bits 8 .. 15 its bits 7 .. 14
//   scales  [K / 128][N] uint16: 2 bits per 16 values (13, 15, 18, 20 sixteenths)
//   alpha   [N] fp32: the row's scale / (32 sqrt(128)): the codes' values count halves, the scales sixteenths, the transform is
//           not normalized
//   sums    [N] int64: the matvec's row sums, 0 in the file and between two calls (one call of a weight at a time)
//   signs   K bits: the input's signs before the transform, 1 negative; zero bytes up to 4 N (from the next multiple of 64 on
//           the step kernel's own numbers: 2 N / 32 fp32 and a counter)
// W x = alpha (codes x scales) H128 (signs x), H128 the Sylvester Hadamard matrix on every 128 values
//
// A QML_TENSOR_T_NVFP4_LR weight (the checkpoint's output matrix) of N rows (a multiple of 32) of K values (a multiple of 256),
// N x nvfp4_lr_row_bytes(K) bytes:
//   codes   [N / 32][K / 128][4][32 rows][16] bytes: 32 E2M1 values, the low half first
//   scales  [N / 32][K / 128][32 rows][8] E4M3: one per 16 values
//   A       [N / 32][8][32 rows][8] bf16: the row's 64 values of the low-rank part
//   alpha   [N] fp32
//   tail    8 N bytes: B [64][K] bf16, the factor of A B x (fp32, 12 bytes zero), then what a call leaves for its second kernel:
//           z [64] fp32, the input's int8 scales [K / 128] fp32, its codes [K] int8 (one call of a weight at a time)
// W x = alpha (codes x scales) x + factor A (B x)

#ifndef QML_TENSOR_E8FP4_H
#define QML_TENSOR_E8FP4_H

#include "tensor/qml_tensor.h"

//------------------------------------------------------------
//Func : e8fp4_row_bytes
//  in: k — values of a row
// out: bytes of a row on average
//------------------------------------------------------------
inline uint64_t e8fp4_row_bytes(uint32_t k)
{
    return k / 4 + k / 64 + 16;
}

//------------------------------------------------------------
//Func : nvfp4_lr_row_bytes
//  in: k — values of a row
// out: bytes of a row on average
//------------------------------------------------------------
inline uint64_t nvfp4_lr_row_bytes(uint32_t k)
{
    return k / 2 + k / 16 + 140;
}
qml_tensor_status_t nvfp4_lr_matvec(const qml_tensor_mv_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : e8fp4_shape
//  in: n — rows; k — values of a row
// out: true when signs and the step kernel's numbers fit behind the sums
//------------------------------------------------------------
inline bool e8fp4_shape(uint64_t n, uint64_t k)
{
    return n % 32 == 0 && k % 128 == 0 && (k / 8 + 63) / 64 * 64 + n / 4 + 64 <= 4 * n;
}
qml_tensor_status_t e8fp4_matvec(const qml_tensor_mv_t * p, cudaStream_t st);
qml_tensor_status_t e8fp4_bf16(const void * src, size_t nb1, uint64_t n, uint32_t k, void * dst, cudaStream_t st);

#endif // QML_TENSOR_E8FP4_H
