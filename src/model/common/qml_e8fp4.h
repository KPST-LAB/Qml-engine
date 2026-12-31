// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/common/qml_e8fp4.h — SubFP4 weights (16-bit E8 lattice codes) from an HF checkpoint into the layout the kernels read
// (tensor/qml_tensor_e8fp4.h)

#ifndef QML_E8FP4_H
#define QML_E8FP4_H

#include <stdint.h>

//------------------------------------------------------------
//Func : qml_e8fp4_pack
//one row of the checkpoint into its places of a packed weight; row 0 writes the column signs too
//  in: codes [k / 8], scales [k / 128] (2 bits per 16 values), alpha — the row; signs [k] (+1 / -1); r, n — its place; k
//  in: dst (out) — the whole weight, zeroed before the first row
// out: none
//------------------------------------------------------------
void qml_e8fp4_pack(const uint16_t * codes, const uint16_t * scales, float alpha, const int8_t * signs, uint64_t r, uint64_t n, uint32_t k,
                    uint8_t * dst);

//------------------------------------------------------------
//Func : qml_nvfp4_lr_pack
//one row of the checkpoint's output matrix (NVFP4 values plus a rank-64 product) into its places of a packed weight; row 0
//writes the product's second matrix and factor too
//  in: codes [k / 2], scales [k / 16] (E4M3), alpha, a [64] (bf16) — the row; b [64][k] (bf16); mul — factor of the matrix;
//      r, n — its place; k
//  in: dst (out) — the whole weight, zeroed before the first row
// out: none
//------------------------------------------------------------
void qml_nvfp4_lr_pack(const uint8_t * codes, const uint8_t * scales, float alpha, const void * a, const void * b, float mul, uint64_t r,
                      uint64_t n, uint32_t k, uint8_t * dst);

#endif // QML_E8FP4_H
