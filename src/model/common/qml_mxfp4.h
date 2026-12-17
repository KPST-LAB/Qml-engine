// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/common/qml_mxfp4.h — MXFP4 weights (OCP microscaling FP4: 32 E2M1 values with one E8M0 scale per block)
// from an HF checkpoint into the block layout the kernels read, for any model stored that way (gpt-oss experts)

#ifndef QML_MXFP4_H
#define QML_MXFP4_H

#include <stdint.h>

//------------------------------------------------------------
//Func : qml_mxfp4_repack
//HF blocks [E, R, NB, 16] (value 2i in the low, 2i+1 in the high nibble of byte i) with scales [E, R, NB] into blocks of
//17 bytes: the scale byte, then value j in the low and j + 16 in the high nibble of byte j (convert_hf_to_gguf
//GptOssModel.repack_mxfp4)
//  in: blocks, scales — checkpoint data; n_exp, n_rows, n_blocks — E, R, NB
//  in: pick — 0 every row; 1 / 2 the odd / even rows of interleaved gate / up (R / 2 rows out)
//  in: dst (out) — n_exp x (R or R / 2) x n_blocks x 17 bytes
// out: none
//------------------------------------------------------------
void qml_mxfp4_repack(const uint8_t * blocks, const uint8_t * scales, int64_t n_exp, int64_t n_rows, int64_t n_blocks, int pick,
                      uint8_t * dst);

#endif // QML_MXFP4_H
