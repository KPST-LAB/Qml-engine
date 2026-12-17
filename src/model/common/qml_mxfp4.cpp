// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/common/qml_mxfp4.cpp — see qml_mxfp4.h

#include "qml/qml_platform.h"
#include "model/common/qml_mxfp4.h"

//------------------------------------------------------------
//Func : qml_mxfp4_repack
//  in: blocks, scales; n_exp, n_rows, n_blocks; pick; dst (out)
// out: none
//------------------------------------------------------------
void qml_mxfp4_repack(const uint8_t * blocks, const uint8_t * scales, int64_t n_exp, int64_t n_rows, int64_t n_blocks, int pick,
                      uint8_t * dst)
{
    const int64_t rows = pick ? n_rows / 2 : n_rows;
    uint8_t * out = dst;
    for (int64_t e = 0; e < n_exp; e++)
        for (int64_t r = 0; r < rows; r++)
        {
            const int64_t from = e * n_rows + (pick ? 2 * r + pick - 1 : r);
            const uint8_t * b = blocks + QML_CAST(uint64_t, from) * QML_CAST(uint64_t, n_blocks) * 16;
            const uint8_t * c = scales + QML_CAST(uint64_t, from) * QML_CAST(uint64_t, n_blocks);
            for (int64_t k = 0; k < n_blocks; k++, b += 16, out += 17)
            {
                out[0] = c[k];
                for (int j = 0; j < 16; j++)
                {
                    const int lo = (b[j / 2] >> ((j & 1) * 4)) & 15, hi = (b[(j + 16) / 2] >> ((j & 1) * 4)) & 15;
                    out[1 + j] = QML_CAST(uint8_t, lo | hi << 4);
                }
            }
        }
}
