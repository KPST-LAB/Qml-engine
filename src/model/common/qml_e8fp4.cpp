// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/common/qml_e8fp4.cpp — see qml_e8fp4.h

#include "model/common/qml_e8fp4.h"
#include "qml/qml_platform.h"

#include <math.h>
#include <string.h>

//------------------------------------------------------------
//Func : qml_e8fp4_pack
//------------------------------------------------------------
void qml_e8fp4_pack(const uint16_t * codes, const uint16_t * scales, float alpha, const int8_t * signs, uint64_t r, uint64_t n, uint32_t k,
                    uint8_t * dst)
{
    uint16_t * code = QML_PTR_CAST(uint16_t *, dst), * scale = QML_PTR_CAST(uint16_t *, dst + n * (k / 4));
    uint8_t * tail = dst + n * (k / 4 + k / 64);
    for (uint32_t c = 0; c < k / 128; c++)
    {
        uint16_t * o = code + ((c * (n / 32) + r / 32) * 64 + r % 32) * 8;
        for (uint32_t i = 0; i < 16; i++)
        {
            const uint32_t v = codes[c * 16 + i];
            o[i / 8 * 32 * 8 + i % 8] = QML_CAST(uint16_t, (v & 127) | (v >> 15) << 7 | ((v >> 7) & 255) << 8);
        }
        scale[c * n + r] = scales[c];
    }
    const float a = QML_CAST(float, QML_CAST(double, alpha) / (32.0 * sqrt(128.0)));
    memcpy(tail + r * 4, &a, 4);
    if (r == 0)
        for (uint32_t i = 0; i < k; i++)
            if (signs[i] < 0)
                tail[n * 12 + i / 8] = QML_CAST(uint8_t, tail[n * 12 + i / 8] | 1u << (i % 8));
}

//------------------------------------------------------------
//Func : qml_nvfp4_lr_pack
//------------------------------------------------------------
void qml_nvfp4_lr_pack(const uint8_t * codes, const uint8_t * scales, float alpha, const void * a, const void * b, float mul, uint64_t r,
                      uint64_t n, uint32_t k, uint8_t * dst)
{
    const uint64_t g = r / 32, l = r % 32, nc = k / 128;
    uint8_t * sc = dst + n * (k / 2), * la = sc + n * (k / 16), * al = la + n * 128, * tail = al + n * 4;
    for (uint64_t c = 0; c < nc; c++)
    {
        for (uint64_t i = 0; i < 4; i++)
            memcpy(dst + ((g * nc + c) * 128 + i * 32 + l) * 16, codes + (c * 4 + i) * 16, 16);
        memcpy(sc + ((g * nc + c) * 32 + l) * 8, scales + c * 8, 8);
    }
    for (uint64_t i = 0; i < 8; i++)
        memcpy(la + ((g * 8 + i) * 32 + l) * 16, QML_PTR_CAST(const uint8_t *, a) + i * 16, 16);
    alpha *= mul;
    memcpy(al + r * 4, &alpha, 4);
    if (r == 0)
        memcpy(tail, b, 128ull * k), memcpy(tail + 128ull * k, &mul, 4);
}
