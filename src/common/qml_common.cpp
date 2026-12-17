// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_common.cpp — small helpers of common/qml_common.h shared by several modules: reading a whole file, the bf16
// rounding of a float, the engine's seeded normal noise, a PNG of RGB bytes.

#include "common/qml_common.h"

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>

//------------------------------------------------------------
//Func : qml_bf16_round
//  in: f
// out: f rounded to bf16
//------------------------------------------------------------
extern "C" float qml_bf16_round(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}

//------------------------------------------------------------
//Func : qml_noise_normal
//  in: seed; n; out (out)
// out: none
//------------------------------------------------------------
extern "C" void qml_noise_normal(uint64_t seed, size_t n, float * out)
{
    uint64_t s = seed;
    auto next = [&s]() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < n; i += 2)
    {
        const double u1 = (QML_CAST(double, next() >> 11) + 1.0) / 9007199254740993.0, u2 = QML_CAST(double, next() >> 11) / 9007199254740992.0;
        const double r = std::sqrt(-2.0 * std::log(u1)), a = 2.0 * M_PI * u2;
        out[i] = QML_CAST(float, r * std::cos(a));
        if (i + 1 < n)
            out[i + 1] = QML_CAST(float, r * std::sin(a));
    }
}

//------------------------------------------------------------
//Func : qml_file_read
//  in: path; out (out)
// out: true when read
//------------------------------------------------------------
bool qml_file_read(const std::string & path, std::string & out)
{
    FILE * f = fopen(path.c_str(), "rb");
    if (!f)
        return false;
    char buf[1 << 16];
    size_t n;
    out.clear();
    while ((n = fread(buf, 1, sizeof buf, f)) > 0)
        out.append(buf, n);
    const bool ok = !ferror(f);
    fclose(f);
    return ok;
}

namespace
{
//------------------------------------------------------------
//Func : crc_of
//  in: p, n — bytes
// out: CRC-32 (PNG chunks)
//------------------------------------------------------------
uint32_t crc_of(const uint8_t * p, size_t n)
{
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; i++)
    {
        c ^= p[i];
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

//------------------------------------------------------------
//Func : put_be32
//  in: out; v
// out: none (v appended big-endian)
//------------------------------------------------------------
void put_be32(std::string & out, uint32_t v)
{
    for (int k = 3; k >= 0; k--)
        out.push_back(QML_CAST(char, v >> (8 * k)));
}
} // namespace

//------------------------------------------------------------
//Func : qml_png_encode
//  in: rgb; w, h
// out: PNG bytes
//------------------------------------------------------------
std::string qml_png_encode(const uint8_t * rgb, uint32_t w, uint32_t h)
{
    std::string raw;                                       // rows, each after its filter byte (0: none)
    raw.reserve(QML_CAST(size_t, h) * (w * 3 + 1));
    for (uint32_t y = 0; y < h; y++)
    {
        raw.push_back('\0');
        raw.append(QML_PTR_CAST(const char *, rgb) + QML_CAST(size_t, y) * w * 3, QML_CAST(size_t, w) * 3);
    }
    std::string z = "\x78\x01";                           // zlib stream of stored blocks, then the Adler-32 of raw
    uint32_t a = 1, b = 0;
    for (const char c_raw : raw)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        a = (a + c) % 65521, b = (b + a) % 65521;
    }
    for (size_t o = 0; o < raw.size(); o += 65535)
    {
        const uint16_t n = QML_CAST(uint16_t, std::min<size_t>(65535, raw.size() - o)), nn = QML_CAST(uint16_t, ~n);
        z.push_back(o + n == raw.size() ? 1 : 0);
        z.push_back(QML_CAST(char, n & 255)), z.push_back(QML_CAST(char, n >> 8)), z.push_back(QML_CAST(char, nn & 255)), z.push_back(QML_CAST(char, nn >> 8));
        z.append(raw, o, n);
    }
    put_be32(z, (b << 16) | a);
    std::string png = "\x89PNG\r\n\x1a\n";
    auto chunk = [&png](const char * type, const std::string & data) {
        const std::string c = std::string(type, 4) + data;
        put_be32(png, QML_CAST(uint32_t, data.size()));
        png += c;
        put_be32(png, crc_of(QML_PTR_CAST(const uint8_t *, c.data()), c.size()));
    };
    std::string ih;
    put_be32(ih, w);
    put_be32(ih, h);
    ih += std::string("\x08\x02\x00\x00\x00", 5);          // 8-bit RGB, deflate, no filter method, no interlace
    chunk("IHDR", ih);
    chunk("IDAT", z);
    chunk("IEND", "");
    return png;
}
