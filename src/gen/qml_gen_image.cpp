// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_image.cpp — Qwen-Image's pipeline on the engine's parts (qml_gen_image.h).
#include "gen/qml_gen_image.h"

#include "gen/qml_gen_qimage.h"
#include "gen/qml_gen_text.h"
#include "gen/qml_gen_vae.h"
#include "qml/qml_platform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>

namespace
{
constexpr uint32_t k_side = 2048, k_rows = 128 * 128;   // a request's largest side and most rows (2048 x 2048)
constexpr uint32_t k_lat = 64, k_z = 16;

//------------------------------------------------------------
//Func : rb
//  in: f
// out: f rounded to bf16 (nearest even), as fp32
//------------------------------------------------------------
float rb(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u)
        return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

//------------------------------------------------------------
//Func : secs_since
//  in: t0
// out: seconds since t0
//------------------------------------------------------------
double secs_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

//------------------------------------------------------------
//Func : crc32_of / adler32_of
//  in: p, n; c — the running value
// out: the PNG chunk CRC (ISO 3309) / zlib's Adler-32
//------------------------------------------------------------
uint32_t crc32_of(const uint8_t * p, size_t n, uint32_t c = 0)
{
    static uint32_t tab[256];
    static bool made = false;
    if (!made)
    {
        for (uint32_t i = 0; i < 256; i++)
        {
            uint32_t v = i;
            for (int k = 0; k < 8; k++)
                v = (v & 1) ? 0xEDB88320u ^ (v >> 1) : v >> 1;
            tab[i] = v;
        }
        made = true;
    }
    c = ~c;
    for (size_t i = 0; i < n; i++)
        c = tab[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

uint32_t adler32_of(const uint8_t * p, size_t n)
{
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n;)
    {
        const size_t e = std::min(n, i + 5552);
        for (; i < e; i++)
            a += p[i], b += a;
        a %= 65521, b %= 65521;
    }
    return (b << 16) | a;
}

//------------------------------------------------------------
//Func : put_be32
//  in: s; v
// out: none
//------------------------------------------------------------
void put_be32(std::string & s, uint32_t v)
{
    s += QML_CAST(char, v >> 24), s += QML_CAST(char, (v >> 16) & 0xFF), s += QML_CAST(char, (v >> 8) & 0xFF), s += QML_CAST(char, v & 0xFF);
}

//------------------------------------------------------------
//Func : png_chunk
//  in: out; type — four letters; data
// out: none
//------------------------------------------------------------
void png_chunk(std::string & out, const char * type, const std::string & data)
{
    put_be32(out, QML_CAST(uint32_t, data.size()));
    std::string td(type, 4);
    td += data;
    out += td;
    put_be32(out, crc32_of(QML_PTR_CAST(const uint8_t *, td.data()), td.size()));
}
} // namespace

//------------------------------------------------------------
//Type : image_model
//------------------------------------------------------------
struct image_model
{
    int            device = 0;
    qimage_model * dit = nullptr;
    text_enc *     te = nullptr;
    vae_dec *      vae = nullptr;
};

//------------------------------------------------------------
//Func : png_encode
//  in: rgb; w, h
// out: the file's bytes
//------------------------------------------------------------
std::string png_encode(const uint8_t * rgb, uint32_t w, uint32_t h)
{
    // the scanlines, each with filter type 0
    std::string raw;
    raw.reserve(QML_CAST(size_t, h) * (1 + 3ull * w));
    for (uint32_t y = 0; y < h; y++)
    {
        raw += '\0';
        raw.append(QML_PTR_CAST(const char *, rgb + QML_CAST(size_t, y) * w * 3), 3ull * w);
    }
    // zlib stream of stored blocks (at most 65535 bytes each)
    std::string z;
    z += '\x78', z += '\x01';
    for (size_t at = 0; at < raw.size() || at == 0;)
    {
        const size_t n = std::min<size_t>(65535, raw.size() - at);
        z += QML_CAST(char, at + n >= raw.size() ? 1 : 0);
        z += QML_CAST(char, n & 0xFF), z += QML_CAST(char, n >> 8), z += QML_CAST(char, ~n & 0xFF), z += QML_CAST(char, (~n >> 8) & 0xFF);
        z.append(raw, at, n);
        at += n;
        if (!n)
            break;
    }
    put_be32(z, adler32_of(QML_PTR_CAST(const uint8_t *, raw.data()), raw.size()));
    std::string out("\x89PNG\r\n\x1a\n", 8), hd;
    put_be32(hd, w), put_be32(hd, h);
    hd += '\x08', hd += '\x02', hd += '\0', hd += '\0', hd += '\0';   // 8 bits, RGB, deflate, filter 0, no interlace
    png_chunk(out, "IHDR", hd);
    png_chunk(out, "IDAT", z);
    png_chunk(out, "IEND", "");
    return out;
}

//------------------------------------------------------------
//Func : image_sigmas
//  in: steps; rows
// out: steps + 1 values
//------------------------------------------------------------
std::vector<float> image_sigmas(uint32_t steps, uint32_t rows)
{
    // diffusers calculate_shift (base 256 rows 0.5, 8192 rows 0.9), FlowMatchEulerDiscreteScheduler exponential shift, shift_terminal 0.02
    const double m = (0.9 - 0.5) / (8192.0 - 256.0), mu = rows * m + (0.5 - m * 256.0), e = std::exp(mu);
    std::vector<float> s(steps + 1, 0.f);
    for (uint32_t i = 0; i < steps; i++)
    {
        const float lin = QML_CAST(float, steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1.0));
        s[i] = QML_CAST(float, e / (e + (1.0 / QML_CAST(double, lin) - 1.0)));
    }
    // one step: 1 then 0 (the stretch would divide by zero: the reference's schedule is not a number there)
    const float scale = (1.f - s[steps - 1]) / (1.f - 0.02f);
    for (uint32_t i = 0; i < steps && scale > 0.f; i++)
        s[i] = 1.f - (1.f - s[i]) / scale;
    return s;
}

//------------------------------------------------------------
//Func : image_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
void image_close(image_model * m)
{
    if (!m)
        return;
    qimage_close(m->dit);
    text_close(m->te);
    vae_close(m->vae);
    delete m;
}

//------------------------------------------------------------
//Func : image_limits
//  in: m; max_side (out); max_rows (out)
// out: none
//------------------------------------------------------------
void image_limits(const image_model * m, uint32_t * max_side, uint32_t * max_rows)
{
    (void) m;
    *max_side = k_side, *max_rows = k_rows;
}

//------------------------------------------------------------
//Func : image_open
//  in: dir; device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string image_open(const std::string & dir, int device, image_model ** out)
{
    *out = nullptr;
    std::ifstream mf(dir + "/model_index.json");
    const std::string mi((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    if (mi.find("\"QwenImagePipeline\"") == std::string::npos)
        return dir + ": not an image model folder of a known kind (QwenImagePipeline)";
    image_model * m = new image_model();
    m->device = device;
    std::string why = qimage_open(dir + "/transformer", device, k_rows, &m->dit);
    if (why.empty())
        why = text_open(dir + "/text_encoder", "", device, &m->te);
    if (why.empty())
        why = vae_open(dir + "/vae/diffusion_pytorch_model.safetensors", device, &m->vae);
    if (!why.empty())
    {
        image_close(m);
        return why;
    }
    *out = m;
    return "";
}

//------------------------------------------------------------
//Func : image_generate
//  in: m; r; rgb (out); latents (out, or NULL); secs (out, or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string image_generate(image_model * m, const image_req_t & r, std::vector<uint8_t> & rgb, std::vector<float> * latents, double secs[3])
{
    if (!m || !r.width || !r.height || r.width % 16 || r.height % 16 || r.width > k_side || r.height > k_side || !r.steps || r.steps > 1000 ||
        r.prompt.empty())
        return "arguments (a prompt, sides in multiples of 16 up to " + std::to_string(k_side) + ", steps)";
    const uint32_t gh = r.height / 16, gw = r.width / 16, n = gh * gw;
    if (n > k_rows)
        return "size (at most " + std::to_string(k_rows) + " rows of 16 x 16 pixels)";
    const bool cfg = r.guidance > 1.f;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> pr = { r.prompt };
    if (cfg)
        pr.push_back(r.negative.empty() ? " " : r.negative);
    std::vector<std::vector<float>> ctx;
    std::string why = text_encode(m->te, pr, ctx, nullptr);
    if (!why.empty())
        return "text: " + why;
    if (secs)
        secs[0] = secs_since(t0);
    t0 = std::chrono::steady_clock::now();
    // the initial rows: the request's, or standard normal values of the seed (bf16)
    std::vector<float> x(QML_CAST(size_t, n) * k_lat), vc(x.size()), vn(cfg ? x.size() : 0);
    if (r.noise)
        memcpy(x.data(), r.noise, x.size() * 4);
    else
    {
        std::mt19937_64 g(r.seed);
        for (size_t i = 0; i < x.size(); i += 2)
        {
            // Box-Muller on two uniforms of 53 bits (the same values on every host)
            const double u1 = (QML_CAST(double, g() >> 11) + 1.0) / 9007199254740993.0, u2 = QML_CAST(double, g() >> 11) / 9007199254740992.0;
            const double rr = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
            x[i] = rb(QML_CAST(float, rr * std::cos(a)));
            if (i + 1 < x.size())
                x[i + 1] = rb(QML_CAST(float, rr * std::sin(a)));
        }
    }
    const std::vector<float> sg = image_sigmas(r.steps, n);
    const uint32_t nc = QML_CAST(uint32_t, ctx[0].size() / 3584), nn = cfg ? QML_CAST(uint32_t, ctx[1].size() / 3584) : 0;
    for (uint32_t i = 0; i < r.steps; i++)
    {
        // the pipeline's timestep: bf16(sigma x 1000), then / 1000 in bf16
        const float t = rb(rb(sg[i] * 1000.f) / 1000.f);
        why = qimage_forward(m->dit, x.data(), gh, gw, ctx[0].data(), nc, t, vc.data());
        if (why.empty() && cfg)
            why = qimage_forward(m->dit, x.data(), gh, gw, ctx[1].data(), nn, t, vn.data());
        if (!why.empty())
            return "sampling: " + why;
        const float dt = sg[i + 1] - sg[i];
        for (uint32_t row = 0; row < n; row++)
        {
            float * c = vc.data() + QML_CAST(size_t, row) * k_lat;
            if (cfg)
            {
                // comb = neg + scale (cond - neg), each op bf16; then comb x (|cond| / |comb|) over the row
                const float * ng = vn.data() + QML_CAST(size_t, row) * k_lat;
                float comb[k_lat], sc = 0.f, sb = 0.f;
                for (uint32_t k = 0; k < k_lat; k++)
                {
                    comb[k] = rb(ng[k] + rb(r.guidance * rb(c[k] - ng[k])));
                    sc += c[k] * c[k], sb += comb[k] * comb[k];
                }
                const float ratio = rb(rb(std::sqrt(sc)) / rb(std::sqrt(sb)));
                for (uint32_t k = 0; k < k_lat; k++)
                    c[k] = rb(comb[k] * ratio);
            }
            float * xr = x.data() + QML_CAST(size_t, row) * k_lat;
            for (uint32_t k = 0; k < k_lat; k++)
                xr[k] = rb(xr[k] + dt * c[k]);
        }
    }
    if (secs)
        secs[1] = secs_since(t0);
    if (latents)
        *latents = x;
    t0 = std::chrono::steady_clock::now();
    // rows [gh gw][16 x 2 x 2] to the latent [16][1][2 gh][2 gw], the VAE, pixels -1 .. 1 to bytes
    const uint32_t H = 2 * gh, W = 2 * gw;
    std::vector<float> z(QML_CAST(size_t, k_z) * H * W), px;
    for (uint32_t y = 0; y < gh; y++)
        for (uint32_t xx = 0; xx < gw; xx++)
            for (uint32_t c = 0; c < k_z; c++)
                for (uint32_t d = 0; d < 4; d++)
                    z[(QML_CAST(size_t, c) * H + 2 * y + d / 2) * W + 2 * xx + d % 2] = x[(QML_CAST(size_t, y) * gw + xx) * k_lat + c * 4 + d];
    why = vae_decode(m->vae, z.data(), 1, H, W, px);
    if (!why.empty())
        return "VAE: " + why;
    const size_t plane = QML_CAST(size_t, r.height) * r.width;
    if (px.size() != 3 * plane)
        return "VAE: output size";
    rgb.resize(3 * plane);
    for (size_t i = 0; i < plane; i++)
        for (uint32_t c = 0; c < 3; c++)
        {
            const float v = std::min(1.f, std::max(0.f, px[c * plane + i] * 0.5f + 0.5f));
            rgb[i * 3 + c] = QML_CAST(uint8_t, std::lround(v * 255.f));
        }
    if (secs)
        secs[2] = secs_since(t0);
    return "";
}
