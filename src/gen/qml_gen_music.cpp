// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_music.cpp — ACE-Step 1.5's text2music on the engine's parts (qml_gen_music.h).
#include "gen/qml_gen_music.h"

#include "gen/qml_gen_acestep.h"
#include "common/qml_json.h"
#include "gen/qml_gen_audio.h"
#include "qml/qml_platform.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

namespace
{
constexpr uint32_t k_rate = 25, k_lat = 64, k_ctx = 128, k_dim = 2048, k_hop = 1920, k_max_s = 600, k_hz = 48000;
// the release's repaint at its default mode and strength (balanced, 0.5): the kept frames set back to the earlier piece at the noise of the
// step for the first half of the steps, and 12 frames of cross-fade into the kept frames on each side of the new part
constexpr uint32_t k_fade = 12;
constexpr char k_src_id[] = "qmlM", k_src_magic[] = "QMLMUSIC1\n";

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
//Func : put_le
//  in: s; v; bytes
// out: none
//------------------------------------------------------------
void put_le(std::string & s, uint32_t v, int bytes)
{
    for (int i = 0; i < bytes; i++)
        s += QML_CAST(char, (v >> (8 * i)) & 0xFF);
}

//------------------------------------------------------------
//Func : get_le
//  in: s; at — four bytes from here
// out: their value
//------------------------------------------------------------
uint32_t get_le(const std::string & s, size_t at)
{
    uint32_t v = 0;
    for (int i = 3; i >= 0; i--)
        v = v << 8 | QML_CAST(uint8_t, s[at + QML_CAST(size_t, i)]);
    return v;
}

//------------------------------------------------------------
//Func : put_source
//the chunk music_source reads, behind the samples; the RIFF size counts it
//  in: wav (in/out); r; gain — of this piece; x — its final latent, values of bf16
// out: none
//------------------------------------------------------------
void put_source(std::string & wav, const music_req_t & r, float gain, const std::vector<float> & x)
{
    char num[96];
    snprintf(num, sizeof num, "{\"seconds\":%u,\"gain\":%.9g,\"seed\":%llu", r.seconds, QML_CAST(double, gain), QML_CAST(unsigned long long, r.seed));
    std::string b = std::string(k_src_magic) + num;
    for (const auto & [key, val] : { std::pair<const char *, const std::string *>{ "prompt", &r.prompt }, { "lyrics", &r.lyrics }, { "vocal_language", &r.language } })
    {
        b += std::string(",\"") + key + "\":";
        qml_json_escape(b, val->data(), val->size());
    }
    b += "}\n";
    const size_t at = b.size();
    b.resize(at + x.size() * 2);
    for (size_t i = 0; i < x.size(); i++)
    {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        b[at + 2 * i] = QML_CAST(char, u >> 16 & 0xFF), b[at + 2 * i + 1] = QML_CAST(char, u >> 24);
    }
    wav += k_src_id;
    put_le(wav, QML_CAST(uint32_t, b.size()), 4);
    wav += b;
    if (b.size() & 1)
        wav += '\0';
    std::string n;
    put_le(n, QML_CAST(uint32_t, wav.size() - 8), 4);
    wav.replace(4, 4, n);
}
} // namespace

//------------------------------------------------------------
//Type : music_model
//------------------------------------------------------------
struct music_model
{
    acestep_model * dit = nullptr;
    audio_dec *     vae = nullptr;
};

//------------------------------------------------------------
//Func : music_limits
//  in: max_seconds (out)
// out: none
//------------------------------------------------------------
void music_limits(uint32_t * max_seconds)
{
    *max_seconds = k_max_s;
}

//------------------------------------------------------------
//Func : music_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
void music_close(music_model * m)
{
    if (!m)
        return;
    acestep_close(m->dit);
    audio_close(m->vae);
    delete m;
}

//------------------------------------------------------------
//Func : music_open
//  in: dir; device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string music_open(const std::string & dir, int device, music_model ** out)
{
    *out = nullptr;
    if (int seen = 0; cudaGetDeviceCount(&seen) != cudaSuccess || device >= seen)
        device = 0;
    std::string dit;
    for (const char * n : { "acestep-v15-base", "acestep-v15-turbo" })
        if (dit.empty() && std::ifstream(dir + "/" + n + "/config.json").good())
            dit = dir + "/" + n;
    if (dit.empty())
        return dir + ": no acestep-v15-base/ (or acestep-v15-turbo/) with config.json";
    music_model * m = new music_model();
    std::string why = acestep_open(dit, dir + "/Qwen3-Embedding-0.6B", device, k_max_s * k_rate, &m->dit);
    if (why.empty())
        why = audio_open(dir + "/vae", device, &m->vae);
    if (!why.empty())
    {
        music_close(m);
        return why;
    }
    *out = m;
    return "";
}

//------------------------------------------------------------
//Func : music_source
//  in: file; r (in/out)
// out: empty, or what failed
//------------------------------------------------------------
std::string music_source(const std::string & file, music_req_t & r)
{
    if (file.size() < 12 || file.compare(0, 4, "RIFF") || file.compare(8, 4, "WAVE"))
        return "not a WAV file";
    const std::string magic = k_src_magic;
    for (size_t at = 12; at + 8 <= file.size();)
    {
        const size_t n = get_le(file, at + 4), b = at + 8;
        if (n > file.size() - b)
            return "the WAV file is cut off";
        if (file.compare(at, 4, k_src_id))
        {
            at = b + n + (n & 1);
            continue;
        }
        const size_t nl = file.find('\n', b + magic.size());
        qml_json_t j;
        std::string err;
        if (n < magic.size() || file.compare(b, magic.size(), magic) || nl == std::string::npos || nl >= b + n ||
            !qml_json_parse(file.data() + b + magic.size(), nl - b - magic.size(), &j, &err) || j.kind != qml_json_t::OBJ)
            return "its data of the piece is not readable";
        const qml_json_t * sec = j.get("seconds"), * gain = j.get("gain");
        if (!sec || sec->kind != qml_json_t::NUM || sec->num < 1 || sec->num > k_max_s || !gain || gain->kind != qml_json_t::NUM || !(gain->num > 0))
            return "its data of the piece is not readable";
        const size_t vals = QML_CAST(size_t, sec->num) * k_rate * k_lat, x = nl + 1;
        if (b + n - x != vals * 2)
            return "its data of the piece has another length";
        r.src.resize(vals);
        for (size_t i = 0; i < vals; i++)
        {
            const uint32_t u = QML_CAST(uint32_t, QML_CAST(uint8_t, file[x + 2 * i])) << 16 | QML_CAST(uint32_t, QML_CAST(uint8_t, file[x + 2 * i + 1])) << 24;
            memcpy(&r.src[i], &u, 4);
            if (!std::isfinite(r.src[i]))
                return "its data of the piece is not readable";
        }
        r.seconds = QML_CAST(uint32_t, sec->num), r.src_gain = QML_CAST(float, gain->num);
        for (const auto & [key, val] : { std::pair<const char *, std::string *>{ "prompt", &r.prompt }, { "lyrics", &r.lyrics }, { "vocal_language", &r.language } })
            if (const qml_json_t * v = j.get(key); v && v->kind == qml_json_t::STR && val->empty())
                *val = v->str;
        return "";
    }
    return "it carries no data of the piece (only files this server's music API made from this version on do)";
}

//------------------------------------------------------------
//Func : music_generate
//  in: m; r; wav (out); latents (out, or NULL); progress (out, or NULL); stop (or NULL); secs (out, or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string music_generate(music_model * m, const music_req_t & r, std::string & wav, std::vector<float> * latents, std::atomic<uint32_t> * progress,
                           const std::atomic<bool> * stop, double secs[3])
{
    if (!m || r.prompt.empty() || !r.seconds || r.seconds > k_max_s || !r.steps || r.steps > 1000)
        return "arguments (a prompt, seconds 1 .. " + std::to_string(k_max_s) + ", steps)";
    const auto put = [&](uint32_t p) {
        if (progress)
            progress->store(p);
    };
    const uint32_t T = r.seconds * k_rate;
    // a part made new: its frames f0 .. f1 of the new length
    const bool part = !r.src.empty();
    const uint32_t ns = QML_CAST(uint32_t, r.src.size() / k_lat), f0 = part ? QML_CAST(uint32_t, r.start * k_rate) : 0,
                   f1 = part ? std::min(T, QML_CAST(uint32_t, r.end * k_rate)) : T;
    if (part && (r.src.size() % k_lat || ns > T || r.start < 0.f || f0 >= f1 || f0 > ns || (T > ns && f1 != T) || !(r.src_gain > 0.f)))
        return "arguments (the part of the earlier piece to make new)";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> enc;
    std::string why = acestep_condition(m->dit, r.prompt, r.lyrics, r.language, r.seconds, enc, nullptr, nullptr, part);
    if (!why.empty())
        return "condition: " + why;
    const uint32_t ne = QML_CAST(uint32_t, enc.size() / k_dim);
    const bool cfg = r.guidance > 1.f;
    // the null condition on every row; the context of a piece from text alone: the silence latent and a mask of ones; of a part made new: the
    // earlier piece with silence in the part, the mask one in the part and zero outside
    std::vector<float> nul(cfg ? enc.size() : 0), ctx(QML_CAST(size_t, T) * k_ctx), x(QML_CAST(size_t, T) * k_lat), vc(x.size()), vn(cfg ? x.size() : 0),
        avg(x.size(), 0.f);
    const float * ne0 = acestep_null(m->dit), * sil = acestep_silence(m->dit);
    for (size_t i = 0; i < nul.size(); i++)
        nul[i] = ne0[i % k_dim];
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t c = 0; c < k_ctx; c++)
        {
            const bool made = t >= f0 && t < f1;
            ctx[QML_CAST(size_t, t) * k_ctx + c] = c >= k_lat ? (made ? 1.f : 0.f) : made ? sil[QML_CAST(size_t, t) * k_lat + c] : r.src[QML_CAST(size_t, t) * k_lat + c];
        }
    if (r.noise)
        memcpy(x.data(), r.noise, x.size() * 4);
    else
    {
        std::mt19937_64 g(r.seed);
        for (size_t i = 0; i < x.size(); i += 2)
        {
            const double u1 = (QML_CAST(double, g() >> 11) + 1.0) / 9007199254740993.0, u2 = QML_CAST(double, g() >> 11) / 9007199254740992.0;
            const double rr = std::sqrt(-2.0 * std::log(u1)), a = 6.283185307179586 * u2;
            x[i] = rb(QML_CAST(float, rr * std::cos(a)));
            if (i + 1 < x.size())
                x[i + 1] = rb(QML_CAST(float, rr * std::sin(a)));
        }
    }
    const std::vector<float> noise = part ? x : std::vector<float>();
    if (secs)
        secs[0] = secs_since(t0);
    put(5);
    t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < r.steps; i++)
    {
        // t = linspace(1, 0, steps + 1) as bf16 (the reference's dtype)
        const float tc = rb(QML_CAST(float, 1.0 - QML_CAST(double, i) / r.steps)), tp = rb(QML_CAST(float, 1.0 - QML_CAST(double, i + 1) / r.steps));
        why = acestep_forward(m->dit, x.data(), ctx.data(), T, enc.data(), ne, tc, tc, vc.data());
        if (why.empty() && cfg)
            why = acestep_forward(m->dit, x.data(), ctx.data(), T, nul.data(), ne, tc, tc, vn.data());
        if (!why.empty())
            return "sampling: " + why;
        if (cfg)
        {
            // APG (apg_forward, dims = time): the difference with momentum -0.75, per channel its norm over the frames limited to
            // 2.5, the part orthogonal to the conditional prediction (in double), pred = cond + (scale - 1) x that part
            for (uint32_t c = 0; c < k_lat; c++)
            {
                double n2 = 0, cc = 0, dc = 0;
                for (uint32_t t = 0; t < T; t++)
                {
                    const size_t at = QML_CAST(size_t, t) * k_lat + c;
                    avg[at] = rb(rb(vc[at] - vn[at]) + rb(-0.75f * avg[at]));
                    n2 += QML_CAST(double, avg[at]) * avg[at];
                }
                const float nrm = rb(QML_CAST(float, std::sqrt(n2))), sf = std::min(1.f, rb(2.5f / nrm));
                for (uint32_t t = 0; t < T; t++)
                {
                    const size_t at = QML_CAST(size_t, t) * k_lat + c;
                    const double d = rb(avg[at] * sf);
                    cc += QML_CAST(double, vc[at]) * vc[at], dc += d * vc[at];
                }
                const double cn = std::max(std::sqrt(cc), 1e-12);
                for (uint32_t t = 0; t < T; t++)
                {
                    const size_t at = QML_CAST(size_t, t) * k_lat + c;
                    const double d = rb(avg[at] * sf), u = vc[at] / cn, par = (dc / cn) * u;
                    const float orth = rb(QML_CAST(float, d - par));
                    vc[at] = rb(vc[at] + rb((r.guidance - 1.f) * orth));
                }
            }
        }
        const float dt = rb(tc - tp);
        for (size_t k = 0; k < x.size(); k++)
            x[k] = rb(x[k] - rb(vc[k] * dt));
        if (part && i < (r.steps + 1) / 2)
            for (size_t k = 0; k < x.size(); k++)
                if (const size_t t = k / k_lat; t < f0 || t >= f1)
                    x[k] = rb(rb(tp * noise[k]) + rb(rb(1.f - tp) * r.src[k]));
        put(5 + 85 * (i + 1) / r.steps);
        if (stop && stop->load())
        {
            if (latents)
                *latents = x;                                // the latent so far (checks of one step)
            return "stopped";
        }
    }
    if (part)
        for (uint32_t t = 0; t < ns; t++)
        {
            // the weight of the new piece: 1 in the part, falling to 0 over k_fade kept frames on each side
            const uint32_t far = t < f0 ? f0 - t : t >= f1 ? t - f1 + 1 : 0;
            const float w = far > k_fade ? 0.f : 1.f - QML_CAST(float, far) / QML_CAST(float, k_fade + 1);
            for (uint32_t c = 0; c < k_lat && far; c++)
            {
                const size_t k = QML_CAST(size_t, t) * k_lat + c;
                x[k] = rb(w * x[k] + (1.f - w) * r.src[k]);
            }
        }
    if (secs)
        secs[1] = secs_since(t0);
    if (latents)
        *latents = x;
    t0 = std::chrono::steady_clock::now();
    std::vector<float> pcm;
    why = audio_decode_frames(m->vae, x.data(), T, pcm);
    if (!why.empty())
        return "decode: " + why;
    // the peak to -1 dB (the handler's normalization), 16-bit samples, a WAV file
    const size_t n = QML_CAST(size_t, T) * k_hop;
    float peak = 0.f;
    for (float v : pcm)
        peak = std::max(peak, std::fabs(v));
    float gain = peak > 1e-9f ? std::pow(10.f, -1.f / 20.f) / peak : 1.f;
    if (part)
        gain = std::min(gain, r.src_gain);                   // the kept frames as loud as before, unless the new part would clip
    wav.clear();
    wav.reserve(44 + n * 4);
    wav += "RIFF";
    put_le(wav, QML_CAST(uint32_t, 36 + n * 4), 4);
    wav += "WAVEfmt ";
    put_le(wav, 16, 4), put_le(wav, 1, 2), put_le(wav, 2, 2), put_le(wav, k_hz, 4), put_le(wav, k_hz * 4, 4), put_le(wav, 4, 2), put_le(wav, 16, 2);
    wav += "data";
    put_le(wav, QML_CAST(uint32_t, n * 4), 4);
    for (size_t t = 0; t < n; t++)
        for (uint32_t ch = 0; ch < 2; ch++)
        {
            const float v = std::min(1.f, std::max(-1.f, pcm[QML_CAST(size_t, ch) * n + t] * gain));
            put_le(wav, QML_CAST(uint32_t, QML_CAST(int32_t, std::lround(v * 32767.f)) & 0xFFFF), 2);
        }
    put_source(wav, r, gain, x);
    if (secs)
        secs[2] = secs_since(t0);
    put(100);
    return "";
}
