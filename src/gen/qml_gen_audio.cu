// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_audio.cu — MiniMax-H3's audio VAE decoder on the engine (qml_gen_audio.h). Activations are time-major rows
// [batch][time][width] on the device. A convolution gathers each output time's input windows ([k][width], zeros outside) and
// runs one fp32 GEMM (TF32) on its folded weight [cout][k width]; a transposed convolution runs the GEMM first ([time in][k
// cout]) and gathers each output time's taps. An anti-aliased SnakeBeta is one kernel: per output time the 12 upsampled values
// of the Kaiser-sinc low-pass's window (each from 6 taps of the replicate-padded input, x 2), SnakeBeta on each, the low-pass.
#include "gen/qml_gen_audio.h"
#include "model/hf/qml_st_model.h"
#include "tensor/qml_tensor.h"
#include "common/qml_json.h"
#include "qml/qml_platform.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <tuple>
#include <vector>

namespace
{
constexpr uint32_t ka_z = 32, ka_in = 2048, ka_pre = 1024, ka_stages = 7, ka_kernels = 3, ka_dil = 3, ka_tap = 12, ka_post_k = 7;
constexpr uint32_t ka_rate[ka_stages] = { 5, 5, 2, 2, 2, 2, 2 }, ka_upk[ka_stages] = { 9, 9, 4, 4, 4, 4, 4 };
constexpr uint32_t ka_rk[ka_kernels] = { 3, 7, 11 }, ka_rd[ka_dil] = { 1, 3, 5 };

//------------------------------------------------------------
//Func : grid_of
//  in: n
// out: blocks of 256 threads for a grid-stride loop
//------------------------------------------------------------
uint32_t grid_of(uint64_t n)
{
    return QML_CAST(uint32_t, std::min<uint64_t>((n + 255) / 256, 65535ull * 8));
}

//------------------------------------------------------------
//Func : clampi
//  in: v; lo, hi
// out: v within lo .. hi
//------------------------------------------------------------
__device__ __forceinline__ int64_t clampi(int64_t v, int64_t lo, int64_t hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

//------------------------------------------------------------
//Func : gather_k
//a convolution's windows: col[b L + t][j C + c] = x[b][t + j dil - pad][c] (0 outside)
//  in: x [B][L][C]; B, L, C; k, dil, pad; col (out)
// out: none
//------------------------------------------------------------
__global__ void gather_k(const float * x, uint32_t B, uint32_t L, uint32_t C, uint32_t k, uint32_t dil, uint32_t pad, float * col)
{
    const uint64_t n = QML_CAST(uint64_t, B) * L * k * C;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t c = QML_CAST(uint32_t, i % C), j = QML_CAST(uint32_t, (i / C) % k);
        const uint64_t bt = i / (QML_CAST(uint64_t, C) * k);
        const uint32_t t = QML_CAST(uint32_t, bt % L), b = QML_CAST(uint32_t, bt / L);
        const int64_t s = QML_CAST(int64_t, t) + QML_CAST(int64_t, j) * dil - pad;
        col[i] = (s >= 0 && s < L) ? x[(QML_CAST(uint64_t, b) * L + QML_CAST(uint64_t, s)) * C + c] : 0.f;
    }
}

//------------------------------------------------------------
//Func : bias_k
//y = acc + b, then + res when res is set (the AMP block's residual add: fp32(fp32(acc + b) + res))
//  in: acc [rows][O]; b [O]; O; n; res (or NULL); y (out; may be res)
// out: none
//------------------------------------------------------------
__global__ void bias_k(const float * acc, const float * b, uint32_t O, uint64_t n, const float * res, float * y)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float v = __fadd_rn(acc[i], b[i % O]);
        if (res)
            v = __fadd_rn(v, res[i]);
        y[i] = v;
    }
}

//------------------------------------------------------------
//Func : tgather_k
//a transposed convolution's output from the GEMM over its input times: y[b][t][o] = bias[o] + sum over taps j with t + pad - j =
//s r (0 <= s < Lin) of acc[b Lin + s][j O + o]
//  in: acc [B Lin][K O]; b; B, Lin, Lout, O, K, r, pad; y (out) [B][Lout][O]
// out: none
//------------------------------------------------------------
__global__ void tgather_k(const float * acc, const float * b, uint32_t B, uint32_t Lin, uint32_t Lout, uint32_t O, uint32_t K, uint32_t r, uint32_t pad, float * y)
{
    const uint64_t n = QML_CAST(uint64_t, B) * Lout * O;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t o = QML_CAST(uint32_t, i % O), t = QML_CAST(uint32_t, (i / O) % Lout), bb = QML_CAST(uint32_t, i / (QML_CAST(uint64_t, O) * Lout));
        float s = 0.f;
        for (uint32_t j = 0; j < K; j++)
        {
            const int64_t q = QML_CAST(int64_t, t) + pad - j;
            if (q < 0 || q % r)
                continue;
            const int64_t si = q / r;
            if (si < Lin)
                s += acc[(QML_CAST(uint64_t, bb) * Lin + QML_CAST(uint64_t, si)) * (QML_CAST(uint64_t, K) * O) + QML_CAST(uint64_t, j) * O + o];
        }
        y[i] = __fadd_rn(s, b[o]);
    }
}

//------------------------------------------------------------
//Func : snake_k
//the anti-aliased SnakeBeta (Activation1d): out[t] = sum_k dn[k] v[2 t + k - 5] (indices clamped to 0 .. 2 L - 1), v = u + ib
//sin(ea u)^2, u[j] = 2 sum over taps k with j + 15 - k even of up[k] x[clamp((j + 15 - k) / 2 - 5, 0, L - 1)]
//  in: x [B][L][C]; B, L, C; ea, ib [C] — exp(alpha), 1 / (exp(beta) + 1e-9); up, dn [12]; out [B][L][C] (out)
// out: none
//------------------------------------------------------------
__global__ void snake_k(const float * x, uint32_t B, uint32_t L, uint32_t C, const float * ea, const float * ib, const float * up, const float * dn, float * out)
{
    const uint64_t n = QML_CAST(uint64_t, B) * L * C;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t c = QML_CAST(uint32_t, i % C), t = QML_CAST(uint32_t, (i / C) % L);
        const uint64_t base = (i / (QML_CAST(uint64_t, C) * L)) * L * C + c;
        const float a = ea[c], w = ib[c];
        float o = 0.f;
        for (uint32_t k = 0; k < ka_tap; k++)
        {
            const int64_t jj = clampi(2 * QML_CAST(int64_t, t) + k - 5, 0, 2 * QML_CAST(int64_t, L) - 1);
            float u = 0.f;
            for (uint32_t m = 0; m < ka_tap; m++)
            {
                const int64_t q = jj + 15 - m;
                if (q & 1)
                    continue;
                const int64_t si = clampi(q / 2 - 5, 0, QML_CAST(int64_t, L) - 1);
                u = fmaf(up[m], x[base + QML_CAST(uint64_t, si) * C], u);
            }
            u = 2.f * u;
            const float sn = sinf(a * u);
            const float v = __fadd_rn(u, __fmul_rn(w, __fmul_rn(sn, sn)));
            o = fmaf(dn[k], v, o);
        }
        out[i] = o;
    }
}

//------------------------------------------------------------
//Func : sum3_k
//the stage's mean of its AMP blocks: s = (j == 0 ? x : s + x), and / 3 after the last
//  in: s (in / out); x; n; j — block 0, 1, 2
// out: none
//------------------------------------------------------------
__global__ void sum3_k(float * s, const float * x, uint64_t n, uint32_t j)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float v = j == 0 ? x[i] : __fadd_rn(s[i], x[i]);
        if (j == ka_kernels - 1)
            v = __fdiv_rn(v, 3.f);
        s[i] = v;
    }
}

//------------------------------------------------------------
//Func : post_k
//conv_post (C -> 1, kernel 7, padding 3, no bias) and the clamp: y[b][t] = clamp(sum_k sum_c w[c][k] x[b][t + k - 3][c], -1, 1)
//  in: x [B][L][C]; B, L, C; w [C][7]; y [B][L] (out)
// out: none
//------------------------------------------------------------
__global__ void post_k(const float * x, uint32_t B, uint32_t L, uint32_t C, const float * w, float * y)
{
    const uint64_t n = QML_CAST(uint64_t, B) * L;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t t = QML_CAST(uint32_t, i % L);
        const uint64_t b = i / L;
        float s = 0.f;
        for (uint32_t k = 0; k < ka_post_k; k++)
        {
            const int64_t si = QML_CAST(int64_t, t) + k - 3;
            if (si < 0 || si >= L)
                continue;
            for (uint32_t c = 0; c < C; c++)
                s = fmaf(w[c * ka_post_k + k], x[(b * L + QML_CAST(uint64_t, si)) * C + c], s);
        }
        y[i] = fminf(1.f, fmaxf(-1.f, s));
    }
}

//------------------------------------------------------------
//Func : psnake_k
//Snake without resampling (AutoencoderOobleck's Snake1d): y = x + ib sin^2(ea x) per channel
//  in: x [n][C]; n — rows; C; ea, ib [C]; y (out)
// out: none
//------------------------------------------------------------
__global__ void psnake_k(const float * x, uint64_t n, uint32_t C, const float * ea, const float * ib, float * y)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n * C; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t c = QML_CAST(uint32_t, i % C);
        const float v = x[i], sn = sinf(ea[c] * v);
        y[i] = v + ib[c] * sn * sn;
    }
}

constexpr uint32_t ko_z = 64, ko_blocks = 5, ko_units = 3, ko_hop = 1920, ko_core = 384, ko_over = 64;   // AutoencoderOobleck (ACE-Step 1.5)
constexpr uint32_t ko_rate[ko_blocks] = { 10, 6, 4, 4, 2 }, ko_ch[ko_blocks + 1] = { 2048, 1024, 512, 256, 128, 128 }, ko_dil[ko_units] = { 1, 3, 9 };

//------------------------------------------------------------
//Type : aconv — one convolution (folded weight on the device)
//------------------------------------------------------------
struct aconv
{
    float *  w = nullptr, * b = nullptr;   // conv: [cout][k cin]; transposed: [k cout][cin]
    uint32_t cin = 0, cout = 0, k = 0, dil = 1, pad = 0, r = 1;
    bool     tr = false;
};

//------------------------------------------------------------
//Type : aact — one anti-aliased SnakeBeta
//------------------------------------------------------------
struct aact
{
    float * ea = nullptr, * ib = nullptr, * up = nullptr, * dn = nullptr;
};
} // namespace

//------------------------------------------------------------
//Type : audio_dec — the decoder (qml_gen_audio.h)
//------------------------------------------------------------
struct audio_dec
{
    int            device = 0;
    cudaStream_t   st = nullptr;
    float          mean[ka_z] = {}, sd[ka_z] = {};
    aconv          in, pre, ups[ka_stages];
    aconv          c1[ka_stages * ka_kernels][ka_dil], c2[ka_stages * ka_kernels][ka_dil];
    aact           a1[ka_stages * ka_kernels][ka_dil], a2[ka_stages * ka_kernels][ka_dil], post;
    float *        wpost = nullptr;
    std::map<std::tuple<uint32_t, uint32_t>, std::pair<uint32_t, qml_tensor_gemm_plan_t *>> plans;   // (n, k) -> (rows, plan)
    float *        buf[6] = {};                  // x, block, sum, activation, conv1 out, GEMM out
    float *        col = nullptr;
    size_t         buf_n = 0, col_n = 0;
    // kind oobleck (ACE-Step 1.5's AutoencoderOobleck decoder, 48 kHz stereo from 25 latent frames a second)
    bool           oob = false;
    aconv          ob_in, ob_out, ob_up[ko_blocks], ob_c1[ko_blocks][ko_units], ob_c2[ko_blocks][ko_units];
    float *        ob_sn[2 + ko_blocks * (1 + 2 * ko_units)][2] = {};   // each Snake's exp(alpha), 1 / (exp(beta) + 1e-9)
};

namespace
{
//------------------------------------------------------------
//Func : aread
//a tensor's values as fp32 (stored fp32 or bf16)
//  in: ix; name; n; out (out)
// out: true when read
//------------------------------------------------------------
bool aread(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, size_t n, std::vector<float> & out)
{
    auto e = ix.find(name);
    if (e != ix.end() && e->second.dtype == "BF16" && e->second.bytes == n * 2)
    {
        // bf16 in the file (ACE-Step's VAE): widened
        std::vector<uint16_t> raw(n);
        const int bfd = open(e->second.file.c_str(), O_RDONLY);
        const bool ok = bfd >= 0 && pread(bfd, raw.data(), n * 2, QML_CAST(off_t, e->second.off)) == QML_CAST(ssize_t, n * 2);
        if (bfd >= 0)
            close(bfd);
        out.resize(n);
        for (size_t i = 0; ok && i < n; i++)
        {
            const uint32_t u = QML_CAST(uint32_t, raw[i]) << 16;
            memcpy(&out[i], &u, 4);
        }
        return ok;
    }
    if (e == ix.end() || e->second.dtype != "F32" || e->second.bytes != n * 4)
        return false;
    out.resize(n);
    const int fd = open(e->second.file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    uint64_t got = 0;
    while (got < n * 4)
    {
        const ssize_t r = pread(fd, QML_PTR_CAST(char *, out.data()) + got, std::min<uint64_t>(n * 4 - got, 1ull << 30), QML_CAST(off_t, e->second.off + got));
        if (r <= 0)
            break;
        got += QML_CAST(uint64_t, r);
    }
    close(fd);
    return got == n * 4;
}

//------------------------------------------------------------
//Func : upload
//  in: v; dst (out)
// out: true when copied
//------------------------------------------------------------
bool upload(const std::vector<float> & v, float ** dst)
{
    return cudaMalloc(dst, v.size() * 4) == cudaSuccess && cudaMemcpy(*dst, v.data(), v.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

//------------------------------------------------------------
//Func : load_conv
//a weight-normed (weight_g / weight_v) or plain (weight) convolution, folded: w = v g / |v| per output channel (per input
//channel of a transposed one: torch's weight_norm over dim 0), laid out for the GEMM
//  in: ix; p — name prefix; c (in / out: cin, cout, k, tr set); norm; bias
// out: empty, or what failed
//------------------------------------------------------------
std::string load_conv(const std::map<std::string, qml_st_entry_t> & ix, const std::string & p, aconv & c, bool norm, bool bias)
{
    const uint32_t d0 = c.tr ? c.cin : c.cout, d1 = c.tr ? c.cout : c.cin;   // torch's [d0][d1][k]
    const size_t n = QML_CAST(size_t, d0) * d1 * c.k;
    std::vector<float> v, g, b;
    if (!aread(ix, p + (norm ? "weight_v" : "weight"), n, v) || (norm && !aread(ix, p + "weight_g", d0, g)))
        return p + "weight";
    if (norm)
        for (uint32_t i = 0; i < d0; i++)
        {
            double s = 0;
            for (size_t j = 0; j < QML_CAST(size_t, d1) * c.k; j++)
                s += QML_CAST(double, v[i * d1 * c.k + j]) * QML_CAST(double, v[i * d1 * c.k + j]);
            const float f = g[i] / QML_CAST(float, std::sqrt(s));
            for (size_t j = 0; j < QML_CAST(size_t, d1) * c.k; j++)
                v[i * d1 * c.k + j] *= f;
        }
    std::vector<float> w(n);
    for (uint32_t i = 0; i < d0; i++)
        for (uint32_t j = 0; j < d1; j++)
            for (uint32_t k = 0; k < c.k; k++)
            {
                const float x = v[(QML_CAST(size_t, i) * d1 + j) * c.k + k];
                if (c.tr)   // [cin = i][cout = j][k] -> [k cout + j][cin]
                    w[(QML_CAST(size_t, k) * c.cout + j) * c.cin + i] = x;
                else        // [cout = i][cin = j][k] -> [cout][k cin + j]
                    w[QML_CAST(size_t, i) * c.k * c.cin + QML_CAST(size_t, k) * c.cin + j] = x;
            }
    if (!upload(w, &c.w))
        return p + "weight: device";
    if (bias && (!aread(ix, p + "bias", c.cout, b) || !upload(b, &c.b)))
        return p + "bias";
    return "";
}

//------------------------------------------------------------
//Func : load_act
//  in: ix; p — the Activation1d's prefix; ch; a (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string load_act(const std::map<std::string, qml_st_entry_t> & ix, const std::string & p, uint32_t ch, aact & a)
{
    std::vector<float> al, be, up, dn;
    if (!aread(ix, p + "act.alpha", ch, al) || !aread(ix, p + "act.beta", ch, be) || !aread(ix, p + "upsample.filter", ka_tap, up) ||
        !aread(ix, p + "downsample.lowpass.filter", ka_tap, dn))
        return p;
    for (uint32_t c = 0; c < ch; c++)
        al[c] = expf(al[c]), be[c] = 1.f / (expf(be[c]) + 1e-9f);
    if (!upload(al, &a.ea) || !upload(be, &a.ib) || !upload(up, &a.up) || !upload(dn, &a.dn))
        return p + ": device";
    return "";
}

//------------------------------------------------------------
//Func : free_conv / free_act
//  in: c / a
// out: none
//------------------------------------------------------------
void free_conv(aconv & c)
{
    cudaFree(c.w), cudaFree(c.b);
    c.w = c.b = nullptr;
}
void free_act(aact & a)
{
    cudaFree(a.ea), cudaFree(a.ib), cudaFree(a.up), cudaFree(a.dn);
    a.ea = a.ib = a.up = a.dn = nullptr;
}

//------------------------------------------------------------
//Func : agemm
//out[m][n] = x[m][k] w[n][k]^T in fp32 with TF32 (the shape's plan, made again for more rows; 8 MiB of workspace each)
//  in: a; w; n, k; x; m; out
// out: true when it ran
//------------------------------------------------------------
bool agemm(audio_dec * a, const float * w, uint32_t n, uint32_t k, const float * x, uint32_t m, float * out)
{
    auto & p = a->plans[std::make_tuple(n, k)];
    if (p.second && p.first < m)
        qml_tensor_gemm_plan_destroy(p.second), p.second = nullptr;
    if (!p.second)
    {
        if (qml_tensor_gemm_plan_create_f32(n, k, m, 8ull << 20, &p.second) != QML_TENSOR_OK)
            return false;
        qml_tensor_gemm_plan_by_rows(p.second);
        p.first = m;
    }
    return qml_tensor_gemm_run(p.second, x, k, w, out, n, m, a->st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : conv
//y = conv(x) (+ res): a convolution or a transposed one on time-major rows
//  in: a; c; x [B][L][cin]; B, L; y (out) [B][L out][cout]; res (or NULL; conv only)
// out: empty, or what failed
//------------------------------------------------------------
std::string conv(audio_dec * a, const aconv & c, const float * x, uint32_t B, uint32_t L, float * y, const float * res)
{
    float * acc = a->buf[5];
    if (c.tr)
    {
        if (!agemm(a, c.w, c.k * c.cout, c.cin, x, B * L, acc))
            return "transposed GEMM";
        const uint32_t Lo = L * c.r;
        tgather_k<<<grid_of(QML_CAST(uint64_t, B) * Lo * c.cout), 256, 0, a->st>>>(acc, c.b, B, L, Lo, c.cout, c.k, c.r, c.pad, y);
        return "";
    }
    const float * in = x;
    if (c.k > 1)
    {
        gather_k<<<grid_of(QML_CAST(uint64_t, B) * L * c.k * c.cin), 256, 0, a->st>>>(x, B, L, c.cin, c.k, c.dil, c.pad, a->col);
        in = a->col;
    }
    if (!agemm(a, c.w, c.cout, c.k * c.cin, in, B * L, acc))
        return "GEMM";
    bias_k<<<grid_of(QML_CAST(uint64_t, B) * L * c.cout), 256, 0, a->st>>>(acc, c.b, c.cout, QML_CAST(uint64_t, B) * L * c.cout, res, y);
    return "";
}

//------------------------------------------------------------
//Func : act
//  in: a; s; x; B, L, C; out
// out: none
//------------------------------------------------------------
void act(audio_dec * a, const aact & s, const float * x, uint32_t B, uint32_t L, uint32_t C, float * out)
{
    snake_k<<<grid_of(QML_CAST(uint64_t, B) * L * C), 256, 0, a->st>>>(x, B, L, C, s.ea, s.ib, s.up, s.dn, out);
}
} // namespace

namespace
{
//------------------------------------------------------------
//Func : oob_snake
//  in: ix; p — the Snake's prefix; ch; dst (out) — exp(alpha), 1 / (exp(beta) + 1e-9) on the device
// out: empty, or what failed
//------------------------------------------------------------
std::string oob_snake(const std::map<std::string, qml_st_entry_t> & ix, const std::string & p, uint32_t ch, float * dst[2])
{
    std::vector<float> al, be;
    if (!aread(ix, p + "alpha", ch, al) || !aread(ix, p + "beta", ch, be))
        return p;
    for (uint32_t c = 0; c < ch; c++)
        al[c] = expf(al[c]), be[c] = 1.f / (expf(be[c]) + 1e-9f);
    return upload(al, &dst[0]) && upload(be, &dst[1]) ? "" : p + ": device";
}

//------------------------------------------------------------
//Func : oob_open
//kind oobleck: the decoder's convolutions (weight norm folded) and Snakes
//  in: ix; a
// out: empty, or what failed
//------------------------------------------------------------
std::string oob_open(const std::map<std::string, qml_st_entry_t> & ix, audio_dec * a)
{
    a->oob = true;
    uint32_t sn = 0;
    a->ob_in.cin = ko_z, a->ob_in.cout = ko_ch[0], a->ob_in.k = 7, a->ob_in.pad = 3;
    std::string why = load_conv(ix, "decoder.conv1.", a->ob_in, true, true);
    for (uint32_t b = 0; b < ko_blocks && why.empty(); b++)
    {
        const std::string p = "decoder.block." + std::to_string(b) + ".";
        const uint32_t ci = ko_ch[b], co = ko_ch[b + 1], r = ko_rate[b];
        why = oob_snake(ix, p + "snake1.", ci, a->ob_sn[sn++]);
        aconv & u = a->ob_up[b];
        u.cin = ci, u.cout = co, u.k = 2 * r, u.r = r, u.pad = (r + 1) / 2, u.tr = true;
        if (why.empty())
            why = load_conv(ix, p + "conv_t1.", u, true, true);
        for (uint32_t i = 0; i < ko_units && why.empty(); i++)
        {
            const std::string q = p + "res_unit" + std::to_string(i + 1) + ".";
            aconv & c1 = a->ob_c1[b][i], & c2 = a->ob_c2[b][i];
            c1.cin = c1.cout = co, c1.k = 7, c1.dil = ko_dil[i], c1.pad = 3 * ko_dil[i];
            c2.cin = c2.cout = co, c2.k = 1;
            why = oob_snake(ix, q + "snake1.", co, a->ob_sn[sn++]);
            if (why.empty())
                why = load_conv(ix, q + "conv1.", c1, true, true);
            if (why.empty())
                why = oob_snake(ix, q + "snake2.", co, a->ob_sn[sn++]);
            if (why.empty())
                why = load_conv(ix, q + "conv2.", c2, true, true);
        }
    }
    if (why.empty())
        why = oob_snake(ix, "decoder.snake1.", ko_ch[ko_blocks], a->ob_sn[sn++]);
    a->ob_out.cin = ko_ch[ko_blocks], a->ob_out.cout = 2, a->ob_out.k = 7, a->ob_out.pad = 3;
    if (why.empty())
        why = load_conv(ix, "decoder.conv2.", a->ob_out, true, false);
    if (why.empty() && !upload(std::vector<float>(2, 0.f), &a->ob_out.b))   // no bias
        why = "decoder.conv2: device";
    return why;
}

//------------------------------------------------------------
//Func : oob_tile
//one window of latent frames through the decoder
//  in: a; z [W][64] (on the device, in buf[3]); W; y — buf holding the result [1920 W][2]
// out: empty, or what failed
//------------------------------------------------------------
std::string oob_tile(audio_dec * a, uint32_t W, float ** y)
{
    float * x = a->buf[0], * t1 = a->buf[1], * t2 = a->buf[2], * z = a->buf[3], * xn = a->buf[4];
    uint32_t L = W, sn = 0;
    std::string why = conv(a, a->ob_in, z, 1, L, x, nullptr);
    for (uint32_t b = 0; b < ko_blocks && why.empty(); b++)
    {
        const uint32_t ci = ko_ch[b], co = ko_ch[b + 1];
        psnake_k<<<grid_of(QML_CAST(uint64_t, L) * ci), 256, 0, a->st>>>(x, L, ci, a->ob_sn[sn][0], a->ob_sn[sn][1], t1);
        sn++;
        why = conv(a, a->ob_up[b], t1, 1, L, xn, nullptr);
        L *= ko_rate[b];
        std::swap(x, xn);
        for (uint32_t i = 0; i < ko_units && why.empty(); i++)
        {
            psnake_k<<<grid_of(QML_CAST(uint64_t, L) * co), 256, 0, a->st>>>(x, L, co, a->ob_sn[sn][0], a->ob_sn[sn][1], t1);
            sn++;
            why = conv(a, a->ob_c1[b][i], t1, 1, L, t2, nullptr);
            psnake_k<<<grid_of(QML_CAST(uint64_t, L) * co), 256, 0, a->st>>>(t2, L, co, a->ob_sn[sn][0], a->ob_sn[sn][1], t1);
            sn++;
            if (why.empty())
                why = conv(a, a->ob_c2[b][i], t1, 1, L, x, x);   // x = x + conv2(...)
        }
    }
    if (!why.empty())
        return why;
    psnake_k<<<grid_of(QML_CAST(uint64_t, L) * ko_ch[ko_blocks]), 256, 0, a->st>>>(x, L, ko_ch[ko_blocks], a->ob_sn[sn][0], a->ob_sn[sn][1], t1);
    why = conv(a, a->ob_out, t1, 1, L, t2, nullptr);
    *y = t2;
    return why;
}
} // namespace

//------------------------------------------------------------
//Func : audio_decode_frames
//  in: a; z; n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string audio_decode_frames(audio_dec * a, const float * z, uint32_t n, std::vector<float> & out)
{
    if (!a || !a->oob || !z || !n)
        return "arguments (an AutoencoderOobleck decoder, frames)";
    cudaSetDevice(a->device);
    // windows of a core of ko_core frames with ko_over more on each side (the official handler's overlap-discard tiling); the
    // buffers for the largest window, only during the decode
    const uint32_t Wm = std::min(n, ko_core + 2 * ko_over);
    const size_t need = QML_CAST(size_t, Wm) * ko_hop * 2 * ko_ch[ko_blocks], col = QML_CAST(size_t, Wm) * ko_hop * 7 * ko_ch[ko_blocks];
    std::string why;
    for (float *& b : a->buf)
        if (why.empty() && cudaMalloc(&b, need * 4) != cudaSuccess)
            why = "device memory";
    if (why.empty() && cudaMalloc(&a->col, col * 4) != cudaSuccess)
        why = "device memory";
    out.assign(2ull * n * ko_hop, 0.f);
    std::vector<float> pcm;
    for (uint32_t c0 = 0; c0 < n && why.empty(); c0 += ko_core)
    {
        const uint32_t c1 = std::min(n, c0 + ko_core), w0 = c0 > ko_over ? c0 - ko_over : 0, w1 = std::min(n, c1 + ko_over), W = w1 - w0;
        if (cudaMemcpyAsync(a->buf[3], z + QML_CAST(size_t, w0) * ko_z, QML_CAST(size_t, W) * ko_z * 4, cudaMemcpyHostToDevice, a->st) != cudaSuccess)
            why = "copy";
        float * y = nullptr;
        if (why.empty())
            why = oob_tile(a, W, &y);
        pcm.resize(QML_CAST(size_t, W) * ko_hop * 2);
        if (why.empty() && (cudaMemcpyAsync(pcm.data(), y, pcm.size() * 4, cudaMemcpyDeviceToHost, a->st) != cudaSuccess ||
                            cudaStreamSynchronize(a->st) != cudaSuccess || cudaGetLastError() != cudaSuccess))
            why = "kernels";
        for (uint32_t t = c0 * ko_hop; why.empty() && t < c1 * ko_hop; t++)
            for (uint32_t ch = 0; ch < 2; ch++)
                out[QML_CAST(size_t, ch) * n * ko_hop + t] = pcm[QML_CAST(size_t, t - w0 * ko_hop) * 2 + ch];
    }
    cudaStreamSynchronize(a->st);
    for (float *& b : a->buf)
        cudaFree(b), b = nullptr;
    cudaFree(a->col), a->col = nullptr, a->buf_n = a->col_n = 0;
    return why;
}

//------------------------------------------------------------
//Func : audio_close
//  in: a
// out: none
//------------------------------------------------------------
void audio_close(audio_dec * a)
{
    if (!a)
        return;
    cudaSetDevice(a->device);
    free_conv(a->ob_in), free_conv(a->ob_out);
    for (uint32_t b = 0; b < ko_blocks; b++)
    {
        free_conv(a->ob_up[b]);
        for (uint32_t i = 0; i < ko_units; i++)
            free_conv(a->ob_c1[b][i]), free_conv(a->ob_c2[b][i]);
    }
    for (auto & sp : a->ob_sn)
        cudaFree(sp[0]), cudaFree(sp[1]);
    free_conv(a->in), free_conv(a->pre);
    for (aconv & c : a->ups)
        free_conv(c);
    for (uint32_t i = 0; i < ka_stages * ka_kernels; i++)
        for (uint32_t d = 0; d < ka_dil; d++)
            free_conv(a->c1[i][d]), free_conv(a->c2[i][d]), free_act(a->a1[i][d]), free_act(a->a2[i][d]);
    free_act(a->post);
    cudaFree(a->wpost);
    for (auto & p : a->plans)
        qml_tensor_gemm_plan_destroy(p.second.second);
    for (float * b : a->buf)
        cudaFree(b);
    cudaFree(a->col);
    if (a->st)
        cudaStreamDestroy(a->st);
    delete a;
}

//------------------------------------------------------------
//Func : audio_open
//  in: dir; device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string audio_open(const std::string & dir, int device, audio_dec ** out)
{
    *out = nullptr;
    std::ifstream cf(dir + "/config.json");
    const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cfg.find("\"AutoencoderOobleck\"") != std::string::npos)
    {
        // kind oobleck: ACE-Step 1.5's VAE (the decoder; no latent mean / std)
        std::map<std::string, qml_st_entry_t> oix;
        if (!qml_st_index(dir, oix))
            return dir + ": safetensors index";
        audio_dec * o = new audio_dec();
        o->device = device;
        std::string ow;
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&o->st, cudaStreamNonBlocking) != cudaSuccess)
            ow = "device stream";
        if (ow.empty())
            ow = oob_open(oix, o);
        if (!ow.empty())
        {
            audio_close(o);
            return ow;
        }
        *out = o;
        return "";
    }
    qml_json_t j;
    std::string err;
    if (cfg.find("\"AutoencoderKLMiniMaxH3Audio\"") == std::string::npos || !qml_json_parse(cfg.data(), cfg.size(), &j, &err))
        return dir + "/config.json: AutoencoderKLMiniMaxH3Audio " + err;
    const qml_json_t * jm = j.get("latents_mean"), * js = j.get("latents_std");
    if (!jm || !js || jm->arr.size() != ka_z || js->arr.size() != ka_z)
        return "config.json: latents_mean / latents_std of 32";
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    audio_dec * a = new audio_dec();
    a->device = device;
    for (uint32_t c = 0; c < ka_z; c++)
        a->mean[c] = QML_CAST(float, jm->arr[c].num), a->sd[c] = QML_CAST(float, js->arr[c].num);
    std::string why;
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&a->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "device stream";
    a->in.cin = ka_z, a->in.cout = ka_in, a->in.k = 1;
    if (why.empty())
        why = load_conv(ix, "dec_in_proj.", a->in, false, true);
    a->pre.cin = ka_in, a->pre.cout = ka_pre, a->pre.k = 7, a->pre.pad = 3;
    if (why.empty())
        why = load_conv(ix, "decoder.conv_pre.", a->pre, true, true);
    uint32_t ch = ka_pre;
    for (uint32_t s = 0; s < ka_stages && why.empty(); s++)
    {
        aconv & u = a->ups[s];
        u.cin = ch, u.cout = ch / 2, u.k = ka_upk[s], u.r = ka_rate[s], u.pad = (ka_upk[s] - ka_rate[s]) / 2, u.tr = true;
        why = load_conv(ix, "decoder.ups." + std::to_string(s) + ".0.", u, true, true);
        ch /= 2;
        for (uint32_t kb = 0; kb < ka_kernels && why.empty(); kb++)
        {
            const uint32_t bi = s * ka_kernels + kb, k = ka_rk[kb];
            const std::string p = "decoder.resblocks." + std::to_string(bi) + ".";
            for (uint32_t d = 0; d < ka_dil && why.empty(); d++)
            {
                aconv & x1 = a->c1[bi][d], & x2 = a->c2[bi][d];
                x1.cin = x1.cout = x2.cin = x2.cout = ch, x1.k = x2.k = k, x1.dil = ka_rd[d], x1.pad = (k * ka_rd[d] - ka_rd[d]) / 2, x2.pad = (k - 1) / 2;
                why = load_conv(ix, p + "convs1." + std::to_string(d) + ".", x1, true, true);
                if (why.empty())
                    why = load_conv(ix, p + "convs2." + std::to_string(d) + ".", x2, true, true);
                if (why.empty())
                    why = load_act(ix, p + "activations." + std::to_string(2 * d) + ".", ch, a->a1[bi][d]);
                if (why.empty())
                    why = load_act(ix, p + "activations." + std::to_string(2 * d + 1) + ".", ch, a->a2[bi][d]);
            }
        }
    }
    if (why.empty())
        why = load_act(ix, "decoder.activation_post.", ch, a->post);
    if (why.empty())
    {
        std::vector<float> v, g;
        if (!aread(ix, "decoder.conv_post.weight_v", 1ull * ch * ka_post_k, v) || !aread(ix, "decoder.conv_post.weight_g", 1, g))
            why = "decoder.conv_post";
        else
        {
            double s = 0;
            for (float x : v)
                s += QML_CAST(double, x) * QML_CAST(double, x);
            const float f = g[0] / QML_CAST(float, std::sqrt(s));
            for (float & x : v)
                x *= f;
            if (!upload(v, &a->wpost))
                why = "decoder.conv_post: device";
        }
    }
    if (!why.empty())
    {
        audio_close(a);
        return why;
    }
    *out = a;
    return "";
}

//------------------------------------------------------------
//Func : audio_decode
//  in: a; z; channels; n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string audio_run(audio_dec * a, const float * z, uint32_t channels, uint32_t n, std::vector<float> & out);

std::string audio_decode(audio_dec * a, const float * z, uint32_t channels, uint32_t n, std::vector<float> & out)
{
    if (!a || !z || !channels || channels > 2 || !n)
        return "arguments";
    cudaSetDevice(a->device);
    const std::string why = audio_run(a, z, channels, n, out);
    // the buffers only during a decode (the DiT keeps the GPU)
    cudaStreamSynchronize(a->st);
    for (float *& b : a->buf)
        cudaFree(b), b = nullptr;
    cudaFree(a->col), a->col = nullptr, a->buf_n = a->col_n = 0;
    return why;
}

//------------------------------------------------------------
//Func : audio_run
//audio_decode's work (audio_decode frees the buffers)
//  in: as audio_decode
// out: empty, or what failed
//------------------------------------------------------------
std::string audio_run(audio_dec * a, const float * z, uint32_t channels, uint32_t n, std::vector<float> & out)
{
    const uint32_t B = channels;
    // the largest activation and gathered windows of the stages
    size_t need = QML_CAST(size_t, B) * n * ka_in, col = 0;
    uint32_t L = n, ch = ka_pre;
    col = std::max(col, QML_CAST(size_t, B) * L * 7 * ka_in);
    for (uint32_t s = 0; s < ka_stages; s++)
    {
        need = std::max(need, QML_CAST(size_t, B) * L * ka_upk[s] * (ch / 2));   // the transposed GEMM's output
        L *= ka_rate[s], ch /= 2;
        need = std::max(need, QML_CAST(size_t, B) * L * ch);
        col = std::max(col, QML_CAST(size_t, B) * L * 11 * ch);
    }
    if (need > a->buf_n || col > a->col_n)
    {
        for (float *& b : a->buf)
            cudaFree(b), b = nullptr;
        cudaFree(a->col), a->col = nullptr, a->buf_n = a->col_n = 0;
        for (float *& b : a->buf)
            if (cudaMalloc(&b, need * 4) != cudaSuccess)
                return "device memory";
        if (cudaMalloc(&a->col, col * 4) != cudaSuccess)
            return "device memory";
        a->buf_n = need, a->col_n = col;
    }
    float * x = a->buf[0], * xb = a->buf[1], * sum = a->buf[2], * t1 = a->buf[3], * t2 = a->buf[4];
    // x std + mean, time-major [B][n][32]
    std::vector<float> zt(QML_CAST(size_t, B) * n * ka_z);
    for (uint32_t b = 0; b < B; b++)
        for (uint32_t c = 0; c < ka_z; c++)
            for (uint32_t t = 0; t < n; t++)
            {
                const float m = QML_CAST(float, QML_CAST(double, z[(QML_CAST(size_t, b) * ka_z + c) * n + t]) * QML_CAST(double, a->sd[c]));
                zt[(QML_CAST(size_t, b) * n + t) * ka_z + c] = QML_CAST(float, QML_CAST(double, m) + QML_CAST(double, a->mean[c]));
            }
    if (cudaMemcpyAsync(t1, zt.data(), zt.size() * 4, cudaMemcpyHostToDevice, a->st) != cudaSuccess)
        return "copy";
    std::string why = conv(a, a->in, t1, B, n, t2, nullptr);
    if (why.empty())
        why = conv(a, a->pre, t2, B, n, x, nullptr);
    L = n, ch = ka_pre;
    for (uint32_t s = 0; s < ka_stages && why.empty(); s++)
    {
        why = conv(a, a->ups[s], x, B, L, xb, nullptr);
        L *= ka_rate[s], ch /= 2;
        if (cudaMemcpyAsync(x, xb, QML_CAST(size_t, B) * L * ch * 4, cudaMemcpyDeviceToDevice, a->st) != cudaSuccess)
            return "copy";
        const uint64_t nn = QML_CAST(uint64_t, B) * L * ch;
        for (uint32_t kb = 0; kb < ka_kernels && why.empty(); kb++)
        {
            const uint32_t bi = s * ka_kernels + kb;
            if (kb > 0 && cudaMemcpyAsync(xb, x, nn * 4, cudaMemcpyDeviceToDevice, a->st) != cudaSuccess)
                return "copy";
            for (uint32_t d = 0; d < ka_dil && why.empty(); d++)
            {
                act(a, a->a1[bi][d], xb, B, L, ch, t1);
                why = conv(a, a->c1[bi][d], t1, B, L, t2, nullptr);
                act(a, a->a2[bi][d], t2, B, L, ch, t1);
                if (why.empty())
                    why = conv(a, a->c2[bi][d], t1, B, L, xb, xb);
            }
            sum3_k<<<grid_of(nn), 256, 0, a->st>>>(sum, xb, nn, kb);
        }
        std::swap(x, sum);
    }
    if (!why.empty())
        return why;
    act(a, a->post, x, B, L, ch, t1);
    post_k<<<grid_of(QML_CAST(uint64_t, B) * L), 256, 0, a->st>>>(t1, B, L, ch, a->wpost, t2);
    out.resize(QML_CAST(size_t, B) * L);
    if (cudaMemcpyAsync(out.data(), t2, out.size() * 4, cudaMemcpyDeviceToHost, a->st) != cudaSuccess || cudaStreamSynchronize(a->st) != cudaSuccess)
        return "kernels";
    return "";
}
