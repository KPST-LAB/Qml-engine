// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_text.cu — the text encoders of the video models on the engine's kernels (qml_gen_text.h). Wan2.2's
// umT5-XXL (kind umt5): per layer the T5 RMS
// norm, GEMM Q | K | V, the attention with the layer's relative position bias and the padding mask (this file's kernel, 512 x
// 512 per head), GEMM O and the residual add, the norm, GEMM gate | fc1, GELU (tanh, bf16 op by op) times fc1, GEMM wo and the
// add; the final norm. The weights of one layer at a time copied from the pinned host image. MiniMax-H3's Qwen3-VL-32B (kind
// qwen3vl, the language model to layer 50): this file's second part, two layer buffers so that the copy of the next layer runs
// beside the kernels of this one.
#include "gen/qml_gen_text.h"
#include "attention/qml_attention_sdpa.h"
#include "model/vision/qml_vision_vit.h"
#include "model/hf/qml_st_model.h"
#include "tensor/qml_tensor.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "model/tokenizer/qml_ugm.h"
#include "common/qml_unicode.h"
#include "qml/qml_model.h"
#include "qml/qml_platform.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <thread>
#include <tuple>
#include <vector>

namespace
{
constexpr uint32_t k_dim = 4096, k_heads = 64, k_hd = 64, k_ffn = 10240, k_len = 512, k_layers = 24, k_buckets = 32, k_vocab = 256384;
constexpr uint32_t k_nt = 256;     // threads of the row kernels
constexpr float    k_eps = 1e-6f;
// one layer's image: Q | K | V [3 dim][dim], O [dim][dim], gate | fc1 [2 ffn][dim], wo [dim][ffn] (bf16), norm 1, norm 2 [dim],
// relative bias [32][64] (fp32)
constexpr size_t k_qkv = 0, k_o = k_qkv + 3ull * k_dim * k_dim * 2, k_wi = k_o + 1ull * k_dim * k_dim * 2, k_wo = k_wi + 2ull * k_ffn * k_dim * 2,
                 k_n1 = k_wo + 1ull * k_dim * k_ffn * 2, k_n2 = k_n1 + k_dim * 4ull, k_rb = k_n2 + k_dim * 4ull, k_layer = k_rb + k_buckets * k_heads * 4ull;

//------------------------------------------------------------
//Func : bf
//  in: v
// out: v rounded to bf16
//------------------------------------------------------------
__device__ __forceinline__ float bf(float v)
{
    return __bfloat162float(__float2bfloat16_rn(v));
}

//------------------------------------------------------------
//Func : block_sum
//the sum of v over the block (k_nt threads), the same value to every thread
//  in: v; sh — k_nt / 32 floats of shared memory
// out: the sum
//------------------------------------------------------------
__device__ __forceinline__ float block_sum(float v, float * sh)
{
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (uint32_t i = 0; i < k_nt / 32; i++)
        s += sh[i];
    return s;
}

//------------------------------------------------------------
//Func : t5norm_k
//block per row: T5LayerNorm on a bf16 row: x times rsqrt(mean(x^2) + eps) in fp32 -> bf16 (type_as the weight), times the
//weight -> bf16
//  in: x [rows][dim]; w [dim]; out [rows][dim]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) t5norm_k(const __nv_bfloat16 * x, const float * w, __nv_bfloat16 * out)
{
    __shared__ float sh[k_nt / 32];
    constexpr uint32_t per = k_dim / k_nt;
    const uint64_t r = blockIdx.x;
    float v[per], s = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < per; i++)
        v[i] = __bfloat162float(x[r * k_dim + threadIdx.x + i * k_nt]), s += v[i] * v[i];
    const float rs = rsqrtf(block_sum(s, sh) / k_dim + k_eps);
#pragma unroll
    for (uint32_t i = 0; i < per; i++)
    {
        const uint32_t d = threadIdx.x + i * k_nt;
        out[r * k_dim + d] = __float2bfloat16_rn(w[d] * bf(v[i] * rs));
    }
}

//------------------------------------------------------------
//Func : round_k
//out = bf16(acc) (a linear's output, no bias)
//  in: acc; n; out
// out: none
//------------------------------------------------------------
__global__ void round_k(const float * acc, uint64_t n, __nv_bfloat16 * out)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(acc[i]);
}

//------------------------------------------------------------
//Func : add_k
//x = bf16(x + bf16(acc)) (a bf16 residual add of a linear's output)
//  in: x; acc; n
// out: none
//------------------------------------------------------------
__global__ void add_k(__nv_bfloat16 * x, const float * acc, uint64_t n)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + bf(acc[i]));
}

//------------------------------------------------------------
//Func : gelu_k
//h = bf16(fc1 x gelu(gate)): the reference's GELU module on bf16 tensors, every op rounded (pow, x 0.044715, +, x sqrt(2 / pi),
//tanh, 1 +, 0.5 x, x), then times fc1's output
//  in: acc [rows][2 ffn] (gate | fc1 sums); rows; h [rows][ffn]
// out: none
//------------------------------------------------------------
__global__ void gelu_k(const float * acc, uint64_t rows, __nv_bfloat16 * h)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * k_ffn; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / k_ffn, c = i % k_ffn;
        const float g = bf(acc[r * 2 * k_ffn + c]), f = bf(acc[r * 2 * k_ffn + k_ffn + c]);
        const float p3 = bf(powf(g, 3.f)), t1 = bf(0.044715f * p3), t2 = bf(g + t1), t3 = bf(0.7978845608028654f * t2);
        const float t4 = bf(tanhf(t3)), t5 = bf(1.f + t4), t6 = bf(0.5f * g), y = bf(t6 * t5);
        h[i] = __float2bfloat16_rn(f * y);
    }
}

//------------------------------------------------------------
//Func : attn_k
//block per (query row i, head h, prompt p): scores q.k over the 512 keys (fp32 sums -> bf16), plus the relative bias of bucket
//(j - i) -> bf16, the masked keys at bf16's lowest, softmax in fp32 -> bf16, out = sum p v (fp32 -> bf16)
//  in: qkv [P 512][3 dim] bf16; bias [32][64] fp32; bucket [512][512]; mask [P][512]; out [P 512][dim]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(128) attn_k(const __nv_bfloat16 * qkv, const float * bias, const uint8_t * bucket, const uint8_t * mask,
                                              __nv_bfloat16 * out)
{
    __shared__ float q[k_hd], pr[k_len], red[4];
    __shared__ float part[2][k_hd];
    const uint32_t i = blockIdx.x, h = blockIdx.y, p = blockIdx.z, tid = threadIdx.x;
    const uint64_t row = QML_CAST(uint64_t, p) * k_len + i, base = QML_CAST(uint64_t, p) * k_len;
    if (tid < k_hd)
        q[tid] = __bfloat162float(qkv[row * 3 * k_dim + h * k_hd + tid]);
    __syncthreads();
    float mx = -INFINITY;
    for (uint32_t j = tid; j < k_len; j += 128)
    {
        const __nv_bfloat16 * kr = qkv + (base + j) * 3 * k_dim + k_dim + h * k_hd;
        float s = 0.f;
        for (uint32_t d = 0; d < k_hd; d++)
            s = fmaf(q[d], __bfloat162float(kr[d]), s);
        const float b = mask[base + j] ? bias[bucket[i * k_len + j] * k_heads + h] : -3.38953139e38f;
        s = bf(bf(s) + b);
        pr[j] = s, mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0)
        red[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.f;
    for (uint32_t j = tid; j < k_len; j += 128)
    {
        const float e = expf(pr[j] - mx);
        pr[j] = e, sum += e;
    }
    for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((tid & 31) == 0)
        red[tid >> 5] = sum;
    __syncthreads();
    sum = red[0] + red[1] + red[2] + red[3];
    for (uint32_t j = tid; j < k_len; j += 128)
        pr[j] = bf(pr[j] / sum);
    __syncthreads();
    // out: thread (d, half) sums its half of the keys for dim d
    const uint32_t d = tid % k_hd, half = tid / k_hd;
    float o = 0.f;
    for (uint32_t j = half * (k_len / 2); j < (half + 1) * (k_len / 2); j++)
        o = fmaf(pr[j], __bfloat162float(qkv[(base + j) * 3 * k_dim + 2 * k_dim + h * k_hd + d]), o);
    part[half][d] = o;
    __syncthreads();
    if (tid < k_hd)
        out[row * k_dim + h * k_hd + tid] = __float2bfloat16_rn(part[0][tid] + part[1][tid]);
}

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
//Func : read_raw
//a tensor's bytes (or a part) from its file
//  in: e; off — bytes into the tensor; n; dst
// out: true when read
//------------------------------------------------------------
bool read_raw(const qml_st_entry_t & e, uint64_t off, uint64_t n, void * dst)
{
    const int fd = open(e.file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    uint64_t got = 0;
    while (got < n)
    {
        const ssize_t r = pread(fd, QML_PTR_CAST(char *, dst) + got, std::min<uint64_t>(n - got, 1ull << 30), QML_CAST(off_t, e.off + off + got));
        if (r <= 0)
            break;
        got += QML_CAST(uint64_t, r);
    }
    close(fd);
    return got == n;
}

#include "gen/qml_gen_text_clean.inc"

//------------------------------------------------------------
//Func : put_utf8
//  in: s; cp
// out: none (cp appended as UTF-8)
//------------------------------------------------------------
void put_utf8(std::string & s, uint32_t cp)
{
    if (cp < 0x80)
        s += QML_CAST(char, cp);
    else if (cp < 0x800)
        s += QML_CAST(char, 0xC0 | (cp >> 6)), s += QML_CAST(char, 0x80 | (cp & 0x3F));
    else if (cp < 0x10000)
        s += QML_CAST(char, 0xE0 | (cp >> 12)), s += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F)), s += QML_CAST(char, 0x80 | (cp & 0x3F));
    else
        s += QML_CAST(char, 0xF0 | (cp >> 18)), s += QML_CAST(char, 0x80 | ((cp >> 12) & 0x3F)), s += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F)),
            s += QML_CAST(char, 0x80 | (cp & 0x3F));
}

//------------------------------------------------------------
//Func : unescape_html
//HTML character references (&amp; &lt; &gt; &quot; &apos; &nbsp; &#N; &#xN;) to their characters (the common part of Python's
//html.unescape)
//  in: in
// out: the text
//------------------------------------------------------------
std::string unescape_html(const std::string & in)
{
    std::string o;
    for (size_t i = 0; i < in.size(); i++)
    {
        if (in[i] == '&')
        {
            const size_t e = in.find(';', i);
            if (e != std::string::npos && e - i <= 10)
            {
                const std::string n = in.substr(i + 1, e - i - 1);
                long cp = -1;
                if (n == "amp")
                    cp = '&';
                else if (n == "lt")
                    cp = '<';
                else if (n == "gt")
                    cp = '>';
                else if (n == "quot")
                    cp = '"';
                else if (n == "apos")
                    cp = '\'';
                else if (n == "nbsp")
                    cp = 0xA0;
                else if (n.size() > 1 && n[0] == '#')
                    cp = (n[1] == 'x' || n[1] == 'X') ? strtol(n.c_str() + 2, nullptr, 16) : strtol(n.c_str() + 1, nullptr, 10);
                if (cp > 0 && cp < 0x110000)
                {
                    put_utf8(o, QML_CAST(uint32_t, cp));
                    i = e;
                    continue;
                }
            }
        }
        o += in[i];
    }
    return o;
}

//------------------------------------------------------------
//Func : is_space
//  in: cp
// out: true for Python's str.isspace code points (the \s of re on text)
//------------------------------------------------------------
bool is_space(uint32_t cp)
{
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

//------------------------------------------------------------
//Func : clean_text
//the reference's prompt cleaning: ftfy.fix_text with its 6.3.1 defaults except fix_encoding (mojibake repair, C1 controls):
//unescape_html when the text has no '<', terminal escapes removed, fix_latin_ligatures, fix_character_width, uncurl_quotes
//(qml_gen_text_clean.inc), fix_line_breaks, remove_control_chars, NFC; then Wan's basic_clean (html.unescape twice, strip)
//and whitespace_clean (white space runs to one space, strip)
//  in: s
// out: the cleaned text
//------------------------------------------------------------
std::string clean_text(const std::string & s)
{
    std::string t = s.find('<') == std::string::npos ? unescape_html(s) : s;
    // terminal escapes: ESC [ (digits | ;)* letter
    std::string u;
    for (size_t i = 0; i < t.size(); i++)
    {
        if (t[i] == '\x1b' && i + 1 < t.size() && t[i + 1] == '[')
        {
            size_t j = i + 2;
            while (j < t.size() && ((t[j] >= '0' && t[j] <= '9') || t[j] == ';'))
                j++;
            if (j < t.size() && ((t[j] >= 'a' && t[j] <= 'z') || (t[j] >= 'A' && t[j] <= 'Z')))
            {
                i = j;
                continue;
            }
        }
        u += t[i];
    }
    // the character maps, one pass each (ftfy's order), on code points
    auto map_pass = [](const std::string & in, const auto & tab, size_t n) {
        std::vector<qml_cp_t> cps;
        qml_utf8_decode(QML_PTR_CAST(const uint8_t *, in.data()), in.size(), cps);
        std::string o;
        for (const qml_cp_t & c : cps)
        {
            const auto * e = std::lower_bound(tab, tab + n, c.cp, [](const auto & a, uint32_t v) { return a.cp < v; });
            if (e != tab + n && e->cp == c.cp)
                o += e->to;
            else
                o.append(in, c.off, c.len);
        }
        return o;
    };
    u = map_pass(u, k_ligatures, sizeof(k_ligatures) / sizeof(k_ligatures[0]));
    u = map_pass(u, k_width, sizeof(k_width) / sizeof(k_width[0]));
    u = map_pass(u, k_quotes, sizeof(k_quotes) / sizeof(k_quotes[0]));
    // line breaks to \n, control characters out, then NFC
    std::vector<qml_cp_t> cps;
    qml_utf8_decode(QML_PTR_CAST(const uint8_t *, u.data()), u.size(), cps);
    std::vector<qml_cp_t> keep;
    const size_t nctl = sizeof(k_control) / sizeof(k_control[0]);
    std::string lb;
    for (size_t i = 0; i < cps.size(); i++)
    {
        uint32_t cp = cps[i].cp;
        if (cp == '\r' && i + 1 < cps.size() && cps[i + 1].cp == '\n')
            continue;
        if (cp == '\r' || cp == 0x2028 || cp == 0x2029 || cp == 0x85)
            cp = '\n';
        if (std::binary_search(k_control, k_control + nctl, cp))
            continue;
        put_utf8(lb, cp);
    }
    qml_utf8_decode(QML_PTR_CAST(const uint8_t *, lb.data()), lb.size(), cps);
    std::string nfc;
    qml_nfc(cps, nfc);
    // Wan: html.unescape twice, strip; white space runs to one space, strip
    const std::string w = unescape_html(unescape_html(nfc));
    qml_utf8_decode(QML_PTR_CAST(const uint8_t *, w.data()), w.size(), cps);
    std::string o;
    bool sp = false;
    for (const qml_cp_t & c : cps)
    {
        if (is_space(c.cp))
            sp = !o.empty();
        else
        {
            if (sp)
                o += ' ';
            sp = false;
            o.append(w, c.off, c.len);
        }
    }
    return o;
}
} // namespace

struct text_qwen;
struct text_q25;

//------------------------------------------------------------
//Type : text_enc — the encoder (qml_gen_text.h); kind qwen3vl when qw is set (the rest of the fields are kind umt5's)
//------------------------------------------------------------
struct text_enc
{
    int                  device = 0;
    cudaStream_t         st = nullptr;
    text_qwen *          qw = nullptr;
    text_q25 *           q25 = nullptr;           // kind qwen25vl
    qml_ugm_t *          tok = nullptr;
    qml_st_entry_t       emb;                     // shared.weight [256384][4096] bf16 (rows read per call)
    uint8_t *            host = nullptr;          // pinned: 24 layer images, then the final norm (fp32)
    uint8_t *            dev = nullptr;           // one layer image on the device
    float *              fnorm = nullptr;         // final norm on the device
    std::map<std::tuple<uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans;   // (n, k) for 2 x 512 rows
    __nv_bfloat16 *      x = nullptr, * xn = nullptr, * qkv = nullptr, * ao = nullptr, * h = nullptr;
    float *              acc = nullptr;
    uint8_t *            bucket = nullptr, * mask = nullptr;
};

namespace
{
//------------------------------------------------------------
//Func : gemm
//out[rows][n] (fp32) = x[rows][k] (bf16) W^T on the shape's plan (2 x 512 rows at most)
//  in: t; w; n, k; x; rows; out
// out: true when it ran
//------------------------------------------------------------
bool gemm(text_enc * t, const void * w, uint32_t n, uint32_t k, const __nv_bfloat16 * x, uint32_t rows, float * out)
{
    auto & p = t->plans[std::make_tuple(n, k)];
    if (!p && qml_tensor_gemm_plan_create(n, k, 2 * k_len, 0, &p) != QML_TENSOR_OK)
        return false;
    qml_tensor_gemm_plan_by_rows(p);
    return qml_tensor_gemm_run(p, x, k, w, out, n, rows, t->st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : bucket_of
//the bidirectional relative position bucket of T5 (32 buckets, max distance 128) of rel = key - query, fp32 as the reference
//  in: rel
// out: 0 .. 31
//------------------------------------------------------------
uint8_t bucket_of(int rel)
{
    const int nb = k_buckets / 2, max_exact = nb / 2;
    int b = rel > 0 ? nb : 0;
    const int r = std::abs(rel);
    if (r < max_exact)
        return QML_CAST(uint8_t, b + r);
    const float v = std::log(QML_CAST(float, r) / QML_CAST(float, max_exact)) / QML_CAST(float, std::log(128.0 / max_exact)) * QML_CAST(float, nb - max_exact);
    const long large = std::min<long>(max_exact + QML_CAST(long, v), nb - 1);
    return QML_CAST(uint8_t, b + large);
}
//------------------------------------------------------------
// kind qwen3vl — MiniMax-H3's conditioner: the language model of Qwen3-VL-32B up to layer 50 (the reference reads
// hidden_states[50], the output of the first 50 decoder layers before the rest and the final norm). The interleaved M-RoPE
// (theta 5e6, 128 channels, rotate half; channels 1, 4 .. 58 of each half on the height axis, 2, 5 .. 59 on the width axis, the
// rest on time): text rows carry one position on all three axes (the 1D rotary embedding); an image of a presentation (ref2va's
// references, fl2va's keyframes) is a vision block of Qwen3-VL's vision part (model/vision, qml_vision_vit_create_dir): its
// rows replace the image pad rows' embeddings, sit at (time, row, column) from the block's first position, and its three deepstack
// parts are added to those rows after decoder layers 0, 1, 2 (Qwen3-VL's _deepstack_process). Up to 1024 rows the attention is
// cattn_k; a longer presentation (a reference of thousands of vision rows) uses cuDNN SDPA (f16 Q / K / V, causal).
// The reference's bf16 roundings: every linear output, the RMS norms (x rsqrt rounded, then x weight), the rotary products and
// their sum, the attention probabilities before P V (flash attention's bf16 P), SiLU and its product, the residual adds.
//------------------------------------------------------------
constexpr uint32_t kq_dim = 5120, kq_heads = 64, kq_kv = 8, kq_hd = 128, kq_ffn = 25600, kq_layers = 50, kq_rows = 1024, kq_vocab = 151936;
constexpr uint32_t kq_n = (kq_heads + 2 * kq_kv) * kq_hd;     // Q | K | V columns, 10240
constexpr double   kq_theta = 5000000.0;
// one layer's image: Q | K | V [10240][5120], O [5120][8192], gate | up [2 x 25600][5120], down [5120][25600] (bf16), the input
// norm, the post-attention norm [5120], the Q norm, the K norm [128] (fp32)
constexpr size_t kq_o = 2ull * kq_n * kq_dim, kq_gu = kq_o + 2ull * kq_dim * kq_heads * kq_hd, kq_dn = kq_gu + 2ull * 2 * kq_ffn * kq_dim,
                 kq_n1 = kq_dn + 2ull * kq_dim * kq_ffn, kq_n2 = kq_n1 + kq_dim * 4ull, kq_qn = kq_n2 + kq_dim * 4ull, kq_kn = kq_qn + kq_hd * 4ull,
                 kq_layer = kq_kn + kq_hd * 4ull;

//------------------------------------------------------------
//Func : rms_k
//out = bf16(w x bf16(x rsqrt(mean(x^2) + eps))) per row of D (Qwen3's RMS norm on bf16 rows); one block of k_nt threads a row
//  in: x [rows][D]; w [D]; out [rows][D]
// out: none
//------------------------------------------------------------
template <uint32_t D>
__global__ void __launch_bounds__(k_nt) rms_k(const __nv_bfloat16 * x, const float * w, __nv_bfloat16 * out)
{
    __shared__ float sh[k_nt / 32];
    constexpr uint32_t per = D / k_nt;
    const uint64_t r = blockIdx.x;
    float v[per], s = 0.f;
    for (uint32_t i = 0; i < per; i++)
        v[i] = __bfloat162float(x[r * D + threadIdx.x + i * k_nt]), s += v[i] * v[i];
    const float rs = rsqrtf(block_sum(s, sh) / D + k_eps);
    for (uint32_t i = 0; i < per; i++)
    {
        const uint32_t d = threadIdx.x + i * k_nt;
        out[r * D + d] = __float2bfloat16_rn(w[d] * bf(v[i] * rs));
    }
}

//------------------------------------------------------------
//Func : qkrope_k
//per row and Q / K head (block (row, head of 64 + 8), 128 threads): the head's RMS norm (Q norm or K norm), then the rotary
//embedding out = bf16(bf16(y cos) + bf16(rotate_half(y) sin)), in place in the Q | K | V rows
//  in: qkv [rows][10240]; qn, kn [128]; cs [rows][2][128] (cos, sin as bf16 values)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(kq_hd) qkrope_k(__nv_bfloat16 * qkv, const float * qn, const float * kn, const float * cs)
{
    __shared__ float y[kq_hd], red[kq_hd / 32];
    const uint32_t r = blockIdx.x, h = blockIdx.y, c = threadIdx.x;
    __nv_bfloat16 * p = qkv + QML_CAST(uint64_t, r) * kq_n + h * kq_hd;     // K heads follow the 64 Q heads
    const float * w = h < kq_heads ? qn : kn;
    const float v = __bfloat162float(p[c]);
    float s = v * v;
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((c & 31) == 0)
        red[c >> 5] = s;
    __syncthreads();
    const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) / kq_hd + k_eps);
    y[c] = bf(w[c] * bf(v * rs));
    __syncthreads();
    const float rh = c < kq_hd / 2 ? -y[c + kq_hd / 2] : y[c - kq_hd / 2];
    const float co = cs[(QML_CAST(uint64_t, r) * 2) * kq_hd + c], si = cs[(QML_CAST(uint64_t, r) * 2 + 1) * kq_hd + c];
    p[c] = __float2bfloat16_rn(bf(y[c] * co) + bf(rh * si));
}

//------------------------------------------------------------
//Func : cattn_k
//causal attention of one row and Q head (block (row, head), 128 threads, one per channel): scores with K of the head's group
//(8 Q heads a K / V head), x 1 / sqrt(128), softmax in fp32, P rounded to bf16 for P V, divided by the fp32 sum
//  in: qkv [rows][10240]; out [rows][8192]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(kq_hd) cattn_k(const __nv_bfloat16 * qkv, __nv_bfloat16 * out)
{
    __shared__ float q[kq_hd], pr[kq_rows], red[kq_hd / 32];
    const uint32_t i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, g = h / (kq_heads / kq_kv);
    q[tid] = __bfloat162float(qkv[QML_CAST(uint64_t, i) * kq_n + h * kq_hd + tid]);
    __syncthreads();
    const float sc = 0.08838834764831845f;
    float mx = -3.4e38f;
    for (uint32_t j = tid; j <= i; j += kq_hd)
    {
        const __nv_bfloat162 * kr = QML_PTR_CAST(const __nv_bfloat162 *, qkv + QML_CAST(uint64_t, j) * kq_n + (kq_heads + g) * kq_hd);
        float d = 0.f;
        for (uint32_t c = 0; c < kq_hd / 2; c++)
        {
            const float2 kv = __bfloat1622float2(kr[c]);
            d = fmaf(q[2 * c], kv.x, d), d = fmaf(q[2 * c + 1], kv.y, d);
        }
        pr[j] = d * sc;
        mx = fmaxf(mx, pr[j]);
    }
    for (int o = 16; o > 0; o >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0)
        red[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float s = 0.f;
    for (uint32_t j = tid; j <= i; j += kq_hd)
    {
        const float e = expf(pr[j] - mx);
        s += e;
        pr[j] = bf(e);
    }
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0)
        red[tid >> 5] = s;
    __syncthreads();
    s = red[0] + red[1] + red[2] + red[3];
    float o = 0.f;
    const __nv_bfloat16 * vb = qkv + (kq_heads + kq_kv + g) * kq_hd + tid;
    for (uint32_t j = 0; j <= i; j++)
        o = fmaf(pr[j], __bfloat162float(vb[QML_CAST(uint64_t, j) * kq_n]), o);
    out[QML_CAST(uint64_t, i) * kq_heads * kq_hd + h * kq_hd + tid] = __float2bfloat16_rn(o / s);
}

//------------------------------------------------------------
//Func : dsadd_k
//x[row] = bf16(x[row] + bf16(ds)) for each vision row (Qwen3-VL's deepstack: hidden states at the image rows plus the part)
//  in: x [rows][5120]; ds [nv][5120] (fp32); idx [nv] — the rows; nv
// out: none
//------------------------------------------------------------
__global__ void dsadd_k(__nv_bfloat16 * x, const float * ds, const uint32_t * idx, uint32_t nv)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= QML_CAST(uint64_t, nv) * kq_dim)
        return;
    const uint64_t r = idx[i / kq_dim], c = i % kq_dim;
    x[r * kq_dim + c] = __float2bfloat16_rn(__bfloat162float(x[r * kq_dim + c]) + bf(ds[i]));
}

//------------------------------------------------------------
//Func : pack16_k
//the Q | K | V rows (bf16) as SDPA takes them: q16 [rows][64][128], kv16 [rows][K 8 x 128 | V 8 x 128] (f16)
//  in: qkv [rows][10240]; rows; q16; kv16
// out: none
//------------------------------------------------------------
__global__ void pack16_k(const __nv_bfloat16 * qkv, uint64_t rows, __half * q16, __half * kv16)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * kq_n)
        return;
    const uint64_t r = i / kq_n, c = i % kq_n;
    const __half v = __float2half_rn(__bfloat162float(qkv[i]));
    if (c < kq_heads * kq_hd)
        q16[r * kq_heads * kq_hd + c] = v;
    else
        kv16[r * 2 * kq_kv * kq_hd + (c - kq_heads * kq_hd)] = v;
}

//------------------------------------------------------------
//Func : unpack16_k
//  in: o16 [n] (f16); n; out [n] (bf16)
// out: none
//------------------------------------------------------------
__global__ void unpack16_k(const __half * o16, uint64_t n, __nv_bfloat16 * out)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __float2bfloat16_rn(__half2float(o16[i]));
}

//------------------------------------------------------------
//Func : swiglu_k
//h = bf16(bf16(silu(bf16(gate))) x bf16(up))
//  in: acc [rows][2 x 25600] (gate | up sums); rows; h [rows][25600]
// out: none
//------------------------------------------------------------
__global__ void swiglu_k(const float * acc, uint64_t rows, __nv_bfloat16 * h)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * kq_ffn; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / kq_ffn, c = i % kq_ffn;
        const float g = bf(acc[r * 2 * kq_ffn + c]), u = bf(acc[r * 2 * kq_ffn + kq_ffn + c]);
        h[i] = __float2bfloat16_rn(bf(g / (1.f + expf(-g))) * u);
    }
}
} // namespace

//------------------------------------------------------------
//Type : text_qwen — kind qwen3vl of text_enc
//------------------------------------------------------------
struct text_qwen
{
    cudaStream_t         cp = nullptr;            // layer copies
    cudaEvent_t          ready[2] = {}, done[2] = {};
    qml_tokenizer_t *    tok = nullptr;
    qml_st_entry_t       emb;                     // embed_tokens [151936][5120] bf16 (rows read per call)
    uint8_t *            host = nullptr;          // pinned: 50 layer images
    uint8_t *            dev[2] = {};             // two layer images on the device (copy of the next beside the compute of this);
                                                  // these and the row buffers only during an encode (the DiT keeps the GPU)
    float *              cs = nullptr;            // [rows][2][128] cos, sin of a call's positions (cs_rows allocated)
    uint32_t             cs_rows = 0;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans;   // (n, k, rows: 1024, or the call's in steps of 1024)
    std::string          dir;                     // the folder (the vision part's weights)
    qml_vision_vit *     vis = nullptr;           // Qwen3-VL's vision part, made at the first image (row limit vis_rows)
    uint32_t             vis_rows = 0;
    std::map<uint32_t, qml_attention_sdpa_t *> sdpa;   // causal attention of more than 1024 rows, per row capacity
    __half *             q16 = nullptr, * kv16 = nullptr, * o16 = nullptr;   // its rows (a call's buffers)
    __nv_bfloat16 *      x = nullptr, * xn = nullptr, * qkv = nullptr, * ao = nullptr, * h = nullptr;
    float *              acc = nullptr;
};

namespace
{
//------------------------------------------------------------
//Func : qgemm
//out[rows][n] (fp32) = x[rows][k] (bf16) W^T on the shape's plan for 1024 rows (more rows: a plan for them in steps of 1024)
//  in: q; st; w; n, k; x; rows; out
// out: true when it ran
//------------------------------------------------------------
bool qgemm(text_qwen * q, cudaStream_t st, const void * w, uint32_t n, uint32_t k, const __nv_bfloat16 * x, uint32_t rows, float * out)
{
    const uint32_t cap = rows <= kq_rows ? kq_rows : (rows + kq_rows - 1) / kq_rows * kq_rows;
    auto & p = q->plans[std::make_tuple(n, k, cap)];
    if (!p && qml_tensor_gemm_plan_create(n, k, cap, 0, &p) != QML_TENSOR_OK)
        return false;
    qml_tensor_gemm_plan_by_rows(p);
    return qml_tensor_gemm_run(p, x, k, w, out, n, rows, st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : bf16_to_f32
//  in: b — bf16 bits; n; f (out)
// out: none
//------------------------------------------------------------
void bf16_to_f32(const uint16_t * b, size_t n, float * f)
{
    for (size_t i = 0; i < n; i++)
    {
        const uint32_t u = QML_CAST(uint32_t, b[i]) << 16;
        memcpy(&f[i], &u, 4);
    }
}

//------------------------------------------------------------
//Func : qwen_layer_read
//one layer's image from the safetensors files
//  in: ix; l; img (out, kq_layer bytes)
// out: empty, or the tensor that failed
//------------------------------------------------------------
std::string qwen_layer_read(const std::map<std::string, qml_st_entry_t> & ix, uint32_t l, uint8_t * img)
{
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    const struct
    {
        const char * name;
        size_t       off, bytes;
    } ws[] = {
        { "self_attn.q_proj.weight", 0, 2ull * kq_heads * kq_hd * kq_dim },
        { "self_attn.k_proj.weight", 2ull * kq_heads * kq_hd * kq_dim, 2ull * kq_kv * kq_hd * kq_dim },
        { "self_attn.v_proj.weight", 2ull * (kq_heads + kq_kv) * kq_hd * kq_dim, 2ull * kq_kv * kq_hd * kq_dim },
        { "self_attn.o_proj.weight", kq_o, 2ull * kq_dim * kq_heads * kq_hd },
        { "mlp.gate_proj.weight", kq_gu, 2ull * kq_ffn * kq_dim },
        { "mlp.up_proj.weight", kq_gu + 2ull * kq_ffn * kq_dim, 2ull * kq_ffn * kq_dim },
        { "mlp.down_proj.weight", kq_dn, 2ull * kq_dim * kq_ffn },
    };
    for (const auto & w : ws)
    {
        auto e = ix.find(p + w.name);
        if (e == ix.end() || e->second.dtype != "BF16" || e->second.bytes != w.bytes || !read_raw(e->second, 0, w.bytes, img + w.off))
            return p + w.name;
    }
    const struct
    {
        const char * name;
        size_t       off, n;
    } vs[] = { { "input_layernorm.weight", kq_n1, kq_dim }, { "post_attention_layernorm.weight", kq_n2, kq_dim },
               { "self_attn.q_norm.weight", kq_qn, kq_hd }, { "self_attn.k_norm.weight", kq_kn, kq_hd } };
    for (const auto & v : vs)
    {
        auto e = ix.find(p + v.name);
        std::vector<uint16_t> b(v.n);
        if (e == ix.end() || e->second.dtype != "BF16" || e->second.bytes != v.n * 2 || !read_raw(e->second, 0, v.n * 2, b.data()))
            return p + v.name;
        bf16_to_f32(b.data(), v.n, static_cast<float *>(static_cast<void *>(img + v.off)));
    }
    return "";
}

//------------------------------------------------------------
//Func : qwen_drop
//the encode's device buffers freed
//  in: q
// out: none
//------------------------------------------------------------
void qwen_drop(text_qwen * q)
{
    for (void * p : { QML_PTR_CAST(void *, q->dev[0]), QML_PTR_CAST(void *, q->dev[1]), QML_PTR_CAST(void *, q->x), QML_PTR_CAST(void *, q->xn),
                      QML_PTR_CAST(void *, q->qkv), QML_PTR_CAST(void *, q->ao), QML_PTR_CAST(void *, q->h), QML_PTR_CAST(void *, q->acc),
                      QML_PTR_CAST(void *, q->cs), QML_PTR_CAST(void *, q->q16), QML_PTR_CAST(void *, q->kv16), QML_PTR_CAST(void *, q->o16) })
        cudaFree(p);
    q->dev[0] = q->dev[1] = nullptr, q->x = q->xn = q->qkv = q->ao = q->h = nullptr, q->acc = q->cs = nullptr, q->cs_rows = 0;
    q->q16 = q->kv16 = q->o16 = nullptr;
}

//------------------------------------------------------------
//Func : qwen_close
//  in: q (or NULL)
// out: none
//------------------------------------------------------------
void qwen_close(text_qwen * q)
{
    if (!q)
        return;
    for (auto & p : q->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    for (auto & p : q->sdpa)
        qml_attention_sdpa_destroy(p.second);
    qml_vision_vit_destroy(q->vis);
    qwen_drop(q);
    for (int i = 0; i < 2; i++)
    {
        if (q->ready[i])
            cudaEventDestroy(q->ready[i]);
        if (q->done[i])
            cudaEventDestroy(q->done[i]);
    }
    cudaFreeHost(q->host);
    qml_tokenizer_destroy(q->tok);
    if (q->cp)
        cudaStreamDestroy(q->cp);
    delete q;
}

//------------------------------------------------------------
//Func : qwen_open
//  in: dir — the Qwen3-VL folder (config.json, tokenizer.json, safetensors); out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string qwen_open(const std::string & dir, text_qwen ** out)
{
    *out = nullptr;
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    text_qwen * q = new text_qwen();
    q->dir = dir;
    std::string why;
    // the tokenizer through the model loader's vocabulary (model/spec/qwen3vl.json)
    qml_model_params_t mp;
    memset(&mp, 0, sizeof mp);
    mp.vocab_only = 1;
    qml_model_base_t * m = nullptr;
    if (qml_model_open(dir.c_str(), &mp, &m) != QML_OK || qml_tokenizer_create(m, &q->tok) != QML_OK)
        why = dir + ": tokenizer";
    qml_model_close(m);
    auto it = ix.find("model.language_model.embed_tokens.weight");
    if (why.empty() && (it == ix.end() || it->second.dtype != "BF16" || it->second.bytes != 2ull * kq_vocab * kq_dim))
        why = "model.language_model.embed_tokens.weight (bf16 [151936][5120])";
    if (why.empty())
        q->emb = it->second;
    if (why.empty() && (cudaStreamCreateWithFlags(&q->cp, cudaStreamNonBlocking) != cudaSuccess ||
                        cudaHostAlloc(&q->host, kq_layer * kq_layers, cudaHostAllocPortable) != cudaSuccess))
        why = "copy stream / pinned host memory";
    // the layer images, 8 layers read at a time
    for (uint32_t l0 = 0; l0 < kq_layers && why.empty(); l0 += 8)
    {
        std::vector<std::string> ws(std::min<uint32_t>(8, kq_layers - l0));
        std::vector<std::thread> th;
        for (uint32_t i = 0; i < ws.size(); i++)
            th.emplace_back([&, i]() { ws[i] = qwen_layer_read(ix, l0 + i, q->host + kq_layer * (l0 + i)); });
        for (auto & t : th)
            t.join();
        for (const auto & w : ws)
            if (why.empty() && !w.empty())
                why = w;
    }
    for (int i = 0; i < 2 && why.empty(); i++)
        if (cudaEventCreateWithFlags(&q->ready[i], cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&q->done[i], cudaEventDisableTiming) != cudaSuccess)
            why = "events";
    if (!why.empty())
    {
        qwen_close(q);
        return why;
    }
    *out = q;
    return "";
}

//------------------------------------------------------------
//Func : qwen_cs
//cos, sin of each row's (time, height, width) position: inv_freq = 1 / theta^(2i / 128), freq = position x inv_freq in fp32 on the
//interleaved M-RoPE's axis of channel i, as bf16 values
//  in: pos [rows][3]; rows; cs (out) — [rows][2][128]
// out: none
//------------------------------------------------------------
void qwen_cs(const std::vector<float> & pos, uint32_t rows, std::vector<float> & cs)
{
    cs.resize(2ull * rows * kq_hd);
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t c = 0; c < kq_hd; c++)
        {
            const uint32_t j = c % (kq_hd / 2), ax = j < 60 && j % 3 == 1 ? 1 : j < 60 && j % 3 == 2 ? 2 : 0;
            const float inv = 1.f / powf(QML_CAST(float, kq_theta), QML_CAST(float, 2 * j) / QML_CAST(float, kq_hd));
            const float f = pos[3ull * r + ax] * inv;
            const __nv_bfloat16 co = __float2bfloat16_rn(cosf(f)), si = __float2bfloat16_rn(sinf(f));
            cs[(2ull * r) * kq_hd + c] = __bfloat162float(co), cs[(2ull * r + 1) * kq_hd + c] = __bfloat162float(si);
        }
}

//------------------------------------------------------------
//Func : qwen_run
//the layers over a presentation: the device buffers for its rows, the layers, the copy back (the caller frees the buffers:
//qwen_drop)
//  in: q; st; ids — the rows' token ids; pos — [rows][3] positions; vis — [nv][4][5120] the vision rows (part 0: the rows'
//      embeddings; 1 .. 3: the deepstack parts after layers 0 .. 2), or empty; vrow — [nv] their rows; out (out) — [rows][5120]
//      (the feed-forward a piece of up to 1024 rows at a time)
// out: empty, or what failed
//------------------------------------------------------------
std::string qwen_run(text_qwen * q, cudaStream_t st, const std::vector<int32_t> & ids, const std::vector<float> & pos, const std::vector<float> & vis,
                     const std::vector<uint32_t> & vrow, std::vector<float> & out)
{
    const uint32_t R = QML_CAST(uint32_t, ids.size()), nv = QML_CAST(uint32_t, vrow.size());
    if (!R || pos.size() != 3ull * R || vis.size() != 4ull * kq_dim * nv)
        return "presentation";
    if (R > 16 * kq_rows)
        return "the presentation has more than 16384 rows";
    std::vector<uint16_t> rows(QML_CAST(size_t, R) * kq_dim);
    for (uint32_t j = 0; j < R; j++)
        if (ids[j] < 0 || QML_CAST(uint32_t, ids[j]) >= kq_vocab ||
            !read_raw(q->emb, QML_CAST(uint64_t, ids[j]) * kq_dim * 2, kq_dim * 2, rows.data() + QML_CAST(size_t, j) * kq_dim))
            return "embedding rows";
    // the vision rows' embeddings (bf16, as the vision part's output enters the language model)
    for (uint32_t i = 0; i < nv; i++)
        for (uint32_t c = 0; c < kq_dim; c++)
        {
            const __nv_bfloat16 b = __float2bfloat16_rn(vis[4ull * kq_dim * i + c]);
            memcpy(&rows[QML_CAST(size_t, vrow[i]) * kq_dim + c], &b, 2);
        }
    std::vector<float> cs;
    qwen_cs(pos, R, cs);
    const uint64_t rd = QML_CAST(uint64_t, R) * kq_dim;
    const bool big = R > kq_rows;
    // the feed-forward a piece of up to 1024 rows at a time (one piece up to 1024 rows: as before); its buffers for one piece
    const uint32_t C = std::min(R, kq_rows);
    const size_t acc_n = std::max(QML_CAST(size_t, R) * kq_n, QML_CAST(size_t, C) * 2 * kq_ffn);
    const uint32_t cap = big ? (R + kq_rows - 1) / kq_rows * kq_rows : R;
    if (cudaMalloc(&q->dev[0], kq_layer) != cudaSuccess || cudaMalloc(&q->dev[1], kq_layer) != cudaSuccess || cudaMalloc(&q->x, rd * 2) != cudaSuccess ||
        cudaMalloc(&q->xn, rd * 2) != cudaSuccess || cudaMalloc(&q->qkv, QML_CAST(size_t, R) * kq_n * 2) != cudaSuccess ||
        cudaMalloc(&q->ao, QML_CAST(size_t, R) * kq_heads * kq_hd * 2) != cudaSuccess || cudaMalloc(&q->h, QML_CAST(size_t, C) * kq_ffn * 2) != cudaSuccess ||
        cudaMalloc(&q->acc, acc_n * 4) != cudaSuccess || cudaMalloc(&q->cs, cs.size() * 4) != cudaSuccess)
        return "device memory (about 2 GB for the encode)";
    q->cs_rows = R;
    if (big && (cudaMalloc(&q->q16, QML_CAST(size_t, cap) * kq_heads * kq_hd * 2) != cudaSuccess ||
                cudaMalloc(&q->kv16, QML_CAST(size_t, cap) * 2 * kq_kv * kq_hd * 2) != cudaSuccess ||
                cudaMalloc(&q->o16, QML_CAST(size_t, cap) * kq_heads * kq_hd * 2) != cudaSuccess))
        return "device memory (the attention's f16 rows)";
    qml_attention_sdpa_t * sd = nullptr;
    if (big)
    {
        auto & pl = q->sdpa[cap];
        if (!pl)
        {
            qml_attention_sdpa_params_t pp;
            memset(&pp, 0, sizeof pp);
            pp.hq = kq_heads, pp.hkv = kq_kv, pp.d = kq_hd, pp.max_q = cap, pp.max_kv = cap;
            pp.kv_row = 2 * kq_kv * kq_hd, pp.kv_head = kq_hd, pp.scale = 0.08838834764831845f;
            if (qml_attention_sdpa_create(&pp, &pl) != QML_TENSOR_OK)
                return "cuDNN SDPA plan (" + std::to_string(cap) + " rows)";
        }
        sd = pl;
    }
    float * dsd = nullptr;
    uint32_t * dix = nullptr;
    if (nv)
    {
        std::vector<float> ds(3ull * nv * kq_dim);
        for (uint32_t k = 0; k < 3; k++)
            for (uint32_t i = 0; i < nv; i++)
                memcpy(&ds[(QML_CAST(size_t, k) * nv + i) * kq_dim], &vis[(4ull * i + 1 + k) * kq_dim], kq_dim * 4ull);
        if (cudaMallocAsync(&dsd, ds.size() * 4, st) != cudaSuccess || cudaMallocAsync(&dix, nv * 4ull, st) != cudaSuccess ||
            cudaMemcpyAsync(dsd, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(dix, vrow.data(), nv * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            return "device memory (deepstack parts)";
    }
    std::string why;
    if (cudaMemcpyAsync(q->x, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(q->cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
        why = "copy";
    // layer l's image in dev[l % 2]: the copy of layer l + 2 waits for layer l's kernels
    for (uint32_t l = 0; l < 2 && why.empty(); l++)
        if (cudaMemcpyAsync(q->dev[l], q->host + kq_layer * l, kq_layer, cudaMemcpyHostToDevice, q->cp) != cudaSuccess || cudaEventRecord(q->ready[l], q->cp) != cudaSuccess)
            why = "layer copy";
    for (uint32_t l = 0; l < kq_layers && why.empty(); l++)
    {
        const uint32_t b = l % 2;
        if (cudaStreamWaitEvent(st, q->ready[b], 0) != cudaSuccess)
        {
            why = "layer wait";
            break;
        }
        const uint8_t * d = q->dev[b];
        const float * n1 = static_cast<const float *>(static_cast<const void *>(d + kq_n1)), * n2 = static_cast<const float *>(static_cast<const void *>(d + kq_n2));
        const float * qn = static_cast<const float *>(static_cast<const void *>(d + kq_qn)), * kn = static_cast<const float *>(static_cast<const void *>(d + kq_kn));
        rms_k<kq_dim><<<R, k_nt, 0, st>>>(q->x, n1, q->xn);
        if (!qgemm(q, st, d, kq_n, kq_dim, q->xn, R, q->acc))
        {
            why = "QKV GEMM";
            break;
        }
        round_k<<<grid_of(QML_CAST(uint64_t, R) * kq_n), 256, 0, st>>>(q->acc, QML_CAST(uint64_t, R) * kq_n, q->qkv);
        qkrope_k<<<dim3(R, kq_heads + kq_kv), kq_hd, 0, st>>>(q->qkv, qn, kn, q->cs);
        if (!big)
            cattn_k<<<dim3(R, kq_heads), kq_hd, 0, st>>>(q->qkv, q->ao);
        else
        {
            pack16_k<<<grid_of(QML_CAST(uint64_t, R) * kq_n), 256, 0, st>>>(q->qkv, R, q->q16, q->kv16);
            if (qml_attention_sdpa_prefill_h(sd, q->q16, q->kv16, q->kv16 + kq_kv * kq_hd, q->o16, R, R, st) != QML_TENSOR_OK)
            {
                why = "cuDNN SDPA";
                break;
            }
            unpack16_k<<<grid_of(QML_CAST(uint64_t, R) * kq_heads * kq_hd), 256, 0, st>>>(q->o16, QML_CAST(uint64_t, R) * kq_heads * kq_hd, q->ao);
        }
        if (!qgemm(q, st, d + kq_o, kq_dim, kq_heads * kq_hd, q->ao, R, q->acc))
        {
            why = "O GEMM";
            break;
        }
        add_k<<<grid_of(rd), 256, 0, st>>>(q->x, q->acc, rd);
        rms_k<kq_dim><<<R, k_nt, 0, st>>>(q->x, n2, q->xn);
        for (uint32_t c0 = 0; c0 < R && why.empty(); c0 += C)
        {
            const uint32_t c = std::min(C, R - c0);
            const uint64_t cd = QML_CAST(uint64_t, c) * kq_dim;
            if (!qgemm(q, st, d + kq_gu, 2 * kq_ffn, kq_dim, q->xn + QML_CAST(size_t, c0) * kq_dim, c, q->acc))
                why = "gate / up GEMM";
            if (why.empty())
                swiglu_k<<<grid_of(QML_CAST(uint64_t, c) * kq_ffn), 256, 0, st>>>(q->acc, c, q->h);
            if (why.empty() && !qgemm(q, st, d + kq_dn, kq_dim, kq_ffn, q->h, c, q->acc))
                why = "down GEMM";
            if (why.empty())
                add_k<<<grid_of(cd), 256, 0, st>>>(q->x + QML_CAST(size_t, c0) * kq_dim, q->acc, cd);
        }
        if (!why.empty())
            break;
        // deepstack: the vision rows plus part l + 1 after layers 0, 1, 2
        if (nv && l < 3)
            dsadd_k<<<grid_of(QML_CAST(uint64_t, nv) * kq_dim), 256, 0, st>>>(q->x, dsd + QML_CAST(size_t, l) * nv * kq_dim, dix, nv);
        if (cudaEventRecord(q->done[b], st) != cudaSuccess)
        {
            why = "layer event";
            break;
        }
        if (l + 2 < kq_layers &&
            (cudaStreamWaitEvent(q->cp, q->done[b], 0) != cudaSuccess ||
             cudaMemcpyAsync(q->dev[b], q->host + kq_layer * (l + 2), kq_layer, cudaMemcpyHostToDevice, q->cp) != cudaSuccess ||
             cudaEventRecord(q->ready[b], q->cp) != cudaSuccess))
            why = "layer copy";
    }
    std::vector<uint16_t> o(rd);
    if (why.empty() && (cudaMemcpyAsync(o.data(), q->x, rd * 2, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess))
        why = "kernels";
    if (dsd)
        cudaFreeAsync(dsd, st);
    if (dix)
        cudaFreeAsync(dix, st);
    if (!why.empty())
        return why;
    out.resize(rd);
    bf16_to_f32(o.data(), rd, out.data());
    return "";
}

//------------------------------------------------------------
//Func : qwen_encode
//a prompt as it is (no chat template, no special tokens), its rows at positions 0, 1, ...; up to 16384 tokens (the caller checks
//what its model takes beside the rest of its sequence)
//  in: q; st — the compute stream; prompt; out (out) — [rows][5120]; ids (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string qwen_encode(text_qwen * q, cudaStream_t st, const std::string & prompt, std::vector<float> & out, std::vector<int32_t> & ids)
{
    ids.assign(16 * kq_rows + 1, 0);
    const int32_t n = qml_tokenize(q->tok, prompt.data(), prompt.size(), QML_SRC_USER, 0, ids.data(), QML_CAST(int32_t, ids.size()));
    if (n <= 0)
        return "tokenize";
    if (QML_CAST(uint32_t, n) > 16 * kq_rows)
        return "the prompt has more than 16384 tokens";
    ids.resize(QML_CAST(size_t, n));
    std::vector<float> pos(3 * ids.size());
    for (size_t i = 0; i < pos.size() / 3; i++)
        pos[3 * i] = pos[3 * i + 1] = pos[3 * i + 2] = QML_CAST(float, i);
    const std::string why = qwen_run(q, st, ids, pos, {}, {}, out);
    cudaStreamSynchronize(st);
    qwen_drop(q);
    return why;
}

//------------------------------------------------------------
//Func : qwen_tokens
//  in: q; text; out (out) — appended
// out: false when it does not tokenize
//------------------------------------------------------------
bool qwen_tokens(text_qwen * q, const std::string & text, std::vector<int32_t> & out)
{
    std::vector<int32_t> t(text.size() + 16);
    const int32_t n = qml_tokenize(q->tok, text.data(), text.size(), QML_SRC_USER, 0, t.data(), QML_CAST(int32_t, t.size()));
    if (n < 0)
        return false;
    out.insert(out.end(), t.begin(), t.begin() + n);
    return true;
}

//------------------------------------------------------------
//Func : qwen_encode_images
//MiniMax-H3's presentation of images and a prompt (encoders.py: per image the label "<Picture i>: " and a vision block
//<|vision_start|> image pads <|vision_end|>, then the prompt; no chat template, no special tokens): the images through the vision
//part (Qwen3-VL's image processor's normalization: v / 255 then (x - 0.5) / 0.5), the positions of Qwen3-VL's get_rope_index
//(text one position per row on the three axes; an image's rows at (start, start + row, start + column) after its vision start,
//the next row at start + max(rows, columns)), the tags (text 1, the vision block 0, as MiniMax-H3 tags it)
//  in: q; st; prompt; images; out (out); ids (out); tags (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string qwen_encode_images(text_qwen * q, cudaStream_t st, const std::string & prompt, const std::vector<text_image_t> & images, std::vector<float> & out,
                               std::vector<int32_t> & ids, std::vector<uint8_t> & tags)
{
    constexpr int32_t k_vstart = 151652, k_vend = 151653, k_pad = 151655;
    ids.clear(), tags.clear();
    std::vector<float> pos, vis;
    std::vector<uint32_t> vrow;
    float p = 0;
    auto text = [&](size_t from) {
        for (size_t i = from; i < ids.size(); i++)
        {
            pos.push_back(p), pos.push_back(p), pos.push_back(p);
            tags.push_back(1);
            p += 1;
        }
    };
    uint32_t need = 0;
    for (const text_image_t & im : images)
        need = std::max(need, (im.width / 32) * (im.height / 32));
    if (need && (!q->vis || q->vis_rows < need))
    {
        qml_vision_vit_destroy(q->vis);
        q->vis = nullptr, q->vis_rows = 0;
        int dev = 0;
        cudaGetDevice(&dev);
        if (qml_vision_vit_create_dir(q->dir.c_str(), "model.visual.", dev, need, &q->vis) != QML_OK)
            return std::string("vision part: ") + qml_last_error_detail();
        q->vis_rows = need;
    }
    for (size_t k = 0; k < images.size(); k++)
    {
        const text_image_t & im = images[k];
        if (!im.rgb || !im.width || !im.height || im.width % 32 || im.height % 32)
            return "an image's sides must be multiples of 32";
        size_t from = ids.size();
        if (!qwen_tokens(q, "<Picture " + std::to_string(k + 1) + ">: ", ids))
            return "tokenize";
        ids.push_back(k_vstart);
        text(from);
        tags.back() = 0;                                            // the vision start is the block's
        const uint32_t gx = im.width / 32, gy = im.height / 32, n = gx * gy;
        std::vector<float> img(3ull * im.width * im.height), rows(4ull * kq_dim * n);
        const float scale = 1.0f / 255.0f;
        for (uint32_t c = 0; c < 3; c++)
            for (size_t i = 0; i < QML_CAST(size_t, im.width) * im.height; i++)
                img[QML_CAST(size_t, c) * im.width * im.height + i] = (QML_CAST(float, im.rgb[i * 3 + c]) * scale - 0.5f) / 0.5f;
        if (qml_vision_vit_encode(q->vis, img.data(), im.width, im.height, rows.data()) != QML_OK)
            return std::string("vision part: ") + qml_last_error_detail();
        for (uint32_t y = 0; y < gy; y++)
            for (uint32_t x = 0; x < gx; x++)
            {
                vrow.push_back(QML_CAST(uint32_t, ids.size()));
                ids.push_back(k_pad);
                pos.push_back(p), pos.push_back(p + QML_CAST(float, y)), pos.push_back(p + QML_CAST(float, x));
                tags.push_back(0);
            }
        vis.insert(vis.end(), rows.begin(), rows.end());
        p += QML_CAST(float, std::max(gx, gy));
        from = ids.size();
        ids.push_back(k_vend);
        text(from);
        tags.back() = 0;
    }
    // the vision part's device memory back before the layers (the DiT keeps the GPU; the part reads its weights again next time)
    qml_vision_vit_destroy(q->vis);
    q->vis = nullptr, q->vis_rows = 0;
    const size_t from = ids.size();
    if (!qwen_tokens(q, prompt, ids))
        return "tokenize";
    text(from);
    const std::string why = qwen_run(q, st, ids, pos, vis, vrow, out);
    cudaStreamSynchronize(st);
    qwen_drop(q);
    return why;
}
} // namespace

//------------------------------------------------------------
// kind qwen25vl — Qwen-Image's conditioner: the language model of Qwen2.5-VL (28 layers, width 3584, 28 heads of 128 over 4 KV
// heads, SwiGLU 18944, Q / K / V with biases, RoPE theta 1e6 with one position per text row), its last hidden state after the
// final norm (the pipeline's hidden_states[-1]). The prompt goes into the pipeline's template (a system line that asks for a
// description of the image, the user turn, the assistant header): the template's 34 first tokens are dropped from the output.
// All layers on the device (13 GB bf16): the model is opened for a request and closed after it. The reference's bf16
// roundings as kind qwen3vl; the causal attention by cuDNN SDPA (f16 Q / K / V).
//------------------------------------------------------------
constexpr uint32_t k5_dim = 3584, k5_heads = 28, k5_kv = 4, k5_hd = 128, k5_ffn = 18944, k5_layers = 28, k5_drop = 34, k5_rows = 1024 + k5_drop,
                   k5_vocab = 152064;
constexpr uint32_t k5_n = (k5_heads + 2 * k5_kv) * k5_hd;     // Q | K | V columns, 4608
constexpr double   k5_theta = 1000000.0;
// the template around the prompt (QwenImagePipeline.prompt_template_encode), as token ids
constexpr int32_t k5_head[k5_drop] = { 151644, 8948, 198, 74785, 279, 2168, 553, 44193, 279, 1894, 11, 6083, 11, 1379, 11, 10434, 11, 12194, 11, 1467, 11,
                                       27979, 11871, 315, 279, 6171, 323, 4004, 25, 151645, 198, 151644, 872, 198 };
constexpr int32_t k5_tail[5] = { 151645, 198, 151644, 77091, 198 };

//------------------------------------------------------------
//Type : q25_layer_t — one decoder layer's device weights
//------------------------------------------------------------
struct q25_layer_t
{
    __nv_bfloat16 * qkv = nullptr, * qkv_b = nullptr, * o = nullptr, * gu = nullptr, * dn = nullptr;   // Q | K | V, its biases, O, gate | up, down
    float *         n1 = nullptr, * n2 = nullptr;                                                      // the two norms (fp32)
};

//------------------------------------------------------------
//Type : text_q25 — kind qwen25vl of text_enc
//------------------------------------------------------------
struct text_q25
{
    qml_tokenizer_t * tok = nullptr;
    qml_st_entry_t    emb;                        // embed_tokens [152064][3584] bf16 (rows read per call)
    uint8_t *         dev = nullptr;              // the layers
    q25_layer_t       L[k5_layers];
    float *           fnorm = nullptr;
    std::map<std::tuple<uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans;
    std::map<uint32_t, qml_attention_sdpa_t *> sdpa;   // causal attention, per row count
    __half *          q16 = nullptr, * k16 = nullptr, * v16 = nullptr, * o16 = nullptr;
    __nv_bfloat16 *   x = nullptr, * xn = nullptr, * h = nullptr;
    float *           acc = nullptr, * cs = nullptr;
};

namespace
{
//------------------------------------------------------------
//Func : q25_qkv_k
//one row a block, 128 threads (a head's channel each): Q and K heads = RoPE(bf16(acc + b)) (rotate half: x cos + rot(x) sin,
//cos / sin, each product and the sum rounded to bf16), V = bf16(acc + b); written as f16
//  in: acc [rows][4608] (Q | K | V fp32 sums); b (bf16 [4608]); cs — [rows][2][64] cos, sin of the row's position; q [rows][28][128];
//      k, v [rows][4][128]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k5_hd) q25_qkv_k(const float * acc, const __nv_bfloat16 * b, const float * cs, __half * q, __half * k, __half * v)
{
    const uint32_t d = threadIdx.x, half = k5_hd / 2;
    const uint64_t r = blockIdx.x;
    const float * a = acc + r * k5_n;
    const float c = bf(cs[r * k5_hd + d % half]), s = bf(cs[r * k5_hd + half + d % half]);
    for (uint32_t hh = 0; hh < k5_heads + k5_kv; hh++)
    {
        const uint32_t at = hh * k5_hd + d, pa = hh * k5_hd + (d < half ? d + half : d - half);
        const float x = bf(a[at] + __bfloat162float(b[at])), xp = bf(a[pa] + __bfloat162float(b[pa]));
        const float y = bf(bf(x * c) + bf((d < half ? -xp : xp) * s));
        if (hh < k5_heads)
            q[(r * k5_heads + hh) * k5_hd + d] = __float2half_rn(y);
        else
            k[(r * k5_kv + hh - k5_heads) * k5_hd + d] = __float2half_rn(y);
    }
    for (uint32_t hh = 0; hh < k5_kv; hh++)
    {
        const uint32_t at = (k5_heads + k5_kv + hh) * k5_hd + d;
        v[(r * k5_kv + hh) * k5_hd + d] = __float2half_rn(bf(a[at] + __bfloat162float(b[at])));
    }
}

//------------------------------------------------------------
//Func : q25_add_k
//x = bf16(x + bf16(acc)) (a linear without bias and its residual add)
//  in: x [n] (in / out); acc [n]; n
// out: none
//------------------------------------------------------------
__global__ void q25_add_k(__nv_bfloat16 * x, const float * acc, uint64_t n)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + bf(acc[i]));
}

//------------------------------------------------------------
//Func : q25_swiglu_k
//h = bf16(bf16(silu(bf16(gate))) bf16(up))
//  in: acc [rows][2 ffn] (gate | up fp32 sums); rows; h [rows][ffn]
// out: none
//------------------------------------------------------------
__global__ void q25_swiglu_k(const float * acc, uint64_t rows, __nv_bfloat16 * h)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * k5_ffn; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / k5_ffn, c = i % k5_ffn;
        const float g = bf(acc[r * 2 * k5_ffn + c]), u = bf(acc[r * 2 * k5_ffn + k5_ffn + c]);
        h[i] = __float2bfloat16_rn(bf(g / (1.f + expf(-g))) * u);
    }
}

//------------------------------------------------------------
//Func : q25_grid
//  in: n — elements
// out: blocks of 256 for a grid-stride loop
//------------------------------------------------------------
uint32_t q25_grid(uint64_t n)
{
    return QML_CAST(uint32_t, std::min<uint64_t>((n + 255) / 256, 65535ull * 4));
}

//------------------------------------------------------------
//Func : q25_close
//  in: q (or NULL)
// out: none
//------------------------------------------------------------
void q25_close(text_q25 * q)
{
    if (!q)
        return;
    for (auto & p : q->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    for (auto & p : q->sdpa)
        qml_attention_sdpa_destroy(p.second);
    for (void * p : { QML_PTR_CAST(void *, q->dev), QML_PTR_CAST(void *, q->fnorm), QML_PTR_CAST(void *, q->q16), QML_PTR_CAST(void *, q->k16),
                      QML_PTR_CAST(void *, q->v16), QML_PTR_CAST(void *, q->o16), QML_PTR_CAST(void *, q->x), QML_PTR_CAST(void *, q->xn),
                      QML_PTR_CAST(void *, q->h), QML_PTR_CAST(void *, q->acc), QML_PTR_CAST(void *, q->cs) })
        if (p)
            cudaFree(p);
    for (q25_layer_t & l : q->L)
    {
        if (l.n1)
            cudaFree(l.n1);
        if (l.n2)
            cudaFree(l.n2);
    }
    qml_tokenizer_destroy(q->tok);
    delete q;
}

//------------------------------------------------------------
//Func : q25_open
//  in: dir — the Qwen2.5-VL folder (config.json, tokenizer.json, safetensors); out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string q25_open(const std::string & dir, text_q25 ** out)
{
    *out = nullptr;
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    text_q25 * q = new text_q25();
    std::string why;
    qml_model_params_t mp;
    memset(&mp, 0, sizeof mp);
    mp.vocab_only = 1;
    qml_model_base_t * m = nullptr;
    if (qml_model_open(dir.c_str(), &mp, &m) != QML_OK || qml_tokenizer_create(m, &q->tok) != QML_OK)
        why = dir + ": tokenizer (tokenizer.json in the folder)";
    qml_model_close(m);
    auto it = ix.find("model.embed_tokens.weight");
    if (why.empty() && (it == ix.end() || it->second.dtype != "BF16" || it->second.bytes != 2ull * k5_vocab * k5_dim))
        why = "model.embed_tokens.weight (bf16 [152064][3584])";
    if (why.empty())
        q->emb = it->second;
    // one device arena: per layer Q | K | V [4608][3584], its biases, O, gate | up, down (bf16 as stored)
    const size_t b_qkv = 2ull * k5_n * k5_dim, b_b = 2ull * k5_n, b_o = 2ull * k5_dim * k5_dim, b_gu = 2ull * 2 * k5_ffn * k5_dim, b_dn = 2ull * k5_dim * k5_ffn;
    const size_t per = (b_qkv + b_b + b_o + b_gu + b_dn + 1023) / 1024 * 1024;
    uint8_t * stage = nullptr;
    if (why.empty() && (cudaMalloc(&q->dev, per * k5_layers) != cudaSuccess || cudaHostAlloc(&stage, b_gu, cudaHostAllocDefault) != cudaSuccess))
        why = "device weights (" + std::to_string((per * k5_layers) >> 20) + " MiB) or staging";
    auto rd = [&](const std::string & name, const char * dtype, size_t bytes, void * dst) {
        auto e = ix.find(name);
        if (e == ix.end() || e->second.dtype != dtype || e->second.bytes != bytes)
            return false;
        size_t got = 0;
        const int fd = open(e->second.file.c_str(), O_RDONLY);
        while (fd >= 0 && got < bytes)
        {
            const ssize_t r = pread(fd, QML_PTR_CAST(uint8_t *, dst) + got, std::min<size_t>(bytes - got, 1ull << 30), QML_CAST(off_t, e->second.off + got));
            if (r <= 0)
                break;
            got += QML_CAST(size_t, r);
        }
        if (fd >= 0)
            close(fd);
        return got == bytes;
    };
    auto norm = [&](const std::string & name, float ** dst) {
        std::vector<uint16_t> raw(k5_dim);
        std::vector<float> f(k5_dim);
        if (!rd(name, "BF16", 2ull * k5_dim, raw.data()))
            return false;
        bf16_to_f32(raw.data(), k5_dim, f.data());
        return cudaMalloc(dst, 4ull * k5_dim) == cudaSuccess && cudaMemcpy(*dst, f.data(), 4ull * k5_dim, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    for (uint32_t l = 0; l < k5_layers && why.empty(); l++)
    {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        q25_layer_t & L = q->L[l];
        uint8_t * at = q->dev + per * l;
        L.qkv = QML_PTR_CAST(__nv_bfloat16 *, at), L.qkv_b = QML_PTR_CAST(__nv_bfloat16 *, at + b_qkv), L.o = QML_PTR_CAST(__nv_bfloat16 *, at + b_qkv + b_b);
        L.gu = QML_PTR_CAST(__nv_bfloat16 *, at + b_qkv + b_b + b_o), L.dn = QML_PTR_CAST(__nv_bfloat16 *, at + b_qkv + b_b + b_o + b_gu);
        // (name, bytes, device place) in the arena's order
        const size_t qw = 2ull * k5_heads * k5_hd * k5_dim, kw = 2ull * k5_kv * k5_hd * k5_dim, qb = 2ull * k5_heads * k5_hd, kb = 2ull * k5_kv * k5_hd;
        const std::tuple<const char *, size_t, uint8_t *> parts[] = {
            { "self_attn.q_proj.weight", qw, at }, { "self_attn.k_proj.weight", kw, at + qw }, { "self_attn.v_proj.weight", kw, at + qw + kw },
            { "self_attn.q_proj.bias", qb, at + b_qkv }, { "self_attn.k_proj.bias", kb, at + b_qkv + qb }, { "self_attn.v_proj.bias", kb, at + b_qkv + qb + kb },
            { "self_attn.o_proj.weight", b_o, at + b_qkv + b_b },
            { "mlp.gate_proj.weight", b_gu / 2, at + b_qkv + b_b + b_o }, { "mlp.up_proj.weight", b_gu / 2, at + b_qkv + b_b + b_o + b_gu / 2 },
            { "mlp.down_proj.weight", b_dn, at + b_qkv + b_b + b_o + b_gu } };
        for (const auto & pt : parts)
            if (why.empty() && (!rd(p + std::get<0>(pt), "BF16", std::get<1>(pt), stage) ||
                                cudaMemcpy(std::get<2>(pt), stage, std::get<1>(pt), cudaMemcpyHostToDevice) != cudaSuccess))
                why = p + std::get<0>(pt);
        if (why.empty() && (!norm(p + "input_layernorm.weight", &L.n1) || !norm(p + "post_attention_layernorm.weight", &L.n2)))
            why = p + "norms";
    }
    if (why.empty() && !norm("model.norm.weight", &q->fnorm))
        why = "model.norm.weight";
    if (stage)
        cudaFreeHost(stage);
    const size_t R = k5_rows;
    if (why.empty() &&
        (cudaMalloc(&q->x, R * k5_dim * 2) != cudaSuccess || cudaMalloc(&q->xn, R * k5_dim * 2) != cudaSuccess || cudaMalloc(&q->h, R * k5_ffn * 2) != cudaSuccess ||
         cudaMalloc(&q->acc, R * 2 * k5_ffn * 4) != cudaSuccess || cudaMalloc(&q->cs, R * k5_hd * 4) != cudaSuccess ||
         cudaMalloc(&q->q16, R * k5_heads * k5_hd * 2) != cudaSuccess || cudaMalloc(&q->o16, R * k5_heads * k5_hd * 2) != cudaSuccess ||
         cudaMalloc(&q->k16, R * k5_kv * k5_hd * 2) != cudaSuccess || cudaMalloc(&q->v16, R * k5_kv * k5_hd * 2) != cudaSuccess))
        why = "row buffers";
    if (!why.empty())
    {
        q25_close(q);
        return why;
    }
    *out = q;
    return "";
}

//------------------------------------------------------------
//Func : q25_gemm
//out[rows][n] (fp32) = x[rows][k] (bf16) W^T
//  in: q; st; w; n, k; x; rows; out
// out: true when it ran
//------------------------------------------------------------
bool q25_gemm(text_q25 * q, cudaStream_t st, const void * w, uint32_t n, uint32_t k, const __nv_bfloat16 * x, uint32_t rows, float * out)
{
    auto & p = q->plans[std::make_tuple(n, k)];
    if (!p)
    {
        if (qml_tensor_gemm_plan_create(n, k, k5_rows, 0, &p) != QML_TENSOR_OK)
            return false;
        qml_tensor_gemm_plan_by_rows(p);
    }
    return qml_tensor_gemm_run(p, x, k, w, out, n, rows, st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : q25_encode
//a prompt's rows: the template's ids around the prompt's tokens, the 28 layers, the final norm, the rows after the template's
//34 first
//  in: q; st; prompt; out (out) — [rows][3584] bf16 as fp32; ids (out) — every token id (with the template's)
// out: empty, or what failed
//------------------------------------------------------------
std::string q25_encode(text_q25 * q, cudaStream_t st, const std::string & prompt, std::vector<float> & out, std::vector<int32_t> & ids)
{
    ids.assign(k5_head, k5_head + k5_drop);
    std::vector<int32_t> t(prompt.size() + 16);
    const int32_t nt = qml_tokenize(q->tok, prompt.data(), prompt.size(), QML_SRC_USER, 0, t.data(), QML_CAST(int32_t, t.size()));
    if (nt < 0)
        return "tokenizer";
    ids.insert(ids.end(), t.begin(), t.begin() + nt);
    ids.insert(ids.end(), k5_tail, k5_tail + 5);
    if (ids.size() > k5_rows)                                // the reference's tokenizer cuts the whole sequence on the right
        ids.resize(k5_rows);
    const uint32_t n = QML_CAST(uint32_t, ids.size());
    std::vector<uint16_t> rows(QML_CAST(size_t, n) * k5_dim);
    const int fd = open(q->emb.file.c_str(), O_RDONLY);
    bool ok = fd >= 0;
    for (uint32_t i = 0; i < n && ok; i++)
        ok = ids[i] >= 0 && QML_CAST(uint32_t, ids[i]) < k5_vocab &&
             pread(fd, rows.data() + QML_CAST(size_t, i) * k5_dim, 2ull * k5_dim, QML_CAST(off_t, q->emb.off + 2ull * k5_dim * QML_CAST(uint64_t, ids[i]))) ==
                 QML_CAST(ssize_t, 2ull * k5_dim);
    if (fd >= 0)
        close(fd);
    if (!ok)
        return "embedding rows";
    std::vector<float> cs(QML_CAST(size_t, n) * k5_hd);
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j < k5_hd / 2; j++)
        {
            const float inv = QML_CAST(float, 1.0 / std::pow(k5_theta, QML_CAST(double, 2 * j) / k5_hd)), ang = QML_CAST(float, i) * inv;
            cs[QML_CAST(size_t, i) * k5_hd + j] = cosf(ang), cs[QML_CAST(size_t, i) * k5_hd + k5_hd / 2 + j] = sinf(ang);
        }
    auto & sp = q->sdpa[n];
    if (!sp)
    {
        qml_attention_sdpa_params_t pr{};
        pr.hq = k5_heads, pr.hkv = k5_kv, pr.d = k5_hd, pr.max_q = n, pr.max_kv = n, pr.kv_row = k5_kv * k5_hd, pr.kv_head = k5_hd;
        pr.scale = 1.f / std::sqrt(QML_CAST(float, k5_hd));
        if (qml_attention_sdpa_create(&pr, &sp) != QML_TENSOR_OK)
            return "attention plan";
    }
    if (cudaMemcpyAsync(q->x, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(q->cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
        return "rows to the device";
    const uint64_t nd = QML_CAST(uint64_t, n) * k5_dim;
    for (uint32_t l = 0; l < k5_layers; l++)
    {
        const q25_layer_t & L = q->L[l];
        rms_k<k5_dim><<<n, k_nt, 0, st>>>(q->x, L.n1, q->xn);
        if (!q25_gemm(q, st, L.qkv, k5_n, k5_dim, q->xn, n, q->acc))
            return "Q | K | V GEMM";
        q25_qkv_k<<<n, k5_hd, 0, st>>>(q->acc, L.qkv_b, q->cs, q->q16, q->k16, q->v16);
        if (qml_attention_sdpa_prefill_h(sp, q->q16, q->k16, q->v16, q->o16, n, n, st) != QML_TENSOR_OK)
            return "attention";
        unpack16_k<<<q25_grid(nd), 256, 0, st>>>(q->o16, nd, q->xn);
        if (!q25_gemm(q, st, L.o, k5_dim, k5_dim, q->xn, n, q->acc))
            return "O GEMM";
        q25_add_k<<<q25_grid(nd), 256, 0, st>>>(q->x, q->acc, nd);
        rms_k<k5_dim><<<n, k_nt, 0, st>>>(q->x, L.n2, q->xn);
        if (!q25_gemm(q, st, L.gu, 2 * k5_ffn, k5_dim, q->xn, n, q->acc))
            return "gate | up GEMM";
        q25_swiglu_k<<<q25_grid(QML_CAST(uint64_t, n) * k5_ffn), 256, 0, st>>>(q->acc, n, q->h);
        if (!q25_gemm(q, st, L.dn, k5_dim, k5_ffn, q->h, n, q->acc))
            return "down GEMM";
        q25_add_k<<<q25_grid(nd), 256, 0, st>>>(q->x, q->acc, nd);
    }
    rms_k<k5_dim><<<n, k_nt, 0, st>>>(q->x, q->fnorm, q->xn);
    std::vector<uint16_t> res(nd);
    if (cudaMemcpyAsync(res.data(), q->xn, nd * 2, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess)
        return "kernels";
    const uint32_t keep = n > k5_drop ? n - k5_drop : 0;
    out.resize(QML_CAST(size_t, keep) * k5_dim);
    bf16_to_f32(res.data() + QML_CAST(size_t, k5_drop) * k5_dim, out.size(), out.data());
    return keep ? "" : "empty prompt";
}
} // namespace

//------------------------------------------------------------
//Func : text_open
//  in: dir; tokenizer; device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string text_open(const std::string & dir, const std::string & tokenizer, int device, text_enc ** out)
{
    *out = nullptr;
    // kind qwen3vl: a Qwen3-VL folder (config.json's architectures); the tokenizer is the folder's own
    std::ifstream cf(dir + "/config.json");
    const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cfg.find("\"Qwen2_5_VLForConditionalGeneration\"") != std::string::npos)
    {
        // kind qwen25vl: Qwen-Image's conditioner
        text_enc * t = new text_enc();
        t->device = device;
        std::string why;
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking) != cudaSuccess)
            why = "device stream";
        if (why.empty())
            why = q25_open(dir, &t->q25);
        if (!why.empty())
        {
            text_close(t);
            return why;
        }
        *out = t;
        return "";
    }
    if (cfg.find("\"Qwen3VLForConditionalGeneration\"") != std::string::npos)
    {
        text_enc * t = new text_enc();
        t->device = device;
        std::string why;
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking) != cudaSuccess)
            why = "device stream";
        if (why.empty())
            why = qwen_open(dir, &t->qw);
        if (!why.empty())
        {
            text_close(t);
            return why;
        }
        *out = t;
        return "";
    }
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    text_enc * t = new text_enc();
    t->device = device;
    std::string why;
    if (qml_ugm_create_json(tokenizer.c_str(), &t->tok) != QML_OK)
        why = tokenizer + ": tokenizer";
    auto it = ix.find("shared.weight");
    if (why.empty() && (it == ix.end() || it->second.dtype != "BF16" || it->second.bytes != 2ull * k_vocab * k_dim))
        why = "shared.weight (bf16 [256384][4096])";
    if (why.empty())
        t->emb = it->second;
    if (why.empty() && (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking) != cudaSuccess ||
                        cudaHostAlloc(&t->host, k_layer * k_layers + k_dim * 4, cudaHostAllocPortable) != cudaSuccess))
        why = "device stream / pinned host memory";
    // the layer images: bf16 matrices as the file holds them, the norms and the bias as fp32
    for (uint32_t l = 0; l < k_layers && why.empty(); l++)
    {
        uint8_t * img = t->host + k_layer * l;
        const std::string p = "encoder.block." + std::to_string(l) + ".layer.";
        const struct
        {
            std::string name;
            size_t      off, bytes;
        } ws[] = {
            { p + "0.SelfAttention.q.weight", k_qkv, 2ull * k_dim * k_dim }, { p + "0.SelfAttention.k.weight", k_qkv + 2ull * k_dim * k_dim, 2ull * k_dim * k_dim },
            { p + "0.SelfAttention.v.weight", k_qkv + 4ull * k_dim * k_dim, 2ull * k_dim * k_dim }, { p + "0.SelfAttention.o.weight", k_o, 2ull * k_dim * k_dim },
            { p + "1.DenseReluDense.wi_0.weight", k_wi, 2ull * k_ffn * k_dim }, { p + "1.DenseReluDense.wi_1.weight", k_wi + 2ull * k_ffn * k_dim, 2ull * k_ffn * k_dim },
            { p + "1.DenseReluDense.wo.weight", k_wo, 2ull * k_dim * k_ffn },
        };
        for (const auto & w : ws)
        {
            auto e = ix.find(w.name);
            if (e == ix.end() || e->second.dtype != "BF16" || e->second.bytes != w.bytes || !read_raw(e->second, 0, w.bytes, img + w.off))
            {
                why = w.name;
                break;
            }
        }
        const struct
        {
            std::string name;
            size_t      off, n;
        } vs[] = { { p + "0.layer_norm.weight", k_n1, k_dim }, { p + "1.layer_norm.weight", k_n2, k_dim },
                   { p + "0.SelfAttention.relative_attention_bias.weight", k_rb, k_buckets * k_heads } };
        for (const auto & v : vs)
        {
            auto e = ix.find(v.name);
            std::vector<uint16_t> b(v.n);
            if (!why.empty() || e == ix.end() || e->second.dtype != "BF16" || e->second.bytes != v.n * 2 || !read_raw(e->second, 0, v.n * 2, b.data()))
            {
                if (why.empty())
                    why = v.name;
                break;
            }
            float * f = static_cast<float *>(static_cast<void *>(img + v.off));
            for (size_t i = 0; i < v.n; i++)
            {
                const uint32_t u = QML_CAST(uint32_t, b[i]) << 16;
                memcpy(&f[i], &u, 4);
            }
        }
    }
    if (why.empty())
    {
        auto e = ix.find("encoder.final_layer_norm.weight");
        std::vector<uint16_t> b(k_dim);
        if (e == ix.end() || e->second.dtype != "BF16" || !read_raw(e->second, 0, k_dim * 2, b.data()))
            why = "encoder.final_layer_norm.weight";
        float * f = static_cast<float *>(static_cast<void *>(t->host + k_layer * k_layers));
        for (uint32_t i = 0; i < k_dim && why.empty(); i++)
        {
            const uint32_t u = QML_CAST(uint32_t, b[i]) << 16;
            memcpy(&f[i], &u, 4);
        }
    }
    const size_t R = 2ull * k_len;
    if (why.empty() &&
        (cudaMalloc(&t->dev, k_layer) != cudaSuccess || cudaMalloc(&t->fnorm, k_dim * 4) != cudaSuccess || cudaMalloc(&t->x, R * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&t->xn, R * k_dim * 2) != cudaSuccess || cudaMalloc(&t->qkv, R * 3 * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&t->ao, R * k_dim * 2) != cudaSuccess || cudaMalloc(&t->h, R * k_ffn * 2) != cudaSuccess ||
         cudaMalloc(&t->acc, R * 2 * k_ffn * 4) != cudaSuccess || cudaMalloc(&t->bucket, k_len * k_len) != cudaSuccess ||
         cudaMalloc(&t->mask, R) != cudaSuccess || cudaMemcpy(t->fnorm, t->host + k_layer * k_layers, k_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess))
        why = "device memory";
    if (why.empty())
    {
        std::vector<uint8_t> b(k_len * k_len);
        for (uint32_t i = 0; i < k_len; i++)
            for (uint32_t j = 0; j < k_len; j++)
                b[i * k_len + j] = bucket_of(QML_CAST(int, j) - QML_CAST(int, i));
        if (cudaMemcpy(t->bucket, b.data(), b.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            why = "bucket table";
    }
    if (!why.empty())
    {
        text_close(t);
        return why;
    }
    *out = t;
    return "";
}

//------------------------------------------------------------
//Func : text_close
//  in: t
// out: none
//------------------------------------------------------------
void text_close(text_enc * t)
{
    if (!t)
        return;
    cudaSetDevice(t->device);
    qwen_close(t->qw);
    q25_close(t->q25);
    for (auto & p : t->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    for (void * p : { QML_PTR_CAST(void *, t->dev), QML_PTR_CAST(void *, t->fnorm), QML_PTR_CAST(void *, t->x), QML_PTR_CAST(void *, t->xn),
                      QML_PTR_CAST(void *, t->qkv), QML_PTR_CAST(void *, t->ao), QML_PTR_CAST(void *, t->h), QML_PTR_CAST(void *, t->acc),
                      QML_PTR_CAST(void *, t->bucket), QML_PTR_CAST(void *, t->mask) })
        cudaFree(p);
    cudaFreeHost(t->host);
    qml_ugm_destroy(t->tok);
    if (t->st)
        cudaStreamDestroy(t->st);
    delete t;
}

//------------------------------------------------------------
//Func : text_encode
//  in: t; prompts; out (out); ids (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string text_encode_images(text_enc * t, const std::string & prompt, const std::vector<text_image_t> & images, std::vector<float> & out,
                               std::vector<int32_t> & ids, std::vector<uint8_t> & tags)
{
    if (!t || !t->qw)
        return "text_encode_images: kind qwen3vl only";
    cudaSetDevice(t->device);
    return qwen_encode_images(t->qw, t->st, prompt, images, out, ids, tags);
}

//------------------------------------------------------------
//Func : text_encode
//  in: t; prompts; out (out); ids (out, or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string text_encode(text_enc * t, const std::vector<std::string> & prompts, std::vector<std::vector<float>> & out, std::vector<std::vector<int32_t>> * ids)
{
    const size_t P = prompts.size();
    if (t && t->q25)
    {
        // kind qwen25vl: the prompts one after another (a picture's prompt and its negative)
        if (!P || P > 2)
            return "one or two prompts";
        cudaSetDevice(t->device);
        out.assign(P, {});
        if (ids)
            ids->assign(P, {});
        for (size_t p = 0; p < P; p++)
        {
            std::vector<int32_t> id;
            const std::string why = q25_encode(t->q25, t->st, prompts[p], out[p], id);
            if (!why.empty())
                return why;
            if (ids)
                (*ids)[p] = id;
        }
        return "";
    }
    if (t && t->qw)
    {
        if (P != 1)
            return "one prompt (kind qwen3vl)";
        cudaSetDevice(t->device);
        out.assign(1, {});
        std::vector<int32_t> id;
        const std::string why = qwen_encode(t->qw, t->st, prompts[0], out[0], id);
        if (ids)
            ids->assign(1, id);
        return why;
    }
    if (!t || !P || P > 2)
        return "one or two prompts";
    cudaSetDevice(t->device);
    // tokens (</s> at the end, at most 512: the text cut to 511 then </s>), padded with 0 and masked; their embedding rows
    std::vector<std::vector<int32_t>> tk(P);
    std::vector<uint8_t> mask(P * k_len, 0);
    std::vector<uint16_t> rows(P * k_len * k_dim, 0);
    for (size_t p = 0; p < P; p++)
    {
        const std::string c = clean_text(prompts[p]);
        std::vector<int32_t> v(4096);
        int32_t n = qml_ugm_tokenize(t->tok, c.data(), c.size(), 1, v.data(), QML_CAST(int32_t, v.size()));
        if (n > QML_CAST(int32_t, v.size()))
            v.resize(QML_CAST(size_t, n)), n = qml_ugm_tokenize(t->tok, c.data(), c.size(), 1, v.data(), n);
        if (n <= 0)
            return "tokenize";
        v.resize(QML_CAST(size_t, n));
        if (v.size() > k_len)
        {
            const int32_t eos = v.back();
            v.resize(k_len), v.back() = eos;
        }
        tk[p] = v;
        for (size_t j = 0; j < v.size(); j++)
        {
            mask[p * k_len + j] = 1;
            if (v[j] < 0 || QML_CAST(uint32_t, v[j]) >= k_vocab || !read_raw(t->emb, QML_CAST(uint64_t, v[j]) * k_dim * 2, k_dim * 2, rows.data() + (p * k_len + j) * k_dim))
                return "embedding rows";
        }
        // padding rows: the embedding of id 0 (<pad>)
        for (size_t j = v.size(); j < k_len; j++)
            if (!read_raw(t->emb, 0, k_dim * 2, rows.data() + (p * k_len + j) * k_dim))
                return "embedding rows";
    }
    const uint32_t R = QML_CAST(uint32_t, P * k_len);
    const uint64_t rd = QML_CAST(uint64_t, R) * k_dim;
    if (cudaMemcpyAsync(t->x, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice, t->st) != cudaSuccess ||
        cudaMemcpyAsync(t->mask, mask.data(), mask.size(), cudaMemcpyHostToDevice, t->st) != cudaSuccess)
        return "copy";
    for (uint32_t l = 0; l < k_layers; l++)
    {
        if (cudaMemcpyAsync(t->dev, t->host + k_layer * l, k_layer, cudaMemcpyHostToDevice, t->st) != cudaSuccess)
            return "layer copy";
        const uint8_t * d = t->dev;
        const float * n1 = static_cast<const float *>(static_cast<const void *>(d + k_n1)), * n2 = static_cast<const float *>(static_cast<const void *>(d + k_n2));
        const float * rb = static_cast<const float *>(static_cast<const void *>(d + k_rb));
        t5norm_k<<<R, k_nt, 0, t->st>>>(t->x, n1, t->xn);
        if (!gemm(t, d + k_qkv, 3 * k_dim, k_dim, t->xn, R, t->acc))
            return "QKV GEMM";
        round_k<<<grid_of(rd * 3), 256, 0, t->st>>>(t->acc, rd * 3, t->qkv);
        attn_k<<<dim3(k_len, k_heads, QML_CAST(uint32_t, P)), 128, 0, t->st>>>(t->qkv, rb, t->bucket, t->mask, t->ao);
        if (!gemm(t, d + k_o, k_dim, k_dim, t->ao, R, t->acc))
            return "O GEMM";
        add_k<<<grid_of(rd), 256, 0, t->st>>>(t->x, t->acc, rd);
        t5norm_k<<<R, k_nt, 0, t->st>>>(t->x, n2, t->xn);
        if (!gemm(t, d + k_wi, 2 * k_ffn, k_dim, t->xn, R, t->acc))
            return "gate / fc1 GEMM";
        gelu_k<<<grid_of(QML_CAST(uint64_t, R) * k_ffn), 256, 0, t->st>>>(t->acc, R, t->h);
        if (!gemm(t, d + k_wo, k_dim, k_ffn, t->h, R, t->acc))
            return "wo GEMM";
        add_k<<<grid_of(rd), 256, 0, t->st>>>(t->x, t->acc, rd);
    }
    t5norm_k<<<R, k_nt, 0, t->st>>>(t->x, t->fnorm, t->xn);
    std::vector<uint16_t> o(rd);
    if (cudaMemcpyAsync(o.data(), t->xn, rd * 2, cudaMemcpyDeviceToHost, t->st) != cudaSuccess || cudaStreamSynchronize(t->st) != cudaSuccess)
        return "kernels";
    out.assign(P, {});
    for (size_t p = 0; p < P; p++)
    {
        out[p].resize(tk[p].size() * k_dim);
        for (size_t i = 0; i < out[p].size(); i++)
        {
            const uint32_t u = QML_CAST(uint32_t, o[p * k_len * k_dim + i]) << 16;
            memcpy(&out[p][i], &u, 4);
        }
    }
    if (ids)
        *ids = tk;
    return "";
}
