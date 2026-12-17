// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_qimage.cu — Qwen-Image's image diffusion transformer on one device (qml_gen_qimage.h). The residual of a
// call is one packed sequence [text rows | image rows]; row-wise steps take the stream's own weights and modulation table, the
// self-attention runs over all rows at once (cuDNN SDPA f16, as gen/qml_gen_dit).
#include "gen/qml_gen_qimage.h"

#include "attention/qml_attention_sdpa.h"
#include "model/hf/qml_st_model.h"
#include "tensor/qml_tensor.h"
#include "qml/qml_platform.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace
{
// Qwen-Image (transformer/config.json)
constexpr uint32_t k_dim = 3072, k_heads = 24, k_hd = 128, k_layers = 60, k_ffn = 4 * k_dim, k_txt = 3584, k_in = 64, k_freq = 256;
constexpr uint32_t k_axes[3] = { 16, 56, 56 };          // RoPE: frame, height, width channels of a head (8 + 28 + 28 pairs)
constexpr uint32_t k_mod = 6 * k_dim;                   // a block's modulation of one stream: shift, scale, gate of norm1, of norm2
constexpr uint32_t k_chunk = 8192;                      // rows a row-wise GEMM takes at a time (its fp32 output buffer)
constexpr uint32_t k_text_max = 1024;
constexpr float    k_eps = 1e-6f;

typedef __nv_bfloat16 bf16;

//------------------------------------------------------------
//Func : rb
//  in: f
// out: f rounded to bf16 (nearest even), as fp32
//------------------------------------------------------------
__host__ __device__ __forceinline__ float rb(float f)
{
#ifdef __CUDA_ARCH__
    return __bfloat162float(__float2bfloat16_rn(f));
#else
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u)
        return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
#endif
}

//------------------------------------------------------------
//Func : block_sum
//  in: v — this thread's part; sh — 32 floats of shared memory
// out: the block's sum (every thread)
//------------------------------------------------------------
__device__ float block_sum(float v, float * sh)
{
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (uint32_t w = 0; w < (blockDim.x + 31) / 32; w++)
        s += sh[w];
    return s;
}

//------------------------------------------------------------
//Func : to_bf16_k
//  in: x [n] fp32; n; y [n] (out) — bf16 (nearest even)
// out: none
//------------------------------------------------------------
__global__ void to_bf16_k(const float * x, uint64_t n, bf16 * y)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        y[i] = __float2bfloat16_rn(x[i]);
}

//------------------------------------------------------------
//Func : bias_k
//a bf16 linear's output from its fp32 sums: y = bf16(acc + b); GELU: then y = bf16(gelu_tanh(y)) (the feed-forward's first
//linear with its activation); F32: y as fp32 (the output projection)
//  in: acc [rows][n]; b (bf16 [n]); n; rows; y (bf16, or float with F32); gelu
// out: none
//------------------------------------------------------------
template <bool F32> __global__ void bias_k(const float * acc, const bf16 * b, uint32_t n, uint64_t rows, void * y, bool gelu)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float v = rb(acc[i] + __bfloat162float(b[i % n]));
        if (gelu)
            v = rb(0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))));
        if (F32)
            static_cast<float *>(y)[i] = v;
        else
            static_cast<bf16 *>(y)[i] = __float2bfloat16_rn(v);
    }
}

//------------------------------------------------------------
//Func : norm_k
//one row a block. RMS: y = bf16(bf16(x rsqrt(mean(x^2) + eps)) w) (the text rows' input norm, diffusers RMSNorm). Else
//LayerNorm without weights, n = bf16((x - mean) rsqrt(var + eps)), and with a table y = bf16(bf16(n bf16(1 + scale)) + shift)
//(the block's modulation; rows below n_text take the text table tab, the others tab + ts)
//  in: x [rows][dim] (bf16); w (bf16 [dim], RMS); tab (bf16, or NULL); ts — values of one stream's table; n_text; o_shift,
//      o_scale — the parts' offsets in a table; dim; y
// out: none
//------------------------------------------------------------
template <bool RMS> __global__ void __launch_bounds__(256) norm_k(const bf16 * x, const bf16 * w, const bf16 * tab, uint32_t ts, uint32_t n_text,
                                                                  uint32_t o_shift, uint32_t o_scale, uint32_t dim, bf16 * y)
{
    __shared__ float sh[32];
    const bf16 * xr = x + QML_CAST(uint64_t, blockIdx.x) * dim;
    bf16 * yr = y + QML_CAST(uint64_t, blockIdx.x) * dim;
    float s = 0.f, ss = 0.f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x)
    {
        const float v = __bfloat162float(xr[c]);
        s += v, ss = fmaf(v, v, ss);
    }
    if (RMS)
    {
        const float r = rsqrtf(block_sum(ss, sh) / QML_CAST(float, dim) + k_eps);
        for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x)
            yr[c] = __float2bfloat16_rn(rb(__bfloat162float(xr[c]) * r) * __bfloat162float(w[c]));
        return;
    }
    const float mean = block_sum(s, sh) / QML_CAST(float, dim);
    __syncthreads();
    float d2 = 0.f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x)
    {
        const float d = __bfloat162float(xr[c]) - mean;
        d2 = fmaf(d, d, d2);
    }
    const float r = rsqrtf(block_sum(d2, sh) / QML_CAST(float, dim) + k_eps);
    const bf16 * t = tab ? tab + (blockIdx.x < n_text ? 0 : ts) : nullptr;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x)
    {
        float n = rb((__bfloat162float(xr[c]) - mean) * r);
        if (t)
            n = rb(rb(n * rb(1.f + __bfloat162float(t[o_scale + c]))) + __bfloat162float(t[o_shift + c]));
        yr[c] = __float2bfloat16_rn(n);
    }
}

//------------------------------------------------------------
//Func : gres_k
//the gated residual of a linear: h = bf16(h + bf16(gate bf16(acc + b))), gate the table's part of the row's stream
//  in: h [rows][dim] (in / out); acc [rows][dim] (fp32 sums); b (bf16 [dim]); gate (bf16 [dim]); dim; rows
// out: none
//------------------------------------------------------------
__global__ void gres_k(bf16 * h, const float * acc, const bf16 * b, const bf16 * gate, uint32_t dim, uint64_t rows)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * dim; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t c = QML_CAST(uint32_t, i % dim);
        const float o = rb(acc[i] + __bfloat162float(b[c]));
        h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + rb(__bfloat162float(gate[c]) * o));
    }
}

//------------------------------------------------------------
//Func : qkv_k
//one row a block, 128 threads (a head's channel each): q, k = RoPE(bf16(bf16(x rsqrt(mean_head(x^2) + eps)) w)), x =
//bf16(acc + b) (the head's RMSNorm as diffusers', then the complex rotation of each channel pair in fp32, rounded once);
//v = bf16(acc + b); written as f16 [rows][heads][128]
//  in: acc [rows][3 dim] (q | k | v fp32 sums); b (bf16 [3 dim]); nq, nk (bf16 [128]); cs — [rows][64][2] cos, sin; q, k, v
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_hd) qkv_k(const float * acc, const bf16 * b, const bf16 * nq, const bf16 * nk, const float * cs, __half * q, __half * k,
                                             __half * v)
{
    __shared__ float sh[32], xs[k_hd];
    const uint32_t d = threadIdx.x;
    const uint64_t r = blockIdx.x;
    const float * a = acc + r * 3 * k_dim;
    const float c = cs[(r * (k_hd / 2) + d / 2) * 2], s = cs[(r * (k_hd / 2) + d / 2) * 2 + 1];
    for (uint32_t part = 0; part < 2; part++)
    {
        const bf16 * w = part ? nk : nq;
        __half * o = part ? k : q;
        for (uint32_t hh = 0; hh < k_heads; hh++)
        {
            const uint32_t at = part * k_dim + hh * k_hd + d;
            const float x = rb(a[at] + __bfloat162float(b[at]));
            const float rr = rsqrtf(block_sum(x * x, sh) / QML_CAST(float, k_hd) + k_eps);
            const float n = rb(rb(x * rr) * __bfloat162float(w[d]));
            __syncthreads();
            xs[d] = n;
            __syncthreads();
            const float other = xs[d ^ 1];
            const float y = (d & 1) ? other * s + n * c : n * c - other * s;   // (re + i im)(cos + i sin)
            o[(r * k_heads + hh) * k_hd + d] = __float2half_rn(rb(y));
        }
    }
    for (uint32_t hh = 0; hh < k_heads; hh++)
    {
        const uint32_t at = 2 * k_dim + hh * k_hd + d;
        v[(r * k_heads + hh) * k_hd + d] = __float2half_rn(rb(a[at] + __bfloat162float(b[at])));
    }
}

//------------------------------------------------------------
//Func : h2b_k
//  in: h (f16); n; o (bf16)
// out: none
//------------------------------------------------------------
__global__ void h2b_k(const __half * h, uint64_t n, bf16 * o)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        o[i] = __float2bfloat16_rn(__half2float(h[i]));
}

//------------------------------------------------------------
//Func : grid_of
//  in: n — elements
// out: blocks of 256 for a grid-stride loop
//------------------------------------------------------------
uint32_t grid_of(uint64_t n)
{
    return QML_CAST(uint32_t, std::min<uint64_t>((n + 255) / 256, 65535ull * 4));
}

//------------------------------------------------------------
//Type : lin_t — a bf16 linear on the device: weight [n][k], bias [n]
//------------------------------------------------------------
struct lin_t
{
    bf16 *   w = nullptr, * b = nullptr;
    uint32_t n = 0, k = 0;
};

//------------------------------------------------------------
//Type : stream_t — one stream's weights of a block
//------------------------------------------------------------
struct stream_t
{
    lin_t  qkv, out, f1, f2, mod;      // q | k | v stacked; attention output; feed-forward; modulation (6 dim from the time embedding)
    bf16 * nq = nullptr, * nk = nullptr;
};

struct blk_t
{
    stream_t s[2];                     // 0 text, 1 image
};
} // namespace

//------------------------------------------------------------
//Type : qimage_model
//------------------------------------------------------------
struct qimage_model
{
    int          device = 0;
    uint32_t     max_l = 0;            // text and image rows of a call at most
    cudaStream_t st = nullptr;
    uint8_t *    dev = nullptr;        // the weights
    size_t       dev_bytes = 0;
    blk_t        blk[k_layers];
    lin_t        img_in, txt_in, t1, t2, nout, pout;
    bf16 *       txt_norm = nullptr;
    std::vector<float> t1w, t1b, t2w, t2b;                   // the time embedder on the host (bf16 values)
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans;
    qml_attention_sdpa_t * sp = nullptr;
    uint32_t     sp_l = 0;
    // a call's buffers
    bf16 *   h = nullptr, * xb = nullptr, * tab = nullptr, * ntab = nullptr, * temb = nullptr;
    float *  acc = nullptr, * cs = nullptr, * io = nullptr;
    __half * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;
    float    tab_t = -1.f;             // the timestep the tables hold
    uint32_t cs_key[3] = { 0, 0, 0 };  // text rows and grid the RoPE table holds
};

namespace
{
//------------------------------------------------------------
//Func : read_raw
//a tensor's bytes as the file holds them
//  in: e; dst
// out: true when read
//------------------------------------------------------------
bool read_raw(const qml_st_entry_t & e, void * dst)
{
    const int fd = open(e.file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    uint64_t got = 0;
    while (got < e.bytes)
    {
        const ssize_t r = pread(fd, QML_PTR_CAST(uint8_t *, dst) + got, std::min<uint64_t>(e.bytes - got, 1ull << 30), QML_CAST(off_t, e.off + got));
        if (r <= 0)
            break;
        got += QML_CAST(uint64_t, r);
    }
    close(fd);
    return got == e.bytes;
}

//------------------------------------------------------------
//Type : loader_t — the device arena's layout pass and its fill through a pinned staging buffer
//------------------------------------------------------------
struct loader_t
{
    const std::map<std::string, qml_st_entry_t> * ix = nullptr;
    bool      dry = true;
    size_t    at = 0;
    uint8_t * dev = nullptr;
    uint8_t * stage = nullptr;     // pinned
    size_t    stage_bytes = 0;
    std::string why;

    //------------------------------------------------------------
    //Func : take
    //the next place (256-byte aligned) of bytes, filled from the named bf16 tensors (stacked) when not dry
    //  in: names; bytes
    // out: the place's device pointer (dry: NULL)
    //------------------------------------------------------------
    bf16 * take(const std::vector<std::string> & names, size_t bytes)
    {
        const size_t o = at;
        at += (bytes + 255) / 256 * 256;
        size_t sum = 0;
        for (const std::string & nm : names)
        {
            auto it = ix->find(nm);
            if (it == ix->end() || it->second.dtype != "BF16")
            {
                if (why.empty())
                    why = nm + (it == ix->end() ? " (missing)" : " (dtype " + it->second.dtype + ")");
                return nullptr;
            }
            if (!dry && why.empty() &&
                (it->second.bytes > stage_bytes || !read_raw(it->second, stage) ||
                 cudaMemcpy(dev + o + sum, stage, it->second.bytes, cudaMemcpyHostToDevice) != cudaSuccess))
                why = nm + " (read)";
            sum += it->second.bytes;
        }
        if (sum != bytes && why.empty())
            why = names[0] + " (size " + std::to_string(sum) + ", expected " + std::to_string(bytes) + ")";
        return dry ? nullptr : QML_PTR_CAST(bf16 *, dev + o);
    }

    //------------------------------------------------------------
    //Func : lin
    //  in: name — the linear's prefix (weight, bias); n, k
    // out: the linear
    //------------------------------------------------------------
    lin_t lin(const std::string & name, uint32_t n, uint32_t k)
    {
        lin_t l;
        l.n = n, l.k = k;
        l.w = take({ name + ".weight" }, QML_CAST(size_t, n) * k * 2);
        l.b = take({ name + ".bias" }, QML_CAST(size_t, n) * 2);
        return l;
    }
};

//------------------------------------------------------------
//Func : lay_all
//every device weight (the layout pass, then the fill)
//  in: m; L
// out: none (L.why on a failure)
//------------------------------------------------------------
void lay_all(qimage_model * m, loader_t & L)
{
    m->img_in = L.lin("img_in", k_dim, k_in);
    m->txt_in = L.lin("txt_in", k_dim, k_txt);
    m->txt_norm = L.take({ "txt_norm.weight" }, k_txt * 2);
    m->nout = L.lin("norm_out.linear", 2 * k_dim, k_dim);
    m->pout = L.lin("proj_out", k_in, k_dim);
    for (uint32_t i = 0; i < k_layers && L.why.empty(); i++)
    {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        for (uint32_t s = 0; s < 2; s++)
        {
            stream_t & x = m->blk[i].s[s];
            const std::string a = p + "attn.";
            const char * q = s ? "to_q" : "add_q_proj", * k = s ? "to_k" : "add_k_proj", * v = s ? "to_v" : "add_v_proj";
            x.qkv.n = 3 * k_dim, x.qkv.k = k_dim;
            x.qkv.w = L.take({ a + q + ".weight", a + k + ".weight", a + v + ".weight" }, 3ull * k_dim * k_dim * 2);
            x.qkv.b = L.take({ a + q + ".bias", a + k + ".bias", a + v + ".bias" }, 3ull * k_dim * 2);
            x.out = L.lin(a + (s ? "to_out.0" : "to_add_out"), k_dim, k_dim);
            x.nq = L.take({ a + (s ? "norm_q" : "norm_added_q") + ".weight" }, k_hd * 2);
            x.nk = L.take({ a + (s ? "norm_k" : "norm_added_k") + ".weight" }, k_hd * 2);
            const std::string f = p + (s ? "img_mlp.net." : "txt_mlp.net.");
            x.f1 = L.lin(f + "0.proj", k_ffn, k_dim);
            x.f2 = L.lin(f + "2", k_dim, k_ffn);
            x.mod = L.lin(p + (s ? "img_mod.1" : "txt_mod.1"), k_mod, k_dim);
        }
    }
}

//------------------------------------------------------------
//Func : host_bf16
//a bf16 tensor's values on the host as fp32
//  in: ix; name; n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string host_bf16(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, size_t n, std::vector<float> & out)
{
    auto it = ix.find(name);
    if (it == ix.end() || it->second.dtype != "BF16" || it->second.bytes != n * 2)
        return name + " (BF16 [" + std::to_string(n) + "])";
    std::vector<uint16_t> raw(n);
    if (!read_raw(it->second, raw.data()))
        return name + " (read)";
    out.resize(n);
    for (size_t i = 0; i < n; i++)
    {
        const uint32_t u = QML_CAST(uint32_t, raw[i]) << 16;
        memcpy(&out[i], &u, 4);
    }
    return "";
}

//------------------------------------------------------------
//Func : gemm
//acc[rows][l.n] (fp32) = x[rows][l.k] (bf16) W^T
//  in: m; l; x; rows (up to max_m); max_m; acc
// out: true when it ran
//------------------------------------------------------------
bool gemm(qimage_model * m, const lin_t & l, const bf16 * x, uint32_t rows, uint32_t max_m, float * acc)
{
    const auto key = std::make_tuple(l.n, l.k, max_m);
    auto it = m->plans.find(key);
    if (it == m->plans.end())
    {
        qml_tensor_gemm_plan_t * p = nullptr;
        if (qml_tensor_gemm_plan_create(l.n, l.k, max_m, 0, &p) != QML_TENSOR_OK)
            return false;
        qml_tensor_gemm_plan_by_rows(p);
        it = m->plans.emplace(key, p).first;
    }
    return qml_tensor_gemm_run(it->second, x, l.k, l.w, acc, l.n, rows, m->st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : temb_of
//the time embedding on the host with the reference's bf16 roundings (diffusers Timesteps(256, flip_sin_to_cos, shift 0, scale
//1000) as bf16, then TimestepEmbedding: Linear, SiLU, Linear, each output bf16), then silu() as every modulation takes it
//  in: m; t; out [dim] — bf16(silu(temb)) as fp32
// out: none
//------------------------------------------------------------
void temb_of(const qimage_model * m, float t, float * out)
{
    std::vector<float> e(k_freq), h(k_dim);
    const uint32_t half = k_freq / 2;
    t = rb(t);                                               // the pipeline's timestep is bf16
    for (uint32_t i = 0; i < half; i++)
    {
        const float a = 1000.f * (t * expf(-logf(10000.f) * QML_CAST(float, i) / QML_CAST(float, half)));
        e[i] = rb(cosf(a)), e[half + i] = rb(sinf(a));
    }
    for (uint32_t j = 0; j < k_dim; j++)
    {
        float s = 0.f;
        for (uint32_t i = 0; i < k_freq; i++)
            s = fmaf(m->t1w[QML_CAST(size_t, j) * k_freq + i], e[i], s);
        s = rb(s + m->t1b[j]);
        h[j] = rb(s / (1.f + expf(-s)));
    }
    for (uint32_t j = 0; j < k_dim; j++)
    {
        float s = 0.f;
        for (uint32_t i = 0; i < k_dim; i++)
            s = fmaf(m->t2w[QML_CAST(size_t, j) * k_dim + i], h[i], s);
        s = rb(s + m->t2b[j]);
        out[j] = rb(s / (1.f + expf(-s)));
    }
}

//------------------------------------------------------------
//Func : tables
//every block's modulation of both streams and norm_out's for timestep t, into tab [layers][2][6 dim] and ntab [2 dim]
//  in: m; t
// out: empty, or what failed
//------------------------------------------------------------
std::string tables(qimage_model * m, float t)
{
    std::vector<float> te(k_dim);
    temb_of(m, t, te.data());
    if (cudaMemcpyAsync(m->io, te.data(), k_dim * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "time embedding";
    to_bf16_k<<<grid_of(k_dim), 256, 0, m->st>>>(m->io, k_dim, m->temb);
    for (uint32_t i = 0; i < k_layers; i++)
        for (uint32_t s = 0; s < 2; s++)
        {
            const lin_t & l = m->blk[i].s[s].mod;
            if (!gemm(m, l, m->temb, 1, 1, m->acc))
                return "modulation " + std::to_string(i);
            bias_k<false><<<grid_of(k_mod), 256, 0, m->st>>>(m->acc, l.b, k_mod, 1, m->tab + (QML_CAST(size_t, i) * 2 + s) * k_mod, false);
        }
    if (!gemm(m, m->nout, m->temb, 1, 1, m->acc))
        return "norm_out projection";
    bias_k<false><<<grid_of(2 * k_dim), 256, 0, m->st>>>(m->acc, m->nout.b, 2 * k_dim, 1, m->ntab, false);
    m->tab_t = t;
    return "";
}

//------------------------------------------------------------
//Func : rope
//the rows' cos / sin of the 64 channel pairs of a head (diffusers QwenEmbedRope, scale_rope): text row i at position
//max(gh / 2, gw / 2) + i on all three axes; image row (y, x) at frame 0, y - (gh - gh / 2), x - (gw - gw / 2)
//  in: m; n_text; gh, gw
// out: empty, or what failed
//------------------------------------------------------------
std::string rope(qimage_model * m, uint32_t n_text, uint32_t gh, uint32_t gw)
{
    if (m->cs_key[0] == n_text && m->cs_key[1] == gh && m->cs_key[2] == gw)
        return "";
    const uint32_t L = n_text + gh * gw, P = k_hd / 2;
    std::vector<float> cs(QML_CAST(size_t, L) * P * 2);
    const int mv = QML_CAST(int, std::max(gh / 2, gw / 2));
    for (uint32_t r = 0; r < L; r++)
    {
        int pos[3];
        if (r < n_text)
            pos[0] = pos[1] = pos[2] = mv + QML_CAST(int, r);
        else
        {
            const uint32_t y = (r - n_text) / gw, x = (r - n_text) % gw;
            pos[0] = 0, pos[1] = QML_CAST(int, y) - QML_CAST(int, gh - gh / 2), pos[2] = QML_CAST(int, x) - QML_CAST(int, gw - gw / 2);
        }
        uint32_t at = 0;
        for (uint32_t a = 0; a < 3; a++)
            for (uint32_t j = 0; j < k_axes[a] / 2; j++, at++)
            {
                const float f = 1.f / powf(10000.f, QML_CAST(float, 2 * j) / QML_CAST(float, k_axes[a]));
                const float ang = QML_CAST(float, pos[a]) * f;
                cs[(QML_CAST(size_t, r) * P + at) * 2] = cosf(ang), cs[(QML_CAST(size_t, r) * P + at) * 2 + 1] = sinf(ang);
            }
    }
    if (cudaMemcpy(m->cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "RoPE table";
    m->cs_key[0] = n_text, m->cs_key[1] = gh, m->cs_key[2] = gw;
    return "";
}

//------------------------------------------------------------
//Func : block
//one block over the packed rows [n_text | n_img]
//  in: m; b; tab — the block's tables [2][6 dim]; n_text; L
// out: empty, or what failed
//------------------------------------------------------------
std::string block(qimage_model * m, const blk_t & b, const bf16 * tab, uint32_t n_text, uint32_t L)
{
    const uint32_t r0[2] = { 0, n_text }, n[2] = { n_text, L - n_text };
    // norm1 + modulation of all rows, then each stream's q | k | v
    norm_k<false><<<L, 256, 0, m->st>>>(m->h, nullptr, tab, k_mod, n_text, 0, k_dim, k_dim, m->xb);
    for (uint32_t s = 0; s < 2; s++)
        for (uint32_t c0 = r0[s]; c0 < r0[s] + n[s]; c0 += k_chunk)
        {
            const uint32_t c = std::min(k_chunk, r0[s] + n[s] - c0);
            if (!gemm(m, b.s[s].qkv, m->xb + QML_CAST(size_t, c0) * k_dim, c, k_chunk, m->acc))
                return "q | k | v GEMM";
            qkv_k<<<c, k_hd, 0, m->st>>>(m->acc, b.s[s].qkv.b, b.s[s].nq, b.s[s].nk, m->cs + QML_CAST(size_t, c0) * k_hd, m->q + QML_CAST(size_t, c0) * k_dim,
                                         m->k + QML_CAST(size_t, c0) * k_dim, m->v + QML_CAST(size_t, c0) * k_dim);
        }
    if (qml_attention_sdpa_prefill_h(m->sp, m->q, m->k, m->v, m->o, L, L, m->st) != QML_TENSOR_OK)
        return "self-attention";
    h2b_k<<<grid_of(QML_CAST(uint64_t, L) * k_dim), 256, 0, m->st>>>(m->o, QML_CAST(uint64_t, L) * k_dim, m->xb);
    for (uint32_t s = 0; s < 2; s++)
        for (uint32_t c0 = r0[s]; c0 < r0[s] + n[s]; c0 += k_chunk)
        {
            const uint32_t c = std::min(k_chunk, r0[s] + n[s] - c0);
            if (!gemm(m, b.s[s].out, m->xb + QML_CAST(size_t, c0) * k_dim, c, k_chunk, m->acc))
                return "output GEMM";
            gres_k<<<grid_of(QML_CAST(uint64_t, c) * k_dim), 256, 0, m->st>>>(m->h + QML_CAST(size_t, c0) * k_dim, m->acc, b.s[s].out.b,
                                                                          tab + s * k_mod + 2 * k_dim, k_dim, c);
        }
    // norm2 + modulation, the feed-forward (GELU tanh) and its gated residual
    norm_k<false><<<L, 256, 0, m->st>>>(m->h, nullptr, tab, k_mod, n_text, 3 * k_dim, 4 * k_dim, k_dim, m->xb);
    bf16 * mid = QML_PTR_CAST(bf16 *, m->o);                 // [chunk][ffn] bf16 in the attention output's buffer (free here)
    for (uint32_t s = 0; s < 2; s++)
        for (uint32_t c0 = r0[s]; c0 < r0[s] + n[s]; c0 += k_chunk)
        {
            const uint32_t c = std::min(k_chunk, r0[s] + n[s] - c0);
            if (!gemm(m, b.s[s].f1, m->xb + QML_CAST(size_t, c0) * k_dim, c, k_chunk, m->acc))
                return "feed-forward GEMM";
            bias_k<false><<<grid_of(QML_CAST(uint64_t, c) * k_ffn), 256, 0, m->st>>>(m->acc, b.s[s].f1.b, k_ffn, c, mid, true);
            if (!gemm(m, b.s[s].f2, mid, c, k_chunk, m->acc))
                return "feed-forward GEMM 2";
            gres_k<<<grid_of(QML_CAST(uint64_t, c) * k_dim), 256, 0, m->st>>>(m->h + QML_CAST(size_t, c0) * k_dim, m->acc, b.s[s].f2.b,
                                                                          tab + s * k_mod + 5 * k_dim, k_dim, c);
        }
    return "";
}
} // namespace

//------------------------------------------------------------
//Func : qimage_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
void qimage_close(qimage_model * m)
{
    if (!m)
        return;
    cudaSetDevice(m->device);
    if (m->st)
        cudaStreamSynchronize(m->st);
    for (auto & p : m->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    qml_attention_sdpa_destroy(m->sp);
    for (void * p : { QML_PTR_CAST(void *, m->dev), QML_PTR_CAST(void *, m->h), QML_PTR_CAST(void *, m->xb), QML_PTR_CAST(void *, m->tab),
                      QML_PTR_CAST(void *, m->ntab), QML_PTR_CAST(void *, m->temb), QML_PTR_CAST(void *, m->acc), QML_PTR_CAST(void *, m->cs),
                      QML_PTR_CAST(void *, m->io), QML_PTR_CAST(void *, m->q), QML_PTR_CAST(void *, m->k), QML_PTR_CAST(void *, m->v),
                      QML_PTR_CAST(void *, m->o) })
        if (p)
            cudaFree(p);
    if (m->st)
        cudaStreamDestroy(m->st);
    delete m;
}

//------------------------------------------------------------
//Func : qimage_open
//  in: dir; device; max_rows; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string qimage_open(const std::string & dir, int device, uint32_t max_rows, qimage_model ** out)
{
    *out = nullptr;
    std::string cfg;
    if (FILE * f = fopen((dir + "/config.json").c_str(), "rb"))
    {
        char b[4096];
        for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;)
            cfg.append(b, n);
        fclose(f);
    }
    if (cfg.find("\"QwenImageTransformer2DModel\"") == std::string::npos)
        return dir + ": not a transformer of a known kind (QwenImageTransformer2DModel)";
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    if (!max_rows)
        return "rows";
    qimage_model * m = new qimage_model();
    m->device = device, m->max_l = max_rows + k_text_max;
    std::string why;
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "device stream";
    loader_t L;
    L.ix = &ix;
    if (why.empty())
    {
        lay_all(m, L);
        why = L.why;
    }
    if (why.empty() && (cudaMalloc(&m->dev, L.at) != cudaSuccess || cudaHostAlloc(&L.stage, 512ull << 20, cudaHostAllocDefault) != cudaSuccess))
        why = "device weights (" + std::to_string(L.at >> 20) + " MiB) or staging";
    if (why.empty())
    {
        m->dev_bytes = L.at;
        L.dry = false, L.at = 0, L.dev = m->dev, L.stage_bytes = 512ull << 20;
        lay_all(m, L);
        why = L.why;
    }
    if (L.stage)
        cudaFreeHost(L.stage);
    const char * te = "time_text_embed.timestep_embedder.";
    if (why.empty())
        why = host_bf16(ix, std::string(te) + "linear_1.weight", QML_CAST(size_t, k_dim) * k_freq, m->t1w);
    if (why.empty())
        why = host_bf16(ix, std::string(te) + "linear_1.bias", k_dim, m->t1b);
    if (why.empty())
        why = host_bf16(ix, std::string(te) + "linear_2.weight", QML_CAST(size_t, k_dim) * k_dim, m->t2w);
    if (why.empty())
        why = host_bf16(ix, std::string(te) + "linear_2.bias", k_dim, m->t2b);
    const size_t Lr = m->max_l, io_n = std::max<size_t>(Lr * k_txt, k_dim);
    if (why.empty() &&
        (cudaMalloc(&m->h, Lr * k_dim * 2) != cudaSuccess || cudaMalloc(&m->xb, std::max<size_t>(Lr * k_dim, Lr * k_txt) * 2) != cudaSuccess ||
         cudaMalloc(&m->tab, QML_CAST(size_t, k_layers) * 2 * k_mod * 2) != cudaSuccess || cudaMalloc(&m->ntab, 2 * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->temb, k_dim * 2) != cudaSuccess || cudaMalloc(&m->acc, QML_CAST(size_t, k_chunk) * k_ffn * 4) != cudaSuccess ||
         cudaMalloc(&m->cs, Lr * k_hd * 4) != cudaSuccess || cudaMalloc(&m->io, io_n * 4) != cudaSuccess ||
         cudaMalloc(&m->q, Lr * k_dim * 2) != cudaSuccess || cudaMalloc(&m->k, Lr * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->v, Lr * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->o, std::max<size_t>(Lr * k_dim, QML_CAST(size_t, k_chunk) * k_ffn) * 2) != cudaSuccess))
        why = "pass buffers for " + std::to_string(Lr) + " rows";
    if (!why.empty())
    {
        qimage_close(m);
        return why;
    }
    *out = m;
    return "";
}

//------------------------------------------------------------
//Func : qimage_forward
//  in: m; latents; gh, gw; text; n_text; t; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string qimage_forward(qimage_model * m, const float * latents, uint32_t gh, uint32_t gw, const float * text, uint32_t n_text, float t, float * out)
{
    const uint32_t n_img = gh * gw, L = n_text + n_img;
    if (!m || !latents || !text || !out || !n_img || !n_text || n_text > k_text_max || L > m->max_l || gh > 4096 || gw > 4096)
        return "arguments (rows, text rows)";
    if (cudaSetDevice(m->device) != cudaSuccess)
        return "device";
    // the self-attention plan of exactly this call's rows (a plan run with fewer rows than it was made for is not safe)
    if (m->sp_l != L)
    {
        qml_attention_sdpa_destroy(m->sp);
        m->sp = nullptr, m->sp_l = 0;
        qml_attention_sdpa_params_t sp{};
        sp.hq = sp.hkv = k_heads, sp.d = k_hd, sp.max_q = L, sp.max_kv = L, sp.kv_row = k_dim, sp.kv_head = k_hd;
        sp.scale = 1.f / std::sqrt(QML_CAST(float, k_hd)), sp.full = 1;
        if (qml_attention_sdpa_create(&sp, &m->sp) != QML_TENSOR_OK)
            return "self-attention plan";
        m->sp_l = L;
    }
    std::string why = rope(m, n_text, gh, gw);
    if (why.empty() && memcmp(&m->tab_t, &t, 4))
        why = tables(m, t);
    if (!why.empty())
        return why;
    // text rows: RMSNorm, txt_in; image rows: img_in
    if (cudaMemcpyAsync(m->io, text, QML_CAST(size_t, n_text) * k_txt * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "text rows";
    bf16 * tb = QML_PTR_CAST(bf16 *, m->q);                  // [n_text][3584] bf16 (the q buffer is free here)
    to_bf16_k<<<grid_of(QML_CAST(uint64_t, n_text) * k_txt), 256, 0, m->st>>>(m->io, QML_CAST(uint64_t, n_text) * k_txt, tb);
    norm_k<true><<<n_text, 256, 0, m->st>>>(tb, m->txt_norm, nullptr, 0, 0, 0, 0, k_txt, m->xb);
    if (!gemm(m, m->txt_in, m->xb, n_text, k_text_max, m->acc))
        return "text projection";
    bias_k<false><<<grid_of(QML_CAST(uint64_t, n_text) * k_dim), 256, 0, m->st>>>(m->acc, m->txt_in.b, k_dim, n_text, m->h, false);
    if (cudaMemcpyAsync(m->io, latents, QML_CAST(size_t, n_img) * k_in * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "image rows";
    to_bf16_k<<<grid_of(QML_CAST(uint64_t, n_img) * k_in), 256, 0, m->st>>>(m->io, QML_CAST(uint64_t, n_img) * k_in, m->xb);
    for (uint32_t c0 = 0; c0 < n_img; c0 += k_chunk)
    {
        const uint32_t c = std::min(k_chunk, n_img - c0);
        if (!gemm(m, m->img_in, m->xb + QML_CAST(size_t, c0) * k_in, c, k_chunk, m->acc))
            return "image projection";
        bias_k<false><<<grid_of(QML_CAST(uint64_t, c) * k_dim), 256, 0, m->st>>>(m->acc, m->img_in.b, k_dim, c, m->h + QML_CAST(size_t, n_text + c0) * k_dim, false);
    }
    for (uint32_t i = 0; i < k_layers && why.empty(); i++)
        why = block(m, m->blk[i], m->tab + QML_CAST(size_t, i) * 2 * k_mod, n_text, L);
    if (!why.empty())
        return why;
    // norm_out (LayerNorm, then (1 + scale) and shift from the time embedding: scale first) and the output projection
    norm_k<false><<<n_img, 256, 0, m->st>>>(m->h + QML_CAST(size_t, n_text) * k_dim, nullptr, m->ntab, 0, 0, k_dim, 0, k_dim, m->xb);
    for (uint32_t c0 = 0; c0 < n_img; c0 += k_chunk)
    {
        const uint32_t c = std::min(k_chunk, n_img - c0);
        if (!gemm(m, m->pout, m->xb + QML_CAST(size_t, c0) * k_dim, c, k_chunk, m->acc))
            return "output projection";
        bias_k<true><<<grid_of(QML_CAST(uint64_t, c) * k_in), 256, 0, m->st>>>(m->acc, m->pout.b, k_in, c, m->io + QML_CAST(size_t, c0) * k_in, false);
    }
    if (cudaMemcpyAsync(out, m->io, QML_CAST(size_t, n_img) * k_in * 4, cudaMemcpyDeviceToHost, m->st) != cudaSuccess ||
        cudaStreamSynchronize(m->st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
        return "kernels";
    return "";
}
