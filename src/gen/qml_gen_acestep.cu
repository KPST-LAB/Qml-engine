// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_acestep.cu — ACE-Step 1.5's music diffusion transformer on one device (qml_gen_acestep.h). A call has few
// rows (12.5 a second of music): the attention is one kernel for the three uses (a window, all rows, the condition rows) with
// the reference's roundings (scores, probabilities and sums rounded to bf16).
#include "gen/qml_gen_acestep.h"

#include "model/hf/qml_st_model.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "qml/qml_model.h"
#include "tensor/qml_tensor.h"
#include "qml/qml_platform.h"

#include <cuda_bf16.h>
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
// ACE-Step 1.5 (config.json)
constexpr uint32_t k_dim = 2048, k_heads = 16, k_kv = 8, k_hd = 128, k_layers = 24, k_ffn = 6144, k_lat = 64, k_ctx = 128, k_patch = 2, k_freq = 256;
constexpr uint32_t k_in = (k_lat + k_ctx) * k_patch;   // 384: a patch's inputs
constexpr uint32_t k_window = 128;                     // rows on each side a sliding layer sees
constexpr uint32_t k_enc_max = 2048;                   // condition rows of a call at most
constexpr double   k_theta = 1000000.0;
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
//Func : block_sum / block_max
//  in: v — this thread's part; sh — 32 floats of shared memory
// out: the block's sum / maximum (every thread)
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

__device__ float block_max(float v, float * sh)
{
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = sh[0];
    for (uint32_t w = 1; w < (blockDim.x + 31) / 32; w++)
        s = fmaxf(s, sh[w]);
    return s;
}

//------------------------------------------------------------
//Func : to_bf16_k
//  in: x [n] fp32; n; y [n] (out)
// out: none
//------------------------------------------------------------
__global__ void to_bf16_k(const float * x, uint64_t n, bf16 * y)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        y[i] = __float2bfloat16_rn(x[i]);
}

//------------------------------------------------------------
//Func : lin_k
//a bf16 linear's output from its fp32 sums: y = bf16(acc + b) (b NULL: bf16(acc))
//  in: acc [rows][n]; b (bf16 [n], or NULL); n; rows; y
// out: none
//------------------------------------------------------------
__global__ void lin_k(const float * acc, const bf16 * b, uint32_t n, uint64_t rows, bf16 * y)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        y[i] = __float2bfloat16_rn(acc[i] + (b ? __bfloat162float(b[i % n]) : 0.f));
}

//------------------------------------------------------------
//Func : tab_k
//a call's modulation: proj = bf16(bf16(acc_t + b_t) + bf16(acc_r + b_r)) [6 dim] (the two time embedders' projections), then
//per layer tab[l] = bf16(table_l + proj); the output norm's: ntab = bf16(table + temb) [2 dim]
//  in: acc_t, acc_r [6 dim]; b_t, b_r (bf16); sst — [layers][6 dim] (bf16); tab (out); nsst [2 dim]; temb [dim] (bf16); ntab (out)
// out: none
//------------------------------------------------------------
__global__ void tab_k(const float * acc_t, const float * acc_r, const bf16 * b_t, const bf16 * b_r, const bf16 * sst, bf16 * tab, const bf16 * nsst,
                      const bf16 * temb, bf16 * ntab)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 6 * k_dim)
    {
        const float p = rb(rb(acc_t[i] + __bfloat162float(b_t[i])) + rb(acc_r[i] + __bfloat162float(b_r[i])));
        for (uint32_t l = 0; l < k_layers; l++)
            tab[QML_CAST(size_t, l) * 6 * k_dim + i] = __float2bfloat16_rn(__bfloat162float(sst[QML_CAST(size_t, l) * 6 * k_dim + i]) + p);
    }
    if (i < 2 * k_dim)
        ntab[i] = __float2bfloat16_rn(__bfloat162float(nsst[i]) + __bfloat162float(temb[i % k_dim]));
}

//------------------------------------------------------------
//Func : norm_k
//one row a block: n = bf16(w bf16(x rsqrt(mean(x^2) + eps))) (Qwen3's RMS norm), then with a table y = bf16(bf16(n bf16(1 +
//scale)) + shift), else y = n
//  in: x [rows][dim] (bf16); w (bf16 [dim]); shift, scale (bf16 [dim], or NULL); y; dim
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) norm_k(const bf16 * x, const bf16 * w, const bf16 * shift, const bf16 * scale, bf16 * y, uint32_t dim)
{
    __shared__ float sh[32];
    const bf16 * xr = x + QML_CAST(uint64_t, blockIdx.x) * dim;
    bf16 * yr = y + QML_CAST(uint64_t, blockIdx.x) * dim;
    float ss = 0.f;
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x)
    {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float r = rsqrtf(block_sum(ss, sh) / QML_CAST(float, dim) + k_eps);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x)
    {
        float n = rb(__bfloat162float(w[c]) * rb(__bfloat162float(xr[c]) * r));
        if (shift)
            n = rb(rb(n * rb(1.f + __bfloat162float(scale[c]))) + __bfloat162float(shift[c]));
        yr[c] = __float2bfloat16_rn(n);
    }
}

//------------------------------------------------------------
//Func : heads_k
//one row a block, 128 threads (a head's channel each): heads of a projection's output, y = bf16(w bf16(x rsqrt(mean_head(x^2) +
//eps))) with x = bf16(acc) (the head's RMS norm; w NULL: y = x), then with cs the rotary embedding in rotate-half form (y cos +
//rot(y) sin, cos / sin, each product and the sum rounded to bf16)
//  in: acc [rows][stride] fp32 — the heads at column off; off; heads; w (bf16 [128], or NULL); cs — [rows][2][64] cos, sin (or
//      NULL); out [rows][heads][128] (bf16)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_hd) heads_k(const float * acc, uint32_t stride, uint32_t off, uint32_t heads, const bf16 * w, const float * cs, bf16 * out)
{
    __shared__ float sh[32], xs[k_hd];
    const uint32_t d = threadIdx.x, half = k_hd / 2;
    const uint64_t r = blockIdx.x;
    const float * a = acc + r * stride + off;
    const float c = cs ? rb(cs[r * k_hd + d % half]) : 1.f, s = cs ? rb(cs[r * k_hd + half + d % half]) : 0.f;
    for (uint32_t hh = 0; hh < heads; hh++)
    {
        const float x = rb(a[hh * k_hd + d]);
        float y = x;
        if (w)
        {
            const float rr = rsqrtf(block_sum(x * x, sh) / QML_CAST(float, k_hd) + k_eps);
            y = rb(__bfloat162float(w[d]) * rb(x * rr));
        }
        if (cs)
        {
            __syncthreads();
            xs[d] = y;
            __syncthreads();
            const float rot = d < half ? -xs[d + half] : xs[d - half];
            y = rb(rb(y * c) + rb(rot * s));
        }
        out[(r * heads + hh) * k_hd + d] = __float2bfloat16_rn(y);
    }
}

//------------------------------------------------------------
//Func : attn_k
//one (query row, head) a block, 128 threads: the scores bf16(scale q . k) of the row's keys (all n_k, or with a window the
//rows within it on both sides), their softmax rounded to bf16, the sum of the values rounded to bf16. Heads share the KV head
//head / (heads / kv)
//  in: q [n_q][16][128]; k, v [n_k][8][128] (bf16); n_q, n_k; window (0: every key); out [n_q][16][128] (bf16); causal — the keys
//      up to the row itself (the text encoder)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_hd) attn_k(const bf16 * q, const bf16 * k, const bf16 * v, uint32_t n_k, uint32_t window, bf16 * out, bool causal)
{
    extern __shared__ float dsh[];                           // the row's query [128], then its scores [keys]
    __shared__ float sh[32];
    float * qs = dsh, * sc = dsh + k_hd;
    const uint32_t d = threadIdx.x, row = blockIdx.x, head = blockIdx.y, kvh = head / (k_heads / k_kv);
    const uint32_t j0 = window && row > window ? row - window : 0, j1 = causal ? row + 1 : window ? min(n_k, row + window + 1) : n_k, nk = j1 - j0;
    qs[d] = __bfloat162float(q[(QML_CAST(uint64_t, row) * k_heads + head) * k_hd + d]);
    __syncthreads();
    const float scale = rsqrtf(QML_CAST(float, k_hd));
    float mx = -3.4e38f;
    for (uint32_t j = d; j < nk; j += k_hd)
    {
        const bf16 * kr = k + (QML_CAST(uint64_t, j0 + j) * k_kv + kvh) * k_hd;
        float s = 0.f;
        for (uint32_t c = 0; c < k_hd; c++)
            s = fmaf(qs[c], __bfloat162float(kr[c]), s);
        s = rb(s * scale);
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (uint32_t j = d; j < nk; j += k_hd)
    {
        const float p = expf(sc[j] - mx);
        sc[j] = p;
        sum += p;
    }
    sum = block_sum(sum, sh);
    for (uint32_t j = d; j < nk; j += k_hd)
        sc[j] = rb(sc[j] / sum);
    __syncthreads();
    float o = 0.f;
    for (uint32_t j = 0; j < nk; j++)
        o = fmaf(sc[j], __bfloat162float(v[(QML_CAST(uint64_t, j0 + j) * k_kv + kvh) * k_hd + d]), o);
    out[(QML_CAST(uint64_t, row) * k_heads + head) * k_hd + d] = __float2bfloat16_rn(o);
}

//------------------------------------------------------------
//Func : res_k
//h = bf16(h + g) with g = bf16(bf16(acc) gate) (gate NULL: g = bf16(acc)): a linear without bias and its residual
//  in: h [rows][dim] (in / out); acc [rows][dim]; gate (bf16 [dim], or NULL); rows; dim
// out: none
//------------------------------------------------------------
__global__ void res_k(bf16 * h, const float * acc, const bf16 * gate, uint64_t rows, uint32_t dim)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * dim; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float g = rb(acc[i]);
        if (gate)
            g = rb(g * __bfloat162float(gate[i % dim]));
        h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + g);
    }
}

//------------------------------------------------------------
//Func : swiglu_k
//y = bf16(bf16(silu(bf16(gate))) bf16(up))
//  in: acc [rows][2 ffn] (gate | up fp32 sums); rows; y [rows][ffn]; ffn
// out: none
//------------------------------------------------------------
__global__ void swiglu_k(const float * acc, uint64_t rows, bf16 * y, uint32_t ffn)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * ffn; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / ffn, c = i % ffn;
        const float g = rb(acc[r * 2 * ffn + c]), u = rb(acc[r * 2 * ffn + ffn + c]);
        y[i] = __float2bfloat16_rn(rb(g / (1.f + expf(-g))) * u);
    }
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
//Type : layer_t — one layer's device weights (bf16)
//------------------------------------------------------------
struct layer_t
{
    bf16 * sa_qkv = nullptr, * sa_o = nullptr, * sa_qn = nullptr, * sa_kn = nullptr;   // self-attention: Q | K | V [4096][2048], O, head norms
    bf16 * ca_q = nullptr, * ca_kv = nullptr, * ca_o = nullptr, * ca_qn = nullptr, * ca_kn = nullptr;   // cross-attention: Q, K | V [2048][2048], O
    bf16 * gu = nullptr, * dn = nullptr;                                               // gate | up [12288][2048], down [2048][6144]
    bf16 * n1 = nullptr, * n2 = nullptr, * n3 = nullptr;                               // the three norms
};

//------------------------------------------------------------
//Type : enc_layer_t — one Qwen3 layer of the condition side (the text encoder, the lyric and the timbre encoder): RMS norms, Q | K |
//V [4096][dim] with head norms, O [dim][2048], gate | up [2 ffn][dim], down [dim][ffn]; no modulation
//------------------------------------------------------------
struct enc_layer_t
{
    bf16 * qkv = nullptr, * o = nullptr, * qn = nullptr, * kn = nullptr, * gu = nullptr, * dn = nullptr, * n1 = nullptr, * n2 = nullptr;
};
constexpr uint32_t k_te_layers = 28, k_te_dim = 1024, k_te_ffn = 3072, k_te_vocab = 151669, k_ly_layers = 8, k_tb_layers = 4, k_tb_frames = 750;
constexpr uint32_t k_text_max = 256, k_lyric_max = k_enc_max - k_text_max - 1, k_silence = 15000;
constexpr int32_t  k_eot = 151643;                       // <|endoftext|>
} // namespace

//------------------------------------------------------------
//Type : acestep_model
//------------------------------------------------------------
struct acestep_model
{
    int          device = 0;
    uint32_t     max_l = 0;            // rows (patches) of a call at most
    cudaStream_t st = nullptr;
    uint8_t *    dev = nullptr;
    layer_t      L[k_layers];
    bf16 *       sst = nullptr, * nsst = nullptr;            // every layer's table [layers][6 dim]; the output norm's [2 dim]
    bf16 *       pin_w = nullptr, * pin_b = nullptr, * ce_w = nullptr, * ce_b = nullptr, * nout = nullptr;
    bf16 *       pout_w = nullptr, * tp_w[2] = {}, * tp_b[2] = {};   // proj_out as [128][2048]; the time embedders' projections
    std::vector<float> pout_b;                               // [64]
    std::vector<float> t1w[2], t1b[2], t2w[2], t2b[2];       // the two time embedders' linears on the host (bf16 values)
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans;
    // a call's buffers
    bf16 *  h = nullptr, * xn = nullptr, * e = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr, * mid = nullptr, * tab = nullptr,
         * ntab = nullptr, * temb = nullptr, * ts = nullptr;
    float * acc = nullptr, * acc2 = nullptr, * cs = nullptr, * io = nullptr;
    float   tab_t[2] = { -1.f, -1.f };
    uint32_t cs_rows = 0, cap = 0;     // cap: rows the row buffers hold (the decoder's or the condition side's most)
    // the condition side (acestep_open with a text encoder folder)
    uint8_t *         tdev = nullptr;  // the text encoder's weights
    enc_layer_t       te[k_te_layers], ly[k_ly_layers], tb[k_tb_layers];
    bf16 *            te_norm = nullptr, * ly_w = nullptr, * ly_b = nullptr, * ly_norm = nullptr, * tb_w = nullptr, * tb_b = nullptr, * tb_norm = nullptr,
         *            tproj = nullptr, * w = nullptr;       // w: the condition side's residual [cap][2048]
    qml_st_entry_t    te_emb;          // embed_tokens [151669][1024] (rows read per call)
    qml_tokenizer_t * tok = nullptr;
    std::vector<float> null_emb, silence, timbre;           // [2048]; [15000][64]; the timbre row of the silence (made once)
};

namespace
{
//------------------------------------------------------------
//Func : read_raw
//  in: e; dst
// out: true when the tensor's bytes were read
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
//Type : loader_t — the device arena's layout pass and its fill
//------------------------------------------------------------
struct loader_t
{
    const std::map<std::string, qml_st_entry_t> * ix = nullptr;
    bool        dry = true;
    size_t      at = 0;
    uint8_t *   dev = nullptr;
    std::vector<uint8_t> stage;
    std::string why;

    //------------------------------------------------------------
    //Func : take
    //the next place (256-byte aligned) of the named bf16 tensors, stacked, of values in all
    //  in: names; values
    // out: the place's device pointer (dry: NULL)
    //------------------------------------------------------------
    bf16 * take(const std::vector<std::string> & names, size_t values)
    {
        const size_t o = at;
        at += (values * 2 + 255) / 256 * 256;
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
            if (!dry && why.empty())
            {
                stage.resize(it->second.bytes);
                if (!read_raw(it->second, stage.data()) || cudaMemcpy(dev + o + sum, stage.data(), it->second.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                    why = nm + " (read)";
            }
            sum += it->second.bytes;
        }
        if (sum != values * 2 && why.empty())
            why = names[0] + " (size " + std::to_string(sum / 2) + " values, expected " + std::to_string(values) + ")";
        return dry ? nullptr : QML_PTR_CAST(bf16 *, dev + o);
    }
};

//------------------------------------------------------------
//Func : lay_enc
//one condition-side layer's weights
//  in: L; p — the layer's name prefix; dim, ffn; x (out)
// out: none (L.why on a failure)
//------------------------------------------------------------
void lay_enc(loader_t & L, const std::string & p, uint32_t dim, uint32_t ffn, enc_layer_t & x)
{
    const size_t D = dim;
    x.qkv = L.take({ p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight" }, 2ull * k_dim * D);
    x.o = L.take({ p + "self_attn.o_proj.weight" }, D * k_dim);
    x.qn = L.take({ p + "self_attn.q_norm.weight" }, k_hd);
    x.kn = L.take({ p + "self_attn.k_norm.weight" }, k_hd);
    x.gu = L.take({ p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight" }, 2ull * ffn * D);
    x.dn = L.take({ p + "mlp.down_proj.weight" }, D * ffn);
    x.n1 = L.take({ p + "input_layernorm.weight" }, D);
    x.n2 = L.take({ p + "post_attention_layernorm.weight" }, D);
}

//------------------------------------------------------------
//Func : lay_cond
//the model file's condition encoders (lyric, timbre, the text projector)
//  in: m; L
// out: none (L.why on a failure)
//------------------------------------------------------------
void lay_cond(acestep_model * m, loader_t & L)
{
    const size_t D = k_dim;
    m->tproj = L.take({ "encoder.text_projector.weight" }, D * k_te_dim);
    m->ly_w = L.take({ "encoder.lyric_encoder.embed_tokens.weight" }, D * k_te_dim);
    m->ly_b = L.take({ "encoder.lyric_encoder.embed_tokens.bias" }, D);
    m->ly_norm = L.take({ "encoder.lyric_encoder.norm.weight" }, D);
    m->tb_w = L.take({ "encoder.timbre_encoder.embed_tokens.weight" }, D * k_lat);
    m->tb_b = L.take({ "encoder.timbre_encoder.embed_tokens.bias" }, D);
    m->tb_norm = L.take({ "encoder.timbre_encoder.norm.weight" }, D);
    for (uint32_t l = 0; l < k_ly_layers && L.why.empty(); l++)
        lay_enc(L, "encoder.lyric_encoder.layers." + std::to_string(l) + ".", k_dim, k_ffn, m->ly[l]);
    for (uint32_t l = 0; l < k_tb_layers && L.why.empty(); l++)
        lay_enc(L, "encoder.timbre_encoder.layers." + std::to_string(l) + ".", k_dim, k_ffn, m->tb[l]);
}

//------------------------------------------------------------
//Func : lay_text
//the text encoder's layers and final norm (Qwen3-Embedding-0.6B's file)
//  in: m; L
// out: none (L.why on a failure)
//------------------------------------------------------------
void lay_text(acestep_model * m, loader_t & L)
{
    for (uint32_t l = 0; l < k_te_layers && L.why.empty(); l++)
        lay_enc(L, "layers." + std::to_string(l) + ".", k_te_dim, k_te_ffn, m->te[l]);
    m->te_norm = L.take({ "norm.weight" }, k_te_dim);
}

//------------------------------------------------------------
//Func : lay_all
//every device weight but proj_out (the layout pass, then the fill)
//  in: m; L
// out: none (L.why on a failure)
//------------------------------------------------------------
void lay_all(acestep_model * m, loader_t & L)
{
    const size_t D = k_dim;
    m->pin_w = L.take({ "decoder.proj_in.1.weight" }, D * k_in);
    m->pin_b = L.take({ "decoder.proj_in.1.bias" }, D);
    m->ce_w = L.take({ "decoder.condition_embedder.weight" }, D * D);
    m->ce_b = L.take({ "decoder.condition_embedder.bias" }, D);
    m->nout = L.take({ "decoder.norm_out.weight" }, D);
    m->nsst = L.take({ "decoder.scale_shift_table" }, 2 * D);
    for (int i = 0; i < 2; i++)
    {
        const std::string p = i ? "decoder.time_embed_r." : "decoder.time_embed.";
        m->tp_w[i] = L.take({ p + "time_proj.weight" }, 6 * D * D);
        m->tp_b[i] = L.take({ p + "time_proj.bias" }, 6 * D);
    }
    std::vector<std::string> tables;
    for (uint32_t l = 0; l < k_layers; l++)
        tables.push_back("decoder.layers." + std::to_string(l) + ".scale_shift_table");
    m->sst = L.take(tables, QML_CAST(size_t, k_layers) * 6 * D);
    for (uint32_t l = 0; l < k_layers && L.why.empty(); l++)
    {
        const std::string p = "decoder.layers." + std::to_string(l) + ".";
        layer_t & x = m->L[l];
        x.sa_qkv = L.take({ p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight" }, 2 * D * D);
        x.sa_o = L.take({ p + "self_attn.o_proj.weight" }, D * D);
        x.sa_qn = L.take({ p + "self_attn.q_norm.weight" }, k_hd);
        x.sa_kn = L.take({ p + "self_attn.k_norm.weight" }, k_hd);
        x.ca_q = L.take({ p + "cross_attn.q_proj.weight" }, D * D);
        x.ca_kv = L.take({ p + "cross_attn.k_proj.weight", p + "cross_attn.v_proj.weight" }, D * D);
        x.ca_o = L.take({ p + "cross_attn.o_proj.weight" }, D * D);
        x.ca_qn = L.take({ p + "cross_attn.q_norm.weight" }, k_hd);
        x.ca_kn = L.take({ p + "cross_attn.k_norm.weight" }, k_hd);
        x.gu = L.take({ p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight" }, 2ull * k_ffn * D);
        x.dn = L.take({ p + "mlp.down_proj.weight" }, D * k_ffn);
        x.n1 = L.take({ p + "self_attn_norm.weight" }, D);
        x.n2 = L.take({ p + "cross_attn_norm.weight" }, D);
        x.n3 = L.take({ p + "mlp_norm.weight" }, D);
    }
    if (m->tok && L.why.empty())
        lay_cond(m, L);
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
//acc[rows][n] (fp32) = x[rows][k] (bf16) W^T
//  in: m; w; n, k; x; rows (up to max_m); max_m; acc
// out: true when it ran
//------------------------------------------------------------
bool gemm(acestep_model * m, const bf16 * w, uint32_t n, uint32_t k, const bf16 * x, uint32_t rows, uint32_t max_m, float * acc)
{
    const auto key = std::make_tuple(n, k, max_m);
    auto it = m->plans.find(key);
    if (it == m->plans.end())
    {
        qml_tensor_gemm_plan_t * p = nullptr;
        if (qml_tensor_gemm_plan_create(n, k, max_m, 0, &p) != QML_TENSOR_OK)
            return false;
        qml_tensor_gemm_plan_by_rows(p);
        it = m->plans.emplace(key, p).first;
    }
    return qml_tensor_gemm_run(it->second, x, k, w, acc, n, rows, m->st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : temb_of
//one time embedder on the host with the reference's bf16 roundings (sinusoid of t x 1000, cos then sin, as bf16; Linear, SiLU,
//Linear): temb and silu(temb) as its projection takes it
//  in: m; which — 0 time_embed, 1 time_embed_r; t; temb (out) [dim]; act (out) [dim]
// out: none
//------------------------------------------------------------
void temb_of(const acestep_model * m, int which, float t, float * temb, float * act)
{
    std::vector<float> e(k_freq), h(k_dim);
    const uint32_t half = k_freq / 2;
    for (uint32_t i = 0; i < half; i++)
    {
        const float a = (t * 1000.f) * expf(-logf(10000.f) * QML_CAST(float, i) / QML_CAST(float, half));
        e[i] = rb(cosf(a)), e[half + i] = rb(sinf(a));
    }
    for (uint32_t j = 0; j < k_dim; j++)
    {
        float s = 0.f;
        for (uint32_t i = 0; i < k_freq; i++)
            s = fmaf(m->t1w[which][QML_CAST(size_t, j) * k_freq + i], e[i], s);
        s = rb(s + m->t1b[which][j]);
        h[j] = rb(s / (1.f + expf(-s)));
    }
    for (uint32_t j = 0; j < k_dim; j++)
    {
        float s = 0.f;
        for (uint32_t i = 0; i < k_dim; i++)
            s = fmaf(m->t2w[which][QML_CAST(size_t, j) * k_dim + i], h[i], s);
        temb[j] = rb(s + m->t2b[which][j]);
        act[j] = rb(temb[j] / (1.f + expf(-temb[j])));
    }
}

//------------------------------------------------------------
//Func : tables
//the layers' and the output norm's modulation of (t, t_r): temb = temb(t) + temb_r(t - t_r), the projections summed
//  in: m; t, t_r
// out: empty, or what failed
//------------------------------------------------------------
std::string tables(acestep_model * m, float t, float t_r)
{
    std::vector<float> te[2] = { std::vector<float>(k_dim), std::vector<float>(k_dim) }, act(2 * k_dim), sum(k_dim);
    temb_of(m, 0, t, te[0].data(), act.data());
    temb_of(m, 1, rb(t - t_r), te[1].data(), act.data() + k_dim);
    for (uint32_t i = 0; i < k_dim; i++)
        sum[i] = rb(te[0][i] + te[1][i]);
    if (cudaMemcpy(m->io, act.data(), 2 * k_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(m->io + 2 * k_dim, sum.data(), k_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "time embedding";
    to_bf16_k<<<grid_of(3 * k_dim), 256, 0, m->st>>>(m->io, 3 * k_dim, m->ts);
    if (!gemm(m, m->tp_w[0], 6 * k_dim, k_dim, m->ts, 1, 1, m->acc) || !gemm(m, m->tp_w[1], 6 * k_dim, k_dim, m->ts + k_dim, 1, 1, m->acc2))
        return "time projection";
    tab_k<<<grid_of(6 * k_dim), 256, 0, m->st>>>(m->acc, m->acc2, m->tp_b[0], m->tp_b[1], m->sst, m->tab, m->nsst, m->ts + 2 * k_dim, m->ntab);
    m->tab_t[0] = t, m->tab_t[1] = t_r;
    return "";
}

//------------------------------------------------------------
//Func : rope_table
//the rows' rotary cos / sin (Qwen3's: 64 frequencies of theta 1e6, the position a row's index), made once for cap rows
//  in: m
// out: empty, or what failed
//------------------------------------------------------------
std::string rope_table(acestep_model * m)
{
    if (m->cs_rows)
        return "";
    std::vector<float> cs(QML_CAST(size_t, m->cap) * k_hd);
    for (uint32_t i = 0; i < m->cap; i++)
        for (uint32_t j = 0; j < k_hd / 2; j++)
        {
            const float inv = QML_CAST(float, 1.0 / std::pow(k_theta, QML_CAST(double, 2 * j) / k_hd)), ang = QML_CAST(float, i) * inv;
            cs[QML_CAST(size_t, i) * k_hd + j] = cosf(ang), cs[QML_CAST(size_t, i) * k_hd + k_hd / 2 + j] = sinf(ang);
        }
    if (cudaMemcpy(m->cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "rotary table";
    m->cs_rows = m->cap;
    return "";
}

//------------------------------------------------------------
//Func : enc_run
//condition-side layers over h: per layer the self-attention (causal: the text encoder; else all rows, within the window on even
//layers) and the feed-forward, each with its norm before and its residual after
//  in: m; ls, n — layers; h [rows][dim] (in / out); rows; dim; ffn; causal
// out: empty, or what failed
//------------------------------------------------------------
std::string enc_run(acestep_model * m, const enc_layer_t * ls, uint32_t n, bf16 * h, uint32_t rows, uint32_t dim, uint32_t ffn, bool causal)
{
    const uint64_t nd = QML_CAST(uint64_t, rows) * dim;
    for (uint32_t l = 0; l < n; l++)
    {
        const enc_layer_t & y = ls[l];
        norm_k<<<rows, 256, 0, m->st>>>(h, y.n1, nullptr, nullptr, m->xn, dim);
        if (!gemm(m, y.qkv, 2 * k_dim, dim, m->xn, rows, m->cap, m->acc))
            return "Q | K | V GEMM";
        heads_k<<<rows, k_hd, 0, m->st>>>(m->acc, 2 * k_dim, 0, k_heads, y.qn, m->cs, m->q);
        heads_k<<<rows, k_hd, 0, m->st>>>(m->acc, 2 * k_dim, k_dim, k_kv, y.kn, m->cs, m->k);
        heads_k<<<rows, k_hd, 0, m->st>>>(m->acc, 2 * k_dim, k_dim + k_dim / 2, k_kv, nullptr, nullptr, m->v);
        attn_k<<<dim3(rows, k_heads), k_hd, (k_hd + rows) * 4, m->st>>>(m->q, m->k, m->v, rows, !causal && l % 2 == 0 ? k_window : 0, m->o, causal);
        if (!gemm(m, y.o, dim, k_dim, m->o, rows, m->cap, m->acc))
            return "O GEMM";
        res_k<<<grid_of(nd), 256, 0, m->st>>>(h, m->acc, nullptr, rows, dim);
        norm_k<<<rows, 256, 0, m->st>>>(h, y.n2, nullptr, nullptr, m->xn, dim);
        if (!gemm(m, y.gu, 2 * ffn, dim, m->xn, rows, m->cap, m->acc))
            return "gate | up GEMM";
        swiglu_k<<<grid_of(QML_CAST(uint64_t, rows) * ffn), 256, 0, m->st>>>(m->acc, rows, m->mid, ffn);
        if (!gemm(m, y.dn, dim, ffn, m->mid, rows, m->cap, m->acc))
            return "down GEMM";
        res_k<<<grid_of(nd), 256, 0, m->st>>>(h, m->acc, nullptr, rows, dim);
    }
    return "";
}

//------------------------------------------------------------
//Func : rows_out
//bf16 rows on the device to the host as fp32
//  in: m; src; n — values; dst
// out: true when copied
//------------------------------------------------------------
bool rows_out(acestep_model * m, const bf16 * src, size_t n, float * dst)
{
    std::vector<uint16_t> raw(n);
    if (cudaMemcpyAsync(raw.data(), src, n * 2, cudaMemcpyDeviceToHost, m->st) != cudaSuccess || cudaStreamSynchronize(m->st) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess)
        return false;
    for (size_t i = 0; i < n; i++)
    {
        const uint32_t u = QML_CAST(uint32_t, raw[i]) << 16;
        memcpy(dst + i, &u, 4);
    }
    return true;
}

//------------------------------------------------------------
//Func : embed_rows
//the text encoder's embedding rows of ids, as stored (bf16), onto the device
//  in: m; ids; dst [n][1024]
// out: true when read
//------------------------------------------------------------
bool embed_rows(acestep_model * m, const std::vector<int32_t> & ids, bf16 * dst)
{
    std::vector<uint16_t> rows(ids.size() * k_te_dim);
    const int fd = open(m->te_emb.file.c_str(), O_RDONLY);
    bool ok = fd >= 0;
    for (size_t i = 0; i < ids.size() && ok; i++)
        ok = ids[i] >= 0 && QML_CAST(uint32_t, ids[i]) < k_te_vocab &&
             pread(fd, rows.data() + i * k_te_dim, 2ull * k_te_dim, QML_CAST(off_t, m->te_emb.off + 2ull * k_te_dim * QML_CAST(uint64_t, ids[i]))) ==
                 QML_CAST(ssize_t, 2ull * k_te_dim);
    if (fd >= 0)
        close(fd);
    return ok && cudaMemcpy(dst, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
}

//------------------------------------------------------------
//Func : tokens
//  in: m; text; out (in / out) — appended
// out: false when it does not tokenize
//------------------------------------------------------------
bool tokens(acestep_model * m, const std::string & text, std::vector<int32_t> & out)
{
    std::vector<int32_t> t(text.size() + 16);
    const int32_t n = qml_tokenize(m->tok, text.data(), text.size(), QML_SRC_USER, 0, t.data(), QML_CAST(int32_t, t.size()));
    if (n < 0)
        return false;
    out.insert(out.end(), t.begin(), t.begin() + n);
    return true;
}

//------------------------------------------------------------
//Func : silence_read
//the model folder's silence_latent.pt (a torch zip file: its one stored tensor, fp32 [1][64][15000]) as [15000][64]
//  in: path; out (out)
// out: true when found and read
//------------------------------------------------------------
bool silence_read(const std::string & path, std::vector<float> & out)
{
    FILE * f = fopen(path.c_str(), "rb");
    if (!f)
        return false;
    std::vector<uint8_t> b;
    uint8_t buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;)
        b.insert(b.end(), buf, buf + n);
    fclose(f);
    const size_t want = QML_CAST(size_t, k_silence) * k_lat * 4;
    // local file headers: signature, ..., method at 8, compressed size at 18, name length at 26, extra length at 28
    for (size_t i = 0; i + 30 < b.size(); i++)
    {
        if (b[i] != 'P' || b[i + 1] != 'K' || b[i + 2] != 3 || b[i + 3] != 4)
            continue;
        const uint32_t method = b[i + 8] | (b[i + 9] << 8), nl = b[i + 26] | (b[i + 27] << 8), xl = b[i + 28] | (b[i + 29] << 8);
        const size_t data = i + 30 + nl + xl;
        const std::string name(QML_PTR_CAST(const char *, b.data() + i + 30), std::min<size_t>(nl, b.size() - i - 30));
        if (method == 0 && name.size() >= 7 && name.compare(name.size() - 7, 7, "/data/0") == 0 && data + want <= b.size())
        {
            std::vector<float> raw(QML_CAST(size_t, k_silence) * k_lat);
            memcpy(raw.data(), b.data() + data, want);
            out.resize(raw.size());
            for (uint32_t c = 0; c < k_lat; c++)
                for (uint32_t t = 0; t < k_silence; t++)
                    out[QML_CAST(size_t, t) * k_lat + c] = raw[QML_CAST(size_t, c) * k_silence + t];
            return true;
        }
    }
    return false;
}
} // namespace

//------------------------------------------------------------
//Func : acestep_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
void acestep_close(acestep_model * m)
{
    if (!m)
        return;
    cudaSetDevice(m->device);
    if (m->st)
        cudaStreamSynchronize(m->st);
    for (auto & p : m->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    for (void * p : { QML_PTR_CAST(void *, m->dev), QML_PTR_CAST(void *, m->pout_w), QML_PTR_CAST(void *, m->h), QML_PTR_CAST(void *, m->xn),
                      QML_PTR_CAST(void *, m->e), QML_PTR_CAST(void *, m->q), QML_PTR_CAST(void *, m->k), QML_PTR_CAST(void *, m->v),
                      QML_PTR_CAST(void *, m->o), QML_PTR_CAST(void *, m->mid), QML_PTR_CAST(void *, m->tab), QML_PTR_CAST(void *, m->ntab),
                      QML_PTR_CAST(void *, m->temb), QML_PTR_CAST(void *, m->ts), QML_PTR_CAST(void *, m->acc), QML_PTR_CAST(void *, m->acc2),
                      QML_PTR_CAST(void *, m->cs), QML_PTR_CAST(void *, m->io) })
        if (p)
            cudaFree(p);
    if (m->tdev)
        cudaFree(m->tdev);
    if (m->w)
        cudaFree(m->w);
    qml_tokenizer_destroy(m->tok);
    if (m->st)
        cudaStreamDestroy(m->st);
    delete m;
}

//------------------------------------------------------------
//Func : acestep_open
//  in: dir; text_dir; device; max_frames; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string acestep_open(const std::string & dir, const std::string & text_dir, int device, uint32_t max_frames, acestep_model ** out)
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
    if (cfg.find("\"AceStepConditionGenerationModel\"") == std::string::npos)
        return dir + ": not a model of a known kind (AceStepConditionGenerationModel)";
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    if (!max_frames)
        return "frames";
    acestep_model * m = new acestep_model();
    m->device = device, m->max_l = (max_frames + k_patch - 1) / k_patch;
    std::string why;
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "device stream";
    // the condition side: the text encoder's tokenizer and weights, the model file's encoders, the null condition, the silence
    std::map<std::string, qml_st_entry_t> ix2;
    if (why.empty() && !text_dir.empty())
    {
        qml_model_params_t mp;
        memset(&mp, 0, sizeof mp);
        mp.vocab_only = 1;
        qml_model_base_t * tm = nullptr;
        if (qml_model_open(text_dir.c_str(), &mp, &tm) != QML_OK || qml_tokenizer_create(tm, &m->tok) != QML_OK)
            why = text_dir + ": tokenizer";
        qml_model_close(tm);
        if (why.empty() && !qml_st_index(text_dir, ix2))
            why = text_dir + ": safetensors index";
        auto it = ix2.find("embed_tokens.weight");
        if (why.empty() && (it == ix2.end() || it->second.dtype != "BF16" || it->second.bytes != 2ull * k_te_vocab * k_te_dim))
            why = "embed_tokens.weight (bf16 [151669][1024])";
        if (why.empty())
            m->te_emb = it->second;
        loader_t T;
        T.ix = &ix2;
        if (why.empty())
        {
            lay_text(m, T);
            why = T.why;
        }
        if (why.empty() && cudaMalloc(&m->tdev, T.at) != cudaSuccess)
            why = "text encoder weights (" + std::to_string(T.at >> 20) + " MiB)";
        if (why.empty())
        {
            T.dry = false, T.at = 0, T.dev = m->tdev;
            lay_text(m, T);
            why = T.why;
        }
        if (why.empty())
            why = host_bf16(ix, "null_condition_emb", k_dim, m->null_emb);
        if (why.empty() && !silence_read(dir + "/silence_latent.pt", m->silence))
            why = dir + "/silence_latent.pt";
    }
    loader_t L;
    L.ix = &ix;
    if (why.empty())
    {
        lay_all(m, L);
        why = L.why;
    }
    if (why.empty() && cudaMalloc(&m->dev, L.at) != cudaSuccess)
        why = "device weights (" + std::to_string(L.at >> 20) + " MiB)";
    if (why.empty())
    {
        L.dry = false, L.at = 0, L.dev = m->dev;
        lay_all(m, L);
        why = L.why;
    }
    for (int i = 0; i < 2 && why.empty(); i++)
    {
        const std::string p = i ? "decoder.time_embed_r." : "decoder.time_embed.";
        why = host_bf16(ix, p + "linear_1.weight", QML_CAST(size_t, k_dim) * k_freq, m->t1w[i]);
        if (why.empty())
            why = host_bf16(ix, p + "linear_1.bias", k_dim, m->t1b[i]);
        if (why.empty())
            why = host_bf16(ix, p + "linear_2.weight", QML_CAST(size_t, k_dim) * k_dim, m->t2w[i]);
        if (why.empty())
            why = host_bf16(ix, p + "linear_2.bias", k_dim, m->t2b[i]);
    }
    // proj_out (a transposed convolution of kernel 2, stride 2: weight [2048][64][2]) as a linear [64 x 2][2048]
    std::vector<float> pw;
    if (why.empty())
        why = host_bf16(ix, "decoder.proj_out.1.weight", QML_CAST(size_t, k_dim) * k_lat * k_patch, pw);
    if (why.empty())
        why = host_bf16(ix, "decoder.proj_out.1.bias", k_lat, m->pout_b);
    if (why.empty())
    {
        std::vector<uint16_t> tw(QML_CAST(size_t, k_lat) * k_patch * k_dim);
        for (uint32_t i = 0; i < k_dim; i++)
            for (uint32_t c = 0; c < k_lat * k_patch; c++)
            {
                uint32_t u;
                memcpy(&u, &pw[QML_CAST(size_t, i) * k_lat * k_patch + c], 4);
                tw[QML_CAST(size_t, c) * k_dim + i] = QML_CAST(uint16_t, u >> 16);
            }
        if (cudaMalloc(&m->pout_w, tw.size() * 2) != cudaSuccess || cudaMemcpy(m->pout_w, tw.data(), tw.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            why = "proj_out";
    }
    const size_t R = std::max<size_t>(m->max_l, k_enc_max), D = k_dim, E = k_enc_max;
    m->cap = QML_CAST(uint32_t, R);
    if (why.empty() &&
        (cudaMalloc(&m->h, R * D * 2) != cudaSuccess || cudaMalloc(&m->xn, std::max(R, E) * D * 2) != cudaSuccess || cudaMalloc(&m->e, E * D * 2) != cudaSuccess ||
         cudaMalloc(&m->q, R * D * 2) != cudaSuccess || cudaMalloc(&m->k, std::max(R, E) * (D / 2) * 2) != cudaSuccess ||
         cudaMalloc(&m->v, std::max(R, E) * (D / 2) * 2) != cudaSuccess || cudaMalloc(&m->o, R * D * 2) != cudaSuccess ||
         cudaMalloc(&m->mid, R * k_ffn * 2) != cudaSuccess || cudaMalloc(&m->tab, QML_CAST(size_t, k_layers) * 6 * D * 2) != cudaSuccess ||
         cudaMalloc(&m->ntab, 2 * D * 2) != cudaSuccess || cudaMalloc(&m->temb, D * 2) != cudaSuccess || cudaMalloc(&m->ts, 3 * D * 2) != cudaSuccess ||
         cudaMalloc(&m->acc, std::max(R, E) * 2 * k_ffn * 4) != cudaSuccess || cudaMalloc(&m->acc2, 6 * D * 4) != cudaSuccess ||
         cudaMalloc(&m->cs, R * k_hd * 4) != cudaSuccess || cudaMalloc(&m->w, R * D * 2) != cudaSuccess || cudaMalloc(&m->io, std::max<size_t>(std::max(R * k_in, E * D), 3 * D) * 4) != cudaSuccess))
        why = "pass buffers for " + std::to_string(R) + " rows";
    if (!why.empty())
    {
        acestep_close(m);
        return why;
    }
    *out = m;
    return "";
}

//------------------------------------------------------------
//Func : acestep_forward
//  in: m; x; ctx; frames; enc; n_enc; t, t_r; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string acestep_forward(acestep_model * m, const float * x, const float * ctx, uint32_t frames, const float * enc, uint32_t n_enc, float t, float t_r,
                            float * out)
{
    const uint32_t L = (frames + k_patch - 1) / k_patch, D = k_dim;
    if (!m || !x || !ctx || !enc || !out || !frames || L > m->max_l || !n_enc || n_enc > k_enc_max || L > 11000)
        return "arguments (frames, condition rows)";
    if (cudaSetDevice(m->device) != cudaSuccess)
        return "device";
    if (m->tab_t[0] != t || m->tab_t[1] != t_r)
    {
        const std::string why = tables(m, t, t_r);
        if (!why.empty())
            return why;
    }
    {
        const std::string why = rope_table(m);
        if (!why.empty())
            return why;
    }
    // patches: [context 128 | latent 64] of two frames, channel then frame (the convolution's weight order); a last odd frame
    // padded with zeros
    std::vector<float> in(QML_CAST(size_t, L) * k_in, 0.f);
    for (uint32_t f = 0; f < frames; f++)
        for (uint32_t c = 0; c < k_ctx + k_lat; c++)
            in[QML_CAST(size_t, f / k_patch) * k_in + c * k_patch + f % k_patch] =
                c < k_ctx ? ctx[QML_CAST(size_t, f) * k_ctx + c] : x[QML_CAST(size_t, f) * k_lat + c - k_ctx];
    if (cudaMemcpyAsync(m->io, in.data(), in.size() * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "patches";
    to_bf16_k<<<grid_of(in.size()), 256, 0, m->st>>>(m->io, in.size(), m->mid);
    if (!gemm(m, m->pin_w, D, k_in, m->mid, L, m->max_l, m->acc))
        return "input projection";
    lin_k<<<grid_of(QML_CAST(uint64_t, L) * D), 256, 0, m->st>>>(m->acc, m->pin_b, D, L, m->h);
    if (cudaStreamSynchronize(m->st) != cudaSuccess || cudaMemcpyAsync(m->io, enc, QML_CAST(size_t, n_enc) * D * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "condition rows";
    to_bf16_k<<<grid_of(QML_CAST(uint64_t, n_enc) * D), 256, 0, m->st>>>(m->io, QML_CAST(uint64_t, n_enc) * D, m->xn);
    if (!gemm(m, m->ce_w, D, D, m->xn, n_enc, k_enc_max, m->acc))
        return "condition projection";
    lin_k<<<grid_of(QML_CAST(uint64_t, n_enc) * D), 256, 0, m->st>>>(m->acc, m->ce_b, D, n_enc, m->e);
    const size_t sm_self = (k_hd + L) * 4, sm_cross = (k_hd + n_enc) * 4;
    for (uint32_t l = 0; l < k_layers; l++)
    {
        const layer_t & y = m->L[l];
        const bf16 * tb = m->tab + QML_CAST(size_t, l) * 6 * D;   // shift, scale, gate of the self-attention; of the feed-forward
        // self-attention (even layers within the window)
        norm_k<<<L, 256, 0, m->st>>>(m->h, y.n1, tb, tb + D, m->xn, D);
        if (!gemm(m, y.sa_qkv, 2 * D, D, m->xn, L, m->max_l, m->acc))
            return "Q | K | V GEMM";
        heads_k<<<L, k_hd, 0, m->st>>>(m->acc, 2 * D, 0, k_heads, y.sa_qn, m->cs, m->q);
        heads_k<<<L, k_hd, 0, m->st>>>(m->acc, 2 * D, D, k_kv, y.sa_kn, m->cs, m->k);
        heads_k<<<L, k_hd, 0, m->st>>>(m->acc, 2 * D, D + D / 2, k_kv, nullptr, nullptr, m->v);
        attn_k<<<dim3(L, k_heads), k_hd, sm_self, m->st>>>(m->q, m->k, m->v, L, l % 2 == 0 ? k_window : 0, m->o, false);
        if (!gemm(m, y.sa_o, D, D, m->o, L, m->max_l, m->acc))
            return "O GEMM";
        res_k<<<grid_of(QML_CAST(uint64_t, L) * D), 256, 0, m->st>>>(m->h, m->acc, tb + 2 * D, L, D);
        // cross-attention to the condition rows
        norm_k<<<L, 256, 0, m->st>>>(m->h, y.n2, nullptr, nullptr, m->xn, D);
        if (!gemm(m, y.ca_q, D, D, m->xn, L, m->max_l, m->acc))
            return "cross Q GEMM";
        heads_k<<<L, k_hd, 0, m->st>>>(m->acc, D, 0, k_heads, y.ca_qn, nullptr, m->q);
        if (!gemm(m, y.ca_kv, D, D, m->e, n_enc, k_enc_max, m->acc))
            return "cross K | V GEMM";
        heads_k<<<n_enc, k_hd, 0, m->st>>>(m->acc, D, 0, k_kv, y.ca_kn, nullptr, m->k);
        heads_k<<<n_enc, k_hd, 0, m->st>>>(m->acc, D, D / 2, k_kv, nullptr, nullptr, m->v);
        attn_k<<<dim3(L, k_heads), k_hd, sm_cross, m->st>>>(m->q, m->k, m->v, n_enc, 0, m->o, false);
        if (!gemm(m, y.ca_o, D, D, m->o, L, m->max_l, m->acc))
            return "cross O GEMM";
        res_k<<<grid_of(QML_CAST(uint64_t, L) * D), 256, 0, m->st>>>(m->h, m->acc, nullptr, L, D);
        // feed-forward
        norm_k<<<L, 256, 0, m->st>>>(m->h, y.n3, tb + 3 * D, tb + 4 * D, m->xn, D);
        if (!gemm(m, y.gu, 2 * k_ffn, D, m->xn, L, m->max_l, m->acc))
            return "gate | up GEMM";
        swiglu_k<<<grid_of(QML_CAST(uint64_t, L) * k_ffn), 256, 0, m->st>>>(m->acc, L, m->mid, k_ffn);
        if (!gemm(m, y.dn, D, k_ffn, m->mid, L, m->max_l, m->acc))
            return "down GEMM";
        res_k<<<grid_of(QML_CAST(uint64_t, L) * D), 256, 0, m->st>>>(m->h, m->acc, tb + 5 * D, L, D);
    }
    // the output norm with shift (first) and scale from the table and temb, the transposed convolution as a linear
    norm_k<<<L, 256, 0, m->st>>>(m->h, m->nout, m->ntab, m->ntab + D, m->xn, D);
    if (!gemm(m, m->pout_w, k_lat * k_patch, D, m->xn, L, m->max_l, m->acc))
        return "output projection";
    std::vector<float> po(QML_CAST(size_t, L) * k_lat * k_patch);
    if (cudaMemcpyAsync(po.data(), m->acc, po.size() * 4, cudaMemcpyDeviceToHost, m->st) != cudaSuccess || cudaStreamSynchronize(m->st) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess)
        return "kernels";
    for (uint32_t f = 0; f < frames; f++)
        for (uint32_t c = 0; c < k_lat; c++)
            out[QML_CAST(size_t, f) * k_lat + c] = rb(po[QML_CAST(size_t, f / k_patch) * k_lat * k_patch + c * k_patch + f % k_patch] + m->pout_b[c]);
    return "";
}

//------------------------------------------------------------
//Func : acestep_null / acestep_silence
//  in: m
// out: the null condition row [2048]; the silence latent [15000][64] (NULL without the condition side)
//------------------------------------------------------------
const float * acestep_null(const acestep_model * m)
{
    return m && !m->null_emb.empty() ? m->null_emb.data() : nullptr;
}

const float * acestep_silence(const acestep_model * m)
{
    return m && !m->silence.empty() ? m->silence.data() : nullptr;
}

//------------------------------------------------------------
//Func : acestep_condition
//  in: m; caption; lyrics (or empty); language (or empty); seconds; enc (out); text_ids (out, or NULL); text_hidden (out, or NULL); repaint
// out: empty, or what failed
//------------------------------------------------------------
std::string acestep_condition(acestep_model * m, const std::string & caption, const std::string & lyrics, const std::string & language, uint32_t seconds,
                              std::vector<float> & enc, std::vector<int32_t> * text_ids, std::vector<float> * text_hidden, bool repaint)
{
    if (!m || !m->tok)
        return "the model was opened without its text encoder";
    if (cudaSetDevice(m->device) != cudaSuccess)
        return "device";
    std::string why = rope_table(m);
    if (!why.empty())
        return why;
    const size_t D = k_dim;
    // the text prompt as the official handler writes it (SFT_GEN_PROMPT with the default instruction and metas without values),
    // its tokens with the tokenizer's <|endoftext|> after them; at most 256
    std::vector<int32_t> ti, li;
    const std::string prompt = std::string("# Instruction\n") +
                               (repaint ? "Repaint the mask area based on the given conditions:" : "Fill the audio semantic mask based on the given conditions:") +
                               "\n\n# Caption\n" + caption +
                               "\n\n# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: " + std::to_string(seconds) + " seconds\n";
    if (!tokens(m, prompt, ti))
        return "tokenizer";
    ti.push_back(k_eot);
    if (!tokens(m, "\n", ti))
        return "tokenizer";
    ti.push_back(k_eot);
    if (ti.size() > k_text_max)
        ti.resize(k_text_max);
    if (!tokens(m, "# Languages\n" + (language.empty() ? std::string("unknown") : language) + "\n\n# Lyric\n" + (lyrics.empty() ? std::string("[Instrumental]") : lyrics), li))
        return "tokenizer";
    li.push_back(k_eot), li.push_back(k_eot);
    if (li.size() > k_lyric_max)
        return "lyrics of " + std::to_string(li.size()) + " tokens, at most " + std::to_string(k_lyric_max);
    const uint32_t nt = QML_CAST(uint32_t, ti.size()), nl = QML_CAST(uint32_t, li.size());
    if (text_ids)
        *text_ids = ti;
    // 1. the text encoder (causal Qwen3 layers of width 1024), its final norm, the projection to 2048
    std::vector<float> th(QML_CAST(size_t, nt) * k_te_dim), tp(QML_CAST(size_t, nt) * D), ly(QML_CAST(size_t, nl) * D);
    if (!embed_rows(m, ti, m->w))
        return "text embedding rows";
    why = enc_run(m, m->te, k_te_layers, m->w, nt, k_te_dim, k_te_ffn, true);
    if (!why.empty())
        return "text encoder: " + why;
    norm_k<<<nt, 256, 0, m->st>>>(m->w, m->te_norm, nullptr, nullptr, m->xn, k_te_dim);
    if (!rows_out(m, m->xn, th.size(), th.data()))
        return "text encoder: kernels";
    if (text_hidden)
        *text_hidden = th;
    if (!gemm(m, m->tproj, k_dim, k_te_dim, m->xn, nt, m->cap, m->acc))
        return "text projection";
    lin_k<<<grid_of(tp.size()), 256, 0, m->st>>>(m->acc, nullptr, k_dim, nt, m->w);
    if (!rows_out(m, m->w, tp.size(), tp.data()))
        return "text projection: kernels";
    // 2. the lyric encoder on the lyric tokens' embeddings
    if (!embed_rows(m, li, m->xn) || !gemm(m, m->ly_w, k_dim, k_te_dim, m->xn, nl, m->cap, m->acc))
        return "lyric embedding";
    lin_k<<<grid_of(ly.size()), 256, 0, m->st>>>(m->acc, m->ly_b, k_dim, nl, m->w);
    why = enc_run(m, m->ly, k_ly_layers, m->w, nl, k_dim, k_ffn, false);
    if (!why.empty())
        return "lyric encoder: " + why;
    norm_k<<<nl, 256, 0, m->st>>>(m->w, m->ly_norm, nullptr, nullptr, m->xn, k_dim);
    if (!rows_out(m, m->xn, ly.size(), ly.data()))
        return "lyric encoder: kernels";
    // 3. the timbre row: the timbre encoder on 750 frames of the silence latent, its first row (the same for every request)
    if (m->timbre.empty())
    {
        if (cudaMemcpy(m->io, m->silence.data(), QML_CAST(size_t, k_tb_frames) * k_lat * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return "silence latent";
        to_bf16_k<<<grid_of(k_tb_frames * k_lat), 256, 0, m->st>>>(m->io, k_tb_frames * k_lat, m->mid);
        if (!gemm(m, m->tb_w, k_dim, k_lat, m->mid, k_tb_frames, m->cap, m->acc))
            return "timbre embedding";
        lin_k<<<grid_of(QML_CAST(uint64_t, k_tb_frames) * D), 256, 0, m->st>>>(m->acc, m->tb_b, k_dim, k_tb_frames, m->w);
        why = enc_run(m, m->tb, k_tb_layers, m->w, k_tb_frames, k_dim, k_ffn, false);
        if (!why.empty())
            return "timbre encoder: " + why;
        norm_k<<<1, 256, 0, m->st>>>(m->w, m->tb_norm, nullptr, nullptr, m->xn, k_dim);
        std::vector<float> row(D);
        if (!rows_out(m, m->xn, D, row.data()))
            return "timbre encoder: kernels";
        m->timbre = row;
    }
    // the condition rows: lyric, timbre, text (the reference packs them in this order when no row is masked)
    enc.clear();
    enc.insert(enc.end(), ly.begin(), ly.end());
    enc.insert(enc.end(), m->timbre.begin(), m->timbre.end());
    enc.insert(enc.end(), tp.begin(), tp.end());
    return "";
}
