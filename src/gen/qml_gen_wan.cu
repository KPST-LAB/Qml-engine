// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_wan.cu — one DiT expert of Wan2.2 T2V-A14B on the engine's kernels (qml_gen_wan.h). A pass over L latent
// patches: patch rows (bf16) -> GEMM -> x (fp32 residual stream); per block: LayerNorm and modulation -> GEMM QKV -> q / k RMS
// norms and 3D RoPE (f16 for cuDNN) -> SDPA -> GEMM O -> x += o gate; LayerNorm (affine) -> GEMM Q -> norm -> SDPA against the
// context's keys and values -> GEMM O -> x += o; LayerNorm and modulation -> GEMM FFN up -> GELU (tanh) -> GEMM FFN down ->
// x += y gate; the head (fp32 as the reference) and the patches back to the latent layout.
#include "gen/qml_gen_wan.h"
#include "gen/qml_gen_attn.h"
#include "attention/qml_attention_sdpa.h"
#include "model/hf/qml_st_model.h"
#include "model/qml_model_load.h"
#include "common/qml_common.h"
#include "tensor/qml_tensor.h"
#include "common/qml_json.h"
#include "qml/qml_platform.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

namespace
{
constexpr uint32_t k_dim = 5120;       // model width
constexpr uint32_t k_heads = 40, k_hd = 128;
constexpr uint32_t k_ffn = 13824;
constexpr uint32_t k_text = 4096;      // text encoder width
constexpr uint32_t k_text_len = 512;   // context rows (padded with zeros)
constexpr uint32_t k_freq = 256;       // sinusoidal timestep features
constexpr uint32_t k_lat = 16;         // latent channels
constexpr uint32_t k_patch = 64;       // values of one patch: 16 channels x 1 x 2 x 2
constexpr uint32_t k_layers = 40;
constexpr uint32_t k_pairs = k_hd / 2; // RoPE pairs of a head: 22 time, 21 height, 21 width
constexpr float    k_eps = 1e-6f;
constexpr uint32_t k_nt = 256;         // threads of the row kernels

//------------------------------------------------------------
//Type : lin_t — a weight [n][k] in bf16 on the device and its fp32 bias (offsets until point_at)
//------------------------------------------------------------
struct lin_t
{
    __nv_bfloat16 * w = nullptr;
    float *         b = nullptr;
    uint32_t        n = 0, k = 0;
};

//------------------------------------------------------------
//Type : block_t — one block's weights (offsets into the expert layout until point_at)
//------------------------------------------------------------
struct block_t
{
    lin_t    qkv, o, cq, ckv, co, f1, f2;   // self Q | K | V, O; cross Q, K | V, O; FFN up, down
    float *  nq = nullptr, * nk = nullptr;  // self-attention q / k RMS norm weights [dim]
    float *  cnq = nullptr, * cnk = nullptr;
    float *  n3w = nullptr, * n3b = nullptr;// norm3 (LayerNorm before the cross-attention) [dim]
    float *  mod = nullptr;                 // modulation [6][dim]
};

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
//Func : patch_k
//the latent's 1 x 2 x 2 patches as bf16 rows (the Conv3d's weight order: channel, time, height, width)
//  in: x [16][F][H][W]; F, H, W; out [L][64]
// out: none
//------------------------------------------------------------
__global__ void patch_k(const float * x, uint32_t F, uint32_t H, uint32_t W, __nv_bfloat16 * out)
{
    const uint32_t hp = H / 2, wp = W / 2, L = F * hp * wp;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < QML_CAST(uint64_t, L) * k_patch; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t l = QML_CAST(uint32_t, i / k_patch), j = QML_CAST(uint32_t, i % k_patch);
        const uint32_t c = j / 4, q = (j / 2) % 2, r = j % 2, f = l / (hp * wp), h = (l / wp) % hp, w = l % wp;
        out[i] = __float2bfloat16_rn(x[((QML_CAST(uint64_t, c) * F + f) * H + 2 * h + q) * W + 2 * w + r]);
    }
}

//------------------------------------------------------------
//Func : bias_k
//out = bf16(acc + b) as fp32, or as bf16 (ob) — a linear's output as the reference's bf16 linear gives it
//  in: acc [rows][n]; b [n]; n; rows; out (fp32, or NULL); ob (bf16, or NULL)
// out: none
//------------------------------------------------------------
__global__ void bias_k(const float * acc, const float * b, uint32_t n, uint64_t rows, float * out, __nv_bfloat16 * ob)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const float v = bf(acc[i] + b[i % n]);
        if (out)
            out[i] = v;
        if (ob)
            ob[i] = __float2bfloat16_rn(v);
    }
}

//------------------------------------------------------------
//Func : gelu_k
//out = bf16(gelu_tanh(bf16(acc + b))) (nn.GELU(approximate='tanh') on the linear's bf16 output, fp32 inside)
//  in: acc [rows][n]; b; n; rows; out [rows][n]
// out: none
//------------------------------------------------------------
__global__ void gelu_k(const float * acc, const float * b, uint32_t n, uint64_t rows, __nv_bfloat16 * out)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const float h = bf(acc[i] + b[i % n]);
        const float g = 0.5f * h * (1.f + tanhf(0.7978845608028654f * (h + 0.044715f * h * h * h)));
        out[i] = __float2bfloat16_rn(g);
    }
}

//------------------------------------------------------------
//Func : modln_k
//block per row: LayerNorm (no affine, eps 1e-6, fp32; ln_bf: rounded to bf16, the first block's while its stream is still the
//patch embedding's bf16) times (1 + scale) plus shift; the modulation is mod + e (fp32 adds, as the reference's
//(modulation + e).chunk; e_rs 0: one e row for every chunk, the head), or affine weight / bias (w, b: norm3) when mod is NULL
//  in: x [rows][dim]; mod [k][dim] (or NULL), e (chunks e_rs apart, or NULL); ish, isc — the shift and scale chunks; w, b (norm3,
//      or NULL); ln_bf; ob — bf16 output, or of — fp32 output (the head)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) modln_k(const float * x, const float * mod, const float * e, uint32_t e_rs, uint32_t ish, uint32_t isc,
                                                const float * w, const float * b, int ln_bf, __nv_bfloat16 * ob, float * of)
{
    __shared__ float sh[k_nt / 32];
    constexpr uint32_t per = k_dim / k_nt;
    const float * xr = x + QML_CAST(uint64_t, blockIdx.x) * k_dim;
    float v[per];
    float s = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < per; i++)
        v[i] = xr[threadIdx.x + i * k_nt], s += v[i];
    const float mean = block_sum(s, sh) / k_dim;
    float q = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < per; i++)
        q += (v[i] - mean) * (v[i] - mean);
    const float rstd = rsqrtf(block_sum(q, sh) / k_dim + k_eps);
#pragma unroll
    for (uint32_t i = 0; i < per; i++)
    {
        const uint32_t d = threadIdx.x + i * k_nt;
        float y = (v[i] - mean) * rstd;
        if (ln_bf)
            y = bf(y);
        if (mod)
        {
            const float shf = __fadd_rn(mod[ish * k_dim + d], e[ish * e_rs + d]), scl = __fadd_rn(mod[isc * k_dim + d], e[isc * e_rs + d]);
            y = __fadd_rn(__fmul_rn(y, __fadd_rn(1.f, scl)), shf);
        }
        else
            y = __fadd_rn(__fmul_rn(y, w[d]), b[d]);
        if (ob)
            ob[QML_CAST(uint64_t, blockIdx.x) * k_dim + d] = __float2bfloat16_rn(y);
        else
            of[QML_CAST(uint64_t, blockIdx.x) * k_dim + d] = y;
    }
}

//------------------------------------------------------------
//Func : rmsrope_k
//block per row of a linear's output: v = bf16(acc + b); WanRMSNorm over the row (fp32 mean of squares, eps 1e-6) -> bf16, times
//its weight -> bf16; with a RoPE table the pairs of each head rotated (fp32) -> bf16; stored as f16 for cuDNN (exact)
//  in: acc (row stride lda); b; w (norm weight; NULL: no norm, the V rows); cs — cos / sin [L][64][2] (or NULL: no RoPE); out [rows][dim]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) rmsrope_k(const float * acc, uint64_t lda, const float * b, const float * w, const float * cs, __half * out)
{
    __shared__ float sh[k_nt / 32];
    constexpr uint32_t per = k_dim / k_nt;   // 20 values a thread: 10 pairs (even positions 2 t, 2 t + 1 + ...)
    const uint64_t r = blockIdx.x;
    const float * ar = acc + r * lda;
    float v[per];
    float s = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < per / 2; i++)
    {
        const uint32_t d = 2 * (threadIdx.x + i * k_nt);
        v[2 * i] = bf(ar[d] + b[d]), v[2 * i + 1] = bf(ar[d + 1] + b[d + 1]);
        s += v[2 * i] * v[2 * i] + v[2 * i + 1] * v[2 * i + 1];
    }
    float rs = 1.f;
    if (w)
        rs = rsqrtf(block_sum(s, sh) / k_dim + k_eps);
#pragma unroll
    for (uint32_t i = 0; i < per / 2; i++)
    {
        const uint32_t d = 2 * (threadIdx.x + i * k_nt);
        float a = v[2 * i], c = v[2 * i + 1];
        if (w)
            a = bf(bf(a * rs) * w[d]), c = bf(bf(c * rs) * w[d + 1]);
        if (cs)
        {
            const uint32_t p = (d % k_hd) / 2;
            const float co = cs[(r * k_pairs + p) * 2], si = cs[(r * k_pairs + p) * 2 + 1];
            const float ra = a * co - c * si, rc = a * si + c * co;
            a = bf(ra), c = bf(rc);
        }
        *QML_PTR_CAST(__half2 *, out + r * k_dim + d) = __floats2half2_rn(a, c);
    }
}

//------------------------------------------------------------
//Func : h2b_k
//f16 -> bf16 (the attention's output for the O projection; the reference's attention writes bf16)
//  in: h; n; o
// out: none
//------------------------------------------------------------
__global__ void h2b_k(const __half * h, uint64_t n, __nv_bfloat16 * o)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        o[i] = __float2bfloat16_rn(__half2float(h[i]));
}

//------------------------------------------------------------
//Func : resid_k
//x += bf16(acc + b) * (mod + e)[ig] (fp32; gate chunk ig), or x += bf16(acc + b) without a gate (mod NULL)
//  in: x [rows][dim]; acc; b; mod, e; ig; rows
// out: none
//------------------------------------------------------------
__global__ void resid_k(float * x, const float * acc, const float * b, const float * mod, const float * e, uint32_t ig, uint64_t rows)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * k_dim; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t d = QML_CAST(uint32_t, i % k_dim);
        const float y = bf(acc[i] + b[d]);
        x[i] = __fadd_rn(x[i], mod ? __fmul_rn(y, __fadd_rn(mod[ig * k_dim + d], e[ig * k_dim + d])) : y);
    }
}

//------------------------------------------------------------
//Func : mv_k
//warp per output: y[o] = act(sum_k W[o][k] x[k] + b[o]) in fp32 (bf16 weights as fp32: the reference's timestep embedding
//under fp32 autocast); act 1: SiLU of the input instead (x -> silu(x) first)
//  in: w [n][k]; b; x [k]; y [n]; n, k; silu_in — 1: x through SiLU first; silu_out — 1: y through SiLU
// out: none
//------------------------------------------------------------
__global__ void mv_k(const __nv_bfloat16 * w, const float * b, const float * x, float * y, uint32_t n, uint32_t k, int silu_in, int silu_out)
{
    const uint32_t o = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (o >= n)
        return;
    float s = 0.f;
    for (uint32_t i = lane; i < k; i += 32)
    {
        float xv = x[i];
        if (silu_in)
            xv = xv / (1.f + expf(-xv));
        s = fmaf(__bfloat162float(w[QML_CAST(uint64_t, o) * k + i]), xv, s);
    }
    for (int d = 16; d > 0; d >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, d);
    if (lane == 0)
    {
        s += b[o];
        y[o] = silu_out ? s / (1.f + expf(-s)) : s;
    }
}

//------------------------------------------------------------
//Func : head_k
//block per row: out[l][o] = sum_k y[l][k] W[o][k] + b[o] for the 64 head outputs (fp32 as the reference's head under fp32
//autocast), then into the latent layout out[c][f][2 h + q][2 w + r] (output index (q 2 + r) 16 + c)
//  in: y [n][dim] — rows r0 .. r0 + n; w [64][dim]; b; F, H, W; r0; out [16][F][H][W] (only those rows' places written)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_nt) head_k(const float * y, const __nv_bfloat16 * w, const float * b, uint32_t F, uint32_t H, uint32_t W, uint32_t r0,
                                               float * out)
{
    __shared__ float row[k_dim];
    const uint32_t l = r0 + blockIdx.x, lane = threadIdx.x % 32, wi = threadIdx.x / 32;
    for (uint32_t i = threadIdx.x; i < k_dim; i += k_nt)
        row[i] = y[QML_CAST(uint64_t, blockIdx.x) * k_dim + i];
    __syncthreads();
    const uint32_t hp = H / 2, wp = W / 2, f = l / (hp * wp), h = (l / wp) % hp, ww = l % wp;
    for (uint32_t o = wi; o < k_patch; o += k_nt / 32)
    {
        float s = 0.f;
        for (uint32_t i = lane; i < k_dim; i += 32)
            s = fmaf(row[i], __bfloat162float(w[QML_CAST(uint64_t, o) * k_dim + i]), s);
        for (int d = 16; d > 0; d >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, d);
        if (lane == 0)
        {
            const uint32_t c = o % k_lat, qr = o / k_lat, q = qr / 2, r = qr % 2;
            out[((QML_CAST(uint64_t, c) * F + f) * H + 2 * h + q) * W + 2 * ww + r] = s + b[o];
        }
    }
}

//------------------------------------------------------------
//Func : grid_of
//  in: n — elements
// out: blocks of 256 threads for a grid-stride loop
//------------------------------------------------------------
uint32_t grid_of(uint64_t n)
{
    return QML_CAST(uint32_t, std::min<uint64_t>((n + 255) / 256, 65535ull * 8));
}

//------------------------------------------------------------
//Func : bf_bits
//  in: f
// out: f rounded to bf16 (nearest even), its bits
//------------------------------------------------------------
uint16_t bf_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return QML_CAST(uint16_t, u >> 16);
}

//------------------------------------------------------------
//Func : read_values
//a tensor's values as fp32 (file data F32 or BF16)
//  in: e; out (out)
// out: true when read
//------------------------------------------------------------
bool read_values(const qml_st_entry_t & e, std::vector<float> & out)
{
    const bool f32 = e.dtype == "F32", b16 = e.dtype == "BF16";
    if (!f32 && !b16)
        return false;
    const uint64_t n = e.bytes / (f32 ? 4 : 2);
    out.resize(n);
    std::vector<uint16_t> tmp(b16 ? n : 0);
    void * dst = f32 ? QML_PTR_CAST(void *, out.data()) : QML_PTR_CAST(void *, tmp.data());
    const int fd = open(e.file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    uint64_t got = 0;
    while (got < e.bytes)
    {
        const ssize_t r = pread(fd, QML_PTR_CAST(char *, dst) + got, std::min<uint64_t>(e.bytes - got, 1ull << 30), QML_CAST(off_t, e.off + got));
        if (r <= 0)
            break;
        got += QML_CAST(uint64_t, r);
    }
    close(fd);
    if (got != e.bytes)
        return false;
    for (uint64_t i = 0; b16 && i < n; i++)
    {
        const uint32_t u = QML_CAST(uint32_t, tmp[i]) << 16;
        memcpy(&out[i], &u, 4);
    }
    return true;
}
//------------------------------------------------------------
//Type : ctx_t — one context's embedding on the device: the cross keys / values of every block for one expert
//------------------------------------------------------------
struct ctx_t
{
    std::vector<float> rows;          // the context it was made of (host)
    int                expert = -1;   // the expert whose weights made it
    uint64_t           used = 0;      // the call that last used it (the older slot is replaced)
    __half *           kv = nullptr;  // [k_layers][2][512][dim] f16: each block's keys (normed), then values
};

//------------------------------------------------------------
//Func : at_of
//  in: T; base; off — a multiple of 256 (arena_t.take)
// out: base + off as T *
//------------------------------------------------------------
template <class T> T * at_of(uint8_t * base, size_t off)
{
    return static_cast<T *>(static_cast<void *>(base + off));
}

//------------------------------------------------------------
//Type : arena_t — where the weights go: offsets assigned in load order (dry: sizes only), the host image they are read into
//------------------------------------------------------------
struct lin_place_t
{
    std::string name;                 // the weight without ".weight"
    size_t      off = 0;              // its bf16 rows in the arena
    uint32_t    n = 0, k = 0;
};

struct arena_t
{
    bool      dry = true;
    size_t    at = 0;
    uint8_t * host = nullptr;
    std::vector<qml_tensor_desc_t> * table = nullptr;   // or every tensor's place, type and shape as the loader keeps it (the image's table)
    std::vector<lin_place_t> *       lins = nullptr;    // or every weight's place and [n][k] (an image's LoRA merge)
    size_t    take(size_t bytes)
    {
        const size_t o = at;
        at += (bytes + 255) / 256 * 256;
        return o;
    }
};
} // namespace

//------------------------------------------------------------
//Type : wan_dit — the experts (host images), the one on the device, its plans and pass buffers (qml_gen_wan.h)
//------------------------------------------------------------
struct wan_dit
{
    int                    device = 0;
    cudaStream_t           st = nullptr;
    uint32_t               max_l = 0;
    // weights: one device arena with the same layout as each expert's pinned host image; lin_t / block_t point into it
    uint8_t *              dev = nullptr;
    size_t                 bytes = 0;
    std::vector<uint8_t *> host;                           // per expert (portable pinned memory: every GPU copies from it)
    bool                   own_host = true;                // false: another wan_dit's images (wan_open with share)
    int                    cur = -1;                       // the expert on the device
    lin_t                  pe, te0, te2, tm0, tm2, tp, hd; // patch, text embedding, time embedding, time projection, head
    float *                head_mod = nullptr;             // [2][dim]
    std::vector<block_t>   blk;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans;   // (n, k, max_m)
    qml_attention_sdpa_t * sa = nullptr, * ca = nullptr;   // self (L x L), cross (L x 512)
    qml_attention_sdpa_t * sp = nullptr;                   // split passes: self, sp_q query rows x sp_kv keys (forward_split)
    gattn *                ga = nullptr;                   // wan_open attn_i8: the self-attention with int8 Q K^T instead of sa / sp
    uint32_t               sp_q = 0, sp_kv = 0;
    // pass buffers
    float *         x = nullptr, * acc = nullptr, * cs = nullptr, * hy = nullptr;   // residual [L][dim], GEMM out, RoPE table, head rows
    __nv_bfloat16 * xb = nullptr;                                                   // GEMM input [L][ffn] (also the patch rows)
    __half *        qh = nullptr, * kh = nullptr, * vh = nullptr, * oh = nullptr;
    float *         tf = nullptr, * t1 = nullptr, * e = nullptr, * e0 = nullptr;    // time: features, hidden, e [dim], e0 [6][dim]
    __nv_bfloat16 * cb = nullptr, * ce = nullptr;                                   // context in [512][4096], embedded [512][dim]
    ctx_t           ctx[2];                                                          // the last two contexts (prompt, negative prompt)
    uint64_t        calls = 0;
    uint32_t        cs_f = 0, cs_h = 0, cs_w = 0;                                   // the RoPE table's grid
    cudaEvent_t     ev_push[k_layers] = {}, ev_attn[k_layers] = {};                 // split passes: this GPU's K / V rows sent, its attention read them
};

namespace
{
//------------------------------------------------------------
//Func : plan_of
//the GEMM plan of a weight shape (made once, shared by the blocks)
//  in: m; n, k; max_m
// out: the plan or NULL
//------------------------------------------------------------
qml_tensor_gemm_plan_t * plan_of(wan_dit * m, uint32_t n, uint32_t k, uint32_t max_m)
{
    const auto key = std::make_tuple(n, k, max_m);
    auto it = m->plans.find(key);
    if (it != m->plans.end())
        return it->second;
    qml_tensor_gemm_plan_t * p = nullptr;
    if (qml_tensor_gemm_plan_create(n, k, max_m, 0, &p) != QML_TENSOR_OK)
        return nullptr;
    qml_tensor_gemm_plan_by_rows(p);
    m->plans[key] = p;
    return p;
}

//------------------------------------------------------------
//Func : run_gemm
//out[rows][n] (fp32) = x[rows][k] (bf16) W^T
//  in: m; l; x; rows; max_m — the plan's rows; out
// out: true when it ran
//------------------------------------------------------------
bool run_gemm(wan_dit * m, const lin_t & l, const __nv_bfloat16 * x, uint32_t rows, uint32_t max_m, float * out)
{
    qml_tensor_gemm_plan_t * p = plan_of(m, l.n, l.k, max_m);
    return p && qml_tensor_gemm_run(p, x, l.k, l.w, out, l.n, rows, m->st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : read_scalar
//a one-value tensor (a LoRA's alpha: I64, F64, F32 or BF16)
//  in: e; v (out)
// out: true when read
//------------------------------------------------------------
bool read_scalar(const qml_st_entry_t & e, double & v)
{
    uint8_t b[8] = { 0 };
    if (e.bytes > 8)
        return false;
    const int fd = open(e.file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    const bool ok = pread(fd, b, e.bytes, QML_CAST(off_t, e.off)) == QML_CAST(ssize_t, e.bytes);
    close(fd);
    if (!ok)
        return false;
    if (e.dtype == "I64" && e.bytes == 8)
    {
        int64_t x;
        memcpy(&x, b, 8), v = QML_CAST(double, x);
    }
    else if (e.dtype == "F64" && e.bytes == 8)
        memcpy(&v, b, 8);
    else if (e.dtype == "F32" && e.bytes == 4)
    {
        float x;
        memcpy(&x, b, 4), v = x;
    }
    else if (e.dtype == "BF16" && e.bytes == 2)
    {
        const uint32_t u = (QML_CAST(uint32_t, b[1]) << 24) | (QML_CAST(uint32_t, b[0]) << 16);
        float x;
        memcpy(&x, &u, 4), v = x;
    }
    else
        return false;
    return true;
}

//------------------------------------------------------------
//Func : lora_index
//the entries of one safetensors file (a LoRA: <name>.lora_down.weight [r][k], .lora_up.weight [n][r], .alpha)
//  in: file; out (out) — name -> entry
// out: true when its header was read
//------------------------------------------------------------
bool lora_index(const std::string & file, std::map<std::string, qml_st_entry_t> & out)
{
    const int fd = open(file.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    uint64_t hl = 0;
    bool ok = pread(fd, &hl, 8, 0) == 8 && hl > 2 && hl <= (1ull << 28);
    std::string h(ok ? hl : 0, '\0');
    ok = ok && pread(fd, &h[0], hl, 8) == QML_CAST(ssize_t, hl);
    close(fd);
    qml_json_t hj;
    if (!ok || !qml_json_parse(h.data(), h.size(), &hj, nullptr) || hj.kind != qml_json_t::OBJ)
        return false;
    for (const auto & kv : hj.obj)
    {
        if (kv.first == "__metadata__")
            continue;
        const qml_json_t * dt = kv.second.get("dtype"), * sh = kv.second.get("shape"), * of = kv.second.get("data_offsets");
        if (!dt || !sh || !of || of->arr.size() != 2)
            return false;
        qml_st_entry_t e;
        e.file = file, e.dtype = dt->str;
        for (const qml_json_t & d : sh->arr)
            e.shape.push_back(QML_CAST(int64_t, d.num));
        e.off = 8 + hl + QML_CAST(uint64_t, of->arr[0].num);
        e.bytes = QML_CAST(uint64_t, of->arr[1].num) - QML_CAST(uint64_t, of->arr[0].num);
        out[kv.first] = e;
    }
    return true;
}

//------------------------------------------------------------
//Func : lora_k
//w += s x (up . down) in fp32 (the merge of the release's load_and_merge_lora_weight: delta = s x matmul(up, down), then
//w + delta); 64 x 64 tiles of w, 256 threads of 4 x 4
//  in: up [n][r]; dn [r][k]; n, k, r; s; w [n][k] (device)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) lora_k(const float * up, const float * dn, uint32_t n, uint32_t k, uint32_t r, float s, float * w)
{
    __shared__ float su[16][64 + 1], sd[16][64];
    const uint32_t i0 = blockIdx.y * 64, j0 = blockIdx.x * 64, tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[4][4] = {};
    for (uint32_t r0 = 0; r0 < r; r0 += 16)
    {
        for (uint32_t e = threadIdx.x; e < 64 * 16; e += 256)
        {
            const uint32_t ii = e / 16, rr = e % 16, rd = e / 64, jj = e % 64;
            su[rr][ii] = (i0 + ii < n && r0 + rr < r) ? up[QML_CAST(size_t, i0 + ii) * r + r0 + rr] : 0.f;
            sd[rd][jj] = (r0 + rd < r && j0 + jj < k) ? dn[QML_CAST(size_t, r0 + rd) * k + j0 + jj] : 0.f;
        }
        __syncthreads();
        for (uint32_t q = 0; q < 16; q++)
            for (uint32_t a = 0; a < 4; a++)
                for (uint32_t b = 0; b < 4; b++)
                    acc[a][b] = fmaf(su[q][ty * 4 + a], sd[q][tx * 4 + b], acc[a][b]);
        __syncthreads();
    }
    for (uint32_t a = 0; a < 4; a++)
        for (uint32_t b = 0; b < 4; b++)
        {
            const uint32_t i = i0 + ty * 4 + a, j = j0 + tx * 4 + b;
            if (i < n && j < k)
                w[QML_CAST(size_t, i) * k + j] = __fadd_rn(w[QML_CAST(size_t, i) * k + j], __fmul_rn(s, acc[a][b]));
        }
}

//------------------------------------------------------------
//Func : lora_add
//a weight's LoRA merged into its fp32 values before they are rounded to bf16 (nothing when the LoRA has no entry for it):
//w += alpha / r x (up . down) on the current device
//  in: lora (or NULL); nm — the weight without ".weight"; k; w [n][k] (host, in and out)
// out: empty, or what failed
//------------------------------------------------------------
std::string lora_add(const std::map<std::string, qml_st_entry_t> * lora, const std::string & nm, uint32_t k, std::vector<float> & w)
{
    if (!lora)
        return "";
    const std::string p = "diffusion_model." + nm;
    auto dn = lora->find(p + ".lora_down.weight");
    if (dn == lora->end())
        return "";
    auto up = lora->find(p + ".lora_up.weight"), al = lora->find(p + ".alpha");
    if (up == lora->end() || al == lora->end() || dn->second.shape.size() != 2)
        return nm + " (LoRA up, alpha)";
    const uint32_t r = QML_CAST(uint32_t, dn->second.shape[0]), n = QML_CAST(uint32_t, w.size() / k);
    std::vector<float> d, u;
    double alpha = 0;
    if (!read_values(dn->second, d) || !read_values(up->second, u) || !read_scalar(al->second, alpha) || !r || d.size() != QML_CAST(size_t, r) * k ||
        u.size() != QML_CAST(size_t, n) * r)
        return nm + " (LoRA values, shapes)";
    const float s = QML_CAST(float, alpha / QML_CAST(double, r));
    float * dw = nullptr, * du = nullptr, * dd = nullptr;
    std::string why;
    if (cudaMalloc(&dw, w.size() * 4) != cudaSuccess || cudaMalloc(&du, u.size() * 4) != cudaSuccess || cudaMalloc(&dd, d.size() * 4) != cudaSuccess ||
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dd, d.data(), d.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        why = nm + " (LoRA device memory)";
    if (why.empty())
    {
        lora_k<<<dim3((k + 63) / 64, (n + 63) / 64), 256>>>(du, dd, n, k, r, s, dw);
        if (cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            why = nm + " (LoRA merge)";
    }
    cudaFree(dw), cudaFree(du), cudaFree(dd);
    return why;
}

//------------------------------------------------------------
//Func : desc_of
//one tensor of the weight image's table as the loader keeps it: [n][k] (n 0: [k]) of dtype at off in the arena
//  in: name; dtype; off; n; k
// out: the descriptor (file_offset: the arena offset until the image's data offset is added)
//------------------------------------------------------------
qml_tensor_desc_t desc_of(const std::string & name, uint16_t dtype, size_t off, uint32_t n, uint32_t k)
{
    qml_tensor_desc_t d;
    memset(&d, 0, sizeof d);
    for (int64_t & x : d.ne)
        x = 1;
    d.ne[0] = k, d.ne[1] = n ? n : 1, d.n_dims = n ? 2 : 1;
    d.dtype = dtype, d.file_offset = off, d.n_bytes = QML_CAST(uint64_t, n ? n : 1) * k * (dtype == QML_DTYPE_BF16 ? 2 : dtype == QML_DTYPE_U8 ? 1 : 4);
    uint32_t h = 2166136261u;                                  // FNV-1a of the name
    for (const char c : name)
        h = (h ^ QML_CAST(uint8_t, c)) * 16777619u;
    d.name_hash = h;
    d.layer = QML_CAST(int16_t, name.compare(0, 7, "blocks.") == 0 ? atoi(name.c_str() + 7) : -1);
    snprintf(d.name, sizeof d.name, "%s", name.c_str());
    return d;
}

//------------------------------------------------------------
//Func : image_entries
//an expert's weight image (qml_weight_image_open) as entries of its file: name -> entry (bf16 [n][k] / fp32 [n] as the loader
//keeps them), for the layout pass of load_expert
//  in: img; path; ix (out)
// out: none
//------------------------------------------------------------
void image_entries(const qml_weight_image_t * img, const std::string & path, std::map<std::string, qml_st_entry_t> & ix)
{
    for (uint32_t i = 0; i < img->header.n_tensors; i++)
    {
        const qml_tensor_desc_t & d = img->table[i];
        if (d.dtype != QML_DTYPE_BF16 && d.dtype != QML_DTYPE_F32)
            continue;                                          // records (QML_WEIGHT_IMAGE_ADAPTER), not weights
        qml_st_entry_t e;
        e.file = path, e.dtype = d.dtype == QML_DTYPE_BF16 ? "BF16" : "F32", e.off = d.file_offset, e.bytes = d.n_bytes;
        for (int k = d.n_dims - 1; k >= 0; k--)
            e.shape.push_back(d.ne[k]);
        ix[std::string(d.name, strnlen(d.name, sizeof d.name))] = e;
    }
}

//------------------------------------------------------------
//Func : rows_of
//  in: ix; name — a weight without ".weight"; k
// out: its rows when its values are a multiple of k, else 0
//------------------------------------------------------------
uint32_t rows_of(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, uint32_t k)
{
    auto it = ix.find(name + ".weight");
    if (it == ix.end())
        return 0;
    uint64_t n = 1;
    for (int64_t d : it->second.shape)
        n *= QML_CAST(uint64_t, d);
    return n % k ? 0 : QML_CAST(uint32_t, n / k);
}

//------------------------------------------------------------
//Func : load_lin
//weights (rows of the named tensors stacked, each [n_i][k]) to one bf16 matrix and their biases to one fp32 vector at the
//arena's next places (dry: the places only, n from the shapes); l's offsets in w / b until the device pointers are set; a LoRA's
//delta added to each weight in fp32 first (lora_add)
//  in: ix; names — tensors without ".weight" / ".bias"; k; a; l (out); lora — a LoRA's entries, or NULL
// out: empty, or what failed
//------------------------------------------------------------
std::string load_lin(const std::map<std::string, qml_st_entry_t> & ix, const std::vector<std::string> & names, uint32_t k, arena_t & a, lin_t & l,
                     const std::map<std::string, qml_st_entry_t> * lora)
{
    uint32_t n = 0;
    std::vector<uint32_t> rs;
    for (const std::string & nm : names)
    {
        const uint32_t r = rows_of(ix, nm, k);
        if (!r || ix.find(nm + ".bias") == ix.end())
            return nm + " (weight [n][" + std::to_string(k) + "] and bias)";
        n += r;
        rs.push_back(r);
    }
    const size_t wo = a.take(QML_CAST(size_t, n) * k * 2), bo = a.take(QML_CAST(size_t, n) * 4);
    l.n = n, l.k = k, l.w = QML_PTR_CAST(__nv_bfloat16 *, wo), l.b = QML_PTR_CAST(float *, bo);
    for (size_t i = 0, r0 = 0; i < names.size(); r0 += rs[i], i++)
    {
        const size_t w_at = wo + r0 * k * 2;
        if (a.table)
        {
            a.table->push_back(desc_of(names[i] + ".weight", QML_DTYPE_BF16, w_at, rs[i], k));
            a.table->push_back(desc_of(names[i] + ".bias", QML_DTYPE_F32, bo + r0 * 4, 0, rs[i]));
        }
        if (a.lins)
            a.lins->push_back({ names[i], w_at, rs[i], k });
    }
    if (a.dry)
        return "";
    uint16_t * hw = at_of<uint16_t>(a.host, wo);
    float * hb = at_of<float>(a.host, bo);
    std::vector<float> v;
    size_t at = 0, bat = 0;
    for (const std::string & nm : names)
    {
        if (!read_values(ix.at(nm + ".weight"), v))
            return nm + ".weight (read)";
        const std::string lw = lora_add(lora, nm, k, v);
        if (!lw.empty())
            return lw;
        const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; t++)
            th.emplace_back([&, t] {
                for (size_t i = t; i < v.size(); i += nt)
                    hw[at + i] = bf_bits(v[i]);
            });
        for (std::thread & x : th)
            x.join();
        at += v.size();
        if (!read_values(ix.at(nm + ".bias"), v))
            return nm + ".bias (read)";
        memcpy(hb + bat, v.data(), v.size() * 4), bat += v.size();
    }
    return at == QML_CAST(size_t, n) * k && bat == n ? "" : names[0] + " (sizes)";
}

//------------------------------------------------------------
//Func : load_vec
//a tensor's values (fp32) at the arena's next place, its size checked
//  in: ix; name; n; a; out (out) — its offset until the device pointers are set
// out: empty, or what failed
//------------------------------------------------------------
std::string load_vec(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, size_t n, arena_t & a, float ** out)
{
    auto it = ix.find(name);
    if (it == ix.end())
        return name + " (missing)";
    const size_t o = a.take(n * 4);
    *out = QML_PTR_CAST(float *, o);
    if (a.table)
        a.table->push_back(desc_of(name, QML_DTYPE_F32, o, 0, QML_CAST(uint32_t, n)));
    if (a.dry)
        return "";
    std::vector<float> v;
    if (!read_values(it->second, v) || v.size() != n)
        return name + " (" + std::to_string(n) + " values)";
    memcpy(a.host + o, v.data(), n * 4);
    return "";
}

//------------------------------------------------------------
//Func : load_expert
//every weight of one expert at the arena's places, in one fixed order (the same layout for every expert)
//  in: m (its lin_t / block_t take the offsets); ix; a; lora — the expert's LoRA entries, or NULL
// out: empty, or what failed
//------------------------------------------------------------
std::string load_expert(wan_dit * m, const std::map<std::string, qml_st_entry_t> & ix, arena_t & a, const std::map<std::string, qml_st_entry_t> * lora)
{
    const struct
    {
        std::vector<std::string> names;
        uint32_t                 k;
        lin_t *                  l;
    } top[] = {
        { { "patch_embedding" }, k_patch, &m->pe },
        { { "text_embedding.0" }, k_text, &m->te0 },
        { { "text_embedding.2" }, k_dim, &m->te2 },
        { { "time_embedding.0" }, k_freq, &m->tm0 },
        { { "time_embedding.2" }, k_dim, &m->tm2 },
        { { "time_projection.1" }, k_dim, &m->tp },
        { { "head.head" }, k_dim, &m->hd },
    };
    std::string why;
    for (const auto & t : top)
        if (why.empty())
            why = load_lin(ix, t.names, t.k, a, *t.l, lora);
    if (why.empty())
        why = load_vec(ix, "head.modulation", 2 * k_dim, a, &m->head_mod);
    m->blk.resize(k_layers);
    for (uint32_t i = 0; i < k_layers && why.empty(); i++)
    {
        block_t & b = m->blk[i];
        const std::string p = "blocks." + std::to_string(i) + ".";
        const struct
        {
            std::vector<std::string> names;
            uint32_t                 k;
            lin_t *                  l;
        } ls[] = {
            { { p + "self_attn.q", p + "self_attn.k", p + "self_attn.v" }, k_dim, &b.qkv },
            { { p + "self_attn.o" }, k_dim, &b.o },
            { { p + "cross_attn.q" }, k_dim, &b.cq },
            { { p + "cross_attn.k", p + "cross_attn.v" }, k_dim, &b.ckv },
            { { p + "cross_attn.o" }, k_dim, &b.co },
            { { p + "ffn.0" }, k_dim, &b.f1 },
            { { p + "ffn.2" }, k_ffn, &b.f2 },
        };
        for (const auto & l : ls)
            if (why.empty())
                why = load_lin(ix, l.names, l.k, a, *l.l, lora);
        const struct
        {
            const char * name;
            size_t       n;
            float **     out;
        } vs[] = {
            { "self_attn.norm_q.weight", k_dim, &b.nq }, { "self_attn.norm_k.weight", k_dim, &b.nk },
            { "cross_attn.norm_q.weight", k_dim, &b.cnq }, { "cross_attn.norm_k.weight", k_dim, &b.cnk },
            { "norm3.weight", k_dim, &b.n3w }, { "norm3.bias", k_dim, &b.n3b }, { "modulation", 6 * k_dim, &b.mod },
        };
        for (const auto & v : vs)
            if (why.empty())
                why = load_vec(ix, p + v.name, v.n, a, v.out);
    }
    return why;
}

//------------------------------------------------------------
//Func : image_adapter
//  in: img
// out: the adapter record of the image (QML_WEIGHT_IMAGE_ADAPTER: the merged LoRA's file name and fingerprint), "" without one
//------------------------------------------------------------
std::string image_adapter(const qml_weight_image_t * img)
{
    for (uint32_t i = 0; i < img->header.n_tensors; i++)
        if (!strncmp(img->table[i].name, QML_WEIGHT_IMAGE_ADAPTER, sizeof img->table[i].name) && img->table[i].n_bytes < 4096)
        {
            std::string r(img->table[i].n_bytes, '\0');
            return qml_weight_image_read(img, img->table[i].file_offset, &r[0], r.size()) == QML_OK ? r : "?";
        }
    return "";
}

//------------------------------------------------------------
//Func : read_image
//an expert's weight image into its pinned host image: each tensor of this code's layout read from the image to its place (its
//type and size checked), then a LoRA's deltas merged into the bf16 weights (each weight to fp32, + s x up . down, rounded to
//bf16 again)
//  in: m (the layout's sizes); img; ix (image_entries); host — m->bytes; lora (or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string read_image(wan_dit * m, const qml_weight_image_t * img, const std::map<std::string, qml_st_entry_t> & ix, uint8_t * host,
                       const std::map<std::string, qml_st_entry_t> * lora)
{
    std::vector<qml_tensor_desc_t> mine;
    std::vector<lin_place_t> lins;
    arena_t a;
    a.table = &mine, a.lins = &lins;
    std::string why = load_expert(m, ix, a, nullptr);
    if (!why.empty())
        return why;
    if (a.at != m->bytes)
        return "not the first expert's shapes";
    std::map<std::string, const qml_tensor_desc_t *> by_name;
    for (uint32_t i = 0; i < img->header.n_tensors; i++)
        by_name[std::string(img->table[i].name, strnlen(img->table[i].name, sizeof img->table[i].name))] = &img->table[i];
    std::vector<const qml_tensor_desc_t *> src(mine.size());
    for (size_t i = 0; i < mine.size(); i++)
    {
        auto it = by_name.find(mine[i].name);
        if (it == by_name.end() || it->second->dtype != mine[i].dtype || it->second->n_bytes != mine[i].n_bytes)
            return std::string(mine[i].name) + ": not in the image as this engine keeps it (make the image again with qml_convert)";
        src[i] = it->second;
    }
    std::atomic<size_t> next { 0 };
    std::atomic<bool> bad { false };
    std::vector<std::thread> th;
    for (unsigned t = 0; t < 8; t++)
        th.emplace_back([&] {
            for (size_t i; !bad && (i = next.fetch_add(1)) < mine.size();)
                if (qml_weight_image_read(img, src[i]->file_offset, host + mine[i].file_offset, mine[i].n_bytes) != QML_OK)
                    bad = true;
        });
    for (std::thread & x : th)
        x.join();
    if (bad)
        return "image read";
    for (const lin_place_t & l : lins)
    {
        if (!lora || lora->find("diffusion_model." + l.name + ".lora_down.weight") == lora->end())
            continue;
        uint16_t * w = at_of<uint16_t>(host, l.off);
        std::vector<float> v(QML_CAST(size_t, l.n) * l.k);
        for (size_t i = 0; i < v.size(); i++)
        {
            const uint32_t u = QML_CAST(uint32_t, w[i]) << 16;
            memcpy(&v[i], &u, 4);
        }
        why = lora_add(lora, l.name, l.k, v);
        if (!why.empty())
            return why;
        for (size_t i = 0; i < v.size(); i++)
            w[i] = bf_bits(v[i]);
    }
    return "";
}

//------------------------------------------------------------
//Func : point_at
//the offsets load_expert left in lin_t / block_t made device pointers into m->dev
//  in: m
// out: none
//------------------------------------------------------------
void point_at(wan_dit * m)
{
    auto fix = [m](auto *& p) { p = at_of<std::remove_pointer_t<std::remove_reference_t<decltype(p)>>>(m->dev, QML_PTR_CAST(size_t, p)); };
    for (lin_t * l : { &m->pe, &m->te0, &m->te2, &m->tm0, &m->tm2, &m->tp, &m->hd })
        fix(l->w), fix(l->b);
    fix(m->head_mod);
    for (block_t & b : m->blk)
    {
        for (lin_t * l : { &b.qkv, &b.o, &b.cq, &b.ckv, &b.co, &b.f1, &b.f2 })
            fix(l->w), fix(l->b);
        for (float ** p : { &b.nq, &b.nk, &b.cnq, &b.cnk, &b.n3w, &b.n3b, &b.mod })
            fix(*p);
    }
}

//------------------------------------------------------------
//Func : use_context
//the cache slot of a context for the expert on the device: made when neither slot holds it (text_embedding: Linear, GELU tanh,
//Linear on the zero-padded 512 rows; every block's cross keys (K, RMS norm) and values (V) as f16), the older slot replaced
//  in: m; ctx [n_ctx][4096]; n_ctx; out (out) — the slot
// out: empty, or what failed
//------------------------------------------------------------
std::string use_context(wan_dit * m, const float * ctx, uint32_t n_ctx, ctx_t ** out)
{
    const size_t nv = QML_CAST(size_t, n_ctx) * k_text;
    m->calls++;
    for (ctx_t & c : m->ctx)
        if (c.expert == m->cur && c.rows.size() == nv && std::equal(c.rows.begin(), c.rows.end(), ctx))
        {
            c.used = m->calls, *out = &c;
            return "";
        }
    ctx_t & w = m->ctx[0].used <= m->ctx[1].used ? m->ctx[0] : m->ctx[1];   // the older slot
    std::vector<uint16_t> h(QML_CAST(size_t, k_text_len) * k_text, 0);
    for (size_t i = 0; i < nv; i++)
        h[i] = bf_bits(ctx[i]);
    if (cudaMemcpyAsync(m->cb, h.data(), h.size() * 2, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "context copy";
    const uint64_t r = k_text_len;
    if (!run_gemm(m, m->te0, m->cb, k_text_len, k_text_len, m->acc))
        return "text embedding GEMM";
    gelu_k<<<grid_of(r * k_dim), 256, 0, m->st>>>(m->acc, m->te0.b, k_dim, r, m->xb);
    if (!run_gemm(m, m->te2, m->xb, k_text_len, k_text_len, m->acc))
        return "text embedding GEMM";
    bias_k<<<grid_of(r * k_dim), 256, 0, m->st>>>(m->acc, m->te2.b, k_dim, r, nullptr, m->ce);
    for (uint32_t i = 0; i < k_layers; i++)
    {
        const block_t & b = m->blk[i];
        __half * kp = w.kv + QML_CAST(size_t, i) * 2 * k_text_len * k_dim, * vp = kp + QML_CAST(size_t, k_text_len) * k_dim;
        if (!run_gemm(m, b.ckv, m->ce, k_text_len, k_text_len, m->acc))
            return "cross K / V GEMM";
        rmsrope_k<<<k_text_len, k_nt, 0, m->st>>>(m->acc, 2 * k_dim, b.ckv.b, b.cnk, nullptr, kp);
        rmsrope_k<<<k_text_len, k_nt, 0, m->st>>>(m->acc + k_dim, 2 * k_dim, b.ckv.b + k_dim, nullptr, nullptr, vp);
    }
    w.rows.assign(ctx, ctx + nv), w.expert = m->cur, w.used = m->calls;
    *out = &w;
    return cudaGetLastError() == cudaSuccess ? "" : "context kernels";
}

//------------------------------------------------------------
//Func : make_rope
//the RoPE table of a grid: per patch (f, h, w) and pair p of a head, cos / sin of pos x 10000^(-2 j / D) (time pairs 0 .. 21
//over D 44 with pos f; height pairs 22 .. 42 and width pairs 43 .. 63 over D 42 with pos h / w), from float64 as the reference
//  in: m; F, H, W (latent sizes)
// out: empty, or what failed
//------------------------------------------------------------
std::string make_rope(wan_dit * m, uint32_t F, uint32_t H, uint32_t W)
{
    const uint32_t hp = H / 2, wp = W / 2, L = F * hp * wp;
    std::vector<float> t(QML_CAST(size_t, L) * k_pairs * 2);
    for (uint32_t l = 0; l < L; l++)
    {
        const uint32_t f = l / (hp * wp), h = (l / wp) % hp, w = l % wp;
        for (uint32_t p = 0; p < k_pairs; p++)
        {
            double pos, inv;
            if (p < 22)
                pos = f, inv = std::pow(10000.0, -2.0 * p / 44.0);
            else if (p < 43)
                pos = h, inv = std::pow(10000.0, -2.0 * (p - 22) / 42.0);
            else
                pos = w, inv = std::pow(10000.0, -2.0 * (p - 43) / 42.0);
            const double a = pos * inv;
            t[(QML_CAST(size_t, l) * k_pairs + p) * 2] = QML_CAST(float, std::cos(a)), t[(QML_CAST(size_t, l) * k_pairs + p) * 2 + 1] = QML_CAST(float, std::sin(a));
        }
    }
    if (cudaMemcpy(m->cs, t.data(), t.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "RoPE table copy";
    m->cs_f = F, m->cs_h = H, m->cs_w = W;
    return "";
}
} // namespace

//------------------------------------------------------------
//Func : wan_open
//  in: dirs; device; max_tokens; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_open(const std::vector<std::string> & dirs, int device, uint32_t max_tokens, wan_dit ** out, const wan_dit * share,
                     const std::vector<std::string> & loras, bool attn_i8)
{
    *out = nullptr;
    if (!max_tokens || dirs.empty() || (share && share->host.size() != dirs.size()) || (!loras.empty() && loras.size() != dirs.size()))
        return "max_tokens, experts, LoRAs";
    wan_dit * m = new wan_dit();
    m->device = device, m->max_l = max_tokens;
    std::string why;
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "device stream";
    // the layout from the first expert's shapes, then each expert read into its pinned host image
    // an expert folder with a weight image (model.qimg: qml_convert, wan_weights) is read from it, else from its safetensors
    std::vector<std::map<std::string, qml_st_entry_t>> ix(dirs.size());
    std::vector<qml_weight_image_t *> imgs(dirs.size(), nullptr);
    for (size_t k = 0; k < dirs.size() && why.empty(); k++)
    {
        struct stat st;
        const std::string ip = dirs[k] + "/model.qimg";
        if (stat(ip.c_str(), &st) == 0)
        {
            if (qml_weight_image_open(ip.c_str(), &imgs[k]) != QML_OK)
                why = ip + ": " + qml_last_error_detail();
            else
                image_entries(imgs[k], ip, ix[k]);
        }
        else if (!qml_st_index(dirs[k], ix[k]))
            why = dirs[k] + ": safetensors index";
    }
    std::vector<std::map<std::string, qml_st_entry_t>> lix(loras.size());
    for (size_t k = 0; k < loras.size() && why.empty() && !share; k++)
        if (!loras[k].empty() && !lora_index(loras[k], lix[k]))
            why = loras[k] + ": safetensors header";
    arena_t a;
    if (why.empty())
        why = load_expert(m, ix[0], a, nullptr);
    m->bytes = a.at;
    if (why.empty() && share && share->bytes != m->bytes)
        why = "the shared experts' layout";
    if (share)
        m->host = share->host, m->own_host = false;
    else
        m->host.assign(dirs.size(), nullptr);
    for (size_t k = 0; k < dirs.size() && why.empty() && !share; k++)
    {
        if (cudaHostAlloc(&m->host[k], m->bytes, cudaHostAllocPortable) != cudaSuccess)
        {
            m->host[k] = nullptr;
            why = "pinned host memory for the experts";
            break;
        }
        const std::map<std::string, qml_st_entry_t> * lk = k < lix.size() && !lix[k].empty() ? &lix[k] : nullptr;
        if (imgs[k])
        {
            if (lk && !image_adapter(imgs[k]).empty())
            {
                why = dirs[k] + ": its image has an adapter merged already (" + image_adapter(imgs[k]) + ")";
                continue;
            }
            why = read_image(m, imgs[k], ix[k], m->host[k], lk);
            if (!why.empty())
                why = dirs[k] + ": " + why;
            continue;
        }
        arena_t f;
        f.dry = false, f.host = m->host[k];
        why = load_expert(m, ix[k], f, lk);
        if (why.empty() && f.at != m->bytes)
            why = dirs[k] + ": not the first expert's shapes";
        else if (!why.empty())
            why = dirs[k] + ": " + why;
    }
    for (qml_weight_image_t * x : imgs)
        qml_weight_image_close(x);
    if (why.empty() && cudaMalloc(&m->dev, m->bytes) != cudaSuccess)
        why = "expert weights (device memory)";
    if (why.empty())
        point_at(m);
    // pass buffers for max_tokens rows (the GEMM output for the widest: QKV 3 dim), the context slots
    const size_t L = max_tokens;
    if (why.empty() &&
        (cudaMalloc(&m->x, L * k_dim * 4) != cudaSuccess || cudaMalloc(&m->acc, std::max<size_t>(L, k_text_len) * 3 * k_dim * 4) != cudaSuccess ||
         cudaMalloc(&m->cs, L * k_pairs * 2 * 4) != cudaSuccess || cudaMalloc(&m->hy, L * k_dim * 4) != cudaSuccess ||
         cudaMalloc(&m->xb, std::max<size_t>(L, k_text_len) * k_ffn * 2) != cudaSuccess || cudaMalloc(&m->qh, L * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->kh, L * k_dim * 2) != cudaSuccess || cudaMalloc(&m->vh, L * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->oh, L * k_dim * 2) != cudaSuccess || cudaMalloc(&m->tf, k_freq * 4) != cudaSuccess || cudaMalloc(&m->t1, k_dim * 4) != cudaSuccess ||
         cudaMalloc(&m->e, k_dim * 4) != cudaSuccess || cudaMalloc(&m->e0, 6 * k_dim * 4) != cudaSuccess ||
         cudaMalloc(&m->cb, QML_CAST(size_t, k_text_len) * k_text * 2) != cudaSuccess || cudaMalloc(&m->ce, QML_CAST(size_t, k_text_len) * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->ctx[0].kv, QML_CAST(size_t, k_layers) * 2 * k_text_len * k_dim * 2) != cudaSuccess ||
         cudaMalloc(&m->ctx[1].kv, QML_CAST(size_t, k_layers) * 2 * k_text_len * k_dim * 2) != cudaSuccess))
        why = "pass buffers (device memory)";
    // attention plans: self L x L, cross L x 512; packed rows [n][40][128] f16
    if (why.empty())
    {
        qml_attention_sdpa_params_t sp{};
        sp.hq = sp.hkv = k_heads, sp.d = k_hd, sp.max_q = max_tokens, sp.max_kv = max_tokens, sp.kv_row = k_dim, sp.kv_head = k_hd;
        sp.scale = 1.f / std::sqrt(QML_CAST(float, k_hd)), sp.full = 1;
        if (qml_attention_sdpa_create(&sp, &m->sa) != QML_TENSOR_OK)
            why = "self-attention plan (cuDNN)";
        sp.max_kv = k_text_len;
        if (why.empty() && qml_attention_sdpa_create(&sp, &m->ca) != QML_TENSOR_OK)
            why = "cross-attention plan (cuDNN)";
    }
    if (why.empty() && attn_i8)
        why = gattn_create(k_heads, max_tokens, max_tokens, &m->ga);
    if (why.empty())
        why = wan_use(m, 0);
    if (!why.empty())
    {
        wan_close(m);
        return why;
    }
    *out = m;
    return "";
}

//------------------------------------------------------------
//Func : wan_use
//  in: m; k
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_use(wan_dit * m, uint32_t k)
{
    if (!m || k >= m->host.size())
        return "expert index";
    if (m->cur == QML_CAST(int, k))
        return "";
    cudaSetDevice(m->device);
    if (cudaMemcpyAsync(m->dev, m->host[k], m->bytes, cudaMemcpyHostToDevice, m->st) != cudaSuccess || cudaStreamSynchronize(m->st) != cudaSuccess)
        return "expert copy to the device";
    m->cur = QML_CAST(int, k);
    return "";
}

//------------------------------------------------------------
//Func : wan_close
//  in: m
// out: none
//------------------------------------------------------------
void wan_close(wan_dit * m)
{
    if (!m)
        return;
    cudaSetDevice(m->device);
    for (uint32_t i = 0; i < k_layers; i++)
    {
        if (m->ev_push[i])
            cudaEventDestroy(m->ev_push[i]);
        if (m->ev_attn[i])
            cudaEventDestroy(m->ev_attn[i]);
    }
    for (auto & p : m->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    qml_attention_sdpa_destroy(m->sa);
    qml_attention_sdpa_destroy(m->sp);
    gattn_destroy(m->ga);
    qml_attention_sdpa_destroy(m->ca);
    for (void * p : { QML_PTR_CAST(void *, m->dev), QML_PTR_CAST(void *, m->x), QML_PTR_CAST(void *, m->acc), QML_PTR_CAST(void *, m->cs),
                      QML_PTR_CAST(void *, m->hy), QML_PTR_CAST(void *, m->xb), QML_PTR_CAST(void *, m->qh), QML_PTR_CAST(void *, m->kh),
                      QML_PTR_CAST(void *, m->vh), QML_PTR_CAST(void *, m->oh), QML_PTR_CAST(void *, m->tf), QML_PTR_CAST(void *, m->t1),
                      QML_PTR_CAST(void *, m->e), QML_PTR_CAST(void *, m->e0), QML_PTR_CAST(void *, m->cb), QML_PTR_CAST(void *, m->ce),
                      QML_PTR_CAST(void *, m->ctx[0].kv), QML_PTR_CAST(void *, m->ctx[1].kv) })
        cudaFree(p);
    for (uint8_t * h : m->host)
        if (m->own_host)
            cudaFreeHost(h);
    if (m->st)
        cudaStreamDestroy(m->st);
    delete m;
}

namespace
{
//------------------------------------------------------------
//Func : fwd_begin
//a pass's start on rows r0 .. r0 + n of the L patches: the context's cache slot, the RoPE table, the timestep embedding, the
//patch embedding of those rows into x (rows from 0)
//  in: m; x [16][F][H][W] (device); F, H, W; t; ctx, n_ctx; r0, n; c (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string fwd_begin(wan_dit * m, const float * x, uint32_t F, uint32_t H, uint32_t W, float t, const float * ctx, uint32_t n_ctx, uint32_t r0, uint32_t n,
                      ctx_t ** c)
{
    cudaSetDevice(m->device);
    std::string why = use_context(m, ctx, n_ctx, c);
    if (why.empty() && (m->cs_f != F || m->cs_h != H || m->cs_w != W))
        why = make_rope(m, F, H, W);
    if (!why.empty())
        return why;
    // timestep: sinusoid [cos | sin] of t (float64 as the reference), time_embedding (Linear, SiLU, Linear) -> e, time_projection
    // (SiLU, Linear) -> e0 [6][dim], fp32
    std::vector<float> tf(k_freq);
    for (uint32_t i = 0; i < k_freq / 2; i++)
    {
        const double a = QML_CAST(double, t) * std::pow(10000.0, -QML_CAST(double, i) / (k_freq / 2));
        tf[i] = QML_CAST(float, std::cos(a)), tf[i + k_freq / 2] = QML_CAST(float, std::sin(a));
    }
    cudaMemcpyAsync(m->tf, tf.data(), k_freq * 4, cudaMemcpyHostToDevice, m->st);
    mv_k<<<(k_dim + 7) / 8, 256, 0, m->st>>>(m->tm0.w, m->tm0.b, m->tf, m->t1, k_dim, k_freq, 0, 1);
    mv_k<<<(k_dim + 7) / 8, 256, 0, m->st>>>(m->tm2.w, m->tm2.b, m->t1, m->e, k_dim, k_dim, 0, 0);
    mv_k<<<(6 * k_dim + 7) / 8, 256, 0, m->st>>>(m->tp.w, m->tp.b, m->e, m->e0, 6 * k_dim, k_dim, 1, 0);
    // patches -> x (the Conv3d as a GEMM over the 64 values of a patch, its output rounded to bf16)
    const uint32_t L = F * (H / 2) * (W / 2);
    patch_k<<<grid_of(QML_CAST(uint64_t, L) * k_patch), 256, 0, m->st>>>(x, F, H, W, m->xb);
    if (!run_gemm(m, m->pe, m->xb + QML_CAST(size_t, r0) * k_patch, n, m->max_l, m->acc))
        return "patch GEMM";
    bias_k<<<grid_of(QML_CAST(uint64_t, n) * k_dim), 256, 0, m->st>>>(m->acc, m->pe.b, k_dim, n, m->x, nullptr);
    return "";
}

//------------------------------------------------------------
//Func : blk_qkv
//block i's self-attention inputs for rows r0 .. r0 + n: q into qh (rows from 0), k and v into kh / vh at rows r0 ..
//  in: m; i; r0, n
// out: empty, or what failed
//------------------------------------------------------------
std::string blk_qkv(wan_dit * m, uint32_t i, uint32_t r0, uint32_t n)
{
    const block_t & b = m->blk[i];
    const size_t ro = QML_CAST(size_t, r0) * k_dim, rc = QML_CAST(size_t, r0) * k_pairs * 2;
    // self-attention (the first block's LayerNorm output rounded to bf16: its input is the patch embedding's bf16 tensor)
    modln_k<<<n, k_nt, 0, m->st>>>(m->x, b.mod, m->e0, k_dim, 0, 1, nullptr, nullptr, i == 0 ? 1 : 0, m->xb, nullptr);
    if (!run_gemm(m, b.qkv, m->xb, n, m->max_l, m->acc))
        return "QKV GEMM";
    rmsrope_k<<<n, k_nt, 0, m->st>>>(m->acc, 3 * k_dim, b.qkv.b, b.nq, m->cs + rc, m->qh);
    rmsrope_k<<<n, k_nt, 0, m->st>>>(m->acc + k_dim, 3 * k_dim, b.qkv.b + k_dim, b.nk, m->cs + rc, m->kh + ro);
    rmsrope_k<<<n, k_nt, 0, m->st>>>(m->acc + 2 * k_dim, 3 * k_dim, b.qkv.b + 2 * k_dim, nullptr, nullptr, m->vh + ro);
    return "";
}

//------------------------------------------------------------
//Func : blk_rest
//block i from the self-attention on (rows r0 .. r0 + n against all L keys in kh / vh): attention, O, cross-attention, FFN
//  in: m; i; c — the context; n; L; sa — the self-attention plan (max_q n or more, max_kv L or more); ev — recorded after the
//      self-attention (its reads of kh / vh done), or NULL
// out: empty, or what failed
//------------------------------------------------------------
std::string blk_rest(wan_dit * m, uint32_t i, const ctx_t * c, uint32_t n, uint32_t L, qml_attention_sdpa_t * sa, cudaEvent_t ev)
{
    const block_t & b = m->blk[i];
    const uint64_t rows = n;
    const __half * ck = c->kv + QML_CAST(size_t, i) * 2 * k_text_len * k_dim, * cv = ck + QML_CAST(size_t, k_text_len) * k_dim;
    if (m->ga)
    {
        const std::string e = gattn_run(m->ga, m->qh, m->kh, m->vh, m->oh, n, L, k_dim, 1.f / std::sqrt(QML_CAST(float, k_hd)), m->st);
        if (!e.empty())
            return "self-attention: " + e;
    }
    else if (qml_attention_sdpa_prefill_h(sa, m->qh, m->kh, m->vh, m->oh, n, L, m->st) != QML_TENSOR_OK)
        return "self-attention";
    if (ev)
        cudaEventRecord(ev, m->st);
    h2b_k<<<grid_of(rows * k_dim), 256, 0, m->st>>>(m->oh, rows * k_dim, m->xb);
    if (!run_gemm(m, b.o, m->xb, n, m->max_l, m->acc))
        return "O GEMM";
    resid_k<<<grid_of(rows * k_dim), 256, 0, m->st>>>(m->x, m->acc, b.o.b, b.mod, m->e0, 2, rows);
    // cross-attention to the context (norm3 with its affine weights; no gate)
    modln_k<<<n, k_nt, 0, m->st>>>(m->x, nullptr, nullptr, 0, 0, 0, b.n3w, b.n3b, 0, m->xb, nullptr);
    if (!run_gemm(m, b.cq, m->xb, n, m->max_l, m->acc))
        return "cross Q GEMM";
    rmsrope_k<<<n, k_nt, 0, m->st>>>(m->acc, k_dim, b.cq.b, b.cnq, nullptr, m->qh);
    if (qml_attention_sdpa_prefill_h(m->ca, m->qh, ck, cv, m->oh, n, k_text_len, m->st) != QML_TENSOR_OK)
        return "cross-attention";
    h2b_k<<<grid_of(rows * k_dim), 256, 0, m->st>>>(m->oh, rows * k_dim, m->xb);
    if (!run_gemm(m, b.co, m->xb, n, m->max_l, m->acc))
        return "cross O GEMM";
    resid_k<<<grid_of(rows * k_dim), 256, 0, m->st>>>(m->x, m->acc, b.co.b, nullptr, nullptr, 0, rows);
    // FFN
    modln_k<<<n, k_nt, 0, m->st>>>(m->x, b.mod, m->e0, k_dim, 3, 4, nullptr, nullptr, 0, m->xb, nullptr);
    if (!run_gemm(m, b.f1, m->xb, n, m->max_l, m->acc))
        return "FFN up GEMM";
    gelu_k<<<grid_of(rows * k_ffn), 256, 0, m->st>>>(m->acc, b.f1.b, k_ffn, rows, m->xb);
    if (!run_gemm(m, b.f2, m->xb, n, m->max_l, m->acc))
        return "FFN down GEMM";
    resid_k<<<grid_of(rows * k_dim), 256, 0, m->st>>>(m->x, m->acc, b.f2.b, b.mod, m->e0, 5, rows);
    return "";
}

//------------------------------------------------------------
//Func : fwd_end
//the head of rows r0 .. r0 + n: LayerNorm x (1 + (mod1 + e)) + (mod0 + e), fp32, then its fp32 linear into the latent layout
//(those rows' places of out)
//  in: m; F, H, W; r0, n; out
// out: none
//------------------------------------------------------------
void fwd_end(wan_dit * m, uint32_t F, uint32_t H, uint32_t W, uint32_t r0, uint32_t n, float * out)
{
    modln_k<<<n, k_nt, 0, m->st>>>(m->x, m->head_mod, m->e, 0, 0, 1, nullptr, nullptr, 0, nullptr, m->hy);
    head_k<<<n, k_nt, 0, m->st>>>(m->hy, m->hd.w, m->hd.b, F, H, W, r0, out);
}

//------------------------------------------------------------
//Func : forward_split
//one pass over two instances (two GPUs, the same expert on both): instance g computes the rows of its half of the L patches;
//per block each sends its K / V rows into the other's kh / vh (after the other's previous self-attention read them) and
//waits for the other's rows before its self-attention against all L keys. Each out gets its rows' places and zeros elsewhere
//  in: ms — two instances; x — the latent on each device; F, H, W; t; ctx, n_ctx; out — the prediction on each device
// out: empty, or what failed
//------------------------------------------------------------
std::string forward_split(wan_dit * const ms[2], float * const x[2], uint32_t F, uint32_t H, uint32_t W, float t, const float * ctx, uint32_t n_ctx,
                          float * const out[2])
{
    const uint32_t L = F * (H / 2) * (W / 2), r0[2] = { 0, L / 2 }, n[2] = { L / 2, L - L / 2 };
    ctx_t * c[2] = { nullptr, nullptr };
    std::string why;
    for (int g = 0; g < 2 && why.empty(); g++)
    {
        wan_dit * m = ms[g];
        cudaSetDevice(m->device);
        for (uint32_t i = 0; i < k_layers && why.empty(); i++)
            if ((!m->ev_push[i] && cudaEventCreateWithFlags(&m->ev_push[i], cudaEventDisableTiming) != cudaSuccess) ||
                (!m->ev_attn[i] && cudaEventCreateWithFlags(&m->ev_attn[i], cudaEventDisableTiming) != cudaSuccess))
                why = "events";
        // the self-attention plan of this split (the full one would compute all max_q query rows)
        if (why.empty() && !m->ga && (m->sp_q != n[g] || m->sp_kv != L))
        {
            qml_attention_sdpa_destroy(m->sp);
            m->sp = nullptr, m->sp_q = m->sp_kv = 0;
            qml_attention_sdpa_params_t sp{};
            sp.hq = sp.hkv = k_heads, sp.d = k_hd, sp.max_q = n[g], sp.max_kv = L, sp.kv_row = k_dim, sp.kv_head = k_hd;
            sp.scale = 1.f / std::sqrt(QML_CAST(float, k_hd)), sp.full = 1;
            if (qml_attention_sdpa_create(&sp, &m->sp) != QML_TENSOR_OK)
                why = "split self-attention plan (cuDNN)";
            else
                m->sp_q = n[g], m->sp_kv = L;
        }
        if (why.empty())
            why = fwd_begin(m, x[g], F, H, W, t, ctx, n_ctx, r0[g], n[g], &c[g]);
    }
    const size_t kb = QML_CAST(size_t, k_dim) * 2;   // bytes of one K / V row
    for (uint32_t i = 0; i < k_layers && why.empty(); i++)
    {
        for (int g = 0; g < 2 && why.empty(); g++)
        {
            cudaSetDevice(ms[g]->device);
            why = blk_qkv(ms[g], i, r0[g], n[g]);
        }
        for (int g = 0; g < 2 && why.empty(); g++)
        {
            wan_dit * m = ms[g], * o = ms[1 - g];
            cudaSetDevice(m->device);
            if (i > 0)
                cudaStreamWaitEvent(m->st, o->ev_attn[i - 1], 0);
            if (cudaMemcpyPeerAsync(o->kh + QML_CAST(size_t, r0[g]) * k_dim, o->device, m->kh + QML_CAST(size_t, r0[g]) * k_dim, m->device, n[g] * kb, m->st) !=
                    cudaSuccess ||
                cudaMemcpyPeerAsync(o->vh + QML_CAST(size_t, r0[g]) * k_dim, o->device, m->vh + QML_CAST(size_t, r0[g]) * k_dim, m->device, n[g] * kb, m->st) !=
                    cudaSuccess ||
                cudaEventRecord(m->ev_push[i], m->st) != cudaSuccess)
                why = "K / V rows to the other GPU";
        }
        for (int g = 0; g < 2 && why.empty(); g++)
        {
            wan_dit * m = ms[g];
            cudaSetDevice(m->device);
            cudaStreamWaitEvent(m->st, ms[1 - g]->ev_push[i], 0);
            why = blk_rest(m, i, c[g], n[g], L, m->sp, m->ev_attn[i]);
        }
    }
    for (int g = 0; g < 2 && why.empty(); g++)
    {
        wan_dit * m = ms[g];
        cudaSetDevice(m->device);
        cudaMemsetAsync(out[g], 0, QML_CAST(size_t, k_lat) * F * H * W * 4, m->st);
        fwd_end(m, F, H, W, r0[g], n[g], out[g]);
    }
    for (int g = 0; g < 2; g++)
    {
        cudaSetDevice(ms[g]->device);
        if ((cudaStreamSynchronize(ms[g]->st) != cudaSuccess || cudaGetLastError() != cudaSuccess) && why.empty())
            why = "kernels";
    }
    return why;
}
} // namespace

//------------------------------------------------------------
//Func : wan_forward
//  in: m; x; F, H, W; t; ctx; n_ctx; out
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_forward(wan_dit * m, const float * x, uint32_t F, uint32_t H, uint32_t W, float t, const float * ctx, uint32_t n_ctx, float * out)
{
    const uint32_t L = F * (H / 2) * (W / 2);
    if (!m || m->cur < 0 || !x || !out || !ctx || !F || H % 2 || W % 2 || !L || L > m->max_l || !n_ctx || n_ctx > k_text_len)
        return "arguments (F, H, W within max_tokens; 1 .. 512 context rows)";
    ctx_t * c = nullptr;
    std::string why = fwd_begin(m, x, F, H, W, t, ctx, n_ctx, 0, L, &c);
    for (uint32_t i = 0; i < k_layers && why.empty(); i++)
    {
        why = blk_qkv(m, i, 0, L);
        if (why.empty())
            why = blk_rest(m, i, c, L, L, m->sa, nullptr);
    }
    if (!why.empty())
        return why;
    fwd_end(m, F, H, W, 0, L, out);
    if (cudaStreamSynchronize(m->st) != cudaSuccess || cudaGetLastError() != cudaSuccess)
        return "kernels";
    return "";
}

namespace
{
//------------------------------------------------------------
//Func : solve2
//the 2 x 2 system R r = b in fp32 with partial pivoting (as LAPACK sgesv for the UniPC corrector)
//  in: R (row-major), b; r (out)
// out: none
//------------------------------------------------------------
void solve2(const float R[4], const float b[2], float r[2])
{
    float a00 = R[0], a01 = R[1], a10 = R[2], a11 = R[3], b0 = b[0], b1 = b[1];
    if (std::fabs(a10) > std::fabs(a00))
        std::swap(a00, a10), std::swap(a01, a11), std::swap(b0, b1);
    const float l = a10 / a00, u11 = a11 - l * a01, y1 = b1 - l * b0;
    r[1] = y1 / u11, r[0] = (b0 - a01 * r[1]) / a00;
}

//------------------------------------------------------------
//Func : lambda_of
//  in: sigma
// out: log(1 - sigma) - log(sigma) in fp32 (the UniPC half log-SNR of a flow sigma)
//------------------------------------------------------------
float lambda_of(float sigma)
{
    return std::log(1.f - sigma) - std::log(sigma);
}

//------------------------------------------------------------
//Func : coef_of
//the UniPC bh2 terms of a step from lambda_s0 to lambda_t: hh = -h, h_phi_1 = expm1(hh), B_h = expm1(hh), and b_1, b_2 of the
//order conditions (fp32, the reference's sequence)
//  in: h; hp1, bh, b (out)
// out: none
//------------------------------------------------------------
void coef_of(float h, float & hp1, float & bh, float b[2])
{
    const float hh = -h;
    hp1 = std::expm1(hh), bh = std::expm1(hh);
    float hpk = hp1 / hh - 1.f, fact = 1.f;
    for (int i = 1; i <= 2; i++)
    {
        b[i - 1] = hpk * fact / bh;
        fact *= QML_CAST(float, i + 1);
        hpk = hpk / hh - 1.f / fact;
    }
}
} // namespace

//------------------------------------------------------------
//Func : wan_sample
//  in: m; latent; F, H, W; cond, n_cond; null, n_null; steps; shift; guide_hi, guide_lo; boundary; step_s
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_sample(const std::vector<wan_dit *> & ms, float * latent, uint32_t F, uint32_t H, uint32_t W, const float * cond, uint32_t n_cond,
                       const float * null, uint32_t n_null, uint32_t steps, float shift, float guide_hi, float guide_lo, float boundary,
                       std::vector<double> * step_s)
{
    if (ms.empty() || ms.size() > 2 || !ms[0] || (ms.size() == 2 && !ms[1]) || !latent || !steps || ms[0]->host.size() < 2)
        return "arguments (one or two instances; two experts: high noise, low noise)";
    const size_t n = QML_CAST(size_t, k_lat) * F * H * W;
    // the schedule (FlowUniPCMultistepScheduler: sigma_max = fp32(0.999), sigma_min 0, shift, timesteps truncated, sigmas fp32 and 0)
    const double smax = QML_CAST(double, QML_CAST(float, 0.999)), smin = 0.0;
    std::vector<float> sig(steps + 1);
    std::vector<int64_t> ts(steps);
    for (uint32_t i = 0; i < steps; i++)
    {
        const double s = smax + QML_CAST(double, i) * ((smin - smax) / QML_CAST(double, steps));   // numpy linspace: start + i step
        const double v = QML_CAST(double, shift) * s / (1.0 + (QML_CAST(double, shift) - 1.0) * s);
        ts[i] = QML_CAST(int64_t, v * 1000.0), sig[i] = QML_CAST(float, v);
    }
    sig[steps] = 0.f;
    // per instance: the latent and the prediction on its device; with two the prompt pass on the first, the negative prompt's on
    // the second at the same time
    const size_t ni = ms.size();
    std::vector<float *> dx(ni, nullptr), dy(ni, nullptr);
    std::string why;
    for (size_t k = 0; k < ni && why.empty(); k++)
        if (cudaSetDevice(ms[k]->device) != cudaSuccess || cudaMalloc(&dx[k], n * 4) != cudaSuccess || cudaMalloc(&dy[k], n * 4) != cudaSuccess)
            why = "sampler buffers";
    std::vector<float> x(latent, latent + n), vc(n), vu(n), x0(n), last(n), mo[2] = { std::vector<float>(n), std::vector<float>(n) };
    int lower = 0, order = 0;
    for (uint32_t i = 0; i < steps && why.empty(); i++)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const float t = QML_CAST(float, ts[i]);
        const bool hi = QML_CAST(double, ts[i]) >= QML_CAST(double, boundary) * 1000.0;
        // one pass: instance k's expert, the latent onto its device, the prediction back into v
        auto pass = [&](size_t k, const float * ctx, uint32_t nc, std::vector<float> & v) -> std::string {
            wan_dit * m = ms[k];
            std::string e = wan_use(m, hi ? 0 : 1);
            if (e.empty() && (cudaSetDevice(m->device) != cudaSuccess || cudaMemcpy(dx[k], x.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess))
                e = "latent copy";
            if (e.empty())
                e = wan_forward(m, dx[k], F, H, W, t, ctx, nc, dy[k]);
            if (e.empty() && cudaMemcpy(v.data(), dy[k], n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                e = "prediction copy";
            return e;
        };
        if (ni == 2)
        {
            std::string e1;
            std::thread th([&] { e1 = pass(1, null, n_null, vu); });
            why = pass(0, cond, n_cond, vc);
            th.join();
            if (why.empty())
                why = e1;
        }
        else
        {
            why = pass(0, cond, n_cond, vc);
            if (why.empty())
                why = pass(0, null, n_null, vu);
        }
        if (!why.empty())
            break;
        // guidance, then x0 = x - sigma v (convert_model_output, flow prediction)
        const float g = hi ? guide_hi : guide_lo, s0 = sig[i];
        for (size_t j = 0; j < n; j++)
        {
            const float v = vu[j] + g * (vc[j] - vu[j]);
            x0[j] = x[j] - s0 * v;
        }
        // corrector (UniC, the previous step's order) on x
        if (i > 0)
        {
            const float lt = lambda_of(sig[i]), ls0 = lambda_of(sig[i - 1]), h = lt - ls0, at = 1.f - sig[i];
            float hp1, bh, b[2], rc[2] = { 0.5f, 0.f };
            coef_of(h, hp1, bh, b);
            float rk = 0.f;
            if (order != 1)
            {
                rk = (lambda_of(sig[i - 2]) - ls0) / h;
                const float R[4] = { 1.f, 1.f, rk, 1.f };
                solve2(R, b, rc);
            }
            const float a = sig[i] / sig[i - 1], c = at * hp1, d = at * bh;
            const std::vector<float> & m0 = mo[1], & m1 = mo[0];
            for (size_t j = 0; j < n; j++)
            {
                const float xt = a * last[j] - c * m0[j];
                const float corr = order == 1 ? 0.f : rc[0] * ((m1[j] - m0[j]) / rk);
                const float d1t = x0[j] - m0[j];
                x[j] = xt - d * (corr + (order == 1 ? rc[0] : rc[1]) * d1t);
            }
        }
        std::swap(mo[0], mo[1]);
        mo[1] = x0;
        order = std::min<int>(std::min<int>(2, QML_CAST(int, steps - i)), lower + 1);
        last = x;
        // predictor (UniP) to sigma[i + 1]
        {
            const float st = sig[i + 1], at = 1.f - st, lt = std::log(at) - std::log(st), ls0 = lambda_of(sig[i]), h = lt - ls0;
            float hp1, bh, b[2];
            coef_of(h, hp1, bh, b);
            const float a = st / sig[i], c = at * hp1, d = at * bh;
            const std::vector<float> & m0 = mo[1], & m1 = mo[0];
            const float rk = order == 2 ? (lambda_of(sig[i - 1]) - ls0) / h : 0.f;
            for (size_t j = 0; j < n; j++)
            {
                const float xt = a * x[j] - c * m0[j];
                const float pred = order == 2 ? 0.5f * ((m1[j] - m0[j]) / rk) : 0.f;
                x[j] = xt - d * pred;
            }
        }
        lower = std::min(lower + 1, 2);
        if (step_s)
            step_s->push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    for (size_t k = 0; k < ni; k++)
    {
        cudaSetDevice(ms[k]->device);
        cudaFree(dx[k]);
        cudaFree(dy[k]);
    }
    if (why.empty())
        std::copy(x.begin(), x.end(), latent);
    return why;
}

//------------------------------------------------------------
//Func : wan_sample_euler
//  in: ms; latent; F, H, W; cond, n_cond; steps; shift; boundary; step_s
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_sample_euler(const std::vector<wan_dit *> & ms, float * latent, uint32_t F, uint32_t H, uint32_t W, const float * cond, uint32_t n_cond,
                             uint32_t steps, float shift, float boundary, std::vector<double> * step_s)
{
    if (ms.empty() || ms.size() > 2 || !ms[0] || (ms.size() == 2 && !ms[1]) || !latent || !steps || ms[0]->host.size() < 2 || !cond || !n_cond)
        return "arguments (one or two instances; two experts: high noise, low noise)";
    const size_t n = QML_CAST(size_t, k_lat) * F * H * W, ni = ms.size();
    // the schedule (EulerScheduler: np.linspace(1000, 0, steps + 1) in fp32 / 1000, shifted in fp32; timesteps sigma x 1000)
    std::vector<float> sig(steps + 1), ts(steps + 1);
    for (uint32_t i = 0; i <= steps; i++)
    {
        const float to = i == steps ? 0.f : QML_CAST(float, 1000.0 + QML_CAST(double, i) * (-1000.0 / QML_CAST(double, steps)));
        const float s = to / 1000.f, num = shift * s, den = 1.f + (shift - 1.f) * s;
        sig[i] = num / den, ts[i] = sig[i] * 1000.f;
    }
    // with two instances every pass is split over both GPUs (forward_split): peer access both ways when the GPUs allow it
    std::vector<float *> dx(ni, nullptr), dy(ni, nullptr);
    std::string why;
    for (size_t k = 0; k < ni && why.empty(); k++)
        if (cudaSetDevice(ms[k]->device) != cudaSuccess || cudaMalloc(&dx[k], n * 4) != cudaSuccess || cudaMalloc(&dy[k], n * 4) != cudaSuccess)
            why = "sampler buffers";
    for (size_t k = 0; k < ni && ni == 2 && why.empty(); k++)
    {
        int can = 0;
        cudaSetDevice(ms[k]->device);
        if (cudaDeviceCanAccessPeer(&can, ms[k]->device, ms[1 - k]->device) == cudaSuccess && can)
            cudaDeviceEnablePeerAccess(ms[1 - k]->device, 0);
        cudaGetLastError();   // already enabled (an earlier call) is no failure
    }
    std::vector<float> x(latent, latent + n), v(n), v2(ni == 2 ? n : 0);
    for (uint32_t i = 0; i < steps && why.empty(); i++)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t e = QML_CAST(double, ts[i]) >= QML_CAST(double, boundary) * 1000.0 ? 0 : 1;
        // the expert on every instance (copies in parallel), the latent onto every device
        std::vector<std::string> err(ni);
        std::vector<std::thread> th;
        for (size_t k = 0; k < ni; k++)
            th.emplace_back([&, k] {
                err[k] = wan_use(ms[k], e);
                if (err[k].empty() && (cudaSetDevice(ms[k]->device) != cudaSuccess || cudaMemcpy(dx[k], x.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess))
                    err[k] = "latent copy";
            });
        for (std::thread & t : th)
            t.join();
        for (const std::string & m : err)
            if (why.empty())
                why = m;
        if (why.empty() && ni == 2)
        {
            wan_dit * const mm[2] = { ms[0], ms[1] };
            float * const xx[2] = { dx[0], dx[1] }, * const yy[2] = { dy[0], dy[1] };
            why = forward_split(mm, xx, F, H, W, ts[i], cond, n_cond, yy);
        }
        else if (why.empty())
            why = wan_forward(ms[0], dx[0], F, H, W, ts[i], cond, n_cond, dy[0]);
        for (size_t k = 0; k < ni && why.empty(); k++)
            if (cudaSetDevice(ms[k]->device) != cudaSuccess || cudaMemcpy(k ? v2.data() : v.data(), dy[k], n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                why = "prediction copy";
        if (!why.empty())
            break;
        if (ni == 2)   // each half's places hold its rows' values and zeros elsewhere
            for (size_t j = 0; j < n; j++)
                v[j] = v[j] + v2[j];
        // x + (sigma_next - sigma) v
        const float ds = sig[i + 1] - sig[i];
        for (size_t j = 0; j < n; j++)
            x[j] = x[j] + ds * v[j];
        if (step_s)
            step_s->push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    for (size_t k = 0; k < ni; k++)
    {
        cudaSetDevice(ms[k]->device);
        cudaFree(dx[k]);
        cudaFree(dy[k]);
    }
    if (why.empty())
        std::copy(x.begin(), x.end(), latent);
    return why;
}

//------------------------------------------------------------
//Func : wan_weights
//  in: dir; table (out); bytes (out); fingerprint (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_weights(const std::string & dir, const std::string & lora, std::vector<qml_tensor_desc_t> & table, std::vector<uint8_t> & bytes,
                        uint8_t fingerprint[32])
{
    std::map<std::string, qml_st_entry_t> ix, lix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    if (!lora.empty() && !lora_index(lora, lix))
        return lora + ": safetensors header";
    wan_dit * m = new wan_dit();
    table.clear();
    arena_t a;
    a.table = &table;
    std::string why = load_expert(m, ix, a, nullptr);
    if (why.empty())
    {
        bytes.assign(a.at, 0);
        arena_t f;
        f.dry = false, f.host = bytes.data();
        why = load_expert(m, ix, f, lora.empty() ? nullptr : &lix);   // a LoRA merged into the fp32 values before the bf16 rounding
    }
    delete m;
    if (!why.empty())
        return dir + ": " + why;
    if (!lora.empty())
    {
        // the adapter record: the file's name and the SHA-256 of its tensor table (names, types, shapes)
        qml_sha256_t * lh = qml_sha256_new();
        for (const auto & kv : lix)
        {
            qml_sha256_update(lh, kv.first.data(), kv.first.size());
            qml_sha256_update(lh, kv.second.dtype.data(), kv.second.dtype.size());
            qml_sha256_update(lh, kv.second.shape.data(), kv.second.shape.size() * sizeof(int64_t));
        }
        uint8_t d[32];
        qml_sha256_final(lh, d);
        std::string rec = lora.substr(lora.rfind('/') == std::string::npos ? 0 : lora.rfind('/') + 1) + "\n";
        for (uint8_t x : d)
        {
            char h[3];
            snprintf(h, sizeof h, "%02x", x);
            rec += h;
        }
        const size_t at = (bytes.size() + 255) / 256 * 256;
        bytes.resize(at + rec.size(), 0);
        memcpy(bytes.data() + at, rec.data(), rec.size());
        table.push_back(desc_of(QML_WEIGHT_IMAGE_ADAPTER, QML_DTYPE_U8, at, 0, QML_CAST(uint32_t, rec.size())));
    }
    // the source fingerprint: config.json and the table's names, types and shapes
    qml_sha256_t * fp = qml_sha256_new();
    if (FILE * cf = fopen((dir + "/config.json").c_str(), "rb"))
    {
        char b[4096];
        for (size_t n; (n = fread(b, 1, sizeof b, cf)) > 0;)
            qml_sha256_update(fp, b, n);
        fclose(cf);
    }
    for (const qml_tensor_desc_t & d : table)
    {
        qml_sha256_update(fp, d.name, strnlen(d.name, sizeof d.name));
        qml_sha256_update(fp, &d.dtype, sizeof d.dtype);
        qml_sha256_update(fp, d.ne, sizeof d.ne);
    }
    qml_sha256_final(fp, fingerprint);
    return "";
}
