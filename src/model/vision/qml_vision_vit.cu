// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/vision/qml_vision_vit.cu — the ViT vision encoder of the shared kinds on the qml kernels (see qml_vision_vit.h).
// gemma4v: the computation of llama.cpp libmtmd models/gemma4v.cpp and clip.cpp build_vit, with the feed-forward's GELU in
// the tanh form of the HF model (llama.cpp takes gelu_quick when the GGUF does not say use_gelu).

#include "qml/qml_platform.h"
#include "model/vision/qml_vision_vit.h"
#include "attention/qml_attention.h"
#include "attention/qml_attention_sdpa.h"
#include "common/qml_common.h"
#include "common/qml_json.h"
#include "model/hf/qml_st_model.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : dev_malloc
//cudaMalloc for a typed pointer (cudaMalloc writes a void *; it is converted here instead of at each call)
//  in: out (out); bytes
// out: cudaMalloc's result; *out is NULL when it failed
//------------------------------------------------------------
template <class T> cudaError_t dev_malloc(T ** out, size_t bytes)
{
    void * p = nullptr;
    const cudaError_t r = cudaMalloc(&p, bytes);
    *out = QML_CAST(T *, p);
    return r;
}

constexpr int      k_gguf_f32 = 0, k_gguf_f16 = 1, k_gguf_bf16 = 30;   // GGUF tensor types
constexpr uint32_t k_dh_max = 128;                      // head width the head kernel takes

//------------------------------------------------------------
//Type : kind_t — the encoder kinds of this file
//------------------------------------------------------------
enum kind_t
{
    KIND_GEMMA4V = 1,
    KIND_QWEN2VL = 2,                                   // qwen2vl_merger
    KIND_QWEN25VL = 3,                                  // qwen2.5vl_merger
    KIND_PIXTRAL = 4,                                   // pixtral
    KIND_INTERNVL = 5,                                  // internvl
    KIND_MLP = 6,                                       // mlp (LLaVA-1.5)
    KIND_QWEN3VL = 7,                                   // qwen3vl_merger (Qwen3-VL, Qwen3.5)
    KIND_GEMMA3 = 8,                                    // gemma3 (SigLIP)
    KIND_IDEFICS3 = 9                                   // idefics3 (SmolVLM: SigLIP, pixel shuffle, fc)
};



//------------------------------------------------------------
//Type : dw_t — one weight on the device (f16 matrix or fp32 vector), with its shape
//------------------------------------------------------------
struct dw_t
{
    void *   p = nullptr;
    uint32_t rows = 0, cols = 0;
};

//------------------------------------------------------------
//Type : deepstack_t — a deepstack merger (Qwen3-VL): after ViT block `layer`, each 2 x 2 group of its output LayerNorm-ed,
//then fc1, GELU, fc2 to the language model's width: the image rows' part 1 + k for the language model's layer k
//------------------------------------------------------------
struct deepstack_t
{
    uint32_t layer = 0;
    dw_t     nw, nb, fc1, fc1_b, fc2, fc2_b;
};

//------------------------------------------------------------
//Type : clamp_t — the bounds of a matmul's input and output (HF Gemma4ClippableLinear: the .input_min / .input_max /
//       .output_min / .output_max scalars of Gemma 4 E2B / E4B; none: infinite)
//------------------------------------------------------------
struct clamp_t
{
    float in_lo = -INFINITY, in_hi = INFINITY, out_lo = -INFINITY, out_hi = INFINITY;
};

//------------------------------------------------------------
//Type : layer_t — one block: RMS norms around attention and feed-forward, Q / K / V as one matrix, gate | up as one; the
//       bounds of each matmul (Q, K and V share the input's, so do gate and up)
//------------------------------------------------------------
struct layer_t
{
    dw_t    ln1, qkv, q_norm, k_norm, out, attn_post, ln2, gate_up, down, ffn_post;
    dw_t    ln1_b, ln2_b, qkv_b, out_b, gu_b, down_b;    // biases (Qwen kinds; none: NULL)
    dw_t    ls1, ls2;                                   // layer scales of the attention and feed-forward outputs (internvl)
    clamp_t c_q, c_k, c_v, c_out, c_gate, c_up, c_down;
    bool    clamped = false;                       // any bound
};

//------------------------------------------------------------
//Func : clamp_k
//each of the first n values of a row into [lo, hi]
//  in: x (in/out) — rows ld apart; n; ld; lo, hi
// out: none (one block per row)
//------------------------------------------------------------
template <typename X>
__global__ void clamp_k(X * __restrict__ x, uint32_t n, uint32_t ld, float lo, float hi)
{
    X * row = x + QML_CAST(size_t, blockIdx.x) * ld;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        row[i] = (X) fminf(fmaxf(QML_CAST(float, row[i]), lo), hi);
}

//------------------------------------------------------------
//Func : pos_add_k
//res = the patch embedding + the x table's row of the patch's column + the y table's row of its row
//  in: t — [T][D] the convolution's output; tx, ty — [n_pos][D] tables; nx — patch columns; T; D; res (out) — [T][D]
// out: none (one block per patch)
//------------------------------------------------------------
__global__ void pos_add_k(const float * __restrict__ t, const float * __restrict__ tx, const float * __restrict__ ty, uint32_t nx, uint32_t D,
                          float * __restrict__ res)
{
    const uint32_t r = blockIdx.x, px = r % nx, py = r / nx;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x)
        res[QML_CAST(size_t, r) * D + d] = t[QML_CAST(size_t, r) * D + d] + tx[QML_CAST(size_t, px) * D + d] + ty[QML_CAST(size_t, py) * D + d];
}

//------------------------------------------------------------
//Type : bounds3_t — lo, hi of Q, K and V (by value to heads_k)
//------------------------------------------------------------
struct bounds3_t
{
    float v[6];
};

//------------------------------------------------------------
//Func : heads_k
//per patch and head: RMS norm of Q (weight q_norm), K (weight k_norm) and V (no weight); 2D RoPE of Q and K (NEOX pairs in
//each half of the head: the first half at the patch's column, the second at its row; frequencies theta^(-2 i / half)); f16
//  in: t — [T][3 D] Q | K | V; T; H; dh (even, half even, <= k_dh_max); qn, kn — [dh]; eps; nx — patch columns; theta;
//      b — the output bounds of Q, K, V (lo, hi each); out (out) — [T][3 D] f16
// out: none (one block per patch and part: blockIdx.y 0 Q, 1 K, 2 V; one warp per head)
//------------------------------------------------------------
__global__ void heads_k(const float * __restrict__ t, uint32_t H, uint32_t dh, const float * __restrict__ qn, const float * __restrict__ kn, float eps,
                        uint32_t nx, float theta, bounds3_t b, __half * __restrict__ out)
{
    const uint32_t r = blockIdx.x, part = blockIdx.y, D = H * dh, lane = threadIdx.x % 32, h = threadIdx.x / 32;
    const float lo = b.v[2 * part], hi = b.v[2 * part + 1];
    if (h >= H)
        return;
    const float * x = t + QML_CAST(size_t, r) * 3 * D + QML_CAST(size_t, part) * D + QML_CAST(size_t, h) * dh;
    float v[k_dh_max / 32];
    float ss = 0.0f;
    for (uint32_t k = 0; k < (dh + 31) / 32; k++)
    {
        const uint32_t i = lane + 32 * k;
        v[k] = i < dh ? fminf(fmaxf(x[i], lo), hi) : 0.0f;
        ss += v[k] * v[k];
    }
    for (int o = 16; o > 0; o >>= 1)
        ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float sc = rsqrtf(ss / QML_CAST(float, dh) + eps);
    const float * w = part == 0 ? qn : part == 1 ? kn : nullptr;
    __shared__ float buf[32][k_dh_max];                   // the normed head (rotation reads the pair's other value)
    for (uint32_t k = 0; k < (dh + 31) / 32; k++)
    {
        const uint32_t i = lane + 32 * k;
        if (i < dh)
            buf[h][i] = v[k] * sc * (w ? w[i] : 1.0f);
    }
    __syncwarp();
    const uint32_t half = dh / 2, q = half / 2;
    const float pos[2] = { QML_CAST(float, r % nx), QML_CAST(float, r / nx) };
    __half * o = out + QML_CAST(size_t, r) * 3 * D + QML_CAST(size_t, part) * D + QML_CAST(size_t, h) * dh;
    for (uint32_t i = lane; i < dh; i += 32)
    {
        float y = buf[h][i];
        if (part < 2)
        {
            const uint32_t s = i / half, j = i % half, k = j % q;           // half s, NEOX pair (k, k + q)
            const float a = pos[s] * powf(theta, -2.0f * QML_CAST(float, k) / QML_CAST(float, half)), c = cosf(a), sn = sinf(a);
            const float x0 = buf[h][s * half + k], x1 = buf[h][s * half + k + q];
            y = j < q ? x0 * c - x1 * sn : x0 * sn + x1 * c;
        }
        o[i] = __float2half(y);
    }
}

//------------------------------------------------------------
//Func : geglu_k
//f16 rows of gelu(gate) * up (GELU tanh form), gate, up and the product each held in its bounds
//  in: t — [T][2 F] gate | up; F; g, u, d — the gate's and up's output bounds, the down matmul's input bounds; out (out) —
//      [T][F] f16
// out: none (one block per row)
//------------------------------------------------------------
__global__ void geglu_k(const float * __restrict__ t, uint32_t F, float g_lo, float g_hi, float u_lo, float u_hi, float d_lo, float d_hi,
                        __half * __restrict__ out)
{
    const uint32_t r = blockIdx.x;
    for (uint32_t f = threadIdx.x; f < F; f += blockDim.x)
    {
        const float g = fminf(fmaxf(t[QML_CAST(size_t, r) * 2 * F + f], g_lo), g_hi), u = fminf(fmaxf(t[QML_CAST(size_t, r) * 2 * F + F + f], u_lo), u_hi);
        const float gl = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
        out[QML_CAST(size_t, r) * F + f] = __float2half(fminf(fmaxf(gl * u, d_lo), d_hi));
    }
}

//------------------------------------------------------------
//Func : pool_k
//the average of each m x m group of the patch grid, times scale, then (x - std_bias) * std_scale (each NULL: skipped)
//  in: x — [ny * nx][D] fp32; nx; m; D; scale; sb, ss — [D] or NULL; out (out) — [(ny / m) (nx / m)][D]
// out: none (one block per output row)
//------------------------------------------------------------
//------------------------------------------------------------
//Func : qkv_mrope_k
//Qwen kinds: q, k, v of a block from the Q | K | V product with its bias, q and k turned by the patch's 2D RoPE (llama.cpp
//GGML_ROPE_TYPE_VISION with sections dh / 4 each: pair (i, i + dh / 2), angle row * 10000^(-2 i / (dh / 2)) for i < dh / 4,
//column * 10000^(-2 (i - dh / 4) / (dh / 2)) after), f16; rows in merged order (2 x 2 groups), group g of the rows is group
//grp[g] of the patch grid (row-major over the groups: windows of Qwen2.5-VL reorder them)
//  in: x — [T][3 D] fp32; bias — [3 D]; T; D; dh; mw — group columns; grp — [T / 4]; out (out) — [T][3 D] f16
// out: none (one block per row; the row's dh / 2 angles are the same in every head: their cos / sin once per block
//      when dh <= k_dh_max)
//------------------------------------------------------------
__global__ void qkv_mrope_k(const float * __restrict__ x, const float * __restrict__ bias, uint32_t D, uint32_t dh, uint32_t mw,
                            const int32_t * __restrict__ grp, __half * __restrict__ out)
{
    const uint32_t r = blockIdx.x, g = QML_CAST(uint32_t, grp[r >> 2]);
    const float py = QML_CAST(float, (g / mw) * 2 + ((r >> 1) & 1)), px = QML_CAST(float, (g % mw) * 2 + (r & 1));
    const uint32_t half = dh / 2, quarter = dh / 4;
    const float * xr = x + QML_CAST(uint64_t, r) * 3 * D;
    __half * o = out + QML_CAST(uint64_t, r) * 3 * D;
    __shared__ float cs_s[k_dh_max / 2], sn_s[k_dh_max / 2];
    const bool tab = half <= k_dh_max / 2;
    for (uint32_t j = threadIdx.x; tab && j < half; j += blockDim.x)
    {
        const uint32_t i = j < quarter ? j : j - quarter;
        const float th = (j < quarter ? py : px) * powf(10000.0f, -2.0f * QML_CAST(float, i) / QML_CAST(float, half));
        cs_s[j] = cosf(th), sn_s[j] = sinf(th);
    }
    __syncthreads();
    for (uint32_t c = threadIdx.x; c < 3 * D; c += blockDim.x)
    {
        const uint32_t j = (c % D) % dh;
        if (c >= 2 * D)
            o[c] = __float2half(xr[c] + bias[c]);
        else if (j < half)
        {
            const float a = xr[c] + bias[c], b = xr[c + half] + bias[c + half];
            float cs, sn;
            if (tab)
                cs = cs_s[j], sn = sn_s[j];
            else
            {
                const uint32_t i = j < quarter ? j : j - quarter;
                const float th = (j < quarter ? py : px) * powf(10000.0f, -2.0f * QML_CAST(float, i) / QML_CAST(float, half));
                cs = cosf(th), sn = sinf(th);
            }
            o[c] = __float2half(a * cs - b * sn);
            o[c + half] = __float2half(a * sn + b * cs);
        }
    }
}

//------------------------------------------------------------
//Func : res_rms_k
//one block per row: res += a + a_bias (when a is given), then out_h = RMS norm(res) * w as f16
//  in: a, a_ld, a_bias; res (in/out); d; w; eps; out_h (out)
// out: none
//------------------------------------------------------------
__global__ void res_rms_k(const float * __restrict__ a, uint32_t a_ld, const float * __restrict__ a_bias, float * __restrict__ res, uint32_t d,
                          const float * __restrict__ w, float eps, __half * __restrict__ out_h)
{
    __shared__ float red[256];
    float * x = res + QML_CAST(uint64_t, blockIdx.x) * d;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
    {
        float v = x[i];
        if (a)
            v += a[QML_CAST(uint64_t, blockIdx.x) * a_ld + i] + (a_bias ? a_bias[i] : 0.0f), x[i] = v;
        s += v * v;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (uint32_t o = blockDim.x / 2; o > 0; o >>= 1)
    {
        if (threadIdx.x < o)
            red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    const float sc = rsqrtf(red[0] / QML_CAST(float, d) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
        out_h[QML_CAST(uint64_t, blockIdx.x) * d + i] = __float2half(x[i] * sc * w[i]);
}

//------------------------------------------------------------
//Func : act_half_k
//the feed-forward's activation as f16 rows: 1 GELU quick of t + bias (ggml_gelu_quick: x / (1 + e^(-1.702 x))), t [rows][F];
//2 SwiGLU of the gate | up rows t [rows][2 F] with their biases (silu(g) * u)
//  in: t; rows; F; bias — [F] or [2 F] (SwiGLU: or NULL); op; out (out) — [rows][F]
// out: none
//------------------------------------------------------------
__global__ void act_half_k(const float * __restrict__ t, uint32_t rows, uint32_t F, const float * __restrict__ bias, int op, __half * __restrict__ out)
{
    const uint64_t total = QML_CAST(uint64_t, rows) * F;
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < total; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / F;
        const uint32_t f = QML_CAST(uint32_t, i % F);
        float v;
        if (op == 1)
        {
            const float x = t[r * F + f] + bias[f];
            v = x / (1.0f + expf(-1.702f * x));
        }
        else
        {
            const float g = t[r * 2 * F + f] + (bias ? bias[f] : 0.0f), u = t[r * 2 * F + F + f] + (bias ? bias[F + f] : 0.0f);
            v = g / (1.0f + expf(-g)) * u;
        }
        out[i] = __float2half(v);
    }
}

//------------------------------------------------------------
//Func : qkv_rope2d_k
//pixtral: q, k, v of a block from the Q | K | V product as f16, q and k turned by llama.cpp build_rope_2d (interleaved
//frequencies): the first half of each head in adjacent pairs (2 i, 2 i + 1) at the patch's row, angle row theta^(-2 i / (dh / 2)),
//the second half at its column, angle column theta^(-2 / dh) theta^(-2 i / (dh / 2)); rows row-major over the patch grid
//  in: x — [T][3 D] fp32; D; dh; nx — patch columns; theta; out (out) — [T][3 D] f16
// out: none (one block per row)
//------------------------------------------------------------
__global__ void qkv_rope2d_k(const float * __restrict__ x, uint32_t D, uint32_t dh, uint32_t nx, float theta, __half * __restrict__ out)
{
    const uint32_t r = blockIdx.x, half = dh / 2;
    const float pos[2] = { QML_CAST(float, r / nx), QML_CAST(float, r % nx) };
    const float ts = powf(theta, -2.0f / QML_CAST(float, half)), odd = powf(theta, -2.0f / QML_CAST(float, dh));
    const float * xr = x + QML_CAST(uint64_t, r) * 3 * D;
    __half * o = out + QML_CAST(uint64_t, r) * 3 * D;
    for (uint32_t c = threadIdx.x; c < 3 * D; c += blockDim.x)
    {
        const uint32_t j = (c % D) % dh;
        if (c >= 2 * D)
            o[c] = __float2half(xr[c]);
        else if (j % 2 == 0)
        {
            const uint32_t s = j / half, i = (j % half) / 2;
            const float th = pos[s] * (s ? odd : 1.0f) * powf(ts, QML_CAST(float, i)), cs = cosf(th), sn = sinf(th);
            const float a = xr[c], b = xr[c + 1];
            o[c] = __float2half(a * cs - b * sn);
            o[c + 1] = __float2half(a * sn + b * cs);
        }
    }
}

//------------------------------------------------------------
//Func : merge_rows_k
//pixtral's patch merger input: the 2 x 2 patch rows of an output row with, for each of the D values, the four patches' values
//side by side (upper left, upper right, lower left, lower right: torch.nn.functional.unfold of a [D][h][w] grid)
//  in: x — [nx ny][D] f16 (patches row-major); nx; D; out (out) — [nx ny / 4][4 D] f16
// out: none (one block per output row)
//------------------------------------------------------------
__global__ void merge_rows_k(const __half * __restrict__ x, uint32_t nx, uint32_t D, __half * __restrict__ out)
{
    const uint32_t o = blockIdx.x, mx = nx / 2, y = 2 * (o / mx), c = 2 * (o % mx);
    const __half * a = x + (QML_CAST(size_t, y) * nx + c) * D, * b = a + QML_CAST(size_t, nx) * D;
    __half * r = out + QML_CAST(size_t, o) * 4 * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x)
        r[4 * d] = a[d], r[4 * d + 1] = a[D + d], r[4 * d + 2] = b[d], r[4 * d + 3] = b[D + d];
}

//------------------------------------------------------------
//Func : pool_h_k
//gemma3: the average of each m x m group of the patch grid (f16 rows, row-major over the side x side grid) as fp32
//  in: x — [side * side][D] f16; side; m; D; out (out) — [(side / m)^2][D]
// out: none (one block per output row)
//------------------------------------------------------------
__global__ void pool_h_k(const __half * __restrict__ x, uint32_t side, uint32_t m, uint32_t D, float * __restrict__ out)
{
    const uint32_t o = blockIdx.x, ps = side / m, oy = o / ps, ox = o % ps;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x)
    {
        float s = 0.0f;
        for (uint32_t dy = 0; dy < m; dy++)
            for (uint32_t dx = 0; dx < m; dx++)
                s += __half2float(x[(QML_CAST(size_t, oy * m + dy) * side + ox * m + dx) * D + d]);
        out[QML_CAST(size_t, o) * D + d] = s / QML_CAST(float, m * m);
    }
}

//------------------------------------------------------------
//Func : bias_ld_k
//x += bias per row
//  in: x — [rows][ld] fp32 (in / out; the first n of each row); rows; n; ld; bias — [n]
// out: none
//------------------------------------------------------------
__global__ void bias_ld_k(float * __restrict__ x, uint32_t rows, uint32_t n, uint64_t ld, const float * __restrict__ bias)
{
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < total; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        x[i / n * ld + i % n] += bias[i % n];
}

//------------------------------------------------------------
//Func : embed_cls_k
//CLIP kinds: res = the patch rows + the patch bias, then the class row after them, each plus its position row
//  in: t — [N][D] the convolution's output; b — [D] or NULL; cls — [D]; pos — [N + 1][D]; N; D; res (out) — [N + 1][D]
// out: none (one block per row)
//------------------------------------------------------------
__global__ void embed_cls_k(const float * __restrict__ t, const float * __restrict__ b, const float * __restrict__ cls, const float * __restrict__ pos,
                            uint32_t N, uint32_t D, float * __restrict__ res)
{
    const uint32_t r = blockIdx.x;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x)
        res[QML_CAST(size_t, r) * D + d] = (r < N ? t[QML_CAST(size_t, r) * D + d] + (b ? b[d] : 0.0f) : cls[d]) + pos[QML_CAST(size_t, r) * D + d];
}

//------------------------------------------------------------
//Func : shuffle_k
//pixel shuffle of scale s (internvl 2: llama.cpp internvl.cpp; idefics3: build_patch_merge_permute): output row (ys, xs) = the
//patch rows (s ys + dy, s xs + dx) side by side, dx inner
//  in: res — [nx ny][D] (patches row-major); nx; s; D; out (out) — [nx ny / s^2][s^2 D]
// out: none (one block per output row)
//------------------------------------------------------------
template <typename T>
__global__ void shuffle_k(const T * __restrict__ res, uint32_t nx, uint32_t s, uint32_t D, T * __restrict__ out)
{
    const uint32_t o = blockIdx.x, mx = nx / s, ys = o / mx, xs = o % mx;
    for (uint32_t i = threadIdx.x; i < s * s * D; i += blockDim.x)
    {
        const uint32_t k = i / D, y = s * ys + k / s, x = s * xs + k % s;
        out[QML_CAST(size_t, o) * s * s * D + i] = res[(QML_CAST(size_t, y) * nx + x) * D + i % D];
    }
}

//------------------------------------------------------------
//Func : bias_rows_k
//x += bias per row
//  in: x — [rows][n] fp32 (in / out); rows; n; bias — [n]
// out: none
//------------------------------------------------------------
__global__ void bias_rows_k(float * __restrict__ x, uint32_t rows, uint32_t n, const float * __restrict__ bias)
{
    const uint64_t total = QML_CAST(uint64_t, rows) * n;
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < total; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        x[i] += bias[i % n];
}

__global__ void pool_k(const float * __restrict__ x, uint32_t nx, uint32_t m, uint32_t D, float scale, const float * __restrict__ sb,
                       const float * __restrict__ ss, float * __restrict__ out)
{
    const uint32_t o = blockIdx.x, px = nx / m, oy = o / px, ox = o % px;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x)
    {
        float s = 0.0f;
        for (uint32_t dy = 0; dy < m; dy++)
            for (uint32_t dx = 0; dx < m; dx++)
                s += x[(QML_CAST(size_t, oy * m + dy) * nx + ox * m + dx) * D + d];
        float v = s / QML_CAST(float, m * m) * scale;
        if (sb)
            v -= sb[d];
        if (ss)
            v *= ss[d];
        out[QML_CAST(size_t, o) * D + d] = v;
    }
}
} // namespace

//------------------------------------------------------------
//Type : qml_vision_vit — encoder state
//------------------------------------------------------------
struct qml_vision_vit
{
    int                     device = 0;
    cudaStream_t            st = nullptr;
    std::mutex              mu;
    kind_t                  kind = KIND_GEMMA4V;
    bool                    released = false;     // qml_vision_vit_release: the device memory freed, sizes only
    uint32_t                D = 0, H = 0, dh = 0, F = 0, P = 0, E = 0, merge = 1, kp = 0, kpad = 0, n_pos = 0;
    // Qwen kinds: LayerNorm (qwen2vl) or RMS norm (qwen2.5vl), the feed-forward's activation (1 GELU quick, 2 SwiGLU), window
    // attention on every layer but each n_wa-th (win: window side in 2 x 2 groups), the post norm and the merger (mm.0, GELU,
    // mm.2) over 2 x 2 groups
    bool                    rms = true;
    int                     ffn = 0;
    uint32_t                n_wa = 0, win = 0;
    dw_t                    post_w, post_b, mm0, mm0_b, mm2, mm2_b;
    dw_t                    pre_w, brk;           // pixtral: the RMS norm before the blocks, the [IMG_BREAK] row (mm0 / mm2: mm.1 / mm.2)
    dw_t                    mrg_w, mrg;           // pixtral with a patch merger: the RMS norm after the blocks, the merger [D][4 D]
    qml_tensor_gemm_plan_t * p_mrg = nullptr;
    uint32_t                side_max = 0;         // the longest side an image keeps (0: the row limits bound its size)
    // CLIP kinds (internvl, mlp): patch bias, class row and position table ([N + 1][D]: the class row last, as llama.cpp
    // concatenates it after the patches), LayerNorm before the blocks (mlp), blocks used (mlp: all but the last), the
    // projector's LayerNorm (internvl: mm.model.mlp.0 over the 2 x 2 shuffled rows, eps 1e-5)
    dw_t                    patch_b, cls, pos, pre_b, pn_w, pn_b;
    uint32_t                n_use = 0;
    float *                 cat = nullptr;        // [R][4 D] shuffled rows (internvl)
    // qwen3vl: the position table (host, [side * side][D], resized to each image's patch grid), the deepstack mergers, buffers
    // and the cuDNN plan grown to the largest image so far (cap patches; the position rows of the last grid)
    std::vector<float>      pos_tab;
    uint32_t                side = 0, cap = 0, pos_pw = 0, pos_ph = 0, pos_n = 0;
    float *                 posd = nullptr;
    std::vector<deepstack_t> deep;
    qml_tensor_gemm_plan_t * p_ds1 = nullptr, * p_ds2 = nullptr;
    qml_tensor_gemm_plan_t * p_mm0 = nullptr, * p_mm2 = nullptr;
    int32_t *               segw = nullptr;       // [2][T] the window attention's key ranges
    int32_t *               grp = nullptr;        // [T / 4] group of the patch grid of each row group
    uint32_t                min_rows = 0, max_rows = 0, max_T = 0;
    float                   eps = 1e-6f, theta = 100.0f;
    dw_t                    patch_w, pos_x, pos_y, std_bias, std_scale, proj;
    dw_t                    patch_w2;              // qwen3vl: the two temporal kernels side by side, [D][2 kp] (a pair of video frames)
    std::vector<layer_t>    layers;
    std::vector<void *>     allocs;               // weights and buffers
    qml_tensor_gemm_plan_t * p_patch = nullptr, * p_qkv = nullptr, * p_out = nullptr, * p_gu = nullptr, * p_down = nullptr, * p_proj = nullptr;
    qml_tensor_gemm_plan_t * p_patch2 = nullptr;   // qwen3vl: the patch product of a frame pair (2 kp inputs)
    __half *                px = nullptr;         // [T][kpad] patches
    float *                 imgd = nullptr;       // qwen3vl: the images' values as given, packed into px on the device (pack_k)
    float *                 res = nullptr;        // [T][D] the residual stream
    float *                 nrm = nullptr;        // [T][D] normed rows
    float *                 t = nullptr;          // [T][max(3 D, 2 F)] fp32 products
    __half *                xh = nullptr;         // [T][D]
    __half *                qkvh = nullptr;       // [T][3 D]
    __half *                qh = nullptr;         // [T][D] the queries packed (cuDNN)
    __half *                ah = nullptr;         // [T][D]
    __half *                fh = nullptr;         // [T][F]
    float *                 pooled = nullptr;     // [R][D]
    __half *                ph = nullptr;         // [R][D]
    float *                 outd = nullptr;       // [R][E]
    int32_t *               seg = nullptr;        // [2][T] (the qml encoder attention)
    qml_attention_sdpa_t *  sdpa = nullptr;       // attention over all patches on cuDNN (NULL: qml_attention_encoder)
    // qwen3vl: cuDNN plans for the equal images of one call (the frames of a video): one attention call for all of them
    struct sdpa_batch_t
    {
        uint32_t               n = 0, rows = 0;   // images, patches of one image
        qml_attention_sdpa_t * plan = nullptr;
    };
    sdpa_batch_t            sdpa_batch[4];
    uint32_t                sdpa_batch_at = 0;    // the entry the next new plan replaces
    uint32_t                seen_n = 0, seen_rows = 0;   // the last shape that had no plan (a plan is made for a shape that comes again)
};

namespace
{
//------------------------------------------------------------
//Type : reader_t — tensors of the mmproj GGUF by name, or of a Hugging Face folder's safetensors under the mmproj's names
//(qml_vision_vit_create_dir: st, the names' map and the hyperparameters' keys set)
//------------------------------------------------------------
struct reader_t
{
    const qml_gguf_t *             g = nullptr;
    int                            fd = -1;
    std::map<std::string, int64_t> ix;
    std::string                    missing;
    std::vector<uint16_t>          half;          // f16_rows' buffer (kept: one allocation for all matrices)
    const std::map<std::string, qml_st_entry_t> * st = nullptr;   // the folder's tensors (NULL: the GGUF)
    std::map<std::string, std::string>            names;          // mmproj name -> the folder's
    std::map<std::string, double>                 keys;           // mmproj key -> value (the folder's config)
    uint32_t                                      max_rows = 0;   // output rows an image may become (0: the kind's)

    //------------------------------------------------------------
    //Func : u32
    //  in: key — an mmproj key
    // out: its value (0 when absent)
    //------------------------------------------------------------
    uint32_t u32(const char * key) const
    {
        if (st)
        {
            auto it = keys.find(key);
            return it == keys.end() ? 0u : QML_CAST(uint32_t, it->second);
        }
        const int64_t i = qml_gguf_find_key(g, key);
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : 0u;
    }

    //------------------------------------------------------------
    //Func : f32
    //  in: key; dflt
    // out: its value, or dflt when absent
    //------------------------------------------------------------
    float f32(const char * key, float dflt) const
    {
        if (st)
        {
            auto it = keys.find(key);
            return it == keys.end() ? dflt : QML_CAST(float, it->second);
        }
        const int64_t i = qml_gguf_find_key(g, key);
        return i >= 0 ? qml_gguf_get_val_f32(g, i) : dflt;
    }

    //------------------------------------------------------------
    //Func : st_values
    //a tensor of the folder as floats (F32 or BF16) with its dimensions innermost first; the patch embedding's two temporal kernels
    //(Conv3d [D][3][2][P][P]) as the mmproj's v.patch_embd.weight / .weight.1 ([D][3][P][P] each)
    //  in: nm — the mmproj name; out (out); ne (out)
    // out: true when read
    //------------------------------------------------------------
    bool st_values(const std::string & nm, std::vector<float> & out, std::vector<int64_t> & ne)
    {
        const bool k1 = nm == "v.patch_embd.weight.1";
        auto mi = names.find(k1 ? std::string("v.patch_embd.weight") : nm);
        auto it = mi == names.end() ? st->end() : st->find(mi->second);
        if (it == st->end())
        {
            missing = nm;
            return false;
        }
        const qml_st_entry_t & e = it->second;
        const size_t es = e.dtype == "F32" ? 4 : e.dtype == "BF16" ? 2 : 0;
        if (!es || e.bytes % es)
        {
            missing = nm + " (type)";
            return false;
        }
        std::vector<uint8_t> raw(e.bytes);
        const int f = open(e.file.c_str(), O_RDONLY);
        const bool ok = f >= 0 && pread(f, raw.data(), e.bytes, QML_CAST(off_t, e.off)) == QML_CAST(ssize_t, e.bytes);
        if (f >= 0)
            close(f);
        if (!ok)
        {
            missing = nm + " (read)";
            return false;
        }
        std::vector<float> all(e.bytes / es);
        for (size_t k = 0; k < all.size(); k++)
            if (es == 4)
                memcpy(&all[k], raw.data() + k * 4, 4);
            else
            {
                uint16_t b;
                memcpy(&b, raw.data() + k * 2, 2);
                const uint32_t u = QML_CAST(uint32_t, b) << 16;
                memcpy(&all[k], &u, 4);
            }
        ne.assign(e.shape.rbegin(), e.shape.rend());
        if (nm.compare(0, 19, "v.patch_embd.weight") == 0 && e.shape.size() == 5)
        {
            // [D][3][2][P][P]: kernel 0 or 1 of the time axis
            const int64_t D = e.shape[0], C = e.shape[1], T = e.shape[2], P = e.shape[3] * e.shape[4];
            out.resize(QML_CAST(size_t, D * C * P));
            for (int64_t d = 0; d < D; d++)
                for (int64_t c = 0; c < C; c++)
                    memcpy(&out[QML_CAST(size_t, (d * C + c) * P)], &all[QML_CAST(size_t, ((d * C + c) * T + (k1 ? 1 : 0)) * P)], QML_CAST(size_t, P) * 4);
            ne = { e.shape[4], e.shape[3], C, D };
            return true;
        }
        out.swap(all);
        return true;
    }

    //------------------------------------------------------------
    //Func : f16_rows
    //an F16 matrix's values as the file holds them, into half
    //  in: name; ne (out) — its dimensions, innermost first
    // out: 1 when read, 0 when the tensor is not F16 (values reads it), -1 when it is missing or the read failed
    //------------------------------------------------------------
    int f16_rows(const std::string & name, std::vector<int64_t> & ne)
    {
        if (st)
            return name.empty() ? -1 : 0;   // the folder holds bf16 / fp32: values reads it
        auto it = ix.find(name);
        if (it == ix.end())
        {
            missing = name;
            return -1;
        }
        const int64_t i = it->second;
        if (qml_gguf_get_tensor_type(g, i) != k_gguf_f16)
            return 0;
        const size_t bytes = qml_gguf_get_tensor_size(g, i);
        half.resize(bytes / 2);
        const off_t off = QML_CAST(off_t, qml_gguf_get_data_offset(g) + qml_gguf_get_tensor_offset(g, i));
        if (bytes % 2 || pread(fd, half.data(), bytes, off) != QML_CAST(ssize_t, bytes))
        {
            missing = name + " (read)";
            return -1;
        }
        const int64_t * n = qml_gguf_get_tensor_ne(g, i);
        ne.assign(n, n + qml_gguf_get_tensor_n_dims(g, i));
        return 1;
    }

    //------------------------------------------------------------
    //Func : values
    //  in: name; out (out) — the tensor as floats (F32, F16 or BF16); ne (out) — its dimensions, innermost first
    // out: true when read
    //------------------------------------------------------------
    bool values(const std::string & name, std::vector<float> & out, std::vector<int64_t> & ne)
    {
        if (st)
            return st_values(name, out, ne);
        auto it = ix.find(name);
        if (it == ix.end())
        {
            missing = name;
            return false;
        }
        const int64_t i = it->second;
        const int ty = qml_gguf_get_tensor_type(g, i);
        const size_t bytes = qml_gguf_get_tensor_size(g, i), es = ty == k_gguf_f32 ? 4 : ty == k_gguf_f16 || ty == k_gguf_bf16 ? 2 : 0;
        if (!es || bytes % es)
        {
            missing = name + " (type)";
            return false;
        }
        std::vector<uint8_t> raw(bytes);
        const off_t off = QML_CAST(off_t, qml_gguf_get_data_offset(g) + qml_gguf_get_tensor_offset(g, i));
        if (pread(fd, raw.data(), bytes, off) != QML_CAST(ssize_t, bytes))
        {
            missing = name + " (read)";
            return false;
        }
        out.resize(bytes / es);
        for (size_t k = 0; k < out.size(); k++)
            if (es == 4)
                memcpy(&out[k], raw.data() + k * 4, 4);
            else if (ty == k_gguf_bf16)
            {
                uint16_t b;
                memcpy(&b, raw.data() + k * 2, 2);
                const uint32_t u = QML_CAST(uint32_t, b) << 16;
                memcpy(&out[k], &u, 4);
            }
            else
            {
                __half_raw hr;
                memcpy(&hr.x, raw.data() + k * 2, 2);
                out[k] = __half2float(__half(hr));
            }
        const int64_t * n = qml_gguf_get_tensor_ne(g, i);
        ne.assign(n, n + qml_gguf_get_tensor_n_dims(g, i));
        return true;
    }
};

//------------------------------------------------------------
//Func : dev_alloc
//  in: q; bytes; out (out) — device memory (kept in q->allocs)
// out: true when allocated
//------------------------------------------------------------
bool dev_alloc(qml_vision_vit * q, size_t bytes, void ** out)
{
    if (cudaMalloc(out, bytes) != cudaSuccess)
    {
        cudaGetLastError();
        *out = nullptr;
        return false;
    }
    q->allocs.push_back(*out);
    return true;
}

//------------------------------------------------------------
//Func : upload
//  in: q; host, bytes; out (out) — device copy
// out: true when copied
//------------------------------------------------------------
bool upload(qml_vision_vit * q, const void * host, size_t bytes, void ** out)
{
    return dev_alloc(q, bytes, out) && cudaMemcpy(*out, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

//------------------------------------------------------------
//Func : mat_of
//a matrix from floats as f16 rows
//  in: q; f — values, rows x cols row-major; rows; w (out)
// out: true when uploaded
//------------------------------------------------------------
bool mat_of(qml_vision_vit * q, const std::vector<float> & f, uint32_t rows, dw_t & w)
{
    std::vector<__half> h(f.size());
    for (size_t i = 0; i < f.size(); i++)
        h[i] = __float2half(f[i]);
    w.rows = rows, w.cols = QML_CAST(uint32_t, f.size() / rows);
    return upload(q, h.data(), h.size() * 2, &w.p);
}

//------------------------------------------------------------
//Func : mat_file
//a 2-D matrix of the file as f16 rows: an F16 one uploaded as the file holds it (the same values as through floats, without
//converting each value twice on the host: 1.5 of the 2.2 s the Qwen4-35B-A3B mmproj's encoder took to load, RTX 4090 host,
//, others through values and mat_of
//  in: q; rd; name; f, ne — buffers; w (out)
// out: true when uploaded
//------------------------------------------------------------
bool mat_file(qml_vision_vit * q, reader_t & rd, const std::string & name, std::vector<float> & f, std::vector<int64_t> & ne, dw_t & w)
{
    const int h = rd.f16_rows(name, ne);
    if (h < 0)
        return false;
    if (!h)
        return rd.values(name, f, ne) && ne.size() == 2 && mat_of(q, f, QML_CAST(uint32_t, ne[1]), w);
    if (ne.size() != 2)
        return false;
    w.rows = QML_CAST(uint32_t, ne[1]), w.cols = QML_CAST(uint32_t, ne[0]);
    return upload(q, rd.half.data(), rd.half.size() * 2, &w.p);
}

//------------------------------------------------------------
//Func : vec_of
//  in: q; f — values; w (out)
// out: true when uploaded as fp32
//------------------------------------------------------------
bool vec_of(qml_vision_vit * q, const std::vector<float> & f, dw_t & w)
{
    w.rows = 1, w.cols = QML_CAST(uint32_t, f.size());
    return upload(q, f.data(), f.size() * 4, &w.p);
}

//------------------------------------------------------------
//Func : load
//gemma4v: hyperparameters, weights, GEMM plans and buffers for the largest image
//  in: q; g; rd
// out: NULL, or what failed
//------------------------------------------------------------
const char * load(qml_vision_vit * q, const qml_gguf_t * g, reader_t & rd)
{
    auto u32 = [&](const char * k, uint32_t def) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : def;
    };
    q->D = u32("clip.vision.embedding_length", 0), q->H = u32("clip.vision.attention.head_count", 0), q->F = u32("clip.vision.feed_forward_length", 0);
    q->P = u32("clip.vision.patch_size", 0);
    q->merge = u32("clip.vision.projector.scale_factor", 3);   // llama.cpp: pooling_kernel_size 3 unless the file says
    q->min_rows = 70, q->max_rows = 1120;                      // llama.cpp set_limit_image_tokens(70, 1120)
    const uint32_t L = u32("clip.vision.block_count", 0);
    const int64_t ke = qml_gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
    if (ke >= 0)
        q->eps = qml_gguf_get_val_f32(g, ke);
    if (!q->D || !q->H || q->D % q->H || !q->F || !q->P || !L || !q->merge)
        return "hyperparameters";
    q->dh = q->D / q->H;
    if (q->dh % 4 || q->dh > k_dh_max || q->H > 32)
        return "head size";
    q->max_T = q->max_rows * q->merge * q->merge;
    q->kp = 3 * q->P * q->P, q->kpad = (q->kp + 7) / 8 * 8;
    std::vector<float> f, b;
    std::vector<int64_t> ne;
    // patch embedding (no bias): the convolution kernel (kx, ky, c innermost first) as rows of c, ky, kx, zero-padded
    if (!rd.values("v.patch_embd.weight", f, ne) || f.size() != QML_CAST(size_t, q->kp) * q->D)
        return "patch embedding";
    std::vector<float> w(QML_CAST(size_t, q->D) * q->kpad, 0.0f);
    for (uint32_t d = 0; d < q->D; d++)
        memcpy(&w[QML_CAST(size_t, d) * q->kpad], &f[QML_CAST(size_t, d) * q->kp], QML_CAST(size_t, q->kp) * 4);
    if (!mat_of(q, w, q->D, q->patch_w))
        return "patch embedding";
    // position tables: [2][n_pos][D] (x, then y)
    if (!rd.values("v.position_embd.weight", f, ne) || ne.size() != 3 || ne[0] != q->D || ne[2] != 2)
        return "position tables";
    q->n_pos = QML_CAST(uint32_t, ne[1]);
    const size_t tb = QML_CAST(size_t, q->n_pos) * q->D;
    if (!vec_of(q, std::vector<float>(f.begin(), f.begin() + QML_CAST(std::ptrdiff_t, tb)), q->pos_x) || !vec_of(q, std::vector<float>(f.begin() + QML_CAST(std::ptrdiff_t, tb), f.end()), q->pos_y))
        return "position tables";
    q->layers.resize(L);
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        layer_t & y = q->layers[l];
        auto vec = [&](const std::string & n, dw_t & o, uint32_t len) { return rd.values(p + n, f, ne) && f.size() == len && vec_of(q, f, o); };
        auto mat = [&](const std::string & n, dw_t & o) { return mat_file(q, rd, p + n, f, ne, o); };
        std::vector<float> qkv, gu;
        for (const char * s : { "attn_q", "attn_k", "attn_v" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->D || rd.ix.count(p + s + ".bias"))
                return "attention weights";
            qkv.insert(qkv.end(), f.begin(), f.end());
        }
        for (const char * s : { "ffn_gate", "ffn_up" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->F)
                return "feed-forward weights";
            gu.insert(gu.end(), f.begin(), f.end());
        }
        if (!mat_of(q, qkv, 3 * q->D, y.qkv) || !mat_of(q, gu, 2 * q->F, y.gate_up) || !vec("ln1.weight", y.ln1, q->D) ||
            !vec("attn_q_norm.weight", y.q_norm, q->dh) || !vec("attn_k_norm.weight", y.k_norm, q->dh) || !mat("attn_out.weight", y.out) ||
            !vec("attn_post_norm.weight", y.attn_post, q->D) || !vec("ln2.weight", y.ln2, q->D) || !mat("ffn_down.weight", y.down) ||
            !vec("ffn_post_norm.weight", y.ffn_post, q->D))
            return "block weights";
        if (y.out.rows != q->D || y.down.rows != q->D || y.down.cols != q->F)
            return "block shape";
        // the matmuls' bounds (Gemma 4 E2B / E4B); Q, K, V read one input, so do gate and up: their input bounds must agree
        const char * cn[7] = { "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down" };
        clamp_t * cl[7] = { &y.c_q, &y.c_k, &y.c_v, &y.c_out, &y.c_gate, &y.c_up, &y.c_down };
        for (int i = 0; i < 7; i++)
        {
            const char * sfx[4] = { ".input_min", ".input_max", ".output_min", ".output_max" };
            float * dst[4] = { &cl[i]->in_lo, &cl[i]->in_hi, &cl[i]->out_lo, &cl[i]->out_hi };
            for (int k = 0; k < 4; k++)
                if (rd.ix.count(p + cn[i] + sfx[k]))
                {
                    if (!rd.values(p + cn[i] + sfx[k], f, ne) || f.size() != 1)
                        return "matmul bounds";
                    *dst[k] = f[0], y.clamped = true;
                }
        }
        if (QML_FLOAT_NOT_EQ(y.c_k.in_lo, y.c_q.in_lo) || QML_FLOAT_NOT_EQ(y.c_k.in_hi, y.c_q.in_hi) || QML_FLOAT_NOT_EQ(y.c_v.in_lo, y.c_q.in_lo) ||
            QML_FLOAT_NOT_EQ(y.c_v.in_hi, y.c_q.in_hi) || QML_FLOAT_NOT_EQ(y.c_up.in_lo, y.c_gate.in_lo) || QML_FLOAT_NOT_EQ(y.c_up.in_hi, y.c_gate.in_hi))
            return "matmul bounds (inputs of Q / K / V or gate / up differ)";
    }
    if (rd.ix.count("v.std_bias") && (!rd.values("v.std_bias", f, ne) || f.size() != q->D || !vec_of(q, f, q->std_bias)))
        return "std bias";
    if (rd.ix.count("v.std_scale") && (!rd.values("v.std_scale", f, ne) || f.size() != q->D || !vec_of(q, f, q->std_scale)))
        return "std scale";
    // input projection: stored with the output innermost ([D][E]); as rows of the output for the GEMM
    if (!rd.values("mm.input_projection.weight", f, ne) || ne.size() != 2 || ne[0] != q->D)
        return "input projection";
    q->E = QML_CAST(uint32_t, ne[1]);
    if (!mat_of(q, f, q->E, q->proj))
        return "input projection";
    const uint32_t T = q->max_T, D = q->D, F = q->F, R = q->max_rows;
    if (qml_tensor_gemm_plan_create_f16(D, q->kpad, T, 0, &q->p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &q->p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &q->p_out) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(2 * F, D, T, 0, &q->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, F, T, 0, &q->p_down) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(q->E, D, R, 0, &q->p_proj) != QML_TENSOR_OK)
        return "GEMM plans";
    const size_t wide = std::max<size_t>(3 * D, 2 * F);
    // the Q | K | V rows get 128 rows more: cuDNN reads K and V up to the next 128-row boundary after the last row (reserve_qwen3)
    void * a[14];
    const size_t sz[14] = { QML_CAST(size_t, T) * q->kpad * 2, QML_CAST(size_t, T) * D * 4, QML_CAST(size_t, T) * D * 4, QML_CAST(size_t, T) * wide * 4, QML_CAST(size_t, T) * D * 2,
                            (QML_CAST(size_t, T) + 128) * 3 * D * 2, QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * F * 2, QML_CAST(size_t, R) * D * 4,
                            QML_CAST(size_t, R) * D * 2, QML_CAST(size_t, R) * q->E * 4, QML_CAST(size_t, T) * 8, 16 };
    for (int i = 0; i < 14; i++)
        if (!dev_alloc(q, sz[i], &a[i]))
            return "buffers";
    q->px = QML_PTR_CAST(__half *, a[0]), q->res = QML_PTR_CAST(float *, a[1]), q->nrm = QML_PTR_CAST(float *, a[2]), q->t = QML_PTR_CAST(float *, a[3]), q->xh = QML_PTR_CAST(__half *, a[4]);
    q->qkvh = QML_PTR_CAST(__half *, a[5]), q->qh = QML_PTR_CAST(__half *, a[6]), q->ah = QML_PTR_CAST(__half *, a[7]), q->fh = QML_PTR_CAST(__half *, a[8]), q->pooled = QML_PTR_CAST(float *, a[9]);
    q->ph = QML_PTR_CAST(__half *, a[10]), q->outd = QML_PTR_CAST(float *, a[11]), q->seg = QML_PTR_CAST(int32_t *, a[12]);
    // cuDNN attention over all patches (no mask; K and V read in place from the Q | K | V rows), plans for the largest image;
    // without it the qml encoder attention
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, T, T, 3 * QML_CAST(int64_t, D), QML_CAST(int64_t, q->dh), 1.0f, 0, 0, 1, 0 };
    if (qml_attention_sdpa_create(&sp, &q->sdpa) != QML_TENSOR_OK)
        q->sdpa = nullptr;
    return nullptr;
}

//------------------------------------------------------------
//Func : load_qwen
//qwen2vl / qwen2.5vl (llama.cpp libmtmd models/qwen2vl.cpp): the patch embedding's two temporal kernels summed (a still image
//is the same frame twice), blocks of LayerNorm (qwen2vl) or RMS norm (qwen2.5vl), Q / K / V with biases, the output
//projection with its bias, the feed-forward (qwen2vl: up, GELU quick, down; the old converter's swapped up / down names
//put back as llama.cpp does; qwen2.5vl: gate, up, SwiGLU, down, each with its bias), the post norm and the merger; plans and
//buffers for the largest image (4,096 output rows)
//  in: q; g; rd
// out: NULL, or what failed
//------------------------------------------------------------
const char * load_qwen(qml_vision_vit * q, const qml_gguf_t * g, reader_t & rd)
{
    auto u32 = [&](const char * k, uint32_t def) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : def;
    };
    q->D = u32("clip.vision.embedding_length", 0), q->H = u32("clip.vision.attention.head_count", 0), q->F = u32("clip.vision.feed_forward_length", 0);
    q->P = u32("clip.vision.patch_size", 0), q->merge = u32("clip.vision.spatial_merge_size", 2);
    q->min_rows = 8, q->max_rows = 4096;                        // llama.cpp set_limit_image_tokens(8, 4096)
    q->rms = q->kind == KIND_QWEN25VL, q->ffn = q->kind == KIND_QWEN25VL ? 2 : 1;
    q->n_wa = q->kind == KIND_QWEN25VL ? u32("clip.vision.n_wa_pattern", 0) : 0;
    const uint32_t L = u32("clip.vision.block_count", 0), ws = u32("clip.vision.window_size", 112);   // llama.cpp attn_window_size 112
    const int64_t ke = qml_gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
    if (ke >= 0)
        q->eps = qml_gguf_get_val_f32(g, ke);
    if (!q->D || !q->H || q->D % q->H || !q->F || !q->P || !L || q->merge != 2 || (q->kind == KIND_QWEN25VL && !q->n_wa))
        return "hyperparameters";
    q->dh = q->D / q->H;
    q->win = ws / q->P / q->merge;
    if (q->dh % 8 || q->dh < 64 || q->dh > 128 || q->dh % 4 || !q->win)
        return "head size";
    q->max_T = q->max_rows * 4;
    q->kp = 3 * q->P * q->P, q->kpad = (q->kp + 7) / 8 * 8;
    std::vector<float> f, f1;
    std::vector<int64_t> ne, ne1;
    if (!rd.values("v.patch_embd.weight", f, ne) || !rd.values("v.patch_embd.weight.1", f1, ne1) || f.size() != f1.size() ||
        f.size() != QML_CAST(size_t, q->kp) * q->D || rd.ix.count("v.patch_embd.bias"))
        return "patch embedding";
    std::vector<float> w(QML_CAST(size_t, q->D) * q->kpad, 0.0f);
    for (uint32_t d = 0; d < q->D; d++)
        for (uint32_t i = 0; i < q->kp; i++)
            w[QML_CAST(size_t, d) * q->kpad + i] = f[QML_CAST(size_t, d) * q->kp + i] + f1[QML_CAST(size_t, d) * q->kp + i];
    if (!mat_of(q, w, q->D, q->patch_w))
        return "patch embedding";
    // the feed-forward width from block 0's up matmul (Qwen2-VL files give the language model's width as feed_forward_length;
    // llama.cpp reads the tensors' shapes); qwen2vl files name its up matmul ffn_down and its down matmul ffn_up when ffn_down
    // reads D values (llama.cpp is_ffn_swapped)
    const bool swapped = q->ffn == 1 && rd.values("v.blk.0.ffn_down.weight", f, ne) && ne.size() == 2 && ne[0] == q->D;
    if (!rd.values(swapped ? "v.blk.0.ffn_down.weight" : "v.blk.0.ffn_up.weight", f, ne) || ne.size() != 2 || ne[0] != q->D)
        return "feed-forward weights";
    q->F = QML_CAST(uint32_t, ne[1]);
    q->layers.resize(L);
    const uint32_t GU = q->ffn == 2 ? 2 * q->F : q->F;          // rows of the first feed-forward matmul
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        layer_t & y = q->layers[l];
        auto vec = [&](const std::string & n, dw_t & o, uint32_t len) { return rd.values(p + n, f, ne) && f.size() == len && vec_of(q, f, o); };
        auto mat = [&](const std::string & n, dw_t & o) { return mat_file(q, rd, p + n, f, ne, o); };
        std::vector<float> qkv, qkv_b, gu, gu_b;
        for (const char * s : { "attn_q", "attn_k", "attn_v" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->D)
                return "attention weights";
            qkv.insert(qkv.end(), f.begin(), f.end());
            if (!rd.values(p + s + ".bias", f, ne) || f.size() != q->D)
                return "attention biases";
            qkv_b.insert(qkv_b.end(), f.begin(), f.end());
        }
        const std::string up = swapped ? "ffn_down" : "ffn_up", down = swapped ? "ffn_up" : "ffn_down";
        for (const std::string & s : q->ffn == 2 ? std::vector<std::string>{ "ffn_gate", up } : std::vector<std::string>{ up })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->F)
                return "feed-forward weights";
            gu.insert(gu.end(), f.begin(), f.end());
            if (!rd.values(p + s + ".bias", f, ne) || f.size() != q->F)
                return "feed-forward biases";
            gu_b.insert(gu_b.end(), f.begin(), f.end());
        }
        if (!mat_of(q, qkv, 3 * q->D, y.qkv) || !vec_of(q, qkv_b, y.qkv_b) || !mat_of(q, gu, GU, y.gate_up) || !vec_of(q, gu_b, y.gu_b) ||
            !vec("ln1.weight", y.ln1, q->D) || !vec("ln2.weight", y.ln2, q->D) || !mat("attn_out.weight", y.out) || !vec("attn_out.bias", y.out_b, q->D) ||
            !mat(down + ".weight", y.down) || !vec(down + ".bias", y.down_b, q->D) ||
            (!q->rms && (!vec("ln1.bias", y.ln1_b, q->D) || !vec("ln2.bias", y.ln2_b, q->D))))
            return "block weights";
        if (y.out.rows != q->D || y.out.cols != q->D || y.down.rows != q->D || y.down.cols != q->F)
            return "block shape";
    }
    auto vec = [&](const char * n, dw_t & o, uint32_t len) { return rd.values(n, f, ne) && f.size() == len && vec_of(q, f, o); };
    auto mat = [&](const char * n, dw_t & o) { return mat_file(q, rd, n, f, ne, o); };
    if (!vec("v.post_ln.weight", q->post_w, q->D) || (!q->rms && !vec("v.post_ln.bias", q->post_b, q->D)) || !mat("mm.0.weight", q->mm0) ||
        !vec("mm.0.bias", q->mm0_b, q->mm0.rows) || !mat("mm.2.weight", q->mm2) || !vec("mm.2.bias", q->mm2_b, q->mm2.rows))
        return "merger weights";
    const uint32_t G = 4 * q->D, T = q->max_T, D = q->D, R = q->max_rows, M = q->mm0.rows;
    q->E = q->mm2.rows;
    if (q->mm0.cols != G || q->mm2.cols != M)
        return "merger shape";
    if (qml_tensor_gemm_plan_create_f16(D, q->kpad, T, 0, &q->p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &q->p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &q->p_out) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(GU, D, T, 0, &q->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, q->F, T, 0, &q->p_down) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(M, G, R, 0, &q->p_mm0) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(q->E, M, R, 0, &q->p_mm2) != QML_TENSOR_OK)
        return "GEMM plans";
    const size_t wide = std::max<size_t>(std::max<size_t>(3 * D, GU), M);
    void * a[13];
    const size_t sz[13] = { QML_CAST(size_t, T) * q->kpad * 2, QML_CAST(size_t, T) * D * 4, QML_CAST(size_t, T) * wide * 4, QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * 3 * D * 2,
                            QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * std::max(q->F, M) * 2, QML_CAST(size_t, R) * q->E * 4, QML_CAST(size_t, T) * 8,
                            QML_CAST(size_t, T) * 8, QML_CAST(size_t, R) * 4, 16 };
    for (int i = 0; i < 13; i++)
        if (!dev_alloc(q, sz[i], &a[i]))
            return "buffers";
    q->px = QML_PTR_CAST(__half *, a[0]), q->res = QML_PTR_CAST(float *, a[1]), q->t = QML_PTR_CAST(float *, a[2]), q->xh = QML_PTR_CAST(__half *, a[3]), q->qkvh = QML_PTR_CAST(__half *, a[4]);
    q->qh = QML_PTR_CAST(__half *, a[5]), q->ah = QML_PTR_CAST(__half *, a[6]), q->fh = QML_PTR_CAST(__half *, a[7]), q->outd = QML_PTR_CAST(float *, a[8]), q->seg = QML_PTR_CAST(int32_t *, a[9]);
    q->segw = QML_PTR_CAST(int32_t *, a[10]), q->grp = QML_PTR_CAST(int32_t *, a[11]);
    // cuDNN attention over all patches for the full-attention layers (the window layers: the qml encoder attention on their
    // key ranges)
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, T, T, 3 * QML_CAST(int64_t, D), QML_CAST(int64_t, q->dh), 1.0f / sqrtf(QML_CAST(float, q->dh)), 0, 0, 1, 0 };
    if (qml_attention_sdpa_create(&sp, &q->sdpa) != QML_TENSOR_OK)
        q->sdpa = nullptr;
    return nullptr;
}

//------------------------------------------------------------
//Func : load_gemma3
//gemma3 (SigLIP, as llama.cpp converts it): patches with a bias (convolution), the position table, blocks of LayerNorm, Q / K / V
//with biases, output with bias, up, GELU (tanh form), down with biases (the converted SigLIP's swapped names put back by shape),
//the post LayerNorm; the projector averages 4 x 4 groups, RMS-norms them (soft_emb_norm) and projects them (input projection
//stored with the output innermost); idefics3: the same blocks, the projector a pixel shuffle of scale_factor and fc (no bias);
//fixed size, plans and buffers at load
//  in: q; g; rd
// out: NULL, or what failed
//------------------------------------------------------------
const char * load_gemma3(qml_vision_vit * q, const qml_gguf_t * g, reader_t & rd)
{
    auto u32 = [&](const char * k) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : 0u;
    };
    q->D = u32("clip.vision.embedding_length"), q->H = u32("clip.vision.attention.head_count"), q->F = u32("clip.vision.feed_forward_length");
    q->P = u32("clip.vision.patch_size");
    const uint32_t S = u32("clip.vision.image_size"), L = u32("clip.vision.block_count");
    const int64_t ke = qml_gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
    if (ke >= 0)
        q->eps = qml_gguf_get_val_f32(g, ke);
    const bool idf = q->kind == KIND_IDEFICS3;
    // idefics3: SigLIP's 384 px in patches of 14 (the convolution leaves the last 6 px out)
    if (!q->D || !q->H || q->D % q->H || !q->F || !q->P || !S || (S % q->P && !idf) || !L)
        return "hyperparameters";
    q->merge = idf ? u32("clip.vision.projector.scale_factor") : 4;     // patches per side of an output row (Gemma 3 avg pool 4)
    q->dh = q->D / q->H, q->n_pos = S / q->P, q->max_T = q->n_pos * q->n_pos;
    if ((q->dh != 64 && q->dh != 72) || q->merge < 2 || q->n_pos % q->merge)   // qml_attention_encoder; the projector's groups
        return "head size or patch grid";
    q->min_rows = q->max_rows = (q->n_pos / q->merge) * (q->n_pos / q->merge);
    q->kp = 3 * q->P * q->P, q->kpad = (q->kp + 7) / 8 * 8;                // f16 rows on 16-byte boundaries
    std::vector<float> f, b;
    std::vector<int64_t> ne;
    if (!rd.values("v.patch_embd.weight", f, ne) || f.size() != QML_CAST(size_t, q->kp) * q->D)
        return "patch embedding";
    std::vector<float> w(QML_CAST(size_t, q->D) * q->kpad, 0.0f);
    for (uint32_t d = 0; d < q->D; d++)
        memcpy(&w[QML_CAST(size_t, d) * q->kpad], &f[QML_CAST(size_t, d) * q->kp], QML_CAST(size_t, q->kp) * 4);
    if (!mat_of(q, w, q->D, q->patch_w))
        return "patch embedding";
    if (rd.ix.count("v.patch_embd.bias") && (!rd.values("v.patch_embd.bias", b, ne) || !vec_of(q, b, q->patch_b)))
        return "patch bias";
    const uint32_t T = q->max_T, R = q->max_rows;
    if (!rd.values("v.position_embd.weight", f, ne) || f.size() != QML_CAST(size_t, T) * q->D || !vec_of(q, f, q->pos))
        return "position table";
    q->layers.resize(L);
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        layer_t & y = q->layers[l];
        auto vec = [&](const std::string & n, dw_t & o) { return rd.values(p + n, f, ne) && f.size() > 0 && vec_of(q, f, o); };
        auto mat = [&](const std::string & n, dw_t & o) { return mat_file(q, rd, p + n, f, ne, o); };
        std::vector<float> qkv, qkv_b;
        for (const char * s : { "attn_q", "attn_k", "attn_v" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->D || !rd.values(p + s + ".bias", b, ne) || b.size() != q->D)
                return "attention weights";
            qkv.insert(qkv.end(), f.begin(), f.end());
            qkv_b.insert(qkv_b.end(), b.begin(), b.end());
        }
        if (!mat_of(q, qkv, 3 * q->D, y.qkv) || !vec_of(q, qkv_b, y.qkv_b) || !vec("ln1.weight", y.ln1) || !vec("ln1.bias", y.ln1_b) ||
            !mat("attn_out.weight", y.out) || !vec("attn_out.bias", y.out_b) || !vec("ln2.weight", y.ln2) || !vec("ln2.bias", y.ln2_b) ||
            !mat("ffn_up.weight", y.gate_up) || !vec("ffn_up.bias", y.gu_b) || !mat("ffn_down.weight", y.down) || !vec("ffn_down.bias", y.down_b))
            return "block weights";
        if (y.gate_up.rows == q->D && y.down.rows == q->F)
        {
            // the converted SigLIP names its first FFN matrix ffn_down and its second ffn_up (llama.cpp clip.cpp takes them by
            // shape as well)
            std::swap(y.gate_up, y.down);
            std::swap(y.gu_b, y.down_b);
        }
        if (y.out.rows != q->D || y.gate_up.rows != q->F || y.gate_up.cols != q->D || y.down.rows != q->D || y.down.cols != q->F)
            return "block shape";
    }
    const uint32_t G = q->merge * q->merge * q->D;                     // the projector's input width
    if (!rd.values("v.post_ln.weight", f, ne) || !vec_of(q, f, q->post_w) || !rd.values("v.post_ln.bias", f, ne) || !vec_of(q, f, q->post_b) ||
        (!idf && (!rd.values("mm.soft_emb_norm.weight", f, ne) || f.size() != q->D || !vec_of(q, f, q->pn_w))))
        return "post norm or projector norm";
    if (idf)
    {
        // fc stored [G][E] with the input innermost: the matrix as it is
        if (!rd.values("mm.model.fc.weight", f, ne) || ne.size() != 2 || ne[0] != G)
            return "projector fc";
        q->E = QML_CAST(uint32_t, ne[1]);
        if (!mat_of(q, f, q->E, q->proj))
            return "projector fc";
    }
    else
    {
        if (!rd.values("mm.input_projection.weight", f, ne) || ne.size() != 2 || ne[1] != q->D)
            return "input projection";
        q->E = QML_CAST(uint32_t, ne[0]);
        w.assign(QML_CAST(size_t, q->E) * q->D, 0.0f);
        for (uint32_t d = 0; d < q->D; d++)
            for (uint32_t e = 0; e < q->E; e++)
                w[QML_CAST(size_t, e) * q->D + d] = f[QML_CAST(size_t, d) * q->E + e];
        if (!mat_of(q, w, q->E, q->proj))
            return "input projection";
    }
    const uint32_t D = q->D, F = q->F, K = idf ? G : D;
    if (qml_tensor_gemm_plan_create_f16(D, q->kpad, T, 0, &q->p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &q->p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &q->p_out) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(F, D, T, 0, &q->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, F, T, 0, &q->p_down) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(q->E, K, R, 0, &q->p_proj) != QML_TENSOR_OK)
        return "GEMM plans";
    const size_t wide = std::max<size_t>(3 * D, F);
    // the Q | K | V rows get 128 rows more: cuDNN reads K and V up to the next 128-row boundary after the last row (reserve_qwen3)
    void * a[11];
    const size_t sz[11] = { QML_CAST(size_t, T) * q->kpad * 2, QML_CAST(size_t, T) * D * 4, QML_CAST(size_t, T) * wide * 4, QML_CAST(size_t, T) * D * 2, (QML_CAST(size_t, T) + 128) * 3 * D * 2,
                            QML_CAST(size_t, T) * 3 * D * 2, QML_CAST(size_t, T) * F * 2, QML_CAST(size_t, R) * D * 4, QML_CAST(size_t, R) * K * 2, QML_CAST(size_t, R) * q->E * 4, QML_CAST(size_t, T) * 8 };
    for (int i = 0; i < 11; i++)
        if (!dev_alloc(q, sz[i], &a[i]))
            return "buffers";
    q->px = QML_PTR_CAST(__half *, a[0]), q->res = QML_PTR_CAST(float *, a[1]), q->t = QML_PTR_CAST(float *, a[2]), q->xh = QML_PTR_CAST(__half *, a[3]), q->qkvh = QML_PTR_CAST(__half *, a[4]);
    q->ah = QML_PTR_CAST(__half *, a[5]), q->fh = QML_PTR_CAST(__half *, a[6]), q->pooled = QML_PTR_CAST(float *, a[7]), q->ph = QML_PTR_CAST(__half *, a[8]), q->outd = QML_PTR_CAST(float *, a[9]);
    q->seg = QML_PTR_CAST(int32_t *, a[10]);
    std::vector<int32_t> seg(2 * QML_CAST(size_t, T));
    for (uint32_t r = 0; r < T; r++)
        seg[r] = 0, seg[T + r] = QML_CAST(int32_t, T);
    if (cudaMemcpy(q->seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "buffers";
    // cuDNN attention (bidirectional, K and V read in place from the QKV rows); without it (not built, shape refused) the
    // qml encoder attention, 21.7 ms of the 23 ms of a block on H200
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, T, T, 3 * QML_CAST(int64_t, D), QML_CAST(int64_t, q->dh), 1.0f / sqrtf(QML_CAST(float, q->dh)), 0, 0, 1, 0 };
    if (qml_attention_sdpa_create(&sp, &q->sdpa) != QML_TENSOR_OK)
        q->sdpa = nullptr;
    return nullptr;
}

//------------------------------------------------------------
//Func : load_qwen3
//qwen3vl_merger (Qwen3-VL / Qwen3.5; llama.cpp libmtmd models/qwen3vl.cpp): the patch embedding's two temporal kernels summed
//with its bias, the position table (resized to each image), blocks of LayerNorm, Q | K | V with its bias, 2D M-RoPE, output with
//bias, up, GELU (tanh form), down with biases, the post LayerNorm, the merger (mm.0, GELU erf, mm.2) and the deepstack mergers
//(v.deepstack.<layer>.*); GEMM plans for 4,096 output rows. Buffers and the cuDNN plan grow with the images (reserve_qwen3)
//  in: q; g; rd
// out: NULL, or what failed
//------------------------------------------------------------
const char * load_qwen3(qml_vision_vit * q, const qml_gguf_t *, reader_t & rd)
{
    auto u32 = [&](const char * k) { return rd.u32(k); };
    q->D = u32("clip.vision.embedding_length"), q->H = u32("clip.vision.attention.head_count"), q->F = u32("clip.vision.feed_forward_length");
    q->P = u32("clip.vision.patch_size"), q->E = u32("clip.vision.projection_dim");
    const uint32_t L = u32("clip.vision.block_count"), merge = u32("clip.vision.spatial_merge_size");
    q->merge = 2, q->min_rows = 8, q->max_rows = rd.max_rows ? rd.max_rows : 4096;   // llama.cpp set_limit_image_tokens(8, 4096)
    q->eps = rd.f32("clip.vision.attention.layer_norm_epsilon", q->eps);
    if (!q->D || !q->H || q->D % q->H || !q->F || !q->P || !q->E || !L || (merge && merge != 2))
        return "hyperparameters";
    q->dh = q->D / q->H;
    if (q->dh != 64 && q->dh != 72)                                    // qml_attention_encoder
        return "head size";
    q->kp = 3 * q->P * q->P, q->kpad = q->kp;
    std::vector<float> w0, w1, f;
    std::vector<int64_t> ne0, ne1, ne;
    if (!rd.values("v.patch_embd.weight", w0, ne0) || !rd.values("v.patch_embd.weight.1", w1, ne1) || w0.size() != w1.size() ||
        w0.size() != QML_CAST(size_t, q->kp) * q->D)
        return "patch embedding";
    // a pair of video frames takes one temporal kernel each (the model's Conv3D); a still image is the same frame twice
    std::vector<float> w2(QML_CAST(size_t, 2) * q->kp * q->D);
    for (uint32_t d = 0; d < q->D; d++)
    {
        memcpy(&w2[QML_CAST(size_t, d) * 2 * q->kp], &w0[QML_CAST(size_t, d) * q->kp], QML_CAST(size_t, q->kp) * 4);
        memcpy(&w2[QML_CAST(size_t, d) * 2 * q->kp + q->kp], &w1[QML_CAST(size_t, d) * q->kp], QML_CAST(size_t, q->kp) * 4);
    }
    if (!mat_of(q, w2, q->D, q->patch_w2))
        return "patch embedding";
    for (size_t i = 0; i < w0.size(); i++)
        w0[i] += w1[i];
    auto vec = [&](const std::string & n, dw_t & o) { return rd.values(n, f, ne) && vec_of(q, f, o); };
    auto mat = [&](const std::string & n, dw_t & o) { return mat_file(q, rd, n, f, ne, o); };
    if (!mat_of(q, w0, q->D, q->patch_w) || !vec("v.patch_embd.bias", q->patch_b))
        return "patch embedding";
    if (!rd.values("v.position_embd.weight", q->pos_tab, ne0) || ne0.size() != 2 || ne0[0] != q->D)
        return "position table";
    q->side = QML_CAST(uint32_t, std::lround(std::sqrt(QML_CAST(double, ne0[1]))));
    if (QML_CAST(int64_t, q->side) * q->side != ne0[1])
        return "position table";
    q->layers.resize(L);
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        layer_t & y = q->layers[l];
        if (!vec(p + "ln1.weight", y.ln1) || !vec(p + "ln1.bias", y.ln1_b) || !mat(p + "attn_qkv.weight", y.qkv) || !vec(p + "attn_qkv.bias", y.qkv_b) ||
            !mat(p + "attn_out.weight", y.out) || !vec(p + "attn_out.bias", y.out_b) || !vec(p + "ln2.weight", y.ln2) || !vec(p + "ln2.bias", y.ln2_b) ||
            !mat(p + "ffn_up.weight", y.gate_up) || !vec(p + "ffn_up.bias", y.gu_b) || !mat(p + "ffn_down.weight", y.down) || !vec(p + "ffn_down.bias", y.down_b))
            return "block weights";
        if (y.qkv.rows != 3 * q->D || y.qkv.cols != q->D || y.gate_up.rows != q->F || y.down.cols != q->F)
            return "block shape";
    }
    if (!vec("v.post_ln.weight", q->post_w) || !vec("v.post_ln.bias", q->post_b) || !mat("mm.0.weight", q->mm0) || !vec("mm.0.bias", q->mm0_b) ||
        !mat("mm.2.weight", q->mm2) || !vec("mm.2.bias", q->mm2_b))
        return "merger weights";
    const uint32_t G = 4 * q->D;
    if (q->mm0.cols != G || q->mm2.cols != q->mm0.rows || q->mm2.rows != q->E)
        return "merger shape";
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string p = "v.deepstack." + std::to_string(l) + ".";
        if (!rd.ix.count(p + "fc1.weight"))
            continue;
        deepstack_t d;
        d.layer = l;
        if (!vec(p + "norm.weight", d.nw) || !vec(p + "norm.bias", d.nb) || !mat(p + "fc1.weight", d.fc1) || !vec(p + "fc1.bias", d.fc1_b) ||
            !mat(p + "fc2.weight", d.fc2) || !vec(p + "fc2.bias", d.fc2_b))
            return "deepstack weights";
        if (d.fc1.cols != G || d.fc2.cols != d.fc1.rows || d.fc2.rows != q->E || (!q->deep.empty() && d.fc1.rows != q->deep[0].fc1.rows) || d.fc1.rows > G)
            return "deepstack shape";
        q->deep.push_back(d);
    }
    const uint32_t T = q->max_rows * 4, D = q->D, F = q->F;
    if (qml_tensor_gemm_plan_create_f16(D, q->kp, T, 0, &q->p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(D, 2 * q->kp, T, 0, &q->p_patch2) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &q->p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &q->p_out) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(F, D, T, 0, &q->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, F, T, 0, &q->p_down) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(q->mm0.rows, G, q->max_rows, 0, &q->p_mm0) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(q->E, q->mm0.rows, q->max_rows, 0, &q->p_mm2) != QML_TENSOR_OK ||
        (!q->deep.empty() && (qml_tensor_gemm_plan_create_f16(q->deep[0].fc1.rows, G, q->max_rows, 0, &q->p_ds1) != QML_TENSOR_OK ||
                              qml_tensor_gemm_plan_create_f16(q->E, q->deep[0].fc1.rows, q->max_rows, 0, &q->p_ds2) != QML_TENSOR_OK)))
        return "GEMM plans";
    return nullptr;
}

//------------------------------------------------------------
//Func : load_clip
//internvl (InternVL 300M ViT: llama.cpp libmtmd models/internvl.cpp) and mlp (LLaVA-1.5: models/llava.cpp): patches with a bias
//(internvl), the class row and the position table, LayerNorm before the blocks (mlp), blocks of LayerNorm, Q / K / V and output
//with biases, layer scales (internvl), feed-forward up, GELU (internvl: tanh form; mlp: GELU quick), down with biases (the old
//converter's swapped up / down names put back); mlp uses all blocks but the last (llama.cpp: the second-to-last layer's output).
//Projector: internvl the 2 x 2 shuffle, LayerNorm (eps 1e-5), mlp.1, GELU, mlp.3; mlp mm.0, GELU, mm.2. Fixed size (image_size)
//  in: q; g; rd
// out: NULL, or what failed
//------------------------------------------------------------
const char * load_clip(qml_vision_vit * q, const qml_gguf_t * g, reader_t & rd)
{
    auto u32 = [&](const char * k, uint32_t def) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : def;
    };
    const bool ivl = q->kind == KIND_INTERNVL;
    q->D = u32("clip.vision.embedding_length", 0), q->H = u32("clip.vision.attention.head_count", 0), q->P = u32("clip.vision.patch_size", 0);
    const uint32_t S = u32("clip.vision.image_size", 0), L = u32("clip.vision.block_count", 0);
    q->merge = ivl ? u32("clip.vision.projector.scale_factor", 2) : 1;
    q->rms = false, q->ffn = ivl ? 3 : 1;
    const int64_t ke = qml_gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
    if (ke >= 0)
        q->eps = qml_gguf_get_val_f32(g, ke);
    if (!q->D || !q->H || q->D % q->H || !q->P || !S || S % (q->P * q->merge) || !L || (ivl && q->merge != 2) || (ivl && q->D == 3200))
        return "hyperparameters (the InternViT-6B files are not taken)";
    q->dh = q->D / q->H;
    if (q->dh != 64 && q->dh != 72 && q->dh != 80)
        return "head size";
    const uint32_t N = (S / q->P) * (S / q->P), T = N + 1;
    q->n_pos = S / q->P, q->max_T = T, q->min_rows = q->max_rows = N / (q->merge * q->merge);
    q->n_use = ivl ? L : L - 1;
    q->kp = 3 * q->P * q->P, q->kpad = (q->kp + 7) / 8 * 8;
    std::vector<float> f;
    std::vector<int64_t> ne;
    if (!rd.values("v.patch_embd.weight", f, ne) || f.size() != QML_CAST(size_t, q->kp) * q->D)
        return "patch embedding";
    std::vector<float> w(QML_CAST(size_t, q->D) * q->kpad, 0.0f);
    for (uint32_t d = 0; d < q->D; d++)
        memcpy(&w[QML_CAST(size_t, d) * q->kpad], &f[QML_CAST(size_t, d) * q->kp], QML_CAST(size_t, q->kp) * 4);
    auto vec = [&](const std::string & n, dw_t & o, uint32_t len) { return rd.values(n, f, ne) && f.size() == len && vec_of(q, f, o); };
    auto mat = [&](const std::string & n, dw_t & o) { return mat_file(q, rd, n, f, ne, o); };
    if (!mat_of(q, w, q->D, q->patch_w) || (rd.ix.count("v.patch_embd.bias") && !vec("v.patch_embd.bias", q->patch_b, q->D)) ||
        !vec("v.class_embd", q->cls, q->D) || !vec("v.position_embd.weight", q->pos, T * q->D))
        return "patch embedding, class row or position table";
    if (!ivl && (!vec("v.pre_ln.weight", q->pre_w, q->D) || !vec("v.pre_ln.bias", q->pre_b, q->D)))
        return "LayerNorm before the blocks";
    // the feed-forward width and the converter's names: up reads D values (llama.cpp is_ffn_swapped for mlp files)
    const bool swapped = !ivl && rd.values("v.blk.0.ffn_down.weight", f, ne) && ne.size() == 2 && ne[0] == q->D;
    const std::string up = swapped ? "ffn_down" : "ffn_up", down = swapped ? "ffn_up" : "ffn_down";
    if (!rd.values("v.blk.0." + up + ".weight", f, ne) || ne.size() != 2 || ne[0] != q->D)
        return "feed-forward weights";
    q->F = QML_CAST(uint32_t, ne[1]);
    q->layers.resize(q->n_use);
    for (uint32_t l = 0; l < q->n_use; l++)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        layer_t & y = q->layers[l];
        std::vector<float> qkv, qkv_b;
        for (const char * s : { "attn_q", "attn_k", "attn_v" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->D)
                return "attention weights";
            qkv.insert(qkv.end(), f.begin(), f.end());
            if (!rd.values(p + s + ".bias", f, ne) || f.size() != q->D)
                return "attention biases";
            qkv_b.insert(qkv_b.end(), f.begin(), f.end());
        }
        if (!mat_of(q, qkv, 3 * q->D, y.qkv) || !vec_of(q, qkv_b, y.qkv_b) || !vec(p + "ln1.weight", y.ln1, q->D) || !vec(p + "ln1.bias", y.ln1_b, q->D) ||
            !vec(p + "ln2.weight", y.ln2, q->D) || !vec(p + "ln2.bias", y.ln2_b, q->D) || !mat(p + "attn_out.weight", y.out) ||
            !vec(p + "attn_out.bias", y.out_b, q->D) || !mat(p + up + ".weight", y.gate_up) || !vec(p + up + ".bias", y.gu_b, q->F) ||
            !mat(p + down + ".weight", y.down) || !vec(p + down + ".bias", y.down_b, q->D) ||
            (ivl && (!vec(p + "ls1.weight", y.ls1, q->D) || !vec(p + "ls2.weight", y.ls2, q->D))))
            return "block weights";
        if (y.out.rows != q->D || y.gate_up.rows != q->F || y.down.rows != q->D || y.down.cols != q->F)
            return "block shape";
    }
    const uint32_t G = ivl ? 4 * q->D : q->D, R = q->max_rows;
    if (ivl ? !vec("mm.model.mlp.0.weight", q->pn_w, G) || !vec("mm.model.mlp.0.bias", q->pn_b, G) || !mat("mm.model.mlp.1.weight", q->mm0) ||
                  !vec("mm.model.mlp.1.bias", q->mm0_b, q->mm0.rows) || !mat("mm.model.mlp.3.weight", q->mm2) || !vec("mm.model.mlp.3.bias", q->mm2_b, q->mm2.rows)
            : !mat("mm.0.weight", q->mm0) || !vec("mm.0.bias", q->mm0_b, q->mm0.rows) || !mat("mm.2.weight", q->mm2) || !vec("mm.2.bias", q->mm2_b, q->mm2.rows))
        return "projector weights";
    if (q->mm0.cols != G || q->mm2.cols != q->mm0.rows)
        return "projector shape";
    q->E = q->mm2.rows;
    const uint32_t D = q->D, M = q->mm0.rows, F = q->F;
    if (qml_tensor_gemm_plan_create_f16(D, q->kpad, T, 0, &q->p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &q->p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &q->p_out) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(F, D, T, 0, &q->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, F, T, 0, &q->p_down) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(M, G, T, 0, &q->p_mm0) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(q->E, M, T, 0, &q->p_mm2) != QML_TENSOR_OK)
        return "GEMM plans";
    const size_t wide = std::max<size_t>(std::max<size_t>(3 * D, F), M);
    // the Q | K | V rows get 128 rows more: cuDNN reads K and V up to the next 128-row boundary after the last row (reserve_qwen3)
    void * a[12];
    const size_t sz[12] = { QML_CAST(size_t, T) * q->kpad * 2, QML_CAST(size_t, T) * D * 4, QML_CAST(size_t, T) * wide * 4, QML_CAST(size_t, T) * std::max(D, G) * 2, (QML_CAST(size_t, T) + 128) * 3 * D * 2,
                            QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * std::max(F, M) * 2, QML_CAST(size_t, T) * q->E * 4, QML_CAST(size_t, T) * 8,
                            QML_CAST(size_t, R) * G * 4, 16 };
    for (int i = 0; i < 12; i++)
        if (!dev_alloc(q, sz[i], &a[i]))
            return "buffers";
    q->px = QML_PTR_CAST(__half *, a[0]), q->res = QML_PTR_CAST(float *, a[1]), q->t = QML_PTR_CAST(float *, a[2]), q->xh = QML_PTR_CAST(__half *, a[3]), q->qkvh = QML_PTR_CAST(__half *, a[4]);
    q->qh = QML_PTR_CAST(__half *, a[5]), q->ah = QML_PTR_CAST(__half *, a[6]), q->fh = QML_PTR_CAST(__half *, a[7]), q->outd = QML_PTR_CAST(float *, a[8]), q->seg = QML_PTR_CAST(int32_t *, a[9]);
    q->cat = QML_PTR_CAST(float *, a[10]);
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, T, T, 3 * QML_CAST(int64_t, D), QML_CAST(int64_t, q->dh), 1.0f / sqrtf(QML_CAST(float, q->dh)), 0, 0, 1, 0 };
    if (qml_attention_sdpa_create(&sp, &q->sdpa) != QML_TENSOR_OK)
        q->sdpa = nullptr;
    return nullptr;
}

//------------------------------------------------------------
//Func : load_pixtral
//pixtral (llama.cpp libmtmd models/pixtral.cpp, Pixtral-12B: no patch merger): patches of 16 px without a bias, an RMS norm
//before the blocks, blocks of RMS norms, Q / K / V and output without biases, 2D RoPE (theta 10000), SwiGLU feed-forward; the
//projector mm.1, GELU (tanh form), mm.2 with biases; the [IMG_BREAK] row; plans and buffers for 1,024 patches. With a patch
//merger (a Mistral folder, qml_vision_vit_create_dir): an RMS norm after the blocks and the merger over 2 x 2 patches before the
//projector, which has no biases; plans and buffers for the largest image's patches (clip.vision.image_size squared)
//  in: q; g; rd
// out: NULL, or what failed
//------------------------------------------------------------
const char * load_pixtral(qml_vision_vit * q, reader_t & rd)
{
    auto u32 = [&](const char * k, uint32_t def) { const uint32_t v = rd.u32(k); return v ? v : def; };
    q->D = u32("clip.vision.embedding_length", 0), q->H = u32("clip.vision.attention.head_count", 0), q->F = u32("clip.vision.feed_forward_length", 0);
    q->P = u32("clip.vision.patch_size", 0), q->merge = u32("clip.vision.spatial_merge_size", 1);
    q->min_rows = 8, q->max_rows = 1024;                        // llama.cpp set_limit_image_tokens(8, 1024)
    q->rms = true, q->ffn = 2, q->theta = 10000.0f;
    const uint32_t L = u32("clip.vision.block_count", 0);
    q->eps = rd.f32("clip.vision.attention.layer_norm_epsilon", q->eps);
    const bool mrg = rd.st != nullptr;                          // a folder: with the patch merger
    if (!q->D || !q->H || q->D % q->H || !q->F || !q->P || !L || q->merge != (mrg ? 2u : 1u) || (!mrg && rd.ix.count("mm.patch_merger.weight")))
        return "hyperparameters (a patch merger: Mistral Small 3.1 files are not taken)";
    if (mrg)
    {
        q->side_max = u32("clip.vision.image_size", 0);
        const uint32_t side = (q->side_max + 2 * q->P - 1) / (2 * q->P);
        if (!side)
            return "hyperparameters (image size)";
        q->min_rows = 1, q->max_rows = side * side;
    }
    q->dh = q->D / q->H;
    if (q->dh % 4 || q->dh < 64 || q->dh > 128)
        return "head size";
    q->max_T = q->max_rows * q->merge * q->merge;
    q->kp = 3 * q->P * q->P, q->kpad = (q->kp + 7) / 8 * 8;
    std::vector<float> f;
    std::vector<int64_t> ne;
    if (!rd.values("v.patch_embd.weight", f, ne) || f.size() != QML_CAST(size_t, q->kp) * q->D || rd.ix.count("v.patch_embd.bias"))
        return "patch embedding";
    std::vector<float> w(QML_CAST(size_t, q->D) * q->kpad, 0.0f);
    for (uint32_t d = 0; d < q->D; d++)
        memcpy(&w[QML_CAST(size_t, d) * q->kpad], &f[QML_CAST(size_t, d) * q->kp], QML_CAST(size_t, q->kp) * 4);
    if (!mat_of(q, w, q->D, q->patch_w))
        return "patch embedding";
    q->layers.resize(L);
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        layer_t & y = q->layers[l];
        auto vec = [&](const std::string & n, dw_t & o, uint32_t len) { return rd.values(p + n, f, ne) && f.size() == len && vec_of(q, f, o); };
        auto mat = [&](const std::string & n, dw_t & o) { return mat_file(q, rd, p + n, f, ne, o); };
        std::vector<float> qkv, gu;
        for (const char * s : { "attn_q", "attn_k", "attn_v" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->D || rd.ix.count(p + s + ".bias"))
                return "attention weights";
            qkv.insert(qkv.end(), f.begin(), f.end());
        }
        for (const char * s : { "ffn_gate", "ffn_up" })
        {
            if (!rd.values(p + s + ".weight", f, ne) || f.size() != QML_CAST(size_t, q->D) * q->F || rd.ix.count(p + s + ".bias"))
                return "feed-forward weights";
            gu.insert(gu.end(), f.begin(), f.end());
        }
        if (!mat_of(q, qkv, 3 * q->D, y.qkv) || !mat_of(q, gu, 2 * q->F, y.gate_up) || !vec("ln1.weight", y.ln1, q->D) || !vec("ln2.weight", y.ln2, q->D) ||
            !mat("attn_out.weight", y.out) || !mat("ffn_down.weight", y.down))
            return "block weights";
        if (y.out.rows != q->D || y.down.rows != q->D || y.down.cols != q->F || rd.ix.count(p + "attn_out.bias") || rd.ix.count(p + "ffn_down.bias"))
            return "block shape";
    }
    auto vec = [&](const char * n, dw_t & o, uint32_t len) { return rd.values(n, f, ne) && f.size() == len && vec_of(q, f, o); };
    auto mat = [&](const char * n, dw_t & o) { return mat_file(q, rd, n, f, ne, o); };
    if (!vec("v.pre_ln.weight", q->pre_w, q->D) || !mat("mm.1.weight", q->mm0) || (!mrg && !vec("mm.1.bias", q->mm0_b, q->mm0.rows)) || !mat("mm.2.weight", q->mm2) ||
        (!mrg && !vec("mm.2.bias", q->mm2_b, q->mm2.rows)) || q->mm0.cols != q->D || q->mm2.cols != q->mm0.rows)
        return "projector weights";
    if (mrg && (!vec("mm.input_norm.weight", q->mrg_w, q->D) || !mat("mm.patch_merger.weight", q->mrg) || q->mrg.rows != q->D || q->mrg.cols != 4 * q->D))
        return "patch merger";
    q->E = q->mm2.rows;
    if (!vec("v.token_embd.img_break", q->brk, q->E))
        return "[IMG_BREAK] row";
    const uint32_t T = q->max_T, R = q->max_rows, D = q->D, M = q->mm0.rows, GU = 2 * q->F;
    if (qml_tensor_gemm_plan_create_f16(D, q->kpad, T, 0, &q->p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &q->p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &q->p_out) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(GU, D, T, 0, &q->p_gu) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, q->F, T, 0, &q->p_down) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(M, D, R, 0, &q->p_mm0) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(q->E, M, R, 0, &q->p_mm2) != QML_TENSOR_OK || (mrg && qml_tensor_gemm_plan_create_f16(D, 4 * D, R, 0, &q->p_mrg) != QML_TENSOR_OK))
        return "GEMM plans";
    const size_t wide = std::max<size_t>(3 * D, GU);
    void * a[11];
    const size_t sz[11] = { QML_CAST(size_t, T) * q->kpad * 2, QML_CAST(size_t, T) * D * 4, std::max(QML_CAST(size_t, T) * wide, QML_CAST(size_t, R) * M) * 4, QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * 3 * D * 2,
                            QML_CAST(size_t, T) * D * 2, QML_CAST(size_t, T) * D * 2, std::max(QML_CAST(size_t, T) * q->F, QML_CAST(size_t, R) * M) * 2, QML_CAST(size_t, R) * q->E * 4, QML_CAST(size_t, T) * 8, 16 };
    for (int i = 0; i < 11; i++)
        if (!dev_alloc(q, sz[i], &a[i]))
            return "buffers";
    q->px = QML_PTR_CAST(__half *, a[0]), q->res = QML_PTR_CAST(float *, a[1]), q->t = QML_PTR_CAST(float *, a[2]), q->xh = QML_PTR_CAST(__half *, a[3]), q->qkvh = QML_PTR_CAST(__half *, a[4]);
    q->qh = QML_PTR_CAST(__half *, a[5]), q->ah = QML_PTR_CAST(__half *, a[6]), q->fh = QML_PTR_CAST(__half *, a[7]), q->outd = QML_PTR_CAST(float *, a[8]), q->seg = QML_PTR_CAST(int32_t *, a[9]);
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, T, T, 3 * QML_CAST(int64_t, D), QML_CAST(int64_t, q->dh), 1.0f / sqrtf(QML_CAST(float, q->dh)), 0, 0, 1, 0 };
    if (qml_attention_sdpa_create(&sp, &q->sdpa) != QML_TENSOR_OK)
        q->sdpa = nullptr;
    if (!q->sdpa && q->dh != 64 && q->dh != 72)                 // the qml encoder attention's head sizes
        return "attention plan";
    return nullptr;
}
} // namespace

//------------------------------------------------------------
//Func : qml_vision_vit_create
//  in: g; path; device; out (out)
// out: see qml_vision_vit.h
//------------------------------------------------------------
qml_status_t qml_vision_vit_create(const qml_gguf_t * g, const char * path, int device, qml_vision_vit ** out)
{
    *out = nullptr;
    int64_t kp = qml_gguf_find_key(g, "clip.projector_type");
    if (kp < 0)
        kp = qml_gguf_find_key(g, "clip.vision.projector_type");   // newer converters (Gemma 4)
    const int64_t kl = qml_gguf_find_key(g, "clip.has_llava_projector");   // older LLaVA files: no projector type
    const std::string pt = kp >= 0 ? qml_gguf_get_val_str(g, kp) : kl >= 0 && qml_gguf_get_val_bool(g, kl) ? "mlp" : "";
    const kind_t kind = pt == "gemma4v" ? KIND_GEMMA4V : pt == "qwen2vl_merger" ? KIND_QWEN2VL : pt == "qwen2.5vl_merger" ? KIND_QWEN25VL
                        : pt == "pixtral" ? KIND_PIXTRAL : pt == "internvl" ? KIND_INTERNVL : pt == "mlp" ? KIND_MLP
                        : pt == "qwen3vl_merger" ? KIND_QWEN3VL : pt == "gemma3" ? KIND_GEMMA3 : pt == "idefics3" ? KIND_IDEFICS3 : QML_CAST(kind_t, 0);
    if (!kind)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: projector '%s' is not a kind of the ViT encoder "
                             "(gemma3, gemma4v, idefics3, qwen2vl_merger, qwen2.5vl_merger, qwen3vl_merger, pixtral, internvl, mlp)", pt.c_str());
    if (cudaSetDevice(device) != cudaSuccess)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision: CUDA device %d", device);
    }
    qml_vision_vit * q = new qml_vision_vit;
    q->device = device, q->kind = kind;
    reader_t rd;
    rd.g = g;
    rd.fd = open(path, O_RDONLY);
    for (int64_t i = 0; i < qml_gguf_get_n_tensors(g); i++)
        rd.ix[qml_gguf_get_tensor_name(g, i)] = i;
    const char * why = rd.fd < 0 ? "open" : cudaStreamCreateWithFlags(&q->st, cudaStreamNonBlocking) != cudaSuccess ? "stream"
                       : kind == KIND_GEMMA4V ? load(q, g, rd) : kind == KIND_PIXTRAL ? load_pixtral(q, rd)
                       : kind == KIND_INTERNVL || kind == KIND_MLP ? load_clip(q, g, rd) : kind == KIND_QWEN3VL ? load_qwen3(q, g, rd)
                       : kind == KIND_GEMMA3 || kind == KIND_IDEFICS3 ? load_gemma3(q, g, rd)
                       : load_qwen(q, g, rd);
    if (rd.fd >= 0)
        close(rd.fd);
    if (why)
    {
        const bool mem = cudaGetLastError() == cudaErrorMemoryAllocation;
        qml_vision_vit_destroy(q);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, mem ? QML_E_NO_MEMORY : QML_E_FORMAT), "vision (%s): %s%s%s", pt.c_str(), why,
                             rd.missing.empty() ? "" : ": ", rd.missing.c_str());
    }
    *out = q;
    return QML_OK;
}

//------------------------------------------------------------
//Func : create_mistral
//kind pixtral from a Mistral folder (params.json's vision_encoder, the tensors by their Mistral names): the encoder with a patch
//merger over 2 x 2 patches and a projector without biases; the [IMG_BREAK] row from the token table
//  in: dir; text — params.json; device; out (out)
// out: as qml_vision_vit_create_dir
//------------------------------------------------------------
static qml_status_t create_mistral(const char * dir, const std::string & text, int device, qml_vision_vit ** out)
{
    qml_json_t j;
    std::string err;
    const qml_json_t * ve = qml_json_parse(text.data(), text.size(), &j, &err) ? j.get("vision_encoder") : nullptr;
    const qml_json_t * id = ve ? ve->get("mm_projector_id") : nullptr;
    const qml_json_t * tg = ve ? ve->get("projector_gelu_tanh_approximate") : nullptr, * pn = ve ? ve->get("add_pre_mm_projector_layer_norm") : nullptr;
    const qml_json_t * ab = ve ? ve->get("adapter_bias") : nullptr;
    auto yes = [](const qml_json_t * v) { return v && v->kind == qml_json_t::BOOL && v->b; };
    if (!id || id->kind != qml_json_t::STR || id->str != "patch_merge" || !yes(tg) || !yes(pn) || yes(ab))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: %s/params.json has no vision_encoder with a patch merger "
                             "(patch_merge, a norm before it, GELU tanh, no biases)", dir);
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision: %s: safetensors index", dir);
    auto num = [&](const qml_json_t * o, const char * k, double dflt) {
        const qml_json_t * v = o->get(k);
        return v && v->kind == qml_json_t::NUM ? v->num : dflt;
    };
    reader_t rd;
    rd.st = &ix;
    rd.keys = { { "clip.vision.embedding_length", num(ve, "hidden_size", 0) }, { "clip.vision.attention.head_count", num(ve, "num_attention_heads", 0) },
                { "clip.vision.feed_forward_length", num(ve, "intermediate_size", 0) }, { "clip.vision.patch_size", num(ve, "patch_size", 0) },
                { "clip.vision.block_count", num(ve, "num_hidden_layers", 0) }, { "clip.vision.spatial_merge_size", num(ve, "spatial_merge_size", 1) },
                { "clip.vision.image_size", num(ve, "max_image_size", num(ve, "image_size", 0)) }, { "clip.vision.attention.layer_norm_epsilon", 1e-5 } };
    if (QML_FLOAT_NOT_EQ(num(ve, "rope_theta", 0), 10000.0) || QML_FLOAT_NOT_EQ(num(&j, "norm_eps", 1e-5), 1e-5))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: %s/params.json: rope_theta 10000 and norm_eps 1e-5 only", dir);
    // the [IMG_BREAK] row of the token table as a tensor of its own
    const int64_t brk = QML_CAST(int64_t, num(ve, "image_break_token_id", -1));
    auto te = ix.find("tok_embeddings.weight");
    if (te != ix.end() && te->second.shape.size() == 2 && brk >= 0 && brk < te->second.shape[0])
    {
        qml_st_entry_t row = te->second;
        row.bytes /= QML_CAST(uint64_t, row.shape[0]), row.off += row.bytes * QML_CAST(uint64_t, brk), row.shape = { row.shape[1] };
        ix["tok_embeddings.img_break"] = row;
    }
    // the mmproj names (llama.cpp's conversion of Pixtral) of the folder's tensors
    rd.names = { { "v.patch_embd.weight", "vision_encoder.patch_conv.weight" }, { "v.pre_ln.weight", "vision_encoder.ln_pre.weight" },
                 { "mm.input_norm.weight", "pre_mm_projector_norm.weight" }, { "mm.patch_merger.weight", "patch_merger.merging_layer.weight" },
                 { "mm.1.weight", "vision_language_adapter.w_in.weight" }, { "mm.2.weight", "vision_language_adapter.w_out.weight" },
                 { "v.token_embd.img_break", "tok_embeddings.img_break" } };
    const uint32_t L = QML_CAST(uint32_t, num(ve, "num_hidden_layers", 0));
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string a = "v.blk." + std::to_string(l) + ".", b = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        for (const auto & m : { std::make_pair("ln1", "attention_norm"), std::make_pair("ln2", "ffn_norm"), std::make_pair("attn_q", "attention.wq"),
                                std::make_pair("attn_k", "attention.wk"), std::make_pair("attn_v", "attention.wv"), std::make_pair("attn_out", "attention.wo"),
                                std::make_pair("ffn_gate", "feed_forward.w1"), std::make_pair("ffn_down", "feed_forward.w2"), std::make_pair("ffn_up", "feed_forward.w3") })
            rd.names[a + m.first + ".weight"] = b + m.second + ".weight";
    }
    for (const auto & m : rd.names)
        rd.ix[m.first] = 0;
    if (cudaSetDevice(device) != cudaSuccess)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision: CUDA device %d", device);
    }
    qml_vision_vit * q = new qml_vision_vit;
    q->device = device, q->kind = KIND_PIXTRAL;
    const char * why = cudaStreamCreateWithFlags(&q->st, cudaStreamNonBlocking) != cudaSuccess ? "stream" : load_pixtral(q, rd);
    if (why)
    {
        const bool mem = cudaGetLastError() == cudaErrorMemoryAllocation;
        qml_vision_vit_destroy(q);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, mem ? QML_E_NO_MEMORY : QML_E_FORMAT), "vision (%s): %s%s%s", dir, why,
                             rd.missing.empty() ? "" : ": ", rd.missing.c_str());
    }
    *out = q;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vision_vit_create_dir
//  in: dir; prefix; device; max_rows; out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_vision_vit_create_dir(const char * dir, const char * prefix, int device, uint32_t max_rows, qml_vision_vit ** out)
{
    *out = nullptr;
    std::ifstream pf(std::string(dir) + "/params.json");
    if (pf)                                                     // mistral_common's format: the model's own vision encoder
        return create_mistral(dir, std::string((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>()), device, out);
    std::ifstream cf(std::string(dir) + "/config.json");
    const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    qml_json_t j;
    std::string err;
    const qml_json_t * vc = qml_json_parse(cfg.data(), cfg.size(), &j, &err) ? j.get("vision_config") : nullptr;
    const qml_json_t * mt = vc ? vc->get("model_type") : nullptr;
    if (!vc || !mt || mt->kind != qml_json_t::STR || (mt->str != "qwen3_vl" && mt->str != "qwen3_vl_moe"))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: %s/config.json has no Qwen3-VL vision_config", dir);
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision: %s: safetensors index", dir);
    reader_t rd;
    rd.st = &ix, rd.max_rows = max_rows;
    auto num = [&](const char * k, double dflt) {
        const qml_json_t * v = vc->get(k);
        return v && v->kind == qml_json_t::NUM ? v->num : dflt;
    };
    rd.keys = { { "clip.vision.embedding_length", num("hidden_size", 0) }, { "clip.vision.attention.head_count", num("num_heads", 0) },
                { "clip.vision.feed_forward_length", num("intermediate_size", 0) }, { "clip.vision.patch_size", num("patch_size", 0) },
                { "clip.vision.projection_dim", num("out_hidden_size", 0) }, { "clip.vision.block_count", num("depth", 0) },
                { "clip.vision.spatial_merge_size", num("spatial_merge_size", 2) }, { "clip.vision.attention.layer_norm_epsilon", 1e-6 } };
    // the mmproj names (llama.cpp's conversion of Qwen3-VL) of the folder's tensors
    const std::string v = std::string(prefix);
    rd.names = { { "v.patch_embd.weight", v + "patch_embed.proj.weight" }, { "v.patch_embd.bias", v + "patch_embed.proj.bias" },
                { "v.position_embd.weight", v + "pos_embed.weight" }, { "v.post_ln.weight", v + "merger.norm.weight" },
                { "v.post_ln.bias", v + "merger.norm.bias" }, { "mm.0.weight", v + "merger.linear_fc1.weight" }, { "mm.0.bias", v + "merger.linear_fc1.bias" },
                { "mm.2.weight", v + "merger.linear_fc2.weight" }, { "mm.2.bias", v + "merger.linear_fc2.bias" } };
    const uint32_t L = QML_CAST(uint32_t, num("depth", 0));
    for (uint32_t l = 0; l < L; l++)
    {
        const std::string a = "v.blk." + std::to_string(l) + ".", b = v + "blocks." + std::to_string(l) + ".";
        for (const auto & m : { std::make_pair("ln1", "norm1"), std::make_pair("ln2", "norm2"), std::make_pair("attn_qkv", "attn.qkv"),
                                std::make_pair("attn_out", "attn.proj"), std::make_pair("ffn_up", "mlp.linear_fc1"), std::make_pair("ffn_down", "mlp.linear_fc2") })
            for (const char * w : { ".weight", ".bias" })
                rd.names[a + m.first + w] = b + m.second + w;
    }
    const qml_json_t * dl = vc->get("deepstack_visual_indexes");
    for (size_t k = 0; dl && dl->kind == qml_json_t::ARR && k < dl->arr.size(); k++)
    {
        const std::string a = "v.deepstack." + std::to_string(QML_CAST(int64_t, dl->arr[k].num)) + ".", b = v + "deepstack_merger_list." + std::to_string(k) + ".";
        for (const auto & m : { std::make_pair("norm", "norm"), std::make_pair("fc1", "linear_fc1"), std::make_pair("fc2", "linear_fc2") })
            for (const char * w : { ".weight", ".bias" })
                rd.names[a + m.first + w] = b + m.second + w;
    }
    for (const auto & m : rd.names)
        rd.ix[m.first] = 0;                         // the names load_qwen3 asks with count()
    if (cudaSetDevice(device) != cudaSuccess)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision: CUDA device %d", device);
    }
    qml_vision_vit * q = new qml_vision_vit;
    q->device = device, q->kind = KIND_QWEN3VL;
    const char * why = cudaStreamCreateWithFlags(&q->st, cudaStreamNonBlocking) != cudaSuccess ? "stream" : load_qwen3(q, nullptr, rd);
    if (why)
    {
        const bool mem = cudaGetLastError() == cudaErrorMemoryAllocation;
        qml_vision_vit_destroy(q);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, mem ? QML_E_NO_MEMORY : QML_E_FORMAT), "vision (%s): %s%s%s", dir, why,
                             rd.missing.empty() ? "" : ": ", rd.missing.c_str());
    }
    *out = q;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vision_vit_destroy
//  in: q
// out: none
//------------------------------------------------------------
void qml_vision_vit_destroy(qml_vision_vit * q)
{
    if (!q)
        return;
    qml_vision_vit_release(q);
    if (q->st)
        cudaStreamDestroy(q->st);
    delete q;
}

//------------------------------------------------------------
//Func : qml_vision_vit_release
//  in: q
// out: none
//------------------------------------------------------------
void qml_vision_vit_release(qml_vision_vit * q)
{
    if (q->released)
        return;
    std::lock_guard<std::mutex> g(q->mu);
    q->released = true;
    cudaSetDevice(q->device);
    if (q->st)
        cudaStreamSynchronize(q->st);
    if (q->kind == KIND_QWEN3VL)                               // its per-image buffers are not in allocs
        for (void * p : { QML_PTR_CAST(void *, q->px), QML_PTR_CAST(void *, q->posd), QML_PTR_CAST(void *, q->res), QML_PTR_CAST(void *, q->t), QML_PTR_CAST(void *, q->xh), QML_PTR_CAST(void *, q->qkvh), QML_PTR_CAST(void *, q->ah),
                          QML_PTR_CAST(void *, q->fh), QML_PTR_CAST(void *, q->outd), QML_PTR_CAST(void *, q->seg), QML_PTR_CAST(void *, q->grp), QML_PTR_CAST(void *, q->imgd) })
            cudaFree(p);
    for (qml_tensor_gemm_plan_t * p : { q->p_patch, q->p_patch2, q->p_qkv, q->p_out, q->p_gu, q->p_down, q->p_proj, q->p_mm0, q->p_mm2, q->p_mrg, q->p_ds1, q->p_ds2 })
        qml_tensor_gemm_plan_destroy(p);
    qml_attention_sdpa_destroy(q->sdpa);
    for (qml_vision_vit::sdpa_batch_t & b : q->sdpa_batch)
        qml_attention_sdpa_destroy(b.plan);
    for (void * p : q->allocs)
        cudaFree(p);
    q->allocs.clear();
    q->px = q->xh = q->qkvh = q->ah = q->fh = nullptr, q->posd = q->res = q->t = q->outd = q->imgd = nullptr, q->seg = q->grp = nullptr, q->cap = 0;
    q->p_patch = q->p_patch2 = q->p_qkv = q->p_out = q->p_gu = q->p_down = q->p_proj = q->p_mm0 = q->p_mm2 = q->p_mrg = q->p_ds1 = q->p_ds2 = nullptr;
    q->sdpa = nullptr;
    for (qml_vision_vit::sdpa_batch_t & b : q->sdpa_batch)
        b.plan = nullptr;
}

//------------------------------------------------------------
//Func : qml_vision_vit_n_embd
//  in: q
// out: output row width
//------------------------------------------------------------
uint32_t qml_vision_vit_n_embd(const qml_vision_vit * q)
{
    return q->E;
}

//------------------------------------------------------------
//Func : qml_vision_vit_align
//  in: q
// out: patch x merge
//------------------------------------------------------------
uint32_t qml_vision_vit_align(const qml_vision_vit * q)
{
    return q->P * q->merge;
}

//------------------------------------------------------------
//Func : qml_vision_vit_side_max
//  in: q
// out: the longest side an image keeps, 0 when the row limits bound its size
//------------------------------------------------------------
uint32_t qml_vision_vit_side_max(const qml_vision_vit * q)
{
    return q->side_max;
}

//------------------------------------------------------------
//Func : qml_vision_vit_n_deepstack
//  in: q
// out: deepstack parts after each output row's n_embd values (qwen3vl), else 0
//------------------------------------------------------------
uint32_t qml_vision_vit_n_deepstack(const qml_vision_vit * q)
{
    return QML_CAST(uint32_t, q->deep.size());
}

//------------------------------------------------------------
//Func : qml_vision_vit_rows
//  in: q; w, h; nx, ny (out)
// out: none
//------------------------------------------------------------
void qml_vision_vit_rows(const qml_vision_vit * q, uint32_t w, uint32_t h, uint32_t * nx, uint32_t * ny)
{
    const uint32_t al = q->P * q->merge, gx = w / al, gy = h / al;
    if (q->kind == KIND_PIXTRAL)
        *nx = gx * gy + (gy ? gy - 1 : 0), *ny = 1;
    else
        *nx = gx, *ny = gy;
}

//------------------------------------------------------------
//Func : qml_vision_vit_limits
//  in: q; min_rows, max_rows (out)
// out: none
//------------------------------------------------------------
void qml_vision_vit_limits(const qml_vision_vit * q, uint32_t * min_rows, uint32_t * max_rows)
{
    *min_rows = q->min_rows, *max_rows = q->max_rows;
}

namespace
{
//------------------------------------------------------------
//Func : clamp
//rows of a matmul's input or output into [lo, hi] (a layer without bounds: nothing launched)
//  in: y — the layer; x (in/out); rows; n — values per row; ld; lo, hi; st
// out: true when launched or nothing to do
//------------------------------------------------------------
template <typename X>
bool clamp(const layer_t & y, X * x, uint32_t rows, uint32_t n, uint32_t ld, float lo, float hi, cudaStream_t st)
{
    if (!y.clamped || (QML_FLOAT_EQ(lo, -INFINITY) && QML_FLOAT_EQ(hi, INFINITY)))
        return true;
    clamp_k<X><<<rows, 256, 0, st>>>(x, n, ld, lo, hi);
    return cudaGetLastError() == cudaSuccess;
}

//------------------------------------------------------------
//Func : encode_qwen
//qwen2vl / qwen2.5vl: patches by one GEMM (rows in 2 x 2 groups; Qwen2.5-VL: the groups by windows of win x win groups,
//llama.cpp inv_window_idx), blocks (norm, Q / K / V with biases, 2D M-RoPE, attention over all rows or the row's window on
//every layer but each n_wa-th, output projection, residual; norm, feed-forward, residual), the post norm, the merger over
//each group's 4 rows (mm.0, GELU tanh form as ggml_gelu, mm.2); the rows put back in grid order (window_idx)
//  in: q; img; w, h; out (out)
// out: see qml_vision_vit_encode
//------------------------------------------------------------
qml_status_t encode_qwen(qml_vision_vit * q, const float * img, uint32_t w, uint32_t h, float * out)
{
    const uint32_t P = q->P, D = q->D, F = q->F, kpad = q->kpad, al = P * 2;
    if (!w || !h || w % al || h % al)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u (sides multiples of %u)", w, h, al);
    const uint32_t pw = w / P, ph = h / P, T = pw * ph, mw = pw / 2, mh = ph / 2, R = mw * mh, G = 4 * D, M = q->mm0.rows, E = q->E;
    const uint32_t GU = q->ffn == 2 ? 2 * F : F;
    if (R > q->max_rows)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u over %u rows", w, h, q->max_rows);
    // row groups: windows of win x win groups row-major (each window's groups row-major), or the grid's order
    std::vector<int32_t> grp(R), seg(2 * QML_CAST(size_t, T)), segw(2 * QML_CAST(size_t, T));
    uint32_t n = 0;
    for (uint32_t y = 0; y < mh; y += q->n_wa ? q->win : mh)
        for (uint32_t x = 0; x < mw; x += q->n_wa ? q->win : mw)
        {
            const uint32_t wh = q->n_wa ? std::min(q->win, mh - y) : mh, ww = q->n_wa ? std::min(q->win, mw - x) : mw, n0 = n;
            for (uint32_t dy = 0; dy < wh; dy++)
                for (uint32_t dx = 0; dx < ww; dx++)
                    grp[n++] = QML_CAST(int32_t, (y + dy) * mw + x + dx);
            for (uint32_t r = 4 * n0; r < 4 * n; r++)
                segw[r] = QML_CAST(int32_t, 4 * n0), segw[T + r] = QML_CAST(int32_t, 4 * n);
        }
    for (uint32_t r = 0; r < T; r++)
        seg[r] = 0, seg[T + r] = QML_CAST(int32_t, T);
    // patches: row r is patch (2 (g / mw) + (r / 2 mod 2), 2 (g mod mw) + r mod 2) of group g = grp[r / 4]; values c, ky, kx
    std::vector<__half> px(QML_CAST(size_t, T) * kpad, __float2half(0.0f));
    for (uint32_t r = 0; r < T; r++)
    {
        const uint32_t g = QML_CAST(uint32_t, grp[r >> 2]), py = (g / mw) * 2 + ((r >> 1) & 1), pc = (g % mw) * 2 + (r & 1);
        __half * o = &px[QML_CAST(size_t, r) * kpad];
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t ky = 0; ky < P; ky++)
                for (uint32_t kx = 0; kx < P; kx++)
                    o[(c * P + ky) * P + kx] = __float2half(img[QML_CAST(size_t, c) * w * h + QML_CAST(size_t, py * P + ky) * w + pc * P + kx]);
    }
    std::lock_guard<std::mutex> lk(q->mu);
    cudaSetDevice(q->device);
    cudaStream_t st = q->st;
    // res += a + bias, then the next norm (the layer's ln, or the post norm) as f16 rows of xh
    auto norm = [&](const float * a, const float * a_bias, const dw_t & wt, const dw_t & b) {
        if (q->rms)
        {
            res_rms_k<<<T, 256, 0, st>>>(a, D, a_bias, q->res, D, QML_PTR_CAST(const float *, wt.p), q->eps, q->xh);
            return cudaGetLastError() == cudaSuccess;
        }
        return qml_tensor_res_layernorm(a, D, a_bias, nullptr, q->res, T, D, QML_PTR_CAST(const float *, wt.p), QML_PTR_CAST(const float *, b.p), q->eps, q->xh, st) == QML_TENSOR_OK;
    };
    bool ok = cudaMemcpyAsync(q->px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(q->seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(q->segw, segw.data(), segw.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(q->grp, grp.data(), grp.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemsetAsync(q->res, 0, QML_CAST(size_t, T) * D * 4, st) == cudaSuccess &&
              qml_tensor_gemm_run(q->p_patch, q->px, kpad, q->patch_w.p, q->t, D, T, st) == QML_TENSOR_OK &&
              norm(q->t, nullptr, q->layers[0].ln1, q->layers[0].ln1_b);
    qml_attention_encoder_t at{};
    at.q = q->qkvh, at.k = q->qkvh + D, at.v = q->qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = q->H, at.dh = q->dh;
    at.scale = 1.0f / sqrtf(QML_CAST(float, q->dh)), at.out = q->ah;
    const uint32_t L = QML_CAST(uint32_t, q->layers.size());
    for (uint32_t l = 0; l < L && ok; l++)
    {
        const layer_t & y = q->layers[l];
        const bool full = !q->n_wa || (l + 1) % q->n_wa == 0, sd = full && q->sdpa;
        ok = qml_tensor_gemm_run(q->p_qkv, q->xh, D, y.qkv.p, q->t, 3 * D, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            qkv_mrope_k<<<T, 256, 0, st>>>(q->t, QML_PTR_CAST(const float *, y.qkv_b.p), D, q->dh, mw, q->grp, q->qkvh);
            ok = cudaGetLastError() == cudaSuccess;
        }
        at.seg0 = full ? q->seg : q->segw, at.seg1 = (full ? q->seg : q->segw) + T;
        const bool last = l + 1 == L;
        ok = ok &&
             (sd ? cudaMemcpy2DAsync(q->qh, QML_CAST(size_t, D) * 2, q->qkvh, QML_CAST(size_t, 3) * D * 2, QML_CAST(size_t, D) * 2, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                       qml_attention_sdpa_prefill_h(q->sdpa, q->qh, q->qkvh + D, q->qkvh + 2 * D, q->ah, T, T, st) == QML_TENSOR_OK
                 : qml_attention_encoder(&at, st) == QML_TENSOR_OK) &&
             qml_tensor_gemm_run(q->p_out, q->ah, sd ? D : 3 * D, y.out.p, q->t, D, T, st) == QML_TENSOR_OK &&
             norm(q->t, QML_PTR_CAST(const float *, y.out_b.p), y.ln2, y.ln2_b) &&
             qml_tensor_gemm_run(q->p_gu, q->xh, D, y.gate_up.p, q->t, GU, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            act_half_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, T) * F + 255) / 256, 65535)), 256, 0, st>>>(q->t, T, F, QML_PTR_CAST(const float *, y.gu_b.p), q->ffn, q->fh);
            ok = cudaGetLastError() == cudaSuccess && qml_tensor_gemm_run(q->p_down, q->fh, F, y.down.p, q->t, D, T, st) == QML_TENSOR_OK &&
                 norm(q->t, QML_PTR_CAST(const float *, y.down_b.p), last ? q->post_w : q->layers[l + 1].ln1, last ? q->post_b : q->layers[l + 1].ln1_b);
        }
    }
    // the merger: four consecutive rows (one group) are one G-wide row of xh
    ok = ok && qml_tensor_gemm_run(q->p_mm0, q->xh, G, q->mm0.p, q->t, M, R, st) == QML_TENSOR_OK &&
         qml_tensor_bias_half(q->t, R, M, QML_PTR_CAST(const float *, q->mm0_b.p), 1, q->fh, st) == QML_TENSOR_OK &&
         qml_tensor_gemm_run(q->p_mm2, q->fh, M, q->mm2.p, q->outd, E, R, st) == QML_TENSOR_OK;
    std::vector<float> o(QML_CAST(size_t, R) * E);
    if (ok)
    {
        bias_rows_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, R) * E + 255) / 256, 65535)), 256, 0, st>>>(q->outd, R, E, QML_PTR_CAST(const float *, q->mm2_b.p));
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(o.data(), q->outd, o.size() * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision (qwen2vl): a kernel failed");
    }
    for (uint32_t i = 0; i < R; i++)                           // row i of the merger is the grid's group grp[i]
        memcpy(out + QML_CAST(size_t, grp[i]) * E, &o[QML_CAST(size_t, i) * E], QML_CAST(size_t, E) * 4);
    return QML_OK;
}

//------------------------------------------------------------
//Func : encode_gemma3
//gemma3: patches (f16) by one GEMM, + bias + position table, blocks (LayerNorm, Q / K / V with biases, attention, output with
//bias, LayerNorm, up, GELU, down with bias), post LayerNorm; projector: 4 x 4 average, RMS norm times soft_emb_norm, input
//projection; idefics3: pixel shuffle (f16, as the matmul takes it) and fc
//  in: q; img — 3 planes of image_size x image_size; w, h (image_size); out (out) — (side / merge)^2 rows of E
// out: see qml_vision_vit_encode
//------------------------------------------------------------
qml_status_t encode_gemma3(qml_vision_vit * q, const float * img, uint32_t w, uint32_t h, float * out)
{
    const uint32_t P = q->P, D = q->D, F = q->F, side = q->n_pos, S = w, T = q->max_T, R = q->max_rows, kpad = q->kpad;
    if (w != h || w / P != side)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u (the kind's size is %u)", w, h, side * P);
    // patches row-major over the grid, values c, ky, kx (the convolution kernel's order), zero past kp
    std::vector<__half> px(QML_CAST(size_t, T) * kpad, __float2half(0.0f));
    for (uint32_t r = 0; r < T; r++)
    {
        const uint32_t py = r / side, pxc = r % side;
        __half * o = &px[QML_CAST(size_t, r) * kpad];
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t ky = 0; ky < P; ky++)
                for (uint32_t kx = 0; kx < P; kx++)
                    o[(c * P + ky) * P + kx] = __float2half(img[QML_CAST(size_t, c) * S * S + QML_CAST(size_t, py * P + ky) * S + pxc * P + kx]);
    }
    std::lock_guard<std::mutex> lk(q->mu);
    cudaSetDevice(q->device);
    cudaStream_t st = q->st;
    const float * n1w = QML_PTR_CAST(const float *, q->layers[0].ln1.p), * n1b = QML_PTR_CAST(const float *, q->layers[0].ln1_b.p);
    bool ok = cudaMemcpyAsync(q->px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              qml_tensor_gemm_run(q->p_patch, q->px, kpad, q->patch_w.p, q->t, D, T, st) == QML_TENSOR_OK &&
              cudaMemcpyAsync(q->res, q->pos.p, QML_CAST(size_t, T) * D * 4, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
              qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, q->patch_b.p), nullptr, q->res, T, D, n1w, n1b, q->eps, q->xh, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = q->qkvh, at.k = q->qkvh + D, at.v = q->qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = q->H, at.dh = q->dh;
    at.seg0 = q->seg, at.seg1 = q->seg + T, at.scale = 1.0f / sqrtf(QML_CAST(float, q->dh)), at.out = q->ah;
    const uint32_t L = QML_CAST(uint32_t, q->layers.size());
    for (uint32_t l = 0; l < L && ok; l++)
    {
        const layer_t & y = q->layers[l];
        // the next block's first norm, or the post LayerNorm after the last block
        const float * nw = l + 1 < L ? QML_PTR_CAST(const float *, q->layers[l + 1].ln1.p) : QML_PTR_CAST(const float *, q->post_w.p);
        const float * nb = l + 1 < L ? QML_PTR_CAST(const float *, q->layers[l + 1].ln1_b.p) : QML_PTR_CAST(const float *, q->post_b.p);
        ok = qml_tensor_gemm_run(q->p_qkv, q->xh, D, y.qkv.p, q->t, 3 * D, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->t, T, 3 * D, QML_PTR_CAST(const float *, y.qkv_b.p), 0, q->qkvh, st) == QML_TENSOR_OK &&
             (q->sdpa ? // cuDNN: the queries packed into fh (free until the FFN), the output packed [T][D]
                  cudaMemcpy2DAsync(q->fh, QML_CAST(size_t, D) * 2, q->qkvh, QML_CAST(size_t, 3) * D * 2, QML_CAST(size_t, D) * 2, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                      qml_attention_sdpa_prefill_h(q->sdpa, q->fh, q->qkvh + D, q->qkvh + 2 * D, q->ah, T, T, st) == QML_TENSOR_OK
                      : qml_attention_encoder(&at, st) == QML_TENSOR_OK) &&
             qml_tensor_gemm_run(q->p_out, q->ah, q->sdpa ? D : 3 * D, y.out.p, q->t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, y.out_b.p), nullptr, q->res, T, D, QML_PTR_CAST(const float *, y.ln2.p), QML_PTR_CAST(const float *, y.ln2_b.p), q->eps,
                                      q->xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_gu, q->xh, D, y.gate_up.p, q->t, F, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->t, T, F, QML_PTR_CAST(const float *, y.gu_b.p), 1, q->fh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_down, q->fh, F, y.down.p, q->t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, y.down_b.p), nullptr, q->res, T, D, nw, nb, q->eps, q->xh, st) == QML_TENSOR_OK;
    }
    if (ok && q->kind == KIND_IDEFICS3)
    {
        const uint32_t s = q->merge;
        shuffle_k<__half><<<R, 256, 0, st>>>(q->xh, side, s, D, q->ph);
        ok = cudaGetLastError() == cudaSuccess && qml_tensor_gemm_run(q->p_proj, q->ph, s * s * D, q->proj.p, q->outd, q->E, R, st) == QML_TENSOR_OK &&
             cudaMemcpyAsync(out, q->outd, QML_CAST(size_t, R) * q->E * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    else if (ok)
    {
        pool_h_k<<<R, 256, 0, st>>>(q->xh, side, q->merge, D, q->pooled);
        ok = cudaGetLastError() == cudaSuccess &&
             qml_tensor_rmsnorm(q->pooled, D, R, D, QML_PTR_CAST(const float *, q->pn_w.p), q->eps, q->pooled, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->pooled, R, D, nullptr, 0, q->ph, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_proj, q->ph, D, q->proj.p, q->outd, q->E, R, st) == QML_TENSOR_OK &&
             cudaMemcpyAsync(out, q->outd, QML_CAST(size_t, R) * q->E * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision (gemma3): a kernel failed");
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : sdpa_batch_of
//the cuDNN plan that runs the attention of n equal images in one call. A shape gets its plan the second time in a row it
//comes (building a plan costs more than one call saves); the plans of the last few shapes are kept
//  in: q (qwen3vl, with sdpa); n — images (2 or more); rows — patches of one image
// out: the plan, or NULL (no plan yet, or it could not be made: one call per image)
//------------------------------------------------------------
qml_attention_sdpa_t * sdpa_batch_of(qml_vision_vit * q, uint32_t n, uint32_t rows)
{
    for (const qml_vision_vit::sdpa_batch_t & b : q->sdpa_batch)
        if (b.plan && b.n == n && b.rows == rows)
            return b.plan;
    if (q->seen_n != n || q->seen_rows != rows)
    {
        q->seen_n = n, q->seen_rows = rows;
        return nullptr;
    }
    q->seen_n = q->seen_rows = 0;
    qml_vision_vit::sdpa_batch_t & b = q->sdpa_batch[q->sdpa_batch_at];
    q->sdpa_batch_at = (q->sdpa_batch_at + 1) % QML_CAST(uint32_t, sizeof q->sdpa_batch / sizeof q->sdpa_batch[0]);
    qml_attention_sdpa_destroy(b.plan);
    b.plan = nullptr;
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, rows, rows, 3 * QML_CAST(int64_t, q->D), QML_CAST(int64_t, q->dh), 1.0f / sqrtf(QML_CAST(float, q->dh)), 0, 0, 1, n };
    if (qml_attention_sdpa_create(&sp, &b.plan) != QML_TENSOR_OK)
        b.plan = nullptr;
    b.n = n, b.rows = rows;
    return b.plan;
}

//------------------------------------------------------------
//Func : reserve_qwen3
//qwen3vl per-image buffers for T patches and the cuDNN plan for them (bidirectional, K and V read in place from the Q | K | V
//rows; without it the qml encoder attention), grown when an image has more patches than any before
//The Q | K | V rows get 128 rows more than T: cuDNN reads K and V up to the next 128-row boundary after an image's last row
//(the rows are masked by the lengths, but the read must stay inside the buffer)
//  in: q; T
// out: true when every buffer has room
//------------------------------------------------------------
bool reserve_qwen3(qml_vision_vit * q, uint32_t T)
{
    if (T <= q->cap)
        return true;
    for (void * p : { QML_PTR_CAST(void *, q->px), QML_PTR_CAST(void *, q->posd), QML_PTR_CAST(void *, q->res), QML_PTR_CAST(void *, q->t), QML_PTR_CAST(void *, q->xh), QML_PTR_CAST(void *, q->qkvh), QML_PTR_CAST(void *, q->ah),
                      QML_PTR_CAST(void *, q->fh), QML_PTR_CAST(void *, q->outd), QML_PTR_CAST(void *, q->seg), QML_PTR_CAST(void *, q->grp), QML_PTR_CAST(void *, q->imgd) })
        cudaFree(p);
    q->px = q->xh = q->qkvh = q->ah = q->fh = nullptr, q->posd = q->res = q->t = q->outd = q->imgd = nullptr, q->seg = q->grp = nullptr;
    qml_attention_sdpa_destroy(q->sdpa);
    q->sdpa = nullptr, q->cap = 0, q->pos_pw = q->pos_ph = 0;
    const size_t D = q->D, F = q->F, kp = q->kp, wide = std::max<size_t>(3 * D, F);
    const bool ok = dev_malloc(&q->px, QML_CAST(size_t, T) * kp * 4) == cudaSuccess && dev_malloc(&q->posd, QML_CAST(size_t, T) * D * 4) == cudaSuccess &&
                    dev_malloc(&q->res, QML_CAST(size_t, T) * D * 4) == cudaSuccess && dev_malloc(&q->t, QML_CAST(size_t, T) * wide * 4) == cudaSuccess &&
                    dev_malloc(&q->xh, QML_CAST(size_t, T) * D * 2) == cudaSuccess && dev_malloc(&q->qkvh, (QML_CAST(size_t, T) + 128) * 3 * D * 2) == cudaSuccess &&
                    dev_malloc(&q->ah, QML_CAST(size_t, T) * 3 * D * 2) == cudaSuccess && dev_malloc(&q->fh, QML_CAST(size_t, T) * F * 2) == cudaSuccess &&
                    dev_malloc(&q->outd, QML_CAST(size_t, T / 4) * q->E * (1 + q->deep.size()) * 4) == cudaSuccess &&
                    dev_malloc(&q->seg, QML_CAST(size_t, T) * 8) == cudaSuccess && dev_malloc(&q->grp, QML_CAST(size_t, T)) == cudaSuccess &&
                    dev_malloc(&q->imgd, QML_CAST(size_t, T) * 2 * kp * 4) == cudaSuccess;
    if (!ok)
    {
        cudaGetLastError();
        return false;
    }
    q->cap = T;
    const qml_attention_sdpa_params_t sp = { q->H, q->H, q->dh, T, T, 3 * QML_CAST(int64_t, D), QML_CAST(int64_t, q->dh), 1.0f / sqrtf(QML_CAST(float, q->dh)), 0, 0, 1, 0 };
    if (qml_attention_sdpa_create(&sp, &q->sdpa) != QML_TENSOR_OK)
        q->sdpa = nullptr;
    return true;
}

//------------------------------------------------------------
//Func : position_rows
//qwen3vl: the position table resized to the patch grid (ggml_interpolate bilinear, align corners), rows in merged order
//  in: q; pw, ph; out (out) — [pw * ph][D]
// out: none
//------------------------------------------------------------
void position_rows(const qml_vision_vit * q, uint32_t pw, uint32_t ph, std::vector<float> & out)
{
    const uint32_t D = q->D, S = q->side, T = pw * ph, mw = pw / 2;
    out.resize(QML_CAST(size_t, T) * D);
    const float sx = pw > 1 && S > 1 ? QML_CAST(float, pw - 1) / QML_CAST(float, S - 1) : QML_CAST(float, pw) / QML_CAST(float, S);
    const float sy = ph > 1 && S > 1 ? QML_CAST(float, ph - 1) / QML_CAST(float, S - 1) : QML_CAST(float, ph) / QML_CAST(float, S);
    for (uint32_t r = 0; r < T; r++)
    {
        const uint32_t g = r >> 2, py = (g / mw) * 2 + ((r >> 1) & 1), px = (g % mw) * 2 + (r & 1);
        const float fy = QML_CAST(float, py) / sy, fx = QML_CAST(float, px) / sx;
        const int y0 = std::max(0, std::min(QML_CAST(int, std::floor(fy)), QML_CAST(int, S) - 1)), x0 = std::max(0, std::min(QML_CAST(int, std::floor(fx)), QML_CAST(int, S) - 1));
        const int y1 = std::min(y0 + 1, QML_CAST(int, S) - 1), x1 = std::min(x0 + 1, QML_CAST(int, S) - 1);
        const float dy = std::max(0.0f, std::min(fy - std::floor(fy), 1.0f)), dx = std::max(0.0f, std::min(fx - std::floor(fx), 1.0f));
        const float * a = &q->pos_tab[(QML_CAST(size_t, y0) * S + QML_CAST(size_t, x0)) * D], * b = &q->pos_tab[(QML_CAST(size_t, y0) * S + QML_CAST(size_t, x1)) * D];
        const float * c = &q->pos_tab[(QML_CAST(size_t, y1) * S + QML_CAST(size_t, x0)) * D], * d = &q->pos_tab[(QML_CAST(size_t, y1) * S + QML_CAST(size_t, x1)) * D];
        float * o = &out[QML_CAST(size_t, r) * D];
        for (uint32_t k = 0; k < D; k++)
            o[k] = a[k] * (1 - dx) * (1 - dy) + b[k] * dx * (1 - dy) + c[k] * (1 - dx) * dy + d[k] * dx * dy;
    }
}

//------------------------------------------------------------
//Func : pack_k
//qwen3vl patch rows from the images' values: row r of an image is the patch (py, px) of the merged order (2 x 2 groups), its
//values c, ky, kx (the convolution kernel's order); of a pair the second frame's values after the first's
//  in: img — [images][f][3][h][w] fp32; f — frames of an image (1, or 2 for a pair); w, h; P — patch side; kp — values of
//      one frame's patch in out (3 P P and padding, written 0); out — [images x patches][f x kp] f16
// out: none (one block per patch row)
//------------------------------------------------------------
__global__ void pack_k(const float * __restrict__ img, uint32_t f, uint32_t w, uint32_t h, uint32_t P, uint32_t kp, __half * __restrict__ out)
{
    const uint32_t pw = w / P, T1 = pw * (h / P), mw = pw / 2, k1 = 3 * P * P;
    const uint32_t i = blockIdx.x / T1, r = blockIdx.x % T1, g = r >> 2;
    const uint32_t py = (g / mw) * 2 + ((r >> 1) & 1), pxc = (g % mw) * 2 + (r & 1);
    const size_t   plane = QML_CAST(size_t, w) * h;
    __half *       o = out + QML_CAST(size_t, blockIdx.x) * f * kp;
    for (uint32_t e = threadIdx.x; e < f * kp; e += blockDim.x)
    {
        const uint32_t s = e / kp, m = e % kp, c = m / (P * P), ky = m / P % P, kx = m % P;
        o[e] = m < k1 ? __float2half(img[((QML_CAST(size_t, i) * f + s) * 3 + c) * plane + QML_CAST(size_t, py * P + ky) * w + pxc * P + kx]) : __float2half(0.0f);
    }
}

//------------------------------------------------------------
//Func : encode_qwen3
//qwen3vl: patches in merged order (2 x 2 groups); patch product + bias + position rows, LayerNorm; blocks (Q | K | V with bias and
//2D M-RoPE, attention, output with bias into the residual, LayerNorm, up, GELU, down with bias into the residual, the next
//LayerNorm or the post LayerNorm); after the blocks named by the deepstack mergers each group's 4 rows (LayerNorm, fc1, GELU erf,
//fc2) to part 1 + k of the output rows; the merger over each group's 4 rows (mm.0, GELU erf, mm.2) to part 0
//A pair of video frames (img2): each patch's values of both frames side by side, one temporal kernel each (patch_w2)
//n images (or pairs) of one size run as one set of launches: their patch rows one after the other, attention inside each
//image's rows only
//  in: q; img — n images; img2 — the n pairs' second frames at the same size, or NULL (still images); n (n x rows <=
//      max_rows); w, h; out (out) — n x (w / 32) (h / 32) rows of (1 + deepstack mergers) E values
// out: see qml_vision_vit_encode
//------------------------------------------------------------
qml_status_t encode_qwen3(qml_vision_vit * q, const float * const * img, const float * const * img2, uint32_t n, uint32_t w, uint32_t h, float * out)
{
    const uint32_t P = q->P, D = q->D, F = q->F, E = q->E, G = 4 * D, M = q->mm0.rows, Et = E * (1 + QML_CAST(uint32_t, q->deep.size()));
    const uint32_t kp = img2 ? 2 * q->kp : q->kp;
    if (!w || !h || w % (2 * P) || h % (2 * P))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u (sides multiples of %u)", w, h, 2 * P);
    const uint32_t pw = w / P, ph = h / P, T1 = pw * ph, R1 = T1 / 4, mw = pw / 2;
    if (!n || R1 > q->max_rows / n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: %u image(s) %u x %u over %u rows", n, w, h, q->max_rows);
    const uint32_t T = n * T1, R = n * R1;
    std::lock_guard<std::mutex> lk(q->mu);
    cudaSetDevice(q->device);
    if (!reserve_qwen3(q, T))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NO_MEMORY), "vision: buffers for %u patches", T);
    cudaStream_t st = q->st;
    bool ok = true;
    if (q->pos_pw != pw || q->pos_ph != ph || q->pos_n != n)
    {
        std::vector<float> pr;
        position_rows(q, pw, ph, pr);
        std::vector<int32_t> seg(2 * QML_CAST(size_t, T)), grp(R);
        for (uint32_t r = 0; r < T; r++)                           // a row's keys: its own image's rows
            seg[r] = QML_CAST(int32_t, r / T1 * T1), seg[T + r] = QML_CAST(int32_t, (r / T1 + 1) * T1);
        for (uint32_t i = 0; i < R; i++)
            grp[i] = QML_CAST(int32_t, i % R1);
        ok = cudaMemcpy(q->seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(q->grp, grp.data(), grp.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        for (uint32_t i = 0; i < n && ok; i++)
            ok = cudaMemcpy(q->posd + QML_CAST(size_t, i) * T1 * D, pr.data(), pr.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        q->pos_pw = ok ? pw : 0, q->pos_ph = ok ? ph : 0, q->pos_n = ok ? n : 0;
    }
    // cuDNN attention: one call for all the images with a plan of their shape, else one call per image (the queries packed
    // in fh, K and V in place in the Q | K | V rows)
    qml_attention_sdpa_t * const sb = q->sdpa && n > 1 ? sdpa_batch_of(q, n, T1) : nullptr;
    auto sdpa_images = [&]() {
        bool r = cudaMemcpy2DAsync(q->fh, QML_CAST(size_t, D) * 2, q->qkvh, QML_CAST(size_t, 3) * D * 2, QML_CAST(size_t, D) * 2, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
        if (sb)
            return r && qml_attention_sdpa_prefill_h(sb, q->fh, q->qkvh + D, q->qkvh + 2 * D, q->ah, T1, T1, st) == QML_TENSOR_OK;
        for (uint32_t i = 0; i < n && r; i++)
        {
            const size_t at = QML_CAST(size_t, i) * T1;
            r = qml_attention_sdpa_prefill_h(q->sdpa, q->fh + at * D, q->qkvh + at * 3 * D + D, q->qkvh + at * 3 * D + 2 * D, q->ah + at * D, T1, T1, st) ==
                QML_TENSOR_OK;
        }
        return r;
    };
    const float * n1w = QML_PTR_CAST(const float *, q->layers[0].ln1.p), * n1b = QML_PTR_CAST(const float *, q->layers[0].ln1_b.p);
    // the images' values to the device as they are; the patches in merged order are made there (pack_k)
    const uint32_t nf = img2 ? 2 : 1;
    const size_t   im = QML_CAST(size_t, 3) * w * h;
    for (uint32_t i = 0; i < n * nf && ok; i++)
        ok = cudaMemcpyAsync(q->imgd + i * im, (i % nf ? img2 : img)[i / nf], im * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (ok)
    {
        pack_k<<<T, 256, 0, st>>>(q->imgd, nf, w, h, P, q->kp, q->px);
        ok = cudaGetLastError() == cudaSuccess;
    }
    ok = ok && qml_tensor_gemm_run(img2 ? q->p_patch2 : q->p_patch, q->px, kp, img2 ? q->patch_w2.p : q->patch_w.p, q->t, D, T, st) == QML_TENSOR_OK &&
         cudaMemcpyAsync(q->res, q->posd, QML_CAST(size_t, T) * D * 4, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
         qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, q->patch_b.p), nullptr, q->res, T, D, n1w, n1b, q->eps, q->xh, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = q->qkvh, at.k = q->qkvh + D, at.v = q->qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = q->H, at.dh = q->dh;
    at.seg0 = q->seg, at.seg1 = q->seg + T, at.scale = 1.0f / sqrtf(QML_CAST(float, q->dh)), at.out = q->ah;
    const uint32_t L = QML_CAST(uint32_t, q->layers.size());
    for (uint32_t l = 0; l < L && ok; l++)
    {
        const layer_t & y = q->layers[l];
        // the next block's first norm, or the post LayerNorm after the last block
        const float * nw = l + 1 < L ? QML_PTR_CAST(const float *, q->layers[l + 1].ln1.p) : QML_PTR_CAST(const float *, q->post_w.p);
        const float * nb = l + 1 < L ? QML_PTR_CAST(const float *, q->layers[l + 1].ln1_b.p) : QML_PTR_CAST(const float *, q->post_b.p);
        ok = qml_tensor_gemm_run(q->p_qkv, q->xh, D, y.qkv.p, q->t, 3 * D, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            qkv_mrope_k<<<T, 256, 0, st>>>(q->t, QML_PTR_CAST(const float *, y.qkv_b.p), D, q->dh, mw, q->grp, q->qkvh);
            ok = cudaGetLastError() == cudaSuccess;
        }
        ok = ok &&
             (q->sdpa ? sdpa_images()    // the output packed [T][D] (fh is free until the FFN)
                      : qml_attention_encoder(&at, st) == QML_TENSOR_OK) &&
             qml_tensor_gemm_run(q->p_out, q->ah, q->sdpa ? D : 3 * D, y.out.p, q->t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, y.out_b.p), nullptr, q->res, T, D, QML_PTR_CAST(const float *, y.ln2.p), QML_PTR_CAST(const float *, y.ln2_b.p), q->eps,
                                      q->xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_gu, q->xh, D, y.gate_up.p, q->t, F, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->t, T, F, QML_PTR_CAST(const float *, y.gu_b.p), 1, q->fh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_down, q->fh, F, y.down.p, q->t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, y.down_b.p), nullptr, q->res, T, D, nw, nb, q->eps, q->xh, st) == QML_TENSOR_OK;
        // deepstack (Qwen3-VL): the block's output (the residual) in 2 x 2 groups, LayerNorm, fc1, GELU, fc2 to part 1 + j of
        // the output rows (fh and t are free between blocks)
        for (size_t j = 0; j < q->deep.size() && ok; j++)
        {
            const deepstack_t & d = q->deep[j];
            if (d.layer != l)
                continue;
            ok = qml_tensor_res_layernorm(nullptr, 0, nullptr, nullptr, q->res, R, G, QML_PTR_CAST(const float *, d.nw.p), QML_PTR_CAST(const float *, d.nb.p), q->eps, q->fh, st) ==
                     QML_TENSOR_OK &&
                 qml_tensor_gemm_run(q->p_ds1, q->fh, G, d.fc1.p, q->t, d.fc1.rows, R, st) == QML_TENSOR_OK &&
                 qml_tensor_bias_half(q->t, R, d.fc1.rows, QML_PTR_CAST(const float *, d.fc1_b.p), 2, q->fh, st) == QML_TENSOR_OK &&
                 qml_tensor_gemm_run(q->p_ds2, q->fh, d.fc1.rows, d.fc2.p, q->outd + QML_CAST(size_t, 1 + j) * E, Et, R, st) == QML_TENSOR_OK;
            if (ok)
            {
                bias_ld_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, R) * E + 255) / 256, 65535)), 256, 0, st>>>(q->outd + QML_CAST(size_t, 1 + j) * E, R, E, Et,
                                                                                                                 QML_PTR_CAST(const float *, d.fc2_b.p));
                ok = cudaGetLastError() == cudaSuccess;
            }
        }
    }
    // merger: four consecutive patch rows (one 2 x 2 group) are one G-wide row of xh
    ok = ok && qml_tensor_gemm_run(q->p_mm0, q->xh, G, q->mm0.p, q->t, M, R, st) == QML_TENSOR_OK &&
         qml_tensor_bias_half(q->t, R, M, QML_PTR_CAST(const float *, q->mm0_b.p), 2, q->fh, st) == QML_TENSOR_OK &&
         qml_tensor_gemm_run(q->p_mm2, q->fh, M, q->mm2.p, q->outd, Et, R, st) == QML_TENSOR_OK;
    if (ok)
    {
        const uint64_t total = QML_CAST(uint64_t, R) * E;
        bias_ld_k<<<QML_CAST(uint32_t, std::min<uint64_t>((total + 255) / 256, 65535)), 256, 0, st>>>(q->outd, R, E, Et, QML_PTR_CAST(const float *, q->mm2_b.p));
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(out, q->outd, QML_CAST(uint64_t, R) * Et * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision (qwen3vl): a kernel failed");
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : encode_clip
//internvl / mlp, one image of image_size: patches by one GEMM (row-major) plus the patch bias, the class row after them, the
//position rows; (mlp) LayerNorm before the blocks; blocks (LayerNorm, Q / K / V with biases, attention over all rows, output
//projection, layer scale, residual; LayerNorm, up, GELU, down, layer scale, residual); internvl: the class row dropped, the 2 x 2
//shuffle, LayerNorm, mlp.1, GELU, mlp.3; mlp: rows 1 .. N of the stream (llama.cpp's patches input: the first patch row dropped,
//the class row kept), mm.0, GELU, mm.2
//  in: q; img; w, h (image_size); out (out) — N / 4 (internvl) or N (mlp) rows
// out: see qml_vision_vit_encode
//------------------------------------------------------------
qml_status_t encode_clip(qml_vision_vit * q, const float * img, uint32_t w, uint32_t h, float * out)
{
    const bool ivl = q->kind == KIND_INTERNVL;
    const uint32_t P = q->P, D = q->D, F = q->F, kpad = q->kpad, nx = q->n_pos;
    if (w != h || w != nx * P)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u (the kind's size is %u)", w, h, nx * P);
    const uint32_t N = nx * nx, T = N + 1, R = q->max_rows, M = q->mm0.rows, E = q->E, G = ivl ? 4 * D : D;
    std::vector<__half> px(QML_CAST(size_t, N) * kpad, __float2half(0.0f));
    for (uint32_t r = 0; r < N; r++)
    {
        const uint32_t py = r / nx, pc = r % nx;
        __half * o = &px[QML_CAST(size_t, r) * kpad];
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t ky = 0; ky < P; ky++)
                for (uint32_t kx = 0; kx < P; kx++)
                    o[(c * P + ky) * P + kx] = __float2half(img[QML_CAST(size_t, c) * w * h + QML_CAST(size_t, py * P + ky) * w + pc * P + kx]);
    }
    std::vector<int32_t> seg(2 * QML_CAST(size_t, T));
    for (uint32_t r = 0; r < T; r++)
        seg[r] = 0, seg[T + r] = QML_CAST(int32_t, T);
    std::lock_guard<std::mutex> lk(q->mu);
    cudaSetDevice(q->device);
    cudaStream_t st = q->st;
    bool ok = cudaMemcpyAsync(q->px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(q->seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              qml_tensor_gemm_run(q->p_patch, q->px, kpad, q->patch_w.p, q->t, D, N, st) == QML_TENSOR_OK;
    if (ok)
    {
        embed_cls_k<<<T, 256, 0, st>>>(q->t, QML_PTR_CAST(const float *, q->patch_b.p), QML_PTR_CAST(const float *, q->cls.p), QML_PTR_CAST(const float *, q->pos.p), N, D, q->res);
        ok = cudaGetLastError() == cudaSuccess;
    }
    if (ok && !ivl)                                            // the LayerNorm before the blocks: the stream becomes its output
        ok = qml_tensor_add_layernorm(q->res, nullptr, nullptr, nullptr, T, D, QML_PTR_CAST(const float *, q->pre_w.p), QML_PTR_CAST(const float *, q->pre_b.p), q->eps, q->t,
                                      nullptr, st) == QML_TENSOR_OK &&
             cudaMemcpyAsync(q->res, q->t, QML_CAST(size_t, T) * D * 4, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
    ok = ok && qml_tensor_res_layernorm(nullptr, 0, nullptr, nullptr, q->res, T, D, QML_PTR_CAST(const float *, q->layers[0].ln1.p), QML_PTR_CAST(const float *, q->layers[0].ln1_b.p),
                                        q->eps, q->xh, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = q->qkvh, at.k = q->qkvh + D, at.v = q->qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = q->H, at.dh = q->dh;
    at.seg0 = q->seg, at.seg1 = q->seg + T, at.scale = 1.0f / sqrtf(QML_CAST(float, q->dh)), at.out = q->ah;
    const uint32_t L = q->n_use;
    for (uint32_t l = 0; l < L && ok; l++)
    {
        const layer_t & y = q->layers[l];
        const bool last = l + 1 == L;
        ok = qml_tensor_gemm_run(q->p_qkv, q->xh, D, y.qkv.p, q->t, 3 * D, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->t, T, 3 * D, QML_PTR_CAST(const float *, y.qkv_b.p), 0, q->qkvh, st) == QML_TENSOR_OK &&
             (q->sdpa ? cudaMemcpy2DAsync(q->qh, QML_CAST(size_t, D) * 2, q->qkvh, QML_CAST(size_t, 3) * D * 2, QML_CAST(size_t, D) * 2, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                            qml_attention_sdpa_prefill_h(q->sdpa, q->qh, q->qkvh + D, q->qkvh + 2 * D, q->ah, T, T, st) == QML_TENSOR_OK
                      : qml_attention_encoder(&at, st) == QML_TENSOR_OK) &&
             qml_tensor_gemm_run(q->p_out, q->ah, q->sdpa ? D : 3 * D, y.out.p, q->t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, y.out_b.p), QML_PTR_CAST(const float *, y.ls1.p), q->res, T, D, QML_PTR_CAST(const float *, y.ln2.p), QML_PTR_CAST(const float *, y.ln2_b.p),
                                      q->eps, q->xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_gu, q->xh, D, y.gate_up.p, q->t, F, T, st) == QML_TENSOR_OK;
        if (ok && ivl)
            ok = qml_tensor_bias_half(q->t, T, F, QML_PTR_CAST(const float *, y.gu_b.p), 1, q->fh, st) == QML_TENSOR_OK;
        else if (ok)
        {
            act_half_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, T) * F + 255) / 256, 65535)), 256, 0, st>>>(q->t, T, F, QML_PTR_CAST(const float *, y.gu_b.p), 1, q->fh);
            ok = cudaGetLastError() == cudaSuccess;
        }
        ok = ok && qml_tensor_gemm_run(q->p_down, q->fh, F, y.down.p, q->t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(q->t, D, QML_PTR_CAST(const float *, y.down_b.p), QML_PTR_CAST(const float *, y.ls2.p), q->res, T, D, last ? nullptr : QML_PTR_CAST(const float *, q->layers[l + 1].ln1.p),
                                      last ? nullptr : QML_PTR_CAST(const float *, q->layers[l + 1].ln1_b.p), q->eps, last ? nullptr : q->xh, st) == QML_TENSOR_OK;
    }
    if (ok && ivl)
    {
        // the class row dropped; the 2 x 2 shuffle, LayerNorm (eps 1e-5) as f16, mlp.1
        shuffle_k<float><<<R, 256, 0, st>>>(q->res, nx, 2, D, q->cat);
        ok = cudaGetLastError() == cudaSuccess &&
             qml_tensor_res_layernorm(nullptr, 0, nullptr, nullptr, q->cat, R, G, QML_PTR_CAST(const float *, q->pn_w.p), QML_PTR_CAST(const float *, q->pn_b.p), 1e-5f, q->xh, st) ==
                 QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_mm0, q->xh, G, q->mm0.p, q->t, M, R, st) == QML_TENSOR_OK;
    }
    else if (ok)                                               // rows 1 .. N of the stream as f16, mm.0
        ok = qml_tensor_bias_half(q->res + D, N, D, nullptr, 0, q->xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_mm0, q->xh, D, q->mm0.p, q->t, M, R, st) == QML_TENSOR_OK;
    ok = ok && qml_tensor_bias_half(q->t, R, M, QML_PTR_CAST(const float *, q->mm0_b.p), 1, q->fh, st) == QML_TENSOR_OK &&
         qml_tensor_gemm_run(q->p_mm2, q->fh, M, q->mm2.p, q->outd, E, R, st) == QML_TENSOR_OK;
    if (ok)
    {
        bias_rows_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, R) * E + 255) / 256, 65535)), 256, 0, st>>>(q->outd, R, E, QML_PTR_CAST(const float *, q->mm2_b.p));
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(out, q->outd, QML_CAST(size_t, R) * E * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision (%s): a kernel failed", ivl ? "internvl" : "mlp");
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : encode_pixtral
//pixtral: patches by one GEMM (row-major), the RMS norm before the blocks, blocks (RMS norm, Q / K / V, 2D RoPE, attention,
//output projection, residual; RMS norm, SwiGLU, down, residual), the projector (mm.1, GELU tanh form, mm.2); each patch row
//followed by the [IMG_BREAK] row except the last (llama.cpp). With a patch merger (q->merge 2): the RMS norm after the blocks and
//the merger over 2 x 2 patches before the projector, the rows those of the merged grid
//  in: q; img; w, h; out (out) — gx gy + gy - 1 rows (gx x gy the patch grid, merged with a merger)
// out: see qml_vision_vit_encode
//------------------------------------------------------------
qml_status_t encode_pixtral(qml_vision_vit * q, const float * img, uint32_t w, uint32_t h, float * out)
{
    const uint32_t P = q->P, D = q->D, F = q->F, kpad = q->kpad, mg = q->merge;
    if (!w || !h || w % (P * mg) || h % (P * mg))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u (sides multiples of %u)", w, h, P * mg);
    const uint32_t nx = w / P, ny = h / P, T = nx * ny, M = q->mm0.rows, E = q->E, gx = nx / mg, gy = ny / mg, R = gx * gy;
    if (T > q->max_T)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u over %u patches", w, h, q->max_T);
    std::vector<__half> px(QML_CAST(size_t, T) * kpad, __float2half(0.0f));
    for (uint32_t r = 0; r < T; r++)
    {
        const uint32_t py = r / nx, pc = r % nx;
        __half * o = &px[QML_CAST(size_t, r) * kpad];
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t ky = 0; ky < P; ky++)
                for (uint32_t kx = 0; kx < P; kx++)
                    o[(c * P + ky) * P + kx] = __float2half(img[QML_CAST(size_t, c) * w * h + QML_CAST(size_t, py * P + ky) * w + pc * P + kx]);
    }
    std::vector<int32_t> seg(2 * QML_CAST(size_t, T));
    for (uint32_t r = 0; r < T; r++)
        seg[r] = 0, seg[T + r] = QML_CAST(int32_t, T);
    std::lock_guard<std::mutex> lk(q->mu);
    cudaSetDevice(q->device);
    cudaStream_t st = q->st;
    auto norm = [&](const float * a, const dw_t & wt) {
        res_rms_k<<<T, 256, 0, st>>>(a, D, nullptr, q->res, D, QML_PTR_CAST(const float *, wt.p), q->eps, q->xh);
        return cudaGetLastError() == cudaSuccess;
    };
    // the patches with the pre norm (no residual add: res = the patches, then res = pre_ln(res) as the stream, as llama.cpp)
    bool ok = cudaMemcpyAsync(q->px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(q->seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemsetAsync(q->res, 0, QML_CAST(size_t, T) * D * 4, st) == cudaSuccess &&
              qml_tensor_gemm_run(q->p_patch, q->px, kpad, q->patch_w.p, q->t, D, T, st) == QML_TENSOR_OK &&
              qml_tensor_rmsnorm(q->t, D, T, D, QML_PTR_CAST(const float *, q->pre_w.p), q->eps, q->res, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
              norm(nullptr, q->layers[0].ln1);
    qml_attention_encoder_t at{};
    at.q = q->qkvh, at.k = q->qkvh + D, at.v = q->qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = q->H, at.dh = q->dh;
    at.seg0 = q->seg, at.seg1 = q->seg + T, at.scale = 1.0f / sqrtf(QML_CAST(float, q->dh)), at.out = q->ah;
    const uint32_t L = QML_CAST(uint32_t, q->layers.size());
    for (uint32_t l = 0; l < L && ok; l++)
    {
        const layer_t & y = q->layers[l];
        ok = qml_tensor_gemm_run(q->p_qkv, q->xh, D, y.qkv.p, q->t, 3 * D, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            qkv_rope2d_k<<<T, 256, 0, st>>>(q->t, D, q->dh, nx, q->theta, q->qkvh);
            ok = cudaGetLastError() == cudaSuccess;
        }
        ok = ok &&
             (q->sdpa ? cudaMemcpy2DAsync(q->qh, QML_CAST(size_t, D) * 2, q->qkvh, QML_CAST(size_t, 3) * D * 2, QML_CAST(size_t, D) * 2, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                            qml_attention_sdpa_prefill_h(q->sdpa, q->qh, q->qkvh + D, q->qkvh + 2 * D, q->ah, T, T, st) == QML_TENSOR_OK
                      : qml_attention_encoder(&at, st) == QML_TENSOR_OK) &&
             qml_tensor_gemm_run(q->p_out, q->ah, q->sdpa ? D : 3 * D, y.out.p, q->t, D, T, st) == QML_TENSOR_OK && norm(q->t, y.ln2) &&
             qml_tensor_gemm_run(q->p_gu, q->xh, D, y.gate_up.p, q->t, 2 * F, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            act_half_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, T) * F + 255) / 256, 65535)), 256, 0, st>>>(q->t, T, F, nullptr, 2, q->fh);
            ok = cudaGetLastError() == cudaSuccess && qml_tensor_gemm_run(q->p_down, q->fh, F, y.down.p, q->t, D, T, st) == QML_TENSOR_OK;
            if (ok && l + 1 < L)
                ok = norm(q->t, q->layers[l + 1].ln1);
        }
    }
    // the last block's feed-forward into the stream, the stream as f16 (with a merger: normed, its 2 x 2 patches merged), the projector
    if (ok && mg == 2)
    {
        ok = norm(q->t, q->mrg_w);
        if (ok)
        {
            merge_rows_k<<<R, 256, 0, st>>>(q->xh, nx, D, q->qkvh);
            ok = cudaGetLastError() == cudaSuccess && qml_tensor_gemm_run(q->p_mrg, q->qkvh, 4 * D, q->mrg.p, q->t, D, R, st) == QML_TENSOR_OK &&
                 qml_tensor_bias_half(q->t, R, D, nullptr, 0, q->xh, st) == QML_TENSOR_OK;
        }
    }
    else if (ok)
        ok = qml_tensor_add_rmsnorm(q->res, D, q->t, D, T, D, nullptr, q->eps, nullptr, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->res, T, D, nullptr, 0, q->xh, st) == QML_TENSOR_OK;
    ok = ok && qml_tensor_gemm_run(q->p_mm0, q->xh, D, q->mm0.p, q->t, M, R, st) == QML_TENSOR_OK &&
         qml_tensor_bias_half(q->t, R, M, QML_PTR_CAST(const float *, q->mm0_b.p), 1, q->fh, st) == QML_TENSOR_OK &&
         qml_tensor_gemm_run(q->p_mm2, q->fh, M, q->mm2.p, q->outd, E, R, st) == QML_TENSOR_OK;
    std::vector<float> o(QML_CAST(size_t, R) * E), brk(E);
    if (ok)
    {
        if (q->mm2_b.p)
            bias_rows_k<<<QML_CAST(uint32_t, std::min<uint64_t>((QML_CAST(uint64_t, R) * E + 255) / 256, 65535)), 256, 0, st>>>(q->outd, R, E, QML_PTR_CAST(const float *, q->mm2_b.p));
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(o.data(), q->outd, o.size() * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaMemcpyAsync(brk.data(), q->brk.p, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision (pixtral): a kernel failed");
    }
    for (uint32_t y = 0; y < gy; y++)
    {
        memcpy(out, &o[QML_CAST(size_t, y) * gx * E], QML_CAST(size_t, gx) * E * 4);
        out += QML_CAST(size_t, gx) * E;
        if (y + 1 < gy)
            memcpy(out, brk.data(), QML_CAST(size_t, E) * 4), out += E;
    }
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_vision_vit_encode
//gemma4v: patches by one GEMM, + x / y position rows; blocks (RMS norm, Q / K / V, head norms and 2D RoPE, attention, out
//projection, RMS norm, residual; RMS norm, gate | up, gated GELU, down, RMS norm, residual; each matmul's input and output in
//its bounds when the file gives them); m x m average times sqrt(D),
//std bias / scale, RMS norm (no weight), input projection
//  in: q; img; w, h; out (out)
// out: see qml_vision_vit.h
//------------------------------------------------------------
qml_status_t qml_vision_vit_encode_pairs(qml_vision_vit * q, const float * const * img, const float * const * img2, uint32_t n, uint32_t w, uint32_t h,
                                         float * out)
{
    if (q->kind != KIND_QWEN3VL)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: a frame pair is the qwen3vl kind's");
    if (q->released)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_STATE), "vision: the encoder's device memory was freed");
    return encode_qwen3(q, img, img2, n, w, h, out);
}

qml_status_t qml_vision_vit_encode(qml_vision_vit * q, const float * img, uint32_t w, uint32_t h, float * out, const float * img2)
{
    if (img2 && q->kind != KIND_QWEN3VL)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: a frame pair is the qwen3vl kind's");
    if (q->released)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_STATE), "vision: the encoder's device memory was freed");
    if (q->kind == KIND_PIXTRAL)
        return encode_pixtral(q, img, w, h, out);
    if (q->kind == KIND_INTERNVL || q->kind == KIND_MLP)
        return encode_clip(q, img, w, h, out);
    if (q->kind == KIND_QWEN3VL)
        return encode_qwen3(q, &img, img2 ? &img2 : nullptr, 1, w, h, out);
    if (q->kind == KIND_GEMMA3 || q->kind == KIND_IDEFICS3)
        return encode_gemma3(q, img, w, h, out);
    if (q->kind != KIND_GEMMA4V)
        return encode_qwen(q, img, w, h, out);
    const uint32_t P = q->P, D = q->D, F = q->F, H = q->H, m = q->merge, kpad = q->kpad, al = P * m;
    if (!w || !h || w % al || h % al)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u (sides multiples of %u)", w, h, al);
    const uint32_t nx = w / P, ny = h / P, T = nx * ny, R = T / (m * m);
    if (T > q->max_T || nx > q->n_pos || ny > q->n_pos)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision: image %u x %u over %u rows", w, h, q->max_rows);
    // patches row-major over the grid, values c, ky, kx (the convolution kernel's order), zero past kp
    std::vector<__half> px(QML_CAST(size_t, T) * kpad, __float2half(0.0f));
    for (uint32_t r = 0; r < T; r++)
    {
        const uint32_t py = r / nx, pc = r % nx;
        __half * o = &px[QML_CAST(size_t, r) * kpad];
        for (uint32_t c = 0; c < 3; c++)
            for (uint32_t ky = 0; ky < P; ky++)
                for (uint32_t kx = 0; kx < P; kx++)
                    o[(c * P + ky) * P + kx] = __float2half(img[QML_CAST(size_t, c) * w * h + QML_CAST(size_t, py * P + ky) * w + pc * P + kx]);
    }
    std::lock_guard<std::mutex> g(q->mu);
    cudaSetDevice(q->device);
    cudaStream_t st = q->st;
    std::vector<int32_t> seg(2 * QML_CAST(size_t, T));
    for (uint32_t r = 0; r < T; r++)
        seg[r] = 0, seg[T + r] = QML_CAST(int32_t, T);
    bool ok = cudaMemcpyAsync(q->px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(q->seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              qml_tensor_gemm_run(q->p_patch, q->px, kpad, q->patch_w.p, q->t, D, T, st) == QML_TENSOR_OK;
    if (ok)
    {
        pos_add_k<<<T, 256, 0, st>>>(q->t, QML_PTR_CAST(const float *, q->pos_x.p), QML_PTR_CAST(const float *, q->pos_y.p), nx, D, q->res);
        ok = cudaGetLastError() == cudaSuccess;
    }
    qml_attention_encoder_t at{};
    at.q = q->qkvh, at.k = q->qkvh + D, at.v = q->qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = H, at.dh = q->dh;
    at.seg0 = q->seg, at.seg1 = q->seg + T, at.scale = 1.0f, at.out = q->ah;
    bool pend = false;                                         // t holds the previous block's feed-forward, not yet added
    for (const layer_t & y : q->layers)
    {
        if (!ok)
            break;
        ok = qml_tensor_add_rmsnorm(q->res, D, pend ? q->t : nullptr, D, T, D, QML_PTR_CAST(const float *, y.ln1.p), q->eps, q->nrm, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             clamp(y, q->nrm, T, D, D, y.c_q.in_lo, y.c_q.in_hi, st) &&
             qml_tensor_bias_half(q->nrm, T, D, nullptr, 0, q->xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_qkv, q->xh, D, y.qkv.p, q->t, 3 * D, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            const bounds3_t b{ { y.c_q.out_lo, y.c_q.out_hi, y.c_k.out_lo, y.c_k.out_hi, y.c_v.out_lo, y.c_v.out_hi } };
            heads_k<<<dim3(T, 3), 32 * H, 0, st>>>(q->t, H, q->dh, QML_PTR_CAST(const float *, y.q_norm.p), QML_PTR_CAST(const float *, y.k_norm.p), q->eps, nx, q->theta, b, q->qkvh);
            ok = cudaGetLastError() == cudaSuccess;
        }
        ok = ok &&
             (q->sdpa ? cudaMemcpy2DAsync(q->qh, QML_CAST(size_t, D) * 2, q->qkvh, QML_CAST(size_t, 3) * D * 2, QML_CAST(size_t, D) * 2, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                            qml_attention_sdpa_prefill_h(q->sdpa, q->qh, q->qkvh + D, q->qkvh + 2 * D, q->ah, T, T, st) == QML_TENSOR_OK
                      : qml_attention_encoder(&at, st) == QML_TENSOR_OK) &&
             clamp(y, q->ah, T, D, q->sdpa ? D : 3 * D, y.c_out.in_lo, y.c_out.in_hi, st) &&
             qml_tensor_gemm_run(q->p_out, q->ah, q->sdpa ? D : 3 * D, y.out.p, q->t, D, T, st) == QML_TENSOR_OK &&
             clamp(y, q->t, T, D, D, y.c_out.out_lo, y.c_out.out_hi, st) &&
             qml_tensor_rmsnorm(q->t, D, T, D, QML_PTR_CAST(const float *, y.attn_post.p), q->eps, q->t, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_add_rmsnorm(q->res, D, q->t, D, T, D, QML_PTR_CAST(const float *, y.ln2.p), q->eps, q->nrm, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             clamp(y, q->nrm, T, D, D, y.c_gate.in_lo, y.c_gate.in_hi, st) &&
             qml_tensor_bias_half(q->nrm, T, D, nullptr, 0, q->xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_gu, q->xh, D, y.gate_up.p, q->t, 2 * F, T, st) == QML_TENSOR_OK;
        if (ok)
        {
            geglu_k<<<T, 256, 0, st>>>(q->t, F, y.c_gate.out_lo, y.c_gate.out_hi, y.c_up.out_lo, y.c_up.out_hi, y.c_down.in_lo, y.c_down.in_hi, q->fh);
            ok = cudaGetLastError() == cudaSuccess && qml_tensor_gemm_run(q->p_down, q->fh, F, y.down.p, q->t, D, T, st) == QML_TENSOR_OK &&
                 clamp(y, q->t, T, D, D, y.c_down.out_lo, y.c_down.out_hi, st) &&
                 qml_tensor_rmsnorm(q->t, D, T, D, QML_PTR_CAST(const float *, y.ffn_post.p), q->eps, q->t, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK;
        }
        pend = true;
    }
    // the last block's feed-forward into the stream; the projector
    ok = ok && qml_tensor_add_rmsnorm(q->res, D, q->t, D, T, D, nullptr, q->eps, nullptr, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK;
    if (ok)
    {
        pool_k<<<R, 256, 0, st>>>(q->res, nx, m, D, sqrtf(QML_CAST(float, D)), QML_PTR_CAST(const float *, q->std_bias.p), QML_PTR_CAST(const float *, q->std_scale.p), q->pooled);
        ok = cudaGetLastError() == cudaSuccess &&
             qml_tensor_rmsnorm(q->pooled, D, R, D, nullptr, q->eps, q->pooled, D, QML_TENSOR_T_F32, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(q->pooled, R, D, nullptr, 0, q->ph, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(q->p_proj, q->ph, D, q->proj.p, q->outd, q->E, R, st) == QML_TENSOR_OK &&
             cudaMemcpyAsync(out, q->outd, QML_CAST(size_t, R) * q->E * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!ok)
    {
        cudaGetLastError();
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vision (gemma4v): a kernel failed");
    }
    return QML_OK;
}
