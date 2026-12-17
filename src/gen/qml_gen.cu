// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen.cu — image generation of kind flow_pixel (SenseNova U1.5): the generation vision part, the timestep and
// noise-scale embeddings, the conv head and the Euler steps around the generation-layer passes of the executor.
// Weights as bf16 GEMM operands (qml_tensor_gemm_plan_t, fp32 sums); every value rounded to bf16
// where the reference's bf16 tensors round it (SGLang 0.5.22 NEOChatModel.t2i_generate).
//
// Sizes come from config.json and the weights' shapes: patch p, merge m (one image row = a block of p m pixels), the head's two
// pixel shuffles of k_shuffle before its convolutions and the last one of p m / k_shuffle^2 into the 3 colour channels.

#include "qml/qml_platform.h"
#include "gen/qml_gen.h"
#include "engine/exec/qml_exec.h"
#include "model/hf/qml_st_model.h"
#include "tensor/qml_tensor.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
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

constexpr uint32_t k_freq = 256;              // sinusoidal timestep features (TimestepEmbedder frequency_embedding_size)
constexpr uint32_t k_shuffle = 2;             // the head's pixel shuffle before each of its two convolutions (ConvDecoder)
constexpr uint32_t k_rgb = 3;                 // colour channels

//------------------------------------------------------------
//Type : lin_t — a weight [n][k] as bf16 on the device with its fp32 bias, and its GEMM plan (made again for more rows)
//------------------------------------------------------------
struct lin_t
{
    void *                   w = nullptr;     // bf16 [n][k]
    float *                  b = nullptr;     // fp32 [n]
    uint32_t                 n = 0, k = 0;
    qml_tensor_gemm_plan_t * plan = nullptr;
    uint32_t                 max_m = 0;       // rows the plan takes
};
} // namespace

//------------------------------------------------------------
//Type : qml_gen — the generation parts (qml_gen.h)
//------------------------------------------------------------
struct qml_gen
{
    int          device = 0;
    cudaStream_t st = nullptr;
    uint32_t     E = 0;                       // language model width
    uint32_t     patch = 0, merge = 0;        // vision patch, merge factor (1 / downsample_ratio)
    uint32_t     vis = 0;                     // vision width
    float        rope_vision = 0.0f;          // vision 2D RoPE base
    float        ns_base = 0.0f, ns_scale = 0.0f, ns_max = 0.0f;   // noise scale: sqrt(rows / base) scale, at most max
    bool         ns_embed = false;            // noise-scale embedding added to the timestep embedding
    lin_t        pe, de;                      // vision: patch_embedding ([vis][3 p p]), dense_embedding ([E][vis m m])
    lin_t        t0, t2, n0, n2;              // timestep / noise-scale embedders: Linear(k_freq, E), SiLU, Linear(E, E)
    lin_t        h1, h2;                      // head conv1 ([C1][E / k_shuffle^2 9]), conv2 ([3 r r][C1 / k_shuffle^2 9])
    uint32_t     r_out = 0;                   // the head's last pixel shuffle: p m / k_shuffle^2
    // buffers (grown on demand)
    void *       buf = nullptr;
    size_t       buf_bytes = 0;
    float *      h_rows = nullptr, * h_hid = nullptr;   // pinned host: image rows [L][E], hidden rows [B][L][E]
    size_t       h_rows_n = 0, h_hid_n = 0;
};

namespace
{
//------------------------------------------------------------
//Type : call_t — one image's sizes and its places in the device buffer
//------------------------------------------------------------
struct call_t
{
    uint32_t        H = 0, W = 0, B = 0;        // pixels; branches (condition, no condition)
    uint32_t        gw = 0, P = 0;              // patches per row, patches
    uint32_t        tw = 0, th = 0, L = 0;      // image rows per row and per column, image rows
    uint32_t        steps = 0;
    size_t          n_img = 0;                  // 3 H W
    size_t          rows1 = 0, rows2 = 0;       // head conv1 / conv2 rows of every branch
    float *         x = nullptr;                // image [3][H][W] (bf16 values)
    float *         acc = nullptr;              // GEMM output
    float *         hid = nullptr;              // hidden rows of the pass [B][L][E]
    float *         rows = nullptr;             // image rows [L][E]
    float *         temb = nullptr;             // step embeddings [steps][E]
    float *         trace = nullptr;            // step 0 velocity or NULL
    __nv_bfloat16 * patch = nullptr, * vis = nullptr, * merge = nullptr, * col = nullptr, * h1 = nullptr;
    uint8_t *       rgb = nullptr;
    char *          emb_scratch = nullptr;      // embed_times' operands
};

//------------------------------------------------------------
//Func : load_lin
//a weight of the checkpoint (bf16, n rows of k values when flattened) and its bias to the device
//  in: ix; name — the weight's name without ".weight"; n — rows (0: the tensor's first dimension); k; l (out)
// out: empty, or what was missing or wrong
//------------------------------------------------------------
std::string load_lin(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, uint32_t n, uint32_t k, lin_t & l)
{
    auto w = ix.find(name + ".weight"), b = ix.find(name + ".bias");
    if (w != ix.end() && !n && !w->second.shape.empty())
        n = QML_CAST(uint32_t, w->second.shape[0]);
    if (w == ix.end() || b == ix.end() || !n || w->second.dtype != "BF16" || b->second.dtype != "BF16" || w->second.bytes != QML_CAST(uint64_t, n) * k * 2 ||
        b->second.bytes != QML_CAST(uint64_t, n) * 2)
        return name + " (bf16 [" + std::to_string(n) + "][" + std::to_string(k) + "] with its bias)";
    std::vector<uint16_t> hw(QML_CAST(size_t, n) * k), hb(n);
    auto rd = [](const qml_st_entry_t & e, void * dst) {
        const int fd = open(e.file.c_str(), O_RDONLY);
        const bool ok = fd >= 0 && pread(fd, dst, e.bytes, QML_CAST(off_t, e.off)) == QML_CAST(ssize_t, e.bytes);
        if (fd >= 0)
            close(fd);
        return ok;
    };
    if (!rd(w->second, hw.data()) || !rd(b->second, hb.data()))
        return name + " (read)";
    std::vector<float> fb(n);
    for (uint32_t i = 0; i < n; i++)
    {
        const uint32_t u = QML_CAST(uint32_t, hb[i]) << 16;
        memcpy(&fb[i], &u, 4);
    }
    l.n = n, l.k = k;
    if (cudaMalloc(&l.w, hw.size() * 2) != cudaSuccess || dev_malloc(&l.b, QML_CAST(size_t, n) * 4) != cudaSuccess ||
        cudaMemcpy(l.w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(l.b, fb.data(), QML_CAST(size_t, n) * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return name + " (device memory)";
    return "";
}

//------------------------------------------------------------
//Func : free_lin
//  in: l
// out: none
//------------------------------------------------------------
void free_lin(lin_t & l)
{
    cudaFree(l.w);
    cudaFree(l.b);
    qml_tensor_gemm_plan_destroy(l.plan);
    l = lin_t{};
}

//------------------------------------------------------------
//Func : run_lin
//out[m][n] (fp32, without the bias) = x[m][k] (bf16) W^T on the weight's plan (rows by rows: no batch invariance asked of an
//image)
//  in: g — for the stream; l; x; m; out
// out: true when the GEMM ran
//------------------------------------------------------------
bool run_lin(qml_gen * g, lin_t & l, const void * x, uint32_t m, float * out)
{
    if (!l.plan || l.max_m < m)
    {
        qml_tensor_gemm_plan_destroy(l.plan);
        l.plan = nullptr, l.max_m = 0;
        if (qml_tensor_gemm_plan_create(l.n, l.k, m, 0, &l.plan) != QML_TENSOR_OK)
        {
            l.plan = nullptr;
            return false;
        }
        qml_tensor_gemm_plan_by_rows(l.plan);
        l.max_m = m;
    }
    return qml_tensor_gemm_run(l.plan, x, l.k, l.w, out, l.n, m, g->st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : bf
//  in: v
// out: v rounded to bf16 (device)
//------------------------------------------------------------
__device__ __forceinline__ float bf(float v)
{
    return __bfloat162float(__float2bfloat16_rn(v));
}

//------------------------------------------------------------
//Func : gelu_erf
//  in: v
// out: torch nn.GELU (erf form)
//------------------------------------------------------------
__device__ __forceinline__ float gelu_erf(float v)
{
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

//------------------------------------------------------------
//Func : patch_k
//p x p patches of the image as the vision conv's rows (SGLang patchify channel first): row (gy, gx), column c p p + py p + px
//  in: x — [3][H][W]; H, W; p; out — bf16 [(H / p) (W / p)][3 p p]
// out: none
//------------------------------------------------------------
__global__ void patch_k(const float * x, uint32_t H, uint32_t W, uint32_t p, __nv_bfloat16 * out)
{
    const uint32_t r = blockIdx.x, gw = W / p, gy = r / gw, gx = r % gw, K = k_rgb * p * p;
    for (uint32_t j = threadIdx.x; j < K; j += blockDim.x)
    {
        const uint32_t c = j / (p * p), py = (j / p) % p, px = j % p;
        out[QML_CAST(size_t, r) * K + j] = __float2bfloat16_rn(x[(QML_CAST(size_t, c) * H + gy * p + py) * W + gx * p + px]);
    }
}

//------------------------------------------------------------
//Func : vision_k
//the vision conv's output to the merge input: bias (one bf16 rounding, the conv's output), GELU, then the 2D RoPE of the
//patch's column (first half of the channels) and row (second half), interleaved pairs, angle pos / base^(2 j / (vis / 2)) in
//fp32 (NEOVisionEmbeddings), bf16 out. One thread per pair
//  in: acc — [P][vis] fp32; bias; P; vis; gw — patches per row; base; out — bf16 [P][vis]
// out: none
//------------------------------------------------------------
__global__ void vision_k(const float * acc, const float * bias, uint32_t P, uint32_t vis, uint32_t gw, float base, __nv_bfloat16 * out)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x, half = vis / 2;
    if (i >= QML_CAST(uint64_t, P) * half)
        return;
    const uint32_t p = QML_CAST(uint32_t, i / half), q = QML_CAST(uint32_t, i % half), part = q / (half / 2), j = q % (half / 2);
    const uint32_t c0 = part * half + 2 * j;
    const float * a = acc + QML_CAST(size_t, p) * vis;
    const float g0 = bf(gelu_erf(bf(a[c0] + bias[c0]))), g1 = bf(gelu_erf(bf(a[c0 + 1] + bias[c0 + 1])));
    const float pos = QML_CAST(float, part == 0 ? p % gw : p / gw);
    const float inv = 1.0f / powf(base, QML_CAST(float, 2 * j) / QML_CAST(float, half));
    float sn, cs;
    sincosf(pos * inv, &sn, &cs);
    out[QML_CAST(size_t, p) * vis + c0] = __float2bfloat16_rn(g0 * cs - g1 * sn);
    out[QML_CAST(size_t, p) * vis + c0 + 1] = __float2bfloat16_rn(g0 * sn + g1 * cs);
}

//------------------------------------------------------------
//Func : merge_k
//the m x m merge conv's rows: image row (i, j) of the patch grid's m x m blocks, column c m m + kh m + kw = patch
//(m i + kh, m j + kw) channel c
//  in: src — bf16 [P][vis]; gw — patches per row; vis; m; L — image rows; tw — image rows per row; out — bf16 [L][vis m m]
// out: none
//------------------------------------------------------------
__global__ void merge_k(const __nv_bfloat16 * src, uint32_t gw, uint32_t vis, uint32_t m, uint32_t L, uint32_t tw, __nv_bfloat16 * out)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x, K = QML_CAST(uint64_t, vis) * m * m;
    if (i >= QML_CAST(uint64_t, L) * K)
        return;
    const uint32_t t = QML_CAST(uint32_t, i / K), k = QML_CAST(uint32_t, i % K), c = k / (m * m), kh = (k / m) % m, kw = k % m;
    const uint32_t ty = t / tw, tx = t % tw;
    out[i] = src[(QML_CAST(size_t, m * ty + kh) * gw + m * tx + kw) * vis + c];
}

//------------------------------------------------------------
//Func : rows_k
//image rows of a step: merge conv output plus bias (bf16), plus the step's embedding (bf16)
//  in: acc — [L][E] fp32; bias — [E]; emb — [E] (bf16 values); n — L E; E; out — [L][E] fp32 (bf16 values)
// out: none
//------------------------------------------------------------
__global__ void rows_k(const float * acc, const float * bias, const float * emb, uint64_t n, uint32_t E, float * out)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = bf(bf(acc[i] + bias[i % E]) + emb[i % E]);
}

//------------------------------------------------------------
//Func : act_k
//bias, one bf16 rounding, then the activation (0 none, 1 SiLU, 2 GELU erf) rounded to bf16 again
//  in: acc — [rows][n] fp32; bias; rows; n; act; out_bf — bf16 [rows][n] or NULL; out_f — fp32 [rows][n] or NULL
// out: none
//------------------------------------------------------------
__global__ void act_k(const float * acc, const float * bias, uint64_t rows, uint32_t n, int act, __nv_bfloat16 * out_bf, float * out_f)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * n)
        return;
    float v = bf(acc[i] + bias[i % n]);
    if (act == 1)
        v = bf(v / (1.0f + expf(-v)));
    else if (act == 2)
        v = bf(gelu_erf(v));
    if (out_bf)
        out_bf[i] = __float2bfloat16_rn(v);
    if (out_f)
        out_f[i] = v;
}

//------------------------------------------------------------
//Func : im2col_k
//3 x 3 convolution rows (padding 1) of a pixel-shuffled input: the input grid (h r) x (w r) of C channels is the source's
//[h][w][C r r] rows shuffled (PixelShuffle r: channel c of pixel (y, x) is source channel c r r + (y % r) r + x % r of
//(y / r, x / r)); row (y, x), column c 9 + ky 3 + kx. Branch blockIdx.y at its stride
//  in: src — fp32 or bf16 rows; h, w; C; r; out — bf16 [B][(h r) (w r)][C 9]; src_b, out_b — branch strides (values)
// out: none
//------------------------------------------------------------
template <typename T>
__global__ void im2col_k(const T * src, uint32_t h, uint32_t w, uint32_t C, uint32_t r, __nv_bfloat16 * out, uint64_t src_b, uint64_t out_b)
{
    const uint32_t H = h * r, W = w * r;
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x, K = QML_CAST(uint64_t, C) * 9;
    if (i >= QML_CAST(uint64_t, H) * W * K)
        return;
    const T * s = src + blockIdx.y * src_b;
    const uint32_t pix = QML_CAST(uint32_t, i / K), k = QML_CAST(uint32_t, i % K), c = k / 9, ky = (k / 3) % 3, kx = k % 3;
    const int32_t y = QML_CAST(int32_t, pix / W) + QML_CAST(int32_t, ky) - 1, x = QML_CAST(int32_t, pix % W) + QML_CAST(int32_t, kx) - 1;
    float v = 0.0f;
    if (y >= 0 && x >= 0 && y < QML_CAST(int32_t, H) && x < QML_CAST(int32_t, W))
    {
        const uint32_t sy = QML_CAST(uint32_t, y) / r, sx = QML_CAST(uint32_t, x) / r, sc = c * r * r + (QML_CAST(uint32_t, y) % r) * r + QML_CAST(uint32_t, x) % r;
        v = QML_CAST(float, s[(QML_CAST(size_t, sy) * w + sx) * C * r * r + sc]);
    }
    out[blockIdx.y * out_b + i] = __float2bfloat16_rn(v);
}

//------------------------------------------------------------
//Func : flow_k
//one Euler step per pixel: the head's conv2 output plus bias (bf16) through PixelShuffle r is the predicted image of each
//branch; v = (pred - z) / max(1 - t, t_eps), guidance v = vu + s (vc - vu), z += (t_next - t) v, bf16 after each operation as
//the reference's bf16 tensors
//  in: acc — [B][(H / r) (W / r)][3 r r] fp32; bias — [3 r r]; H, W; r; B — 1 or 2 (condition, no condition); t, t_next, t_eps,
//      cfg; x — [3][H][W] (in, out); trace — [3][H][W] velocity or NULL
// out: none
//------------------------------------------------------------
__global__ void flow_k(const float * acc, const float * bias, uint32_t H, uint32_t W, uint32_t r, uint32_t B, float t, float t_next, float t_eps, float cfg,
                       float * x, float * trace)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x, n = QML_CAST(uint64_t, H) * W;
    if (i >= k_rgb * n)
        return;
    const uint32_t c = QML_CAST(uint32_t, i / n), Y = QML_CAST(uint32_t, (i % n) / W), X = QML_CAST(uint32_t, i % W), C = k_rgb * r * r;
    const uint32_t ch = c * r * r + (Y % r) * r + X % r;
    const uint64_t at = (QML_CAST(uint64_t, Y / r) * (W / r) + X / r) * C + ch, bs = n / (r * r) * C;
    const float z = x[i], den = fmaxf(1.0f - t, t_eps);
    float v = bf(bf(bf(acc[at] + bias[ch]) - z) / den);
    if (B == 2)
    {
        const float vu = bf(bf(bf(acc[bs + at] + bias[ch]) - z) / den);
        v = bf(vu + bf(cfg * bf(v - vu)));
    }
    if (trace)
        trace[i] = v;
    x[i] = bf(z + bf((t_next - t) * v));
}

//------------------------------------------------------------
//Func : rgb_k
//the image to bytes: (x + 1) / 2 clipped to [0, 1], times 255 rounded
//  in: x — [3][H][W]; H, W; out — [H][W][3]
// out: none
//------------------------------------------------------------
__global__ void rgb_k(const float * x, uint32_t H, uint32_t W, uint8_t * out)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x, n = QML_CAST(uint64_t, H) * W;
    if (i >= k_rgb * n)
        return;
    const uint32_t c = QML_CAST(uint32_t, i / n);
    out[(i % n) * k_rgb + c] = QML_CAST(uint8_t, lrintf(fminf(fmaxf((x[i] + 1.0f) * 0.5f, 0.0f), 1.0f) * 255.0f));
}

//------------------------------------------------------------
//Func : blocks_of
//  in: n — threads wanted
// out: blocks of 256
//------------------------------------------------------------
uint32_t blocks_of(uint64_t n)
{
    return QML_CAST(uint32_t, (n + 255) / 256);
}

//------------------------------------------------------------
//Func : time_feat
//sinusoidal features of scalar times (TimestepEmbedder.timestep_embedding: [cos | sin] of t freq_j, freq_j = exp(-ln(10000)
//j / (k_freq / 2)) in fp32), rounded to bf16 as the embedder's input
//  in: t — times; n; out (out) — bf16 bits [n][k_freq]
// out: none
//------------------------------------------------------------
void time_feat(const float * t, uint32_t n, std::vector<uint16_t> & out)
{
    out.assign(QML_CAST(size_t, n) * k_freq, 0);
    const uint32_t half = k_freq / 2;
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j < half; j++)
        {
            const float f = expf(-logf(10000.0f) * QML_CAST(float, j) / QML_CAST(float, half)), a = t[i] * f;
            const float v[2] = { qml_bf16_round(cosf(a)), qml_bf16_round(sinf(a)) };
            for (int h = 0; h < 2; h++)
            {
                uint32_t u;
                memcpy(&u, &v[h], 4);
                out[QML_CAST(size_t, i) * k_freq + QML_CAST(size_t, QML_CAST(uint32_t, h) * half + j)] = QML_CAST(uint16_t, u >> 16);
            }
        }
}

//------------------------------------------------------------
//Func : times_of
//the steps' times: linspace(0, 1, steps + 1) shifted as t2i_generate's standard schedule (sigma = 1 - t,
//sigma = s sigma / (1 + (s - 1) sigma), t = 1 - sigma)
//  in: steps; shift
// out: steps + 1 times
//------------------------------------------------------------
std::vector<float> times_of(uint32_t steps, float shift)
{
    std::vector<float> ts(steps + 1);
    for (uint32_t i = 0; i <= steps; i++)
    {
        const float sg = 1.0f - QML_CAST(float, i) / QML_CAST(float, steps);
        ts[i] = 1.0f - shift * sg / (1.0f + (shift - 1.0f) * sg);
    }
    return ts;
}

//------------------------------------------------------------
//Func : ms_since
//  in: t0
// out: milliseconds since t0
//------------------------------------------------------------
double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

//------------------------------------------------------------
//Func : embed_times
//the step embeddings: timestep embedder of each step's t plus the noise-scale embedder of the image's level, as bf16 values
//  in: g; c — call (temb the result, emb_scratch the operands); t — the steps' times; level — noise scale / its maximum
// out: true when every kernel ran
//------------------------------------------------------------
bool embed_times(qml_gen * g, const call_t & c, const float * t, float level)
{
    const uint32_t E = g->E, n = c.steps;
    void * f_in = c.emb_scratch;
    __nv_bfloat16 * f_mid = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, c.emb_scratch + QML_CAST(size_t, n) * k_freq * 2));
    float * f_acc = QML_CAST(float *, QML_CAST(void *, QML_PTR_CAST(char *, f_mid) + QML_CAST(size_t, n) * E * 2)), * n_out = f_acc + QML_CAST(size_t, n) * E;
    std::vector<uint16_t> ft;
    auto mlp = [&](lin_t & a, lin_t & b, const float * tt, uint32_t m, float * out) {
        time_feat(tt, m, ft);
        if (cudaMemcpyAsync(f_in, ft.data(), ft.size() * 2, cudaMemcpyHostToDevice, g->st) != cudaSuccess || !run_lin(g, a, f_in, m, f_acc))
            return false;
        act_k<<<blocks_of(QML_CAST(uint64_t, m) * E), 256, 0, g->st>>>(f_acc, a.b, m, E, 1, f_mid, nullptr);
        if (!run_lin(g, b, f_mid, m, f_acc))
            return false;
        act_k<<<blocks_of(QML_CAST(uint64_t, m) * E), 256, 0, g->st>>>(f_acc, b.b, m, E, 0, nullptr, out);
        return cudaStreamSynchronize(g->st) == cudaSuccess;
    };
    if (!mlp(g->t0, g->t2, t, n, c.temb))
        return false;
    if (!g->ns_embed)
        return true;
    if (!mlp(g->n0, g->n2, &level, 1, n_out))
        return false;
    std::vector<float> a(QML_CAST(size_t, n) * E), b(E);
    if (cudaMemcpy(a.data(), c.temb, a.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(b.data(), n_out, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (size_t i = 0; i < a.size(); i++)
        a[i] = qml_bf16_round(a[i] + b[i % E]);
    return cudaMemcpy(c.temb, a.data(), a.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

//------------------------------------------------------------
//Func : call_alloc
//sizes of one image and its places in the device buffer and the pinned host rows (grown when short)
//  in: g; p; B; c (out)
// out: empty, or what could not be had
//------------------------------------------------------------
std::string call_alloc(qml_gen * g, const qml_gen_params_t * p, uint32_t B, call_t & c)
{
    const uint32_t E = g->E, V = g->vis, s2 = k_shuffle * k_shuffle, C1 = g->h1.n;
    c.H = p->height, c.W = p->width, c.B = B, c.steps = p->steps ? p->steps : 50;
    c.gw = c.W / g->patch, c.P = (c.H / g->patch) * c.gw;
    c.tw = c.W / (g->patch * g->merge), c.th = c.H / (g->patch * g->merge), c.L = c.th * c.tw;
    c.n_img = QML_CAST(size_t, k_rgb) * c.H * c.W;
    c.rows1 = QML_CAST(size_t, B) * c.L * s2, c.rows2 = c.rows1 * s2;
    size_t at = 0;
    auto take = [&at](size_t bytes) {
        const size_t o = at;
        at += (bytes + 255) / 256 * 256;
        return o;
    };
    const size_t o_x = take(c.n_img * 4), o_patch = take(QML_CAST(size_t, c.P) * g->pe.k * 2), o_vis = take(QML_CAST(size_t, c.P) * V * 2);
    const size_t o_merge = take(QML_CAST(size_t, c.L) * g->de.k * 2);
    const size_t o_acc = take(std::max(std::max(QML_CAST(size_t, c.P) * V, QML_CAST(size_t, c.L) * E), std::max(c.rows1 * C1, c.rows2 * g->h2.n)) * 4);
    const size_t o_col = take(std::max(c.rows1 * g->h1.k, c.rows2 * g->h2.k) * 2), o_h1 = take(c.rows1 * C1 * 2);
    const size_t o_hid = take(QML_CAST(size_t, B) * c.L * E * 4), o_rows = take(QML_CAST(size_t, c.L) * E * 4), o_temb = take(QML_CAST(size_t, c.steps) * E * 4);
    const size_t o_emb = take(QML_CAST(size_t, c.steps) * (k_freq * 2 + E * 2 + E * 4) + QML_CAST(size_t, E) * 4);
    const size_t o_trace = take(p->trace_v0 ? c.n_img * 4 : 0), o_rgb = take(c.n_img);
    if (at > g->buf_bytes)
    {
        cudaFree(g->buf);
        g->buf = nullptr, g->buf_bytes = 0;
        if (cudaMalloc(&g->buf, at) != cudaSuccess)
        {
            cudaGetLastError();
            return std::to_string(at) + " bytes of device buffers";
        }
        g->buf_bytes = at;
    }
    auto host = [](size_t n, float *& ptr, size_t & cap) {
        if (n <= cap)
            return true;
        cudaFreeHost(ptr);
        ptr = nullptr, cap = 0;
        if (cudaMallocHost(QML_PTR_CAST(void **, &ptr), n * 4) != cudaSuccess)
            return false;
        cap = n;
        return true;
    };
    if (!host(QML_CAST(size_t, c.L) * E, g->h_rows, g->h_rows_n) || !host(QML_CAST(size_t, B) * c.L * E, g->h_hid, g->h_hid_n))
        return "pinned host rows";
    char * b = QML_PTR_CAST(char *, g->buf);
    c.x = QML_CAST(float *, QML_CAST(void *, b + o_x)), c.acc = QML_CAST(float *, QML_CAST(void *, b + o_acc)), c.hid = QML_CAST(float *, QML_CAST(void *, b + o_hid)), c.rows = QML_CAST(float *, QML_CAST(void *, b + o_rows));
    c.temb = QML_CAST(float *, QML_CAST(void *, b + o_temb)), c.trace = p->trace_v0 ? QML_CAST(float *, QML_CAST(void *, b + o_trace)) : nullptr;
    c.patch = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, b + o_patch)), c.vis = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, b + o_vis)), c.merge = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, b + o_merge));
    c.col = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, b + o_col)), c.h1 = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, b + o_h1)), c.rgb = QML_PTR_CAST(uint8_t *, b + o_rgb), c.emb_scratch = b + o_emb;
    return "";
}

//------------------------------------------------------------
//Func : prompt_pass
//the prompts (and the empty prompt with guidance) on the language layers into their slots from row 0
//  in: x; cond, n_cond; uncond, n_uncond; slots; B
// out: status of the pass
//------------------------------------------------------------
qml_status_t prompt_pass(qml_exec_t * x, const int32_t * cond, uint32_t n_cond, const int32_t * uncond, uint32_t n_uncond, const uint32_t slots[2], uint32_t B)
{
    std::vector<int32_t> tk(cond, cond + n_cond);
    if (B == 2)
        tk.insert(tk.end(), uncond, uncond + n_uncond);
    std::vector<qml_batch_seq_t> sq(B);
    const uint32_t n[2] = { n_cond, n_uncond };
    for (uint32_t b = 0; b < B; b++)
    {
        sq[b] = qml_batch_seq_t{};
        sq[b].slot = QML_CAST(int32_t, slots[b]), sq[b].tok_offset = b ? n_cond : 0, sq[b].n_tokens = n[b], sq[b].is_prefill = 1;
    }
    qml_batch_t pb{};
    pb.tokens = tk.data(), pb.seqs = sq.data(), pb.n_tokens = QML_CAST(uint32_t, tk.size()), pb.n_seqs = B;
    return qml_exec_forward(x, &pb, nullptr);
}

//------------------------------------------------------------
//Func : image_rows
//a step's image rows from the current image into the pinned host rows: patches, vision conv, GELU and 2D RoPE, m x m merge,
//the step's embedding
//  in: g; c; s — step
// out: true when every kernel and the copy ran
//------------------------------------------------------------
bool image_rows(qml_gen * g, const call_t & c, uint32_t s)
{
    const uint32_t E = g->E, V = g->vis;
    patch_k<<<c.P, 256, 0, g->st>>>(c.x, c.H, c.W, g->patch, c.patch);
    if (!run_lin(g, g->pe, c.patch, c.P, c.acc))
        return false;
    vision_k<<<blocks_of(QML_CAST(uint64_t, c.P) * V / 2), 256, 0, g->st>>>(c.acc, g->pe.b, c.P, V, c.gw, g->rope_vision, c.vis);
    merge_k<<<blocks_of(QML_CAST(uint64_t, c.L) * g->de.k), 256, 0, g->st>>>(c.vis, c.gw, V, g->merge, c.L, c.tw, c.merge);
    if (!run_lin(g, g->de, c.merge, c.L, c.acc))
        return false;
    rows_k<<<blocks_of(QML_CAST(uint64_t, c.L) * E), 256, 0, g->st>>>(c.acc, g->de.b, c.temb + QML_CAST(size_t, s) * E, QML_CAST(uint64_t, c.L) * E, E, c.rows);
    return cudaMemcpyAsync(g->h_rows, c.rows, QML_CAST(size_t, c.L) * E * 4, cudaMemcpyDeviceToHost, g->st) == cudaSuccess &&
           cudaStreamSynchronize(g->st) == cudaSuccess;
}

//------------------------------------------------------------
//Func : head_step
//the head on the pass's hidden rows of every branch (pixel shuffle, conv1, GELU, pixel shuffle, conv2) and the Euler update
//  in: g; c; t, t_next, t_eps, cfg; trace — velocity out or NULL
// out: true when every kernel ran
//------------------------------------------------------------
bool head_step(qml_gen * g, const call_t & c, float t, float t_next, float t_eps, float cfg, float * trace)
{
    const uint32_t E = g->E, s2 = k_shuffle * k_shuffle, C1 = g->h1.n;
    if (cudaMemcpyAsync(c.hid, g->h_hid, QML_CAST(size_t, c.B) * c.L * E * 4, cudaMemcpyHostToDevice, g->st) != cudaSuccess)
        return false;
    const uint64_t col1 = c.rows1 / c.B * g->h1.k, col2 = c.rows2 / c.B * g->h2.k;
    im2col_k<float><<<dim3(blocks_of(col1), c.B), 256, 0, g->st>>>(c.hid, c.th, c.tw, E / s2, k_shuffle, c.col, QML_CAST(uint64_t, c.L) * E, col1);
    if (!run_lin(g, g->h1, c.col, QML_CAST(uint32_t, c.rows1), c.acc))
        return false;
    act_k<<<blocks_of(c.rows1 * C1), 256, 0, g->st>>>(c.acc, g->h1.b, c.rows1, C1, 2, c.h1, nullptr);
    im2col_k<__nv_bfloat16><<<dim3(blocks_of(col2), c.B), 256, 0, g->st>>>(c.h1, k_shuffle * c.th, k_shuffle * c.tw, C1 / s2, k_shuffle, c.col,
                                                                          c.rows1 / c.B * C1, col2);
    if (!run_lin(g, g->h2, c.col, QML_CAST(uint32_t, c.rows2), c.acc))
        return false;
    flow_k<<<blocks_of(c.n_img), 256, 0, g->st>>>(c.acc, g->h2.b, c.H, c.W, g->r_out, c.B, t, t_next, t_eps, cfg, c.x, trace);
    return cudaStreamSynchronize(g->st) == cudaSuccess;
}
} // namespace

//------------------------------------------------------------
//Func : qml_gen_create
//  in: dir; device; out (out)
// out: status
//------------------------------------------------------------
extern "C" qml_status_t qml_gen_create(const char * dir, int device, qml_gen_t ** out)
{
    if (!dir || !out)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "gen: no directory");
    *out = nullptr;
    std::string t;
    qml_json_t cfg;
    if (!qml_file_read(std::string(dir) + "/config.json", t) || !qml_json_parse(t.data(), t.size(), &cfg, nullptr))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "gen: %s/config.json", dir);
    const qml_json_t * mt = cfg.get("model_type"), * ph = cfg.get("use_pixel_head"), * lc = cfg.get("llm_config"), * vc = cfg.get("vision_config");
    if (!mt || mt->str != "neo_chat" || !lc || !vc)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "gen: %s is not a model with image generation (model_type neo_chat)", dir);
    if (!ph || ph->kind != qml_json_t::BOOL || !ph->b)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "gen: %s: head kind mlp (use_pixel_head false, SenseNova U1) not yet", dir);
    auto num = [](const qml_json_t & o, const char * k, double d) {
        const qml_json_t * v = o.get(k);
        return v && v->kind == qml_json_t::NUM ? v->num : d;
    };
    qml_gen * g = new qml_gen();
    g->device = device;
    g->E = QML_CAST(uint32_t, num(*lc, "hidden_size", 0));
    g->patch = QML_CAST(uint32_t, num(cfg, "patch_size", 0));
    g->merge = QML_CAST(uint32_t, lround(1.0 / num(cfg, "downsample_ratio", 0.5)));
    g->vis = QML_CAST(uint32_t, num(*vc, "hidden_size", 0)), g->rope_vision = QML_CAST(float, num(*vc, "rope_theta_vision", 10000.0));
    g->ns_base = QML_CAST(float, num(cfg, "noise_scale_base_image_seq_len", 64)), g->ns_scale = QML_CAST(float, num(cfg, "noise_scale", 1.0));
    g->ns_max = QML_CAST(float, num(cfg, "noise_scale_max_value", 16.0));
    const qml_json_t * ne = cfg.get("add_noise_scale_embedding"), * nm = cfg.get("noise_scale_mode");
    g->ns_embed = ne && ne->kind == qml_json_t::BOOL && ne->b;
    const uint32_t E = g->E, V = g->vis, s2 = k_shuffle * k_shuffle, block = g->patch * g->merge;
    g->r_out = block / s2;
    std::string why;
    if (!E || !V || !g->patch || !g->merge || E % s2 || block % s2 || (nm && nm->str != "resolution"))
        why = "sizes (hidden_size, patch_size, downsample_ratio, vision hidden_size; noise scale by resolution)";
    std::map<std::string, qml_st_entry_t> ix;
    if (why.empty() && !qml_st_index(dir, ix))
        why = "safetensors index";
    if (why.empty() && (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking) != cudaSuccess))
        why = "device stream";
    const std::string fm = "fm_modules.";
    const struct
    {
        const char * name;
        uint32_t     n, k;
        lin_t *      l;
        bool         on;
    } ws[] = {
        { "vision_model_mot_gen.embeddings.patch_embedding", V, k_rgb * g->patch * g->patch, &g->pe, true },
        { "vision_model_mot_gen.embeddings.dense_embedding", E, V * g->merge * g->merge, &g->de, true },
        { "timestep_embedder.mlp.0", E, k_freq, &g->t0, true },
        { "timestep_embedder.mlp.2", E, E, &g->t2, true },
        { "noise_scale_embedder.mlp.0", E, k_freq, &g->n0, g->ns_embed },
        { "noise_scale_embedder.mlp.2", E, E, &g->n2, g->ns_embed },
        { "fm_head.conv1", 0, E / s2 * 9, &g->h1, true },
    };
    for (const auto & w : ws)
        if (why.empty() && w.on)
            why = load_lin(ix, fm + w.name, w.n, w.k, *w.l);
    if (why.empty() && g->h1.n % s2)
        why = "fm_head.conv1 width";
    if (why.empty())
        why = load_lin(ix, fm + "fm_head.conv2", k_rgb * g->r_out * g->r_out, g->h1.n / s2 * 9, g->h2);
    if (!why.empty())
    {
        qml_gen_destroy(g);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "gen: %s: %s", dir, why.c_str());
    }
    qml_log(QML_LOG_INFO, "gen", "%s: image generation of kind flow_pixel, head conv (patch %u, merge %u, noise scale base %.0f max %.0f)", dir, g->patch,
            g->merge, QML_CAST(double, g->ns_base), QML_CAST(double, g->ns_max));
    *out = g;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_gen_destroy
//  in: g
// out: none
//------------------------------------------------------------
extern "C" void qml_gen_destroy(qml_gen_t * g)
{
    if (!g)
        return;
    for (lin_t * l : { &g->pe, &g->de, &g->t0, &g->t2, &g->n0, &g->n2, &g->h1, &g->h2 })
        free_lin(*l);
    cudaFree(g->buf);
    cudaFreeHost(g->h_rows);
    cudaFreeHost(g->h_hid);
    if (g->st)
        cudaStreamDestroy(g->st);
    delete g;
}

//------------------------------------------------------------
//Func : qml_gen_image
//  in: g; x; cond, n_cond; uncond, n_uncond; slots; p; rgb (out); times (out)
// out: status
//------------------------------------------------------------
extern "C" qml_status_t qml_gen_image(qml_gen_t * g, struct qml_exec * x, const int32_t * cond, uint32_t n_cond, const int32_t * uncond, uint32_t n_uncond,
                                      const uint32_t slots[2], const qml_gen_params_t * p, uint8_t * rgb, qml_gen_times_t * times)
{
    const float cfg = p && p->cfg > 0.0f ? p->cfg : 4.0f;
    const uint32_t B = cfg > 1.0f ? 2 : 1, block = g ? g->patch * g->merge : 0;
    if (!g || !x || !cond || !n_cond || (B == 2 && (!uncond || !n_uncond)) || !slots || !p || !rgb || !p->width || !p->height || p->width % block ||
        p->height % block)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "gen: arguments (width and height multiples of %u, the prompts)", block);
    const float shift = p->shift > 0.0f ? p->shift : 3.0f, t_eps = p->t_eps > 0.0f ? p->t_eps : 0.02f;
    if (cudaSetDevice(g->device) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: device");
    qml_gen_times_t tm{};
    auto t0 = std::chrono::steady_clock::now();
    if (prompt_pass(x, cond, n_cond, uncond, n_uncond, slots, B) != QML_OK)
        return QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO);
    tm.prefix_ms = ms_since(t0);
    call_t c;
    const std::string why = call_alloc(g, p, B, c);
    if (!why.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NO_MEMORY), "gen: %s", why.c_str());
    // the starting noise (scaled by the image's size), the times and the step embeddings
    const std::vector<float> ts = times_of(c.steps, shift);
    const float ns = std::min(sqrtf(QML_CAST(float, c.L) / g->ns_base) * g->ns_scale, g->ns_max);
    {
        std::vector<float> x0(c.n_img);
        if (p->noise)
            std::copy(p->noise, p->noise + c.n_img, x0.begin());
        else
            qml_noise_normal(p->seed, c.n_img, x0.data());
        for (float & v : x0)
            v = qml_bf16_round(ns * qml_bf16_round(v));
        if (cudaMemcpy(c.x, x0.data(), c.n_img * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: noise copy");
    }
    if (!embed_times(g, c, ts.data(), ns / g->ns_max))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: step embeddings");
    // the generation-layer pass of every step: image rows after each branch's prompt, attending it and each other both ways
    std::vector<int32_t> hw(QML_CAST(size_t, c.L) * 2), tk(QML_CAST(size_t, B) * c.L, 0);
    for (uint32_t i = 0; i < c.L; i++)
        hw[2 * i] = QML_CAST(int32_t, i / c.tw), hw[2 * i + 1] = QML_CAST(int32_t, i % c.tw);
    std::vector<qml_batch_seq_t> sq(B);
    std::vector<qml_batch_rows_t> rows(B), hid(B);
    const uint32_t n_pre[2] = { n_cond, n_uncond };
    for (uint32_t b = 0; b < B; b++)
    {
        sq[b] = qml_batch_seq_t{};
        sq[b].slot = QML_CAST(int32_t, slots[b]), sq[b].pos0 = QML_CAST(int32_t, n_pre[b]), sq[b].tok_offset = b * c.L, sq[b].n_tokens = c.L;
        sq[b].is_prefill = 1, sq[b].full_attn = 1, sq[b].gen = 1;
        rows[b] = qml_batch_rows_t{};
        rows[b].row = b * c.L, rows[b].n = c.L, rows[b].data = g->h_rows, rows[b].pos_hw = hw.data();
        hid[b] = qml_batch_rows_t{};
        hid[b].row = b * c.L, hid[b].n = c.L, hid[b].data = g->h_hid + QML_CAST(size_t, b) * c.L * g->E;
    }
    qml_batch_t pb{};
    pb.tokens = tk.data(), pb.seqs = sq.data(), pb.n_tokens = B * c.L, pb.n_seqs = B;
    pb.rows = rows.data(), pb.n_rows = B, pb.hidden = hid.data(), pb.n_hidden = B;
    for (uint32_t s = 0; s < c.steps; s++)
    {
        t0 = std::chrono::steady_clock::now();
        if (!image_rows(g, c, s))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: image rows at step %u", s);
        tm.rows_ms += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        if (qml_exec_forward(x, &pb, nullptr) != QML_OK)
            return QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO);
        tm.pass_ms += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        if (!head_step(g, c, ts[s], ts[s + 1], t_eps, cfg, s == 0 ? c.trace : nullptr))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: head at step %u: %s", s, cudaGetErrorString(cudaGetLastError()));
        if (s == 0 && c.trace && cudaMemcpy(p->trace_v0, c.trace, c.n_img * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: trace");
        tm.head_ms += ms_since(t0);
    }
    rgb_k<<<blocks_of(c.n_img), 256, 0, g->st>>>(c.x, c.H, c.W, c.rgb);
    if (cudaMemcpyAsync(rgb, c.rgb, c.n_img, cudaMemcpyDeviceToHost, g->st) != cudaSuccess || cudaStreamSynchronize(g->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "gen: image copy");
    if (times)
        *times = tm;
    return QML_OK;
}
