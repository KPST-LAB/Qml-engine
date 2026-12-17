// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_vae.cu — Wan2.1 VAE decoder on the engine (qml_gen_vae.h). Tensors are one video's [C][T][H][W] fp32 on
// the device (stream-ordered allocations). A causal convolution takes its cached input frames (at most two) in front of the
// chunk's frames, zero frames for the rest of its time padding (2 for a time kernel 3), and keeps the chunk's last two input
// frames (the cache's last frame in front of a one-frame chunk) for the next chunk, as CausalConv3d with feat_cache. MiniMax-H3's
// video VAE decoder (kind h3, a ViT decoder over tiles and clips): this file's second part.
#include "gen/qml_gen_vae.h"
#include "attention/qml_attention_sdpa.h"
#include "gen/qml_gen_conv.h"
#include "model/hf/qml_st_model.h"
#include "tensor/qml_tensor.h"
#include "common/qml_json.h"
#include "qml/qml_platform.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef QML_HAVE_CUDNN
#include <cudnn.h>
#endif
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

namespace
{
constexpr uint32_t k_z = 16;
constexpr float    k_mean[k_z] = { -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
                                   0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f };
constexpr float    k_std[k_z] = { 2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                                  3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f };

//------------------------------------------------------------
//Type : ten_t — a [c][t][h][w] fp32 tensor on the device (owned: freed with drop)
//------------------------------------------------------------
struct ten_t
{
    float *  p = nullptr;
    uint32_t c = 0, t = 0, h = 0, w = 0;
    uint64_t n() const { return QML_CAST(uint64_t, c) * t * h * w; }
    uint64_t frame() const { return QML_CAST(uint64_t, h) * w; }
};

//------------------------------------------------------------
//Type : conv_t — a convolution's weights [cout][cin][kt][kh][kw] and bias on the device
//------------------------------------------------------------
struct conv_t
{
    float *  w = nullptr, * b = nullptr;
    uint32_t cout = 0, cin = 0, kt = 1, kh = 1, kw = 1;
};

//------------------------------------------------------------
//Type : res_t — a residual block: RMS norm 1 (gamma), conv 1, RMS norm 2, conv 2, the shortcut (1x1x1, or none)
//------------------------------------------------------------
struct res_t
{
    float * g1 = nullptr, * g2 = nullptr;
    conv_t  c1, c2, sc;
    int     k1 = 0, k2 = 0;   // their cache slots
};

//------------------------------------------------------------
//Type : up_t — an up block: three residual blocks, then its resample (mode 0 none, 2 upsample2d, 3 upsample3d with time_conv)
//------------------------------------------------------------
struct up_t
{
    res_t  r[3];
    int    mode = 0;
    conv_t rs, tc;            // resample.1 (2D 3x3), time_conv (3x1x1, 2 dim out)
    int    kt = 0;            // the time_conv's cache slot
};

//------------------------------------------------------------
//Func : rmssilu_k
//per position (t, h, w): x over its channels / max(L2 norm, 1e-12) x sqrt(C) x gamma[c] (F.normalize, RMS_norm), then SiLU
//when silu
//  in: x [C][N]; C; N; g [C]; silu; out [C][N]
// out: none
//------------------------------------------------------------
__global__ void rmssilu_k(const float * x, uint32_t C, uint64_t N, const float * g, int silu, float * out)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float s = 0.f;
        for (uint32_t c = 0; c < C; c++)
        {
            const float v = x[c * N + i];
            s = fmaf(v, v, s);
        }
        const float n = fmaxf(sqrtf(s), 1e-12f), sc = sqrtf(QML_CAST(float, C));
        for (uint32_t c = 0; c < C; c++)
        {
            float y = x[c * N + i] / n * sc * g[c];
            if (silu)
                y = y / (1.f + expf(-y));
            out[c * N + i] = y;
        }
    }
}

//------------------------------------------------------------
//Func : bias_k
//out[c][i] (+)= bias[c] (+ add[c][i])
//  in: out; b; C; N; add (or NULL)
// out: none
//------------------------------------------------------------
__global__ void bias_k(float * out, const float * b, uint32_t C, uint64_t N, const float * add)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < C * N; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        float v = out[i] + b[i / N];
        if (add)
            v += add[i];
        out[i] = v;
    }
}

//------------------------------------------------------------
//Func : scale_k
//z [16][N] x std[c] + mean[c] (z / (1 / std) + mean, the reference's form)
//  in: z; N; sd, mn [16]
// out: none
//------------------------------------------------------------
__global__ void scale_k(float * z, uint64_t N, const float * sd, const float * mn)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < k_z * N; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        z[i] = z[i] / (1.f / sd[i / N]) + mn[i / N];
}

//------------------------------------------------------------
//Func : inter_k
//the time_conv's 2 C channels to 2 T frames: out[c][2 t + s] = x[s C + c][t]
//  in: x [2C][T][F]; C; T; F (frame size); out [C][2T][F]
// out: none
//------------------------------------------------------------
__global__ void inter_k(const float * x, uint32_t C, uint32_t T, uint64_t F, float * out)
{
    const uint64_t n = QML_CAST(uint64_t, C) * 2 * T * F;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t f = i % F, r = i / F;
        const uint32_t t2 = QML_CAST(uint32_t, r % (2 * T)), c = QML_CAST(uint32_t, r / (2 * T));
        out[i] = x[((QML_CAST(uint64_t, (t2 % 2) * C + c)) * T + t2 / 2) * F + f];
    }
}

//------------------------------------------------------------
//Func : up2_k
//nearest 2x in height and width (each pixel to 2 x 2)
//  in: x [C T][H][W]; CT; H; W; out [C T][2H][2W]
// out: none
//------------------------------------------------------------
__global__ void up2_k(const float * x, uint64_t CT, uint32_t H, uint32_t W, float * out)
{
    const uint64_t n = CT * 4 * H * W;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t ox = QML_CAST(uint32_t, i % (2 * W)), oy = QML_CAST(uint32_t, (i / (2 * W)) % (2 * H));
        const uint64_t ct = i / (4ull * H * W);
        out[i] = x[(ct * H + oy / 2) * W + ox / 2];
    }
}

//------------------------------------------------------------
//Func : softmax_k
//block per row: row = softmax(row x scale) in fp32
//  in: s [rows][n]; n; scale
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) softmax_k(float * s, uint32_t n, float scale)
{
    __shared__ float red[8];
    float * r = s + QML_CAST(uint64_t, blockIdx.x) * n;
    float mx = -INFINITY;
    for (uint32_t j = threadIdx.x; j < n; j += 256)
        mx = fmaxf(mx, r[j] * scale);
    for (int o = 16; o > 0; o >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++)
        mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (uint32_t j = threadIdx.x; j < n; j += 256)
    {
        const float e = expf(r[j] * scale - mx);
        r[j] = e, sum += e;
    }
    for (int o = 16; o > 0; o >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.f;
    for (int i = 0; i < 8; i++)
        sum += red[i];
    for (uint32_t j = threadIdx.x; j < n; j += 256)
        r[j] /= sum;
}

//------------------------------------------------------------
//Func : trans_k
//out[j][c] = x[c][j] (a channel-major frame to rows)
//  in: x [C][N]; C; N; out [N][C]
// out: none
//------------------------------------------------------------
__global__ void trans_k(const float * x, uint32_t C, uint64_t N, float * out)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < C * N; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        out[(i % N) * C + i / N] = x[i];
}

//------------------------------------------------------------
//Func : add_k
//out += a
//  in: out; a; n
// out: none
//------------------------------------------------------------
__global__ void add_k(float * out, const float * a, uint64_t n)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        out[i] += a[i];
}

//------------------------------------------------------------
//Func : clamp_k
//x to -1 .. 1
//  in: x; n
// out: none
//------------------------------------------------------------
__global__ void clamp_k(float * x, uint64_t n)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        x[i] = fminf(1.f, fmaxf(-1.f, x[i]));
}

//------------------------------------------------------------
//Func : fcopy_k
//frames of every channel in one launch: d's frames d0 .. d0 + nt of each channel = s's frames s0 .. s0 + nt (s NULL: zeros);
//each channel's frames contiguous, F values (of V) a frame
//  in: s (or NULL); st — s's frames a channel; s0; d; dt — d's frames a channel; d0; nt; C; F
// out: none
//------------------------------------------------------------
template <typename V>
__global__ void fcopy_k(const V * s, uint32_t st, uint32_t s0, V * d, uint32_t dt, uint32_t d0, uint32_t nt, uint32_t C, uint64_t F)
{
    const uint64_t n = QML_CAST(uint64_t, C) * nt * F;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t f = i % F, r = i / F;
        const uint32_t t = QML_CAST(uint32_t, r % nt), c = QML_CAST(uint32_t, r / nt);
        V v = V{};
        if (s)
            v = s[(QML_CAST(uint64_t, c) * st + s0 + t) * F + f];
        d[(QML_CAST(uint64_t, c) * dt + d0 + t) * F + f] = v;
    }
}

//------------------------------------------------------------
//Func : rows_k
//rows of every (channel, frame): d's rows d0 .. d0 + nr = s's rows s0 .. s0 + nr (s may be another GPU's memory: peer access)
//  in: s [ct][hs][w] (in V); hs; s0; d [ct][hd][w]; hd; d0; nr; ct — channels x frames; w (in V)
// out: none
//------------------------------------------------------------
template <typename V>
__global__ void rows_k(const V * s, uint32_t hs, uint32_t s0, V * d, uint32_t hd, uint32_t d0, uint32_t nr, uint64_t ct, uint32_t w)
{
    const uint64_t n = ct * nr * w;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t x = QML_CAST(uint32_t, i % w), r = QML_CAST(uint32_t, (i / w) % nr);
        const uint64_t k = i / (QML_CAST(uint64_t, w) * nr);
        d[(k * hd + d0 + r) * w + x] = s[(k * hs + s0 + r) * w + x];
    }
}

//------------------------------------------------------------
//Type : vae_pair — two decoders (two GPUs) on the halves of the height: the meeting point of their exchanges
//------------------------------------------------------------
struct vae_pair
{
    std::mutex              mu;
    std::condition_variable cv;
    int                     count = 0;
    uint64_t                gen = 0;
    bool                    failed = false;
    const float *           p[2] = {};                 // each side's tensor of the exchange
    uint32_t                c[2] = {}, t[2] = {}, h[2] = {};
    cudaEvent_t             ready[2] = {}, read[2] = {};
};

//------------------------------------------------------------
//Func : meet
//both sides here (a host barrier)
//  in: q
// out: false when the other side failed
//------------------------------------------------------------
bool meet(vae_pair * q)
{
    std::unique_lock<std::mutex> l(q->mu);
    if (q->failed)
        return false;
    const uint64_t g = q->gen;
    if (++q->count == 2)
    {
        q->count = 0, q->gen++;
        q->cv.notify_all();
        return true;
    }
    q->cv.wait(l, [&] { return q->gen != g || q->failed; });
    return !q->failed;
}

//------------------------------------------------------------
//Func : give_up
//this side failed: the other one leaves its next meet
//  in: q
// out: none
//------------------------------------------------------------
void give_up(vae_pair * q)
{
    std::lock_guard<std::mutex> l(q->mu);
    q->failed = true;
    q->cv.notify_all();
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
} // namespace

struct vae_h3;
struct vae_h3_enc;

//------------------------------------------------------------
//Type : vae_dec — the decoder (qml_gen_vae.h); kind h3 when h3 is set (the rest of the fields are kind wan's)
//------------------------------------------------------------
struct vae_dec
{
    int                     device = 0;
    cudaStream_t            st = nullptr;
    vae_h3 *                h3 = nullptr;
    vae_h3_enc *            h3e = nullptr;        // kind h3: the encoder (vae_encode; its weights read at the first encode)
    std::string             dir;                  // kind h3: the vae folder
    cudnnHandle_t           dnn = nullptr;
    void *                  ws = nullptr;
    size_t                  ws_bytes = 0;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, vconv *> plans;   // per shape (vconv_create)
    conv_t                  post, cin, cout;      // post_quant_conv (1x1x1), conv_in, conv_out
    res_t                   mid[2];
    float *                 ag = nullptr;         // mid attention norm gamma
    conv_t                  qkv, proj;            // mid attention 1x1
    up_t                    up[4];
    float *                 gout = nullptr;       // norm_out gamma
    float *                 sd = nullptr, * mn = nullptr;
    std::vector<ten_t>      cache;                // per causal convolution: its last input frames (t = 0: none yet)
    std::vector<int>        rep;                  // per up block with time_conv: 1 once its first chunk passed (feat_cache 'Rep')
    qml_tensor_gemm_plan_t * ps = nullptr, * po = nullptr;   // attention fp32 GEMMs: scores, output
    uint32_t                plan_n = 0;
    int                     n_cache = 0;
    vae_pair *              pair = nullptr;       // vae_decode_split: the two halves' meeting point (NULL: the whole height here)
    int                     half = 0;             // 0: the upper rows, 1: the lower
    cudaEvent_t             ev_ready = nullptr, ev_read = nullptr;
};

namespace
{
//------------------------------------------------------------
//Func : alloc
//  in: v; c, t, h, w; x (out)
// out: true when allocated
//------------------------------------------------------------
bool alloc(vae_dec * v, uint32_t c, uint32_t t, uint32_t h, uint32_t w, ten_t & x)
{
    x.c = c, x.t = t, x.h = h, x.w = w;
    return cudaMallocAsync(&x.p, std::max<uint64_t>(x.n(), 1) * 4, v->st) == cudaSuccess;
}

//------------------------------------------------------------
//Func : drop
//  in: v; x
// out: none
//------------------------------------------------------------
void drop(vae_dec * v, ten_t & x)
{
    if (x.p)
        cudaFreeAsync(x.p, v->st);
    x = ten_t{};   // a dropped cache holds no frames
}

//------------------------------------------------------------
//Func : fcopy
//fcopy_k on the stream (float4 when a frame's values are a multiple of 4)
//  in: v; s (or NULL); st; s0; d; dt; d0; nt; C; F — values a frame
// out: none
//------------------------------------------------------------
void fcopy(vae_dec * v, const float * s, uint32_t st, uint32_t s0, float * d, uint32_t dt, uint32_t d0, uint32_t nt, uint32_t C, uint64_t F)
{
    if (!nt || !C)
        return;
    if (F % 4 == 0)
        fcopy_k<float4><<<grid_of(QML_CAST(uint64_t, C) * nt * F / 4), 256, 0, v->st>>>(QML_PTR_CAST(const float4 *, QML_PTR_CAST(const void *, s)), st, s0,
                                                                                     QML_PTR_CAST(float4 *, QML_PTR_CAST(void *, d)), dt, d0, nt,
                                                                                     C, F / 4);
    else
        fcopy_k<float><<<grid_of(QML_CAST(uint64_t, C) * nt * F), 256, 0, v->st>>>(s, st, s0, d, dt, d0, nt, C, F);
}

//------------------------------------------------------------
//Func : rows
//rows_k on the stream (float4 when w is a multiple of 4)
//  in: v; s; hs; s0; d; hd; d0; nr; ct; w
// out: none
//------------------------------------------------------------
void rows(vae_dec * v, const float * s, uint32_t hs, uint32_t s0, float * d, uint32_t hd, uint32_t d0, uint32_t nr, uint64_t ct, uint32_t w)
{
    if (!nr || !ct)
        return;
    if (w % 4 == 0)
        rows_k<float4><<<grid_of(ct * nr * w / 4), 256, 0, v->st>>>(QML_PTR_CAST(const float4 *, QML_PTR_CAST(const void *, s)), hs, s0,
                                                                      QML_PTR_CAST(float4 *, QML_PTR_CAST(void *, d)), hd, d0, nr, ct, w / 4);
    else
        rows_k<float><<<grid_of(ct * nr * w), 256, 0, v->st>>>(s, hs, s0, d, hd, d0, nr, ct, w);
}

//------------------------------------------------------------
//Func : exchange
//a split decoder's exchange of x with the other half: both sides' x complete (events), then out made from this side's x and
//rows of the other's (read from its device), then both sides past their reads before either goes on (x may be freed after)
//  in: v; x; halo — 1: out = x with the other half's boundary row added (below the upper half, above the lower: [c][t][h + 1][w]);
//      0: out = the whole height [c][t][2 h][w] (the upper half's rows first); out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string exchange(vae_dec * v, const ten_t & x, int halo, ten_t & out)
{
    vae_pair * q = v->pair;
    const int me = v->half, o = 1 - me;
    const uint32_t ume = QML_CAST(uint32_t, me), uo = QML_CAST(uint32_t, o);
    cudaEventRecord(v->ev_ready, v->st);
    q->p[me] = x.p, q->c[me] = x.c, q->t[me] = x.t, q->h[me] = x.h, q->ready[me] = v->ev_ready, q->read[me] = v->ev_read;
    if (!meet(q))
        return "the other GPU's decoder failed";
    std::string why;
    if (q->c[o] != x.c || q->t[o] != x.t || q->h[o] != x.h)
        why = "the two halves' shapes";
    if (why.empty() && !alloc(v, x.c, x.t, halo ? x.h + 1 : 2 * x.h, x.w, out))
        why = "device memory (exchange)";
    if (why.empty())
    {
        const uint64_t ct = QML_CAST(uint64_t, x.c) * x.t;
        cudaStreamWaitEvent(v->st, q->ready[o], 0);
        if (halo)
        {
            rows(v, x.p, x.h, 0, out.p, x.h + 1, me == 0 ? 0 : 1, x.h, ct, x.w);
            rows(v, q->p[o], x.h, me == 0 ? 0 : x.h - 1, out.p, x.h + 1, me == 0 ? x.h : 0, 1, ct, x.w);
        }
        else
        {
            rows(v, x.p, x.h, 0, out.p, 2 * x.h, ume * x.h, x.h, ct, x.w);
            rows(v, q->p[o], x.h, 0, out.p, 2 * x.h, uo * x.h, x.h, ct, x.w);
        }
    }
    cudaEventRecord(v->ev_read, v->st);
    if (!meet(q))
        return why.empty() ? "the other GPU's decoder failed" : why;
    cudaStreamWaitEvent(v->st, q->read[o], 0);
    return why;
}

//------------------------------------------------------------
//Func : run_conv
//out = conv(x) + bias: cuDNN graph convolution NCDHW fp32 (qml_gen_conv: TF32 allowed, as the reference; one plan per shape),
//padding (0, kh / 2, kw / 2): the time padding is the caller's (the frames it put in front)
//  in: v; c; x [cin][t][h][w]; out (out) — [cout][t - kt + 1][h][w], allocated here; add — added after the bias (or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string run_conv(vae_dec * v, const conv_t & c, const ten_t & x, ten_t & out, const float * add)
{
    if (x.c != c.cin || x.t < c.kt)
        return "convolution shape";
    const uint32_t to = x.t - c.kt + 1;
    // a split decoder: a 3-high kernel reads one row of the other half (added to the input, padding only on the image's edge)
    ten_t in;
    const ten_t * src = &x;
    uint32_t pt = c.kh / 2, pb = c.kh / 2;
    std::string why;
    if (v->pair && c.kh == 3)
    {
        why = exchange(v, x, 1, in);
        src = &in, pt = v->half == 0 ? 1 : 0, pb = v->half == 0 ? 0 : 1;
    }
    if (!why.empty())
        return why;
    if (!alloc(v, c.cout, to, x.h, x.w, out))
    {
        drop(v, in);
        return "device memory (convolution output)";
    }
    const auto key = std::make_tuple(c.cout, c.cin, c.kt, c.kh, src->t, src->h, src->w, c.kw, pt, pb);
    auto it = v->plans.find(key);
    vconv * pc = it == v->plans.end() ? nullptr : it->second;
    if (!pc)
    {
        int64_t wb = 0;
        why = vconv_create(v->dnn, c.cout, c.cin, c.kt, c.kh, c.kw, src->t, src->h, src->w, pt, pb, &pc, &wb);
        if (why.empty())
            v->plans[key] = pc;
        if (why.empty() && QML_CAST(size_t, wb) > v->ws_bytes)
        {
            cudaFreeAsync(v->ws, v->st);
            v->ws = nullptr, v->ws_bytes = 0;
            if (cudaMallocAsync(&v->ws, QML_CAST(size_t, wb), v->st) != cudaSuccess)
                why = "cuDNN workspace (device memory)";
            else
                v->ws_bytes = QML_CAST(size_t, wb);
        }
    }
    if (why.empty())
        why = vconv_run(pc, v->dnn, src->p, c.w, out.p, v->ws);
    drop(v, in);
    if (why.empty())
        bias_k<<<grid_of(out.n()), 256, 0, v->st>>>(out.p, c.b, c.cout, out.n() / c.cout, add);
    return why;
}

//------------------------------------------------------------
//Func : cat_frames
//out = [zero frames | a's frames | b's frames] along time (each channel's frames contiguous): the reference puts the cache in
//front of the chunk, then pads the front with zeros (F.pad)
//  in: v; zeros; a (may be empty: t 0); b; out (out)
// out: true when made
//------------------------------------------------------------
bool cat_frames(vae_dec * v, uint32_t zeros, const ten_t & a, const ten_t & b, ten_t & out)
{
    if (!alloc(v, b.c, zeros + a.t + b.t, b.h, b.w, out))
        return false;
    fcopy(v, nullptr, 0, 0, out.p, out.t, 0, zeros, b.c, b.frame());
    fcopy(v, a.p, a.t, 0, out.p, out.t, zeros, a.t, b.c, b.frame());
    fcopy(v, b.p, b.t, 0, out.p, out.t, zeros + a.t, b.t, b.c, b.frame());
    return cudaGetLastError() == cudaSuccess;
}

//------------------------------------------------------------
//Func : causal
//a causal convolution with its cache slot k: input = [zero frames (2 - cached, time kernel 3) | cache frames | x]; the new
//cache = x's last two frames (a one-frame x: the old cache's last frame and x)
//  in: v; c; k; x; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string causal(vae_dec * v, const conv_t & c, int k, const ten_t & x, ten_t & out)
{
    ten_t & ca = v->cache[QML_CAST(size_t, k)];
    ten_t in;
    const uint32_t zeros = c.kt == 3 ? 2 - std::min<uint32_t>(ca.t, 2) : 0;
    const ten_t none;
    if (!cat_frames(v, zeros, c.kt == 3 ? ca : none, x, in))
        return std::string("causal input [") + std::to_string(x.c) + "][" + std::to_string(ca.t + zeros + x.t) + "][" + std::to_string(x.h) + "][" +
               std::to_string(x.w) + "]: " + cudaGetErrorString(cudaGetLastError());
    std::string why = run_conv(v, c, in, out, nullptr);
    drop(v, in);
    // new cache: the last two frames of [old cache's last frame | x]
    ten_t nc;
    const uint32_t keep = std::min<uint32_t>(2, x.t + (ca.t ? 1 : 0)), from_old = keep > x.t ? 1 : 0;
    if (why.empty() && !alloc(v, x.c, keep, x.h, x.w, nc))
        why = "device memory (cache)";
    if (why.empty())
    {
        if (from_old)
            fcopy(v, ca.p, ca.t, ca.t - 1, nc.p, keep, 0, 1, x.c, x.frame());
        fcopy(v, x.p, x.t, x.t - (keep - from_old), nc.p, keep, from_old, keep - from_old, x.c, x.frame());
    }
    if (why.empty())
    {
        drop(v, ca);
        ca = nc;
    }
    return why;
}

//------------------------------------------------------------
//Func : res_block
//x -> shortcut(x) + conv2(silu(norm2(conv1(silu(norm1(x)))))) with the two causal caches
//  in: v; r; x; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string res_block(vae_dec * v, const res_t & r, const ten_t & x, ten_t & out)
{
    ten_t h, a, b;
    std::string why;
    if (r.sc.w)
        why = run_conv(v, r.sc, x, h, nullptr);
    if (why.empty() && !alloc(v, x.c, x.t, x.h, x.w, a))
        why = "device memory";
    if (why.empty())
    {
        rmssilu_k<<<grid_of(x.n() / x.c), 256, 0, v->st>>>(x.p, x.c, x.n() / x.c, r.g1, 1, a.p);
        why = causal(v, r.c1, r.k1, a, b);
    }
    drop(v, a);
    if (why.empty() && !alloc(v, b.c, b.t, b.h, b.w, a))
        why = "device memory";
    if (why.empty())
    {
        rmssilu_k<<<grid_of(b.n() / b.c), 256, 0, v->st>>>(b.p, b.c, b.n() / b.c, r.g2, 1, a.p);
        why = causal(v, r.c2, r.k2, a, out);
    }
    drop(v, a), drop(v, b);
    if (why.empty())
        add_k<<<grid_of(out.n()), 256, 0, v->st>>>(out.p, r.sc.w ? h.p : x.p, out.n());
    drop(v, h);
    return why;
}

//------------------------------------------------------------
//Func : attn_frames
//the middle attention per frame: RMS norm (images), 1x1 QKV, single-head softmax(q k^T / sqrt(C)) v in fp32 (no TF32), 1x1
//proj, plus the input
//  in: v; x [C][T][H][W]; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string attn_frames(vae_dec * v, const ten_t & x, ten_t & out)
{
    const uint32_t C = x.c;
    const uint64_t N = x.frame();
    std::string why;
    if (!alloc(v, x.c, x.t, x.h, x.w, out))
        return "device memory";
    if (!v->ps || v->plan_n != N)
    {
        qml_tensor_gemm_plan_destroy(v->ps), qml_tensor_gemm_plan_destroy(v->po);
        v->ps = v->po = nullptr;
        if (qml_tensor_gemm_plan_create_f32(QML_CAST(uint32_t, N), C, QML_CAST(uint32_t, N), 0, &v->ps) != QML_TENSOR_OK ||
            qml_tensor_gemm_plan_create_f32(C, QML_CAST(uint32_t, N), QML_CAST(uint32_t, N), 0, &v->po) != QML_TENSOR_OK)
            return "attention GEMM plans";
        v->plan_n = QML_CAST(uint32_t, N);
    }
    for (uint32_t t = 0; t < x.t && why.empty(); t++)
    {
        // one frame [C][1][H][W]: gather it, norm, QKV
        ten_t f, fn, qkv, qt, kt, sc, o, ot, pr;
        if (!alloc(v, C, 1, x.h, x.w, f) || !alloc(v, C, 1, x.h, x.w, fn))
            return "device memory";
        fcopy(v, x.p, x.t, t, f.p, 1, 0, 1, C, N);
        rmssilu_k<<<grid_of(N), 256, 0, v->st>>>(f.p, C, N, v->ag, 0, fn.p);
        why = run_conv(v, v->qkv, fn, qkv, nullptr);   // [3C][1][H][W]
        if (why.empty() && (!alloc(v, C, 1, x.h, x.w, qt) || !alloc(v, C, 1, x.h, x.w, kt) || !alloc(v, 1, 1, QML_CAST(uint32_t, N), QML_CAST(uint32_t, N), sc) ||
                            !alloc(v, C, 1, x.h, x.w, ot)))
            why = "device memory";
        if (why.empty())
        {
            trans_k<<<grid_of(C * N), 256, 0, v->st>>>(qkv.p, C, N, qt.p);           // q rows [N][C]
            trans_k<<<grid_of(C * N), 256, 0, v->st>>>(qkv.p + C * N, C, N, kt.p);   // k rows [N][C]
            // scores [N][N] = q k^T; softmax with 1 / sqrt(C); out rows [N][C] = P v (v as [C][N] = the weight's rows)
            if (qml_tensor_gemm_run(v->ps, qt.p, C, kt.p, sc.p, N, QML_CAST(uint32_t, N), v->st) != QML_TENSOR_OK)
                why = "attention scores";
            softmax_k<<<QML_CAST(uint32_t, N), 256, 0, v->st>>>(sc.p, QML_CAST(uint32_t, N), 1.f / std::sqrt(QML_CAST(float, C)));
            if (why.empty() && qml_tensor_gemm_run(v->po, sc.p, N, qkv.p + 2ull * C * N, ot.p, C, QML_CAST(uint32_t, N), v->st) != QML_TENSOR_OK)
                why = "attention output";
        }
        if (why.empty() && !alloc(v, C, 1, x.h, x.w, o))
            why = "device memory";
        if (why.empty())
        {
            trans_k<<<grid_of(C * N), 256, 0, v->st>>>(ot.p, QML_CAST(uint32_t, N), C, o.p);   // rows [N][C] back to [C][N]
            why = run_conv(v, v->proj, o, pr, nullptr);
        }
        if (why.empty())
        {
            add_k<<<grid_of(C * N), 256, 0, v->st>>>(pr.p, f.p, C * N);
            fcopy(v, pr.p, 1, 0, out.p, x.t, t, 1, C, N);
        }
        for (ten_t * p : { &f, &fn, &qkv, &qt, &kt, &sc, &o, &ot, &pr })
            drop(v, *p);
    }
    return why;
}

//------------------------------------------------------------
//Func : attn_block
//attn_frames; a split decoder gathers the whole height first (the attention spans the frame), computes it all and keeps its rows
//  in: v; x; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string attn_block(vae_dec * v, const ten_t & x, ten_t & out)
{
    if (!v->pair)
        return attn_frames(v, x, out);
    ten_t full, fo;
    std::string why = exchange(v, x, 0, full);
    if (why.empty())
        why = attn_frames(v, full, fo);
    if (why.empty() && !alloc(v, x.c, x.t, x.h, x.w, out))
        why = "device memory";
    if (why.empty())
        rows(v, fo.p, fo.h, QML_CAST(uint32_t, v->half) * x.h, out.p, x.h, 0, x.h, QML_CAST(uint64_t, x.c) * x.t, x.w);
    drop(v, full), drop(v, fo);
    return why;
}

//------------------------------------------------------------
//Func : up_block
//three residual blocks, then the resample: upsample3d — the time_conv (none on the first chunk) and its 2 C channels to 2 T
//frames; then nearest 2x and the 3x3 convolution per frame (upsample2d and upsample3d)
//  in: v; i — block index; x; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string up_block(vae_dec * v, uint32_t i, const ten_t & x, ten_t & out)
{
    const up_t & u = v->up[i];
    ten_t a = x, b;
    std::string why;
    bool own = false;
    for (int j = 0; j < 3 && why.empty(); j++)
    {
        why = res_block(v, u.r[j], a, b);
        if (own)
            drop(v, a);
        a = b, b = ten_t{}, own = true;
    }
    if (!why.empty() || u.mode == 0)
    {
        out = a;
        return why;
    }
    if (u.mode == 3)
    {
        if (!v->rep[i])
            v->rep[i] = 1;                         // the first chunk: no time_conv (feat_cache 'Rep')
        else
        {
            ten_t tc, it;
            why = causal(v, u.tc, u.kt, a, tc);
            if (why.empty() && !alloc(v, a.c, 2 * a.t, a.h, a.w, it))
                why = "device memory";
            if (why.empty())
                inter_k<<<grid_of(it.n()), 256, 0, v->st>>>(tc.p, a.c, a.t, a.frame(), it.p);
            drop(v, tc), drop(v, a);
            a = it;
        }
    }
    ten_t up;
    if (why.empty() && !alloc(v, a.c, a.t, 2 * a.h, 2 * a.w, up))
        why = "device memory";
    if (why.empty())
    {
        up2_k<<<grid_of(up.n()), 256, 0, v->st>>>(a.p, QML_CAST(uint64_t, a.c) * a.t, a.h, a.w, up.p);
        why = run_conv(v, u.rs, up, out, nullptr);
    }
    drop(v, up), drop(v, a);
    return why;
}

//------------------------------------------------------------
//Func : decode_chunk
//the decoder on one latent frame (after the 1x1x1 convolution): conv_in, middle (res, attention, res), the four up blocks,
//norm_out, SiLU, conv_out, each causal convolution with its cache
//  in: v; x [16][1][H][W]; out (out) — [3][1 or 4][8 H][8 W]
// out: empty, or what failed
//------------------------------------------------------------
std::string decode_chunk(vae_dec * v, const ten_t & x, ten_t & out)
{
    ten_t a, b;
    std::string why = causal(v, v->cin, 0, x, a);
    if (why.empty())
        why = res_block(v, v->mid[0], a, b);
    drop(v, a), a = b, b = ten_t{};
    if (why.empty())
        why = attn_block(v, a, b);
    drop(v, a), a = b, b = ten_t{};
    if (why.empty())
        why = res_block(v, v->mid[1], a, b);
    drop(v, a), a = b, b = ten_t{};
    for (uint32_t i = 0; i < 4 && why.empty(); i++)
    {
        why = up_block(v, i, a, b);
        drop(v, a), a = b, b = ten_t{};
    }
    ten_t n;
    if (why.empty() && !alloc(v, a.c, a.t, a.h, a.w, n))
        why = "device memory";
    if (why.empty())
    {
        rmssilu_k<<<grid_of(a.n() / a.c), 256, 0, v->st>>>(a.p, a.c, a.n() / a.c, v->gout, 1, n.p);
        why = causal(v, v->cout, v->n_cache - 1, n, out);
    }
    drop(v, n), drop(v, a);
    return why;
}

//------------------------------------------------------------
//Func : read_f32
//a tensor of n values as fp32: stored fp32, or bf16 (Qwen-Image's VAE, the Wan2.1 layout in bf16) widened
//  in: e; n; dst (out) — n floats
// out: true when the entry holds n values of one of the two types and was read
//------------------------------------------------------------
bool read_f32(const qml_st_entry_t & e, uint64_t n, float * dst)
{
    const bool b16 = e.dtype == "BF16";
    if ((!b16 && e.dtype != "F32") || e.bytes != n * (b16 ? 2ull : 4ull))
        return false;
    std::vector<uint16_t> raw(b16 ? n : 0);
    const int fd = open(e.file.c_str(), O_RDONLY);
    const bool ok = fd >= 0 && pread(fd, b16 ? QML_PTR_CAST(void *, raw.data()) : QML_PTR_CAST(void *, dst), e.bytes, QML_CAST(off_t, e.off)) == QML_CAST(ssize_t, e.bytes);
    if (fd >= 0)
        close(fd);
    for (uint64_t i = 0; ok && b16 && i < n; i++)
    {
        const uint32_t u = QML_CAST(uint32_t, raw[i]) << 16;
        memcpy(dst + i, &u, 4);
    }
    return ok;
}

//------------------------------------------------------------
//Func : load_conv
//a convolution's weight and bias as fp32 from the safetensors file (the shape checked by its size; fp32 or bf16 in the file)
//  in: ix; name — without ".weight"; cout, cin, kt, kh, kw; c (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string load_conv(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, uint32_t cout, uint32_t cin, uint32_t kt, uint32_t kh,
                      uint32_t kw, conv_t & c)
{
    auto w = ix.find(name + ".weight"), b = ix.find(name + ".bias");
    const uint64_t nw = QML_CAST(uint64_t, cout) * cin * kt * kh * kw;
    std::vector<float> hw(nw), hb(cout);
    if (w == ix.end() || b == ix.end())
        return name + " (missing)";
    if (!read_f32(w->second, nw, hw.data()) || !read_f32(b->second, cout, hb.data()))
        return name + " ([" + std::to_string(cout) + "][" + std::to_string(cin) + "][" + std::to_string(kt) + "][" + std::to_string(kh) + "][" +
               std::to_string(kw) + "])";
    c.cout = cout, c.cin = cin, c.kt = kt, c.kh = kh, c.kw = kw;
    if (cudaMalloc(&c.w, nw * 4) != cudaSuccess || cudaMalloc(&c.b, cout * 4ull) != cudaSuccess || cudaMemcpy(c.w, hw.data(), nw * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(c.b, hb.data(), cout * 4ull, cudaMemcpyHostToDevice) != cudaSuccess)
        return name + " (device memory)";
    return "";
}

//------------------------------------------------------------
//Func : load_gamma
//an RMS norm's gamma as fp32 ([n] in any broadcast shape; fp32 or bf16 in the file)
//  in: ix; name; n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string load_gamma(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, uint32_t n, float ** out)
{
    auto g = ix.find(name);
    std::vector<float> h(n);
    if (g == ix.end())
        return name;
    const bool ok = read_f32(g->second, n, h.data());
    if (!ok || cudaMalloc(out, n * 4ull) != cudaSuccess || cudaMemcpy(*out, h.data(), n * 4ull, cudaMemcpyHostToDevice) != cudaSuccess)
        return name + " (read / device memory)";
    return "";
}

//------------------------------------------------------------
//Func : free_conv
//  in: c
// out: none
//------------------------------------------------------------
void free_conv(conv_t & c)
{
    cudaFree(c.w);
    cudaFree(c.b);
    c = conv_t{};
}
//------------------------------------------------------------
// kind h3 — MiniMax-H3's video VAE decoder (AutoencoderKLMiniMaxH3): post_quant_conv (1x1x1), then a ViT of 36 layers (width
// 2048, 32 heads of 64, SwiGLU 8192; every latent voxel a token, 4 register tokens and one zero token after them; a 3-axis
// rotary embedding on 48 of a head's 64 channels) whose output token is a 4 x 16 x 16 pixel block. As _decode with the release's
// tiling: clips of 7 latent frames (5 + 2 overlapping, the last latent frame repeated to fill), tiles of 16 x 16 latents (256
// pixels) at least 4 latents (64 pixels) apart, the tiles' and the clips' overlaps blended in bf16. dtypes as the pipeline in
// bf16 (_keep_in_fp32_modules): the residual, the block norms, the scales and norm_out fp32; the linears, post_quant_conv,
// proj_in and the register tokens bf16; Q / K RMS norms in fp32. The 36 layers' bf16 weights stay in a pinned host image and
// go to the GPU through two layer buffers (the next layer's copy beside this one's kernels); as many tiles of a clip in one pass
// (SDPA batch) as the GPU's free memory takes, the buffers only during a decode (the DiT keeps the GPU between the steps).
//------------------------------------------------------------
constexpr uint32_t kh_z = 24, kh_dim = 2048, kh_heads = 32, kh_hd = 64, kh_ff = 8192, kh_layers = 36, kh_reg = 4, kh_pt = 4, kh_ps = 16;
constexpr uint32_t kh_out = 3 * kh_pt * kh_ps * kh_ps;          // 3072 values a token
constexpr uint32_t kh_rot = 48;                                  // rotated channels of a head: (t, h, w) x 8 frequencies, twice
constexpr uint32_t kh_clip = 7, kh_chunk = 5, kh_drop = 3, kh_pre = 3, kh_clip_len = 17;   // latents of a clip, of a chunk; dropped
                                                                                 // tokens; pre-padding frames; encoder clip frames
constexpr uint32_t kh_main = kh_chunk * kh_pt - kh_pre, kh_ov = kh_clip * kh_pt - kh_chunk * kh_pt - kh_pre;   // 17 frames a clip, 5 overlapping
constexpr uint32_t kh_tile = 256, kh_ovl = 64;                   // pixels: tile side, least overlap
constexpr uint32_t kh_nt = 256;
constexpr float    kh_eps = 1e-5f;
constexpr float    kh_inv[8] = { 1.0f, 0.5623413324356079f, 0.3162277638912201f, 0.17782793939113617f, 0.10000000149011612f,
                                 0.05623412877321243f, 0.03162277862429619f, 0.017782794311642647f };   // 1 / 100^(k / 8), as the reference's fp32
constexpr float    kh_pmean[3] = { 0.485f, 0.456f, 0.406f }, kh_pstd[3] = { 0.229f, 0.224f, 0.225f };
// one layer's device image: Q | K | V [6144][2048], O [2048][2048], ff1 [16384][2048] (value | gate), ff2 [2048][8192] (bf16); the
// biases (bf16 values), norm 1, norm 2, scale 1, scale 2 (fp32)
constexpr size_t kh_wo = 2ull * 3 * kh_dim * kh_dim, kh_w1 = kh_wo + 2ull * kh_dim * kh_dim, kh_w2 = kh_w1 + 2ull * 2 * kh_ff * kh_dim,
                 kh_bqkv = kh_w2 + 2ull * kh_dim * kh_ff, kh_bo = kh_bqkv + 4ull * 3 * kh_dim, kh_b1 = kh_bo + 4ull * kh_dim,
                 kh_b2 = kh_b1 + 4ull * 2 * kh_ff, kh_n1 = kh_b2 + 4ull * kh_dim, kh_n2 = kh_n1 + 4ull * kh_dim, kh_s1 = kh_n2 + 4ull * kh_dim,
                 kh_s2 = kh_s1 + 4ull * kh_dim, kh_layer = kh_s2 + 4ull * kh_dim;

//------------------------------------------------------------
//Func : hb
//  in: v
// out: v rounded to bf16
//------------------------------------------------------------
__host__ __device__ __forceinline__ float hb(float v)
{
    return __bfloat162float(__float2bfloat16_rn(v));
}

//------------------------------------------------------------
//Func : h3_mad
//fp32(fp32(a b) + c) on the host: the product and the sum rounded apart (no fused multiply-add), as two fp32 tensor ops
//  in: a, b, c
// out: the value
//------------------------------------------------------------
inline float h3_mad(float a, float b, float c)
{
    const float m = QML_CAST(float, QML_CAST(double, a) * QML_CAST(double, b));
    return QML_CAST(float, QML_CAST(double, m) + QML_CAST(double, c));
}

//------------------------------------------------------------
//Func : h3_sum
//the sum of v over a block of kh_nt threads, the same value to every thread
//  in: v; sh — kh_nt / 32 floats of shared memory
// out: the sum
//------------------------------------------------------------
__device__ __forceinline__ float h3_sum(float v, float * sh)
{
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (uint32_t i = 0; i < kh_nt / 32; i++)
        s += sh[i];
    return s;
}

//------------------------------------------------------------
//Func : h3_rms_k
//xn = bf16(x rsqrt(mean(x^2) + eps) x w) per row of 2048 (nn.RMSNorm on fp32 rows, then to bf16)
//  in: x [rows][2048] fp32; w; xn [rows][2048]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(kh_nt) h3_rms_k(const float * x, const float * w, __nv_bfloat16 * xn)
{
    __shared__ float sh[kh_nt / 32];
    constexpr uint32_t per = kh_dim / kh_nt;
    const uint64_t r = blockIdx.x;
    float v[per], s = 0.f;
    for (uint32_t i = 0; i < per; i++)
        v[i] = x[r * kh_dim + threadIdx.x + i * kh_nt], s += v[i] * v[i];
    const float rs = rsqrtf(h3_sum(s, sh) / kh_dim + kh_eps);
    for (uint32_t i = 0; i < per; i++)
    {
        const uint32_t d = threadIdx.x + i * kh_nt;
        xn[r * kh_dim + d] = __float2bfloat16_rn((v[i] * rs) * w[d]);
    }
}

//------------------------------------------------------------
//Func : h3_heads_k
//per row and head (block (row, 96): Q heads, K heads, V heads; 64 threads): the linear's bf16 output (sum + bias); Q and K: the
//head's RMS norm in fp32 (no weight) to bf16, the rotary embedding of the first 48 channels in bf16 ops; to f16 rows
//  in: acc [rows][6144]; b [6144]; cs [tokens][2][48] (cos, sin as bf16 values); tok — rows a tile; q, k, v [rows][2048] (out)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(kh_hd) h3_heads_k(const float * acc, const float * b, const float * cs, uint32_t tok, __half * q, __half * k, __half * v)
{
    __shared__ float y[kh_hd], red[2];
    const uint64_t r = blockIdx.x;
    const uint32_t h = blockIdx.y, c = threadIdx.x, col = h * kh_hd + c;
    const float x = hb(acc[r * 3 * kh_dim + col] + b[col]);
    const uint32_t part = h / kh_heads, hh = h % kh_heads;
    __half * dst = (part == 0 ? q : part == 1 ? k : v) + r * kh_dim + hh * kh_hd + c;
    if (part == 2)
    {
        *dst = __float2half_rn(x);
        return;
    }
    float s = x * x;
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((c & 31) == 0)
        red[c >> 5] = s;
    __syncthreads();
    y[c] = hb(x * rsqrtf((red[0] + red[1]) / kh_hd + kh_eps));
    __syncthreads();
    float o = y[c];
    if (c < kh_rot)
    {
        const uint64_t t = r % tok;
        const float rh = c < kh_rot / 2 ? -y[c + kh_rot / 2] : y[c - kh_rot / 2];
        o = hb(hb(y[c] * cs[(2 * t) * kh_rot + c]) + hb(rh * cs[(2 * t + 1) * kh_rot + c]));
    }
    *dst = __float2half_rn(o);
}

//------------------------------------------------------------
//Func : h3_bf_k
//x = bf16(f16 x) (the attention's output as the reference's bf16)
//  in: a [n] f16; n; x [n] (out)
// out: none
//------------------------------------------------------------
__global__ void h3_bf_k(const __half * a, uint64_t n, __nv_bfloat16 * x)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        x[i] = __float2bfloat16_rn(__half2float(a[i]));
}

//------------------------------------------------------------
//Func : h3_resid_k
//x = x + bf16(sum + bias) x scale (fp32 product, fp32 add: the block's residual adds)
//  in: x [rows][2048]; acc [rows][2048]; b; s; n — rows x 2048
// out: none
//------------------------------------------------------------
__global__ void h3_resid_k(float * x, const float * acc, const float * b, const float * s, uint64_t n)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t d = QML_CAST(uint32_t, i % kh_dim);
        x[i] = __fadd_rn(x[i], __fmul_rn(hb(acc[i] + b[d]), s[d]));
    }
}

//------------------------------------------------------------
//Func : h3_swiglu_k
//h = bf16(value x bf16(silu(gate))) with value, gate the bf16 outputs of ff1 (sum + bias; value the first 8192 columns)
//  in: acc [rows][16384]; b [16384]; rows; h [rows][8192]
// out: none
//------------------------------------------------------------
__global__ void h3_swiglu_k(const float * acc, const float * b, uint64_t rows, __nv_bfloat16 * h)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * kh_ff; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / kh_ff, c = i % kh_ff;
        const float v = hb(acc[r * 2 * kh_ff + c] + b[c]), g = hb(acc[r * 2 * kh_ff + kh_ff + c] + b[kh_ff + c]);
        h[i] = __float2bfloat16_rn(v * hb(g / (1.f + expf(-g))));
    }
}

//------------------------------------------------------------
//Func : h3_ln_k
//xn = bf16(LayerNorm(x) x w + b) per row of 2048 (norm_out in fp32, then to bf16)
//  in: x; w, b; xn (out)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(kh_nt) h3_ln_k(const float * x, const float * w, const float * b, __nv_bfloat16 * xn)
{
    __shared__ float sh[kh_nt / 32];
    constexpr uint32_t per = kh_dim / kh_nt;
    const uint64_t r = blockIdx.x;
    float v[per], s = 0.f;
    for (uint32_t i = 0; i < per; i++)
        v[i] = x[r * kh_dim + threadIdx.x + i * kh_nt], s += v[i];
    const float mean = h3_sum(s, sh) / kh_dim;
    float q = 0.f;
    for (uint32_t i = 0; i < per; i++)
        q += (v[i] - mean) * (v[i] - mean);
    const float rs = rsqrtf(h3_sum(q, sh) / kh_dim + kh_eps);
    for (uint32_t i = 0; i < per; i++)
    {
        const uint32_t d = threadIdx.x + i * kh_nt;
        xn[r * kh_dim + d] = __float2bfloat16_rn((v[i] - mean) * rs * w[d] + b[d]);
    }
}

//------------------------------------------------------------
//Func : h3_in_k
//the first rows of the pass: proj_in of each tile's latent tokens (bf16(z W^T + b), 24 inputs), then the register tokens and a
//zero token (rows tok - 5 .. tok - 1 of each tile)
//  in: z [tiles][np][24] (bf16 values); w [2048][24], b [2048] (bf16 values); reg [4][2048]; np — latent tokens a tile; tok; rows;
//      x [rows][2048] (out)
// out: none
//------------------------------------------------------------
__global__ void h3_in_k(const float * z, const float * w, const float * b, const float * reg, uint32_t np, uint32_t tok, uint64_t rows, float * x)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rows * kh_dim; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = i / kh_dim, t = r % tok, tile = r / tok;
        const uint32_t d = QML_CAST(uint32_t, i % kh_dim);
        float o = 0.f;
        if (t < np)
        {
            const float * zr = z + (tile * np + t) * kh_z;
            float s = 0.f;
            for (uint32_t c = 0; c < kh_z; c++)
                s = fmaf(zr[c], w[d * kh_z + c], s);
            o = hb(s + b[d]);
        }
        else if (t < np + kh_reg)
            o = reg[(t - np) * kh_dim + d];
        x[i] = o;
    }
}

//------------------------------------------------------------
//Func : h3_unpatch_k
//proj_out's bf16 output (sum + bias) of each latent token spread to its 4 x 16 x 16 pixel block: tiles [tiles][3][4 f][16 h][16 w]
//  in: acc [rows][3072]; b; f, h, w — latents a tile; tok — rows a tile; ntile; out [ntile][3][4 f][16 h][16 w] (out)
// out: none
//------------------------------------------------------------
__global__ void h3_unpatch_k(const float * acc, const float * b, uint32_t f, uint32_t h, uint32_t w, uint32_t tok, uint32_t ntile, float * out)
{
    const uint64_t H = QML_CAST(uint64_t, h) * kh_ps, W = QML_CAST(uint64_t, w) * kh_ps, T = QML_CAST(uint64_t, f) * kh_pt, per = 3 * T * H * W;
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < per * ntile; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t tile = i / per, j = i % per;
        const uint64_t c = j / (T * H * W), ft = (j / (H * W)) % T, y = (j / W) % H, x = j % W;
        const uint64_t p = ((ft / kh_pt) * h + y / kh_ps) * w + x / kh_ps;
        const uint64_t ch = ((c * kh_pt + ft % kh_pt) * kh_ps + y % kh_ps) * kh_ps + x % kh_ps;
        out[i] = hb(acc[(tile * tok + p) * kh_out + ch] + b[ch]);
    }
}

//------------------------------------------------------------
//Type : h3_grid_t — the tiles of a clip (AutoencoderKLMiniMaxH3._split_tiles of the height and the width)
//------------------------------------------------------------
struct h3_grid_t
{
    uint32_t ny = 1, nx = 1, ts_y = 0, ts_x = 0;       // tiles down, across; tile height, width (pixels)
    uint32_t ys[32] = {}, xs[32] = {}, oy[32] = {}, ox[32] = {};   // starts; overlap with the next tile
};

//------------------------------------------------------------
//Func : h3_stitch_k
//a clip's frames from its tiles as _stitch_tiles: each pixel of the tile that keeps it, blended (bf16) with the original tile
//above in the first rows of an overlap, then with the original tile on the left in the first columns
//  in: tiles [ny nx][3][T][ts_y][ts_x]; g; T; H, W — the clip; out [3][T][H][W] (out)
// out: none
//------------------------------------------------------------
__global__ void h3_stitch_k(const float * tiles, h3_grid_t g, uint32_t T, uint32_t H, uint32_t W, float * out)
{
    const uint64_t n = 3ull * T * H * W, tsz = QML_CAST(uint64_t, T) * g.ts_y * g.ts_x;
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < n; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint32_t x = QML_CAST(uint32_t, e % W), y = QML_CAST(uint32_t, (e / W) % H);
        const uint64_t ct = e / (QML_CAST(uint64_t, H) * W);      // c T + t
        uint32_t i = 0, j = 0;
        while (i + 1 < g.ny && g.ys[i + 1] <= y)
            i++;
        while (j + 1 < g.nx && g.xs[j + 1] <= x)
            j++;
        const uint32_t ly = y - g.ys[i], lx = x - g.xs[j];
        auto at = [&](uint32_t ti, uint32_t tj, uint32_t yy, uint32_t xx) {
            return tiles[(QML_CAST(uint64_t, ti) * g.nx + tj) * 3 * tsz + ct * g.ts_y * g.ts_x + QML_CAST(uint64_t, yy) * g.ts_x + xx];
        };
        float t = at(i, j, ly, lx);
        if (i > 0 && ly < g.oy[i - 1])
        {
            const float wb = hb(QML_CAST(float, ly) / QML_CAST(float, g.oy[i - 1])), wa = hb(1.f - wb);
            t = hb(hb(at(i - 1, j, g.ts_y - g.oy[i - 1] + ly, lx) * wa) + hb(t * wb));
        }
        if (j > 0 && lx < g.ox[j - 1])
        {
            const float wb = hb(QML_CAST(float, lx) / QML_CAST(float, g.ox[j - 1])), wa = hb(1.f - wb);
            t = hb(hb(at(i, j - 1, ly, g.ts_x - g.ox[j - 1] + lx) * wa) + hb(t * wb));
        }
        out[e] = t;
    }
}
} // namespace

//------------------------------------------------------------
//Type : vae_h3 — kind h3 of vae_dec
//------------------------------------------------------------
struct vae_h3
{
    uint8_t *             host = nullptr;         // 36 layer images (pinned host)
    float *               pin_w = nullptr, * pin_b = nullptr, * reg = nullptr, * ln_w = nullptr, * ln_b = nullptr, * out_b = nullptr;
    __nv_bfloat16 *       out_w = nullptr;        // proj_out [3072][2048]
    std::vector<float>    pq_w, pq_b;             // post_quant_conv [24][24], [24] (bf16 values; on the host)
    float                 mean[kh_z] = {}, sd[kh_z] = {};
    std::map<std::tuple<uint32_t, uint32_t>, std::pair<uint32_t, qml_tensor_gemm_plan_t *>> plans;   // (n, k) -> (rows, plan)
    std::map<std::tuple<uint32_t, uint32_t>, qml_attention_sdpa_t *> attn;     // (rows a tile, tiles)
    cudaStream_t          cp = nullptr;           // layer copies
    cudaEvent_t           ready[2] = {}, done[2] = {};
    // a decode's device buffers (h3_run makes and frees them)
    uint8_t *             dev[2] = {};            // two layer images
    float *               x = nullptr, * acc = nullptr, * cs = nullptr, * z = nullptr, * tiles = nullptr, * clip = nullptr;
    __nv_bfloat16 *       xn = nullptr, * hh = nullptr;
    __half *              q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;
};

namespace
{
//------------------------------------------------------------
//Func : h3_read
//a tensor's fp32 values from its file
//  in: ix; name; n — values; out (out)
// out: true when read
//------------------------------------------------------------
bool h3_read(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, size_t n, std::vector<float> & out)
{
    auto e = ix.find(name);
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
//Func : h3_bf16
//fp32 values as bf16 (round to nearest even, the pipeline's cast)
//  in: f; n; out (out)
// out: none
//------------------------------------------------------------
void h3_bf16(const float * f, size_t n, __nv_bfloat16 * out)
{
    for (size_t i = 0; i < n; i++)
        out[i] = __float2bfloat16_rn(f[i]);
}

//------------------------------------------------------------
//Func : h3_bfv
//fp32 values rounded to bf16, kept as fp32
//  in: f (in place)
// out: none
//------------------------------------------------------------
void h3_bfv(std::vector<float> & f)
{
    for (float & v : f)
        v = hb(v);
}

//------------------------------------------------------------
//Func : h3_split
//AutoencoderKLMiniMaxH3._split_tiles: starts and overlaps of tiles over length pixels
//  in: length; starts, overlaps (out); size (out) — the tile size
// out: the tile count (0: more than 32)
//------------------------------------------------------------
uint32_t h3_split(uint32_t length, uint32_t * starts, uint32_t * overlaps, uint32_t & size)
{
    if (kh_tile >= length)
    {
        starts[0] = 0, size = length;
        return 1;
    }
    size = kh_tile;
    uint32_t n = (length + kh_tile - 1) / kh_tile;
    while (QML_CAST(int64_t, kh_tile) * n - QML_CAST(int64_t, kh_ovl) * (n - 1) - length < 0)
        n++;
    if (n > 32)
        return 0;
    for (uint32_t i = 0; i + 1 < n; i++)
        overlaps[i] = kh_ovl;
    const uint32_t rem = kh_tile * n - kh_ovl * (n - 1) - length;
    for (uint32_t i = 0; i < rem / kh_ps; i++)
        overlaps[i % (n - 1)] += kh_ps;
    starts[0] = 0;
    for (uint32_t i = 0; i + 1 < n; i++)
        starts[i + 1] = starts[i] + kh_tile - overlaps[i];
    return n;
}

//------------------------------------------------------------
//Func : hgemm
//out[rows][n] (fp32) = x[rows][k] (bf16) W^T on the shape's plan
//  in: h; st; w; n, k; x; rows; out
// out: true when it ran
//------------------------------------------------------------
bool hgemm(vae_h3 * h, cudaStream_t st, const void * w, uint32_t n, uint32_t k, const __nv_bfloat16 * x, uint32_t rows, float * out)
{
    auto & p = h->plans[std::make_tuple(n, k)];
    if (p.second && p.first < rows)
        qml_tensor_gemm_plan_destroy(p.second), p.second = nullptr;
    if (!p.second)
    {
        if (qml_tensor_gemm_plan_create(n, k, rows, 0, &p.second) != QML_TENSOR_OK)
            return false;
        p.first = rows;
    }
    qml_tensor_gemm_plan_by_rows(p.second);
    return qml_tensor_gemm_run(p.second, x, k, w, out, n, rows, st) == QML_TENSOR_OK;

}

//------------------------------------------------------------
//Func : h3_free_bufs
//a decode's device buffers freed
//  in: h
// out: none
//------------------------------------------------------------
void h3_free_bufs(vae_h3 * h)
{
    for (void * p : { QML_PTR_CAST(void *, h->dev[0]), QML_PTR_CAST(void *, h->dev[1]), QML_PTR_CAST(void *, h->x), QML_PTR_CAST(void *, h->acc),
                      QML_PTR_CAST(void *, h->xn), QML_PTR_CAST(void *, h->hh), QML_PTR_CAST(void *, h->q), QML_PTR_CAST(void *, h->k),
                      QML_PTR_CAST(void *, h->v), QML_PTR_CAST(void *, h->o), QML_PTR_CAST(void *, h->cs), QML_PTR_CAST(void *, h->z),
                      QML_PTR_CAST(void *, h->tiles), QML_PTR_CAST(void *, h->clip) })
        cudaFree(p);
    h->dev[0] = h->dev[1] = nullptr, h->x = h->acc = h->cs = h->z = h->tiles = h->clip = nullptr, h->xn = h->hh = nullptr;
    h->q = h->k = h->v = h->o = nullptr;
}

//------------------------------------------------------------
//Func : h3_close
//  in: h (or NULL)
// out: none
//------------------------------------------------------------
void h3_close(vae_h3 * h)
{
    if (!h)
        return;
    h3_free_bufs(h);
    for (auto & p : h->plans)
        qml_tensor_gemm_plan_destroy(p.second.second);
    for (auto & a : h->attn)
        qml_attention_sdpa_destroy(a.second);
    for (void * p : { QML_PTR_CAST(void *, h->pin_w), QML_PTR_CAST(void *, h->pin_b), QML_PTR_CAST(void *, h->reg), QML_PTR_CAST(void *, h->ln_w),
                      QML_PTR_CAST(void *, h->ln_b), QML_PTR_CAST(void *, h->out_b), QML_PTR_CAST(void *, h->out_w) })
        cudaFree(p);
    for (int i = 0; i < 2; i++)
    {
        if (h->ready[i])
            cudaEventDestroy(h->ready[i]);
        if (h->done[i])
            cudaEventDestroy(h->done[i]);
    }
    if (h->cp)
        cudaStreamDestroy(h->cp);
    cudaFreeHost(h->host);
    delete h;
}

//------------------------------------------------------------
//Func : h3_layer
//one decoder layer's image (in the pinned host image) from the release's fp32 tensors
//  in: ix; l; img (out) — kh_layer bytes
// out: empty, or the tensor that failed
//------------------------------------------------------------
std::string h3_layer(const std::map<std::string, qml_st_entry_t> & ix, uint32_t l, uint8_t * img)
{
    const std::string p = "decoder.transformer_blocks." + std::to_string(l) + ".";
    std::vector<float> f;
    const struct
    {
        const char * name;
        size_t       off, n;
        int          bf;       // 1: bf16 weights, 2: bf16 values kept fp32 (biases), 0: fp32
    } ts[] = {
        { "attn.to_q.weight", 0, 1ull * kh_dim * kh_dim, 1 }, { "attn.to_k.weight", 2ull * kh_dim * kh_dim, 1ull * kh_dim * kh_dim, 1 },
        { "attn.to_v.weight", 4ull * kh_dim * kh_dim, 1ull * kh_dim * kh_dim, 1 }, { "attn.to_out.0.weight", kh_wo, 1ull * kh_dim * kh_dim, 1 },
        { "ff.net.0.proj.weight", kh_w1, 2ull * kh_ff * kh_dim, 1 }, { "ff.net.2.weight", kh_w2, 1ull * kh_dim * kh_ff, 1 },
        { "attn.to_q.bias", kh_bqkv, kh_dim, 2 }, { "attn.to_k.bias", kh_bqkv + 4ull * kh_dim, kh_dim, 2 },
        { "attn.to_v.bias", kh_bqkv + 8ull * kh_dim, kh_dim, 2 }, { "attn.to_out.0.bias", kh_bo, kh_dim, 2 },
        { "ff.net.0.proj.bias", kh_b1, 2ull * kh_ff, 2 }, { "ff.net.2.bias", kh_b2, kh_dim, 2 },
        { "norm1.weight", kh_n1, kh_dim, 0 }, { "norm2.weight", kh_n2, kh_dim, 0 }, { "scale1", kh_s1, kh_dim, 0 }, { "scale2", kh_s2, kh_dim, 0 },
    };
    for (const auto & t : ts)
    {
        if (!h3_read(ix, p + t.name, t.n, f))
            return p + t.name;
        if (t.bf == 1)
            h3_bf16(f.data(), t.n, static_cast<__nv_bfloat16 *>(static_cast<void *>(img + t.off)));
        else
        {
            if (t.bf == 2)
                h3_bfv(f);
            memcpy(img + t.off, f.data(), t.n * 4);
        }
    }
    return "";
}

//------------------------------------------------------------
//Func : h3_open
//  in: dir — the vae folder (config.json, safetensors fp32); out (out) (the device current)
// out: empty, or what failed
//------------------------------------------------------------
std::string h3_open(const std::string & dir, vae_h3 ** out)
{
    *out = nullptr;
    std::ifstream cf(dir + "/config.json");
    const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(cfg.data(), cfg.size(), &j, &err))
        return dir + "/config.json: " + err;
    const qml_json_t * jm = j.get("latents_mean"), * js = j.get("latents_std");
    if (!jm || !js || jm->arr.size() != kh_z || js->arr.size() != kh_z)
        return "config.json: latents_mean / latents_std of 24";
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    vae_h3 * h = new vae_h3();
    for (uint32_t c = 0; c < kh_z; c++)
        h->mean[c] = QML_CAST(float, jm->arr[c].num), h->sd[c] = QML_CAST(float, js->arr[c].num);
    std::string why;
    if (cudaHostAlloc(&h->host, kh_layer * kh_layers, cudaHostAllocPortable) != cudaSuccess || cudaStreamCreateWithFlags(&h->cp, cudaStreamNonBlocking) != cudaSuccess)
        why = "pinned host memory (layers) / copy stream";
    for (int i = 0; i < 2 && why.empty(); i++)
        if (cudaEventCreateWithFlags(&h->ready[i], cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&h->done[i], cudaEventDisableTiming) != cudaSuccess)
            why = "events";
    // the layers, 6 read at a time
    for (uint32_t l0 = 0; l0 < kh_layers && why.empty(); l0 += 6)
    {
        std::vector<std::string> ws(std::min<uint32_t>(6, kh_layers - l0));
        std::vector<std::thread> th;
        for (uint32_t i = 0; i < ws.size(); i++)
            th.emplace_back([&, i]() { ws[i] = h3_layer(ix, l0 + i, h->host + kh_layer * (l0 + i)); });
        for (auto & t : th)
            t.join();
        for (const auto & w : ws)
            if (why.empty() && !w.empty())
                why = w;
    }
    std::vector<float> f;
    auto put = [&](const char * name, size_t n, bool bfv, float ** dst) {
        if (!why.empty())
            return;
        if (!h3_read(ix, name, n, f))
        {
            why = name;
            return;
        }
        if (bfv)
            h3_bfv(f);
        if (cudaMalloc(dst, n * 4) != cudaSuccess || cudaMemcpy(*dst, f.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            why = std::string(name) + ": device";
    };
    put("decoder.proj_in.weight", 1ull * kh_dim * kh_z, true, &h->pin_w);
    put("decoder.proj_in.bias", kh_dim, true, &h->pin_b);
    put("decoder.register_tokens", 1ull * kh_reg * kh_dim, true, &h->reg);
    put("decoder.norm_out.weight", kh_dim, false, &h->ln_w);
    put("decoder.norm_out.bias", kh_dim, false, &h->ln_b);
    put("decoder.proj_out.bias", kh_out, true, &h->out_b);
    if (why.empty())
    {
        std::vector<__nv_bfloat16> w(1ull * kh_out * kh_dim);
        if (!h3_read(ix, "decoder.proj_out.weight", w.size(), f))
            why = "decoder.proj_out.weight";
        else
        {
            h3_bf16(f.data(), w.size(), w.data());
            if (cudaMalloc(&h->out_w, w.size() * 2) != cudaSuccess || cudaMemcpy(h->out_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
                why = "decoder.proj_out.weight: device";
        }
    }
    if (why.empty() && (!h3_read(ix, "post_quant_conv.weight", kh_z * kh_z, h->pq_w) || !h3_read(ix, "post_quant_conv.bias", kh_z, h->pq_b)))
        why = "post_quant_conv";
    h3_bfv(h->pq_w), h3_bfv(h->pq_b);
    if (!why.empty())
    {
        h3_close(h);
        return why;
    }
    *out = h;
    return "";
}

//------------------------------------------------------------
//Func : h3_pass
//nb tiles of a clip (h->z's tiles from first) through the decoder, the 36 layers streamed from the host image: their pixel
//blocks into h->tiles from tile first
//  in: h; st; tok, np — rows and latent tokens a tile; th, tw — latents a tile; first, nb
// out: empty, or what failed
//------------------------------------------------------------
std::string h3_pass(vae_h3 * h, cudaStream_t st, uint32_t tok, uint32_t np, uint32_t th, uint32_t tw, uint32_t first, uint32_t nb)
{
    const uint32_t R = tok * nb, TF = kh_clip * kh_pt;
    auto & sp = h->attn[std::make_tuple(tok, nb)];
    if (!sp)
    {
        qml_attention_sdpa_params_t p{};
        p.hq = p.hkv = kh_heads, p.d = kh_hd, p.max_q = p.max_kv = tok, p.kv_row = kh_dim, p.kv_head = kh_hd;
        p.scale = 0.125f, p.full = 1, p.batch = nb;
        if (qml_attention_sdpa_create(&p, &sp) != QML_TENSOR_OK)
            return "attention plan";
    }
    const uint64_t rd = QML_CAST(uint64_t, R) * kh_dim;
    h3_in_k<<<grid_of(rd), 256, 0, st>>>(h->z + QML_CAST(size_t, first) * np * kh_z, h->pin_w, h->pin_b, h->reg, np, tok, R, h->x);
    // layer l in dev[l % 2]: the copy of layer l + 2 waits for layer l's kernels (and the first two for the last pass's)
    for (uint32_t l = 0; l < 2; l++)
        if (cudaStreamWaitEvent(h->cp, h->done[l], 0) != cudaSuccess ||
            cudaMemcpyAsync(h->dev[l], h->host + kh_layer * l, kh_layer, cudaMemcpyHostToDevice, h->cp) != cudaSuccess ||
            cudaEventRecord(h->ready[l], h->cp) != cudaSuccess)
            return "layer copy";
    for (uint32_t l = 0; l < kh_layers; l++)
    {
        const uint32_t b = l % 2;
        if (cudaStreamWaitEvent(st, h->ready[b], 0) != cudaSuccess)
            return "layer wait";
        const uint8_t * d = h->dev[b];
        auto fp = [&](size_t off) { return static_cast<const float *>(static_cast<const void *>(d + off)); };
        h3_rms_k<<<R, kh_nt, 0, st>>>(h->x, fp(kh_n1), h->xn);
        if (!hgemm(h, st, d, 3 * kh_dim, kh_dim, h->xn, R, h->acc))
            return "QKV GEMM";
        h3_heads_k<<<dim3(R, 3 * kh_heads), kh_hd, 0, st>>>(h->acc, fp(kh_bqkv), h->cs, tok, h->q, h->k, h->v);
        if (qml_attention_sdpa_prefill_h(sp, h->q, h->k, h->v, h->o, tok, tok, st) != QML_TENSOR_OK)
            return "attention";
        h3_bf_k<<<grid_of(rd), 256, 0, st>>>(h->o, rd, h->xn);
        if (!hgemm(h, st, d + kh_wo, kh_dim, kh_dim, h->xn, R, h->acc))
            return "O GEMM";
        h3_resid_k<<<grid_of(rd), 256, 0, st>>>(h->x, h->acc, fp(kh_bo), fp(kh_s1), rd);
        h3_rms_k<<<R, kh_nt, 0, st>>>(h->x, fp(kh_n2), h->xn);
        if (!hgemm(h, st, d + kh_w1, 2 * kh_ff, kh_dim, h->xn, R, h->acc))
            return "ff1 GEMM";
        h3_swiglu_k<<<grid_of(QML_CAST(uint64_t, R) * kh_ff), 256, 0, st>>>(h->acc, fp(kh_b1), R, h->hh);
        if (!hgemm(h, st, d + kh_w2, kh_dim, kh_ff, h->hh, R, h->acc))
            return "ff2 GEMM";
        h3_resid_k<<<grid_of(rd), 256, 0, st>>>(h->x, h->acc, fp(kh_b2), fp(kh_s2), rd);
        if (cudaEventRecord(h->done[b], st) != cudaSuccess)
            return "layer event";
        if (l + 2 < kh_layers &&
            (cudaStreamWaitEvent(h->cp, h->done[b], 0) != cudaSuccess ||
             cudaMemcpyAsync(h->dev[b], h->host + kh_layer * (l + 2), kh_layer, cudaMemcpyHostToDevice, h->cp) != cudaSuccess ||
             cudaEventRecord(h->ready[b], h->cp) != cudaSuccess))
            return "layer copy";
    }
    h3_ln_k<<<R, kh_nt, 0, st>>>(h->x, h->ln_w, h->ln_b, h->xn);
    if (!hgemm(h, st, h->out_w, kh_out, kh_dim, h->xn, R, h->acc))
        return "proj_out GEMM";
    const uint64_t per = 3ull * TF * th * kh_ps * tw * kh_ps;
    h3_unpatch_k<<<grid_of(per * nb), 256, 0, st>>>(h->acc, h->out_b, kh_clip, th, tw, tok, nb, h->tiles + per * first);
    return cudaGetLastError() == cudaSuccess ? "" : "kernels";
}

//------------------------------------------------------------
//Func : h3_plan
//the clips of a latent video as AutoencoderKLMiniMaxH3._decode: count and the repeated last frames
//  in: T — latent frames; pad (out) — tokens repeated at the end
// out: the clip count (0: too few frames)
//------------------------------------------------------------
uint32_t h3_plan(uint32_t T, uint32_t & pad)
{
    const uint32_t tokens = T + kh_drop;
    pad = (kh_chunk - tokens % kh_chunk) % kh_chunk;
    const uint32_t n = (tokens + pad) / kh_chunk;
    return n > 1 ? n - 1 : 0;
}

//------------------------------------------------------------
//Func : h3_prep
//z x std + mean (fp32), to bf16, then post_quant_conv (24 x 24, bf16 output): the decoder's input latents on the host
//  in: h; z [24][T][Hl][Wl]; n — T Hl Wl; zq (out)
// out: none
//------------------------------------------------------------
void h3_prep(const vae_h3 * h, const float * z, size_t n, std::vector<float> & zq)
{
    zq.assign(kh_z * n, 0.f);
    std::vector<float> in(kh_z);
    for (size_t i = 0; i < n; i++)
    {
        for (uint32_t c = 0; c < kh_z; c++)
            in[c] = hb(h3_mad(z[c * n + i], h->sd[c], h->mean[c]));
        for (uint32_t o = 0; o < kh_z; o++)
        {
            float s = 0.f;
            for (uint32_t c = 0; c < kh_z; c++)
                s = fmaf(h->pq_w[o * kh_z + c], in[c], s);
            zq[o * n + i] = hb(s + h->pq_b[o]);
        }
    }
}

//------------------------------------------------------------
//Func : h3_join
//the clips' frames joined in time as _decode (each clip's first 17 frames, its last 5 blended into the next clip's first five,
//the last clip's appended; the frames of repeated tokens cut), then x pixel_std + pixel_mean, clamped to 0 .. 1, as -1 .. 1
//  in: clips — per clip [3][22][H][W] (frames 3 .. 19 and 23 .. 27 of the clip); T — latent frames; pad; H, W; out (out) —
//      [3][frames][H][W]
// out: none
//------------------------------------------------------------
void h3_join(const std::vector<std::vector<float>> & clips, uint32_t T, uint32_t pad, uint32_t H, uint32_t W, std::vector<float> & out)
{
    const size_t hw = QML_CAST(size_t, H) * W, cf = kh_main + kh_ov;
    uint32_t cut = 0;
    for (uint32_t k = 0; k < pad; k++)
        cut += (kh_clip_len % kh_pt && (T + k) % kh_chunk == 0) ? kh_clip_len % kh_pt : kh_pt;
    const uint32_t keep = QML_CAST(uint32_t, clips.size()) * kh_main + kh_ov - cut;
    out.assign(3ull * keep * hw, 0.f);
    // output frame t: clip t / 17's frame t % 17 (its first 5 blended with the previous clip's last 5), the last clip's 5 after
    auto frame = [&](uint32_t t) {
        const uint32_t ci = std::min(t / kh_main, QML_CAST(uint32_t, clips.size())), f = t - ci * kh_main;
        const bool last = ci == clips.size();
        const uint32_t from = last ? kh_main : 0;
        const std::vector<float> & cl = clips[last ? ci - 1 : ci];
        const bool blend = !last && ci > 0 && f < kh_ov;
        const float wb = hb(QML_CAST(float, f) / QML_CAST(float, kh_ov)), wa = hb(1.f - wb);
        for (uint32_t c = 0; c < 3; c++)
        {
            const float * src = cl.data() + (QML_CAST(size_t, c) * cf + from + f) * hw;
            const float * prev = blend ? clips[ci - 1].data() + (QML_CAST(size_t, c) * cf + kh_main + f) * hw : nullptr;
            float * dst = out.data() + (QML_CAST(size_t, c) * keep + t) * hw;
            for (size_t i = 0; i < hw; i++)
            {
                float x = src[i];
                if (blend)
                    x = hb(hb(prev[i] * wa) + hb(x * wb));
                const float p = std::min(1.f, std::max(0.f, h3_mad(x, kh_pstd[c], kh_pmean[c])));
                dst[i] = p * 2.f - 1.f;
            }
        }
    };
    const uint32_t nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (uint32_t w = 0; w < nt; w++)
        th.emplace_back([&, w]() {
            for (uint32_t t = w; t < keep; t += nt)
                frame(t);
        });
    for (auto & x : th)
        x.join();
}

//------------------------------------------------------------
//Func : h3_run
//the clips c = first, first + step, ... of a latent video on one decoder, each stitched and its frames 3 .. 19 and 23 .. 27 copied
//to the host (bf16 values)
//  in: d — device; st; h; zq — the post_quant_conv output [24][T][Hl][Wl]; T, Hl, Wl; first, step; clips (out) — per clip
//      [3][22][H][W] at its index (sized by the caller)
// out: empty, or what failed
//------------------------------------------------------------
std::string h3_run_bufs(int d, cudaStream_t st, vae_h3 * h, const std::vector<float> & zq, uint32_t T, uint32_t Hl, uint32_t Wl, uint32_t first,
                        uint32_t step, std::vector<std::vector<float>> & clips);

std::string h3_run(int d, cudaStream_t st, vae_h3 * h, const std::vector<float> & zq, uint32_t T, uint32_t Hl, uint32_t Wl, uint32_t first,
                   uint32_t step, std::vector<std::vector<float>> & clips)
{
    cudaSetDevice(d);
    const std::string why = h3_run_bufs(d, st, h, zq, T, Hl, Wl, first, step, clips);
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(h->cp);
    h3_free_bufs(h);
    return why;
}

//------------------------------------------------------------
//Func : h3_run_bufs
//h3_run's work: the decode's device buffers (as many tiles a pass as the free memory takes), the clips (h3_run frees the buffers)
//  in: as h3_run
// out: empty, or what failed
//------------------------------------------------------------
std::string h3_run_bufs(int d, cudaStream_t st, vae_h3 * h, const std::vector<float> & zq, uint32_t T, uint32_t Hl, uint32_t Wl, uint32_t first,
                        uint32_t step, std::vector<std::vector<float>> & clips)
{
    (void)d;
    h3_grid_t g;
    const uint32_t H = Hl * kh_ps, W = Wl * kh_ps, TF = kh_clip * kh_pt;
    g.ny = h3_split(H, g.ys, g.oy, g.ts_y), g.nx = h3_split(W, g.xs, g.ox, g.ts_x);
    if (!g.ny || !g.nx)
        return "frame too large for the tiles";
    const uint32_t th = g.ts_y / kh_ps, tw = g.ts_x / kh_ps, np = kh_clip * th * tw, tok = np + kh_reg + 1, nt = g.ny * g.nx;
    const size_t hw = QML_CAST(size_t, H) * W, per_tile = 3ull * TF * g.ts_y * g.ts_x;
    // the buffers of a clip, then as many tiles a pass as fit (rows: x 8 KB, GEMM out 64 KB, bf16 rows 20 KB, Q / K / V / O 16 KB)
    const size_t fixed = 2 * kh_layer + 3ull * TF * hw * 4 + per_tile * nt * 4 + 2ull * tok * kh_rot * 4 + QML_CAST(size_t, nt) * np * kh_z * 4;
    const size_t row = QML_CAST(size_t, kh_dim) * 4 + 2ull * kh_ff * 4 + QML_CAST(size_t, kh_dim) * 2 + QML_CAST(size_t, kh_ff) * 2 + 4ull * kh_dim * 2;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess)
        return "device memory info";
    const size_t margin = 768ull << 20;   // GEMM / attention workspaces and plans
    if (fr < fixed + margin + row * tok)
        return "GPU memory: " + std::to_string((fixed + margin + row * tok) >> 20) + " MiB needed, " + std::to_string(fr >> 20) + " free";
    const uint32_t B = QML_CAST(uint32_t, std::min<size_t>(nt, (fr - fixed - margin) / (row * tok)));
    const size_t R = QML_CAST(size_t, B) * tok;
    if (cudaMalloc(&h->dev[0], kh_layer) != cudaSuccess || cudaMalloc(&h->dev[1], kh_layer) != cudaSuccess || cudaMalloc(&h->x, R * kh_dim * 4) != cudaSuccess ||
        cudaMalloc(&h->acc, R * 2 * kh_ff * 4) != cudaSuccess || cudaMalloc(&h->xn, R * kh_dim * 2) != cudaSuccess ||
        cudaMalloc(&h->hh, R * kh_ff * 2) != cudaSuccess || cudaMalloc(&h->q, R * kh_dim * 2) != cudaSuccess || cudaMalloc(&h->k, R * kh_dim * 2) != cudaSuccess ||
        cudaMalloc(&h->v, R * kh_dim * 2) != cudaSuccess || cudaMalloc(&h->o, R * kh_dim * 2) != cudaSuccess ||
        cudaMalloc(&h->tiles, per_tile * nt * 4) != cudaSuccess || cudaMalloc(&h->clip, 3ull * TF * hw * 4) != cudaSuccess ||
        cudaMalloc(&h->cs, 2ull * tok * kh_rot * 4) != cudaSuccess || cudaMalloc(&h->z, QML_CAST(size_t, nt) * np * kh_z * 4) != cudaSuccess)
        return "device memory (the decode's buffers)";
    // the rotary table of a tile: (t, h, w) in [-1, 1) as 2 (i + 0.5) / n - 1; angle = 2 pi x position x inv_freq (fp32); the
    // register and zero tokens at 0
    std::vector<float> cs(2ull * tok * kh_rot);
    const uint32_t dims[3] = { kh_clip, th, tw };
    for (uint32_t t = 0; t < tok; t++)
    {
        const uint32_t idx[3] = { t / (th * tw), (t / tw) % th, t % tw };
        for (uint32_t c = 0; c < kh_rot; c++)
        {
            const uint32_t a = (c % (kh_rot / 2)) / 8, kf = c % 8;
            float ang = 0.f;
            if (t < np)
            {
                const float pos = 2.0f * ((QML_CAST(float, idx[a]) + 0.5f) / QML_CAST(float, dims[a])) - 1.0f;
                ang = (pos * 6.2831855f) * kh_inv[kf];
            }
            cs[(2ull * t) * kh_rot + c] = hb(cosf(ang)), cs[(2ull * t + 1) * kh_rot + c] = hb(sinf(ang));
        }
    }
    if (cudaMemcpyAsync(h->cs, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
        return "copy";
    std::vector<float> zt(QML_CAST(size_t, nt) * np * kh_z);
    for (uint32_t c = first; c < clips.size(); c += step)
    {
        // the tiles' latent tokens (f, y, x order; 24 values each); frames past T repeat the last
        const uint32_t f0 = c * kh_chunk;
        for (uint32_t ti = 0; ti < g.ny; ti++)
            for (uint32_t tj = 0; tj < g.nx; tj++)
                for (uint32_t f = 0; f < kh_clip; f++)
                    for (uint32_t y = 0; y < th; y++)
                        for (uint32_t x = 0; x < tw; x++)
                        {
                            const uint32_t sf = std::min(f0 + f, T - 1), sy = g.ys[ti] / kh_ps + y, sx = g.xs[tj] / kh_ps + x;
                            float * dz = zt.data() + ((QML_CAST(size_t, ti * g.nx + tj) * np) + (f * th + y) * tw + x) * kh_z;
                            for (uint32_t ch = 0; ch < kh_z; ch++)
                                dz[ch] = zq[((QML_CAST(size_t, ch) * T + sf) * Hl + sy) * Wl + sx];
                        }
        if (cudaMemcpyAsync(h->z, zt.data(), zt.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
            return "copy";
        for (uint32_t t0 = 0; t0 < nt; t0 += B)
        {
            const std::string why = h3_pass(h, st, tok, np, th, tw, t0, std::min(B, nt - t0));
            if (!why.empty())
                return why;
        }
        h3_stitch_k<<<grid_of(3ull * TF * hw), 256, 0, st>>>(h->tiles, g, TF, H, W, h->clip);
        clips[c].resize(3ull * (kh_main + kh_ov) * hw);
        for (uint32_t ch = 0; ch < 3; ch++)
            if (cudaMemcpyAsync(clips[c].data() + ch * (kh_main + kh_ov) * hw, h->clip + (QML_CAST(size_t, ch) * TF + kh_pre) * hw, kh_main * hw * 4,
                                cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(clips[c].data() + (ch * (kh_main + kh_ov) + kh_main) * hw, h->clip + (QML_CAST(size_t, ch) * TF + TF - kh_ov) * hw,
                                kh_ov * hw * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess)
                return "copy";
        if (cudaStreamSynchronize(st) != cudaSuccess)
            return "kernels";
    }
    return "";

}
} // namespace

//------------------------------------------------------------
// Kind h3, the encoder of one image (MiniMax-H3's reference images and keyframes): the causal 3D CNN of the release
// (MiniMaxH3VideoEncoder3d) on a single frame, where every 3-deep time kernel sees two causal zero frames and the frame, so
// only its last time slice is used (a 2D convolution); spatial padding by reflection, a stride-2 level padded by one reflected
// row and column at the bottom and right; group norms of 32 groups (eps 1e-6); quant_conv; tiles of 256 pixels whose overlaps
// are widened to cover the image (the release's _split_tiles) and blended in latent space. fp32 throughout: the release keeps
// the encoder in fp32 (_keep_in_fp32_modules) whatever the pipeline's dtype; the convolutions allow TF32 (PyTorch's default for
// cuDNN). The weights are read at the first encode and stay.
//------------------------------------------------------------
struct h3e_conv
{
    float *  w = nullptr, * b = nullptr;   // [cout][cin][k][k] (the time kernel's last slice), [cout]
    uint32_t cout = 0, cin = 0, k = 1;
};

struct h3e_norm
{
    float * g = nullptr, * b = nullptr;    // [C]
};

struct h3e_res
{
    h3e_norm n1, n2;
    h3e_conv c1, c2, sc;                   // sc: 1x1 when the channels change (else w == nullptr)
};

struct vae_h3_enc
{
    cudnnHandle_t dnn = nullptr;
    h3e_conv      cin, down[6], cout, quant;
    h3e_res       res[6][2];
    h3e_norm      nout;
    uint32_t      sdown[6] = {};           // spatial factor of each level (2 or 1)
    void *        ws = nullptr;
    size_t        ws_bytes = 0;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, vconv *> plans;   // (cout, cin, k, h, w, stride)
};

namespace
{
constexpr uint32_t ke_ch[6] = { 128, 256, 256, 512, 512, 1024 };
constexpr uint32_t ke_sd[6] = { 2, 2, 2, 2, 1, 1 };
constexpr uint32_t ke_tile = 256, ke_overlap = 64, ke_ratio = 16, ke_groups = 32;

//------------------------------------------------------------
//Func : he_round_k
//values rounded to bf16 in place (round to nearest even), kept as fp32
//  in: x; n
// out: none
//------------------------------------------------------------
__global__ void he_round_k(float * x, uint64_t n)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
}

//------------------------------------------------------------
//Func : he_reflect_k
//out = x padded by reflection (F.pad mode reflect): l / r columns, t / b rows
//  in: x [C][H][W]; C, H, W; l, r, t, b; out [C][H + t + b][W + l + r]
// out: none
//------------------------------------------------------------
__global__ void he_reflect_k(const float * x, uint32_t C, uint32_t H, uint32_t W, uint32_t l, uint32_t r, uint32_t t, uint32_t b, float * out)
{
    const uint32_t HO = H + t + b, WO = W + l + r;
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= QML_CAST(uint64_t, C) * HO * WO)
        return;
    const uint32_t xo = QML_CAST(uint32_t, i % WO), yo = QML_CAST(uint32_t, (i / WO) % HO), c = QML_CAST(uint32_t, i / (QML_CAST(uint64_t, WO) * HO));
    int y = QML_CAST(int, yo) - QML_CAST(int, t), xx = QML_CAST(int, xo) - QML_CAST(int, l);
    y = y < 0 ? -y : (y >= QML_CAST(int, H) ? 2 * QML_CAST(int, H) - 2 - y : y);
    xx = xx < 0 ? -xx : (xx >= QML_CAST(int, W) ? 2 * QML_CAST(int, W) - 2 - xx : xx);
    out[i] = x[(QML_CAST(uint64_t, c) * H + QML_CAST(uint32_t, y)) * W + QML_CAST(uint32_t, xx)];
}

//------------------------------------------------------------
//Func : he_gn_k
//group norm of one group per block (mean and biased variance over its channels' positions), then SiLU when silu
//  in: x [C][N]; C; N; g, b [C]; silu; out [C][N]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(1024) he_gn_k(const float * x, uint32_t C, uint64_t N, const float * g, const float * b, int silu, float * out)
{
    const uint32_t cg = C / ke_groups, c0 = blockIdx.x * cg;
    const uint64_t n = QML_CAST(uint64_t, cg) * N;
    const float * xs = x + QML_CAST(uint64_t, c0) * N;
    __shared__ double red[32];
    double s = 0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x)
        s += xs[i];
    for (int o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        double v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0)
            red[0] = v;
    }
    __syncthreads();
    const double mean = red[0] / QML_CAST(double, n);
    __syncthreads();
    double q = 0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x)
    {
        const double d = xs[i] - mean;
        q += d * d;
    }
    for (int o = 16; o; o >>= 1)
        q += __shfl_xor_sync(0xffffffffu, q, o);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = q;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        double v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0)
            red[0] = v;
    }
    __syncthreads();
    const float m = QML_CAST(float, mean), rs = QML_CAST(float, 1.0 / sqrt(red[0] / QML_CAST(double, n) + 1e-6));
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x)
    {
        const uint32_t c = c0 + QML_CAST(uint32_t, i / N);
        float y = (xs[i] - m) * rs * g[c] + b[c];
        if (silu)
            y = y / (1.0f + expf(-y));
        out[QML_CAST(uint64_t, c0) * N + i] = y;
    }
}

//------------------------------------------------------------
//Func : he_bias_k
//out = out + bias[c] (+ add when add: the residual)
//  in: out [C][N]; b [C]; C; N; add [C][N] or NULL
// out: none
//------------------------------------------------------------
__global__ void he_bias_k(float * out, const float * b, uint32_t C, uint64_t N, const float * add)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= QML_CAST(uint64_t, C) * N)
        return;
    float y = out[i] + b[i / N];
    if (add)
        y = add[i] + y;
    out[i] = y;
}

//------------------------------------------------------------
//Func : he_crop_k
//out = the tile of x at (y0, x0), its pixels normalized: (v / 255 - mean[c]) / std[c]
//  in: rgb [H][W][3] bytes; H, W; y0, x0, th, tw; mn, sd [3]; out [3][th][tw]
// out: none
//------------------------------------------------------------
__global__ void he_crop_k(const uint8_t * rgb, uint32_t W, uint32_t y0, uint32_t x0, uint32_t th, uint32_t tw, float m0, float m1, float m2, float s0,
                          float s1, float s2, float * out)
{
    const uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= 3ull * th * tw)
        return;
    const uint32_t x = QML_CAST(uint32_t, i % tw), y = QML_CAST(uint32_t, (i / tw) % th), c = QML_CAST(uint32_t, i / (QML_CAST(uint64_t, tw) * th));
    const float v = QML_CAST(float, rgb[(QML_CAST(uint64_t, y0 + y) * W + x0 + x) * 3 + c]) / 255.0f;
    const float mn = c == 0 ? m0 : (c == 1 ? m1 : m2), sd = c == 0 ? s0 : (c == 1 ? s1 : s2);
    out[i] = (v - mn) / sd;
}

//------------------------------------------------------------
//Func : he_load
//a convolution of the encoder: the weight's last time slice (a single frame after two causal zero frames)
//  in: ix; name — without ".weight"; cout, cin, k (1 or 3); kt — the stored time depth (3, or 1 for 1x1x1); c (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string he_load(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, uint32_t cout, uint32_t cin, uint32_t k, uint32_t kt, h3e_conv & c)
{
    std::vector<float> w, b;
    const size_t nw = QML_CAST(size_t, cout) * cin * kt * k * k;
    if (!h3_read(ix, name + ".weight", nw, w) || !h3_read(ix, name + ".bias", cout, b))
        return name + " (fp32 [" + std::to_string(cout) + "][" + std::to_string(cin) + "][" + std::to_string(kt) + "][" + std::to_string(k) + "][" +
               std::to_string(k) + "])";
    std::vector<float> s(QML_CAST(size_t, cout) * cin * k * k);
    for (size_t o = 0; o < QML_CAST(size_t, cout) * cin; o++)
        for (uint32_t i = 0; i < k * k; i++)
            s[o * k * k + i] = w[(o * kt + (kt - 1)) * k * k + i];
    c.cout = cout, c.cin = cin, c.k = k;
    if (cudaMalloc(&c.w, s.size() * 4) != cudaSuccess || cudaMalloc(&c.b, b.size() * 4) != cudaSuccess ||
        cudaMemcpy(c.w, s.data(), s.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(c.b, b.data(), b.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return name + " (device memory)";
    return "";
}

//------------------------------------------------------------
//Func : he_norm
//a group norm's weight and bias
//  in: ix; name; C; n (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string he_norm(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, uint32_t C, h3e_norm & n)
{
    std::vector<float> g, b;
    if (!h3_read(ix, name + ".weight", C, g) || !h3_read(ix, name + ".bias", C, b))
        return name + " (fp32 [" + std::to_string(C) + "])";
    if (cudaMalloc(&n.g, C * 4ull) != cudaSuccess || cudaMalloc(&n.b, C * 4ull) != cudaSuccess || cudaMemcpy(n.g, g.data(), C * 4ull, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(n.b, b.data(), C * 4ull, cudaMemcpyHostToDevice) != cudaSuccess)
        return name + " (device memory)";
    return "";
}

//------------------------------------------------------------
//Func : he_free
//  in: e (or NULL)
// out: none
//------------------------------------------------------------
void he_free(vae_h3_enc * e)
{
    if (!e)
        return;
    auto fc = [](h3e_conv & c) { cudaFree(c.w); cudaFree(c.b); };
    auto fn = [](h3e_norm & n) { cudaFree(n.g); cudaFree(n.b); };
    fc(e->cin), fc(e->cout), fc(e->quant), fn(e->nout);
    for (uint32_t l = 0; l < 6; l++)
    {
        fc(e->down[l]);
        for (h3e_res & r : e->res[l])
            fc(r.c1), fc(r.c2), fc(r.sc), fn(r.n1), fn(r.n2);
    }
    for (auto & p : e->plans)
        vconv_destroy(p.second);
    cudaFree(e->ws);
#ifdef QML_HAVE_CUDNN
    if (e->dnn)
        cudnnDestroy(e->dnn);
#endif
    delete e;
}

//------------------------------------------------------------
//Func : he_open
//the encoder's weights from the vae folder
//  in: dir; st — the stream the encoder runs on; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string he_open(const std::string & dir, cudaStream_t st, vae_h3_enc ** out)
{
    *out = nullptr;
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    vae_h3_enc * e = new vae_h3_enc();
    std::string why;
#ifdef QML_HAVE_CUDNN
    if (cudnnCreate(&e->dnn) != CUDNN_STATUS_SUCCESS || cudnnSetStream(e->dnn, st) != CUDNN_STATUS_SUCCESS)
        why = "cuDNN";
#else
    (void)st;
    why = "the MiniMax-H3 VAE encoder needs cuDNN with its frontend: this build has none";
#endif
    if (why.empty())
        why = he_load(ix, "encoder.conv_in", ke_ch[0], 3, 3, 3, e->cin);
    uint32_t cprev = ke_ch[0];
    for (uint32_t l = 0; l < 6 && why.empty(); l++)
    {
        const std::string p = "encoder.down_blocks." + std::to_string(l);
        for (uint32_t r = 0; r < 2 && why.empty(); r++)
        {
            const std::string q = p + ".resnets." + std::to_string(r);
            const uint32_t ci = r ? ke_ch[l] : cprev;
            h3e_res & x = e->res[l][r];
            why = he_norm(ix, q + ".norm1", ci, x.n1);
            if (why.empty())
                why = he_load(ix, q + ".conv1", ke_ch[l], ci, 3, 3, x.c1);
            if (why.empty())
                why = he_norm(ix, q + ".norm2", ke_ch[l], x.n2);
            if (why.empty())
                why = he_load(ix, q + ".conv2", ke_ch[l], ke_ch[l], 3, 3, x.c2);
            if (why.empty() && ci != ke_ch[l])
                why = he_load(ix, q + ".conv_shortcut", ke_ch[l], ci, 1, 1, x.sc);
        }
        e->sdown[l] = ke_sd[l];
        // a level with a time or space factor has its downsampler (levels 0 .. 3: space; 1, 2: time too)
        if (why.empty() && l < 4)
            why = he_load(ix, p + ".downsamplers.0.conv", ke_ch[l], ke_ch[l], 3, 3, e->down[l]);
        cprev = ke_ch[l];
    }
    if (why.empty())
        why = he_norm(ix, "encoder.norm_out", ke_ch[5], e->nout);
    if (why.empty())
        why = he_load(ix, "encoder.conv_out", 2 * kh_z, ke_ch[5], 3, 3, e->cout);
    if (why.empty())
        why = he_load(ix, "quant_conv", 2 * kh_z, 2 * kh_z, 1, 1, e->quant);
    if (!why.empty())
    {
        he_free(e);
        return why;
    }
    *out = e;
    return "";
}

//------------------------------------------------------------
//Func : he_conv
//out = conv(x) + bias rounded to bf16 (+ the residual add, rounded again): the input padded by reflection first (pad on each
//side, or the downsampler's one row and column at the bottom and right), then the convolution without padding
//  in: e; st; c; x [cin][H][W]; H, W; pad — 1 (each side), 0, or -1 (bottom / right only); stride; add — or NULL; out (out),
//      oh, ow (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string he_conv(vae_h3_enc * e, cudaStream_t st, const h3e_conv & c, const float * x, uint32_t H, uint32_t W, int pad, uint32_t stride, const float * add,
                    float ** out, uint32_t * oh, uint32_t * ow)
{
    const uint32_t l = pad > 0 ? 1 : 0, r = pad != 0 ? 1 : 0, t = pad > 0 ? 1 : 0, b = pad != 0 ? 1 : 0;
    const uint32_t HP = H + t + b, WP = W + l + r;
    float * xp = nullptr;
    const float * src = x;
    if (l + r + t + b)
    {
        if (cudaMallocAsync(&xp, QML_CAST(size_t, c.cin) * HP * WP * 4, st) != cudaSuccess)
            return "device memory (padded input)";
        const uint64_t n = QML_CAST(uint64_t, c.cin) * HP * WP;
        he_reflect_k<<<QML_CAST(uint32_t, (n + 255) / 256), 256, 0, st>>>(x, c.cin, H, W, l, r, t, b, xp);
        src = xp;
    }
    const uint32_t HO = (HP - c.k) / stride + 1, WO = (WP - c.k) / stride + 1;
    std::string why;
    const auto key = std::make_tuple(c.cout, c.cin, c.k, HP, WP, stride);
    vconv * pc = nullptr;
    auto it = e->plans.find(key);
    if (it != e->plans.end())
        pc = it->second;
    else
    {
        int64_t wb = 0;
        why = vconv_create(e->dnn, c.cout, c.cin, 1, c.k, c.k, 1, HP, WP, 0, 0, &pc, &wb, stride, 0);
        if (why.empty())
        {
            e->plans[key] = pc;
            if (QML_CAST(size_t, wb) > e->ws_bytes)
            {
                cudaFreeAsync(e->ws, st);
                e->ws = nullptr, e->ws_bytes = 0;
                if (cudaMallocAsync(&e->ws, QML_CAST(size_t, wb), st) != cudaSuccess)
                    why = "cuDNN workspace (device memory)";
                else
                    e->ws_bytes = QML_CAST(size_t, wb);
            }
        }
    }
    float * y = nullptr;
    if (why.empty() && cudaMallocAsync(&y, QML_CAST(size_t, c.cout) * HO * WO * 4, st) != cudaSuccess)
        why = "device memory (convolution output)";
    if (why.empty())
        why = vconv_run(pc, e->dnn, src, c.w, y, e->ws);
    if (why.empty())
    {
        const uint64_t n = QML_CAST(uint64_t, c.cout) * HO * WO;
        he_bias_k<<<QML_CAST(uint32_t, (n + 255) / 256), 256, 0, st>>>(y, c.b, c.cout, QML_CAST(uint64_t, HO) * WO, add);
    }
    if (xp)
        cudaFreeAsync(xp, st);
    if (!why.empty())
    {
        if (y)
            cudaFreeAsync(y, st);
        return why;
    }
    *out = y, *oh = HO, *ow = WO;
    return "";
}

//------------------------------------------------------------
//Func : he_gn
//  in: st; x [C][N]; C; N; n; silu; out (out) — a new buffer
// out: empty, or what failed
//------------------------------------------------------------
std::string he_gn(cudaStream_t st, const float * x, uint32_t C, uint64_t N, const h3e_norm & n, int silu, float ** out)
{
    if (cudaMallocAsync(out, QML_CAST(size_t, C) * N * 4, st) != cudaSuccess)
        return "device memory (group norm)";
    he_gn_k<<<ke_groups, 1024, 0, st>>>(x, C, N, n.g, n.b, silu, *out);
    return "";
}

//------------------------------------------------------------
//Func : he_tile
//one tile through the encoder and quant_conv: moments [48][th / 16][tw / 16] on the host
//  in: e; st; x [3][th][tw] (normalized pixels, freed here); th, tw; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string he_tile(vae_h3_enc * e, cudaStream_t st, float * x, uint32_t th, uint32_t tw, std::vector<float> & out)
{
    uint32_t H = th, W = tw, h2 = 0, w2 = 0;
    float * a = nullptr;
    std::string why = he_conv(e, st, e->cin, x, H, W, 1, 1, nullptr, &a, &h2, &w2);
    cudaFreeAsync(x, st);
    for (uint32_t l = 0; l < 6 && why.empty(); l++)
    {
        for (uint32_t r = 0; r < 2 && why.empty(); r++)
        {
            const h3e_res & rb = e->res[l][r];
            float * n1 = nullptr, * c1 = nullptr, * n2 = nullptr, * sc = nullptr, * c2 = nullptr;
            uint32_t hh = 0, ww = 0;
            why = he_gn(st, a, rb.c1.cin, QML_CAST(uint64_t, H) * W, rb.n1, 1, &n1);
            if (why.empty())
                why = he_conv(e, st, rb.c1, n1, H, W, 1, 1, nullptr, &c1, &hh, &ww);
            if (n1)
                cudaFreeAsync(n1, st);
            if (why.empty())
                why = he_gn(st, c1, rb.c1.cout, QML_CAST(uint64_t, H) * W, rb.n2, 1, &n2);
            if (c1)
                cudaFreeAsync(c1, st);
            const float * res = a;
            if (why.empty() && rb.sc.w)
            {
                why = he_conv(e, st, rb.sc, a, H, W, 0, 1, nullptr, &sc, &hh, &ww);
                res = sc;
            }
            // conv2 + residual: the reference adds residual + h (both bf16) after the convolution's bf16 output
            if (why.empty())
                why = he_conv(e, st, rb.c2, n2, H, W, 1, 1, res, &c2, &hh, &ww);
            if (n2)
                cudaFreeAsync(n2, st);
            if (sc)
                cudaFreeAsync(sc, st);
            cudaFreeAsync(a, st);
            a = c2;
        }
        if (why.empty() && e->down[l].w)
        {
            float * d = nullptr;
            uint32_t hh = 0, ww = 0;
            why = e->sdown[l] == 2 ? he_conv(e, st, e->down[l], a, H, W, -1, 2, nullptr, &d, &hh, &ww)
                                   : he_conv(e, st, e->down[l], a, H, W, 1, 1, nullptr, &d, &hh, &ww);
            cudaFreeAsync(a, st);
            a = d, H = hh, W = ww;
        }
    }
    float * n = nullptr, * c = nullptr, * q = nullptr;
    uint32_t hh = 0, ww = 0;
    if (why.empty())
        why = he_gn(st, a, ke_ch[5], QML_CAST(uint64_t, H) * W, e->nout, 1, &n);
    if (a)
        cudaFreeAsync(a, st);
    if (why.empty())
        why = he_conv(e, st, e->cout, n, H, W, 1, 1, nullptr, &c, &hh, &ww);
    if (n)
        cudaFreeAsync(n, st);
    if (why.empty())
        why = he_conv(e, st, e->quant, c, H, W, 0, 1, nullptr, &q, &hh, &ww);
    if (c)
        cudaFreeAsync(c, st);
    if (why.empty())
    {
        out.resize(2ull * kh_z * H * W);
        if (cudaMemcpyAsync(out.data(), q, out.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
            why = "moments copy";
    }
    if (q)
        cudaFreeAsync(q, st);
    return why;
}

//------------------------------------------------------------
//Func : he_split
//the release's _split_tiles: tile starts over a length, the overlaps widened in steps of 16 to cover it exactly
//  in: len; start (out); over (out) — between neighbours
// out: none
//------------------------------------------------------------
void he_split(uint32_t len, std::vector<uint32_t> & start, std::vector<uint32_t> & over)
{
    start.assign(1, 0), over.clear();
    if (ke_tile >= len)
        return;
    uint32_t n = (len + ke_tile - 1) / ke_tile;
    while (QML_CAST(int64_t, ke_tile) * n - QML_CAST(int64_t, ke_overlap) * (n - 1) - len < 0)
        n++;
    over.assign(n - 1, ke_overlap);
    const uint32_t rem = ke_tile * n - ke_overlap * (n - 1) - len;
    for (uint32_t i = 0; i < rem / ke_ratio; i++)
        over[i % (n - 1)] += ke_ratio;
    for (uint32_t i = 0; i + 1 < n; i++)
        start.push_back(start.back() + ke_tile - over[i]);
}

//------------------------------------------------------------
//Func : he_blend
//the release's _blend along rows (dim -2) or columns (dim -1) of [C][h][w] tiles (fp32): b's first e lines become
//a x (1 - p / e) + b x (p / e) with a's last e lines
//  in: a, ah, aw; b (in place), bh, bw; C; e; rows — true: along the height
// out: none
//------------------------------------------------------------
void he_blend(const std::vector<float> & a, uint32_t ah, uint32_t aw, std::vector<float> & b, uint32_t bh, uint32_t bw, uint32_t C, uint32_t e, bool rows)
{
    e = std::min(e, rows ? std::min(ah, bh) : std::min(aw, bw));
    for (uint32_t c = 0; c < C; c++)
        for (uint32_t y = 0; y < (rows ? e : bh); y++)
            for (uint32_t x = 0; x < (rows ? bw : e); x++)
            {
                const uint32_t p = rows ? y : x;
                const float wb = QML_CAST(float, p) / QML_CAST(float, e), wa = 1.0f - wb;
                const float av = rows ? a[(QML_CAST(size_t, c) * ah + ah - e + y) * aw + x] : a[(QML_CAST(size_t, c) * ah + y) * aw + aw - e + x];
                float & bv = b[(QML_CAST(size_t, c) * bh + y) * bw + x];
                bv = av * wa + bv * wb;
            }
}
} // namespace

//------------------------------------------------------------
//Func : vae_open
//  in: file; device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_open(const std::string & file, int device, vae_dec ** out)
{
    *out = nullptr;
    // kind h3: a folder whose config.json names AutoencoderKLMiniMaxH3
    std::ifstream cf(file + "/config.json");
    const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (cfg.find("\"AutoencoderKLMiniMaxH3\"") != std::string::npos)
    {
        vae_dec * v = new vae_dec();
        v->device = device;
        v->dir = file;
        std::string why;
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&v->st, cudaStreamNonBlocking) != cudaSuccess)
            why = "device stream";
        if (why.empty())
            why = h3_open(file, &v->h3);
        if (!why.empty())
        {
            vae_close(v);
            return why;
        }
        *out = v;
        return "";
    }
    const size_t sl = file.find_last_of('/');
    const std::string dir = sl == std::string::npos ? "." : file.substr(0, sl);
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    vae_dec * v = new vae_dec();
    v->device = device;
    std::string why;
#ifdef QML_HAVE_CUDNN
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&v->st, cudaStreamNonBlocking) != cudaSuccess ||
        cudnnCreate(&v->dnn) != CUDNN_STATUS_SUCCESS || cudnnSetStream(v->dnn, v->st) != CUDNN_STATUS_SUCCESS)
        why = "device stream / cuDNN";
#else
    // the 3D convolutions need the cuDNN frontend (qml_gen_conv); a build without it refuses the decoder here
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&v->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "device stream";
    else
        why = "the Wan VAE needs cuDNN with its frontend: this build has none (cudnn_frontend.h not found at configure time)";
#endif
    int slot = 1;   // slot 0: conv_in; the last: conv_out
    auto res = [&](const std::string & p, uint32_t ci, uint32_t co, res_t & r) {
        std::string e = load_gamma(ix, p + ".norm1.gamma", ci, &r.g1);
        if (e.empty())
            e = load_conv(ix, p + ".conv1", co, ci, 3, 3, 3, r.c1);
        if (e.empty())
            e = load_gamma(ix, p + ".norm2.gamma", co, &r.g2);
        if (e.empty())
            e = load_conv(ix, p + ".conv2", co, co, 3, 3, 3, r.c2);
        if (e.empty() && ci != co)
            e = load_conv(ix, p + ".conv_shortcut", co, ci, 1, 1, 1, r.sc);
        r.k1 = slot++, r.k2 = slot++;
        return e;
    };
    if (why.empty())
        why = load_conv(ix, "post_quant_conv", k_z, k_z, 1, 1, 1, v->post);
    if (why.empty())
        why = load_conv(ix, "decoder.conv_in", 384, k_z, 3, 3, 3, v->cin);
    if (why.empty())
        why = res("decoder.mid_block.resnets.0", 384, 384, v->mid[0]);
    if (why.empty())
        why = load_gamma(ix, "decoder.mid_block.attentions.0.norm.gamma", 384, &v->ag);
    if (why.empty())
        why = load_conv(ix, "decoder.mid_block.attentions.0.to_qkv", 1152, 384, 1, 1, 1, v->qkv);
    if (why.empty())
        why = load_conv(ix, "decoder.mid_block.attentions.0.proj", 384, 384, 1, 1, 1, v->proj);
    if (why.empty())
        why = res("decoder.mid_block.resnets.1", 384, 384, v->mid[1]);
    // up blocks: (in, out, mode): 384 -> 384 upsample3d, 192 -> 384 upsample3d, 192 -> 192 upsample2d, 96 -> 96
    const uint32_t uin[4] = { 384, 192, 192, 96 }, uout[4] = { 384, 384, 192, 96 };
    const int mode[4] = { 3, 3, 2, 0 };
    v->rep.assign(4, 0);
    for (uint32_t i = 0; i < 4 && why.empty(); i++)
    {
        up_t & u = v->up[i];
        u.mode = mode[i];
        const std::string p = "decoder.up_blocks." + std::to_string(i);
        for (uint32_t j = 0; j < 3 && why.empty(); j++)
            why = res(p + ".resnets." + std::to_string(j), j ? uout[i] : uin[i], uout[i], u.r[j]);
        if (why.empty() && u.mode == 3)
        {
            why = load_conv(ix, p + ".upsamplers.0.time_conv", 2 * uout[i], uout[i], 3, 1, 1, u.tc);
            u.kt = slot++;
        }
        if (why.empty() && u.mode)
            why = load_conv(ix, p + ".upsamplers.0.resample.1", uout[i] / 2, uout[i], 1, 3, 3, u.rs);
    }
    if (why.empty())
        why = load_gamma(ix, "decoder.norm_out.gamma", 96, &v->gout);
    if (why.empty())
        why = load_conv(ix, "decoder.conv_out", 3, 96, 3, 3, 3, v->cout);
    v->n_cache = slot + 1;
    v->cache.assign(QML_CAST(size_t, v->n_cache), ten_t{});
    if (why.empty() && (cudaMalloc(&v->sd, k_z * 4) != cudaSuccess || cudaMalloc(&v->mn, k_z * 4) != cudaSuccess ||
                        cudaMemcpy(v->sd, k_std, k_z * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(v->mn, k_mean, k_z * 4, cudaMemcpyHostToDevice) != cudaSuccess))
        why = "device memory";
    if (!why.empty())
    {
        vae_close(v);
        return file + ": " + why;
    }
    *out = v;
    return "";
}

//------------------------------------------------------------
//Func : vae_close
//  in: v
// out: none
//------------------------------------------------------------
void vae_close(vae_dec * v)
{
    if (!v)
        return;
    cudaSetDevice(v->device);
    if (v->h3 || !v->dnn)
    {
        he_free(v->h3e);
        h3_close(v->h3);
        if (v->st)
            cudaStreamDestroy(v->st);
        delete v;
        return;
    }
    for (ten_t & c : v->cache)
        drop(v, c);
    for (conv_t * c : { &v->post, &v->cin, &v->cout, &v->qkv, &v->proj })
        free_conv(*c);
    for (res_t & r : v->mid)
        free_conv(r.c1), free_conv(r.c2), free_conv(r.sc), cudaFree(r.g1), cudaFree(r.g2);
    for (up_t & u : v->up)
    {
        for (res_t & r : u.r)
            free_conv(r.c1), free_conv(r.c2), free_conv(r.sc), cudaFree(r.g1), cudaFree(r.g2);
        free_conv(u.rs), free_conv(u.tc);
    }
    cudaFree(v->ag), cudaFree(v->gout), cudaFree(v->sd), cudaFree(v->mn);
    if (v->ws)
        cudaFreeAsync(v->ws, v->st);
    qml_tensor_gemm_plan_destroy(v->ps), qml_tensor_gemm_plan_destroy(v->po);
    if (v->st)
        cudaStreamSynchronize(v->st);
    for (auto & kv : v->plans)
        vconv_destroy(kv.second);
    if (v->ev_ready)
        cudaEventDestroy(v->ev_ready);
    if (v->ev_read)
        cudaEventDestroy(v->ev_read);
#ifdef QML_HAVE_CUDNN
    if (v->dnn)
        cudnnDestroy(v->dnn);
#endif
    if (v->st)
        cudaStreamDestroy(v->st);
    delete v;
}

namespace
{
//------------------------------------------------------------
//Func : decode_rows
//the decoder on latent rows r0 .. r0 + hl (all of them, or one half of a split pair): z x std + mean, the 1x1x1 convolution,
//then per latent frame; its output rows (8 r0 .. 8 (r0 + hl)) into out [3][1 + 4 (T - 1)][8 H][8 W] (host, sized by the caller)
//  in: v; z [16][T][H][W] (host); T, H, W; r0, hl; out
// out: empty, or what failed
//------------------------------------------------------------
std::string decode_rows(vae_dec * v, const float * z, uint32_t T, uint32_t H, uint32_t W, uint32_t r0, uint32_t hl, std::vector<float> & out)
{
    cudaSetDevice(v->device);
    for (ten_t & c : v->cache)
        drop(v, c);
    std::fill(v->rep.begin(), v->rep.end(), 0);
    ten_t zt, x;
    if (!alloc(v, k_z, T, hl, W, zt))
        return "latent copy";
    for (uint32_t c = 0; c < k_z; c++)
        if (cudaMemcpy2DAsync(zt.p + QML_CAST(uint64_t, c) * T * hl * W, QML_CAST(size_t, hl) * W * 4, z + (QML_CAST(uint64_t, c) * T * H + r0) * W,
                              QML_CAST(size_t, H) * W * 4, QML_CAST(size_t, hl) * W * 4, T, cudaMemcpyHostToDevice, v->st) != cudaSuccess)
            return "latent copy";
    scale_k<<<grid_of(zt.n()), 256, 0, v->st>>>(zt.p, zt.n() / k_z, v->sd, v->mn);
    std::string why = run_conv(v, v->post, zt, x, nullptr);
    drop(v, zt);
    const uint32_t TO = 1 + 4 * (T - 1), HO = 8 * H, WO = 8 * W;
    const uint64_t FO = QML_CAST(uint64_t, HO) * WO;
    uint32_t at = 0;
    for (uint32_t i = 0; i < T && why.empty(); i++)
    {
        ten_t ch, o;
        if (!alloc(v, k_z, 1, hl, W, ch))
            why = "device memory";
        if (why.empty())
            fcopy(v, x.p, T, i, ch.p, 1, 0, 1, k_z, QML_CAST(uint64_t, hl) * W);
        if (why.empty())
            why = decode_chunk(v, ch, o);
        drop(v, ch);
        if (why.empty() && cudaStreamSynchronize(v->st) != cudaSuccess)
            why = std::string("latent frame ") + std::to_string(i) + ": " + cudaGetErrorString(cudaGetLastError());
        if (why.empty() && (o.c != 3 || o.h != 8 * hl || o.w != WO || at + o.t > TO))
            why = "decoder output shape";
        if (why.empty())
        {
            clamp_k<<<grid_of(o.n()), 256, 0, v->st>>>(o.p, o.n());
            for (uint32_t c = 0; c < 3; c++)
                cudaMemcpy2DAsync(out.data() + (QML_CAST(uint64_t, c) * TO + at) * FO + QML_CAST(uint64_t, 8 * r0) * WO, FO * 4, o.p + QML_CAST(uint64_t, c) * o.t * o.frame(),
                                  o.frame() * 4, o.frame() * 4, o.t, cudaMemcpyDeviceToHost, v->st);
            at += o.t;
        }
        drop(v, o);
    }
    drop(v, x);
    for (ten_t & c : v->cache)
        drop(v, c);
    if (why.empty() && (cudaStreamSynchronize(v->st) != cudaSuccess || cudaGetLastError() != cudaSuccess))
        return std::string("kernels: ") + cudaGetErrorString(cudaGetLastError());
    if (why.empty() && at != TO)
        why = "frames";
    return why;
}
} // namespace

//------------------------------------------------------------
//Func : vae_decode
//  in: v; z; T, H, W; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_decode(vae_dec * v, const float * z, uint32_t T, uint32_t H, uint32_t W, std::vector<float> & out)
{
    if (!v || !z || !T || !H || !W)
        return "arguments";
    if (v->h3)
    {
        uint32_t pad = 0;
        std::vector<std::vector<float>> clips(h3_plan(T, pad));
        if (clips.empty())
            return "too few latent frames";
        std::vector<float> zq;
        h3_prep(v->h3, z, QML_CAST(size_t, T) * H * W, zq);
        const std::string why = h3_run(v->device, v->st, v->h3, zq, T, H, W, 0, 1, clips);
        if (!why.empty())
            return why;
        h3_join(clips, T, pad, H * kh_ps, W * kh_ps, out);
        return "";
    }
    out.assign(3ull * (1 + 4 * (T - 1)) * (8ull * H) * (8ull * W), 0.f);
    return decode_rows(v, z, T, H, W, 0, H, out);
}

//------------------------------------------------------------
//Func : vae_decode_split
//  in: v0, v1; z; T, H, W; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_decode_split(vae_dec * v0, vae_dec * v1, const float * z, uint32_t T, uint32_t H, uint32_t W, std::vector<float> & out)
{
    // kind h3: the clips shared out (v0 the even ones, v1 the odd ones), joined on the host
    if (v0 && v1 && v0->h3 && v1->h3)
    {
        if (v0->device == v1->device || !z || !T || !H || !W)
            return "arguments (two decoders on two GPUs)";
        uint32_t pad = 0;
        std::vector<std::vector<float>> clips(h3_plan(T, pad));
        if (clips.empty())
            return "too few latent frames";
        std::vector<float> zq;
        h3_prep(v0->h3, z, QML_CAST(size_t, T) * H * W, zq);
        std::string why[2];
        std::thread t1([&]() { why[1] = h3_run(v1->device, v1->st, v1->h3, zq, T, H, W, 1, 2, clips); });
        why[0] = h3_run(v0->device, v0->st, v0->h3, zq, T, H, W, 0, 2, clips);
        t1.join();
        for (const std::string & w : why)
            if (!w.empty())
                return w;
        h3_join(clips, T, pad, H * kh_ps, W * kh_ps, out);
        return "";
    }
    if (!v0 || !v1 || v0 == v1 || v0->device == v1->device || !z || !T || !H || H % 2 || !W)
        return "arguments (two decoders on two GPUs, an even latent height)";
    vae_dec * v[2] = { v0, v1 };
    for (int g = 0; g < 2; g++)
    {
        int can = 0;
        cudaSetDevice(v[g]->device);
        if (cudaDeviceCanAccessPeer(&can, v[g]->device, v[1 - g]->device) != cudaSuccess || !can)
            return "peer access between the two GPUs";
        cudaDeviceEnablePeerAccess(v[1 - g]->device, 0);
        cudaGetLastError();   // already enabled is no failure
        // the tensors come from the device's default memory pool (cudaMallocAsync): the other GPU reads them only with the
        // pool's access granted (peer access alone does not cover pool memory)
        cudaMemPool_t pool = nullptr;
        cudaMemAccessDesc ad{};
        ad.location.type = cudaMemLocationTypeDevice, ad.location.id = v[1 - g]->device, ad.flags = cudaMemAccessFlagsProtReadWrite;
        if (cudaDeviceGetDefaultMemPool(&pool, v[g]->device) != cudaSuccess || cudaMemPoolSetAccess(pool, &ad, 1) != cudaSuccess)
            return "memory pool access for the other GPU";
        if ((!v[g]->ev_ready && cudaEventCreateWithFlags(&v[g]->ev_ready, cudaEventDisableTiming) != cudaSuccess) ||
            (!v[g]->ev_read && cudaEventCreateWithFlags(&v[g]->ev_read, cudaEventDisableTiming) != cudaSuccess))
            return "events";
    }
    out.assign(3ull * (1 + 4 * (T - 1)) * (8ull * H) * (8ull * W), 0.f);
    vae_pair q;
    std::string why[2];
    for (int g = 0; g < 2; g++)
        v[g]->pair = &q, v[g]->half = g;
    std::thread th([&] {
        why[1] = decode_rows(v[1], z, T, H, W, H / 2, H / 2, out);
        if (!why[1].empty())
            give_up(&q);
    });
    why[0] = decode_rows(v[0], z, T, H, W, 0, H / 2, out);
    if (!why[0].empty())
        give_up(&q);
    th.join();
    for (int g = 0; g < 2; g++)
        v[g]->pair = nullptr, v[g]->half = 0;
    return why[0].empty() ? why[1] : why[0];
}

//------------------------------------------------------------
//Func : vae_encode
//  in: v; rgb; H, W; mean (out); stdv (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_encode(vae_dec * v, const uint8_t * rgb, uint32_t H, uint32_t W, std::vector<float> & mean, std::vector<float> & stdv)
{
    if (!v || !v->h3)
        return "vae_encode: kind h3 only (MiniMax-H3's VAE)";
    if (!rgb || !H || !W || H % ke_ratio || W % ke_ratio)
        return "vae_encode: the image's height and width must be multiples of 16";
    if (cudaSetDevice(v->device) != cudaSuccess)
        return "device";
    std::string why;
    if (!v->h3e)
        why = he_open(v->dir, v->st, &v->h3e);
    if (!why.empty())
        return why;
    // the pipeline's pixel convention (ImageNet mean / std), as encode_vae_condition normalizes before the VAE
    constexpr float pm[3] = { 0.485f, 0.456f, 0.406f }, ps[3] = { 0.229f, 0.224f, 0.225f };
    uint8_t * drgb = nullptr;
    const size_t nb = QML_CAST(size_t, H) * W * 3;
    if (cudaMallocAsync(&drgb, nb, v->st) != cudaSuccess || cudaMemcpyAsync(drgb, rgb, nb, cudaMemcpyHostToDevice, v->st) != cudaSuccess)
        return "device memory (image)";
    std::vector<uint32_t> ys, yo, xs, xo;
    he_split(H, ys, yo);
    he_split(W, xs, xo);
    const uint32_t th = std::min(ke_tile, H), tw = std::min(ke_tile, W), lh = th / ke_ratio, lw = tw / ke_ratio, C = 2 * kh_z;
    std::vector<std::vector<std::vector<float>>> tiles(ys.size(), std::vector<std::vector<float>>(xs.size()));
    for (size_t i = 0; i < ys.size() && why.empty(); i++)
        for (size_t j = 0; j < xs.size() && why.empty(); j++)
        {
            float * x = nullptr;
            if (cudaMallocAsync(&x, 3ull * th * tw * 4, v->st) != cudaSuccess)
            {
                why = "device memory (tile)";
                break;
            }
            const uint64_t n = 3ull * th * tw;
            he_crop_k<<<QML_CAST(uint32_t, (n + 255) / 256), 256, 0, v->st>>>(drgb, W, ys[i], xs[j], th, tw, pm[0], pm[1], pm[2], ps[0], ps[1], ps[2], x);
            why = he_tile(v->h3e, v->st, x, th, tw, tiles[i][j]);
        }
    cudaFreeAsync(drgb, v->st);
    cudaStreamSynchronize(v->st);
    if (!why.empty())
        return why;
    // stitch as the release's _stitch_tiles: each tile blended with the tile above and the tile to its left (as they came
    // from the encoder), its overlaps with the next ones cut, the rows joined
    const uint32_t Hl = H / ke_ratio, Wl = W / ke_ratio;
    std::vector<float> mom(QML_CAST(size_t, C) * Hl * Wl);
    uint32_t y0 = 0;
    for (size_t i = 0; i < ys.size(); i++)
    {
        uint32_t x0 = 0, rows = 0;
        for (size_t j = 0; j < xs.size(); j++)
        {
            std::vector<float> t = tiles[i][j];
            if (i > 0)
                he_blend(tiles[i - 1][j], lh, lw, t, lh, lw, C, yo[i - 1] / ke_ratio, true);
            if (j > 0)
                he_blend(tiles[i][j - 1], lh, lw, t, lh, lw, C, xo[j - 1] / ke_ratio, false);
            const uint32_t kh = i + 1 < ys.size() ? lh - yo[i] / ke_ratio : lh, kw = j + 1 < xs.size() ? lw - xo[j] / ke_ratio : lw;
            for (uint32_t c = 0; c < C; c++)
                for (uint32_t y = 0; y < kh; y++)
                    memcpy(&mom[(QML_CAST(size_t, c) * Hl + y0 + y) * Wl + x0], &t[(QML_CAST(size_t, c) * lh + y) * lw], kw * 4ull);
            x0 += kw, rows = kh;
        }
        y0 += rows;
    }
    if (y0 != Hl)
        return "vae_encode: tiles do not cover the image";
    // the posterior (DiagonalGaussianDistribution): mean, and std = exp(0.5 x clamp(logvar, -30, 20))
    const size_t n = QML_CAST(size_t, kh_z) * Hl * Wl;
    mean.assign(mom.begin(), mom.begin() + QML_CAST(ptrdiff_t, n));
    stdv.resize(n);
    for (size_t i = 0; i < n; i++)
        stdv[i] = std::exp(0.5f * std::min(20.0f, std::max(-30.0f, mom[n + i])));
    return "";
}
