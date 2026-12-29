// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/dflash2/qml_dflash2.cu — the DFlash-2 drafter (qml_dflash2.h). The block pass as llama.cpp's
// llama_model_dflash::graph_base::build_layers with build_dflash2_conv and build_dflash2_selector (src/models/dflash.cpp,
// dflash2.cpp), the injection as build_inject, the walk as common_speculative_impl_draft_dflash2::draft (greedy): the
// weight matmuls on the device set's int8 kernel (qml_device_ops i8_gemm, the prefill pass's) or qml_tensor_matvec, the
// norms on qml_tensor_rmsnorm; RoPE (NeoX), the convolutions, attention over the context rows and the block, the top-k and
// the largest logit here.

#include "qml/qml_platform.h"
#include "engine/dflash2/qml_dflash2.h"
#include "model/gguf/qml_gguf_file.h"
#include "tensor/qml_tensor.h"
#include "device/qml_device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

namespace
{
const uint32_t k_topk_max = 32;          // candidates per position the walk takes at most
const uint32_t k_blocks = 4;             // blocks of a proposal pass at most (dflash2_draft)
const uint32_t k_inject_rows = 256;      // rows of one injection call (the int8 rows' buffer)
const uint32_t k_parts = 64;             // slices of a logits row the top-k / argmax first stage takes (one block each)

//------------------------------------------------------------
//Type : w_t — one weight on the device
//------------------------------------------------------------
struct w_t
{
    int      type = 0;
    void *   d = nullptr;
    size_t   nb1 = 0;
    uint32_t n = 0, K = 0;
    bool     i8 = false;                 // the device set's int8 kernel takes it
};

//------------------------------------------------------------
//Type : layer_t — one drafter layer
//------------------------------------------------------------
struct layer_t
{
    w_t     wq, wk, wv, wo, gate, up, down, aproj, fproj;
    float * attn_norm = nullptr, * ffn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr;
    float * abase = nullptr, * fbase = nullptr;    // [2 sides][kernel][E]
};
} // namespace

//------------------------------------------------------------
//Type : dflash2 — the drafter
//------------------------------------------------------------
struct dflash2
{
    dflash2_target_t t;
    cudaStream_t st = nullptr;
    const qml_device_ops_t * ops = nullptr;
    uint32_t E = 0, L = 0, HQ = 0, HKV = 0, D = 0, F = 0, B = 16, KS = 2, GS = 16, R = 256, TOPK = 16, W = 0, n_tap = 0;
    float eps = 1e-5f, rope_base = 10000.0f;
    uint32_t causal = 0;                              // dflash.attention.causal: a block's row reads the block's rows up to its own
    int32_t mask_id = -1;
    std::vector<uint32_t> taps;
    std::vector<layer_t> layers;
    w_t fc, sel_hidden;
    float * enc_norm = nullptr, * out_norm = nullptr;
    std::vector<uint16_t> sel_prev, sel_next;       // host [n_vocab][R] bf16 (the walk's tables)
    // context rows: per slot [L][W][HKV * D] K and V, the position of each window entry (-1: none)
    uint32_t n_slots = 0;
    std::vector<float *> kc, vc;
    std::vector<int32_t *> tag;
    // buffers
    float * h = nullptr, * xn = nullptr, * xc = nullptr, * o = nullptr, * q = nullptr, * kb = nullptr, * vb = nullptr, * att = nullptr;
    float * dyn = nullptr, * g = nullptr, * u = nullptr, * logits = nullptr, * sel = nullptr;
    float * fi = nullptr, * gi = nullptr, * ki = nullptr, * vi = nullptr;  // injection rows (fc out, its norm, K, V)
    int8_t * xq = nullptr;
    float * xd = nullptr, * xs = nullptr;
    uint32_t xq_rows = 0, xq_k = 0;
    int32_t * ids = nullptr, * cand = nullptr, * ti = nullptr;
    float * tv = nullptr;                             // top-k first stage [rows][k_parts][TOPK]
    float * cval = nullptr;
    void * pin = nullptr;                             // pinned host staging
    std::vector<void *> owned;
};

namespace
{
//------------------------------------------------------------
//Func : bf16_f32
//  in: x — bf16 bits
// out: value
//------------------------------------------------------------
inline float bf16_f32(uint16_t x)
{
    uint32_t u = QML_CAST(uint32_t, x) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

//------------------------------------------------------------
//Func : scale_rows_k — out[r][c] *= s[ids[r]]
//------------------------------------------------------------
__global__ void scale_rows_k(float * x, uint32_t E, const int32_t * ids, const float * s)
{
    const uint32_t r = blockIdx.y;
    const float f = s[ids[r]];
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < E; c += gridDim.x * blockDim.x)
        x[QML_CAST(size_t, r) * E + c] *= f;
}

//------------------------------------------------------------
//Func : add_k — a += b over n values
//------------------------------------------------------------
__global__ void add_k(float * a, const float * b, size_t n)
{
    for (size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(size_t, gridDim.x) * blockDim.x)
        a[i] = a[i] + b[i];
}

//------------------------------------------------------------
//Func : swiglu_k — g = silu(g) * u (ggml_silu: x / (1 + exp(-x)))
//------------------------------------------------------------
__global__ void swiglu_k(float * g, const float * u, size_t n)
{
    for (size_t i = QML_CAST(size_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(size_t, gridDim.x) * blockDim.x)
    {
        const float x = g[i];
        g[i] = x / (1.0f + expf(-x)) * u[i];
    }
}

//------------------------------------------------------------
//Func : conv_k
//build_dflash2_conv of one side over a block of T rows: out[t][c] = sum over taps k < KS of (dyn[t][g + G (k + KS side)] +
//base[c + E (k + KS side)]) x[t - k][c] (rows before the block's first add nothing), g = c / GS
//------------------------------------------------------------
__global__ void conv_k(const float * x, const float * dyn, uint32_t dyn_rs, const float * base, uint32_t E, uint32_t G, uint32_t GS,
                       uint32_t KS, uint32_t side, float * out)
{
    const uint32_t t = blockIdx.y;
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < E; c += gridDim.x * blockDim.x)
    {
        const uint32_t gi = c / GS;
        float acc = 0.0f;
        for (uint32_t k = 0; k < KS && k <= t; k++)
        {
            const float w = dyn[QML_CAST(size_t, t) * dyn_rs + gi + G * (k + KS * side)] + base[c + QML_CAST(size_t, E) * (k + KS * side)];
            const float term = w * x[QML_CAST(size_t, t - k) * E + c];
            acc = k ? acc + term : term;
        }
        out[QML_CAST(size_t, t) * E + c] = acc;
    }
}

//------------------------------------------------------------
//Func : rope_neox_k
//RoPE (NeoX: dims i and i + D / 2) of rows [T][H][D] at positions pos0 + t: angle pos * base^(-2i / D)
//------------------------------------------------------------
__global__ void rope_neox_k(float * x, uint32_t H, uint32_t D, int32_t pos0, float base)
{
    const uint32_t t = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;
    if (i >= D / 2)
        return;
    float * r = x + (QML_CAST(size_t, t) * H + hh) * D;
    const float th = QML_CAST(float, pos0 + QML_CAST(int32_t, t)) * powf(base, -2.0f * QML_CAST(float, i) / QML_CAST(float, D));
    float sn, cs;
    sincosf(th, &sn, &cs);
    const float x0 = r[i], x1 = r[i + D / 2];
    r[i] = x0 * cs - x1 * sn;
    r[i + D / 2] = x0 * sn + x1 * cs;
}

//------------------------------------------------------------
//Func : store_k — rows of K and V at positions pos0 + t into the window entries (pos mod W) of one layer
//------------------------------------------------------------
__global__ void store_k(const float * k, const float * v, uint32_t n, float * kc, float * vc, uint32_t W, int32_t pos0)
{
    const uint32_t t = blockIdx.y;
    const size_t at = QML_CAST(size_t, QML_CAST(uint32_t, pos0 + QML_CAST(int32_t, t)) % W) * n;
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x)
        kc[at + c] = k[QML_CAST(size_t, t) * n + c], vc[at + c] = v[QML_CAST(size_t, t) * n + c];
}

__global__ void tag_k(int32_t * tag, uint32_t W, int32_t pos0, uint32_t T)
{
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t < T; t += gridDim.x * blockDim.x)
        tag[QML_CAST(uint32_t, pos0 + QML_CAST(int32_t, t)) % W] = pos0 + QML_CAST(int32_t, t);
}

//------------------------------------------------------------
//Func : attn_k
//one query row i (position n + i) and head: the context rows at positions n + i - W + 1 .. n - 1 found in the window, then
//the block's B rows (causal: those up to row i), each key's score q . k / sqrt(D), softmax, the V rows' sum; 4 warps, each its keys with an
//online softmax, merged at the end. D = 128 (lane: 4 values)
//------------------------------------------------------------
__global__ void __launch_bounds__(128) attn_k(const float * q, const float * kc, const float * vc, const int32_t * tag, uint32_t W, const float * kb,
                                              const float * vb, uint32_t B, uint32_t HQ, uint32_t HKV, int32_t n, float scale, float * out, uint32_t causal)
{
    const uint32_t i = blockIdx.y, hq = blockIdx.x, hk = hq / (HQ / HKV), lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const uint32_t D = 128, kvw = HKV * D;
    const float4 qv = *QML_PTR_CAST(const float4 *, q + (QML_CAST(size_t, i) * HQ + hq) * D + lane * 4);
    float m = -FLT_MAX, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    auto take = [&](const float * kr, const float * vr) {
        const float4 kv = *QML_PTR_CAST(const float4 *, kr + lane * 4);
        float s = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        for (int o = 16; o; o >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        const float mn = fmaxf(m, s), c = expf(m - mn), p = expf(s - mn);
        const float4 vv = *QML_PTR_CAST(const float4 *, vr + lane * 4);
        a0 = a0 * c + p * vv.x, a1 = a1 * c + p * vv.y, a2 = a2 * c + p * vv.z, a3 = a3 * c + p * vv.w;
        l = l * c + p, m = mn;
    };
    const int32_t qp = n + QML_CAST(int32_t, i), lo = max(0, qp - QML_CAST(int32_t, W) + 1);
    for (int32_t p = lo + QML_CAST(int32_t, wi); p < n; p += 4)
    {
        const uint32_t e = QML_CAST(uint32_t, p) % W;
        if (tag[e] != p)
            continue;
        take(kc + QML_CAST(size_t, e) * kvw + hk * D, vc + QML_CAST(size_t, e) * kvw + hk * D);
    }
    if (causal)                                                    // the block's rows up to the query's own
        B = i + 1;
    for (uint32_t j = wi; j < B; j += 4)
        take(kb + QML_CAST(size_t, j) * kvw + hk * D, vb + QML_CAST(size_t, j) * kvw + hk * D);
    __shared__ float sm[4], sl[4], sa[4][128];
    if (lane == 0)
        sm[wi] = m, sl[wi] = l;
    sa[wi][lane * 4] = a0, sa[wi][lane * 4 + 1] = a1, sa[wi][lane * 4 + 2] = a2, sa[wi][lane * 4 + 3] = a3;
    __syncthreads();
    const float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float den = 0.0f, num = 0.0f;
    for (int w = 0; w < 4; w++)
    {
        const float c = sl[w] > 0.0f ? expf(sm[w] - M) : 0.0f;
        den += sl[w] * c, num += sa[w][threadIdx.x] * c;
    }
    out[(QML_CAST(size_t, i) * HQ + hq) * D + threadIdx.x] = den > 0.0f ? num / den : 0.0f;
}

//------------------------------------------------------------
//Func : best_insert
//a value into a thread's best K (sorted, larger first; equal values: the smaller index first)
//------------------------------------------------------------
template <uint32_t K>
__device__ __forceinline__ void best_insert(float (&bv)[K], int32_t (&bi)[K], float v, int32_t i)
{
    if (!(v > bv[K - 1] || (v == bv[K - 1] && i < bi[K - 1])))
        return;
    uint32_t k = K - 1;
    while (k > 0 && (v > bv[k - 1] || (v == bv[k - 1] && i < bi[k - 1])))
    {
        bv[k] = bv[k - 1], bi[k] = bi[k - 1];
        k--;
    }
    bv[k] = v, bi[k] = i;
}

//------------------------------------------------------------
//Func : block_best
//the block's K best of its threads' lists (each sorted): K rounds, each the largest head of the lists by a tree reduction
//(ties: the smaller index); written by thread 0 to idx / val [K]
//------------------------------------------------------------
template <uint32_t K>
__device__ void block_best(const float (&bv)[K], const int32_t (&bi)[K], int32_t * idx, float * val)
{
    __shared__ float hv[256];
    __shared__ int32_t hi[256];
    __shared__ uint32_t hw[256];
    uint32_t head = 0;
    for (uint32_t k = 0; k < K; k++)
    {
        hv[threadIdx.x] = head < K ? bv[head] : -FLT_MAX;
        hi[threadIdx.x] = head < K ? bi[head] : INT32_MAX;
        hw[threadIdx.x] = threadIdx.x;
        __syncthreads();
        for (uint32_t s = blockDim.x / 2; s; s >>= 1)
        {
            if (threadIdx.x < s)
            {
                const uint32_t o = threadIdx.x + s;
                if (hv[o] > hv[threadIdx.x] || (hv[o] == hv[threadIdx.x] && hi[o] < hi[threadIdx.x]))
                    hv[threadIdx.x] = hv[o], hi[threadIdx.x] = hi[o], hw[threadIdx.x] = hw[o];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0)
            idx[k] = hi[0], val[k] = hv[0];
        if (threadIdx.x == hw[0])
            head++;
        __syncthreads();
    }
}

//------------------------------------------------------------
//Func : topk_part_k
//stage 1 of a row's K largest values: block (row, part) the best K of its slice of the row into tmp [row][part][K]
//------------------------------------------------------------
template <uint32_t K>
__global__ void __launch_bounds__(256) topk_part_k(const float * x, uint32_t n, uint32_t rs, int32_t * ti, float * tv)
{
    const uint32_t P = gridDim.y, per = (n + P - 1) / P, c0 = blockIdx.y * per, c1 = min(n, c0 + per);
    const float * r = x + QML_CAST(size_t, blockIdx.x) * rs;
    float bv[K];
    int32_t bi[K];
    for (uint32_t k = 0; k < K; k++)
        bv[k] = -FLT_MAX, bi[k] = INT32_MAX;
    for (uint32_t c = c0 + threadIdx.x; c < c1; c += blockDim.x)
        best_insert<K>(bv, bi, r[c], QML_CAST(int32_t, c));
    const size_t o = (QML_CAST(size_t, blockIdx.x) * P + blockIdx.y) * K;
    block_best<K>(bv, bi, ti + o, tv + o);
}

//------------------------------------------------------------
//Func : topk_merge_k
//stage 2: block row merges the P parts' K best into idx / val [row][out_rs]
//------------------------------------------------------------
template <uint32_t K>
__global__ void __launch_bounds__(256) topk_merge_k(const int32_t * ti, const float * tv, uint32_t P, int32_t * idx, float * val, uint32_t out_rs)
{
    float bv[K];
    int32_t bi[K];
    for (uint32_t k = 0; k < K; k++)
        bv[k] = -FLT_MAX, bi[k] = INT32_MAX;
    const size_t o = QML_CAST(size_t, blockIdx.x) * P * K;
    for (uint32_t c = threadIdx.x; c < P * K; c += blockDim.x)
        best_insert<K>(bv, bi, tv[o + c], ti[o + c]);
    block_best<K>(bv, bi, idx + QML_CAST(size_t, blockIdx.x) * out_rs, val + QML_CAST(size_t, blockIdx.x) * out_rs);
}

//------------------------------------------------------------
//Func : grid_of — blocks of 256 threads for n values (at most 4096)
//------------------------------------------------------------
inline unsigned grid_of(size_t n)
{
    return QML_CAST(unsigned, std::min<size_t>(4096, (n + 255) / 256));
}

//------------------------------------------------------------
//Func : mm
//out[t] = W x[t] for T rows: the device set's int8 kernel (int8 codes of the rows first), else qml_tensor_matvec in calls of
//QML_TENSOR_MV_MAX_S rows. A proposal's products (prop) go to the device set's several-row matvec where it takes them
//(H200, 16 rows, 19,968 x 6,656 Q4_K: 115 us with the int8 kernel, 50 with it)
//  in: d; w; x, x_rs; T; out, out_rs; prop — 1: the proposals' own pass (the result only proposes: any order of the sums)
// out: 0 / -1
//------------------------------------------------------------
int mm(dflash2 * d, const w_t & w, const float * x, size_t x_rs, uint32_t T, float * out, size_t out_rs, bool prop = false)
{
    if (w.i8)
    {
        if (T > d->xq_rows || w.K > d->xq_k)
            return -1;
        qml_tensor_quant_t qp{};
        qp.x = x, qp.x_rs = x_rs, qp.S = T, qp.K = w.K, qp.q = d->xq, qp.d = d->xd, qp.s = d->xs;
        if (qml_tensor_quant_rows(&qp, d->st) != QML_TENSOR_OK)
            return -1;
        if (prop && d->ops->mvq_rows_supported && d->ops->mvq_rows)
        {
            qml_tensor_mv_t p{};
            p.w_type = w.type, p.w = w.d, p.nb1 = w.nb1, p.n_out = w.n, p.K = w.K, p.S = T, p.xq = d->xq, p.xd = d->xd, p.xs = d->xs;
            p.out = out, p.out_rs = out_rs, p.op = QML_TENSOR_MV_STORE;
            if (d->ops->mvq_rows_supported(&p))
                return d->ops->mvq_rows(&p, d->st) == QML_TENSOR_OK ? 0 : -1;
        }
        qml_device_i8_gemm_t g{ w.type, w.d, w.nb1, w.n, w.K, d->xq, d->xd, T, out, out_rs, d->xs, 1u };
        return d->ops->i8_gemm(&g, d->st) == QML_TENSOR_OK ? 0 : -1;
    }
    for (uint32_t s0 = 0; s0 < T; s0 += QML_TENSOR_MV_MAX_S)
    {
        qml_tensor_mv_t p{};
        p.w_type = w.type, p.w = w.d, p.nb1 = w.nb1, p.n_out = w.n, p.K = w.K, p.S = std::min<uint32_t>(QML_TENSOR_MV_MAX_S, T - s0);
        p.x = x + s0 * x_rs, p.x_rs = x_rs, p.out = out + s0 * out_rs, p.out_rs = out_rs, p.op = QML_TENSOR_MV_STORE;
        if (p.w_type != QML_TENSOR_T_F32 && p.w_type != QML_TENSOR_T_F16 && p.w_type != QML_TENSOR_T_BF16)
        {
            // quantized without the int8 kernel: codes per call
            qml_tensor_quant_t qp{};
            qp.x = p.x, qp.x_rs = x_rs, qp.S = p.S, qp.K = w.K, qp.q = d->xq, qp.d = d->xd, qp.s = d->xs;
            if (qml_tensor_quant_rows(&qp, d->st) != QML_TENSOR_OK)
                return -1;
            p.x = nullptr, p.xq = d->xq, p.xd = d->xd, p.xs = d->xs;
        }
        if (qml_tensor_matvec(&p, d->st) != QML_TENSOR_OK)
            return -1;
    }
    return 0;
}

//------------------------------------------------------------
//Func : dev_alloc — device memory kept by the drafter
//------------------------------------------------------------
template <typename T> T * dev_alloc(dflash2 * d, size_t n)
{
    void * p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess)
        return nullptr;
    d->owned.push_back(p);
    return QML_PTR_CAST(T *, p);
}
} // namespace

//------------------------------------------------------------
//Func : dflash2_close
//------------------------------------------------------------
void dflash2_close(dflash2 * d)
{
    if (!d)
        return;
    for (void * p : d->owned)
        cudaFree(p);
    if (d->pin)
        cudaFreeHost(d->pin);
    delete d;
}

//------------------------------------------------------------
//Func : dflash2_open
//------------------------------------------------------------
dflash2 * dflash2_open(const char * path, const dflash2_target_t & t, uint32_t n_slots, uint32_t max_rows, cudaStream_t st, std::string & err)
{
    char why[256] = {};
    qml_gguf_t * gg = qml_gguf_read(path, why, sizeof why);
    if (!gg)
    {
        err = std::string("--draft-model ") + path + ": " + why;
        return nullptr;
    }
    dflash2 * d = new dflash2;
    d->t = t, d->st = st, d->n_slots = n_slots;
    int dev = 0;
    cudaGetDevice(&dev);
    d->ops = qml_device_ops(dev);
    auto fail = [&](const std::string & m) -> dflash2 * {
        err = std::string("--draft-model ") + path + ": " + m;
        qml_gguf_free(gg);
        dflash2_close(d);
        return nullptr;
    };
    auto u32 = [&](const char * k, uint32_t def) -> uint32_t {
        const int64_t i = qml_gguf_find_key(gg, k);
        return i < 0 ? def : qml_gguf_get_val_u32(gg, i);
    };
    auto f32 = [&](const char * k, float def) -> float {
        const int64_t i = qml_gguf_find_key(gg, k);
        return i < 0 ? def : qml_gguf_get_val_f32(gg, i);
    };
    const int64_t ka = qml_gguf_find_key(gg, "general.architecture");
    if (ka < 0 || strcmp(qml_gguf_get_val_str(gg, ka), "dflash") != 0)
        return fail("not a DFlash drafter (general.architecture dflash)");
    d->E = u32("dflash.embedding_length", 0), d->L = u32("dflash.block_count", 0), d->HQ = u32("dflash.attention.head_count", 0);
    d->HKV = u32("dflash.attention.head_count_kv", 0), d->D = u32("dflash.attention.key_length", 0), d->F = u32("dflash.feed_forward_length", 0);
    d->B = u32("dflash.block_size", 16), d->KS = u32("dflash.conv_kernel_size", 0), d->GS = u32("dflash.conv_group_size", 0);
    d->R = u32("dflash.selector_rank", 0), d->TOPK = u32("dflash.selector_top_k", 0), d->W = u32("dflash.attention.sliding_window", 0);
    d->eps = f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f), d->rope_base = f32("dflash.rope.freq_base", 10000.0f);
    const int64_t kc = qml_gguf_find_key(gg, "dflash.attention.causal");
    d->causal = kc >= 0 && qml_gguf_get_val_bool(gg, kc) ? 1u : 0u;
    const int64_t km = qml_gguf_find_key(gg, "tokenizer.ggml.mask_token_id");
    d->mask_id = km < 0 ? -1 : QML_CAST(int32_t, qml_gguf_get_val_u32(gg, km));
    if (d->E != t.n_embd || !d->L || !d->HQ || !d->HKV || d->D != 128 || d->HQ % d->HKV || !d->F || d->B < 2 || d->B > 64 || !d->KS || !d->GS ||
        d->E % d->GS || !d->R || !d->TOPK || d->TOPK > k_topk_max || d->TOPK != 16 || d->mask_id < 0 || QML_CAST(uint32_t, d->mask_id) >= t.n_vocab)
        return fail("a DFlash-2 drafter of this target (hidden size, heads of 128, block, convolution, selector of top 16, mask token)");
    if (!d->W)
        d->W = 1u << 20;                                            // no window: positions up to the context
    d->W = std::min<uint32_t>(d->W, 1u << 16);
    {
        const int64_t kt = qml_gguf_find_key(gg, "dflash.target_layers");
        if (kt < 0 || qml_gguf_get_kv_type(gg, kt) != QML_GGUF_TYPE_ARRAY)
            return fail("dflash.target_layers missing");
        const size_t n = qml_gguf_get_arr_n(gg, kt);
        const int at = qml_gguf_get_arr_type(gg, kt);
        const void * a = qml_gguf_get_arr_data(gg, kt);
        for (size_t i = 0; i < n; i++)
        {
            const int64_t v = at == QML_GGUF_TYPE_INT32 ? QML_PTR_CAST(const int32_t *, a)[i] : at == QML_GGUF_TYPE_UINT32 ? QML_CAST(int64_t, QML_PTR_CAST(const uint32_t *, a)[i]) : -1;
            if (v < 0 || QML_CAST(uint32_t, v) >= t.n_layer || (!d->taps.empty() && QML_CAST(uint32_t, v) <= d->taps.back()))
                return fail("dflash.target_layers: ascending layers of the target");
            d->taps.push_back(QML_CAST(uint32_t, v));
        }
        d->n_tap = QML_CAST(uint32_t, d->taps.size());
        if (!d->n_tap)
            return fail("dflash.target_layers empty");
    }
    // tensors by name
    std::map<std::string, int64_t> byname;
    for (int64_t i = 0; i < qml_gguf_get_n_tensors(gg); i++)
        byname[qml_gguf_get_tensor_name(gg, i)] = i;
    const int fd = open(path, O_RDONLY);
    if (fd < 0)
        return fail("open");
    const size_t data0 = qml_gguf_get_data_offset(gg);
    std::vector<uint8_t> buf;
    auto read_t = [&](int64_t i) -> bool {
        const size_t n = qml_gguf_get_tensor_size(gg, i), off = data0 + qml_gguf_get_tensor_offset(gg, i);
        buf.resize(n);
        for (size_t done = 0; done < n;)
        {
            const ssize_t r = pread(fd, buf.data() + done, n - done, QML_CAST(off_t, off + done));
            if (r <= 0)
                return false;
            done += QML_CAST(size_t, r);
        }
        return true;
    };
    std::string miss;
    auto weight = [&](const std::string & name, uint32_t n_out, uint32_t K) -> w_t {
        w_t w;
        auto it = byname.find(name);
        if (it == byname.end())
        {
            miss = name;
            return w;
        }
        const int64_t * ne = qml_gguf_get_tensor_ne(gg, it->second);
        if (QML_CAST(uint32_t, ne[0]) != K || QML_CAST(uint32_t, ne[1]) != n_out || !read_t(it->second))
        {
            miss = name + " (shape)";
            return w;
        }
        w.type = qml_gguf_get_tensor_type(gg, it->second), w.n = n_out, w.K = K, w.nb1 = buf.size() / n_out;
        // BF16 matrices (the convolutions' and the selector's projections) as Q8_0 where the int8 kernel takes them: one read of
        // the weights for the block's rows instead of two matvec calls (the drafter's values only; the model checks them)
        if (w.type == QML_TENSOR_T_BF16 && K % 32 == 0 && d->ops && d->ops->i8_supported && d->ops->i8_supported(QML_TENSOR_T_Q8_0, n_out, K) &&
            (K / 32 * 34) % 16 == 0)
        {
            std::vector<uint8_t> q8(QML_CAST(size_t, n_out) * (K / 32) * 34);
            const uint16_t * src = QML_PTR_CAST(const uint16_t *, buf.data());
            for (size_t b = 0; b < QML_CAST(size_t, n_out) * (K / 32); b++)
            {
                float v[32], amax = 0.0f;
                for (int i = 0; i < 32; i++)
                    v[i] = bf16_f32(src[b * 32 + i]), amax = std::max(amax, fabsf(v[i]));
                const float dd = amax / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                const __half hd = __float2half(dd);
                memcpy(q8.data() + b * 34, &hd, 2);
                for (int i = 0; i < 32; i++)
                    q8[b * 34 + 2 + i] = QML_CAST(uint8_t, QML_CAST(int8_t, lrintf(v[i] * id)));
            }
            buf.swap(q8);
            w.type = QML_TENSOR_T_Q8_0, w.nb1 = buf.size() / n_out;
        }
        w.d = dev_alloc<uint8_t>(d, buf.size());
        if (!w.d || cudaMemcpy(w.d, buf.data(), buf.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        {
            miss = name + " (device memory)";
            return w;
        }
        w.i8 = d->ops && d->ops->i8_gemm && d->ops->i8_supported && !d->ops->i8_long_only && w.type != QML_TENSOR_T_BF16 && w.type != QML_TENSOR_T_F16 && w.type != QML_TENSOR_T_F32 &&
               d->ops->i8_supported(w.type, n_out, K) && w.nb1 % 16 == 0;
        return w;
    };
    auto vec = [&](const std::string & name, size_t n) -> float * {
        auto it = byname.find(name);
        if (it == byname.end() || qml_gguf_get_tensor_type(gg, it->second) != QML_TENSOR_T_F32 || qml_gguf_get_tensor_size(gg, it->second) != n * 4 ||
            !read_t(it->second))
        {
            miss = name;
            return nullptr;
        }
        float * p = dev_alloc<float>(d, n);
        if (!p || cudaMemcpy(p, buf.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            miss = name + " (device memory)";
        return p;
    };
    const uint32_t E = d->E, HQD = d->HQ * d->D, KVD = d->HKV * d->D, G = E / d->GS, P = 2 * d->KS * G;
    d->fc = weight("fc.weight", E, d->n_tap * E);
    d->enc_norm = vec("enc.output_norm.weight", E);
    d->out_norm = vec("output_norm.weight", E);
    d->sel_hidden = weight("selector_hidden.weight", d->R, E);
    d->layers.resize(d->L);
    for (uint32_t l = 0; l < d->L && miss.empty(); l++)
    {
        layer_t & y = d->layers[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        y.wq = weight(b + "attn_q.weight", HQD, E), y.wk = weight(b + "attn_k.weight", KVD, E), y.wv = weight(b + "attn_v.weight", KVD, E);
        y.wo = weight(b + "attn_output.weight", E, HQD);
        y.gate = weight(b + "ffn_gate.weight", d->F, E), y.up = weight(b + "ffn_up.weight", d->F, E), y.down = weight(b + "ffn_down.weight", E, d->F);
        y.aproj = weight(b + "attn_conv_proj.weight", P, E), y.fproj = weight(b + "ffn_conv_proj.weight", P, E);
        y.attn_norm = vec(b + "attn_norm.weight", E), y.ffn_norm = vec(b + "ffn_norm.weight", E);
        y.q_norm = vec(b + "attn_q_norm.weight", d->D), y.k_norm = vec(b + "attn_k_norm.weight", d->D);
        y.abase = vec(b + "attn_conv_base", QML_CAST(size_t, E) * d->KS * 2), y.fbase = vec(b + "ffn_conv_base", QML_CAST(size_t, E) * d->KS * 2);
    }
    // the walk's tables on the host
    for (int k = 0; k < 2 && miss.empty(); k++)
    {
        const char * name = k ? "selector_successor.weight" : "selector_predecessor.weight";
        auto it = byname.find(name);
        const size_t nv = QML_CAST(size_t, t.n_vocab) * d->R;
        const int ty = it == byname.end() ? -1 : QML_CAST(int, qml_gguf_get_tensor_type(gg, it->second));
        const bool q8 = ty == QML_TENSOR_T_Q8_0 && d->R % 32 == 0;
        if ((ty != QML_TENSOR_T_BF16 && !q8) || qml_gguf_get_tensor_size(gg, it->second) != (q8 ? nv / 32 * 34 : nv * 2) || !read_t(it->second))
        {
            miss = name;
            break;
        }
        std::vector<uint16_t> & v = k ? d->sel_next : d->sel_prev;
        if (q8)
        {
            // Q8_0 blocks (f16 scale, 32 codes) to bf16, rounded to nearest even
            v.resize(nv);
            for (size_t b = 0; b < nv / 32; b++)
            {
                const uint8_t * bk = buf.data() + b * 34;
                __half hf;
                memcpy(&hf, bk, 2);
                const float dl = __half2float(hf);
                for (int i = 0; i < 32; i++)
                {
                    const float f = dl * QML_CAST(float, QML_CAST(int8_t, bk[2 + i]));
                    uint32_t u;
                    memcpy(&u, &f, 4);
                    v[b * 32 + i] = QML_CAST(uint16_t, (u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                }
            }
            continue;
        }
        v.resize(buf.size() / 2);
        memcpy(v.data(), buf.data(), buf.size());
    }
    close(fd);
    if (!miss.empty())
        return fail("tensor " + miss);
    // context rows and buffers
    const uint32_t B = d->B, T = k_blocks * B, KX = std::max(d->n_tap * E, d->F);
    d->xq_rows = d->ops && d->ops->i8_rows ? d->ops->i8_rows(std::max<uint32_t>(k_inject_rows, T)) : std::max<uint32_t>(std::max<uint32_t>(k_inject_rows, T), QML_TENSOR_MV_MAX_S);
    d->xq_rows = std::max<uint32_t>(d->xq_rows, QML_TENSOR_MV_MAX_S), d->xq_k = KX;
    d->xq = dev_alloc<int8_t>(d, QML_CAST(size_t, d->xq_rows) * KX);
    d->xd = dev_alloc<float>(d, QML_CAST(size_t, d->xq_rows) * KX / 32), d->xs = dev_alloc<float>(d, QML_CAST(size_t, d->xq_rows) * KX / 32);
    d->h = dev_alloc<float>(d, QML_CAST(size_t, T) * E), d->xn = dev_alloc<float>(d, QML_CAST(size_t, T) * E);
    d->xc = dev_alloc<float>(d, QML_CAST(size_t, T) * E), d->o = dev_alloc<float>(d, QML_CAST(size_t, T) * E);
    d->q = dev_alloc<float>(d, QML_CAST(size_t, T) * HQD), d->att = dev_alloc<float>(d, QML_CAST(size_t, T) * HQD);
    d->kb = dev_alloc<float>(d, QML_CAST(size_t, T) * KVD), d->vb = dev_alloc<float>(d, QML_CAST(size_t, T) * KVD);
    d->dyn = dev_alloc<float>(d, QML_CAST(size_t, T) * P);
    d->g = dev_alloc<float>(d, QML_CAST(size_t, T) * d->F), d->u = dev_alloc<float>(d, QML_CAST(size_t, T) * d->F);
    d->logits = dev_alloc<float>(d, QML_CAST(size_t, B) * t.n_vocab), d->sel = dev_alloc<float>(d, QML_CAST(size_t, B) * d->R);
    d->fi = dev_alloc<float>(d, QML_CAST(size_t, k_inject_rows) * E);
    d->gi = dev_alloc<float>(d, QML_CAST(size_t, k_inject_rows) * E), d->ki = dev_alloc<float>(d, QML_CAST(size_t, k_inject_rows) * KVD);
    d->vi = dev_alloc<float>(d, QML_CAST(size_t, k_inject_rows) * KVD);
    d->ti = dev_alloc<int32_t>(d, QML_CAST(size_t, B) * k_parts * d->TOPK), d->tv = dev_alloc<float>(d, QML_CAST(size_t, B) * k_parts * d->TOPK);
    d->ids = dev_alloc<int32_t>(d, T), d->cand = dev_alloc<int32_t>(d, QML_CAST(size_t, B) * d->TOPK), d->cval = dev_alloc<float>(d, QML_CAST(size_t, B) * d->TOPK);
    const size_t pin_bytes = std::max<size_t>(QML_CAST(size_t, B) * (d->TOPK * 8 + d->R * 4 + 4), QML_CAST(size_t, B) * E * 4);
    if (cudaMallocHost(&d->pin, pin_bytes) != cudaSuccess)
        d->pin = nullptr;
    const size_t ctx = QML_CAST(size_t, d->L) * d->W * KVD;
    for (uint32_t s = 0; s < n_slots; s++)
    {
        d->kc.push_back(dev_alloc<float>(d, ctx)), d->vc.push_back(dev_alloc<float>(d, ctx)), d->tag.push_back(dev_alloc<int32_t>(d, d->W));
        if (!d->kc.back() || !d->vc.back() || !d->tag.back())
            break;
        cudaMemset(d->tag.back(), 0xff, QML_CAST(size_t, d->W) * 4);
    }
    (void) max_rows;
    if (!d->xq || !d->xd || !d->xs || !d->h || !d->xn || !d->xc || !d->o || !d->q || !d->att || !d->kb || !d->vb || !d->dyn || !d->g || !d->u || !d->logits ||
        !d->sel || !d->ti || !d->tv || !d->fi || !d->gi || !d->ki || !d->vi || !d->ids || !d->cand || !d->cval || !d->pin || d->kc.size() != n_slots || !d->kc.back() || !d->vc.back() || !d->tag.back())
        return fail("device memory for the drafter's buffers");
    qml_gguf_free(gg);
    return d;
}

const uint32_t * dflash2_layers(const dflash2 * d, uint32_t * n)
{
    *n = d->n_tap;
    return d->taps.data();
}

uint32_t dflash2_block(const dflash2 * d)
{
    return d->B;
}

void dflash2_reset(dflash2 * d, uint32_t slot)
{
    if (d && slot < d->n_slots)
        cudaMemsetAsync(d->tag[slot], 0xff, QML_CAST(size_t, d->W) * 4, d->st);
}

//------------------------------------------------------------
//Func : dflash2_inject
//------------------------------------------------------------
int dflash2_inject(dflash2 * d, uint32_t slot, int32_t pos0, uint32_t T, const float * feat, size_t feat_rs, std::string & err)
{
    if (slot >= d->n_slots || pos0 < 0)
        return err = "drafter: slot or position", -1;
    const uint32_t E = d->E, KVD = d->HKV * d->D;
    // only the last W rows can be read
    if (T > d->W)
    {
        feat += QML_CAST(size_t, T - d->W) * feat_rs, pos0 += QML_CAST(int32_t, T - d->W), T = d->W;
    }
    for (uint32_t r0 = 0; r0 < T; r0 += k_inject_rows)
    {
        const uint32_t n = std::min(k_inject_rows, T - r0);
        const int32_t p0 = pos0 + QML_CAST(int32_t, r0);
        if (mm(d, d->fc, feat + QML_CAST(size_t, r0) * feat_rs, feat_rs, n, d->fi, E) != 0 ||
            qml_tensor_rmsnorm(d->fi, E, n, E, d->enc_norm, d->eps, d->gi, E, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK)
            return err = "drafter: injection fc", -1;
        for (uint32_t l = 0; l < d->L; l++)
        {
            const layer_t & y = d->layers[l];
            if (mm(d, y.wk, d->gi, E, n, d->ki, KVD) != 0 || mm(d, y.wv, d->gi, E, n, d->vi, KVD) != 0 ||
                qml_tensor_rmsnorm(d->ki, d->D, n * d->HKV, d->D, y.k_norm, d->eps, d->ki, d->D, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK)
                return err = "drafter: injection K / V", -1;
            rope_neox_k<<<dim3(d->HKV, n), 64, 0, d->st>>>(d->ki, d->HKV, d->D, p0, d->rope_base);
            const size_t lo = QML_CAST(size_t, l) * d->W * KVD;
            store_k<<<dim3(4, n), 256, 0, d->st>>>(d->ki, d->vi, KVD, d->kc[slot] + lo, d->vc[slot] + lo, d->W, p0);
        }
        tag_k<<<1, 256, 0, d->st>>>(d->tag[slot], d->W, p0, n);
    }
    if (cudaGetLastError() != cudaSuccess)
        return err = "drafter: injection kernels", -1;
    return 0;
}

namespace
{
//------------------------------------------------------------
//Func : mix64
//the splitmix64 finalizer (as qml_tensor_sample.cu's draw)
//  in: z
// out: mixed bits
//------------------------------------------------------------
uint64_t mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

//------------------------------------------------------------
//Func : draw_candidate
//the candidate with the largest score / temperature - log(-log(u)) of those inside top-p, u the target's random number for
//the token at that position (qml_tensor_sample.cu)
//  in: id, score — [K] candidates (id < 0: none); sp — temperature, top_p, seed; pos — the position of the row the target
//      draws at
// out: the token id, or -1
//------------------------------------------------------------
int32_t draw_candidate(const int32_t * id, const float * score, uint32_t K, const qml_sampling_params_t & sp, int32_t pos)
{
    const uint64_t base = mix64(sp.seed ^ mix64(QML_CAST(uint64_t, QML_CAST(uint32_t, pos))));
    double w[k_topk_max], m = -1.0e300, z = 0.0;
    for (uint32_t k = 0; k < K; k++)
        if (id[k] >= 0)
            m = std::max(m, QML_CAST(double, score[k]));
    for (uint32_t k = 0; k < K; k++)
        w[k] = id[k] >= 0 ? (QML_CAST(double, score[k]) - m) / QML_CAST(double, sp.temperature) : -1.0e300, z += id[k] >= 0 ? exp(w[k]) : 0.0;
    double best = -1.0e300;
    int32_t bt = -1;
    for (uint32_t k = 0; k < K; k++)
    {
        if (id[k] < 0)
            continue;
        double above = 0.0;                                    // top-p: kept while the mass above it is below p
        for (uint32_t q = 0; q < K; q++)
            above += id[q] >= 0 && w[q] > w[k] ? exp(w[q]) : 0.0;
        if (sp.top_p < 1.0f && above > 0.0 && above >= QML_CAST(double, sp.top_p) * z)
            continue;
        const uint64_t h = mix64(base ^ (QML_CAST(uint64_t, id[k]) * 0xD1B54A32D192ED03ull));
        const double u = (QML_CAST(double, h >> 11) + 0.5) * 0x1.0p-53, s = w[k] - log(-log(u));
        if (s > best)
            best = s, bt = id[k];
    }
    return bt;
}
} // namespace

//------------------------------------------------------------
//Func : dflash2_draft
//------------------------------------------------------------
int dflash2_draft(dflash2 * d, uint32_t S, const uint32_t * slot, const int32_t * anchor, const int32_t * pos, const qml_sampling_params_t * const * sampling, uint32_t n,
                  int32_t * const * out, std::string & err, float * const * conf)
{
    if (S == 0 || S > k_blocks || n == 0 || n > d->B - 1 || S * n > d->B)
        return err = "drafter: arguments", -1;
    for (uint32_t s = 0; s < S; s++)
        if (slot[s] >= d->n_slots || anchor[s] < 0)
            return err = "drafter: arguments", -1;
    const uint32_t E = d->E, B = d->causal ? n + 1 : d->B, T = S * B, HQD = d->HQ * d->D, KVD = d->HKV * d->D, G = E / d->GS, P = 2 * d->KS * G, V = d->t.n_vocab;
    // the blocks: the anchor, then masks (causal: only the rows read, the ones after change nothing)
    int32_t * hid = QML_PTR_CAST(int32_t *, d->pin);
    for (uint32_t i = 0; i < T; i++)
        hid[i] = i % B ? d->mask_id : anchor[i / B];
    if (cudaMemcpyAsync(d->ids, hid, T * 4, cudaMemcpyHostToDevice, d->st) != cudaSuccess)
        return err = "drafter: ids", -1;
    qml_tensor_embed_t em{};
    em.table_type = d->t.tok_type, em.table = d->t.tok, em.nb1 = d->t.tok_nb1, em.n_vocab = V, em.E = E, em.n = T, em.ids = d->ids, em.scale = 1.0f, em.out = d->h;
    if (qml_tensor_embed_rows(&em, d->st) != QML_TENSOR_OK)
        return err = "drafter: token rows", -1;
    if (d->t.tok_scale)
        scale_rows_k<<<dim3(8, T), 256, 0, d->st>>>(d->h, E, d->ids, d->t.tok_scale);
    const float scale = 1.0f / sqrtf(QML_CAST(float, d->D));
    const size_t BE = QML_CAST(size_t, B) * E;                      // values of a block
    for (uint32_t l = 0; l < d->L; l++)
    {
        const layer_t & y = d->layers[l];
        const size_t lo = QML_CAST(size_t, l) * d->W * KVD;
        // attention: norm, convolution in, Q / K / V, head norms, RoPE, attention, output, convolution out, residual
        if (qml_tensor_rmsnorm(d->h, E, T, E, y.attn_norm, d->eps, d->xn, E, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK ||
            mm(d, y.aproj, d->xn, E, T, d->dyn, P, true) != 0)
            return err = "drafter: attention norm", -1;
        for (uint32_t s = 0; s < S; s++)
            conv_k<<<dim3(8, B), 256, 0, d->st>>>(d->xn + s * BE, d->dyn + QML_CAST(size_t, s) * B * P, P, y.abase, E, G, d->GS, d->KS, 0, d->xc + s * BE);
        if (mm(d, y.wq, d->xc, E, T, d->q, HQD, true) != 0 || mm(d, y.wk, d->xc, E, T, d->kb, KVD, true) != 0 || mm(d, y.wv, d->xc, E, T, d->vb, KVD, true) != 0 ||
            qml_tensor_rmsnorm(d->q, d->D, T * d->HQ, d->D, y.q_norm, d->eps, d->q, d->D, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK ||
            qml_tensor_rmsnorm(d->kb, d->D, T * d->HKV, d->D, y.k_norm, d->eps, d->kb, d->D, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK)
            return err = "drafter: Q / K / V", -1;
        for (uint32_t s = 0; s < S; s++)
        {
            const size_t qo = QML_CAST(size_t, s) * B * HQD, ko = QML_CAST(size_t, s) * B * KVD;
            rope_neox_k<<<dim3(d->HQ, B), 64, 0, d->st>>>(d->q + qo, d->HQ, d->D, pos[s], d->rope_base);
            rope_neox_k<<<dim3(d->HKV, B), 64, 0, d->st>>>(d->kb + ko, d->HKV, d->D, pos[s], d->rope_base);
            attn_k<<<dim3(d->HQ, B), 128, 0, d->st>>>(d->q + qo, d->kc[slot[s]] + lo, d->vc[slot[s]] + lo, d->tag[slot[s]], d->W, d->kb + ko, d->vb + ko, B, d->HQ, d->HKV,
                                                      pos[s], scale, d->att + qo, d->causal);
        }
        if (mm(d, y.wo, d->att, HQD, T, d->o, E, true) != 0)
            return err = "drafter: attention output", -1;
        for (uint32_t s = 0; s < S; s++)
            conv_k<<<dim3(8, B), 256, 0, d->st>>>(d->o + s * BE, d->dyn + QML_CAST(size_t, s) * B * P, P, y.abase, E, G, d->GS, d->KS, 1, d->xc + s * BE);
        add_k<<<grid_of(S * BE), 256, 0, d->st>>>(d->h, d->xc, S * BE);
        // FFN: norm, convolution in, gate / up / down, convolution out, residual
        if (qml_tensor_rmsnorm(d->h, E, T, E, y.ffn_norm, d->eps, d->xn, E, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK ||
            mm(d, y.fproj, d->xn, E, T, d->dyn, P, true) != 0)
            return err = "drafter: FFN norm", -1;
        for (uint32_t s = 0; s < S; s++)
            conv_k<<<dim3(8, B), 256, 0, d->st>>>(d->xn + s * BE, d->dyn + QML_CAST(size_t, s) * B * P, P, y.fbase, E, G, d->GS, d->KS, 0, d->xc + s * BE);
        if (mm(d, y.gate, d->xc, E, T, d->g, d->F, true) != 0 || mm(d, y.up, d->xc, E, T, d->u, d->F, true) != 0)
            return err = "drafter: FFN gate / up", -1;
        swiglu_k<<<grid_of(QML_CAST(size_t, T) * d->F), 256, 0, d->st>>>(d->g, d->u, QML_CAST(size_t, T) * d->F);
        if (mm(d, y.down, d->g, d->F, T, d->o, E, true) != 0)
            return err = "drafter: FFN down", -1;
        for (uint32_t s = 0; s < S; s++)
            conv_k<<<dim3(8, B), 256, 0, d->st>>>(d->o + s * BE, d->dyn + QML_CAST(size_t, s) * B * P, P, y.fbase, E, G, d->GS, d->KS, 1, d->xc + s * BE);
        add_k<<<grid_of(S * BE), 256, 0, d->st>>>(d->h, d->xc, S * BE);
    }
    // the final norm (t_embd), the target's output layer on rows 1 .. n of each block, their top-k; the selector's gate of those rows
    const uint32_t nr = S * n;                                      // the blocks' rows one after another
    for (uint32_t s = 0; s < S; s++)
        if (qml_tensor_rmsnorm(d->h + s * BE + E, E, n, E, d->out_norm, d->eps, d->xn + QML_CAST(size_t, s) * n * E, E, QML_TENSOR_T_F32, d->st) != QML_TENSOR_OK)
            return err = "drafter: final norm", -1;
    w_t ow;
    ow.type = d->t.out_type, ow.d = QML_CONST_CAST(void *, d->t.out), ow.nb1 = d->t.out_nb1, ow.n = V, ow.K = E;
    ow.i8 = d->ops && d->ops->i8_gemm && d->ops->i8_supported && !d->ops->i8_long_only && d->ops->i8_supported(ow.type, V, E) && ow.nb1 % 16 == 0;
    if (mm(d, ow, d->xn, E, nr, d->logits, V, true) != 0 || mm(d, d->sel_hidden, d->xn, E, nr, d->sel, d->R, true) != 0)
        return err = "drafter: logits", -1;
    topk_part_k<16><<<dim3(nr, k_parts), 256, 0, d->st>>>(d->logits, V, V, d->ti, d->tv);
    topk_merge_k<16><<<nr, 256, 0, d->st>>>(d->ti, d->tv, k_parts, d->cand, d->cval, d->TOPK);
    uint8_t * hp = QML_PTR_CAST(uint8_t *, d->pin);
    int32_t * hc = QML_PTR_CAST(int32_t *, hp);
    float * hv = QML_PTR_CAST(float *, hp + QML_CAST(size_t, d->B) * d->TOPK * 4);
    float * hs = QML_PTR_CAST(float *, hp + QML_CAST(size_t, d->B) * d->TOPK * 8);
    if (cudaMemcpyAsync(hc, d->cand, QML_CAST(size_t, nr) * d->TOPK * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
        cudaMemcpyAsync(hv, d->cval, QML_CAST(size_t, nr) * d->TOPK * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
        cudaMemcpyAsync(hs, d->sel, QML_CAST(size_t, nr) * d->R * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess ||
        cudaStreamSynchronize(d->st) != cudaSuccess)
        return err = "drafter: candidates to the host", -1;
    // the walk (greedy, or with a temperature drawn: draw_candidate): position i's score of candidate k after the chosen token p of position i - 1 (the anchor for i = 1):
    // successor[cand_k] . (predecessor[p] * gate_i) + its logit (the output rows' factor divided out)
    const uint32_t K = d->TOPK, Rk = d->R;
    const float inv = d->t.out_scale != 0.0f ? 1.0f / d->t.out_scale : 1.0f;
    std::vector<float> cond(Rk);
    float sc[k_topk_max];
    int32_t prev = 0;
    for (uint32_t i = 0; i < nr; i++)
    {
        if (i % n == 0)
            prev = anchor[i / n];
        const uint16_t * pr = d->sel_prev.data() + QML_CAST(size_t, prev) * Rk;
        const float * gt = hs + QML_CAST(size_t, i) * Rk;
        for (uint32_t r = 0; r < Rk; r++)
            cond[r] = bf16_f32(pr[r]) * gt[r];
        float best = -FLT_MAX;
        int32_t bt = -1;
        for (uint32_t k = 0; k < K; k++)
        {
            const int32_t c = hc[i * K + k];
            sc[k] = -FLT_MAX;
            if (c < 0 || QML_CAST(uint32_t, c) >= V)
            {
                hc[i * K + k] = -1;
                continue;
            }
            const uint16_t * sr = d->sel_next.data() + QML_CAST(size_t, c) * Rk;
            float s = 0.0f;
            for (uint32_t r = 0; r < Rk; r++)
                s += bf16_f32(sr[r]) * cond[r];
            s += hv[i * K + k] * inv;
            sc[k] = s;
            if (s > best)
                best = s, bt = c;
        }
        const qml_sampling_params_t & sp = *sampling[i / n];
        if (bt >= 0 && sp.temperature > 0.0f)
            bt = draw_candidate(hc + i * K, sc, K, sp, pos[i / n] + QML_CAST(int32_t, i % n));
        if (bt < 0)
            return err = "drafter: no candidate", -1;
        out[i / n][i % n] = bt, prev = bt;
        if (conf)
        {
            double z = 0.0, w = 0.0;
            for (uint32_t k = 0; k < K; k++)
                if (hc[i * K + k] >= 0)
                {
                    const double e = exp(QML_CAST(double, sc[k]) - QML_CAST(double, best));
                    z += e, w += hc[i * K + k] == bt ? e : 0.0;
                }
            conf[i / n][i % n] = QML_CAST(float, w / z);
        }
    }
    return 0;
}

//------------------------------------------------------------
//Func : dflash2_argmax
//------------------------------------------------------------
int dflash2_argmax(dflash2 * d, const float * h, uint32_t rows, int32_t * ids, std::string & err)
{
    const uint32_t E = d->E, V = d->t.n_vocab;
    if (rows == 0 || rows > d->B)
        return err = "drafter: rows", -1;
    w_t out;
    out.type = d->t.out_type, out.d = QML_CONST_CAST(void *, d->t.out), out.nb1 = d->t.out_nb1, out.n = V, out.K = E;
    out.i8 = d->ops && d->ops->i8_gemm && d->ops->i8_supported && !d->ops->i8_long_only && d->ops->i8_supported(out.type, V, E) && out.nb1 % 16 == 0;
    if (cudaMemcpyAsync(d->xn, h, QML_CAST(size_t, rows) * E * 4, cudaMemcpyHostToDevice, d->st) != cudaSuccess ||
        mm(d, out, d->xn, E, rows, d->logits, V) != 0)
        return err = "drafter: target logits", -1;
    topk_part_k<1><<<dim3(rows, k_parts), 256, 0, d->st>>>(d->logits, V, V, d->ti, d->tv);
    topk_merge_k<1><<<rows, 256, 0, d->st>>>(d->ti, d->tv, k_parts, d->ids, d->cval, 1);
    if (cudaMemcpyAsync(ids, d->ids, rows * 4, cudaMemcpyDeviceToHost, d->st) != cudaSuccess || cudaStreamSynchronize(d->st) != cudaSuccess)
        return err = "drafter: target ids", -1;
    return 0;
}
