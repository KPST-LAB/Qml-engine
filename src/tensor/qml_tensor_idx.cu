// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_idx.cu — the indexer of a sparse attention layer with one key a token (Mistral 5, docs/MODEL-MISTRAL5.md):
// which KV rows a query attends to once its context is longer than the layer's row budget. Three steps: the token's key
// (layer norm, e4m3 values of one power-of-two scale) into the token row, the scores of a query row against every key of its
// slot, and the budget's highest scores as ascending KV row numbers (qml_attention_t.sel).
//   score(j) = s_k(j) sum_h w_h relu(q_h . k_j), w_h = weights_h s_q(h) / sqrt(128 heads)
// Every value depends on its (query, key) pair alone and equal scores take the lower row first, so a row's selection does not
// depend on the other rows of the step, on where the prompt was cut, or on prefill versus decode.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
namespace
{
constexpr int k_dim = 128;                 // values of a key and of a query head
constexpr int k_heads = 8;                 // query heads of the score kernel's tile
constexpr uint32_t k_split = 256;          // keys of one score block (an identity block of the KV pool)

//------------------------------------------------------------
//Func : row_at
//  in: p; slot; row — KV row
// out: byte offset of the row's key from the pool (as qml_attention_t's rows, then idx_off)
//------------------------------------------------------------
__device__ inline uint64_t row_at(const qml_tensor_idx_t & p, uint32_t slot, uint32_t row)
{
    const uint64_t r = p.blk ? QML_CAST(uint64_t, p.blk[QML_CAST(uint64_t, slot) * p.blk_per_slot + row / k_split]) + row % k_split : row;
    return (p.blk ? 0 : slot * p.span) + r * p.bpt + p.idx_off;
}

//------------------------------------------------------------
//Func : scale_of
//the scale of 128 values: the largest magnitude over 448 (e4m3's largest value), up to a power of two
//  in: mx — largest magnitude
// out: the scale, 0 for all-zero values
//------------------------------------------------------------
__device__ inline float scale_of(float mx)
{
    const float s = __fdiv_rn(mx, 448.0f);
    if (!(s > 0.0f))
        return 0.0f;
    uint32_t u = __float_as_uint(fmaxf(s, 1.17549435e-38f));
    if (u & 0x7fffffu)
        u = (u & 0x7f800000u) + 0x800000u;
    return __uint_as_float(u);
}

//------------------------------------------------------------
//Func : e4m3_of
//  in: v — value over its scale
// out: its e4m3 code: clamped to +-448, rounded to the nearest (ties to even), steps of 2^-9 below 2^-6
//------------------------------------------------------------
__device__ inline uint32_t e4m3_of(float v)
{
    const uint32_t sign = __float_as_uint(v) >> 31 << 7;
    const float a = fminf(fabsf(v), 448.0f);
    if (a < 0.015625f)
        return sign | QML_CAST(uint32_t, __float2int_rn(a * 512.0f));
    const uint32_t u = __float_as_uint(a);
    return sign | (((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - 960u);
}

//------------------------------------------------------------
//Func : half2_of
//  in: b — two e4m3 codes (low byte first)
// out: their values as f16 (exact: the 7 value bits read as an f16's, times 2^8)
//------------------------------------------------------------
__device__ inline __half2 half2_of(uint32_t b)
{
    const uint32_t u = ((b & 0x7fu) << 7) | ((b & 0x80u) << 8) | ((b & 0x7f00u) << 15) | ((b & 0x8000u) << 16);
    return __hmul2(*QML_PTR_CAST(const __half2 *, &u), __floats2half2_rn(256.0f, 256.0f));
}

//------------------------------------------------------------
//Func : idx_put_k
//one block a row: k's layer norm (fp32, its result rounded to bf16), the scale, the e4m3 values and the scale into the token row
//(144 bytes, the last 12 zero)
//  in: p; k — [rows][k_rs]; wn, bn — [128]; eps; tok — [rows][3]: slot, KV row
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_dim) idx_put_k(const qml_tensor_idx_t p, const float * k, uint32_t k_rs, const float * wn, const float * bn, float eps,
                                                   const int32_t * tok)
{
    __shared__ float part[k_dim / 32];
    __shared__ __align__(16) uint8_t out[144];
    const int t = threadIdx.x;
    const float w = wn[t], b = bn[t];
    qml_tensor_griddep_wait();
    const uint32_t r = blockIdx.x;
    const float v = k[QML_CAST(uint64_t, r) * k_rs + t];
    // the four warps' sums in order
    const auto sum = [&](float x) {
        const float s = warp_sum(x);
        if ((t & 31) == 0)
            part[t >> 5] = s;
        __syncthreads();
        const float a = part[0] + part[1] + part[2] + part[3];
        __syncthreads();
        return a;
    };
    const float mean = sum(v) * (1.0f / k_dim), c = v - mean;
    const float var = sum(c * c) * (1.0f / k_dim);
    const float n = __bfloat162float(__float2bfloat16_rn(c * rsqrtf(var + eps) * w + b));
    float mx = fabsf(n);
    for (int s = 1; s < 32; s <<= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
    if ((t & 31) == 0)
        part[t >> 5] = mx;
    __syncthreads();
    const float sc = scale_of(fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3])));
    out[t] = QML_CAST(uint8_t, sc > 0.0f ? e4m3_of(__fdiv_rn(n, sc)) : 0u);
    if (t < 4)
        QML_PTR_CAST(uint32_t *, out + k_dim)[t] = t == 0 ? __float_as_uint(sc) : 0u;
    __syncthreads();
    if (t < 9)
        QML_PTR_CAST(uint4 *, QML_PTR_CAST(char *, p.pool) + row_at(p, QML_CAST(uint32_t, tok[3 * r]), QML_CAST(uint32_t, tok[3 * r + 1])))[t] =
            QML_PTR_CAST(const uint4 *, out)[t];
}

//------------------------------------------------------------
//Func : idx_score_k
//one block per (query row, 256 keys): the row's query heads (p.heads, up to 8; the others zero) as e4m3 values (as idx_put_k's scale and rounding, no norm), the
//dot products of 16 keys by 8 heads a tile (fp32 sums of exact f16 products, a warp two tiles), then each key's heads summed
//in one order
//  in: p; q — [rows][q_rs]: 8 heads of 128; w — [rows][w_rs]: 8 weights; dev — [rows][2]: slot, last KV row; out — [rows][out_rs]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(k_split) idx_score_k(const qml_tensor_idx_t p, const float * q, uint32_t q_rs, const float * w, uint32_t w_rs,
                                                       const uint32_t * dev, float * out, uint32_t out_rs)
{
    __shared__ __align__(16) uint8_t ks[k_split][k_dim];
    __shared__ float sk[k_split];
    __shared__ __align__(16) __half qh[k_heads][k_dim];
    __shared__ float wh[k_heads];
    const uint32_t r = blockIdx.x, z = blockIdx.y, t = threadIdx.x, lane = t & 31, wp = t >> 5;
    qml_tensor_griddep_wait();
    const uint32_t slot = dev[2 * r], last = dev[2 * r + 1], k0 = z * k_split;
    if (k0 > last)
        return;
    const char * base = QML_PTR_CAST(const char *, p.pool) + row_at(p, slot, k0);
    uint4 kv[k_dim / 16];
#pragma unroll
    for (uint32_t c = 0; c < k_dim / 16; c++)                              // (a thread one key: its bytes in flight together)
        kv[c] = k0 + t <= last ? QML_PTR_CAST(const uint4 *, base + QML_CAST(uint64_t, t) * p.bpt)[c] : make_uint4(0, 0, 0, 0);
    const float s = k0 + t <= last ? *QML_PTR_CAST(const float *, base + QML_CAST(uint64_t, t) * p.bpt + k_dim) : 0.0f;
    // the query: head wp's values lane, lane + 32, ..
    float v[k_dim / 32], mx = 0.0f;
#pragma unroll
    for (int i = 0; i < k_dim / 32; i++)
        v[i] = wp < p.heads ? q[QML_CAST(uint64_t, r) * q_rs + wp * k_dim + i * 32 + lane] : 0.0f, mx = fmaxf(mx, fabsf(v[i]));
    const float wv = lane == 0 && wp < p.heads ? w[QML_CAST(uint64_t, r) * w_rs + wp] : 0.0f;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, i));
    const float sc = scale_of(mx);
#pragma unroll
    for (int i = 0; i < k_dim / 32; i++)
    {
        const uint32_t e = sc > 0.0f ? e4m3_of(__fdiv_rn(v[i], sc)) : 0u;
        qh[wp][i * 32 + lane] = __low2half(half2_of(e));
    }
    if (lane == 0)
        wh[wp] = wv * sc * (1.0f / 32.0f);                                 // sqrt(128 x 8) = 32 (the same factor for every key: with fewer heads the same order)
#pragma unroll
    for (uint32_t c = 0; c < k_dim / 16; c++)
        QML_PTR_CAST(uint4 *, ks[t])[c] = kv[c];
    sk[t] = s;
    __syncthreads();
    // mma m16n8k16: rows = 16 keys, columns = 8 heads
    const uint32_t g = lane >> 2, c2 = (lane & 3) * 2;
#pragma unroll
    for (uint32_t tile = 0; tile < 2; tile++)
    {
        const uint32_t kt = wp * 32 + tile * 16;
        if (k0 + kt > last)
            break;
        float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (uint32_t kk = 0; kk < k_dim; kk += 16)
        {
            const auto a = [&](uint32_t row, uint32_t col) {
                const __half2 v2 = half2_of(*QML_PTR_CAST(const uint16_t *, &ks[kt + row][kk + col]));
                return *QML_PTR_CAST(const uint32_t *, &v2);
            };
            const uint32_t a0 = a(g, c2), a1 = a(g + 8, c2), a2 = a(g, c2 + 8), a3 = a(g + 8, c2 + 8);
            const uint32_t b0 = *QML_PTR_CAST(const uint32_t *, &qh[g][kk + c2]), b1 = *QML_PTR_CAST(const uint32_t *, &qh[g][kk + c2 + 8]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
#pragma unroll
        for (uint32_t h = 0; h < 2; h++)
        {
            float x = __fmaf_rn(wh[c2 + 1], fmaxf(d[2 * h + 1], 0.0f), __fmul_rn(wh[c2], fmaxf(d[2 * h], 0.0f)));
            x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
            x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 2));
            const uint32_t key = kt + g + 8 * h;
            if ((lane & 3) == 0 && k0 + key <= last)
                out[QML_CAST(uint64_t, r) * out_rs + k0 + key] = __fmul_rn(sk[key], x);
        }
    }
}

constexpr int k_tw = 32;                   // warps of the selection block

//------------------------------------------------------------
//Func : order_of
//  in: f — score
// out: a number ordered as the scores are (both zeros equal)
//------------------------------------------------------------
__device__ inline uint32_t order_of(float f)
{
    const uint32_t u = __float_as_uint(f == 0.0f ? 0.0f : f);
    return u >> 31 ? ~u : u | 0x80000000u;
}

//------------------------------------------------------------
//Func : block_minmax
//the smallest and the largest of a block's numbers
//  in: lo, hi — this thread's smallest / largest (lo > hi: none); part — shared [k_tw][2]
// out: lo, hi — the block's (every thread; the block synchronized)
//------------------------------------------------------------
__device__ inline void block_minmax(uint32_t & lo, uint32_t & hi, uint32_t (*part)[2])
{
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const auto warp = [&] {
#pragma unroll
        for (int i = 1; i < 32; i <<= 1)
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, i)), hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, i));
    };
    warp();
    if (lane == 0)
        part[wp][0] = lo, part[wp][1] = hi;
    __syncthreads();
    lo = part[lane][0], hi = part[lane][1];                               // (k_tw = 32: a lane a warp)
    warp();
    __syncthreads();
}

//------------------------------------------------------------
//Func : idx_topk_k
//one block a query row: rows of at most k candidates take them all; else the k-th highest score, then the rows above it, and of
//the rows equal to it the first ones, written in ascending order (each warp a run of candidates, its place from the warps before).
//The k-th score: the candidates between the lowest and the highest one left counted in 256 equal steps (of the scores twice,
//from then on of their order numbers, which always ends), the step that holds the k-th kept, until one value is left
//  in: SM — the row's order numbers in shared memory (dynamic: s_rs of them), else read from scores every time; scores —
//      [rows][s_rs]; dev — [rows][2]: slot, last KV row; k; sel (out) — [rows][k]; dev_sel (out) — [rows][2]: slot, selected rows - 1
// out: none
//------------------------------------------------------------
template <bool SM>
__global__ void __launch_bounds__(k_tw * 32) idx_topk_k(const float * scores, uint32_t s_rs, const uint32_t * dev, uint32_t k, uint32_t * sel, uint32_t * dev_sel)
{
    static_assert(k_tw == 32, "a lane a warp in the block's sums");
    constexpr uint32_t k_bins = 256, k_first = 0x007fffffu, k_last = 0xff800000u;   // order numbers of -inf and +inf
    extern __shared__ uint32_t sm[];
    __shared__ uint32_t hist[k_bins], part[k_tw][2], got[2];
    qml_tensor_griddep_wait();
    const uint32_t r = blockIdx.x, t = threadIdx.x, lane = t & 31, wp = t >> 5, n = dev[2 * r + 1] + 1;
    uint32_t * o = sel + QML_CAST(uint64_t, r) * k;
    if (t == 0)
        dev_sel[2 * r] = dev[2 * r], dev_sel[2 * r + 1] = min(n, k) - 1;
    if (n <= k)
    {
        for (uint32_t i = t; i < n; i += k_tw * 32)
            o[i] = i;
        return;
    }
    const float * sc = scores + QML_CAST(uint64_t, r) * s_rs;
    const uint32_t per = ((n + 31) / 32 + k_tw - 1) / k_tw, i0 = wp * per * 32, i1 = min(i0 + per * 32, n);   // this warp's candidates
    uint32_t lo = ~0u, hi = 0u;
    for (uint32_t i = i0 + lane; i < i1; i += 128)
    {
        uint32_t v[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; j++)
            if (i + j * 32 < i1)
                v[j] = order_of(sc[i + j * 32]);
#pragma unroll
        for (uint32_t j = 0; j < 4; j++)
            if (i + j * 32 < i1)
            {
                lo = min(lo, v[j]), hi = max(hi, v[j]);
                if constexpr (SM)
                    sm[i + j * 32] = v[j];
            }
    }
    const auto at_ = [&](uint32_t i) {
        if constexpr (SM)
            return sm[i];
        else
            return order_of(sc[i]);
    };
    const auto score_of = [](uint32_t v) { return __uint_as_float(v >> 31 ? v & 0x7fffffffu : ~v); };
    if (t < k_bins)
        hist[t] = 0;
    block_minmax(lo, hi, part);
    uint32_t need = k;
    for (int pass = 0; lo < hi; pass++)
    {
        // a candidate's step: never lower for a higher score (each operation rounds in order), or for a higher order number
        const bool lin = pass < 2 && lo >= k_first && hi <= k_last;
        const float f0 = lin ? score_of(lo) : 0.0f, fs = lin ? __fdiv_rn(255.0f, __fsub_rn(score_of(hi), f0)) : 0.0f;
        const uint32_t bits = 32 - __clz(hi - lo), sh = bits > 8 ? bits - 8 : 0;
        const auto step_of = [&](uint32_t v) {
            return lin ? min(QML_CAST(uint32_t, __float2uint_rz(__fmul_rn(__fsub_rn(score_of(v), f0), fs))), k_bins - 1) : (v - lo) >> sh;
        };
        for (uint32_t i = i0 + lane; i < i1; i += 32)
        {
            const uint32_t v = at_(i);
            if (v >= lo && v <= hi)
                atomicAdd(&hist[step_of(v)], 1u);
        }
        __syncthreads();
        // the counts summed from the highest step down: 8 warps, 32 steps each
        const uint32_t b = k_bins - 1 - t;
        uint32_t c = t < k_bins ? hist[b] : 0u, up = c;
        if (t < k_bins)
        {
#pragma unroll
            for (int i = 1; i < 32; i <<= 1)
            {
                const uint32_t x = __shfl_up_sync(0xffffffffu, up, i);
                up += lane >= QML_CAST(uint32_t, i) ? x : 0u;
            }
            if (lane == 31)
                part[wp][0] = up;
        }
        __syncthreads();
        if (t < k_bins)
        {
#pragma unroll
            for (uint32_t i = 0; i < k_bins / 32; i++)
                up += i < wp ? part[i][0] : 0u;
            if (up >= need && up - c < need)
                got[0] = b, got[1] = need - (up - c);
            hist[b] = 0;
        }
        __syncthreads();
        const uint32_t d = got[0];
        need = got[1];
        uint32_t l2 = ~0u, h2 = 0u;
        for (uint32_t i = i0 + lane; i < i1; i += 32)
        {
            const uint32_t v = at_(i);
            if (v >= lo && v <= hi && step_of(v) == d)
                l2 = min(l2, v), h2 = max(h2, v);
        }
        lo = l2, hi = h2;
        __syncthreads();
        block_minmax(lo, hi, part);
    }
    // lo: the k-th highest score; need: how many of the rows equal to it are taken
    const uint32_t pre = lo;
    uint32_t gt = 0, eq = 0;
    for (uint32_t i = i0 + lane; i < i1; i += 32)
    {
        const uint32_t v = at_(i);
        gt += v > pre, eq += v == pre;
    }
    const auto sum = [](uint32_t v) {
#pragma unroll
        for (int i = 1; i < 32; i <<= 1)
            v += __shfl_xor_sync(0xffffffffu, v, i);
        return v;
    };
    gt = sum(gt), eq = sum(eq);
    if (lane == 0)
        part[wp][0] = gt, part[wp][1] = eq;
    __syncthreads();
    uint32_t eq0 = sum(lane < wp ? part[lane][1] : 0u);
    uint32_t at = sum(lane < wp ? part[lane][0] : 0u) + min(eq0, need);
    const uint32_t below = (1u << lane) - 1u;
    for (uint32_t i = i0 + lane; i < i0 + per * 32; i += 32)
    {
        const uint32_t v = i < i1 ? at_(i) : 0u;
        const uint32_t me = __ballot_sync(0xffffffffu, i < i1 && v == pre);
        const bool take = i < i1 && (v > pre || (v == pre && eq0 + __popc(me & below) < need));
        const uint32_t mt = __ballot_sync(0xffffffffu, take);
        if (take)
            o[at + __popc(mt & below)] = i;
        at += __popc(mt), eq0 += __popc(me);
    }
}

//------------------------------------------------------------
//Func : pool_ok
//  in: p
// out: true when the pool's layout is one the kernels read
//------------------------------------------------------------
bool pool_ok(const qml_tensor_idx_t * p)
{
    return p && p->pool && p->dim == k_dim && p->bpt && p->bpt % 16 == 0 && p->idx_off % 16 == 0 && p->idx_off + 144 <= p->bpt &&
           QML_PTR_CAST(uintptr_t, p->pool) % 16 == 0 && (p->blk ? p->blk_per_slot != 0 : p->span >= p->bpt && p->span % 16 == 0);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_idx_put
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_idx_put(const qml_tensor_idx_t * p, const float * k, uint32_t k_rs, uint32_t rows, const float * w, const float * b, float eps,
                                       const int32_t * tok, cudaStream_t st)
{
    if (!pool_ok(p) || !k || k_rs < k_dim || !rows || !w || !b || !tok)
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(idx_put_k, dim3(rows), dim3(k_dim), 0, st, *p, k, k_rs, w, b, eps, tok);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_idx_score
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_idx_score(const qml_tensor_idx_t * p, const float * q, uint32_t q_rs, const float * w, uint32_t w_rs, uint32_t rows,
                                         const uint32_t * dev, uint32_t max_rows, float * scores, uint32_t s_rs, cudaStream_t st)
{
    if (!pool_ok(p) || !p->heads || p->heads > k_heads || !q || q_rs < k_heads * k_dim || !w || w_rs < k_heads || !rows || !dev || !max_rows || !scores || s_rs < max_rows)
        return QML_TENSOR_E_ARG;
    qml_tensor_launch(idx_score_k, dim3(rows, (max_rows + k_split - 1) / k_split), dim3(k_split), 0, st, *p, q, q_rs, w, w_rs, dev, scores, s_rs);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_idx_topk
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_idx_topk(const float * scores, uint32_t s_rs, uint32_t rows, const uint32_t * dev, uint32_t k, uint32_t * sel, uint32_t * dev_sel,
                                        cudaStream_t st)
{
    if (!scores || !s_rs || !rows || !dev || !k || !sel || !dev_sel || dev == dev_sel)
        return QML_TENSOR_E_ARG;
    // the row in shared memory where the device allows a block that much (with 4 KiB for the counts)
    const size_t room = qml_tensor_per_device<size_t>([] {
        int id = 0, mx = 0;
        cudaGetDevice(&id);
        cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, id);
        const int b = std::min(mx, 132 * 1024) - 4096;
        return b > 0 && cudaFuncSetAttribute(idx_topk_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess ? QML_CAST(size_t, b) : QML_CAST(size_t, 0);
    });
    const size_t need = QML_CAST(size_t, s_rs) * 4;
    if (need <= room)
        qml_tensor_launch(idx_topk_k<true>, dim3(rows), dim3(k_tw * 32), need, st, scores, s_rs, dev, k, sel, dev_sel);
    else
        qml_tensor_launch(idx_topk_k<false>, dim3(rows), dim3(k_tw * 32), 0, st, scores, s_rs, dev, k, sel, dev_sel);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
