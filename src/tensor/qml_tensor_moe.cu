// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_moe.cu — expert matmuls of a prefill pass (tensor/qml_tensor.h, qml_tensor_moe_matmul).
//
// ggml runs a mixture-of-experts matmul on the quantized weights with 8-bit activations (MMQ); on B200 with Qwen3-30B-A3B
// that is about 5% of the GPU's bf16 rate. Here: each expert's rows are listed in token order (deterministic; on the device,
// only the row counts come back to the host). The experts with rows are sorted by row count and grouped in buckets of one padded size
// (a power of two at least the count, so padding stays below half); the rows are gathered in bf16 into
// [bucket][expert][padded rows][k], the used experts' weights converted to bf16 in the same order
// (qml_tensor_dequant_bf16_experts), and one batched GEMM per bucket with a fixed algorithm (qml_tensor_gemm_plan_create_batched)
// computes them; the rows go back to their slots. A row's result depends only on its token's input and its expert, not on
// the other tokens of the pass. BF16 weights are not converted: the GEMMs take the experts' weights where they are, by
// address arrays (qml_tensor_gemm_run_ptrs; the same bits as the converted copy, H200). In qml_tensor_moe_ffn
// an expert of more than k_gu_rows rows is padded to a multiple of k_gu_rows instead and its rows are cut in pieces of one
// row count (split_rows), so that one GEMM call computes the pieces of all experts.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_act.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <map>
#include <new>
#include <vector>

//------------------------------------------------------------
//Type : qml_tensor_moe — plans per weight shape and the pass buffers (grown on use)
//------------------------------------------------------------
struct qml_tensor_moe
{
    uint32_t                                                       max_tokens = 0;
    std::map<std::pair<uint64_t, uint32_t>, qml_tensor_gemm_plan_t *>  plans;   // (n << 32 | k, experts)
    std::map<std::pair<uint64_t, uint32_t>, qml_tensor_gemm_plan_t *>  pplans;  // the same for weights by address (BF16)
    void *                                                         ptrs_d = nullptr;   // address arrays of the BF16 GEMMs
    size_t                                                         ptrs_bytes = 0;
    std::vector<const void *>                                      ptrs_h;
    void *                                                         x = nullptr, * wb = nullptr, * c = nullptr, * wcopy = nullptr;
    size_t                                                         x_bytes = 0, wb_bytes = 0, c_bytes = 0, wcopy_bytes = 0;
    void *                                                         rexp = nullptr;   // expert of each X row (gpt-oss biases)
    void *                                                         stage = nullptr;  // expert cache: the uncached experts' rows of one matrix
    size_t                                                         stage_bytes = 0;
    std::vector<int32_t>                                           slot_h;           // stage_of: the cache's expert -> slot table read back
    size_t                                                         rexp_bytes = 0;
    int32_t *                                                      map_d = nullptr;   // [rows][2] (source, X row), then the expert order
    size_t                                                         map_n = 0;
    int32_t *                                                      ids_h = nullptr, * map_h = nullptr;   // pinned
    size_t                                                         ids_hn = 0, map_hn = 0;
    std::vector<uint32_t>                                          cnt;
    void *                                                         rank = nullptr;   // mark / base / row_of of the map built on the device
    size_t                                                         rank_bytes = 0;
    uint32_t *                                                     cnt_h = nullptr;  // pinned and mapped: rows_k writes the row counts
    size_t                                                         cnt_hn = 0;
    // qml_tensor_moe_ffn_t.peer_gpu: the other GPU's stream, its buffer of k_peer_slots experts, the event on this GPU's stream
    // it waits for (fork) and the one on its stream this stream waits for (join)
    int                                                            peer_dev = -1;
    cudaStream_t                                                   peer_st = nullptr;
    void *                                                         peer_buf = nullptr;
    size_t                                                         peer_bytes = 0;
    cudaEvent_t                                                    peer_fork = nullptr, peer_join = nullptr;
};

namespace
{
//------------------------------------------------------------
//Func : gather_k
//one block per listed row: X[dst] = bf16(input row of (token, slot) src)
//  in: map — [rows][2] (t * k_used + j, X row); k_used, k (multiple of 8); in, nb1, nb2, slots; x
// out: x
//------------------------------------------------------------
__global__ void gather_k(const int32_t * map, uint32_t k_used, uint32_t k, const char * in, size_t nb1, size_t nb2, uint32_t slots, __nv_bfloat16 * x)
{
    const int32_t v = map[2 * blockIdx.x], dst = map[2 * blockIdx.x + 1];
    const uint32_t t = QML_CAST(uint32_t, v) / k_used, j = QML_CAST(uint32_t, v) % k_used;
    const float * src = QML_PTR_CAST(const float *, in + QML_CAST(size_t, j % slots) * nb1 + QML_CAST(size_t, t) * nb2);
    __nv_bfloat16 * d = x + QML_CAST(size_t, dst) * k;
    const bool vec = (QML_PTR_CAST(uintptr_t, src) & 15) == 0;
    for (uint32_t c = threadIdx.x * 8; c < k; c += blockDim.x * 8)
    {
        float f[8];
        if (vec)
        {
            *QML_PTR_CAST(float4 *, f) = *QML_PTR_CAST(const float4 *, src + c);
            *QML_PTR_CAST(float4 *, f + 4) = *QML_PTR_CAST(const float4 *, src + c + 4);
        }
        else
            for (int i = 0; i < 8; i++)
                f[i] = src[c + i];
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            o[i] = __float2bfloat16_rn(f[i]);
        *QML_PTR_CAST(uint4 *, d + c) = *QML_PTR_CAST(const uint4 *, o);
    }
}

//------------------------------------------------------------
//Func : gather_bf_k
//gather_k for bf16 input rows (the values gather_k's conversion makes: copied as they are), one block per listed row
//  in: map; k_used, k (multiple of 8); in — bf16 rows k values apart (16-byte aligned); x
// out: x
//------------------------------------------------------------
__global__ void gather_bf_k(const int32_t * map, uint32_t k_used, uint32_t k, const __nv_bfloat16 * in, __nv_bfloat16 * x)
{
    const uint32_t t = QML_CAST(uint32_t, map[2 * blockIdx.x]) / k_used;
    const uint4 * src = QML_PTR_CAST(const uint4 *, in + QML_CAST(size_t, t) * k);
    uint4 * d = QML_PTR_CAST(uint4 *, x + QML_CAST(size_t, map[2 * blockIdx.x + 1]) * k);
    for (uint32_t c = threadIdx.x; c < k / 8; c += blockDim.x)
        d[c] = src[c];
}

//------------------------------------------------------------
//Func : scatter_k
//one block per listed row: out[:, j, t] = C[dst]
//  in: map; k_used, n; c — f32 rows of n; out, nb1, nb2
// out: out
//------------------------------------------------------------
__global__ void scatter_k(const int32_t * map, uint32_t k_used, uint32_t n, const float * c, char * out, size_t nb1, size_t nb2)
{
    const int32_t v = map[2 * blockIdx.x], src = map[2 * blockIdx.x + 1];
    const uint32_t t = QML_CAST(uint32_t, v) / k_used, j = QML_CAST(uint32_t, v) % k_used;
    float * d = QML_PTR_CAST(float *, out + QML_CAST(size_t, j) * nb1 + QML_CAST(size_t, t) * nb2);
    const float * r = c + QML_CAST(size_t, src) * n;
    if ((QML_PTR_CAST(uintptr_t, d) & 15) == 0 && n % 4 == 0)
        for (uint32_t i = threadIdx.x * 4; i < n; i += blockDim.x * 4)
            *QML_PTR_CAST(float4 *, d + i) = *QML_PTR_CAST(const float4 *, r + i);
    else
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
            d[i] = r[i];
}

constexpr uint32_t k_wsum_ahead = 8;   // slots of a token whose values wsum_k loads before their products

//------------------------------------------------------------
//Func : wsum_k
//block (t, piece of 4 values per thread): sum[t][:] = w[t][0] C[row(t, 0)] + w[t][1] C[row(t, 1)] + ... in slot order (fp32, the
//products first, then the adds left to right, as ggml's mul and add chain); the values of k_wsum_ahead slots loaded before
//their products (H200, 2,454 tokens of 2,048 values: 48.7 us; one block of 128 threads per token with one value per load 63.5)
//  in: WIDE — 1: n a multiple of 4 and c 16-byte aligned (16-byte loads); map — [t * k_used + j][2] (source, C row); k_used,
//      n; c; w, wnb1, wnb2; sum, snb1
// out: sum
//------------------------------------------------------------
template <bool WIDE>
__global__ void __launch_bounds__(256) wsum_k(const int32_t * map, uint32_t k_used, uint32_t n, const float * c, const char * w, size_t wnb1, size_t wnb2,
                                              char * sum, size_t snb1)
{
    const uint32_t t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i >= n)
        return;
    const uint32_t nv = n - i < 4 ? n - i : 4;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t j0 = 0; j0 < k_used; j0 += k_wsum_ahead)
    {
        float  wv[k_wsum_ahead];
        float4 cv[k_wsum_ahead];
#pragma unroll
        for (uint32_t q = 0; q < k_wsum_ahead; q++)
        {
            const uint32_t j = j0 + q < k_used ? j0 + q : j0;   // past the last slot: slot j0 again (not used)
            wv[q] = *QML_PTR_CAST(const float *, w + QML_CAST(size_t, j) * wnb1 + QML_CAST(size_t, t) * wnb2);
            const float * r = c + QML_CAST(size_t, map[2 * (QML_CAST(size_t, t) * k_used + j) + 1]) * n + i;
            if (WIDE)
                cv[q] = *QML_PTR_CAST(const float4 *, r);
            else
                cv[q] = make_float4(r[0], nv > 1 ? r[1] : 0.0f, nv > 2 ? r[2] : 0.0f, nv > 3 ? r[3] : 0.0f);
        }
#pragma unroll
        for (uint32_t q = 0; q < k_wsum_ahead; q++)
            if (j0 + q < k_used)
            {
                const float v[4] = {__fmul_rn(cv[q].x, wv[q]), __fmul_rn(cv[q].y, wv[q]), __fmul_rn(cv[q].z, wv[q]), __fmul_rn(cv[q].w, wv[q])};
#pragma unroll
                for (int e = 0; e < 4; e++)
                    s[e] = j0 + q ? __fadd_rn(s[e], v[e]) : v[e];
            }
    }
    float * d = QML_PTR_CAST(float *, sum + QML_CAST(size_t, t) * snb1) + i;
#pragma unroll
    for (uint32_t e = 0; e < 4; e++)
        if (e < nv)
            d[e] = s[e];
}

//------------------------------------------------------------
//Func : f32_of
//  in: v — four bf16 values of one 8-byte load; o (out) [4]
// out: o — the values as fp32
//------------------------------------------------------------
__device__ __forceinline__ void f32_of(uint2 v, float * o)
{
    o[0] = __uint_as_float((v.x & 0xffffu) << 16), o[1] = __uint_as_float(v.x & 0xffff0000u);
    o[2] = __uint_as_float((v.y & 0xffffu) << 16), o[3] = __uint_as_float(v.y & 0xffff0000u);
}

//------------------------------------------------------------
//Func : wsum_bf16_k
//wsum_k<true> on bf16 C rows (qml_tensor_moe_ffn_t.c_type BF16): 8-byte loads of 4 values, the same products and adds in fp32
//(H200, 5,872 tokens of 2,048 values, the whole block with swiglu_bf16_k and bf16 GEMM results: 1.214 against 1.365 ms)
//  in: map, k_used; n — a multiple of 4; c — bf16 [rows][n], 8-byte aligned; w, wnb1, wnb2; sum, snb1 — as wsum_k
// out: sum
//------------------------------------------------------------
__global__ void __launch_bounds__(256) wsum_bf16_k(const int32_t * map, uint32_t k_used, uint32_t n, const __nv_bfloat16 * c, const char * w, size_t wnb1,
                                                   size_t wnb2, char * sum, size_t snb1)
{
    const uint32_t t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i >= n)
        return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t j0 = 0; j0 < k_used; j0 += k_wsum_ahead)
    {
        float wv[k_wsum_ahead];
        uint2 cv[k_wsum_ahead];
#pragma unroll
        for (uint32_t q = 0; q < k_wsum_ahead; q++)
        {
            const uint32_t j = j0 + q < k_used ? j0 + q : j0;   // past the last slot: slot j0 again (not used)
            wv[q] = *QML_PTR_CAST(const float *, w + QML_CAST(size_t, j) * wnb1 + QML_CAST(size_t, t) * wnb2);
            cv[q] = *QML_PTR_CAST(const uint2 *, c + QML_CAST(size_t, map[2 * (QML_CAST(size_t, t) * k_used + j) + 1]) * n + i);
        }
#pragma unroll
        for (uint32_t q = 0; q < k_wsum_ahead; q++)
            if (j0 + q < k_used)
            {
                float f[4];
                f32_of(cv[q], f);
#pragma unroll
                for (int e = 0; e < 4; e++)
                {
                    const float v = __fmul_rn(f[e], wv[q]);
                    s[e] = j0 + q ? __fadd_rn(s[e], v) : v;
                }
            }
    }
    *QML_PTR_CAST(float4 *, QML_PTR_CAST(float *, sum + QML_CAST(size_t, t) * snb1) + i) = make_float4(s[0], s[1], s[2], s[3]);
}

//------------------------------------------------------------
//Func : launch_wsum
//wsum_k over T tokens: 256 threads of 4 values per block, the 16-byte loads where n and c allow them
//  in: T; map, k_used, n, c, w, wnb1, wnb2, sum, snb1 — as wsum_k; st
// out: none
//------------------------------------------------------------
void launch_wsum(uint32_t T, const int32_t * map, uint32_t k_used, uint32_t n, const float * c, const char * w, size_t wnb1, size_t wnb2, char * sum, size_t snb1,
                 cudaStream_t st)
{
    const dim3 grid(T, (n + 1023) / 1024);
    if (n % 4 == 0 && QML_PTR_CAST(uintptr_t, c) % 16 == 0)
        wsum_k<true><<<grid, 256, 0, st>>>(map, k_used, n, c, w, wnb1, wnb2, sum, snb1);
    else
        wsum_k<false><<<grid, 256, 0, st>>>(map, k_used, n, c, w, wnb1, wnb2, sum, snb1);
}

//------------------------------------------------------------
//Func : rexp_k
//the expert of every listed X row (padding rows keep what they had: their values are never used)
//  in: map; listed; ids, ids_nb1 (bytes); k_used; rexp (out) [rows]
// out: rexp
//------------------------------------------------------------
__global__ void rexp_k(const int32_t * map, uint32_t listed, const int32_t * ids, size_t ids_nb1, uint32_t k_used, int32_t * rexp)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= listed)
        return;
    const uint32_t v = QML_CAST(uint32_t, map[2 * i]), t = v / k_used, j = v % k_used;
    rexp[map[2 * i + 1]] = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4);
}

//------------------------------------------------------------
//Func : act_bias_k
//x[r][f] = bf16(act(c[r][f] + gate_b[e][f], c[r][F + f] + up_b[e][f])), e = the row's expert: SwiGLU, or gpt-oss's
//(g = min(g, limit), u = clamp(u, +-limit), g / (1 + exp(-alpha g)) * (u + 1), as qml_tensor_moe_decode); NVFP4 experts:
//the sums times the expert's global scales first (gs [3][n_expert], as qml_tensor_moe_decode's glu)
//  in: c — f32 [rows][2F]; rows, F; rexp; gate_b, up_b — [n_expert][F] or NULL; act, alpha, limit; x — bf16 [rows][F]; gs — or NULL
// out: x
//------------------------------------------------------------
__global__ void act_bias_k(const float * c, uint64_t rows, uint32_t F, const int32_t * rexp, uint32_t n_expert, const float * gate_b, const float * up_b,
                           uint32_t act, float alpha, float limit, __nv_bfloat16 * x, const float * gs)
{
    const uint64_t total = rows * F;
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = e / F;
        const uint32_t f = QML_CAST(uint32_t, e % F), ex = QML_CAST(uint32_t, rexp[r]) < n_expert ? QML_CAST(uint32_t, rexp[r]) : 0;
        float g = c[r * 2 * F + f], u = c[r * 2 * F + F + f];
        if (gs)
            g = __fmul_rn(g, gs[ex]), u = __fmul_rn(u, gs[n_expert + ex]);
        if (gate_b)
            g = __fadd_rn(g, gate_b[QML_CAST(size_t, ex) * F + f]);
        if (up_b)
            u = __fadd_rn(u, up_b[QML_CAST(size_t, ex) * F + f]);
        float v;
        if (act == 1)
        {
            g = fminf(g, limit);
            u = fmaxf(fminf(u, limit), -limit);
            v = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(__fmul_rn(-g, alpha)))), __fadd_rn(1.0f, u));
        }
        else if (act == 3)                                      // SiTU-GLU (Raon-1 mini): alpha / limit = act_beta / act_value_beta
            v = __fmul_rn(situ_of(g, alpha), soft_cap_of(u, limit));
        else if (act == 2)                                      // GELU (tanh form) of g times u (Gemma 4)
            v = __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))), u);
        else
            v = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
        x[e] = __float2bfloat16_rn(v);
    }
}

//------------------------------------------------------------
//Func : wsum_bias_k
//as wsum_k with the down bias of each slot's expert added before its weight: sum[t] = sum over j of w[t][j] (C[row] +
//down_b[e]) (the bias add, the product, then the adds left to right, as ggml's add_id, mul and add chain)
//  in: map; k_used, n; c; down_b — [n_expert][n]; ids, ids_nb1 (bytes); w, wnb1, wnb2; sum, snb1
// out: sum
//------------------------------------------------------------
__global__ void wsum_bias_k(const int32_t * map, uint32_t k_used, uint32_t n, const float * c, const float * down_b, const int32_t * ids, size_t ids_nb1,
                            const char * w, size_t wnb1, size_t wnb2, char * sum, size_t snb1)
{
    const uint32_t t = blockIdx.x;
    float * d = QML_PTR_CAST(float *, sum + QML_CAST(size_t, t) * snb1);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    {
        float acc = 0.0f;
        for (uint32_t j = 0; j < k_used; j++)
        {
            const float wj = *QML_PTR_CAST(const float *, w + QML_CAST(size_t, j) * wnb1 + QML_CAST(size_t, t) * wnb2);
            const int32_t ex = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4);
            const float v = __fadd_rn(c[QML_CAST(size_t, map[2 * (QML_CAST(size_t, t) * k_used + j) + 1]) * n + i], down_b[QML_CAST(size_t, ex) * n + i]);
            const float p = __fmul_rn(v, wj);
            acc = j ? __fadd_rn(acc, p) : p;
        }
        d[i] = acc;
    }
}

constexpr uint32_t k_rank_experts = 1024;   // experts up to which the map is built on the device (shared memory of mark_k, rows_k)
// rows per matrix of the address-array GEMMs of qml_tensor_moe_ffn (gate | up, down). A call takes about
// ceil(tiles / SMs) x one tile's time, whatever its matrices hold, so pieces of the GEMM's tile rows in one call leave no
// tile part empty and no call per padded size (H200, 8,192 tokens x 8 slots of Qwen3-30B-A3B: gate | up 1,023 -> 689 us,
// down 517 -> 453 us per layer against one call per power-of-two size)
constexpr uint32_t k_gu_rows = 192, k_down_rows = 256;

//------------------------------------------------------------
//Func : pad_of
//  in: n — rows of an expert (at least 1); unit — 0, or the rows of a GEMM piece; fill — an expert of at most unit rows
//      takes unit rows (one call for the pieces of all experts; the caller sets it where the pass lists at least unit rows
//      per expert, so the padded rows of all experts stay under twice the listed rows)
// out: its padded rows: a power of two of at least 8; with a unit min(that, unit) up to unit rows (unit with fill), a
//      multiple of unit above
//------------------------------------------------------------
__host__ __device__ inline uint32_t pad_of(uint32_t n, uint32_t unit, bool fill)
{
    if (unit && (fill || n > unit))
        return (n + unit - 1) / unit * unit;
    uint32_t mp = 8;
    while (mp < n)
        mp *= 2;
    return unit && mp > unit ? unit : mp;
}

//------------------------------------------------------------
//Func : mark_k
//warp (chunk of 32 tokens): mark[chunk][e] = the chunk's tokens that hold expert e, one bit per token (an id outside
//[0, n_expert) sets no bit; an expert twice in a token sets one)
//  in: ids, ids_nb1 (bytes); k_used, n_tok, n_expert; mark (out) [chunks][n_expert]; dynamic shared memory: 8 n_expert words
// out: mark
//------------------------------------------------------------
__global__ void __launch_bounds__(256) mark_k(const int32_t * ids, size_t ids_nb1, uint32_t k_used, uint32_t n_tok, uint32_t n_expert, uint32_t * mark)
{
    extern __shared__ uint32_t sm[];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, c = blockIdx.x * 8 + wi, t = c * 32 + lane;
    uint32_t * s = sm + QML_CAST(size_t, wi) * n_expert;
    for (uint32_t e = lane; e < n_expert; e += 32)
        s[e] = 0;
    __syncthreads();
    if (t < n_tok)
        for (uint32_t j = 0; j < k_used; j++)
        {
            const uint32_t e = QML_CAST(uint32_t, * QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4));
            if (e < n_expert)
                atomicOr(&s[e], 1u << lane);
        }
    __syncthreads();
    if (c * 32 < n_tok)
        for (uint32_t e = lane; e < n_expert; e += 32)
            mark[QML_CAST(size_t, c) * n_expert + e] = s[e];
}

//------------------------------------------------------------
//Func : rows_k
//one block: per expert its rows before each chunk (base) and its row count; the experts with rows ranked by count (ties by
//id), each padded (pad_of): the first X row of each and the expert order, as group_experts computes them on the host
//  in: mark; chunks, n_expert (at most k_rank_experts); base (out) [chunks][n_expert]; cnt (out) [n_expert] — may be mapped
//      host memory; row_of (out) [n_expert]; order (out) — the experts with rows, most rows first; unit, fill — as pad_of
// out: base, cnt, row_of, order
//------------------------------------------------------------
__global__ void __launch_bounds__(256) rows_k(const uint32_t * __restrict__ mark, uint32_t chunks, uint32_t n_expert, uint32_t * __restrict__ base,
                                              uint32_t * __restrict__ cnt, int32_t * __restrict__ row_of, int32_t * __restrict__ order, uint32_t unit, bool fill)
{
    __shared__ uint32_t s_cnt[k_rank_experts], s_pos[k_rank_experts], s_mp[k_rank_experts];
    for (uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x)
    {
        uint32_t run = 0;
#pragma unroll 8
        for (uint32_t c = 0; c < chunks; c++)
        {
            base[QML_CAST(size_t, c) * n_expert + e] = run;
            run += QML_CAST(uint32_t, __popc(mark[QML_CAST(size_t, c) * n_expert + e]));
        }
        s_cnt[e] = run, cnt[e] = run;
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x)
    {
        const uint32_t n = s_cnt[e];
        uint32_t pos = 0;
        for (uint32_t o = 0; o < n_expert; o++)
            pos += s_cnt[o] > n || (s_cnt[o] == n && o < e);
        s_pos[e] = n ? pos : n_expert, s_mp[e] = n ? pad_of(n, unit, fill) : 0;
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < n_expert; e += blockDim.x)
        if (s_cnt[e])
        {
            uint32_t row = 0;
            for (uint32_t o = 0; o < n_expert; o++)
                row += s_pos[o] < s_pos[e] ? s_mp[o] : 0;
            row_of[e] = QML_CAST(int32_t, row), order[s_pos[e]] = QML_CAST(int32_t, e);
        }
}

//------------------------------------------------------------
//Func : place_k
//thread (slot i of token t): map[i] = (i, the first X row of its expert + the expert's rows of the tokens before t): the
//rows in token order, as prepare_host lists them
//  in: ids, ids_nb1 (bytes); k_used, n_tok, n_expert; mark, base, row_of — of mark_k and rows_k; map (out) [n_tok k_used][2]
// out: map
//------------------------------------------------------------
__global__ void __launch_bounds__(256) place_k(const int32_t * ids, size_t ids_nb1, uint32_t k_used, uint32_t n_tok, uint32_t n_expert, const uint32_t * mark,
                                               const uint32_t * base, const int32_t * row_of, int32_t * map)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tok * k_used)
        return;
    const uint32_t t = i / k_used, j = i % k_used;
    const uint32_t e = QML_CAST(uint32_t, * QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4));
    const size_t   at = QML_CAST(size_t, t >> 5) * n_expert + e;
    map[2 * QML_CAST(size_t, i)] = QML_CAST(int32_t, i);
    map[2 * QML_CAST(size_t, i) + 1] = e < n_expert ? row_of[e] + QML_CAST(int32_t, base[at] + QML_CAST(uint32_t, __popc(mark[at] & ((1u << (t & 31)) - 1)))) : 0;
}

//------------------------------------------------------------
//Func : grid_of
//  in: total — elements
// out: blocks of 256 threads (at most 65536; the kernels loop)
//------------------------------------------------------------
unsigned grid_of(uint64_t total)
{
    const uint64_t b = (total + 255) / 256;
    return QML_CAST(unsigned, std::max<uint64_t>(1, std::min<uint64_t>(b, 65536)));
}

//------------------------------------------------------------
//Func : grow
//a device buffer of at least bytes (contents not kept)
//  in: p, have (in/out); bytes
// out: true when it holds bytes
//------------------------------------------------------------
bool grow(void *& p, size_t & have, size_t bytes)
{
    if (have >= bytes)
        return true;
    cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc(&p, bytes) != cudaSuccess)
    {
        cudaGetLastError();   // an out-of-memory error is not left for the next launch check
        p = nullptr;
        return false;
    }
    have = bytes;
    return true;
}

//------------------------------------------------------------
//Func : grow_host
//a pinned host buffer of at least n int32
//  in: p, have (in/out); n
// out: true when it holds n
//------------------------------------------------------------
bool grow_host(int32_t *& p, size_t & have, size_t n)
{
    if (have >= n)
        return true;
    cudaFreeHost(p);
    p = nullptr;
    have = 0;
    if (cudaMallocHost(QML_PTR_CAST(void **, &p), n * sizeof(int32_t)) != cudaSuccess)
    {
        cudaGetLastError();
        p = nullptr;
        return false;
    }
    have = n;
    return true;
}
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_moe_create
//  in: max_tokens; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_create(uint32_t max_tokens, qml_tensor_moe_t ** out)
{
    if (!out || !max_tokens)
        return QML_TENSOR_E_ARG;
    qml_tensor_moe * m = new (std::nothrow) qml_tensor_moe;
    if (!m)
        return QML_TENSOR_E_SPACE;
    m->max_tokens = max_tokens;
    *out = m;
    return QML_TENSOR_OK;
}

namespace
{
//------------------------------------------------------------
//Type : bucket_t — experts of one padded row count, next to each other in X / C and in the converted weights
//------------------------------------------------------------
struct bucket_t
{
    uint32_t first, n, mp;   // first expert slot, experts, rows per expert
    uint64_t row0;           // first row in X / C
};

//------------------------------------------------------------
//Type : pass_t — the row lists of one call
//------------------------------------------------------------
struct pass_t
{
    std::vector<uint32_t> ord;   // experts with rows, most rows first
    std::vector<uint32_t> mp;    // padded rows of each (pad_of)
    std::vector<bucket_t> bk;
    uint64_t              rows = 0;
    size_t                listed = 0;   // token slots
    uint32_t              unit = 0;     // as pad_of (set before prepare)
    bool                  fill = false; // as pad_of (set before prepare)
};

//------------------------------------------------------------
//Type : piece_t — one matrix of an address-array GEMM: rows of one expert
//------------------------------------------------------------
struct piece_t
{
    uint32_t slot;   // expert slot (pass_t.ord)
    uint64_t row;    // first row in X / C
};

//------------------------------------------------------------
//Type : batch_t — the pieces of one row count (one GEMM call)
//------------------------------------------------------------
struct batch_t
{
    uint32_t             m;   // rows per piece
    std::vector<piece_t> pc;
};

//------------------------------------------------------------
//Func : group_experts
//the experts with rows sorted by row count (ties by id) and grouped in buckets of one padded size (pad_of of p.unit)
//  in: cnt — rows per expert [E]; E; p (out): ord, mp, bk, rows; row_of (out, or null) — the first X row of each used expert [E]
// out: none
//------------------------------------------------------------
void group_experts(const std::vector<uint32_t> & cnt, uint32_t E, pass_t & p, uint64_t * row_of)
{
    for (uint32_t e = 0; e < E; e++)
        if (cnt[e])
            p.ord.push_back(e);
    std::stable_sort(p.ord.begin(), p.ord.end(), [&](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
    for (uint32_t s = 0; s < p.ord.size(); s++)
    {
        const uint32_t mp = pad_of(cnt[p.ord[s]], p.unit, p.fill);
        if (p.bk.empty() || p.bk.back().mp != mp)
            p.bk.push_back({ s, 0, mp, p.rows });
        p.bk.back().n++;
        p.mp.push_back(mp);
        if (row_of)
            row_of[p.ord[s]] = p.rows;
        p.rows += mp;
    }
}

//------------------------------------------------------------
//Func : split_rows
//each expert's listed rows cut in pieces of `piece` rows, the last one as many rows as its padded rows leave (rows past
//the listed ones are in no piece); the pieces of one row count in one batch, batches in the order the row counts appear
//  in: cnt — rows per expert [E]; p; piece — rows per piece, 0: an expert's padded rows in one piece; bt (out)
// out: none
//------------------------------------------------------------
void split_rows(const std::vector<uint32_t> & cnt, const pass_t & p, uint32_t piece, std::vector<batch_t> & bt)
{
    uint64_t row = 0;
    for (uint32_t s = 0; s < p.ord.size(); s++)
    {
        const uint32_t step = piece ? piece : p.mp[s];
        for (uint32_t i = 0; i < cnt[p.ord[s]]; i += step)
        {
            const uint32_t m = std::min(step, p.mp[s] - i);
            size_t b = 0;
            while (b < bt.size() && bt[b].m != m)
                b++;
            if (b == bt.size())
                bt.push_back({ m, {} });
            bt[b].pc.push_back({ s, row + i });
        }
        row += p.mp[s];
    }
}

//------------------------------------------------------------
//Func : prepare_host
//the expert ids to the host; each expert's (token, slot) list in token order; the experts grouped (group_experts); the map
//[slot][2] (source, X row) and the expert order uploaded (map_d)
//  in: m; ids, ids_nb1; E, T, U; p (out); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t prepare_host(qml_tensor_moe * m, const int32_t * ids, size_t ids_nb1, uint32_t E, uint32_t T, uint32_t U, pass_t & p, cudaStream_t st)
{
    if (!grow_host(m->ids_h, m->ids_hn, QML_CAST(size_t, T) * U))
        return QML_TENSOR_E_SPACE;
    if (cudaMemcpy2DAsync(m->ids_h, QML_CAST(size_t, U) * 4, ids, ids_nb1, QML_CAST(size_t, U) * 4, T, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    m->cnt.assign(E, 0);
    for (size_t i = 0; i < QML_CAST(size_t, T) * U; i++)
    {
        const int32_t e = m->ids_h[i];
        if (e < 0 || QML_CAST(uint32_t, e) >= E)
            return QML_TENSOR_E_ARG;
        m->cnt[QML_CAST(size_t, e)]++;
    }
    std::vector<uint64_t> row_of(E, 0);   // first X row of each used expert
    group_experts(m->cnt, E, p, row_of.data());
    p.listed = QML_CAST(size_t, T) * U;
    const size_t nmap = p.listed * 2 + p.ord.size();
    if (!grow_host(m->map_h, m->map_hn, nmap))
        return QML_TENSOR_E_SPACE;
    std::vector<uint32_t> at(E, 0);
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t j = 0; j < U; j++)
        {
            const size_t i = QML_CAST(size_t, t) * U + j;
            const uint32_t e = QML_CAST(uint32_t, m->ids_h[i]);
            m->map_h[2 * i] = QML_CAST(int32_t, i);
            m->map_h[2 * i + 1] = QML_CAST(int32_t, row_of[e] + at[e]++);
        }
    for (size_t s = 0; s < p.ord.size(); s++)
        m->map_h[p.listed * 2 + s] = QML_CAST(int32_t, p.ord[s]);
    void * map_v = m->map_d;
    size_t map_b = m->map_n * 4;
    if (!grow(map_v, map_b, nmap * 4))
    {
        m->map_d = nullptr, m->map_n = 0;
        return QML_TENSOR_E_SPACE;
    }
    m->map_d = QML_PTR_CAST(int32_t *, map_v);
    m->map_n = map_b / 4;
    return cudaMemcpyAsync(m->map_d, m->map_h, nmap * 4, cudaMemcpyHostToDevice, st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : prepare
//the map [slot][2] (source, X row) and the expert order in map_d, the rows of an expert in token order. Up to k_rank_experts
//experts the device builds them (mark_k, rows_k, place_k) and only the row counts come back to the host, which groups the
//experts as rows_k did; rows_k writes the counts into mapped host memory (a copy waits behind the session captures' copies
//of other streams: H200, 42 of 143 calls by 201 us); with more experts, an id out of range or an expert twice in a token:
//prepare_host
//  in: m; ids, ids_nb1; E, T, U; p (out); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t prepare(qml_tensor_moe * m, const int32_t * ids, size_t ids_nb1, uint32_t E, uint32_t T, uint32_t U, pass_t & p, cudaStream_t st)
{
    if (E > k_rank_experts)
        return prepare_host(m, ids, ids_nb1, E, T, U, p, st);
    const size_t listed = QML_CAST(size_t, T) * U, chunks = (QML_CAST(size_t, T) + 31) / 32;
    void * map_v = m->map_d;
    size_t map_b = m->map_n * 4;
    if (!grow(map_v, map_b, (listed * 2 + E) * 4))
    {
        m->map_d = nullptr, m->map_n = 0;
        return QML_TENSOR_E_SPACE;
    }
    m->map_d = QML_PTR_CAST(int32_t *, map_v);
    m->map_n = map_b / 4;
    if (m->cnt_hn < E)
    {
        cudaFreeHost(m->cnt_h);
        m->cnt_h = nullptr, m->cnt_hn = 0;
        void * cnt = nullptr;                                // cudaHostAlloc writes a void *
        const cudaError_t ce = cudaHostAlloc(&cnt, QML_CAST(size_t, E) * 4, cudaHostAllocMapped);
        m->cnt_h = QML_CAST(decltype(m->cnt_h), cnt);
        if (ce != cudaSuccess)
        {
            cudaGetLastError();
            m->cnt_h = nullptr;
            return QML_TENSOR_E_SPACE;
        }
        m->cnt_hn = E;
    }
    if (!grow(m->rank, m->rank_bytes, (2 * chunks + 1) * E * 4))
        return QML_TENSOR_E_SPACE;
    uint32_t * mark = QML_PTR_CAST(uint32_t *, m->rank), * base = mark + chunks * E;
    int32_t * row_of = QML_PTR_CAST(int32_t *, base + chunks * E);
    mark_k<<<QML_CAST(unsigned, (chunks + 7) / 8), 256, QML_CAST(size_t, 8) * E * 4, st>>>(ids, ids_nb1, U, T, E, mark);
    rows_k<<<1, 256, 0, st>>>(mark, QML_CAST(uint32_t, chunks), E, base, m->cnt_h, row_of, m->map_d + listed * 2, p.unit, p.fill);
    place_k<<<QML_CAST(unsigned, (listed + 255) / 256), 256, 0, st>>>(ids, ids_nb1, U, T, E, mark, base, row_of, m->map_d);
    if (cudaStreamSynchronize(st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    m->cnt.assign(m->cnt_h, m->cnt_h + E);
    size_t sum = 0;
    for (uint32_t e = 0; e < E; e++)
        sum += m->cnt[e];
    if (sum != listed)
        return prepare_host(m, ids, ids_nb1, E, T, U, p, st);
    group_experts(m->cnt, E, p, nullptr);
    p.listed = listed;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : plan_of
//the batched plan of a weight shape (all experts, rows per matrix up to the largest pass rounded to a power of two)
//  in: m; n, k, e; r (out) — why there is none: QML_TENSOR_E_ARG (no algorithm, kept) or QML_TENSOR_E_SPACE (its workspace
//      did not fit in GPU memory, not kept: the next call tries again)
// out: plan or NULL
//------------------------------------------------------------
qml_tensor_gemm_plan_t * plan_of(qml_tensor_moe * m, uint32_t n, uint32_t k, uint32_t e, qml_tensor_status_t & r)
{
    const auto key = std::make_pair((QML_CAST(uint64_t, n) << 32) | k, e);
    auto it = m->plans.find(key);
    if (it == m->plans.end())
    {
        uint32_t mx = 8;
        while (mx < m->max_tokens)
            mx *= 2;
        qml_tensor_gemm_plan_t * p = nullptr;
        if ((r = qml_tensor_gemm_plan_create_batched(n, k, mx, e, 0, &p)) == QML_TENSOR_E_SPACE)
            return nullptr;
        it = m->plans.emplace(key, r == QML_TENSOR_OK ? p : nullptr).first;
    }
    r = it->second ? QML_TENSOR_OK : QML_TENSOR_E_ARG;
    return it->second;
}

//------------------------------------------------------------
//Func : pplan_of
//the address-array plan of a weight shape (as plan_of)
//  in: m; n, k; e — matrices per call at most; r (out) — as plan_of; c16 — bf16 results (kept apart from the fp32 plan of
//      the shape by bit 31 of the key's matrix count)
// out: plan or NULL
//------------------------------------------------------------
qml_tensor_gemm_plan_t * pplan_of(qml_tensor_moe * m, uint32_t n, uint32_t k, uint32_t e, qml_tensor_status_t & r, bool c16 = false)
{
    const auto key = std::make_pair((QML_CAST(uint64_t, n) << 32) | k, e | (c16 ? 1u << 31 : 0u));
    auto it = m->pplans.find(key);
    if (it == m->pplans.end())
    {
        uint32_t mx = 8;
        while (mx < m->max_tokens)
            mx *= 2;
        qml_tensor_gemm_plan_t * p = nullptr;
        if ((r = qml_tensor_gemm_plan_create_ptrs(n, k, mx, e, 0, c16 ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, &p)) == QML_TENSOR_E_SPACE)
            return nullptr;
        it = m->pplans.emplace(key, r == QML_TENSOR_OK ? p : nullptr).first;
    }
    r = it->second ? QML_TENSOR_OK : QML_TENSOR_E_ARG;
    return it->second;
}

//------------------------------------------------------------
//Func : in_place
//  in: type, nb1 — weight type and row bytes; k
// out: true when the GEMM reads the weights as they are (BF16 rows without gaps)
//------------------------------------------------------------
bool in_place(int type, size_t nb1, uint32_t k)
{
    return type == QML_TENSOR_T_BF16 && nb1 == QML_CAST(size_t, k) * 2;
}

//------------------------------------------------------------
//Func : add_ptrs
//per batch: the weight addresses of its pieces' experts, then their X matrices, then their C matrices (m->ptrs_h); with a
//second weight w2 each list holds the batch's pieces twice (w, then w2 into the C columns from c2), one batch of 2 n matrices
//  in: m; p; bt — split_rows; w, w_nb2 — weights and bytes per expert; x, ldx — bf16 X and row stride; c, ldc, c0 — fp32 C,
//      row stride and first column; w2, c2 — second weights and their first C column, or NULL; c16 — C holds bf16 values
//      instead
// out: index of the first address
//------------------------------------------------------------
size_t add_ptrs(qml_tensor_moe * m, const pass_t & p, const std::vector<batch_t> & bt, const void * w, size_t w_nb2, const void * x, uint64_t ldx,
                const void * c, uint64_t ldc, uint64_t c0, const void * w2 = nullptr, uint64_t c2 = 0, bool c16 = false)
{
    const size_t cb = c16 ? 2 : 4;   // bytes per C value
    const size_t at = m->ptrs_h.size();
    const int parts = w2 ? 2 : 1;
    for (const batch_t & b : bt)
    {
        for (int h = 0; h < parts; h++)
            for (const piece_t & e : b.pc)
                m->ptrs_h.push_back(QML_PTR_CAST(const char *, h ? w2 : w) + QML_CAST(size_t, p.ord[e.slot]) * w_nb2);
        for (int h = 0; h < parts; h++)
            for (const piece_t & e : b.pc)
                m->ptrs_h.push_back(QML_PTR_CAST(const __nv_bfloat16 *, x) + e.row * ldx);
        for (int h = 0; h < parts; h++)
            for (const piece_t & e : b.pc)
                m->ptrs_h.push_back(QML_PTR_CAST(const char *, c) + (e.row * ldc + (h ? c2 : c0)) * cb);
    }
    return at;
}

//------------------------------------------------------------
//Func : upload_ptrs
//m->ptrs_h to the device
//  in: m; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t upload_ptrs(qml_tensor_moe * m, cudaStream_t st)
{
    const size_t bytes = m->ptrs_h.size() * sizeof(void *);
    if (!grow(m->ptrs_d, m->ptrs_bytes, bytes))
        return QML_TENSOR_E_SPACE;
    return cudaMemcpyAsync(m->ptrs_d, m->ptrs_h.data(), bytes, cudaMemcpyHostToDevice, st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : gemm_ptrs
//C = X W^T on weights by address, one GEMM per batch (the arrays of add_ptrs from index at)
//  in: m; plan; bt; at; ldx, ldc; st; parts — 2 for the lists of add_ptrs with a second weight
// out: status
//------------------------------------------------------------
qml_tensor_status_t gemm_ptrs(const qml_tensor_moe * m, const qml_tensor_gemm_plan_t * plan, const std::vector<batch_t> & bt, size_t at, uint64_t ldx,
                          uint64_t ldc, cudaStream_t st, uint32_t parts = 1)
{
    qml_tensor_status_t r = QML_TENSOR_OK;
    const void * const * a = QML_PTR_CAST(const void * const *, m->ptrs_d) + at;
    for (size_t b = 0; b < bt.size() && r == QML_TENSOR_OK; b++)
    {
        const uint32_t n = parts * QML_CAST(uint32_t, bt[b].pc.size());
        r = qml_tensor_gemm_run_ptrs(plan, a + n, ldx, a, QML_CONST_CAST(void * const *, a + 2 * n), ldc, bt[b].m, n, st);
        a += 3 * QML_CAST(size_t, n);
    }
    return r;
}

//------------------------------------------------------------
//Func : gemm_buckets
//C[rows][n] = X[rows][k] W^T per bucket (one batched GEMM each; the converted weights in expert order, n x k apart)
//  in: plan; p; x, wb, c; n, k; st; g0, g1 — the expert slots taken (default: all)
// out: status
//------------------------------------------------------------
qml_tensor_status_t gemm_buckets(const qml_tensor_gemm_plan_t * plan, const pass_t & p, const void * x, const void * wb, void * c, uint32_t n, uint32_t k,
                             cudaStream_t st, size_t g0 = 0, size_t g1 = SIZE_MAX)
{
    // g0 .. g1: only the expert slots of one chunk (qml_tensor_moe_ffn_t.chunk_experts), whose converted weights start at wb
    qml_tensor_status_t r = QML_TENSOR_OK;
    for (size_t b = 0; b < p.bk.size() && r == QML_TENSOR_OK; b++)
    {
        const size_t lo = std::max<size_t>(p.bk[b].first, g0), hi = std::min<size_t>(p.bk[b].first + p.bk[b].n, g1);
        if (lo >= hi)
            continue;
        const uint64_t row0 = p.bk[b].row0 + QML_CAST(uint64_t, lo - p.bk[b].first) * p.bk[b].mp;
        r = qml_tensor_gemm_run_batched(plan, QML_PTR_CAST(const __nv_bfloat16 *, x) + row0 * k, k, QML_CAST(uint64_t, p.bk[b].mp) * k,
                                    QML_PTR_CAST(const __nv_bfloat16 *, wb) + (lo - g0) * n * k, QML_CAST(uint64_t, n) * k, QML_PTR_CAST(float *, c) + row0 * n, n,
                                    QML_CAST(uint64_t, p.bk[b].mp) * n, p.bk[b].mp, QML_CAST(uint32_t, hi - lo), st);
    }
    return r;
}

//------------------------------------------------------------
//Func : copy_wsum
//the slot weights into the work buffer before anything is written (the sum's memory may be the weights')
//  in: m; w, nb1 (4), nb2; T, U; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t copy_wsum(qml_tensor_moe * m, const float * w, size_t nb1, size_t nb2, uint32_t T, uint32_t U, cudaStream_t st)
{
    if (nb1 != 4)
        return QML_TENSOR_E_ARG;
    if (!grow(m->wcopy, m->wcopy_bytes, QML_CAST(size_t, T) * U * 4))
        return QML_TENSOR_E_SPACE;
    return cudaMemcpy2DAsync(m->wcopy, QML_CAST(size_t, U) * 4, w, nb2, QML_CAST(size_t, U) * 4, T, cudaMemcpyDeviceToDevice, st) == cudaSuccess ? QML_TENSOR_OK
                                                                                                                                : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : relu2_k
//x[r][f] = bf16(max(c[r][f], 0)^2) for every row (Amazon Ergo's experts: the up rows only, act 4), four values per thread
//  in: c — f32 [rows][F]; rows, F; x — bf16 [rows][F]
// out: x
//------------------------------------------------------------
__global__ void relu2_k(const float * c, uint64_t rows, uint32_t F, __nv_bfloat16 * x)
{
    const uint64_t total = rows * F / 4;
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const float4 v = *QML_PTR_CAST(const float4 *, c + e * 4);
        const float a = fmaxf(v.x, 0.0f), b = fmaxf(v.y, 0.0f), cc = fmaxf(v.z, 0.0f), d = fmaxf(v.w, 0.0f);
        __align__(8) __nv_bfloat16 o[4] = { __float2bfloat16_rn(__fmul_rn(a, a)), __float2bfloat16_rn(__fmul_rn(b, b)), __float2bfloat16_rn(__fmul_rn(cc, cc)),
                                           __float2bfloat16_rn(__fmul_rn(d, d)) };
        *QML_PTR_CAST(uint2 *, x + e * 4) = *QML_PTR_CAST(const uint2 *, o);
    }
}

//------------------------------------------------------------
//Func : outnorm_k
//each listed slot's down output RMS-normed by its expert's own weight (Amazon Ergo: qml_tensor_moe_ffn_t.exp_out_norm):
//c[row][h] = c[row][h] / sqrt(mean(c[row]^2) + eps) * w[e][h], one block a listed slot
//  in: map, k_used; ids, ids_nb1; c — f32 [rows][H]; H; w — [n_expert][H]; eps
// out: c
//------------------------------------------------------------
__global__ void outnorm_k(const int32_t * map, uint32_t k_used, const int32_t * ids, size_t ids_nb1, float * c, uint32_t H, const float * w, float eps)
{
    __shared__ float red[32];
    const uint32_t v = QML_CAST(uint32_t, map[2 * blockIdx.x]), t = v / k_used, j = v % k_used;
    const int32_t e = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4);
    float * row = c + QML_CAST(size_t, map[2 * blockIdx.x + 1]) * H;
    const float * we = w + QML_CAST(size_t, e) * H;
    float s = 0.0f;
    for (uint32_t h = threadIdx.x; h < H; h += blockDim.x)
        s = fmaf(row[h], row[h], s);
    for (int o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0)
            red[0] = rsqrtf(s / QML_CAST(float, H) + eps);
    }
    __syncthreads();
    const float r = red[0];
    for (uint32_t h = threadIdx.x; h < H; h += blockDim.x)
        row[h] = row[h] * r * we[h];
}

//------------------------------------------------------------
//Func : rinv_k
//the source slot (t * k_used + j) of every listed X row: rinv[map[i][1]] = map[i][0] (padding rows keep -1, set before)
//  in: map; listed; rinv (out) [rows]
// out: rinv
//------------------------------------------------------------
__global__ void rinv_k(const int32_t * map, uint32_t listed, int32_t * rinv)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < listed)
        rinv[map[2 * i + 1]] = map[2 * i];
}

//------------------------------------------------------------
//Func : gather_rows_k
//one block per X row r0 + blockIdx.x of a row group: X[blockIdx.x] = bf16 (or the bf16 copy) of its slot's input row;
//padding rows are not written (their results are never read)
//  in: rinv; r0; k_used, k (multiple of 8); in — f32 rows in_nb2 bytes apart, or bf16 rows of k (bf); x
// out: x
//------------------------------------------------------------
__global__ void gather_rows_k(const int32_t * rinv, uint64_t r0, uint32_t k_used, uint32_t k, const char * in, size_t in_nb2, bool bf, __nv_bfloat16 * x)
{
    const int32_t v = rinv[r0 + blockIdx.x];
    if (v < 0)
        return;
    const uint32_t t = QML_CAST(uint32_t, v) / k_used;
    __nv_bfloat16 * d = x + QML_CAST(size_t, blockIdx.x) * k;
    if (bf)
    {
        const uint4 * src = QML_PTR_CAST(const uint4 *, in) + QML_CAST(size_t, t) * (k / 8);
        for (uint32_t c = threadIdx.x; c < k / 8; c += blockDim.x)
            QML_PTR_CAST(uint4 *, d)[c] = src[c];
        return;
    }
    const float * src = QML_PTR_CAST(const float *, in + QML_CAST(size_t, t) * in_nb2);
    for (uint32_t c = threadIdx.x; c < k; c += blockDim.x)
        d[c] = __float2bfloat16_rn(src[c]);
}

//------------------------------------------------------------
//Func : outnorm_rows_k
//outnorm_k over one row group: one block per row r0 + blockIdx.x (padding rows skipped), c holds the group's rows from 0
//  in: rinv, r0; k_used; ids, ids_nb1; c — f32 [rows][H]; H; w; eps
// out: c
//------------------------------------------------------------
__global__ void outnorm_rows_k(const int32_t * rinv, uint64_t r0, uint32_t k_used, const int32_t * ids, size_t ids_nb1, float * c, uint32_t H, const float * w,
                               float eps)
{
    __shared__ float red[32];
    const int32_t v = rinv[r0 + blockIdx.x];
    if (v < 0)
        return;
    const uint32_t t = QML_CAST(uint32_t, v) / k_used, j = QML_CAST(uint32_t, v) % k_used;
    const int32_t e = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, t) * ids_nb1 + QML_CAST(size_t, j) * 4);
    float * row = c + QML_CAST(size_t, blockIdx.x) * H;
    const float * we = w + QML_CAST(size_t, e) * H;
    float s = 0.0f;
    for (uint32_t h = threadIdx.x; h < H; h += blockDim.x)
        s = fmaf(row[h], row[h], s);
    for (int o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0)
            red[0] = rsqrtf(s / QML_CAST(float, H) + eps);
    }
    __syncthreads();
    const float r = red[0];
    for (uint32_t h = threadIdx.x; h < H; h += blockDim.x)
        row[h] = row[h] * r * we[h];
}

//------------------------------------------------------------
//Func : wacc_k
//block (t, piece of 4 values a thread): sum[t][:] += w[t][j] C[row(t, j) - r0] over the slots j whose row lies in the group
//[r0, r1), in slot order (each token by one thread a value: no atomics, the groups added in their order)
//  in: map — [t * k_used + j][2] (source, row); k_used, n (multiple of 4); c — f32 [r1 - r0][n]; r0, r1; w, wnb1, wnb2; sum, snb1
// out: sum
//------------------------------------------------------------
__global__ void wacc_k(const int32_t * map, uint32_t k_used, uint32_t n, const float * c, uint64_t r0, uint64_t r1, const char * w, size_t wnb1, size_t wnb2,
                       char * sum, size_t snb1)
{
    const uint32_t t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i >= n)
        return;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool any = false;
    for (uint32_t j = 0; j < k_used; j++)
    {
        const uint64_t row = QML_CAST(uint64_t, map[2 * (QML_CAST(size_t, t) * k_used + j) + 1]);
        if (row < r0 || row >= r1)
            continue;
        const float wv = *QML_PTR_CAST(const float *, w + QML_CAST(size_t, j) * wnb1 + QML_CAST(size_t, t) * wnb2);
        const float4 v = *QML_PTR_CAST(const float4 *, c + (row - r0) * n + i);
        s.x = __fadd_rn(s.x, __fmul_rn(v.x, wv)), s.y = __fadd_rn(s.y, __fmul_rn(v.y, wv));
        s.z = __fadd_rn(s.z, __fmul_rn(v.z, wv)), s.w = __fadd_rn(s.w, __fmul_rn(v.w, wv));
        any = true;
    }
    if (!any)
        return;
    float4 * o = QML_PTR_CAST(float4 *, sum + QML_CAST(size_t, t) * snb1) + i / 4;
    const float4 a = *o;
    *o = make_float4(__fadd_rn(a.x, s.x), __fadd_rn(a.y, s.y), __fadd_rn(a.z, s.z), __fadd_rn(a.w, s.w));
}

//------------------------------------------------------------
//Func : swiglu_k
//x[r][f] = bf16(silu(c[r][f]) * c[r][F + f]) for every row (gate | up rows of the first GEMM; silu as ggml: v / (1 + exp(-v))),
//four values per thread (F is a multiple of 32: qml_tensor_moe_ffn)
//  in: c — f32 [rows][2F]; rows, F; x — bf16 [rows][F]
// out: x
//------------------------------------------------------------
__global__ void swiglu_k(const float * c, uint64_t rows, uint32_t F, __nv_bfloat16 * x)
{
    const uint32_t f4 = F / 4;
    const uint64_t total = rows * f4;
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = e / f4;
        const uint32_t f = QML_CAST(uint32_t, e - r * f4) * 4;
        const float4 g = *QML_PTR_CAST(const float4 *, c + r * 2 * F + f), u = *QML_PTR_CAST(const float4 *, c + r * 2 * F + F + f);
        __align__(8) __nv_bfloat16 o[4];
        o[0] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g.x, __fadd_rn(1.0f, expf(-g.x))), u.x));
        o[1] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g.y, __fadd_rn(1.0f, expf(-g.y))), u.y));
        o[2] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g.z, __fadd_rn(1.0f, expf(-g.z))), u.z));
        o[3] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g.w, __fadd_rn(1.0f, expf(-g.w))), u.w));
        *QML_PTR_CAST(uint2 *, x + r * F + f) = *QML_PTR_CAST(const uint2 *, o);
    }
}

//------------------------------------------------------------
//Func : swiglu_bf16_k
//swiglu_k on bf16 gate | up rows (qml_tensor_moe_ffn_t.c_type BF16)
//  in: c — bf16 [rows][2F]; rows, F; x — bf16 [rows][F]
// out: x
//------------------------------------------------------------
__global__ void swiglu_bf16_k(const __nv_bfloat16 * c, uint64_t rows, uint32_t F, __nv_bfloat16 * x)
{
    const uint32_t f4 = F / 4;
    const uint64_t total = rows * f4;
    for (uint64_t e = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t r = e / f4;
        const uint32_t f = QML_CAST(uint32_t, e - r * f4) * 4;
        float g[4], u[4];
        f32_of(*QML_PTR_CAST(const uint2 *, c + r * 2 * F + f), g), f32_of(*QML_PTR_CAST(const uint2 *, c + r * 2 * F + F + f), u);
        __align__(8) __nv_bfloat16 o[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
            o[k] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(g[k], __fadd_rn(1.0f, expf(-g[k]))), u[k]));
        *QML_PTR_CAST(uint2 *, x + r * F + f) = *QML_PTR_CAST(const uint2 *, o);
    }
}
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_moe_matmul
//  in: m; c; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_matmul(qml_tensor_moe_t * m, const qml_tensor_moe_call_t * c, cudaStream_t st)
{
    if (!m || !c || !c->w || !c->in || !c->ids || (!c->out && !(c->wsum && c->sum)) || !c->n || !c->k || !c->n_expert || !c->k_used || !c->in_slots ||
        !c->n_tokens || c->n_tokens > m->max_tokens || c->w_nb2 != QML_CAST(size_t, c->n) * c->w_nb1 || c->k % 8 || !qml_tensor_dequant_block(c->w_type, nullptr, nullptr))
        return QML_TENSOR_E_ARG;
    const uint32_t E = c->n_expert, K = c->k, N = c->n, T = c->n_tokens, U = c->k_used;
    pass_t p;
    qml_tensor_status_t r = prepare(m, c->ids, c->ids_nb1, E, T, U, p, st);
    if (r != QML_TENSOR_OK)
        return r;
    const bool own = in_place(c->w_type, c->w_nb1, K);
    qml_tensor_gemm_plan_t * plan = own ? pplan_of(m, N, K, E, r) : plan_of(m, N, K, E, r);
    if (!plan)
        return r;
    if (!grow(m->x, m->x_bytes, p.rows * K * 2) || (!own && !grow(m->wb, m->wb_bytes, p.ord.size() * N * K * 2)) ||
        !grow(m->c, m->c_bytes, p.rows * N * 4))
        return QML_TENSOR_E_SPACE;
    if (c->wsum && c->sum && (r = copy_wsum(m, c->wsum, c->wsum_nb1, c->wsum_nb2, T, U, st)) != QML_TENSOR_OK)
        return r;
    gather_k<<<QML_CAST(unsigned, p.listed), 128, 0, st>>>(m->map_d, U, K, QML_PTR_CAST(const char *, c->in), c->in_nb1, c->in_nb2, c->in_slots, QML_PTR_CAST(__nv_bfloat16 *, m->x));
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    if (own)
    {
        std::vector<batch_t> bt;
        split_rows(m->cnt, p, 0, bt);
        m->ptrs_h.clear();
        const size_t at = add_ptrs(m, p, bt, c->w, c->w_nb2, m->x, K, m->c, N, 0);
        r = upload_ptrs(m, st);
        if (r == QML_TENSOR_OK)
            r = gemm_ptrs(m, plan, bt, at, K, N, st);
    }
    else
    {
        r = qml_tensor_dequant_bf16_experts(c->w_type, c->w, c->w_nb1, N, K, m->map_d + p.listed * 2, QML_CAST(uint32_t, p.ord.size()), m->wb, st);
        if (r == QML_TENSOR_OK)
            r = gemm_buckets(plan, p, m->x, m->wb, m->c, N, K, st);
    }
    if (r != QML_TENSOR_OK)
        return r;
    if (c->wsum && c->sum)
        launch_wsum(T, m->map_d, U, N, QML_PTR_CAST(const float *, m->c), QML_PTR_CAST(const char *, m->wcopy), 4, QML_CAST(size_t, U) * 4, QML_PTR_CAST(char *, c->sum), c->sum_nb1, st);
    else
        scatter_k<<<QML_CAST(unsigned, p.listed), 128, 0, st>>>(m->map_d, U, N, QML_PTR_CAST(const float *, m->c), QML_PTR_CAST(char *, c->out), c->out_nb1, c->out_nb2);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : stage_k
//the expert cache (qml_tensor_moe_ffn_t.cache_slot): the rows of every used expert the cache lacks copied from where the
//model keeps them (host memory over PCIe) to the device, at its place in order, 16 bytes a thread (the dequant kernels'
//own reads of host memory were small and slow: RTX 4090 Q8_0 gate | up 1.3 s a pass for 0.9 s of PCIe)
//  in: src — expert e's matrix at e * mb; order — device [n] the used experts; n; mb — bytes of one expert's matrix
//      (a multiple of 16); slot; stage (out) — [n][mb]
// out: stage
//------------------------------------------------------------
__global__ void stage_k(const uint8_t * src, const int32_t * order, uint32_t n, uint64_t mb, const int32_t * slot, uint8_t * stage)
{
    const uint64_t per = mb / 16, total = QML_CAST(uint64_t, n) * per;
    for (uint64_t g = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; g < total; g += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint64_t i = g / per, o = (g - i * per) * 16;
        const uint32_t e = QML_CAST(uint32_t, order[i]);
        const int32_t c = slot[e];
        if (c >= 0)
            continue;
        const uint64_t h = c < -1 ? QML_CAST(uint64_t, -(c + 2)) : e;   // exclusive tiers: RAM slot -c - 2 (qml_tensor_moe_ffn_t.cache_ram)
        *QML_PTR_CAST(int4 *, stage + i * mb + o) = *QML_PTR_CAST(const int4 *, src + h * mb + o);
    }
}

constexpr uint32_t k_peer_slots = 4;     // qml_tensor_moe_ffn_t.peer_gpu: experts in the other GPU's buffer at a time
constexpr uint64_t k_group_rows = 16384;  // qml_tensor_moe_ffn_t.chunk_experts: X / C rows of one row group (one expert may have more)

//------------------------------------------------------------
//Func : peer_ready
//qml_tensor_moe_ffn_t.peer_gpu: the other GPU's stream, events and a buffer of k_peer_slots experts of mb bytes (made on first
//use, the buffer grown), then the other GPU's stream waits for this stream's work so far (the stage free again)
//  in: m; f; mb; st — this GPU's stream (its device current)
// out: true when the other GPU takes its half (false: none asked for, or it could not be set up: this GPU copies all)
//------------------------------------------------------------
bool peer_ready(qml_tensor_moe * m, const qml_tensor_moe_ffn_t * f, uint64_t mb, cudaStream_t st)
{
    int dev = 0;
    if (!f->peer_gpu || cudaGetDevice(&dev) != cudaSuccess || QML_CAST(int, f->peer_gpu) - 1 == dev)
        return false;
    const int pd = QML_CAST(int, f->peer_gpu) - 1;
    if (m->peer_dev != pd && m->peer_dev >= 0)
        return false;                                   // one other GPU for the object's life
    bool ok = true;
    if (!m->peer_fork)
        ok = cudaEventCreateWithFlags(&m->peer_fork, cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaEventRecord(m->peer_fork, st) == cudaSuccess && cudaSetDevice(pd) == cudaSuccess;
    if (ok && !m->peer_st)
        ok = cudaStreamCreateWithFlags(&m->peer_st, cudaStreamNonBlocking) == cudaSuccess && cudaEventCreateWithFlags(&m->peer_join, cudaEventDisableTiming) == cudaSuccess;
    if (ok && m->peer_bytes < k_peer_slots * mb)
    {
        cudaStreamSynchronize(m->peer_st);
        cudaFree(m->peer_buf);
        m->peer_buf = nullptr, m->peer_bytes = 0;
        if ((ok = cudaMalloc(&m->peer_buf, k_peer_slots * mb) == cudaSuccess))
            m->peer_bytes = k_peer_slots * mb;
    }
    ok = ok && cudaStreamWaitEvent(m->peer_st, m->peer_fork, 0) == cudaSuccess;
    cudaSetDevice(dev);
    if (ok)
        m->peer_dev = pd;
    cudaGetLastError();
    return ok;
}

//------------------------------------------------------------
//Func : peer_join
//this GPU's stream waits for the other GPU's copies (peer_ready's stream)
//  in: m; st
// out: true when joined
//------------------------------------------------------------
bool peer_join(qml_tensor_moe * m, cudaStream_t st)
{
    int dev = 0;
    bool ok = cudaGetDevice(&dev) == cudaSuccess && cudaSetDevice(m->peer_dev) == cudaSuccess && cudaEventRecord(m->peer_join, m->peer_st) == cudaSuccess;
    cudaSetDevice(dev);
    return ok && cudaStreamWaitEvent(st, m->peer_join, 0) == cudaSuccess;
}

//------------------------------------------------------------
//Func : stage_of
//the uncached experts of one matrix kind into m->stage, when the call has the expert cache and the rows allow it: by the
//copy engine, one cudaMemcpyAsync an expert (the host knows the used experts, ord, and reads the cache's slot table back),
//else by stage_k. Kernel reads of host memory do not pass 8.5 GB/s where the copy engine moves 11.6 - 11.9 GB/s (RTX 4070
//Laptop, PCIe 4.0 x8: stage_k was 41 - 56% of a prefill pass of Qwen3-30B-A3B)
//  in: m; f; src, nb1, rows — the matrix kind; order (device), ord (the same experts on the host), ne; st
// out: the stage for the dequant call (NULL: none, the dequant reads src)
//------------------------------------------------------------
const void * stage_of(qml_tensor_moe * m, const qml_tensor_moe_ffn_t * f, const void * src, size_t nb1, uint32_t rows, const int32_t * order,
                      const std::vector<uint32_t> & ord, size_t ne, cudaStream_t st)
{
    const uint64_t mb = QML_CAST(uint64_t, rows) * nb1;
    if (!f->cache_slot || mb % 16 || QML_PTR_CAST(uintptr_t, src) % 16 || !ne || !grow(m->stage, m->stage_bytes, ne * mb))
        return nullptr;
    if (ord.size() == ne)
    {
        m->slot_h.resize(f->n_expert);
        bool ok = cudaMemcpyAsync(m->slot_h.data(), f->cache_slot, QML_CAST(size_t, f->n_expert) * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess;
        // peer_gpu: every second uncached expert by the other GPU (its copy engine over its own PCIe into its buffer, then over
        // NVLink into the stage), on its stream after this stream's work so far, joined before the dequant reads the stage
        const bool peer = ok && peer_ready(m, f, mb, st);
        uint32_t n_peer = 0;
        for (size_t i = 0, u = 0; ok && i < ne; i++)
            if (ord[i] < f->n_expert && m->slot_h[ord[i]] < 0)
            {
                const int32_t c = m->slot_h[ord[i]];
                const uint64_t h = c < -1 ? QML_CAST(uint64_t, -(c + 2)) : ord[i];   // exclusive tiers: RAM slot -c - 2
                uint8_t * dst = QML_PTR_CAST(uint8_t *, m->stage) + i * mb;
                const uint8_t * from = QML_PTR_CAST(const uint8_t *, src) + h * mb;
                if (peer && (u++ & 1))
                {
                    uint8_t * pb = QML_PTR_CAST(uint8_t *, m->peer_buf) + QML_CAST(size_t, n_peer++ % k_peer_slots) * mb;
                    int dev = 0;
                    ok = cudaGetDevice(&dev) == cudaSuccess && cudaMemcpyAsync(pb, from, mb, cudaMemcpyHostToDevice, m->peer_st) == cudaSuccess &&
                         cudaMemcpyPeerAsync(dst, dev, pb, m->peer_dev, mb, m->peer_st) == cudaSuccess;
                }
                else
                    ok = cudaMemcpyAsync(dst, from, mb, cudaMemcpyHostToDevice, st) == cudaSuccess;
            }
        if (ok && peer)
            ok = peer_join(m, st);
        if (ok)
            return m->stage;
        cudaGetLastError();
    }
    stage_k<<<1024, 256, 0, st>>>(QML_PTR_CAST(const uint8_t *, src), order, QML_CAST(uint32_t, ne), mb, f->cache_slot, QML_PTR_CAST(uint8_t *, m->stage));
    return cudaGetLastError() == cudaSuccess ? m->stage : nullptr;
}

//------------------------------------------------------------
//Func : ffn_groups
//qml_tensor_moe_ffn with chunk_experts (the expanded path, no biases): the used experts in row groups (consecutive slots of
//p.ord, at most G experts and k_group_rows rows, or one expert's rows), each group whole: its slots' input rows gathered,
//its experts' gate | up expanded and multiplied, the activation (SwiGLU or act 4's ReLU^2), its down expanded and
//multiplied, exp_out_norm, then each token's slots of the group added into sum in slot order (sum zeroed first; groups
//added in their order). X and C hold one group's rows: a call of 8,192 tokens of Amazon Ergo takes the memory of one of
//1,024, and every uncached expert is copied once a call
//  in: m; f; p — the pass (prepare); G; pgu, pd — the GEMM plans; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t ffn_groups(qml_tensor_moe * m, const qml_tensor_moe_ffn_t * f, const pass_t & p, size_t G, qml_tensor_gemm_plan_t * pgu,
                               qml_tensor_gemm_plan_t * pd, cudaStream_t st)
{
    const bool ng = f->act == 4;
    const uint32_t H = f->hidden, F = f->width, T = f->n_tokens, U = f->k_used, GU = ng ? F : 2 * F;
    const size_t ne = p.ord.size();
    if (!grow(m->rexp, m->rexp_bytes, p.rows * 4) || (f->sum_nb1 % 16) || H % 4)
        return QML_TENSOR_E_SPACE;
    int32_t * rinv = QML_PTR_CAST(int32_t *, m->rexp);
    if (cudaMemsetAsync(rinv, 0xff, p.rows * 4, st) != cudaSuccess || cudaMemset2DAsync(f->sum, f->sum_nb1, 0, QML_CAST(size_t, H) * 4, T, st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    rinv_k<<<QML_CAST(unsigned, (p.listed + 255) / 256), 256, 0, st>>>(m->map_d, QML_CAST(uint32_t, p.listed), rinv);
    const int32_t * order = m->map_d + p.listed * 2;
    __nv_bfloat16 * x = QML_PTR_CAST(__nv_bfloat16 *, m->x);
    float * c = QML_PTR_CAST(float *, m->c);
    qml_tensor_status_t r = QML_TENSOR_OK;
    uint64_t r0 = 0;
    for (size_t g0 = 0; g0 < ne && r == QML_TENSOR_OK;)
    {
        size_t g1 = g0 + 1;
        uint64_t r1 = r0 + p.mp[g0];
        while (g1 < ne && g1 - g0 < G && r1 + p.mp[g1] - r0 <= k_group_rows)
            r1 += p.mp[g1++];
        const size_t gn = g1 - g0;
        const uint64_t nr = r1 - r0;
        const std::vector<uint32_t> og(p.ord.begin() + g0, p.ord.begin() + g1);
        gather_rows_k<<<QML_CAST(unsigned, nr), 128, 0, st>>>(rinv, r0, U, H, QML_PTR_CAST(const char *, f->in), f->in_nb2, f->in_type == QML_TENSOR_T_BF16, x);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        // the GEMMs address rows from the pass's row 0: X and C shifted back by r0 rows
        if (!ng)
            r = qml_tensor_dequant_bf16_experts_at(f->gate_type, f->gate, f->gate_nb1, F, H, order + g0, QML_CAST(uint32_t, gn), m->wb, GU, 0, st, f->cache_slot,
                                                   f->cache_gate, f->cache_gate_nb2, stage_of(m, f, f->gate, f->gate_nb1, F, order + g0, og, gn, st));
        if (r == QML_TENSOR_OK)
            r = qml_tensor_dequant_bf16_experts_at(f->up_type, f->up, f->up_nb1, F, H, order + g0, QML_CAST(uint32_t, gn), m->wb, GU, ng ? 0 : F, st, f->cache_slot,
                                                   f->cache_up, f->cache_up_nb2, stage_of(m, f, f->up, f->up_nb1, F, order + g0, og, gn, st));
        if (r == QML_TENSOR_OK)
            r = gemm_buckets(pgu, p, x - r0 * H, m->wb, c - r0 * GU, GU, H, st, g0, g1);
        if (r != QML_TENSOR_OK)
            break;
        if (ng)
            relu2_k<<<grid_of(nr * F / 4), 256, 0, st>>>(c, nr, F, x);
        else
            swiglu_k<<<grid_of(nr * F / 4), 256, 0, st>>>(c, nr, F, x);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        r = qml_tensor_dequant_bf16_experts(f->down_type, f->down, f->down_nb1, H, F, order + g0, QML_CAST(uint32_t, gn), m->wb, st, f->cache_slot, f->cache_down,
                                            f->cache_down_nb2, stage_of(m, f, f->down, f->down_nb1, H, order + g0, og, gn, st));
        if (r == QML_TENSOR_OK)
            r = gemm_buckets(pd, p, x - r0 * F, m->wb, c - r0 * H, H, F, st, g0, g1);
        if (r != QML_TENSOR_OK)
            break;
        if (f->exp_out_norm)
            outnorm_rows_k<<<QML_CAST(unsigned, nr), 256, 0, st>>>(rinv, r0, U, f->ids, f->ids_nb1, c, H, f->exp_out_norm, f->norm_eps);
        wacc_k<<<dim3(T, (H + 1023) / 1024), 256, 0, st>>>(m->map_d, U, H, c, r0, r1, QML_PTR_CAST(const char *, m->wcopy), 4, QML_CAST(size_t, U) * 4,
                                                          QML_PTR_CAST(char *, f->sum), f->sum_nb1);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
        g0 = g1, r0 = r1;
    }
    return r;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_ffn
//  in: m; f; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_ffn(qml_tensor_moe_t * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st)
{
    if (!m || !f || !f->gate || !f->up || !f->down || !f->in || !f->ids || !f->wsum || !f->sum || !f->hidden || !f->width || !f->n_expert || !f->k_used ||
        !f->n_tokens || f->n_tokens > m->max_tokens || f->hidden % 32 || f->width % 32 || !qml_tensor_dequant_experts_block(f->gate_type, nullptr, nullptr) ||
        !qml_tensor_dequant_experts_block(f->up_type, nullptr, nullptr) || !qml_tensor_dequant_experts_block(f->down_type, nullptr, nullptr) || f->act > 4 || (f->act == 3 && (!(f->act_beta > 0.0f) || !(f->act_value_beta > 0.0f))) ||
        (f->act == 1 && !(f->act_limit > 0.0f)) || (f->c_type != QML_TENSOR_T_F32 && f->c_type != QML_TENSOR_T_BF16) ||
        (f->in_type != QML_TENSOR_T_F32 && (f->in_type != QML_TENSOR_T_BF16 || f->in_nb2 != QML_CAST(size_t, f->hidden) * 2 || QML_PTR_CAST(uintptr_t, f->in) % 16)))
        return QML_TENSOR_E_ARG;
    const bool ng = f->act == 4;                                  // Amazon Ergo: ReLU^2 of the up rows, no gate rows
    // gpt-oss (biases or its activation), Gemma 4's GELU, NVFP4's global scales: the activation by the row's expert
    const bool oai = f->gate_b || f->up_b || (f->act && !ng) || f->exp_gscale;
    const uint32_t E = f->n_expert, H = f->hidden, F = f->width, T = f->n_tokens, U = f->k_used, GU = ng ? F : 2 * F;
    // BF16 gate, up and down: GEMMs on the weights where they are (gate and up in one call of 2 n matrices, into the two
    // halves of the C rows), the experts' rows in pieces of k_gu_rows / k_down_rows
    const bool own = in_place(f->gate_type, f->gate_nb1, H) && in_place(f->up_type, f->up_nb1, H) && in_place(f->down_type, f->down_nb1, F);
    if (f->cache_ram && (!f->cache_slot || own))
        return QML_TENSOR_E_ARG;                                 // exclusive tiers: by the stage only (the in-place GEMMs read expert e's rows)
    if ((ng || f->exp_out_norm || f->chunk_experts) && (own || oai || f->down_b))
        return QML_TENSOR_E_ARG;                                 // act 4, the output norm and chunks: the expanded path only
    pass_t p;
    p.unit = own ? k_gu_rows : 0;
    p.fill = own && QML_CAST(uint64_t, k_gu_rows) * E <= QML_CAST(uint64_t, T) * U;
    qml_tensor_status_t r = prepare(m, f->ids, f->ids_nb1, E, T, U, p, st);
    if (r != QML_TENSOR_OK)
        return r;
    // c_type BF16: both GEMMs write bf16 C rows (each fp32 sum rounded once), swiglu_bf16_k and wsum_bf16_k read half the bytes
    const bool c16 = f->c_type == QML_TENSOR_T_BF16 && own && !oai && !f->down_b && H % 4 == 0;
    // matrices of one call at most: an expert's pieces are its rows / piece rows and one more
    const uint32_t slots = m->max_tokens * U;
    qml_tensor_gemm_plan_t * pgu = own ? pplan_of(m, F, H, 2 * (E + slots / k_gu_rows), r, c16) : plan_of(m, GU, H, E, r);
    if (!pgu)
        return r;
    qml_tensor_gemm_plan_t * pd = own ? pplan_of(m, H, F, E + slots / k_down_rows, r, c16) : plan_of(m, H, F, E, r);
    if (!pd)
        return r;
    const size_t ne = p.ord.size();
    const size_t G = f->chunk_experts && f->chunk_experts < ne ? f->chunk_experts : ne;   // experts expanded at a time
    // chunk_experts: the row groups (at most G experts and k_group_rows rows, or one expert's rows) go through the whole
    // block one after another, X and C holding one group's rows
    uint64_t xr = p.rows;
    if (f->chunk_experts)
    {
        xr = k_group_rows;
        for (size_t s = 0; s < ne; s++)
            xr = std::max<uint64_t>(xr, p.mp[s]);
    }
    if (!grow(m->x, m->x_bytes, xr * H * 2) || (!own && !grow(m->wb, m->wb_bytes, G * GU * H * 2)) ||
        !grow(m->c, m->c_bytes, xr * std::max(GU, H) * 4))
        return QML_TENSOR_E_SPACE;
    size_t at_gu = 0, at_d = 0;
    std::vector<batch_t> bgu, bd;
    if (own)
    {
        split_rows(m->cnt, p, k_gu_rows, bgu);
        split_rows(m->cnt, p, k_down_rows, bd);
        m->ptrs_h.clear();
        at_gu = add_ptrs(m, p, bgu, f->gate, QML_CAST(size_t, F) * f->gate_nb1, m->x, H, m->c, 2 * F, 0, f->up, F, c16);   // gate_nb1 == up_nb1 (in_place)
        at_d = add_ptrs(m, p, bd, f->down, QML_CAST(size_t, H) * f->down_nb1, m->x, F, m->c, H, 0, nullptr, 0, c16);
        if ((r = upload_ptrs(m, st)) != QML_TENSOR_OK)
            return r;
    }
    if ((r = copy_wsum(m, f->wsum, f->wsum_nb1, f->wsum_nb2, T, U, st)) != QML_TENSOR_OK)
        return r;
    if (f->chunk_experts)
        return ffn_groups(m, f, p, G, pgu, pd, st);
    // the token rows of every slot, gathered once (bf16 input rows copied: half the bytes read, no conversion; B200 Qwen4, a
    // 15-prompt pass: gather_k 112 us a layer)
    if (f->in_type == QML_TENSOR_T_BF16)
        gather_bf_k<<<QML_CAST(unsigned, p.listed), 128, 0, st>>>(m->map_d, U, H, QML_PTR_CAST(const __nv_bfloat16 *, f->in), QML_PTR_CAST(__nv_bfloat16 *, m->x));
    else
        gather_k<<<QML_CAST(unsigned, p.listed), 128, 0, st>>>(m->map_d, U, H, QML_PTR_CAST(const char *, f->in), 0, f->in_nb2, 1, QML_PTR_CAST(__nv_bfloat16 *, m->x));
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    // gate | up of every used expert: one GEMM per batch of pieces, or the converted weights in one matrix [2F][H] per
    // expert and one GEMM per bucket
    const int32_t * order = m->map_d + p.listed * 2;
    if (own)
    {
        r = gemm_ptrs(m, pgu, bgu, at_gu, H, 2 * F, st, 2);
    }
    else
    {
        // the used experts G at a time (chunk_experts): expanded into wb, then the GEMMs of their buckets' rows
        for (size_t g0 = 0; g0 < ne && r == QML_TENSOR_OK; g0 += G)
        {
            const size_t gn = std::min(G, ne - g0);
            const std::vector<uint32_t> og(p.ord.begin() + g0, p.ord.begin() + g0 + gn);
            if (!ng)
                r = qml_tensor_dequant_bf16_experts_at(f->gate_type, f->gate, f->gate_nb1, F, H, order + g0, QML_CAST(uint32_t, gn), m->wb, GU, 0, st, f->cache_slot,
                                                       f->cache_gate, f->cache_gate_nb2, stage_of(m, f, f->gate, f->gate_nb1, F, order + g0, og, gn, st));
            if (r == QML_TENSOR_OK)
                r = qml_tensor_dequant_bf16_experts_at(f->up_type, f->up, f->up_nb1, F, H, order + g0, QML_CAST(uint32_t, gn), m->wb, GU, ng ? 0 : F, st, f->cache_slot,
                                                       f->cache_up, f->cache_up_nb2, stage_of(m, f, f->up, f->up_nb1, F, order + g0, og, gn, st));
            if (r == QML_TENSOR_OK)
                r = gemm_buckets(pgu, p, m->x, m->wb, m->c, GU, H, st, g0, g0 + gn);
        }
    }
    if (r != QML_TENSOR_OK)
        return r;
    // silu(gate) * up in the same rows (bf16; gpt-oss: biases of the row's expert and its activation), then down
    const uint64_t total = p.rows * F;
    if (oai)
    {
        if (!grow(m->rexp, m->rexp_bytes, p.rows * 4))
            return QML_TENSOR_E_SPACE;
        rexp_k<<<QML_CAST(unsigned, (p.listed + 127) / 128), 128, 0, st>>>(m->map_d, QML_CAST(uint32_t, p.listed), f->ids, f->ids_nb1, U, QML_PTR_CAST(int32_t *, m->rexp));
        act_bias_k<<<grid_of(total), 256, 0, st>>>(QML_PTR_CAST(const float *, m->c), p.rows, F, QML_PTR_CAST(const int32_t *, m->rexp), E, f->gate_b, f->up_b, f->act,
                                                     f->act == 3 ? f->act_beta : f->act_alpha, f->act == 3 ? f->act_value_beta : f->act_limit,
                                                     QML_PTR_CAST(__nv_bfloat16 *, m->x), f->exp_gscale);
    }
    else if (ng)
        relu2_k<<<grid_of(total / 4), 256, 0, st>>>(QML_PTR_CAST(const float *, m->c), p.rows, F, QML_PTR_CAST(__nv_bfloat16 *, m->x));
    else if (c16)
        swiglu_bf16_k<<<grid_of(total / 4), 256, 0, st>>>(QML_PTR_CAST(const __nv_bfloat16 *, m->c), p.rows, F, QML_PTR_CAST(__nv_bfloat16 *, m->x));
    else
        swiglu_k<<<grid_of(total / 4), 256, 0, st>>>(QML_PTR_CAST(const float *, m->c), p.rows, F, QML_PTR_CAST(__nv_bfloat16 *, m->x));
    if (cudaGetLastError() != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    if (own)
        r = gemm_ptrs(m, pd, bd, at_d, F, H, st);
    else
        for (size_t g0 = 0; g0 < ne && r == QML_TENSOR_OK; g0 += G)
        {
            const size_t gn = std::min(G, ne - g0);
            const std::vector<uint32_t> og(p.ord.begin() + g0, p.ord.begin() + g0 + gn);
            r = qml_tensor_dequant_bf16_experts(f->down_type, f->down, f->down_nb1, H, F, order + g0, QML_CAST(uint32_t, gn), m->wb, st, f->cache_slot, f->cache_down,
                                                f->cache_down_nb2, stage_of(m, f, f->down, f->down_nb1, H, order + g0, og, gn, st));
            if (r == QML_TENSOR_OK)
                r = gemm_buckets(pd, p, m->x, m->wb, m->c, H, F, st, g0, g0 + gn);
        }
    if (r != QML_TENSOR_OK)
        return r;
    if (f->exp_out_norm)
    {
        outnorm_k<<<QML_CAST(unsigned, p.listed), 256, 0, st>>>(m->map_d, U, f->ids, f->ids_nb1, QML_PTR_CAST(float *, m->c), H, f->exp_out_norm, f->norm_eps);
        if (cudaGetLastError() != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    if (f->down_b)
        wsum_bias_k<<<T, 128, 0, st>>>(m->map_d, U, H, QML_PTR_CAST(const float *, m->c), f->down_b, f->ids, f->ids_nb1, QML_PTR_CAST(const char *, m->wcopy), 4, QML_CAST(size_t, U) * 4,
                                       QML_PTR_CAST(char *, f->sum), f->sum_nb1);
    else if (c16)
        wsum_bf16_k<<<dim3(T, (H + 1023) / 1024), 256, 0, st>>>(m->map_d, U, H, QML_PTR_CAST(const __nv_bfloat16 *, m->c), QML_PTR_CAST(const char *, m->wcopy), 4, QML_CAST(size_t, U) * 4,
                                                                QML_PTR_CAST(char *, f->sum), f->sum_nb1);
    else
        launch_wsum(T, m->map_d, U, H, QML_PTR_CAST(const float *, m->c), QML_PTR_CAST(const char *, m->wcopy), 4, QML_CAST(size_t, U) * 4, QML_PTR_CAST(char *, f->sum), f->sum_nb1, st);
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_reserve
//the buffers qml_tensor_moe_ffn grows with the rows, at their size for tokens rows: the padded rows (below twice the
//slots plus 8 per expert: the bounds of pass_t), the converted experts, the weights copy and the stage
//  in: m; tokens; hidden, width; n_expert, k_used; stage_bytes
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_reserve(qml_tensor_moe_t * m, uint32_t tokens, uint32_t hidden, uint32_t width, uint32_t n_expert,
                                       uint32_t k_used, size_t stage_bytes)
{
    if (!m || !tokens || tokens > m->max_tokens)
        return QML_TENSOR_E_ARG;
    const size_t slots = QML_CAST(size_t, tokens) * k_used, R = 2 * slots + 8 * QML_CAST(size_t, n_expert);
    const size_t H = hidden, F = width;
    const bool ok = grow(m->x, m->x_bytes, R * H * 2) && grow(m->c, m->c_bytes, R * std::max(2 * F, H) * 4) &&
                    grow(m->wb, m->wb_bytes, std::min<size_t>(n_expert, slots) * 2 * F * H * 2) && grow(m->wcopy, m->wcopy_bytes, slots * 4) &&
                    (!stage_bytes || grow(m->stage, m->stage_bytes, stage_bytes));
    return ok ? QML_TENSOR_OK : QML_TENSOR_E_SPACE;
}

//------------------------------------------------------------
//Func : qml_tensor_moe_destroy
//  in: m
// out: none
//------------------------------------------------------------
void qml_tensor_moe_destroy(qml_tensor_moe_t * m)
{
    if (!m)
        return;
    for (auto & p : m->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    for (auto & p : m->pplans)
        qml_tensor_gemm_plan_destroy(p.second);
    if (m->peer_st)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaSetDevice(m->peer_dev);
        cudaStreamSynchronize(m->peer_st);
        cudaFree(m->peer_buf);
        cudaStreamDestroy(m->peer_st);
        if (m->peer_join)
            cudaEventDestroy(m->peer_join);
        cudaSetDevice(dev);
    }
    if (m->peer_fork)
        cudaEventDestroy(m->peer_fork);
    cudaFree(m->ptrs_d);
    cudaFree(m->stage);
    cudaFree(m->x);
    cudaFree(m->wb);
    cudaFree(m->c);
    cudaFree(m->wcopy);
    cudaFree(m->rexp);
    cudaFree(m->map_d);
    cudaFree(m->rank);
    cudaFreeHost(m->cnt_h);
    cudaFreeHost(m->ids_h);
    cudaFreeHost(m->map_h);
    delete m;
}
