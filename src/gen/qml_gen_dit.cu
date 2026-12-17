// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_dit.cu — a video diffusion transformer over one packed sequence (qml_gen_dit.h), kind h3 (MiniMax-H3).
#include "gen/qml_gen_dit.h"

#include "common/qml_json.h"
#include "attention/qml_attention_sdpa.h"
#include "model/hf/qml_st_model.h"
#include "tensor/qml_tensor.h"
#include "qml/qml_platform.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <thread>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace
{
// MiniMax-H3 (transformer/config.json)
constexpr uint32_t k_dim = 5376, k_heads = 56, k_hd = 128, k_inner = k_heads * k_hd, k_ffn = 14336, k_layers = 50, k_refine = 2;
constexpr uint32_t k_vin = 96, k_ain = 32, k_text = 5120, k_freq = 256, k_temb_h = 5376, k_temb = 2688, k_rope = 96, k_mod = 3;
constexpr uint32_t k_ada = 6 * k_dim * k_mod;          // 96768: one block's AdaLN projection outputs per timestep
constexpr float    k_eps = 1e-5f;
constexpr uint32_t k_chunk = 8192;                     // rows a row-wise GEMM takes at a time (its fp32 output buffer)
constexpr uint32_t k_lora_cols = 3 * 128;
constexpr uint32_t k_push_rows = 2048;                 // split passes: q | k | v rows a GEMM at a time, each piece's K / V sent at once              // LoRA A outputs of a row: up to three stacked parts of rank 128
constexpr uint32_t k_text_max = 1024;                  // text rows of the refiner's first plans; more (a presentation with images, up to
                                                       // k_chunk): plans for them in steps of 1024 (tcap, srx)
constexpr uint32_t k_t_max = 128;                      // timesteps whose AdaLN tables are kept (a schedule's, dit_tables)

typedef __nv_bfloat16 bf16;

//------------------------------------------------------------
//Func : rb
//  in: f
// out: f rounded to bf16 (nearest even), as fp32
//------------------------------------------------------------
__device__ __forceinline__ float rb(float f)
{
    return __bfloat162float(__float2bfloat16_rn(f));
}

//------------------------------------------------------------
//Func : bias_cvt_k
//out = bf16(acc + bias) per row of n values (a bf16 linear with its bias)
//  in: acc; b (bf16 [n]); n; rows; out
// out: none
//------------------------------------------------------------
__global__ void bias_cvt_k(const float * acc, const bf16 * b, uint32_t n, uint64_t rows, bf16 * out)
{
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < rows * n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(acc[i] + __bfloat162float(b[i % n]));
}

//------------------------------------------------------------
//Func : scatter_k
//dst[idx[r]] = bf16(src[r]) (index_copy of rows into the packed sequence)
//  in: S (float or bf16); src [rows][dim]; idx; rows; dim; dst
// out: none
//------------------------------------------------------------
template <class S> __global__ void scatter_k(const S * src, const int32_t * idx, uint32_t rows, uint32_t dim, bf16 * dst)
{
    const uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x;
    if (i >= QML_CAST(uint64_t, rows) * dim)
        return;
    const uint32_t r = QML_CAST(uint32_t, i / dim), c = QML_CAST(uint32_t, i % dim);
    dst[QML_CAST(uint64_t, idx[r]) * dim + c] = __float2bfloat16_rn(QML_CAST(float, src[i]));
}

//------------------------------------------------------------
//Func : gather_k
//dst[r] = src[idx[r]]
//  in: src [*][dim]; idx; rows; dim; dst
// out: none
//------------------------------------------------------------
__global__ void gather_k(const bf16 * src, const int32_t * idx, uint32_t rows, uint32_t dim, bf16 * dst)
{
    const uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x;
    if (i < QML_CAST(uint64_t, rows) * dim)
        dst[i] = src[QML_CAST(uint64_t, idx[i / dim]) * dim + i % dim];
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
//Func : bfv / bfu / v8_at / v8_put
//bf16 values as their 16 bits (the high half of the fp32 value): bfv — bits to fp32, bfu — fp32 rounded to bf16 (nearest
//even) as bits; v8_at / v8_put — value k (0 .. 7) of a 16-byte unit of eight 16-bit values
//------------------------------------------------------------
__device__ __forceinline__ float bfv(uint32_t u)
{
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ uint32_t bfu(float f)
{
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ uint32_t v8_at(const uint4 & v, uint32_t k)
{
    const uint32_t w = k < 2 ? v.x : k < 4 ? v.y : k < 6 ? v.z : v.w;
    return (w >> ((k & 1) * 16)) & 0xffffu;
}

__device__ __forceinline__ void v8_put(uint4 & v, uint32_t k, uint32_t u)
{
    uint32_t & w = k < 2 ? v.x : k < 4 ? v.y : k < 6 ? v.z : v.w;
    w |= u << ((k & 1) * 16);
}

//------------------------------------------------------------
//Func : normmod_k
//one row a warp (a block): n = RMSNorm(x) w (fp32 inside, bf16 out, as torch's fused rms_norm); with a table, then
//y = bf16(bf16(n bf16(1 + scale)) + shift), scale / shift the table row of the row's index (AdaLN), else y = n. With acc, the
//row's gated residual first (gres_k's: x = bf16(x + bf16(gate bf16(acc))), written back), so the residual and the norm after it
//read the row once. Eight values a lane in 16-byte units; the row's sum of squares in the order of the former kernel (256
//threads, thread t the channels t, t + 256, ... by fused multiply-adds, then each 32 threads by the lane tree and the eight
//warps in turn): lane r keeps the partial sums of the former threads 8 r .. 8 r + 7, so the same values (2026-12-12; was one
//value a thread, the residual a kernel of its own)
//  in: x [rows][dim] (bf16; in / out with acc); w (bf16); tab (bf16, or NULL); ts — a table row's values; idx — each row's table
//      row; o_shift, o_scale — the parts' offsets in a table row; dim (a multiple of 256); y; acc [rows][dim] (or NULL);
//      o_gate — the gate's offset in a table row (with acc and tab)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(32) normmod_k(bf16 * x, const bf16 * w, const bf16 * tab, uint32_t ts, const int32_t * idx, uint32_t o_shift,
                                                uint32_t o_scale, uint32_t dim, bf16 * y, const bf16 * acc, uint32_t o_gate)
{
    const uint64_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x, nu = dim / 8;
    uint4 * xr = reinterpret_cast<uint4 *>(x + row * dim);
    const bf16 * t = tab ? tab + QML_CAST(uint64_t, idx[row]) * ts : nullptr;
    const uint4 * ar = acc ? reinterpret_cast<const uint4 *>(acc + row * dim) : nullptr;
    const uint4 * gr = acc && t ? reinterpret_cast<const uint4 *>(t + o_gate) : nullptr;
    float ss[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    for (uint32_t u = lane; u < nu; u += 32)
    {
        uint4 v = xr[u];
        if (ar)
        {
            const uint4 a = ar[u];
            uint4 g = a, o = make_uint4(0, 0, 0, 0);
            if (gr)
                g = gr[u];
            for (uint32_t k = 0; k < 8; k++)
            {
                float d = bfv(v8_at(a, k));
                if (gr)
                    d = rb(bfv(v8_at(g, k)) * d);
                v8_put(o, k, bfu(bfv(v8_at(v, k)) + d));
            }
            xr[u] = v = o;
        }
        for (uint32_t k = 0; k < 8; k++)
        {
            const float f = bfv(v8_at(v, k));
            ss[k] = fmaf(f, f, ss[k]);
        }
    }
    // the former block_sum: lanes 16 apart (here 2), 8 apart (1), then 4, 2, 1 apart (the lane's own eight); the warps in turn
    for (uint32_t k = 0; k < 8; k++)
        ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], 2);
    for (uint32_t k = 0; k < 8; k++)
        ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], 1);
    const float q0 = ss[0] + ss[4], q1 = ss[1] + ss[5], q2 = ss[2] + ss[6], q3 = ss[3] + ss[7];
    const float ws = (q0 + q2) + (q1 + q3);
    float tot = 0.f;
    for (uint32_t wp = 0; wp < 8; wp++)
        tot += __shfl_sync(0xffffffffu, ws, 4 * wp);
    const float r = rsqrtf(tot / QML_CAST(float, dim) + k_eps);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w);
    const uint4 * scr = t ? reinterpret_cast<const uint4 *>(t + o_scale) : nullptr, * shr = t ? reinterpret_cast<const uint4 *>(t + o_shift) : nullptr;
    uint4 * yr = reinterpret_cast<uint4 *>(y + row * dim);
    for (uint32_t u = lane; u < nu; u += 32)
    {
        const uint4 v = xr[u], wv = wr[u];
        uint4 sc = v, sh = v, o = make_uint4(0, 0, 0, 0);
        if (t)
            sc = scr[u], sh = shr[u];
        for (uint32_t k = 0; k < 8; k++)
        {
            float n = rb(bfv(v8_at(v, k)) * r * bfv(v8_at(wv, k)));
            if (t)
                n = rb(rb(n * rb(1.f + bfv(v8_at(sc, k)))) + bfv(v8_at(sh, k)));
            v8_put(o, k, bfu(n));
        }
        yr[u] = o;
    }
}

//------------------------------------------------------------
//Func : gres_k
//h = bf16(h + bf16(gate bf16(acc))) (gated residual of a bf16 linear's output; no table: h = bf16(h + bf16(acc))). One row a
//block, eight values a thread in 16-byte units (2026-12-12: was one value a thread with a 64-bit division each; the same
//values)
//  in: h [rows][dim] (in / out); acc [rows][dim] (the GEMM's bf16 output); tab; ts; idx; o_gate; dim (a multiple of 8)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) gres_k(bf16 * h, const bf16 * acc, const bf16 * tab, uint32_t ts, const int32_t * idx, uint32_t o_gate,
                                              uint32_t dim)
{
    const uint64_t r = blockIdx.x;
    uint4 * hr = reinterpret_cast<uint4 *>(h + r * dim);
    const uint4 * ar = reinterpret_cast<const uint4 *>(acc + r * dim);
    const uint4 * tr = tab ? reinterpret_cast<const uint4 *>(tab + QML_CAST(uint64_t, idx[r]) * ts + o_gate) : nullptr;
    for (uint32_t u = threadIdx.x; u < dim / 8; u += blockDim.x)
    {
        const uint4 a = ar[u], x = hr[u];
        uint4 g = a, y = make_uint4(0, 0, 0, 0);
        if (tr)
            g = tr[u];
        for (uint32_t k = 0; k < 8; k++)
        {
            float o = bfv(v8_at(a, k));
            if (tr)
                o = rb(bfv(v8_at(g, k)) * o);
            v8_put(y, k, bfu(bfv(v8_at(x, k)) + o));
        }
        hr[u] = y;
    }
}

//------------------------------------------------------------
//Func : qkv_k
//one row a block, 8 warps; a warp takes heads w, w + 8, ... and each lane the channels lane, 32 + lane, 64 + lane, 96 + lane
//of a head: q, k = RoPE(RMSNorm_head(bf16(acc)) w) (RoPE: rotate-half over the first 96 channels, x cos + rot(x) sin with each
//product and the sum rounded to bf16, as the reference's bf16 ops), v = bf16(acc); all three written as f16 (the bf16 values
//exactly) [rows][heads][128]. The head's sum of squares in the order of the former kernel (128 threads, a head at a time with
//block barriers: each 32 channels by the same lane tree, then the four in turn), so the same values (2026-12-12)
//  in: acc [rows][3 inner] (q | k | v: the GEMM's bf16 output); nq, nk (bf16 [128]); cs — [rows][2][96] bf16 cos, sin (NULL: no
//      RoPE); q, k, v
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) qkv_k(const bf16 * acc, const bf16 * nq, const bf16 * nk, const bf16 * cs, __half * q, __half * k,
                                             __half * v)
{
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint64_t r = blockIdx.x;
    const bf16 * a = acc + r * 3 * k_inner;
    float c[3] = { 1.f, 1.f, 1.f }, sn[3] = { 0.f, 0.f, 0.f }, wq[4], wk[4];
    for (uint32_t j = 0; j < 4; j++)
    {
        wq[j] = __bfloat162float(nq[j * 32 + lane]), wk[j] = __bfloat162float(nk[j * 32 + lane]);
        if (cs && j < 3)
            c[j] = __bfloat162float(cs[r * 2 * k_rope + j * 32 + lane]), sn[j] = __bfloat162float(cs[r * 2 * k_rope + k_rope + j * 32 + lane]);
    }
    for (uint32_t hh = warp; hh < k_heads; hh += 8)
    {
        for (uint32_t part = 0; part < 2; part++)
        {
            const float * w = part ? wk : wq;
            const bf16 * x0 = a + part * k_inner + hh * k_hd + lane;
            float x[4], ss[4], n[4];
            for (uint32_t j = 0; j < 4; j++)
            {
                x[j] = __bfloat162float(x0[j * 32]);
                ss[j] = x[j] * x[j];
            }
            for (int o = 16; o > 0; o >>= 1)
                for (uint32_t j = 0; j < 4; j++)
                    ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
            float t = 0.f;
            for (uint32_t j = 0; j < 4; j++)
                t += ss[j];
            const float rr = rsqrtf(t / QML_CAST(float, k_hd) + k_eps);
            for (uint32_t j = 0; j < 4; j++)
                n[j] = rb(x[j] * rr * w[j]);
            float y[4] = { n[0], n[1], n[2], n[3] };
            if (cs)
            {
                // the partner of channel d: d + 48 below 48 (negated), d - 48 from 48 on: always lane ^ 16 of another quarter
                const float p0 = __shfl_xor_sync(0xffffffffu, n[0], 16), p1 = __shfl_xor_sync(0xffffffffu, n[1], 16),
                            p2 = __shfl_xor_sync(0xffffffffu, n[2], 16);
                const float rot[3] = { lane < 16 ? -p1 : -p2, lane < 16 ? -p2 : p0, lane < 16 ? p0 : p1 };
                for (uint32_t j = 0; j < 3; j++)
                    y[j] = rb(rb(n[j] * c[j]) + rb(rot[j] * sn[j]));
            }
            __half * o = (part ? k : q) + (r * k_heads + hh) * k_hd + lane;
            for (uint32_t j = 0; j < 4; j++)
                o[j * 32] = __float2half_rn(y[j]);
        }
        const bf16 * x0 = a + 2 * k_inner + hh * k_hd + lane;
        __half * o = v + (r * k_heads + hh) * k_hd + lane;
        for (uint32_t j = 0; j < 4; j++)
            o[j * 32] = __float2half_rn(__bfloat162float(x0[j * 32]));
    }
}

//------------------------------------------------------------
//Func : swiglu_k
//y = bf16(bf16(acc[:, :f]) bf16(silu(bf16(acc[:, f:])))) (diffusers SwiGLU: hidden, gate = proj(x).chunk(2); hidden silu(gate)).
//One row a block, eight values a thread in 16-byte units (2026-12-12; the same values)
//  in: acc [rows][2 f] (the GEMM's bf16 output); f (a multiple of 8); y [rows][f]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) swiglu_k(const bf16 * acc, uint32_t f, bf16 * y)
{
    const uint64_t r = blockIdx.x;
    const uint4 * hr = reinterpret_cast<const uint4 *>(acc + r * 2 * f), * gr = reinterpret_cast<const uint4 *>(acc + r * 2 * f + f);
    uint4 * yr = reinterpret_cast<uint4 *>(y + r * f);
    for (uint32_t u = threadIdx.x; u < f / 8; u += blockDim.x)
    {
        const uint4 hv = hr[u], gv = gr[u];
        uint4 o = make_uint4(0, 0, 0, 0);
        for (uint32_t k = 0; k < 8; k++)
        {
            const float h = bfv(v8_at(hv, k)), g = bfv(v8_at(gv, k));
            v8_put(o, k, bfu(h * rb(g / (1.f + expf(-g)))));
        }
        yr[u] = o;
    }
}

//------------------------------------------------------------
//Func : h2b_k
//eight values a thread in 16-byte units (2026-12-12; the same values)
//  in: h (f16); n — values (a multiple of 8); o (bf16)
// out: none
//------------------------------------------------------------
__global__ void h2b_k(const __half * h, uint64_t n, bf16 * o)
{
    const uint4 * hv = reinterpret_cast<const uint4 *>(h);
    uint4 * ov = reinterpret_cast<uint4 *>(o);
    for (uint64_t i = blockIdx.x * QML_CAST(uint64_t, blockDim.x) + threadIdx.x; i < n / 8; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
    {
        const uint4 x = hv[i];
        uint4 y = make_uint4(0, 0, 0, 0);
        for (uint32_t k = 0; k < 8; k++)
            v8_put(y, k, bfu(__half2float(__ushort_as_half(QML_CAST(unsigned short, v8_at(x, k))))));
        ov[i] = y;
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
//Type : lin_t — a bf16 weight [n][k] on the device
//------------------------------------------------------------
struct lin_t
{
    bf16 *   w = nullptr;
    uint32_t n = 0, k = 0;
    // a LoRA applied at run time (dit_open's lora): la [parts x r][k] (the parts' A stacked), lb [n][r] (their B x alpha / r,
    // stacked in the order of w's rows); parts 3 for the stacked Q | K | V
    bf16 *   la = nullptr, * lb = nullptr;
    uint32_t lr = 0, lp = 1;
    float    ls = 0.f;
};

//------------------------------------------------------------
//Type : blk_t — one block's device weights (q | k | v rows stacked) and its AdaLN projection's place in the host image
//------------------------------------------------------------
struct blk_t
{
    lin_t  qkv, o, f1, f2;
    bf16 * n1 = nullptr, * n2 = nullptr, * nq = nullptr, * nk = nullptr;   // [dim], [dim], [128], [128]
    size_t ada = 0;                                                         // AdaLN weight [k_ada][k_temb] then bias [k_ada] (host)
};
} // namespace

//------------------------------------------------------------
//Type : dit_model — weights, plans, buffers (qml_gen_dit.h)
//------------------------------------------------------------
struct dit_model
{
    int                    device = 0;
    cudaStream_t           st = nullptr;
    uint32_t               max_l = 0;
    uint32_t               cap_l = 0, cap_t = 0;           // rows and timesteps the pass buffers hold now (bufs_make)
    uint8_t *              dev = nullptr;               // the device weights
    size_t                 dev_bytes = 0;
    uint8_t *              host = nullptr;              // pinned: every block's AdaLN projection
    size_t                 host_bytes = 0;
    std::vector<blk_t>     blk, ref;                    // transformer blocks, token refiner blocks
    lin_t                  ctx, nout;                   // context embedder [5376][5120], norm_out.linear [10752][2688]
    bf16 *                 ctx_b = nullptr, * nout_b = nullptr, * ref_norm = nullptr, * out_norm = nullptr;
    float *                pin_w = nullptr, * pin_b = nullptr, * ain_w = nullptr, * ain_b = nullptr;     // proj_in, audio_proj_in (device fp32)
    float *                pout_w = nullptr, * pout_b = nullptr, * aout_w = nullptr, * aout_b = nullptr; // proj_out, audio_proj_out
    std::vector<float>     t1w, t1b, t2w, t2b;          // time embedder (host fp32)
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, bool>, qml_tensor_gemm_plan_t *> plans;   // (n, k, max_m, bf16 output)
    qml_attention_sdpa_t * sa = nullptr, * sr = nullptr;   // self-attention over the packed rows; the refiner's over the text
    std::map<uint32_t, qml_attention_sdpa_t *> srx;       // the refiner's for more than k_text_max text rows, per row capacity
    uint32_t               tcap = k_text_max;           // the refiner's GEMM plans' rows for this pass's text
    // buffers
    bf16 *   h = nullptr;                 // the residual stream [max_l][dim]
    bf16 *   xb = nullptr;                // GEMM input [k_chunk][ffn]
    float *  acc = nullptr;               // GEMM output [k_chunk][2 ffn]
    __half * q = nullptr, * k = nullptr, * v = nullptr, * o = nullptr;   // [max_l][inner]
    bf16 *   cs = nullptr;                // RoPE [max_l][2][96]
    int32_t * aidx = nullptr, * tidx = nullptr, * ridx = nullptr;          // AdaLN row, timestep, gather rows [max_l]
    bf16 *   wst = nullptr;               // one AdaLN projection staged on the device [k_ada][k_temb]
    bf16 *   ada_b = nullptr;             // its bias [k_ada]
    bf16 *   tab = nullptr;               // AdaLN tables [k_layers][cap_t][k_ada]
    bf16 *   ntab = nullptr;              // norm_out table [k_t_max][2 dim]
    bf16 *   temb = nullptr;              // silu(temb) [k_t_max][k_temb]
    float *  tacc = nullptr;              // [k_t_max][k_ada]
    float *  io = nullptr;                // fp32 rows in / out [max_l][max(5120, 96 ...)]
    bool     own_host = true;             // false: another instance's AdaLN image (dit_open with share)
    std::vector<float> tlist;             // the timesteps whose tables tab / ntab hold, in their order
    qml_attention_sdpa_t * sp = nullptr;  // split passes: own query rows x all keys
    uint8_t * lora = nullptr;             // the LoRA's A / B (device), when dit_open had one
    float *  lt = nullptr;                // LoRA A outputs [k_chunk][k_lora_cols] (fp32), then
    bf16 *   ltb = nullptr;               // as bf16
    uint32_t sp_q = 0, sp_kv = 0;
    cudaEvent_t ev_push[k_layers] = {}, ev_attn[k_layers] = {};   // split passes: this GPU's K / V rows sent, its attention read them
    cudaStream_t cp = nullptr;            // split passes: the K / V sends beside the kernels
    std::map<std::tuple<uint32_t, uint32_t>, qml_tensor_gemm_plan_t *> plans32;   // fp32 projections (n, k): fp32 GEMMs without TF32
    cudaEvent_t ev_rows = nullptr;        // split passes: a piece of K / V rows ready to send
};

namespace
{

//------------------------------------------------------------
//Func : plan_of
//  in: m; n, k; max_m
// out: the GEMM plan of the shape (made once) or NULL
//------------------------------------------------------------
qml_tensor_gemm_plan_t * plan_of(dit_model * m, uint32_t n, uint32_t k, uint32_t max_m, size_t ws = 0, bool b16 = false)
{
    const auto key = std::make_tuple(n, k, max_m, b16);
    auto it = m->plans.find(key);
    if (it != m->plans.end())
        return it->second;
    qml_tensor_gemm_plan_t * p = nullptr;
    if ((b16 ? qml_tensor_gemm_plan_create_ptrs(n, k, max_m, 0, ws, QML_TENSOR_T_BF16, &p) : qml_tensor_gemm_plan_create(n, k, max_m, ws, &p)) != QML_TENSOR_OK)
        return nullptr;
    qml_tensor_gemm_plan_by_rows(p);
    m->plans[key] = p;
    return p;
}

//------------------------------------------------------------
//Func : gemm
//out[rows][n] = x[rows][k] (bf16) W^T: fp32, or (b16) each sum rounded to bf16 by the GEMM (the reference's bf16 linear output);
//with the linear's LoRA (b16 only): out = bf16(bf16(W x) + (B x alpha / r) bf16(A x)), the product added in place by the GEMM
//  in: m; l; x; rows; max_m; out — float or bf16 [rows][n]; b16
// out: true when it ran
//------------------------------------------------------------
bool gemm(dit_model * m, const lin_t & l, const bf16 * x, uint32_t rows, uint32_t max_m, void * out, bool b16 = false)
{
    qml_tensor_gemm_plan_t * p = plan_of(m, l.n, l.k, max_m, 0, b16);
    if (!p || qml_tensor_gemm_run(p, x, l.k, l.w, static_cast<float *>(out), l.n, rows, m->st) != QML_TENSOR_OK)
        return false;
    if (!l.la)
        return true;
    if (!b16)
        return false;
    const uint32_t ra = l.lp * l.lr, np = l.n / l.lp;
    qml_tensor_gemm_plan_t * pa = plan_of(m, ra, l.k, k_chunk, 8ull << 20, true), * pb = plan_of(m, np, l.lr, k_chunk, 8ull << 20, true);
    if (!pa || !pb || qml_tensor_gemm_run(pa, x, l.k, l.la, static_cast<float *>(static_cast<void *>(m->ltb)), ra, rows, m->st) != QML_TENSOR_OK)
        return false;
    bf16 * ob = static_cast<bf16 *>(out);
    for (uint32_t q = 0; q < l.lp; q++)
        if (qml_tensor_gemm_run_add(pb, m->ltb + q * l.lr, ra, l.lb + QML_CAST(size_t, q) * np * l.lr, static_cast<float *>(static_cast<void *>(ob + q * np)), l.n,
                                    rows, m->st) != QML_TENSOR_OK)
            return false;
    return true;
}

//------------------------------------------------------------
//Func : to32_k
//  in: x [n] bf16; n; y [n] (out) — fp32
// out: none
//------------------------------------------------------------
__global__ void to32_k(const bf16 * x, uint64_t n, float * y)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        y[i] = __bfloat162float(x[i]);
}

//------------------------------------------------------------
//Func : bias32_k
//  in: y [rows][n] (in / out) — y + b; b [n]; n; rows x n
// out: none
//------------------------------------------------------------
__global__ void bias32_k(float * y, const float * b, uint32_t n, uint64_t rn)
{
    for (uint64_t i = QML_CAST(uint64_t, blockIdx.x) * blockDim.x + threadIdx.x; i < rn; i += QML_CAST(uint64_t, gridDim.x) * blockDim.x)
        y[i] += b[i % n];
}

//------------------------------------------------------------
//Func : lin32
//y[rows][n] = x[rows][k] w^T + b in fp32 (the fp32 input / output projections, as PyTorch's fp32 Linear: an fp32 GEMM without
//TF32, then the bias)
//  in: m; x (fp32); w [n][k]; b; rows (up to k_chunk); n; k; y (out)
// out: true when it ran
//------------------------------------------------------------
bool lin32(dit_model * m, const float * x, const float * w, const float * b, uint32_t rows, uint32_t n, uint32_t k, float * y)
{
    auto & p = m->plans32[std::make_tuple(n, k)];
    if (!p && qml_tensor_gemm_plan_create_f32(n, k, k_chunk, 8ull << 20, &p) != QML_TENSOR_OK)
        return false;
    if (qml_tensor_gemm_run(p, x, k, w, y, n, rows, m->st) != QML_TENSOR_OK)
        return false;
    bias32_k<<<grid_of(QML_CAST(uint64_t, rows) * n), 256, 0, m->st>>>(y, b, n, QML_CAST(uint64_t, rows) * n);
    return true;
}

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
    //the next place (256-byte aligned) of bytes, filled from the named tensors (stacked) of the dtype given when not dry
    //  in: names; dtype — "BF16" or "F32"; bytes
    // out: the place's device pointer (dry: NULL)
    //------------------------------------------------------------
    uint8_t * take(const std::vector<std::string> & names, const char * dtype, size_t bytes)
    {
        const size_t o = at;
        at += (bytes + 255) / 256 * 256;
        size_t sum = 0;
        for (const std::string & nm : names)
        {
            auto it = ix->find(nm);
            if (it == ix->end() || it->second.dtype != dtype)
            {
                why = nm + (it == ix->end() ? " (missing)" : " (dtype " + it->second.dtype + ")");
                return nullptr;
            }
            if (!dry)
            {
                if (it->second.bytes > stage_bytes || !read_raw(it->second, stage) ||
                    cudaMemcpy(dev + o + sum, stage, it->second.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                {
                    why = nm + " (read)";
                    return nullptr;
                }
            }
            sum += it->second.bytes;
        }
        if (sum != bytes)
            why = names[0] + " (size " + std::to_string(sum) + ", expected " + std::to_string(bytes) + ")";
        return dry ? nullptr : dev + o;
    }
};

//------------------------------------------------------------
//Func : lay_block
//one block's device weights (q | k | v stacked)
//  in: L; p — the block's name prefix; b (out)
// out: none (L.why on a failure)
//------------------------------------------------------------
//Func : as_bf16
//  in: p — a place in the device image (256-byte aligned by the loader)
// out: p as bf16 values
//------------------------------------------------------------
bf16 * as_bf16(uint8_t * p)
{
    return static_cast<bf16 *>(static_cast<void *>(p));
}

//------------------------------------------------------------
//Func : as_f32
//  in: p — a place in the device image (256-byte aligned by the loader)
// out: p as fp32 values
//------------------------------------------------------------
float * as_f32(uint8_t * p)
{
    return static_cast<float *>(static_cast<void *>(p));
}

//------------------------------------------------------------
void lay_block(loader_t & L, const std::string & p, blk_t & b)
{
    const size_t big = QML_CAST(size_t, k_inner) * k_dim * 2;
    b.qkv = { as_bf16(L.take({ p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight" }, "BF16", 3 * big)), 3 * k_inner, k_dim };
    b.o = { as_bf16(L.take({ p + "attn.to_out.0.weight" }, "BF16", big)), k_dim, k_inner };
    b.f1 = { as_bf16(L.take({ p + "ff.net.0.proj.weight" }, "BF16", QML_CAST(size_t, 2) * k_ffn * k_dim * 2)), 2 * k_ffn, k_dim };
    b.f2 = { as_bf16(L.take({ p + "ff.net.2.weight" }, "BF16", QML_CAST(size_t, k_ffn) * k_dim * 2)), k_dim, k_ffn };
    b.n1 = as_bf16(L.take({ p + "norm1.weight" }, "BF16", k_dim * 2));
    b.n2 = as_bf16(L.take({ p + "norm2.weight" }, "BF16", k_dim * 2));
    b.nq = as_bf16(L.take({ p + "attn.norm_q.weight" }, "BF16", k_hd * 2));
    b.nk = as_bf16(L.take({ p + "attn.norm_k.weight" }, "BF16", k_hd * 2));
}

//------------------------------------------------------------
//Func : lay_all
//every device weight in one fixed order
//  in: m; L
// out: none (L.why)
//------------------------------------------------------------
void lay_all(dit_model * m, loader_t & L)
{
    m->blk.assign(k_layers, blk_t());
    m->ref.assign(k_refine, blk_t());
    for (uint32_t i = 0; i < k_layers && L.why.empty(); i++)
        lay_block(L, "transformer_blocks." + std::to_string(i) + ".", m->blk[i]);
    for (uint32_t i = 0; i < k_refine && L.why.empty(); i++)
        lay_block(L, "token_refiner.refiner_blocks." + std::to_string(i) + ".", m->ref[i]);
    if (!L.why.empty())
        return;
    m->ctx = { as_bf16(L.take({ "context_embedder.weight" }, "BF16", QML_CAST(size_t, k_dim) * k_text * 2)), k_dim, k_text };
    m->ctx_b = as_bf16(L.take({ "context_embedder.bias" }, "BF16", k_dim * 2));
    m->ref_norm = as_bf16(L.take({ "token_refiner.final_norm.weight" }, "BF16", k_dim * 2));
    m->out_norm = as_bf16(L.take({ "norm_out.norm.weight" }, "BF16", k_dim * 2));
    m->nout = { as_bf16(L.take({ "norm_out.linear.weight" }, "BF16", QML_CAST(size_t, 2) * k_dim * k_temb * 2)), 2 * k_dim, k_temb };
    m->nout_b = as_bf16(L.take({ "norm_out.linear.bias" }, "BF16", 2 * k_dim * 2));
    m->pin_w = as_f32(L.take({ "proj_in.weight" }, "F32", QML_CAST(size_t, k_dim) * k_vin * 4));
    m->pin_b = as_f32(L.take({ "proj_in.bias" }, "F32", k_dim * 4));
    m->ain_w = as_f32(L.take({ "audio_proj_in.weight" }, "F32", QML_CAST(size_t, k_dim) * k_ain * 4));
    m->ain_b = as_f32(L.take({ "audio_proj_in.bias" }, "F32", k_dim * 4));
    m->pout_w = as_f32(L.take({ "proj_out.weight" }, "F32", QML_CAST(size_t, k_vin) * k_dim * 4));
    m->pout_b = as_f32(L.take({ "proj_out.bias" }, "F32", k_vin * 4));
    m->aout_w = as_f32(L.take({ "audio_proj_out.weight" }, "F32", QML_CAST(size_t, k_ain) * k_dim * 4));
    m->aout_b = as_f32(L.take({ "audio_proj_out.bias" }, "F32", k_ain * 4));
}

//------------------------------------------------------------
//Func : host_f32
//  in: ix; name; n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string host_f32(const std::map<std::string, qml_st_entry_t> & ix, const std::string & name, size_t n, std::vector<float> & out)
{
    auto it = ix.find(name);
    if (it == ix.end() || it->second.dtype != "F32" || it->second.bytes != n * 4)
        return name + " (F32 [" + std::to_string(n) + "])";
    out.resize(n);
    return read_raw(it->second, out.data()) ? "" : name + " (read)";
}

//------------------------------------------------------------
//Func : temb_of
//the time embedding of one timestep on the host in fp32 (diffusers Timesteps(256, flip_sin_to_cos, shift 0), then
//TimestepEmbedding: Linear, SiLU, Linear), then silu() as the AdaLN projections take it
//  in: m; t; out [k_temb]
// out: none
//------------------------------------------------------------
void temb_of(const dit_model * m, float t, float * out)
{
    float e[k_freq], h[k_temb_h];
    const uint32_t half = k_freq / 2;
    for (uint32_t i = 0; i < half; i++)
    {
        const float a = t * expf(-logf(10000.f) * QML_CAST(float, i) / QML_CAST(float, half));
        e[i] = cosf(a), e[half + i] = sinf(a);
    }
    for (uint32_t j = 0; j < k_temb_h; j++)
    {
        float s = m->t1b[j];
        for (uint32_t i = 0; i < k_freq; i++)
            s = fmaf(m->t1w[QML_CAST(size_t, j) * k_freq + i], e[i], s);
        h[j] = s / (1.f + expf(-s));
    }
    for (uint32_t j = 0; j < k_temb; j++)
    {
        float s = m->t2b[j];
        for (uint32_t i = 0; i < k_temb_h; i++)
            s = fmaf(m->t2w[QML_CAST(size_t, j) * k_temb_h + i], h[i], s);
        out[j] = s / (1.f + expf(-s));
    }
}

//------------------------------------------------------------
//Func : blk_qkv
//a block's first part for rows r0 .. r0 + n: norm1 (+ AdaLN), the q | k | v GEMM, q / k norms and RoPE (q, k, v at their rows);
//split passes (o set): in pieces of k_push_rows, each piece's K / V rows sent to o on the copy stream once ready (after o_read:
//the other's previous attention read its K / V), sent recorded after the last
//  in: m; b; r0, n; tab (or NULL: refiner); cs (or NULL); o (or NULL); o_read (or NULL); sent
// out: empty, or what failed
//------------------------------------------------------------
std::string blk_qkv(dit_model * m, const blk_t & b, uint32_t r0, uint32_t n, const bf16 * tab, const bf16 * cs, dit_model * o, cudaEvent_t o_read,
                    cudaEvent_t sent)
{
    const uint32_t ts = 6 * k_dim, mm = tab ? k_chunk : m->tcap, step = o ? k_push_rows : k_chunk;
    const size_t kb = QML_CAST(size_t, k_inner) * 2;   // bytes of one K / V row
    if (o && o_read && cudaStreamWaitEvent(m->cp, o_read, 0) != cudaSuccess)   // the other's previous attention read its K / V
        return "event";
    for (uint32_t c0 = r0; c0 < r0 + n; c0 += step)
    {
        const uint32_t c = std::min(step, r0 + n - c0);
        normmod_k<<<c, 32, 0, m->st>>>(m->h + QML_CAST(size_t, c0) * k_dim, b.n1, tab, ts, m->aidx + c0, 0, k_dim, k_dim, m->xb, nullptr, 0);
        bf16 * ab = static_cast<bf16 *>(static_cast<void *>(m->acc));   // the GEMM's bf16 output
        if (!gemm(m, b.qkv, m->xb, c, mm, ab, true))
            return "QKV GEMM";
        qkv_k<<<c, 256, 0, m->st>>>(ab, b.nq, b.nk, cs ? cs + QML_CAST(size_t, c0) * 2 * k_rope : nullptr, m->q + QML_CAST(size_t, c0) * k_inner,
                                     m->k + QML_CAST(size_t, c0) * k_inner, m->v + QML_CAST(size_t, c0) * k_inner);
        // this piece's K / V rows to the other GPU on the copy stream, beside the next piece's GEMM
        if (o && (cudaEventRecord(m->ev_rows, m->st) != cudaSuccess || cudaStreamWaitEvent(m->cp, m->ev_rows, 0) != cudaSuccess ||
                  cudaMemcpyPeerAsync(o->k + QML_CAST(size_t, c0) * k_inner, o->device, m->k + QML_CAST(size_t, c0) * k_inner, m->device, c * kb, m->cp) != cudaSuccess ||
                  cudaMemcpyPeerAsync(o->v + QML_CAST(size_t, c0) * k_inner, o->device, m->v + QML_CAST(size_t, c0) * k_inner, m->device, c * kb, m->cp) != cudaSuccess))
            return "K / V rows to the other GPU";
    }
    if (o && cudaEventRecord(sent, m->cp) != cudaSuccess)
        return "event";
    return "";
}

//------------------------------------------------------------
//Func : blk_rest
//a block's second part for rows r0 .. r0 + n: self-attention of those query rows against all L keys (ev recorded after it, when
//given), the output projection and gated residual, norm2 (+ AdaLN), SwiGLU and its gated residual
//  in: m; b; r0, n; L; tab; sdpa; ev (or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string blk_rest(dit_model * m, const blk_t & b, uint32_t r0, uint32_t n, uint32_t L, const bf16 * tab, qml_attention_sdpa_t * sdpa, cudaEvent_t ev)
{
    const uint32_t ts = 6 * k_dim, mm = tab ? k_chunk : m->tcap;
    if (qml_attention_sdpa_prefill_h(sdpa, m->q + QML_CAST(size_t, r0) * k_inner, m->k, m->v, m->o + QML_CAST(size_t, r0) * k_inner, n, L, m->st) !=
        QML_TENSOR_OK)
        return "self-attention";
    if (ev && cudaEventRecord(ev, m->st) != cudaSuccess)
        return "event";
    for (uint32_t c0 = r0; c0 < r0 + n; c0 += k_chunk)
    {
        const uint32_t c = std::min(k_chunk, r0 + n - c0);
        bf16 * hr = m->h + QML_CAST(size_t, c0) * k_dim, * ab = static_cast<bf16 *>(static_cast<void *>(m->acc));   // the GEMMs' bf16 outputs
        h2b_k<<<grid_of(QML_CAST(uint64_t, c) * k_inner / 8), 256, 0, m->st>>>(m->o + QML_CAST(size_t, c0) * k_inner, QML_CAST(uint64_t, c) * k_inner, m->xb);
        if (!gemm(m, b.o, m->xb, c, mm, ab, true))
            return "output GEMM";
        // the attention's gated residual and norm2 (+ AdaLN) of the row in one kernel
        normmod_k<<<c, 32, 0, m->st>>>(hr, b.n2, tab, ts, m->aidx + c0, 3 * k_dim, 4 * k_dim, k_dim, m->xb, ab, 2 * k_dim);
        if (!gemm(m, b.f1, m->xb, c, mm, ab, true))
            return "FFN GEMM";
        swiglu_k<<<c, 256, 0, m->st>>>(ab, k_ffn, m->xb);
        if (!gemm(m, b.f2, m->xb, c, mm, ab, true))
            return "FFN GEMM";
        gres_k<<<c, 256, 0, m->st>>>(hr, ab, tab, ts, m->aidx + c0, 5 * k_dim, k_dim);
    }
    return cudaGetLastError() == cudaSuccess ? "" : "block kernels";
}

//------------------------------------------------------------
//Func : bfb
//  in: f
// out: f rounded to bf16 (nearest even), its bits
//------------------------------------------------------------
uint16_t bfb(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return QML_CAST(uint16_t, u >> 16);
}

//------------------------------------------------------------
//Func : tables
//the AdaLN tables of timesteps (every block's projection staged from the pinned host image) and norm_out's, into tab / ntab
//rows 0 .. n - 1; m->tlist = t
//  in: m; t; n (1 .. k_t_max)
// out: empty, or what failed
//------------------------------------------------------------
std::string tables(dit_model * m, const float * t, uint32_t n)
{
    std::vector<float> te(QML_CAST(size_t, n) * k_temb);
    std::vector<uint16_t> teb(te.size());
    {
        // a timestep's embedding is one serial chain of fused multiply-adds on the host (37 ms each on H200's Xeon: 3.6 s of a
        // 50-step schedule's 98 timesteps): the timesteps on host threads, each computed as before (the same values)
        const uint32_t nt = std::min(n, std::max(1u, std::min(32u, std::thread::hardware_concurrency())));
        std::vector<std::thread> th;
        for (uint32_t w = 0; w < nt; w++)
            th.emplace_back([&, w] {
                for (uint32_t i = w; i < n; i += nt)
                    temb_of(m, t[i], te.data() + QML_CAST(size_t, i) * k_temb);
            });
        for (std::thread & x : th)
            x.join();
    }
    for (size_t i = 0; i < te.size(); i++)
        teb[i] = bfb(te[i]);
    if (cudaSetDevice(m->device) != cudaSuccess || cudaMemcpyAsync(m->temb, teb.data(), teb.size() * 2, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "time embedding";
    const size_t ada_w = QML_CAST(size_t, k_ada) * k_temb * 2;
    for (uint32_t i = 0; i < k_layers; i++)
    {
        const lin_t a = { m->wst, k_ada, k_temb };
        if (cudaMemcpyAsync(m->wst, m->host + m->blk[i].ada, ada_w, cudaMemcpyHostToDevice, m->st) != cudaSuccess ||
            cudaMemcpyAsync(m->ada_b, m->host + m->blk[i].ada + ada_w, k_ada * 2, cudaMemcpyHostToDevice, m->st) != cudaSuccess ||
            !gemm(m, a, m->temb, n, k_t_max, m->tacc))
            return "AdaLN projection " + std::to_string(i);
        bias_cvt_k<<<grid_of(QML_CAST(uint64_t, n) * k_ada), 256, 0, m->st>>>(m->tacc, m->ada_b, k_ada, n, m->tab + QML_CAST(size_t, i) * m->cap_t * k_ada);
    }
    if (!gemm(m, m->nout, m->temb, n, k_t_max, m->tacc))
        return "norm_out projection";
    bias_cvt_k<<<grid_of(QML_CAST(uint64_t, n) * 2 * k_dim), 256, 0, m->st>>>(m->tacc, m->nout_b, 2 * k_dim, n, m->ntab);
    if (cudaStreamSynchronize(m->st) != cudaSuccess)
        return "tables";
    m->tlist.assign(t, t + n);
    return "";
}

//------------------------------------------------------------
//Func : prepare
//one instance's pass input: per row the AdaLN table row, timestep row and RoPE; the text (context embedder, refiner, final norm)
//and the video / audio rows (fp32 projections) into the packed sequence h (all rows, on every instance)
//  in: m; in; trow — each of in.t's row in the tables
// out: empty, or what failed
//------------------------------------------------------------
std::string prepare(dit_model * m, const dit_rows_t & in, const std::vector<int32_t> & trow)
{
    const uint32_t L = in.n;
    std::vector<int32_t> aidx(L), tidx(L);
    std::vector<uint16_t> cs(QML_CAST(size_t, L) * 2 * k_rope);
    float inv[16];
    for (uint32_t i = 0; i < 16; i++)
        inv[i] = 1.f / powf(10000.f, QML_CAST(float, 2 * i) / 32.f);
    for (uint32_t r = 0; r < L; r++)
    {
        tidx[r] = trow[QML_CAST(size_t, in.t_idx[r])], aidx[r] = tidx[r] * QML_CAST(int32_t, k_mod) + in.tag[r];
        for (uint32_t a = 0; a < 3; a++)
            for (uint32_t i = 0; i < 16; i++)
            {
                const float f = QML_CAST(float, in.pos[r * 3 + a]) * inv[i];
                const uint32_t d = a * 16 + i;
                for (uint32_t rep = 0; rep < 2; rep++)
                {
                    cs[QML_CAST(size_t, r) * 2 * k_rope + rep * 48 + d] = bfb(cosf(f));
                    cs[QML_CAST(size_t, r) * 2 * k_rope + k_rope + rep * 48 + d] = bfb(sinf(f));
                }
            }
    }
    if (cudaSetDevice(m->device) != cudaSuccess || cudaMemcpyAsync(m->aidx, aidx.data(), L * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess ||
        cudaMemcpyAsync(m->tidx, tidx.data(), L * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess ||
        cudaMemcpyAsync(m->cs, cs.data(), cs.size() * 2, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "row tables";
    std::vector<uint16_t> tb(QML_CAST(size_t, in.n_text) * k_text);
    for (size_t i = 0; i < tb.size(); i++)
        tb[i] = bfb(in.text[i]);
    bf16 * hsave = m->h;
    // the text's plans: those of k_text_max rows, or for a longer text (a presentation with images) ones for it in steps of 1024
    m->tcap = in.n_text <= k_text_max ? k_text_max : (in.n_text + 1023) / 1024 * 1024;
    qml_attention_sdpa_t * sr = m->sr;
    if (m->tcap > k_text_max)
    {
        qml_attention_sdpa_t *& px = m->srx[m->tcap];
        if (!px)
        {
            qml_attention_sdpa_params_t sp{};
            sp.hq = sp.hkv = k_heads, sp.d = k_hd, sp.max_q = sp.max_kv = m->tcap, sp.kv_row = k_inner, sp.kv_head = k_hd;
            sp.scale = 1.f / std::sqrt(QML_CAST(float, k_hd)), sp.full = 1;
            if (qml_attention_sdpa_create(&sp, &px) != QML_TENSOR_OK)
                return "refiner attention plan (" + std::to_string(m->tcap) + " rows)";
        }
        sr = px;
    }
    if (cudaMemcpyAsync(m->xb, tb.data(), tb.size() * 2, cudaMemcpyHostToDevice, m->st) != cudaSuccess || !gemm(m, m->ctx, m->xb, in.n_text, m->tcap, m->acc))
        return "context embedder";
    bf16 * th = QML_PTR_CAST(bf16 *, m->io);                  // the text stream [n_text][dim] (in the fp32 rows' buffer)
    bias_cvt_k<<<grid_of(QML_CAST(uint64_t, in.n_text) * k_dim), 256, 0, m->st>>>(m->acc, m->ctx_b, k_dim, in.n_text, th);
    m->h = th;
    std::string why;
    for (uint32_t i = 0; i < k_refine && why.empty(); i++)
    {
        why = blk_qkv(m, m->ref[i], 0, in.n_text, nullptr, nullptr, nullptr, nullptr, nullptr);
        if (why.empty())
            why = blk_rest(m, m->ref[i], 0, in.n_text, in.n_text, nullptr, sr, nullptr);
    }
    m->h = hsave;
    if (!why.empty())
        return "refiner: " + why;
    normmod_k<<<in.n_text, 32, 0, m->st>>>(th, m->ref_norm, nullptr, 0, nullptr, 0, 0, k_dim, m->xb, nullptr, 0);
    if (cudaMemsetAsync(m->h, 0, QML_CAST(size_t, L) * k_dim * 2, m->st) != cudaSuccess ||
        cudaMemcpyAsync(m->ridx, in.text_idx, in.n_text * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
        return "packed sequence";
    scatter_k<bf16><<<grid_of(QML_CAST(uint64_t, in.n_text) * k_dim), 256, 0, m->st>>>(m->xb, m->ridx, in.n_text, k_dim, m->h);
    for (uint32_t part = 0; part < 2; part++)
    {
        const uint32_t n = part ? in.n_audio : in.n_video, kk = part ? k_ain : k_vin;
        const int32_t * idx = part ? in.audio_idx : in.video_idx;
        for (uint32_t r0 = 0; r0 < n; r0 += k_chunk)
        {
            const uint32_t c = std::min(k_chunk, n - r0);
            if (cudaMemcpyAsync(m->io, (part ? in.audio : in.video) + QML_CAST(size_t, r0) * kk, QML_CAST(size_t, c) * kk * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess ||
                cudaMemcpyAsync(m->ridx, idx + r0, c * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
                return "input rows";
            if (!lin32(m, m->io, part ? m->ain_w : m->pin_w, part ? m->ain_b : m->pin_b, c, k_dim, kk, m->acc))
                return "input projection GEMM";
            scatter_k<float><<<grid_of(QML_CAST(uint64_t, c) * k_dim), 256, 0, m->st>>>(m->acc, m->ridx, c, k_dim, m->h);
            if (cudaStreamSynchronize(m->st) != cudaSuccess)
                return "input projection";
        }
    }
    return "";
}

//------------------------------------------------------------
//Func : finish
//norm_out of rows r0 .. r0 + n (shift / scale by the row's timestep) and the fp32 output projections of the video and audio
//rows among them, each written to its place in video_out / audio_out
//  in: m; in; r0, n; video_out, audio_out (host)
// out: empty, or what failed
//------------------------------------------------------------
std::string finish(dit_model * m, const dit_rows_t & in, uint32_t r0, uint32_t n, float * video_out, float * audio_out)
{
    normmod_k<<<n, 32, 0, m->st>>>(m->h + QML_CAST(size_t, r0) * k_dim, m->out_norm, m->ntab, 2 * k_dim, m->tidx + r0, 0, k_dim, k_dim,
                                    QML_PTR_CAST(bf16 *, m->o) + QML_CAST(size_t, r0) * k_dim, nullptr, 0);   // into the attention output's buffer
    const bf16 * hn = QML_PTR_CAST(bf16 *, m->o);
    for (uint32_t part = 0; part < 2; part++)
    {
        const uint32_t nn = part ? in.n_audio : in.n_video, kk = part ? k_ain : k_vin;
        const int32_t * idx = part ? in.audio_idx : in.video_idx;
        float * dst = part ? audio_out : video_out;
        std::vector<int32_t> mine, at;                         // packed rows of this range, and their places in the output
        for (uint32_t j = 0; j < nn; j++)
            if (QML_CAST(uint32_t, idx[j]) >= r0 && QML_CAST(uint32_t, idx[j]) < r0 + n)
                mine.push_back(idx[j]), at.push_back(QML_CAST(int32_t, j));
        std::vector<float> rows;
        for (size_t c0 = 0; c0 < mine.size(); c0 += k_chunk)
        {
            const uint32_t c = QML_CAST(uint32_t, std::min<size_t>(k_chunk, mine.size() - c0));
            rows.resize(QML_CAST(size_t, c) * kk);
            if (cudaMemcpyAsync(m->ridx, mine.data() + c0, c * 4, cudaMemcpyHostToDevice, m->st) != cudaSuccess)
                return "output rows";
            gather_k<<<grid_of(QML_CAST(uint64_t, c) * k_dim), 256, 0, m->st>>>(hn, m->ridx, c, k_dim, m->xb);
            to32_k<<<grid_of(QML_CAST(uint64_t, c) * k_dim), 256, 0, m->st>>>(m->xb, QML_CAST(uint64_t, c) * k_dim, m->acc);
            if (!lin32(m, m->acc, part ? m->aout_w : m->pout_w, part ? m->aout_b : m->pout_b, c, kk, k_dim, m->io))
                return "output projection GEMM";
            if (cudaMemcpyAsync(rows.data(), m->io, rows.size() * 4, cudaMemcpyDeviceToHost, m->st) != cudaSuccess || cudaStreamSynchronize(m->st) != cudaSuccess)
                return "output projection";
            for (uint32_t j = 0; j < c; j++)
                memcpy(dst + QML_CAST(size_t, at[c0 + j]) * kk, rows.data() + QML_CAST(size_t, j) * kk, kk * 4);
        }
    }
    return cudaGetLastError() == cudaSuccess ? "" : "kernels";
}
//------------------------------------------------------------
//Func : lora_load
//a PEFT LoRA (lightx2v's Minimax-H3-Turbo: <module>.lora_A.default.weight [r][k], .lora_B.default.weight [n][r], bf16; alpha in
//the file's metadata) onto the device for the blocks' and the refiner's q, k, v (stacked as their weight is), to_out.0,
//ff.net.0.proj and ff.net.2, applied at run time by gemm (merged into bf16 weights the small updates would round away); every
//pair of the file must find its weight
//  in: m (weights on the device, the current device); file
// out: empty, or what failed
//------------------------------------------------------------
std::string lora_load(dit_model * m, const std::string & file)
{
    const int fd = open(file.c_str(), O_RDONLY);
    uint64_t hl = 0;
    bool ok = fd >= 0 && pread(fd, &hl, 8, 0) == 8 && hl > 2 && hl <= (1ull << 28);
    std::string h(ok ? hl : 0, '\0');
    ok = ok && pread(fd, &h[0], hl, 8) == QML_CAST(ssize_t, hl);
    if (fd >= 0)
        close(fd);
    qml_json_t hj;
    if (!ok || !qml_json_parse(h.data(), h.size(), &hj, nullptr) || hj.kind != qml_json_t::OBJ)
        return file + ": safetensors header";
    double alpha = 0;
    std::map<std::string, qml_st_entry_t> ix;
    for (const auto & kv : hj.obj)
    {
        if (kv.first == "__metadata__")
        {
            const qml_json_t * a = kv.second.get("alpha");
            if (a && a->kind == qml_json_t::STR)
                alpha = strtod(a->str.c_str(), nullptr);
            continue;
        }
        const qml_json_t * dt = kv.second.get("dtype"), * sh = kv.second.get("shape"), * of = kv.second.get("data_offsets");
        if (!dt || !sh || !of || of->arr.size() != 2)
            return file + ": tensor " + kv.first;
        qml_st_entry_t e;
        e.file = file, e.dtype = dt->str;
        for (const qml_json_t & d : sh->arr)
            e.shape.push_back(QML_CAST(int64_t, d.num));
        e.off = 8 + hl + QML_CAST(uint64_t, of->arr[0].num);
        e.bytes = QML_CAST(uint64_t, of->arr[1].num) - QML_CAST(uint64_t, of->arr[0].num);
        ix[kv.first] = e;
    }
    if (alpha <= 0)
        return file + ": no alpha in the metadata";
    // the targets: per weight its modules (the parts of its rows, in order)
    struct target_t
    {
        lin_t * lin;
        std::vector<std::string> parts;
    };
    std::vector<target_t> ts;
    for (uint32_t pass = 0; pass < 2; pass++)
    {
        std::vector<blk_t> & bs = pass == 0 ? m->blk : m->ref;
        for (size_t i = 0; i < bs.size(); i++)
        {
            const std::string p = (pass == 0 ? "transformer_blocks." : "token_refiner.refiner_blocks.") + std::to_string(i) + ".";
            ts.push_back({ &bs[i].qkv, { p + "attn.to_q", p + "attn.to_k", p + "attn.to_v" } });
            ts.push_back({ &bs[i].o, { p + "attn.to_out.0" } }), ts.push_back({ &bs[i].f1, { p + "ff.net.0.proj" } });
            ts.push_back({ &bs[i].f2, { p + "ff.net.2" } });
        }
    }
    size_t pairs = 0, used = 0, bytes = 0;
    for (const auto & kv : ix)
        pairs += kv.first.size() > 22 && !kv.first.compare(kv.first.size() - 22, 22, ".lora_A.default.weight");
    // shapes and the arena's size: per target A [parts r][k] then B [n][r]
    std::vector<uint32_t> rank(ts.size(), 0);
    for (size_t t = 0; t < ts.size(); t++)
    {
        uint32_t r = 0, rows = 0;
        for (const std::string & nm : ts[t].parts)
        {
            auto ea = ix.find(nm + ".lora_A.default.weight"), eb = ix.find(nm + ".lora_B.default.weight");
            if (ea == ix.end() && eb == ix.end())
                break;
            if (ea == ix.end() || eb == ix.end() || ea->second.dtype != "BF16" || eb->second.dtype != "BF16" || ea->second.shape.size() != 2 ||
                eb->second.shape.size() != 2 || QML_CAST(uint32_t, ea->second.shape[1]) != ts[t].lin->k || eb->second.shape[1] != ea->second.shape[0] ||
                (r && QML_CAST(uint32_t, ea->second.shape[0]) != r))
                return nm + " (LoRA A / B: bf16 matrices of one rank against the weight)";
            r = QML_CAST(uint32_t, ea->second.shape[0]), rows += QML_CAST(uint32_t, eb->second.shape[0]);
        }
        if (!r)
            continue;
        if (rows != ts[t].lin->n || r * ts[t].parts.size() > k_lora_cols || ts[t].lin->n % ts[t].parts.size())
            return ts[t].parts[0] + " (LoRA: every part of the weight, rank up to 128)";
        rank[t] = r;
        bytes += (QML_CAST(size_t, r) * ts[t].parts.size() * ts[t].lin->k * 2 + 255) / 256 * 256 + (QML_CAST(size_t, ts[t].lin->n) * r * 2 + 255) / 256 * 256;
    }
    if (!bytes || cudaMalloc(&m->lora, bytes) != cudaSuccess)
        return file + ": no LoRA pairs for these weights, or device memory (" + std::to_string(bytes >> 20) + " MiB)";
    size_t at = 0;
    std::vector<uint8_t> host;
    for (size_t t = 0; t < ts.size(); t++)
    {
        if (!rank[t])
            continue;
        lin_t & l = *ts[t].lin;
        const uint32_t r = rank[t], np = QML_CAST(uint32_t, ts[t].parts.size());
        l.la = as_bf16(m->lora + at), at += (QML_CAST(size_t, r) * np * l.k * 2 + 255) / 256 * 256;
        l.lb = as_bf16(m->lora + at), at += (QML_CAST(size_t, l.n) * r * 2 + 255) / 256 * 256;
        l.lr = r, l.lp = np, l.ls = QML_CAST(float, alpha / r);
        for (uint32_t q = 0; q < np; q++)
        {
            const qml_st_entry_t & ea = ix[ts[t].parts[q] + ".lora_A.default.weight"], & eb = ix[ts[t].parts[q] + ".lora_B.default.weight"];
            host.resize(std::max<size_t>(ea.bytes, eb.bytes));
            if (!read_raw(ea, host.data()) || cudaMemcpy(l.la + QML_CAST(size_t, q) * r * l.k, host.data(), ea.bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                !read_raw(eb, host.data()))
                return ts[t].parts[q] + " (LoRA read)";
            // B x alpha / r (bf16; exact for a power of two such as 8 / 128)
            bf16 * bv = static_cast<bf16 *>(static_cast<void *>(host.data()));
            for (size_t i = 0; i < eb.bytes / 2; i++)
                bv[i] = __float2bfloat16_rn(__bfloat162float(bv[i]) * l.ls);
            if (cudaMemcpy(l.lb + QML_CAST(size_t, q) * (l.n / np) * r, host.data(), eb.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return ts[t].parts[q] + " (LoRA copy)";
            used++;
        }
    }
    if (used != pairs)
        return file + ": " + std::to_string(pairs - used) + " LoRA pairs of other weights (" + std::to_string(used) + " loaded)";
    return "";
}
} // namespace

//------------------------------------------------------------
//Func : dit_open
//  in: dir; device; max_rows; out (out); share; lora
// out: empty, or what failed
//------------------------------------------------------------
std::string dit_open(const std::string & dir, int device, uint32_t max_rows, dit_model ** out, const dit_model * share, const std::string & lora)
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
    if (cfg.find("\"MiniMaxH3Transformer3DModel\"") == std::string::npos)
        return dir + ": not a transformer of a known kind (MiniMaxH3Transformer3DModel)";
    std::map<std::string, qml_st_entry_t> ix;
    if (!qml_st_index(dir, ix))
        return dir + ": safetensors index";
    dit_model * m = new dit_model();
    m->device = device, m->max_l = max_rows;
    std::string why;
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "device stream";
    // device weights: layout, then each tensor read through a pinned staging buffer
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
    // a step-distilled LoRA, applied at run time
    if (why.empty() && !lora.empty())
        why = lora_load(m, lora);
    // host: every block's AdaLN projection (weight then bias), read straight into pinned memory
    const size_t ada_w = QML_CAST(size_t, k_ada) * k_temb * 2, ada_one = (ada_w + k_ada * 2 + 255) / 256 * 256;
    m->host_bytes = ada_one * k_layers;
    if (share)
        m->host = share->host, m->own_host = false;
    else if (why.empty() && cudaHostAlloc(&m->host, m->host_bytes, cudaHostAllocPortable) != cudaSuccess)
        why = "pinned host memory for the AdaLN projections";
    for (uint32_t i = 0; i < k_layers && why.empty(); i++)
    {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".adaln_proj.linear.";
        auto w = ix.find(p + "weight"), b = ix.find(p + "bias");
        m->blk[i].ada = ada_one * i;
        if (share)
            continue;
        if (w == ix.end() || b == ix.end() || w->second.bytes != ada_w || b->second.bytes != k_ada * 2 || w->second.dtype != "BF16" ||
            !read_raw(w->second, m->host + m->blk[i].ada) || !read_raw(b->second, m->host + m->blk[i].ada + ada_w))
            why = p + "weight / bias (BF16 [96768][2688], [96768])";
    }
    if (why.empty())
        why = host_f32(ix, "time_embedder.linear_1.weight", QML_CAST(size_t, k_temb_h) * k_freq, m->t1w);
    if (why.empty())
        why = host_f32(ix, "time_embedder.linear_1.bias", k_temb_h, m->t1b);
    if (why.empty())
        why = host_f32(ix, "time_embedder.linear_2.weight", QML_CAST(size_t, k_temb) * k_temb_h, m->t2w);
    if (why.empty())
        why = host_f32(ix, "time_embedder.linear_2.bias", k_temb, m->t2b);
    // plans (the pass buffers come with the first pass or schedule: bufs_make)
    if (why.empty())
    {
        qml_attention_sdpa_params_t sp{};
        sp.hq = sp.hkv = k_heads, sp.d = k_hd, sp.max_q = max_rows, sp.max_kv = max_rows, sp.kv_row = k_inner, sp.kv_head = k_hd;
        sp.scale = 1.f / std::sqrt(QML_CAST(float, k_hd)), sp.full = 1;
        sp.max_q = sp.max_kv = k_text_max;                 // (the blocks' plan: made for a call's rows, dit_forward)
        if (qml_attention_sdpa_create(&sp, &m->sr) != QML_TENSOR_OK)
            why = "refiner attention plan";
    }
    if (!why.empty())
    {
        dit_close(m);
        return why;
    }
    *out = m;
    return "";
}

//------------------------------------------------------------
//Func : dit_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
void dit_close(dit_model * m)
{
    if (!m)
        return;
    cudaSetDevice(m->device);
    if (m->st)
        cudaStreamSynchronize(m->st);
    for (auto & p : m->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    for (auto & p : m->plans32)
        qml_tensor_gemm_plan_destroy(p.second);
    qml_attention_sdpa_destroy(m->sa);
    qml_attention_sdpa_destroy(m->sr);
    for (auto & x : m->srx)
        qml_attention_sdpa_destroy(x.second);
    for (void * p : { QML_PTR_CAST(void *, m->dev), QML_PTR_CAST(void *, m->h), QML_PTR_CAST(void *, m->xb), QML_PTR_CAST(void *, m->acc),
                      QML_PTR_CAST(void *, m->q), QML_PTR_CAST(void *, m->k), QML_PTR_CAST(void *, m->v), QML_PTR_CAST(void *, m->o),
                      QML_PTR_CAST(void *, m->cs), QML_PTR_CAST(void *, m->aidx), QML_PTR_CAST(void *, m->tidx), QML_PTR_CAST(void *, m->ridx),
                      QML_PTR_CAST(void *, m->wst), QML_PTR_CAST(void *, m->ada_b), QML_PTR_CAST(void *, m->tab), QML_PTR_CAST(void *, m->ntab),
                      QML_PTR_CAST(void *, m->temb), QML_PTR_CAST(void *, m->tacc), QML_PTR_CAST(void *, m->io) })
        cudaFree(p);
    if (m->host && m->own_host)
        cudaFreeHost(m->host);
    cudaFree(m->lora), cudaFree(m->ltb);
    qml_attention_sdpa_destroy(m->sp);
    for (uint32_t i = 0; i < k_layers; i++)
    {
        if (m->ev_push[i])
            cudaEventDestroy(m->ev_push[i]);
        if (m->ev_attn[i])
            cudaEventDestroy(m->ev_attn[i]);
    }
    if (m->ev_rows)
        cudaEventDestroy(m->ev_rows);
    if (m->cp)
        cudaStreamDestroy(m->cp);
    if (m->st)
        cudaStreamDestroy(m->st);
    delete m;
}

//------------------------------------------------------------
//Func : dit_tables
//  in: ms; t; n
// out: empty, or what failed
//------------------------------------------------------------
namespace
{
void bufs_drop(dit_model * m);

//------------------------------------------------------------
//Func : bufs_make
//the pass buffers of an instance for rows and the AdaLN tables of nt timesteps (about 1.9 GB, 89 KB a row, 26 MB a timestep),
//kept while large enough, else made again (the tables then computed again)
//  in: m; rows (up to max_l); nt (up to k_t_max)
// out: empty, or what failed
//------------------------------------------------------------
std::string bufs_make(dit_model * m, uint32_t rows, uint32_t nt)
{
    if (m->h && rows <= m->cap_l && nt <= m->cap_t)
        return "";
    bufs_drop(m);
    cudaSetDevice(m->device);
    const size_t Lr = rows, T = nt, ada_w = QML_CAST(size_t, k_ada) * k_temb * 2;
    if (cudaMalloc(&m->h, Lr * k_dim * 2) != cudaSuccess || cudaMalloc(&m->xb, QML_CAST(size_t, k_chunk) * k_ffn * 2) != cudaSuccess ||
        cudaMalloc(&m->acc, QML_CAST(size_t, k_chunk) * 2 * k_ffn * 4) != cudaSuccess || cudaMalloc(&m->q, Lr * k_inner * 2) != cudaSuccess ||
        cudaMalloc(&m->k, Lr * k_inner * 2) != cudaSuccess || cudaMalloc(&m->v, Lr * k_inner * 2) != cudaSuccess ||
        cudaMalloc(&m->o, Lr * k_inner * 2) != cudaSuccess || cudaMalloc(&m->cs, Lr * 2 * k_rope * 2) != cudaSuccess ||
        cudaMalloc(&m->aidx, Lr * 4) != cudaSuccess || cudaMalloc(&m->tidx, Lr * 4) != cudaSuccess || cudaMalloc(&m->ridx, Lr * 4) != cudaSuccess ||
        cudaMalloc(&m->wst, ada_w) != cudaSuccess || cudaMalloc(&m->ada_b, k_ada * 2) != cudaSuccess ||
        cudaMalloc(&m->tab, QML_CAST(size_t, k_layers) * T * k_ada * 2) != cudaSuccess ||
        cudaMalloc(&m->ntab, T * 2 * k_dim * 2) != cudaSuccess || cudaMalloc(&m->temb, T * k_temb * 2) != cudaSuccess ||
        cudaMalloc(&m->tacc, T * k_ada * 4) != cudaSuccess || cudaMalloc(&m->io, Lr * k_text * 4) != cudaSuccess)
    {
        bufs_drop(m);
        return "pass buffers for " + std::to_string(rows) + " rows and " + std::to_string(nt) + " timesteps";
    }
    if (m->lora && cudaMalloc(&m->ltb, QML_CAST(size_t, k_chunk) * k_lora_cols * 2) != cudaSuccess)
    {
        bufs_drop(m);
        return "LoRA buffers";
    }
    m->cap_l = rows, m->cap_t = nt;
    return "";
}

//------------------------------------------------------------
//Func : drop
//  in: p (in / out) — a device buffer, NULL after
// out: none
//------------------------------------------------------------
template <typename T> void drop(T *& p)
{
    cudaFree(p);
    p = nullptr;
}

//------------------------------------------------------------
//Func : bufs_drop
//the pass buffers and the tables freed (dit_sample's end: the VAEs get the GPU), the split attention plan with them
//  in: m
// out: none
//------------------------------------------------------------
void bufs_drop(dit_model * m)
{
    cudaSetDevice(m->device);
    cudaStreamSynchronize(m->st);
    if (m->cp)
        cudaStreamSynchronize(m->cp);
    drop(m->h), drop(m->xb), drop(m->acc), drop(m->q), drop(m->k), drop(m->v), drop(m->o), drop(m->cs), drop(m->aidx), drop(m->tidx);
    drop(m->ridx), drop(m->wst), drop(m->ada_b), drop(m->tab), drop(m->ntab), drop(m->temb), drop(m->tacc), drop(m->io);
    drop(m->ltb);
    m->tlist.clear();
    m->cap_l = m->cap_t = 0;
    qml_attention_sdpa_destroy(m->sp);
    m->sp = nullptr, m->sp_q = m->sp_kv = 0;
}
} // namespace

std::string dit_tables(const std::vector<dit_model *> & ms, const float * t, uint32_t n)
{
    if (!n || n > k_t_max)
        return "timesteps (1 .. " + std::to_string(k_t_max) + ")";
    for (dit_model * m : ms)
    {
        std::string why = bufs_make(m, m->h ? m->cap_l : m->max_l, std::max(n, m->cap_t));
        if (why.empty())
            why = tables(m, t, n);
        if (!why.empty())
            return why;
    }
    return "";
}

//------------------------------------------------------------
//Func : dit_forward
//one pass on one instance, or split over two (two GPUs, the same weights on both): instance g computes the rows of its half;
//per block each sends its K / V rows into the other's k / v (after the other's previous self-attention read them) and waits
//for the other's rows before its self-attention against all rows
//  in: ms; in; video_out (out); audio_out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string dit_forward(const std::vector<dit_model *> & ms, const dit_rows_t & in, float * video_out, float * audio_out)
{
    const uint32_t L = in.n, G = QML_CAST(uint32_t, ms.size());
    if (G < 1 || G > 2 || !L || L > ms[0]->max_l || !in.n_t || in.n_t > k_t_max || in.n_text > k_chunk || in.n_video + in.n_audio + in.n_text != L)
        return "arguments (one or two instances, rows, timesteps, text rows)";
    for (dit_model * m : ms)
    {
        const std::string why = bufs_make(m, std::max(L, m->cap_l), std::max(in.n_t, m->cap_t));
        if (!why.empty())
            return why;
    }
    // each timestep's table row: the precomputed list (dit_tables), else tables of this call's timesteps
    std::vector<int32_t> trow(in.n_t, -1);
    for (uint32_t i = 0; i < in.n_t; i++)
        for (size_t j = 0; j < ms[0]->tlist.size(); j++)
            if (!memcmp(&ms[0]->tlist[j], &in.t[i], 4))
                trow[i] = QML_CAST(int32_t, j);
    if (std::find(trow.begin(), trow.end(), -1) != trow.end())
    {
        const std::string why = dit_tables(ms, in.t, in.n_t);
        if (!why.empty())
            return why;
        for (uint32_t i = 0; i < in.n_t; i++)
            trow[i] = QML_CAST(int32_t, i);
    }
    const uint32_t r0[2] = { 0, G == 2 ? L / 2 : L }, n[2] = { G == 2 ? L / 2 : L, L - L / 2 };
    std::string why;
    for (uint32_t g = 0; g < G && why.empty(); g++)
    {
        dit_model * m = ms[g];
        why = prepare(m, in, trow);
        if (why.empty() && G == 2)
        {
            for (uint32_t i = 0; i < k_layers && why.empty(); i++)
                if ((!m->ev_push[i] && cudaEventCreateWithFlags(&m->ev_push[i], cudaEventDisableTiming) != cudaSuccess) ||
                    (!m->ev_attn[i] && cudaEventCreateWithFlags(&m->ev_attn[i], cudaEventDisableTiming) != cudaSuccess) ||
                    (!m->cp && cudaStreamCreateWithFlags(&m->cp, cudaStreamNonBlocking) != cudaSuccess) ||
                    (!m->ev_rows && cudaEventCreateWithFlags(&m->ev_rows, cudaEventDisableTiming) != cudaSuccess))
                    why = "events";
        }
        // the self-attention plan of exactly this call's rows, on one instance too: a plan made for the most rows the instance
        // takes (38,734) and run with fewer (19,365) ended in an illegal memory access inside the cuDNN kernel (H200, one GPU,
        // through qml_serve, 2026-12-12; a split pass always had its own plan)
        if (why.empty())
        {
            if (m->sp_q != n[g] || m->sp_kv != L)
            {
                qml_attention_sdpa_destroy(m->sp);
                m->sp = nullptr, m->sp_q = m->sp_kv = 0;
                qml_attention_sdpa_params_t sp{};
                sp.hq = sp.hkv = k_heads, sp.d = k_hd, sp.max_q = n[g], sp.max_kv = L, sp.kv_row = k_inner, sp.kv_head = k_hd;
                sp.scale = 1.f / std::sqrt(QML_CAST(float, k_hd)), sp.full = 1;
                if (qml_attention_sdpa_create(&sp, &m->sp) != QML_TENSOR_OK)
                    why = "split self-attention plan";
                else
                    m->sp_q = n[g], m->sp_kv = L;
            }
        }
    }
    for (uint32_t i = 0; i < k_layers && why.empty(); i++)
    {
        for (uint32_t g = 0; g < G && why.empty(); g++)
        {
            dit_model * m = ms[g], * o = G == 2 ? ms[1 - g] : nullptr;
            cudaSetDevice(m->device);
            // split: this block's K / V rows overwrite the last block's only after their send finished
            if (o && i > 0 && cudaStreamWaitEvent(m->st, m->ev_push[i - 1], 0) != cudaSuccess)
                why = "event";
            if (why.empty())
                why = blk_qkv(m, m->blk[i], r0[g], n[g], m->tab + QML_CAST(size_t, i) * m->cap_t * k_ada, m->cs, o, o && i > 0 ? o->ev_attn[i - 1] : nullptr,
                              o ? m->ev_push[i] : nullptr);
        }
        for (uint32_t g = 0; g < G && why.empty(); g++)
        {
            dit_model * m = ms[g];
            cudaSetDevice(m->device);
            if (G == 2)
                cudaStreamWaitEvent(m->st, ms[1 - g]->ev_push[i], 0);
            why = blk_rest(m, m->blk[i], r0[g], n[g], L, m->tab + QML_CAST(size_t, i) * m->cap_t * k_ada, m->sp, G == 2 ? m->ev_attn[i] : nullptr);
        }
    }
    for (uint32_t g = 0; g < G && why.empty(); g++)
    {
        cudaSetDevice(ms[g]->device);
        why = finish(ms[g], in, r0[g], n[g], video_out, audio_out);
    }
    for (uint32_t g = 0; g < G; g++)
    {
        cudaSetDevice(ms[g]->device);
        if ((cudaStreamSynchronize(ms[g]->st) != cudaSuccess || (ms[g]->cp && cudaStreamSynchronize(ms[g]->cp) != cudaSuccess) ||
             cudaGetLastError() != cudaSuccess) && why.empty())
            why = "kernels";
    }
    return why;
}

//------------------------------------------------------------
//Func : dit_layout
//  in: n_text; F, Hl, Wl; n_audio; out (out)
// out: none
//------------------------------------------------------------
//------------------------------------------------------------
//Func : pairwise_sum
//numpy's pairwise summation of doubles (umath pairwise_sum: below 8 values in order; up to 128 eight running sums combined as
//((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)) then the rest in order; more: the two halves at a multiple of 8)
//  in: a; n
// out: the sum
//------------------------------------------------------------
double pairwise_sum(const double * a, size_t n)
{
    if (n < 8)
    {
        double r = 0.0;
        for (size_t i = 0; i < n; i++)
            r += a[i];
        return r;
    }
    if (n <= 128)
    {
        double r[8];
        for (size_t k = 0; k < 8; k++)
            r[k] = a[k];
        size_t i = 8;
        for (; i < n - n % 8; i += 8)
            for (size_t k = 0; k < 8; k++)
                r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++)
            res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

void dit_layout(uint32_t n_text, uint32_t F, uint32_t Hl, uint32_t Wl, uint32_t n_audio, dit_layout_t & out, const std::vector<uint8_t> * text_tag,
                const std::vector<std::pair<uint32_t, uint32_t>> * refs, const std::vector<uint8_t> * anchors)
{
    const uint32_t hp = Hl / 2, wp = Wl / 2, per = hp * wp, na = 2 * n_audio, nv = F * per;
    if (anchors && !anchors->empty())
        refs = nullptr;                                         // fl2va or ref2va, not both
    const uint32_t nkf = anchors ? QML_CAST(uint32_t, anchors->size()) : 0;
    uint32_t nr = nkf * per;
    for (size_t k = 0; refs && k < refs->size(); k++)
        nr += ((*refs)[k].first / 2) * ((*refs)[k].second / 2);
    const uint32_t L = n_text + nr + na + nv, nk = refs ? QML_CAST(uint32_t, refs->size()) : 0;
    out.n = L, out.n_text = n_text, out.n_audio = na, out.n_video = nr + nv, out.n_ref = nr;
    out.pos.assign(QML_CAST(size_t, L) * 3, 0.0);
    out.tag.assign(L, 0);
    out.text_idx.resize(n_text), out.audio_idx.resize(na), out.video_idx.resize(nr + nv);
    // the spatial axes of a frame (numpy linspace(left, left + ratio, dim / 2, endpoint=False) x 32, ratio = dim / sqrt(Hl Wl))
    auto grid = [](uint32_t dim, uint32_t num, double sa) {
        const double ratio = dim / sa, left = (1.0 - ratio) / 2.0, step = ((left + ratio) - left) / num;
        std::vector<double> g(num);
        for (uint32_t i = 0; i < num; i++)
            g[i] = (QML_CAST(double, i) * step + left) * 32.0;
        return g;
    };
    const double sa = std::sqrt(QML_CAST(double, Hl) * Wl);
    const std::vector<double> gh = grid(Hl, hp, sa), gw = grid(Wl, wp, sa);
    for (uint32_t i = 0; i < n_text; i++)
        out.pos[QML_CAST(size_t, i) * 3] = i, out.tag[i] = text_tag && i < text_tag->size() ? (*text_tag)[i] : 1, out.text_idx[i] = QML_CAST(int32_t, i);
    // the keyframes: one latent frame each on the video's grids, at the first frame's time or the last's (numpy's pairwise sum of
    // the spans 5/3 x (1, 4, 4, 4, 4), less one 5/3)
    uint32_t r = n_text, j = 0;
    for (uint32_t k = 0; k < nkf; k++)
    {
        double t = QML_CAST(double, n_text);
        if ((*anchors)[k])
        {
            static const double k_sp[5] = { 1, 4, 4, 4, 4 };
            std::vector<double> sp(F);
            for (uint32_t f = 0; f < F; f++)
                sp[f] = 5.0 / 3.0 * k_sp[f % 5];
            t += pairwise_sum(sp.data(), F) - 5.0 / 3.0;
        }
        for (uint32_t q = 0; q < per; q++, r++, j++)
        {
            out.pos[QML_CAST(size_t, r) * 3] = t, out.pos[QML_CAST(size_t, r) * 3 + 1] = gh[q / wp], out.pos[QML_CAST(size_t, r) * 3 + 2] = gw[q % wp];
            out.tag[r] = 0, out.video_idx[j] = QML_CAST(int32_t, r);
        }
    }
    // the references: one latent frame each at time n_text + k, on its own grids
    for (uint32_t k = 0; k < nk; k++)
    {
        const uint32_t rh = (*refs)[k].first, rw = (*refs)[k].second, rhp = rh / 2, rwp = rw / 2;
        const double rsa = std::sqrt(QML_CAST(double, rh) * rw);
        const std::vector<double> qh = grid(rh, rhp, rsa), qw = grid(rw, rwp, rsa);
        for (uint32_t q = 0; q < rhp * rwp; q++, r++, j++)
        {
            out.pos[QML_CAST(size_t, r) * 3] = QML_CAST(double, n_text) + k, out.pos[QML_CAST(size_t, r) * 3 + 1] = qh[q / rwp];
            out.pos[QML_CAST(size_t, r) * 3 + 2] = qw[q % rwp];
            out.tag[r] = 0, out.video_idx[j] = QML_CAST(int32_t, r);
        }
    }
    const double origin = QML_CAST(double, n_text) + nk;      // keyframes do not move the clock, references do
    for (uint32_t a = 0; a < na; a++)
    {
        const uint32_t ra = n_text + nr + a;
        out.pos[QML_CAST(size_t, ra) * 3] = origin + (a % n_audio);
        out.pos[QML_CAST(size_t, ra) * 3 + 2] = a < n_audio ? gw[0] : gw[wp - 1];
        out.tag[ra] = 2, out.audio_idx[a] = QML_CAST(int32_t, ra);
    }
    // the time axis: the origin + the running sum of the spans 5/3 x (1, 4, 4, 4, 4) before each frame (the reference adds the
    // origin to the cumulative sum, in that order)
    static const double k_span[5] = { 1, 4, 4, 4, 4 };
    double cum = 0.0;
    for (uint32_t f = 0; f < F; f++)
    {
        const double tf = origin + cum;
        for (uint32_t q = 0; q < per; q++)
        {
            const uint32_t jv = f * per + q, rv = n_text + nr + na + jv;
            out.pos[QML_CAST(size_t, rv) * 3] = tf, out.pos[QML_CAST(size_t, rv) * 3 + 1] = gh[q / wp], out.pos[QML_CAST(size_t, rv) * 3 + 2] = gw[q % wp];
            out.tag[rv] = 0, out.video_idx[nr + jv] = QML_CAST(int32_t, rv);
        }
        cum += 5.0 / 3.0 * k_span[f % 5];
    }
}

namespace
{
//------------------------------------------------------------
//Func : sigmas_of
//the scheduler's sigma grid (MiniMaxH3Scheduler.set_timesteps: torch.linspace(1, 0, steps) in fp32 as torch computes it, the
//shift s x / (1 + (s - 1) x) in fp32, consecutive duplicates collapsed)
//  in: steps; shift
// out: the sigmas, ending with 0
//------------------------------------------------------------
std::vector<float> sigmas_of(uint32_t steps, float shift)
{
    std::vector<float> g;
    const float step = (0.f - 1.f) / QML_CAST(float, steps - 1);
    for (uint32_t i = 0; i < steps; i++)
    {
        const float b = i < steps / 2 ? 1.f + step * QML_CAST(float, i) : 0.f - step * QML_CAST(float, steps - 1 - i);
        const float sg = shift * b / (1.f + (shift - 1.f) * b);
        if (g.empty() || memcmp(&g.back(), &sg, 4))
            g.push_back(sg);
    }
    return g;
}

//------------------------------------------------------------
//Func : euler
//x = r x + (1 - r)(x + (1 - t) v), r = sigma_next / sigma (MiniMaxH3Scheduler.step, blend form, fp32)
//  in: x (in / out); v; n; t; sigma, sigma_next
// out: none
//------------------------------------------------------------
void euler(float * x, const float * v, size_t n, float t, float sigma, float sigma_next)
{
    const float st = 1.f - t, r = sigma_next / sigma, q = 1.f - r;
    for (size_t i = 0; i < n; i++)
    {
        const float d = x[i] + st * v[i];
        x[i] = r * x[i] + q * d;
    }
}
} // namespace

//------------------------------------------------------------
//Func : dit_sample
//  in: ms; lay; text; steps; video_shift, audio_shift; video, audio (in / out); step_s (out, or NULL); on_step (or NULL)
// out: empty, or what failed
//------------------------------------------------------------
namespace
{
std::string sample_steps(const std::vector<dit_model *> & ms, const dit_layout_t & lay, const float * text, uint32_t steps, float video_shift,
                         float audio_shift, float * video, float * audio, std::vector<double> * step_s,
                         const std::function<bool(uint32_t, uint32_t)> * on_step);
} // namespace

std::string dit_sample(const std::vector<dit_model *> & ms, const dit_layout_t & lay, const float * text, uint32_t steps, float video_shift,
                       float audio_shift, float * video, float * audio, std::vector<double> * step_s, const std::function<bool(uint32_t, uint32_t)> * on_step)
{
    const std::string why = sample_steps(ms, lay, text, steps, video_shift, audio_shift, video, audio, step_s, on_step);
    for (dit_model * m : ms)
        bufs_drop(m);
    return why;
}

namespace
{
//------------------------------------------------------------
//Func : sample_steps
//dit_sample's loop (dit_sample frees the pass buffers after it)
//  in: as dit_sample
// out: empty, or what failed
//------------------------------------------------------------
std::string sample_steps(const std::vector<dit_model *> & ms, const dit_layout_t & lay, const float * text, uint32_t steps, float video_shift,
                         float audio_shift, float * video, float * audio, std::vector<double> * step_s, const std::function<bool(uint32_t, uint32_t)> * on_step)
{
    if (steps < 2)
        return "steps (2 or more)";
    const std::vector<float> sv = sigmas_of(steps, video_shift), sa = sigmas_of(steps, audio_shift);
    const size_t ns = std::min(sv.size(), sa.size()) - 1;
    // every timestep of the schedule (sorted per step: the transformer's distinct timesteps) gets its tables once
    constexpr float k_anchor = 0.999f;                    // a reference's timestep (MiniMaxH3ModularPipeline: just short of clean)
    std::vector<float> all;
    for (size_t i = 0; i < ns; i++)
        for (float t : { 1.f - sv[i], 1.f - sa[i] })
            if (std::none_of(all.begin(), all.end(), [&](float u) { return !memcmp(&u, &t, 4); }))
                all.push_back(t);
    if (lay.n_ref && std::none_of(all.begin(), all.end(), [&](float u) { return !memcmp(&u, &k_anchor, 4); }))
        all.push_back(k_anchor);
    // the buffers for this layout's rows and the schedule's timesteps only (the VAEs and the LoRA share the GPU)
    std::string why;
    for (dit_model * m : ms)
        if (why.empty())
            why = bufs_make(m, lay.n, QML_CAST(uint32_t, std::min<size_t>(all.size(), k_t_max)));
    if (why.empty())
        why = dit_tables(ms, all.data(), QML_CAST(uint32_t, all.size()));
    std::vector<float> ov(QML_CAST(size_t, lay.n_video) * 96), oa(QML_CAST(size_t, lay.n_audio) * 32);
    std::vector<int32_t> tidx(lay.n);
    for (size_t i = 0; i < ns && why.empty(); i++)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const float tv = 1.f - sv[i], ta = 1.f - sa[i];
        // the rows' timesteps: video and text tv, audio ta, references the anchor; the distinct ones sorted (torch.unique)
        float t[3];
        uint32_t nt = 0;
        auto add = [&](float u) {
            if (std::none_of(t, t + nt, [&](float w) { return !memcmp(&w, &u, 4); }))
                t[nt++] = u;
        };
        add(tv), add(ta);
        if (lay.n_ref)
            add(k_anchor);
        std::sort(t, t + nt);
        auto at = [&](float u) { return QML_CAST(int32_t, std::find_if(t, t + nt, [&](float w) { return !memcmp(&w, &u, 4); }) - t); };
        const int32_t iv = at(tv), ia = at(ta);
        for (uint32_t r = 0; r < lay.n; r++)
            tidx[r] = lay.tag[r] == 2 ? ia : iv;
        if (lay.n_ref)
        {
            const int32_t ik = at(k_anchor);
            for (uint32_t q = 0; q < lay.n_ref; q++)
                tidx[QML_CAST(size_t, lay.video_idx[q])] = ik;
        }
        dit_rows_t in;
        in.n = lay.n, in.video = video, in.audio = audio, in.text = text, in.n_video = lay.n_video, in.n_audio = lay.n_audio, in.n_text = lay.n_text;
        in.video_idx = lay.video_idx.data(), in.audio_idx = lay.audio_idx.data(), in.text_idx = lay.text_idx.data();
        in.t = t, in.n_t = nt, in.t_idx = tidx.data(), in.tag = lay.tag.data(), in.pos = lay.pos.data();
        why = dit_forward(ms, in, ov.data(), oa.data());
        if (!why.empty())
            break;
        euler(video + QML_CAST(size_t, lay.n_ref) * 96, ov.data() + QML_CAST(size_t, lay.n_ref) * 96, ov.size() - QML_CAST(size_t, lay.n_ref) * 96, tv, sv[i],
              sv[i + 1]);
        euler(audio, oa.data(), oa.size(), ta, sa[i], sa[i + 1]);
        if (step_s)
            step_s->push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (on_step && !(*on_step)(QML_CAST(uint32_t, i + 1), QML_CAST(uint32_t, ns)))
            why = "stopped";
    }
    return why;
}
} // namespace
