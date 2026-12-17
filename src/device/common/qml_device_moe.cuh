// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// device/qml_device_moe.cuh — the parts of the tensor-core expert block every generation shares
// (device/qml_device.h): mbarrier and TMA helpers, the GGUF block decode to bf16 (blk_t), the routing of a pass's
// (token, slot) entries into per-expert chunks (route_k), the gathered rows (gather_k), the weighted sum (wsum_k), tensor
// maps, and the host flow of one call (moe_run: workspace, maps, route, gather, gate.up, down, sum). A generation's
// file adds only its moe_k (the MMAs: tcgen05 + Tensor Memory on sm_100a, WGMMA on sm_90a) and passes its launcher to
// moe_run. Included by one translation unit per generation (everything is in an anonymous namespace).

#pragma once

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_decode.cuh"
#include "tensor/qml_tensor_launch.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <map>
#include <mutex>
#include <tuple>

namespace
{
constexpr int BM = 128, BK = 64, k_max_expert = 1024, k_max_k = 16;
constexpr int k_wsum_ahead = 8;   // slots of a token whose values wsum_k loads before their products

//------------------------------------------------------------
//Func : sa / mbar_init / mbar_expect / mbar_arrive / mbar_wait / tma2d / pk
//shared-memory address; mbarrier init, expected bytes, arrival, wait on a phase; a TMA 2D tile load; two floats as a
//bf16x2 word
//  in: as each
// out: as each
//------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void * p)
{
    return QML_CAST(uint32_t, __cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t * b, uint32_t n)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect(uint64_t * b, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t * b)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t * b, uint32_t ph)
{
    asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(sa(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2d(void * dst, const CUtensorMap * m, int c0, int c1, uint64_t * b)
{
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(sa(dst)), "l"(m), "r"(c0), "r"(c1), "r"(sa(b)) : "memory");
}
__device__ __forceinline__ uint32_t pk(float a, float b)
{
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *QML_PTR_CAST(const uint32_t *, &h);
}

//------------------------------------------------------------
//Type : step_t — a weight type's K step: values per step, bytes of a row per step, shared-memory pitch of a row's window
//       (a multiple of 16 with an odd number of 16-byte words: rows 8 apart share banks, the others not)
//------------------------------------------------------------
template <int T> struct step_t;
template <> struct step_t<QML_TENSOR_T_Q3_K> { static constexpr uint32_t step = 256, sb = 110, pitch = 144; };
template <> struct step_t<QML_TENSOR_T_Q4_K> { static constexpr uint32_t step = 256, sb = 144, pitch = 144; };
template <> struct step_t<QML_TENSOR_T_Q5_K> { static constexpr uint32_t step = 256, sb = 176, pitch = 176; };
template <> struct step_t<QML_TENSOR_T_Q6_K> { static constexpr uint32_t step = 256, sb = 210, pitch = 240; };
template <> struct step_t<QML_TENSOR_T_Q4_0> { static constexpr uint32_t step = 256, sb = 144, pitch = 176; };
template <> struct step_t<QML_TENSOR_T_Q8_0> { static constexpr uint32_t step = 128, sb = 136, pitch = 176; };
template <> struct step_t<QML_TENSOR_T_BF16> { static constexpr uint32_t step = 64, sb = 128, pitch = 144; };

//------------------------------------------------------------
//Func : gvals
//a decoded group's 32 values as fp32: the products of the block's scales and the codes (value_at's order)
//  in: w — gdec of the group; v (out)
// out: none
//------------------------------------------------------------
template <int T> __device__ __forceinline__ void gvals(const gw_t & w, float * v)
{
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int b = 0; b < 4; b++)
        {
            const float q = QML_CAST(float, QML_CAST(int8_t, w.c[i] >> (8 * b)));
            if constexpr (T == QML_TENSOR_T_Q3_K || T == QML_TENSOR_T_Q6_K)
                v[4 * i + b] = __fmul_rn(__fmul_rn(w.a, QML_CAST(float, i < 4 ? w.ia : w.ib)), q);
            else if constexpr (T == QML_TENSOR_T_Q4_K || T == QML_TENSOR_T_Q5_K)
                v[4 * i + b] = __fsub_rn(__fmul_rn(w.a, q), w.b);
            else
                v[4 * i + b] = __fmul_rn(w.a, q);
        }
}

//------------------------------------------------------------
//Type : blk_t — a K step of one weight row in shared memory: load() reads what the step needs, quarter(q, o) gives values
//       64 q .. 64 q + 63 as 32 bf16x2 words (the values of gdec + gvals rounded to bf16). The generic one decodes each
//       32-value group with gdec; Q3_K and Q4_K read the whole block once
//------------------------------------------------------------
template <int T> struct blk_t
{
    const uint8_t * p;
    __device__ __forceinline__ void load(const uint8_t * s)
    {
        p = s;
    }
    __device__ __forceinline__ void quarter(int q, uint32_t * o) const
    {
        constexpr uint32_t bb = fmt<T>::bb, bv = fmt<T>::bv;
#pragma unroll
        for (int gg = 0; gg < 2; gg++)
        {
            const uint32_t k = QML_CAST(uint32_t, q) * 64 + gg * 32;
            const gw_t w = gdec<T, false>(p + (k / bv) * bb, k % bv);
            float v[32];
            gvals<T>(w, v);
#pragma unroll
            for (int i = 0; i < 16; i++)
                o[16 * gg + i] = pk(v[2 * i], v[2 * i + 1]);
        }
    }
};
template <> struct blk_t<QML_TENSOR_T_BF16>
{
    const uint8_t * p;
    __device__ __forceinline__ void load(const uint8_t * s)
    {
        p = s;
    }
    __device__ __forceinline__ void quarter(int, uint32_t * o) const
    {
#pragma unroll
        for (int c = 0; c < 8; c++)
        {
            const uint4 v = (QML_PTR_CAST(const uint4 *, p))[c];
            o[4 * c] = v.x, o[4 * c + 1] = v.y, o[4 * c + 2] = v.z, o[4 * c + 3] = v.w;
        }
    }
};
template <> struct blk_t<QML_TENSOR_T_Q3_K>
{
    uint32_t hm[8], qs[16], aux[4];
    float d;
    __device__ __forceinline__ void load(const uint8_t * s)
    {
        // 4-byte words around the block (an even address), shifted by 16 bits when it is 2 mod 4
        const uint32_t * a = QML_PTR_CAST(const uint32_t *, QML_PTR_CAST(uintptr_t, s) & ~QML_CAST(uintptr_t, 3));
        const bool odd = (QML_PTR_CAST(uintptr_t, s) & 2) != 0;
        uint32_t w[29], x[28];
#pragma unroll
        for (int i = 0; i < 29; i++)
            w[i] = a[i];
#pragma unroll
        for (int i = 0; i < 28; i++)
            x[i] = odd ? __funnelshift_r(w[i], w[i + 1], 16) : w[i];
#pragma unroll
        for (int i = 0; i < 8; i++)
            hm[i] = x[i];
#pragma unroll
        for (int i = 0; i < 16; i++)
            qs[i] = x[8 + i];
        __half_raw dr;
        dr.x = QML_CAST(unsigned short, x[27]);
        d = __half2float(__half(dr));
        // the 16 6-bit scales (+ 32), as ggml's dequantize_row_q3_K unpacks them
        const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu, tmp = x[26];
        aux[0] = (x[24] & k2) | (((tmp >> 0) & k1) << 4), aux[1] = (x[25] & k2) | (((tmp >> 2) & k1) << 4);
        aux[2] = ((x[24] >> 4) & k2) | (((tmp >> 4) & k1) << 4), aux[3] = ((x[25] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    }
    __device__ __forceinline__ void quarter(int q, uint32_t * o) const
    {
#pragma unroll
        for (int gg = 0; gg < 2; gg++)
        {
            const int g = 2 * q + gg, n = g >> 2, j = g & 3, is = n * 8 + j * 2;
            // per 16-value scale the 8 bf16 values ds (c - 4), c = 0 .. 7, as low-byte and high-byte tables; a code picks
            // its bf16 by byte permutes (the same values as rounding ds (c - 4) per value)
            uint32_t lo[2][2], hi[2][2];
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const int sidx = is + h;
                const float ds = __fmul_rn(d, QML_CAST(float, QML_CAST(int, (aux[sidx / 4] >> (8 * (sidx % 4))) & 0xFF) - 32));
                uint32_t b[8];
#pragma unroll
                for (int c = 0; c < 8; c++)
                    b[c] = QML_CAST(uint32_t, __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(ds, QML_CAST(float, c - 4)))));
                lo[h][0] = (b[0] & 0xFF) | ((b[1] & 0xFF) << 8) | ((b[2] & 0xFF) << 16) | ((b[3] & 0xFF) << 24);
                lo[h][1] = (b[4] & 0xFF) | ((b[5] & 0xFF) << 8) | ((b[6] & 0xFF) << 16) | ((b[7] & 0xFF) << 24);
                hi[h][0] = (b[0] >> 8) | ((b[1] >> 8) << 8) | ((b[2] >> 8) << 16) | ((b[3] >> 8) << 24);
                hi[h][1] = (b[4] >> 8) | ((b[5] >> 8) << 8) | ((b[6] >> 8) << 16) | ((b[7] >> 8) << 24);
            }
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const uint32_t c = ((qs[8 * n + i] >> (2 * j)) & 0x03030303u) | (((hm[i] >> g) & 0x01010101u) << 2);
                const uint32_t tq = c | (c >> 4), sel = (tq & 0xFFu) | ((tq >> 8) & 0xFF00u);
                const int h = i < 4 ? 0 : 1;
                const uint32_t l4 = __byte_perm(lo[h][0], lo[h][1], sel), h4 = __byte_perm(hi[h][0], hi[h][1], sel);
                o[16 * gg + 2 * i] = __byte_perm(l4, h4, 0x5140);
                o[16 * gg + 2 * i + 1] = __byte_perm(l4, h4, 0x7362);
            }
        }
    }
};
template <> struct blk_t<QML_TENSOR_T_Q4_K>
{
    uint32_t qs[32];
    uint8_t sc[12];
    float d, dm;
    __device__ __forceinline__ void load(const uint8_t * s)
    {
        const uint4 * v = QML_PTR_CAST(const uint4 *, s);                     // blocks of 144 bytes: 16-byte aligned
        const uint4 h0 = v[0];
        __half_raw a, b;
        a.x = QML_CAST(unsigned short, h0.x), b.x = QML_CAST(unsigned short, h0.x >> 16);
        d = __half2float(__half(a)), dm = __half2float(__half(b));
        const uint32_t w3[3] = { h0.y, h0.z, h0.w };
#pragma unroll
        for (int i = 0; i < 12; i++)
            sc[i] = QML_CAST(uint8_t, w3[i / 4] >> (8 * (i % 4)));
#pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint4 x = v[1 + i];
            qs[4 * i] = x.x, qs[4 * i + 1] = x.y, qs[4 * i + 2] = x.z, qs[4 * i + 3] = x.w;
        }
    }
    __device__ __forceinline__ void quarter(int q, uint32_t * o) const
    {
#pragma unroll
        for (int hi = 0; hi < 2; hi++)
        {
            uint8_t s6, m6;
            scale_min_k4(2 * q + hi, sc, s6, m6);
            const float d1 = __fmul_rn(d, QML_CAST(float, s6)), m1 = __fmul_rn(dm, QML_CAST(float, m6));
#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const uint32_t c = (qs[8 * q + i] >> (4 * hi)) & 0x0F0F0F0Fu;
                o[16 * hi + 2 * i] = pk(__fsub_rn(__fmul_rn(d1, QML_CAST(float, c & 0xFF)), m1), __fsub_rn(__fmul_rn(d1, QML_CAST(float, (c >> 8) & 0xFF)), m1));
                o[16 * hi + 2 * i + 1] = pk(__fsub_rn(__fmul_rn(d1, QML_CAST(float, (c >> 16) & 0xFF)), m1), __fsub_rn(__fmul_rn(d1, QML_CAST(float, c >> 24)), m1));
            }
        }
    }
};

//------------------------------------------------------------
//Type : chunk_t — up to NP gathered rows of one expert: rows p0 .. p0 + n - 1
//------------------------------------------------------------
struct chunk_t
{
    int e, p0, n, pad;
};

//------------------------------------------------------------
//Func : route_k
//one CTA: entries (token t, slot j) ranked per expert (rank by atomics: an entry's row does not change its values), each
//expert's gathered rows padded to a multiple of np, the chunk table and the gathered row of every entry (the form of
//qml_tensor_moe_mma.cu's route_k)
//  in: ids, ids_nb1 (bytes), k, n_tok, n_expert, np; gidx (out) [n_tok k]; chunks (out); meta (out): chunks, gathered rows
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(1024) route_k(const int32_t * ids, size_t ids_nb1, int k, int n_tok, int n_expert, int np, int * gidx,
                                                chunk_t * chunks, int * meta)
{
    __shared__ int cnt[k_max_expert], base[k_max_expert], cbase[k_max_expert], wsum[32][2];
    qml_tensor_griddep_wait();
    const int n = n_tok * k;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x)
        cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        gidx[i] = atomicAdd(&cnt[*QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4)], 1);
    __syncthreads();
    // expert e (thread e): its padded rows and chunks, the rows and chunks of the experts before it (prefix sums in expert
    // order: a scan in each warp, then the warp totals), then its chunk entries
    {
        const int e = threadIdx.x, lane = e & 31, wi = e >> 5;
        const int c = e < n_expert ? cnt[e] : 0, nch = (c + np - 1) / np;
        int r = nch * np, q = nch;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const int r2 = __shfl_up_sync(0xffffffffu, r, o), q2 = __shfl_up_sync(0xffffffffu, q, o);
            if (lane >= o)
                r += r2, q += q2;
        }
        if (lane == 31)
            wsum[wi][0] = r, wsum[wi][1] = q;
        __syncthreads();
        int ro = 0, qo = 0;
        for (int w = 0; w < wi; w++)
            ro += wsum[w][0], qo += wsum[w][1];
        if (e < n_expert)
        {
            base[e] = ro + r - nch * np, cbase[e] = qo + q - nch;
            for (int j = 0; j < nch; j++)
                chunks[cbase[e] + j] = { e, base[e] + j * np, min(np, c - j * np), 0 };
        }
        if (e == QML_CAST(int, blockDim.x) - 1)
            meta[0] = qo + q, meta[1] = ro + r;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const int e = *QML_PTR_CAST(const int32_t *, QML_PTR_CAST(const char *, ids) + QML_CAST(size_t, i / k) * ids_nb1 + QML_CAST(size_t, i % k) * 4);
        gidx[i] = base[e] + gidx[i];
    }
}

//------------------------------------------------------------
//Func : gather_k
//block t: token t's input row as bf16 into each of its k gathered rows (the row read once). Padding rows are not written:
//the kernels store no value of a padding row, and a row's values do not depend on the other rows of its chunk
//  in: in, in_nb2 (bytes); hidden; gidx; k; xg (out) [rows][hidden]
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) gather_k(const float * in, size_t in_nb2, int hidden, const int * gidx, int k, __nv_bfloat16 * xg)
{
    const int t = blockIdx.x;
    uint2 * o[k_max_k];
    qml_tensor_griddep_wait();
#pragma unroll
    for (int j = 0; j < k_max_k; j++)
        if (j < k)
            o[j] = QML_PTR_CAST(uint2 *, xg + QML_CAST(size_t, gidx[t * k + j]) * hidden);
    const float4 * x = QML_PTR_CAST(const float4 *, QML_PTR_CAST(const char *, in) + QML_CAST(size_t, t) * in_nb2);
    for (int i = threadIdx.x; i < hidden / 4; i += blockDim.x)
    {
        const float4 v = x[i];
        const uint2 u = make_uint2(pk(v.x, v.y), pk(v.z, v.w));
#pragma unroll
        for (int j = 0; j < k_max_k; j++)
            if (j < k)
                o[j][i] = u;
    }
}

//------------------------------------------------------------
//Func : wsum_k
//block (t, piece of 4 values per thread): sum[t][i] = w[t][0] y[row(t, 0)][i] + w[t][1] y[row(t, 1)][i] + ... (each product
//rounded, slot order); the values of k_wsum_ahead slots loaded (16 bytes each) before their products (H200, 825 / 2,454
//tokens of 2,048 values: 15.4 / 42.7 us; with the weights and rows of k_max_k slots in arrays and 128 threads 22.5 / 64.2)
//  in: y [rows][hidden] (16-byte aligned rows); gidx; k; wsum, wsum_nb1, wsum_nb2 (bytes); hidden (a multiple of 4); sum,
//      sum_nb1 (bytes)
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(256) wsum_k(const float * y, const int * gidx, int k, const float * wsum, size_t wsum_nb1, size_t wsum_nb2,
                                              int hidden, float * sum, size_t sum_nb1)
{
    qml_tensor_griddep_wait();
    const int t = blockIdx.x, i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i >= hidden)
        return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = 0; j0 < k; j0 += k_wsum_ahead)
    {
        float wv[k_wsum_ahead];
        float4 yv[k_wsum_ahead];
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
        {
            const int j = j0 + q < k ? j0 + q : j0;   // past the last slot: slot j0 again (not used)
            wv[q] = *QML_PTR_CAST(const float *, QML_PTR_CAST(const char *, wsum) + QML_CAST(size_t, t) * wsum_nb2 + QML_CAST(size_t, j) * wsum_nb1);
            yv[q] = *QML_PTR_CAST(const float4 *, y + QML_CAST(size_t, gidx[t * k + j]) * hidden + i);
        }
#pragma unroll
        for (int q = 0; q < k_wsum_ahead; q++)
            if (j0 + q < k)
            {
                const float v[4] = {__fmul_rn(wv[q], yv[q].x), __fmul_rn(wv[q], yv[q].y), __fmul_rn(wv[q], yv[q].z), __fmul_rn(wv[q], yv[q].w)};
#pragma unroll
                for (int c = 0; c < 4; c++)
                    s[c] = j0 + q ? __fadd_rn(s[c], v[c]) : v[c];
            }
    }
    float * o = QML_PTR_CAST(float *, QML_PTR_CAST(char *, sum) + QML_CAST(size_t, t) * sum_nb1) + i;
#pragma unroll
    for (int c = 0; c < 4; c++)
        o[c] = s[c];
}

//------------------------------------------------------------
//Func : encode
//cuTensorMapEncodeTiled through the runtime's driver entry point (no link to libcuda)
//  in: m (out); type; p; dims, strides (bytes, dim 1), box
// out: true when encoded
//------------------------------------------------------------
typedef CUresult (*encode_fn)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                              const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
bool encode(CUtensorMap * m, CUtensorMapDataType type, void * p, uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1, bool swz)
{
    static encode_fn f = [] {
        void * fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                       q == cudaDriverEntryPointSuccess
                   ? QML_PTR_CAST(encode_fn, fn)
                   : nullptr;
    }();
    if (!f)
        return false;
    const cuuint64_t dims[2] = { d0, d1 }, strides[1] = { stride };
    const cuuint32_t box[2] = { b0, b1 }, es[2] = { 1, 1 };
    return f(m, type, 2, p, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

//------------------------------------------------------------
//Func : pitch_of / sb_of
//  in: type — QML_TENSOR_T_* (one of the supported)
// out: step_t's pitch, bytes per step (0: not supported)
//------------------------------------------------------------
uint32_t pitch_of(int type)
{
    switch (type)
    {
    case QML_TENSOR_T_Q3_K: return step_t<QML_TENSOR_T_Q3_K>::pitch;
    case QML_TENSOR_T_Q4_K: return step_t<QML_TENSOR_T_Q4_K>::pitch;
    case QML_TENSOR_T_Q5_K: return step_t<QML_TENSOR_T_Q5_K>::pitch;
    case QML_TENSOR_T_Q6_K: return step_t<QML_TENSOR_T_Q6_K>::pitch;
    case QML_TENSOR_T_Q4_0: return step_t<QML_TENSOR_T_Q4_0>::pitch;
    case QML_TENSOR_T_Q8_0: return step_t<QML_TENSOR_T_Q8_0>::pitch;
    case QML_TENSOR_T_BF16: return step_t<QML_TENSOR_T_BF16>::pitch;
    default: return 0;
    }
}


//------------------------------------------------------------
//Type : moe_state — workspace (grows with the largest pass) and the weight tensor maps by weight address
//------------------------------------------------------------
struct moe_state
{
    void *        ws = nullptr;
    size_t        ws_bytes = 0;
    std::map<std::tuple<const void *, uint64_t, uint32_t>, CUtensorMap> wmaps;
    std::mutex    mu;
};

//------------------------------------------------------------
//Type : moe_launch_fn — a generation's gate.up (gu) or down kernel launch for one weight type and chunk width np
//------------------------------------------------------------
typedef qml_tensor_status_t (*moe_launch_fn)(bool gu, int np, int type, const CUtensorMap & tx, const CUtensorMap & tw0, const CUtensorMap & tw1,
                                         int rows_e, int K, int tiles, int n_ctas, const chunk_t * chunks, const int * meta,
                                         __nv_bfloat16 * act, float * y, cudaStream_t st);

//------------------------------------------------------------
//Func : moe_run
//one call of the expert block (arguments checked by the caller): workspace, tensor maps, route, gather, gate.up, down,
//weighted sum
//  in: m; f; launch — the generation's kernels; st; bf16_maps — BF16 weights as bf16 tensor maps (64 values x BM rows,
//      128-byte swizzle: the MMA's own layout) in place of byte maps; np_max — the widest chunk launch takes (64 or 128)
// out: status
//------------------------------------------------------------
qml_tensor_status_t moe_run(moe_state * m, const qml_tensor_moe_ffn_t * f, moe_launch_fn launch, cudaStream_t st, bool bf16_maps = false,
                        int np_max = 64)
{
    const int E = QML_CAST(int, f->hidden), F = QML_CAST(int, f->width), NE = QML_CAST(int, f->n_expert), k = QML_CAST(int, f->k_used), T = QML_CAST(int, f->n_tokens);
    // chunk width by the mean rows per expert: a wider chunk decodes (BF16: loads) each expert's weights fewer times; 128 where
    // launch takes it, from a mean of 64 rows (H200 matvec_check time_moe, Qwen3-30B-A3B's shape, ms per layer, chunks of 64 /
    // 128: 1,024 rows 0.473 / 0.441, 2,454 0.742 / 0.698, 4,096 1.056 / 0.889; under a mean of 64 rows chunks of 128 were
    // the slower ones)
    const int mean = T * k / NE, NP = mean <= 12 ? 16 : mean <= 24 ? 32 : mean < 64 || np_max < 128 ? 64 : 128;
    const int rows_cap = T * k + NE * NP, chunks_cap = (T * k + NP - 1) / NP + NE;
    // workspace: gidx [T k], chunks, meta, xg bf16 [rows_cap][E], act bf16 [rows_cap][F], y f32 [rows_cap][E]
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t o_gidx = 0, o_chunks = o_gidx + al(QML_CAST(size_t, T) * QML_CAST(size_t, k) * 4),
                 o_meta = o_chunks + al(QML_CAST(size_t, chunks_cap) * sizeof(chunk_t)), o_xg = o_meta + 256, o_act = o_xg + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, E) * 2),
                 o_y = o_act + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, F) * 2), need = o_y + al(QML_CAST(size_t, rows_cap) * QML_CAST(size_t, E) * 4);
    std::lock_guard<std::mutex> lk(m->mu);
    if (m->ws_bytes < need)
    {
        if (m->ws)
            cudaFree(m->ws);
        m->ws = nullptr, m->ws_bytes = 0;
        if (cudaMalloc(&m->ws, need) != cudaSuccess)
        {
            cudaGetLastError();   // an out-of-memory error is not left for the next launch check
            m->ws = nullptr;
            return QML_TENSOR_E_SPACE;
        }
        m->ws_bytes = need;
    }
    uint8_t * w = QML_PTR_CAST(uint8_t *, m->ws);
    int * gidx = QML_CAST(int *, QML_CAST(void *, w + o_gidx)), * meta = QML_CAST(int *, QML_CAST(void *, w + o_meta));
    chunk_t * chunks = QML_CAST(chunk_t *, QML_CAST(void *, w + o_chunks));
    __nv_bfloat16 * xg = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_xg)), * act = QML_CAST(__nv_bfloat16 *, QML_CAST(void *, w + o_act));
    float * y = QML_CAST(float *, QML_CAST(void *, w + o_y));
    // tensor maps: the gathered rows and activations (per call: they follow the workspace), the weights (cached)
    CUtensorMap tx, ta;
    if (!encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xg, QML_CAST(uint64_t, E), QML_CAST(uint64_t, rows_cap), QML_CAST(uint64_t, E) * 2, BK, QML_CAST(uint32_t, NP), true) ||
        !encode(&ta, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, act, QML_CAST(uint64_t, F), QML_CAST(uint64_t, rows_cap), QML_CAST(uint64_t, F) * 2, BK, QML_CAST(uint32_t, NP), true))
        return QML_TENSOR_E_CUDA;
    auto wmap = [&](const void * p, int type, uint64_t nb1, uint64_t rows, const CUtensorMap ** out) {
        const auto key = std::make_tuple(p, nb1, QML_CAST(uint32_t, rows) | (bf16_maps && type == QML_TENSOR_T_BF16 ? 0x80000000u : 0u));
        auto it = m->wmaps.find(key);
        if (it == m->wmaps.end())
        {
            CUtensorMap tm;
            if (bf16_maps && type == QML_TENSOR_T_BF16 ? !encode(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, QML_CONST_CAST(void *, QML_CAST(const void *, p)), nb1 / 2, rows, nb1, BK, BM, true)
                                                       : !encode(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, QML_CONST_CAST(void *, QML_CAST(const void *, p)), nb1, rows, nb1, pitch_of(type), BM, false))
                return false;
            it = m->wmaps.emplace(key, tm).first;
        }
        *out = &it->second;
        return true;
    };
    const CUtensorMap * tg = nullptr, * tu = nullptr, * td = nullptr;
    if (!wmap(f->gate, f->gate_type, f->gate_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, F), &tg) || !wmap(f->up, f->up_type, f->up_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, F), &tu) ||
        !wmap(f->down, f->down_type, f->down_nb1, QML_CAST(uint64_t, NE) * QML_CAST(uint64_t, E), &td))
        return QML_TENSOR_E_CUDA;
    // route_k, gather_k, wsum_k and the sm90 bf16 expert kernels wait first (qml_tensor_griddep_wait) and are launched by
    // qml_tensor_launch (PDL)
    if (qml_tensor_launch(route_k, dim3(1), dim3(1024), 0, st, f->ids, f->ids_nb1, k, T, NE, NP, gidx, chunks, meta) != cudaSuccess ||
        qml_tensor_launch(gather_k, dim3(QML_CAST(unsigned, T)), dim3(256), 0, st, f->in, f->in_nb2, E, gidx, k, xg) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    const int tg_n = F / BM, td_n = E / (2 * BM);
    qml_tensor_status_t r = launch(true, NP, f->gate_type, tx, *tg, *tu, F, E, tg_n, chunks_cap * tg_n, chunks, meta, act, nullptr, st);
    if (r != QML_TENSOR_OK)
        return r;
    if ((r = launch(false, NP, f->down_type, ta, *td, *td, E, F, td_n, chunks_cap * td_n, chunks, meta, nullptr, y, st)) != QML_TENSOR_OK)
        return r;
    return qml_tensor_launch(wsum_k, dim3(QML_CAST(unsigned, T), QML_CAST(unsigned, (E / 4 + 255) / 256)), dim3(256), 0, st, QML_PTR_CAST(const float *, y), QML_PTR_CAST(const int *, gidx), k, f->wsum, f->wsum_nb1,
                             f->wsum_nb2, E, f->sum, f->sum_nb1) == cudaSuccess
               ? QML_TENSOR_OK
               : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : moe_args_ok
//the checks of an expert-block call every generation makes (types and sizes by the generation's supported())
//  in: f
// out: true when the call may run
//------------------------------------------------------------
bool moe_args_ok(const qml_tensor_moe_ffn_t * f)
{
    return f && f->gate && f->up && f->down && f->in && f->ids && f->wsum && f->sum && f->n_tokens && f->k_used && f->k_used <= k_max_k &&
           f->n_expert <= k_max_expert && f->up_nb1 == f->gate_nb1 && QML_PTR_CAST(uintptr_t, f->gate) % 16 == 0 && QML_PTR_CAST(uintptr_t, f->up) % 16 == 0 &&
           QML_PTR_CAST(uintptr_t, f->down) % 16 == 0 && QML_PTR_CAST(uintptr_t, f->in) % 16 == 0 && f->in_nb2 % 16 == 0 && QML_PTR_CAST(uintptr_t, f->sum) % 16 == 0 && f->sum_nb1 % 16 == 0;   // float4 rows
}

//------------------------------------------------------------
//Func : moe_types_ok
//the weight types and sizes the shared decode and TMA layout take
//  in: gate_type, up_type, down_type; hidden, width
// out: true when taken
//------------------------------------------------------------
bool moe_types_ok(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width)
{
    if (gate_type != up_type || !pitch_of(gate_type) || !pitch_of(down_type) || !hidden || !width || hidden % 256 || width % 256)
        return false;
    uint32_t gb = 0, gv = 0, db = 0, dv = 0;
    qml_tensor_dequant_block(gate_type, &gb, &gv), qml_tensor_dequant_block(down_type, &db, &dv);
    // TMA: the weight rows' bytes a multiple of 16
    return QML_CAST(uint64_t, hidden) / gv * gb % 16 == 0 && QML_CAST(uint64_t, width) / dv * db % 16 == 0;
}
} // namespace
