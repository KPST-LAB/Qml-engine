// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// attention/qml_attention_encoder.cu — bidirectional attention of an encoder pass over packed sequences (the RIG
// embedding encoder, bge-m3; the VLA vision encoders, heads of 72). Every sum runs in a fixed order (no atomics): the
// same text gives the same vector bits whatever else is packed with it.

#include "qml/qml_platform.h"
#include "attention/qml_attention.h"

#include <cuda_fp16.h>

#include <math.h>

namespace
{
constexpr uint32_t k_enc_rows = 8;   // rows (warps) of one block of enc_attn_k

//------------------------------------------------------------
//Func : enc_attn_k
//one block per (k_enc_rows rows, head), one warp per row, DH 64, 72 or 80: lane j takes keys j, j + 32, ... of the row's
//sequence (full DH-value dot), online softmax per 32 keys (max and sum by xor shuffles), each lane keeps the output value
//pairs lane and lane + 32 (when there). The 32 K rows and V rows of a tile are staged once per block in shared memory as
//fp32 and read by every warp whose row has that key range; the chunks of the next tile are loaded into registers before
//the sums of this one. Rows of other key ranges in the block take their tiles in turn (rows of one sequence are
//neighbours, so a block seldom holds more than two ranges). The sums of a row do not depend on the block's other rows.
//  in: q, k, v, ld, T, H, seg0, seg1, scale; out (out)
// out: none
//------------------------------------------------------------
template <int DH>
__global__ void enc_attn_k(const __half * __restrict__ q, const __half * __restrict__ k, const __half * __restrict__ v, uint32_t ld,
                           uint32_t T, uint32_t H, const int32_t * __restrict__ seg0, const int32_t * __restrict__ seg1, float scale,
                           __half * __restrict__ out)
{
    constexpr int NC = DH / 8, NP = DH / 2;          // 16-byte chunks per head row, value pairs
    constexpr int LD = DH + 4;                       // floats per staged row: LD / 4 odd, the lanes' 16-byte reads spread over the banks
    constexpr int W = k_enc_rows, NX = (2 * NC + W - 1) / W;   // chunks of a tile (K then V) per thread
    __shared__ float4 sk[32 * LD / 4], sv[32 * LD / 4], sq[W * DH / 4];
    const uint32_t g = blockIdx.x / H, h = blockIdx.x % H, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t r0 = g * W, r = r0 + w, nr = min(QML_CAST(uint32_t, W), T - r0);
    const bool live = w < nr;
    const bool p2 = lane + 32 < NP;
    if (live && lane < NC)                           // q row * scale, read by the warp's lanes at the first barrier
    {
        const uint4 u = *QML_PTR_CAST(const uint4 *, q + QML_CAST(uint64_t, r) * ld + h * DH + lane * 8);
        const __half2 * hp = QML_PTR_CAST(const __half2 *, &u);
        const float2 a = __half22float2(hp[0]), b = __half22float2(hp[1]), c = __half22float2(hp[2]), d = __half22float2(hp[3]);
        sq[w * (DH / 4) + lane * 2] = make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
        sq[w * (DH / 4) + lane * 2 + 1] = make_float4(c.x * scale, c.y * scale, d.x * scale, d.y * scale);
    }
    float m = -INFINITY, sum = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    uint4 nx[NX];
    for (uint32_t i = 0; i < nr;)
    {
        const int32_t s0 = seg0[r0 + i], s1 = seg1[r0 + i];
        uint32_t e = i + 1;                          // rows i .. e - 1 of the block have the keys s0 .. s1 - 1
        while (e < nr && seg0[r0 + e] == s0 && seg1[r0 + e] == s1)
            e++;
        const bool mine = w >= i && w < e;
        // this thread's chunks of the tile at base: fetch loads them, put stores them as fp32
        auto fetch = [&](int32_t base) {
            for (int n = 0; n < NX; n++)
            {
                const uint32_t c = threadIdx.x + n * W * 32, wh = c / (32 * NC), kr = c % (32 * NC) / NC, cc = c % NC;
                if (c < 2u * 32 * NC && base + QML_CAST(int32_t, kr) < s1)
                    nx[n] = *QML_PTR_CAST(const uint4 *, (wh ? v : k) + QML_CAST(uint64_t, base + QML_CAST(int32_t, kr)) * ld + h * DH + cc * 8);
            }
        };
        auto put = [&](int32_t base) {
            for (int n = 0; n < NX; n++)
            {
                const uint32_t c = threadIdx.x + n * W * 32, wh = c / (32 * NC), kr = c % (32 * NC) / NC, cc = c % NC;
                if (c < 2u * 32 * NC && base + QML_CAST(int32_t, kr) < s1)
                {
                    const __half2 * hp = QML_PTR_CAST(const __half2 *, &nx[n]);
                    const float2 a = __half22float2(hp[0]), b = __half22float2(hp[1]), c2 = __half22float2(hp[2]), d = __half22float2(hp[3]);
                    float4 * dst = (wh ? sv : sk) + kr * (LD / 4) + cc * 2;
                    dst[0] = make_float4(a.x, a.y, b.x, b.y);
                    dst[1] = make_float4(c2.x, c2.y, d.x, d.y);
                }
            }
        };
        fetch(s0);
        for (int32_t base = s0; base < s1; base += 32)
        {
            put(base);
            if (base + 32 < s1)
                fetch(base + 32);
            __syncthreads();
            if (mine)
            {
                const int32_t j = base + QML_CAST(int32_t, lane);
                float s = -INFINITY;
                if (j < s1)
                {
                    const float4 * kp = sk + lane * (LD / 4);
                    const float4 * qp = sq + w * (DH / 4);
                    float acc = 0.0f;
                    for (int c = 0; c < DH / 4; c++)
                    {
                        const float4 a = qp[c], f = kp[c];
                        acc = fmaf(a.x, f.x, acc);
                        acc = fmaf(a.y, f.y, acc);
                        acc = fmaf(a.z, f.z, acc);
                        acc = fmaf(a.w, f.w, acc);
                    }
                    s = acc;
                }
                float cm = s;
                for (int o = 16; o > 0; o >>= 1)
                    cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, o));
                const float mn = fmaxf(m, cm);
                const float corr = m == -INFINITY ? 0.0f : expf(m - mn);
                const float p = j < s1 ? expf(s - mn) : 0.0f;
                float ps = p;
                for (int o = 16; o > 0; o >>= 1)
                    ps += __shfl_xor_sync(0xffffffffu, ps, o);
                sum = sum * corr + ps;
                o0 *= corr;
                o1 *= corr;
                o2 *= corr;
                o3 *= corr;
                const int32_t nk = min(32, s1 - base);
                auto pv = [&](int32_t t) {           // += P[t] * V[t]: every lane reads P of lane t
                    const float pt = __shfl_sync(0xffffffffu, p, t);
                    const float2 * vr = QML_PTR_CAST(const float2 *, sv + t * (LD / 4));
                    const float2 f = vr[lane];
                    o0 = fmaf(pt, f.x, o0);
                    o1 = fmaf(pt, f.y, o1);
                    if (p2)
                    {
                        const float2 f2 = vr[lane + 32];
                        o2 = fmaf(pt, f2.x, o2);
                        o3 = fmaf(pt, f2.y, o3);
                    }
                };
                if (nk == 32)
                {
#pragma unroll
                    for (int32_t t = 0; t < 32; t++)
                        pv(t);
                }
                else
                    for (int32_t t = 0; t < nk; t++)
                        pv(t);
                m = mn;
            }
            __syncthreads();
        }
        i = e;
    }
    if (!live)
        return;
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    __half2 * orow = QML_PTR_CAST(__half2 *, out + QML_CAST(uint64_t, r) * ld + h * DH);
    orow[lane] = __floats2half2_rn(o0 * inv, o1 * inv);
    if (p2)
        orow[lane + 32] = __floats2half2_rn(o2 * inv, o3 * inv);
}
}   // namespace

//------------------------------------------------------------
//Func : qml_attention_encoder
//  in: p; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_encoder(const qml_attention_encoder_t * p, cudaStream_t st)
{
    if (!p || !p->q || !p->k || !p->v || !p->out || !p->seg0 || !p->seg1 || (p->dh != 64 && p->dh != 72 && p->dh != 80) || !p->T || !p->H ||
        p->ld < p->H * p->dh || p->ld % 8)
        return QML_TENSOR_E_ARG;
    const uint64_t nb = (QML_CAST(uint64_t, p->T) + k_enc_rows - 1) / k_enc_rows * p->H;
    if (nb > 0x7fffffffu)
        return QML_TENSOR_E_ARG;
    const uint32_t blocks = QML_CAST(uint32_t, nb), threads = k_enc_rows * 32;
    if (p->dh == 64)
        enc_attn_k<64><<<blocks, threads, 0, st>>>(QML_PTR_CAST(const __half *, p->q), QML_PTR_CAST(const __half *, p->k), QML_PTR_CAST(const __half *, p->v), p->ld, p->T, p->H,
                                                   p->seg0, p->seg1, p->scale, QML_PTR_CAST(__half *, p->out));
    else if (p->dh == 72)
        enc_attn_k<72><<<blocks, threads, 0, st>>>(QML_PTR_CAST(const __half *, p->q), QML_PTR_CAST(const __half *, p->k), QML_PTR_CAST(const __half *, p->v), p->ld, p->T, p->H,
                                                   p->seg0, p->seg1, p->scale, QML_PTR_CAST(__half *, p->out));
    else
        enc_attn_k<80><<<blocks, threads, 0, st>>>(QML_PTR_CAST(const __half *, p->q), QML_PTR_CAST(const __half *, p->k), QML_PTR_CAST(const __half *, p->v), p->ld, p->T, p->H,
                                                   p->seg0, p->seg1, p->scale, QML_PTR_CAST(__half *, p->out));
    return cudaGetLastError() == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

