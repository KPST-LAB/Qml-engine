// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_ssm.cu — the Mamba2 selective state space layer of Nemotron-H (HF modeling_nemotron_h.py
// NemotronHMamba2Mixer, llama.cpp build_mamba2_layer / ggml_ssm_scan), the qml kernels.
//
// Per head h (H heads of P channels, G groups of N state channels; head h reads group h / (H / G)), for each token t:
//   x, B, C = SiLU(conv(xBC) + conv bias)       (the conv is qml_tensor_conv without SiLU; bias and SiLU here)
//   dt = softplus(dt_t + dt_bias[h]);  dA = exp(dt A[h])     (A = -exp(A_log), as the GGUF holds it)
//   S[p][n] = S[p][n] dA + dt x[p] B[n];  y[p] = sum_n S[p][n] C[n] + D[h] x[p]
// then per row and group of H P / G channels: out = RMSNorm(y SiLU(z)) w (qml_tensor_ssm_norm; norm after the gate).
// The scan runs token by token for any number of tokens (a decode step and a prefill pass take the same sums in the same
// order: the same bits); every sequence and head alone (the same bits whatever the other rows). fp32 state.

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"
#include "tensor/qml_tensor_reduce.cuh"
#include "tensor/qml_tensor_act.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>

namespace
{
constexpr int k_maxs = 128;       // sequences per launch (more run in groups)
constexpr int k_q = 4;            // threads per head channel (each holds N / 4 state values)

//------------------------------------------------------------
//Type : ssm_tab_t — the checked sequences of a launch, passed by value
//------------------------------------------------------------
struct ssm_tab_t
{
    uint32_t tok[k_maxs], len[k_maxs], slot[k_maxs];
};

//------------------------------------------------------------
//Func : softplus_of
//  in: a
// out: log(1 + exp(a)), a itself past 20 (as torch / ggml_compute_softplus_f32)
//------------------------------------------------------------
__device__ __forceinline__ float softplus_of(float a)
{
    return a > 20.0f ? a : log1pf(expf(a));
}

//------------------------------------------------------------
//Func : ssm_scan_k
//one block per (sequence, head): P * 4 threads, thread (p, q) keeps S[p][q + 4 j] for j < N / 4 in registers; each token's
//x, B, C (bias and SiLU) and dt in shared memory, the four parts of y[p] added in a fixed order (xor 1, then 2)
//  in: the call's fields; tab; seq0 — first sequence of this launch
// out: none
//------------------------------------------------------------
template <int P, int N>
__global__ void __launch_bounds__(P * k_q) ssm_scan_k(const float * xbc, uint64_t xbc_ts, const float * conv_b, const float * dt, uint64_t dt_ts,
                                                   const float * dt_bias, const float * A, const float * D, uint32_t H, uint32_t G,
                                                   const ssm_tab_t tab, const float * state_in, float * state_out, float * out,
                                                   uint64_t out_ts, const uint32_t * slot_dev, const uint32_t * slot_out_dev, uint32_t slot_ds,
                                                   uint32_t seq0)
{
    qml_tensor_griddep_wait();
    constexpr int J = N / k_q;
    __shared__ float xs[P], bs[N], cs[N], dts[2];
    const uint32_t sq = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, p = tid / k_q, q = tid % k_q;
    const uint32_t g = h / (H / G);
    const uint32_t slot = slot_dev ? slot_dev[QML_CAST(size_t, seq0 + sq) * slot_ds] : tab.slot[sq];
    const uint32_t slot_o = slot_dev && slot_out_dev ? slot_out_dev[QML_CAST(size_t, seq0 + sq) * slot_ds] : slot;
    const size_t sb = (QML_CAST(size_t, slot) * H + h) * P * N + QML_CAST(size_t, p) * N;
    const size_t so = (QML_CAST(size_t, slot_o) * H + h) * P * N + QML_CAST(size_t, p) * N;
    float s[J];
#pragma unroll
    for (int j = 0; j < J; j++)
        s[j] = state_in[sb + q + k_q * j];
    const uint64_t cx = QML_CAST(uint64_t, h) * P, cb = QML_CAST(uint64_t, H) * P + QML_CAST(uint64_t, g) * N;
    const uint64_t cc = QML_CAST(uint64_t, H) * P + QML_CAST(uint64_t, G) * N + QML_CAST(uint64_t, g) * N;
    const float a = A[h], dd = D[h], db = dt_bias[h];
    for (uint32_t t = 0; t < tab.len[sq]; t++)
    {
        const size_t tok = QML_CAST(size_t, tab.tok[sq]) + t;
        const float * row = xbc + tok * xbc_ts;
        // this token's x (P), B and C (N each), with the conv's bias and SiLU; dt and its decay
        for (uint32_t i = tid; i < QML_CAST(uint32_t, P + 2 * N); i += P * k_q)
        {
            const uint64_t c = i < QML_CAST(uint32_t, P) ? cx + i : i < QML_CAST(uint32_t, P + N) ? cb + (i - P) : cc + (i - P - N);
            const float v = silu_of(row[c] + (conv_b ? conv_b[c] : 0.0f));
            if (i < QML_CAST(uint32_t, P))
                xs[i] = v;
            else if (i < QML_CAST(uint32_t, P + N))
                bs[i - P] = v;
            else
                cs[i - P - N] = v;
        }
        if (tid == 0)
        {
            const float d = softplus_of(dt[tok * dt_ts + h] + db);
            dts[0] = d, dts[1] = expf(d * a);
        }
        __syncthreads();
        const float d = dts[0], dA = dts[1], xv = xs[p], xdt = xv * d;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < J; j++)
        {
            s[j] = s[j] * dA + bs[q + k_q * j] * xdt;
            acc += s[j] * cs[q + k_q * j];
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (q == 0)
            out[tok * out_ts + cx + p] = acc + dd * xv;
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < J; j++)
        state_out[so + q + k_q * j] = s[j];
}

//------------------------------------------------------------
//Func : ssm_norm_k
//one block of 128 threads per (row, group): v = y SiLU(z) over the group's GS channels, out = v / sqrt(mean(v^2) + eps) w
//(the sum in a fixed order: each thread's values in order, then block_sum)
//  in: y, y_ts; z, z_ts; GS; w; eps; out, out_ts; obf — 1: out holds bf16
// out: none
//------------------------------------------------------------
__global__ void __launch_bounds__(128) ssm_norm_k(const float * y, uint64_t y_ts, const float * z, uint64_t z_ts, uint32_t GS, const float * w,
                                                  float eps, void * out, uint64_t out_ts, uint32_t obf)
{
    qml_tensor_griddep_wait();
    __shared__ float sh[128];
    const size_t r = blockIdx.x;
    const uint64_t c0 = QML_CAST(uint64_t, blockIdx.y) * GS;
    const float * yr = y + r * y_ts + c0, * zr = z + r * z_ts + c0;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < GS; i += 128)
    {
        const float v = yr[i] * silu_of(zr[i]);
        ss += v * v;
    }
    const float sc = rsqrtf(block_sum(ss, sh) / QML_CAST(float, GS) + eps);
    for (uint32_t i = threadIdx.x; i < GS; i += 128)
    {
        const float v = yr[i] * silu_of(zr[i]) * sc * w[c0 + i];
        if (obf)
            QML_PTR_CAST(__nv_bfloat16 *, out)[r * out_ts + c0 + i] = __float2bfloat16_rn(v);
        else
            QML_PTR_CAST(float *, out)[r * out_ts + c0 + i] = v;
    }
}
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_ssm_scan
//  in: p; seqs, n_seqs; st
// out: status (QML_TENSOR_E_ARG: P 64 and N 128 only, H a multiple of G, sequences inside n_all and slots inside n_slots)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_ssm_scan(const qml_tensor_ssm_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st)
{
    if (!p || !seqs || !p->xbc || !p->dt || !p->dt_bias || !p->A || !p->D || !p->state_in || !p->state_out || !p->out || p->P != 64 || p->N != 128 ||
        !p->G || !p->H || p->H % p->G)
        return QML_TENSOR_E_ARG;
    for (uint32_t s = 0; s < n_seqs; s++)
        if (!seqs[s].n_tokens || QML_CAST(uint64_t, seqs[s].tok_offset) + seqs[s].n_tokens > p->n_all || (!p->slot_dev && seqs[s].slot >= p->n_slots))
            return QML_TENSOR_E_ARG;
    for (uint32_t s0 = 0; s0 < n_seqs; s0 += k_maxs)
    {
        const uint32_t n = std::min<uint32_t>(k_maxs, n_seqs - s0);
        ssm_tab_t tab{};
        for (uint32_t s = 0; s < n; s++)
            tab.tok[s] = seqs[s0 + s].tok_offset, tab.len[s] = seqs[s0 + s].n_tokens, tab.slot[s] = seqs[s0 + s].slot;
        if (qml_tensor_launch(ssm_scan_k<64, 128>, dim3(n, p->H), dim3(64 * k_q), 0, st, p->xbc, p->xbc_ts, p->conv_b, p->dt, p->dt_ts, p->dt_bias,
                              p->A, p->D, p->H, p->G, tab, p->state_in, p->state_out, p->out, p->out_ts, p->slot_dev, p->slot_out_dev,
                              p->slot_dev_stride, s0) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_ssm_norm
//  in: y, y_ts; z, z_ts; rows; G; GS; w; eps; out, out_ts; out_type; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_ssm_norm(const float * y, uint64_t y_ts, const float * z, uint64_t z_ts, uint32_t rows, uint32_t G, uint32_t GS,
                                        const float * w, float eps, void * out, uint64_t out_ts, int out_type, cudaStream_t st)
{
    if (!y || !z || !w || !out || !G || !GS || (out_type != QML_TENSOR_T_F32 && out_type != QML_TENSOR_T_BF16))
        return QML_TENSOR_E_ARG;
    if (!rows)
        return QML_TENSOR_OK;
    return qml_tensor_launch(ssm_norm_k, dim3(rows, G), dim3(128), 0, st, y, y_ts, z, z_ts, GS, w, eps, out, out_ts,
                             out_type == QML_TENSOR_T_BF16 ? 1u : 0u) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}
