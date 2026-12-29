// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor_dense.cu — weight matmuls of a prefill pass (tensor/qml_tensor.h, qml_tensor_dense_matmul):
// out[t][:] = W x[t] for a weight in a GGUF block format. The weight is converted to bf16 for the call
// (qml_tensor_dequant_bf16; a layer's attention projections are a few tens of MB, so the conversion is small next to the
// product), the rows to bf16, and one GEMM with a fixed algorithm per weight shape (qml_tensor_gemm_plan_create) writes the
// f32 output: a row's result depends only on that row. ggml's runner for these is the 8-bit MMQ (about 5% of B200's
// bf16 rate on Qwen3-30B-A3B's projections).

#include "qml/qml_platform.h"
#include "tensor/qml_tensor.h"
#include "tensor/qml_tensor_launch.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <map>
#include <tuple>
#include <new>

//------------------------------------------------------------
//Type : qml_tensor_dense — plans per weight shape and the call buffers (grown on use)
//------------------------------------------------------------
struct qml_tensor_dense
{
    uint32_t                                             max_tokens = 0;
    bool                                                 by_rows = false;   // qml_tensor_dense_by_rows
    bool                                                 one_plan = false;  // qml_tensor_dense_one_plan
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, int>, qml_tensor_gemm_plan_t *> plans;   // (n, k, rows range, bf16 results)
    void *                                               x = nullptr, * wb = nullptr;
    size_t                                               x_bytes = 0, wb_bytes = 0;
    void *                                               ws = nullptr;      // the plans' one cuBLASLt workspace (k_ws_bytes): calls in
};                                                                          //   stream order, as x and wb

namespace
{
// the plans' workspace: the 32 MiB each plan held before (the same algorithms; RTX 4090 Qwen3.5-35B-A3B Q8_0 with --expert-host:
// 24 plans after passes of 75 to 4,035 rows, 768 MiB)
constexpr size_t k_ws_bytes = 32u << 20;

//------------------------------------------------------------
//Func : rows_bf16_k
//x[t][:] = bf16(in row t), eight values per thread
//  in: in, nb1 — f32 rows nb1 bytes apart; rows, k (multiple of 8); x
// out: x
//------------------------------------------------------------
__global__ void rows_bf16_k(const char * in, size_t nb1, uint32_t rows, uint32_t k, __nv_bfloat16 * x)
{
    qml_tensor_griddep_wait();
    const uint32_t k8 = k / 8, groups = rows * k8;
    for (uint32_t g = blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += gridDim.x * blockDim.x)
    {
        const uint32_t r = g / k8, c = (g - r * k8) * 8;
        const float * src = QML_PTR_CAST(const float *, in + QML_CAST(size_t, r) * nb1) + c;
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            o[i] = __float2bfloat16_rn(src[i]);
        *QML_PTR_CAST(uint4 *, x + QML_CAST(size_t, r) * k + c) = *QML_PTR_CAST(const uint4 *, o);
    }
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
}   // namespace

//------------------------------------------------------------
//Func : qml_tensor_dense_create
//  in: max_tokens — largest pass; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dense_create(uint32_t max_tokens, qml_tensor_dense_t ** out)
{
    if (!out || !max_tokens)
        return QML_TENSOR_E_ARG;
    qml_tensor_dense * d = new (std::nothrow) qml_tensor_dense;
    if (!d)
        return QML_TENSOR_E_SPACE;
    d->max_tokens = max_tokens;
    *out = d;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_tensor_dense_matmul
//  in: d; c; st
// out: status (QML_TENSOR_E_ARG: type not converted, sizes refused, no algorithm for the shape; QML_TENSOR_E_SPACE: a plan or
//      buffer did not fit in GPU memory, the CUDA error cleared, nothing written)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dense_matmul(qml_tensor_dense_t * d, const qml_tensor_dense_call_t * c, cudaStream_t st)
{
    // bf16 rows (in_type) go to the GEMM as they are: packed, as the GEMM reads its rows
    const bool in_bf = c && c->in_type == QML_TENSOR_T_BF16;
    // bf16 results (out_type): a plan whose GEMM rounds its fp32 sums to bf16
    const bool out_bf = c && c->out_type == QML_TENSOR_T_BF16;
    const size_t ob = out_bf ? 2 : 4;
    if (!d || !c || !c->w || !c->in || !c->out || !c->n || !c->k || c->k % 8 || !c->n_tokens || c->n_tokens > d->max_tokens ||
        c->out_nb1 % ob || c->out_nb1 / ob < c->n || (!out_bf && c->out_type != QML_TENSOR_T_F32) || (out_bf && c->op != QML_TENSOR_MV_STORE) ||
        !qml_tensor_dequant_experts_block(c->w_type, nullptr, nullptr) ||
        (in_bf ? c->in_nb1 < QML_CAST(size_t, c->k) * 2 || c->in_nb1 % 16 : c->in_type != QML_TENSOR_T_F32) || c->op > QML_TENSOR_MV_ADD)
        return QML_TENSOR_E_ARG;
    // the plan of the pass's rows range: powers of two from 256 up to max_tokens (an algorithm chosen for 1,024 rows ran 257
    // rows at 1.4 times the 256-row time: H200, Qwen3.5-27B)
    uint32_t m = d->one_plan ? d->max_tokens : 256;
    while (m < c->n_tokens && m < d->max_tokens)
        m *= 2;
    m = std::min(m, d->max_tokens);
    const auto key = std::make_tuple(c->n, c->k, m, out_bf ? 1 : 0);
    auto it = d->plans.find(key);
    if (it == d->plans.end())
    {
        qml_tensor_gemm_plan_t * p = nullptr;
        size_t have = d->ws ? k_ws_bytes : 0;
        if (!grow(d->ws, have, k_ws_bytes))
            return QML_TENSOR_E_SPACE;
        const qml_tensor_status_t r = qml_tensor_gemm_plan_create_ws(c->n, c->k, m, out_bf ? QML_TENSOR_T_BF16 : QML_TENSOR_T_F32, d->ws, k_ws_bytes, &p);
        if (r == QML_TENSOR_E_SPACE)
            return r;                                         // not kept: the next call tries again
        if (r != QML_TENSOR_OK)
            p = nullptr;
        if (p && d->by_rows)
            qml_tensor_gemm_plan_by_rows(p);
        it = d->plans.emplace(key, p).first;
    }
    if (!it->second)
        return QML_TENSOR_E_ARG;
    // a bf16 weight with packed rows is the GEMM's operand as it is: converting it copied the whole weight every call (H200,
    // Llama-3.1-8B BF16: 16 GB per pass, about 40 ms of a 130-token prompt's 44 ms of prefill)
    const bool as_is = c->w_type == QML_TENSOR_T_BF16 && c->w_nb1 == QML_CAST(size_t, c->k) * 2 && QML_PTR_CAST(uintptr_t, c->w) % 16 == 0;
    if ((!in_bf && !grow(d->x, d->x_bytes, QML_CAST(size_t, c->n_tokens) * c->k * 2)) || (!as_is && !grow(d->wb, d->wb_bytes, QML_CAST(size_t, c->n) * c->k * 2)))
        return QML_TENSOR_E_SPACE;
    if (!in_bf)
    {
        const uint64_t groups = QML_CAST(uint64_t, c->n_tokens) * c->k / 8;
        if (qml_tensor_launch(rows_bf16_k, dim3(QML_CAST(unsigned, groups / 256 + 1 < 65536 ? groups / 256 + 1 : 65536)), dim3(256), 0, st, QML_PTR_CAST(const char *, c->in),
                              c->in_nb1, c->n_tokens, c->k, QML_PTR_CAST(__nv_bfloat16 *, d->x)) != cudaSuccess)
            return QML_TENSOR_E_CUDA;
    }
    qml_tensor_status_t r = as_is ? QML_TENSOR_OK : qml_tensor_dequant_bf16(c->w_type, c->w, c->w_nb1, c->n, c->k, d->wb, st);
    if (r == QML_TENSOR_OK)
        r = c->op == QML_TENSOR_MV_ADD
                ? qml_tensor_gemm_run_add(it->second, in_bf ? c->in : d->x, in_bf ? c->in_nb1 / 2 : c->k, as_is ? c->w : d->wb, c->out, c->out_nb1 / 4, c->n_tokens, st)
                : qml_tensor_gemm_run(it->second, in_bf ? c->in : d->x, in_bf ? c->in_nb1 / 2 : c->k, as_is ? c->w : d->wb, c->out, c->out_nb1 / ob, c->n_tokens, st);
    return r;
}

//------------------------------------------------------------
//Func : qml_tensor_dense_by_rows
//  in: d
// out: none (plans made before keep their way; the callers set it right after qml_tensor_dense_create)
//------------------------------------------------------------
void qml_tensor_dense_by_rows(qml_tensor_dense_t * d)
{
    if (d)
        d->by_rows = true;
}

//------------------------------------------------------------
//Func : qml_tensor_dense_one_plan
//  in: d
// out: none (set right after qml_tensor_dense_create)
//------------------------------------------------------------
void qml_tensor_dense_one_plan(qml_tensor_dense_t * d)
{
    if (d)
        d->one_plan = true;
}

//------------------------------------------------------------
//Func : qml_tensor_dense_destroy
//  in: d — or NULL
// out: none
//------------------------------------------------------------
void qml_tensor_dense_destroy(qml_tensor_dense_t * d)
{
    if (!d)
        return;
    for (auto & p : d->plans)
        qml_tensor_gemm_plan_destroy(p.second);
    cudaFree(d->x);
    cudaFree(d->wb);
    cudaFree(d->ws);
    delete d;
}
