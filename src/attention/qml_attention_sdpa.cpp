// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// attention/qml_attention_sdpa.cpp — qml_attention_sdpa on the cuDNN frontend graph API (attention/qml_attention_sdpa.h).
// Built with QML_HAVE_CUDNN only; without it qml_attention_sdpa_create refuses every shape and the caller keeps its runner.
//
// The graph is built once with the largest sizes (max_q query rows, max_kv keys) and the padding mask: the actual
// counts are device inputs, so one execution plan (one kernel) serves every pass. A query row's result then depends
// on its own position and the keys before it, not on where the pass was cut.

#include "attention/qml_attention_sdpa.h"

#include <algorithm>
#include <cstdio>
#include <new>

cudaError_t qml_attention_sdpa_q_to_f16(const void * q, const size_t nb[3], void * dst, uint32_t n, uint32_t hq, uint32_t d, cudaStream_t st);
cudaError_t qml_attention_sdpa_o_to_f32(const void * src, float * dst, uint64_t count, cudaStream_t st);
cudaError_t qml_attention_sdpa_set_lens(int32_t * lens, int32_t n, int32_t n_kv, cudaStream_t st);

#ifdef QML_HAVE_CUDNN

#include <cudnn_frontend.h>

#include <memory>
#include <unordered_map>
#include <vector>

namespace fe = cudnn_frontend;

namespace
{
// tensor ids of the graph
enum : int64_t
{
    U_Q = 1,
    U_K,
    U_V,
    U_O,
    U_LQ,
    U_LKV,
    U_SINK
};
}   // namespace

//------------------------------------------------------------
//Type : qml_attention_sdpa — one layer shape's plan and buffers
//------------------------------------------------------------
struct qml_attention_sdpa
{
    qml_attention_sdpa_params_t              p{};
    cudnnHandle_t                     h = nullptr;
    std::shared_ptr<fe::graph::Graph> g;
    void *                            qh = nullptr;     // f16 queries [max_q][hq][d]
    void *                            oh = nullptr;     // f16 output [max_q][hq][d]
    int32_t *                         lens = nullptr;   // device: query rows, keys
    void *                            ws = nullptr;
    int64_t                           ws_bytes = 0;
};

namespace
{
//------------------------------------------------------------
//Func : fail
//  in: what; e — cuDNN frontend result
// out: true when e is an error (logged to stderr once per call site's message)
//------------------------------------------------------------
bool fail(const char * what, fe::error_t e)
{
    if (e.is_good())
        return false;
    std::fprintf(stderr, "[qml][nk_sdpa] %s: %s\n", what, e.get_message().c_str());
    return true;
}

//------------------------------------------------------------
//Func : build
//the SDPA graph of the plan's shape and its execution plan
//  in: s — plan with p and h set
// out: true when built
//------------------------------------------------------------
bool build(qml_attention_sdpa * s)
{
    const qml_attention_sdpa_params_t & p = s->p;
    const int64_t B = std::max<uint32_t>(1, p.batch), HQ = p.hq, HKV = p.hkv, D = p.d, MQ = p.max_q, MK = p.max_kv;
    auto g = std::make_shared<fe::graph::Graph>();
    g->set_io_data_type(fe::DataType_t::HALF).set_intermediate_data_type(fe::DataType_t::FLOAT).set_compute_data_type(fe::DataType_t::FLOAT);
    auto Q = g->tensor(fe::graph::Tensor_attributes().set_name("Q").set_uid(U_Q).set_dim({ B, HQ, MQ, D }).set_stride({ MQ * HQ * D, D, HQ * D, 1 }));
    auto K = g->tensor(fe::graph::Tensor_attributes().set_name("K").set_uid(U_K).set_dim({ B, HKV, MK, D }).set_stride({ MK * p.kv_row, p.kv_head, p.kv_row, 1 }));
    auto V = g->tensor(fe::graph::Tensor_attributes().set_name("V").set_uid(U_V).set_dim({ B, HKV, MK, D }).set_stride({ MK * p.kv_row, p.kv_head, p.kv_row, 1 }));
    auto LQ = g->tensor(fe::graph::Tensor_attributes().set_name("LQ").set_uid(U_LQ).set_dim({ B, 1, 1, 1 }).set_stride({ 1, 1, 1, 1 }).set_data_type(fe::DataType_t::INT32));
    auto LKV = g->tensor(fe::graph::Tensor_attributes().set_name("LKV").set_uid(U_LKV).set_dim({ B, 1, 1, 1 }).set_stride({ 1, 1, 1, 1 }).set_data_type(fe::DataType_t::INT32));
    auto opt = fe::graph::SDPA_attributes()
                   .set_name("sdpa")
                   .set_generate_stats(false)
                   .set_attn_scale(p.scale)
                   .set_padding_mask(true)
                   .set_seq_len_q(LQ)
                   .set_seq_len_kv(LKV);
    if (!p.full)                                             // causal, bottom-right aligned; full: no mask but the lengths
        opt.set_diagonal_alignment(fe::DiagonalAlignment_t::BOTTOM_RIGHT).set_diagonal_band_right_bound(0);
    if (p.window && !p.full)
        opt.set_diagonal_band_left_bound(QML_CAST(int, p.window));
    if (p.sinks)
        opt.set_sink_token(g->tensor(fe::graph::Tensor_attributes().set_name("SINK").set_uid(U_SINK).set_dim({ 1, HQ, 1, 1 }).set_stride({ HQ, 1, 1, 1 })
                                         .set_data_type(fe::DataType_t::FLOAT)));
    auto [O, stats] = g->sdpa(Q, K, V, opt);
    (void) stats;
    O->set_output(true).set_uid(U_O).set_dim({ B, HQ, MQ, D }).set_stride({ MQ * HQ * D, D, HQ * D, 1 });
    if (fail("validate", g->validate()) || fail("operation graph", g->build_operation_graph(s->h)) ||
        fail("execution plans", g->create_execution_plans({ fe::HeurMode_t::A })) || fail("support", g->check_support(s->h)) ||
        fail("build", g->build_plans(s->h, fe::BuildPlanPolicy_t::HEURISTICS_CHOICE)) || fail("workspace", g->get_workspace_size(s->ws_bytes)))
        return false;
    s->g = g;
    return true;
}

//------------------------------------------------------------
//Func : causal_hangs
//whether this GPU and cuDNN can run into cuDNN's causal SDPA that never ends. cuDNN 9.21.1's release notes: "causal forward could
//hang ... on Blackwell-architecture GPUs has been fixed". Seen on the Jetson AGX Thor (compute capability 11.0) with cuDNN 9.20,
//Cascade-3, a first prompt of 2,389 tokens: 11 of 20 starts. Not on B200 (10.0), so only 11.0 is refused
//  in: none (the current device)
// out: true when a causal plan must not be made: the caller's own attention takes the rows
//------------------------------------------------------------
bool causal_hangs()
{
    int dev = 0, major = 0;
    return cudnnGetVersion() < 92101 && cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major == 11;
}
}   // namespace

//------------------------------------------------------------
//Func : qml_attention_sdpa_create
//  in: p; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_create(const qml_attention_sdpa_params_t * p, qml_attention_sdpa_t ** out)
{
    if (!p || !out || !p->hq || !p->hkv || p->hq % p->hkv || !(p->d == 64 || p->d == 128 || p->d == 256 || (p->full && p->d % 8 == 0 && p->d <= 256)) || !p->max_q ||
        !p->max_kv || (p->max_kv < p->max_q && !p->full) || p->kv_row < QML_CAST(int64_t, p->d) || p->kv_head < QML_CAST(int64_t, p->d) || (p->full && p->window) ||
        (p->batch > 1 && (!p->full || p->sinks || p->max_kv != p->max_q)))
        return QML_TENSOR_E_ARG;
    *out = nullptr;
    if (!p->full && causal_hangs())
        return QML_TENSOR_E_ARG;
    qml_attention_sdpa * s = new (std::nothrow) qml_attention_sdpa;
    if (!s)
        return QML_TENSOR_E_CUDA;
    s->p = *p;
    const size_t rows = QML_CAST(size_t, p->max_q) * p->hq * p->d * 2;
    if (cudnnCreate(&s->h) != CUDNN_STATUS_SUCCESS)
    {
        delete s;
        return QML_TENSOR_E_ARG;
    }
    if (!build(s))
    {
        qml_attention_sdpa_destroy(s);
        return QML_TENSOR_E_ARG;
    }
    // lens: the query rows of every sequence, then the keys of every sequence (a batch plan's never change: written here)
    const std::vector<int32_t> full_lens(p->batch > 1 ? 2 * QML_CAST(size_t, p->batch) : 0, QML_CAST(int32_t, p->max_q));
    void * lens = nullptr;                                   // cudaMalloc writes a void *
    const bool no_mem = cudaMalloc(&s->qh, rows) != cudaSuccess || cudaMalloc(&s->oh, rows) != cudaSuccess ||
                        cudaMalloc(&lens, std::max<size_t>(8, full_lens.size() * 4)) != cudaSuccess;
    s->lens = QML_CAST(decltype(s->lens), lens);
    if (no_mem ||
        (s->ws_bytes && cudaMalloc(&s->ws, QML_CAST(size_t, s->ws_bytes)) != cudaSuccess) ||
        (!full_lens.empty() && cudaMemcpy(s->lens, full_lens.data(), full_lens.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess))
    {
        qml_attention_sdpa_destroy(s);
        return QML_TENSOR_E_CUDA;
    }
    *out = s;
    return QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill
//  in: s; q, qnb; k, v; sinks; out; n; n_kv; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill(qml_attention_sdpa_t * s, const void * q, const size_t qnb[3], const void * k, const void * v, const float * sinks,
                                    float * out, uint32_t n, uint32_t n_kv, cudaStream_t st)
{
    if (!s || !q || !qnb || !k || !v || !out || !n || n > s->p.max_q || !n_kv || (n_kv < n && !s->p.full) || n_kv > s->p.max_kv || !sinks != !s->p.sinks || s->p.batch > 1)
        return QML_TENSOR_E_ARG;
    const qml_attention_sdpa_params_t & p = s->p;
    if (qml_attention_sdpa_q_to_f16(q, qnb, s->qh, n, p.hq, p.d, st) != cudaSuccess || qml_attention_sdpa_set_lens(s->lens, QML_CAST(int32_t, n), QML_CAST(int32_t, n_kv), st) != cudaSuccess)
        return QML_TENSOR_E_CUDA;
    if (cudnnSetStream(s->h, st) != CUDNN_STATUS_SUCCESS)
        return QML_TENSOR_E_CUDA;
    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void *> pack = {
        { U_Q, s->qh }, { U_K, const_cast<void *>(k) }, { U_V, const_cast<void *>(v) }, { U_O, s->oh }, { U_LQ, s->lens }, { U_LKV, s->lens + 1 }
    };
    if (sinks)
        pack[U_SINK] = const_cast<float *>(sinks);
    if (fail("execute", s->g->execute(s->h, pack, s->ws)))
        return QML_TENSOR_E_CUDA;
    return qml_attention_sdpa_o_to_f32(s->oh, out, QML_CAST(uint64_t, n) * p.hq * p.d, st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : prefill_hs
//packed f16 queries and output, with the sinks of a plan made with them (NULL for one without)
//  in: s; q, k, v; sinks; out; n; n_kv; st
// out: status
//------------------------------------------------------------
static qml_tensor_status_t prefill_hs(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, const float * sinks, void * out, uint32_t n,
                                  uint32_t n_kv, cudaStream_t st)
{
    if (!s || !q || !k || !v || !out || !n || n > s->p.max_q || !n_kv || (n_kv < n && !s->p.full) || n_kv > s->p.max_kv || !sinks != !s->p.sinks)
        return QML_TENSOR_E_ARG;
    const uint32_t B = std::max<uint32_t>(1, s->p.batch);
    if (B > 1 && (n != s->p.max_q || n_kv != s->p.max_kv))
        return QML_TENSOR_E_ARG;
    if ((B == 1 && qml_attention_sdpa_set_lens(s->lens, QML_CAST(int32_t, n), QML_CAST(int32_t, n_kv), st) != cudaSuccess) || cudnnSetStream(s->h, st) != CUDNN_STATUS_SUCCESS)
        return QML_TENSOR_E_CUDA;
    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void *> pack = {
        { U_Q, const_cast<void *>(q) }, { U_K, const_cast<void *>(k) }, { U_V, const_cast<void *>(v) }, { U_O, out }, { U_LQ, s->lens }, { U_LKV, s->lens + B }
    };
    if (sinks)
        pack[U_SINK] = const_cast<float *>(sinks);
    return fail("execute", s->g->execute(s->h, pack, s->ws)) ? QML_TENSOR_E_CUDA : QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_h
//  in: s; q, k, v, out; n; n_kv; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill_h(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, void * out, uint32_t n, uint32_t n_kv,
                                      cudaStream_t st)
{
    if (!s || s->p.sinks)
        return QML_TENSOR_E_ARG;
    return prefill_hs(s, q, k, v, nullptr, out, n, n_kv, st);
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_hf
//  in: s; q, k, v; out; n; n_kv; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill_hf(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, float * out, uint32_t n, uint32_t n_kv,
                                       cudaStream_t st)
{
    return qml_attention_sdpa_prefill_hfs(s, q, k, v, nullptr, out, n, n_kv, st);
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_hfs
//  in: s; q, k, v; sinks; out; n; n_kv; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill_hfs(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, const float * sinks, float * out,
                                        uint32_t n, uint32_t n_kv, cudaStream_t st)
{
    if (!out)
        return QML_TENSOR_E_ARG;
    if (s && s->p.batch > 1)
        return QML_TENSOR_E_ARG;
    const qml_tensor_status_t r = prefill_hs(s, q, k, v, sinks, s ? s->oh : nullptr, n, n_kv, st);
    if (r != QML_TENSOR_OK)
        return r;
    return qml_attention_sdpa_o_to_f32(s->oh, out, QML_CAST(uint64_t, n) * s->p.hq * s->p.d, st) == cudaSuccess ? QML_TENSOR_OK : QML_TENSOR_E_CUDA;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_destroy
//  in: s
// out: none
//------------------------------------------------------------
void qml_attention_sdpa_destroy(qml_attention_sdpa_t * s)
{
    if (!s)
        return;
    cudaFree(s->qh);
    cudaFree(s->oh);
    cudaFree(s->lens);
    cudaFree(s->ws);
    s->g.reset();
    if (s->h)
        cudnnDestroy(s->h);
    delete s;
}

#else   // no cuDNN in this build

//------------------------------------------------------------
//Type : qml_attention_sdpa — not built
//------------------------------------------------------------
struct qml_attention_sdpa
{
    int unused;
};

//------------------------------------------------------------
//Func : qml_attention_sdpa_create
//  in: p; out (out) — NULL
// out: QML_TENSOR_E_ARG (built without cuDNN)
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_create(const qml_attention_sdpa_params_t * p, qml_attention_sdpa_t ** out)
{
    (void) p;
    if (out)
        *out = nullptr;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill
//  in: as above
// out: QML_TENSOR_E_ARG
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill(qml_attention_sdpa_t * s, const void * q, const size_t qnb[3], const void * k, const void * v, const float * sinks,
                                    float * out, uint32_t n, uint32_t n_kv, cudaStream_t st)
{
    (void) s, (void) q, (void) qnb, (void) k, (void) v, (void) sinks, (void) out, (void) n, (void) n_kv, (void) st;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_h
//  in: as above
// out: QML_TENSOR_E_ARG
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill_h(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, void * out, uint32_t n, uint32_t n_kv,
                                      cudaStream_t st)
{
    (void) s, (void) q, (void) k, (void) v, (void) out, (void) n, (void) n_kv, (void) st;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_hf
//  in: as above
// out: QML_TENSOR_E_ARG
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill_hf(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, float * out, uint32_t n, uint32_t n_kv,
                                       cudaStream_t st)
{
    (void) s, (void) q, (void) k, (void) v, (void) out, (void) n, (void) n_kv, (void) st;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_prefill_hfs
//  in: as above
// out: QML_TENSOR_E_ARG
//------------------------------------------------------------
qml_tensor_status_t qml_attention_sdpa_prefill_hfs(qml_attention_sdpa_t * s, const void * q, const void * k, const void * v, const float * sinks, float * out,
                                        uint32_t n, uint32_t n_kv, cudaStream_t st)
{
    (void) s, (void) q, (void) k, (void) v, (void) sinks, (void) out, (void) n, (void) n_kv, (void) st;
    return QML_TENSOR_E_ARG;
}

//------------------------------------------------------------
//Func : qml_attention_sdpa_destroy
//  in: s
// out: none
//------------------------------------------------------------
void qml_attention_sdpa_destroy(qml_attention_sdpa_t * s)
{
    (void) s;
}

#endif
