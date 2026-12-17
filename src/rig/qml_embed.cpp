// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_embed.cpp — BERT-family encoder for text embeddings (see qml_embed.h)

#include "rig/qml_embed.h"
#include "model/qml_model_load.h"
#include "model/gguf/qml_gguf_model.h"
#include "model/tokenizer/qml_ugm.h"
#include "common/qml_common.h"
#include "attention/qml_attention.h"
#include "common/qml_env.h"

#include "model/gguf/qml_gguf_file.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <map>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : load_ctx_t — destination resolver state of the loader
//------------------------------------------------------------
struct load_ctx_t
{
    std::vector<void *> * dst;                  // per model tensor: its device address
    int                   device;
};

//------------------------------------------------------------
//Func : load_dst
//loader callback: device address of a tensor's weight
//  in: user — load_ctx_t; tensor_idx — model tensor; out_device (out) — CUDA device
// out: destination address
//------------------------------------------------------------
void * load_dst(void * user, uint32_t tensor_idx, int * out_device)
{
    load_ctx_t * c = QML_PTR_CAST(load_ctx_t *, user);
    *out_device = c->device;
    return (*c->dst)[tensor_idx];
}
} // namespace

//------------------------------------------------------------
//Type : qml_embedder — encoder state
//------------------------------------------------------------
struct qml_embedder
{
    qml_model_base_t *                    m = nullptr;
    qml_backend_t *                       be = nullptr;
    qml_ugm_t *                           tok = nullptr;
    uint32_t                              n_layer = 0;
    const char *                          why = nullptr;   // encoder_open: why it failed
    uint32_t                              D = 0, H = 0, n_pos = 0;
    float                                 eps = 1e-5f;
    // the encoder on the qml kernels (encoder_open): the weights in one device arena, a handle per weight, f16 GEMM plans
    // with one fixed algorithm, the kernels of tensor/qml_tensor_encoder.cu and attention
    struct encoder_t
    {
        struct w_t                               // a weight: QML_TENSOR_T_* type, device address, row stride, shape
        {
            int          type = -1;
            const void * data = nullptr;
            uint64_t     nb1 = 0;
            uint32_t     ne0 = 0, ne1 = 0;
        };
        struct layer_t
        {
            w_t wq, bq, wk, bk, wv, bv, wo, bo, ln1_w, ln1_b, up, up_b, down, down_b, ln2_w, ln2_b;
        };
        w_t                   tok, pos, tty, ln0_w, ln0_b;
        std::vector<layer_t>  L;
        void *                arena = nullptr;   // encoder_open: the weights
        cudaStream_t          st = nullptr;
        qml_tensor_gemm_plan_t *  p_dd = nullptr, * p_fd = nullptr, * p_df = nullptr;   // [D x D], [F x D], [D x F]
        uint32_t              F = 0;
        float *               x = nullptr, * t = nullptr, * e0 = nullptr, * e1 = nullptr, * type_row = nullptr;
        void *                xh = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * a = nullptr, * fh = nullptr;
        int32_t *             ids = nullptr;   // device: ids, pos, seg0, seg1 of a pack, QML_EMBED_MAX_TOKENS each
    } encoder;
    std::mutex                            mu;
    // batching of concurrent calls (qml_embedder_set_batch): the first caller waits batch_wait_us,
    // then runs every queued question in one packed forward
    struct job_t
    {
        std::vector<int32_t> ids;
        float *              out = nullptr;
        qml_status_t         r = QML_OK;
        bool                 done = false;
    };
    std::mutex                            qmu;
    std::condition_variable               qcv;
    std::vector<job_t *>                  queue;
    bool                                  leader = false;
    uint32_t                              batch_wait_us = 0;
    uint32_t                              batch_max = 16;
    uint64_t                              n_batches = 0, n_batched = 0;
};

namespace
{
void encoder_free(qml_embedder * e);
bool encoder_open(qml_embedder * e);

} // namespace

//------------------------------------------------------------
//Func : qml_embedder_create
//  in: path — encoder GGUF; be — backend; out (out) — embedder
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_embedder_create(const char * path, qml_backend_t * be, qml_embedder_t ** out)
{
    *out = nullptr;
    if (!be)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "embedder needs a backend");
    qml_model_params_t mp;
    memset(&mp, 0, sizeof mp);
    qml_embedder * e = new qml_embedder;
    e->be = be;
    qml_status_t st = qml_model_open(path, &mp, &e->m);
    if (st != QML_OK)
    {
        delete e;
        return st;
    }
    const qml_gguf_model_t * gm = qml_gguf_cast(e->m);
    if (!gm)                                          // an HF directory: the encoder reads the keys of a GGUF file
    {
        qml_model_close(e->m);
        delete e;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED), "%s: the embedding model is a GGUF file", path);
    }
    const qml_gguf_t * g = gm->gguf;
    const int64_t ka = qml_gguf_find_key(g, "general.architecture");
    const std::string arch = ka >= 0 ? qml_gguf_get_val_str(g, ka) : "";
    auto u32 = [&](const std::string & k, uint32_t def) {
        const int64_t i = qml_gguf_find_key(g, k.c_str());
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : def;
    };
    if (arch != "bert")
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED), "encoder architecture '%s' (bert only)",
                           arch.c_str());
    if (st == QML_OK)
    {
        const int64_t kc = qml_gguf_find_key(g, "bert.attention.causal");
        if (kc >= 0 && qml_gguf_get_val_bool(g, kc))
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED), "causal encoder");
        const int64_t ke = qml_gguf_find_key(g, "bert.attention.layer_norm_epsilon");
        if (ke >= 0)
            e->eps = qml_gguf_get_val_f32(g, ke);
        e->D = u32("bert.embedding_length", 0);
        e->H = u32("bert.attention.head_count", 0);
        e->n_layer = u32("bert.block_count", 0);
        if (!e->D || !e->H || e->D % e->H || !e->n_layer)
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "encoder hyperparameters");
    }
    if (st == QML_OK)
        st = qml_ugm_create(g, &e->tok);
    if (st == QML_OK && be->kind != QML_BACKEND_CUDA)
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED), "encoder needs a CUDA backend");
    if (st == QML_OK && !encoder_open(e))
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED), "encoder: %s", e->why);
    if (st != QML_OK)
    {
        qml_embedder_destroy(e);
        return st;
    }
    *out = e;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_embedder_destroy
//  in: e — embedder (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_embedder_destroy(qml_embedder_t * e)
{
    if (!e)
        return;
    encoder_free(e);
    qml_ugm_destroy(e->tok);
    qml_model_close(e->m);
    delete e;
}

//------------------------------------------------------------
//Func : qml_embedder_dim
//  in: e — embedder
// out: dimension
//------------------------------------------------------------
uint32_t qml_embedder_dim(const qml_embedder_t * e)
{
    return e->D;
}

//------------------------------------------------------------
//Func : qml_embedder_tokenize
//  in: e — embedder; text, len; out (out), max_out
// out: token count (cut at QML_EMBED_MAX_TOKENS, the last one stays </s>), or a negative status
//------------------------------------------------------------
int32_t qml_embedder_tokenize(const qml_embedder_t * e, const char * text, size_t len, int32_t * out, int32_t max_out)
{
    const int32_t cap = QML_CAST(int32_t, std::min<uint32_t>(QML_EMBED_MAX_TOKENS, e->n_pos));
    // only the first cap tokens are kept: a long text is tokenized up to a prefix far past them (24 bytes a token, at a UTF-8
    // boundary), not whole (a 32K-token prompt took two whole unigram passes, most of its 0.45 s index on B200); a text
    // shorter than the prefix gives the same ids as before
    size_t use = len;
    const size_t lim = QML_CAST(size_t, cap) * 24;
    if (use > lim)
    {
        use = lim;
        while (use > 0 && (QML_CAST(unsigned char, text[use]) & 0xC0) == 0x80)
            use--;
    }
    std::vector<int32_t> ids(use + 8);
    int32_t n = qml_ugm_tokenize(e->tok, text, use, 1, ids.data(), QML_CAST(int32_t, ids.size()));
    if (n > QML_CAST(int32_t, ids.size()))
    {
        ids.resize(QML_CAST(size_t, n));
        n = qml_ugm_tokenize(e->tok, text, use, 1, ids.data(), n);
    }
    if (n < 0)
        return n;
    if (n > cap)
    {
        ids[QML_CAST(size_t, cap) - 1] = ids[QML_CAST(size_t, n) - 1];          // keep </s>
        n = cap;
    }
    for (int32_t i = 0; i < n && i < max_out; i++)
        out[i] = ids[QML_CAST(size_t, i)];
    return n;
}

namespace
{
//------------------------------------------------------------
//Func : l2_out
//CLS rows L2-normalized into the callers' buffers
//  in: e — embedder; all — B x D floats; outs — D floats each (out)
// out: none
//------------------------------------------------------------
void l2_out(const qml_embedder * e, const std::vector<float> & all, const std::vector<float *> & outs)
{
    const int64_t D = e->D;
    for (size_t b = 0; b < outs.size(); b++)
    {
        const float * v = all.data() + b * QML_CAST(size_t, D);
        double ss = 0;
        for (int64_t i = 0; i < D; i++)
            ss += QML_CAST(double, v[i]) * QML_CAST(double, v[i]);
        const float inv = ss > 0 ? QML_CAST(float, 1.0 / sqrt(ss)) : 0.0f;
        for (int64_t i = 0; i < D; i++)
            outs[b][i] = v[i] * inv;
    }
}

//------------------------------------------------------------
//Func : encoder_free
//  in: e — embedder
// out: none
//------------------------------------------------------------
void encoder_free(qml_embedder * e)
{
    qml_embedder::encoder_t & o = e->encoder;
    qml_tensor_gemm_plan_destroy(o.p_dd);
    qml_tensor_gemm_plan_destroy(o.p_fd);
    qml_tensor_gemm_plan_destroy(o.p_df);
    for (void * p : { QML_PTR_CAST(void *, o.x), QML_PTR_CAST(void *, o.t), QML_PTR_CAST(void *, o.e0), QML_PTR_CAST(void *, o.e1), QML_PTR_CAST(void *, o.type_row), o.xh, o.q, o.k, o.v, o.a, o.fh,
                      QML_PTR_CAST(void *, o.ids), o.arena })
        if (p)
            cudaFree(p);
    if (o.st)
        cudaStreamDestroy(o.st);
    o = qml_embedder::encoder_t();
}

//------------------------------------------------------------
//Func : encoder_setup
//checks the bound weights have the qml encoder's form (f16 matrices, fp32 norms and biases, heads of 64, f16 or fp32
//embedding tables) and makes its stream, plans and buffers
//  in: e — embedder (own.tok .. own.L bound, CUDA backend)
// out: NULL, or why it is off (encoder_free then undoes it)
//------------------------------------------------------------
const char * encoder_setup(qml_embedder * e)
{
    qml_embedder::encoder_t & o = e->encoder;
    using w_t = qml_embedder::encoder_t::w_t;
    auto f16 = [](const w_t & w) { return w.data && w.type == QML_TENSOR_T_F16; };
    auto f32 = [](const w_t & w) { return w.data && w.type == QML_TENSOR_T_F32; };
    auto table = [](const w_t & w) { return w.data && (w.type == QML_TENSOR_T_F16 || w.type == QML_TENSOR_T_F32); };
    const uint32_t D = e->D, F = o.L.empty() ? 0 : o.L[0].up.ne1;
    if (e->D / e->H != 64)
        return "heads are not 64 wide";
    if (!table(o.tok) || !table(o.pos) || (o.tty.data && !table(o.tty)) || !f32(o.ln0_w) || !f32(o.ln0_b))
        return "embedding table or norm type";
    for (const auto & y : o.L)
    {
        if (!f16(y.wq) || !f16(y.wk) || !f16(y.wv) || !f16(y.wo) || !f16(y.up) || !f16(y.down) || y.up.ne1 != F)
            return "a matrix is not f16";
        if (!f32(y.bq) || !f32(y.bk) || !f32(y.bv) || !f32(y.bo) || !f32(y.up_b) || !f32(y.down_b) || !f32(y.ln1_w) ||
            !f32(y.ln1_b) || !f32(y.ln2_w) || !f32(y.ln2_b))
            return "a bias or norm is not fp32";
    }
    const size_t MT = QML_EMBED_MAX_TOKENS;
    bool ok = cudaSetDevice(QML_CAST(int, e->be->device_index)) == cudaSuccess && cudaStreamCreateWithFlags(&o.st, cudaStreamNonBlocking) == cudaSuccess;
    ok = ok && qml_tensor_gemm_plan_create_f16(D, D, MT, 0, &o.p_dd) == QML_TENSOR_OK && qml_tensor_gemm_plan_create_f16(F, D, MT, 0, &o.p_fd) == QML_TENSOR_OK &&
         qml_tensor_gemm_plan_create_f16(D, F, MT, 0, &o.p_df) == QML_TENSOR_OK;
    ok = ok && cudaMalloc(&o.x, MT * D * 4) == cudaSuccess && cudaMalloc(&o.t, MT * F * 4) == cudaSuccess &&
         cudaMalloc(&o.e0, MT * D * 4) == cudaSuccess && cudaMalloc(&o.e1, MT * D * 4) == cudaSuccess && cudaMalloc(&o.type_row, D * 4) == cudaSuccess &&
         cudaMalloc(&o.xh, MT * D * 2) == cudaSuccess && cudaMalloc(&o.q, MT * D * 2) == cudaSuccess && cudaMalloc(&o.k, MT * D * 2) == cudaSuccess &&
         cudaMalloc(&o.v, MT * D * 2) == cudaSuccess && cudaMalloc(&o.a, MT * D * 2) == cudaSuccess && cudaMalloc(&o.fh, MT * F * 2) == cudaSuccess &&
         cudaMalloc(&o.ids, MT * 4 * 4) == cudaSuccess;
    if (ok)
    {
        // segment 0's row of the type table as fp32 (zeros without the table)
        std::vector<float> row(D, 0.0f);
        if (o.tty.data)
        {
            if (o.tty.type == QML_TENSOR_T_F32)
                ok = cudaMemcpy(row.data(), o.tty.data, D * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            else
            {
                std::vector<__half> h(D);
                ok = cudaMemcpy(h.data(), o.tty.data, D * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
                for (uint32_t i = 0; i < D; i++)
                    row[i] = __half2float(h[i]);
            }
        }
        ok = ok && cudaMemcpy(o.type_row, row.data(), D * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    o.F = F;
    return ok ? nullptr : "CUDA setup failed";
}

//------------------------------------------------------------
//Func : encoder_open
//the qml encoder alone: the weights in one device arena (256-byte aligned, the loader writes there), a handle
//per GGUF name. Any failure undoes it (e->why says why)
//  in: e — embedder (model open, D, H, L sized, CUDA backend)
// out: true when open
//------------------------------------------------------------
bool encoder_open(qml_embedder * e)
{
    const qml_model_base_t * m = e->m;
    qml_embedder::encoder_t & o = e->encoder;
    using w_t = qml_embedder::encoder_t::w_t;
    std::map<std::string, w_t> by;
    std::vector<void *> dst(m->n_tensors);
    std::vector<uint64_t> off(m->n_tensors);
    uint64_t total = 0;
    const char * why = nullptr;
    for (uint32_t i = 0; i < m->n_tensors && !why; i++)
    {
        const qml_tensor_desc_t & d = m->tensors[i];
        const int gt = qml_gguf_dtype_to_ggml(QML_CAST(qml_dtype_t, d.dtype));
        uint64_t ne[4] = { 1, 1, 1, 1 };
        for (int k = 0; k < d.n_dims && k < 4; k++)
            ne[k] = QML_CAST(uint64_t, d.ne[k]);
        const uint64_t rows = ne[1] * ne[2] * ne[3];
        if (gt < 0 || !rows || d.n_bytes % rows || ne[0] > UINT32_MAX || ne[1] > UINT32_MAX)
            why = "a tensor's type or shape";
        off[i] = total;
        total += (d.n_bytes + 255) / 256 * 256;
    }
    if (!why && cudaMalloc(&o.arena, std::max<uint64_t>(total, 256)) != cudaSuccess)
    {
        cudaGetLastError();
        o.arena = nullptr;
        why = "weight arena";
    }
    for (uint32_t i = 0; i < m->n_tensors && !why; i++)
    {
        const qml_tensor_desc_t & d = m->tensors[i];
        w_t w;
        w.type = qml_gguf_dtype_to_ggml(QML_CAST(qml_dtype_t, d.dtype)), w.data = dst[i] = QML_PTR_CAST(char *, o.arena) + off[i];
        w.ne0 = QML_CAST(uint32_t, d.ne[0]), w.ne1 = d.n_dims > 1 ? QML_CAST(uint32_t, d.ne[1]) : 1u;
        w.nb1 = d.n_bytes / (QML_CAST(uint64_t, w.ne1) * QML_CAST(size_t, d.n_dims > 2 ? d.ne[2] : 1) * QML_CAST(size_t, d.n_dims > 3 ? d.ne[3] : 1));
        by[d.name] = w;
    }
    auto get = [&](const std::string & n) { auto it = by.find(n); return it == by.end() ? w_t{} : it->second; };
    o.tok = get("token_embd.weight"), o.pos = get("position_embd.weight"), o.tty = get("token_types.weight");
    o.ln0_w = get("token_embd_norm.weight"), o.ln0_b = get("token_embd_norm.bias");
    if (!why && (!o.tok.data || !o.pos.data || !o.ln0_w.data || !o.ln0_b.data))
        why = "encoder embeddings missing";
    o.L.resize(e->n_layer);
    for (uint32_t l = 0; l < o.L.size() && !why; l++)
    {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & y = o.L[l];
        y.wq = get(p + "attn_q.weight"), y.bq = get(p + "attn_q.bias"), y.wk = get(p + "attn_k.weight"), y.bk = get(p + "attn_k.bias");
        y.wv = get(p + "attn_v.weight"), y.bv = get(p + "attn_v.bias"), y.wo = get(p + "attn_output.weight"), y.bo = get(p + "attn_output.bias");
        y.ln1_w = get(p + "attn_output_norm.weight"), y.ln1_b = get(p + "attn_output_norm.bias");
        y.up = get(p + "ffn_up.weight"), y.up_b = get(p + "ffn_up.bias"), y.down = get(p + "ffn_down.weight"), y.down_b = get(p + "ffn_down.bias");
        y.ln2_w = get(p + "layer_output_norm.weight"), y.ln2_b = get(p + "layer_output_norm.bias");
    }
    e->n_pos = o.pos.ne1;
    if (!why)
    {
        qml_load_plan_t plan;
        qml_status_t st = qml_load_plan_build(m, nullptr, &plan);
        if (st == QML_OK)
        {
            load_ctx_t lc = { &dst, QML_CAST(int, e->be->device_index) };
            qml_loader_t * ld = nullptr;
            st = qml_loader_start(e->m, &plan, load_dst, &lc, nullptr, &ld);
            if (st == QML_OK)
                st = qml_loader_wait(ld, -1);
            qml_loader_destroy(ld);
            qml_load_plan_free(&plan);
        }
        if (st != QML_OK)
            why = "weight load";
    }
    if (!why)
        why = encoder_setup(e);
    if (why)
    {
        encoder_free(e);
        e->why = why;
        return false;
    }
    qml_log(QML_LOG_INFO, "embed", "RIG embedding encoder on the qml kernels: weights in one device arena (%.2f GB, %u "
            "tensors), %zu layers, D %u, F %u", QML_CAST(double, total) / 1e9, m->n_tensors, o.L.size(), e->D, o.F);
    return true;
}

//------------------------------------------------------------
//Func : run_encoder
//one forward of packed sequences on the qml kernels: each row attends to its own sequence, every GEMM uses its
//plan's fixed algorithm and every norm reduces one row, so a sequence's CLS row does not depend on what is packed with it
//  in: e — embedder (mu held, own on); seqs; outs — D floats each
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t run_encoder(qml_embedder * e, const std::vector<const std::vector<int32_t> *> & seqs, const std::vector<float *> & outs)
{
    qml_embedder::encoder_t & o = e->encoder;
    const uint32_t D = e->D, H = e->H, F = o.F;
    std::vector<int32_t> h;                       // ids, pos, seg0, seg1 (T each)
    std::vector<int32_t> starts;
    uint32_t T = 0;
    for (const auto * s : seqs)
        T += QML_CAST(uint32_t, s->size());
    if (!T || T > QML_EMBED_MAX_TOKENS)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "encoder pack of %u rows", T);
    h.resize(QML_CAST(size_t, T) * 4);
    uint32_t r = 0;
    for (const auto * s : seqs)
    {
        starts.push_back(QML_CAST(int32_t, r));
        const int32_t s0 = QML_CAST(int32_t, r), s1 = QML_CAST(int32_t, r + s->size());
        for (size_t i = 0; i < s->size(); i++, r++)
        {
            h[r] = (*s)[i];
            h[T + r] = QML_CAST(int32_t, i);
            h[2 * T + r] = s0;
            h[3 * T + r] = s1;
        }
    }
    cudaStream_t st = o.st;
    bool ok = cudaSetDevice(QML_CAST(int, e->be->device_index)) == cudaSuccess &&
              cudaMemcpyAsync(o.ids, h.data(), h.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    // embeddings: token row + position row + segment 0's row, LayerNorm
    qml_tensor_embed_t em{};
    em.table_type = o.tok.type, em.table = o.tok.data, em.nb1 = o.tok.nb1;
    em.n_vocab = o.tok.ne1, em.E = D, em.n = T, em.ids = o.ids, em.scale = 1.0f, em.out = o.e0;
    ok = ok && qml_tensor_embed_rows(&em, st) == QML_TENSOR_OK;
    em.table_type = o.pos.type, em.table = o.pos.data, em.nb1 = o.pos.nb1;
    em.n_vocab = o.pos.ne1, em.ids = o.ids + T, em.out = o.e1;
    ok = ok && qml_tensor_embed_rows(&em, st) == QML_TENSOR_OK;
    ok = ok && qml_tensor_add_layernorm(o.e0, nullptr, o.e1, o.type_row, T, D, QML_PTR_CAST(const float *, o.ln0_w.data), QML_PTR_CAST(const float *, o.ln0_b.data),
                                    e->eps, o.x, o.xh, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = o.q, at.k = o.k, at.v = o.v, at.ld = D, at.T = T, at.H = H, at.dh = 64, at.seg0 = o.ids + 2 * T, at.seg1 = o.ids + 3 * T;
    at.scale = 1.0f / sqrtf(64.0f), at.out = o.a;
    auto proj = [&](const qml_tensor_gemm_plan_t * p, const void * in, const qml_embedder::encoder_t::w_t & w, uint64_t k, uint64_t n) {
        return qml_tensor_gemm_run(p, in, k, w.data, o.t, n, T, st) == QML_TENSOR_OK;
    };
    for (const auto & y : o.L)
    {
        ok = ok && proj(o.p_dd, o.xh, y.wq, D, D) && qml_tensor_bias_half(o.t, T, D, QML_PTR_CAST(const float *, y.bq.data), 0, o.q, st) == QML_TENSOR_OK;
        ok = ok && proj(o.p_dd, o.xh, y.wk, D, D) && qml_tensor_bias_half(o.t, T, D, QML_PTR_CAST(const float *, y.bk.data), 0, o.k, st) == QML_TENSOR_OK;
        ok = ok && proj(o.p_dd, o.xh, y.wv, D, D) && qml_tensor_bias_half(o.t, T, D, QML_PTR_CAST(const float *, y.bv.data), 0, o.v, st) == QML_TENSOR_OK;
        ok = ok && qml_attention_encoder(&at, st) == QML_TENSOR_OK;
        ok = ok && proj(o.p_dd, o.a, y.wo, D, D) &&
             qml_tensor_add_layernorm(o.t, QML_PTR_CAST(const float *, y.bo.data), o.x, nullptr, T, D, QML_PTR_CAST(const float *, y.ln1_w.data),
                                  QML_PTR_CAST(const float *, y.ln1_b.data), e->eps, o.x, o.xh, st) == QML_TENSOR_OK;
        ok = ok && proj(o.p_fd, o.xh, y.up, D, F) && qml_tensor_bias_half(o.t, T, F, QML_PTR_CAST(const float *, y.up_b.data), 1, o.fh, st) == QML_TENSOR_OK;
        ok = ok && proj(o.p_df, o.fh, y.down, F, D) &&
             qml_tensor_add_layernorm(o.t, QML_PTR_CAST(const float *, y.down_b.data), o.x, nullptr, T, D, QML_PTR_CAST(const float *, y.ln2_w.data),
                                  QML_PTR_CAST(const float *, y.ln2_b.data), e->eps, o.x, o.xh, st) == QML_TENSOR_OK;
    }
    std::vector<float> all(QML_CAST(size_t, D) * seqs.size());
    for (size_t b = 0; ok && b < seqs.size(); b++)
        ok = cudaMemcpyAsync(all.data() + b * D, o.x + QML_CAST(size_t, starts[b]) * D, D * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess;
    ok = ok && cudaStreamSynchronize(st) == cudaSuccess;
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "encoder on the qml kernels failed: %s",
                             cudaGetErrorString(cudaGetLastError()));
    l2_out(e, all, outs);
    return QML_OK;
}

} // namespace

//------------------------------------------------------------
//Func : qml_embed_texts
//  in: e; texts, lens, n; out (out) — n x dim floats
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO, QML_ERR_INVALID_ARG (empty text)
//------------------------------------------------------------
qml_status_t qml_embed_texts(qml_embedder_t * e, const char * const * texts, const size_t * lens, size_t n, float * out)
{
    std::vector<std::vector<int32_t>> ids(n);
    for (size_t i = 0; i < n; i++)
    {
        ids[i].resize(QML_EMBED_MAX_TOKENS);
        const int32_t k = qml_embedder_tokenize(e, texts[i], lens[i], ids[i].data(), QML_CAST(int32_t, ids[i].size()));
        if (k <= 0)
            return k < 0 ? QML_CAST(qml_status_t, k) : QML_ERR_INVALID_ARG;
        ids[i].resize(QML_CAST(size_t, k));
    }
    std::lock_guard<std::mutex> lock(e->mu);
    // packs of at most QML_EMBED_MAX_TOKENS rows (attention is quadratic in the pack)
    for (size_t i = 0; i < n;)
    {
        std::vector<const std::vector<int32_t> *> seqs;
        std::vector<float *> outs;
        size_t rows = 0;
        while (i < n && (seqs.empty() || rows + ids[i].size() <= QML_EMBED_MAX_TOKENS))
        {
            rows += ids[i].size();
            seqs.push_back(&ids[i]);
            outs.push_back(out + i * e->D);
            i++;
        }
        qml_status_t r = run_encoder(e, seqs, outs);
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_embedder_set_batch
//  in: e; wait_us — 0 = every call runs alone; max — questions per forward
// out: none
//------------------------------------------------------------
void qml_embedder_set_batch(qml_embedder_t * e, uint32_t wait_us, uint32_t max)
{
    std::lock_guard<std::mutex> g(e->qmu);
    e->batch_wait_us = wait_us;
    e->batch_max = max ? max : 16;
}

//------------------------------------------------------------
//Func : qml_embedder_batch_stats
//  in: e; n_batches (out), n_batched (out) — forwards run by the batching path and texts in them
// out: none
//------------------------------------------------------------
void qml_embedder_batch_stats(qml_embedder_t * e, uint64_t * n_batches, uint64_t * n_batched)
{
    std::lock_guard<std::mutex> g(e->qmu);
    *n_batches = e->n_batches;
    *n_batched = e->n_batched;
}

//------------------------------------------------------------
//Func : qml_embed_text
//one text; with batching on, concurrent callers share forwards (the first one waits
//batch_wait_us for the others, runs them all, hands the leader role on)
//  in: e — embedder; text, len; out (out) — dim floats
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_embed_text(qml_embedder_t * e, const char * text, size_t len, float * out)
{
    qml_embedder::job_t j;
    j.ids.resize(QML_EMBED_MAX_TOKENS);
    const int32_t n = qml_embedder_tokenize(e, text, len, j.ids.data(), QML_CAST(int32_t, j.ids.size()));
    if (n <= 0)
        return n < 0 ? QML_CAST(qml_status_t, n) : QML_ERR_INVALID_ARG;
    j.ids.resize(QML_CAST(size_t, n));
    j.out = out;
    uint32_t wait_us;
    {
        std::lock_guard<std::mutex> g(e->qmu);
        wait_us = e->batch_wait_us;
    }
    if (!wait_us)
    {
        std::lock_guard<std::mutex> lock(e->mu);
        return run_encoder(e, { &j.ids }, { out });
    }
    std::unique_lock<std::mutex> g(e->qmu);
    e->queue.push_back(&j);
    e->qcv.notify_all();
    while (!j.done)
    {
        if (e->leader)
        {
            e->qcv.wait(g);
            continue;
        }
        e->leader = true;                                         // this caller runs the next batch
        g.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
        g.lock();
        std::vector<qml_embedder::job_t *> batch;
        size_t rows = 0;
        while (!e->queue.empty() && batch.size() < e->batch_max &&
               (batch.empty() || rows + e->queue.front()->ids.size() <= QML_EMBED_MAX_TOKENS))
        {
            rows += e->queue.front()->ids.size();
            batch.push_back(e->queue.front());
            e->queue.erase(e->queue.begin());
        }
        g.unlock();
        std::vector<const std::vector<int32_t> *> seqs;
        std::vector<float *> outs;
        for (auto * b : batch)
        {
            seqs.push_back(&b->ids);
            outs.push_back(b->out);
        }
        qml_status_t r;
        {
            std::lock_guard<std::mutex> lock(e->mu);
            r = run_encoder(e, seqs, outs);
        }
        g.lock();
        for (auto * b : batch)
        {
            b->r = r;
            b->done = true;
        }
        e->n_batches++;
        e->n_batched += batch.size();
        e->leader = false;
        e->qcv.notify_all();
    }
    return j.r;
}
