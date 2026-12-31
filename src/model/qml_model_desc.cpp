// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_model_desc.cpp — the model description (qml/qml_model_desc.h) of a loaded model, by the rules
// the executor and the KV geometry use: KV layers in layer order (recurrent layers and layers that read another
// layer's KV own none), sliding-window layers with their own widths, a ring keeps their window as a fixed-size F16
// state of the slot instead of span rows, gated delta net states, MLA rows (V inside K). The span bytes per token
// equal qml_qkvf_geometry_from's; the state bytes equal qml_exec_state_bytes'.

#include "qml/qml_model_desc.h"
#include "common/qml_common.h"

#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : row_bytes
//  in: d — KV dtype; n — values per row; v — the V part (QML_DTYPE_I8: with the scales)
// out: bytes (F32 / F16 / BF16 / Q8_0 / Q4_0 / I8), 0 otherwise
//------------------------------------------------------------
uint64_t row_bytes(qml_dtype_t d, uint64_t n, bool v = false)
{
    switch (d)
    {
    case QML_DTYPE_F32: return n * 4;
    case QML_DTYPE_F16:
    case QML_DTYPE_BF16: return n * 2;
    case QML_DTYPE_Q8_0: return n / 32 * 34;
    case QML_DTYPE_Q4_0: return n / 32 * 18;
    case QML_DTYPE_I8: return n + (v ? 128 : 0);   // codes; the V part ends with a 128-byte block of the K and V scales
    case QML_DTYPE_UNKNOWN: case QML_DTYPE_F8_E4M3: case QML_DTYPE_F8_E5M2: case QML_DTYPE_I16:
    case QML_DTYPE_I32: case QML_DTYPE_I64: case QML_DTYPE_U8: case QML_DTYPE_BOOL: case QML_DTYPE_Q4_1: case QML_DTYPE_Q5_0:
    case QML_DTYPE_Q5_1: case QML_DTYPE_Q2_K: case QML_DTYPE_Q3_K: case QML_DTYPE_Q4_K: case QML_DTYPE_Q5_K:
    case QML_DTYPE_Q6_K: case QML_DTYPE_IQ4_NL: case QML_DTYPE_MXFP4: case QML_DTYPE_IQ2_XXS: case QML_DTYPE_IQ2_XS:
    case QML_DTYPE_IQ3_XXS: case QML_DTYPE_IQ1_S: case QML_DTYPE_IQ3_S: case QML_DTYPE_IQ2_S: case QML_DTYPE_IQ4_XS:
    case QML_DTYPE_IQ1_M: case QML_DTYPE_TQ1_0: case QML_DTYPE_TQ2_0: case QML_DTYPE_MXFP8: case QML_DTYPE_NVFP4:
    case QML_DTYPE_E8FP4: case QML_DTYPE_NVFP4_LR:
    default: return 0;
    }
}

//------------------------------------------------------------
//Func : has
//  in: m — model; role; layer (-1 = model-wide)
// out: true when the model has that tensor
//------------------------------------------------------------
bool has(const qml_model_base_t * m, qml_tensor_role_t role, int32_t layer)
{
    return qml_model_find(m, role, layer) >= 0;
}

//------------------------------------------------------------
//Func : pos_of
//position policy of a KV layer as the executor applies it (rope_of, IMROPE, n_rot, the sliding-window base / scale /
//rotated dims, MLA's decoupled RoPE part at the end of the K row)
//  in: m — model; swa — sliding-window layer; krot — K storage
// out: policy
//------------------------------------------------------------
qml_pos_policy_t pos_of(const qml_model_base_t * m, bool swa, qml_krot_t krot)
{
    const qml_hparams_t & h = m->hparams;
    qml_pos_policy_t p;
    memset(&p, 0, sizeof p);
    p.base = swa && h.rope_freq_base_swa > 0.0f ? h.rope_freq_base_swa : h.rope_freq_base;
    p.scale = swa && h.rope_freq_scale_swa > 0.0f ? h.rope_freq_scale_swa : h.rope_freq_scale;
    p.ext_factor = h.yarn_ext_factor;
    p.attn_factor = h.yarn_attn_factor > 0.0f ? h.yarn_attn_factor : 1.0f;
    p.beta_fast = 32.0f;
    p.beta_slow = 1.0f;
    p.n_ctx_orig = h.n_ctx_orig_yarn ? h.n_ctx_orig_yarn : h.n_ctx_train;
    const bool mrope = h.rope_sections[0] || h.rope_sections[1] || h.rope_sections[2] || h.rope_sections[3];
    for (int i = 0; i < 4; i++)
        p.sections[i] = h.rope_sections[i];
    const uint32_t hd = swa && h.head_dim_k_swa ? h.head_dim_k_swa : h.head_dim_k;
    const uint32_t nr = swa && h.n_rot_swa ? h.n_rot_swa : h.n_rot;
    p.n_rot = QML_CAST(uint16_t, nr ? nr : hd);
    p.rot_off = QML_CAST(uint16_t, h.attn_kind == QML_ATTN_MLA && hd > p.n_rot ? hd - p.n_rot : 0);
    p.kind = QML_CAST(uint8_t, h.rope_kind == QML_ROPE_NONE ? QML_POS_NONE
                               : mrope ? (h.rope_kind == QML_ROPE_MROPE ? QML_POS_MROPE : QML_POS_IMROPE)
                               : h.rope_kind == QML_ROPE_NEOX || h.rope_kind == QML_ROPE_THW ? QML_POS_ROPE_NEOX : QML_POS_ROPE_NORM);
    p.krot = QML_CAST(uint8_t, krot);
    p.freq_factors = QML_CAST(uint8_t, has(m, QML_ROLE_ROPE_FREQS, -1));
    p.yarn_exact = QML_CAST(uint8_t, QML_FLOAT_NOT_EQ(h.yarn_ext_factor, 0.0f) && h.yarn_exact && !mrope);    // as the executor (rope_of)
    return p;
}

//------------------------------------------------------------
//Func : own
//a calloc'd copy of a vector (at least one element, so the pointer is never NULL)
//  in: v
// out: array or NULL (no memory)
//------------------------------------------------------------
template <typename T> T * copy_of(const std::vector<T> & v)
{
    T * p = QML_PTR_CAST(T *, calloc(v.size() ? v.size() : 1, sizeof(T)));
    if (p && !v.empty())
        memcpy(p, v.data(), v.size() * sizeof(T));
    return p;
}
} // namespace

//------------------------------------------------------------
//Func : qml_model_desc_build
//  in: m; dtype_k, dtype_v; krot; out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_NO_MEMORY
//------------------------------------------------------------
extern "C" qml_status_t qml_model_desc_build(const qml_model_base_t * m, qml_dtype_t dtype_k, qml_dtype_t dtype_v, qml_krot_t krot,
                                             qml_model_desc_t * out)
{
    memset(out, 0, sizeof *out);
    const qml_hparams_t & h = m->hparams;
    const qml_arch_t a = QML_CAST(qml_arch_t, m->arch);
    const bool mla = h.attn_kind == QML_ATTN_MLA;
    std::vector<qml_layer_desc_t> L(h.n_layer);
    std::vector<qml_kv_layer_t> kv;
    // Mistral 5: the indexer key of each attention layer in the token row (as qml_kv_config_make)
    const uint32_t idx_b = m->arch == QML_ARCH_MISTRAL5 && m->hparams.idx_n_head ? (m->hparams.idx_head_dim + 4 + 15) / 16 * 16 : 0;
    std::vector<qml_state_layer_t> st;
    std::vector<qml_pos_policy_t> pos;
    std::vector<qml_route_t> route;
    std::vector<int16_t> kv_of(h.n_layer, -1);   // the KV layer a model layer writes
    const qml_pos_policy_t p_full = pos_of(m, false, krot), p_swa = pos_of(m, true, krot);
    pos.push_back(p_full);
    if (memcmp(&p_full, &p_swa, sizeof p_full) != 0)
        pos.push_back(p_swa);
    const bool q35 = a == QML_ARCH_QWEN35 || a == QML_ARCH_QWEN35MOE || a == QML_ARCH_QWEN3NEXT || a == QML_ARCH_QWEN4MOE;
    if (h.n_expert)
    {
        qml_route_t r;
        memset(&r, 0, sizeof r);
        r.scale = h.expert_weights_scale > 0.0f ? h.expert_weights_scale : 1.0f;
        r.n_expert = QML_CAST(uint16_t, h.n_expert);
        r.n_used = QML_CAST(uint16_t, h.n_expert_used);
        r.score = QML_CAST(uint8_t, h.expert_gating == QML_GATING_SIGMOID ? QML_ROUTE_SIGMOID_BIAS
                                    : h.expert_gating == QML_GATING_SOFTMAX_WEIGHT ? QML_ROUTE_TOPK_SOFTMAX : QML_ROUTE_SOFTMAX_TOPK);
        r.renorm = h.expert_weights_norm;
        r.sel_bias = QML_CAST(uint8_t, has(m, QML_ROLE_FFN_EXP_PROBS_B, QML_CAST(int32_t, h.n_layer_dense_lead)) ? 1 : 0);
        r.n_group = QML_CAST(uint16_t, h.n_expert_groups > 1 ? h.n_expert_groups : 0);
        r.topk_group = QML_CAST(uint16_t, h.n_expert_groups > 1 ? h.n_group_used : 0);
        r.shared = QML_CAST(uint8_t, has(m, QML_ROLE_FFN_UP_SHEXP, 0) ? (has(m, QML_ROLE_FFN_GATE_INP_SHEXP, 0) ? 2 : 1) : 0);
        r.act = QML_CAST(uint8_t, a == QML_ARCH_GPT_OSS ? QML_FFN_SWIGLU_OAI : h.act_beta > 0.0f ? QML_FFN_SITUGLU : QML_FFN_SWIGLU);
        route.push_back(r);
    }
    const uint32_t kv_end = h.n_layer_kv_from_start ? h.n_layer_kv_from_start : h.n_layer;
    uint64_t off = 0, win_bytes = 0;
    for (uint32_t l = 0; l < h.n_layer; l++)
    {
        qml_layer_desc_t & y = L[l];
        memset(&y, 0, sizeof y);
        y.layer = QML_CAST(uint16_t, l);
        y.n_head = QML_CAST(uint16_t, h.n_head);
        y.attn_scale = h.attn_scale;
        y.kv = y.state = y.route = -1;
        const bool swa = qml_hparams_layer_swa(&h, l) != 0;
        y.head_dim = QML_CAST(uint16_t, swa && h.head_dim_k_swa ? h.head_dim_k_swa : h.head_dim_k);
        if (qml_hparams_layer_recurrent(&h, l))
        {
            y.mixer = QML_MIX_GDN;
            qml_state_layer_t s;
            memset(&s, 0, sizeof s);
            s.layer = QML_CAST(uint16_t, l);
            s.kind = QML_MIX_GDN;
            s.conv_bytes = (h.ssm_d_conv - 1) * (h.ssm_d_inner + 2 * h.ssm_n_group * h.ssm_d_state) * 4;
            s.ssm_bytes = h.ssm_d_state * h.ssm_d_state * h.ssm_dt_rank * 4;
            if (a == QML_ARCH_MISTRAL5)
            {
                // gated delta product: steps keys and values a token (the conv over q, the steps keys and the steps values),
                // a [key width][value width] state per value head
                char sb[32];
                const uint32_t steps = m->ops->get_meta_str && m->ops->get_meta_str(QML_CONST_CAST(qml_model_base_t *, m), "mistral5_gdp_steps", sb, sizeof sb) == QML_OK
                                           ? QML_CAST(uint32_t, atoi(sb)) : 1;
                s.conv_bytes = (h.ssm_d_conv - 1) * ((1 + steps) * h.ssm_n_group * h.ssm_d_state + steps * h.ssm_d_inner) * 4;
                s.ssm_bytes = h.ssm_d_state * h.ssm_d_inner * 4;
            }
            if (a == QML_ARCH_NEMOTRON_H)
                s.ssm_bytes = h.ssm_d_state * h.ssm_d_inner * 4;   // Mamba2: fp32 [heads][head width][state] (the conv as above)
            s.bytes = QML_CAST(uint64_t, s.conv_bytes) + s.ssm_bytes;
            y.state = QML_CAST(int16_t, st.size());
            st.push_back(s);
        }
        else if (l < kv_end)
        {
            const uint32_t hkv = swa && h.n_head_kv_swa ? h.n_head_kv_swa : h.n_head_kv;
            const uint32_t dk = swa && h.head_dim_k_swa ? h.head_dim_k_swa : h.head_dim_k;
            const uint32_t dv = swa && h.head_dim_v_swa ? h.head_dim_v_swa : h.head_dim_v;
            const bool ring = swa && h.swa_ring;                  // window kept as a fixed-size state of the slot
            const qml_dtype_t tk = ring ? QML_DTYPE_F16 : dtype_k, tv = ring ? QML_DTYPE_F16 : dtype_v;
            qml_kv_layer_t k;
            memset(&k, 0, sizeof k);
            k.layer = QML_CAST(uint16_t, l);
            k.n_head_kv = QML_CAST(uint16_t, hkv);
            k.head_dim_k = QML_CAST(uint16_t, dk);
            k.head_dim_v = QML_CAST(uint16_t, dv);
            k.k_bytes = QML_CAST(uint32_t, row_bytes(tk, QML_CAST(uint64_t, hkv) * dk));
            k.v_bytes = mla ? 0 : QML_CAST(uint32_t, row_bytes(tv, QML_CAST(uint64_t, hkv) * dv, true));
            if (!k.k_bytes || (!mla && !k.v_bytes))
                return qml_error_set(QML_ERR_UNSUPPORTED, "model description: KV dtype %d/%d for layer %u", dtype_k, dtype_v, l);
            k.window = swa ? h.n_swa : 0;
            k.pos = QML_CAST(uint16_t, swa && pos.size() > 1 ? 1 : 0);
            k.dtype_k = QML_CAST(uint8_t, tk);
            k.dtype_v = QML_CAST(uint8_t, tv);
            k.v_in_k = mla ? 1 : 0;
            k.in_span = ring ? 0 : 1;
            k.idx_bytes = QML_CAST(uint8_t, idx_b);
            if (k.in_span)
            {
                k.k_off = off;
                k.v_off = mla ? off : off + k.k_bytes;
                off += QML_CAST(uint64_t, k.k_bytes) + k.v_bytes + idx_b;
            }
            else
                win_bytes += QML_CAST(uint64_t, h.n_swa - 1) * (k.k_bytes + k.v_bytes);
            y.mixer = mla ? QML_MIX_MLA : QML_MIX_ATTN;
            y.kv = kv_of[l] = QML_CAST(int16_t, kv.size());
            y.kv_write = 1;
            kv.push_back(k);
        }
        else
        {
            // reads the KV of the last earlier layer of its kind (Gemma 4)
            y.mixer = QML_MIX_ATTN;
            y.kv = kv_of[qml_hparams_layer_kv_src(&h, l)];
            y.kv_write = 0;
        }
        if (y.mixer != QML_MIX_GDN)
        {
            y.q_gate = QML_CAST(uint8_t, q35);
            y.sinks = QML_CAST(uint8_t, has(m, QML_ROLE_ATTN_SINKS, QML_CAST(int32_t, l)));
            y.qk_norm = QML_CAST(uint8_t, has(m, QML_ROLE_ATTN_Q_NORM, QML_CAST(int32_t, l)));
        }
        // Gemma: norms after attention and after the FFN
        if (a == QML_ARCH_GEMMA3 || a == QML_ARCH_GEMMA4)
            y.post_norms = 3;
        y.per_layer_embd = QML_CAST(uint8_t, h.n_embd_per_layer != 0);
        y.ffn = QML_CAST(uint8_t, h.n_expert ? QML_FFN_MOE : (a == QML_ARCH_GEMMA3 || a == QML_ARCH_GEMMA4) ? QML_FFN_GEGLU
                                  : h.act_beta > 0.0f ? QML_FFN_SITUGLU : QML_FFN_SWIGLU);
        y.route = QML_CAST(int16_t, h.n_expert ? 0 : -1);
    }
    // MTP layers (after the stack, attention with KV of their own: qml_hparams_n_layer_kv): KV entries only, no layer entry
    for (uint32_t i = 0; i < (h.n_layer_kv_from_start ? 0u : h.mtp_layers) && !mla; i++)
    {
        qml_kv_layer_t k;
        memset(&k, 0, sizeof k);
        k.layer = QML_CAST(uint16_t, h.n_layer + i);
        k.n_head_kv = QML_CAST(uint16_t, h.n_head_kv);
        k.head_dim_k = QML_CAST(uint16_t, h.head_dim_k);
        k.head_dim_v = QML_CAST(uint16_t, h.head_dim_v);
        k.k_bytes = QML_CAST(uint32_t, row_bytes(dtype_k, QML_CAST(uint64_t, h.n_head_kv) * h.head_dim_k));
        k.v_bytes = QML_CAST(uint32_t, row_bytes(dtype_v, QML_CAST(uint64_t, h.n_head_kv) * h.head_dim_v, true));
        k.dtype_k = QML_CAST(uint8_t, dtype_k);
        k.dtype_v = QML_CAST(uint8_t, dtype_v);
        k.in_span = 1;
        k.idx_bytes = QML_CAST(uint8_t, idx_b);
        k.k_off = off;
        k.v_off = off + k.k_bytes;
        off += QML_CAST(uint64_t, k.k_bytes) + k.v_bytes + idx_b;
        kv.push_back(k);
    }
    // n-gram per-layer embedding (Qwen4): per layer with tables, its id history and conv history (qml_exec ple_io), after the
    // recurrent states. A model of this kind had no stored states before (the executor refused them): its fingerprint changes
    if (h.ple_kind == QML_PLE_NGRAM && h.ple_ngram >= 2 && h.ple_heads && h.mhc_n_stream && h.ple_conv >= 2)
        for (uint32_t l = 0; l < h.n_layer; l++)
            if ((h.ple_layer_mask ? l < 64 && ((h.ple_layer_mask >> l) & 1) : true) && has(m, QML_ROLE_PLE_TABLE, QML_CAST(int32_t, l)))
            {
                qml_state_layer_t s;
                memset(&s, 0, sizeof s);
                s.layer = QML_CAST(uint16_t, l);
                s.kind = QML_MIX_PLE_NGRAM;
                s.conv_bytes = h.mhc_n_stream * h.n_embd * (h.ple_conv - 1) * h.ple_ngram * 4;
                s.bytes = QML_CAST(uint64_t, h.ple_ngram - 1) * 4 + s.conv_bytes;
                st.push_back(s);
            }
    out->layers = copy_of(L);
    out->kv = copy_of(kv);
    out->states = copy_of(st);
    out->pos = copy_of(pos);
    out->routes = copy_of(route);
    if (!out->layers || !out->kv || !out->states || !out->pos || !out->routes)
    {
        qml_model_desc_free(out);
        return QML_ERR_NO_MEMORY;
    }
    out->n_layer = QML_CAST(uint32_t, L.size());
    out->n_kv = QML_CAST(uint32_t, kv.size());
    out->n_state = QML_CAST(uint32_t, st.size());
    out->n_pos = QML_CAST(uint32_t, pos.size());
    out->n_route = QML_CAST(uint32_t, route.size());
    out->kv_bytes_per_token = off;
    out->state_bytes = win_bytes;
    for (const auto & s : st)
        out->state_bytes += s.bytes;
    // fingerprint: what stored state depends on (the rule version, the rows and their rotation, the states)
    const uint32_t ver = QML_MODEL_DESC_VERSION;
    qml_sha256_t * hs = qml_sha256_new();
    if (!hs)
    {
        qml_model_desc_free(out);
        return QML_ERR_NO_MEMORY;
    }
    qml_sha256_update(hs, &ver, sizeof ver);
    qml_sha256_update(hs, kv.data(), kv.size() * sizeof(qml_kv_layer_t));
    qml_sha256_update(hs, pos.data(), pos.size() * sizeof(qml_pos_policy_t));
    qml_sha256_update(hs, st.data(), st.size() * sizeof(qml_state_layer_t));
    qml_sha256_final(hs, out->fp);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_model_desc_free
//  in: d
// out: none
//------------------------------------------------------------
extern "C" void qml_model_desc_free(qml_model_desc_t * d)
{
    if (!d)
        return;
    free(d->layers);
    free(d->kv);
    free(d->states);
    free(d->pos);
    free(d->routes);
    memset(d, 0, sizeof *d);
}
