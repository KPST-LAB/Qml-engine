// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/qml_qkvf.cpp — QKVF geometry and config comparison.

#include "qml/qml_qkvf.h"
#include "common/qml_common.h"

#include <cstring>

namespace
{
//------------------------------------------------------------
//Func : row_bytes
//bytes of n elements of a KV dtype
//  in: t — qml_dtype_t
//  in: n — elements (multiple of 32 for block types); v — the V part (QML_DTYPE_I8: with the scales)
// out: bytes, 0 if t is not a KV type
//------------------------------------------------------------
uint64_t row_bytes(qml_dtype_t t, uint64_t n, bool v = false)
{
    switch (t)
    {
    case QML_DTYPE_F32:  return n * 4;
    case QML_DTYPE_F16:
    case QML_DTYPE_BF16: return n * 2;
    case QML_DTYPE_Q8_0: return n / 32 * 34;
    case QML_DTYPE_Q4_0: return n / 32 * 18;
    case QML_DTYPE_I8:   return n + (v ? 128 : 0);   // codes; the V part ends with a 128-byte block of the K and V scales
    case QML_DTYPE_UNKNOWN: case QML_DTYPE_F8_E4M3: case QML_DTYPE_F8_E5M2: case QML_DTYPE_I16:
    case QML_DTYPE_I32: case QML_DTYPE_I64: case QML_DTYPE_U8: case QML_DTYPE_BOOL: case QML_DTYPE_Q4_1: case QML_DTYPE_Q5_0:
    case QML_DTYPE_Q5_1: case QML_DTYPE_Q2_K: case QML_DTYPE_Q3_K: case QML_DTYPE_Q4_K: case QML_DTYPE_Q5_K:
    case QML_DTYPE_Q6_K: case QML_DTYPE_IQ4_NL: case QML_DTYPE_MXFP4: case QML_DTYPE_IQ2_XXS: case QML_DTYPE_IQ2_XS:
    case QML_DTYPE_IQ3_XXS: case QML_DTYPE_IQ1_S: case QML_DTYPE_IQ3_S: case QML_DTYPE_IQ2_S: case QML_DTYPE_IQ4_XS:
    case QML_DTYPE_IQ1_M: case QML_DTYPE_TQ1_0: case QML_DTYPE_TQ2_0: case QML_DTYPE_MXFP8: case QML_DTYPE_NVFP4:
    case QML_DTYPE_E8FP4: case QML_DTYPE_NVFP4_LR:
    default:             return 0;
    }
}
//------------------------------------------------------------
//Func : head_fits
//  in: k, v — KV element types; dk, dv — per-head K / V widths
// out: true when a head's row is whole blocks of the type (block-quantized types: 32 elements; F16 / BF16 / F32: any
//      width, e.g. EXAONE 3.5's 80, as llama.cpp keeps them)
//------------------------------------------------------------
bool head_fits(qml_dtype_t k, qml_dtype_t v, uint32_t dk, uint32_t dv)
{
    auto block = [](qml_dtype_t t) { return t == QML_DTYPE_Q8_0 || t == QML_DTYPE_Q4_0 ? 32u : 1u; };
    return dk % block(k) == 0 && dv % block(v) == 0;
}
} // namespace

//------------------------------------------------------------
//Func : qml_qkvf_geometry_from
//derives the KV geometry from hyper-parameters
//  in: hp — hyper-parameters (either loader)
//  in: dtype_k, dtype_v — KV element types
//  in: out (out) — geometry
// out: QML_OK, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
extern "C" qml_status_t qml_qkvf_geometry_from(const qml_hparams_t * hp, qml_dtype_t dtype_k, qml_dtype_t dtype_v,
                                               qml_qkvf_geometry_t * out)
{
    memset(out, 0, sizeof *out);
    uint64_t kb = row_bytes(dtype_k, QML_CAST(uint64_t, hp->n_head_kv) * hp->head_dim_k);
    uint64_t vb = row_bytes(dtype_v, QML_CAST(uint64_t, hp->n_head_kv) * hp->head_dim_v, true);
    const bool mla = hp->attn_kind == QML_ATTN_MLA;      // V = the latent part of K: no V row
    if (!kb || !vb || !head_fits(dtype_k, dtype_v, hp->head_dim_k, hp->head_dim_v))
        return qml_error_set(QML_ERR_UNSUPPORTED, "KV dtype %d/%d not supported for head_dim %u",
                             dtype_k, dtype_v, hp->head_dim_k);
    // QML_DTYPE_I8 rows (codes and one f16 scale per KV head; layout at qml_tensor_rope_kv_t.kv_dtype): K and V both and of one head
    // width, a layer's codes a multiple of 128 bytes (every head's codes start a 128-byte line of the row), at most 8 KV heads
    // (their scales in 16 bytes), no latent attention, no sliding-window layers
    if ((dtype_k == QML_DTYPE_I8 || dtype_v == QML_DTYPE_I8) &&
        (dtype_k != dtype_v || mla || hp->n_swa || hp->n_head_kv > 8 || hp->head_dim_k != hp->head_dim_v || hp->head_dim_k % 128))
        return qml_error_set(QML_ERR_UNSUPPORTED, "KV dtype int8: K and V both, head width a multiple of 128, at most 8 KV heads (%u), no latent attention or sliding window",
                             hp->n_head_kv);
    out->n_layer = qml_hparams_n_layer_kv(hp);            // recurrent layers and layers reading another's KV keep none
    if (hp->swa_ring)
    {
        // sliding-window layers keep their KV in the executor's ring: the span holds the full-attention layers only
        out->n_layer = 0;
        for (uint32_t l = 0; l < qml_hparams_n_layer_kv(hp); l++)
            out->n_layer += !qml_hparams_layer_swa(hp, l);
        out->n_head_kv = hp->n_head_kv;
        out->head_dim_k = hp->head_dim_k;
        out->head_dim_v = hp->head_dim_v;
        out->dtype_k = QML_CAST(uint16_t, dtype_k);
        out->dtype_v = QML_CAST(uint16_t, dtype_v);
        out->attn_kind = hp->attn_kind;
        out->rope_kind = hp->rope_kind;
        out->k_roped = 1;
        out->bytes_per_token = QML_CAST(uint64_t, out->n_layer) * (kb + vb);
        return QML_OK;
    }
    out->n_head_kv = hp->n_head_kv;
    out->head_dim_k = hp->head_dim_k;
    out->head_dim_v = hp->head_dim_v;
    out->n_swa = hp->n_swa;
    out->swa_pattern = QML_CAST(uint16_t, hp->swa_pattern);
    if (hp->swa_pattern > 0xffff || hp->n_head_kv_swa > 0xffff)
        return qml_error_set(QML_ERR_UNSUPPORTED, "sliding-window pattern %u / KV heads %u", hp->swa_pattern, hp->n_head_kv_swa);
    out->dtype_k = QML_CAST(uint16_t, dtype_k);
    out->dtype_v = QML_CAST(uint16_t, dtype_v);
    out->attn_kind = hp->attn_kind;
    out->rope_kind = hp->rope_kind;
    out->k_roped = 1;
    out->v_in_k = mla ? 1 : 0;
    const uint32_t hkv_swa = hp->n_head_kv_swa ? hp->n_head_kv_swa : hp->n_head_kv;
    const bool per_kind = hp->head_dim_k_swa &&
                          (hp->head_dim_k_swa != hp->head_dim_k || hp->head_dim_v_swa != hp->head_dim_v || hkv_swa != hp->n_head_kv);
    if (!per_kind)
    {
        out->bytes_per_token = QML_CAST(uint64_t, out->n_layer) * (kb + (mla ? 0 : vb));
        return QML_OK;
    }
    // sliding-window layers with their own widths (no recurrent layers then: KV layer index = layer)
    const uint64_t kbs = row_bytes(dtype_k, QML_CAST(uint64_t, hkv_swa) * hp->head_dim_k_swa);
    const uint64_t vbs = row_bytes(dtype_v, QML_CAST(uint64_t, hkv_swa) * hp->head_dim_v_swa);
    if (mla || hp->full_attn_interval || !kbs || !vbs || !head_fits(dtype_k, dtype_v, hp->head_dim_k_swa, hp->head_dim_v_swa) || hp->head_dim_k_swa > 0xffff || hp->head_dim_v_swa > 0xffff)
        return qml_error_set(QML_ERR_UNSUPPORTED, "sliding-window widths %u/%u", hp->head_dim_k_swa, hp->head_dim_v_swa);
    out->head_dim_k_swa = QML_CAST(uint16_t, hp->head_dim_k_swa);
    out->head_dim_v_swa = QML_CAST(uint16_t, hp->head_dim_v_swa);
    out->n_head_kv_swa = hkv_swa != hp->n_head_kv ? QML_CAST(uint16_t, hkv_swa) : 0;
    for (uint32_t l = 0; l < out->n_layer; l++)
        out->bytes_per_token += qml_hparams_layer_swa(hp, l) ? kbs + vbs : kb + vb;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_qkvf_payload_bytes
//QKVF payload size
//  in: g — geometry
//  in: codec — RAW or INT8_ABSMAX
//  in: n_tokens — tokens
// out: bytes
//------------------------------------------------------------
extern "C" uint64_t qml_qkvf_payload_bytes(const qml_qkvf_geometry_t * g, qml_kv_codec_t codec, uint32_t n_tokens)
{
    if (codec == QML_KV_CODEC_RAW)
        return g->bytes_per_token * n_tokens;
    // INT8_ABSMAX: one int8 per element + one fp16 scale per (token, head)
    if (g->head_dim_k_swa)
    {
        uint64_t b = 0;
        for (uint32_t l = 0; l < g->n_layer; l++)
        {
            const bool swa = g->n_swa && g->swa_pattern && l % g->swa_pattern != QML_CAST(uint32_t, g->swa_pattern) - 1;
            const uint64_t hkv = swa && g->n_head_kv_swa ? g->n_head_kv_swa : g->n_head_kv;
            b += hkv * ((swa ? g->head_dim_k_swa : g->head_dim_k) + (swa ? g->head_dim_v_swa : g->head_dim_v) + 2 * 2);
        }
        return b * n_tokens;
    }
    uint64_t per_layer = g->v_in_k ? QML_CAST(uint64_t, g->n_head_kv) * (g->head_dim_k + 2)
                                   : QML_CAST(uint64_t, g->n_head_kv) * (g->head_dim_k + g->head_dim_v + 2 * 2);
    return per_layer * g->n_layer * n_tokens;
}

//------------------------------------------------------------
//Func : qml_kv_config_equal
//byte comparison of two KV configs (reserved fields must be zero)
//  in: a, b — configs
// out: 1 if equal, else 0
//------------------------------------------------------------
extern "C" int qml_kv_config_equal(const qml_kv_config_t * a, const qml_kv_config_t * b)
{
    return memcmp(a, b, sizeof *a) == 0;
}
