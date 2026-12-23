// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_tensor_map.cpp — native tensor name <-> (role, layer).

#include "model/qml_tensor_map.h"
#include "model/qml_model_spec.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
//------------------------------------------------------------
//Type : name_entry_t — one row: role, GGUF suffix, HF suffix
//per-layer names are "<prefix><layer>.<suffix>":
//  GGUF prefix "blk.",  HF prefix "model.layers."
//------------------------------------------------------------
struct name_entry_t
{
    qml_tensor_role_t role;
    uint8_t           per_layer;
    const char *      gguf;
    const char *      hf;       // nullptr = no HF counterpart
};

const name_entry_t k_names[] =
{
    { QML_ROLE_TOKEN_EMBD,     0, "token_embd.weight",          "model.embed_tokens.weight" },
    { QML_ROLE_OUTPUT_NORM,    0, "output_norm.weight",         "model.norm.weight" },
    { QML_ROLE_OUTPUT_NORM_GEN, 0, "output_norm_gen.weight",    "model.norm_mot_gen.weight" },
    { QML_ROLE_OUTPUT,         0, "output.weight",              "lm_head.weight" },
    { QML_ROLE_ROPE_FREQS,     0, "rope_freqs.weight",          nullptr },
    { QML_ROLE_ROPE_FACTORS_LONG,  0, "rope_factors_long.weight",  nullptr },
    { QML_ROLE_ROPE_FACTORS_SHORT, 0, "rope_factors_short.weight", nullptr },
    { QML_ROLE_PLE_TOKEN_EMBD, 0, "per_layer_token_embd.weight", "model.embed_tokens_per_layer.weight" },
    { QML_ROLE_PLE_MODEL_PROJ, 0, "per_layer_model_proj.weight", "model.per_layer_model_projection.weight" },
    { QML_ROLE_PLE_PROJ_NORM,  0, "per_layer_proj_norm.weight",  "model.per_layer_projection_norm.weight" },

    { QML_ROLE_ATTN_NORM,      1, "attn_norm.weight",           "input_layernorm.weight" },
    { QML_ROLE_ATTN_Q,         1, "attn_q.weight",              "self_attn.q_proj.weight" },
    { QML_ROLE_ATTN_K,         1, "attn_k.weight",              "self_attn.k_proj.weight" },
    { QML_ROLE_ATTN_V,         1, "attn_v.weight",              "self_attn.v_proj.weight" },
    { QML_ROLE_ATTN_QKV,       1, "attn_qkv.weight",            "self_attn.qkv_proj.weight" },
    { QML_ROLE_ATTN_OUT,       1, "attn_output.weight",         "self_attn.o_proj.weight" },
    { QML_ROLE_ATTN_Q_NORM,    1, "attn_q_norm.weight",         "self_attn.q_norm.weight" },
    { QML_ROLE_ATTN_K_NORM,    1, "attn_k_norm.weight",         "self_attn.k_norm.weight" },
    { QML_ROLE_ATTN_Q_NORM_HW, 1, "attn_q_norm_hw.weight",      "self_attn.q_norm_hw.weight" },
    { QML_ROLE_ATTN_K_NORM_HW, 1, "attn_k_norm_hw.weight",      "self_attn.k_norm_hw.weight" },
    { QML_ROLE_ATTN_Q_BIAS,    1, "attn_q.bias",                "self_attn.q_proj.bias" },
    { QML_ROLE_ATTN_K_BIAS,    1, "attn_k.bias",                "self_attn.k_proj.bias" },
    { QML_ROLE_ATTN_V_BIAS,    1, "attn_v.bias",                "self_attn.v_proj.bias" },
    { QML_ROLE_ATTN_QKV_BIAS,  1, "attn_qkv.bias",              "self_attn.qkv_proj.bias" },
    { QML_ROLE_ATTN_POST_NORM, 1, "post_attention_norm.weight", nullptr },
    { QML_ROLE_ATTN_SINKS,     1, "attn_sinks.weight",          "self_attn.sinks" },
    { QML_ROLE_ATTN_OUT_BIAS,  1, "attn_output.bias",           "self_attn.o_proj.bias" },
    { QML_ROLE_ATTN_Q_A,       1, "attn_q_a.weight",            nullptr },
    { QML_ROLE_ATTN_Q_A_NORM,  1, "attn_q_a_norm.weight",       nullptr },
    { QML_ROLE_ATTN_Q_B,       1, "attn_q_b.weight",            nullptr },
    { QML_ROLE_ATTN_KV_A_MQA,  1, "attn_kv_a_mqa.weight",       nullptr },
    { QML_ROLE_ATTN_KV_A_NORM, 1, "attn_kv_a_norm.weight",      nullptr },
    { QML_ROLE_ATTN_K_B,       1, "attn_k_b.weight",            nullptr },
    { QML_ROLE_ATTN_V_B,       1, "attn_v_b.weight",            nullptr },
    { QML_ROLE_ATTN_KV_B,      1, "attn_kv_b.weight",           nullptr },
    { QML_ROLE_FFN_EXP_PROBS_B, 1, "exp_probs_b.bias",          nullptr },

    // llama-family HF "post_attention_layernorm" is the pre-FFN norm
    { QML_ROLE_FFN_NORM,       1, "ffn_norm.weight",            "post_attention_layernorm.weight" },
    { QML_ROLE_FFN_GATE,       1, "ffn_gate.weight",            "mlp.gate_proj.weight" },
    { QML_ROLE_FFN_UP,         1, "ffn_up.weight",              "mlp.up_proj.weight" },
    { QML_ROLE_FFN_GATE_UP,    1, "ffn_gate_up.weight",         "mlp.gate_up_proj.weight" },
    { QML_ROLE_FFN_DOWN,       1, "ffn_down.weight",            "mlp.down_proj.weight" },
    { QML_ROLE_FFN_POST_NORM,  1, "post_ffw_norm.weight",       nullptr },
    { QML_ROLE_FFN_GATE_INP,   1, "ffn_gate_inp.weight",        "mlp.gate.weight" },
    { QML_ROLE_FFN_GATE_EXPS,  1, "ffn_gate_exps.weight",       nullptr },
    { QML_ROLE_FFN_UP_EXPS,    1, "ffn_up_exps.weight",         nullptr },
    { QML_ROLE_FFN_DOWN_EXPS,  1, "ffn_down_exps.weight",       nullptr },
    { QML_ROLE_FFN_GATE_INP_BIAS,  1, "ffn_gate_inp.bias",      nullptr },
    { QML_ROLE_FFN_GATE_EXPS_BIAS, 1, "ffn_gate_exps.bias",     nullptr },
    { QML_ROLE_FFN_UP_EXPS_BIAS,   1, "ffn_up_exps.bias",       nullptr },
    { QML_ROLE_FFN_DOWN_EXPS_BIAS, 1, "ffn_down_exps.bias",     nullptr },

    { QML_ROLE_FFN_GATE_INP_SHEXP, 1, "ffn_gate_inp_shexp.weight", nullptr },
    { QML_ROLE_FFN_UP_SHEXP,       1, "ffn_up_shexp.weight",       nullptr },
    { QML_ROLE_FFN_GATE_SHEXP,     1, "ffn_gate_shexp.weight",     nullptr },
    { QML_ROLE_FFN_DOWN_SHEXP,     1, "ffn_down_shexp.weight",     nullptr },
    { QML_ROLE_FFN_GATE_UP_EXPS,   1, "ffn_gate_up_exps.weight",   nullptr },

    { QML_ROLE_PLE_INP_GATE,   1, "inp_gate.weight",            nullptr },
    { QML_ROLE_PLE_PROJ,       1, "proj.weight",                nullptr },
    { QML_ROLE_PLE_POST_NORM,  1, "post_norm.weight",           nullptr },
    { QML_ROLE_LAYER_OUT_SCALE, 1, "layer_output_scale.weight", nullptr },
    { QML_ROLE_FFN_GATE_INP_SCALE, 1, "ffn_gate_inp.scale",       nullptr },
    { QML_ROLE_FFN_DOWN_EXPS_SCALE, 1, "ffn_down_exps.scale",     nullptr },
    { QML_ROLE_FFN_PRE_NORM_2,  1, "pre_ffw_norm_2.weight",       nullptr },
    { QML_ROLE_FFN_POST_NORM_1, 1, "post_ffw_norm_1.weight",      nullptr },
    { QML_ROLE_FFN_POST_NORM_2, 1, "post_ffw_norm_2.weight",      nullptr },
    { QML_ROLE_ATTN_GATE,      1, "attn_gate.weight",           nullptr },
    { QML_ROLE_SSM_CONV1D,     1, "ssm_conv1d.weight",          nullptr },
    { QML_ROLE_SSM_DT_BIAS,    1, "ssm_dt.bias",                nullptr },
    { QML_ROLE_SSM_A,          1, "ssm_a",                      nullptr },
    { QML_ROLE_SSM_BETA,       1, "ssm_beta.weight",            nullptr },
    { QML_ROLE_SSM_ALPHA,      1, "ssm_alpha.weight",           nullptr },
    { QML_ROLE_SSM_NORM,       1, "ssm_norm.weight",            nullptr },
    { QML_ROLE_SSM_OUT,        1, "ssm_out.weight",             nullptr },
    { QML_ROLE_SSM_BETA_ALPHA, 1, "ssm_ba.weight",              nullptr },
    { QML_ROLE_SSM_DECAY_A,    1, "ssm_decay_a.weight",         nullptr },
    { QML_ROLE_SSM_DECAY_B,    1, "ssm_decay_b.weight",         nullptr },
    { QML_ROLE_SSM_WRITE,      1, "ssm_write.weight",           nullptr },
    { QML_ROLE_FFN_STEER,      1, "ffn_steer.weight",           nullptr },
    { QML_ROLE_MHC_ATTN_PRE, 1, "mhc_attn_pre.weight", nullptr },
    { QML_ROLE_MHC_ATTN_PRE_SCALE, 1, "mhc_attn_pre.scale", nullptr },
    { QML_ROLE_MHC_ATTN_PRE_BIAS, 1, "mhc_attn_pre.bias", nullptr },
    { QML_ROLE_MHC_ATTN_POST, 1, "mhc_attn_post.weight", nullptr },
    { QML_ROLE_MHC_ATTN_POST_SCALE, 1, "mhc_attn_post.scale", nullptr },
    { QML_ROLE_MHC_ATTN_POST_BIAS, 1, "mhc_attn_post.bias", nullptr },
    { QML_ROLE_MHC_ATTN_RES, 1, "mhc_attn_res.weight", nullptr },
    { QML_ROLE_MHC_ATTN_RES_SCALE, 1, "mhc_attn_res.scale", nullptr },
    { QML_ROLE_MHC_ATTN_RES_BIAS, 1, "mhc_attn_res.bias", nullptr },
    { QML_ROLE_MHC_ATTN_RES_MIX, 1, "mhc_attn_res.mix", nullptr },
    { QML_ROLE_MHC_FFN_PRE, 1, "mhc_ffn_pre.weight", nullptr },
    { QML_ROLE_MHC_FFN_PRE_SCALE, 1, "mhc_ffn_pre.scale", nullptr },
    { QML_ROLE_MHC_FFN_PRE_BIAS, 1, "mhc_ffn_pre.bias", nullptr },
    { QML_ROLE_MHC_FFN_POST, 1, "mhc_ffn_post.weight", nullptr },
    { QML_ROLE_MHC_FFN_POST_SCALE, 1, "mhc_ffn_post.scale", nullptr },
    { QML_ROLE_MHC_FFN_POST_BIAS, 1, "mhc_ffn_post.bias", nullptr },
    { QML_ROLE_MHC_FFN_RES, 1, "mhc_ffn_res.weight", nullptr },
    { QML_ROLE_MHC_FFN_RES_SCALE, 1, "mhc_ffn_res.scale", nullptr },
    { QML_ROLE_MHC_FFN_RES_BIAS, 1, "mhc_ffn_res.bias", nullptr },
    { QML_ROLE_MHC_FFN_RES_MIX, 1, "mhc_ffn_res.mix", nullptr },
    { QML_ROLE_MHC_ATTN_NORM, 1, "mhc_attn_norm.weight", nullptr },
    { QML_ROLE_MHC_ATTN_DOWN, 1, "mhc_attn_down.weight", nullptr },
    { QML_ROLE_MHC_ATTN_UP, 1, "mhc_attn_up.weight", nullptr },
    { QML_ROLE_MHC_ATTN_INJ, 1, "mhc_attn_inj.weight", nullptr },
    { QML_ROLE_MHC_FFN_NORM, 1, "mhc_ffn_norm.weight", nullptr },
    { QML_ROLE_MHC_FFN_DOWN, 1, "mhc_ffn_down.weight", nullptr },
    { QML_ROLE_MHC_FFN_UP, 1, "mhc_ffn_up.weight", nullptr },
    { QML_ROLE_MHC_FFN_INJ, 1, "mhc_ffn_inj.weight", nullptr },
    { QML_ROLE_MHC_OUT_NORM, 0, "mhc_out_norm.weight", "model.hyper_connection_mixer.hc_norm.weight" },
    { QML_ROLE_MHC_OUT_DOWN, 0, "mhc_out_down.weight", "model.hyper_connection_mixer.input_mix_weight_down.weight" },
    { QML_ROLE_MHC_OUT_UP, 0, "mhc_out_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.weight" },
    { QML_ROLE_PLE_TABLE, 1, "ple_table.weight", nullptr },
    { QML_ROLE_PLE_KEY, 1, "ple_key.weight", nullptr },
    { QML_ROLE_PLE_VALUE, 1, "ple_value.weight", nullptr },
    { QML_ROLE_PLE_KEY_NORM, 1, "ple_key_norm.weight", nullptr },
    { QML_ROLE_PLE_QUERY_NORM, 1, "ple_query_norm.weight", nullptr },
    { QML_ROLE_PLE_CONV_NORM, 1, "ple_conv_norm.weight", nullptr },
    { QML_ROLE_PLE_CONV, 1, "ple_conv.weight", nullptr },
    { QML_ROLE_IDX_QK, 1, "idx_qk.weight", nullptr },
    { QML_ROLE_IDX_Q_NORM, 1, "idx_q_norm.weight", nullptr },
    { QML_ROLE_IDX_K_NORM, 1, "idx_k_norm.weight", nullptr },
    // the final read of an MTP layer's streams (the same roles at layer n_layer + i)
    { QML_ROLE_MHC_OUT_NORM, 1, "mhc_out_norm.weight", nullptr },
    { QML_ROLE_MHC_OUT_DOWN, 1, "mhc_out_down.weight", nullptr },
    { QML_ROLE_MHC_OUT_UP, 1, "mhc_out_up.weight", nullptr },
    { QML_ROLE_MTP_FC_EMBD, 1, "mtp_fc_embd.weight", nullptr },
    { QML_ROLE_MTP_FC_HIDDEN, 1, "mtp_fc_hidden.weight", nullptr },
    { QML_ROLE_MTP_NORM_EMBD, 1, "mtp_norm_embd.weight", nullptr },
    { QML_ROLE_MTP_NORM_HIDDEN, 1, "mtp_norm_hidden.weight", nullptr },
    { QML_ROLE_MTP_NORM_OUT, 1, "mtp_norm.weight", nullptr },
    { QML_ROLE_IDX_K, 1, "idx_k.weight", nullptr },
    { QML_ROLE_ATTN_OUT_A, 1, "attn_out_a.weight", nullptr },
    { QML_ROLE_ATTN_OUT_B, 1, "attn_out_b.weight", nullptr },
    { QML_ROLE_ATTN_COMPRESS_KV, 1, "attn_compress_kv.weight", nullptr },
    { QML_ROLE_ATTN_COMPRESS_GATE, 1, "attn_compress_gate.weight", nullptr },
    { QML_ROLE_ATTN_COMPRESS_NORM, 1, "attn_compress_norm.weight", nullptr },
    { QML_ROLE_IDX_Q_B, 1, "idx_q_b.weight", nullptr },
    { QML_ROLE_IDX_WEIGHTS, 1, "idx_weights.weight", nullptr },
    { QML_ROLE_ATTN_RESIDUAL_SCALE, 1, "attn_residual_scale.weight", nullptr },
    { QML_ROLE_FFN_RESIDUAL_SCALE, 1, "ffn_residual_scale.weight", nullptr },
    { QML_ROLE_FFN_EXP_OUT_NORM, 1, "ffn_exp_out_norm.weight", nullptr },
    { QML_ROLE_FFN_GSCALE_EXPS, 1, "ffn_gscale_exps.weight", nullptr },
    { QML_ROLE_WIDE_READ, 0, "wide_read.weight", nullptr },
    { QML_ROLE_WIDE_READ, 1, "wide_read.weight", nullptr },
    { QML_ROLE_WIDE_WRITE, 1, "wide_write.weight", nullptr },
    { QML_ROLE_WIDE_RETAIN, 1, "wide_retain.weight", nullptr },
    { QML_ROLE_LATENT_DOWN, 1, "latent_down.weight", nullptr },
    { QML_ROLE_LATENT_UP, 1, "latent_up.weight", nullptr },
    { QML_ROLE_LATENT_NORM, 1, "latent_norm.weight", nullptr },
    { QML_ROLE_SHORTCUT_NORM, 1, "shortcut_norm.weight", nullptr },
    { QML_ROLE_SSM_IN,         1, "ssm_in.weight",              nullptr },
    { QML_ROLE_SSM_CONV1D_BIAS, 1, "ssm_conv1d.bias",           nullptr },
    { QML_ROLE_SSM_D,          1, "ssm_d",                      nullptr },
    { QML_ROLE_IDX_K_NORM_B,   1, "idx_k_norm.bias",            nullptr },
    { QML_ROLE_IDX_IN_NORM,    1, "idx_in_norm.weight",         nullptr },
    { QML_ROLE_IDX_IN_NORM_B,  1, "idx_in_norm.bias",           nullptr },
};

//------------------------------------------------------------
//Func : layer_prefix
//per-layer name prefix of a format
//  in: format — GGUF or SAFETENSORS
// out: "blk." or "model.layers."
//------------------------------------------------------------
const char * layer_prefix(qml_format_t format)
{
    return format == QML_FORMAT_GGUF ? "blk." : "model.layers.";
}

//------------------------------------------------------------
//Func : entry_name
//native name of a table row in a format
//  in: e — row
//  in: format
// out: name, NULL if the format has no such tensor
//------------------------------------------------------------
const char * entry_name(const name_entry_t & e, qml_format_t format)
{
    return format == QML_FORMAT_GGUF ? e.gguf : e.hf;
}
} // namespace

//------------------------------------------------------------
//Func : qml_tensor_map_resolve
//classifies a native tensor name into (role, layer, transform)
//  in: spec — model spec (HF names it renames, Q / K permutation; NULL = the generic table only)
//  in: format — GGUF or SAFETENSORS
//  in: name — native name
//  in: out_role, out_layer, out_xform (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
extern "C" qml_status_t qml_tensor_map_resolve(const struct qml_model_spec * spec, qml_format_t format, const char * name,
                                               qml_tensor_role_t * out_role, int16_t * out_layer,
                                               qml_tensor_xform_t * out_xform)
{
    *out_role = QML_ROLE_UNKNOWN;
    *out_layer = -1;
    *out_xform = QML_XFORM_NONE;
    const char * pfx = layer_prefix(format);
    size_t pl = strlen(pfx);
    const char * suffix = name;
    int layer = -1;
    if (strncmp(name, pfx, pl) == 0)
    {
        char * end = nullptr;
        long v = strtol(name + pl, &end, 10);
        if (end == name + pl || *end != '.')
            return QML_ERR_NOT_FOUND;
        layer = QML_CAST(int, v);
        suffix = end + 1;
    }
    // HF per-layer names an architecture uses differently (its spec: tensors.hf_names, HF suffix -> GGUF suffix),
    // e.g. Gemma's post_attention_layernorm is the norm after attention, not the llama family's pre-FFN norm
    if (format == QML_FORMAT_SAFETENSORS && layer >= 0)
        if (const char * gg = qml_spec_hf_tensor(spec, suffix))
        {
            for (const name_entry_t & e : k_names)
                if (e.per_layer && !strcmp(e.gguf, gg))
                {
                    *out_role = e.role;
                    *out_layer = QML_CAST(int16_t, layer);
                    return QML_OK;
                }
            return QML_ERR_NOT_FOUND;
        }
    for (const name_entry_t & e : k_names)
    {
        const char * n = entry_name(e, format);
        if (!n || (layer >= 0) != (e.per_layer != 0) || strcmp(n, suffix) != 0)
            continue;
        *out_role = e.role;
        *out_layer = QML_CAST(int16_t, layer);
        // HF llama-family Q/K rows are in the order GGUF conversion permutes;
        // the loader either permutes or uses NEOX RoPE (qml_types.h)
        if (format == QML_FORMAT_SAFETENSORS && spec && spec->permute_qk && (e.role == QML_ROLE_ATTN_Q || e.role == QML_ROLE_ATTN_K))
            *out_xform = QML_XFORM_PERMUTE_QK;
        return QML_OK;
    }
    return QML_ERR_NOT_FOUND;
}

//------------------------------------------------------------
//Func : qml_tensor_map_has_gguf
//  in: suffix — GGUF per-layer name after "blk.N."
// out: 1 when the table has it (model specs may name it)
//------------------------------------------------------------
extern "C" int qml_tensor_map_has_gguf(const char * suffix)
{
    for (const name_entry_t & e : k_names)
        if (e.per_layer && suffix && !strcmp(e.gguf, suffix))
            return 1;
    return 0;
}

//------------------------------------------------------------
//Func : qml_tensor_map_name
//builds the native name of a role
//  in: format, role, layer
//  in: buf (out), buf_size
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
extern "C" qml_status_t qml_tensor_map_name(qml_format_t format, qml_tensor_role_t role, int32_t layer, char * buf, size_t buf_size)
{
    // a role with model and per-layer rows (the final stream read: the model's and an MTP layer's) takes the row of its kind
    // first; a role with one row takes it for any layer value
    for (int pass = 0; pass < 2; pass++)
    {
        for (const name_entry_t & e : k_names)
        {
            const char * n = entry_name(e, format);
            if (e.role != role || !n || (!pass && (layer >= 0) != (e.per_layer != 0)))
                continue;
            int w = e.per_layer ? snprintf(buf, buf_size, "%s%d.%s", layer_prefix(format), layer, n)
                                : snprintf(buf, buf_size, "%s", n);
            return (w < 0 || QML_CAST(size_t, w) >= buf_size) ? QML_ERR_SHORT_BUFFER : QML_OK;
        }
    }
    return QML_ERR_NOT_FOUND;
}
