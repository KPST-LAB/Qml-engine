// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_tensor_map.h
//
// Name table between the two formats. One row per role (an architecture's own HF names: its model spec):
// the GGUF name pattern and the HF name pattern, "%d" = layer index.
//
//   role                 GGUF                      HF (llama family)
//   QML_ROLE_TOKEN_EMBD  token_embd.weight         model.embed_tokens.weight
//   QML_ROLE_ATTN_Q      blk.%d.attn_q.weight      model.layers.%d.self_attn.q_proj.weight
//   QML_ROLE_ATTN_K      blk.%d.attn_k.weight      model.layers.%d.self_attn.k_proj.weight
//   QML_ROLE_ATTN_V      blk.%d.attn_v.weight      model.layers.%d.self_attn.v_proj.weight
//   QML_ROLE_ATTN_QKV    blk.%d.attn_qkv.weight    model.layers.%d.self_attn.qkv_proj.weight (phi3)
//   QML_ROLE_ATTN_OUT    blk.%d.attn_output.weight model.layers.%d.self_attn.o_proj.weight
//   QML_ROLE_FFN_GATE    blk.%d.ffn_gate.weight    model.layers.%d.mlp.gate_proj.weight
//   QML_ROLE_FFN_UP      blk.%d.ffn_up.weight      model.layers.%d.mlp.up_proj.weight
//   QML_ROLE_FFN_DOWN    blk.%d.ffn_down.weight    model.layers.%d.mlp.down_proj.weight
//   QML_ROLE_OUTPUT      output.weight             lm_head.weight
//
// The full table lives in qml_tensor_map.cpp.

#ifndef QML_TENSOR_MAP_H
#define QML_TENSOR_MAP_H

#include "qml/qml_model.h"

QML_EXTERN_C_BEGIN

struct qml_model_spec;

//------------------------------------------------------------
//Func : qml_tensor_map_resolve
//classifies a native tensor name
//  in: spec — model spec (HF names it renames, Q / K permutation); NULL = the generic table only
//  in: format — QML_FORMAT_GGUF or QML_FORMAT_SAFETENSORS
//  in: name — native tensor name
//  in: out_role (out), out_layer (out), out_xform (out)
// out: QML_OK, QML_ERR_NOT_FOUND for names the engine does not use
//------------------------------------------------------------
qml_status_t qml_tensor_map_resolve(const struct qml_model_spec * spec, qml_format_t format, const char * name,
                                    qml_tensor_role_t * out_role, int16_t * out_layer,
                                    qml_tensor_xform_t * out_xform);

//------------------------------------------------------------
//Func : qml_tensor_map_name
//builds the native name for a role in a format
//  in: format, role, layer; buf (out), buf_size — destination
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_tensor_map_name(qml_format_t format, qml_tensor_role_t role, int32_t layer, char * buf, size_t buf_size);

//------------------------------------------------------------
//Func : qml_tensor_map_has_gguf
//  in: suffix — GGUF per-layer name after "blk.N."
// out: 1 when the table has it
//------------------------------------------------------------
int qml_tensor_map_has_gguf(const char * suffix);

QML_EXTERN_C_END

#endif // QML_TENSOR_MAP_H
