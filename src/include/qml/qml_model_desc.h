// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_model_desc.h — the model description: one table per model that fixes what its stored state means
// (state contract). The executor's layer plan, the QKVF fingerprint and the restore
// checks read the same description:
//   qml_pos_policy_t   position encoding of a KV layer: kind, rotated dims, frequencies, and whether
//                      stored K is already rotated (POST) or rotated when read (PRE)
//   qml_kv_layer_t     one KV layer's rows: widths, window, dtype, in the span or kept as a window state
//   qml_state_layer_t  one fixed-size per-sequence state (recurrent layers)
//   qml_route_t        MoE routing (computation only, not in the fingerprint)
//   qml_layer_desc_t   one model layer: mixer block, the KV layer / state it writes or reads, FFN block
//   qml_model_desc_t   the tables and the fingerprint: SHA-256 over QML_MODEL_DESC_VERSION, the KV layers, the
//                      position policies and the states. Equal fingerprints = stored state usable as it is
// Weights, routing and norms are not in the fingerprint: they change the computation, not the stored layout or
// meaning of K / V / states (the model file fingerprint covers the weights).

#ifndef QML_MODEL_DESC_H
#define QML_MODEL_DESC_H

#include "qml/qml_model.h"

#include <stdint.h>

QML_EXTERN_C_BEGIN

// version of the description rules (part of the fingerprint: a rule change makes earlier states mismatch)
#define QML_MODEL_DESC_VERSION 1u

//------------------------------------------------------------
//Type : qml_mixer_kind_t — the sequence mixer block of a layer
//------------------------------------------------------------
typedef enum
{
    QML_MIX_ATTN = 0, // softmax attention over KV rows (MHA / GQA / MQA)
    QML_MIX_GDN  = 1, // gated delta net: fixed-size state, no KV rows
    QML_MIX_MLA  = 2, // attention over latent KV rows (V part of the K row, decoupled RoPE part)
    QML_MIX_PLE_NGRAM = 3, // a state only (qml_state_layer_t.kind), no layer's mixer: the n-gram per-layer embedding of a layer
                           //   (id history int32 [ple_ngram - 1], then conv history F32: conv_bytes)
} qml_mixer_kind_t;

//------------------------------------------------------------
//Type : qml_pos_kind_t — position encoding
//------------------------------------------------------------
typedef enum
{
    QML_POS_NONE      = 0,
    QML_POS_ROPE_NORM = 1, // adjacent pairs (llama GGUF)
    QML_POS_ROPE_NEOX = 2, // halves
    QML_POS_MROPE     = 3, // sections per axis (t, h, w), sectioned
    QML_POS_IMROPE    = 4, // sections per axis, interleaved (Qwen3-VL / Qwen3.5)
} qml_pos_kind_t;

//------------------------------------------------------------
//Type : qml_krot_t — when stored K is rotated
//------------------------------------------------------------
typedef enum
{
    QML_KROT_POST = 0, // stored after RoPE (llama.cpp): moving rows means rotating them again
    QML_KROT_PRE  = 1, // stored before RoPE, rotated when attention reads it: rows move freely
} qml_krot_t;

//------------------------------------------------------------
//Type : qml_ffn_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_FFN_SWIGLU     = 0,
    QML_FFN_GEGLU      = 1,
    QML_FFN_SWIGLU_OAI = 2, // gpt-oss (alpha 1.702, limit 7)
    QML_FFN_MOE        = 3, // routed experts (qml_route_t), their activation in act
    QML_FFN_SITUGLU    = 4, // Raon-1 mini: act_beta tanh(gate / act_beta) sigmoid(gate) * act_value_beta tanh(up / act_value_beta)
} qml_ffn_kind_t;

//------------------------------------------------------------
//Type : qml_route_score_t — how router logits become expert weights
//------------------------------------------------------------
typedef enum
{
    QML_ROUTE_SOFTMAX_TOPK = 0, // softmax over all, top-k (Qwen3 MoE, Qwen3.5 MoE, Qwen3-Next)
    QML_ROUTE_TOPK_SOFTMAX = 1, // top-k on logits, softmax over the selected (gpt-oss)
    QML_ROUTE_SIGMOID_BIAS = 2, // sigmoid scores, selection with a bias, groups (DeepSeek-V3, GLM)
} qml_route_score_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_pos_policy_t — position encoding of the KV layers that use it
//------------------------------------------------------------
typedef struct
{
    float    base;              // rope theta
    float    scale;             // 1 / linear factor (YaRN: 1 / factor)
    float    ext_factor;        // YaRN extrapolation mix (0 = none)
    float    attn_factor;       // YaRN magnitude
    float    beta_fast, beta_slow;
    uint32_t n_ctx_orig;
    int32_t  sections[4];       // M-RoPE sections (all 0 = plain RoPE)
    uint16_t n_rot;             // rotated dims per head
    uint16_t rot_off;           // first rotated dim inside the K row of a head (MLA: the decoupled part)
    uint8_t  kind;              // qml_pos_kind_t
    uint8_t  krot;              // qml_krot_t
    uint8_t  freq_factors;      // 1 = per-dim factors (llama3 rope_freqs, Gemma 4 proportional)
    uint8_t  yarn_exact;        // 1 = YaRN correction range not rounded (qml_hparams_t.yarn_exact; was reserved, 0)
} qml_pos_policy_t;

//------------------------------------------------------------
//Type : qml_kv_layer_t — one KV layer: what a token row holds for it
//------------------------------------------------------------
typedef struct
{
    uint64_t k_off, v_off;      // byte offsets inside one token row (v_off = k_off + part when V is in K)
    uint32_t k_bytes, v_bytes;  // per token (v_bytes 0 when V is part of the K row)
    uint32_t window;            // sliding window tokens, 0 = full attention
    uint16_t layer;             // model layer that computes and writes it
    uint16_t n_head_kv;
    uint16_t head_dim_k, head_dim_v;
    uint16_t pos;               // index into qml_model_desc_t.pos
    uint8_t  dtype_k, dtype_v;  // qml_dtype_t (low byte)
    uint8_t  v_in_k;            // 1 = V is the first head_dim_v values of the K row (MLA)
    uint8_t  in_span;           // 1 = rows per token in the span (segment rows); 0 = a window of (window - 1) F16 rows kept
                                // as a fixed-size state of the slot (sliding-window ring, stored after the rows)
    uint8_t  idx_bytes;         // bytes of the layer's indexer key right after its V row (Mistral 5: e4m3 values, their scale f32,
                                // zeros to a multiple of 16), 0 = none (was reserved, 0)
    uint8_t  reserved[1];
} qml_kv_layer_t;

//------------------------------------------------------------
//Type : qml_state_layer_t — one fixed-size per-sequence state
//------------------------------------------------------------
typedef struct
{
    uint64_t bytes;             // per sequence (all parts)
    uint32_t conv_bytes;        // GDN: conv state ((d_conv - 1) x channels, F32)
    uint32_t ssm_bytes;         // GDN: delta net state (d_state^2 x value heads, F32)
    uint16_t layer;
    uint8_t  kind;              // qml_mixer_kind_t of the layer (GDN)
    uint8_t  reserved[5];
} qml_state_layer_t;

//------------------------------------------------------------
//Type : qml_route_t — MoE routing of an FFN
//------------------------------------------------------------
typedef struct
{
    float    scale;             // routed weights scale (1 = none)
    uint16_t n_expert, n_used;
    uint16_t n_group, topk_group; // group-limited selection (0 = none)
    uint8_t  score;             // qml_route_score_t
    uint8_t  renorm;            // 1 = selected weights renormalized to sum 1
    uint8_t  sel_bias;          // 1 = a bias added for selection only
    uint8_t  shared;            // shared expert: 0 none, 1 always, 2 scaled by sigmoid(gate)
    uint8_t  act;               // qml_ffn_kind_t of the experts (SWIGLU / SWIGLU_OAI / SITUGLU)
    uint8_t  reserved[3];
} qml_route_t;

//------------------------------------------------------------
//Type : qml_layer_desc_t — one model layer as blocks
//------------------------------------------------------------
typedef struct
{
    float    attn_scale;        // query scale (0 = 1 / sqrt(head_dim))
    uint16_t layer;
    uint16_t n_head;
    uint16_t head_dim;          // query head width
    int16_t  kv;                // KV layer it attends (-1: none); shared KV: another layer's
    int16_t  state;             // index into states (-1: none)
    int16_t  route;             // index into routes (-1: dense FFN)
    uint8_t  mixer;             // qml_mixer_kind_t
    uint8_t  kv_write;          // 1 = writes its KV layer, 0 = reads one written by an earlier layer
    uint8_t  q_gate;            // output gate carried by Q (Qwen3.5 / Qwen3-Next)
    uint8_t  sinks;             // attention sinks (gpt-oss)
    uint8_t  qk_norm;           // q / k RMS norm per head
    uint8_t  v_norm;            // v RMS norm without weight (Gemma 4)
    uint8_t  post_norms;        // bit 0: after attention, bit 1: after FFN (Gemma)
    uint8_t  ffn;               // qml_ffn_kind_t
    uint8_t  out_scale;         // per-layer output scale (Gemma 4)
    uint8_t  per_layer_embd;    // per-layer embedding input (Gemma 3n / 4)
} qml_layer_desc_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_model_desc_t — the tables of one model (owned arrays)
//------------------------------------------------------------
typedef struct
{
    qml_layer_desc_t *  layers;
    qml_kv_layer_t *    kv;
    qml_state_layer_t * states;
    qml_pos_policy_t *  pos;
    qml_route_t *       routes;
    uint32_t            n_layer, n_kv, n_state, n_pos, n_route;
    uint64_t            kv_bytes_per_token;   // span rows: the in-span KV layers' row bytes (= KV geometry bytes per token)
    uint64_t            state_bytes;          // fixed-size state per sequence: recurrent states + windows kept as state
    uint8_t             fp[32];               // SHA-256 of the version, kv, pos and states (what stored state depends on)
} qml_model_desc_t;

QML_STATIC_ASSERT(sizeof(qml_pos_policy_t) == 52, "qml_pos_policy_t layout (in the fingerprint)");
QML_STATIC_ASSERT(sizeof(qml_kv_layer_t) == 44, "qml_kv_layer_t layout (in the fingerprint)");
QML_STATIC_ASSERT(sizeof(qml_state_layer_t) == 24, "qml_state_layer_t layout (in the fingerprint)");

//------------------------------------------------------------
//Func : qml_model_desc_build
//the description of a loaded model, by the rules the executor uses
//  in: m — model; dtype_k, dtype_v — KV element types of the span; krot — K storage (POST = today's engine)
//  in: out (out) — description (free with qml_model_desc_free)
// out: QML_OK, QML_ERR_UNSUPPORTED (KV dtype / widths)
//------------------------------------------------------------
QML_API qml_status_t qml_model_desc_build(const qml_model_base_t * m, qml_dtype_t dtype_k, qml_dtype_t dtype_v, qml_krot_t krot,
                                          qml_model_desc_t * out);

//------------------------------------------------------------
//Func : qml_model_desc_free
//  in: d — description (zeroed after)
// out: none
//------------------------------------------------------------
QML_API void qml_model_desc_free(qml_model_desc_t * d);

QML_EXTERN_C_END

#endif // QML_MODEL_DESC_H
