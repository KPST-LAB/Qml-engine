// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_model_spec.h — model spec: one JSON file per architecture.
//
// A spec says which names select it (GGUF general.architecture, HF config.json "architectures"), which common
// blocks the executor uses (exec), the hyper-parameters beyond the generic keys (rules per format, a named hook
// for what one rule cannot say), HF tensor names that differ from the generic table, transforms of HF tensors,
// and the HF tokenizer family. A new architecture made of existing blocks and transforms is one more file.
//
// Specs are built into the binary (src/model/spec/*.json) and read once; QML_MODEL_SPEC_DIR adds files and
// replaces a built-in spec of the same "arch". A spec that does not read (unknown member, transform, operation
// or value) stops every model from opening: nothing is ignored silently.

#ifndef QML_MODEL_SPEC_H
#define QML_MODEL_SPEC_H

#include "qml/qml_model.h"

#include <string>
#include <utility>
#include <vector>

//------------------------------------------------------------
//Type : qml_spec_layer_t — the executor's layer function
//------------------------------------------------------------
enum qml_spec_layer_t : uint8_t
{
    QML_SPEC_LAYER_STD,   // attention (or gated delta net) + dense FFN or MoE
    QML_SPEC_LAYER_MLA,   // deepseek2 latent attention
    QML_SPEC_LAYER_G4,    // Gemma 4 (per-layer embeddings, shared KV, MLP + experts)
    QML_SPEC_LAYER_ERGO,  // Amazon Ergo: post norms with the residual blend, a gate-less shared expert, experts' outputs normed
    QML_SPEC_LAYER_WIDE,  // Mistral 5: blocks on the wide residual (gated delta product or attention, latent MoE / dense / no FFN)
    QML_SPEC_LAYER_NEMOTRON, // Nemotron-H: Mamba2 or attention, then ReLU^2 experts with a gate-less shared expert or no FFN
};

//------------------------------------------------------------
//Type : qml_spec_act_t — FFN activation
//------------------------------------------------------------
enum qml_spec_act_t : uint8_t
{
    QML_SPEC_ACT_SILU,    // SwiGLU
    QML_SPEC_ACT_GELU,    // GeGLU
    QML_SPEC_ACT_OAI,     // gpt-oss SwiGLU (alpha 1.702, limit 7)
    QML_SPEC_ACT_SITU,    // SiTU-GLU (Raon-1 mini): act_beta tanh(g / act_beta) sigmoid(g) x act_value_beta tanh(v / act_value_beta)
    QML_SPEC_ACT_RELU2,   // ReLU^2 of the up rows, no gate (Amazon Ergo)
};

//------------------------------------------------------------
//Type : qml_spec_mhc_t — the multi-stream residual's kind (exec.mhc: true = the Raon-mHC selector)
//------------------------------------------------------------
enum qml_spec_mhc_t : uint8_t
{
    // 1 (exec.mhc true): Raon-mHC, selector weights per stream, write-back gate, mixing matrix
    QML_SPEC_MHC_GATED  = 2,  // Qwen4: low-rank sigmoid gates over the normed streams, their mean, an inject weight per stream
};

//------------------------------------------------------------
//Type : qml_spec_exec_t — what an architecture takes from the executor's common blocks
//------------------------------------------------------------
struct qml_spec_exec_t
{
    uint8_t layer = QML_SPEC_LAYER_STD;   // qml_spec_layer_t
    uint8_t act = QML_SPEC_ACT_SILU;      // dense FFN
    uint8_t moe_act = QML_SPEC_ACT_SILU;  // experts
    uint8_t embd_scale = 0;               // input embeddings x sqrt(n_embd)
    uint8_t q_gate = 0;                   // Q carries a per-head output gate ([q | gate] of 2 D each)
    uint8_t qk_norm = 0;                  // q_norm / k_norm required on attention layers
    uint8_t v_norm = 0;                   // V RMS-normed without weight
    uint8_t qkv_bias = 0;                 // Q / K / V biases required
    uint8_t post_norms = 0;               // attention and FFN post norms required
    uint8_t sinks = 0;                    // attention sinks and output bias required
    uint8_t ffn_norm_from_post = 0;       // the GGUF "post_attention_norm" is the pre-FFN norm
    uint8_t moe = 0;                      // 0 none, 1 always, 2 when the model has experts
    uint8_t swa = 0;                      // sliding-window layers allowed
    uint8_t recurrent = 0;                // gated delta net layers (full_attn_interval)
    uint8_t shared_expert = 0;            // 0 none, 1 plain (added as it is), 2 sigmoid_gate (times sigmoid(x . gate_inp_shexp))
    uint8_t mhc = 0;                      // multi-stream residual (mhc_n_stream streams, the MHC roles): 1 Raon-mHC selector,
                                          // QML_SPEC_MHC_GATED Qwen4 hyper-connections
};

//------------------------------------------------------------
//Type : qml_spec_rule_t — one hyper-parameter rule
//The value comes from the first key present (keys: GGUF "{arch}.x", HF config path "a.b"; with a scope, HF keys
//are read inside that object when it exists, "^key" at the top), else from the default ("@field" = another
//field); "value" sets a constant, "copy" another field. op changes the value read: inv_sqrt, mul:@field,
//first_index_plus1:TEXT (a string array), reduce_by (field - value when larger), array4, gemma3_query_scale.
//zero_unless: the field becomes 0 when that field is 0 (after the rule's own value, if any)
//------------------------------------------------------------
struct qml_spec_rule_t
{
    std::string              set;          // qml_hparams_t field
    std::vector<std::string> keys;
    std::string              scope;
    int                      has_default = 0;
    double                   def = 0.0;
    std::string              def_field;    // "@field" default
    std::vector<double>      def_arr;      // array default (array4)
    int                      has_value = 0;
    double                   value = 0.0;
    std::string              copy;
    std::string              op;
    std::string              op_arg;
    std::string              zero_unless;
};

//------------------------------------------------------------
//Type : qml_model_spec — one architecture (qml_model_spec_t)
//------------------------------------------------------------
struct qml_model_spec
{
    std::string                  id;            // "arch" of the file
    std::string                  file;          // where it came from (built-in name or path)
    uint16_t                     arch = 0;      // qml_arch_t of a known id, QML_ARCH_UNKNOWN otherwise
    std::vector<std::string>     gguf_names;    // GGUF general.architecture values
    std::vector<std::string>     hf_names;      // HF config.json architectures[0] values
    int                          has_exec = 0;  // 0: the executor does not run it (loaders only)
    qml_spec_exec_t              exec;
    uint8_t                      rope_kind = QML_ROPE_NEOX; // qml_rope_kind_t ("rope": "norm" / "neox" / "mrope" / "thw")
    std::vector<qml_spec_rule_t> gguf_rules, hf_rules;
    std::string                  gguf_hook, hf_hook;   // named code for what rules cannot say
    std::vector<std::pair<std::string, std::string>> hf_tensors;   // HF per-layer suffix -> GGUF suffix
    int                          permute_qk = 0;       // HF Q / K rows in the GGUF conversion's order
    int                          norm_add_one = 0;     // HF norms stored as w + 1 (RMSNorm of 1 + w)
    std::vector<std::string>     hf_xforms;            // named HF tensor transforms
    int                          hf_tie_default = 0;   // tie_word_embeddings when config.json does not say
    std::string                  hf_vocab = "bpe";     // bpe / spm
    std::string                  hf_pre;               // pre-tokenizer family ("" = not supported from HF)
    uint32_t                     hf_pre_min_vocab = 0; // hf_pre only from this vocabulary size on
    int                          hf_vocab_text_config = 0;   // spm: text_config.vocab_size also counts (OpenVLA: the padded
                                                             // rows are only there)
    uint64_t                     hash = 0;             // FNV-1a of what changes an HF conversion (model fingerprint)
};
typedef struct qml_model_spec qml_model_spec_t;

//------------------------------------------------------------
//Type : qml_spec_src_t — where a loader's rules read values (GGUF metadata, HF config.json)
//------------------------------------------------------------
struct qml_spec_src_t
{
    virtual ~qml_spec_src_t() {}
    //Func : num — a number (bool 0 / 1; GGUF arrays: element 0); false when absent or not a number
    virtual bool num(const std::string & key, double * out) const = 0;
    //Func : u32 — an unsigned value as the loader reads integers; false when absent
    virtual bool u32(const std::string & key, uint32_t * out) const = 0;
    //Func : nums — a number array; false when absent or not one
    virtual bool nums(const std::string & key, std::vector<double> * out) const = 0;
    //Func : strs — a string array; false when absent or not one
    virtual bool strs(const std::string & key, std::vector<std::string> * out) const = 0;
    //Func : is_obj — key names an object (HF scope); GGUF: false
    virtual bool is_obj(const std::string & key) const = 0;
};

//------------------------------------------------------------
//Func : qml_spec_find
//the spec selected by a GGUF general.architecture or an HF architectures[0] name
//  in: format — QML_FORMAT_GGUF / QML_FORMAT_SAFETENSORS; name
// out: spec, NULL when none (or the specs did not read: qml_spec_status)
//------------------------------------------------------------
const qml_model_spec_t * qml_spec_find(qml_format_t format, const char * name);

//------------------------------------------------------------
//Func : qml_spec_status
//  in: none
// out: QML_OK when every spec read, else the error (its detail in qml_last_error_detail after the call)
//------------------------------------------------------------
qml_status_t qml_spec_status();

//------------------------------------------------------------
//Func : qml_spec_apply
//the rules of a format on hyper-parameters the loader filled with the generic keys
//  in: s — spec; format; src — the loader's values; arch_name — "{arch}" in GGUF keys; h (in/out)
// out: QML_OK, QML_ERR_FORMAT (a rule that cannot be applied)
//------------------------------------------------------------
qml_status_t qml_spec_apply(const qml_model_spec_t * s, qml_format_t format, const qml_spec_src_t & src, const std::string & arch_name,
                            qml_hparams_t * h);

//------------------------------------------------------------
//Func : qml_spec_hf_tensor
//the GGUF per-layer suffix an HF suffix stands for in this architecture
//  in: s — spec (NULL = none); hf_suffix — name after "model.layers.N."
// out: GGUF suffix, NULL when the spec does not rename it
//------------------------------------------------------------
const char * qml_spec_hf_tensor(const qml_model_spec_t * s, const char * hf_suffix);

//------------------------------------------------------------
//Func : qml_spec_has_xform
//  in: s — spec (NULL = none); name — HF tensor transform
// out: 1 when the spec lists it
//------------------------------------------------------------
int qml_spec_has_xform(const qml_model_spec_t * s, const char * name);

//------------------------------------------------------------
//Func : qml_deepseek2_finish
//deepseek2 YaRN magnitude, attention scale and latent attention from the keys a loader read (qml_model_spec.cpp)
//  in: h (in/out); attn_factor — YaRN attn factor of the file (1 when absent)
// out: none
//------------------------------------------------------------
void qml_deepseek2_finish(qml_hparams_t * h, float attn_factor);

#endif // QML_MODEL_SPEC_H
