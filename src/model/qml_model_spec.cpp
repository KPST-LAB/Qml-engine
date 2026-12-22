// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_model_spec.cpp — model spec files: reading (strict), inheritance ("base"), the registry and
// the hyper-parameter rules.

#include "model/qml_model_spec.h"
#include "common/qml_env.h"
#include "model/qml_tensor_map.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>

namespace
{
//------------------------------------------------------------
//Type : builtin_t — a spec file built into the binary (src/model/spec, CMake)
//------------------------------------------------------------
struct builtin_t
{
    const char * name;
    const char * text;
};

const builtin_t k_builtin[] = {
#include "qml_spec_builtin.inc"
};

//------------------------------------------------------------
//Type : field_t — a qml_hparams_t field a rule may set
//------------------------------------------------------------
enum field_kind_t : uint8_t
{
    FK_F32,
    FK_U32,
    FK_U8,
    FK_I32X4,
};

struct field_t
{
    const char * name;
    size_t       off;
    uint8_t      kind;   // field_kind_t
};

#define HF(n, k) { #n, offsetof(qml_hparams_t, n), k }
const field_t k_fields[] = {
    HF(rope_freq_base, FK_F32), HF(rope_freq_scale, FK_F32), HF(norm_eps, FK_F32), HF(attn_logit_softcap, FK_F32),
    HF(rope_freq_base_swa, FK_F32), HF(attn_scale, FK_F32), HF(final_logit_softcap, FK_F32), HF(rope_freq_scale_swa, FK_F32),
    HF(yarn_ext_factor, FK_F32), HF(yarn_attn_factor, FK_F32), HF(n_ctx_orig_yarn, FK_U32), HF(n_ff_exp, FK_U32),
    HF(n_vocab, FK_U32), HF(n_ctx_train, FK_U32), HF(n_embd, FK_U32), HF(n_layer, FK_U32), HF(n_head, FK_U32),
    HF(n_head_kv, FK_U32), HF(head_dim_k, FK_U32), HF(head_dim_v, FK_U32), HF(n_ff, FK_U32), HF(n_expert, FK_U32),
    HF(n_expert_used, FK_U32), HF(n_swa, FK_U32), HF(swa_pattern, FK_U32), HF(attn_kind, FK_U8), HF(qkv_layout, FK_U8),
    HF(rope_kind, FK_U8), HF(tied_embeddings, FK_U8), HF(expert_gating, FK_U8), HF(expert_weights_norm, FK_U8),
    HF(full_attn_interval, FK_U32), HF(ssm_d_conv, FK_U32), HF(ssm_d_inner, FK_U32), HF(ssm_d_state, FK_U32),
    HF(ssm_dt_rank, FK_U32), HF(ssm_n_group, FK_U32), HF(n_rot, FK_U32), HF(rope_sections, FK_I32X4), HF(n_lora_q, FK_U32),
    HF(n_lora_kv, FK_U32), HF(head_dim_k_mla, FK_U32), HF(head_dim_v_mla, FK_U32), HF(n_layer_dense_lead, FK_U32),
    HF(n_expert_groups, FK_U32), HF(n_group_used, FK_U32), HF(expert_weights_scale, FK_F32), HF(rope_yarn_log_mul, FK_F32),
    HF(kq_scale, FK_F32), HF(head_dim_k_swa, FK_U32), HF(head_dim_v_swa, FK_U32), HF(n_rot_swa, FK_U32),
    HF(n_layer_kv_from_start, FK_U32), HF(n_embd_per_layer, FK_U32), HF(n_head_kv_swa, FK_U32), HF(yarn_exact, FK_U8),
    HF(rope_freq_base_hw, FK_F32), HF(mhc_n_stream, FK_U32), HF(mhc_post_factor, FK_F32), HF(mhc_eps, FK_F32),
    HF(ssm_decay_rank, FK_U32), HF(ssm_gate_floor, FK_F32), HF(act_beta, FK_F32), HF(act_value_beta, FK_F32),
    HF(mhc_rank, FK_U32), HF(ple_kind, FK_U32), HF(ple_ngram, FK_U32), HF(ple_heads, FK_U32), HF(ple_vocab_base, FK_U32), HF(ple_dim, FK_U32), HF(ple_eos, FK_U32), HF(ple_seed, FK_U32), HF(ssm_gate_sigmoid, FK_U32),
    HF(ple_conv, FK_U32), HF(idx_n_head, FK_U32), HF(idx_head_dim, FK_U32), HF(idx_budget, FK_U32), HF(idx_group, FK_U32),
    HF(mtp_layers, FK_U32),
};
#undef HF

// enum values a rule may name ("value": "softmax_weight")
const struct { const char * name; double v; } k_enum_values[] = {
    { "softmax", QML_GATING_SOFTMAX }, { "softmax_weight", QML_GATING_SOFTMAX_WEIGHT }, { "sigmoid", QML_GATING_SIGMOID },
};

// what code a spec may name: rule operations, hooks of the loaders, HF tensor transforms
const char * const k_ops[] = { "inv_sqrt", "mul", "first_index_plus1", "reduce_by", "array4", "gemma3_query_scale", "longrope_attn_factor" };
const char * const k_gguf_hooks[] = { "gemma4", "deepseek2", "qwen4exp", "muse_glimmer", "nemotron_h" };
const char * const k_hf_hooks[] = { "gemma4", "deepseek2", "raon1", "mistral5" };
const char * const k_xforms[] = { "qwen35_linear_attn", "llama3_rope_freqs", "longrope_factors", "gemma4_rope_freqs", "qwen3next_linear_attn",
                                   "qwen3vlmoe_experts", "raon1_linear_attn", "ergo", "muse_glimmer" };

// ids with an enum value (the arch field of a model; specs added later have none)
const struct { const char * id; qml_arch_t a; } k_arch_ids[] = {
    { "llama", QML_ARCH_LLAMA }, { "qwen2", QML_ARCH_QWEN2 }, { "qwen3", QML_ARCH_QWEN3 }, { "gemma3", QML_ARCH_GEMMA3 },
    { "phi3", QML_ARCH_PHI3 }, { "exaone", QML_ARCH_EXAONE }, { "qwen3moe", QML_ARCH_QWEN3MOE }, { "gpt-oss", QML_ARCH_GPT_OSS },
    { "qwen35", QML_ARCH_QWEN35 }, { "qwen35moe", QML_ARCH_QWEN35MOE }, { "qwen3next", QML_ARCH_QWEN3NEXT },
    { "deepseek2", QML_ARCH_DEEPSEEK2 }, { "gemma4", QML_ARCH_GEMMA4 }, { "neo", QML_ARCH_NEO },
    { "raon1", QML_ARCH_RAON1 }, { "raon1moe", QML_ARCH_RAON1MOE }, { "qwen4moe", QML_ARCH_QWEN4MOE },
    { "deepseek41", QML_ARCH_DEEPSEEK41 }, { "ergo", QML_ARCH_ERGO }, { "mistral5", QML_ARCH_MISTRAL5 }, { "nemotron_h", QML_ARCH_NEMOTRON_H },
};

//------------------------------------------------------------
//Func : field_of
//  in: name — qml_hparams_t field name
// out: its row, NULL when no such field
//------------------------------------------------------------
const field_t * field_of(const std::string & name)
{
    for (const field_t & f : k_fields)
        if (name == f.name)
            return &f;
    return nullptr;
}

//------------------------------------------------------------
//Func : in_list
//  in: list, n — names; s — name
// out: true when s is one of them
//------------------------------------------------------------
template <size_t N> bool in_list(const char * const (&list)[N], const std::string & s)
{
    for (const char * x : list)
        if (s == x)
            return true;
    return false;
}

//------------------------------------------------------------
//Type : reader_t — strict reading of one spec file: every member must be known
//------------------------------------------------------------
struct reader_t
{
    std::string file;
    std::string err;

    //Func : fail — records the first error
    //  in: m — message
    // out: false
    bool fail(const std::string & m)
    {
        if (err.empty())
            err = file + ": " + m;
        return false;
    }

    //Func : members — every member of o is one of the names
    //  in: o — object; where — for the message; names
    // out: true when so
    bool members(const qml_json_t & o, const char * where, std::initializer_list<const char *> names)
    {
        if (o.kind != qml_json_t::OBJ)
            return fail(std::string(where) + ": an object required");
        for (const auto & kv : o.obj)
        {
            bool known = false;
            for (const char * n : names)
                known = known || kv.first == n;
            if (!known)
                return fail(std::string(where) + ": unknown member \"" + kv.first + "\"");
        }
        return true;
    }

    //Func : strs — a string array member
    //  in: o — object; key; out (out)
    // out: true when absent or a string array
    bool strs(const qml_json_t & o, const char * key, std::vector<std::string> * out)
    {
        const qml_json_t * v = o.get(key);
        if (!v)
            return true;
        if (v->kind != qml_json_t::ARR)
            return fail(std::string(key) + ": a string array required");
        for (const qml_json_t & x : v->arr)
        {
            if (x.kind != qml_json_t::STR)
                return fail(std::string(key) + ": a string array required");
            out->push_back(x.str);
        }
        return true;
    }

    //Func : flag — a boolean member into a byte (absent: unchanged)
    //  in: o; key; out (in/out)
    // out: true when absent or a boolean
    bool flag(const qml_json_t & o, const char * key, uint8_t * out)
    {
        const qml_json_t * v = o.get(key);
        if (!v)
            return true;
        if (v->kind != qml_json_t::BOOL)
            return fail(std::string(key) + ": true / false required");
        *out = v->b ? 1 : 0;
        return true;
    }

    //Func : rule — one hyper-parameter rule
    //  in: o — rule object; r (out)
    // out: true when it reads
    bool rule(const qml_json_t & o, qml_spec_rule_t * r)
    {
        if (!members(o, "rule", { "set", "key", "scope", "default", "value", "copy", "op", "zero_unless" }))
            return false;
        const qml_json_t * set = o.get("set");
        if (!set || set->kind != qml_json_t::STR || !field_of(set->str))
            return fail("rule: \"set\" must name a field of qml_hparams_t");
        r->set = set->str;
        if (const qml_json_t * k = o.get("key"))
        {
            if (k->kind == qml_json_t::STR)
                r->keys.push_back(k->str);
            else if (!strs(o, "key", &r->keys))
                return false;
        }
        if (const qml_json_t * s = o.get("scope"))
        {
            if (s->kind != qml_json_t::STR)
                return fail("rule " + r->set + ": scope must be a string");
            r->scope = s->str;
        }
        if (const qml_json_t * d = o.get("default"))
        {
            r->has_default = 1;
            if (d->kind == qml_json_t::NUM)
                r->def = d->num;
            else if (d->kind == qml_json_t::STR && d->str.size() > 1 && d->str[0] == '@' && field_of(d->str.substr(1)))
                r->def_field = d->str.substr(1);
            else if (d->kind == qml_json_t::ARR)
            {
                for (const qml_json_t & x : d->arr)
                {
                    if (x.kind != qml_json_t::NUM)
                        return fail("rule " + r->set + ": an array default holds numbers");
                    r->def_arr.push_back(x.num);
                }
            }
            else
                return fail("rule " + r->set + ": default is a number, \"@field\" or a number array");
        }
        if (const qml_json_t * v = o.get("value"))
        {
            r->has_value = 1;
            if (v->kind == qml_json_t::NUM)
                r->value = v->num;
            else if (v->kind == qml_json_t::STR)
            {
                bool found = false;
                for (const auto & e : k_enum_values)
                    if (v->str == e.name)
                        r->value = e.v, found = true;
                if (!found)
                    return fail("rule " + r->set + ": unknown value \"" + v->str + "\"");
            }
            else
                return fail("rule " + r->set + ": value is a number or a name");
        }
        if (const qml_json_t * c = o.get("copy"))
        {
            if (c->kind != qml_json_t::STR || !field_of(c->str))
                return fail("rule " + r->set + ": copy must name a field");
            r->copy = c->str;
        }
        if (const qml_json_t * op = o.get("op"))
        {
            if (op->kind != qml_json_t::STR)
                return fail("rule " + r->set + ": op must be a string");
            const size_t colon = op->str.find(':');
            r->op = op->str.substr(0, colon);
            r->op_arg = colon == std::string::npos ? "" : op->str.substr(colon + 1);
            if (!in_list(k_ops, r->op))
                return fail("rule " + r->set + ": unknown op \"" + r->op + "\"");
            if (r->op == "mul" && (r->op_arg.size() < 2 || r->op_arg[0] != '@' || !field_of(r->op_arg.substr(1))))
                return fail("rule " + r->set + ": mul:@field");
            if (r->op == "first_index_plus1" && r->op_arg.empty())
                return fail("rule " + r->set + ": first_index_plus1:TEXT");
        }
        if (const qml_json_t * z = o.get("zero_unless"))
        {
            if (z->kind != qml_json_t::STR || !field_of(z->str))
                return fail("rule " + r->set + ": zero_unless must name a field");
            r->zero_unless = z->str;
        }
        if ((r->has_value || !r->copy.empty()) && (!r->keys.empty() || r->has_default))
            return fail("rule " + r->set + ": value / copy take no key or default");
        if (r->keys.empty() && !r->has_default && !r->has_value && r->copy.empty() && r->op != "gemma3_query_scale" && r->op != "longrope_attn_factor" &&
            r->zero_unless.empty())
            return fail("rule " + r->set + ": key, default, value, copy or zero_unless required");
        return true;
    }

    //Func : rules — a rule array
    //  in: v — array (NULL = none); out (out)
    // out: true when it reads
    bool rules(const qml_json_t * v, std::vector<qml_spec_rule_t> * out)
    {
        if (!v)
            return true;
        if (v->kind != qml_json_t::ARR)
            return fail("rules: an array required");
        for (const qml_json_t & x : v->arr)
        {
            qml_spec_rule_t r;
            if (!rule(x, &r))
                return false;
            out->push_back(r);
        }
        return true;
    }
};

//------------------------------------------------------------
//Type : raw_t — one file as read, before "base" is merged
//------------------------------------------------------------
struct raw_t
{
    std::string id, base, file, text;
    qml_json_t  j;
};

//------------------------------------------------------------
//Func : merge
//a spec from its file and the merged spec of its base (the base first; match is not inherited)
//  in: rd — reader (errors); r — the file; base — merged base spec (NULL = none); out (out)
// out: true when it reads
//------------------------------------------------------------
bool merge(reader_t & rd, const raw_t & r, const qml_model_spec_t * base, qml_model_spec_t * out)
{
    const qml_json_t & j = r.j;
    rd.file = r.file;
    if (!rd.members(j, "spec", { "arch", "base", "match", "exec", "rope", "hparams", "hooks", "tensors", "tokenizer", "note" }))
        return false;
    qml_model_spec_t s;
    if (base)
    {
        s = *base;
        s.gguf_names.clear();
        s.hf_names.clear();
    }
    s.id = r.id;
    s.file = r.file;
    s.arch = QML_ARCH_UNKNOWN;
    for (const auto & a : k_arch_ids)
        if (s.id == a.id)
            s.arch = QML_CAST(uint16_t, a.a);
    if (const qml_json_t * m = j.get("match"))
    {
        if (!rd.members(*m, "match", { "gguf", "hf" }) || !rd.strs(*m, "gguf", &s.gguf_names) || !rd.strs(*m, "hf", &s.hf_names))
            return false;
    }
    if (const qml_json_t * e = j.get("exec"))
    {
        if (!rd.members(*e, "exec", { "layer", "act", "moe_act", "embd_scale", "q_gate", "qk_norm", "v_norm", "qkv_bias", "post_norms",
                                      "sinks", "ffn_norm_from_post", "moe", "swa", "recurrent", "shared_expert", "mhc" }))
            return false;
        s.has_exec = 1;
        auto pick = [&](const char * key, std::initializer_list<std::pair<const char *, uint8_t>> names, uint8_t * outv) {
            const qml_json_t * v = e->get(key);
            if (!v)
                return true;
            if (v->kind == qml_json_t::STR)
                for (const auto & n : names)
                    if (v->str == n.first)
                    {
                        *outv = n.second;
                        return true;
                    }
            return rd.fail(std::string("exec.") + key + ": unknown value");
        };
        if (!pick("layer", { { "std", QML_SPEC_LAYER_STD }, { "mla", QML_SPEC_LAYER_MLA }, { "g4", QML_SPEC_LAYER_G4 }, { "ergo", QML_SPEC_LAYER_ERGO }, { "wide", QML_SPEC_LAYER_WIDE }, { "nemotron", QML_SPEC_LAYER_NEMOTRON } }, &s.exec.layer) ||
            !pick("act", { { "silu", QML_SPEC_ACT_SILU }, { "gelu", QML_SPEC_ACT_GELU }, { "oai", QML_SPEC_ACT_OAI }, { "situ", QML_SPEC_ACT_SITU }, { "relu2", QML_SPEC_ACT_RELU2 } }, &s.exec.act) ||
            !pick("moe_act", { { "silu", QML_SPEC_ACT_SILU }, { "gelu", QML_SPEC_ACT_GELU }, { "oai", QML_SPEC_ACT_OAI }, { "situ", QML_SPEC_ACT_SITU }, { "relu2", QML_SPEC_ACT_RELU2 } }, &s.exec.moe_act) ||
            !pick("moe", { { "none", 0 }, { "always", 1 }, { "when_experts", 2 } }, &s.exec.moe) ||
            !pick("shared_expert", { { "none", 0 }, { "plain", 1 }, { "sigmoid_gate", 2 } }, &s.exec.shared_expert) ||
            !rd.flag(*e, "embd_scale", &s.exec.embd_scale) || !rd.flag(*e, "q_gate", &s.exec.q_gate) ||
            !rd.flag(*e, "qk_norm", &s.exec.qk_norm) || !rd.flag(*e, "v_norm", &s.exec.v_norm) ||
            !rd.flag(*e, "qkv_bias", &s.exec.qkv_bias) || !rd.flag(*e, "post_norms", &s.exec.post_norms) ||
            !rd.flag(*e, "sinks", &s.exec.sinks) || !rd.flag(*e, "ffn_norm_from_post", &s.exec.ffn_norm_from_post) ||
            !rd.flag(*e, "swa", &s.exec.swa) || !rd.flag(*e, "recurrent", &s.exec.recurrent))
            return false;
        // mhc: true (Raon-mHC selector) or the kind "gated" (Qwen4 hyper-connections)
        if (const qml_json_t * v = e->get("mhc"))
        {
            if (v->kind == qml_json_t::STR)
            {
                if (!pick("mhc", { { "gated", QML_SPEC_MHC_GATED } }, &s.exec.mhc))
                    return false;
            }
            else if (!rd.flag(*e, "mhc", &s.exec.mhc))
                return false;
        }
        if (!e->get("moe_act") && e->get("act"))
            s.exec.moe_act = s.exec.act;
    }
    if (const qml_json_t * ro = j.get("rope"))
    {
        if (ro->kind != qml_json_t::STR || (ro->str != "norm" && ro->str != "neox" && ro->str != "mrope" && ro->str != "thw" && ro->str != "none"))
            return rd.fail("rope: \"norm\", \"neox\", \"mrope\", \"thw\" or \"none\"");
        s.rope_kind = QML_CAST(uint8_t, ro->str == "norm" ? QML_ROPE_NORM : ro->str == "mrope" ? QML_ROPE_MROPE : ro->str == "thw" ? QML_ROPE_THW
                                        : ro->str == "none" ? QML_ROPE_NONE : QML_ROPE_NEOX);
    }
    if (const qml_json_t * hp = j.get("hparams"))
    {
        if (!rd.members(*hp, "hparams", { "gguf", "hf" }) || !rd.rules(hp->get("gguf"), &s.gguf_rules) || !rd.rules(hp->get("hf"), &s.hf_rules))
            return false;
    }
    if (const qml_json_t * hk = j.get("hooks"))
    {
        if (!rd.members(*hk, "hooks", { "gguf", "hf" }))
            return false;
        const qml_json_t * g = hk->get("gguf");
        const qml_json_t * h = hk->get("hf");
        if (g && (g->kind != qml_json_t::STR || !in_list(k_gguf_hooks, g->str)))
            return rd.fail("hooks.gguf: unknown hook");
        if (h && (h->kind != qml_json_t::STR || !in_list(k_hf_hooks, h->str)))
            return rd.fail("hooks.hf: unknown hook");
        if (g)
            s.gguf_hook = g->str;
        if (h)
            s.hf_hook = h->str;
    }
    if (const qml_json_t * t = j.get("tensors"))
    {
        if (!rd.members(*t, "tensors", { "hf_names", "permute_qk", "norm_add_one", "hf_xforms" }))
            return false;
        if (const qml_json_t * n = t->get("hf_names"))
        {
            if (n->kind != qml_json_t::OBJ)
                return rd.fail("tensors.hf_names: an object of HF suffix -> GGUF suffix");
            for (const auto & kv : n->obj)
            {
                if (kv.second.kind != qml_json_t::STR || !qml_tensor_map_has_gguf(kv.second.str.c_str()))
                    return rd.fail("tensors.hf_names." + kv.first + ": a GGUF per-layer name of the tensor table");
                s.hf_tensors.emplace_back(kv.first, kv.second.str);
            }
        }
        uint8_t pq = QML_CAST(uint8_t, s.permute_qk), na = QML_CAST(uint8_t, s.norm_add_one);
        if (!rd.flag(*t, "permute_qk", &pq) || !rd.flag(*t, "norm_add_one", &na))
            return false;
        s.permute_qk = pq;
        s.norm_add_one = na;
        std::vector<std::string> xf;
        if (!rd.strs(*t, "hf_xforms", &xf))
            return false;
        for (const std::string & x : xf)
            if (!in_list(k_xforms, x))
                return rd.fail("tensors.hf_xforms: unknown transform \"" + x + "\"");
        if (t->get("hf_xforms"))
            s.hf_xforms = xf;
    }
    if (const qml_json_t * tk = j.get("tokenizer"))
    {
        if (!rd.members(*tk, "tokenizer", { "hf_vocab", "hf_pre", "hf_pre_min_vocab", "hf_tie_default", "hf_vocab_text_config" }))
            return false;
        if (const qml_json_t * v = tk->get("hf_vocab"))
        {
            if (v->kind != qml_json_t::STR || (v->str != "bpe" && v->str != "spm"))
                return rd.fail("tokenizer.hf_vocab: \"bpe\" or \"spm\"");
            s.hf_vocab = v->str;
        }
        if (const qml_json_t * v = tk->get("hf_pre"))
        {
            if (v->kind != qml_json_t::STR)
                return rd.fail("tokenizer.hf_pre: a pre-tokenizer family");
            s.hf_pre = v->str;
        }
        if (const qml_json_t * v = tk->get("hf_pre_min_vocab"))
        {
            int64_t x = 0;
            if (!qml_json_int(v, 0, UINT32_MAX, &x))
                return rd.fail("tokenizer.hf_pre_min_vocab: a count");
            s.hf_pre_min_vocab = QML_CAST(uint32_t, x);
        }
        uint8_t td = QML_CAST(uint8_t, s.hf_tie_default);
        if (!rd.flag(*tk, "hf_tie_default", &td))
            return false;
        s.hf_tie_default = td;
        uint8_t vt = QML_CAST(uint8_t, s.hf_vocab_text_config);
        if (!rd.flag(*tk, "hf_vocab_text_config", &vt))
            return false;
        s.hf_vocab_text_config = vt;
    }
    // what changes an HF conversion (weight image, model fingerprint): the base's, then this file's tensors,
    // tokenizer and HF rules (a note or a GGUF rule does not)
    std::string conv;
    for (const char * sec : { "tensors", "tokenizer" })
        if (const qml_json_t * v = j.get(sec))
            conv += std::string(sec) + qml_json_dump(*v);
    if (const qml_json_t * hp = j.get("hparams"))
        if (const qml_json_t * hf = hp->get("hf"))
            conv += "hf" + qml_json_dump(*hf);
    s.hash = qml_fnv1a64(base ? base->hash : QML_FNV1A64_INIT, conv.data(), conv.size());
    *out = s;
    return true;
}

//------------------------------------------------------------
//Type : registry_t — every spec, read once
//------------------------------------------------------------
struct registry_t
{
    std::vector<std::unique_ptr<qml_model_spec_t>> specs;
    std::string                                    err;
};

//------------------------------------------------------------
//Func : load_registry
//the built-in specs, then QML_MODEL_SPEC_DIR (same arch: the file there wins), bases merged
//  in: g (out) — registry
// out: none (g->err set on the first error)
//------------------------------------------------------------
void load_registry(registry_t * g)
{
    std::map<std::string, raw_t> raws;
    reader_t rd;
    auto add = [&](const std::string & file, const std::string & text) {
        raw_t r;
        r.file = file;
        r.text = text;
        std::string pe;
        if (!qml_json_parse(text.data(), text.size(), &r.j, &pe) || r.j.kind != qml_json_t::OBJ)
            return rd.file = file, rd.fail("not a JSON object (" + pe + ")");
        const qml_json_t * id = r.j.get("arch");
        const qml_json_t * base = r.j.get("base");
        if (!id || id->kind != qml_json_t::STR || id->str.empty())
            return rd.file = file, rd.fail("\"arch\" required");
        if (base && base->kind != qml_json_t::STR)
            return rd.file = file, rd.fail("\"base\" must be a string");
        r.id = id->str;
        r.base = base ? base->str : "";
        raws[r.id] = r;
        return true;
    };
    for (const builtin_t & b : k_builtin)
        if (!add(std::string("built-in ") + b.name, b.text))
            break;
    const char * dir = qml_env_get(QML_ENV_MODEL_SPEC_DIR);
    if (rd.err.empty() && dir && *dir)
    {
        DIR * d = opendir(dir);
        if (!d)
            rd.err = std::string("QML_MODEL_SPEC_DIR ") + dir + ": not a directory";
        std::vector<std::string> names;
        for (dirent * e; d && (e = readdir(d));)
        {
            const std::string n = e->d_name;
            if (n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0)
                names.push_back(n);
        }
        if (d)
            closedir(d);
        std::sort(names.begin(), names.end());
        for (const std::string & n : names)
        {
            std::string text;
            const std::string path = std::string(dir) + "/" + n;
            if (!qml_file_read(path, text))
            {
                rd.err = path + ": not readable";
                break;
            }
            if (!add(path, text))
                break;
        }
    }
    // bases first (a chain of at most 8; a loop or a missing base is an error)
    std::map<std::string, const qml_model_spec_t *> done;
    std::function<const qml_model_spec_t *(const std::string &, int)> build = [&](const std::string & id, int depth) -> const qml_model_spec_t * {
        auto it = done.find(id);
        if (it != done.end())
            return it->second;
        auto r = raws.find(id);
        if (r == raws.end() || depth > 8)
        {
            rd.fail(depth > 8 ? "base chain too long or a loop at \"" + id + "\"" : "unknown base \"" + id + "\"");
            return nullptr;
        }
        const qml_model_spec_t * base = nullptr;
        rd.file = r->second.file;                                       // a missing base is this file's error
        if (!r->second.base.empty() && !(base = build(r->second.base, depth + 1)))
            return nullptr;
        auto s = std::make_unique<qml_model_spec_t>();
        if (!merge(rd, r->second, base, s.get()))
            return nullptr;
        done[id] = s.get();
        g->specs.push_back(std::move(s));
        return g->specs.back().get();
    };
    for (const auto & kv : raws)
        if (rd.err.empty())
            build(kv.first, 0);
    // a name selects one spec
    std::set<std::string> names;
    for (const auto & s : g->specs)
        for (const auto * list : { &s->gguf_names, &s->hf_names })
            for (const std::string & n : *list)
                if (rd.err.empty() && !names.insert((list == &s->gguf_names ? "g:" : "h:") + n).second)
                    rd.err = s->file + ": name \"" + n + "\" selects another spec too";
    g->err = rd.err;
}

//------------------------------------------------------------
//Func : registry
//  in: none
// out: the registry (read on first use)
//------------------------------------------------------------
const registry_t & registry()
{
    static registry_t g;
    static std::once_flag once;
    std::call_once(once, [] { load_registry(&g); });
    return g;
}

//------------------------------------------------------------
//Func : get_f / set_f
//a field as a double, and back in its own type
//------------------------------------------------------------
double get_f(const qml_hparams_t * h, const field_t * f)
{
    const char * p = QML_PTR_CAST(const char *, h) + f->off;
    switch (f->kind)
    {
    case FK_F32: return *QML_CAST(const float *, QML_CAST(const void *, p));
    case FK_U32: return *QML_CAST(const uint32_t *, QML_CAST(const void *, p));
    case FK_U8:  return *QML_PTR_CAST(const uint8_t *, p);
    default:     return *QML_CAST(const int32_t *, QML_CAST(const void *, p));
    }
}

void set_f(qml_hparams_t * h, const field_t * f, double v)
{
    char * p = QML_PTR_CAST(char *, h) + f->off;
    switch (f->kind)
    {
    case FK_F32: *QML_CAST(float *, QML_CAST(void *, p)) = QML_CAST(float, v); break;
    case FK_U32: *QML_CAST(uint32_t *, QML_CAST(void *, p)) = QML_CAST(uint32_t, v); break;
    case FK_U8:  *QML_PTR_CAST(uint8_t *, p) = QML_CAST(uint8_t, v); break;
    default:     *QML_CAST(int32_t *, QML_CAST(void *, p)) = QML_CAST(int32_t, v); break;
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_spec_status
//  in: none
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_spec_status()
{
    const registry_t & g = registry();
    if (g.err.empty())
        return QML_OK;
    return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "model spec: %s", g.err.c_str());
}

//------------------------------------------------------------
//Func : qml_spec_find
//  in: format; name
// out: spec or NULL
//------------------------------------------------------------
const qml_model_spec_t * qml_spec_find(qml_format_t format, const char * name)
{
    const registry_t & g = registry();
    if (!g.err.empty() || !name)
        return nullptr;
    for (const auto & s : g.specs)
        for (const std::string & n : format == QML_FORMAT_GGUF ? s->gguf_names : s->hf_names)
            if (n == name)
                return s.get();
    return nullptr;
}

//------------------------------------------------------------
//Func : qml_spec_apply
//  in: s; format; src; arch_name; h (in/out)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_spec_apply(const qml_model_spec_t * s, qml_format_t format, const qml_spec_src_t & src, const std::string & arch_name,
                            qml_hparams_t * h)
{
    if (!s)
        return QML_OK;
    for (const qml_spec_rule_t & r : format == QML_FORMAT_GGUF ? s->gguf_rules : s->hf_rules)
    {
        const field_t * f = field_of(r.set);
        // the keys as this format names them: "{arch}" = the GGUF architecture; an HF scope object when present
        std::vector<std::string> keys;
        for (std::string k : r.keys)
        {
            for (size_t p; (p = k.find("{arch}")) != std::string::npos;)
                k.replace(p, 6, arch_name);
            if (!k.empty() && k[0] == '^')
                k = k.substr(1);
            else if (!r.scope.empty() && src.is_obj(r.scope))
                k = r.scope + "." + k;
            keys.push_back(k);
        }
        auto fail = [&](const char * why) {
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "model spec %s: rule %s: %s", s->id.c_str(), r.set.c_str(), why);
        };
        if (r.has_value)
            set_f(h, f, r.value);
        else if (!r.copy.empty())
            set_f(h, f, get_f(h, field_of(r.copy)));
        else if (r.op == "gemma3_query_scale")
            // llama.cpp gemma3: 1 / sqrt(n_embd / n_head) for the 27B (62 layers), 1 / sqrt(head_dim) otherwise
            h->attn_scale = h->n_layer == 62 ? 1.0f / sqrtf(QML_CAST(float, h->n_embd) / QML_CAST(float, h->n_head)) : 1.0f / sqrtf(QML_CAST(float, h->head_dim_k));
        else if (r.op == "longrope_attn_factor")
        {
            // convert_hf_to_gguf Phi-3 (su / longrope): sqrt(1 + ln(scale) / ln(original context)), scale = context / original
            const double orig = h->n_ctx_orig_yarn, scale = orig > 1.0 ? QML_CAST(double, h->n_ctx_train) / orig : 1.0;
            set_f(h, f, scale > 1.0 ? sqrt(1.0 + log(scale) / log(orig)) : 1.0);
        }
        else if (r.op == "first_index_plus1")
        {
            // the first entry equal to the text, counted from 1; absent key or no such entry: unchanged
            for (const std::string & k : keys)
            {
                std::vector<std::string> v;
                if (!src.strs(k, &v))
                    continue;
                for (size_t i = 0; i < v.size(); i++)
                    if (v[i] == r.op_arg)
                    {
                        set_f(h, f, QML_CAST(double, i) + 1);
                        break;
                    }
                break;
            }
        }
        else if (r.op == "array4")
        {
            if (f->kind != FK_I32X4)
                return fail("array4 sets an array of 4");
            std::vector<double> v;
            bool got = false;
            for (const std::string & k : keys)
                if ((got = src.nums(k, &v)))
                    break;
            if (!got)
            {
                if (!r.has_default)
                    continue;
                v = r.def_arr;
            }
            for (int i = 0; i < 4; i++)
                h->rope_sections[i] = i < QML_CAST(int, v.size()) ? QML_CAST(int32_t, v[QML_CAST(size_t, i)]) : 0;
        }
        else if (!keys.empty() || r.has_default)
        {
            // integer fields read as the loader reads integers, unless an operation takes the number; without a key
            // the default always (with its operation: Phi-3 attn_scale = 1 / sqrt(head_dim))
            double v = 0.0;
            bool got = false;
            for (const std::string & k : keys)
            {
                if (f->kind != FK_F32 && r.op.empty())
                {
                    uint32_t u = 0;
                    if ((got = src.u32(k, &u)))
                        v = u;
                }
                else
                    got = src.num(k, &v);
                if (got)
                    break;
            }
            if (!got)
            {
                if (!r.has_default)
                    continue;
                v = r.def_field.empty() ? r.def : get_f(h, field_of(r.def_field));
            }
            if (r.op == "inv_sqrt")
                v = 1.0f / sqrtf(QML_CAST(float, v));
            else if (r.op == "mul")
                v = get_f(h, field_of(r.op_arg.substr(1))) * v;
            else if (r.op == "reduce_by")
            {
                const double cur = get_f(h, f);
                v = cur > v ? cur - v : cur;
            }
            set_f(h, f, v);
        }
        if (!r.zero_unless.empty() && QML_FLOAT_EQ(get_f(h, field_of(r.zero_unless)), 0.0))
            set_f(h, f, 0.0);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_spec_hf_tensor
//  in: s; hf_suffix
// out: GGUF suffix or NULL
//------------------------------------------------------------
const char * qml_spec_hf_tensor(const qml_model_spec_t * s, const char * hf_suffix)
{
    if (!s || !hf_suffix)
        return nullptr;
    for (const auto & kv : s->hf_tensors)
        if (kv.first == hf_suffix)
            return kv.second.c_str();
    return nullptr;
}

//------------------------------------------------------------
//Func : qml_spec_has_xform
//  in: s; name
// out: 1 when listed
//------------------------------------------------------------
int qml_spec_has_xform(const qml_model_spec_t * s, const char * name)
{
    if (!s || !name)
        return 0;
    for (const std::string & x : s->hf_xforms)
        if (x == name)
            return 1;
    return 0;
}

//------------------------------------------------------------
//Func : qml_deepseek2_finish
//the deepseek2 values both loaders derive the same way once the file's keys are read (GGUF deepseek2_hparams, HF
//deepseek2_hf_hparams): the YaRN magnitude (mscale = mscale_all_dim), the attention scale (mscale^2 / sqrt(head_dim_k_mla))
//and, for weights with attn_kv_b (no k_b / v_b split), latent attention: the executor splits attn_kv_b at load
//  in: h (in/out) — hyper-parameters with rope_yarn_log_mul (mscale_all_dim) set; attn_factor — the file's YaRN attn factor
// out: none
//------------------------------------------------------------
void qml_deepseek2_finish(qml_hparams_t * h, float attn_factor)
{
    if (QML_FLOAT_NOT_EQ(h->yarn_ext_factor, 0.0f) && h->rope_freq_scale < 1.0f)
    {
        const float f = 1.0f / h->rope_freq_scale;
        auto mscale_of = [&](float m) { return 1.0f + 0.1f * m * logf(f); };
        const float m = QML_FLOAT_NOT_EQ(h->rope_yarn_log_mul, 0.0f) ? h->rope_yarn_log_mul : 1.0f;
        float yaf = QML_FLOAT_NOT_EQ(h->rope_yarn_log_mul, 0.0f) ? mscale_of(m) / mscale_of(h->rope_yarn_log_mul) : mscale_of(1.0f);
        yaf *= 1.0f / (1.0f + 0.1f * logf(f));      // ggml rope multiplies it back (magnitude 1 forward)
        h->yarn_attn_factor = yaf * attn_factor;
    }
    const float af_org = (h->yarn_attn_factor > 0.0f ? h->yarn_attn_factor : 1.0f) * (1.0f + 0.1f * logf(1.0f / h->rope_freq_scale));
    const float ms = af_org * (1.0f + 0.1f * h->rope_yarn_log_mul * logf(1.0f / h->rope_freq_scale));
    h->kq_scale = ms * ms / sqrtf(QML_CAST(float, h->head_dim_k_mla));
    // older GGUF (attn_kv_b) as MLA: the executor splits attn_kv_b into k_b / v_b at load, as llama.cpp's
    // convert does for newer GGUFs; KV is the latent | rope part (one row of 576 per token and layer)
    // instead of K / V per head: 1/9 of the KV, and CUDA has flash attention for it.
    // QML_DS2_ABSORB=0 keeps K / V per head (llama.cpp's path for this file)
    if (h->attn_kind != QML_ATTN_MLA && qml_env_flag(QML_ENV_DS2_ABSORB, 1) && h->n_lora_kv && h->n_rot && h->head_dim_k_mla > h->n_rot)
    {
        h->attn_kind = QML_ATTN_MLA;
        h->head_dim_v_mla = h->head_dim_v;
        h->head_dim_k = h->n_lora_kv + h->n_rot;
        h->head_dim_v = h->n_lora_kv;
        h->n_head_kv = 1;
    }
}
