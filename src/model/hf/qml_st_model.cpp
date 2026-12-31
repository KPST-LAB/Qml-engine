// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/hf/qml_st_model.cpp — Hugging Face checkpoints through a weight image
// (see qml_st_model.h): source tensors are mapped from the shards and converted once into the
// image, which is then the model the engine loads.

#include "model/hf/qml_st_model.h"
#include "model/common/qml_mxfp4.h"
#include "model/common/qml_e8fp4.h"
#include "common/qml_env.h"
#include "model/qml_model_load.h"
#include "model/qml_tensor_map.h"
#include "model/qml_model_spec.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#include "common/cpu/qml_cpu_internal.h"

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
const uint16_t k_image_abi = 1;                // qml_weight_image_header_t abi_version (qml_weight_image_build)
const char *   k_model_image = "model.qimg";   // the weight image of a converted qml model directory (qml_convert)
const uint16_t k_convert_ver = 2;              // conversion rules in the fingerprint; 2: router and biases in F32

//------------------------------------------------------------
//Type : src_t — one source tensor of the checkpoint (or one computed here)
//------------------------------------------------------------
struct src_t
{
    uint16_t           shard = 0;
    uint64_t           offset = 0;      // absolute in the shard file
    uint64_t           bytes = 0;
    qml_dtype_t        dtype = QML_DTYPE_UNKNOWN;
    int64_t            shape[QML_MAX_DIMS] = { 1, 1, 1, 1 };   // row-major as stored
    uint8_t            n_dims = 0;
    std::vector<float> gen;             // computed tensor (rope_freqs), F32
    // FP8 weight (compressed-tensors "float-quantized"): value = fp8 x weight_scale of its row; MXFP8 (Raon-1 mini experts,
    // weight_scale_inv): scale_block 32, value = fp8 x 2 ^ (E8M0 byte - 127) of its block of 32 values in the row
    int32_t            scale_shard = -1;
    uint64_t           scale_offset = 0;
    qml_dtype_t        scale_dtype = QML_DTYPE_UNKNOWN;
    uint8_t            scale_block = 0;
    bool               add_one = false;  // Gemma RMSNorm weights: (1 + w) stored as GGUF does
    std::vector<src_t> parts;           // MoE: per-expert matrices stacked in this order
    // gpt-oss: MXFP4 expert blocks (scale_* = their E8M0 scales); gate_up rows / bias columns
    // interleaved: 1 = the even ones (gate), 2 = the odd ones (up)
    bool               mxfp4 = false;
    uint8_t            pick = 0;
    bool               neg_exp = false;   // Qwen3.5 A_log: stored as -exp(A_log) (convert_hf_to_gguf)
    // Qwen3.5 V heads from grouped (by key head) to tiled order: target row / column i reads source i'
    std::vector<int64_t> perm_rows, perm_cols;
    // Qwen3-VL MoE experts, stored [in, out] (transformers transposes them at load): target row r, column c reads source
    // row c, column col_first + r of col_width columns; col_width 0 = stored as the target (shape = the target's rows, cols)
    int64_t            col_width = 0, col_first = 0;
    // NVFP4 expert matrix (ModelOpt: weight U8 [rows][cols / 2], low nibble first; weight_scale E4M3 [rows][cols / 16] at
    // scale_*): shape holds the logical cols; read into QML_TENSOR_T_NVFP4 blocks (its weight_scale_2 goes to ffn_gscale_exps)
    bool               nvfp4 = false;
    // FP8 with one scale for the whole tensor (scale_* a single F32 value; the Qwen4 n-gram tables of ModelOpt checkpoints)
    bool               tensor_scale = false;
    // Muse Glimmer: each row x / sqrt(mean(x^2) + rms_eps) when rms_eps > 0 (the token table: the embedding's weight-less norm
    // applied to every row), then every value x mul (the output matrix: output_multiplier, applied before the softcap)
    float              rms_eps = 0.0f;
    float              mul = 1.0f;
    // SubFP4 (quant_method subfp4_muse_v5); shape: rows, logical cols; aux: the matrix's other tensors in the files
    enum sub_t : uint8_t
    {
        SUB_NONE,
        SUB_E8,                         // e8_codes; aux e8_scales_idx4, e8_alpha_row, e8_rht_signs: QML_TENSOR_T_E8FP4
        SUB_Q8,                         // q8_weight I8; aux q8_scales F16 per 32 values: Q8_0 blocks
        SUB_NVFP4_LR                    // nvfp4_q_packed; aux nvfp4_scales, nvfp4_alpha (F32 per row), nvfp4_lr_A x nvfp4_lr_B (BF16, rank 64)
    };
    sub_t              sub = SUB_NONE;
    const uint8_t *    aux[4] = { nullptr, nullptr, nullptr, nullptr };
};

//------------------------------------------------------------
//Type : priv_t — loader state of a safetensors model
//------------------------------------------------------------
struct priv_t
{
    bool                   image = false;   // true: tensors are read from the image
    int                    img_fd = -1;
    void *                 img_map = nullptr;
    uint64_t               img_size = 0;
    std::vector<src_t>     src;             // source model: per tensor
    std::vector<int>       shard_fd;
    std::vector<void *>    shard_map;
    std::vector<uint64_t>  shard_size;
    uint32_t               permute_heads_q = 0, permute_heads_k = 0;
};

//------------------------------------------------------------
//Func : read_text
//  in: path; out (out)
// out: true when read
//------------------------------------------------------------
bool read_text(const std::string & path, std::string & out)
{
    FILE * f = fopen(path.c_str(), "rb");
    if (!f)
        return false;
    char buf[65536];
    size_t n;
    out.clear();
    while ((n = fread(buf, 1, sizeof buf, f)) > 0)
        out.append(buf, n);
    fclose(f);
    return true;
}

//------------------------------------------------------------
//Func : dup_str
//  in: s
// out: malloc'd copy
//------------------------------------------------------------
char * dup_str(const std::string & s)
{
    char * p = QML_PTR_CAST(char *, malloc(s.size() + 1));
    if (p)
        memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

//------------------------------------------------------------
//Func : base64_bytes
//  in: s — standard base64 text (padding optional); out (out) — the bytes
// out: true when every character is base64
//------------------------------------------------------------
bool base64_bytes(const std::string & s, std::string & out)
{
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : s)
    {
        int v;
        if (ch >= 'A' && ch <= 'Z')
            v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z')
            v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9')
            v = ch - '0' + 52;
        else if (ch == '+')
            v = 62;
        else if (ch == '/')
            v = 63;
        else if (ch == '=')
            break;
        else
            return false;
        acc = (acc << 6) | QML_CAST(uint32_t, v), bits += 6;
        if (bits >= 8)
            bits -= 8, out.push_back(QML_CAST(char, (acc >> bits) & 0xFFu));
    }
    return true;
}

//------------------------------------------------------------
//Func : byte_level_text
//raw bytes as GPT-2 byte-level text (bytes_to_unicode: printable Latin-1 bytes as themselves, the others from U+0100 on)
//  in: b — bytes; out (out) — UTF-8 text
// out: none
//------------------------------------------------------------
void byte_level_text(const std::string & b, std::string & out)
{
    out.clear();
    for (unsigned char c : b)
    {
        uint32_t cp = c;
        if (!((c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE)))
        {
            // the n-th byte outside the printable ranges maps to U+0100 + n
            uint32_t n = 0;
            for (uint32_t x = 0; x < c; x++)
                n += !((x >= 0x21 && x <= 0x7E) || (x >= 0xA1 && x <= 0xAC) || (x >= 0xAE));
            cp = 0x100 + n;
        }
        if (cp < 0x80)
            out.push_back(QML_CAST(char, cp));
        else
            out.push_back(QML_CAST(char, 0xC0 | (cp >> 6))), out.push_back(QML_CAST(char, 0x80 | (cp & 0x3F)));
    }
}

//------------------------------------------------------------
//Func : tekken_files
//a Mistral tekken.json (tiktoken ranks of byte sequences after the special tokens) as the Hugging Face tokenizer.json and
//tokenizer_config.json the loader reads: ids 0 .. n_special - 1 the special tokens, n_special + rank the vocabulary (byte-level
//text); each merge of a token from the tiktoken ranks (the token's bytes merged by rank below its own until two parts remain,
//as the Hugging Face tiktoken conversion); <s> BOS (added), </s> EOS
//  in: tk_text — tekken.json; tok (out), tc (out) — tokenizer.json and tokenizer_config.json texts
// out: QML_OK, QML_E_FORMAT
//------------------------------------------------------------
qml_status_t tekken_files(const std::string & tk_text, std::string & tok, std::string & tc)
{
    qml_json_t tk;
    std::string err;
    if (!qml_json_parse(tk_text.data(), tk_text.size(), &tk, &err))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "tekken.json: %s", err.c_str());
    const qml_json_t * cfg = tk.get("config"), * voc = tk.get("vocab"), * spc = tk.get("special_tokens");
    int64_t n_all = 0, n_spec = 0;
    if (!cfg || !voc || voc->kind != qml_json_t::ARR || !spc || spc->kind != qml_json_t::ARR ||
        !qml_json_int(cfg->get("default_vocab_size"), 1, 1 << 24, &n_all) || !qml_json_int(cfg->get("default_num_special_tokens"), 1, 1 << 20, &n_spec) ||
        n_spec >= n_all || QML_CAST(int64_t, spc->arr.size()) < n_spec)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "tekken.json: config, vocab and special_tokens");
    const size_t n_reg = std::min<size_t>(voc->arr.size(), QML_CAST(size_t, n_all - n_spec));
    std::vector<std::string> bytes(n_reg);
    std::map<std::string, int64_t> rank_of;
    for (size_t i = 0; i < n_reg; i++)
    {
        const qml_json_t & e = voc->arr[i];
        const qml_json_t * b = e.get("token_bytes");
        int64_t r = -1;
        if (!b || b->kind != qml_json_t::STR || !qml_json_int(e.get("rank"), 0, QML_CAST(int64_t, n_reg) - 1, &r) || !base64_bytes(b->str, bytes[QML_CAST(size_t, r)]))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "tekken.json: vocab entry %zu", i);
        rank_of[bytes[QML_CAST(size_t, r)]] = r;
    }
    tok = "{\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{";
    std::string t;
    for (size_t r = 0; r < n_reg; r++)
    {
        byte_level_text(bytes[r], t);
        if (r)
            tok += ',';
        qml_json_escape(tok, t.data(), t.size());
        tok += ':' + std::to_string(n_spec + QML_CAST(int64_t, r));
    }
    tok += "},\"merges\":[";
    bool first = true;
    std::vector<std::string> parts;
    for (size_t r = 0; r < n_reg; r++)
    {
        const std::string & b = bytes[r];
        if (b.size() < 2)
            continue;
        parts.clear();
        for (char ch : b)
            parts.emplace_back(1, ch);
        while (parts.size() > 2)
        {
            int64_t best = QML_CAST(int64_t, r);
            size_t at = 0;
            for (size_t i = 0; i + 1 < parts.size(); i++)
            {
                const auto it = rank_of.find(parts[i] + parts[i + 1]);
                if (it != rank_of.end() && it->second < best)
                    best = it->second, at = i;
            }
            if (best == QML_CAST(int64_t, r))
                break;
            parts[at] += parts[at + 1];
            parts.erase(parts.begin() + QML_CAST(std::ptrdiff_t, at) + 1);
        }
        if (parts.size() != 2)
            continue;                                    // not reachable by merges below its rank (tiktoken: none)
        std::string a, c;
        byte_level_text(parts[0], a), byte_level_text(parts[1], c);
        if (!first)
            tok += ',';
        first = false;
        const std::string m = a + " " + c;
        qml_json_escape(tok, m.data(), m.size());
    }
    tok += "]},\"added_tokens\":[";
    for (int64_t i = 0; i < n_spec; i++)
    {
        const qml_json_t * s = spc->arr[QML_CAST(size_t, i)].get("token_str");
        if (!s || s->kind != qml_json_t::STR)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "tekken.json: special token %lld", QML_CAST(long long, i));
        tok += std::string(i ? "," : "") + "{\"id\":" + std::to_string(i) + ",\"content\":";
        qml_json_escape(tok, s->str.data(), s->str.size());
        tok += ",\"special\":true}";
    }
    tok += "]}";
    tc = "{\"bos_token\":\"<s>\",\"eos_token\":\"</s>\",\"add_bos_token\":true}";
    return QML_OK;
}

//------------------------------------------------------------
//Func : mistral_config
//a Mistral params.json (hybrid_layer_pattern, gdp, moe, residual: Mistral 5) as the config.json the loader reads: the common
//Hugging Face keys, architectures Mistral5ForCausalLM, and the model's own values under mistral5_* keys (the spec's rules and
//the executor read them, qml_model_ops_t.get_meta_str): mistral5_mixers one character a block (M gated delta product, *
//attention), mistral5_ffns (n none, d dense, e mixture of experts)
//  in: p_text — params.json; mtp — the MTP layer too (qml_model_params_t.mtp); cfg (out) — config.json text
// out: QML_OK, QML_E_FORMAT, QML_E_UNSUPPORTED
//------------------------------------------------------------
qml_status_t mistral_config(const std::string & p_text, bool mtp, std::string & cfg)
{
    qml_json_t p;
    std::string err;
    if (!qml_json_parse(p_text.data(), p_text.size(), &p, &err))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "params.json: %s", err.c_str());
    const qml_json_t * pat = p.get("hybrid_layer_pattern"), * gdp = p.get("gdp"), * moe = p.get("moe"), * res = p.get("residual");
    const qml_json_t * wide = res ? res->get("wide_residual") : nullptr;
    if (!pat || pat->kind != qml_json_t::STR || !gdp || !moe || !wide)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "params.json: only Mistral 5 (hybrid_layer_pattern, gdp, moe, wide residual)");
    std::string mixers, ffns;
    for (char ch : pat->str)
        if (ch == 'M' || ch == '*')
            mixers += ch, ffns += 'n';
        else if ((ch == '-' || ch == 'E') && !ffns.empty() && ffns.back() == 'n')
            ffns.back() = ch == 'E' ? 'e' : 'd';
        else
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "params.json: hybrid_layer_pattern at '%c'", ch);
    const qml_json_t * decay = gdp->get("decay"), * ret = wide->get("retention");
    const auto n = [](const qml_json_t * o, const char * k, double d) {
        const qml_json_t * v = o ? o->get(k) : nullptr;
        return v && v->kind == qml_json_t::NUM ? v->num : d;
    };
    const auto num_s = [](double v) {
        char b[48];
        snprintf(b, sizeof b, "%.17g", v);
        return std::string(b);
    };
    const qml_json_t * tie = p.get("tied_embeddings");
    cfg = "{\"architectures\":[\"Mistral5ForCausalLM\"]";
    cfg += ",\"hidden_size\":" + num_s(n(&p, "dim", 0)) + ",\"num_hidden_layers\":" + std::to_string(mixers.size());
    cfg += ",\"num_attention_heads\":" + num_s(n(&p, "n_heads", 0)) + ",\"num_key_value_heads\":" + num_s(n(&p, "n_kv_heads", 0));
    cfg += ",\"head_dim\":" + num_s(n(&p, "head_dim", 0)) + ",\"intermediate_size\":" + num_s(n(&p, "hidden_dim", 0));
    cfg += ",\"rms_norm_eps\":" + num_s(n(&p, "norm_eps", 1e-5)) + ",\"vocab_size\":" + num_s(n(&p, "vocab_size", 0));
    cfg += ",\"rope_theta\":" + num_s(n(&p, "rope_theta", 10000.0)) + ",\"max_position_embeddings\":" + num_s(n(&p, "max_position_embeddings", 0));
    cfg += std::string(",\"tie_word_embeddings\":") + (tie && tie->kind == qml_json_t::BOOL && tie->b ? "true" : "false");
    cfg += ",\"mistral5_mixers\":\"" + mixers + "\",\"mistral5_ffns\":\"" + ffns + "\"";
    cfg += ",\"mistral5_gdp_qk_heads\":" + num_s(n(gdp, "n_qk_heads", 0)) + ",\"mistral5_gdp_v_heads\":" + num_s(n(gdp, "n_v_heads", 0));
    cfg += ",\"mistral5_gdp_qk_dim\":" + num_s(n(gdp, "qk_head_dim", 0)) + ",\"mistral5_gdp_v_dim\":" + num_s(n(gdp, "v_head_dim", 0));
    cfg += ",\"mistral5_gdp_conv\":" + num_s(n(gdp, "conv_kernel_size", 0)) + ",\"mistral5_gdp_steps\":" + num_s(n(gdp, "num_householder", 1));
    // lower_bound null (Nano): no bound
    cfg += ",\"mistral5_gdp_decay_floor\":" + num_s(n(decay, "lower_bound", decay && decay->get("lower_bound") ? -FLT_MAX : 0.0));
    // the routing bias added to the logits (Flash) or to their sigmoid (Nano): named only for the second (the text is part of the
    // weight image's name)
    const qml_json_t * bs = moe->get("router_bias_space");
    if (bs && bs->kind == qml_json_t::STR && bs->str == "score")
        cfg += ",\"mistral5_bias_score\":1";
    cfg += ",\"mistral5_streams\":" + num_s(n(wide, "num_residuals", 1)) + ",\"mistral5_max_forget\":" + num_s(n(ret, "max_forget", 0));
    cfg += ",\"mistral5_experts\":" + num_s(n(moe, "num_experts", 0)) + ",\"mistral5_experts_used\":" + num_s(n(moe, "num_experts_per_tok", 0));
    cfg += ",\"mistral5_expert_ff\":" + num_s(n(moe, "expert_hidden_dim", 0)) + ",\"mistral5_latent\":" + num_s(n(moe, "expert_latent_dim", 0));
    cfg += ",\"mistral5_routed_scale\":" + num_s(n(moe, "routed_scale", 1)) + ",\"mistral5_clamp\":" + num_s(n(&p, "squared_relu_tanh_clamp_scale", 0));
    // the MTP layer the runner takes: one, an expert layer without the shortcut read, its input's two parts normed apart (in the
    // text only when asked for: the text is part of the weight image's name)
    const qml_json_t * mt = p.get("mtp"), * mm = mt ? mt->get("is_moe") : nullptr, * ms = mt ? mt->get("norm_strategy") : nullptr,
                     * sc = mt ? mt->get("shortcut_moe") : nullptr;
    const bool mtp_ok = mm && mm->kind == qml_json_t::BOOL && mm->b && ms && ms->kind == qml_json_t::STR && ms->str == "megatron" &&
                        !(sc && sc->kind == qml_json_t::BOOL && sc->b) && QML_CAST(int, n(mt, "n_layers", 0)) == 1 && mixers.size() < 64;
    if (mtp && mtp_ok)
        cfg += ",\"mistral5_mtp_layers\":1";
    // the sparse attention's indexer: the KV rows a query reads past mistral5_idx_topk rows of context
    const qml_json_t * dsa = p.get("dsa");
    if (dsa && dsa->kind == qml_json_t::OBJ)
        cfg += ",\"mistral5_idx_heads\":" + num_s(n(dsa, "n_heads", 0)) + ",\"mistral5_idx_dim\":" + num_s(n(dsa, "head_dim", 0)) +
               ",\"mistral5_idx_topk\":" + num_s(n(dsa, "topk", 0));
    cfg += "}";
    return QML_OK;
}


//------------------------------------------------------------
//Func : num
//  in: j — object; key; def
// out: number member or def
//------------------------------------------------------------
double num(const qml_json_t & j, const char * key, double def)
{
    const qml_json_t * v = j.get(key);
    return v && v->kind == qml_json_t::NUM ? v->num : def;
}

//------------------------------------------------------------
//Func : unum
//an unsigned setting of a model's config (checked before the conversion; absent or outside [0, 2^32) = def)
//  in: j — object; key; def
// out: value
//------------------------------------------------------------
uint32_t unum(const qml_json_t & j, const char * key, uint32_t def)
{
    int64_t x = def;
    return qml_json_int(j.get(key), 0, UINT32_MAX, &x) ? QML_CAST(uint32_t, x) : def;
}

//------------------------------------------------------------
//Func : tok_id
//a token id from a model's JSON (checked before any conversion: the files are not trusted)
//  in: v — value (may be NULL); def — when absent or out of [-1, 2^24)
// out: id
//------------------------------------------------------------
int32_t tok_id(const qml_json_t * v, int32_t def)
{
    int64_t x = def;
    return qml_json_int(v, -1, (1 << 24) - 1, &x) ? QML_CAST(int32_t, x) : def;
}

//------------------------------------------------------------
//Func : dtype_size
//  in: d — qml_dtype_t
// out: bytes per element, 0 for unsupported
//------------------------------------------------------------
size_t dtype_size(qml_dtype_t d)
{
    switch (d)
    {
    case QML_DTYPE_F32: return 4;
    case QML_DTYPE_F16:
    case QML_DTYPE_BF16: return 2;
    case QML_DTYPE_F8_E4M3:
    case QML_DTYPE_U8: return 1;
    case QML_DTYPE_UNKNOWN: case QML_DTYPE_F8_E5M2: case QML_DTYPE_I8: case QML_DTYPE_I16: case QML_DTYPE_I32:
    case QML_DTYPE_I64: case QML_DTYPE_BOOL: case QML_DTYPE_Q4_0: case QML_DTYPE_Q4_1: case QML_DTYPE_Q5_0:
    case QML_DTYPE_Q5_1: case QML_DTYPE_Q8_0: case QML_DTYPE_Q2_K: case QML_DTYPE_Q3_K: case QML_DTYPE_Q4_K:
    case QML_DTYPE_Q5_K: case QML_DTYPE_Q6_K: case QML_DTYPE_IQ4_NL: case QML_DTYPE_MXFP4: case QML_DTYPE_IQ2_XXS:
    case QML_DTYPE_IQ2_XS: case QML_DTYPE_IQ3_XXS: case QML_DTYPE_IQ1_S: case QML_DTYPE_IQ3_S: case QML_DTYPE_IQ2_S:
    case QML_DTYPE_IQ4_XS: case QML_DTYPE_IQ1_M: case QML_DTYPE_TQ1_0: case QML_DTYPE_TQ2_0: case QML_DTYPE_MXFP8: case QML_DTYPE_NVFP4:
    case QML_DTYPE_E8FP4: case QML_DTYPE_NVFP4_LR:
    default: return 0;
    }
}

//------------------------------------------------------------
//Func : row_bytes
//  in: d — dtype of a stored row; cols
// out: bytes of one row (Q8_0 / MXFP4 / NVFP4: blocks of 32 values, 34 / 17 / 18 bytes each; MXFP8: the cols / 32 E8M0 scales up to a
//      multiple of 16 bytes, then the cols E4M3 values)
//------------------------------------------------------------
uint64_t row_bytes(qml_dtype_t d, int64_t cols)
{
    if (d == QML_DTYPE_Q8_0)
        return QML_CAST(uint64_t, cols / 32) * 34;
    if (d == QML_DTYPE_MXFP8)
        return QML_CAST(uint64_t, (cols / 32 + 15) / 16 * 16 + cols);
    if (d == QML_DTYPE_MXFP4)
        return QML_CAST(uint64_t, cols / 32) * 17;
    if (d == QML_DTYPE_NVFP4)
        return QML_CAST(uint64_t, cols / 32) * 18;
    if (d == QML_DTYPE_E8FP4)
        return QML_CAST(uint64_t, cols / 4 + cols / 64 + 16);
    if (d == QML_DTYPE_NVFP4_LR)
        return QML_CAST(uint64_t, cols / 2 + cols / 16 + 140);
    return QML_CAST(uint64_t, cols) * dtype_size(d);
}

//------------------------------------------------------------
//Func : f8e4m3
//  in: b — FP8 E4M3 (fn: no infinity, 0x7f / 0xff = NaN)
// out: value
//------------------------------------------------------------
float f8e4m3(uint8_t b)
{
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 15 && m == 7)
        v = NAN;
    else if (e == 0)
        v = ldexpf(QML_CAST(float, m) / 8.0f, -6);
    else
        v = ldexpf(1.0f + QML_CAST(float, m) / 8.0f, e - 7);
    return s ? -v : v;
}

//------------------------------------------------------------
//Func : bf16_of
//  in: f — value
// out: bf16 bits, round to nearest even (NaN: quiet, high bits kept)
//------------------------------------------------------------
uint16_t bf16_of(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return QML_CAST(uint16_t, (u >> 16) | 64);
    return QML_CAST(uint16_t, (u + (0x7FFFu + ((u >> 16) & 1))) >> 16);
}

//------------------------------------------------------------
//Func : quantize_q8_0
//Q8_0 blocks of 32 values: scale d = max |x| / 127 stored as fp16, codes round(x / d)
//  in: src — F32, n (a multiple of 32); dst (out) — n / 32 blocks of 34 bytes
// out: none
//------------------------------------------------------------
void quantize_q8_0(const float * src, size_t n, void * dst)
{
    uint8_t * b = QML_PTR_CAST(uint8_t *, dst);
    for (size_t i = 0; i < n; i += 32, b += 34)
    {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++)
            amax = std::max(amax, fabsf(src[i + QML_CAST(size_t, j)]));
        const float d = amax / 127.0f, id = QML_FLOAT_NOT_EQ(d, 0.0f) ? 1.0f / d : 0.0f;
        const uint16_t dh = qml_cpu_f32_to_f16(d);
        memcpy(b, &dh, 2);
        for (int j = 0; j < 32; j++)
            b[2 + j] = QML_CAST(uint8_t, QML_CAST(int8_t, roundf(src[i + QML_CAST(size_t, j)] * id)));
    }
}

//------------------------------------------------------------
//Func : to_f32_row
//  in: src, dtype, n; dst (out) — F32
// out: none
//------------------------------------------------------------
void to_f32_row(const void * src, qml_dtype_t dtype, size_t n, float * dst)
{
    if (dtype == QML_DTYPE_F8_E4M3)
    {
        static float lut[256];
        static bool init = false;
        if (!init)
        {
            for (int i = 0; i < 256; i++)
                lut[i] = f8e4m3(QML_CAST(uint8_t, i));
            init = true;
        }
        for (size_t i = 0; i < n; i++)
            dst[i] = lut[(QML_PTR_CAST(const uint8_t *, src))[i]];
    }
    else if (dtype == QML_DTYPE_F32)
        memcpy(dst, src, n * 4);
    else if (dtype == QML_DTYPE_F16)
        for (size_t i = 0; i < n; i++)
            dst[i] = qml_cpu_f16_to_f32((QML_PTR_CAST(const uint16_t *, src))[i]);
    else
        for (size_t i = 0; i < n; i++)
        {
            const uint32_t u = QML_CAST(uint32_t, (QML_PTR_CAST(const uint16_t *, src))[i]) << 16;
            memcpy(dst + i, &u, 4);
        }
}

//------------------------------------------------------------
//Func : from_f32_row
//  in: src — F32; dtype — target; n; dst (out)
// out: none
//------------------------------------------------------------
void from_f32_row(const float * src, qml_dtype_t dtype, size_t n, void * dst)
{
    if (dtype == QML_DTYPE_Q8_0)
        quantize_q8_0(src, n, dst);
    else if (dtype == QML_DTYPE_F32)
        memcpy(dst, src, n * 4);
    else if (dtype == QML_DTYPE_F16)
        for (size_t i = 0; i < n; i++)
            (QML_PTR_CAST(uint16_t *, dst))[i] = qml_cpu_f32_to_f16(src[i]);
    else
        for (size_t i = 0; i < n; i++)
            (QML_PTR_CAST(uint16_t *, dst))[i] = bf16_of(src[i]);
}

//------------------------------------------------------------
//Func : st_priv
//  in: m — safetensors model
// out: loader state
//------------------------------------------------------------
priv_t * st_priv(qml_model_base_t * m)
{
    return QML_PTR_CAST(priv_t *, (QML_PTR_CAST(qml_st_model_t *, m))->priv);
}

//------------------------------------------------------------
//Func : st_close
//  in: m — model
// out: none
//------------------------------------------------------------
void st_close(qml_model_base_t * m)
{
    qml_st_model_t * s = QML_PTR_CAST(qml_st_model_t *, m);
    priv_t * p = QML_PTR_CAST(priv_t *, s->priv);
    if (p)
    {
        if (p->img_map)
            munmap(p->img_map, p->img_size);
        if (p->img_fd >= 0)
            close(p->img_fd);
        for (size_t i = 0; i < p->shard_map.size(); i++)
            if (p->shard_map[i])
                munmap(p->shard_map[i], p->shard_size[i]);
        for (int fd : p->shard_fd)
            if (fd >= 0)
                close(fd);
        delete p;
    }
    free(s->config_json);
    free(s->tokenizer_json);
    free(s->tokenizer_config);
    free(s->chat_template);
    free(s->base.tensors);
    free(s);
}

//------------------------------------------------------------
//Func : st_map_tensor
//  in: m; idx; out_bytes (out, may be NULL)
// out: pointer into the image map (image model), NULL otherwise
//------------------------------------------------------------
const void * st_map_tensor(qml_model_base_t * m, uint32_t idx, uint64_t * out_bytes)
{
    priv_t * p = st_priv(m);
    if (!p->image || !p->img_map || idx >= m->n_tensors)
        return nullptr;
    if (out_bytes)
        *out_bytes = m->tensors[idx].n_bytes;
    return QML_PTR_CAST(const uint8_t *, p->img_map) + m->tensors[idx].file_offset;
}

//------------------------------------------------------------
//Func : read_cols
//one source matrix stored [in, out] into the target rows (src_t col_width / col_first): k_rows target rows per walk over
//the source rows; the dtype converted as read_rows does, no other transform
//  in: p — loader; s — source (shape = the target's rows, cols); d — target descriptor (dtype); dst (out)
// out: QML_OK
//------------------------------------------------------------
qml_status_t read_cols(priv_t * p, const src_t & s, const qml_tensor_desc_t & d, uint8_t * dst)
{
    const uint8_t * base = QML_PTR_CAST(const uint8_t *, p->shard_map[s.shard]) + s.offset;
    const int64_t rows = s.shape[0], cols = s.shape[1];
    const int64_t k_rows = 32;
    const size_t ss = dtype_size(s.dtype);
    const uint64_t drow = row_bytes(QML_CAST(qml_dtype_t, d.dtype), cols);
    const bool same = s.dtype == QML_CAST(qml_dtype_t, d.dtype);
    std::vector<uint8_t> blk(same ? 0 : QML_CAST(size_t, k_rows * cols) * ss);
    std::vector<float> row(same ? 0 : QML_CAST(size_t, cols));
    for (int64_t r0 = 0; r0 < rows; r0 += k_rows)
    {
        const int64_t nb = std::min(k_rows, rows - r0);
        // the same dtype: straight into the target rows (their row length is cols x ss)
        uint8_t * to = same ? dst + QML_CAST(uint64_t, r0) * drow : blk.data();
        for (int64_t c = 0; c < cols; c++)
        {
            const uint8_t * in = base + (QML_CAST(uint64_t, c) * QML_CAST(uint64_t, s.col_width) + QML_CAST(uint64_t, s.col_first + r0)) * ss;
            if (ss == 2)
                for (int64_t b = 0; b < nb; b++)
                    memcpy(to + (QML_CAST(size_t, b * cols + c) << 1), in + (QML_CAST(size_t, b) << 1), 2);
            else
                for (int64_t b = 0; b < nb; b++)
                    memcpy(to + QML_CAST(size_t, b * cols + c) * ss, in + QML_CAST(size_t, b) * ss, ss);
        }
        if (!same)
            for (int64_t b = 0; b < nb; b++)
            {
                to_f32_row(blk.data() + QML_CAST(size_t, b * cols) * ss, s.dtype, QML_CAST(size_t, cols), row.data());
                from_f32_row(row.data(), QML_CAST(qml_dtype_t, d.dtype), QML_CAST(size_t, cols), dst + QML_CAST(uint64_t, r0 + b) * drow);
            }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : read_nvfp4
//one ModelOpt NVFP4 matrix into QML_TENSOR_T_NVFP4 blocks: per 32 values the E4M3 scales of its two 16-value halves, then
//16 bytes whose low nibbles are values 0..15 and high nibbles 16..31 (the same codes and scale bytes, reordered)
//  in: p — loader; s — source (shape: rows, logical cols; nvfp4); dst (out)
// out: QML_OK
//------------------------------------------------------------
qml_status_t read_nvfp4(priv_t * p, const src_t & s, uint8_t * dst)
{
    const uint8_t * w = QML_PTR_CAST(const uint8_t *, p->shard_map[s.shard]) + s.offset;
    const uint8_t * sc = QML_PTR_CAST(const uint8_t *, p->shard_map[QML_CAST(size_t, s.scale_shard)]) + s.scale_offset;
    const int64_t rows = s.shape[0], cols = s.shape[1], nb = cols / 32;
    for (int64_t r = 0; r < rows; r++)
    {
        const uint8_t * wr = w + QML_CAST(uint64_t, r) * QML_CAST(uint64_t, cols / 2);
        const uint8_t * sr = sc + QML_CAST(uint64_t, r) * QML_CAST(uint64_t, cols / 16);
        uint8_t * o = dst + QML_CAST(uint64_t, r) * QML_CAST(uint64_t, nb) * 18;
        for (int64_t b = 0; b < nb; b++, o += 18)
        {
            o[0] = sr[2 * b], o[1] = sr[2 * b + 1];
            for (int j = 0; j < 16; j++)
            {
                const uint8_t lo = wr[16 * b + j / 2] >> (4 * (j & 1)), hi = wr[16 * b + 8 + j / 2] >> (4 * (j & 1));
                o[2 + j] = QML_CAST(uint8_t, (lo & 0xF) | ((hi & 0xF) << 4));
            }
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : read_sub
//a SubFP4 matrix (src_t.sub) into the target: E8 codes packed for the kernels (the rows of the parts one after another), Q8_0
//blocks, or the output matrix's NVFP4 and low-rank part packed (times mul)
//  in: p — loader; s — source, or its parts; d — target descriptor; dst (out)
// out: QML_OK
//------------------------------------------------------------
qml_status_t read_sub(priv_t * p, const src_t & s, const qml_tensor_desc_t & d, uint8_t * dst)
{
    const uint64_t n = QML_CAST(uint64_t, d.ne[1]);
    const uint32_t k = QML_CAST(uint32_t, d.ne[0]);
    const src_t & s0 = s.parts.empty() ? s : s.parts[0];
    const size_t np = s.parts.empty() ? 1 : s.parts.size();
    if (s0.sub == src_t::SUB_E8)
    {
        memset(dst, 0, d.n_bytes);
        uint64_t r = 0;
        for (size_t j = 0; j < np; j++)
        {
            const src_t & x = s.parts.empty() ? s : s.parts[j];
            const uint16_t * c = QML_PTR_CAST(const uint16_t *, QML_PTR_CAST(const uint8_t *, p->shard_map[x.shard]) + x.offset);
            for (int64_t i = 0; i < x.shape[0]; i++, r++)
            {
                const uint64_t from = QML_CAST(uint64_t, x.perm_rows.empty() ? i : x.perm_rows[QML_CAST(size_t, i)]);
                float a;
                memcpy(&a, x.aux[1] + from * 4, 4);
                qml_e8fp4_pack(c + from * (k / 8), QML_PTR_CAST(const uint16_t *, x.aux[0]) + from * (k / 128), a, QML_PTR_CAST(const int8_t *, x.aux[2]), r, n, k, dst);
            }
        }
        return QML_OK;
    }
    const uint8_t * w = QML_PTR_CAST(const uint8_t *, p->shard_map[s.shard]) + s.offset;
    if (s.sub == src_t::SUB_Q8)
    {
        for (uint64_t b = 0; b < n * (k / 32); b++)
            memcpy(dst + b * 34, s.aux[0] + b * 2, 2), memcpy(dst + b * 34 + 2, w + b * 32, 32);
        return QML_OK;
    }
    memset(dst, 0, d.n_bytes);
    for (uint64_t r = 0; r < n; r++)
    {
        float a;
        memcpy(&a, s.aux[1] + r * 4, 4);
        qml_nvfp4_lr_pack(w + r * (k / 2), s.aux[0] + r * (k / 16), a, s.aux[2] + r * 128, s.aux[3], s.mul, r, n, k, dst);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : read_rows
//one source tensor converted (permute, FP8 scale, Gemma +1, dtype) into the target rows
//  in: p — loader; s — source; d — target descriptor (dtype, role, xform); dst (out)
// out: QML_OK
//------------------------------------------------------------
qml_status_t read_rows(priv_t * p, const src_t & s, const qml_tensor_desc_t & d, uint8_t * dst)
{
    if (s.col_width)
        return read_cols(p, s, d, dst);
    if (s.nvfp4)
        return read_nvfp4(p, s, dst);
    const uint8_t * base = QML_PTR_CAST(const uint8_t *, p->shard_map[s.shard]) + s.offset;
    // rows of the row-major source (a 1-D tensor is one row)
    const int64_t nrows = s.n_dims == 1 ? 1 : s.shape[0];
    int64_t cols = s.n_dims == 1 ? s.shape[0] : 1;
    for (int k = 1; k < s.n_dims; k++)
        cols *= s.shape[k];
    const size_t ss = dtype_size(s.dtype);
    const int64_t ocols = s.pick ? cols / 2 : cols;          // gpt-oss gate_up bias: every 2nd column
    const uint64_t drow = row_bytes(QML_CAST(qml_dtype_t, d.dtype), ocols);
    std::vector<float> row(QML_CAST(size_t, cols));
    const uint8_t * scales = s.scale_shard >= 0 ? QML_PTR_CAST(const uint8_t *, p->shard_map[QML_CAST(size_t, s.scale_shard)]) + s.scale_offset : nullptr;
    // llama Q / K: HF row order -> GGUF order (convert_hf_to_gguf permute):
    // out[h*2*half + 2*i + s] = in[h*2*half + s*half + i]
    const uint32_t heads = d.xform == QML_XFORM_PERMUTE_QK ? (d.role == QML_ROLE_ATTN_Q ? p->permute_heads_q : p->permute_heads_k) : 0;
    const int64_t per = heads ? nrows / heads : 0, half = per / 2;
    for (int64_t r = 0; r < nrows; r++)
    {
        int64_t from = s.perm_rows.empty() ? r : s.perm_rows[QML_CAST(size_t, r)];
        if (heads)
        {
            const int64_t h = r / per, rem = r % per, i = rem / 2, sp = rem % 2;
            from = h * per + sp * half + i;
        }
        const uint8_t * in = base + QML_CAST(uint64_t, from) * QML_CAST(uint64_t, cols) * ss;
        uint8_t * out = QML_PTR_CAST(uint8_t *, dst) + QML_CAST(uint64_t, r) * drow;
        if (d.dtype == QML_DTYPE_MXFP8)
        {
            // MXFP8 kept (QML_TENSOR_T_MXFP8 rows): the row's E8M0 bytes, zero bytes up to a multiple of 16, then its E4M3 bytes
            // as stored (no value changed)
            const size_t ns = QML_CAST(size_t, cols / 32), sp = (ns + 15) / 16 * 16;
            memcpy(out, scales + QML_CAST(uint64_t, from) * ns, ns);
            memset(out + ns, 0, sp - ns);
            memcpy(out + sp, in, QML_CAST(size_t, cols));
        }
        else if (s.dtype == QML_CAST(qml_dtype_t, d.dtype) && !scales && !s.add_one && !s.pick && !s.neg_exp && s.perm_cols.empty() &&
                 s.rms_eps <= 0.0f && QML_FLOAT_EQ(s.mul, 1.0f))
            memcpy(out, in, QML_CAST(size_t, cols) * ss);
        else
        {
            to_f32_row(in, s.dtype, QML_CAST(size_t, cols), row.data());
            if (!s.perm_cols.empty())
            {
                std::vector<float> t(row);
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] = t[QML_CAST(size_t, s.perm_cols[QML_CAST(size_t, c)])];
            }
            if (s.neg_exp)
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] = -QML_CAST(float, exp(QML_CAST(double, row[QML_CAST(size_t, c)])));
            if (s.add_one)
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] += 1.0f;
            if (s.rms_eps > 0.0f)
            {
                double sq = 0.0;
                for (int64_t c = 0; c < cols; c++)
                    sq += QML_CAST(double, row[QML_CAST(size_t, c)]) * QML_CAST(double, row[QML_CAST(size_t, c)]);
                const float inv = powf(QML_CAST(float, sq / QML_CAST(double, cols)) + s.rms_eps, -0.5f);
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] *= inv;
            }
            if (QML_FLOAT_NOT_EQ(s.mul, 1.0f))
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] *= s.mul;
            if (scales && s.scale_block)
            {
                const uint8_t * sb = scales + QML_CAST(uint64_t, from) * QML_CAST(uint64_t, cols / s.scale_block);
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] = ldexpf(row[QML_CAST(size_t, c)], QML_CAST(int, sb[c / s.scale_block]) - 127);
            }
            else if (scales)
            {
                float sc;
                to_f32_row(scales + (s.tensor_scale ? 0 : QML_CAST(uint64_t, from) * dtype_size(s.scale_dtype)), s.scale_dtype, 1, &sc);
                for (int64_t c = 0; c < cols; c++)
                    row[QML_CAST(size_t, c)] *= sc;
            }
            if (s.pick)
                for (int64_t c = 0; c < ocols; c++)
                    row[QML_CAST(size_t, c)] = row[QML_CAST(size_t, 2 * c + s.pick - 1)];
            from_f32_row(row.data(), QML_CAST(qml_dtype_t, d.dtype), QML_CAST(size_t, ocols), out);
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : read_mxfp4
//MXFP4 expert blocks of the checkpoint into the kernels' block layout (model/common/qml_mxfp4)
//  in: p — loader; s — blocks [E, R, NB, 16] with scales [E, R, NB]; dst (out) — [E, R or R/2, NB x 17]
// out: QML_OK
//------------------------------------------------------------
qml_status_t read_mxfp4(priv_t * p, const src_t & s, uint8_t * dst)
{
    const uint8_t * blk = QML_PTR_CAST(const uint8_t *, p->shard_map[s.shard]) + s.offset;
    const uint8_t * scl = QML_PTR_CAST(const uint8_t *, p->shard_map[QML_CAST(size_t, s.scale_shard)]) + s.scale_offset;
    qml_mxfp4_repack(blk, scl, s.shape[0], s.shape[1], s.shape[2], s.pick, dst);
    return QML_OK;
}

//------------------------------------------------------------
//Func : st_read_tensor
//image model: the stored bytes; source model: converted (permute, dtype) into the target layout
//  in: m; idx; dst, dst_bytes
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t st_read_tensor(qml_model_base_t * m, uint32_t idx, void * dst, uint64_t dst_bytes)
{
    priv_t * p = st_priv(m);
    const qml_tensor_desc_t & d = m->tensors[idx];
    if (dst_bytes < d.n_bytes)
        return QML_ERR_INVALID_ARG;
    if (p->image)
    {
        uint64_t done = 0;
        while (done < d.n_bytes)
        {
            const ssize_t r = pread(p->img_fd, QML_PTR_CAST(uint8_t *, dst) + done, d.n_bytes - done, QML_CAST(off_t, d.file_offset + done));
            if (r <= 0)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "image read of %s", d.name);
            done += QML_CAST(uint64_t, r);
        }
        return QML_OK;
    }
    const src_t & s = p->src[idx];
    if (!s.gen.empty())
    {
        from_f32_row(s.gen.data(), QML_CAST(qml_dtype_t, d.dtype), s.gen.size(), dst);
        return QML_OK;
    }
    if (s.mxfp4)
        return read_mxfp4(p, s, QML_PTR_CAST(uint8_t *, dst));
    if (s.sub || (!s.parts.empty() && s.parts[0].sub))
        return read_sub(p, s, d, QML_PTR_CAST(uint8_t *, dst));
    if (s.parts.empty())
        return read_rows(p, s, d, QML_PTR_CAST(uint8_t *, dst));
    uint8_t * at = QML_PTR_CAST(uint8_t *, dst);
    for (const src_t & part : s.parts)
    {
        if (part.mxfp4)
        {
            // one expert's MXFP4 blocks (Mistral 5: a tensor per expert; shape [1][rows][cols / 32][16])
            read_mxfp4(p, part, at);
            at += QML_CAST(uint64_t, part.shape[1]) * row_bytes(QML_DTYPE_MXFP4, part.shape[2] * 32);
            continue;
        }
        const int64_t cols = part.shape[part.n_dims - 1], rows = part.n_dims == 1 ? 1 : part.shape[0];
        qml_status_t st = read_rows(p, part, d, at);
        if (st != QML_OK)
            return st;
        at += QML_CAST(uint64_t, rows) * row_bytes(QML_CAST(qml_dtype_t, d.dtype), cols);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : st_get_meta_str
//a top-level config.json member as text; the model's recommended sampling under its GGUF names (general.sampling.temp /
//top_p / top_k / min_p) from generation_config.json of the folder (vLLM takes its default sampling from that file; a
//GGUF file carries the same values as general.sampling.*)
//  in: m; key; buf (out), buf_size
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t st_get_meta_str(qml_model_base_t * m, const char * key, char * buf, size_t buf_size)
{
    qml_st_model_t * s = QML_PTR_CAST(qml_st_model_t *, m);
    qml_json_t j, gen;
    if (!s->config_json || !qml_json_parse(s->config_json, strlen(s->config_json), &j, nullptr))
        return QML_ERR_NOT_FOUND;
    const qml_json_t * v = j.get(key);
    static const char * const k_sampling[][2] = { { "general.sampling.temp", "temperature" }, { "general.sampling.top_p", "top_p" },
                                                  { "general.sampling.top_k", "top_k" }, { "general.sampling.min_p", "min_p" } };
    for (const auto & g : k_sampling)
        if (!v && strcmp(key, g[0]) == 0)
        {
            std::string t;
            if (read_text(std::string(s->dir) + "/generation_config.json", t) && qml_json_parse(t.data(), t.size(), &gen, nullptr))
                v = gen.get(g[1]);
        }
    if (!v)
        return QML_ERR_NOT_FOUND;
    if (v->kind == qml_json_t::STR)
        snprintf(buf, buf_size, "%s", v->str.c_str());
    else if (v->kind == qml_json_t::NUM)
        snprintf(buf, buf_size, "%.17g", v->num);
    else if (v->kind == qml_json_t::BOOL)
        snprintf(buf, buf_size, "%s", v->b ? "true" : "false");
    else
        return QML_ERR_NOT_FOUND;
    return QML_OK;
}

//------------------------------------------------------------
//Func : st_chat_template
//  in: m
// out: template text, NULL if none
//------------------------------------------------------------
const char * st_chat_template(qml_model_base_t * m)
{
    return (QML_PTR_CAST(qml_st_model_t *, m))->chat_template;
}

const qml_model_ops_t k_st_ops = { st_close, st_map_tensor, st_read_tensor, st_get_meta_str, st_chat_template, nullptr };

//------------------------------------------------------------
//Func : token_id
//id of a token text in tokenizer.json (added_tokens, then the vocabulary)
//  in: tj — tokenizer.json; text
// out: id, -1 if absent
//------------------------------------------------------------
int32_t token_id(const qml_json_t & tj, const std::string & text)
{
    if (const qml_json_t * at = tj.get("added_tokens"))
        for (const qml_json_t & t : at->arr)
        {
            const qml_json_t * c = t.get("content");
            const qml_json_t * id = t.get("id");
            if (c && id && c->kind == qml_json_t::STR && c->str == text)
                return tok_id(id, -1);
        }
    const qml_json_t * model = tj.get("model");
    const qml_json_t * vocab = model ? model->get("vocab") : nullptr;
    if (vocab)
        for (const auto & kv : vocab->obj)
            if (kv.first == text)
                return tok_id(&kv.second, -1);
    return -1;
}

//------------------------------------------------------------
//Func : token_text
//text of a tokenizer_config.json token entry (a string or {"content": ...})
//  in: v — entry (NULL allowed)
// out: text ("" when absent)
//------------------------------------------------------------
std::string token_text(const qml_json_t * v)
{
    if (!v)
        return "";
    if (v->kind == qml_json_t::STR)
        return v->str;
    const qml_json_t * c = v->get("content");
    return c && c->kind == qml_json_t::STR ? c->str : "";
}

//------------------------------------------------------------
//Func : add_eog
//  in: v — vocabulary info; id
// out: none
//------------------------------------------------------------
void add_eog(qml_vocab_info_t & v, int32_t id)
{
    if (id < 0)
        return;
    for (int i = 0; i < v.n_eog; i++)
        if (v.eog_ids[i] == id)
            return;
    if (v.n_eog < QML_MAX_EOG_IDS)
        v.eog_ids[v.n_eog++] = id;
}

//------------------------------------------------------------
//Type : hf_src_t — config.json as the model spec's rules read it (model/qml_model_spec.h); a key "a.b"
//       is member b of object a
//------------------------------------------------------------
struct hf_src_t : qml_spec_src_t
{
    const qml_json_t & cfg;

    explicit hf_src_t(const qml_json_t & c) : cfg(c) {}

    //Func : at — the value a dotted key names
    //  in: key
    // out: value, NULL when absent
    const qml_json_t * at(const std::string & key) const
    {
        const qml_json_t * v = &cfg;
        size_t a = 0;
        while (v)
        {
            const size_t dot = key.find('.', a);
            v = v->get(key.substr(a, dot == std::string::npos ? std::string::npos : dot - a).c_str());
            if (dot == std::string::npos)
                return v;
            a = dot + 1;
        }
        return nullptr;
    }

    //Func : num — as num() reads it
    //  in: key; out (out)
    // out: true when a number
    bool num(const std::string & key, double * out) const override
    {
        const qml_json_t * v = at(key);
        if (!v || v->kind != qml_json_t::NUM)
            return false;
        *out = v->num;
        return true;
    }

    //Func : u32 — as unum() reads it (a whole number in [0, 2^32))
    //  in: key; out (out)
    // out: true when one
    bool u32(const std::string & key, uint32_t * out) const override
    {
        int64_t x = 0;
        if (!qml_json_int(at(key), 0, UINT32_MAX, &x))
            return false;
        *out = QML_CAST(uint32_t, x);
        return true;
    }

    //Func : nums — a number array
    //  in: key; out (out)
    // out: true when an array (non-numbers read as 0)
    bool nums(const std::string & key, std::vector<double> * out) const override
    {
        const qml_json_t * v = at(key);
        if (!v || v->kind != qml_json_t::ARR)
            return false;
        for (const qml_json_t & x : v->arr)
            out->push_back(x.num);
        return true;
    }

    //Func : strs — a string array (non-strings read as "")
    //  in: key; out (out)
    // out: true when an array
    bool strs(const std::string & key, std::vector<std::string> * out) const override
    {
        const qml_json_t * v = at(key);
        if (!v || v->kind != qml_json_t::ARR)
            return false;
        for (const qml_json_t & x : v->arr)
            out->push_back(x.kind == qml_json_t::STR ? x.str : std::string());
        return true;
    }

    //Func : is_obj
    //  in: key
    // out: true when it names an object
    bool is_obj(const std::string & key) const override
    {
        const qml_json_t * v = at(key);
        return v && v->kind == qml_json_t::OBJ;
    }
};

qml_status_t gemma4_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h);
qml_status_t deepseek2_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h);
qml_status_t raon1_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h);
qml_status_t mistral5_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h);

//------------------------------------------------------------
//Func : lm_config
//the language model's settings of a config.json: its text_config object (Gemma 3 4B+, Gemma 4), its llm_config object
//(SenseNova U1), else the file itself
//  in: cfg — config.json
// out: the object
//------------------------------------------------------------
const qml_json_t & lm_config(const qml_json_t & cfg)
{
    for (const char * k : { "text_config", "llm_config" })
        if (const qml_json_t * o = cfg.get(k))
            if (o->kind == qml_json_t::OBJ)
                return *o;
    return cfg;
}

//------------------------------------------------------------
//Func : fill_meta
//hyper-parameters, vocabulary facts, chat template, pre-tokenizer family from the JSON files
//  in: s — model (dir, config_json, tokenizer_json set); cfg — config.json; tj — tokenizer.json
//  in: tc — tokenizer_config.json (NUL kind when absent)
// out: QML_OK, QML_ERR_UNSUPPORTED (architecture / tokenizer)
//------------------------------------------------------------
qml_status_t fill_meta(qml_st_model_t * s, const qml_json_t & cfg_top, const qml_json_t & tj, const qml_json_t & tc)
{
    qml_model_base_t & b = s->base;
    const qml_json_t * archs = cfg_top.get("architectures");
    std::string an = archs && archs->kind == qml_json_t::ARR && !archs->arr.empty() ? archs->arr[0].str : "";
    snprintf(s->hf_arch, sizeof s->hf_arch, "%s", an.c_str());
    // the model spec named by architectures[0] (src/model/spec)
    const qml_status_t ss = qml_spec_status();
    if (ss != QML_OK)
        return ss;
    const qml_model_spec_t * sp = qml_spec_find(QML_FORMAT_SAFETENSORS, an.c_str());
    if (!sp)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "safetensors: architecture %s (no model spec in src/model/spec)",
                             an.c_str());
    b.spec = sp;
    b.arch = sp->arch;
    // multimodal checkpoints keep the language model's settings in text_config (Gemma 3 4B+) or llm_config (SenseNova U1)
    const qml_json_t & cfg = lm_config(cfg_top);
    qml_hparams_t & h = b.hparams;
    h.n_embd = unum(cfg, "hidden_size", 0);
    h.n_layer = unum(cfg, "num_hidden_layers", 0);
    h.n_head = unum(cfg, "num_attention_heads", 0);
    h.n_head_kv = unum(cfg, "num_key_value_heads", h.n_head);
    const uint32_t hd = unum(cfg, "head_dim", h.n_head ? h.n_embd / h.n_head : 0);
    h.head_dim_k = h.head_dim_v = hd;
    h.n_ff = unum(cfg, "intermediate_size", 0);
    h.norm_eps = QML_CAST(float, num(cfg, "rms_norm_eps", 1e-5));
    h.rope_freq_base = QML_CAST(float, num(cfg, "rope_theta", 10000.0));
    h.rope_freq_scale = 1.0f;
    h.yarn_attn_factor = 1.0f;                              // the GGUF loader's default
    if (const qml_json_t * rs = cfg.get("rope_scaling"))
        if (rs->kind == qml_json_t::OBJ)
        {
            const qml_json_t * t = rs->get("rope_type") ? rs->get("rope_type") : rs->get("type");
            if (t && t->kind == qml_json_t::STR && t->str == "linear")
                h.rope_freq_scale = 1.0f / QML_CAST(float, num(*rs, "factor", 1.0));
            if (t && t->kind == qml_json_t::STR && t->str == "yarn")
            {
                // as the GGUF loader reads rope.scaling.* (convert_hf_to_gguf writes these keys)
                h.rope_freq_scale = 1.0f / QML_CAST(float, num(*rs, "factor", 1.0));
                h.yarn_ext_factor = 1.0f;
                h.n_ctx_orig_yarn = unum(*rs, "original_max_position_embeddings", 0);
                h.yarn_attn_factor = QML_CAST(float, num(*rs, "attention_factor", num(*rs, "attn_factor", 1.0)));
                // "truncate": false (gpt-oss): the correction range is used as computed (transformers find_correction_range)
                const qml_json_t * tr = rs->get("truncate");
                h.yarn_exact = QML_CAST(uint8_t, tr && tr->kind == qml_json_t::BOOL && !tr->b);
            }
        }
    h.n_ctx_train = unum(cfg, "max_position_embeddings", 0);
    if (!h.n_ctx_orig_yarn)
        h.n_ctx_orig_yarn = h.n_ctx_train;
    h.rope_kind = sp->rope_kind;                            // llama: Q / K permuted in the image (norm)
    h.attn_kind = QML_CAST(uint8_t, h.n_head_kv == h.n_head ? QML_ATTN_MHA : h.n_head_kv == 1 ? QML_ATTN_MQA : QML_ATTN_GQA);
    h.qkv_layout = QML_QKV_SEPARATE;                        // QML_QKV_FUSED once a fused attn_qkv is mapped
    const qml_json_t * tie = cfg.get("tie_word_embeddings") ? cfg.get("tie_word_embeddings") : cfg_top.get("tie_word_embeddings");
    h.tied_embeddings = QML_CAST(uint8_t, tie ? tie->kind == qml_json_t::BOOL && tie->b : sp->hf_tie_default != 0);   // Gemma ties by default
    // the architecture's own settings: its spec's rules
    qml_status_t rs = qml_spec_apply(sp, QML_FORMAT_SAFETENSORS, hf_src_t(cfg), "", &h);
    // Muse Glimmer: Q times qk_scale_factor after its weight-less RMS norm and the scores times 1 / sqrt(head_dim): one query scale
    if (rs == QML_OK && qml_spec_has_xform(sp, "muse_glimmer") && h.head_dim_k)
        h.attn_scale = QML_CAST(float, num(cfg, "qk_scale_factor", 1.0) / sqrt(QML_CAST(double, h.head_dim_k)));
    if (rs == QML_OK && sp->hf_hook == "gemma4")
        rs = gemma4_hf_hparams(cfg, &h);
    else if (rs == QML_OK && sp->hf_hook == "deepseek2")
        rs = deepseek2_hf_hparams(cfg, &h);
    else if (rs == QML_OK && sp->hf_hook == "mistral5")
        rs = mistral5_hf_hparams(cfg, &h);
    else if (rs == QML_OK && sp->hf_hook == "raon1")
        rs = raon1_hf_hparams(cfg, &h);
    if (rs != QML_OK)
        return rs;
    if (h.attn_kind != QML_ATTN_MLA)
        h.attn_kind = QML_CAST(uint8_t, h.n_head_kv == h.n_head ? QML_ATTN_MHA : h.n_head_kv == 1 ? QML_ATTN_MQA : QML_ATTN_GQA);
    // vocabulary
    const qml_json_t * model = tj.get("model");
    const qml_json_t * mt = model ? model->get("type") : nullptr;
    if (!mt || mt->kind != qml_json_t::STR || mt->str != "BPE")
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "tokenizer.json: BPE only");
    // Gemma: SentencePiece (tokenizer.model), as convert_hf_to_gguf reads it
    const bool spm = sp->hf_vocab == "spm";
    qml_vocab_info_t & v = b.vocab;
    int32_t max_id = -1;
    if (const qml_json_t * vocab = model->get("vocab"))
        for (const auto & kv : vocab->obj)
            max_id = std::max(max_id, tok_id(&kv.second, -1));
    const int32_t model_vocab = max_id + 1;                // the SentencePiece model's pieces (Gemma)
    if (const qml_json_t * at = tj.get("added_tokens"))
        for (const qml_json_t & t : at->arr)
            max_id = std::max(max_id, tok_id(t.get("id"), -1));
    // the vocabulary is padded to the embedding rows (convert_hf_to_gguf: "[PAD<id>]" tokens);
    // SentencePiece: the config's top-level vocab_size, else the model's pieces (convert_hf_to_gguf
    // _create_vocab_sentencepiece; Phi-3 32064 of 32000 pieces). Gemma 3 4B+ has none at the top: the embedding is
    // cut to the tokenizer's size (its extra rows are unused; added tokens past the pieces are skipped, its image token)
    // OpenVLA keeps its padded size (32064 of 32000 pieces) in text_config only (spec tokenizer.hf_vocab_text_config)
    const int32_t top_vocab = std::max(tok_id(cfg_top.get("vocab_size"), model_vocab),
                                       sp->hf_vocab_text_config ? tok_id(cfg.get("vocab_size"), model_vocab) : model_vocab);
    h.n_vocab = spm ? QML_CAST(uint32_t, std::max(model_vocab, top_vocab))
                    : QML_CAST(uint32_t, std::max(0, tok_id(cfg.get("vocab_size"), max_id + 1)));
    v.n_vocab = spm ? h.n_vocab : std::max<uint32_t>(QML_CAST(uint32_t, max_id + 1), h.n_vocab);
    v.kind = spm ? QML_VOCAB_SPM : QML_VOCAB_BPE;
    v.pad_id = -1;
    for (int i = 0; i < QML_MAX_EOG_IDS; i++)
        v.eog_ids[i] = -1;
    const std::string bos = token_text(tc.get("bos_token")), eos = token_text(tc.get("eos_token"));
    v.bos_id = bos.empty() ? tok_id(cfg.get("bos_token_id"), -1) : token_id(tj, bos);
    v.eos_id = eos.empty() ? tok_id(cfg.get("eos_token_id"), -1) : token_id(tj, eos);
    const qml_json_t * ab = tc.get("add_bos_token");
    if (ab && ab->kind == qml_json_t::BOOL)
        v.add_bos = ab->b;
    else
    {
        // no explicit setting: a post-processor template that writes the BOS text (Llama 3)
        v.add_bos = !bos.empty() && s->tokenizer_json && strstr(s->tokenizer_json, "TemplateProcessing") &&
                    strstr(s->tokenizer_json, ("\"" + bos + "\"").c_str());
    }
    if (b.arch == QML_ARCH_DEEPSEEK41)
        v.add_bos = 1;                                     // its chat template writes the BOS first (add_bos_token false): the
                                                           // engine's turns (src/model/chat/deepseek41.json) take it from here
    if (sp->hf_pre == "gemma4")
    {
        v.add_bos = 1;                                     // llama.cpp's convert writes add_bos_token true (Gemma4Model.set_vocab)
        const std::string pad = token_text(tc.get("pad_token"));
        v.pad_id = pad.empty() ? -1 : token_id(tj, pad);  // and the pad id of tokenizer_config (SpecialVocab)
    }
    add_eog(v, v.eos_id);
    // generation_config.json eos ids too (vLLM stops on them)
    qml_json_t gen;
    std::string gen_t;
    if (!read_text(std::string(s->dir) + "/generation_config.json", gen_t) || !qml_json_parse(gen_t.data(), gen_t.size(), &gen, nullptr))
        gen = qml_json_t();
    for (const qml_json_t * c : { &cfg_top, &cfg, QML_PTR_CAST(const qml_json_t *, &gen) })
        if (const qml_json_t * e = c->get("eos_token_id"))
        {
            if (e->kind == qml_json_t::NUM)
                add_eog(v, tok_id(e, -1));
            else if (e->kind == qml_json_t::ARR)
                for (const auto & x : e->arr)
                    add_eog(v, tok_id(&x, -1));           // e.g. Gemma 3 [<eos>, <end_of_turn>]
        }
    // end-of-generation texts as llama.cpp's llama_vocab recognizes them
    static const char * const k_eog_texts[] = {
        "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<end_of_turn>",
        "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>",
        "<eos>", "<turn|>", "<|tool_response>", "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
    };
    for (const char * e : k_eog_texts)
        add_eog(v, token_id(tj, e));
    // o200k_harmony (gpt-oss): with "<|return|>" and "<|call|>" both present, "<|end|>" closes a
    // channel message inside the answer and is no end of generation (llama.cpp llama_vocab)
    const int32_t end_id = token_id(tj, "<|end|>");
    if (end_id >= 0 && token_id(tj, "<|return|>") >= 0 && token_id(tj, "<|call|>") >= 0)
        for (int i = 0; i < v.n_eog; i++)
            if (v.eog_ids[i] == end_id)
            {
                for (int k = i; k + 1 < v.n_eog; k++)
                    v.eog_ids[k] = v.eog_ids[k + 1];
                v.eog_ids[--v.n_eog] = -1;
                break;
            }
    // pre-tokenizer family (model/tokenizer specs)
    if (!sp->hf_pre.empty() && v.n_vocab >= sp->hf_pre_min_vocab)
        snprintf(s->pre, sizeof s->pre, "%s", sp->hf_pre.c_str());
    else
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "safetensors: no pre-tokenizer family for %s",
                             an.c_str());
    // chat template
    const qml_json_t * ct = tc.get("chat_template");
    if (ct && ct->kind == qml_json_t::STR)
        s->chat_template = dup_str(ct->str);
    else if (ct && ct->kind == qml_json_t::ARR)
        for (const qml_json_t & e : ct->arr)
        {
            const qml_json_t * nm = e.get("name");
            const qml_json_t * tp = e.get("template");
            if (nm && tp && nm->str == "default")
                s->chat_template = dup_str(tp->str);
        }
    if (!s->chat_template)
    {
        std::string jt;                                     // newer checkpoints: chat_template.jinja
        if (read_text(std::string(s->dir) + "/chat_template.jinja", jt) ||
            read_text(std::string(s->dir) + "/tokenizer-compat/chat_template.jinja", jt))
            s->chat_template = dup_str(jt);
        else
            qml_log(QML_LOG_WARN, "model", "%s: no chat template (tokenizer_config.json, chat_template.jinja): a chat model answers in "
                    "the wrong form and does not see the request's tools", s->dir);
    }
    const qml_json_t * np = cfg.get("_name_or_path");
    const char * base = strrchr(s->dir, '/');
    const std::string nm = np && np->kind == qml_json_t::STR ? np->str : base ? std::string(base + 1) : std::string(s->dir);
    snprintf(b.name, sizeof b.name, "%.*s", QML_CAST(int, sizeof b.name) - 1, nm.c_str());
    return QML_OK;
}

//------------------------------------------------------------
//Func : gemma4_hf_hparams
//the Gemma 4 settings of config.json (text_config) as llama.cpp's convert (conversion/gemma.py Gemma4Model) writes
//them and gemma4_hparams of the GGUF loader reads them: layer_types -> the sliding-window period, head widths per
//layer kind (global_head_dim / head_dim), rotation (full layers rotate the whole head, rope_freqs masks the part
//"proportional" leaves out), the layers that keep KV, per-layer embeddings, the doubled FFN of the KV-shared layers,
//KV heads per layer kind, both RoPE bases, experts
//  in: cfg — text_config; h (in/out) — hyper-parameters (generic keys read)
// out: QML_OK, QML_ERR_UNSUPPORTED (layer_types without one period)
//------------------------------------------------------------
qml_status_t gemma4_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h)
{
    h->n_swa = unum(cfg, "sliding_window", 0);
    if (const qml_json_t * lt = cfg.get("layer_types"))
        if (lt->kind == qml_json_t::ARR && h->n_swa)
        {
            uint32_t period = 0;
            for (size_t l = 0; l < lt->arr.size() && !period; l++)
                if (lt->arr[l].kind == qml_json_t::STR && lt->arr[l].str == "full_attention")
                    period = QML_CAST(uint32_t, l) + 1;
            for (size_t l = 0; period && l < lt->arr.size(); l++)
                if ((lt->arr[l].str == "sliding_attention") != (l % period != period - 1))
                    return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED),
                                         "gemma4: layer_types without one period (layer %zu)", l);
            h->swa_pattern = period;
        }
    const uint32_t hd_swa = unum(cfg, "head_dim", h->head_dim_k);
    const uint32_t hd_full = unum(cfg, "global_head_dim", hd_swa);
    h->head_dim_k = h->head_dim_v = hd_full;
    h->head_dim_k_swa = h->head_dim_v_swa = hd_swa;
    double prf_swa = 1.0, base_full = 1000000.0, base_swa = 10000.0;
    if (const qml_json_t * rp = cfg.get("rope_parameters"))
    {
        if (const qml_json_t * f = rp->get("full_attention"))
            base_full = num(*f, "rope_theta", base_full);
        if (const qml_json_t * w = rp->get("sliding_attention"))
        {
            base_swa = num(*w, "rope_theta", base_swa);
            prf_swa = num(*w, "partial_rotary_factor", 1.0);
        }
    }
    h->rope_freq_base = QML_CAST(float, base_full);
    h->rope_freq_base_swa = QML_CAST(float, base_swa);
    h->rope_freq_scale_swa = 1.0f;
    h->n_rot = hd_full;                                        // "proportional": rope_freqs keeps the rest unrotated
    h->n_rot_swa = QML_CAST(uint32_t, hd_swa * prf_swa);
    const uint32_t shared = unum(cfg, "num_kv_shared_layers", 0);
    h->n_layer_kv_from_start = shared && shared + 2 <= h->n_layer ? h->n_layer - shared : 0;
    h->n_embd_per_layer = unum(cfg, "hidden_size_per_layer_input", 0);
    const qml_json_t * dw = cfg.get("use_double_wide_mlp");
    if (dw && dw->kind == qml_json_t::BOOL && dw->b && shared)
        h->n_ff *= 2;                                          // the KV-shared layers: the widest FFN (tensors give each)
    const uint32_t kv_swa = unum(cfg, "num_key_value_heads", h->n_head_kv), kv_full = unum(cfg, "num_global_key_value_heads", kv_swa);
    h->n_head_kv = kv_full;
    h->n_head_kv_swa = kv_swa != kv_full ? kv_swa : 0;
    h->final_logit_softcap = QML_CAST(float, num(cfg, "final_logit_softcapping", 0.0));
    h->attn_scale = 1.0f;                                      // Q and K are RMS-normed
    const qml_json_t * moe = cfg.get("enable_moe_block");
    if (moe && moe->kind == qml_json_t::BOOL && moe->b)
    {
        h->n_expert = unum(cfg, "num_experts", 0);
        h->n_expert_used = unum(cfg, "top_k_experts", 0);
        h->n_ff_exp = unum(cfg, "expert_intermediate_size", unum(cfg, "moe_intermediate_size", 0));
    }
    h->expert_weights_norm = 1;                                // llama.cpp gemma4 build_moe_ffn: softmax, norm_w true
    return QML_OK;
}

//------------------------------------------------------------
//Func : read_mla
//the latent attention widths of a DeepSeek-V2 style config.json (DeepSeek-V2, Raon-1): Q / K width nope + rope, V width,
//rope dims, latent widths; K / V per head from attn_kv_b (split at load, qml_deepseek2_finish)
//  in: cfg — config.json; h (in/out) — hyper-parameters
// out: none
//------------------------------------------------------------
void read_mla(const qml_json_t & cfg, qml_hparams_t * h)
{
    const uint32_t nope = unum(cfg, "qk_nope_head_dim", 0), rope = unum(cfg, "qk_rope_head_dim", 0);
    h->head_dim_k = nope + rope;
    h->head_dim_v = unum(cfg, "v_head_dim", h->head_dim_k);
    h->n_rot = rope;
    h->n_lora_q = unum(cfg, "q_lora_rank", 0);                // null: one plain q_proj
    h->n_lora_kv = unum(cfg, "kv_lora_rank", 0);
    h->head_dim_k_mla = h->head_dim_k;                         // K / V per head from attn_kv_b (split at load)
    h->head_dim_v_mla = 0;
}

//------------------------------------------------------------
//Func : deepseek2_hf_hparams
//the DeepSeek-V2 settings of config.json as llama.cpp's convert (DeepseekV2Model) writes them for a GGUF with
//attn_kv_b (no key_length_mla): Q / K width nope + rope, V width, rope dims, latent widths, dense leading layers,
//experts and their gating, groups, the routed weight scale, the YaRN log multiplier (mscale_all_dim); the derived
//values (YaRN magnitude, attention scale, latent attention) as the GGUF loader makes them (qml_deepseek2_finish)
//  in: cfg — config.json; h (in/out) — hyper-parameters (generic keys read)
// out: QML_OK
//------------------------------------------------------------
qml_status_t deepseek2_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h)
{
    read_mla(cfg, h);
    h->n_layer_dense_lead = unum(cfg, "first_k_dense_replace", 0);
    h->n_expert = unum(cfg, "n_routed_experts", 0);
    h->n_expert_used = unum(cfg, "num_experts_per_tok", 0);
    h->n_ff_exp = unum(cfg, "moe_intermediate_size", 0);
    // groups as the convert writes them (one group = none: no key, 0)
    h->n_expert_groups = unum(cfg, "n_group", 0) > 1 ? unum(cfg, "n_group", 0) : 0;
    h->n_group_used = h->n_expert_groups ? unum(cfg, "topk_group", 0) : 0;
    h->expert_weights_scale = QML_CAST(float, num(cfg, "routed_scaling_factor", 0.0));
    const qml_json_t * nt = cfg.get("norm_topk_prob");
    h->expert_weights_norm = nt && nt->kind == qml_json_t::BOOL && nt->b ? 1 : 0;
    const qml_json_t * sf = cfg.get("scoring_func");
    h->expert_gating = sf && sf->kind == qml_json_t::STR && sf->str == "sigmoid" ? QML_GATING_SIGMOID : QML_GATING_SOFTMAX;
    h->rope_yarn_log_mul = 0.0f;
    if (const qml_json_t * rs = cfg.get("rope_scaling"))
        if (rs->kind == qml_json_t::OBJ)
            h->rope_yarn_log_mul = QML_CAST(float, 0.1 * num(*rs, "mscale_all_dim", 0.0)) / 0.1f;   // as the GGUF path: stored 0.1 x it
    qml_deepseek2_finish(h, 1.0f);                             // the convert writes no rope.scaling.attn_factor
    return QML_OK;
}

//------------------------------------------------------------
//Func : raon1_hf_hparams
//the Raon-1 settings of config.json the rules cannot say: latent attention as the engine keeps it (one KV row of latent |
//shared part per token and attention layer, as deepseek2's), no position rotation (the spec's rope "none"), the
//score scale 1 / sqrt(nope + shared width), and the attention layers of rda_config.mla_layers (1-based) as attn_layer_mask;
//Raon-1 mini's experts (num_experts): the router (moe_router_activation_func, moe_renormalize as a boolean,
//routed_scaling_factor), the expert width and the leading dense layers; the reasoning-effort steering factor of the default effort
//  in: cfg — config.json; h (in/out) — hyper-parameters (generic keys and rules read)
// out: QML_OK, QML_ERR_FORMAT (no attention layer list, a layer past 64)
//------------------------------------------------------------
//------------------------------------------------------------
//Func : mistral5_hf_hparams
//Mistral 5 (hook mistral5): from the mistral5_* keys of the config the loader made (mistral_config): the attention blocks
//(attn_layer_mask: the * blocks of mistral5_mixers; the others gated delta product), the gated delta product's widths
//(ssm_n_group key heads, ssm_dt_rank value heads, ssm_d_state the key head width, ssm_d_inner value heads x value head width,
//ssm_d_conv the conv kernel), the leading blocks without experts, no RoPE
//  in: cfg — config; h (out)
// out: QML_OK, QML_E_FORMAT
//------------------------------------------------------------
qml_status_t mistral5_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h)
{
    const qml_json_t * mx = cfg.get("mistral5_mixers"), * ff = cfg.get("mistral5_ffns");
    if (!mx || mx->kind != qml_json_t::STR || !ff || ff->kind != qml_json_t::STR || mx->str.size() != h->n_layer || ff->str.size() != h->n_layer ||
        h->n_layer > 64)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "mistral5_mixers / mistral5_ffns of %u blocks (64 at most)", h->n_layer);
    h->attn_layer_mask = 0;
    for (uint32_t l = 0; l < h->n_layer; l++)
        if (mx->str[l] == '*')
            h->attn_layer_mask |= 1ull << l;
    h->mtp_layers = unum(cfg, "mistral5_mtp_layers", 0);
    h->full_attn_interval = 1;                             // recurrent layers present (the mask names the attention ones)
    const uint32_t kh = unum(cfg, "mistral5_gdp_qk_heads", 0), vh = unum(cfg, "mistral5_gdp_v_heads", 0);
    const uint32_t kd = unum(cfg, "mistral5_gdp_qk_dim", 0), vd = unum(cfg, "mistral5_gdp_v_dim", 0);
    h->ssm_n_group = kh, h->ssm_dt_rank = vh, h->ssm_d_state = kd, h->ssm_d_inner = vh * vd, h->ssm_d_conv = unum(cfg, "mistral5_gdp_conv", 0);
    if (!kh || !vh || !kd || !vd || !h->ssm_d_conv)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "mistral5_gdp_*: the gated delta product's widths");
    h->n_layer_dense_lead = QML_CAST(uint32_t, ff->str.find('e') == std::string::npos ? h->n_layer : ff->str.find('e'));
    h->n_rot = 0;
    h->rope_freq_scale = 0.0f;                             // no RoPE (nope)
    if (h->n_head_kv == 1 && h->n_head > 16)
        h->n_head_kv = 2;                                  // the KV head read twice (the loader's rows): 16 query heads a KV head
    h->idx_n_head = unum(cfg, "mistral5_idx_heads", 0), h->idx_head_dim = unum(cfg, "mistral5_idx_dim", 0);
    h->idx_budget = unum(cfg, "mistral5_idx_topk", 0), h->idx_group = h->idx_n_head ? 1 : 0;   // one key a token
    if (h->idx_n_head && (h->idx_head_dim != 128 || !h->idx_budget || h->idx_n_head > 16))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "mistral5_idx_*: %u heads of %u values, %u rows (heads of 128 values, 16 at most)",
                             h->idx_n_head, h->idx_head_dim, h->idx_budget);
    return QML_OK;
}

qml_status_t raon1_hf_hparams(const qml_json_t & cfg, qml_hparams_t * h)
{
    const uint32_t nope = unum(cfg, "qk_nope_head_dim", 0), pe = unum(cfg, "qk_rope_head_dim", 0);
    // the latent attention as deepseek2's (read_mla, qml_deepseek2_finish: score scale 1 / sqrt(nope + shared width), one
    // KV row of latent | shared part); the shared part is not rotated (spec rope "none")
    read_mla(cfg, h);
    if (!(h->rope_freq_base > 0.0f))
        h->rope_freq_base = 10000.0f;
    h->rope_yarn_log_mul = 0.0f;
    qml_deepseek2_finish(h, 1.0f);
    h->attn_layer_mask = 0;
    const qml_json_t * rc = cfg.get("rda_config");
    const qml_json_t * ml = rc && rc->kind == qml_json_t::OBJ ? rc->get("mla_layers") : nullptr;
    if (!ml || ml->kind != qml_json_t::ARR || ml->arr.empty() || !nope || !pe || !h->n_lora_kv || !unum(cfg, "v_head_dim", 0) ||
        h->attn_kind != QML_ATTN_MLA)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "config.json: rda_config.mla_layers or the latent attention widths missing");
    for (const qml_json_t & v : ml->arr)
    {
        const int64_t l = QML_CAST(int64_t, v.num) - 1;
        if (l < 0 || l >= 64 || l >= QML_CAST(int64_t, h->n_layer))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "config.json: rda_config.mla_layers value out of range");
        h->attn_layer_mask |= 1ull << l;
    }
    h->n_expert = unum(cfg, "num_experts", 0);
    if (h->n_expert)
    {
        const qml_json_t * af = cfg.get("moe_router_activation_func");
        const qml_json_t * rn = cfg.get("moe_renormalize");
        if (!af || af->kind != qml_json_t::STR || af->str != "sigmoid")
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "config.json: moe_router_activation_func other than sigmoid");
        h->expert_gating = QML_GATING_SIGMOID;
        h->expert_weights_norm = rn && rn->kind == qml_json_t::BOOL && rn->b ? 1 : 0;
        h->expert_weights_scale = QML_CAST(float, num(cfg, "routed_scaling_factor", 0.0));
        h->n_expert_used = unum(cfg, "num_experts_per_token", 0);
        h->n_ff_exp = unum(cfg, "moe_intermediate_size", 0);
        h->n_layer_dense_lead = unum(cfg, "first_k_dense_replace", 0);
    }
    // reasoning-effort steering: the default effort's factor (a request without reasoning_effort gets it, as vLLM does)
    const qml_json_t * rs = cfg.get("reasoning_effort_steering");
    const qml_json_t * al = rs && rs->kind == qml_json_t::OBJ ? rs->get("alpha") : nullptr;
    const qml_json_t * df = rs && rs->kind == qml_json_t::OBJ ? rs->get("default") : nullptr;
    const qml_json_t * av = al && al->kind == qml_json_t::OBJ && df && df->kind == qml_json_t::STR ? al->get(df->str.c_str()) : nullptr;
    h->steer_alpha = av && av->kind == qml_json_t::NUM ? QML_CAST(float, av->num) : 0.0f;
    // thinking off: the "none" factor when above 0, else 0.1 (the original code's NO_THINKING_ALPHA, as vLLM)
    const qml_json_t * an = h->steer_alpha > 0.0f && al && al->kind == qml_json_t::OBJ ? al->get("none") : nullptr;
    h->steer_alpha_off = h->steer_alpha > 0.0f ? (an && an->kind == qml_json_t::NUM && an->num > 0.0 ? QML_CAST(float, an->num) : 0.1f) : 0.0f;
    return QML_OK;
}

//------------------------------------------------------------
//Func : gemma4_rope_freqs
//rope_freqs of the full-attention layers (llama.cpp conversion/gemma.py Gemma4Model.generate_extra_tensors): the
//"proportional" rotation turns head_dim x partial_rotary_factor dims; ggml neox turns the first ones, so the others get
//a factor of 1e30 (a frequency of zero)
//  in: cfg — text_config; out (out) — global_head_dim / 2 factors
// out: true when the config has a proportional full-attention rotation
//------------------------------------------------------------
bool gemma4_rope_freqs(const qml_json_t & cfg, std::vector<float> & out)
{
    const qml_json_t * rp = cfg.get("rope_parameters");
    const qml_json_t * f = rp ? rp->get("full_attention") : nullptr;
    const qml_json_t * t = f ? f->get("rope_type") : nullptr;
    if (!t || t->kind != qml_json_t::STR || t->str != "proportional")
        return false;
    const uint32_t hd = unum(cfg, "global_head_dim", unum(cfg, "head_dim", 0));
    const uint32_t n_rot = QML_CAST(uint32_t, hd * num(*f, "partial_rotary_factor", 1.0) / 2);
    out.assign(hd / 2, 1e30f);
    for (uint32_t i = 0; i < n_rot && i < out.size(); i++)
        out[i] = 1.0f;
    return true;
}

//------------------------------------------------------------
//Func : llama3_rope_freqs
//rope frequency factors of a "llama3" rope_scaling (convert_hf_to_gguf generate_extra_tensors)
//  in: cfg — config.json; hd — head dim; out (out) — hd / 2 factors
// out: true when the config has that scaling
//------------------------------------------------------------
bool llama3_rope_freqs(const qml_json_t & cfg, uint32_t hd, std::vector<float> & out)
{
    const qml_json_t * rs = cfg.get("rope_scaling");
    if (!rs || rs->kind != qml_json_t::OBJ)
        return false;
    const qml_json_t * t = rs->get("rope_type") ? rs->get("rope_type") : rs->get("type");
    if (!t || t->kind != qml_json_t::STR || t->str != "llama3")
        return false;
    // every step in float32: torch keeps the dtype of a float32 tensor when python scalars join
    const float base = QML_CAST(float, num(cfg, "rope_theta", 10000.0));
    const float factor = QML_CAST(float, num(*rs, "factor", 8.0)), low = QML_CAST(float, num(*rs, "low_freq_factor", 1.0));
    const float high = QML_CAST(float, num(*rs, "high_freq_factor", 4.0));
    const float old_ctx = QML_CAST(float, num(*rs, "original_max_position_embeddings", 8192.0));
    const float low_wl = old_ctx / low, high_wl = old_ctx / high;
    out.clear();
    for (uint32_t i = 0; i < hd; i += 2)
    {
        const float freq = 1.0f / powf(base, QML_CAST(float, i) / QML_CAST(float, hd));
        const float wl = QML_CAST(float, 2.0 * M_PI) / freq;
        if (wl < high_wl)
            out.push_back(1.0f);
        else if (wl > low_wl)
            out.push_back(factor);
        else
        {
            const float smooth = (old_ctx / wl - low) / (high - low);
            out.push_back(1.0f / ((1.0f - smooth) / factor + smooth));
        }
    }
    return true;
}

//------------------------------------------------------------
//Func : longrope_factors
//LongRoPE frequency factors of an "su" / "longrope" rope_scaling (convert_hf_to_gguf Phi-3 generate_extra_tensors)
//  in: cfg — config.json; n_rot — rotated dims; lng, shrt (out) — n_rot / 2 factors each
// out: true when the config has that scaling with both lists of that length
//------------------------------------------------------------
bool longrope_factors(const qml_json_t & cfg, uint32_t n_rot, std::vector<float> & lng, std::vector<float> & shrt)
{
    const qml_json_t * rs = cfg.get("rope_scaling");
    if (!rs || rs->kind != qml_json_t::OBJ)
        return false;
    const qml_json_t * t = rs->get("rope_type") ? rs->get("rope_type") : rs->get("type");
    if (!t || t->kind != qml_json_t::STR || (t->str != "longrope" && t->str != "su"))
        return false;
    auto read = [&](const char * key, std::vector<float> & out) {
        const qml_json_t * a = rs->get(key);
        out.clear();
        if (!a || a->kind != qml_json_t::ARR)
            return false;
        for (const qml_json_t & e : a->arr)
        {
            if (e.kind != qml_json_t::NUM)
                return false;
            out.push_back(QML_CAST(float, e.num));
        }
        return out.size() * 2 == n_rot;
    };
    return read("long_factor", lng) && read("short_factor", shrt);
}

//------------------------------------------------------------
//Func : image_dir
//  in: dir — model directory
// out: directory of its weight images (QML_IMAGE_DIR or <dir>/.qml, created)
//------------------------------------------------------------
std::string image_dir(const char * dir)
{
    const char * env = qml_env_get(QML_ENV_IMAGE_DIR);
    std::string d = env && *env ? env : std::string(dir) + "/.qml";
    mkdir(d.c_str(), 0755);
    return d;
}

//------------------------------------------------------------
//Func : v_head_perm
//convert_hf_to_gguf _reorder_v_heads as an index map: n_k groups of v_per_k heads of hd values
//(grouped by key head) -> tiled order; target i reads source perm[i]
//  in: n_k, v_per_k, hd
// out: index map of n_k * v_per_k * hd entries
//------------------------------------------------------------
std::vector<int64_t> v_head_perm(int64_t n_k, int64_t v_per_k, int64_t hd)
{
    std::vector<int64_t> p(QML_CAST(size_t, n_k * v_per_k * hd));
    for (int64_t j = 0; j < v_per_k; j++)
        for (int64_t k = 0; k < n_k; k++)
            for (int64_t d = 0; d < hd; d++)
                p[QML_CAST(size_t, (j * n_k + k) * hd + d)] = (k * v_per_k + j) * hd + d;
    return p;
}

//------------------------------------------------------------
//Func : qwen35_xform
//Qwen3.5 gated delta net tensors as convert_hf_to_gguf Qwen3_5TextModel stores them: A_log as
//-exp(A_log), conv1d [C, 1, K] as [C, K], and with fewer key than value heads the V heads in
//tiled order (qkv / z / a / b rows, A / dt values, conv V channels, out_proj columns). Qwen3-Next
//(Qwen3NextModel) keeps its V heads grouped by key head: the first two only
//  in: h — hyper-parameters; role — target role; x (in/out) — source tensor; tiled_v — reorder V heads
// out: none
//------------------------------------------------------------
void qwen35_xform(const qml_hparams_t & h, qml_tensor_role_t role, src_t & x, bool tiled_v)
{
    if (role == QML_ROLE_SSM_A)
        x.neg_exp = true;
    if (role == QML_ROLE_SSM_CONV1D && x.n_dims == 3 && x.shape[1] == 1)
    {
        x.shape[1] = x.shape[2];
        x.shape[2] = 1;
        x.n_dims = 2;
    }
    const int64_t nk = h.ssm_n_group, nv = h.ssm_dt_rank;
    if (!tiled_v || !nk || nv == nk || nv % nk)
        return;
    const int64_t vpk = nv / nk, sv = h.ssm_d_inner / nv, qk = 2 * QML_CAST(int64_t, h.ssm_d_state) * nk;
    auto rows_with_v_from = [&](int64_t v0, int64_t hd) {
        std::vector<int64_t> v = v_head_perm(nk, vpk, hd), p(QML_CAST(size_t, v0 + QML_CAST(int64_t, v.size())));
        for (int64_t i = 0; i < v0; i++)
            p[QML_CAST(size_t, i)] = i;
        for (size_t i = 0; i < v.size(); i++)
            p[QML_CAST(size_t, v0) + i] = v0 + v[i];
        return p;
    };
    if (role == QML_ROLE_ATTN_QKV || role == QML_ROLE_SSM_CONV1D)
        x.perm_rows = rows_with_v_from(qk, sv);                 // [q, k] rows (channels) stay, V reordered
    else if (role == QML_ROLE_ATTN_GATE)
        x.perm_rows = v_head_perm(nk, vpk, sv);
    else if (role == QML_ROLE_SSM_ALPHA || role == QML_ROLE_SSM_BETA)
        x.perm_rows = v_head_perm(nk, vpk, 1);
    else if (role == QML_ROLE_SSM_A || role == QML_ROLE_SSM_DT_BIAS)
        x.perm_cols = v_head_perm(nk, vpk, 1);                 // a 1-D tensor is one row
    else if (role == QML_ROLE_SSM_OUT)
        x.perm_cols = v_head_perm(nk, vpk, sv);
}

//------------------------------------------------------------
//Func : open_image
//the image as the model's tensor table
//  in: s — model; path; fp — expected source fingerprint
// out: QML_OK, QML_ERR_NOT_FOUND (absent / other source), QML_ERR_IO, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t open_image(qml_st_model_t * s, const std::string & path, const uint8_t * fp)
{
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return QML_ERR_NOT_FOUND;
    struct stat st;
    qml_weight_image_header_t h;
    if (fstat(fd, &st) != 0 || pread(fd, &h, sizeof h, 0) != QML_CAST(ssize_t, sizeof h) || h.magic != QML_WEIGHT_IMAGE_MAGIC ||
        h.abi_version != k_image_abi || memcmp(h.model_fp, fp, QML_FINGERPRINT_SIZE) != 0 ||
        h.data_offset + h.data_bytes > QML_CAST(uint64_t, st.st_size))
    {
        close(fd);
        return QML_ERR_NOT_FOUND;
    }
    qml_tensor_desc_t * t = QML_PTR_CAST(qml_tensor_desc_t *, calloc(h.n_tensors, sizeof(qml_tensor_desc_t)));
    const size_t tb = sizeof(qml_tensor_desc_t) * h.n_tensors;
    if (!t || pread(fd, t, tb, sizeof h) != QML_CAST(ssize_t, tb))
    {
        free(t);
        close(fd);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "image %s: tensor table", path.c_str());
    }
    priv_t * p = new priv_t;
    p->image = true;
    p->img_fd = fd;
    p->img_size = QML_CAST(uint64_t, st.st_size);
    p->img_map = mmap(nullptr, p->img_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p->img_map == MAP_FAILED)
        p->img_map = nullptr;
    s->priv = p;
    s->base.tensors = t;
    s->base.n_tensors = h.n_tensors;
    s->base.n_bytes = 0;
    s->base.n_params = 0;
    for (uint32_t i = 0; i < h.n_tensors; i++)
    {
        s->base.n_bytes += t[i].n_bytes;
        int64_t ne = 1;
        for (int k = 0; k < t[i].n_dims; k++)
            ne *= t[i].ne[k];
        s->base.n_params += QML_CAST(uint64_t, ne);
    }
    snprintf(s->base.path, sizeof s->base.path, "%s", path.c_str());
    memcpy(s->base.fingerprint, fp, QML_FINGERPRINT_SIZE);
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_st_dtype_from_str
//  in: s — dtype string
// out: qml_dtype_t
//------------------------------------------------------------
qml_dtype_t qml_st_dtype_from_str(const char * s)
{
    if (!strcmp(s, "F32"))
        return QML_DTYPE_F32;
    if (!strcmp(s, "F16"))
        return QML_DTYPE_F16;
    if (!strcmp(s, "BF16"))
        return QML_DTYPE_BF16;
    if (!strcmp(s, "F8_E4M3"))
        return QML_DTYPE_F8_E4M3;
    if (!strcmp(s, "U8"))
        return QML_DTYPE_U8;
    return QML_DTYPE_UNKNOWN;
}

//------------------------------------------------------------
//Func : qml_st_open
//  in: path — HF directory or one .safetensors file; params; out (out)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_st_open(const char * path, const qml_model_params_t * params, qml_model_base_t ** out)
{
    *out = nullptr;
    qml_st_model_t * s = QML_PTR_CAST(qml_st_model_t *, calloc(1, sizeof(qml_st_model_t)));
    if (!s)
        return QML_ERR_NO_MEMORY;
    s->base.ops = &k_st_ops;
    s->base.magic = QML_MODEL_MAGIC;
    s->base.abi_version = QML_ABI_VERSION;
    s->base.format = QML_FORMAT_SAFETENSORS;
    auto fail = [&](qml_status_t r) {
        st_close(&s->base);
        return r;
    };
    struct stat st;
    std::vector<std::string> shards;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode))
    {
        snprintf(s->dir, sizeof s->dir, "%s", path);
        DIR * d = opendir(path);
        while (dirent * e = d ? readdir(d) : nullptr)
        {
            const size_t n = strlen(e->d_name);
            if (n > 12 && !strcmp(e->d_name + n - 12, ".safetensors"))
                shards.push_back(std::string(path) + "/" + e->d_name);
        }
        if (d)
            closedir(d);
        std::sort(shards.begin(), shards.end());
    }
    else
    {
        const char * slash = strrchr(path, '/');
        snprintf(s->dir, sizeof s->dir, "%.*s", slash ? QML_CAST(int, slash - path) : 1, slash ? path : ".");
        shards.push_back(path);
    }
    std::string cfg_t, tok_t, tc_t;
    // the tokenizer files sit beside config.json, or in tokenizer-compat/ (Qwen4 checkpoints keep their own tokenizer at the top
    // and the Hugging Face files there)
    std::string tdir = std::string(s->dir);
    if (!read_text(tdir + "/tokenizer.json", tok_t))
    {
        tdir += "/tokenizer-compat";
        read_text(tdir + "/tokenizer.json", tok_t);
    }
    // a Mistral checkpoint (params.json, tekken.json, consolidated-*.safetensors: mistral_common's format, no config.json): its
    // files as the Hugging Face ones (mistral_config, tekken_files)
    std::string mp_t, tk_t;
    const bool mistral = !read_text(std::string(s->dir) + "/config.json", cfg_t) && read_text(std::string(s->dir) + "/params.json", mp_t) &&
                         read_text(std::string(s->dir) + "/tekken.json", tk_t);
    if (mistral)
    {
        qml_status_t mr = mistral_config(mp_t, params && params->mtp, cfg_t);
        if (mr == QML_OK)
            mr = tekken_files(tk_t, tok_t, tc_t);
        if (mr != QML_OK)
            return fail(mr);
    }
    if (cfg_t.empty() || tok_t.empty())
        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "%s: config.json and tokenizer.json required", s->dir));
    if (!mistral)
        read_text(tdir + "/tokenizer_config.json", tc_t);
    s->config_json = dup_str(cfg_t);
    s->tokenizer_json = dup_str(tok_t);
    if (!tc_t.empty())
        s->tokenizer_config = dup_str(tc_t);
    qml_json_t cfg, tj, tc;
    std::string err;
    if (!qml_json_parse(cfg_t.data(), cfg_t.size(), &cfg, &err) || !qml_json_parse(tok_t.data(), tok_t.size(), &tj, &err) ||
        (!tc_t.empty() && !qml_json_parse(tc_t.data(), tc_t.size(), &tc, &err)))
        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: JSON %s", s->dir, err.c_str()));
    qml_status_t r = fill_meta(s, cfg, tj, tc);
    if (r != QML_OK)
        return fail(r);
    // DeepSeek-V4.1 runs on its own executor, which reads the safetensors and the expert store itself (engine/deepseek41):
    // the metadata and the vocabulary only, no tensor table and no weight image; the fingerprint from config.json and the shards'
    // names and sizes
    if (s->base.arch == QML_ARCH_DEEPSEEK41)
    {
        qml_sha256_t * hs = qml_sha256_new();
        qml_sha256_update(hs, cfg_t.data(), cfg_t.size());
        for (const std::string & sh : shards)
        {
            struct stat ss;
            const uint64_t n = stat(sh.c_str(), &ss) == 0 ? QML_CAST(uint64_t, ss.st_size) : 0;
            const char * base = strrchr(sh.c_str(), '/');
            qml_sha256_update(hs, base ? base + 1 : sh.c_str(), strlen(base ? base + 1 : sh.c_str()));
            qml_sha256_update(hs, &n, sizeof n);
        }
        qml_sha256_final(hs, s->base.fingerprint);
        *out = &s->base;
        return QML_OK;
    }
    // vocab_only: the metadata and the vocabulary (a tokenizer of the folder), no tensor table and no weight image
    if (params && params->vocab_only)
    {
        *out = &s->base;
        return QML_OK;
    }
    // a converted qml model directory (qml_convert): no shards, its image opened as it is, by the fingerprint in its header
    if (shards.empty())
    {
        const std::string img = std::string(s->dir) + "/" + k_model_image;
        qml_weight_image_header_t h;
        const int fd = open(img.c_str(), O_RDONLY);
        const bool got = fd >= 0 && pread(fd, &h, sizeof h, 0) == QML_CAST(ssize_t, sizeof h);
        if (fd >= 0)
            close(fd);
        if (!got || h.magic != QML_WEIGHT_IMAGE_MAGIC || h.abi_version != k_image_abi)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: no *.safetensors and no valid %s", s->dir, k_model_image));
        if ((r = open_image(s, img, h.model_fp)) != QML_OK)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: %s does not open", s->dir, k_model_image));
        *out = &s->base;
        return QML_OK;
    }
    // source fingerprint: config.json, every shard's size and header, the image options
    // matrices: kept (FP8 -> BF16), or QML_IMAGE_DTYPE=f16 / bf16 / q8_0
    const char * dt_env = qml_env_get(QML_ENV_IMAGE_DTYPE);
    const qml_dtype_t want = !dt_env ? QML_DTYPE_UNKNOWN : !strcmp(dt_env, "f16") ? QML_DTYPE_F16
                           : !strcmp(dt_env, "bf16") ? QML_DTYPE_BF16 : !strcmp(dt_env, "q8_0") ? QML_DTYPE_Q8_0 : QML_DTYPE_UNKNOWN;
    qml_sha256_t * hs = qml_sha256_new();
    qml_sha256_update(hs, cfg_t.data(), cfg_t.size());
    const uint32_t opt = QML_CAST(uint32_t, k_convert_ver) << 16 | QML_CAST(uint32_t, want);
    qml_sha256_update(hs, &opt, sizeof opt);
    qml_sha256_update(hs, &s->base.spec->hash, sizeof s->base.spec->hash);   // the spec's conversion settings
    std::vector<std::string> headers(shards.size());
    std::vector<uint64_t> sizes(shards.size());
    for (size_t i = 0; i < shards.size(); i++)
    {
        const int fd = open(shards[i].c_str(), O_RDONLY);
        uint64_t hl = 0;
        struct stat ss;
        if (fd < 0 || fstat(fd, &ss) != 0 || pread(fd, &hl, 8, 0) != 8 || hl > QML_ST_MAX_HEADER_BYTES || 8 + hl > QML_CAST(uint64_t, ss.st_size))
        {
            if (fd >= 0)
                close(fd);
            qml_sha256_final(hs, s->base.fingerprint);
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: not a safetensors file", shards[i].c_str()));
        }
        headers[i].resize(hl);
        const bool ok = pread(fd, &headers[i][0], hl, 8) == QML_CAST(ssize_t, hl);
        close(fd);
        sizes[i] = QML_CAST(uint64_t, ss.st_size);
        if (!ok)
        {
            qml_sha256_final(hs, s->base.fingerprint);
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "%s: header read", shards[i].c_str()));
        }
        qml_sha256_update(hs, &sizes[i], 8);
        qml_sha256_update(hs, headers[i].data(), headers[i].size());
    }
    // MoT generation weights kept as layers n_layer .. 2 n_layer - 1: a rule of only the checkpoints that have them,
    // so other models keep their images
    bool mot_gen = false;
    for (const std::string & h : headers)
        mot_gen = mot_gen || h.find("_mot_gen") != std::string::npos;
    if (mot_gen)
        qml_sha256_update(hs, "mot_gen layers", 14);
    // MXFP8 rows kept instead of Q8_0 (tag weight-image-before-mxfp8): only checkpoints with E8M0 block scales
    // (weight_scale_inv of U8), so other models keep their images
    bool mxfp8 = false;
    for (const std::string & h : headers)
        for (size_t at = h.find(".weight_scale_inv\""); at != std::string::npos && !mxfp8; at = h.find(".weight_scale_inv\"", at + 1))
        {
            const size_t end = h.find('}', at);
            mxfp8 = end != std::string::npos && h.substr(at, end - at).find("\"U8\"") != std::string::npos;
        }
    if (mxfp8 && want == QML_DTYPE_UNKNOWN)
        qml_sha256_update(hs, "mxfp8 rows kept", 15);
    // NVFP4 experts kept as QML_TENSOR_T_NVFP4 and FP8 with one scale per tensor as F16: only checkpoints with
    // weight_scale_2 (ModelOpt NVFP4), so other models keep their images
    bool nvfp4 = false;
    for (const std::string & h : headers)
        nvfp4 = nvfp4 || h.find(".weight_scale_2\"") != std::string::npos;
    if (nvfp4)
        qml_sha256_update(hs, "nvfp4 blocks kept", 17);
    // SubFP4 matrices kept as QML_TENSOR_T_E8FP4: only checkpoints with e8_codes, so other models keep their images
    bool e8fp4 = false;
    for (const std::string & h : headers)
        e8fp4 = e8fp4 || h.find(".e8_codes\"") != std::string::npos;
    if (e8fp4)
        qml_sha256_update(hs, "e8fp4 matrices kept, nvfp4lr", 28);
    uint8_t fp[32];
    qml_sha256_final(hs, fp);
    char hex[17];
    snprintf(hex, sizeof hex, "%016llx", QML_CAST(unsigned long long, (QML_CAST(uint64_t, fp[0]) << 56) | (QML_CAST(uint64_t, fp[1]) << 48) |
                                                               (QML_CAST(uint64_t, fp[2]) << 40) | (QML_CAST(uint64_t, fp[3]) << 32) |
                                                               (QML_CAST(uint64_t, fp[4]) << 24) | (QML_CAST(uint64_t, fp[5]) << 16) |
                                                               (QML_CAST(uint64_t, fp[6]) << 8) | fp[7]));
    const std::string img = image_dir(s->dir) + "/" + hex + ".qimg";
    if ((r = open_image(s, img, fp)) == QML_OK)
    {
        *out = &s->base;
        return QML_OK;
    }
    // first open: the source tensors, converted into the image
    priv_t * p = new priv_t;
    s->priv = p;
    p->permute_heads_q = s->base.hparams.n_head;
    p->permute_heads_k = s->base.hparams.n_head_kv;
    std::vector<qml_tensor_desc_t> descs;
    // FP8 scales may sit in another shard than their weight: every "<w>_scale" first
    struct scale_t
    {
        int32_t     shard;
        uint64_t    offset;
        qml_dtype_t dtype;
        uint64_t    n;          // values (the product of its shape)
    };
    std::map<std::string, scale_t> scales;
    std::map<std::string, scale_t> gscales;     // "<w>.weight_scale_2" of "<w>.weight" (NVFP4 global scales)
    // (layer, role) -> matrices read as one tensor: MoE experts stacked as a third dimension, or (Raon-1 Q | K | V) by rows
    struct group_t
    {
        qml_tensor_desc_t  d;
        std::vector<src_t> parts;
        bool               by_rows = false;
    };
    std::map<std::pair<int, int>, group_t> groups;
    // NVFP4 experts: layer -> [3][n_expert] global scales (gate, up, down; NaN = not seen)
    std::map<int, std::vector<float>> gscale_of;
    // Mistral 5 (arch mistral5): per block the wide residual's factors (sigmoid of the read logits of the mixer, FFN and
    // shortcut reads; 2 sigmoid of the write logits; 1 - max_forget sigmoid(-retention logit)), the three causal convs of a
    // gated delta product block, and the routed experts' MXFP4 parts (one tensor per expert in the file)
    const bool m5 = s->base.arch == QML_ARCH_MISTRAL5;
    struct m5_block_t
    {
        std::vector<float> read[3], write[2], retain[2], conv[3];
    };
    std::map<int, m5_block_t> m5_blocks;
    std::vector<float> m5_final;
    std::map<std::pair<int, int>, std::vector<src_t>> m5_experts;
    // Muse Glimmer (spec transform muse_glimmer): per layer q_proj and gate_proj, read together into one attn_q below
    const bool muse = qml_spec_has_xform(s->base.spec, "muse_glimmer") != 0;
    std::map<int, std::vector<src_t>> muse_qg;
    const float muse_out_mul = QML_CAST(float, num(lm_config(cfg), "output_multiplier", 1.0));
    std::string m5_mixers;
    std::vector<int> m5_block_of;                           // the file numbers sublayers (layers.N: a mixer or an FFN): N -> block
    double m5_forget = 0.0;
    uint32_t m5_streams = 0;
    if (m5)
    {
        const qml_json_t * mx = cfg.get("mistral5_mixers"), * fg = cfg.get("mistral5_max_forget"), * ns = cfg.get("mistral5_streams");
        m5_mixers = mx && mx->kind == qml_json_t::STR ? mx->str : "";
        m5_forget = fg && fg->kind == qml_json_t::NUM ? fg->num : 0.0;
        m5_streams = ns && ns->kind == qml_json_t::NUM ? QML_CAST(uint32_t, ns->num) : 0;
        const qml_json_t * fs = cfg.get("mistral5_ffns");
        if (m5_mixers.size() != s->base.hparams.n_layer || !fs || fs->kind != qml_json_t::STR || fs->str.size() != m5_mixers.size() || !m5_streams ||
            m5_streams > 8)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: mistral5_mixers / mistral5_ffns / mistral5_streams", s->dir));
        for (size_t b = 0; b < m5_mixers.size(); b++)
        {
            m5_block_of.push_back(QML_CAST(int, b));              // the mixer
            if (fs->str[b] != 'n')
                m5_block_of.push_back(QML_CAST(int, b));          // its FFN
        }
        if (s->base.hparams.mtp_layers)
            m5_mixers += '*';                                     // the MTP layer (layer n_layer): attention
    }
    std::vector<qml_json_t> hjs(shards.size());
    for (size_t i = 0; i < shards.size(); i++)
    {
        if (!qml_json_parse(headers[i].data(), headers[i].size(), &hjs[i], &err) || hjs[i].kind != qml_json_t::OBJ)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: header JSON %s", shards[i].c_str(), err.c_str()));
        for (const auto & kv : hjs[i].obj)
        {
            // "<w>.weight_scale" of "<w>.weight" (FP8), "<w>.weight_scale_inv" of "<w>.weight" (MXFP8), "<w>_scales" of
            // "<w>_blocks" (gpt-oss MXFP4)
            std::string key;
            if (kv.first.size() > 15 && !kv.first.compare(kv.first.size() - 15, 15, ".weight_scale_2"))
            {
                const qml_json_t * dt = kv.second.get("dtype");
                const qml_json_t * off = kv.second.get("data_offsets");
                if (dt && off && off->arr.size() == 2)
                    gscales[kv.first.substr(0, kv.first.size() - 8)] = { QML_CAST(int32_t, i), 8 + headers[i].size() + QML_CAST(uint64_t, off->arr[0].num),
                                                                         qml_st_dtype_from_str(dt->str.c_str()), 1 };
                continue;
            }
            if (kv.first.size() > 13 && !kv.first.compare(kv.first.size() - 13, 13, ".weight_scale"))
                key = kv.first.substr(0, kv.first.size() - 6);
            else if (kv.first.size() > 17 && !kv.first.compare(kv.first.size() - 17, 17, ".weight_scale_inv"))
            {
                // only E8M0 bytes (MXFP8); float block scales (DeepSeek-V3 / Qwen3 FP8, [rows / 128][cols / 128]) stay refused
                const qml_json_t * t = kv.second.get("dtype");
                if (!t || t->kind != qml_json_t::STR || t->str != "U8")
                    continue;
                key = kv.first.substr(0, kv.first.size() - 10);
            }
            else if (kv.first.size() > 7 && !kv.first.compare(kv.first.size() - 7, 7, "_scales"))
                key = kv.first.substr(0, kv.first.size() - 7) + "_blocks";
            else
                continue;
            const qml_json_t * dt = kv.second.get("dtype");
            const qml_json_t * off = kv.second.get("data_offsets");
            const qml_json_t * sh = kv.second.get("shape");
            uint64_t nv = 1;
            for (size_t k = 0; sh && sh->kind == qml_json_t::ARR && k < sh->arr.size(); k++)
                nv *= QML_CAST(uint64_t, sh->arr[k].num);
            if (dt && off && off->arr.size() == 2)
                scales[key] = { QML_CAST(int32_t, i), 8 + headers[i].size() + QML_CAST(uint64_t, off->arr[0].num), qml_st_dtype_from_str(dt->str.c_str()), nv };
        }
    }
    for (size_t i = 0; i < shards.size(); i++)
    {
        const int fd = open(shards[i].c_str(), O_RDONLY);
        void * map = fd >= 0 ? mmap(nullptr, sizes[i], PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        p->shard_fd.push_back(fd);
        p->shard_map.push_back(map == MAP_FAILED ? nullptr : map);
        p->shard_size.push_back(sizes[i]);
        if (!p->shard_map.back())
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "%s: mmap", shards[i].c_str()));
    }
    // SubFP4: the data and bytes of any tensor of the files by name (a matrix's parts may sit in several shards)
    const auto sub_data = [&](const std::string & key, uint64_t bytes) -> const uint8_t * {
        for (size_t i = 0; i < hjs.size(); i++)
        {
            const qml_json_t * t = hjs[i].get(key.c_str());
            const qml_json_t * off = t ? t->get("data_offsets") : nullptr;
            if (off && off->arr.size() == 2 && QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num) == bytes)
                return QML_PTR_CAST(const uint8_t *, p->shard_map[i]) + 8 + headers[i].size() + QML_CAST(uint64_t, off->arr[0].num);
        }
        return nullptr;
    };
    // the src_t of a SubFP4 matrix from its first tensor's shape (codes, int8 values or packed nibbles); false: parts missing
    const auto sub_src = [&](src_t & y, src_t::sub_t kind, const std::string & key) {
        const uint64_t n = QML_CAST(uint64_t, y.shape[0]), k = QML_CAST(uint64_t, y.shape[1]) * (kind == src_t::SUB_E8 ? 8 : kind == src_t::SUB_Q8 ? 1 : 2);
        const std::string b = key.substr(0, key.rfind('.') + 1);
        y.shape[1] = QML_CAST(int64_t, k), y.sub = kind;
        y.dtype = kind == src_t::SUB_E8 ? QML_DTYPE_E8FP4 : kind == src_t::SUB_Q8 ? QML_DTYPE_Q8_0 : QML_DTYPE_NVFP4_LR;
        if (kind == src_t::SUB_E8)
        {
            y.aux[0] = sub_data(b + "e8_scales_idx4", n * (k / 64)), y.aux[1] = sub_data(b + "e8_alpha_row", n * 4), y.aux[2] = sub_data(b + "e8_rht_signs", k);
            return n % 32 == 0 && k % 128 == 0 && (k / 8 + 63) / 64 * 64 + n / 4 + 64 <= 4 * n && y.aux[0] && y.aux[1] && y.aux[2];
        }
        if (kind == src_t::SUB_Q8)
            return k % 32 == 0 && (y.aux[0] = sub_data(b + "q8_scales", n * (k / 16))) != nullptr;
        y.aux[0] = sub_data(b + "nvfp4_scales", n * (k / 16)), y.aux[1] = sub_data(b + "nvfp4_alpha", n * 4);
        y.aux[2] = sub_data(b + "nvfp4_lr_A", n * 128), y.aux[3] = sub_data(b + "nvfp4_lr_B", 128 * k);
        return n % 32 == 0 && k % 256 == 0 && 128 * k + 272 + k / 32 + k <= 8 * n && y.aux[0] && y.aux[1] && y.aux[2] && y.aux[3];
    };
    for (size_t i = 0; i < shards.size(); i++)
    {
        const qml_json_t & hj = hjs[i];
        const uint64_t data0 = 8 + headers[i].size();
        for (const auto & kv : hj.obj)
        {
            if (kv.first == "__metadata__")
                continue;
            // the language model of a multimodal checkpoint: "language_model.model.*" / "model.language_model.*"
            std::string name = kv.first;
            if (name.compare(0, 21, "language_model.model.") == 0)
                name = "model." + name.substr(21);
            else if (name.compare(0, 21, "model.language_model.") == 0)
                name = "model." + name.substr(21);
            else if (name.compare(0, 15, "language_model.") == 0)
                name = name.substr(15);
            // SubFP4: a matrix's first tensor stands for "<matrix>.weight"
            src_t::sub_t sub = src_t::SUB_NONE;
            if (e8fp4)
                for (const auto & e : { std::make_pair(".e8_codes", src_t::SUB_E8), std::make_pair(".q8_weight", src_t::SUB_Q8),
                                        std::make_pair(".nvfp4_q_packed", src_t::SUB_NVFP4_LR) })
                {
                    const size_t en = strlen(e.first);
                    if (name.size() > en && !name.compare(name.size() - en, en, e.first))
                        sub = e.second, name = name.substr(0, name.size() - en) + ".weight";
                }
            // Amazon Ergo (spec transform ergo): its own names without "model." (layers.N.*, tok_embeddings, norm, output)
            const bool ergo = qml_spec_has_xform(s->base.spec, "ergo") != 0;
            if (ergo)
            {
                if (name == "tok_embeddings.weight")
                    name = "model.embed_tokens.weight";
                else if (name == "norm.weight")
                    name = "model.norm.weight";
                else if (name == "output.weight")
                    name = "lm_head.weight";
                else if (name.compare(0, 7, "layers.") == 0)
                    name = "model." + name;
            }
            const bool raon = qml_spec_has_xform(s->base.spec, "raon1_linear_attn") != 0;
            if (raon)
            {
                // the per-layer embedding tensors under the generic table's names
                static const char * const ple[3][2] = { { "model.per_layer_inputs.table", "model.embed_tokens_per_layer.weight" },
                                                        { "model.per_layer_inputs.embedding_projection", "model.per_layer_model_projection.weight" },
                                                        { "model.per_layer_inputs.projection_norm.weight", "model.per_layer_projection_norm.weight" } };
                for (const auto & pn : ple)
                    if (name == pn[0])
                        name = pn[1];
                // Raon-1 mini: the routed experts under the numbered experts' names
                const size_t me = name.find(".moe.experts.");
                if (me != std::string::npos)
                    name.replace(me, 5, ".mlp.");
            }
            // MTP layers (Qwen4): mtp.layers.K.* is layer n_layer + K, the fusion weights and the final stream read (mtp.*) are
            // per-layer tensors of layer n_layer (the spec's hf_names)
            if (name.compare(0, 4, "mtp.") == 0 && s->base.hparams.mtp_layers)
            {
                int k = 0, pos = 0;
                char buf[32];
                if (sscanf(name.c_str(), "mtp.layers.%d.%n", &k, &pos) == 1 && pos > 0)
                    snprintf(buf, sizeof buf, "model.layers.%u.", s->base.hparams.n_layer + QML_CAST(uint32_t, k)), name = buf + name.substr(QML_CAST(size_t, pos));
                else
                    snprintf(buf, sizeof buf, "model.layers.%u.", s->base.hparams.n_layer), name = buf + name.substr(4);
            }
            // MoT generation weights (SenseNova U1): model.layers.N.<x>_mot_gen.* is generation layer N, kept as layer N + n_layer of
            // the same role (the final norm model.norm_mot_gen has its own role, QML_ROLE_OUTPUT_NORM_GEN)
            int16_t gen_off = 0;
            const size_t mg = name.find("_mot_gen");
            if (mg != std::string::npos && name.compare(0, 13, "model.layers.") == 0)
                name.erase(mg, 8), gen_off = QML_CAST(int16_t, s->base.hparams.n_layer);
            qml_tensor_role_t role;
            int16_t layer;
            qml_tensor_xform_t xf;
            const qml_json_t * dt = kv.second.get("dtype");
            const qml_json_t * sh = kv.second.get("shape");
            const qml_json_t * off = kv.second.get("data_offsets");
            // Amazon Ergo: the fused attention.wqkv [Q rows | K rows | V rows, hidden] -> attn_q / attn_k / attn_v (rows picked);
            // the routed experts feed_forward.{up,down}_proj as U8 [n_expert][rows][cols / 2] (two FP4 values a byte, the low
            // nibble first) with feed_forward.{up,down}_proj_scale [n_expert][rows][cols / 32] (E8M0): the bytes of gpt-oss's
            // blocks [n_expert][rows][cols / 32][16], read as MXFP4 the same way; no gate tensor (ReLU^2 of up)
            if (ergo)
            {
                int ln = -1, pos = 0;
                char which[32] = { 0 };
                const qml_hparams_t & h = s->base.hparams;
                if (sscanf(name.c_str(), "model.layers.%d.attention.wqkv.weight%n", &ln, &pos) == 1 && pos == QML_CAST(int, name.size()))
                {
                    const int64_t nq = QML_CAST(int64_t, h.n_head) * h.head_dim_k, nk = QML_CAST(int64_t, h.n_head_kv) * h.head_dim_k;
                    const qml_dtype_t sd = dt ? qml_st_dtype_from_str(dt->str.c_str()) : QML_DTYPE_UNKNOWN;
                    if (!sd || !sh || !off || off->arr.size() != 2 || sh->arr.size() != 2 || QML_CAST(int64_t, sh->arr[0].num) != nq + 2 * nk)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: shape against the heads", kv.first.c_str()));
                    const int64_t cols = QML_CAST(int64_t, sh->arr[1].num);
                    const qml_tensor_role_t er[3] = { QML_ROLE_ATTN_Q, QML_ROLE_ATTN_K, QML_ROLE_ATTN_V };
                    const int64_t at[3] = { 0, nq, nq + nk }, n[3] = { nq, nk, nk };
                    for (int k = 0; k < 3; k++)
                    {
                        src_t y;
                        y.shard = QML_CAST(uint16_t, i);
                        y.dtype = sd;
                        y.n_dims = 2;
                        for (int64_t ri = 0; ri < n[k]; ri++)
                            y.perm_rows.push_back(at[k] + ri);
                        y.shape[0] = n[k];
                        y.shape[1] = cols;
                        y.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
                        y.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
                        qml_tensor_desc_t d;
                        memset(&d, 0, sizeof d);
                        d.n_dims = 2;
                        for (int q = 0; q < QML_MAX_DIMS; q++)
                            d.ne[q] = 1;
                        d.ne[0] = cols;
                        d.ne[1] = n[k];
                        const qml_dtype_t td = want != QML_DTYPE_UNKNOWN && !(want == QML_DTYPE_Q8_0 && cols % 32) ? want : sd;
                        d.dtype = QML_CAST(uint16_t, td);
                        d.n_bytes = QML_CAST(uint64_t, n[k]) * row_bytes(td, cols);
                        d.role = QML_CAST(uint16_t, er[k]);
                        d.layer = QML_CAST(int16_t, ln);
                        qml_tensor_map_name(QML_FORMAT_GGUF, er[k], ln, d.name, sizeof d.name);
                        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
                        descs.push_back(d);
                        p->src.push_back(y);
                    }
                    continue;
                }
                if (sscanf(name.c_str(), "model.layers.%d.feed_forward.%31[a-z_]%n", &ln, which, &pos) == 2 && pos == QML_CAST(int, name.size()))
                {
                    const std::string w = which;
                    if (w == "up_proj_scale" || w == "down_proj_scale")
                        continue;                                  // read with its blocks
                    if (w == "up_proj" || w == "down_proj")
                    {
                        const qml_json_t * sc = hj.get((kv.first + "_scale").c_str());
                        const qml_json_t * sdt = sc ? sc->get("dtype") : nullptr, * ssh = sc ? sc->get("shape") : nullptr;
                        const qml_json_t * soff = sc ? sc->get("data_offsets") : nullptr;
                        if (!dt || dt->str != "U8" || !sh || sh->arr.size() != 3 || !off || off->arr.size() != 2 || !sdt || sdt->str != "U8" || !ssh ||
                            ssh->arr.size() != 3 || !soff || soff->arr.size() != 2 || ssh->arr[2].num * 16 != sh->arr[2].num ||
                            ssh->arr[0].num != sh->arr[0].num || ssh->arr[1].num != sh->arr[1].num)
                            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: MXFP4 bytes with their E8M0 scales",
                                                      kv.first.c_str()));
                        src_t x;
                        x.shard = QML_CAST(uint16_t, i);
                        x.dtype = QML_DTYPE_U8;
                        x.n_dims = 4;
                        x.shape[0] = QML_CAST(int64_t, sh->arr[0].num);
                        x.shape[1] = QML_CAST(int64_t, sh->arr[1].num);
                        x.shape[2] = QML_CAST(int64_t, ssh->arr[2].num);
                        x.shape[3] = 16;
                        x.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
                        x.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
                        x.mxfp4 = true;
                        x.scale_shard = QML_CAST(int32_t, i);
                        x.scale_offset = data0 + QML_CAST(uint64_t, soff->arr[0].num);
                        x.scale_dtype = QML_DTYPE_U8;
                        qml_tensor_desc_t d;
                        memset(&d, 0, sizeof d);
                        for (int q = 0; q < QML_MAX_DIMS; q++)
                            d.ne[q] = 1;
                        d.n_dims = 3;                              // [cols, rows, n_expert] MXFP4
                        d.ne[0] = x.shape[2] * 32;
                        d.ne[1] = x.shape[1];
                        d.ne[2] = x.shape[0];
                        d.dtype = QML_DTYPE_MXFP4;
                        d.n_bytes = QML_CAST(uint64_t, d.ne[1] * d.ne[2]) * row_bytes(QML_DTYPE_MXFP4, d.ne[0]);
                        d.role = QML_CAST(uint16_t, w == "up_proj" ? QML_ROLE_FFN_UP_EXPS : QML_ROLE_FFN_DOWN_EXPS);
                        d.layer = QML_CAST(int16_t, ln);
                        qml_tensor_map_name(QML_FORMAT_GGUF, QML_CAST(qml_tensor_role_t, d.role), ln, d.name, sizeof d.name);
                        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
                        descs.push_back(d);
                        p->src.push_back(x);
                        continue;
                    }
                }
            }
            // Mistral 5: its own names (layers.N.* by block, tok_embeddings, norm, output); the vision tensors are not read yet
            // (docs/MODEL-MISTRAL5.md)
            bool m5_mapped = false;
            if (m5)
            {
                const std::string & nm = kv.first;
                const auto floats = [&](std::vector<float> & out) -> bool {
                    if (!dt || !sh || !off || off->arr.size() != 2 || sh->arr.size() > 2)
                        return false;
                    uint64_t n = 1;
                    for (const auto & e : sh->arr)
                        n *= QML_CAST(uint64_t, e.num);
                    const qml_dtype_t sd = qml_st_dtype_from_str(dt->str.c_str());
                    if (!sd || n == 0 || n > (1u << 24))
                        return false;
                    out.resize(n);
                    to_f32_row(QML_PTR_CAST(const uint8_t *, p->shard_map[i]) + data0 + QML_CAST(uint64_t, off->arr[0].num), sd, n, out.data());
                    return true;
                };
                const auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
                const bool mtp = nm.compare(0, 4, "mtp_") == 0;
                if ((mtp && !s->base.hparams.mtp_layers) || nm.compare(0, 7, "vision_") == 0 || nm.compare(0, 13, "patch_merger.") == 0 ||
                    nm.compare(0, 22, "pre_mm_projector_norm.") == 0 ||
                    (!s->base.hparams.idx_n_head && nm.find(".indexer.") != std::string::npos))
                    continue;
                if (nm.size() > 14 && !nm.compare(nm.size() - 14, 14, ".qscale_weight"))
                    continue;                                      // Nano: the FP8 block scales beside BF16 weights (read as BF16)
                if (nm == "wide_residual_readout.read_logit")
                {
                    if (!floats(m5_final) || m5_final.size() != m5_streams)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: shape", nm.c_str()));
                    for (float & v : m5_final)
                        v = sigmoid(v);
                    continue;
                }
                int ln = -1, en = -1, pos = 0;
                char rest[96] = { 0 };
                const bool mtp_l = mtp && sscanf(nm.c_str(), "mtp_layers.%d.%95s", &ln, rest) == 2 && ln == 0;
                if (mtp_l || sscanf(nm.c_str(), "layers.%d.%95s", &ln, rest) == 2)
                {
                    if (mtp_l)
                        ln = 0;
                    else if (ln < 0 || QML_CAST(size_t, ln) >= m5_block_of.size())
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: sublayer past hybrid_layer_pattern", nm.c_str()));
                    ln = mtp_l ? QML_CAST(int, s->base.hparams.n_layer) : m5_block_of[QML_CAST(size_t, ln)];
                    const std::string r = rest;
                    m5_block_t none;
                    m5_block_t & b = mtp_l ? none : m5_blocks[ln];
                    static const struct { const char * n; int kind, row; } k_wide[] = {
                        { "attention_connection.reader.read_logit", 0, 0 }, { "ffn_connection.reader.read_logit", 0, 1 },
                        { "shortcut_moe_reader.read_logit", 0, 2 }, { "attention_connection.writer.write_logit", 1, 0 },
                        { "ffn_connection.writer.write_logit", 1, 1 }, { "attention_connection.writer.discount.retention_logit", 2, 0 },
                        { "ffn_connection.writer.discount.retention_logit", 2, 1 } };
                    bool wide = false;
                    for (const auto & w : k_wide)
                        if (r == w.n)
                        {
                            std::vector<float> & v = w.kind == 0 ? b.read[w.row] : w.kind == 1 ? b.write[w.row] : b.retain[w.row];
                            if (!floats(v) || v.size() != m5_streams)
                                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: shape", nm.c_str()));
                            for (float & x : v)
                                x = w.kind == 0 ? sigmoid(x) : w.kind == 1 ? 2.0f * sigmoid(x) : QML_CAST(float, 1.0 - m5_forget * sigmoid(-x));
                            wide = true;
                        }
                    if (wide)
                        continue;
                    const int conv = r == "attention.q_conv1d.weight" ? 0 : r == "attention.k_conv1d.weight" ? 1 : r == "attention.v_conv1d.weight" ? 2 : -1;
                    if (conv >= 0)
                    {
                        if (!floats(b.conv[conv]))
                            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: shape", nm.c_str()));
                        continue;
                    }
                    char which[8] = { 0 };
                    if (sscanf(r.c_str(), "experts.%d.%7[a-z0-9].weight%n", &en, which, &pos) == 2 && pos == QML_CAST(int, r.size()) && en >= 0)
                    {
                        // MXFP4: U8 [rows][cols / 2] (two FP4 values a byte, the low nibble first) and weight_scale U8 [rows][cols / 32]
                        // (E8M0): gpt-oss's blocks of one expert, read as MXFP4 the same way (read_mxfp4)
                        const qml_json_t * sc = hj.get((nm + "_scale").c_str());
                        const qml_json_t * ssh = sc ? sc->get("shape") : nullptr, * soff = sc ? sc->get("data_offsets") : nullptr;
                        const bool w1 = !strcmp(which, "w1"), w2 = !strcmp(which, "w2");
                        if ((!w1 && !w2) || !dt || dt->str != "U8" || !sh || sh->arr.size() != 2 || !off || off->arr.size() != 2 || !ssh ||
                            ssh->arr.size() != 2 || !soff || soff->arr.size() != 2 || ssh->arr[1].num * 16 != sh->arr[1].num || ssh->arr[0].num != sh->arr[0].num)
                            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: MXFP4 bytes with their E8M0 scales", nm.c_str()));
                        src_t x;
                        x.shard = QML_CAST(uint16_t, i);
                        x.dtype = QML_DTYPE_U8;
                        x.n_dims = 4;
                        x.shape[0] = 1;
                        x.shape[1] = QML_CAST(int64_t, sh->arr[0].num);
                        x.shape[2] = QML_CAST(int64_t, ssh->arr[1].num);
                        x.shape[3] = 16;
                        x.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
                        x.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
                        x.mxfp4 = true;
                        x.scale_shard = QML_CAST(int32_t, i);
                        x.scale_offset = data0 + QML_CAST(uint64_t, soff->arr[0].num);
                        x.scale_dtype = QML_DTYPE_U8;
                        std::vector<src_t> & parts = m5_experts[{ ln, QML_CAST(int, w1 ? QML_ROLE_FFN_UP_EXPS : QML_ROLE_FFN_DOWN_EXPS) }];
                        if (parts.size() <= QML_CAST(size_t, en))
                            parts.resize(QML_CAST(size_t, en) + 1);
                        parts[QML_CAST(size_t, en)] = x;
                        continue;
                    }
                    if (r.size() > 13 && r.compare(r.size() - 13, 13, ".weight_scale") == 0)
                        continue;                                  // read with its expert's bytes
                    const bool gdp = m5_mixers[QML_CAST(size_t, ln)] == 'M';
                    static const struct { const char * n; qml_tensor_role_t gdp, attn; } k_roles[] = {
                        { "attention_norm.weight", QML_ROLE_ATTN_NORM, QML_ROLE_ATTN_NORM }, { "ffn_norm.weight", QML_ROLE_FFN_NORM, QML_ROLE_FFN_NORM },
                        { "shortcut_moe_pre_norm.weight", QML_ROLE_SHORTCUT_NORM, QML_ROLE_SHORTCUT_NORM },
                        { "attention.wq.weight", QML_ROLE_ATTN_Q, QML_ROLE_ATTN_Q }, { "attention.wk.weight", QML_ROLE_ATTN_K, QML_ROLE_ATTN_K },
                        { "attention.wv.weight", QML_ROLE_ATTN_V, QML_ROLE_ATTN_V }, { "attention.wo.weight", QML_ROLE_SSM_OUT, QML_ROLE_ATTN_OUT },
                        { "attention.w_beta.weight", QML_ROLE_SSM_BETA, QML_ROLE_UNKNOWN }, { "attention.w_decay.weight", QML_ROLE_SSM_ALPHA, QML_ROLE_UNKNOWN },
                        { "attention.decay.A_log", QML_ROLE_SSM_A, QML_ROLE_UNKNOWN }, { "attention.decay.dt_bias", QML_ROLE_SSM_DT_BIAS, QML_ROLE_UNKNOWN },
                        { "attention.o_norm.weight", QML_ROLE_SSM_NORM, QML_ROLE_UNKNOWN }, { "attention.wo_gate.weight", QML_ROLE_ATTN_GATE, QML_ROLE_UNKNOWN },
                        { "attention.indexer.wq_b.weight", QML_ROLE_UNKNOWN, QML_ROLE_IDX_Q_B }, { "attention.indexer.wk.weight", QML_ROLE_UNKNOWN, QML_ROLE_IDX_K },
                        { "attention.indexer.weights_proj.weight", QML_ROLE_UNKNOWN, QML_ROLE_IDX_WEIGHTS },
                        { "attention.indexer.k_norm.weight", QML_ROLE_UNKNOWN, QML_ROLE_IDX_K_NORM },
                        { "attention.indexer.k_norm.bias", QML_ROLE_UNKNOWN, QML_ROLE_IDX_K_NORM_B },
                        { "attention.indexer.q_input_norm.weight", QML_ROLE_UNKNOWN, QML_ROLE_IDX_IN_NORM },
                        { "attention.indexer.q_input_norm.bias", QML_ROLE_UNKNOWN, QML_ROLE_IDX_IN_NORM_B },
                        { "gate.weight", QML_ROLE_FFN_GATE_INP, QML_ROLE_FFN_GATE_INP }, { "router_biases", QML_ROLE_FFN_EXP_PROBS_B, QML_ROLE_FFN_EXP_PROBS_B },
                        { "routed_expert_down_proj.weight", QML_ROLE_LATENT_DOWN, QML_ROLE_LATENT_DOWN },
                        { "routed_expert_up_proj.weight", QML_ROLE_LATENT_UP, QML_ROLE_LATENT_UP },
                        { "routed_expert_norm.weight", QML_ROLE_LATENT_NORM, QML_ROLE_LATENT_NORM },
                        { "shared_experts.w1.weight", QML_ROLE_FFN_UP_SHEXP, QML_ROLE_FFN_UP_SHEXP },
                        { "shared_experts.w2.weight", QML_ROLE_FFN_DOWN_SHEXP, QML_ROLE_FFN_DOWN_SHEXP },
                        { "ffn.ffn.w1.weight", QML_ROLE_FFN_UP, QML_ROLE_FFN_UP }, { "ffn.ffn.w2.weight", QML_ROLE_FFN_DOWN, QML_ROLE_FFN_DOWN } };
                    for (const auto & e : k_roles)
                        if (r == e.n)
                            role = gdp ? e.gdp : e.attn, m5_mapped = role != QML_ROLE_UNKNOWN;
                    if (!m5_mapped)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: not a Mistral 5 tensor of a %s block", nm.c_str(),
                                                  gdp ? "gated delta product" : "attention"));
                    layer = QML_CAST(int16_t, ln);
                }
                else
                {
                    // the MTP layer's fusion [n_embd][embedding | hidden row], the two parts' norms, the norm after the layer
                    role = nm == "mtp_linear.weight" ? QML_ROLE_MTP_FC_HIDDEN : nm == "mtp_norm_e.weight" ? QML_ROLE_MTP_NORM_EMBD
                         : nm == "mtp_norm_h.weight" ? QML_ROLE_MTP_NORM_HIDDEN : nm == "mtp_norm.weight" ? QML_ROLE_MTP_NORM_OUT
                         : nm == "tok_embeddings.weight" ? QML_ROLE_TOKEN_EMBD : nm == "norm.weight" ? QML_ROLE_OUTPUT_NORM
                         : nm == "output.weight" ? QML_ROLE_OUTPUT : QML_ROLE_UNKNOWN;
                    if (role == QML_ROLE_UNKNOWN)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: not a Mistral 5 tensor", nm.c_str()));
                    layer = QML_CAST(int16_t, mtp ? QML_CAST(int, s->base.hparams.n_layer) : -1);
                    m5_mapped = true;
                }
                xf = QML_XFORM_NONE;
            }
            // gpt-oss experts: model.layers.N.mlp.experts.{gate_up,down}_proj_{blocks,scales,bias}, all
            // experts in one tensor; gate_up rows (bias columns) alternate gate / up
            {
                int ln = -1, pos = 0;
                char which[24] = { 0 };
                if (sscanf(name.c_str(), "model.layers.%d.mlp.experts.%23[a-z_]%n", &ln, which, &pos) == 2 && pos == QML_CAST(int, name.size()))
                {
                    const std::string w = which;
                    // Qwen3.5 MoE: every expert in one plain tensor [n_expert, rows, cols]; gate_up rows are the gate's first,
                    // then the up's (llama.cpp conversion/qwen.py splits it on that axis). Each expert's rows become a part
                    // of the stacked tensors below, as numbered experts do. Qwen3-VL MoE (spec transform qwen3vlmoe_experts)
                    // stores [n_expert, cols, rows]: transformers transposes it at load, the parts are read by column
                    if ((w == "gate_up_proj" || w == "down_proj") && dt && dt->kind == qml_json_t::STR && dt->str != "U8")
                    {
                        const qml_dtype_t sd = qml_st_dtype_from_str(dt->str.c_str());
                        if (!sd || !sh || !off || off->arr.size() != 2 || sh->arr.size() != 3)
                            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: dtype / shape", kv.first.c_str()));
                        const bool by_col = qml_spec_has_xform(s->base.spec, "qwen3vlmoe_experts");
                        const int64_t ne = QML_CAST(int64_t, sh->arr[0].num), nr = QML_CAST(int64_t, sh->arr[by_col ? 2 : 1].num), nc = QML_CAST(int64_t, sh->arr[by_col ? 1 : 2].num);
                        const int nk = w == "gate_up_proj" ? 2 : 1;
                        if (ne <= 0 || nr % nk)
                            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: shape", kv.first.c_str()));
                        const int64_t rows = nr / nk;
                        const uint64_t rb = row_bytes(sd, nc);
                        for (int k = 0; k < nk; k++)
                        {
                            const qml_tensor_role_t er = w == "down_proj" ? QML_ROLE_FFN_DOWN_EXPS : k == 0 ? QML_ROLE_FFN_GATE_EXPS : QML_ROLE_FFN_UP_EXPS;
                            qml_tensor_desc_t d;
                            memset(&d, 0, sizeof d);
                            d.n_dims = 2;
                            for (int q = 0; q < QML_MAX_DIMS; q++)
                                d.ne[q] = 1;
                            d.ne[0] = nc;
                            d.ne[1] = rows;
                            qml_dtype_t td = want != QML_DTYPE_UNKNOWN ? want : sd == QML_DTYPE_F8_E4M3 ? QML_DTYPE_BF16 : sd;
                            if (td == QML_DTYPE_Q8_0 && nc % 32)
                                td = QML_DTYPE_BF16;
                            d.dtype = QML_CAST(uint16_t, td);
                            d.n_bytes = QML_CAST(uint64_t, rows) * row_bytes(td, nc);
                            d.role = QML_CAST(uint16_t, er);
                            d.layer = QML_CAST(int16_t, ln);
                            qml_tensor_map_name(QML_FORMAT_GGUF, er, ln, d.name, sizeof d.name);
                            d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
                            group_t & e = groups[{ ln, QML_CAST(int, er) }];
                            if (e.d.n_bytes == 0)
                                e.d = d;
                            e.parts.resize(QML_CAST(size_t, ne));
                            for (int64_t x = 0; x < ne; x++)
                            {
                                src_t part;
                                part.shard = QML_CAST(uint16_t, i);
                                part.dtype = sd;
                                part.n_dims = 2;
                                part.shape[0] = rows;
                                part.shape[1] = nc;
                                part.offset = data0 + QML_CAST(uint64_t, off->arr[0].num) + (QML_CAST(uint64_t, x) * QML_CAST(size_t, nr) + (by_col ? 0 : QML_CAST(uint64_t, k) * QML_CAST(size_t, rows))) * rb;
                                part.bytes = QML_CAST(uint64_t, by_col ? nr : rows) * rb;
                                part.col_width = by_col ? nr : 0;
                                part.col_first = by_col ? QML_CAST(int64_t, k) * rows : 0;
                                e.parts[QML_CAST(size_t, x)] = part;
                            }
                        }
                        continue;
                    }
                    const bool gu = w.compare(0, 13, "gate_up_proj_") == 0, dn = w.compare(0, 10, "down_proj_") == 0;
                    const std::string part = gu ? w.substr(13) : dn ? w.substr(10) : "";
                    if (part == "scales")
                        continue;                                  // read with its blocks
                    if (part != "blocks" && part != "bias")
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: expert tensor not handled", kv.first.c_str()));
                    src_t x;
                    x.shard = QML_CAST(uint16_t, i);
                    x.dtype = dt ? qml_st_dtype_from_str(dt->str.c_str()) : QML_DTYPE_UNKNOWN;
                    if (!x.dtype || !sh || !off || off->arr.size() != 2 || sh->arr.size() != (part == "blocks" ? 4u : 2u))
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: dtype / shape", kv.first.c_str()));
                    x.n_dims = QML_CAST(uint8_t, sh->arr.size());
                    for (size_t k = 0; k < sh->arr.size(); k++)
                        x.shape[k] = QML_CAST(int64_t, sh->arr[k].num);
                    x.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
                    x.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
                    if (part == "blocks")
                    {
                        auto sc = scales.find(kv.first);
                        if (x.dtype != QML_DTYPE_U8 || x.shape[3] != 16 || sc == scales.end() || sc->second.dtype != QML_DTYPE_U8)
                            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: MXFP4 blocks without scales", kv.first.c_str()));
                        x.mxfp4 = true;
                        x.scale_shard = sc->second.shard;
                        x.scale_offset = sc->second.offset;
                        x.scale_dtype = QML_DTYPE_U8;
                    }
                    const qml_tensor_role_t roles[2][2] = { { QML_ROLE_FFN_GATE_EXPS, QML_ROLE_FFN_UP_EXPS },
                                                            { QML_ROLE_FFN_GATE_EXPS_BIAS, QML_ROLE_FFN_UP_EXPS_BIAS } };
                    const bool bias = part == "bias";
                    for (int k = 0; k < (gu ? 2 : 1); k++)
                    {
                        src_t y = x;
                        y.pick = QML_CAST(uint8_t, gu ? k + 1 : 0);
                        qml_tensor_desc_t d;
                        memset(&d, 0, sizeof d);
                        for (int q = 0; q < QML_MAX_DIMS; q++)
                            d.ne[q] = 1;
                        if (bias)
                        {
                            d.n_dims = 2;                          // [n_ff, n_expert] F32
                            d.ne[0] = gu ? x.shape[1] / 2 : x.shape[1];
                            d.ne[1] = x.shape[0];
                            d.dtype = QML_DTYPE_F32;
                        }
                        else
                        {
                            d.n_dims = 3;                          // [cols, rows, n_expert] MXFP4
                            d.ne[0] = x.shape[2] * 32;
                            d.ne[1] = gu ? x.shape[1] / 2 : x.shape[1];
                            d.ne[2] = x.shape[0];
                            d.dtype = QML_DTYPE_MXFP4;
                        }
                        d.n_bytes = QML_CAST(uint64_t, d.ne[1] * d.ne[2]) * row_bytes(QML_CAST(qml_dtype_t, d.dtype), d.ne[0]);
                        d.role = QML_CAST(uint16_t, dn ? (bias ? QML_ROLE_FFN_DOWN_EXPS_BIAS : QML_ROLE_FFN_DOWN_EXPS) : roles[bias][k]);
                        d.layer = QML_CAST(int16_t, ln);
                        qml_tensor_map_name(QML_FORMAT_GGUF, QML_CAST(qml_tensor_role_t, d.role), ln, d.name, sizeof d.name);
                        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
                        descs.push_back(d);
                        p->src.push_back(y);
                    }
                    continue;
                }
            }
            // Qwen3-Next: linear_attn.in_proj_qkvz [n_k x (q, k, v, z), hidden] -> attn_qkv (every head's q, then k, then v)
            // and attn_gate (every head's z), as llama.cpp conversion/qwen.py Qwen3NextModel splits it
            {
                int ln = -1, pos = 0;
                if (qml_spec_has_xform(s->base.spec, "qwen3next_linear_attn") &&
                    sscanf(name.c_str(), "model.layers.%d.linear_attn.in_proj_qkvz.weight%n", &ln, &pos) == 1 && pos == QML_CAST(int, name.size()))
                {
                    const qml_hparams_t & h = s->base.hparams;
                    const int64_t nk = h.ssm_n_group, nv = h.ssm_dt_rank, hk = h.ssm_d_state, hv = nv ? h.ssm_d_inner / nv : 0;
                    const int64_t vpk = nk ? nv / nk : 0, per = 2 * hk + 2 * vpk * hv;
                    const qml_dtype_t sd = dt ? qml_st_dtype_from_str(dt->str.c_str()) : QML_DTYPE_UNKNOWN;
                    if (!sd || !sh || !off || off->arr.size() != 2 || sh->arr.size() != 2 || !nk || !hv || nv % nk ||
                        QML_CAST(int64_t, sh->arr[0].num) != nk * per)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: shape against the linear attention heads",
                                                  kv.first.c_str()));
                    const int64_t cols = QML_CAST(int64_t, sh->arr[1].num);
                    std::vector<int64_t> qkv, z;
                    for (int64_t part = 0; part < 3; part++)            // q, k, v of every key head in turn
                        for (int64_t g = 0; g < nk; g++)
                        {
                            const int64_t at = g * per + (part == 0 ? 0 : part == 1 ? hk : 2 * hk), n = part < 2 ? hk : vpk * hv;
                            for (int64_t ri = 0; ri < n; ri++)
                                qkv.push_back(at + ri);
                        }
                    for (int64_t g = 0; g < nk; g++)
                        for (int64_t ri = 0; ri < vpk * hv; ri++)
                            z.push_back(g * per + 2 * hk + vpk * hv + ri);
                    for (int k = 0; k < 2; k++)
                    {
                        src_t y;
                        y.shard = QML_CAST(uint16_t, i);
                        y.dtype = sd;
                        y.n_dims = 2;
                        y.perm_rows = k == 0 ? qkv : z;
                        y.shape[0] = QML_CAST(int64_t, y.perm_rows.size());
                        y.shape[1] = cols;
                        y.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
                        y.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
                        const qml_tensor_role_t er = k == 0 ? QML_ROLE_ATTN_QKV : QML_ROLE_ATTN_GATE;
                        qml_tensor_desc_t d;
                        memset(&d, 0, sizeof d);
                        d.n_dims = 2;
                        for (int q = 0; q < QML_MAX_DIMS; q++)
                            d.ne[q] = 1;
                        d.ne[0] = cols;
                        d.ne[1] = y.shape[0];
                        const qml_dtype_t td = want != QML_DTYPE_UNKNOWN && !(want == QML_DTYPE_Q8_0 && cols % 32) ? want : sd;
                        d.dtype = QML_CAST(uint16_t, td);
                        d.n_bytes = QML_CAST(uint64_t, y.shape[0]) * row_bytes(td, cols);
                        d.role = QML_CAST(uint16_t, er);
                        d.layer = QML_CAST(int16_t, ln);
                        qml_tensor_map_name(QML_FORMAT_GGUF, er, ln, d.name, sizeof d.name);
                        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
                        descs.push_back(d);
                        p->src.push_back(y);
                    }
                    continue;
                }
            }
            // Muse Glimmer: the attention output gate gate_proj [HQ x D, hidden] (sigmoid(x gate_proj) times the attention output)
            // kept with q_proj for the q_gate layout of attn_q [HQ][2][D] (each head's D query rows, then its D gate rows), below
            if (muse)
            {
                int ln = -1, pos = 0;
                char which[8] = { 0 };
                if (sscanf(name.c_str(), "model.layers.%d.self_attn.%7[a-z]_proj.weight%n", &ln, which, &pos) == 2 &&
                    pos == QML_CAST(int, name.size()) && ln >= 0 && (!strcmp(which, "q") || !strcmp(which, "gate")))
                {
                    src_t y;
                    y.shard = QML_CAST(uint16_t, i);
                    y.dtype = dt ? qml_st_dtype_from_str(dt->str.c_str()) : QML_DTYPE_UNKNOWN;
                    if ((!y.dtype && !sub) || !sh || sh->arr.size() != 2 || !off || off->arr.size() != 2)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: dtype / shape", kv.first.c_str()));
                    y.n_dims = 2;
                    y.shape[0] = QML_CAST(int64_t, sh->arr[0].num);
                    y.shape[1] = QML_CAST(int64_t, sh->arr[1].num);
                    y.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
                    y.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
                    if (sub && !sub_src(y, sub, kv.first))
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: a part of the matrix is missing", kv.first.c_str()));
                    std::vector<src_t> & qg = muse_qg[ln];
                    qg.resize(2);
                    qg[!strcmp(which, "q") ? 0 : 1] = y;
                    continue;
                }
            }
            // MoE experts: model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight (stacked below)
            int expert = -1;
            {
                int ln = -1, en = -1, pos = 0;
                char which[16] = { 0 };
                if (sscanf(name.c_str(), "model.layers.%d.mlp.experts.%d.%15[a-z]_proj.weight%n", &ln, &en, which, &pos) == 3 &&
                    pos == QML_CAST(int, name.size()))
                {
                    role = !strcmp(which, "gate") ? QML_ROLE_FFN_GATE_EXPS : !strcmp(which, "up") ? QML_ROLE_FFN_UP_EXPS
                         : !strcmp(which, "down") ? QML_ROLE_FFN_DOWN_EXPS : QML_ROLE_UNKNOWN;
                    if (role == QML_ROLE_UNKNOWN)
                        continue;
                    layer = QML_CAST(int16_t, ln);
                    xf = QML_XFORM_NONE;
                    expert = en;
                }
            }
            // Raon-1 recurrent layers: the Q, K, V projections and their causal convs stacked in that order into attn_qkv /
            // ssm_conv1d (rows of the three one after another, as the gated delta net reads them)
            int stack_at = -1;
            if (raon)
            {
                int ln = -1, pos = 0;
                char c = 0, which[12] = { 0 };
                if (sscanf(name.c_str(), "model.layers.%d.self_attn.%c_%11[a-z0-9].weight%n", &ln, &c, which, &pos) == 3 && pos == QML_CAST(int, name.size()) &&
                    (c == 'q' || c == 'k' || c == 'v') && (!strcmp(which, "proj") || !strcmp(which, "conv1d")) && ln >= 0 &&
                    qml_hparams_layer_recurrent(&s->base.hparams, QML_CAST(uint32_t, ln)))
                {
                    role = !strcmp(which, "proj") ? QML_ROLE_ATTN_QKV : QML_ROLE_SSM_CONV1D;
                    layer = QML_CAST(int16_t, ln);
                    xf = QML_XFORM_NONE;
                    stack_at = c == 'q' ? 0 : c == 'k' ? 1 : 2;
                }
            }
            // per-layer embedding of kind QML_PLE_NGRAM (Qwen4): model.layers.N.ple.ple_embedding.ngram_embedding.shard_K.weight, the K-th
            // equal row range of the layer's tables, stacked by rows in K order
            int ngram_part = -1;
            {
                int ln = -1, k = -1, pos = 0;
                if (sscanf(name.c_str(), "model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight%n", &ln, &k, &pos) == 2 &&
                    pos == QML_CAST(int, name.size()) && ln >= 0 && ln < 64 && k >= 0)
                {
                    role = QML_ROLE_PLE_TABLE;
                    layer = QML_CAST(int16_t, ln);
                    xf = QML_XFORM_NONE;
                    ngram_part = k;
                }
            }
            if (!m5_mapped && expert < 0 && stack_at < 0 && ngram_part < 0 && qml_tensor_map_resolve(s->base.spec, QML_FORMAT_SAFETENSORS, name.c_str(), &role, &layer, &xf) != QML_OK)
                continue;                                          // not used by the engine (e.g. rotary inv_freq, vision tower)
            if (raon && layer >= 0 && qml_hparams_layer_recurrent(&s->base.hparams, QML_CAST(uint32_t, layer)))
            {
                if (role == QML_ROLE_ATTN_OUT)
                    role = QML_ROLE_SSM_OUT;                       // o_proj of a recurrent layer
            }
            if (gen_off && layer >= 0)
                layer = QML_CAST(int16_t, layer + gen_off);
            src_t x;
            x.shard = QML_CAST(uint16_t, i);
            x.dtype = dt ? qml_st_dtype_from_str(dt->str.c_str()) : QML_DTYPE_UNKNOWN;
            if ((!x.dtype && !(sub && sh && sh->arr.size() == 2)) || !sh || !off || off->arr.size() != 2 || sh->arr.size() > QML_MAX_DIMS || (sh->arr.empty() && !raon))
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: dtype / shape", kv.first.c_str()));
            x.n_dims = QML_CAST(uint8_t, sh->arr.size());
            for (size_t k = 0; k < sh->arr.size(); k++)
                x.shape[k] = QML_CAST(int64_t, sh->arr[k].num);
            if (!x.n_dims)
                x.n_dims = 1, x.shape[0] = 1;                      // a scalar (Raon-mHC scales): one value
            if (sub && !sub_src(x, sub, kv.first))
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: a part of the matrix is missing", kv.first.c_str()));
            if ((raon || m5) && role == QML_ROLE_SSM_A)
                x.neg_exp = true;                                  // A_log kept as the role defines it: -exp(A_log)
            if (role == QML_ROLE_TOKEN_EMBD && x.n_dims == 2 && x.shape[0] > QML_CAST(int64_t, s->base.hparams.n_vocab))
                x.shape[0] = s->base.hparams.n_vocab;          // rows past the vocabulary (Gemma 3) are not kept
            if (role == QML_ROLE_ATTN_QKV && layer >= 0 && !s->base.hparams.full_attn_interval)
                s->base.hparams.qkv_layout = QML_QKV_FUSED;     // Phi-3 qkv_proj (not the gated delta net's)
            x.offset = data0 + QML_CAST(uint64_t, off->arr[0].num);
            x.bytes = QML_CAST(uint64_t, off->arr[1].num) - QML_CAST(uint64_t, off->arr[0].num);
            // Mistral 5: the attention blocks' one K / V head (MQA, 32 query heads) read twice, as two KV heads of 16 query heads
            // each (the attention kernels take at most 16 a KV head); each query head reads the same values (mistral5_hf_hparams:
            // n_head_kv 2; Nano's 16 query heads read the one head)
            if (m5_mapped && s->base.hparams.n_head_kv == 2 && layer >= 0 && m5_mixers[QML_CAST(size_t, layer)] == '*' && (role == QML_ROLE_ATTN_K || role == QML_ROLE_ATTN_V) &&
                x.n_dims == 2)
            {
                const int64_t n = x.shape[0];
                for (int k = 0; k < 2; k++)
                    for (int64_t ri = 0; ri < n; ri++)
                        x.perm_rows.push_back(ri);
                x.shape[0] = 2 * n;
            }
            // Amazon Ergo keeps the router and the shared expert as [in][out]: read by column into [out][in]
            if (ergo && x.n_dims == 2 && (role == QML_ROLE_FFN_GATE_INP || role == QML_ROLE_FFN_UP_SHEXP || role == QML_ROLE_FFN_DOWN_SHEXP))
            {
                const int64_t in = x.shape[0], outn = x.shape[1];
                x.shape[0] = outn, x.shape[1] = in, x.col_width = outn, x.col_first = 0;
            }
            // Gemma RMSNorm multiplies by (1 + w): the GGUF conversion stores w + 1
            // (Qwen3.5 too, except the gated delta net's own norm)
            x.add_one = s->base.spec->norm_add_one &&
                        (role == QML_ROLE_ATTN_NORM || role == QML_ROLE_ATTN_POST_NORM || role == QML_ROLE_FFN_NORM ||
                         role == QML_ROLE_FFN_POST_NORM || role == QML_ROLE_ATTN_Q_NORM || role == QML_ROLE_ATTN_K_NORM ||
                         role == QML_ROLE_OUTPUT_NORM || role == QML_ROLE_MHC_ATTN_NORM || role == QML_ROLE_MHC_FFN_NORM ||
                         role == QML_ROLE_MHC_OUT_NORM || role == QML_ROLE_PLE_KEY_NORM || role == QML_ROLE_PLE_QUERY_NORM ||
                         role == QML_ROLE_PLE_CONV_NORM || role == QML_ROLE_IDX_Q_NORM || role == QML_ROLE_IDX_K_NORM ||
                         role == QML_ROLE_MTP_NORM_EMBD || role == QML_ROLE_MTP_NORM_HIDDEN || role == QML_ROLE_MTP_NORM_OUT);
            // Muse Glimmer: the four layer norms multiply by (1 + w), the final norm by w; the token table's rows normalized as the
            // embedding's weight-less RMS norm does; the output matrix times output_multiplier
            if (muse)
            {
                x.add_one = role == QML_ROLE_ATTN_NORM || role == QML_ROLE_ATTN_POST_NORM || role == QML_ROLE_FFN_NORM ||
                            role == QML_ROLE_FFN_POST_NORM;
                if (role == QML_ROLE_TOKEN_EMBD)
                    x.rms_eps = s->base.hparams.norm_eps;
                if (role == QML_ROLE_OUTPUT)
                    x.mul = muse_out_mul;
            }
            if (qml_spec_has_xform(s->base.spec, "qwen35_linear_attn"))
                qwen35_xform(s->base.hparams, role, x, true);
            else if (qml_spec_has_xform(s->base.spec, "qwen3next_linear_attn"))
                qwen35_xform(s->base.hparams, role, x, false);
            // ModelOpt NVFP4 experts: U8 [rows][cols / 2] with E4M3 scales [rows][cols / 16] and a global scale
            if (expert >= 0 && x.dtype == QML_DTYPE_U8 && x.n_dims == 2)
            {
                auto sc = scales.find(kv.first);
                auto gs = gscales.find(kv.first);
                const int64_t rows = x.shape[0], cols = x.shape[1] * 2;
                if (sc == scales.end() || gs == gscales.end() || sc->second.dtype != QML_DTYPE_F8_E4M3 || gs->second.dtype != QML_DTYPE_F32 ||
                    cols % 32 || sc->second.n != QML_CAST(uint64_t, rows) * QML_CAST(uint64_t, cols / 16))
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: U8 expert without NVFP4 scales", kv.first.c_str()));
                const uint32_t ne = s->base.hparams.n_expert;
                const int k = role == QML_ROLE_FFN_GATE_EXPS ? 0 : role == QML_ROLE_FFN_UP_EXPS ? 1 : 2;
                if (!ne || QML_CAST(uint32_t, expert) >= ne)
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: expert past n_expert", kv.first.c_str()));
                std::vector<float> & g = gscale_of[layer];
                if (g.empty())
                    g.assign(3 * QML_CAST(size_t, ne), NAN);
                memcpy(&g[QML_CAST(size_t, k) * ne + QML_CAST(size_t, expert)], QML_PTR_CAST(const uint8_t *, p->shard_map[QML_CAST(size_t, gs->second.shard)]) + gs->second.offset, 4);
                x.nvfp4 = true;
                x.shape[1] = cols;
                x.scale_shard = sc->second.shard;
                x.scale_offset = sc->second.offset;
                x.scale_dtype = sc->second.dtype;
            }
            // FP8 with one scale for the whole tensor: the Qwen4 n-gram table shards share "<...>.ngram_embedding.weight_scale"
            if (x.dtype == QML_DTYPE_F8_E4M3 && ngram_part >= 0)
            {
                std::string key = kv.first;
                const size_t at = key.rfind(".shard_");
                if (at != std::string::npos)
                    key = key.substr(0, at) + ".weight";
                auto sc = scales.find(key);
                if (sc == scales.end() || sc->second.n != 1 || (sc->second.dtype != QML_DTYPE_F32 && sc->second.dtype != QML_DTYPE_BF16))
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: FP8 table without its weight_scale", kv.first.c_str()));
                x.scale_shard = sc->second.shard;
                x.scale_offset = sc->second.offset;
                x.scale_dtype = sc->second.dtype;
                x.tensor_scale = true;
                // the F16 copy is exact when every e4m3 x scale is an F16 value (the scale's significant bits and an e4m3's fit)
                float tsv = 0.0f;
                to_f32_row(QML_PTR_CAST(const uint8_t *, p->shard_map[QML_CAST(size_t, x.scale_shard)]) + x.scale_offset, x.scale_dtype, 1, &tsv);
                for (int c = 0; c < 256 && ngram_part == 0; c++)
                {
                    const float v = f8e4m3(QML_CAST(uint8_t, c)) * tsv;
                    if (std::isfinite(v) && QML_FLOAT_NOT_EQ(qml_cpu_f16_to_f32(qml_cpu_f32_to_f16(v)), v))
                    {
                        qml_log(QML_LOG_WARN, "model", "%s: FP8 x %g is not exact in F16 (code 0x%02x); the table is rounded to F16", kv.first.c_str(),
                                QML_CAST(double, tsv), QML_CAST(unsigned, c));
                        break;
                    }
                }
            }
            if (x.dtype == QML_DTYPE_F8_E4M3 && !x.tensor_scale)
            {
                auto sc = scales.find(kv.first);
                if (sc == scales.end() || !sc->second.dtype)
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: FP8 without its weight_scale",
                                              kv.first.c_str()));
                x.scale_shard = sc->second.shard;
                x.scale_offset = sc->second.offset;
                x.scale_dtype = sc->second.dtype;
                uint64_t rows = 1;
                for (int k = 0; k + 1 < x.n_dims; k++)
                    rows *= QML_CAST(uint64_t, x.shape[k]);
                const uint64_t cols = QML_CAST(uint64_t, x.shape[x.n_dims - 1]);
                if (x.scale_dtype == QML_DTYPE_U8)                 // E8M0 bytes (MXFP8): one per 32 values of a row
                {
                    if (cols % 32 || sc->second.n != rows * (cols / 32))
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: MXFP8 scales not one per 32 values", kv.first.c_str()));
                    x.scale_block = 32;
                }
                else if (sc->second.n != rows)                     // one scale per row
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: FP8 scales other than one per row", kv.first.c_str()));
            }
            qml_tensor_desc_t d;
            memset(&d, 0, sizeof d);
            d.n_dims = x.n_dims;
            for (int k = 0; k < QML_MAX_DIMS; k++)
                d.ne[k] = 1;
            for (int k = 0; k < x.n_dims; k++)
                d.ne[k] = x.shape[x.n_dims - 1 - k];            // row-major -> GGUF order (ne[0] the row)
            d.role = QML_CAST(uint16_t, role);
            d.layer = layer;
            d.xform = QML_CAST(uint8_t, xf);
            // F32 as convert_hf_to_gguf keeps them: 1-D tensors, the MoE router, biases
            const bool f32 = x.n_dims == 1 || role == QML_ROLE_FFN_GATE_INP || role == QML_ROLE_FFN_GATE_INP_BIAS ||
                             role == QML_ROLE_FFN_GATE_INP_SHEXP ||
                             role == QML_ROLE_SSM_CONV1D || role == QML_ROLE_PLE_CONV;
            // FP8 rows with one scale per row as BF16; MXFP8 expert rows (Raon-1 mini) kept as MXFP8 blocks (E8M0 byte + 32 E4M3
            // values), which the expert kernels read as they are (qml_tensor_moe_f16, the bf16 expansion of qml_tensor_moe_ffn);
            // MXFP8 rows of other matrices as Q8_0 (the same 32-value blocks; no matvec reads MXFP8)
            // NVFP4 experts kept as QML_TENSOR_T_NVFP4 blocks (whatever the wanted type); FP8 with one tensor scale as F16: the
            // n-gram tables' e4m3 x scale values are exact in F16 when the scale has at most 8 significant bits (checked at load)
            qml_dtype_t td = x.sub ? x.dtype : x.nvfp4 ? QML_DTYPE_NVFP4 : x.tensor_scale ? QML_DTYPE_F16 : f32 ? QML_DTYPE_F32 : want != QML_DTYPE_UNKNOWN ? want
                           : x.dtype == QML_DTYPE_F8_E4M3 ? (!x.scale_block ? QML_DTYPE_BF16 : expert >= 0 ? QML_DTYPE_MXFP8 : QML_DTYPE_Q8_0)
                           : x.dtype;
            if (td == QML_DTYPE_Q8_0 && (x.shape[x.n_dims - 1] % 32 || (m5 && (role == QML_ROLE_IDX_Q_B || role == QML_ROLE_IDX_K || role == QML_ROLE_IDX_WEIGHTS))))
                td = QML_DTYPE_BF16;                                // rows not a multiple of the block; Mistral 5's indexer
            d.dtype = QML_CAST(uint16_t, td);
            int64_t rows = 1;
            for (int k = 0; k + 1 < x.n_dims; k++)
                rows *= x.shape[k];
            d.n_bytes = QML_CAST(uint64_t, rows) * row_bytes(td, x.shape[x.n_dims - 1]);
            qml_tensor_map_name(QML_FORMAT_GGUF, role, layer, d.name, sizeof d.name);
            d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
            if (stack_at >= 0 || expert >= 0 || ngram_part >= 0)
            {
                group_t & g = groups[{ layer, QML_CAST(int, role) }];
                const size_t at = QML_CAST(size_t, stack_at >= 0 ? stack_at : expert >= 0 ? expert : ngram_part);
                if (g.d.n_bytes == 0)
                    g.d = d, g.by_rows = stack_at >= 0 || ngram_part >= 0;
                if (at >= g.parts.size())
                    g.parts.resize(stack_at >= 0 ? 3 : at + 1);
                g.parts[at] = x;
                continue;
            }
            descs.push_back(d);
            p->src.push_back(x);
        }
    }
    // matrices read as one tensor, the parts in order (read_src reads them one after another): MoE experts as one
    // [cols, rows, n_expert] tensor per layer and kind; row stacks (Raon-1 Q | K | V) as one [cols, rows of all parts]
    for (auto & kv : groups)
    {
        qml_tensor_desc_t d = kv.second.d;
        const std::vector<src_t> & parts = kv.second.parts;
        for (const src_t & x : parts)
            if (x.n_dims != 2 || x.shape[0] != parts[0].shape[0] || x.shape[1] != parts[0].shape[1])
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: %s missing or of other shapes", d.name,
                                          kv.second.by_rows ? "row parts" : "experts"));
        d.n_dims = kv.second.by_rows ? 2 : 3;
        (kv.second.by_rows ? d.ne[1] : d.ne[2]) *= QML_CAST(int64_t, parts.size());
        d.n_bytes *= parts.size();
        src_t x;
        x.parts = parts;
        x.dtype = parts[0].dtype;
        x.n_dims = d.n_dims;
        descs.push_back(d);
        p->src.push_back(x);
    }
    // Mistral 5: the computed tensors of each block (F32): wide_read [3][streams] (mixer, FFN, shortcut; a read the block lacks
    // stays 0), wide_write and wide_retain [2][streams] (mixer, FFN), ssm_conv1d [q | k | v rows][kernel] of a gated delta
    // product block; the final read wide_read [streams]; the routed experts as one [cols, rows, n_expert] MXFP4 tensor per
    // block and kind (the experts' parts in order)
    const auto m5_gen = [&](qml_tensor_role_t role, int layer, int64_t ne0, int64_t ne1, std::vector<float> v) {
        qml_tensor_desc_t d;
        memset(&d, 0, sizeof d);
        d.n_dims = ne1 > 1 ? 2 : 1;
        d.ne[0] = ne0, d.ne[1] = ne1, d.ne[2] = d.ne[3] = 1;
        d.role = QML_CAST(uint16_t, role);
        d.layer = QML_CAST(int16_t, layer);
        d.dtype = QML_DTYPE_F32;
        d.n_bytes = v.size() * 4;
        qml_tensor_map_name(QML_FORMAT_GGUF, role, layer, d.name, sizeof d.name);
        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
        descs.push_back(d);
        src_t x;
        x.gen = std::move(v);
        p->src.push_back(x);
    };
    // Muse Glimmer: attn_q of each layer as the q_gate layout [HQ][2][D] (head h: its D q_proj rows, then its D gate_proj rows,
    // each read as a part); the weight-less Q / K norms as weights of ones
    if (muse)
    {
        const qml_hparams_t & h = s->base.hparams;
        const int64_t D = h.head_dim_k, HQ = h.n_head;
        for (uint32_t l = 0; l < h.n_layer; l++)
        {
            auto it = muse_qg.find(QML_CAST(int, l));
            if (it == muse_qg.end() || it->second.size() != 2 || !it->second[0].dtype || !it->second[1].dtype ||
                it->second[0].shape[0] != HQ * D || it->second[1].shape[0] != HQ * D || it->second[0].shape[1] != it->second[1].shape[1] ||
                it->second[0].dtype != it->second[1].dtype)
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "layer %u: q_proj and gate_proj of %lld rows", l,
                                          QML_CAST(long long, HQ * D)));
            const int64_t cols = it->second[0].shape[1];
            const qml_dtype_t sd = it->second[0].dtype;
            const bool e8 = it->second[0].sub == src_t::SUB_E8;
            // the matvec signs and rotates the input once for both matrices (and for the FFN's gate and up, checked below)
            if (e8 && (it->second[1].sub != src_t::SUB_E8 || memcmp(it->second[0].aux[2], it->second[1].aux[2], QML_CAST(size_t, cols))))
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "layer %u: q_proj and gate_proj of other input signs", l));
            const qml_dtype_t td = !e8 && want != QML_DTYPE_UNKNOWN && !(want == QML_DTYPE_Q8_0 && cols % 32) ? want : sd;
            qml_tensor_desc_t d;
            memset(&d, 0, sizeof d);
            d.n_dims = 2;
            for (int q = 0; q < QML_MAX_DIMS; q++)
                d.ne[q] = 1;
            d.ne[0] = cols;
            d.ne[1] = 2 * HQ * D;
            d.dtype = QML_CAST(uint16_t, td);
            d.n_bytes = QML_CAST(uint64_t, 2 * HQ * D) * row_bytes(td, cols);
            d.role = QML_CAST(uint16_t, QML_ROLE_ATTN_Q);
            d.layer = QML_CAST(int16_t, l);
            qml_tensor_map_name(QML_FORMAT_GGUF, QML_ROLE_ATTN_Q, QML_CAST(int, l), d.name, sizeof d.name);
            d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
            src_t x;
            x.dtype = sd;
            x.n_dims = 2;
            for (int64_t hh = 0; hh < HQ; hh++)
                for (int k = 0; k < 2; k++)
                {
                    src_t part = it->second[QML_CAST(size_t, k)];
                    part.shape[0] = D;
                    for (int64_t r = 0; r < D; r++)
                        part.perm_rows.push_back(hh * D + r);
                    x.parts.push_back(part);
                }
            descs.push_back(d);
            p->src.push_back(x);
            m5_gen(QML_ROLE_ATTN_Q_NORM, QML_CAST(int, l), D, 1, std::vector<float>(QML_CAST(size_t, D), 1.0f));
            m5_gen(QML_ROLE_ATTN_K_NORM, QML_CAST(int, l), D, 1, std::vector<float>(QML_CAST(size_t, D), 1.0f));
        }
    }
    if (e8fp4)
        for (size_t a = 0; a < descs.size(); a++)
            for (size_t b = 0; b < descs.size() && descs[a].role == QML_ROLE_FFN_GATE && p->src[a].sub == src_t::SUB_E8; b++)
                if (descs[b].role == QML_ROLE_FFN_UP && descs[b].layer == descs[a].layer &&
                    (p->src[b].sub != src_t::SUB_E8 || memcmp(p->src[a].aux[2], p->src[b].aux[2], QML_CAST(size_t, descs[a].ne[0]))))
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "layer %d: the FFN's gate and up of other input signs", descs[a].layer));
    if (m5)
    {
        if (m5_final.size() != m5_streams || m5_blocks.size() != s->base.hparams.n_layer)
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: the wide residual's tensors", s->dir));
        m5_gen(QML_ROLE_WIDE_READ, -1, m5_streams, 1, m5_final);
        for (auto & kv : m5_blocks)
        {
            m5_block_t & b = kv.second;
            if (b.read[0].empty() || b.write[0].empty() || b.retain[0].empty())
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "block %d: the mixer's wide residual logits", kv.first));
            std::vector<float> rd(3 * m5_streams, 0.0f), wr(2 * m5_streams, 0.0f), rt(2 * m5_streams, 0.0f);
            for (int k = 0; k < 3; k++)
                if (!b.read[k].empty())
                    std::copy(b.read[k].begin(), b.read[k].end(), rd.begin() + k * m5_streams);
            for (int k = 0; k < 2; k++)
            {
                if (!b.write[k].empty())
                    std::copy(b.write[k].begin(), b.write[k].end(), wr.begin() + k * m5_streams);
                if (!b.retain[k].empty())
                    std::copy(b.retain[k].begin(), b.retain[k].end(), rt.begin() + k * m5_streams);
            }
            m5_gen(QML_ROLE_WIDE_READ, kv.first, m5_streams, 3, rd);
            m5_gen(QML_ROLE_WIDE_WRITE, kv.first, m5_streams, 2, wr);
            m5_gen(QML_ROLE_WIDE_RETAIN, kv.first, m5_streams, 2, rt);
            if (m5_mixers[QML_CAST(size_t, kv.first)] == 'M')
            {
                const uint32_t kw = s->base.hparams.ssm_d_conv;
                std::vector<float> cv;
                for (int k = 0; k < 3; k++)
                {
                    if (b.conv[k].empty() || !kw || b.conv[k].size() % kw)
                        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "block %d: q / k / v causal convs", kv.first));
                    cv.insert(cv.end(), b.conv[k].begin(), b.conv[k].end());
                }
                const int64_t rows = QML_CAST(int64_t, cv.size() / kw);
                m5_gen(QML_ROLE_SSM_CONV1D, kv.first, kw, rows, std::move(cv));
            }
        }
        for (auto & kv : m5_experts)
        {
            const std::vector<src_t> & parts = kv.second;
            for (const src_t & x : parts)
                if (!x.mxfp4 || x.shape[1] != parts[0].shape[1] || x.shape[2] != parts[0].shape[2])
                    return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "block %d: experts missing or of other shapes", kv.first.first));
            qml_tensor_desc_t d;
            memset(&d, 0, sizeof d);
            d.n_dims = 3;                                          // [cols, rows, n_expert] MXFP4
            d.ne[0] = parts[0].shape[2] * 32;
            d.ne[1] = parts[0].shape[1];
            d.ne[2] = QML_CAST(int64_t, parts.size());
            d.ne[3] = 1;
            d.dtype = QML_DTYPE_MXFP4;
            d.n_bytes = QML_CAST(uint64_t, d.ne[1] * d.ne[2]) * row_bytes(QML_DTYPE_MXFP4, d.ne[0]);
            d.role = QML_CAST(uint16_t, kv.first.second);
            d.layer = QML_CAST(int16_t, kv.first.first);
            qml_tensor_map_name(QML_FORMAT_GGUF, QML_CAST(qml_tensor_role_t, d.role), kv.first.first, d.name, sizeof d.name);
            d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
            descs.push_back(d);
            src_t x;
            x.parts = parts;
            x.dtype = QML_DTYPE_U8;
            x.n_dims = 3;
            p->src.push_back(x);
        }
    }
    // NVFP4 experts: each layer's global scales as one F32 [3][n_expert] tensor (gate, up, down)
    for (auto & kv : gscale_of)
    {
        for (float v : kv.second)
            if (!(v > 0.0f) || !std::isfinite(v))
                return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "layer %d: an NVFP4 expert without its weight_scale_2", kv.first));
        qml_tensor_desc_t d;
        memset(&d, 0, sizeof d);
        d.n_dims = 2;
        d.ne[0] = QML_CAST(int64_t, kv.second.size() / 3);
        d.ne[1] = 3;
        d.ne[2] = d.ne[3] = 1;
        d.role = QML_CAST(uint16_t, QML_ROLE_FFN_GSCALE_EXPS);
        d.layer = QML_CAST(int16_t, kv.first);
        d.dtype = QML_DTYPE_F32;
        d.n_bytes = kv.second.size() * 4;
        qml_tensor_map_name(QML_FORMAT_GGUF, QML_ROLE_FFN_GSCALE_EXPS, kv.first, d.name, sizeof d.name);
        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
        descs.push_back(d);
        src_t x;
        x.gen = kv.second;
        p->src.push_back(x);
    }
    // tensors the conversion makes from config.json (F32, one per model)
    auto gen_tensor = [&](qml_tensor_role_t role, const std::vector<float> & v) {
        qml_tensor_desc_t d;
        memset(&d, 0, sizeof d);
        d.n_dims = 1;
        d.ne[0] = QML_CAST(int64_t, v.size());
        d.ne[1] = d.ne[2] = d.ne[3] = 1;
        d.role = QML_CAST(uint16_t, role);
        d.layer = -1;
        d.dtype = QML_DTYPE_F32;
        d.n_bytes = v.size() * 4;
        qml_tensor_map_name(QML_FORMAT_GGUF, role, -1, d.name, sizeof d.name);
        d.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, d.name, strlen(d.name)));
        descs.push_back(d);
        src_t x;
        x.gen = v;
        p->src.push_back(x);
    };
    std::vector<float> rf, rf_short;
    if (qml_spec_has_xform(s->base.spec, "llama3_rope_freqs") && llama3_rope_freqs(cfg, s->base.hparams.head_dim_k, rf))
        gen_tensor(QML_ROLE_ROPE_FREQS, rf);
    // multimodal checkpoints keep the language model's settings in text_config (Gemma 4) or llm_config (SenseNova U1)
    const qml_json_t & tcfg = lm_config(cfg);
    if (qml_spec_has_xform(s->base.spec, "gemma4_rope_freqs") && gemma4_rope_freqs(tcfg, rf))
        gen_tensor(QML_ROLE_ROPE_FREQS, rf);
    if (qml_spec_has_xform(s->base.spec, "longrope_factors"))
    {
        const uint32_t n_rot = s->base.hparams.n_rot ? s->base.hparams.n_rot : s->base.hparams.head_dim_k;
        if (!longrope_factors(cfg, n_rot, rf, rf_short))
            return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: rope_scaling long_factor / short_factor of %u values missing",
                                      s->dir, n_rot / 2));
        gen_tensor(QML_ROLE_ROPE_FACTORS_LONG, rf);
        gen_tensor(QML_ROLE_ROPE_FACTORS_SHORT, rf_short);
    }
    s->base.tensors = QML_PTR_CAST(qml_tensor_desc_t *, calloc(descs.size(), sizeof(qml_tensor_desc_t)));
    memcpy(s->base.tensors, descs.data(), descs.size() * sizeof(qml_tensor_desc_t));
    s->base.n_tensors = QML_CAST(uint32_t, descs.size());
    memcpy(s->base.fingerprint, fp, QML_FINGERPRINT_SIZE);
    const auto t0 = std::chrono::steady_clock::now();
    r = qml_weight_image_build(&s->base, nullptr, img.c_str());
    if (r != QML_OK)
        return fail(r);
    qml_log(QML_LOG_INFO, "model", "%s: weight image %s written in %.1f s", s->dir, img.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    // reopen through the image (the source mappings go)
    for (size_t i = 0; i < p->shard_map.size(); i++)
        munmap(p->shard_map[i], p->shard_size[i]);
    for (int fd : p->shard_fd)
        close(fd);
    delete p;
    s->priv = nullptr;
    free(s->base.tensors);
    s->base.tensors = nullptr;
    if ((r = open_image(s, img, fp)) != QML_OK)
        return fail(QML_IS(r, QML_E_NOT_FOUND) ? qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "image %s unreadable", img.c_str()) : r);
    *out = &s->base;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_st_index
//  in: dir; out (out)
// out: true when read
//------------------------------------------------------------
bool qml_st_index(const std::string & dir, std::map<std::string, qml_st_entry_t> & out)
{
    std::vector<std::string> files;
    std::string t, base = "model";
    qml_json_t ix;
    // the transformers names, else the diffusers ones (diffusion_pytorch_model*: Wan2.2 experts)
    if (!qml_file_read(dir + "/model.safetensors.index.json", t) && access((dir + "/model.safetensors").c_str(), R_OK) != 0 &&
        (qml_file_read(dir + "/diffusion_pytorch_model.safetensors.index.json", t) || access((dir + "/diffusion_pytorch_model.safetensors").c_str(), R_OK) == 0))
        base = "diffusion_pytorch_model";
    else if (t.empty() && access((dir + "/model.safetensors").c_str(), R_OK) != 0 && qml_file_read(dir + "/consolidated.safetensors.index.json", t))
        base = "consolidated";                                  // mistral_common's format (Mistral 5)
    if (!t.empty() && qml_json_parse(t.data(), t.size(), &ix, nullptr))
    {
        const qml_json_t * wm = ix.get("weight_map");
        if (!wm || wm->kind != qml_json_t::OBJ)
            return false;
        for (const auto & kv : wm->obj)
            if (kv.second.kind == qml_json_t::STR && std::find(files.begin(), files.end(), kv.second.str) == files.end())
                files.push_back(kv.second.str);
    }
    else
        files.push_back(base + ".safetensors");
    for (const std::string & fn : files)
    {
        const std::string path = dir + "/" + fn;
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            return false;
        uint64_t hl = 0;
        bool ok = pread(fd, &hl, 8, 0) == 8 && hl > 2 && hl <= QML_ST_MAX_HEADER_BYTES;
        std::string h(ok ? hl : 0, '\0');
        ok = ok && pread(fd, &h[0], hl, 8) == QML_CAST(ssize_t, hl);
        close(fd);
        qml_json_t hj;
        if (!ok || !qml_json_parse(h.data(), h.size(), &hj, nullptr) || hj.kind != qml_json_t::OBJ)
            return false;
        for (const auto & kv : hj.obj)
        {
            if (kv.first == "__metadata__")
                continue;
            const qml_json_t * dt = kv.second.get("dtype"), * sh = kv.second.get("shape"), * of = kv.second.get("data_offsets");
            if (!dt || !sh || !of || of->arr.size() != 2)
                return false;
            qml_st_entry_t e;
            e.file = path, e.dtype = dt->str;
            for (const qml_json_t & d : sh->arr)
                e.shape.push_back(QML_CAST(int64_t, d.num));
            e.off = 8 + hl + QML_CAST(uint64_t, of->arr[0].num);
            e.bytes = QML_CAST(uint64_t, of->arr[1].num) - QML_CAST(uint64_t, of->arr[0].num);
            out[kv.first] = e;
        }
    }
    return true;
}
