// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/gguf/qml_gguf_model.cpp — GGUF loader (the file read by the qml reader, qml_gguf_file).
//
// Reads only the header (metadata + tensor infos) at open; tensor bytes are
// reached through map_tensor (mmap, lazy) or read_tensor (pread).

#include "model/gguf/qml_gguf_model.h"
#include "model/qml_tensor_map.h"
#include "model/qml_model_spec.h"
#include "model/qml_model_load.h"
#include "common/qml_common.h"

#include "model/gguf/qml_gguf_file.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
//------------------------------------------------------------
// metadata helpers
//------------------------------------------------------------
//------------------------------------------------------------
//Func : kv_number
//numeric metadata of any GGUF scalar type (arrays: element 0)
//  in: g — gguf context
//  in: key — metadata key
//  in: out (out) — value
// out: true if found and numeric
//------------------------------------------------------------
bool kv_number(const qml_gguf_t * g, const std::string & key, double * out)
{
    int64_t id = qml_gguf_find_key(g, key.c_str());
    if (id < 0)
        return false;
    switch (qml_gguf_get_kv_type(g, id))
    {
    case QML_GGUF_TYPE_UINT8:   *out = qml_gguf_get_val_u8(g, id);  return true;
    case QML_GGUF_TYPE_INT8:    *out = qml_gguf_get_val_i8(g, id);  return true;
    case QML_GGUF_TYPE_UINT16:  *out = qml_gguf_get_val_u16(g, id); return true;
    case QML_GGUF_TYPE_INT16:   *out = qml_gguf_get_val_i16(g, id); return true;
    case QML_GGUF_TYPE_UINT32:  *out = qml_gguf_get_val_u32(g, id); return true;
    case QML_GGUF_TYPE_INT32:   *out = qml_gguf_get_val_i32(g, id); return true;
    case QML_GGUF_TYPE_FLOAT32: *out = qml_gguf_get_val_f32(g, id); return true;
    case QML_GGUF_TYPE_UINT64:  *out = QML_CAST(double, qml_gguf_get_val_u64(g, id)); return true;
    case QML_GGUF_TYPE_INT64:   *out = QML_CAST(double, qml_gguf_get_val_i64(g, id)); return true;
    case QML_GGUF_TYPE_FLOAT64: *out = qml_gguf_get_val_f64(g, id); return true;
    case QML_GGUF_TYPE_BOOL:    *out = qml_gguf_get_val_bool(g, id) ? 1 : 0; return true;
    case QML_GGUF_TYPE_ARRAY:
    {
        // per-layer arrays (e.g. head_count_kv): take element 0
        if (qml_gguf_get_arr_n(g, id) == 0)
            return false;
        const void * d = qml_gguf_get_arr_data(g, id);
        switch (qml_gguf_get_arr_type(g, id))
        {
        case QML_GGUF_TYPE_UINT32:  *out = (QML_PTR_CAST(const uint32_t *, d))[0]; return true;
        case QML_GGUF_TYPE_INT32:   *out = (QML_PTR_CAST(const int32_t *, d))[0];  return true;
        case QML_GGUF_TYPE_FLOAT32: *out = (QML_PTR_CAST(const float *, d))[0];    return true;
        default: return false;
        }
    }
    default:
        return false;
    }
}

//------------------------------------------------------------
//Func : kv_u32
//unsigned metadata with a default
//  in: g, key
//  in: def — returned when absent
// out: value
//------------------------------------------------------------
uint32_t kv_u32(const qml_gguf_t * g, const std::string & key, uint32_t def)
{
    double v;
    return kv_number(g, key, &v) ? QML_CAST(uint32_t, v) : def;
}

//------------------------------------------------------------
//Func : kv_f32
//float metadata with a default
//  in: g, key
//  in: def — returned when absent
// out: value
//------------------------------------------------------------
float kv_f32(const qml_gguf_t * g, const std::string & key, float def)
{
    double v;
    return kv_number(g, key, &v) ? QML_CAST(float, v) : def;
}

//------------------------------------------------------------
//Func : kv_i32
//signed metadata with a default
//  in: g, key
//  in: def — returned when absent
// out: value
//------------------------------------------------------------
int32_t kv_i32(const qml_gguf_t * g, const std::string & key, int32_t def)
{
    double v;
    return kv_number(g, key, &v) ? QML_CAST(int32_t, v) : def;
}

//------------------------------------------------------------
//Func : kv_str
//string metadata
//  in: g, key
// out: string owned by g, NULL if absent or not a string
//------------------------------------------------------------
const char * kv_str(const qml_gguf_t * g, const char * key)
{
    int64_t id = qml_gguf_find_key(g, key);
    return (id >= 0 && qml_gguf_get_kv_type(g, id) == QML_GGUF_TYPE_STRING) ? qml_gguf_get_val_str(g, id) : nullptr;
}

//------------------------------------------------------------
//Func : dtype_from_ggml
//ggml_type to qml_dtype_t
//  in: t — ggml_type
// out: qml_dtype_t, QML_DTYPE_UNKNOWN if not mapped
//------------------------------------------------------------
qml_dtype_t dtype_from_ggml(int t)
{
    switch (t)
    {
    case QML_GGUF_T_F32:    return QML_DTYPE_F32;
    case QML_GGUF_T_F16:    return QML_DTYPE_F16;
    case QML_GGUF_T_BF16:   return QML_DTYPE_BF16;
    case QML_GGUF_T_I8:     return QML_DTYPE_I8;
    case QML_GGUF_T_I16:    return QML_DTYPE_I16;
    case QML_GGUF_T_I32:    return QML_DTYPE_I32;
    case QML_GGUF_T_I64:    return QML_DTYPE_I64;
    case QML_GGUF_T_Q4_0:   return QML_DTYPE_Q4_0;
    case QML_GGUF_T_Q4_1:   return QML_DTYPE_Q4_1;
    case QML_GGUF_T_Q5_0:   return QML_DTYPE_Q5_0;
    case QML_GGUF_T_Q5_1:   return QML_DTYPE_Q5_1;
    case QML_GGUF_T_Q8_0:   return QML_DTYPE_Q8_0;
    case QML_GGUF_T_Q2_K:   return QML_DTYPE_Q2_K;
    case QML_GGUF_T_Q3_K:   return QML_DTYPE_Q3_K;
    case QML_GGUF_T_Q4_K:   return QML_DTYPE_Q4_K;
    case QML_GGUF_T_Q5_K:   return QML_DTYPE_Q5_K;
    case QML_GGUF_T_Q6_K:   return QML_DTYPE_Q6_K;
    case QML_GGUF_T_IQ4_NL: return QML_DTYPE_IQ4_NL;
    case QML_GGUF_T_MXFP4:  return QML_DTYPE_MXFP4;
    case QML_GGUF_T_IQ2_XXS: return QML_DTYPE_IQ2_XXS;
    case QML_GGUF_T_IQ2_XS: return QML_DTYPE_IQ2_XS;
    case QML_GGUF_T_IQ3_XXS: return QML_DTYPE_IQ3_XXS;
    case QML_GGUF_T_IQ1_S:  return QML_DTYPE_IQ1_S;
    case QML_GGUF_T_IQ3_S:  return QML_DTYPE_IQ3_S;
    case QML_GGUF_T_IQ2_S:  return QML_DTYPE_IQ2_S;
    case QML_GGUF_T_IQ4_XS: return QML_DTYPE_IQ4_XS;
    case QML_GGUF_T_IQ1_M:  return QML_DTYPE_IQ1_M;
    case QML_GGUF_T_TQ1_0:  return QML_DTYPE_TQ1_0;
    case QML_GGUF_T_TQ2_0:  return QML_DTYPE_TQ2_0;
    default:               return QML_DTYPE_UNKNOWN;
    }
}

//------------------------------------------------------------
//Func : gemma4_hparams
//the gemma4 keys as llama.cpp llama_model_gemma4::load_arch_hparams reads them: the sliding-window pattern
//(an array here; the engine takes it when it repeats one period ending in a full layer), the widths and
//rotation of sliding-window layers, the layers that keep KV, per-layer embeddings, attention scale 1 (Q and K
//are RMS-normed); feed_forward_length may be an array (the FFN width per layer comes from the tensors)
//  in: gg — GGUF; a — key prefix; h (in/out) — hyper-parameters (generic keys read)
// out: QML_OK, QML_ERR_UNSUPPORTED (a pattern without one period)
//------------------------------------------------------------
qml_status_t gemma4_hparams(qml_gguf_t * gg, const std::string & a, qml_hparams_t * h)
{
    const int64_t pk = qml_gguf_find_key(gg, (a + ".attention.sliding_window_pattern").c_str());
    if (pk >= 0 && qml_gguf_get_kv_type(gg, pk) == QML_GGUF_TYPE_ARRAY && qml_gguf_get_arr_type(gg, pk) == QML_GGUF_TYPE_BOOL && h->n_swa)
    {
        const size_t n = qml_gguf_get_arr_n(gg, pk);
        const int8_t * sw = QML_PTR_CAST(const int8_t *, qml_gguf_get_arr_data(gg, pk));
        uint32_t period = 0;
        for (size_t l = 0; l < n && !period; l++)
            if (!sw[l])
                period = QML_CAST(uint32_t, l) + 1;                  // the first full layer closes the period
        for (size_t l = 0; period && l < n; l++)
            if ((sw[l] != 0) != (l % period != period - 1))
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED),
                                     "gemma4: sliding-window pattern without one period (layer %zu)", l);
        h->swa_pattern = period;
    }
    else if (h->n_swa)
        h->swa_pattern = kv_u32(gg, a + ".attention.sliding_window_pattern", 0);
    const int64_t fk = qml_gguf_find_key(gg, (a + ".feed_forward_length").c_str());
    if (fk >= 0 && qml_gguf_get_kv_type(gg, fk) == QML_GGUF_TYPE_ARRAY &&
        (qml_gguf_get_arr_type(gg, fk) == QML_GGUF_TYPE_UINT32 || qml_gguf_get_arr_type(gg, fk) == QML_GGUF_TYPE_INT32))
        for (size_t l = 0; l < qml_gguf_get_arr_n(gg, fk); l++)
            h->n_ff = std::max(h->n_ff, (QML_PTR_CAST(const uint32_t *, qml_gguf_get_arr_data(gg, fk)))[l]);
    // KV heads per layer (26B-A4B: 8 on sliding-window layers, 2 on full ones): one value per layer kind
    const int64_t hk = qml_gguf_find_key(gg, (a + ".attention.head_count_kv").c_str());
    if (hk >= 0 && qml_gguf_get_kv_type(gg, hk) == QML_GGUF_TYPE_ARRAY &&
        (qml_gguf_get_arr_type(gg, hk) == QML_GGUF_TYPE_UINT32 || qml_gguf_get_arr_type(gg, hk) == QML_GGUF_TYPE_INT32))
    {
        const uint32_t * v = QML_PTR_CAST(const uint32_t *, qml_gguf_get_arr_data(gg, hk));         // counts: the same bits either way
        uint32_t full = 0, swa = 0;
        for (size_t l = 0; l < qml_gguf_get_arr_n(gg, hk) && l < h->n_layer; l++)
        {
            uint32_t & kind = qml_hparams_layer_swa(h, QML_CAST(uint32_t, l)) ? swa : full;
            if (kind && kind != v[l])
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "gemma4: KV heads differ within a layer kind (layer %zu)", l);
            kind = v[l];
        }
        h->n_head_kv = full ? full : swa;
        h->n_head_kv_swa = swa && swa != h->n_head_kv ? swa : 0;
    }
    h->rope_freq_base_swa = kv_f32(gg, a + ".rope.freq_base_swa", 10000.0f);
    h->rope_freq_scale_swa = 1.0f;
    h->head_dim_k_swa = kv_u32(gg, a + ".attention.key_length_swa", h->head_dim_k);
    h->head_dim_v_swa = kv_u32(gg, a + ".attention.value_length_swa", h->head_dim_v);
    h->n_rot_swa = kv_u32(gg, a + ".rope.dimension_count_swa", h->head_dim_k_swa);
    const uint32_t shared = kv_u32(gg, a + ".attention.shared_kv_layers", 0);
    h->n_layer_kv_from_start = shared && shared + 2 <= h->n_layer ? h->n_layer - shared : 0;
    h->n_embd_per_layer = kv_u32(gg, a + ".embedding_length_per_layer_input", 0);
    h->attn_scale = 1.0f;
    h->expert_weights_norm = 1;                     // llama.cpp gemma4 build_moe_ffn: softmax, norm_w true
    return QML_OK;
}

//------------------------------------------------------------
//Func : arr_i64
//an integer array key as int64 values (INT32 / UINT32 / INT64 / UINT64 elements)
//  in: gg; key; out (out)
// out: true when the key is such an array
//------------------------------------------------------------
bool arr_i64(const qml_gguf_t * gg, const std::string & key, std::vector<int64_t> & out)
{
    out.clear();
    const int64_t k = qml_gguf_find_key(gg, key.c_str());
    if (k < 0 || qml_gguf_get_kv_type(gg, k) != QML_GGUF_TYPE_ARRAY)
        return false;
    const int t = qml_gguf_get_arr_type(gg, k);
    const size_t n = qml_gguf_get_arr_n(gg, k);
    const void * d = qml_gguf_get_arr_data(gg, k);
    for (size_t i = 0; i < n; i++)
        if (t == QML_GGUF_TYPE_INT32)
            out.push_back(QML_PTR_CAST(const int32_t *, d)[i]);
        else if (t == QML_GGUF_TYPE_UINT32)
            out.push_back(QML_PTR_CAST(const uint32_t *, d)[i]);
        else if (t == QML_GGUF_TYPE_INT64)
            out.push_back(QML_PTR_CAST(const int64_t *, d)[i]);
        else if (t == QML_GGUF_TYPE_UINT64)
            out.push_back(QML_CAST(int64_t, QML_PTR_CAST(const uint64_t *, d)[i]));
        else
            return false;
    return true;
}

//------------------------------------------------------------
//Func : is_prime
//  in: v
// out: true when v is a prime
//------------------------------------------------------------
bool is_prime(int64_t v)
{
    if (v < 2)
        return false;
    for (int64_t d = 2; d * d <= v; d++)
        if (v % d == 0)
            return false;
    return true;
}

//------------------------------------------------------------
//Func : qwen4exp_hparams
//the qwen4exp keys llama.cpp's conversion writes that are not one value per key: the indexer's group (the attention layers'
//compress ratio), and the n-gram hash constants, which the executor computes from ple_seed and ple_vocab_base: ple_vocab_base
//is taken as the first table size, then every multiplier, size and first row is checked against the computed one (a file
//of another seed or table sizes is refused)
//  in: gg — GGUF; a — key prefix; h (in/out) — hyper-parameters (spec rules applied)
// out: QML_OK, QML_ERR_UNSUPPORTED
//------------------------------------------------------------
qml_status_t qwen4exp_hparams(const qml_gguf_t * gg, const std::string & a, qml_hparams_t * h)
{
    std::vector<int64_t> v;
    if (arr_i64(gg, a + ".attention.compress_ratios", v))
        for (int64_t r : v)
            h->idx_group = std::max(h->idx_group, QML_CAST(uint32_t, std::max<int64_t>(r, 0)));
    std::vector<int64_t> layers, mult, offs, sizes;
    if (!arr_i64(gg, a + ".ple.layers", layers) || layers.empty())
    {
        h->ple_kind = 0;                                               // no n-gram table
        return QML_OK;
    }
    const uint32_t N = h->ple_ngram, T = N > 1 ? (N - 1) * h->ple_heads : 0;
    if (layers.size() != 1 || !arr_i64(gg, a + ".ple.layer_multipliers", mult) || !arr_i64(gg, a + ".ple.head_offsets", offs) ||
        !arr_i64(gg, a + ".ple.head_vocab_sizes", sizes) || mult.size() != N || offs.size() != T || sizes.size() != T || !T)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "qwen4exp: n-gram tables on one layer with %u multipliers and %u sizes expected", N, T);
    // the executor's constants of the first (only) table layer: multiplier i = 2 (SplitMix64(seed + golden (i + 1)) mod half) + 1,
    // size j = the (j + 1)-th prime after ple_vocab_base - 1, first rows the sums of the sizes before
    const uint64_t half = std::max<uint64_t>(1, (0x7FFFFFFFFFFFFFFFull / std::max<uint64_t>(h->n_vocab, 1)) / 2);
    for (uint32_t i = 0; i < N; i++)
    {
        uint64_t x = QML_CAST(uint64_t, h->ple_seed) + 0x9E3779B97F4A7C15ull * (i + 1) + 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x ^= x >> 31;
        if (QML_CAST(int64_t, 2 * (x % half) + 1) != mult[i])
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "qwen4exp: n-gram multiplier %u is not the seed %u one", i, h->ple_seed);
    }
    int64_t off = 0;
    for (uint32_t j = 0; j < T; j++)
    {
        bool next = is_prime(sizes[j]) && (j == 0 || sizes[j] > sizes[j - 1]);
        for (int64_t c = j ? sizes[j - 1] + 1 : sizes[j]; next && c < sizes[j]; c++)
            next = !is_prime(c);
        if (!next || offs[j] != off)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "qwen4exp: n-gram table %u: size or first row not as computed", j);
        off += sizes[j];
    }
    h->ple_vocab_base = QML_CAST(uint32_t, sizes[0]);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qwen4exp_tensors
//the qwen4exp tensors under the engine's roles: renamed ones (hyper-connection norms and up weights, the indexer's, the
//n-gram embedding's, the final stream read), the merged ones split by rows into the two roles llama.cpp merged (hc_*_down_inject
//= down | inject, attn_qkv_gate = qkv | gate, ssm_beta_alpha = beta | alpha), the indexer's K rows apart (QML_ROLE_IDX_K) and
//the n-gram tables (per_layer_token_embd) on the layer of ple.layers, the MTP layer's nextn.* (eh_proj as two column views)
//  in: gg — GGUF (first file); a — key prefix; h — hyper-parameters; b (in/out) — the tensor table; fsize — bytes of each file
// out: QML_OK, QML_ERR_FORMAT (a merged tensor of another shape)
//------------------------------------------------------------
qml_status_t qwen4exp_tensors(const qml_gguf_t * gg, const std::string & a, const qml_hparams_t & h, qml_model_base_t & b,
                              const std::vector<uint64_t> & fsize)
{
    struct ren_t
    {
        const char *      name;
        qml_tensor_role_t role;
    };
    static const ren_t k_ren[] = {
        { "hc_attn_norm.weight", QML_ROLE_MHC_ATTN_NORM }, { "hc_ffn_norm.weight", QML_ROLE_MHC_FFN_NORM },
        { "hc_attn_up.weight", QML_ROLE_MHC_ATTN_UP },     { "hc_ffn_up.weight", QML_ROLE_MHC_FFN_UP },
        { "indexer.q_proj.weight", QML_ROLE_IDX_QK },      { "indexer.k_proj.weight", QML_ROLE_IDX_K },
        { "indexer.q_norm.weight", QML_ROLE_IDX_Q_NORM },  { "indexer.k_norm.weight", QML_ROLE_IDX_K_NORM },
        { "ple_conv1d.weight", QML_ROLE_PLE_CONV },        { "ple_norm_key.weight", QML_ROLE_PLE_KEY_NORM },
        { "ple_norm_query.weight", QML_ROLE_PLE_QUERY_NORM }, { "ple_norm_conv.weight", QML_ROLE_PLE_CONV_NORM },
        // the MTP layer's fusion norms and final stream read (llama.cpp nextn.*; norms stored as 1 + w, as the engine's)
        { "nextn.enorm.weight", QML_ROLE_MTP_NORM_EMBD },  { "nextn.hnorm.weight", QML_ROLE_MTP_NORM_HIDDEN },
        { "nextn.hc_head_norm.weight", QML_ROLE_MHC_OUT_NORM }, { "nextn.hc_head_down.weight", QML_ROLE_MHC_OUT_DOWN },
        { "nextn.hc_head_up.weight", QML_ROLE_MHC_OUT_UP },
    };
    static const ren_t k_top[] = {
        { "output_hc_norm.weight", QML_ROLE_MHC_OUT_NORM }, { "output_hc_down.weight", QML_ROLE_MHC_OUT_DOWN },
        { "output_hc_up.weight", QML_ROLE_MHC_OUT_UP },
    };
    // merged tensors: (name, first role and its rows, second role)
    const uint32_t gate_rows = h.ssm_d_inner, ba_rows = h.ssm_dt_rank;
    struct cut_t
    {
        const char *      name;
        qml_tensor_role_t r0, r1;
        int64_t           rows0;                                       // rows of the first part (< 0: all but -rows0)
    };
    const cut_t k_cut[] = {
        { "hc_attn_down_inject.weight", QML_ROLE_MHC_ATTN_DOWN, QML_ROLE_MHC_ATTN_INJ, h.mhc_rank },
        { "hc_ffn_down_inject.weight", QML_ROLE_MHC_FFN_DOWN, QML_ROLE_MHC_FFN_INJ, h.mhc_rank },
        { "attn_qkv_gate.weight", QML_ROLE_ATTN_QKV, QML_ROLE_ATTN_GATE, -QML_CAST(int64_t, gate_rows) },
        { "ssm_beta_alpha.weight", QML_ROLE_SSM_BETA, QML_ROLE_SSM_ALPHA, ba_rows },
    };
    std::vector<int64_t> pl;
    const int16_t ple_layer = arr_i64(gg, a + ".ple.layers", pl) && pl.size() == 1 ? QML_CAST(int16_t, pl[0]) : -1;
    std::vector<qml_tensor_desc_t> v(b.tensors, b.tensors + b.n_tensors);
    const size_t n0 = v.size();
    v.reserve(2 * n0);                                                 // the parts appended below keep t and sfx valid
    for (size_t i = 0; i < n0; i++)
    {
        qml_tensor_desc_t & t = v[i];
        int layer = -1, pos = 0;
        const char * sfx = t.name;
        if (sscanf(t.name, "blk.%d.%n", &layer, &pos) == 1 && pos > 0)
            sfx = t.name + pos;
        else
            layer = -1;
        if (layer < 0)
        {
            for (const ren_t & r : k_top)
                if (!strcmp(sfx, r.name))
                    t.role = QML_CAST(uint16_t, r.role);
            if (!strcmp(sfx, "per_layer_token_embd.weight"))
                t.role = QML_CAST(uint16_t, ple_layer >= 0 ? QML_ROLE_PLE_TABLE : QML_ROLE_UNKNOWN), t.layer = ple_layer;
            continue;
        }
        for (const ren_t & r : k_ren)
            if (!strcmp(sfx, r.name))
                t.role = QML_CAST(uint16_t, r.role), t.layer = QML_CAST(int16_t, layer);
        for (const cut_t & c : k_cut)
        {
            if (strcmp(sfx, c.name))
                continue;
            const int64_t rows = t.ne[1], r0 = c.rows0 >= 0 ? c.rows0 : rows + c.rows0;
            if (t.n_dims != 2 || r0 <= 0 || r0 >= rows || t.n_bytes % QML_CAST(uint64_t, rows))
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "qwen4exp: %s of %lld rows does not split at %lld", t.name,
                                     QML_CAST(long long, rows), QML_CAST(long long, r0));
            const uint64_t rb = t.n_bytes / QML_CAST(uint64_t, rows);
            qml_tensor_desc_t u = t;
            t.role = QML_CAST(uint16_t, c.r0), t.layer = QML_CAST(int16_t, layer), t.ne[1] = r0, t.n_bytes = rb * QML_CAST(uint64_t, r0);
            u.role = QML_CAST(uint16_t, c.r1), u.layer = QML_CAST(int16_t, layer), u.ne[1] = rows - r0, u.n_bytes = rb * QML_CAST(uint64_t, rows - r0);
            u.file_offset = t.file_offset + t.n_bytes;
            snprintf(u.name, sizeof u.name, "blk.%d.%s.part1", layer, c.name);
            u.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, u.name, strlen(u.name)));
            v.push_back(u);
            break;
        }
        // the MTP layer's eh_proj = [fc_embedding | fc_hidden] by columns (llama.cpp's cat along the input): two views of its rows,
        // the second half bytes into each row (rows keep the whole row's stride; the view of the second half reads past the
        // tensor's last row by half a row, inside the file)
        if (!strcmp(sfx, "nextn.eh_proj.weight"))
        {
            const int64_t rows = t.ne[1], cols = t.ne[0];
            const uint64_t rb = rows > 0 ? t.n_bytes / QML_CAST(uint64_t, rows) : 0, half = rb / 2;
            if (t.n_dims != 2 || cols % 64 || rb % 2 || t.n_bytes % QML_CAST(uint64_t, rows) || half % 16 ||
                t.file_offset + half + t.n_bytes > fsize[t.shard])
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "qwen4exp: %s does not split into two halves of columns", t.name);
            qml_tensor_desc_t u = t;
            t.role = QML_CAST(uint16_t, QML_ROLE_MTP_FC_EMBD), t.layer = QML_CAST(int16_t, layer), t.ne[0] = cols / 2;
            u.role = QML_CAST(uint16_t, QML_ROLE_MTP_FC_HIDDEN), u.layer = QML_CAST(int16_t, layer), u.ne[0] = cols / 2, u.file_offset = t.file_offset + half;
            snprintf(u.name, sizeof u.name, "blk.%d.nextn.eh_proj.weight.part1", layer);
            u.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, u.name, strlen(u.name)));
            v.push_back(u);
        }
    }
    qml_tensor_desc_t * nt = QML_PTR_CAST(qml_tensor_desc_t *, calloc(v.size(), sizeof(qml_tensor_desc_t)));
    if (!nt)
        return qml_error_set(QML_ERR_NO_MEMORY, "qwen4exp: tensor table");
    memcpy(nt, v.data(), v.size() * sizeof(qml_tensor_desc_t));
    free(b.tensors);
    b.tensors = nt;
    b.n_tensors = QML_CAST(uint32_t, v.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : deepseek2_hparams
//the deepseek2 keys as llama.cpp llama_model_deepseek2::load_arch_hparams and llama_context read them:
//latent attention widths (key_length_mla present: MLA, KV rows = latent | rope, one KV head; absent: a
//conversion before the K_B / V_B split, K / V per head from attn_kv_b), dense leading layers, expert
//gating (no key: sigmoid for GLM-4.7-Flash by its shape, else softmax), routed weight scale, groups,
//the YaRN magnitude (mscale = mscale_all_dim for deepseek2) and the attention scale
//(mscale^2 / sqrt(head_dim_k_mla))
//  in: gg — GGUF; a — architecture key prefix; h (in/out) — hyper-parameters (generic keys read)
// out: none
//------------------------------------------------------------
void deepseek2_hparams(const qml_gguf_t * gg, const std::string & a, qml_hparams_t * h)
{
    h->n_lora_q = kv_u32(gg, a + ".attention.q_lora_rank", 0);
    h->n_lora_kv = kv_u32(gg, a + ".attention.kv_lora_rank", 0);
    h->head_dim_k_mla = kv_u32(gg, a + ".attention.key_length_mla", 0);
    h->head_dim_v_mla = kv_u32(gg, a + ".attention.value_length_mla", 0);
    if (h->head_dim_k_mla)
        h->attn_kind = QML_ATTN_MLA;                 // KV rows: head_dim_k (576) = latent (head_dim_v, 512) | rope
    else
    {
        h->head_dim_k_mla = h->head_dim_k;          // before the split: K / V per head as the model computes them
        h->head_dim_v_mla = 0;
    }
    h->n_layer_dense_lead = kv_u32(gg, a + ".leading_dense_block_count", 0);
    h->n_expert_groups = kv_u32(gg, a + ".expert_group_count", 0);
    h->n_group_used = kv_u32(gg, a + ".expert_group_used_count", 0);
    h->expert_weights_scale = kv_f32(gg, a + ".expert_weights_scale", 0.0f);
    h->expert_weights_norm = QML_CAST(uint8_t, kv_u32(gg, a + ".expert_weights_norm", 0));
    const int64_t nk = qml_gguf_find_key(gg, (a + ".expert_weights_norm").c_str());
    if (nk >= 0 && qml_gguf_get_kv_type(gg, nk) == QML_GGUF_TYPE_BOOL)
        h->expert_weights_norm = qml_gguf_get_val_bool(gg, nk) ? 1 : 0;
    const uint32_t gf = kv_u32(gg, a + ".expert_gating_func", 0);
    if (gf == 2 || (!gf && (h->n_layer == 47 || h->n_layer == 48) && h->n_vocab == 154880))
        h->expert_gating = QML_GATING_SIGMOID;
    else
        h->expert_gating = QML_GATING_SOFTMAX;
    const float lm = kv_f32(gg, a + ".rope.scaling.yarn_log_multiplier", 0.0f);
    h->rope_yarn_log_mul = lm / 0.1f;               // the convert script stores 0.1 x mscale_all_dim
    qml_deepseek2_finish(h, kv_f32(gg, a + ".rope.scaling.attn_factor", 1.0f));
}

//------------------------------------------------------------
//Type : gguf_src_t — GGUF metadata as the model spec's rules read it (model/qml_model_spec.h)
//------------------------------------------------------------
struct gguf_src_t : qml_spec_src_t
{
    const qml_gguf_t * g;

    explicit gguf_src_t(const qml_gguf_t * gg) : g(gg) {}

    //Func : num — kv_number (arrays: element 0)
    //  in: key; out (out)
    // out: true when present and numeric
    bool num(const std::string & key, double * out) const override
    {
        return kv_number(g, key, out);
    }

    //Func : u32 — as kv_u32 reads it
    //  in: key; out (out)
    // out: true when present
    bool u32(const std::string & key, uint32_t * out) const override
    {
        double v;
        if (!kv_number(g, key, &v))
            return false;
        *out = QML_CAST(uint32_t, v);
        return true;
    }

    //Func : nums — an int32 / uint32 / float32 array
    //  in: key; out (out)
    // out: true when one
    bool nums(const std::string & key, std::vector<double> * out) const override
    {
        const int64_t k = qml_gguf_find_key(g, key.c_str());
        if (k < 0 || qml_gguf_get_kv_type(g, k) != QML_GGUF_TYPE_ARRAY)
            return false;
        const size_t n = qml_gguf_get_arr_n(g, k);
        const void * d = qml_gguf_get_arr_data(g, k);
        switch (qml_gguf_get_arr_type(g, k))
        {
        case QML_GGUF_TYPE_INT32:   for (size_t i = 0; i < n; i++) out->push_back((QML_PTR_CAST(const int32_t *, d))[i]); return true;
        case QML_GGUF_TYPE_UINT32:  for (size_t i = 0; i < n; i++) out->push_back((QML_PTR_CAST(const uint32_t *, d))[i]); return true;
        case QML_GGUF_TYPE_FLOAT32: for (size_t i = 0; i < n; i++) out->push_back((QML_PTR_CAST(const float *, d))[i]); return true;
        default: return false;
        }
    }

    //Func : strs — a string array
    //  in: key; out (out)
    // out: true when one
    bool strs(const std::string & key, std::vector<std::string> * out) const override
    {
        const int64_t k = qml_gguf_find_key(g, key.c_str());
        if (k < 0 || qml_gguf_get_kv_type(g, k) != QML_GGUF_TYPE_ARRAY || qml_gguf_get_arr_type(g, k) != QML_GGUF_TYPE_STRING)
            return false;
        for (size_t i = 0; i < qml_gguf_get_arr_n(g, k); i++)
            out->push_back(qml_gguf_get_arr_str(g, k, i));
        return true;
    }

    //Func : is_obj — GGUF has no objects
    //  in: key
    // out: false
    bool is_obj(const std::string & key) const override
    {
        (void) key;
        return false;
    }
};

// end-of-generation token texts, as llama.cpp's llama_vocab recognizes them
const char * const k_eog_texts[] =
{
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<end_of_turn>", "<|endoftext|>",
    "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>",
    "<|tool_response>", "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
};

//------------------------------------------------------------
//Func : add_eog
//adds an end-of-generation id once (up to QML_MAX_EOG_IDS)
//  in: v — vocabulary info
//  in: id — token id, < 0 ignored
// out: none
//------------------------------------------------------------
void add_eog(qml_vocab_info_t & v, int32_t id)
{
    if (id < 0 || QML_CAST(uint32_t, id) >= v.n_vocab)
        return;                                       // outside the vocabulary (a file's id is not trusted)
    for (int i = 0; i < v.n_eog; i++)
        if (v.eog_ids[i] == id)
            return;
    if (v.n_eog < QML_MAX_EOG_IDS)
        v.eog_ids[v.n_eog++] = id;
}

//------------------------------------------------------------
// ops
//------------------------------------------------------------
//------------------------------------------------------------
//Type : split_t — one more file of a split GGUF (shard = index + 1)
//------------------------------------------------------------
struct split_t
{
    std::string    path;
    int            fd = -1;
    void *         map = nullptr;
    uint64_t       map_bytes = 0;
    uint64_t       data_offset = 0;
    qml_gguf_t * gg = nullptr;
};

//------------------------------------------------------------
//Func : splits_of
//  in: g — model
// out: its extra split files (NULL for a one-file model)
//------------------------------------------------------------
std::vector<split_t> * splits_of(qml_gguf_model_t * g)
{
    return QML_PTR_CAST(std::vector<split_t> *, g->splits);
}

//------------------------------------------------------------
//Func : g_close
//ops.close: unmaps the file, closes it, frees the gguf context, the tensor table and the model
//  in: m — model
// out: none
//------------------------------------------------------------
void g_close(qml_model_base_t * m)
{
    qml_gguf_model_t * g = QML_PTR_CAST(qml_gguf_model_t *, m);
    if (g->map_addr)
        munmap(g->map_addr, g->map_bytes);
    if (g->fd >= 0)
        close(g->fd);
    if (g->gguf)
        qml_gguf_free(g->gguf);
    if (std::vector<split_t> * sp = splits_of(g))
    {
        for (split_t & x : *sp)
        {
            if (x.map)
                munmap(x.map, x.map_bytes);
            if (x.fd >= 0)
                close(x.fd);
            if (x.gg)
                qml_gguf_free(x.gg);
        }
        delete sp;
    }
    free(g->base.tensors);
    free(g->chat_template);
    free(g);
}

//------------------------------------------------------------
//Func : g_map_tensor
//ops.map_tensor: maps the whole file read-only on first use
//  in: m — model
//  in: idx — tensor index
//  in: out_bytes (out) — tensor size, may be NULL
// out: pointer into the mapping, NULL on error
//------------------------------------------------------------
const void * g_map_tensor(qml_model_base_t * m, uint32_t idx, uint64_t * out_bytes)
{
    qml_gguf_model_t * g = QML_PTR_CAST(qml_gguf_model_t *, m);
    if (idx >= m->n_tensors)
        return nullptr;
    if (m->tensors[idx].shard)
    {
        split_t & x = (*splits_of(g))[m->tensors[idx].shard - 1];
        if (!x.map)
        {
            void * p = mmap(nullptr, x.map_bytes, PROT_READ, MAP_SHARED, x.fd, 0);
            if (p == MAP_FAILED)
            {
                qml_error_set(QML_ERR_IO, "mmap %s: %s", x.path.c_str(), strerror(errno));
                return nullptr;
            }
            x.map = p;
        }
        if (out_bytes)
            *out_bytes = m->tensors[idx].n_bytes;
        return QML_PTR_CAST(const uint8_t *, x.map) + m->tensors[idx].file_offset;
    }
    if (!g->map_addr)
    {
        void * p = mmap(nullptr, g->map_bytes, PROT_READ, MAP_SHARED, g->fd, 0);
        if (p == MAP_FAILED)
        {
            qml_error_set(QML_ERR_IO, "mmap %s: %s", m->path, strerror(errno));
            return nullptr;
        }
        g->map_addr = p;
    }
    const qml_tensor_desc_t & t = m->tensors[idx];
    if (out_bytes)
        *out_bytes = t.n_bytes;
    return QML_PTR_CAST(const uint8_t *, g->map_addr) + t.file_offset;
}

//------------------------------------------------------------
//Func : g_read_tensor
//ops.read_tensor: pread of the tensor bytes (GGUF needs no transform)
//  in: m — model
//  in: idx — tensor index
//  in: dst, dst_bytes — destination
// out: QML_OK, QML_ERR_SHORT_BUFFER, QML_ERR_IO
//------------------------------------------------------------
qml_status_t g_read_tensor(qml_model_base_t * m, uint32_t idx, void * dst, uint64_t dst_bytes)
{
    qml_gguf_model_t * g = QML_PTR_CAST(qml_gguf_model_t *, m);
    if (idx >= m->n_tensors)
        return QML_ERR_INVALID_ARG;
    const qml_tensor_desc_t & t = m->tensors[idx];
    if (dst_bytes < t.n_bytes)
        return qml_error_set(QML_ERR_SHORT_BUFFER, "read_tensor %s: need %llu bytes", t.name,
                             QML_CAST(unsigned long long, t.n_bytes));
    const int fd = t.shard ? (*splits_of(g))[t.shard - 1].fd : g->fd;
    uint64_t done = 0;
    while (done < t.n_bytes)
    {
        ssize_t r = pread(fd, QML_PTR_CAST(uint8_t *, dst) + done, t.n_bytes - done, QML_CAST(off_t, t.file_offset + done));
        if (r <= 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "pread %s: %s", m->path, strerror(errno));
        done += QML_CAST(uint64_t, r);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : g_get_meta_str
//ops.get_meta_str: metadata value as text
//  in: m — model
//  in: key — GGUF key
//  in: buf (out), buf_size
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
qml_status_t g_get_meta_str(qml_model_base_t * m, const char * key, char * buf, size_t buf_size)
{
    qml_gguf_model_t * g = QML_PTR_CAST(qml_gguf_model_t *, m);
    const char * s = kv_str(g->gguf, key);
    int n;
    if (s)
        n = snprintf(buf, buf_size, "%s", s);
    else
    {
        double v;
        if (!kv_number(g->gguf, key, &v))
            return QML_ERR_NOT_FOUND;
        n = snprintf(buf, buf_size, "%.17g", v);
    }
    return (n < 0 || QML_CAST(size_t, n) >= buf_size) ? QML_ERR_SHORT_BUFFER : QML_OK;
}

//------------------------------------------------------------
//Func : g_chat_template
//ops.chat_template
//  in: m — model
// out: tokenizer.chat_template text owned by the model, NULL if absent
//------------------------------------------------------------
const char * g_chat_template(qml_model_base_t * m)
{
    const qml_gguf_model_t * g = QML_PTR_CAST(const qml_gguf_model_t *, m);
    return g->chat_template ? g->chat_template : kv_str(g->gguf, "tokenizer.chat_template");
}

//------------------------------------------------------------
//Func : g_shard_path
//ops.shard_path: the file of a split
//  in: m — model; shard — desc->shard
// out: path, NULL for shard 0 (base->path)
//------------------------------------------------------------
const char * g_shard_path(qml_model_base_t * m, uint32_t shard)
{
    std::vector<split_t> * sp = splits_of(QML_PTR_CAST(qml_gguf_model_t *, m));
    return shard && sp && shard <= sp->size() ? (*sp)[shard - 1].path.c_str() : nullptr;
}

const qml_model_ops_t k_gguf_ops = { g_close, g_map_tensor, g_read_tensor, g_get_meta_str, g_chat_template, g_shard_path };
} // namespace

//------------------------------------------------------------
//Func : qml_gguf_dtype_to_ggml
//qml_dtype_t to ggml_type
//  in: dtype
// out: ggml_type value, -1 if no ggml type matches
//------------------------------------------------------------
extern "C" int qml_gguf_dtype_to_ggml(qml_dtype_t dtype)
{
    for (int t = 0; t < QML_GGUF_T_COUNT; t++)
        if (dtype_from_ggml(t) == dtype && dtype != QML_DTYPE_UNKNOWN)
            return t;
    return -1;
}

//------------------------------------------------------------
//Func : qml_gguf_open
//opens a GGUF file: header, hyper-parameters, vocabulary, tensor table, fingerprint (no tensor data)
//  in: path — .gguf file
//  in: params — open options (unused in phase 1)
//  in: out (out) — model as its base struct
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_IO
//------------------------------------------------------------
extern "C" qml_status_t qml_gguf_open(const char * path, const qml_model_params_t * params, qml_model_base_t ** out)
{
    *out = nullptr;
    char why[256];
    qml_gguf_t * gg = qml_gguf_read(path, why, sizeof why);
    if (!gg)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "GGUF %s: %s", path, why);

    qml_gguf_model_t * g = QML_PTR_CAST(qml_gguf_model_t *, calloc(1, sizeof(qml_gguf_model_t)));
    g->gguf = gg;
    g->fd = open(path, O_RDONLY);
    struct stat st;
    if (g->fd < 0 || fstat(g->fd, &st) != 0)
    {
        qml_status_t e = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "open %s: %s", path, strerror(errno));
        g_close(&g->base);
        return e;
    }
    g->map_bytes = QML_CAST(uint64_t, st.st_size);
    g->gguf_version = qml_gguf_get_version(gg);
    g->alignment = QML_CAST(uint32_t, qml_gguf_get_alignment(gg));
    g->data_offset = qml_gguf_get_data_offset(gg);
    g->n_kv = QML_CAST(uint64_t, qml_gguf_get_n_kv(gg));

    qml_model_base_t & b = g->base;
    b.ops = &k_gguf_ops;
    b.magic = QML_MODEL_MAGIC;
    b.abi_version = QML_ABI_VERSION;
    b.format = QML_FORMAT_GGUF;
    snprintf(b.path, sizeof b.path, "%s", path);
    const char * an = kv_str(gg, "general.architecture");
    snprintf(g->arch_name, sizeof g->arch_name, "%s", an ? an : "");
    // the model spec named by general.architecture (src/model/spec); none: the generic keys only, the executor refuses
    const qml_status_t ss = qml_spec_status();
    if (ss != QML_OK)
    {
        g_close(&g->base);
        return ss;
    }
    const qml_model_spec_t * sp = qml_spec_find(QML_FORMAT_GGUF, g->arch_name);
    b.spec = sp;
    b.arch = sp ? sp->arch : QML_CAST(uint16_t, QML_ARCH_UNKNOWN);
    const char * nm = kv_str(gg, "general.name");
    snprintf(b.name, sizeof b.name, "%s", nm ? nm : "");

    // ---- hyper-parameters ("<arch>.<key>")
    const std::string a = g->arch_name;
    qml_hparams_t & h = b.hparams;
    h.n_ctx_train = kv_u32(gg, a + ".context_length", 0);
    h.n_embd = kv_u32(gg, a + ".embedding_length", 0);
    h.n_layer = kv_u32(gg, a + ".block_count", 0);
    h.n_ff = kv_u32(gg, a + ".feed_forward_length", 0);
    h.n_head = kv_u32(gg, a + ".attention.head_count", 0);
    h.n_head_kv = kv_u32(gg, a + ".attention.head_count_kv", h.n_head);
    uint32_t hd = h.n_head ? h.n_embd / h.n_head : 0;
    h.head_dim_k = kv_u32(gg, a + ".attention.key_length", hd);
    h.head_dim_v = kv_u32(gg, a + ".attention.value_length", hd);
    h.rope_freq_base = kv_f32(gg, a + ".rope.freq_base", 10000.0f);
    float scale = kv_f32(gg, a + ".rope.scaling.factor", 0.0f);
    h.rope_freq_scale = scale > 0.0f ? 1.0f / scale : 1.0f;
    h.norm_eps = kv_f32(gg, a + ".attention.layer_norm_rms_epsilon", kv_f32(gg, a + ".attention.layer_norm_epsilon", 1e-5f));
    h.attn_logit_softcap = kv_f32(gg, a + ".attn_logit_softcapping", 0.0f);
    h.n_expert = kv_u32(gg, a + ".expert_count", 0);
    h.n_expert_used = kv_u32(gg, a + ".expert_used_count", 0);
    h.n_swa = kv_u32(gg, a + ".attention.sliding_window", 0);
    h.final_logit_softcap = kv_f32(gg, a + ".final_logit_softcapping", 0.0f);
    // YaRN as llama.cpp llama_context derives it: ext_factor 1, and the magnitude factor
    // get_mscale(factor) cancelled by 1 / (1 + 0.1 ln factor), times rope.scaling.attn_factor
    const char * rs = kv_str(gg, (a + ".rope.scaling.type").c_str());
    h.n_ctx_orig_yarn = kv_u32(gg, a + ".rope.scaling.original_context_length", h.n_ctx_train);
    h.yarn_attn_factor = kv_f32(gg, a + ".rope.scaling.attn_factor", 1.0f);
    if (rs && strcmp(rs, "yarn") == 0)
        h.yarn_ext_factor = 1.0f;
    else if (rs && strcmp(rs, "none") == 0)
        h.rope_freq_scale = 1.0f;
    h.n_ff_exp = kv_u32(gg, a + ".expert_feed_forward_length", 0);
    h.n_rot = kv_u32(gg, a + ".rope.dimension_count", 0);
    h.rope_kind = sp ? sp->rope_kind : QML_CAST(uint8_t, QML_ROPE_NEOX);    // as llama.cpp stores it for the architecture
    h.attn_kind = QML_CAST(uint8_t, h.n_head_kv == h.n_head ? QML_ATTN_MHA : h.n_head_kv == 1 ? QML_ATTN_MQA : QML_ATTN_GQA);


    // ---- vocabulary
    qml_vocab_info_t & v = b.vocab;
    int64_t tok_id = qml_gguf_find_key(gg, "tokenizer.ggml.tokens");
    if (tok_id >= 0 && (qml_gguf_get_kv_type(gg, tok_id) != QML_GGUF_TYPE_ARRAY || qml_gguf_get_arr_type(gg, tok_id) != QML_GGUF_TYPE_STRING))
    {
        g_close(&g->base);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: tokenizer.ggml.tokens is not a string array", path);
    }
    v.n_vocab = tok_id >= 0 ? QML_CAST(uint32_t, qml_gguf_get_arr_n(gg, tok_id)) : 0;
    h.n_vocab = kv_u32(gg, a + ".vocab_size", v.n_vocab);
    // the architecture's own keys: its spec's rules, then its hook (after n_vocab: GLM-4.7-Flash gating is told by
    // its shape); a hook that changes the KV heads (gemma4) gets the attention kind again, latent attention stays
    if (sp)
    {
        qml_status_t hs = qml_spec_apply(sp, QML_FORMAT_GGUF, gguf_src_t(gg), a, &h);
        if (hs == QML_OK && sp->gguf_hook == "gemma4")
            hs = gemma4_hparams(gg, a, &h);
        else if (hs == QML_OK && sp->gguf_hook == "deepseek2")
            deepseek2_hparams(gg, a, &h);
        else if (hs == QML_OK && sp->gguf_hook == "qwen4exp")
            hs = qwen4exp_hparams(gg, a, &h);
        if (hs != QML_OK)
        {
            g_close(&g->base);
            return hs;
        }
        if (h.attn_kind != QML_ATTN_MLA)
            h.attn_kind = QML_CAST(uint8_t, h.n_head_kv == h.n_head ? QML_ATTN_MHA : h.n_head_kv == 1 ? QML_ATTN_MQA : QML_ATTN_GQA);
    }
    const char * tm = kv_str(gg, "tokenizer.ggml.model");
    v.kind = QML_CAST(uint8_t, !tm ? QML_VOCAB_NONE : !strcmp(tm, "gpt2") ? QML_VOCAB_BPE
                        : !strcmp(tm, "llama") ? QML_VOCAB_SPM : !strcmp(tm, "bert") ? QML_VOCAB_WPM : QML_VOCAB_NONE);
    v.bos_id = kv_i32(gg, "tokenizer.ggml.bos_token_id", -1);
    v.eos_id = kv_i32(gg, "tokenizer.ggml.eos_token_id", -1);
    v.pad_id = kv_i32(gg, "tokenizer.ggml.padding_token_id", -1);
    // special ids outside the vocabulary are dropped, as llama.cpp's llama_vocab does ("bad special token"): they
    // index the token table below (a cut vocabulary read past its array)
    // by value: the vocabulary record is packed, a pointer to one of its members is not aligned (UBSan, 2026-11-29)
    const auto in_vocab = [&](int32_t id) -> int32_t {
        if (id < 0 || QML_CAST(uint32_t, id) < v.n_vocab)
            return id;
        qml_log(QML_LOG_WARN, "model", "%s: special token id %d outside the vocabulary (%u): not used", path, id, v.n_vocab);
        return -1;
    };
    v.bos_id = in_vocab(v.bos_id);
    v.eos_id = in_vocab(v.eos_id);
    v.pad_id = in_vocab(v.pad_id);
    // without tokenizer.ggml.add_bos_token: llama.cpp's default (llama-vocab.cpp), SPM / WPM add BOS, BPE adds
    // it for these pre-tokenizers (older Llama 3 conversions carry no flag, and their template expects BOS)
    bool bos_default = v.kind == QML_VOCAB_SPM || v.kind == QML_VOCAB_WPM;
    if (v.kind == QML_VOCAB_BPE)
        if (const char * pre = kv_str(gg, "tokenizer.ggml.pre"))
            for (const char * p : { "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0", "lfm2", "jina-v5-nano",
                                    "tekken", "chameleon" })
                bos_default = bos_default || !strcmp(pre, p);
    v.add_bos = QML_CAST(uint8_t, kv_u32(gg, "tokenizer.ggml.add_bos_token", bos_default ? 1 : 0));
    // GLM 4 ([gMASK] as bos_token_id): llama.cpp drops the BOS whatever the flags say; the template writes [gMASK]<sop>
    if (const char * pre = kv_str(gg, "tokenizer.ggml.pre"))
        if (!strcmp(pre, "glm4") || !strcmp(pre, "chatglm-bpe"))
        {
            v.bos_id = -1;
            v.add_bos = 0;
        }
    for (int i = 0; i < QML_MAX_EOG_IDS; i++)
        v.eog_ids[i] = -1;
    add_eog(v, v.eos_id);
    add_eog(v, kv_i32(gg, "tokenizer.ggml.eot_token_id", -1));
    add_eog(v, kv_i32(gg, "tokenizer.ggml.eom_token_id", -1));
    if (tok_id >= 0)
        for (uint32_t i = 0; i < v.n_vocab; i++)
        {
            const char * t = qml_gguf_get_arr_str(gg, tok_id, i);
            for (const char * e : k_eog_texts)
                if (t && t[0] == '<' && !strcmp(t, e))
                    add_eog(v, QML_CAST(int32_t, i));
        }
    // o200k_harmony (gpt-oss): with "<|return|>" and "<|call|>" both present, "<|end|>" closes a
    // channel message inside the answer and is no end of generation (llama.cpp llama_vocab)
    if (tok_id >= 0)
    {
        int32_t ret = -1, call = -1, end = -1;
        for (int i = 0; i < v.n_eog; i++)
        {
            const char * t = qml_gguf_get_arr_str(gg, tok_id, QML_CAST(size_t, v.eog_ids[i]));
            ret = t && !strcmp(t, "<|return|>") ? i : ret;
            call = t && !strcmp(t, "<|call|>") ? i : call;
            end = t && !strcmp(t, "<|end|>") ? i : end;
        }
        if (ret >= 0 && call >= 0 && end >= 0)
        {
            for (int i = end; i + 1 < v.n_eog; i++)
                v.eog_ids[i] = v.eog_ids[i + 1];
            v.eog_ids[--v.n_eog] = -1;
        }
    }

    // ---- split model (llama.cpp gguf-split): "<prefix>-00001-of-0000N.gguf", the others hold more tensors
    const uint32_t n_split = kv_u32(gg, "split.count", 1);
    if (n_split > 1)
    {
        const std::string p0 = path;
        char tail[32];
        snprintf(tail, sizeof tail, "-00001-of-%05u.gguf", n_split);
        if (p0.size() < strlen(tail) || p0.compare(p0.size() - strlen(tail), strlen(tail), tail) != 0)
        {
            qml_status_t e = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "%s: split %u files, name not *%s", path, n_split, tail);
            g_close(&g->base);
            return e;
        }
        std::vector<split_t> * parts = new std::vector<split_t>(n_split - 1);
        g->splits = parts;
        for (uint32_t k = 1; k < n_split; k++)
        {
            split_t & x = (*parts)[k - 1];
            char t2[32];
            snprintf(t2, sizeof t2, "-%05u-of-%05u.gguf", k + 1, n_split);
            x.path = p0.substr(0, p0.size() - strlen(tail)) + t2;
            x.gg = qml_gguf_read(x.path.c_str(), why, sizeof why);
            x.fd = open(x.path.c_str(), O_RDONLY);
            struct stat xs;
            if (!x.gg || x.fd < 0 || fstat(x.fd, &xs) != 0)
            {
                qml_status_t e = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "split file %s: missing or not GGUF (%s)", x.path.c_str(), x.gg ? "" : why);
                g_close(&g->base);
                return e;
            }
            x.map_bytes = QML_CAST(uint64_t, xs.st_size);
            x.data_offset = qml_gguf_get_data_offset(x.gg);
        }
    }
    // ---- tensor table (every split file, shard = file index)
    struct src_file_t
    {
        qml_gguf_t * gg;
        uint64_t       data_offset, map_bytes;
        const char *   path;
    };
    std::vector<src_file_t> files = { { gg, g->data_offset, g->map_bytes, path } };
    if (std::vector<split_t> * parts = splits_of(g))
        for (const split_t & x : *parts)
            files.push_back({ x.gg, x.data_offset, x.map_bytes, x.path.c_str() });
    int64_t nt = 0;
    for (const src_file_t & f : files)
        nt += qml_gguf_get_n_tensors(f.gg);
    b.n_tensors = QML_CAST(uint32_t, nt);
    b.tensors = QML_PTR_CAST(qml_tensor_desc_t *, calloc(QML_CAST(size_t, nt), sizeof(qml_tensor_desc_t)));
    std::map<int, uint64_t> bytes_by_type;
    bool has_output = false, has_q = false, has_qkv = false;
    uint32_t n_unknown = 0;
    int64_t ti = 0;
    for (size_t fi = 0; fi < files.size(); fi++)
    for (int64_t i = 0; i < qml_gguf_get_n_tensors(files[fi].gg); i++, ti++)
    {
        qml_gguf_t * const fgg = files[fi].gg;
        qml_tensor_desc_t & t = b.tensors[ti];
        const char * name = qml_gguf_get_tensor_name(fgg, i);
        snprintf(t.name, sizeof t.name, "%s", name);
        t.name_hash = QML_CAST(uint32_t, qml_fnv1a64(QML_FNV1A64_INIT, name, strlen(name)));
        int gt = qml_gguf_get_tensor_type(fgg, i);
        t.dtype = QML_CAST(uint16_t, dtype_from_ggml(gt));
        const int64_t * ne = qml_gguf_get_tensor_ne(fgg, i);
        t.n_dims = 1;
        int64_t nel = 1;
        for (int d = 0; d < QML_MAX_DIMS; d++)
        {
            t.ne[d] = d < QML_GGUF_MAX_DIMS ? ne[d] : 1;
            if (t.ne[d] > 1)
                t.n_dims = QML_CAST(uint8_t, d + 1);
            nel *= t.ne[d];
        }
        t.file_offset = files[fi].data_offset + qml_gguf_get_tensor_offset(fgg, i);
        t.n_bytes = qml_gguf_get_tensor_size(fgg, i);
        t.shard = QML_CAST(uint16_t, fi);
        if (t.file_offset + t.n_bytes > files[fi].map_bytes)
        {
            // a truncated file (interrupted copy or download): refuse before any read touches the missing part
            qml_status_t e = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT),
                                           "%s: tensor %s ends at byte %llu, file has %llu (truncated)", files[fi].path, name,
                                           QML_CAST(unsigned long long, t.file_offset + t.n_bytes),
                                           QML_CAST(unsigned long long, files[fi].map_bytes));
            g_close(&g->base);
            return e;
        }
        qml_tensor_role_t role;
        int16_t layer;
        qml_tensor_xform_t xf;
        if (qml_tensor_map_resolve(b.spec, QML_FORMAT_GGUF, name, &role, &layer, &xf) != QML_OK)
        {
            n_unknown++;
            qml_log(QML_LOG_DEBUG, "gguf", "unmapped tensor %s", name);
        }
        t.role = QML_CAST(uint16_t, role);
        t.layer = layer;
        t.xform = QML_CAST(uint8_t, xf);
        b.n_params += QML_CAST(uint64_t, nel);
        b.n_bytes += t.n_bytes;
        if (t.n_dims >= 2)
            bytes_by_type[t.dtype] += t.n_bytes;
        has_output |= role == QML_ROLE_OUTPUT;
        has_q |= role == QML_ROLE_ATTN_Q;
        has_qkv |= role == QML_ROLE_ATTN_QKV;
    }
    // qwen4exp: its tensors under the engine's roles (merged ones split)
    if (b.spec && b.spec->gguf_hook == "qwen4exp")
    {
        std::vector<uint64_t> fsize;
        for (const src_file_t & f : files)
            fsize.push_back(f.map_bytes);
        const qml_status_t qs = qwen4exp_tensors(gg, a, h, b, fsize);
        if (qs != QML_OK)
        {
            g_close(&g->base);
            return qs;
        }
    }
    h.tied_embeddings = has_output ? 0 : 1;
    h.qkv_layout = QML_CAST(uint8_t, has_qkv ? QML_QKV_FUSED : QML_QKV_SEPARATE);
    (void) has_q;
    uint64_t best = 0;
    for (auto & kv : bytes_by_type)
        if (kv.second > best)
        {
            best = kv.second;
            b.ftype = QML_CAST(uint16_t, kv.first);
        }

    if (!b.spec)
        qml_log(QML_LOG_WARN, "gguf", "no model spec for architecture '%s' in %s (src/model/spec)", g->arch_name, path);
    if (n_unknown)
        qml_log(QML_LOG_INFO, "gguf", "%u tensors without a role in %s", n_unknown, path);

    // fingerprint: header + tensor table + sampled tensor bytes (QML_FP_HEADER)
    qml_status_t st2 = qml_fingerprint_fast(&b, b.fingerprint);
    if (st2 != QML_OK)
    {
        g_close(&b);
        return st2;
    }
    (void) params;
    *out = &b;
    return QML_OK;
}
