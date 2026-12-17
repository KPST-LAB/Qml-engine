// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/hf/qml_st_model.h
//
// base -> safetensors: Hugging Face checkpoint. Private to model
// and engine/runtime; every other module uses qml_model_base_t.
//
// safetensors file: u64 little-endian header length N | N bytes of JSON
// {"name": {"dtype": "BF16", "shape": [...], "data_offsets": [b, e]}, ...,
//  "__metadata__": {...}} | data. Offsets are relative to the data start.
// A model directory adds config.json (hyper-parameters),
// tokenizer.json / tokenizer_config.json (vocabulary, chat template) and,
// when sharded, model.safetensors.index.json (tensor -> shard file).
//
// Differences from GGUF the loader resolves into the base struct:
//   - shape is row-major (outermost first): reversed into ggml ne[] order
//   - tensor names are HF names: mapped to qml_tensor_role_t (qml_tensor_map.h)
//   - llama-family Q/K rows are in HF order: rope_kind = NEOX, or
//     xform = QML_XFORM_PERMUTE_QK when GGUF-identical layout is required
//   - no block-quantized types: dtype is F32 / F16 / BF16 / F8 / I8
//
// How it opens (2026-10-05): the checkpoint is converted once into a weight image
// (qml_model_load.h, 2 MiB aligned per layer, GGUF tensor names): llama Q/K rows permuted into
// GGUF order (NORM RoPE, so the KV and graph match the GGUF path), 1-D tensors (norms) as F32,
// rope_freqs computed from a "llama3" rope_scaling, matrices kept in their dtype (BF16 / F16 /
// F32) or converted to F16 (QML_IMAGE_DTYPE=f16, as convert_hf_to_gguf --outtype f16). The image
// lives in <dir>/.qml/ (or QML_IMAGE_DIR) keyed by a hash of config.json and the shard headers;
// later opens read the image directly. The model's tensors are the image's; the tokenizer comes
// from tokenizer.json (model/tokenizer), or tokenizer.model for SentencePiece models (Gemma 3).
// Gemma 3: language model of the multimodal checkpoint, norms + 1; Qwen3 MoE: per-expert matrices
// stacked into one tensor per layer and kind (2026-10-05).

#ifndef QML_ST_MODEL_H
#define QML_ST_MODEL_H

#include "qml/qml_model.h"

QML_EXTERN_C_BEGIN

#define QML_ST_MAX_HEADER_BYTES (100u * 1024u * 1024u) // reject larger JSON headers

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_st_shard_t
//one *.safetensors file
//------------------------------------------------------------
typedef struct
{
    void *   map_addr;
    uint64_t map_bytes;
    uint64_t header_bytes;   // N
    uint64_t data_offset;    // 8 + N
    int32_t  fd;
    uint32_t n_tensors;
    char     path[QML_PATH_MAX];
} qml_st_shard_t;

//------------------------------------------------------------
//Type : qml_st_model_t
//------------------------------------------------------------
typedef struct
{
    qml_model_base_t base;              // must be first
    qml_st_shard_t * shards;            // n_shards entries
    char *           config_json;       // config.json text
    char *           tokenizer_json;    // tokenizer.json text
    char *           chat_template;     // from tokenizer_config.json
    char *           tokenizer_config;  // tokenizer_config.json text (NULL when absent)
    uint32_t         n_shards;
    uint8_t          has_index;         // model.safetensors.index.json present
    uint8_t          reserved[3];
    char             dir[QML_PATH_MAX]; // model directory
    char             hf_arch[64];       // config.json architectures[0]
    char             pre[32];           // pre-tokenizer family for tokenizer.json ("llama-bpe", "qwen2")
    void *           priv;              // loader state (image mapping or source conversion)
} qml_st_model_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_st_open
//  in: path — model directory or single .safetensors file
//  in: params — open options
//  in: out (out) — model as base pointer
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_st_open(const char * path, const qml_model_params_t * params,
                         qml_model_base_t ** out);

//------------------------------------------------------------
//Func : qml_st_dtype_from_str
//  in: s — safetensors dtype string ("F32", "BF16", ...)
// out: qml_dtype_t, QML_DTYPE_UNKNOWN if not handled
//------------------------------------------------------------
qml_dtype_t qml_st_dtype_from_str(const char * s);

//------------------------------------------------------------
//Func : qml_st_cast
// out: derived pointer, NULL if m is not a safetensors model
//------------------------------------------------------------
static inline qml_st_model_t * qml_st_cast(qml_model_base_t * m)
{
    return (m && m->format == QML_FORMAT_SAFETENSORS) ? QML_PTR_CAST(qml_st_model_t *, m) : NULL;
}

QML_EXTERN_C_END

#ifdef __cplusplus
#include <map>
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_st_entry_t — where one tensor of a checkpoint is (modules that read parts of a checkpoint the model does not
//load themselves: engine/vla, gen)
//------------------------------------------------------------
struct qml_st_entry_t
{
    std::string          file, dtype;   // shard path, safetensors dtype ("BF16", "F32", ...)
    std::vector<int64_t> shape;         // row-major
    uint64_t             off = 0, bytes = 0;   // data in the file
};

//------------------------------------------------------------
//Func : qml_st_index
//the entries of every shard named by <dir>/model.safetensors.index.json (or <dir>/model.safetensors alone)
//  in: dir; out (out) — name -> entry (added to)
// out: true when every shard header was read
//------------------------------------------------------------
QML_API bool qml_st_index(const std::string & dir, std::map<std::string, qml_st_entry_t> & out);
#endif

#endif // QML_ST_MODEL_H
