// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/gguf/qml_gguf_model.h
//
// base -> ggml: GGUF model. Private to model and engine/runtime;
// every other module uses qml_model_base_t.
//
// GGUF file: header (magic "GGUF", version, n_tensors, n_kv) | KV metadata |
// tensor infos (name, n_dims, ne[], ggml_type, offset) | padding to
// general.alignment | tensor data. ne[] is already in ggml order, so
// tensor descriptors copy it as is.

#ifndef QML_GGUF_MODEL_H
#define QML_GGUF_MODEL_H

#include "qml/qml_model.h"

QML_EXTERN_C_BEGIN

struct qml_gguf_t;  // model/gguf/qml_gguf_file.h

#define QML_GGUF_MAGIC 0x46554747u // "GGUF" little-endian

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_gguf_model_t
//------------------------------------------------------------
typedef struct
{
    qml_model_base_t      base;          // must be first
    struct qml_gguf_t *   gguf;          // parsed header + metadata (qml_gguf_read)
    void *                meta_ctx;      // unused (was ggml's tensor metadata; kept for the layout)
    void *                map_addr;      // mmap of the whole file
    uint64_t              map_bytes;
    uint64_t              data_offset;   // start of the tensor data section
    uint64_t              n_kv;          // metadata key count
    uint32_t              gguf_version;
    uint32_t              alignment;     // general.alignment (default 32)
    int32_t               fd;
    uint8_t               reserved[4];
    char                  arch_name[32]; // general.architecture
    void *                splits;        // files 2.. of a split model (llama.cpp gguf-split), NULL = one file
    char *                chat_template; // in place of tokenizer.chat_template (malloc'd; the engine's chat_template_path), NULL = the file's
} qml_gguf_model_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_gguf_open
//  in: path — .gguf file (first split for multi-file models)
//  in: params — open options
//  in: out (out) — model as base pointer
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_gguf_open(const char * path, const qml_model_params_t * params,
                           qml_model_base_t ** out);

//------------------------------------------------------------
//Func : qml_gguf_dtype_to_ggml
//qml_dtype_t to ggml_type
//  in: dtype — qml_dtype_t
// out: ggml_type value, -1 if none matches
//------------------------------------------------------------
QML_API int         qml_gguf_dtype_to_ggml(qml_dtype_t dtype);

//------------------------------------------------------------
//Func : qml_gguf_cast
// out: derived pointer, NULL if m is not a GGUF model
//------------------------------------------------------------
static inline qml_gguf_model_t * qml_gguf_cast(qml_model_base_t * m)
{
    return (m && m->format == QML_FORMAT_GGUF) ? QML_PTR_CAST(qml_gguf_model_t *, m) : NULL;
}

QML_EXTERN_C_END

#endif // QML_GGUF_MODEL_H
