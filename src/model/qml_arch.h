// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/qml_arch.h — what one model architecture does differently from the shared engine code, kept in that
// architecture's own folder (model/<name>/; corrections of a model's own errors in model/except). The shared
// code asks the table of the loaded model (qml_arch_ops) and calls a hook only where the table has one; a NULL hook is the
// shared behaviour. The folders of model:
//   common/   model-independent rules (MXFP4 blocks)           yarn/    YaRN RoPE as the reference computes it
//   ggml/     the ggml ops of model blocks (FFN activations)    gguf/    GGUF files     hf/   HF safetensors folders
//   oss/      gpt-oss                                          except/  corrections of a model's own errors
//   oss/qml_oss.cpp   gpt-oss (harmony): its token ids, and the turn end of except/qml_except_oss

#ifndef QML_ARCH_H
#define QML_ARCH_H

#include "qml/qml_model.h"
#include "model/tokenizer/qml_tokenizer.h"

#include <stddef.h>
#include <stdint.h>

//------------------------------------------------------------
//Type : qml_arch_state_t — per-engine values an architecture's hooks need (token ids of its chat format, ...)
//------------------------------------------------------------
typedef struct
{
    int32_t ids[8];   // the architecture's own meaning (oss/qml_oss.cpp: harmony header tokens, QML_OSS_* order)
} qml_arch_state_t;

//------------------------------------------------------------
//Type : qml_arch_ops_t — the hooks of one architecture (NULL = the shared behaviour)
//------------------------------------------------------------
typedef struct
{
    const char * name;
    // once per engine, after the tokenizer is open: fill st (token ids the other hooks look for)
    void (*init)(const qml_tokenizer_t * tok, qml_arch_state_t * st);
    // a sampled token that ends a chat turn although the vocabulary does not end generation with it
    //   gen, n — the turn's generated tokens before tok; tok — the sampled token
    bool (*chat_turn_end)(const qml_arch_state_t * st, const qml_token_rec_t * gen, size_t n, int32_t tok);
} qml_arch_ops_t;

//------------------------------------------------------------
//Func : qml_arch_ops
//the hook table of an architecture
//  in: arch — qml_arch_t
// out: table (never NULL: every hook NULL for an architecture without its own source)
//------------------------------------------------------------
QML_API const qml_arch_ops_t * qml_arch_ops(uint16_t arch);

//------------------------------------------------------------
//Func : qml_arch_gpt_oss_ops
//  in: none
// out: gpt-oss's table (oss/qml_oss.cpp)
//------------------------------------------------------------
const qml_arch_ops_t * qml_arch_gpt_oss_ops(void);

#endif // QML_ARCH_H
