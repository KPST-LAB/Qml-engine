// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_ugm.h — SentencePiece unigram tokenizer (GGUF tokenizer.ggml.model "t5")
//
// For the embedding models of RIG (bge-m3 = XLM-RoBERTa vocabulary, 250,002
// pieces). Same steps as llama.cpp's unigram tokenizer, checked token for token against it:
//   1. normalization: the precompiled character map (an XOR-compressed double array of byte
//      sequences -> replacement strings; longest match first), spaces folded (remove extra
//      whitespace), a space prefix added, every space written as U+2581
//   2. Viterbi over the pieces (normal, user-defined, unused) by their log-probability scores;
//      a code point no piece covers costs (lowest normal score - 10) as the unknown piece, and
//      consecutive unknown pieces become one
//   3. <s> in front and </s> at the end when add_special
// Text is never parsed for special pieces (untrusted).
//
// Thread safety: immutable after create.

#ifndef QML_UGM_H
#define QML_UGM_H

#include "qml/qml_types.h"

QML_EXTERN_C_BEGIN

typedef struct qml_ugm qml_ugm_t; // opaque

//------------------------------------------------------------
//Func : qml_ugm_create
//builds the tokenizer from the vocabulary of a GGUF file (tokenizer.ggml.model = "t5")
//  in: gguf — qml_gguf_t of the model (struct qml_gguf_t *)
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (not a unigram vocabulary), QML_ERR_FORMAT, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_ugm_create(const void * gguf, qml_ugm_t ** out);

//------------------------------------------------------------
//Func : qml_ugm_create_json
//builds the tokenizer from a Hugging Face tokenizer.json of model type Unigram (umT5-XXL, Wan2.2's text encoder): the vocabulary
//and scores, the special added tokens as control pieces (never matched in text), spaces merged and a space prefix; with
//add_special only </s> at the end (T5's template), no <s>. No precompiled character map (that tokenizer.json has none)
//  in: path; out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (not a Unigram model), QML_ERR_FORMAT, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_ugm_create_json(const char * path, qml_ugm_t ** out);
//------------------------------------------------------------
//Func : qml_ugm_destroy
//  in: t — tokenizer (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_ugm_destroy(qml_ugm_t * t);

//------------------------------------------------------------
//Func : qml_ugm_tokenize
//  in: t — tokenizer; text, len — UTF-8
//  in: add_special — 1 = <s> ... </s>
//  in: out (out), max_out — token ids
// out: token count (may exceed max_out: nothing past max_out is written), or a negative status
//------------------------------------------------------------
QML_API int32_t qml_ugm_tokenize(const qml_ugm_t * t, const char * text, size_t len, int add_special, int32_t * out,
                         int32_t max_out);

QML_EXTERN_C_END

#endif // QML_UGM_H
