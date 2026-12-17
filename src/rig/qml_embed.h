// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_embed.h — text embedding inside the engine (memory recall)
//
// Loads a BERT-family encoder GGUF (bge-m3: XLM-RoBERTa large, 24 layers, 1024 dimensions,
// unigram vocabulary) onto a CUDA device (the qml kernels) and turns a text into one L2-normalized
// vector: token + position + type embeddings, LayerNorm, per layer bidirectional attention
// (biased Q/K/V/O) and a GELU feed-forward, each followed by its residual and LayerNorm; the
// vector is the first (CLS) position. Checked against llama.cpp: identical token ids and
// cosine >= 0.999 on a reference set.
//
// Choice: on the Korean personal-fact set bge-m3 found the right turn in
// the top 3 for 93 of 96 questions, Qwen3-Embedding 4B 89, 0.6B 85, character-bigram BM25 59.
//
// Thread safety: qml_embed_text serializes on the embedder (one forward at a time, on the embedder's own
// CUDA stream). A backend other than CUDA is refused (QML_ERR_UNSUPPORTED).

#ifndef QML_EMBED_H
#define QML_EMBED_H

#include "model/backend/qml_backend.h"

QML_EXTERN_C_BEGIN

typedef struct qml_embedder qml_embedder_t; // opaque

#define QML_EMBED_MAX_TOKENS 1024              // longer texts are cut (memory pairs are short)

//------------------------------------------------------------
//Func : qml_embedder_create
//  in: path — encoder GGUF (general.architecture "bert", tokenizer "t5")
//  in: be — backend the weights go to (the engine's)
//  in: out (out) — embedder
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_embedder_create(const char * path, qml_backend_t * be, qml_embedder_t ** out);

//------------------------------------------------------------
//Func : qml_embedder_destroy
//  in: e — embedder (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_embedder_destroy(qml_embedder_t * e);

//------------------------------------------------------------
//Func : qml_embedder_dim
//  in: e — embedder
// out: vector dimension
//------------------------------------------------------------
QML_API uint32_t qml_embedder_dim(const qml_embedder_t * e);

//------------------------------------------------------------
//Func : qml_embedder_tokenize
//token ids the encoder sees (<s> ... </s>, cut at QML_EMBED_MAX_TOKENS)
//  in: e — embedder; text, len — UTF-8; out (out), max_out — ids
// out: token count (may exceed max_out), or a negative status
//------------------------------------------------------------
QML_API int32_t qml_embedder_tokenize(const qml_embedder_t * e, const char * text, size_t len, int32_t * out, int32_t max_out);

//------------------------------------------------------------
//Func : qml_embed_text
//  in: e — embedder; text, len — UTF-8
//  in: out (out) — qml_embedder_dim floats, L2 norm 1
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO (backend)
//------------------------------------------------------------
QML_API qml_status_t qml_embed_text(qml_embedder_t * e, const char * text, size_t len, float * out);

//------------------------------------------------------------
//Func : qml_embed_texts
//several texts in packed forwards (one forward per QML_EMBED_MAX_TOKENS rows)
//  in: e; texts, lens, n; out (out) — n x qml_embedder_dim floats, L2 norm 1
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_embed_texts(qml_embedder_t * e, const char * const * texts, const size_t * lens, size_t n, float * out);

//------------------------------------------------------------
//Func : qml_embedder_set_batch
//batching of concurrent qml_embed_text calls: the first caller waits wait_us for others and runs
//up to max texts in one packed forward
//  in: e; wait_us — 0 = off (each call alone); max — texts per forward (0 -> 16)
// out: none
//------------------------------------------------------------
QML_API void qml_embedder_set_batch(qml_embedder_t * e, uint32_t wait_us, uint32_t max);

//------------------------------------------------------------
//Func : qml_embedder_batch_stats
//  in: e; n_batches (out), n_batched (out)
// out: none
//------------------------------------------------------------
void qml_embedder_batch_stats(qml_embedder_t * e, uint64_t * n_batches, uint64_t * n_batched);

QML_EXTERN_C_END

#endif // QML_EMBED_H
