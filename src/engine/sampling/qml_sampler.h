// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sampling/qml_sampler.h
//
// Token sampler on the host (one per running request). Order of the steps,
// same as llama.cpp's default chain:
//   repeat / frequency / presence penalty over the last tokens -> temperature <= 0: argmax ->
//   top-k -> softmax(logits / temperature) -> top-p -> min-p -> draw
// The draw uses xoshiro256** seeded from the request seed, so a request
// with the same seed, tokens and logits draws the same token.

#ifndef QML_SAMPLER_H
#define QML_SAMPLER_H

#include "qml/qml_engine.h"

QML_EXTERN_C_BEGIN

#define QML_SAMPLER_PENALTY_LAST 64   // tokens looked back by the repeat penalty

typedef struct qml_sampler qml_sampler_t; // opaque

//------------------------------------------------------------
//Func : qml_sampler_create
//  in: p — sampling parameters (copied)
//  in: n_vocab — logits per step
//  in: out (out) — sampler
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_sampler_create(const qml_sampling_params_t * p, uint32_t n_vocab, qml_sampler_t ** out);

//------------------------------------------------------------
//Func : qml_sampler_destroy
//  in: s — sampler (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_sampler_destroy(qml_sampler_t * s);

//------------------------------------------------------------
//Func : qml_sampler_accept
//records a token of the context for the repeat penalty
//  in: s — sampler; token — id
// out: none
//------------------------------------------------------------
void qml_sampler_accept(qml_sampler_t * s, int32_t token);

//------------------------------------------------------------
//Func : qml_sampler_sample
//draws the next token (logits are modified in place by the penalty)
//  in: s — sampler
//  in: logits — n_vocab floats of the last position
// out: token id
//------------------------------------------------------------
int32_t qml_sampler_sample(qml_sampler_t * s, float * logits);

//------------------------------------------------------------
//Func : qml_argmax_f32
//index of the largest value, first one on ties (AVX2 when the CPU has it)
//  in: v, n — values (finite, n >= 1)
// out: index
//------------------------------------------------------------
int32_t qml_argmax_f32(const float * v, uint32_t n);

//------------------------------------------------------------
//Func : qml_argmax_f32_scalar
//reference of qml_argmax_f32 (tests)
//  in: v, n — values
// out: index
//------------------------------------------------------------
int32_t qml_argmax_f32_scalar(const float * v, uint32_t n);

QML_EXTERN_C_END

#ifdef __cplusplus
#include <string>
#include <vector>

struct qml_grammar_state;

//------------------------------------------------------------
//Func : qml_sampler_set_grammar
//constrained decoding: a token is drawn as usual and kept when the grammar accepts its text;
//otherwise every token the grammar rejects is masked and the draw is repeated (llama.cpp's
//sampler does the same). End-of-generation tokens are allowed only when the grammar can end,
//and are the only choice when it must. The state advances with every token.
//  in: s — sampler; g — grammar state (owned by the caller, outlives the sampler's use)
//  in: pieces — text of every token (control tokens empty: never allowed by the grammar)
//  in: eog, n_eog — end-of-generation ids
// out: none
//------------------------------------------------------------
void qml_sampler_set_grammar(qml_sampler_t * s, struct qml_grammar_state * g, const std::vector<std::string> * pieces,
                             const int32_t * eog, uint32_t n_eog);
#endif

#endif // QML_SAMPLER_H
