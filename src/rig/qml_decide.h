// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_decide.h — RIG decision selection: a decision model (H2O-Lightning-4B,
// Qwen3.5 text) reads the question and the RIG candidates and picks the turn that holds the answer, or none.
// Runs on the qml kernels (tensor): same question and candidates give the same choice whatever else runs.
//
// The model folder holds what tools/decide_prep.py writes: weights.bin + index.txt (the checkpoint in the native layout)
// and tokenizer.qmlt (the model's tokenizer.json as QMLT). The prompt's fixed parts are tokenized as engine text; the
// question and the candidate turns as retrieval text, so a special-token string inside a stored turn stays plain text.

#ifndef QML_DECIDE_H
#define QML_DECIDE_H

#include "qml/qml_types.h"

#include <stdint.h>

typedef struct qml_decide qml_decide_t;

//------------------------------------------------------------
//Func : qml_decide_open
//loads the decision model onto the current GPU
//  in: dir — model folder (weights.bin, index.txt, tokenizer.qmlt); max_tokens — longest prompt (tokens)
//  in: out (out) — the decider
// out: QML_OK or an error (missing file, layout, GPU memory)
//------------------------------------------------------------
QML_API qml_status_t qml_decide_open(const char * dir, uint32_t max_tokens, qml_decide_t ** out);

//------------------------------------------------------------
//Func : qml_decide_pick
//one decision: the question and n candidate turn texts (each cut to 1,500 characters, newlines as spaces) become the
//options "turn 1" .. "turn n" and "none"; one forward pass gives each option's probability (softmax of the option
//labels' logits at temperature 0.75)
//  in: d; question; texts, n (1 .. 10); probs (out) — n + 1 values, the last one "none"; choice (out) — 0 .. n - 1 or n
//      for none; ms (out, may be NULL) — GPU time
//thread: any thread; one pick at a time (the call waits for a pick of another thread)
// out: QML_OK or an error (prompt longer than max_tokens, CUDA)
//------------------------------------------------------------
qml_status_t qml_decide_pick(qml_decide_t * d, const char * question, const char * const * texts, uint32_t n, float * probs, int * choice,
                             float * ms);

//------------------------------------------------------------
//Func : qml_decide_tokens
//the token ids of the decision prompt (for checks against the reference tokenizer)
//  in: d; question; texts, n; out (out), max_out
// out: token count (may exceed max_out: nothing past max_out written), or a negative qml_status_t
//------------------------------------------------------------
int32_t qml_decide_tokens(qml_decide_t * d, const char * question, const char * const * texts, uint32_t n, int32_t * out, int32_t max_out);

//------------------------------------------------------------
//Func : qml_decide_close
//  in: d — decider or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_decide_close(qml_decide_t * d);

#endif // QML_DECIDE_H
