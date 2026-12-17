// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_pretok.h — pre-tokenizer of the native tokenizer
// (internal, C++).
//
// A family is data, not code: qml_pretok_specs.inc (tools/tok_families.py)
// holds, per GGUF tokenizer.ggml.pre name, the normalizer, ignore_merges and
// the pre-tokenizer stages copied verbatim from the family's tokenizer.json.
// Each "R" stage is an HF Split (behavior Isolated) run by a backtracking
// regex VM that implements the Oniguruma subset the tokenizers use:
//   literals, escapes, [...] classes with ranges, \p{..} / \P{..} general
//   categories, \s \S \d \D \w \W, . ^ $ \b, groups (...) (?:...) (?i:...),
//   lookahead (?=...) (?!...), quantifiers ? * + {m} {m,} {m,n} and lazy forms.
// The two hottest stages (Llama 3, Qwen 2) also have hand-written matchers;
// the test checks them against the VM.

#ifndef QML_PRETOK_H
#define QML_PRETOK_H

#include "common/qml_unicode.h"
#include "qml/qml_types.h"

#include <utility>
#include <vector>

#define QML_PRETOK_MAX_STAGES 8

//------------------------------------------------------------
//Type : qml_pretok_spec_t — one family (generated table row)
//------------------------------------------------------------
struct qml_pretok_spec_t
{
    const char * pre;                              // GGUF tokenizer.ggml.pre
    const char * family;
    uint8_t      nfc;                              // 1 = NFC normalizer
    uint8_t      ignore_merges;                    // 1 = whole pre-token in vocab is emitted as is
    uint8_t      n_stage;
    const char * stage[QML_PRETOK_MAX_STAGES];     // "R" + regex | "D1" (each digit) | "D" (digit runs)
};

typedef struct qml_pretok qml_pretok_t;           // compiled stages (opaque)
typedef std::vector<std::pair<uint32_t, uint32_t>> qml_spans_t;   // [begin, end) code point index pairs

//------------------------------------------------------------
//Func : qml_pretok_spec_find
//  in: pre — GGUF tokenizer.ggml.pre value
// out: spec, or NULL when the family is not in the table
//------------------------------------------------------------
const qml_pretok_spec_t * qml_pretok_spec_find(const char * pre);

//------------------------------------------------------------
//Func : qml_pretok_compile
//compiles the stages of a spec
//  in: spec — family
//  in: out (out) — compiled pre-tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (regex feature outside the subset; detail set)
//------------------------------------------------------------
qml_status_t qml_pretok_compile(const qml_pretok_spec_t * spec, qml_pretok_t ** out);

//------------------------------------------------------------
//Func : qml_pretok_destroy
//  in: p — compiled pre-tokenizer (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_pretok_destroy(qml_pretok_t * p);

//------------------------------------------------------------
//Func : qml_pretok_split
//runs every stage over the text; each stage splits every piece of the
//previous one (HF Sequence semantics)
//  in: p — compiled pre-tokenizer
//  in: cps — decoded text
//  in: out (out) — pieces (cleared first)
//  in: tmp — scratch of the caller (reused between calls)
//  in: use_fast — 0 = regex VM even where a hand-written matcher exists (tests)
// out: none
//------------------------------------------------------------
void qml_pretok_split(const qml_pretok_t * p, const std::vector<qml_cp_t> & cps, qml_spans_t & out,
                      qml_spans_t & tmp, int use_fast);

#endif // QML_PRETOK_H
