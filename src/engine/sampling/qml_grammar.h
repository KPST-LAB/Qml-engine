// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sampling/qml_grammar.h
//
// Constrained decoding with a context-free grammar in llama.cpp's GBNF syntax (rules
// `name ::= ...`, "literals", [character classes], [^negated], ( groups ), | alternatives,
// * + ? {m,n} repetition, # comments). The matcher keeps the set of parser stacks over code
// points (as llama-grammar.cpp): a token is allowed when its text can be read by at least one
// stack; candidate tokens are filtered per stack by their next code point. A token may end (and
// the next one start) inside a UTF-8 character: the state carries the partial character.
// qml_json_schema_to_gbnf turns a JSON Schema (the subset OpenAI response_format uses) into
// such a grammar.

#ifndef QML_GRAMMAR_H
#define QML_GRAMMAR_H

#include "qml/qml_types.h"

#ifdef __cplusplus
#include <string>
#include <vector>

// first byte of a control token's text given to accepts / advance / filter (no UTF-8 text holds it): the token is read
// only where the grammar names it, written <|name|> outside quotes
#define QML_GRAMMAR_TOKEN '\xFF'

typedef struct qml_grammar qml_grammar_t;              // parsed rules (shared, read-only)
typedef struct qml_grammar_state qml_grammar_state_t;  // stacks of one request

//------------------------------------------------------------
//Func : qml_grammar_parse
//  in: text — GBNF; root — start rule ("root")
//  in: out (out) — grammar
//  in: err (out) — message on failure
// out: QML_OK, QML_ERR_INVALID_ARG (syntax, undefined rule, left recursion)
//------------------------------------------------------------
qml_status_t qml_grammar_parse(const char * text, const char * root, qml_grammar_t ** out, std::string * err);

//------------------------------------------------------------
//Func : qml_grammar_destroy
//  in: g — grammar (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_grammar_destroy(qml_grammar_t * g);

//------------------------------------------------------------
//Func : qml_grammar_state_new
//  in: g — grammar (outlives the state)
//  in: out (out) — state at the start of the root rule
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_grammar_state_new(const qml_grammar_t * g, qml_grammar_state_t ** out);

//------------------------------------------------------------
//Func : qml_grammar_state_free
//  in: s — state (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_grammar_state_free(qml_grammar_state_t * s);

//------------------------------------------------------------
//Func : qml_grammar_accepts
//  in: s — state; text, n — UTF-8 bytes of a token (may start or end inside a character)
// out: 1 when the text can follow (the state is not changed)
//------------------------------------------------------------
int qml_grammar_accepts(const qml_grammar_state_t * s, const char * text, size_t n);

//------------------------------------------------------------
//Func : qml_grammar_advance
//  in: s — state; text, n — UTF-8 bytes of the chosen token
// out: QML_OK, QML_ERR_INVALID_ARG (the text does not follow: state unchanged)
//------------------------------------------------------------
qml_status_t qml_grammar_advance(qml_grammar_state_t * s, const char * text, size_t n);

//------------------------------------------------------------
//Func : qml_grammar_can_end
//  in: s — state
// out: 1 when the input read so far is a complete sentence of the grammar
//------------------------------------------------------------
int qml_grammar_can_end(const qml_grammar_state_t * s);

//------------------------------------------------------------
//Func : qml_grammar_must_end
//  in: s — state
// out: 1 when nothing more can be read (only the end is left)
//------------------------------------------------------------
int qml_grammar_must_end(const qml_grammar_state_t * s);

//------------------------------------------------------------
//Func : qml_grammar_filter
//marks the candidates that cannot follow (llama.cpp llama_grammar_reject_candidates)
//  in: s — state; cand — UTF-8 text of each candidate token (an empty one is rejected)
//  in: rejected (out) — one flag per candidate, set for the rejected ones
// out: none
//------------------------------------------------------------
void qml_grammar_filter(const qml_grammar_state_t * s, const std::vector<const std::string *> & cand,
                        std::vector<uint8_t> & rejected);

//------------------------------------------------------------
//Func : qml_grammar_set_budget
//processing time the state may use over all its accepts / advance / filter calls (a request's grammar time
//budget). Once spent, the call that runs out stops where it is and from then on nothing is read: accepts gives 0,
//filter rejects every candidate, advance fails
//  in: s — state; ns — time in ns (0 = no limit)
// out: none
//------------------------------------------------------------
void qml_grammar_set_budget(qml_grammar_state_t * s, uint64_t ns);

//------------------------------------------------------------
//Func : qml_grammar_over_budget
//  in: s — state (NULL = 0)
// out: 1 when its budget ran out
//------------------------------------------------------------
int qml_grammar_over_budget(const qml_grammar_state_t * s);

//------------------------------------------------------------
//Func : qml_grammar_used_ns
//  in: s — state (NULL = 0)
// out: processing time its calls used, ns
//------------------------------------------------------------
uint64_t qml_grammar_used_ns(const qml_grammar_state_t * s);

//------------------------------------------------------------
//Func : qml_json_schema_to_gbnf
//GBNF of a JSON Schema: type (object / array / string / number / integer / boolean / null, or a
//list), properties / required / additionalProperties, items / minItems / maxItems,
//minLength / maxLength, enum, const, anyOf / oneOf, $ref to #/$defs or #/definitions; an empty
//schema is any JSON value; the top level of {"type":"json_object"} is the schema {"type":"object"}
//  in: schema — JSON text
//  in: out (out) — grammar text (root rule "root"); err (out) — message on failure
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_json_schema_to_gbnf(const char * schema, std::string & out, std::string * err);
#endif

#endif // QML_GRAMMAR_H
