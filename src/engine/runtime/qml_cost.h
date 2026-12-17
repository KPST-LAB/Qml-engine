// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_cost.h — a session's usage record for cost: its tokens and its GPU time
//
// The record is a tenant document of the store (no stored-format change): kind "session-cost/<identity hash>". The engine
// adds every finished request (qml_engine.cpp cost_add, on the commit thread); the server reads it and applies the prices
// of qml_serve --price-file (GET /v1/qml/sessions/{id}/cost).
//
// GPU time: the time of every forward pass (qml_exec_forward of the engine loop) is divided among the requests in the
// pass by their tokens in it. Not counted: the image / video encoder, the embedding model of RIG, TAWT repair and
// archive passes, token selection on the host.
//
// Versions of the record (the old ones are still read; missing numbers are 0):
//   qml-cost-1  tokens_in tokens_out gpu_us                               (up to 3f91be9, git tag cost-record-1)
//   qml-cost-2  tokens_in tokens_out gpu_us prompt_tokens cached_tokens   (2026-11-18: sums on the basis of the OpenAI usage)

#ifndef QML_COST_H
#define QML_COST_H

#include "qml/qml_identity.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>

//Type : qml_cost_t — sums over the session's finished requests
struct qml_cost_t
{
    uint64_t tokens_in = 0;   // tokens the requests appended before generation (qml_result_t.n_prompt)
    uint64_t tokens_out = 0;  // generated tokens
    uint64_t gpu_us = 0;      // the requests' share of the forward passes
    uint64_t prompt_tokens = 0;  // input the requests saw (OpenAI usage.prompt_tokens: context before the answer)
    uint64_t cached_tokens = 0;  // of it, reused without computing (usage.prompt_tokens_details.cached_tokens)
};

//------------------------------------------------------------
//Func : qml_cost_text
//  in: c
// out: the document body: "qml-cost-2" and the five numbers
//------------------------------------------------------------
inline std::string qml_cost_text(const qml_cost_t & c)
{
    char b[160];
    snprintf(b, sizeof b, "qml-cost-2 %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64, c.tokens_in, c.tokens_out, c.gpu_us,
             c.prompt_tokens, c.cached_tokens);
    return b;
}

//------------------------------------------------------------
//Func : qml_cost_parse
//  in: text — a document body (NULL = none), qml-cost-2 or qml-cost-1; c (out) — zero when the text is not a record
// out: true when c holds the record
//------------------------------------------------------------
inline bool qml_cost_parse(const char * text, qml_cost_t * c)
{
    *c = qml_cost_t();
    qml_cost_t v;
    if (!text)
        return false;
    const bool ok = sscanf(text, "qml-cost-2 %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64, &v.tokens_in, &v.tokens_out,
                           &v.gpu_us, &v.prompt_tokens, &v.cached_tokens) == 5 ||
                    sscanf(text, "qml-cost-1 %" SCNu64 " %" SCNu64 " %" SCNu64, &v.tokens_in, &v.tokens_out, &v.gpu_us) == 3;
    if (!ok)
        return false;
    *c = v;
    return true;
}

//------------------------------------------------------------
//Func : qml_cost_kind
//  in: id — session
// out: the tenant document kind of the session's record
//------------------------------------------------------------
inline std::string qml_cost_kind(const qml_identity_t & id)
{
    char k[64];
    snprintf(k, sizeof k, "session-cost/%016llx", QML_CAST(unsigned long long, id.hash));
    return k;
}

#endif
