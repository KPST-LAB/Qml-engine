// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_rig_recall.h — one turn of RIG: search (qml_rig_select), the decision model, the time range rows, the
// rows that fit the window's budget, the block. The engine decides whether RIG runs and puts the result into the turn
// (engine/runtime/qml_engine.cpp prepare_fn). The structs are C types (library boundary).

#ifndef QML_RIG_RECALL_H
#define QML_RIG_RECALL_H

#include "rig/qml_retrieval.h"
#include "rig/qml_decide.h"
#include "model/tokenizer/qml_tokenizer.h"

#include <stdint.h>

//------------------------------------------------------------
//Type : qml_rig_recall_in_t — what one turn's RIG reads (zero it, then set the fields)
//------------------------------------------------------------
typedef struct
{
    qml_store_t *           store;
    qml_embedder_t *        emb;
    qml_rig_cache_t *       cache;
    qml_decide_t *          decide;         // NULL = no decision model (qml_decide_pick takes one pick at a time)
    const qml_tokenizer_t * tok;            // token counts of the rows
    const qml_identity_t *  id;             // the asking session
    const char *            question;       // the memory question (recall_query, else the user's text); NULL = ""
    const char *            user_text;      // NULL = ""
    const int64_t *         skip_mem;       // rows injected into this session lately
    const char * const *    skip_text;      // text keys of recalled turns in the context
    int64_t                 live;           // first turn still in the session's context
    int64_t                 from_us;        // time range recall: its range
    int64_t                 to_us;
    int64_t                 range_budget;   //   its token budget
    qml_rig_params_t        params;         // the engine's RIG parameters
    uint32_t                n_skip_mem;
    uint32_t                n_skip_text;
    uint32_t                decide_k;       // rows the decision model reads (0 = 10, at most 10)
    float                   decide_min;     // pick below it: no row (0 = 0.5)
    uint32_t                window;         // tokens of the window
    uint32_t                budget;         // tokens of recalled turns (0 = 1024)
    uint8_t                 search;         // 1 = RIG searches this turn
    uint8_t                 range;          // 1 = time range recall (qml_request_t recall_range)
    uint8_t                 keep_blocks;    // 1 = records block instead of turns (--rig-blocks)
    uint8_t                 long_turn;      // a recalled turn over the budget (--rig-long-turn): 0 left out, 1 the part that
                                            // shares the most with the question, budget-sized, 2 whole within the window's room
} qml_rig_recall_in_t;

//------------------------------------------------------------
//Type : qml_rig_turn_t — one recalled exchange (turn mode)
//------------------------------------------------------------
typedef struct
{
    char * user;        // malloc, freed by qml_rig_recall_release
    char * assistant;   // malloc, "" for a turn answered from memory
} qml_rig_turn_t;

//------------------------------------------------------------
//Type : qml_rig_recall_out_t — what goes into the turn; free with qml_rig_recall_release
//------------------------------------------------------------
typedef struct
{
    char *           block;           // records block (keep_blocks), NULL = none
    int64_t *        ids;             // rows put in
    qml_rig_turn_t * turns;           // turn mode: oldest first
    int64_t          before_us;       // stage times
    int64_t          select_us;
    int64_t          after_us;
    uint32_t         n_ids;
    uint32_t         n_turns;
    uint32_t         n_range_turns;   // time range rows put in
    uint8_t          ran;             // 1 = RIG ran for this turn
    uint8_t          english;         // 1 = the question has no Hangul
} qml_rig_recall_out_t;

//------------------------------------------------------------
//Func : qml_rig_recall
//  in: in; out (out, cleared first; free with qml_rig_recall_release, also after an error)
// out: QML_OK (also nothing found or a failed search: out empty), QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_rig_recall(const qml_rig_recall_in_t * in, qml_rig_recall_out_t * out);

//------------------------------------------------------------
//Func : qml_rig_recall_release
//frees the arrays and texts of a result and zeroes it
//  in: out — result of qml_rig_recall (NULL = nothing)
// out: none
//------------------------------------------------------------
QML_API void qml_rig_recall_release(qml_rig_recall_out_t * out);

#endif // QML_RIG_RECALL_H
