// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/qml_iskv.cpp — I-SKV capture planning and chain prefixes.

#include "qml/qml_iskv.h"
#include "common/qml_common.h"

#include <cstring>

//------------------------------------------------------------
//Func : qml_iskv_plan_capture
//decides what to persist after a turn: nothing (growth below the minimum),
//a DELTA after the chain, or a CHECKPOINT of everything (no chain yet, or
//the chain reached max_chain: compaction)
//  in: chain — current READY chain (NULL = none)
//  in: n_tokens_live — tokens now resident
//  in: turn_end — last turn-end position <= n_tokens_live
//  in: pol — policy
//  in: out (out) — kind, pos0, n_tokens, parent filled
// out: QML_OK (write out), QML_EMPTY (nothing to write)
//------------------------------------------------------------
extern "C" qml_status_t qml_iskv_plan_capture(const qml_iskv_chain_t * chain, uint32_t n_tokens_live, uint32_t turn_end,
                                              const qml_iskv_policy_t * pol, qml_iskv_segment_t * out)
{
    const uint32_t covered = chain ? chain->n_tokens : 0;
    const uint32_t end = pol->align_to_turn ? turn_end : n_tokens_live;
    if (end <= covered || end - covered < pol->min_delta_tokens)
        return QML_EMPTY;
    uint64_t owner = chain ? chain->owner_hash : out->key.owner_hash;
    memset(out, 0, sizeof *out);
    out->key.owner_hash = owner;
    bool checkpoint = !chain || chain->n_segs == 0 || (pol->max_chain && chain->n_segs >= pol->max_chain);
    out->kind = checkpoint ? QML_SEG_CHECKPOINT : QML_SEG_DELTA;
    out->pos0 = checkpoint ? 0 : QML_CAST(int32_t, covered);
    out->n_tokens = end - QML_CAST(uint32_t, out->pos0);
    if (!checkpoint)
        out->parent = chain->segs[chain->n_segs - 1].key;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_iskv_chain_upto
//longest chain prefix that starts at 0, is contiguous and ends at or before pos
//  in: chain — READY chain in position order
//  in: pos — limit
//  in: out_n_segs (out) — segments in the prefix (NULL allowed)
// out: tokens covered by the prefix
//------------------------------------------------------------
extern "C" uint32_t qml_iskv_chain_upto(const qml_iskv_chain_t * chain, uint32_t pos, uint32_t * out_n_segs)
{
    uint32_t covered = 0, k = 0;
    for (uint32_t i = 0; chain && i < chain->n_segs; i++)
    {
        const qml_iskv_segment_t & s = chain->segs[i];
        // a CHECKPOINT restarts the chain from 0
        uint32_t start = s.kind == QML_SEG_CHECKPOINT ? 0 : covered;
        if (QML_CAST(uint32_t, s.pos0) != start || QML_CAST(uint32_t, s.pos0) + s.n_tokens > pos)
            break;
        covered = QML_CAST(uint32_t, s.pos0) + s.n_tokens;
        k = i + 1;
    }
    if (out_n_segs)
        *out_n_segs = k;
    return covered;
}
