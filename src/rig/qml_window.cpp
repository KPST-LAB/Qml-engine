// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_window.cpp — TAWT plan (see qml_window.h)

#include "rig/qml_window.h"

#include <algorithm>

//------------------------------------------------------------
//Func : qml_window_plan
//  in: rows, n; window; n_new; reserve; last_reserve; keep; pfx, cut (out)
// out: true when rows [P, c) are to be archived
//------------------------------------------------------------
bool qml_window_plan(const qml_token_rec_t * rows, uint32_t n, uint32_t window, uint32_t n_new, uint32_t reserve, uint32_t last_reserve,
                     uint32_t keep, uint32_t * pfx, uint32_t * cut)
{
    uint32_t P = 0;
    while (P < n && (rows[P].flags & QML_TOK_SYSTEM_PFX))
        P++;
    *pfx = P;
    *cut = P;
    const int64_t room = QML_CAST(int64_t, window) - P - QML_CAST(int64_t, n_new);
    const int64_t left = room - reserve, left_last = room - std::min(reserve, last_reserve);
    if (left_last < 0)
        return false;                                          // the new turn alone does not fit: max_ctx check decides
    const uint32_t k = std::min<uint32_t>(keep ? keep : window / 2, QML_CAST(uint32_t, std::max<int64_t>(left, 0)));
    // the tail starts at a turn: the first turn start inside the last `k` rows
    uint32_t c = n;
    for (uint32_t i = std::max(P + 1, n > k ? n - k : 0); i < n; i++)
        if (rows[i].flags & QML_TOK_TURN_START)
        {
            c = i;
            break;
        }
    // none: the last exchange alone is longer than `k` rows. It stays when the room left takes it (what the next question
    // most likely asks about; it is the whole history: nothing to cut), otherwise no history is kept
    if (c == n)
        for (uint32_t i = n; i > P && n - i < QML_CAST(uint32_t, left_last); i--)
            if ((rows[i - 1].flags & QML_TOK_TURN_START) && rows[i - 1].role == QML_TURN_USER && !(rows[i - 1].flags & QML_TOK_RECALLED))
            {
                c = i - 1;
                break;
            }
    *cut = c;
    return c > P;
}
