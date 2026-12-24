// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_window.h — TAWT plan: where the front of a session's history is cut. Computation only; the engine moves
// the KV rows, writes the archive and repairs the kept tail (engine/runtime/qml_engine_window.inc tawt_cut).

#ifndef QML_WINDOW_H
#define QML_WINDOW_H

#include "qml/qml_qtf.h"

#include <cstdint>

//------------------------------------------------------------
//Func : qml_window_plan
//the cut of a history of n rows for a new turn: the system prefix [0, P) stays, the tail [c, n) stays and starts at a
//turn (the first turn start inside the last `keep` rows that still leave room for the new turn and the reserve; when the
//last exchange alone is longer than `keep`, its start, as long as it leaves room for the new turn and last_reserve), the rows
//[P, c) go to the archive
//  in: rows, n — the slot's rows; window — tokens of the window; n_new — rows of the new turn; reserve — rows kept
//      for the answer and the closing suffix; last_reserve — the same beside a last exchange longer than `keep` (at most reserve:
//      an answer that can go on past the end of the context needs less); keep — rows of history kept (0 = window / 2)
//  in: pfx, cut (out) — P and c
// out: true when there are rows to archive (c > P); false: nothing to cut (the new turn alone does not fit, or no
//      history before the tail)
//------------------------------------------------------------
QML_API bool qml_window_plan(const qml_token_rec_t * rows, uint32_t n, uint32_t window, uint32_t n_new, uint32_t reserve, uint32_t last_reserve,
                     uint32_t keep, uint32_t * pfx, uint32_t * cut);

#endif // QML_WINDOW_H
