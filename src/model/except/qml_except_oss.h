// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/except/qml_except_oss.h — corrections for errors of the gpt-oss model itself that its vendor has not
// fixed (model/except: only such corrections live here)
//   final <|end|>: gpt-oss sometimes closes its final message with "<|end|>" instead of "<|return|>" and writes more
//   messages; a session that keeps its answers then repeats the pattern until answers run to the token limit (B200
//   memory test on the real path: gpt-oss-120b 400 of 500 answers at 512 tokens, median 2.9 s; gpt-oss-20b 259 / 500).
//   The turn ends at that "<|end|>", which is the token the template writes in history (final + "<|end|>"), so the
//   message format is unchanged.

#ifndef QML_EXCEPT_OSS_H
#define QML_EXCEPT_OSS_H

#include "qml/qml_qtf.h"

#include <stddef.h>
#include <stdint.h>

// harmony token ids the correction looks for (qml_arch_state_t.ids of gpt-oss, filled by model/oss)
enum
{
    QML_OSS_START = 0,    // "<|start|>"
    QML_OSS_CHANNEL = 1,  // "<|channel|>"
    QML_OSS_MESSAGE = 2,  // "<|message|>"
    QML_OSS_FINAL = 3,    // "final" (one token)
    QML_OSS_END = 4,      // "<|end|>"
};

//------------------------------------------------------------
//Func : qml_except_oss_final_end
//the "<|end|>" that closes a final-channel message (the header since the last "<|start|>", or since the turn's start,
//holds "<|channel|>final" before "<|message|>")
//  in: ids — QML_OSS_* token ids (-1 = missing: no correction); gen, n — the turn's generated tokens before tok
//  in: tok — sampled token
// out: true when the turn ends at tok
//------------------------------------------------------------
bool qml_except_oss_final_end(const int32_t * ids, const qml_token_rec_t * gen, size_t n, int32_t tok);

#endif // QML_EXCEPT_OSS_H
