// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/oss/qml_oss.cpp — gpt-oss's hook table (model/qml_arch.h): the harmony token ids its hooks need,
// and the turn end of model/except/qml_except_oss (the correction of the model's own final "<|end|>" error)

#include "model/qml_arch.h"
#include "model/except/qml_except_oss.h"

namespace
{
//------------------------------------------------------------
//Func : init
//harmony header token ids from the tokenizer (-1 when one is missing: the hooks then do nothing)
//  in: tok — tokenizer; st (out) — ids in QML_OSS_* order
// out: none
//------------------------------------------------------------
void init(const qml_tokenizer_t * tok, qml_arch_state_t * st)
{
    for (int32_t & id : st->ids)
        id = -1;
    st->ids[QML_OSS_START] = qml_token_find(tok, "<|start|>");
    st->ids[QML_OSS_CHANNEL] = qml_token_find(tok, "<|channel|>");
    st->ids[QML_OSS_MESSAGE] = qml_token_find(tok, "<|message|>");
    st->ids[QML_OSS_END] = qml_token_find(tok, "<|end|>");
    int32_t fin[2] = { -1, -1 };
    if (qml_tokenize(tok, "final", 5, QML_SRC_ENGINE, 0, fin, 2) == 1)
        st->ids[QML_OSS_FINAL] = fin[0];
}

//------------------------------------------------------------
//Func : chat_turn_end
//  in: st — ids; gen, n — the turn's generated tokens before tok; tok — sampled token
// out: true when the turn ends at tok (qml_except_oss_final_end)
//------------------------------------------------------------
bool chat_turn_end(const qml_arch_state_t * st, const qml_token_rec_t * gen, size_t n, int32_t tok)
{
    return qml_except_oss_final_end(st->ids, gen, n, tok);
}
} // namespace

//------------------------------------------------------------
//Func : qml_arch_gpt_oss_ops
//  in: none
// out: gpt-oss's hook table
//------------------------------------------------------------
const qml_arch_ops_t * qml_arch_gpt_oss_ops(void)
{
    static const qml_arch_ops_t k_ops = { "gpt-oss", init, chat_turn_end };
    return &k_ops;
}
