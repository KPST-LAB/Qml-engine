// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_engine_rig.inc — RIG on the engine side: recalled turns of a slot, when RIG runs (the turn's RIG itself: rig/qml_rig_recall).
// Part of engine/runtime/qml_engine.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : recalled_of
//the recalled turns among stored rows (QML_TOK_RECALLED user turns): (turn, key), for a restored slot
//  in: e; rows; out (out)
// out: none
//------------------------------------------------------------
void recalled_of(const qml_engine * e, const std::vector<qml_token_rec_t> & rows, std::vector<std::pair<int64_t, std::string>> & out)
{
    out.clear();
    for (size_t i = 0; i < rows.size();)
    {
        size_t j = i + 1;
        while (j < rows.size() && rows[j].turn_no == rows[i].turn_no)
            j++;
        if ((rows[i].flags & QML_TOK_RECALLED) && rows[i].role == QML_TURN_USER)
            out.emplace_back(rows[i].turn_no, rows_key(e, rows.data() + i, j - i));
        i = j;
    }
}

//------------------------------------------------------------
//Func : rig_wanted
//whether RIG searches for this turn: the session's policy (qml_request_t rig_mode), else the engine's trigger
//  in: e; q
// out: true to search
//------------------------------------------------------------
bool rig_wanted(const qml_engine * e, const req_t * q)
{
    switch (q->rig_mode)
    {
    case 1:
        return true;
    case 2:
    {
        std::string t = q->user_text;
        for (char & c : t)
            c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
        for (const std::string & m : q->rig_match)
            if (t.find(m) != std::string::npos)
                return true;
        return false;
    }
    case 3:
        return false;
    default:
        return e->rig_trigger.empty() || q->user_text.find(e->rig_trigger) != std::string::npos;
    }
}
