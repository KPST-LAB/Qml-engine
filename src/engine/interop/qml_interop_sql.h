// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/interop/qml_interop_sql.h
//
// Statements that read a qml-router store (engine/interop/qml_interop.cpp, qml_interop_import_router_db): the router's own
// SQLite schema, opened read-only. Text only, no logic: every macro is one string literal. Parameters are listed as ?N
// in binding order.

#ifndef QML_INTEROP_SQL_H
#define QML_INTEROP_SQL_H

//------------------------------------------------------------
//Func : QML_IOP_SQL_ROUTER_SESSIONS
//every router session, oldest first. Columns: session_id, user_id
//------------------------------------------------------------
#define QML_IOP_SQL_ROUTER_SESSIONS "SELECT session_id, user_id FROM qml_session ORDER BY created_at;"

//------------------------------------------------------------
//Func : QML_IOP_SQL_ROUTER_ARCHIVE / QML_IOP_SQL_ROUTER_LOG
//a router session's archived tokens / live tokens (sequence 0) in order; ?1 session_id. Column: token_id
//------------------------------------------------------------
#define QML_IOP_SQL_ROUTER_ARCHIVE "SELECT token_id FROM qml_token_archive WHERE session_id = ? ORDER BY arch_seq;"
#define QML_IOP_SQL_ROUTER_LOG "SELECT token_id FROM qml_token_log WHERE session_id = ? AND seq_id = 0 ORDER BY pos;"

//------------------------------------------------------------
//Func : QML_IOP_SQL_ROUTER_ROW / _ROW_ENSURE / _TOKEN_PUT / _ROW_UPDATE
//the router store's session row (lock) and writing qml-engine's turn back: the row made when missing (engine_type 3 =
//qml-engine; 0 llama.cpp, 1 vLLM, 2 SGLang in qml-router), the new tokens appended at their positions (seq 0), the row's
//counts and engine (qml_serve --router-store)
//------------------------------------------------------------
#define QML_IOP_SQL_ROUTER_ROW "SELECT lock_state, owner_pid FROM qml_session WHERE session_id = ?;"
#define QML_IOP_SQL_ROUTER_ROW_ENSURE                                                                         \
    "INSERT OR IGNORE INTO qml_session (session_id, user_id, engine_type, seq_id, last_token, last_pos, n_tokens, " \
    "owner_pid, lock_state, created_at, updated_at) VALUES (?, ?, 3, 0, -1, -1, 0, 0, 'FREE', strftime('%s','now'), " \
    "strftime('%s','now'));"
#define QML_IOP_SQL_ROUTER_TOKEN_PUT "INSERT OR REPLACE INTO qml_token_log (session_id, pos, seq_id, token_id) VALUES (?, ?, 0, ?);"
#define QML_IOP_SQL_ROUTER_TRUNCATE "DELETE FROM qml_token_log WHERE session_id = ? AND seq_id = 0 AND pos >= ?;"
#define QML_IOP_SQL_ROUTER_ROW_UPDATE                                                                         \
    "UPDATE qml_session SET engine_type = 3, n_tokens = ?, last_pos = ?, last_token = ?, updated_at = strftime('%s','now') " \
    "WHERE session_id = ?;"

#endif // QML_INTEROP_SQL_H
