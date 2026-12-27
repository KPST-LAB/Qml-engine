// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/udf/qml_udf_sql.h
//
// Every SQL statement of qml_udf.so (server/udf/qml_udf.cpp). Text only, no logic: each macro is one string literal, values
// are bound to its ? parameters. The tables are the engine's own (store/sqlite/qml_sqlite_schema.h: qml_control_cmd,
// qml_request, qml_request_part); this file includes none of the engine's headers, as the library is a client of the engine.

#ifndef QML_UDF_SQL_H
#define QML_UDF_SQL_H

//------------------------------------------------------------
//Func : QML_UDF_SQL_PRAGMA_SYNC, QML_UDF_SQL_HAS_PART
//a session's new connection: its sync mode; one row when the engine's database has the table of answer pieces
//------------------------------------------------------------
#define QML_UDF_SQL_PRAGMA_SYNC "PRAGMA synchronous = NORMAL"
#define QML_UDF_SQL_HAS_PART    "SELECT 1 FROM sqlite_master WHERE name = 'qml_request_part'"

//------------------------------------------------------------
//Func : QML_UDF_SQL_BEGIN, QML_UDF_SQL_COMMIT, QML_UDF_SQL_ROLLBACK
//the transaction of a command and its question
//------------------------------------------------------------
#define QML_UDF_SQL_BEGIN    "BEGIN IMMEDIATE"
#define QML_UDF_SQL_COMMIT   "COMMIT"
#define QML_UDF_SQL_ROLLBACK "ROLLBACK"

//------------------------------------------------------------
//Func : QML_UDF_SQL_CMD_PUT
//a PENDING command for any engine of the store; ?1 cmd_type, ?2 target_key, ?3 issuer
//------------------------------------------------------------
#define QML_UDF_SQL_CMD_PUT                                                                   \
    "INSERT INTO qml_control_cmd (target_pid, cmd_type, target_key, issuer, created_at) "     \
    "VALUES (0, ?, ?, ?, CAST(strftime('%s','now') AS INTEGER))"

//------------------------------------------------------------
//Func : QML_UDF_SQL_CMD_STATUS, QML_UDF_SQL_CMD_RESULT
//how far a command is, and its result code; ?1 cmd_id
//------------------------------------------------------------
#define QML_UDF_SQL_CMD_STATUS "SELECT status FROM qml_control_cmd WHERE cmd_id = ?"
#define QML_UDF_SQL_CMD_RESULT "SELECT status, result FROM qml_control_cmd WHERE cmd_id = ?"

//------------------------------------------------------------
//Func : QML_UDF_SQL_REQUEST_*
//PUT: the question of a command; ?1 cmd_id, ?2 tenant, ?3 user, ?4 session, ?5 text, ?6 max_tokens, ?7 think, ?8 stream.
//REPLY: its answer. END: how an answer read in pieces ended. DEL: the question, its answer and its pieces; ?1 cmd_id
//------------------------------------------------------------
#define QML_UDF_SQL_REQUEST_PUT                                                                             \
    "INSERT INTO qml_request (cmd_id, tenant_id, user_id, session_id, text, max_tokens, think, stream) "    \
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
#define QML_UDF_SQL_REQUEST_REPLY "SELECT session_id, reply, error FROM qml_request WHERE cmd_id = ?"
#define QML_UDF_SQL_REQUEST_END   "SELECT session_id, error FROM qml_request WHERE cmd_id = ?"
#define QML_UDF_SQL_REQUEST_DEL   "DELETE FROM qml_request WHERE cmd_id = ?"

//------------------------------------------------------------
//Func : QML_UDF_SQL_PART_NEXT
//the pieces of an answer after the last one read; ?1 cmd_id, ?2 seq
//------------------------------------------------------------
#define QML_UDF_SQL_PART_NEXT "SELECT seq, text FROM qml_request_part WHERE cmd_id = ? AND seq > ? ORDER BY seq"

//------------------------------------------------------------
//Func : QML_UDF_SQL_STREAM_TABLE
//columns of the table function qml_chat_stream (sqlite3_declare_vtab); the hidden ones are its arguments
//------------------------------------------------------------
#define QML_UDF_SQL_STREAM_TABLE "CREATE TABLE x(text TEXT, handle HIDDEN, question HIDDEN, max_tokens HIDDEN)"

#endif // QML_UDF_SQL_H
