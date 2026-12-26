// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_db_server.h
//
// Database interface of the engine, beside the HTTP one (server/qml_server.h): qml_serve --interface rest | db | rest,db.
//
// A client writes its question into the engine's own database (<store>/qml.db, or PostgreSQL with --store-pg): one row of qml_request and one PENDING row of
// qml_control_cmd (cmd_type 12) with the same cmd_id, in one transaction. This server takes it, runs it as a chat turn of the
// named user and session, and writes the answer into the same row. The conversation, its memory (RIG) and its KV state are the
// ones a request over HTTP uses: a session begun by one interface goes on by the other. The SQLite functions of
// server/udf/qml_udf.cpp and the PostgreSQL procedures of store/postgres/qml_pg_schema.h are clients.
//
// Who asks is what the row says: access is the file permission of qml.db, in PostgreSQL the login (row-level security).
// A client that no longer waits deletes its qml_request row; the running answer is then cancelled.
// A question with stream = 1 gets its answer also in pieces while it is made: rows of qml_request_part, seq 1, 2, ..

#ifndef QML_DB_SERVER_H
#define QML_DB_SERVER_H

#include "qml/qml_engine.h"

QML_EXTERN_C_BEGIN

typedef struct qml_db_server qml_db_server_t; // opaque

//------------------------------------------------------------
//Func : qml_db_server_create
//starts taking questions
//  in: e — engine (outlives the server); out (out) — server
// out: QML_OK, QML_ERR_UNSUPPORTED (the store has no qml_request), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_db_server_create(qml_engine_t * e, qml_db_server_t ** out);

//------------------------------------------------------------
//Func : qml_db_server_destroy
//takes no more questions, cancels the running ones and writes their ends
//  in: s — server (NULL: nothing)
// out: none
//------------------------------------------------------------
QML_API void qml_db_server_destroy(qml_db_server_t * s);

QML_EXTERN_C_END

#endif // QML_DB_SERVER_H
