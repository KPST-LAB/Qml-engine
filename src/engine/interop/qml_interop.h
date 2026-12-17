// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/interop/qml_interop.h
//
// Session import/export with other engines. KV bytes are not portable between engines, so the
// carrier is the conversation (qml-router: llama.cpp -> vLLM -> llama.cpp and SGLang -> llama.cpp
// with correct recall at every hop):
//   QSF        native format, same tokenizer (and KV for the same model): include/qml/qml_qsf.h,
//              qml_engine_export_qsf / qml_engine_import_qsf
//   JSON       engine-neutral: the turns as text ({"format": "qml-turns-1", "turns": [{"role",
//              "text", "archived"}]}); import re-tokenizes them with this model's chat template
//   qml-router a qml-router SQLite store (qml_session / qml_token_log / qml_token_archive keyed by
//              its session_id): the token ids are turned back into text with this engine's
//              tokenizer (the router ran the same model family) and split at the chat template's
//              turn markers (Llama 3 headers, ChatML), then imported as turns
// Imports never compute KV: the first request of an imported session rebuilds it.

#ifndef QML_INTEROP_H
#define QML_INTEROP_H

#include "qml/qml_engine.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Func : qml_interop_export_json
//  in: e — engine; who — principal; id — session; path — output file
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_interop_export_json(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id, const char * path);

//------------------------------------------------------------
//Func : qml_interop_import_json
//  in: e; who; dest — identity (session_id "" = new number); path; out_id (out, may be NULL)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_IO, qml_engine_import_turns errors
//------------------------------------------------------------
qml_status_t qml_interop_import_json(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                                     const char * path, qml_identity_t * out_id);

//------------------------------------------------------------
//Func : qml_interop_import_router_db
//every session of a qml-router store into tenant (user = its user_id, session = its session id
//without the "user::" part); sessions whose text has no recognized turn markers are skipped
//  in: e; who — SERVICE / ROOT principal; src_db_path; tenant_id; out_n (out) — imported; out_skipped (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_IO, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_interop_import_router_db(qml_engine_t * e, const qml_principal_t * who, const char * src_db_path,
                                          const char * tenant_id, uint32_t * out_n, uint32_t * out_skipped);

//------------------------------------------------------------
//Func : qml_interop_router_read
//one session of a router store (qml-router: llama.cpp, vLLM, SGLang share its token log): its token ids (seq 0, position
//order) and whether another live process holds it LOCKED
//  in: db_path; session_id; out (out) — malloc'd ids (NULL when none); n (out); locked (out) — 1 = held by another live pid
// out: QML_OK (a missing session: n 0), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_interop_router_read(const char * db_path, const char * session_id, int32_t ** out, size_t * n, int * locked);

//------------------------------------------------------------
//Func : qml_interop_router_write
//qml-engine's tokens back into a router store's session: the log from position from on replaced by ids, the session row
//made when missing (user_id) and set to engine_type 3 with the counts, in one transaction
//  in: db_path; session_id; user_id; from — first position written; ids, n
// out: QML_OK, QML_ERR_IO, QML_ERR_BUSY (the store is locked by another writer past its timeout)
//------------------------------------------------------------
QML_API qml_status_t qml_interop_router_write(const char * db_path, const char * session_id, const char * user_id, uint32_t from,
                                      const int32_t * ids, size_t n);

QML_EXTERN_C_END

#endif // QML_INTEROP_H
