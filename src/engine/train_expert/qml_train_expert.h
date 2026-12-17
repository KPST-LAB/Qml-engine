// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/train_expert/qml_train_expert.h — work records for training data: a work unit (a robot job, a
// process run, a worker's task) from start to end, its time-stamped rows (observations, actions, judgments, events), large
// files by SHA-256, the tenant's signal list. Its own SQLite file and blob directory in a folder the server names
// (qml_serve --train-expert-dir), apart from the session store and knowledge.db: a unit points at chat sessions by id
// only. Stages 1 to 3 (export is assembled by the server with the session store).

#ifndef QML_TRAIN_EXPERT_H
#define QML_TRAIN_EXPERT_H

#include "qml/qml_identity.h"
#include "qml/qml_types.h"

#include <stddef.h>
#include <stdint.h>

QML_EXTERN_C_BEGIN

typedef struct qml_train_expert qml_train_expert_t;

//------------------------------------------------------------
//Type : qml_train_expert_unit_new_t — a unit to start
//------------------------------------------------------------
typedef struct
{
    const char * kind;         // "robot", "process" or "manual"
    const char * source;       // device, line or worker id
    const char * title;        // NULL = ""
    const char * session_ids;  // JSON array of chat session ids, NULL = []
    int64_t      start_ms;     // unix ms, 0 = now
    const char * meta;         // JSON object, NULL = {}
} qml_train_expert_unit_new_t;

//------------------------------------------------------------
//Type : qml_train_expert_row_t — one row to append
//------------------------------------------------------------
typedef struct
{
    int64_t      t_ms;         // unix ms
    const char * kind;         // "observation", "action", "judgment" or "event"
    const char * source;       // NULL = ""
    const char * values;       // JSON object (signal name -> number or text), NULL = {}
    const char * blob;         // SHA-256 (64 hex) of a stored file, NULL = none
    const char * blob_type;    // its media type, NULL = ""
} qml_train_expert_row_t;

//------------------------------------------------------------
//Type : qml_train_expert_query_t — filters of a list (0 / NULL = none)
//------------------------------------------------------------
typedef struct
{
    int64_t      from_ms, to_ms;
    const char * source;
    const char * kind;
    const char * after;        // units: the last id of the previous page; rows: its row id as text
    uint32_t     limit;        // 0 = 100 (units) / 1000 (rows)
} qml_train_expert_query_t;

//------------------------------------------------------------
//Func : qml_train_expert_open
//opens (creates) the module's folder: train_expert.db and blobs/
//  in: dir — the folder; out (out)
// out: QML_OK, QML_ERR_IO (folder or database)
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_open(const char * dir, qml_train_expert_t ** out);

//------------------------------------------------------------
//Func : qml_train_expert_close
//  in: t (NULL is fine)
// out: none
//------------------------------------------------------------
QML_API void qml_train_expert_close(qml_train_expert_t * t);

//------------------------------------------------------------
//Func : qml_train_expert_unit_start
//a new unit of the caller's tenant, the caller its owner
//  in: t; who; u; out (out) — the unit as JSON (malloc'd)
// out: QML_OK, QML_ERR_INVALID_ARG (kind, source, JSON fields), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_unit_start(qml_train_expert_t * t, const qml_principal_t * who, const qml_train_expert_unit_new_t * u, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_unit_get
//  in: t; who; id; out (out) — the unit as JSON (malloc'd)
// out: QML_OK, QML_ERR_NOT_FOUND (none the caller may see), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_unit_get(qml_train_expert_t * t, const qml_principal_t * who, const char * id, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_unit_list
//units the caller may see (its own; tenant administrators and services the tenant's), newest first
//  in: t; who; q; out (out) — {"units": [...]} (malloc'd)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_unit_list(qml_train_expert_t * t, const qml_principal_t * who, const qml_train_expert_query_t * q, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_unit_end
//  in: t; who; id; status — "done" or "cancelled"; end_ms (0 = now); judgment — JSON object or NULL; out (out) — the unit
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG (status, JSON, end before start), QML_ERR_BUSY (ended already),
//      QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_unit_end(qml_train_expert_t * t, const qml_principal_t * who, const char * id, const char * status,
                                       int64_t end_ms, const char * judgment, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_rows_add
//appends rows to an open unit in one transaction (all or none); values names must be in the tenant's signal list when it
//has one; a blob must be stored in the tenant already
//  in: t; who; id; rows, n (at most 10,000)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG (the first bad row in the error detail), QML_ERR_BUSY (unit ended),
//      QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_rows_add(qml_train_expert_t * t, const qml_principal_t * who, const char * id, const qml_train_expert_row_t * rows,
                                       size_t n);

//------------------------------------------------------------
//Func : qml_train_expert_rows_list
//rows of a unit in time order (ties by row id)
//  in: t; who; id; q (kind, from_ms / to_ms, after = row id, limit); out (out) — {"rows": [...]} (malloc'd)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_rows_list(qml_train_expert_t * t, const qml_principal_t * who, const char * id, const qml_train_expert_query_t * q,
                                        char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_blob_put
//stores a file of the caller's tenant under the SHA-256 of its bytes
//  in: t; who; sha256 — 64 lower-case hex, must be the bytes' hash; data, n; media_type (NULL = "")
// out: QML_OK (stored or there already), QML_ERR_INVALID_ARG (hash form or mismatch), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_blob_put(qml_train_expert_t * t, const qml_principal_t * who, const char * sha256, const void * data, size_t n,
                                       const char * media_type);

//------------------------------------------------------------
//Func : qml_train_expert_blob_get
//  in: t; who; sha256; data (out, malloc'd), n (out), media_type (out, malloc'd, may be NULL)
// out: QML_OK, QML_ERR_NOT_FOUND (not in the caller's tenant), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_blob_get(qml_train_expert_t * t, const qml_principal_t * who, const char * sha256, void ** data, size_t * n,
                                       char ** media_type);

//------------------------------------------------------------
//Func : qml_train_expert_signals_get
//  in: t; who; out (out) — {"signals": [...]} of the caller's tenant (malloc'd)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_signals_get(qml_train_expert_t * t, const qml_principal_t * who, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_signals_put
//replaces the caller's tenant's signal list (tenant administrators, root)
//  in: t; who; json — {"signals": [{name, unit?, type, rate_hz?}]}
// out: QML_OK, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_signals_put(qml_train_expert_t * t, const qml_principal_t * who, const char * json);

//------------------------------------------------------------
//Func : qml_train_expert_note_add
//an expert note on a unit the caller may see, status "proposed"
//  in: t; who; unit_id; text; from_ms, to_ms — the time range it is about (0 = none); role (NULL = ""); out (out) — the note
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG (empty text, range), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_note_add(qml_train_expert_t * t, const qml_principal_t * who, const char * unit_id, const char * text,
                                       int64_t from_ms, int64_t to_ms, const char * role, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_note_list
//  in: t; who; unit_id; out (out) — {"notes": [...]} (malloc'd)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_note_list(qml_train_expert_t * t, const qml_principal_t * who, const char * unit_id, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_note_get
//  in: t; who; nid; out (out) — the note (malloc'd)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_note_get(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid, char ** out);

//------------------------------------------------------------
//Func : qml_train_expert_note_check
//whether the caller may decide a note (proposed, visible, not the author's own unless a tenant administrator or root)
//  in: t; who; nid
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_BUSY (decided already), QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_note_check(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid);

//------------------------------------------------------------
//Func : qml_train_expert_note_decide
//the decision on a proposed note; for an approval, after the knowledge record was added (its collection and id kept)
//  in: t; who; nid; approved (1 / 0); collection, kn_rec (approved; NULL / 0 otherwise); reason (NULL = ""); out (out) — the note
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_BUSY, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_train_expert_note_decide(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid, int approved, const char * collection,
                                          int64_t kn_rec, const char * reason, char ** out);

QML_EXTERN_C_END

#endif
