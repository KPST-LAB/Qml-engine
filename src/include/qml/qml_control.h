// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_control.h
//
// Control plane (control plane and crash consistency).
// Any process INSERTs a PENDING row into qml_control_cmd; the engine's
// control thread wakes, claims rows addressed to its (node, pid), runs
// them and marks DONE / FAILED. A CLAIMED row is not done.
// Wake-up by backend (qml_store_ops_t.wait_control):
//   SQLite     : inotify on the DB / WAL file
//   PostgreSQL : LISTEN qml_control; the INSERT trigger runs
//                pg_notify('qml_control', target_node || ':' || target_pid)
// Claiming on PostgreSQL uses SELECT ... FOR UPDATE SKIP LOCKED.
// Authorization happens where a command is posted (the server checks the principal; tools run
// with the store's file permissions): the control thread runs what it claims.
// Where a command runs: SWEEP_BLOBS on the control thread; PREWARM, PURGE_CACHE, BACKUP_NOW,
// DELETE on the engine thread between batching steps (a session with a running request: BUSY).

#ifndef QML_CONTROL_H
#define QML_CONTROL_H

#include "qml_identity.h"
#include "qml_types.h"

QML_EXTERN_C_BEGIN

struct qml_engine;
struct qml_store;

//------------------------------------------------------------
//Type : qml_cmd_type_t
//------------------------------------------------------------
typedef enum
{
    QML_CMD_PREWARM      = 1, // restore into a free slot ahead of the request
    QML_CMD_PURGE_CACHE  = 2, // evict a session's idle resident cache
    QML_CMD_COPY_SESSION = 3, // copy records to another identity
    QML_CMD_RESTORE      = 4,
    QML_CMD_BACKUP_NOW   = 5, // persist the resident state immediately
    QML_CMD_MIGRATE      = 6, // persist, then release to another process
    QML_CMD_SWEEP_BLOBS  = 7, // reclaim orphan / STALE segment payloads
    QML_CMD_DELETE       = 8,
    QML_CMD_COMPACT      = 9, // merge an I-SKV delta chain into one checkpoint
    QML_CMD_EXPORT_QSF   = 10,
    QML_CMD_IMPORT_QSF   = 11,
    QML_CMD_CHAT         = 12, // a question by SQL: its row of qml_request; taken by the database interface (server/qml_db_server.h) only
} qml_cmd_type_t;

//------------------------------------------------------------
//Type : qml_cmd_status_t
//------------------------------------------------------------
typedef enum
{
    QML_CMD_PENDING = 0,
    QML_CMD_CLAIMED = 1,
    QML_CMD_DONE    = 2,
    QML_CMD_FAILED  = 3,
} qml_cmd_status_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_control_cmd_t
//one row of qml_control_cmd
//------------------------------------------------------------
typedef struct
{
    int64_t         cmd_id;
    int64_t         created_at;
    int64_t         finished_at;
    uint64_t        target_node;   // node id of the target engine, 0 = any node
    int32_t         target_pid;
    int32_t         result;        // qml_status_t of the execution
    uint8_t         cmd_type;      // qml_cmd_type_t
    uint8_t         status;        // qml_cmd_status_t
    uint8_t         reserved[6];
    qml_identity_t  target;        // session acted on
    qml_identity_t  dest;          // COPY_SESSION / MIGRATE destination
    qml_principal_t issuer;        // checked with QML_ACCESS_ADMIN
} qml_control_cmd_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_control_start
//starts the control thread of this engine process
//  in: engine — engine
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_control_start(struct qml_engine * engine);

//------------------------------------------------------------
//Func : qml_control_stop
//stops the control thread (pending commands stay PENDING)
//  in: engine — engine
// out: none
//------------------------------------------------------------
QML_API void         qml_control_stop(struct qml_engine * engine);

//------------------------------------------------------------
//Func : qml_control_submit
//inserts a PENDING command (used by tools/ and by other processes); the caller authorizes
//  in: store — store (struct qml_store); cmd — command (cmd_id, status filled); out_id (out) — new cmd_id
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_control_submit(struct qml_store * store, qml_control_cmd_t * cmd, int64_t * out_id);

//------------------------------------------------------------
//Func : qml_control_wait
//waits until a command is DONE or FAILED
//  in: store; cmd_id; timeout_ms; out (out) — final row
// out: QML_OK (finished), QML_TIMEOUT, QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API qml_status_t qml_control_wait(struct qml_store * store, int64_t cmd_id, int32_t timeout_ms, qml_control_cmd_t * out);

QML_EXTERN_C_END

#endif // QML_CONTROL_H
