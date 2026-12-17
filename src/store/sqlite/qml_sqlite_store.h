// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/sqlite/qml_sqlite_store.h
//
// SQLite meta backend (default, profile QML_STORE_LOCAL): implements
// qml_meta_ops_t from store/qml_store_backend.h.
// Write rules kept from qml-router:
//   - token log writes and TAWT archive moves run in one IMMEDIATE txn
//   - busy timeout (default 30 s) instead of failing under contention
//   - a segment write failure keeps the session row and token log (the token
//     log alone can rebuild the KV by prefill)

#ifndef QML_SQLITE_STORE_H
#define QML_SQLITE_STORE_H

#include "store/qml_store_backend.h"

QML_EXTERN_C_BEGIN

struct sqlite3;

//------------------------------------------------------------
//Type : qml_sqlite_meta_t
//SQLite meta backend (profile LOCAL). created by qml_sqlite_meta_create()
//------------------------------------------------------------
typedef struct
{
    qml_meta_backend_t base;        // must be first
    struct sqlite3 *   db;
    int                inotify_fd;  // control-plane wake-up on the DB / WAL file
    int                watch_fd;
} qml_sqlite_meta_t;

//------------------------------------------------------------
//Func : qml_sqlite_meta_free
//frees a backend made by qml_sqlite_meta_create (after ops->close)
//  in: m — backend
// out: none
//------------------------------------------------------------
QML_API void qml_sqlite_meta_free(qml_meta_backend_t * m);

QML_EXTERN_C_END

#endif // QML_SQLITE_STORE_H
