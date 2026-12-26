// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/postgres/qml_pg_store.h
//
// PostgreSQL meta backend (profiles PG_IPC and PG_TCP) on libpq.
//
//   PG_IPC : host = socket directory, no TLS. Same machine as the engine;
//            replaces the SQLite file when several engine processes on one
//            host share one store, or when SQL access by other tools is
//            needed while the engine runs.
//   PG_TCP : remote store. sslmode VERIFY_FULL by default; DISABLE is
//            refused. Several hosts may share it: session ownership is
//            (node_id, pid) with a lease, and control commands are routed
//            by target_node.
//
// Connections: a small pool, one per role so a long fetch never blocks a
// lock or a control claim:
//   QML_PG_CONN_REQUEST (session rows, token log, archive search)
//   QML_PG_CONN_PERSIST (segment rows, chunk writes)
//   QML_PG_CONN_FETCH   (segment reads)
//   QML_PG_CONN_CONTROL (LISTEN qml_control, claims)
//   QML_PG_CONN_QUESTION (LISTEN qml_control for the database interface)
// Token log appends are batched per turn (multi-row INSERT or COPY);
// latency of the remote round trip is paid once per turn, on the
// persister thread, not per token.
// Reconnect: a broken connection is reopened with backoff; the request
// in flight returns QML_ERR_IO and the caller retries (the token log in
// memory is the source until the append succeeds).

#ifndef QML_PG_STORE_H
#define QML_PG_STORE_H

#include <string.h>

#include "store/qml_store_backend.h"

QML_EXTERN_C_BEGIN

struct pg_conn; // libpq PGconn

//------------------------------------------------------------
//Type : qml_pg_conn_role_t
//------------------------------------------------------------
typedef enum
{
    QML_PG_CONN_REQUEST = 0,
    QML_PG_CONN_PERSIST = 1,
    QML_PG_CONN_FETCH   = 2,
    QML_PG_CONN_CONTROL = 3,
    QML_PG_CONN_QUESTION = 4,
    QML_PG_CONN_COUNT   = 5,
} qml_pg_conn_role_t;

//------------------------------------------------------------
//Type : qml_pg_meta_t (not packed: handles)
//------------------------------------------------------------
typedef struct
{
    qml_meta_backend_t base;                     // must be first
    struct pg_conn *   conn[QML_PG_CONN_COUNT];
    qml_pg_params_t    params;
    int32_t            schema_version;
    uint8_t            listening;                // LISTEN qml_control active
} qml_pg_meta_t;

//------------------------------------------------------------
//Func : qml_pg_conninfo
//builds a libpq conninfo string from params (no password; PGPASSFILE)
//  in: buf (out), buf_size — destination
// out: QML_OK, QML_ERR_INVALID_ARG (TCP with sslmode DISABLE, empty host)
//------------------------------------------------------------
qml_status_t qml_pg_conninfo(const qml_pg_params_t * p, char * buf, size_t buf_size);

//------------------------------------------------------------
//Func : qml_pg_connect
//opens one connection, sets search_path, statement_timeout and
//application_name = 'qml-engine'
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_pg_connect(const qml_pg_params_t * p, struct pg_conn ** out);

//------------------------------------------------------------
//Func : qml_pg_hash_to_db
//uint64 identity hash to the signed BIGINT stored in PostgreSQL (same bits)
//  in: h — hash
// out: signed value
//------------------------------------------------------------
static inline int64_t qml_pg_hash_to_db(uint64_t h)
{
    int64_t v;
    memcpy(&v, &h, sizeof(v));
    return v;
}

//------------------------------------------------------------
//Func : qml_pg_hash_from_db
//signed BIGINT from PostgreSQL back to the uint64 hash (same bits)
//  in: v — stored value
// out: hash
//------------------------------------------------------------
static inline uint64_t qml_pg_hash_from_db(int64_t v)
{
    uint64_t h;
    memcpy(&h, &v, sizeof(h));
    return h;
}

QML_EXTERN_C_END

#endif // QML_PG_STORE_H
