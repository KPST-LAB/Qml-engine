// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/postgres/qml_pg_blob.h
//
// PostgreSQL blob backend (profile PG_TCP): I-SKV segment payloads as rows
// of qml_iskv_chunk, 4 MiB per row, chunk 0 = qml_qkvf_header_t. Used
// when the store is remote and no local LMDB is configured.
//
//   put   : binary COPY of all chunks in one transaction on the PERSIST
//           connection; unchanged chunks (same bytes as stored) are skipped
//           by comparing a per-chunk hash kept in memory for the last write
//   get   : one SELECT ... ORDER BY chunk_no in binary result format on
//           the FETCH connection, copied into one malloc'd buffer
//   sweep : DELETE chunks whose (owner_hash, seg_id) has no READY row
//
// Transfer cost: a remote restore moves payload_bytes over the network,
// so the restore-vs-recompute crossover (cost model) moves with
// link bandwidth. The KV scheduler keeps L2 in host RAM so a swap-in
// usually does not reach the network.

#ifndef QML_PG_BLOB_H
#define QML_PG_BLOB_H

#include "store/postgres/qml_pg_store.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_pg_blob_t (not packed: handles)
//------------------------------------------------------------
typedef struct
{
    qml_blob_backend_t base;          // must be first
    struct pg_conn *   conn_persist;  // shared with qml_pg_meta_t when both are PostgreSQL
    struct pg_conn *   conn_fetch;
    uint64_t           bytes_written;
    uint64_t           bytes_skipped;
} qml_pg_blob_t;

QML_EXTERN_C_END

#endif // QML_PG_BLOB_H
