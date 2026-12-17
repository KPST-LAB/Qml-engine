// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/lmdb/qml_lmdb_store.h
//
// LMDB store for I-SKV segment payloads (QKVF ranges). Carried over from qml-router
// storage/lmdb/qml_lmdb_store.h:
//   - fixed 4 MiB chunks ("<key>#NNNNNN") so a re-save of a grown session
//     rewrites full chunks in place instead of re-allocating the whole blob
//   - chunks whose bytes did not change are skipped (write amplification)
//   - qml_lmdb_get_segment copies out and closes the read txn before use;
//     qml_lmdb_read_segment streams chunks from the map to a sink (restore:
//     pinned staging + async upload) inside one short read txn
// Key = "<owner_hash 16 hex>.<seg_id 8 hex>"; record 0 holds the
// qml_qkvf_header_t, records #000001.. hold the payload chunks.
// Blob backend of profiles LOCAL and PG_IPC (qml_blob_ops_t). LMDB is a
// local file store; profile PG_TCP uses store/postgres/qml_pg_blob.h.
//
// One LMDB environment per user session (decision 2026-10-05):
// <path>/<owner_hash 16 hex>.mdb (+ -lock). Environments open on first use and stay open up to
// max_open (LRU close of idle ones); a session's map starts at 64 MiB and doubles on
// MDB_MAP_FULL up to map_bytes; deleting or evicting a whole session deletes its files, so the
// space returns at once. Measured: new session file 15.9 ms (13 ms of it the durable
// 4 MiB put), reopen + 4 MiB read 0.77 ms, 256 open 0.08 ms each (3 descriptors each), map
// doubling 0.07 ms, delete 0.48 ms. A store written before this layout (one <path>/data.mdb)
// is split into session files when opened.

#ifndef QML_LMDB_STORE_H
#define QML_LMDB_STORE_H

#include "store/qml_store_backend.h"

QML_EXTERN_C_BEGIN

struct MDB_env;

//------------------------------------------------------------
//Func : qml_lmdb_open / qml_lmdb_close
//  in: path — directory of data/lock files (created if absent)
//  in: map_bytes — LMDB mapsize
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_open(const char * path, uint64_t map_bytes, struct MDB_env ** out);

//------------------------------------------------------------
//Func : qml_lmdb_close
//closes the LMDB environment
//  in: env — environment (NULL is a no-op)
// out: none
//------------------------------------------------------------
void         qml_lmdb_close(struct MDB_env * env);

//------------------------------------------------------------
//Func : qml_lmdb_put_segment
//writes header + chunks of one segment in one txn; chunks whose bytes
//did not change are skipped
//  in: key — segment key
//  in: buf, bytes — QKVF header + encoded (maybe encrypted) payload
// out: QML_OK, QML_ERR_IO (nothing committed)
//------------------------------------------------------------
qml_status_t qml_lmdb_put_segment(struct MDB_env * env, const qml_seg_key_t * key,
                                  const void * buf, uint64_t bytes);

//------------------------------------------------------------
//Func : qml_lmdb_get_segment
//  in: out_buf (out) — malloc'd copy of header + payload, caller frees
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_lmdb_get_segment(struct MDB_env * env, const qml_seg_key_t * key,
                                  void ** out_buf, uint64_t * out_bytes);

//------------------------------------------------------------
//Func : qml_lmdb_read_segment
//streams the payload to sink straight from the map inside one read txn, then checks the CRC
//  in: env — environment; key — segment; sink, user — receiver
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_FORMAT, QML_ERR_INTEGRITY, or the sink's error
//------------------------------------------------------------
qml_status_t qml_lmdb_read_segment(struct MDB_env * env, const qml_seg_key_t * key, qml_seg_sink_fn sink, void * user);

//------------------------------------------------------------
//Func : qml_lmdb_read_segment_crc
//as qml_lmdb_read_segment, the sink advancing the CRC while it copies (the bytes are read once)
//  in: env — environment; key — segment; sink, user — receiver
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_FORMAT, QML_ERR_INTEGRITY (CRC), or the sink's error
//------------------------------------------------------------
qml_status_t qml_lmdb_read_segment_crc(struct MDB_env * env, const qml_seg_key_t * key, qml_seg_sink_crc_fn sink, void * user);

//------------------------------------------------------------
//Func : qml_lmdb_delete_segment
//deletes the header and all chunks of a segment in one txn
//  in: env — environment
//  in: key — segment key
// out: QML_OK (also when absent), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_delete_segment(struct MDB_env * env, const qml_seg_key_t * key);

//------------------------------------------------------------
//Func : qml_lmdb_sweep
//deletes payloads with no READY segment row (SWEEP_BLOBS)
//  in: live — sorted keys that have a READY row
// out: number of payloads deleted, or a negative qml_status_t
//------------------------------------------------------------
int64_t qml_lmdb_sweep(struct MDB_env * env, const qml_seg_key_t * live, size_t n_live);

//------------------------------------------------------------
//Type : qml_lmdb_blob_t — blob backend wrapper (qml_lmdb_blob_create)
//------------------------------------------------------------
typedef struct
{
    qml_blob_backend_t base;   // must be first
    void *             pool;   // session environments (qml_lmdb_store.cpp)
} qml_lmdb_blob_t;

//------------------------------------------------------------
//Func : qml_lmdb_env_of
//the environment of one session (tests, tools); it stays open until the backend closes or
//drops the session — do not keep it across those
//  in: b — LMDB blob backend; owner_hash — session; create — 1 = create the file when absent
//  in: out (out) — environment
// out: QML_OK, QML_ERR_NOT_FOUND (no file and create 0), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_lmdb_env_of(qml_blob_backend_t * b, uint64_t owner_hash, int create, struct MDB_env ** out);

//------------------------------------------------------------
//Func : qml_lmdb_wa_counters
//write-amplification counters of this process
//  in: written (out) — bytes written
//  in: skipped (out) — bytes skipped as unchanged
// out: none
//------------------------------------------------------------
void qml_lmdb_wa_counters(uint64_t * written, uint64_t * skipped);

QML_EXTERN_C_END

#endif // QML_LMDB_STORE_H
