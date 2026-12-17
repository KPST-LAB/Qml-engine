// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/persist/qml_persist.h
//
// Asynchronous save and restore,
// now in units of I-SKV segments.
//   capture : after a turn, the Materializer exports the new range as a
//             QKVF host buffer; the persister thread encodes, encrypts and
//             writes it as one segment (WRITING -> READY). The model loop
//             only waits for the device -> host copy.
//   fetch   : reads segment payloads (L3 -> host) for the Materializer on
//             a separate thread; other slots keep running.
//   read-your-writes: a fetch of a session waits until that session's
//             pending captures are in the store, so it never returns an
//             older payload than a pending write.
//   fencing:  a capture carries the owner's lock epoch (fencing); a write after
//             a takeover is refused by the store and reported by flush.

#ifndef QML_PERSIST_H
#define QML_PERSIST_H

#include "qml/qml_store.h"

QML_EXTERN_C_BEGIN

typedef struct qml_persister qml_persister_t; // opaque

// parent.seg_id of a capture planned after the session's queued ones (qml_persist_queued): the persister fills in the
// id of the capture it wrote last for that session, and drops the capture when that one did not end where it starts
#define QML_SEG_ID_QUEUED 0xFFFFFFFFu

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_persist_stats_t
//------------------------------------------------------------
typedef struct
{
    uint64_t n_capture;
    uint64_t n_capture_skipped;    // below min_delta_tokens
    uint64_t n_fetch;
    uint64_t n_fetch_from_queue;   // read-your-writes hits
    uint64_t bytes_written;
    uint64_t bytes_skipped;        // unchanged chunks not rewritten
    uint32_t queue_depth;
    uint32_t reserved;
} qml_persist_stats_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_fetch_cb (called on the fetch thread)
//  in: status — QML_OK, or why the payload is unusable (QML_ERR_INTEGRITY, ...)
//  in: hdr, payload — opened and decoded QKVF range (valid during the call)
//------------------------------------------------------------
typedef void (*qml_fetch_cb)(void * user, qml_status_t status, const qml_seg_key_t * key,
                             const qml_qkvf_header_t * hdr, const void * payload);

//------------------------------------------------------------
//Func : qml_persist_create
//creates the persister: captures go through topic qml/seg/put (one writer, in
//order), reads through qml/seg/fetch (one reader)
//  in: store — open store
//  in: bus — topic registry for qml/seg/put and qml/seg/fetch (NULL = a private one)
//  in: max_queue_bytes — capture queue RAM bound (0 = 4 GiB)
//  in: out (out) — persister
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_INVALID_ARG (topics already on the bus)
//------------------------------------------------------------
qml_status_t qml_persist_create(qml_store_t * store, struct qml_bus * bus, uint64_t max_queue_bytes, qml_persister_t ** out);
//------------------------------------------------------------
//Func : qml_persist_set_l2
//every image written to the store is then kept in the L2 host tier (engine/kvsched/qml_kv_tier.h)
//instead of being freed; set before the first capture
//  in: p — persister; l2 — tier (not owned, NULL = none)
// out: none
//------------------------------------------------------------
void qml_persist_set_l2(qml_persister_t * p, struct qml_kv_l2 * l2);

//------------------------------------------------------------
//Func : qml_persist_destroy
//drains the capture queue, then stops the threads
//  in: p (NULL is a no-op)
// out: none
//------------------------------------------------------------
void         qml_persist_destroy(qml_persister_t * p); // drains the queue

//------------------------------------------------------------
//Func : qml_persist_capture
//queues one segment write; takes ownership of buf (QKVF header + payload, malloc'd)
//  in: p — persister
//  in: seg — segment to write (kind, pos0, n_tokens, parent; seg_id 0 = allocate)
//  in: epoch — the owner's lock epoch (fencing)
//  in: buf, bytes — QKVF image
// out: QML_OK, QML_ERR_NO_MEMORY (queue over its RAM bound: back-pressure, buf not taken;
//      a segment larger than the bound is accepted when the queue is empty)
//------------------------------------------------------------
qml_status_t qml_persist_capture(qml_persister_t * p, const qml_iskv_segment_t * seg, int64_t epoch,
                                 void * buf, uint64_t bytes);

//------------------------------------------------------------
//Func : qml_persist_fetch
//reads n segments asynchronously; cb runs once per segment, in order, on the fetch thread
//  in: p — persister; keys, n — segments (copied); cb, user — callback
// out: QML_OK (queued)
//------------------------------------------------------------
qml_status_t qml_persist_fetch(qml_persister_t * p, const qml_seg_key_t * keys, uint32_t n,
                               qml_fetch_cb cb, void * user);

//------------------------------------------------------------
//Func : qml_persist_flush
//blocks until every capture of owner_hash (all when 0) is READY
//  in: p — persister
//  in: owner_hash — session, 0 = all
// out: QML_OK, or the first write error
//------------------------------------------------------------
qml_status_t qml_persist_flush(qml_persister_t * p, uint64_t owner_hash);

//------------------------------------------------------------
//Func : qml_persist_stats
//persister counters
//  in: p — persister
//  in: out (out) — stats
// out: none
//------------------------------------------------------------
void qml_persist_stats(const qml_persister_t * p, qml_persist_stats_t * out);

//------------------------------------------------------------
//Func : qml_persist_pending
//captures of owner_hash queued or being written, without waiting (qml_persist_flush waits for them)
//  in: p — persister; owner_hash — session
// out: count
//------------------------------------------------------------
uint32_t qml_persist_pending(qml_persister_t * p, uint64_t owner_hash);

//------------------------------------------------------------
//Func : qml_persist_queued
//what the session's queued captures add to its stored chain once written, without waiting: the next capture is planned
//after them (parent QML_SEG_ID_QUEUED)
//  in: p — persister; owner_hash — session
//  in: end (out) — end position of the last queued capture
//  in: n_from_cp (out) — chain segments from the last queued CHECKPOINT on (0 = none queued: they follow the stored chain)
// out: captures queued or being written (0: end and n_from_cp untouched)
//------------------------------------------------------------
uint32_t qml_persist_queued(qml_persister_t * p, uint64_t owner_hash, uint32_t * end, uint32_t * n_from_cp);

QML_EXTERN_C_END

#endif // QML_PERSIST_H
