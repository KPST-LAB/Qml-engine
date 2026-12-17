// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/kvsched/qml_kv_tier.h
//
// L2 tier: host RAM holding the QKVF images of captured segments (memory tiers).
// The persister hands every image it wrote to the store (L3) here instead of freeing it; a
// restore of a session evicted from its slot (L1) in this process reads the image from here:
// no LMDB read, no CRC, no decryption. Keyed by I-SKV segment key, LRU under a byte budget.
// Empty after a restart (L3 then). Images of sessions with the encryption option are kept in
// the clear like their KV on the device (process memory only).

#ifndef QML_KV_TIER_H
#define QML_KV_TIER_H

#include "qml/qml_iskv.h"
#include "qml/qml_store.h"

QML_EXTERN_C_BEGIN

typedef struct qml_kv_l2 qml_kv_l2_t; // opaque

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_kv_l2_stats_t
//------------------------------------------------------------
typedef struct
{
    uint64_t bytes;       // held now
    uint64_t budget;
    uint64_t entries;
    uint64_t hits;        // reads served
    uint64_t misses;      // reads that went to the store
    uint64_t puts;
    uint64_t evicted;     // entries dropped by the budget
} qml_kv_l2_stats_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_kv_l2_create
//  in: budget_bytes — host bytes; out (out) — cache
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_kv_l2_create(uint64_t budget_bytes, qml_kv_l2_t ** out);

//------------------------------------------------------------
//Func : qml_kv_l2_destroy
//  in: l2 (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_kv_l2_destroy(qml_kv_l2_t * l2);

//------------------------------------------------------------
//Func : qml_kv_l2_put
//stores one QKVF image (header + payload); takes ownership of buf (malloc'd). The least recently
//used entries go when over budget; an image larger than the budget is freed.
//  in: l2; key — segment; buf, bytes
// out: QML_OK, QML_EMPTY (not kept)
//------------------------------------------------------------
qml_status_t qml_kv_l2_put(qml_kv_l2_t * l2, const qml_seg_key_t * key, void * buf, uint64_t bytes);

//------------------------------------------------------------
//Func : qml_kv_l2_read
//hands a held image to sink in one piece (offset 0); the entry stays valid while sink runs
//  in: l2; key; sink, user — as qml_store_ops_t.seg_read
// out: QML_OK, QML_EMPTY (not held), the sink's error
//------------------------------------------------------------
qml_status_t qml_kv_l2_read(qml_kv_l2_t * l2, const qml_seg_key_t * key, qml_seg_sink_fn sink, void * user);

//------------------------------------------------------------
//Func : qml_kv_l2_drop
//removes every entry of a session (deleted, or its segments went STALE)
//  in: l2; owner_hash
// out: none
//------------------------------------------------------------
void qml_kv_l2_drop(qml_kv_l2_t * l2, uint64_t owner_hash);

//------------------------------------------------------------
//Func : qml_kv_l2_stats
//  in: l2; out (out)
// out: none
//------------------------------------------------------------
void qml_kv_l2_stats(qml_kv_l2_t * l2, qml_kv_l2_stats_t * out);

QML_EXTERN_C_END

#endif // QML_KV_TIER_H
