// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_session.h
//
// Session Manager (session/ module): tenant / user / agent / session.
// Session metadata and life cycle.
// qml_session_meta_t is the row of the base table qml_session; it extends
// qml-router's qml_session_meta_t with the tenant level, the freshness
// version and the lock fields that qml-router kept only in SQL.

#ifndef QML_SESSION_H
#define QML_SESSION_H

#include "qml_iskv.h"
#include "qml_tenant.h"

QML_EXTERN_C_BEGIN

//------------------------------------------------------------
//Type : qml_session_state_t
//where the session's KV currently lives
//------------------------------------------------------------
typedef enum
{
    QML_SESS_NEW       = 0, // no tokens yet
    QML_SESS_RESIDENT  = 1, // KV in an L1 slot
    QML_SESS_SAVING    = 2, // capture in flight (persist/)
    QML_SESS_STORED    = 3, // KV only in L2/L3
    QML_SESS_RESTORING = 4, // fetch in flight
    QML_SESS_LOG_ONLY  = 5, // no READY segment chain; restore = prefill from QTF
} qml_session_state_t;

//------------------------------------------------------------
//Type : qml_lock_state_t
//ownership across processes (qml-router owner_pid / lock_state).
//owner = (owner_node, owner_pid): with a shared PostgreSQL store several
//hosts hold sessions, and a pid liveness probe is valid only on the
//owner's own node. a lock of another node is taken over only after its
//lease (updated_at + lease) expires.
//------------------------------------------------------------
typedef enum
{
    QML_LOCK_FREE    = 0,
    QML_LOCK_HELD    = 1,
    QML_LOCK_STALE   = 2, // owner failed the liveness probe or lease; may be taken over
} qml_lock_state_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_session_meta_t
//------------------------------------------------------------
typedef struct
{
    qml_identity_t id;
    int64_t        n_tokens;       // tokens in the token log
    int64_t        version;        // freshness counter, +1 on every save
    int64_t        created_at;     // unix epoch seconds
    int64_t        updated_at;
    int64_t        lock_epoch;     // lock epoch fencing token: +1 on every lock acquisition; every write
                                   // carries the epoch it was issued under and fails when it changed
    int64_t        lease_until_ms; // lock lease (unix ms); another node may take over after it
    int64_t        kv_bytes;       // payload bytes of the READY segment chain
    uint64_t       owner_node;     // node id of the owning engine process, 0 = none
    int32_t        last_pos;       // -1 = empty
    int32_t        last_token;
    int32_t        seq_id;         // engine sequence of the resident copy
    int32_t        owner_pid;      // 0 = no live owner
    uint32_t       kv_tokens;      // tokens the READY chain covers (<= n_tokens)
    uint32_t       n_segments;     // segments in the READY chain
    uint32_t       last_seg_id;    // highest seg_id issued
    int32_t        chat_fixed_day; // date policy C: day written in the system turn (days since 1970, 0 = none)
    int32_t        chat_last_day;  // day the model was last told (system turn or "Today Date" notice)
    uint16_t       engine;         // qml_engine_id_t that wrote the last state
    uint8_t        state;          // qml_session_state_t
    uint8_t        lock_state;     // qml_lock_state_t
    uint8_t        share_scope;    // qml_share_scope_t (copied from tenant policy)
    uint8_t        encrypted;      // 1 = store rows / segments are AEAD-encrypted
    uint8_t        reserved[2];
    char           template_id[64];// seed template ("" = none)
    char           title[128];     // chat title (qml_session_title; "" = none), read by get / list
    uint8_t        vocab_fp[32];   // tokenizer fingerprint the token log was written under (all zero = not set yet;
                                   // meta schema SQLite 12 / PostgreSQL 4)
} qml_session_meta_t;

QML_PACK_END

// The life cycle is in the store ops (qml_store.h: session_alloc / session_get / session_lock /
// session_renew / session_unlock / session_del) and the engine (qml_engine_submit creates the
// session, qml_engine_authorize checks the requester, the DELETE control command removes it).

QML_EXTERN_C_END

#endif // QML_SESSION_H
