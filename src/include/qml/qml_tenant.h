// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_tenant.h
//
// Multi-tenant policy, key hierarchy and audit records.
//
// Taken from the durable-session design (engine/src/core/qml_crypto.h
// of that work), where each item was implemented and
// verified on llama.cpp:
//   - key hierarchy : tenant KEK wraps a per-session DEK; the KEK stays in a
//                     key agent outside the engine process
//   - AEAD          : AES-256-GCM over KV chunks / token log / archive,
//                     associated data binds identity + model + adapter +
//                     session version + chunk index
//   - freshness     : per-session monotonic version (rollback detection)
//   - crypto-erasure: destroying the DEK makes every copy unreadable
//   - audit         : hash chain over save / restore / delete / key events
//   - authorization : request principal checked against session owner
// and from the qml-router vLLM connector:
//   - share scope   : none (default) / tenant / global prefix sharing;
//                     global re-opens the cross-session timing side channel,
//                     so it is an explicit opt-in

#ifndef QML_TENANT_H
#define QML_TENANT_H

#include "qml_identity.h"

QML_EXTERN_C_BEGIN

#define QML_KEK_BYTES         32
#define QML_DEK_BYTES         32
#define QML_AEAD_NONCE_BYTES  12
#define QML_AEAD_TAG_BYTES    16
#define QML_WRAPPED_DEK_BYTES (QML_AEAD_NONCE_BYTES + QML_DEK_BYTES + QML_AEAD_TAG_BYTES)
#define QML_ADAPTER_ID_MAX    64

//------------------------------------------------------------
//Type : qml_share_scope_t
//who may reuse a KV prefix block computed for a session
//------------------------------------------------------------
typedef enum
{
    QML_SHARE_NONE   = 0, // session only (default)
    QML_SHARE_TENANT = 1, // sessions of the same tenant
    QML_SHARE_GLOBAL = 2, // any tenant (opt-in; timing side channel)
} qml_share_scope_t;

//------------------------------------------------------------
//Type : qml_access_op_t
//operations checked by qml_engine_authorize()
//------------------------------------------------------------
typedef enum
{
    QML_ACCESS_GENERATE = 0,
    QML_ACCESS_RESTORE  = 1,
    QML_ACCESS_EXPORT   = 2, // copy / migrate out
    QML_ACCESS_DELETE   = 3,
    QML_ACCESS_ADMIN    = 4, // control-plane commands
} qml_access_op_t;

//------------------------------------------------------------
//Type : qml_audit_event_t
//------------------------------------------------------------
typedef enum
{
    QML_AUDIT_SAVE        = 1,
    QML_AUDIT_RESTORE     = 2,
    QML_AUDIT_DELETE      = 3,
    QML_AUDIT_KEY_CREATE  = 4,
    QML_AUDIT_KEY_REVOKE  = 5, // crypto-erasure
    QML_AUDIT_DENIED      = 6,
    QML_AUDIT_INTEGRITY   = 7, // AEAD failure -> fell back to token log replay
    QML_AUDIT_KNOWLEDGE   = 8, // reference data changed (knowledge API); owner_hash = hash of "tenant/coll_id"
    QML_AUDIT_TOOL_POLICY = 9, // a tenant's tool policy changed; owner_hash = hash of "tenant/tools"
    QML_AUDIT_ADMIN_READ  = 10, // an admin read another user's conversation (export) or chat list; owner_hash = the session / hash of "tenant::user"
    QML_AUDIT_FORGET      = 11, // turns of a session forgotten on request; owner_hash = the session
    QML_AUDIT_ROLLBACK    = 12, // store state older than the state anchor; owner_hash = the session, 0 = the audit chain / anchor file
    QML_AUDIT_TOOL_CALL   = 13, // a server tool called on its own (POST /v1/qml/tools/{name}/call); owner_hash = hash of "tenant/tools/name"
    QML_AUDIT_TOOL_APPROVAL = 14, // a waiting server tool call approved (ok) / rejected / expired (/v1/qml/approvals); owner_hash = hash of "tenant/tools/name"
} qml_audit_event_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_tenant_policy_t
//per-tenant limits and settings (row of qml_tenant)
//------------------------------------------------------------
typedef struct
{
    uint64_t max_store_bytes;     // L3 bytes, 0 = unlimited
    uint32_t max_sessions;        // stored sessions, 0 = unlimited
    uint32_t max_resident_slots;  // concurrent L1 slots
    uint32_t max_ctx;             // per-session context cap
    uint32_t max_rps;             // admission rate, 0 = unlimited
    uint32_t max_tokens;          // generated tokens per request (a larger max_tokens is lowered to it), 0 = unlimited
    uint32_t max_n;               // answers per request (OpenAI n; more is refused), 0 = engine limit
    uint32_t max_grammar_bytes;   // grammar / JSON schema text of a request (larger is refused), 0 = unlimited
    uint32_t grammar_ms;          // grammar processing time per request, 0 = the engine's (--grammar-ms); the
                                  // lower of the two applies
    uint16_t weight;              // scheduler fair-share weight
    uint8_t  share_scope;         // qml_share_scope_t
    uint8_t  encrypt_at_rest;     // 1 = new sessions of the tenant get the encryption option (AEAD at rest)
    uint8_t  retrieval_enabled;   // RIG / archive search allowed
    uint8_t  reserved[3];
    uint8_t  kek_id[16];          // key agent handle of the tenant KEK
    char     tenant_id[QML_TENANT_ID_MAX];
    char     adapter_id[QML_ADAPTER_ID_MAX]; // tenant LoRA adapter, "" = base model
} qml_tenant_policy_t;

//------------------------------------------------------------
//Type : qml_session_key_t
//wrapped session DEK as stored (row of qml_session_key)
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;                        // qml_identity_t.hash
    int64_t  key_version;                       // freshness counter
    int64_t  created_at;
    int64_t  revoked_at;                        // 0 = live
    uint8_t  kek_id[16];
    uint8_t  wrapped_dek[QML_WRAPPED_DEK_BYTES];
} qml_session_key_t;

//------------------------------------------------------------
//Type : qml_audit_rec_t
//one audit event. hash = SHA-256(prev_hash | all other fields);
//a broken chain shows tampering or truncation.
//------------------------------------------------------------
typedef struct
{
    int64_t  seq;
    int64_t  timestamp;          // unix epoch microseconds
    uint64_t owner_hash;         // affected identity
    uint64_t actor_hash;         // principal (hash of tenant::user)
    uint8_t  event;              // qml_audit_event_t
    uint8_t  result;             // 0 = ok, 1 = failed
    uint8_t  reserved[6];
    uint8_t  prev_hash[32];
    uint8_t  hash[32];
} qml_audit_rec_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_session_key_t) == 108, "qml_session_key_t layout");
QML_STATIC_ASSERT(sizeof(qml_audit_rec_t)   == 104, "qml_audit_rec_t layout");

// Policies are rows of the store (tenant_get / tenant_put ops, qml_store.h); the engine reads
// them per request. Authorization is qml_engine_authorize (qml_engine.h); a shared system prefix
// follows the owner tenant's share_scope (engine identity <tenant|_global>::_prefix::<hash>).

QML_EXTERN_C_END

#endif // QML_TENANT_H
