// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_identity.h
//
// Multi-tenant identity key. Every stored object (session row, token log,
// archive, KV blob, audit event) is keyed by identity, never by content
// hash (identity-keyed lookup). qml-router used
// user::session; this engine adds the tenant level in front and an
// optional agent level (multi-agent sessions):
//
//     tenant::user::agent::session      (agent "" -> tenant::user::session)
//
// Identity sits above the KV: same content in another session is another
// state, and a session restores from its own persistent state after
// eviction or restart.
// The textual key is the SQLite key; the 64-bit hash is the in-memory and
// LMDB-prefix key. The requester is a separate principal, checked against
// the identity owner before any restore/export (tenant/ module).

#ifndef QML_IDENTITY_H
#define QML_IDENTITY_H

#include "qml_types.h"

QML_EXTERN_C_BEGIN

#define QML_TENANT_ID_MAX  64
#define QML_USER_ID_MAX    128
#define QML_AGENT_ID_MAX   64
#define QML_SESSION_ID_MAX 256
#define QML_IDENTITY_SEP   "::"

//------------------------------------------------------------
//Type : qml_principal_role_t
//------------------------------------------------------------
typedef enum
{
    QML_PRINCIPAL_USER    = 0, // may touch only its own identities
    QML_PRINCIPAL_TENANT  = 1, // tenant administrator: any user in the tenant
    QML_PRINCIPAL_SERVICE = 2, // internal process (persister, control plane)
    QML_PRINCIPAL_ROOT    = 3, // operator: cross-tenant maintenance only
} qml_principal_role_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_identity_t
//owner identity of one session. all strings NUL-terminated.
//------------------------------------------------------------
typedef struct
{
    uint64_t hash;                           // qml_identity_hash() of the three fields
    char     tenant_id[QML_TENANT_ID_MAX];
    char     user_id[QML_USER_ID_MAX];
    char     agent_id[QML_AGENT_ID_MAX];     // "" = no agent level
    char     session_id[QML_SESSION_ID_MAX];
} qml_identity_t;

//------------------------------------------------------------
//Type : qml_principal_t
//who is making the request (authenticated by server/ before it gets here)
//------------------------------------------------------------
typedef struct
{
    uint64_t auth_time;                      // unix epoch seconds of authentication
    uint8_t  role;                           // qml_principal_role_t
    uint8_t  reserved[7];
    char     tenant_id[QML_TENANT_ID_MAX];
    char     user_id[QML_USER_ID_MAX];
    char     agent_id[QML_AGENT_ID_MAX];     // requesting agent, "" = the user itself
} qml_principal_t;

QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_identity_t)  == 520, "qml_identity_t layout");
QML_STATIC_ASSERT(sizeof(qml_principal_t) == 272, "qml_principal_t layout");

//------------------------------------------------------------
//Func : qml_identity_set
//fills id from its parts and computes id->hash
//  in: id (out) — identity to fill
//  in: tenant_id, user_id, agent_id, session_id — NUL-terminated parts
//      (no "::" inside; agent_id may be NULL or "")
// out: QML_OK, QML_ERR_INVALID_ARG on empty / too long / separator inside
//------------------------------------------------------------
QML_API qml_status_t qml_identity_set(qml_identity_t * id,
                                      const char * tenant_id,
                                      const char * user_id,
                                      const char * agent_id,
                                      const char * session_id);

//------------------------------------------------------------
//Func : qml_identity_parse
//parses "tenant::user::agent::session", "tenant::user::session",
//or legacy qml-router "user::session" (tenant = default_tenant)
//  in: id (out) — identity to fill
//  in: key — textual key
//  in: default_tenant — tenant used for the legacy two-part form
// out: QML_OK or QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_identity_parse(qml_identity_t * id, const char * key,
                                        const char * default_tenant);

//------------------------------------------------------------
//Func : qml_identity_format
//writes the textual key (agent part omitted when empty)
//  in: id — identity
//  in: buf (out), buf_size — destination
// out: characters written (excluding NUL), or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
QML_API int qml_identity_format(const qml_identity_t * id, char * buf, size_t buf_size);

//------------------------------------------------------------
//Func : qml_identity_hash
//64-bit FNV-1a over the textual key
//  in: id — identity (hash field ignored)
// out: hash value
//------------------------------------------------------------
QML_API uint64_t qml_identity_hash(const qml_identity_t * id);

//------------------------------------------------------------
//Func : qml_identity_scope_hash
//the owner of a user's memory across sessions (RIG): 64-bit FNV-1a over
//"tenant::user::agent" (the session part left out)
//  in: id — identity
// out: hash
//------------------------------------------------------------
QML_API uint64_t qml_identity_scope_hash(const qml_identity_t * id);

QML_EXTERN_C_END

#endif // QML_IDENTITY_H
