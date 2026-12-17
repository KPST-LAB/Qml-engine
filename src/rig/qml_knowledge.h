// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_knowledge.h — reference data for retrieval
//
// Collections of records, in four layers (the earlier turns of a user, RIG, are not a collection):
//   SYSTEM  one tenant, or "*" = every tenant: rules, manuals. Every user of the tenant may refer to it.
//   TASK    one tenant, a work area the tenant defines (purchasing, HR, ...): documents and the
//           tacit knowledge of the people doing it. Its members may refer to it.
//   USER    one user's own reference data. Only that user refers to it.
//   AGENT   one agent of a tenant (an agent id principals act as): that agent's reference data. Requests
//           made as that agent refer to it, whoever the user is.
// A record is a text (chunked by the caller) with its source, a title, a bge-m3 vector (may be
// absent: BM25 only) and an FTS5 lexical form. A chat chooses which collections it uses (chat
// settings); every use checks the caller may refer to them, so a revoked member stops at once.
// One SQLite file (WAL), internal to one process; writes are serialized by the module.
//
// Permissions (principal roles of qml_identity.h):
//   manage (create / delete a collection, members):  ROOT; TENANT for its tenant's collections
//       (not "*"); the owner for a USER collection
//   write records:   manage, or a TASK member with write
//   refer (chat, search, read records):  SYSTEM: every principal of the tenant ("*": all);
//       TASK: members, TENANT of the tenant, ROOT; USER: the owner, TENANT of the tenant, ROOT;
//       AGENT: principals of the tenant acting as that agent, TENANT of the tenant, ROOT
// A chat's collections: the request's list, else the chat's setting, else the agent's default (qml_kn_agent_put,
// for a request made as an agent), else the user's default.

#ifndef QML_KNOWLEDGE_H
#define QML_KNOWLEDGE_H

#include "qml/qml_identity.h"
#include "qml/qml_types.h"

#include <stddef.h>
#include <stdint.h>

QML_EXTERN_C_BEGIN

#define QML_KN_ID_MAX      64      // collection id: [A-Za-z0-9_.-], 1..63 characters
#define QML_KN_NAME_MAX    128
#define QML_KN_DESC_MAX    512
#define QML_KN_SOURCE_MAX  256
#define QML_KN_KEY_MAX     (QML_TENANT_ID_MAX + QML_KN_ID_MAX + 2)   // "tenant/coll_id"

typedef enum
{
    QML_KN_SYSTEM = 0,
    QML_KN_TASK   = 1,
    QML_KN_USER   = 2,
    QML_KN_AGENT  = 3,      // an agent of a tenant (owner = agent id): its own reference data
} qml_kn_layer_t;

typedef struct qml_knowledge qml_knowledge_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_kn_coll_t — one collection as the caller sees it
//------------------------------------------------------------
typedef struct
{
    char     tenant_id[QML_TENANT_ID_MAX];   // "*" = every tenant (SYSTEM only)
    char     coll_id[QML_KN_ID_MAX];
    char     owner[QML_USER_ID_MAX];         // USER: the owner; AGENT: the agent id ("" otherwise)
    char     name[QML_KN_NAME_MAX];
    char     description[QML_KN_DESC_MAX];
    uint8_t  layer;                          // qml_kn_layer_t
    uint8_t  can_refer;                      // filled for the caller by get / list
    uint8_t  can_write;
    uint8_t  can_manage;
    uint32_t n_records;
    int64_t  created_us;
} qml_kn_coll_t;

//------------------------------------------------------------
//Type : qml_kn_rec_t — one record without its text
//------------------------------------------------------------
typedef struct
{
    int64_t  rec_id;
    int64_t  created_us;
    uint32_t chars;                          // UTF-8 characters of the text
    uint32_t dim;                            // vector dimension (0 = none)
    char     source[QML_KN_SOURCE_MAX];
    char     title[QML_KN_SOURCE_MAX];
} qml_kn_rec_t;

//------------------------------------------------------------
//Type : qml_kn_member_t
//------------------------------------------------------------
typedef struct
{
    char    user_id[QML_USER_ID_MAX];
    uint8_t can_write;
    uint8_t reserved[7];
} qml_kn_member_t;

//------------------------------------------------------------
//Type : qml_kn_params_t — what one turn gets
//------------------------------------------------------------
typedef struct
{
    uint32_t top_k;          // records injected (default 5)
    uint32_t lex_k;          // candidates of each rank before the fusion (default 30)
    uint32_t record_chars;   // characters shown per record (default 800)
    uint32_t max_chars;      // characters of the block (default 3000)
    // fields added later go here, after the fixed layout of the earlier ones
    // relevance: a record goes into the turn only when the question's embedding is this close to it (cosine), or a
    // question term matches it and the cosine is within 0.1 of this; none above it = no block (questions the
    // collections do not cover: greetings, live information, general knowledge). Default 0.55 for bge-m3
    // (relevant questions 0.60-0.78, unrelated 0.43-0.48); 0 = no gate. Without an embedding
    // model the question terms alone decide (BM25)
    float    min_cos;
    // automatic gate: questions unrelated to any collection (greetings, weather, coding, small talk; embedded by the
    // engine at start) are measured against each collection when its vectors are read, and so is how close its
    // records are to one another; the threshold sits between the two sides (qml_kn_select), following the embedding
    // model and the collection's wording without a setting; min_cos is used without probes
    const float * probes;     // n_probes x dim vectors (NULL = none)
    uint32_t      n_probes;
    float         probe_margin; // > 0: threshold = the probes' 75th percentile + this (fixed); 0 = measured (default)
    // a question about a collection as a whole ("인사관리 규칙을 찾아라", a typo, another word for its name) is close to
    // the collection's name and description rather than to one record: they are embedded with this (the engine's
    // embedder) and a question closer to them than the unrelated probes come (their highest + its spread above their
    // median) gets the collection's closest records, as a question naming it word for word does. NULL = names by words
    int         (*embed)(void * ctx, const char * text, float * out, uint32_t dim);   // 0 = done
    void *        embed_ctx;
} qml_kn_params_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_kn_open
//  in: path — SQLite file (created when missing); out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_open(const char * path, qml_knowledge_t ** out);

//------------------------------------------------------------
//Func : qml_kn_close
//  in: k — module (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_kn_close(qml_knowledge_t * k);

//------------------------------------------------------------
//Func : qml_kn_params_default
//  in: p (out)
// out: none
//------------------------------------------------------------
QML_API void qml_kn_params_default(qml_kn_params_t * p);

//------------------------------------------------------------
//Func : qml_kn_coll_create
//  in: k; who — caller; c — tenant_id ("" = the caller's), coll_id, layer, owner (USER: "" = the
//      caller), name, description
// out: QML_OK, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_BUSY (exists), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_coll_create(qml_knowledge_t * k, const qml_principal_t * who, const qml_kn_coll_t * c);

//------------------------------------------------------------
//Func : qml_kn_coll_get
//a collection by the caller's reference: "coll_id" (the caller's tenant first, then "*") or
//"tenant/coll_id"; it must be visible to the caller (refer or manage)
//  in: k; who; ref; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND (also when not visible), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_coll_get(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, qml_kn_coll_t * out);

//------------------------------------------------------------
//Func : qml_kn_coll_list
//collections the caller may refer to or manage
//  in: k; who; out (out) — malloc'd array; n (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_kn_coll_list(qml_knowledge_t * k, const qml_principal_t * who, qml_kn_coll_t ** out, size_t * n);

//------------------------------------------------------------
//Func : qml_kn_coll_delete
//the collection, its records (text, vectors, lexical rows) and members
//  in: k; who; ref
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_coll_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * ref);

//------------------------------------------------------------
//Func : qml_kn_member_put
//TASK collections: a member (replaced when present)
//  in: k; who; ref; user_id; can_write
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG (not TASK), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_member_put(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, const char * user_id,
                               int can_write);

//------------------------------------------------------------
//Func : qml_kn_member_delete
//  in: k; who; ref; user_id
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_member_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, const char * user_id);

//------------------------------------------------------------
//Func : qml_kn_member_list
//  in: k; who (manage); ref; out (out) — malloc'd; n (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_kn_member_list(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, qml_kn_member_t ** out,
                                size_t * n);

//------------------------------------------------------------
//Func : qml_kn_rec_add
//records in one transaction
//  in: k; who (write); ref; n; texts, sources, titles — n each (sources / titles may be NULL)
//  in: vecs — n x dim floats (L2 norm 1) or NULL; dim
//  in: out_ids (out) — n ids, may be NULL
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG (empty text), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_rec_add(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, size_t n,
                            const char * const * texts, const char * const * sources, const char * const * titles,
                            const float * vecs, uint32_t dim, int64_t * out_ids);

//------------------------------------------------------------
//Func : qml_kn_rec_list
//  in: k; who (refer or manage); ref; after_id; limit (<= 1000); out (out) — malloc'd; n (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_kn_rec_list(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, int64_t after_id,
                             uint32_t limit, qml_kn_rec_t ** out, size_t * n);

//------------------------------------------------------------
//Func : qml_kn_rec_get
//  in: k; who (refer or manage); ref; rec_id; meta (out, may be NULL); text (out) — malloc'd
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_rec_get(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, int64_t rec_id,
                            qml_kn_rec_t * meta, char ** text);

//------------------------------------------------------------
//Func : qml_kn_rec_delete
//one record (rec_id > 0) or every record of a source (rec_id 0, source given)
//  in: k; who (write); ref; rec_id; source; n_deleted (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_rec_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, int64_t rec_id,
                               const char * source, size_t * n_deleted);

//------------------------------------------------------------
//Func : qml_kn_settings_put
//collections a chat uses (chat_key "" = the caller's default for chats without their own),
//each one checked: the caller must be allowed to refer to it
//  in: k; who; chat_key; refs, n_refs; rig — 1 = RIG (earlier turns of the user) stays on
// out: QML_OK, QML_ERR_DENIED (a collection the caller may not refer to), QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_settings_put(qml_knowledge_t * k, const qml_principal_t * who, const char * chat_key,
                                 const char * const * refs, size_t n_refs, int rig);

//------------------------------------------------------------
//Func : qml_kn_settings_get
//  in: k; who; chat_key; keys (out) — malloc'd "tenant/coll_id" lines ("" when none); rig (out);
//  in: found (out) — 0 = no row for this chat (the default applies)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_settings_get(qml_knowledge_t * k, const qml_principal_t * who, const char * chat_key, char ** keys,
                                 int * rig, int * found);

//------------------------------------------------------------
//Func : qml_kn_agent_put
//the collections an agent's chats refer to when the chat has no setting of its own (before the user's default);
//set by the tenant's administrators (TENANT, ROOT); each collection checked as the agent would refer to it
//  in: k; who; agent — agent id of the caller's tenant; refs, n_refs; rig — 1 = RIG stays on
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_agent_put(qml_knowledge_t * k, const qml_principal_t * who, const char * agent, const char * const * refs,
                              size_t n_refs, int rig);

//------------------------------------------------------------
//Func : qml_kn_agent_get
//  in: k; who — any principal of the tenant; agent; keys (out) — malloc'd "tenant/coll_id" lines; rig (out);
//  in: found (out) — 0 = the agent has no default
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_agent_get(qml_knowledge_t * k, const qml_principal_t * who, const char * agent, char ** keys, int * rig,
                              int * found);

//------------------------------------------------------------
//Func : qml_kn_agent_delete
//  in: k; who — TENANT / ROOT; agent
// out: QML_OK, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_agent_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * agent);

//------------------------------------------------------------
//Func : qml_kn_resolve
//collections a request uses, as "tenant/coll_id" lines: the explicit list when given, otherwise
//the chat's settings, otherwise the caller's default; every one checked again (refer)
//  in: k; who; refs, n_refs — explicit list (NULL / 0 = none); chat_key — "" = none
//  in: keys (out) — malloc'd lines; rig (out) — 0 = the chat turned RIG off
// out: QML_OK, QML_ERR_DENIED (an explicit collection the caller may not refer to), QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_resolve(qml_knowledge_t * k, const qml_principal_t * who, const char * const * refs, size_t n_refs,
                            const char * chat_key, char ** keys, int * rig);

//------------------------------------------------------------
//Func : qml_kn_select
//the block injected in front of a turn: records of the given collections ranked by the cosine of
//the question vector (when given) and BM25 of its terms, fused by reciprocal rank (k = 60); the
//top_k that fit max_chars, each with its collection and source. Collections the caller may not
//refer to are skipped.
//  in: k; who; keys — "tenant/coll_id" lines; question; qvec, dim — question vector or NULL / 0
//  in: p — parameters; block (out) — malloc'd ("" when nothing fits); n_rows (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_kn_select(qml_knowledge_t * k, const qml_principal_t * who, const char * keys, const char * question,
                           const float * qvec, uint32_t dim, const qml_kn_params_t * p, char ** block, int * n_rows);

//------------------------------------------------------------
//Type : qml_kn_change_t — one change of the module (kn_log)
//------------------------------------------------------------
typedef struct
{
    int64_t seq;
    int64_t at_us;
    char    actor[QML_TENANT_ID_MAX + QML_USER_ID_MAX + 4];   // "tenant::user"
    char    action[48];                                       // "collection.create", "record.add", ...
    char    coll_key[QML_KN_KEY_MAX];                         // "tenant/coll_id"
    char    detail[512];
} qml_kn_change_t;

//------------------------------------------------------------
//Func : qml_kn_changes
//the module's change log after a sequence number: ROOT every tenant's, TENANT its own tenant's (collections of the
//tenant and changes its principals made); others are refused
//  in: k; who; coll_ref — one collection ("" = all the caller sees); after; limit; out (out) — malloc'd; n (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND (collection), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_kn_changes(qml_knowledge_t * k, const qml_principal_t * who, const char * coll_ref, int64_t after, uint32_t limit,
                            qml_kn_change_t ** out, size_t * n);

QML_EXTERN_C_END

#endif // QML_KNOWLEDGE_H
