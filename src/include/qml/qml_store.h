// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_store.h
//
// Store interface (hybrid embedded store: SQLite + LMDB),
// extended to PostgreSQL. The engine runs as one process (session, state,
// I-SKV and store live inside it; a router in front only routes). Only
// the store backend changes with the deployment:
//
//   profile        meta backend               blob backend (segment payload)
//   LOCAL (default) SQLite file               LMDB directory
//   PG_IPC         PostgreSQL, unix socket    LMDB directory (local)
//   PG_TCP         PostgreSQL, TCP (+TLS)     PostgreSQL chunk table (remote)
//
//   meta : sessions, token log (QTF rows), archive + full-text index,
//          I-SKV segment index, tenants, session keys, control commands,
//          audit chain
//   blob : I-SKV segment payloads (QKVF ranges) in 4 MiB chunks
//
// Upper modules (engine/runtime, persist/, retrieval/, interop/, the
// control thread) call only qml_store_t; store/qml_store_backend.h holds the
// per-backend tables that the facade combines.

#ifndef QML_STORE_H
#define QML_STORE_H

#include "qml_session.h"
#include "qml_tokenlog.h"
#include "qml_qsf.h"
#include "qml_control.h"

QML_EXTERN_C_BEGIN

struct qml_store;

//------------------------------------------------------------
//Type : qml_store_profile_t
//------------------------------------------------------------
typedef enum
{
    QML_STORE_LOCAL  = 0, // SQLite + LMDB (default)
    QML_STORE_PG_IPC = 1, // PostgreSQL over unix domain socket + LMDB
    QML_STORE_PG_TCP = 2, // PostgreSQL over TCP for meta and blob (remote store)
} qml_store_profile_t;

//------------------------------------------------------------
//Type : qml_meta_kind_t / qml_blob_kind_t
//explicit backend choice; QML_STORE_* profiles fill these
//------------------------------------------------------------
typedef enum
{
    QML_META_SQLITE   = 0,
    QML_META_POSTGRES = 1,
} qml_meta_kind_t;

typedef enum
{
    QML_BLOB_LMDB     = 0,
    QML_BLOB_POSTGRES = 1,
} qml_blob_kind_t;

//------------------------------------------------------------
//Type : qml_pg_transport_t
//------------------------------------------------------------
typedef enum
{
    QML_PG_IPC = 0, // host = socket directory (e.g. /var/run/postgresql)
    QML_PG_TCP = 1, // host = name or address, port
} qml_pg_transport_t;

//------------------------------------------------------------
//Type : qml_pg_sslmode_t (libpq sslmode, TCP only)
//------------------------------------------------------------
typedef enum
{
    QML_PG_SSL_DISABLE     = 0, // allowed only for IPC
    QML_PG_SSL_REQUIRE     = 1,
    QML_PG_SSL_VERIFY_CA   = 2,
    QML_PG_SSL_VERIFY_FULL = 3, // default for TCP
} qml_pg_sslmode_t;

#define QML_PG_HOST_MAX 256
#define QML_PG_NAME_MAX 64

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_sqlite_params_t
//------------------------------------------------------------
typedef struct
{
    int32_t busy_ms;               // busy timeout (qml-router: 30000)
    uint8_t wal;                   // 1 = WAL journal
    uint8_t sqlcipher;             // 1 = encrypt the whole DB
    uint8_t durable;               // durable token log: 1 = synchronous=FULL, a commit returns after the fsync
    uint8_t reserved[1];
    char    path[QML_PATH_MAX];
} qml_sqlite_params_t;

//------------------------------------------------------------
//Type : qml_pg_params_t
//password is never stored here: libpq reads PGPASSFILE / .pgpass, or a
//client certificate is used (TCP)
//------------------------------------------------------------
typedef struct
{
    int32_t  connect_timeout_ms;
    int32_t  statement_timeout_ms;
    uint16_t port;                    // TCP; 5432 default. IPC: socket file suffix
    uint16_t pool_size;               // connections (persister, fetch, control, request)
    uint8_t  transport;               // qml_pg_transport_t
    uint8_t  sslmode;                 // qml_pg_sslmode_t
    uint8_t  use_rls;                 // 1 = row-level security per tenant
    uint8_t  reserved[9];             // size multiple of 8 (nested in qml_store_params_t)
    char     host[QML_PG_HOST_MAX];   // socket directory (IPC) or host name (TCP)
    char     dbname[QML_PG_NAME_MAX];
    char     user[QML_PG_NAME_MAX];
    char     schema[QML_PG_NAME_MAX]; // search_path, "" = public
    char     sslrootcert[QML_PATH_MAX];
    char     sslcert[QML_PATH_MAX];
    char     sslkey[QML_PATH_MAX];
} qml_pg_params_t;

//------------------------------------------------------------
//Type : qml_lmdb_params_t
//------------------------------------------------------------
typedef struct
{
    uint64_t map_bytes;            // upper bound of one session's LMDB file (its map grows by doubling
                                   // from 64 MiB up to this); the store-wide limit is blob_budget_bytes
    uint32_t max_open;             // session environments kept open at once (0 -> 256), LRU closed
    uint32_t reserved;
    char     path[QML_PATH_MAX];   // directory: one "<owner_hash 16 hex>.mdb" (+ "-lock") per session
} qml_lmdb_params_t;

//------------------------------------------------------------
//Type : qml_store_params_t
//------------------------------------------------------------
typedef struct
{
    uint64_t            blob_budget_bytes; // L3 eviction budget, 0 = unlimited
    uint64_t            node_id;           // this engine process' node (hash of host name)
    int32_t             lease_ms;          // session lock lease (default 30,000)
    int32_t             sweep_grace_ms;    // sweep grace: WRITING segments younger than this are never swept (0 -> default 600,000)
    uint8_t             profile;           // qml_store_profile_t
    uint8_t             meta_kind;         // qml_meta_kind_t (set from profile when 0xFF)
    uint8_t             blob_kind;         // qml_blob_kind_t (set from profile when 0xFF)
    uint8_t             group_commit;      // 1 = writes that arrive while a commit runs share the next
                                           //     transaction (one fsync); each keeps its own result
    uint8_t             prune_stale;       // 1 = a session's superseded (STALE) segments go when it writes a CHECKPOINT,
                                           //     cuts (TAWT), rewinds or forgets, not at the next sweep (default 1)
    uint8_t             reserved[3];
    qml_sqlite_params_t sqlite;
    qml_pg_params_t     pg;
    qml_lmdb_params_t   lmdb;
} qml_store_params_t;

//------------------------------------------------------------
//Type : qml_request_row_t
//one row of qml_request without its texts (a question by SQL, QML_CMD_CHAT)
//------------------------------------------------------------
typedef struct
{
    int64_t  cmd_id;
    char     tenant_id[QML_TENANT_ID_MAX];
    char     user_id[QML_USER_ID_MAX];
    char     session_id[QML_SESSION_ID_MAX];   // "" = a new session; the answer names it
    int32_t  max_tokens;
    float    temperature;
    uint8_t  think;                            // qml_request_t think
    uint8_t  rig_off;                          // qml_request_t rig_off
    int32_t  result;                           // qml_status_t
    uint32_t n_prompt, n_generated, n_restored, n_archived, n_injected;
    uint8_t  stream;                           // 1 = the asker reads the answer while it is written (qml_request_part)
} qml_request_row_t;

//------------------------------------------------------------
//Type : qml_rig_row_t
//one indexed turn pair of a user's RIG: which session and turn it came from
//------------------------------------------------------------
typedef struct
{
    int64_t  mem_id;
    uint64_t owner_hash;   // session the pair belongs to
    int64_t  created_us;   // wall clock (unix microseconds) of the turn
    int64_t  turn_no;      // int64 (uint16 + reserved[3] before, same size)
} qml_rig_row_t;

//------------------------------------------------------------
//Type : qml_archive_hit_t
//one archive search result (retrieval/)
//------------------------------------------------------------
typedef struct
{
    double   score;        // normalized: higher = better (SQLite bm25 is negated,
                           // PostgreSQL ts_rank_cd used as is)
    int64_t  arch_seq;     // first archived position of the turn
    uint32_t n_tokens;
    uint8_t  source;       // 0 = lexical, 1 = vector
    uint8_t  reserved[3];
    int64_t  turn_no;      // int64 (uint16 before)
} qml_archive_hit_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_store_stats_t
//------------------------------------------------------------
QML_PACK_BEGIN
typedef struct
{
    uint64_t blob_bytes;          // READY payload bytes (meta view)
    uint64_t blob_written;        // bytes written to the blob backend by this process
    uint64_t blob_skipped;        // bytes not rewritten because unchanged
    uint32_t sessions;
    uint32_t segments_ready;
    uint32_t segments_writing;
    uint32_t segments_stale;
    uint32_t evicted_segments;    // removed to fit the budget or a full blob store (this process)
    uint32_t log_only_fallbacks;  // sessions that fell back to token-log-only
    uint64_t mac_verified;        // segment reads checked by the session MAC (this process)
    uint64_t mac_absent;          // segment reads of sessions without the encryption option that had no MAC (written
                                  // before MACs or without a keyring: CRC only)
    uint32_t anchor_state;        // state anchor: 0 off, 1 on, 2 the anchor file failed its check
                                  // (renamed .bad, a new one started), 3 no anchor file for a store that has sessions
    uint32_t anchor_audit_back;   // 1 = the audit chain ends before / differs from the anchored link (rolled back / cut)
    uint32_t anchor_rolled_back;  // sessions found older than the anchor when it was opened (resurrected ones included)
    uint32_t anchor_missing;      // anchored live sessions the store no longer has
    uint64_t anchor_refused;      // session locks refused because the session is older than its anchor
    uint64_t compacted_bytes;     // blob file bytes given back by compaction after sweeps (this process)
    uint64_t pruned_segments;     // superseded segments removed by their session's own writes (prune_stale, this process)
} qml_store_stats_t;
QML_PACK_END

//------------------------------------------------------------
//Type : qml_seg_sink_fn
//receives a segment payload piece by piece, in order (streaming restore)
//  in: user — caller state; data, bytes — piece (valid during the call); offset — of the piece in the payload
// out: QML_OK to continue, an error to stop the read
//------------------------------------------------------------
typedef qml_status_t (*qml_seg_sink_fn)(void * user, const void * data, uint64_t bytes, uint64_t offset);

//------------------------------------------------------------
//Type : qml_seg_sink_crc_fn
//as qml_seg_sink_fn, and the sink advances the payload CRC-32C over the piece while it copies it (one pass over the
//bytes instead of two); the store compares the result at the end
//  in: user; data, bytes; offset — as qml_seg_sink_fn
//  in: crc (in/out) — running CRC-32C state (qml_cpu ops: inverted, no final inversion), advanced over the piece
// out: QML_OK to continue, an error to stop the read
//------------------------------------------------------------
typedef qml_status_t (*qml_seg_sink_crc_fn)(void * user, const void * data, uint64_t bytes, uint64_t offset, uint32_t * crc);

//------------------------------------------------------------
//Type : qml_forget_text_fn
//text of one archived turn for the archive search index (log_forget re-indexes the turns that shared a search
//row with a forgotten one; the store has no tokenizer)
//  in: user — caller state; rows, n — the turn's archived rows in order
//  in: out (out) — malloc'd UTF-8 text (store frees), NULL = not indexed
// out: QML_OK, or an error that aborts the forget
//------------------------------------------------------------
typedef qml_status_t (*qml_forget_text_fn)(void * user, const qml_token_rec_t * rows, size_t n, char ** out);

//------------------------------------------------------------
//Type : qml_store_ops_t
//facade operations used by every upper module. one implementation
//(store/qml_store.cpp) dispatches to the meta and blob backends.
//
//Lock epoch fencing: session_lock returns the lock epoch; every write of a
//session (row, token log, archive, segments) passes the epoch and fails
//with QML_ERR_BUSY once another process has taken the lock (epoch moved
//on). A paused or partitioned old owner therefore cannot overwrite the new
//owner's state.
//------------------------------------------------------------
typedef struct
{
    // session rows
    qml_status_t (*session_alloc)(struct qml_store * s, const char * tenant_id, const char * user_id,
                                  const char * agent_id, qml_identity_t * out);   // next session number, never reused
    qml_status_t (*session_get)(struct qml_store * s, const qml_identity_t * id, qml_session_meta_t * out);
    qml_status_t (*session_put)(struct qml_store * s, const qml_session_meta_t * meta, int64_t epoch);
    qml_status_t (*session_del)(struct qml_store * s, const qml_identity_t * id, int64_t epoch);
    qml_status_t (*session_lock)(struct qml_store * s, const qml_identity_t * id,
                                 uint64_t node_id, int32_t pid, int64_t * out_epoch);   // owner = (node, pid)
    qml_status_t (*session_renew)(struct qml_store * s, const qml_identity_t * id, int64_t epoch);
    qml_status_t (*session_unlock)(struct qml_store * s, const qml_identity_t * id, int64_t epoch);
    qml_status_t (*session_set_date)(struct qml_store * s, const qml_identity_t * id, int64_t epoch,
                                     int32_t fixed_day, int32_t last_day);   // date policy C state
    // token log and archive. log_append returns after the commit is durable (durable token log)
    qml_status_t (*log_append)(struct qml_store * s, const qml_identity_t * id, int64_t epoch,
                               const qml_token_rec_t * recs, size_t n);
    qml_status_t (*log_read)(struct qml_store * s, const qml_identity_t * id,
                             qml_token_rec_t ** out, size_t * out_n);            // malloc'd, caller frees
    qml_status_t (*log_trim_to_archive)(struct qml_store * s, const qml_identity_t * id, int64_t epoch,
                                        int32_t keep_from_pos, const char * turn_text_utf8);
    qml_status_t (*archive_search)(struct qml_store * s, const qml_identity_t * id,
                                   const char * query, int k,
                                   qml_archive_hit_t * out, int * out_n);
    // I-SKV segments (L3). payload = qml_qkvf_header_t + data, encoded, encrypted for sessions with the encryption option.
    // seg_put: WRITING row -> blob payload -> one meta transaction flips the
    // row READY and bumps the session version / chain fields in one transaction. A crash
    // between leaves an orphan payload for sweep, never a READY row without
    // payload. key.seg_id 0 = allocate (written back).
    qml_status_t (*seg_put)(struct qml_store * s, int64_t epoch, qml_iskv_segment_t * seg, const void * payload);
    qml_status_t (*seg_get)(struct qml_store * s, const qml_seg_key_t * key,
                            qml_iskv_segment_t * seg, void ** payload);          // payload malloc'd, CRC checked
    // streaming read for restore: no host copy of the whole payload; CRC checked at the end
    qml_status_t (*seg_read)(struct qml_store * s, const qml_seg_key_t * key, qml_iskv_segment_t * seg,
                             qml_seg_sink_fn sink, void * user);
    qml_status_t (*seg_chain)(struct qml_store * s, uint64_t owner_hash,
                              qml_iskv_chain_t * out);        // READY chain in order; free segs
    qml_status_t (*seg_mark_stale)(struct qml_store * s, uint64_t owner_hash, int64_t epoch,
                                   int32_t from_pos);         // TAWT / edit
    qml_status_t (*seg_del)(struct qml_store * s, const qml_seg_key_t * key, int64_t epoch);
    int64_t      (*sweep)(struct qml_store * s);              // SWEEP_BLOBS: payloads without a live row (sweep grace)
    // tenant / keys / audit
    qml_status_t (*tenant_get)(struct qml_store * s, const char * tenant_id, qml_tenant_policy_t * out);
    qml_status_t (*tenant_put)(struct qml_store * s, const qml_tenant_policy_t * policy);
    qml_status_t (*key_get)(struct qml_store * s, uint64_t owner_hash, qml_session_key_t * out);
    qml_status_t (*key_put)(struct qml_store * s, const qml_session_key_t * key);
    qml_status_t (*audit_append)(struct qml_store * s, qml_audit_rec_t * rec); // fills seq/prev_hash/hash
    qml_status_t (*audit_verify)(struct qml_store * s, int64_t * out_n);      // QML_ERR_INTEGRITY on a broken chain
    // control plane: any process posts, the engine claims; wake-up via inotify (SQLite) / LISTEN (PostgreSQL)
    qml_status_t (*control_post)(struct qml_store * s, qml_control_cmd_t * cmd);       // fills cmd_id
    qml_status_t (*control_claim)(struct qml_store * s, int32_t pid, qml_control_cmd_t * out);  // QML_EMPTY = none
    qml_status_t (*control_finish)(struct qml_store * s, int64_t cmd_id, int32_t result);
    qml_status_t (*wait_control)(struct qml_store * s, int32_t timeout_ms);  // QML_OK woken, QML_TIMEOUT
    void         (*stats)(struct qml_store * s, qml_store_stats_t * out);
    // RIG index. Scope = qml_identity_scope_hash (tenant::user::agent): a user's turn pairs
    // across sessions. text = what is shown when recalled, lex = lexical form for FTS5 BM25
    // (rig/qml_rig.h), vec = embedding (dim floats, may be NULL / 0)
    qml_status_t (*rig_put)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, int64_t turn_no,
                               int64_t created_us, const char * text, const char * lex, const float * vec,
                               uint32_t dim);                                   // fenced like every session write
    qml_status_t (*rig_scan)(struct qml_store * s, uint64_t scope_hash, uint32_t dim, int64_t after_id,
                                qml_rig_row_t ** rows, float ** vecs, size_t * out_n);   // rows past after_id; malloc'd
    qml_status_t (*rig_count)(struct qml_store * s, uint64_t scope_hash, uint32_t dim, int64_t * out_n);
    qml_status_t (*rig_lex)(struct qml_store * s, uint64_t scope_hash, const char * fts_query, int k,
                               int64_t * out_ids, int * out_n);                 // best BM25 first
    qml_status_t (*rig_text)(struct qml_store * s, int64_t mem_id, char ** out);   // malloc'd
    // prefix caching of standard clients: conv_key = hash of the messages the session holds now
    // (qml_conv_hash); one row per session, replaced on every put, deleted with the session
    qml_status_t (*conv_put)(struct qml_store * s, const qml_identity_t * id, int64_t epoch,
                             uint64_t conv_key);                                // fenced
    qml_status_t (*conv_find)(struct qml_store * s, uint64_t scope_hash, uint64_t conv_key,
                              char session_id[QML_SESSION_ID_MAX]);             // QML_ERR_NOT_FOUND
    // encryption option: a new DEK for the session (wrapped by the keyring's KEK, row of
    // qml_session_key) and qml_session.encrypted = 1. From then on its segments are stored as
    // AES-256-GCM chunks; deleting the session deletes the wrapped DEK (crypto-erasure).
    qml_status_t (*session_encrypt)(struct qml_store * s, const qml_identity_t * id);   // QML_ERR_UNSUPPORTED: no keyring
    qml_status_t (*control_get)(struct qml_store * s, int64_t cmd_id, qml_control_cmd_t * out);  // status, result, type, target
    // a session row with a chosen identity (engine-owned sessions such as shared prefixes); no-op when present
    qml_status_t (*session_ensure)(struct qml_store * s, const qml_identity_t * id);
    // archive rows (TAWT) in order, pos = archive sequence (malloc'd); decrypted for encrypted sessions
    qml_status_t (*archive_read)(struct qml_store * s, const qml_identity_t * id, qml_token_rec_t ** out, size_t * out_n);
    // archive rows appended (import); pos of the first must continue the archive; fenced
    qml_status_t (*archive_append)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, const qml_token_rec_t * recs,
                                   size_t n);
    // session DEK of a session with the encryption option (QSF export); encrypted (out) = 0 for others
    qml_status_t (*session_dek)(struct qml_store * s, uint64_t owner_hash, uint8_t dek[32], int * encrypted);
    // a stored key row unwrapped by the store's keyring (QSF import of an encrypted export)
    qml_status_t (*key_unwrap)(struct qml_store * s, const qml_session_key_t * key, uint8_t dek[32]);
    // sessions of one user (any agent), most recently updated first, those updated before
    // before_updated (unix seconds, 0 = no bound): what a chat app lists. out: malloc'd array
    qml_status_t (*session_list)(struct qml_store * s, const char * tenant_id, const char * user_id, int64_t before_updated,
                                 uint32_t limit, qml_session_meta_t ** out, size_t * n);
    // chat title of a session (QML API); first_only = 1: only when it has none (the first turn's text)
    qml_status_t (*session_title)(struct qml_store * s, uint64_t owner_hash, const char * title, int first_only);
    // per-tenant JSON document by kind ("tools": tool policy). get: *out malloc'd NUL-terminated text
    // (free()), QML_ERR_NOT_FOUND when none; put: body NULL / "" removes it
    qml_status_t (*tenant_doc_get)(struct qml_store * s, const char * tenant_id, const char * kind, char ** out);
    qml_status_t (*tenant_doc_put)(struct qml_store * s, const char * tenant_id, const char * kind, const char * body);
    // a tenant's stored sessions and READY segment payload bytes (tenant policy max_sessions / max_store_bytes)
    qml_status_t (*tenant_usage)(struct qml_store * s, const char * tenant_id, uint64_t * sessions, uint64_t * bytes);
    // one RIG row (conversation search): the session, turn, time and text (malloc'd)
    qml_status_t (*rig_row)(struct qml_store * s, int64_t mem_id, uint64_t * owner_hash, int64_t * turn_no, int64_t * created_us,
                               char ** text);
    // the log back to its first from_pos rows (a model template renders an earlier turn otherwise than it was
    // generated): later rows removed, version + 1, segments reaching from_pos STALE, the prefix-caching hash
    // dropped; encrypted sessions re-sealed; fenced
    qml_status_t (*log_rewind)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, int32_t from_pos);
    // seg_read with a sink that advances the payload CRC while it copies (restore: the bytes are read once, the copy
    // can run on several threads); encrypted segments go through seg_read's decryption (the sink's CRC is not used)
    qml_status_t (*seg_read_crc)(struct qml_store * s, const qml_seg_key_t * key, qml_iskv_segment_t * seg,
                                 qml_seg_sink_crc_fn sink, void * user);
    // forget request: the turns' rows leave the log (later rows renumbered) and the archive, the
    // archive search rows that held them are rebuilt from the other turns (text_fn), the RIG rows of every
    // exchange (user turn up to the next user turn) that held one go, the prefix-caching hash goes, the title goes
    // with the first user turn; segments from *out_from_pos STALE: the first forgotten live row, or the system
    // prefix end when an archived turn is forgotten (the tail KV was computed over the archived middle). One fenced
    // transaction; encrypted sessions re-sealed. QML_ERR_INVALID_ARG: a system prefix turn; QML_ERR_NOT_FOUND:
    // a turn the session does not hold
    qml_status_t (*log_forget)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, const int64_t * turns,
                               size_t n, qml_forget_text_fn text_fn, void * user, int32_t * out_from_pos);
    // reading a long conversation by turns: kind 0 = token log, 1 = archive. turn_span: first and
    // last turn number (QML_ERR_NOT_FOUND: no rows); turn_rows: rows of turns [lo, hi] in order (malloc'd), read by
    // position ranges (turn numbers grow with the position). Encrypted sessions: read whole and filtered
    qml_status_t (*turn_span)(struct qml_store * s, const qml_identity_t * id, int kind, int64_t * first, int64_t * last);
    qml_status_t (*turn_rows)(struct qml_store * s, const qml_identity_t * id, int kind, int64_t lo, int64_t hi,
                              qml_token_rec_t ** out, size_t * out_n);
    // the nearest turn number below (dir < 0) or above (dir > 0) a turn: gaps (forgotten turns) passed in one call
    qml_status_t (*turn_near)(struct qml_store * s, const qml_identity_t * id, int kind, int64_t turn, int dir, int64_t * found);
    // the word search of one session: as rig_lex, the rows of owner_hash only (0 = the whole scope). The word index
    // is tagged by scope, so a scope-wide top-k can be filled by another session's rows before the caller drops them
    // (H200: 200 kept question rows of an older run took every place; the asking session got no row)
    qml_status_t (*rig_lex_in)(struct qml_store * s, uint64_t scope_hash, uint64_t owner_hash, const char * fts_query,
                               int k, int64_t * out_ids, int * out_n);
    // the tokenizer fingerprint of a session's token log (narrow update, fenced by the caller's epoch); a session
    // restored under another tokenizer is refused
    qml_status_t (*session_set_vocab)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, const uint8_t vocab_fp[32]);
    // RIG rows of one session whose created_us is within [from_us, to_us], oldest first, at most max (time range recall)
    qml_status_t (*rig_time_rows)(struct qml_store * s, uint64_t owner_hash, int64_t from_us, int64_t to_us, int max, int64_t * mem_ids,
                                  int64_t * turn_no, int64_t * created_us, int * n);
    // segment starts of one counter word (label) in one session, oldest first, at most max
    // (--rig-segments): a row each time the label took a new value; a segment runs to the label's next
    // row. values are malloc'd strings the caller frees
    qml_status_t (*rig_segments)(struct qml_store * s, uint64_t owner_hash, const char * label, int max, char ** values,
                                 int64_t * first_turn, int64_t * first_us, int * n);
    // a segment start: the row of turn_no names label = value; kept only when the label had another value (or none) at
    // that turn; fenced like rig_put
    qml_status_t (*rig_segment_put)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, const char * label,
                                    const char * value, int64_t turn_no, int64_t created_us);
    // images of a session's rows (qml_serve --vision), by turn and
    // first row, at most max: the k-th image of a turn is its k-th row here. attach_ids are malloc'd strings the caller frees
    qml_status_t (*images)(struct qml_store * s, uint64_t owner_hash, int max, int64_t * turn_no, int64_t * row0, uint32_t * n_rows,
                           uint32_t * nx, uint32_t * ny, char ** attach_ids, int * n);
    // an image of a turn: n_rows rows from row0 (counted from the turn's first row of the token log) hold its nx x ny encoder
    // rows of attachment attach_id; fenced like rig_put
    qml_status_t (*image_put)(struct qml_store * s, const qml_identity_t * id, int64_t epoch, int64_t turn_no, int64_t row0,
                              uint32_t n_rows, uint32_t nx, uint32_t ny, const char * attach_id);
    // the vector of a RIG row that was put without one (rig_put with vec NULL): set once, a row that
    // has a vector or is gone stays as it is. Not fenced: the vector follows from the row's text alone
    qml_status_t (*rig_vec_put)(struct qml_store * s, int64_t mem_id, const float * vec, uint32_t dim);
    // KEK rotation (POST /v1/qml/kek/rewrap): every live session DEK wrapped by an older KEK is
    // wrapped again by the current one (key_version and the DEK unchanged: no data is encrypted again). out_done: rows
    // rewrapped; out_failed: rows whose KEK is not available or that do not unwrap. QML_ERR_UNSUPPORTED without a keyring
    qml_status_t (*key_rewrap)(struct qml_store * s, uint64_t * out_done, uint64_t * out_failed);
    // a small secret kept in a document (the bearer key of an MCP connection): seal
    // encrypts plain under a key derived from the current KEK and purpose (AES-256-GCM), *out malloc'd text
    // "v1:<kek id>:<chunk>" in hex (free()); unseal gives the plain text back (NUL-terminated, malloc'd) for the same
    // purpose. QML_ERR_UNSUPPORTED without a keyring, QML_ERR_INTEGRITY for another purpose or an altered text
    qml_status_t (*seal)(struct qml_store * s, const char * purpose, const char * plain, char ** out);
    qml_status_t (*unseal)(struct qml_store * s, const char * purpose, const char * sealed, char ** out);
    // questions by SQL (QML_CMD_CHAT, rows of qml_request; used by server/qml_db_server). QML_ERR_UNSUPPORTED with a store
    // that has no such table.
    // claim: up to max PENDING questions become this process's; text[] malloc'd (free()); QML_EMPTY = none
    qml_status_t (*request_claim)(struct qml_store * s, int32_t pid, size_t max, qml_request_row_t * rows, char ** text, size_t * n);
    // put: n answers with their sessions and counts into their rows and the commands DONE / FAILED, one transaction
    qml_status_t (*request_put)(struct qml_store * s, const qml_request_row_t * const * rows, const char * const * reply, const char * const * error, size_t n);
    // wanted: QML_OK, QML_ERR_NOT_FOUND = the asker removed its row and waits no longer
    qml_status_t (*request_wanted)(struct qml_store * s, int64_t cmd_id);
    // recover: questions claimed by a process that is gone end as failed; first = 1: also those of this pid (at the start)
    qml_status_t (*request_recover)(struct qml_store * s, int32_t pid, int first);
    // parts: the next pieces of n running answers into qml_request_part, one transaction; a question whose row is gone gets none
    qml_status_t (*request_parts)(struct qml_store * s, const int64_t * cmd_id, const int64_t * seq, const char * const * text, size_t n);
    // wait: until a question may have come: QML_OK, QML_TIMEOUT. QML_ERR_UNSUPPORTED: the store has no such signal (SQLite: the
    // caller watches the files). One thread only
    qml_status_t (*request_wait)(struct qml_store * s, int32_t timeout_ms);
    // the texts of a scope's RIG rows past after_id by one query, in the order of their ids: *ids n row ids, *texts n
    // NUL-terminated strings one after another; both malloc'd (free()), NULL with n = 0
    qml_status_t (*rig_texts)(struct qml_store * s, uint64_t scope_hash, int64_t after_id, int64_t ** ids, char ** texts, size_t * out_n);
} qml_store_ops_t;

struct qml_meta_backend;
struct qml_blob_backend;

//------------------------------------------------------------
//Type : qml_store_t (not packed: handles)
//------------------------------------------------------------
typedef struct qml_store
{
    const qml_store_ops_t *   ops;
    struct qml_meta_backend * meta;   // SQLite or PostgreSQL
    struct qml_blob_backend * blob;   // LMDB or PostgreSQL
    qml_store_params_t        params;
    uint32_t                  evicted_segments;
    uint32_t                  log_only_fallbacks;
    void (*test_hook)(const char * point);   // fault injection in tests (NULL in production)
    uint64_t                  meta_commits;      // meta transactions committed (group commit: one per group)
    uint64_t                  meta_writes;       // write calls those transactions carried
    uint64_t                  compacted_bytes;   // blob file bytes given back by compaction (f_sweep)
    uint64_t                  pruned_segments;   // superseded segments removed by prune_stale
} qml_store_t;

//------------------------------------------------------------
//Func : qml_store_params_default
//fills LOCAL profile defaults (SQLite + LMDB under dir)
//  in: p (out) — parameters
//  in: dir — store directory
// out: none
//------------------------------------------------------------
QML_API void qml_store_params_default(qml_store_params_t * p, const char * dir);

//------------------------------------------------------------
//Func : qml_store_open
//opens the backends selected by p->profile (or meta_kind / blob_kind),
//creates or migrates the schema
//  in: p — parameters
//  in: out (out) — store handle
// out: QML_OK, QML_ERR_IO (connect / open failed), QML_ERR_UNSUPPORTED
//      (backend not built in), QML_ERR_INVALID_ARG (TCP without TLS)
//------------------------------------------------------------
QML_API qml_status_t qml_store_open(const qml_store_params_t * p, qml_store_t ** out);

//------------------------------------------------------------
//Func : qml_store_set_keyring
//the keyring (security/qml_keyring.h) that wraps / unwraps session DEKs; not owned. Without one,
//sessions with the encryption option can be neither created nor read.
//  in: s — store; k — keyring (NULL = none)
// out: none
//------------------------------------------------------------
QML_API void qml_store_set_keyring(qml_store_t * s, struct qml_keyring * k);

//------------------------------------------------------------
//Func : qml_store_set_anchor
//state anchor: the last state of every session (version, tokens, deleted) and the audit chain's last
//link, kept in a file outside the store's control and signed with a key derived from the KEK (call
//qml_store_set_keyring first). On open the store is compared with it; a session older than its anchor (an earlier
//copy of the store, a resurrected deleted session) cannot be locked (QML_ERR_INTEGRITY, audit QML_AUDIT_ROLLBACK).
//The file is rewritten once a second when something changed and at close. Put it on another volume or under other
//permissions than the store: only a rollback of both together passes.
//  in: s — store; path — anchor file (NULL / "" = off)
// out: QML_OK, QML_ERR_UNSUPPORTED (no keyring), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_store_set_anchor(qml_store_t * s, const char * path);

//------------------------------------------------------------
//Func : qml_store_close
//closes the backends and frees the handle
//  in: s — store (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_store_close(qml_store_t * s);

QML_EXTERN_C_END

#endif // QML_STORE_H
