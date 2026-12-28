// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/qml_store_backend.h
//
// Backend layer under the qml_store_t facade. Private to store/.
//
//                  qml_store_t  (facade, store/qml_store.cpp)
//                  |                          |
//      qml_meta_backend_t              qml_blob_backend_t
//      |              |                |               |
//   sqlite/        postgres/        lmdb/           postgres/
//   (LOCAL)        (IPC | TCP)      (LOCAL, PG_IPC) (PG_TCP)
//
// Each backend struct embeds its base FIRST (same idiom as
// qml_model_base_t). The facade owns transaction order across the two:
// blob write first, meta READY flip second.

#ifndef QML_STORE_BACKEND_H
#define QML_STORE_BACKEND_H

#include "qml/qml_store.h"
#include "qml/qml_control.h"

QML_EXTERN_C_BEGIN

struct qml_meta_backend;
struct qml_blob_backend;

//------------------------------------------------------------
//Type : qml_meta_ops_t
//relational part. the SQL text differs per dialect
//(store/sqlite/qml_sqlite_schema.h, store/postgres/qml_pg_schema.h);
//the semantics of every entry are identical. Entries that write run inside
//a transaction the facade opened (begin ... commit) after fence().
//------------------------------------------------------------
typedef struct
{
    qml_status_t (*open)(struct qml_meta_backend * m, const qml_store_params_t * p);
    void         (*close)(struct qml_meta_backend * m);
    qml_status_t (*migrate)(struct qml_meta_backend * m, int32_t * out_version);
    // transactions. IMMEDIATE (SQLite) / READ COMMITTED + row locks (PostgreSQL)
    qml_status_t (*begin)(struct qml_meta_backend * m);
    qml_status_t (*commit)(struct qml_meta_backend * m);
    void         (*rollback)(struct qml_meta_backend * m);
    // group commit: one write inside a shared transaction. action 0 = open a savepoint,
    // 1 = keep it (release), 2 = undo it (roll back to it, then release)
    qml_status_t (*savepoint)(struct qml_meta_backend * m, int action);
    // lock epoch fencing: inside the open transaction, the session row still carries this epoch
    // out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_NOT_FOUND
    qml_status_t (*fence)(struct qml_meta_backend * m, uint64_t owner_hash, int64_t epoch);
    qml_status_t (*session_alloc)(struct qml_meta_backend * m, const char * tenant_id, const char * user_id,
                                  const char * agent_id, qml_identity_t * out);
    qml_status_t (*session_get)(struct qml_meta_backend * m, const qml_identity_t * id, qml_session_meta_t * out);
    qml_status_t (*session_put)(struct qml_meta_backend * m, const qml_session_meta_t * meta);
    qml_status_t (*session_del)(struct qml_meta_backend * m, const qml_identity_t * id);   // rows of every table
    qml_status_t (*session_lock)(struct qml_meta_backend * m, const qml_identity_t * id, uint64_t node_id,
                                 int32_t pid, int32_t lease_ms, int64_t * out_epoch);
    qml_status_t (*session_renew)(struct qml_meta_backend * m, const qml_identity_t * id, int64_t epoch, int32_t lease_ms);
    qml_status_t (*session_unlock)(struct qml_meta_backend * m, const qml_identity_t * id, int64_t epoch);
    qml_status_t (*session_set_date)(struct qml_meta_backend * m, const qml_identity_t * id, int32_t fixed_day,
                                     int32_t last_day);
    qml_status_t (*log_append)(struct qml_meta_backend * m, const qml_identity_t * id,
                               const qml_token_rec_t * recs, size_t n);   // positions continue the log
    qml_status_t (*log_read)(struct qml_meta_backend * m, const qml_identity_t * id,
                             qml_token_rec_t ** out, size_t * out_n);
    qml_status_t (*log_trim_to_archive)(struct qml_meta_backend * m, const qml_identity_t * id,
                                        int32_t keep_from_pos, const char * turn_text_utf8);
    qml_status_t (*archive_search)(struct qml_meta_backend * m, const qml_identity_t * id,
                                   const char * query, int k, qml_archive_hit_t * out, int * out_n);
    qml_status_t (*seg_insert)(struct qml_meta_backend * m, qml_iskv_segment_t * seg,
                               const qml_kv_config_t * config);   // WRITING; seg_id 0 = allocate; config from the QKVF header
    qml_status_t (*seg_set_ready)(struct qml_meta_backend * m, const qml_iskv_segment_t * seg);  // READY + session fields
    qml_status_t (*seg_get)(struct qml_meta_backend * m, const qml_seg_key_t * key, qml_iskv_segment_t * out);
    qml_status_t (*seg_chain)(struct qml_meta_backend * m, uint64_t owner_hash, qml_iskv_chain_t * out);
    qml_status_t (*seg_mark_stale)(struct qml_meta_backend * m, uint64_t owner_hash, int32_t from_pos);
    qml_status_t (*seg_delete)(struct qml_meta_backend * m, const qml_seg_key_t * key);   // + session chain fields
    // keys whose payload must stay: READY rows and WRITING rows younger than grace_ms (sweep grace)
    qml_status_t (*seg_list_live)(struct qml_meta_backend * m, int32_t grace_ms, qml_seg_key_t ** out, size_t * out_n);
    // rows sweep removes with their payload: STALE, and WRITING older than grace_ms
    qml_status_t (*seg_list_dead)(struct qml_meta_backend * m, int32_t grace_ms, qml_seg_key_t ** out, size_t * out_n);
    // eviction order: READY segments of unlocked sessions, least recently used first
    qml_status_t (*seg_list_lru)(struct qml_meta_backend * m, size_t max_n, qml_iskv_segment_t ** out, size_t * out_n);
    qml_status_t (*tenant_get)(struct qml_meta_backend * m, const char * tenant_id, qml_tenant_policy_t * out);
    qml_status_t (*tenant_put)(struct qml_meta_backend * m, const qml_tenant_policy_t * policy);
    qml_status_t (*key_get)(struct qml_meta_backend * m, uint64_t owner_hash, qml_session_key_t * out);
    qml_status_t (*key_put)(struct qml_meta_backend * m, const qml_session_key_t * key);
    qml_status_t (*audit_append)(struct qml_meta_backend * m, qml_audit_rec_t * rec);
    qml_status_t (*audit_verify)(struct qml_meta_backend * m, int64_t * out_n);
    qml_status_t (*control_post)(struct qml_meta_backend * m, qml_control_cmd_t * cmd);
    qml_status_t (*control_claim)(struct qml_meta_backend * m, uint64_t node_id, int32_t pid,
                                  qml_control_cmd_t * out);              // QML_EMPTY = none pending
    qml_status_t (*control_finish)(struct qml_meta_backend * m, int64_t cmd_id, int32_t result);
    qml_status_t (*wait_control)(struct qml_meta_backend * m, int32_t timeout_ms);
    // tenant scope for row-level security (PostgreSQL SET qml.tenant); no-op on SQLite
    qml_status_t (*set_tenant)(struct qml_meta_backend * m, const char * tenant_id);
    void         (*stats)(struct qml_meta_backend * m, qml_store_stats_t * out);
    // RIG index (qml_store_ops_t.rig_*); rig_put runs inside the facade's transaction
    qml_status_t (*rig_put)(struct qml_meta_backend * m, uint64_t scope_hash, uint64_t owner_hash, int64_t turn_no,
                               int64_t created_us, const char * text, const char * lex, const float * vec, uint32_t dim);
    qml_status_t (*rig_scan)(struct qml_meta_backend * m, uint64_t scope_hash, uint32_t dim, int64_t after_id,
                                qml_rig_row_t ** rows, float ** vecs, size_t * out_n);
    qml_status_t (*rig_count)(struct qml_meta_backend * m, uint64_t scope_hash, uint32_t dim, int64_t * out_n);
    qml_status_t (*rig_lex)(struct qml_meta_backend * m, uint64_t scope_hash, const char * fts_query, int k,
                               int64_t * out_ids, int * out_n);
    qml_status_t (*rig_text)(struct qml_meta_backend * m, int64_t mem_id, char ** out);
    // prefix caching (qml_store_ops_t.conv_*); conv_put runs inside the facade's transaction
    qml_status_t (*conv_put)(struct qml_meta_backend * m, const qml_identity_t * id, uint64_t conv_key);
    qml_status_t (*conv_find)(struct qml_meta_backend * m, uint64_t scope_hash, uint64_t conv_key, char * session_id);
    qml_status_t (*session_set_encrypted)(struct qml_meta_backend * m, uint64_t owner_hash);    // in the facade's transaction
    // encrypted token log / archive (qml_token_block; the facade encrypts / decrypts the bodies).
    // block_append, block_replace_log run inside the facade's transaction.
    //   block_append: kind 0 = log (seq0 must continue the log; session tokens updated, prefix-caching
    //                 hash dropped like log_append), 1 = archive (seq0 must continue the archive)
    //   block_replace_log: the whole log becomes one block of n rows (TAWT); version + 1, segments
    //                 reaching past stale_from STALE
    qml_status_t (*block_append)(struct qml_meta_backend * m, const qml_identity_t * id, int kind, int64_t seq0, uint32_t n,
                                 const void * body, uint64_t bytes);
    qml_status_t (*block_list)(struct qml_meta_backend * m, uint64_t owner_hash, int kind,
                               qml_status_t (*fn)(void * user, int64_t seq0, uint32_t n, const void * body, uint64_t bytes),
                               void * user);
    qml_status_t (*block_replace_log)(struct qml_meta_backend * m, const qml_identity_t * id, uint32_t n, const void * body,
                                      uint64_t bytes, int32_t stale_from);
    qml_status_t (*control_get)(struct qml_meta_backend * m, int64_t cmd_id, qml_control_cmd_t * out);
    qml_status_t (*session_ensure)(struct qml_meta_backend * m, const qml_identity_t * id);
    qml_status_t (*archive_read)(struct qml_meta_backend * m, uint64_t owner_hash, qml_token_rec_t ** out, size_t * out_n);
    qml_status_t (*archive_append)(struct qml_meta_backend * m, uint64_t owner_hash, const qml_token_rec_t * recs, size_t n);
    qml_status_t (*session_list)(struct qml_meta_backend * m, const char * tenant_id, const char * user_id, int64_t before_updated,
                                 uint32_t limit, qml_session_meta_t ** out, size_t * n);   // malloc'd, newest first
    qml_status_t (*session_title)(struct qml_meta_backend * m, uint64_t owner_hash, const char * title, int first_only);
    qml_status_t (*tenant_doc_get)(struct qml_meta_backend * m, const char * tenant_id, const char * kind, char ** out);   // malloc'd
    qml_status_t (*tenant_doc_put)(struct qml_meta_backend * m, const char * tenant_id, const char * kind, const char * body);
    qml_status_t (*tenant_usage)(struct qml_meta_backend * m, const char * tenant_id, uint64_t * sessions, uint64_t * bytes);
    qml_status_t (*rig_row)(struct qml_meta_backend * m, int64_t mem_id, uint64_t * owner_hash, int64_t * turn_no,
                               int64_t * created_us, char ** text);              // text malloc'd
    // plaintext log back to its first from_pos rows (inside the facade's transaction): rows removed, counters,
    // version + 1, prefix-caching hash dropped, segments reaching from_pos STALE
    qml_status_t (*log_rewind)(struct qml_meta_backend * m, const qml_identity_t * id, int32_t from_pos);
    // forget (inside the facade's transaction, after the log was rewritten): archive rows of turns, their archive
    // search rows rebuilt per remaining turn (text_fn, NULL = not indexed), archive vectors, memory rows of
    // mem_turns with their search rows, the prefix-caching hash, the title when clear_title
    qml_status_t (*forget_turns)(struct qml_meta_backend * m, const qml_identity_t * id, const int64_t * turns, size_t n,
                                 const int64_t * mem_turns, size_t n_mem, int clear_title, qml_forget_text_fn text_fn,
                                 void * user);
    // encrypted archive blocks of a session removed (forget re-seals the archive; inside the facade's transaction)
    qml_status_t (*block_delete_archive)(struct qml_meta_backend * m, uint64_t owner_hash);
    // MAC record of a segment of a session without the encryption option: put inside the facade's
    // READY transaction; get: malloc'd, NULL when the segment has none (written before MACs, or no keyring)
    qml_status_t (*seg_mac_put)(struct qml_meta_backend * m, const qml_seg_key_t * key, const void * mac, size_t n);
    qml_status_t (*seg_mac_get)(struct qml_meta_backend * m, const qml_seg_key_t * key, uint8_t ** out, size_t * n);
    // one audit chain link: the last (at < 0) or the one at seq at (state anchor); QML_ERR_NOT_FOUND
    qml_status_t (*audit_head)(struct qml_meta_backend * m, int64_t at, int64_t * seq, uint8_t hash[32]);
    // reading a long conversation by turns: kind 0 = log, 1 = archive. turn_span: the first and last
    // turn numbers (QML_ERR_NOT_FOUND: no rows). turn_rows: the rows of turns [lo, hi] in order (malloc'd); turn numbers
    // grow with the position, so the range is found by position lookups (no index on turn_no)
    qml_status_t (*turn_span)(struct qml_meta_backend * m, uint64_t owner_hash, int kind, int64_t * first, int64_t * last);
    qml_status_t (*turn_rows)(struct qml_meta_backend * m, uint64_t owner_hash, int kind, int64_t lo, int64_t hi,
                              qml_token_rec_t ** out, size_t * out_n);
    // turn_near: the nearest turn number below (dir < 0) or above (dir > 0) a turn (QML_ERR_NOT_FOUND: none)
    qml_status_t (*turn_near)(struct qml_meta_backend * m, uint64_t owner_hash, int kind, int64_t turn, int dir, int64_t * found);
    // rig_lex of one session: rows of owner_hash only (0 = the whole scope), filtered before the limit
    qml_status_t (*rig_lex_in)(struct qml_meta_backend * m, uint64_t scope_hash, uint64_t owner_hash, const char * fts_query,
                               int k, int64_t * out_ids, int * out_n);
    // a session's tokenizer fingerprint (narrow update)
    qml_status_t (*session_set_vocab)(struct qml_meta_backend * m, const qml_identity_t * id, const uint8_t vocab_fp[32]);
    // RIG rows of one session by time (qml_store_ops_t.rig_time_rows)
    qml_status_t (*rig_time_rows)(struct qml_meta_backend * m, uint64_t owner_hash, int64_t from_us, int64_t to_us, int max,
                                  int64_t * mem_ids, int64_t * turn_no, int64_t * created_us, int * n);
    // segment starts of one session (qml_store_ops_t.rig_segments)
    qml_status_t (*rig_segments)(struct qml_meta_backend * m, uint64_t owner_hash, const char * label, int max, char ** values,
                                 int64_t * first_turn, int64_t * first_us, int * n);
    // a segment start (qml_store_ops_t.rig_segment_put; inside the facade's transaction)
    qml_status_t (*rig_segment_put)(struct qml_meta_backend * m, uint64_t owner_hash, const char * label, const char * value,
                                    int64_t turn_no, int64_t created_us);
    // images of one session (qml_store_ops_t.images)
    qml_status_t (*images)(struct qml_meta_backend * m, uint64_t owner_hash, int max, int64_t * turn_no, int64_t * row0, uint32_t * n_rows,
                           uint32_t * nx, uint32_t * ny, char ** attach_ids, int * n);
    // an image of a turn (qml_store_ops_t.image_put; inside the facade's transaction)
    qml_status_t (*image_put)(struct qml_meta_backend * m, uint64_t owner_hash, int64_t turn_no, int64_t row0, uint32_t n_rows, uint32_t nx,
                              uint32_t ny, const char * attach_id);
    // the vector of a RIG row put without one (qml_store_ops_t.rig_vec_put; inside the facade's transaction)
    qml_status_t (*rig_vec_put)(struct qml_meta_backend * m, int64_t mem_id, const float * vec, uint32_t dim);
    // sessions with a live wrapped DEK (qml_store_ops_t.key_rewrap); *out malloc'd
    qml_status_t (*key_owners)(struct qml_meta_backend * m, uint64_t ** out, size_t * out_n);
    // questions by SQL as in qml_store_ops_t, inside the caller's transaction; NULL: no such table
    qml_status_t (*request_claim)(struct qml_meta_backend * m, uint64_t node_id, int32_t pid, size_t max, qml_request_row_t * rows, char ** text, size_t * n);
    qml_status_t (*request_put)(struct qml_meta_backend * m, const qml_request_row_t * row, const char * reply, const char * error);
    qml_status_t (*request_pending)(struct qml_meta_backend * m, uint64_t node_id, int32_t pid);    // QML_OK, QML_EMPTY; no transaction
    qml_status_t (*request_wanted)(struct qml_meta_backend * m, int64_t cmd_id);
    qml_status_t (*request_recover)(struct qml_meta_backend * m, int32_t pid, int first);
    // commits from here on wait for the disk (on = 1) or not (0); between transactions only, NULL: nothing to choose
    qml_status_t (*sync_full)(struct qml_meta_backend * m, int on);
    // one piece of a running answer (qml_store_ops_t.request_parts), inside the caller's transaction; NULL: no such table
    qml_status_t (*request_part)(struct qml_meta_backend * m, int64_t cmd_id, int64_t seq, const char * text);
    // sleeps until a question may have come (qml_store_ops_t.request_wait); no transaction, NULL: it cannot
    qml_status_t (*request_wait)(struct qml_meta_backend * m, int32_t timeout_ms);
    // the texts of a scope's RIG rows past after_id (qml_store_ops_t.rig_texts)
    qml_status_t (*rig_texts)(struct qml_meta_backend * m, uint64_t scope_hash, int64_t after_id, int64_t ** ids, char ** texts, size_t * out_n);
} qml_meta_ops_t;

//------------------------------------------------------------
//Type : qml_blob_ops_t
//segment payload bytes. key = qml_seg_key_t; chunking (4 MiB) is
//inside the backend.
//------------------------------------------------------------
typedef struct
{
    qml_status_t (*open)(struct qml_blob_backend * b, const qml_store_params_t * p);
    void         (*close)(struct qml_blob_backend * b);
    qml_status_t (*put)(struct qml_blob_backend * b, const qml_seg_key_t * key,
                        const void * buf, uint64_t bytes);              // QML_ERR_QUOTA = store full
    qml_status_t (*get)(struct qml_blob_backend * b, const qml_seg_key_t * key,
                        void ** out_buf, uint64_t * out_bytes);         // malloc'd copy
    // streaming read: sink gets the payload in order (pointers valid only during the call);
    // the CRC is checked at the end (QML_ERR_INTEGRITY: the caller discards what it received)
    qml_status_t (*get_stream)(struct qml_blob_backend * b, const qml_seg_key_t * key, qml_seg_sink_fn sink, void * user);
    qml_status_t (*del)(struct qml_blob_backend * b, const qml_seg_key_t * key);
    int64_t      (*sweep)(struct qml_blob_backend * b, const qml_seg_key_t * live, size_t n_live);
    void         (*wa_counters)(struct qml_blob_backend * b, uint64_t * written, uint64_t * skipped);
    // every payload of one session at once (session delete, eviction of its whole chain)
    qml_status_t (*drop_owner)(struct qml_blob_backend * b, uint64_t owner_hash);
    // get_stream with the sink advancing the CRC as it copies (qml_seg_sink_crc_fn); compared at the end
    qml_status_t (*get_stream_crc)(struct qml_blob_backend * b, const qml_seg_key_t * key, qml_seg_sink_crc_fn sink, void * user);
    // after a sweep: session files mostly free space (deleted payloads; a file never shrinks by itself) rewritten
    // without it; returns the bytes given back (NULL: nothing to do for the backend)
    int64_t      (*compact)(struct qml_blob_backend * b);
} qml_blob_ops_t;

//------------------------------------------------------------
//Type : qml_meta_backend_t / qml_blob_backend_t (bases)
//------------------------------------------------------------
typedef struct qml_meta_backend
{
    const qml_meta_ops_t * ops;
    uint8_t                kind;   // qml_meta_kind_t
} qml_meta_backend_t;

typedef struct qml_blob_backend
{
    const qml_blob_ops_t * ops;
    uint8_t                kind;   // qml_blob_kind_t
} qml_blob_backend_t;

//------------------------------------------------------------
//Func : backend constructors (NULL / QML_ERR_UNSUPPORTED when not built in)
//------------------------------------------------------------

//------------------------------------------------------------
//Func : qml_sqlite_meta_create
//constructs the SQLite meta backend (open happens through ops->open)
//  in: out (out) — backend
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_sqlite_meta_create(qml_meta_backend_t ** out);

//------------------------------------------------------------
//Func : qml_pg_meta_create
//constructs the PostgreSQL meta backend
//  in: out (out) — backend
// out: QML_OK, QML_ERR_UNSUPPORTED (not built in)
//------------------------------------------------------------
QML_API qml_status_t qml_pg_meta_create(qml_meta_backend_t ** out);

//------------------------------------------------------------
//Func : qml_pg_meta_free
//frees a backend made by qml_pg_meta_create (after ops->close)
//  in: m — backend
// out: none
//------------------------------------------------------------
QML_API void qml_pg_meta_free(qml_meta_backend_t * m);

//------------------------------------------------------------
//Func : qml_lmdb_blob_create
//constructs the LMDB blob backend
//  in: out (out) — backend
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_lmdb_blob_create(qml_blob_backend_t ** out);

//------------------------------------------------------------
//Func : qml_pg_blob_create
//constructs the PostgreSQL blob backend
//  in: out (out) — backend
// out: QML_OK, QML_ERR_UNSUPPORTED (not built in)
//------------------------------------------------------------
qml_status_t qml_pg_blob_create(qml_blob_backend_t ** out);

QML_EXTERN_C_END

#endif // QML_STORE_BACKEND_H
