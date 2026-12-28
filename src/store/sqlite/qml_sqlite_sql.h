// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/sqlite/qml_sqlite_sql.h
//
// Statements of the SQLite meta backend (store/sqlite/qml_sqlite_store.cpp): connection
// pragmas, transactions and savepoints, schema migration steps, and every query and DML
// statement. The tables they read and write are in store/sqlite/qml_sqlite_schema.h.
// Text only, no logic: every macro is one string literal (adjacent literals and other macros
// of this file concatenated by the compiler), so the backend passes it straight to
// sqlite3_prepare_v2 / sqlite3_exec and its statement cache keys on the same text.
// Parameters are listed as ?N in binding order; uint64 hashes are bound as the signed
// 64-bit reinterpretation (see qml_sqlite_schema.h).
// Not here, because they are data bound to a parameter rather than SQL: the FTS5 MATCH
// expressions that fts_query / sq_rig_lex build from the user's words at run time.

#ifndef QML_SQLITE_SQL_H
#define QML_SQLITE_SQL_H

#include "store/sqlite/qml_sqlite_schema.h"

//------------------------------------------------------------
//Func : QML_SQL_STR
//string literal of a macro's value (QML_SQL_STR(QML_SCHEMA_VERSION) -> "6")
//------------------------------------------------------------
#define QML_SQL_STR_(x) #x
#define QML_SQL_STR(x)  QML_SQL_STR_(x)

//------------------------------------------------------------
//Func : QML_SQL_SCHEMA_VERSION_TEXT
//QML_SCHEMA_VERSION as text, for QML_SQL_SET_VERSION_COMMIT
//------------------------------------------------------------
#define QML_SQL_SCHEMA_VERSION_TEXT QML_SQL_STR(QML_SCHEMA_VERSION)

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_TAG_FMT
//snprintf format of the qml_archive_fts tag of a session ("o" + owner_hash as 16 hex digits)
//(sq_session_del, sq_log_trim_to_archive, fts_query); argument: unsigned long long owner_hash
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_TAG_FMT "o%016llx"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_TAG_MATCH_FMT
//snprintf format of the FTS5 term that limits an archive search to one session's tag (fts_query);
//argument: unsigned long long owner_hash
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_TAG_MATCH_FMT "tag:\"" QML_SQL_ARCHIVE_TAG_FMT "\""

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_TAG_FMT
//snprintf format of the qml_memory_fts tag of a RIG scope ("s" + scope_hash as 16 hex digits)
//(scope_tag); argument: unsigned long long scope_hash
//------------------------------------------------------------
#define QML_SQL_MEMORY_TAG_FMT "s%016llx"

//------------------------------------------------------------
//Func : QML_SQL_PRAGMA_JOURNAL_WAL
//journal mode when the store parameters ask for WAL (sq_open)
//------------------------------------------------------------
#define QML_SQL_PRAGMA_JOURNAL_WAL "PRAGMA journal_mode=WAL;"

//------------------------------------------------------------
//Func : QML_SQL_PRAGMA_JOURNAL_DELETE
//journal mode without WAL (sq_open)
//------------------------------------------------------------
#define QML_SQL_PRAGMA_JOURNAL_DELETE "PRAGMA journal_mode=DELETE;"

//------------------------------------------------------------
//Func : QML_SQL_PRAGMA_SYNC_FULL
//durable store: a COMMIT returns after the WAL fsync (sq_open)
//------------------------------------------------------------
#define QML_SQL_PRAGMA_SYNC_FULL "PRAGMA synchronous=FULL;"

//------------------------------------------------------------
//Func : QML_SQL_PRAGMA_SYNC_NORMAL
//store without the durable option (sq_open)
//------------------------------------------------------------
#define QML_SQL_PRAGMA_SYNC_NORMAL "PRAGMA synchronous=NORMAL;"

//------------------------------------------------------------
//Func : QML_SQL_PRAGMA_USER_VERSION
//schema version of the database file (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_PRAGMA_USER_VERSION "PRAGMA user_version;"

//------------------------------------------------------------
//Func : QML_SQL_BEGIN
//write transaction (sq_begin, sq_migrate)
//------------------------------------------------------------
#define QML_SQL_BEGIN "BEGIN IMMEDIATE;"

//------------------------------------------------------------
//Func : QML_SQL_COMMIT
//commit (sq_commit)
//------------------------------------------------------------
#define QML_SQL_COMMIT "COMMIT;"

//------------------------------------------------------------
//Func : QML_SQL_ROLLBACK
//roll back the open transaction (sq_rollback, sq_migrate)
//------------------------------------------------------------
#define QML_SQL_ROLLBACK "ROLLBACK;"

//------------------------------------------------------------
//Func : QML_SQL_SET_VERSION_COMMIT
//records QML_SCHEMA_VERSION and commits the schema transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_SET_VERSION_COMMIT "PRAGMA user_version=" QML_SQL_SCHEMA_VERSION_TEXT "; COMMIT;"

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_1_TO_2
//schema 1 -> 2: date policy C columns of qml_session, in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_1_TO_2                                                      \
    QML_SQL_BEGIN                                                                   \
    "ALTER TABLE qml_session ADD COLUMN chat_fixed_day INTEGER NOT NULL DEFAULT 0;" \
    "ALTER TABLE qml_session ADD COLUMN chat_last_day INTEGER NOT NULL DEFAULT 0;"  \
    QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_TO_5
//schema 1..4 -> 5: encryption option columns renamed, in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_TO_5                                                \
    QML_SQL_BEGIN                                                           \
    "ALTER TABLE qml_session RENAME COLUMN sealed TO encrypted;"            \
    "ALTER TABLE qml_iskv_segment RENAME COLUMN sealed TO encrypted;"       \
    "ALTER TABLE qml_tenant RENAME COLUMN seal_at_rest TO encrypt_at_rest;" \
    QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_TO_9
//schema 4..8 -> 9: qml_conv.set_us, in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_TO_9                                                     \
    QML_SQL_BEGIN                                                                \
    "ALTER TABLE qml_conv ADD COLUMN set_us INTEGER NOT NULL DEFAULT 0;"         \
    QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_HAS_SEG_MAC
//one row when qml_iskv_segment already has the mac column (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_HAS_SEG_MAC "SELECT 1 FROM pragma_table_info('qml_iskv_segment') WHERE name = 'mac';"

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_TO_10
//schema 1..9 -> 10: qml_iskv_segment.mac, in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_TO_10                                                    \
    QML_SQL_BEGIN                                                                \
    "ALTER TABLE qml_iskv_segment ADD COLUMN mac BLOB;"                          \
    QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_HAS_TENANT_CAPS
//one row when qml_tenant already has the generation cap columns (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_HAS_TENANT_CAPS "SELECT 1 FROM pragma_table_info('qml_tenant') WHERE name = 'grammar_ms';"

//------------------------------------------------------------
//Func : QML_SQL_HAS_SESSION_VOCAB
//one row when qml_session already has vocab_fp (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_HAS_SESSION_VOCAB "SELECT 1 FROM pragma_table_info('qml_session') WHERE name = 'vocab_fp';"

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_TO_12
//schema 1..11 -> 12: qml_session.vocab_fp (NULL = not set yet), in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_TO_12 QML_SQL_BEGIN "ALTER TABLE qml_session ADD COLUMN vocab_fp BLOB;" QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_HAS_REQUEST_STREAM
//one row when qml_request already has the stream column (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_HAS_REQUEST_STREAM "SELECT 1 FROM pragma_table_info('qml_request') WHERE name = 'stream';"

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_TO_16
//schema 15 -> 16: qml_request.stream, in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_TO_16 QML_SQL_BEGIN "ALTER TABLE qml_request ADD COLUMN stream INTEGER NOT NULL DEFAULT 0;" QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_MIGRATE_TO_11
//schema 1..10 -> 11: qml_tenant generation caps (0 = no cap), in its own transaction (sq_migrate)
//------------------------------------------------------------
#define QML_SQL_MIGRATE_TO_11                                                         \
    QML_SQL_BEGIN                                                                     \
    "ALTER TABLE qml_tenant ADD COLUMN max_tokens INTEGER NOT NULL DEFAULT 0;"        \
    "ALTER TABLE qml_tenant ADD COLUMN max_n INTEGER NOT NULL DEFAULT 0;"             \
    "ALTER TABLE qml_tenant ADD COLUMN max_grammar_bytes INTEGER NOT NULL DEFAULT 0;" \
    "ALTER TABLE qml_tenant ADD COLUMN grammar_ms INTEGER NOT NULL DEFAULT 0;"        \
    QML_SQL_COMMIT

//------------------------------------------------------------
//Func : QML_SQL_SAVEPOINT
//opens the savepoint of one group-commit write (sq_savepoint action 0)
//------------------------------------------------------------
#define QML_SQL_SAVEPOINT "SAVEPOINT qml_w;"

//------------------------------------------------------------
//Func : QML_SQL_SAVEPOINT_RELEASE
//releases (keeps) the savepoint (sq_savepoint action 1, and after action 2)
//------------------------------------------------------------
#define QML_SQL_SAVEPOINT_RELEASE "RELEASE qml_w;"

//------------------------------------------------------------
//Func : QML_SQL_SAVEPOINT_ROLLBACK
//rolls back to the savepoint (sq_savepoint action 2)
//------------------------------------------------------------
#define QML_SQL_SAVEPOINT_ROLLBACK "ROLLBACK TO qml_w;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_FENCE
//lock epoch and lock state of a session (sq_fence); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_FENCE "SELECT lock_epoch, lock_state FROM qml_session WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_COUNTER_GET
//next session number of an owner (sq_session_alloc); ?1 tenant_id, ?2 user_id, ?3 agent_id
//------------------------------------------------------------
#define QML_SQL_COUNTER_GET "SELECT next_seq FROM qml_session_counter WHERE tenant_id = ? AND user_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_COUNTER_PUT
//stores the next session number (sq_session_alloc); ?1 tenant_id, ?2 user_id, ?3 agent_id, ?4 next_seq
//------------------------------------------------------------
#define QML_SQL_COUNTER_PUT                                                                         \
    "INSERT INTO qml_session_counter (tenant_id, user_id, agent_id, next_seq) VALUES (?, ?, ?, ?) " \
    "ON CONFLICT (tenant_id, user_id, agent_id) DO UPDATE SET next_seq = excluded.next_seq;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_INSERT
//new session row (sq_session_alloc); ?1 owner_hash, ?2 tenant_id, ?3 user_id, ?4 agent_id, ?5 session_id,
//?6 created_at, ?7 updated_at
//------------------------------------------------------------
#define QML_SQL_SESSION_INSERT                                                                                \
    "INSERT INTO qml_session (owner_hash, tenant_id, user_id, agent_id, session_id, created_at, updated_at) " \
    "VALUES (?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_COLS
//columns of a qml_session row in the order sq_session_get reads them (column 0 = tenant_id)
//------------------------------------------------------------
#define QML_SQL_SESSION_COLS                                                                                               \
    "tenant_id, user_id, agent_id, session_id, n_tokens, version, last_pos, last_token, seq_id, kv_tokens, kv_bytes, "     \
    "n_segments, last_seg_id, engine, state, owner_node, owner_pid, lock_state, lock_epoch, lease_until_ms, share_scope, " \
    "encrypted, template_id, created_at, updated_at, chat_fixed_day, chat_last_day, vocab_fp"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_GET
//session row, QML_SQL_SESSION_COLS then the title (sq_session_get); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_GET                                                                                        \
    "SELECT " QML_SQL_SESSION_COLS ", t.title FROM qml_session LEFT JOIN qml_session_title t "                     \
    "ON t.owner_hash = qml_session.owner_hash WHERE qml_session.owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_LIST
//sessions of one user, most recently updated first (sq_session_list): owner_hash, then
//QML_SQL_SESSION_COLS, then the title; ?1 tenant_id, ?2 user_id, ?3 updated_at bound (exclusive), ?4 limit
//------------------------------------------------------------
#define QML_SQL_SESSION_LIST                                                                                       \
    "SELECT qml_session.owner_hash, " QML_SQL_SESSION_COLS ", t.title FROM qml_session LEFT JOIN qml_session_title t "    \
    "ON t.owner_hash = qml_session.owner_hash WHERE tenant_id = ? AND user_id = ? AND updated_at < ? "                 \
    "ORDER BY updated_at DESC, qml_session.owner_hash LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_TITLE_SET
//sets a chat title (sq_session_title); ?1 owner_hash, ?2 title, ?3 unix seconds
//------------------------------------------------------------
#define QML_SQL_SESSION_TITLE_SET                                                                                  \
    "INSERT INTO qml_session_title (owner_hash, title, title_at) VALUES (?, ?, ?) "                                \
    "ON CONFLICT (owner_hash) DO UPDATE SET title = excluded.title, title_at = excluded.title_at;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_TITLE_FIRST
//sets a chat title unless the session has one (sq_session_title, the first turn's text); ?1 owner_hash,
//?2 title, ?3 unix seconds
//------------------------------------------------------------
#define QML_SQL_SESSION_TITLE_FIRST "INSERT OR IGNORE INTO qml_session_title (owner_hash, title, title_at) VALUES (?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_ROW
//one memory row (sq_rig_row); ?1 mem_id. Columns: owner_hash, turn_no, created_us, text
//------------------------------------------------------------
#define QML_SQL_MEMORY_ROW "SELECT owner_hash, turn_no, created_us, text FROM qml_memory WHERE mem_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_TENANT_USAGE
//a tenant's stored sessions and READY segment payload bytes (sq_tenant_usage); ?1 tenant_id (both)
//------------------------------------------------------------
#define QML_SQL_TENANT_USAGE                                                                                       \
    "SELECT (SELECT COUNT(*) FROM qml_session WHERE tenant_id = ?1), "                                             \
    "(SELECT COALESCE(SUM(g.payload_bytes), 0) FROM qml_iskv_segment g JOIN qml_session s "                       \
    "ON s.owner_hash = g.owner_hash WHERE s.tenant_id = ?1 AND g.state = 1);"

//------------------------------------------------------------
//Func : QML_SQL_TENANT_DOC_GET
//a tenant document (sq_tenant_doc_get); ?1 tenant_id, ?2 kind
//------------------------------------------------------------
#define QML_SQL_TENANT_DOC_GET "SELECT body FROM qml_tenant_doc WHERE tenant_id = ? AND kind = ?;"

//------------------------------------------------------------
//Func : QML_SQL_TENANT_DOC_PUT
//sets a tenant document (sq_tenant_doc_put); ?1 tenant_id, ?2 kind, ?3 body, ?4 unix seconds
//------------------------------------------------------------
#define QML_SQL_TENANT_DOC_PUT                                                                                         \
    "INSERT INTO qml_tenant_doc (tenant_id, kind, body, updated_at) VALUES (?, ?, ?, ?) "                             \
    "ON CONFLICT (tenant_id, kind) DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at;"

//------------------------------------------------------------
//Func : QML_SQL_TENANT_DOC_DEL
//drops a tenant document (sq_tenant_doc_put with no body); ?1 tenant_id, ?2 kind
//------------------------------------------------------------
#define QML_SQL_TENANT_DOC_DEL "DELETE FROM qml_tenant_doc WHERE tenant_id = ? AND kind = ?;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_BY_TIME
//RIG rows of one session by time, oldest first (mo_rig_time_rows); ?1 owner_hash, ?2 from created_us, ?3 to, ?4 limit
//------------------------------------------------------------
#define QML_SQL_MEMORY_BY_TIME                                                                                        \
    "SELECT mem_id, turn_no, created_us FROM qml_memory WHERE owner_hash = ?1 AND created_us >= ?2 AND created_us <= ?3 " \
    "ORDER BY created_us, mem_id LIMIT ?4;"

//------------------------------------------------------------
//Func : QML_SQL_RIG_SEGMENTS
//segment starts of one label in one session, oldest first (mo_rig_segments); ?1 owner_hash, ?2 label, ?3 limit
//------------------------------------------------------------
#define QML_SQL_RIG_SEGMENTS \
    "SELECT value, first_turn, first_us FROM qml_rig_segment WHERE owner_hash = ?1 AND label = ?2 ORDER BY first_turn LIMIT ?3;"

//------------------------------------------------------------
//Func : QML_SQL_RIG_SEGMENT_PUT
//a segment start, only when the label had another value (or none) at that turn (mo_rig_segment_put); ?1 owner_hash,
//?2 label, ?3 value, ?4 turn_no, ?5 created_us
//------------------------------------------------------------
#define QML_SQL_RIG_SEGMENT_PUT                                                                                         \
    "INSERT OR IGNORE INTO qml_rig_segment (owner_hash, label, value, first_turn, first_us) SELECT ?1, ?2, ?3, ?4, ?5 " \
    "WHERE COALESCE((SELECT value FROM qml_rig_segment WHERE owner_hash = ?1 AND label = ?2 AND first_turn <= ?4 "      \
    "ORDER BY first_turn DESC LIMIT 1), '') <> ?3;"

//------------------------------------------------------------
//Func : QML_SQL_IMAGES
//images of one session by turn and row (mo_images); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_IMAGES "SELECT turn_no, row0, n_rows, nx, ny, attach_id FROM qml_image WHERE owner_hash = ?1 ORDER BY turn_no, row0;"

//------------------------------------------------------------
//Func : QML_SQL_IMAGE_PUT
//an image of a turn (mo_image_put; the same turn and row again replaces it); ?1 owner_hash, ?2 turn_no, ?3 row0, ?4 n_rows,
//?5 nx, ?6 ny, ?7 attach_id
//------------------------------------------------------------
#define QML_SQL_IMAGE_PUT \
    "INSERT OR REPLACE INTO qml_image (owner_hash, turn_no, row0, n_rows, nx, ny, attach_id) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7);"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_IMAGE
//drops a session's images (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_IMAGE "DELETE FROM qml_image WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_IMAGE_DELETE
//drops the images of a forgotten turn (mo_forget_turns); ?1 owner_hash, ?2 turn_no
//------------------------------------------------------------
#define QML_SQL_FORGET_IMAGE_DELETE "DELETE FROM qml_image WHERE owner_hash = ? AND turn_no = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_RIG_SEGMENT
//drops a session's segment starts (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_RIG_SEGMENT "DELETE FROM qml_rig_segment WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_RIG_SEGMENT_DELETE
//drops the segment starts of a forgotten turn (mo_forget_turns); ?1 owner_hash, ?2 turn_no
//------------------------------------------------------------
#define QML_SQL_FORGET_RIG_SEGMENT_DELETE "DELETE FROM qml_rig_segment WHERE owner_hash = ? AND first_turn = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_TITLE
//drops a session's title (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_TITLE "DELETE FROM qml_session_title WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_PUT
//upserts a session row, lock columns untouched (sq_session_put); ?1..?21 owner_hash .. updated_at in column order
//------------------------------------------------------------
#define QML_SQL_SESSION_PUT                                                                                        \
    "INSERT INTO qml_session (owner_hash, tenant_id, user_id, agent_id, session_id, n_tokens, version, last_pos, " \
    "last_token, seq_id, kv_tokens, kv_bytes, n_segments, last_seg_id, engine, state, share_scope, encrypted, "    \
    "template_id, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "                     \
    "ON CONFLICT (owner_hash) DO UPDATE SET n_tokens = excluded.n_tokens, version = excluded.version, "            \
    "last_pos = excluded.last_pos, last_token = excluded.last_token, seq_id = excluded.seq_id, "                   \
    "kv_tokens = excluded.kv_tokens, kv_bytes = excluded.kv_bytes, n_segments = excluded.n_segments, "             \
    "last_seg_id = excluded.last_seg_id, engine = excluded.engine, state = excluded.state, "                       \
    "share_scope = excluded.share_scope, encrypted = excluded.encrypted, template_id = excluded.template_id, "     \
    "updated_at = excluded.updated_at;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_TOKEN_LOG
//session delete, token log rows (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_TOKEN_LOG "DELETE FROM qml_token_log WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_TOKEN_ARCHIVE
//session delete, archived token rows (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_TOKEN_ARCHIVE "DELETE FROM qml_token_archive WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_ARCHIVE_VEC
//session delete, archive vectors (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_ARCHIVE_VEC "DELETE FROM qml_archive_vec WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_SEGMENTS
//session delete, I-SKV segment rows (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_SEGMENTS "DELETE FROM qml_iskv_segment WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_KEY
//session delete, key row (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_KEY "DELETE FROM qml_session_key WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_MEMORY_FTS
//session delete, FTS rows of its RIG (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_MEMORY_FTS                                                                \
    "DELETE FROM qml_memory_fts WHERE rowid IN (SELECT mem_id FROM qml_memory WHERE owner_hash = ?);"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_MEMORY
//session delete, RIG rows (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_MEMORY "DELETE FROM qml_memory WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_CONV_DELETE
//drops the prefix-caching hash of a session (sq_session_del, sq_log_append, sq_block_append); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_CONV_DELETE "DELETE FROM qml_conv WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_TOKEN_BLOCK
//session delete, encrypted token blocks (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_TOKEN_BLOCK "DELETE FROM qml_token_block WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_ROW
//session delete, the session row itself, last (sq_session_del); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_ROW "DELETE FROM qml_session WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_DEL_ARCHIVE_FTS
//session delete, archive full-text rows (sq_session_del); ?1 tag (QML_SQL_ARCHIVE_TAG_FMT)
//------------------------------------------------------------
#define QML_SQL_SESSION_DEL_ARCHIVE_FTS "DELETE FROM qml_archive_fts WHERE tag = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_LOCK_GET
//lock columns of a session (sq_session_lock); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_LOCK_GET                                                                                  \
    "SELECT lock_state, owner_node, owner_pid, lease_until_ms, lock_epoch FROM qml_session WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_LOCK_SET
//takes the lock (sq_session_lock); ?1 owner_node, ?2 owner_pid, ?3 lease_until_ms, ?4 lock_epoch, ?5 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_LOCK_SET                                                                                \
    "UPDATE qml_session SET lock_state = 1, owner_node = ?, owner_pid = ?, lease_until_ms = ?, lock_epoch = ? " \
    "WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_RENEW
//extends the lease of the holder (sq_session_renew); ?1 lease_until_ms, ?2 owner_hash, ?3 lock_epoch
//------------------------------------------------------------
#define QML_SQL_SESSION_RENEW                                                                               \
    "UPDATE qml_session SET lease_until_ms = ? WHERE owner_hash = ? AND lock_epoch = ? AND lock_state = 1;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_SET_DATE
//date policy C state (sq_session_set_date); ?1 chat_fixed_day, ?2 chat_last_day, ?3 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_SET_DATE "UPDATE qml_session SET chat_fixed_day = ?, chat_last_day = ? WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_SET_VOCAB
//tokenizer fingerprint of a session (mo_session_set_vocab); ?1 vocab_fp, ?2 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_SET_VOCAB "UPDATE qml_session SET vocab_fp = ? WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_UNLOCK
//releases the lock of the holder (sq_session_unlock); ?1 owner_hash, ?2 lock_epoch
//------------------------------------------------------------
#define QML_SQL_SESSION_UNLOCK                                                                  \
    "UPDATE qml_session SET lock_state = 0, owner_node = 0, owner_pid = 0, lease_until_ms = 0 " \
    "WHERE owner_hash = ? AND lock_epoch = ? AND lock_state = 1;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_NEXT_POS
//next free position of the token log (sq_log_append); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_NEXT_POS "SELECT COALESCE(MAX(pos) + 1, 0) FROM qml_token_log WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_INSERT
//one token log row (sq_log_append); ?1 owner_hash, ?2 pos, ?3 token_id, ?4 turn_no, ?5 role, ?6 flags
//------------------------------------------------------------
#define QML_SQL_LOG_INSERT                                                                                              \
    "INSERT INTO qml_token_log (owner_hash, pos, seq_id, token_id, turn_no, role, flags) VALUES (?, ?, 0, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_SET_TOKENS
//token count and last token after an append (sq_log_append); ?1 n_tokens, ?2 last_pos, ?3 last_token, ?4 updated_at,
//?5 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_SET_TOKENS                                                                            \
    "UPDATE qml_session SET n_tokens = ?, last_pos = ?, last_token = ?, updated_at = ? WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_READ
//token log in position order (sq_log_read); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_READ "SELECT pos, token_id, turn_no, role, flags FROM qml_token_log WHERE owner_hash = ? ORDER BY pos;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_PREFIX_END
//TAWT: first position after the system prefix, flag 4 = prefix (sq_log_trim_to_archive); ?1 default position,
//?2 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_PREFIX_END "SELECT COALESCE(MIN(pos), ?) FROM qml_token_log WHERE owner_hash = ? AND (flags & 4) = 0;"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_NEXT_SEQ
//next free archive sequence (sq_log_trim_to_archive, sq_archive_append); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_NEXT_SEQ "SELECT COALESCE(MAX(arch_seq) + 1, 0) FROM qml_token_archive WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_MOVE
//TAWT: copies log rows [?5, ?6) to the archive (sq_log_trim_to_archive); ?1 first arch_seq, ?2 prefix end,
//?3 archived_at, ?4 owner_hash, ?5 prefix end, ?6 keep_from_pos
//------------------------------------------------------------
// rows flagged QML_TOK_RECALLED (0x40, a recalled copy of an archived turn) are not archived again: they are dropped
// with the trim (the archive holds no flags; a copy there would show as a turn of the conversation)
#define QML_SQL_ARCHIVE_MOVE                                                                      \
    "INSERT INTO qml_token_archive (owner_hash, arch_seq, token_id, turn_no, role, archived_at) " \
    "SELECT owner_hash, ? + pos - ?, token_id, turn_no, role, ? FROM qml_token_log "              \
    "WHERE owner_hash = ? AND pos >= ? AND pos < ? AND (flags & 64) = 0;"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_TURN_AT
//turn number of one archived row (sq_log_trim_to_archive); ?1 owner_hash, ?2 arch_seq
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_TURN_AT "SELECT turn_no FROM qml_token_archive WHERE owner_hash = ? AND arch_seq = ?;"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_FTS_INSERT
//full-text row of the archived turns (sq_log_trim_to_archive); ?1 tag, ?2 body, ?3 turn_no, ?4 arch_seq, ?5 n_tokens
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_FTS_INSERT                                                                 \
    "INSERT INTO qml_archive_fts (tag, body, turn_no, arch_seq, n_tokens) VALUES (?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_TRIM_LOG_DELETE
//TAWT step 1: removes the archived rows from the log (sq_log_trim_to_archive); ?1 owner_hash, ?2 prefix end,
//?3 keep_from_pos
//------------------------------------------------------------
#define QML_SQL_TRIM_LOG_DELETE "DELETE FROM qml_token_log WHERE owner_hash = ?1 AND pos >= ?2 AND pos < ?3;"

//------------------------------------------------------------
//Func : QML_SQL_TRIM_LOG_SHIFT_NEG
//TAWT step 2: later rows to negative temporary positions, so the primary key never collides (sq_log_trim_to_archive);
//?1 owner_hash, ?3 keep_from_pos, ?4 rows removed
//------------------------------------------------------------
#define QML_SQL_TRIM_LOG_SHIFT_NEG "UPDATE qml_token_log SET pos = -(pos - ?4) - 1 WHERE owner_hash = ?1 AND pos >= ?3;"

//------------------------------------------------------------
//Func : QML_SQL_TRIM_LOG_SHIFT_POS
//TAWT step 3: temporary positions back to their final value (sq_log_trim_to_archive); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_TRIM_LOG_SHIFT_POS "UPDATE qml_token_log SET pos = -pos - 1 WHERE owner_hash = ?1 AND pos < 0;"

//------------------------------------------------------------
//Func : QML_SQL_TRIM_SESSION
//TAWT step 4: session counters after the trim (sq_log_trim_to_archive); ?1 owner_hash, ?4 rows removed
//------------------------------------------------------------
#define QML_SQL_TRIM_SESSION                                                                            \
    "UPDATE qml_session SET n_tokens = n_tokens - ?4, last_pos = last_pos - ?4, version = version + 1 " \
    "WHERE owner_hash = ?1;"

//------------------------------------------------------------
//Func : QML_SQL_REWIND_LOG_DELETE
//rows from a position on removed (sq_log_rewind); ?1 owner_hash, ?2 first removed position
//------------------------------------------------------------
#define QML_SQL_REWIND_LOG_DELETE "DELETE FROM qml_token_log WHERE owner_hash = ?1 AND pos >= ?2;"

//------------------------------------------------------------
//Func : QML_SQL_REWIND_IMAGE_DELETE
//drops the images a rewind takes off the log (before the log rows go): those of later turns, and of the first turn taken
//off the ones at or past the rewind (row0 counts from the turn's first row); ?1 owner_hash, ?2 first position taken off
//------------------------------------------------------------
#define QML_SQL_REWIND_IMAGE_DELETE                                                                                       \
    "DELETE FROM qml_image WHERE owner_hash = ?1 AND (turn_no > (SELECT MIN(turn_no) FROM qml_token_log WHERE owner_hash = ?1 AND pos >= ?2) " \
    "OR (turn_no = (SELECT MIN(turn_no) FROM qml_token_log WHERE owner_hash = ?1 AND pos >= ?2) AND row0 + (SELECT MIN(pos) FROM "            \
    "qml_token_log WHERE owner_hash = ?1 AND turn_no = qml_image.turn_no) >= ?2));"

//------------------------------------------------------------
//Func : QML_SQL_REWIND_SESSION
//session counters after a rewind (sq_log_rewind); ?1 owner_hash, ?2 rows kept, ?3 updated_at
//------------------------------------------------------------
#define QML_SQL_REWIND_SESSION                                                                                  \
    "UPDATE qml_session SET n_tokens = ?2, last_pos = ?2 - 1, last_token = COALESCE((SELECT token_id FROM "     \
    "qml_token_log WHERE owner_hash = ?1 AND pos = ?2 - 1), -1), version = version + 1, updated_at = ?3 "       \
    "WHERE owner_hash = ?1;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_STALE_FROM
//READY segments reaching a position become STALE, K is stored after RoPE (sq_log_trim_to_archive, sq_seg_mark_stale,
//sq_block_replace_log); ?1 owner_hash, ?2 first changed position
//------------------------------------------------------------
#define QML_SQL_SEG_STALE_FROM                                                                          \
    "UPDATE qml_iskv_segment SET state = 2 WHERE owner_hash = ? AND state = 1 AND pos0 + n_tokens > ?;"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_SEARCH
//BM25 search of the archive, best first (sq_archive_search); ?1 FTS5 match expression, ?2 limit
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_SEARCH                                                        \
    "SELECT bm25(qml_archive_fts), arch_seq, n_tokens, turn_no FROM qml_archive_fts " \
    "WHERE qml_archive_fts MATCH ? ORDER BY bm25(qml_archive_fts) LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_CHAIN_FIELDS
//recomputes kv_tokens / kv_bytes / n_segments from the READY segments (session_chain_fields); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_CHAIN_FIELDS                                                                                  \
    "UPDATE qml_session SET kv_tokens = (SELECT COALESCE(MAX(pos0 + n_tokens), 0) FROM qml_iskv_segment "             \
    "WHERE owner_hash = ?1 AND state = 1), kv_bytes = (SELECT COALESCE(SUM(payload_bytes), 0) FROM qml_iskv_segment " \
    "WHERE owner_hash = ?1 AND state = 1), n_segments = (SELECT COUNT(*) FROM qml_iskv_segment "                      \
    "WHERE owner_hash = ?1 AND state = 1) WHERE owner_hash = ?1;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_LAST_SEG_GET
//last segment id of a session (sq_seg_insert); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_LAST_SEG_GET "SELECT last_seg_id FROM qml_session WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_LAST_SEG_SET
//stores the last segment id (sq_seg_insert); ?1 last_seg_id, ?2 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_LAST_SEG_SET "UPDATE qml_session SET last_seg_id = ? WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_INSERT
//WRITING segment row (sq_seg_insert); ?1..?18 owner_hash .. last_used_us in column order (state 0 and ref_count 0
//fixed)
//------------------------------------------------------------
#define QML_SQL_SEG_INSERT                                                                                            \
    "INSERT INTO qml_iskv_segment (owner_hash, seg_id, parent_seg_id, ref_owner_hash, ref_seg_id, kind, state, "      \
    "session_version, pos0, n_tokens, turn_first, turn_last, payload_bytes, n_chunks, ref_count, encrypted, config, " \
    "qtf_digest, created_us, last_used_us) VALUES (?,?,?,?,?,?,0,?,?,?,?,?,?,?,0,?,?,?,?,?);"

//------------------------------------------------------------
//Func : QML_SQL_SEG_SET_READY
//WRITING -> READY with the payload size (sq_seg_set_ready); ?1 payload_bytes, ?2 n_chunks, ?3 last_used_us,
//?4 owner_hash, ?5 seg_id
//------------------------------------------------------------
#define QML_SQL_SEG_SET_READY                                                                   \
    "UPDATE qml_iskv_segment SET state = 1, payload_bytes = ?, n_chunks = ?, last_used_us = ? " \
    "WHERE owner_hash = ? AND seg_id = ? AND state = 0;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_VERSION_BUMP
//session version +1 after a READY segment (sq_seg_set_ready); ?1 updated_at, ?2 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_VERSION_BUMP                                                                \
    "UPDATE qml_session SET version = version + 1, state = 3, updated_at = ? WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_SUPERSEDE
//compaction: older READY segments a CHECKPOINT covers become STALE (sq_seg_set_ready); ?1 owner_hash, ?2 seg_id of the
//CHECKPOINT, ?3 its end position
//------------------------------------------------------------
#define QML_SQL_SEG_SUPERSEDE                                                                                           \
    "UPDATE qml_iskv_segment SET state = 2 WHERE owner_hash = ? AND state = 1 AND seg_id < ? AND pos0 + n_tokens <= ?;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_COLS
//columns of a qml_iskv_segment row in the order seg_row reads them
//------------------------------------------------------------
#define QML_SQL_SEG_COLS                                                                                            \
    "owner_hash, seg_id, parent_seg_id, ref_owner_hash, ref_seg_id, kind, state, session_version, pos0, n_tokens, " \
    "turn_first, turn_last, payload_bytes, n_chunks, ref_count, encrypted, qtf_digest, created_us, last_used_us"

//------------------------------------------------------------
//Func : QML_SQL_SEG_COLS_G
//QML_SQL_SEG_COLS qualified with the alias g (QML_SQL_SEG_LIST_LRU); keep both lists in step
//------------------------------------------------------------
#define QML_SQL_SEG_COLS_G                                                                                                  \
    "g.owner_hash, g.seg_id, g.parent_seg_id, g.ref_owner_hash, g.ref_seg_id, g.kind, g.state, g.session_version, g.pos0, " \
    "g.n_tokens, g.turn_first, g.turn_last, g.payload_bytes, g.n_chunks, g.ref_count, g.encrypted, g.qtf_digest, "          \
    "g.created_us, g.last_used_us"

//------------------------------------------------------------
//Func : QML_SQL_SEG_GET
//one segment row, QML_SQL_SEG_COLS (sq_seg_get); ?1 owner_hash, ?2 seg_id
//------------------------------------------------------------
#define QML_SQL_SEG_GET "SELECT " QML_SQL_SEG_COLS " FROM qml_iskv_segment WHERE owner_hash = ? AND seg_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_CHAIN
//READY segments of a session by position, QML_SQL_SEG_COLS (sq_seg_chain); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SEG_CHAIN                                                                                         \
    "SELECT " QML_SQL_SEG_COLS " FROM qml_iskv_segment WHERE owner_hash = ? AND state = 1 ORDER BY pos0, seg_id;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_DELETE
//one segment row (sq_seg_delete); ?1 owner_hash, ?2 seg_id
//------------------------------------------------------------
#define QML_SQL_SEG_DELETE "DELETE FROM qml_iskv_segment WHERE owner_hash = ? AND seg_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_LIST_LIVE
//payloads that stay: READY, and WRITING younger than the grace time (sq_seg_list_live); ?1 cutoff_us
//------------------------------------------------------------
#define QML_SQL_SEG_LIST_LIVE                                                                              \
    "SELECT owner_hash, seg_id FROM qml_iskv_segment WHERE state = 1 OR (state = 0 AND created_us >= ?1) " \
    "ORDER BY owner_hash, seg_id;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_LIST_DEAD
//rows sweep removes: STALE, and WRITING older than the grace time (sq_seg_list_dead); ?1 cutoff_us
//------------------------------------------------------------
#define QML_SQL_SEG_LIST_DEAD                                                                             \
    "SELECT owner_hash, seg_id FROM qml_iskv_segment WHERE state = 2 OR (state = 0 AND created_us < ?1);"

//------------------------------------------------------------
//Func : QML_SQL_SEG_LIST_LRU
//eviction candidates: READY segments of sessions nobody holds, least recently used first, QML_SQL_SEG_COLS_G
//(sq_seg_list_lru); ?1 limit
//------------------------------------------------------------
#define QML_SQL_SEG_LIST_LRU                                                                                   \
    "SELECT " QML_SQL_SEG_COLS_G " FROM qml_iskv_segment g JOIN qml_session s ON s.owner_hash = g.owner_hash " \
    "WHERE g.state = 1 AND s.lock_state != 1 ORDER BY g.last_used_us LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SQL_TENANT_GET
//tenant policy (sq_tenant_get); ?1 tenant_id
//------------------------------------------------------------
#define QML_SQL_TENANT_GET                                                                                               \
    "SELECT max_store_bytes, max_sessions, max_resident_slots, max_ctx, max_rps, weight, share_scope, encrypt_at_rest, " \
    "retrieval_enabled, kek_id, adapter_id, max_tokens, max_n, max_grammar_bytes, grammar_ms FROM qml_tenant WHERE tenant_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_TENANT_PUT
//tenant policy upsert (sq_tenant_put); ?1..?16 tenant_id .. grammar_ms in column order
//------------------------------------------------------------
#define QML_SQL_TENANT_PUT                                                                                                \
    "INSERT OR REPLACE INTO qml_tenant (tenant_id, max_store_bytes, max_sessions, max_resident_slots, max_ctx, max_rps, " \
    "weight, share_scope, encrypt_at_rest, retrieval_enabled, kek_id, adapter_id, max_tokens, max_n, max_grammar_bytes, " \
    "grammar_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);"

//------------------------------------------------------------
//Func : QML_SQL_KEY_GET
//key row of a session (sq_key_get); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_KEY_GET                                                                                          \
    "SELECT key_version, kek_id, wrapped_dek, created_at, revoked_at FROM qml_session_key WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_KEY_OWNERS
//sessions with a live wrapped DEK (KEK rewrap)
//------------------------------------------------------------
#define QML_SQL_KEY_OWNERS "SELECT owner_hash FROM qml_session_key WHERE revoked_at = 0;"

//------------------------------------------------------------
//Func : QML_SQL_KEY_PUT
//key row upsert (sq_key_put); ?1..?6 owner_hash .. revoked_at in column order
//------------------------------------------------------------
#define QML_SQL_KEY_PUT                                                                                              \
    "INSERT OR REPLACE INTO qml_session_key (owner_hash, key_version, kek_id, wrapped_dek, created_at, revoked_at) " \
    "VALUES (?,?,?,?,?,?);"

//------------------------------------------------------------
//Func : QML_SQL_AUDIT_LAST
//last record of the audit hash chain (sq_audit_append); no parameter
//------------------------------------------------------------
#define QML_SQL_AUDIT_LAST "SELECT seq, hash FROM qml_audit ORDER BY seq DESC LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_AUDIT_INSERT
//audit record (sq_audit_append); ?1..?8 seq .. hash in column order
//------------------------------------------------------------
#define QML_SQL_AUDIT_INSERT                                                                                               \
    "INSERT INTO qml_audit (seq, ts_us, owner_hash, actor_hash, event, result, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?);"

//------------------------------------------------------------
//Func : QML_SQL_AUDIT_ALL
//every audit record in chain order (sq_audit_verify); no parameter
//------------------------------------------------------------
#define QML_SQL_AUDIT_ALL                                                                                    \
    "SELECT seq, ts_us, owner_hash, actor_hash, event, result, prev_hash, hash FROM qml_audit ORDER BY seq;"

//------------------------------------------------------------
//Func : QML_SQL_CONTROL_POST
//PENDING control command (sq_control_post); ?1 target_node, ?2 target_pid, ?3 cmd_type, ?4 target_hash, ?5 target_key,
//?6 dest_key, ?7 issuer, ?8 created_at
//------------------------------------------------------------
#define QML_SQL_CONTROL_POST                                                                                              \
    "INSERT INTO qml_control_cmd (target_node, target_pid, cmd_type, status, target_hash, target_key, dest_key, issuer, " \
    "created_at) VALUES (?,?,?,0,?,?,?,?,?);"

//------------------------------------------------------------
//Func : QML_SQL_CONTROL_NEXT
//oldest PENDING command for a node / pid or any (sq_control_claim), without the questions by SQL (12 = QML_CMD_CHAT,
//QML_SQL_REQUEST_NEXT); ?1 node_id, ?2 pid
//------------------------------------------------------------
#define QML_SQL_CONTROL_NEXT                                                                                            \
    "SELECT cmd_id, target_node, target_pid, cmd_type, target_hash, target_key, dest_key, created_at "                  \
    "FROM qml_control_cmd WHERE status = 0 AND target_node IN (?, 0) AND target_pid IN (?, 0) "                         \
    "AND cmd_type <> 12 ORDER BY cmd_id LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_CONTROL_CLAIM
//PENDING -> CLAIMED (sq_control_claim); ?1 cmd_id
//------------------------------------------------------------
#define QML_SQL_CONTROL_CLAIM "UPDATE qml_control_cmd SET status = 1 WHERE cmd_id = ? AND status = 0;"

//------------------------------------------------------------
//Func : QML_SQL_CONTROL_FINISH
//result of a command (sq_control_finish); ?1 status, ?2 result, ?3 finished_at, ?4 cmd_id
//------------------------------------------------------------
#define QML_SQL_CONTROL_FINISH "UPDATE qml_control_cmd SET status = ?, result = ?, finished_at = ? WHERE cmd_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_REQUEST_*
//questions by SQL (12 = QML_CMD_CHAT). NEXT: PENDING ones, oldest first; ?1 node_id, ?2 pid, ?3 how many. GET: a question's
//row; ?1 cmd_id. CLAIM: PENDING -> CLAIMED by ?1 pid; ?2 cmd_id. CLAIMED: those not answered yet with their claimers.
//PUT: the answer; ?1 .. ?8 values, ?9 cmd_id. PART: a piece of it, none when the question's row is gone; ?1 cmd_id, ?2 seq,
//?3 text. WANTED: is the row there; LOST: its engine is gone; ?1 cmd_id. SESSION_DEL: the questions of a deleted session; ?1 tenant, ?2 user, ?3 session
//------------------------------------------------------------
#define QML_SQL_REQUEST_NEXT                                                                                  \
    "SELECT cmd_id FROM qml_control_cmd WHERE status = 0 AND cmd_type = 12 AND target_node IN (?, 0) "        \
    "AND target_pid IN (?, 0) ORDER BY cmd_id LIMIT ?;"
#define QML_SQL_REQUEST_GET                                                                                   \
    "SELECT tenant_id, user_id, session_id, text, max_tokens, temperature, think, rig_off, stream "           \
    "FROM qml_request WHERE cmd_id = ?;"
#define QML_SQL_REQUEST_CLAIM "UPDATE qml_control_cmd SET status = 1, target_pid = ? WHERE cmd_id = ? AND status = 0;"
#define QML_SQL_REQUEST_CLAIMED "SELECT cmd_id, target_pid FROM qml_control_cmd WHERE status = 1 AND cmd_type = 12;"
#define QML_SQL_REQUEST_PUT                                                                                   \
    "UPDATE qml_request SET session_id = ?, reply = ?, error = ?, n_prompt = ?, n_generated = ?, "            \
    "n_restored = ?, n_archived = ?, n_injected = ? WHERE cmd_id = ?;"
#define QML_SQL_REQUEST_PART                                                                                  \
    "INSERT INTO qml_request_part (cmd_id, seq, text) SELECT ?1, ?2, ?3 "                                     \
    "WHERE EXISTS (SELECT 1 FROM qml_request WHERE cmd_id = ?1);"
#define QML_SQL_REQUEST_WANTED "SELECT 1 FROM qml_request WHERE cmd_id = ?;"
#define QML_SQL_REQUEST_LOST                                                                                  \
    "UPDATE qml_request SET error = 'the engine stopped before the answer was written' WHERE cmd_id = ?;"
#define QML_SQL_SESSION_DEL_REQUEST "DELETE FROM qml_request WHERE tenant_id = ? AND user_id = ? AND session_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_CONTROL_GET
//one command (sq_control_get); ?1 cmd_id
//------------------------------------------------------------
#define QML_SQL_CONTROL_GET                                                                                     \
    "SELECT target_node, target_pid, cmd_type, status, target_hash, target_key, dest_key, result, created_at, " \
    "finished_at FROM qml_control_cmd WHERE cmd_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_STATS
//store counters: sessions, READY / WRITING / STALE segments, READY payload bytes (sq_stats); no parameter
//------------------------------------------------------------
#define QML_SQL_STATS                                                                                        \
    "SELECT (SELECT COUNT(*) FROM qml_session), (SELECT COUNT(*) FROM qml_iskv_segment "                     \
    "WHERE state = 1), (SELECT COUNT(*) FROM qml_iskv_segment WHERE state = 0), (SELECT COUNT(*) "           \
    "FROM qml_iskv_segment WHERE state = 2), (SELECT COALESCE(SUM(payload_bytes), 0) FROM qml_iskv_segment " \
    "WHERE state = 1);"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_INSERT
//one RIG row (sq_rig_put); ?1 scope_hash, ?2 owner_hash, ?3 turn_no, ?4 created_us, ?5 text, ?6 dim, ?7 vec
//------------------------------------------------------------
#define QML_SQL_MEMORY_INSERT                                                                                            \
    "INSERT INTO qml_memory (scope_hash, owner_hash, turn_no, created_us, text, dim, vec) VALUES (?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_VEC
//the vector of a RIG row put without one (mo_rig_vec_put); ?1 dim, ?2 vec, ?3 mem_id
//------------------------------------------------------------
#define QML_SQL_MEMORY_VEC "UPDATE qml_memory SET dim = ?, vec = ? WHERE mem_id = ? AND dim = 0;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_FTS_INSERT
//FTS row of a RIG row (sq_rig_put); ?1 mem_id, ?2 tag (QML_SQL_MEMORY_TAG_FMT), ?3 lexical body
//------------------------------------------------------------
#define QML_SQL_MEMORY_FTS_INSERT "INSERT INTO qml_memory_fts (rowid, tag, body) VALUES (?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_SCAN
//RIG rows of a scope with a vector of one dimension, oldest first (sq_rig_scan); ?1 scope_hash, ?2 dim, ?3 after
//mem_id
//------------------------------------------------------------
#define QML_SQL_MEMORY_SCAN                                                \
    "SELECT mem_id, owner_hash, turn_no, created_us, vec FROM qml_memory " \
    "WHERE scope_hash = ? AND dim = ? AND mem_id > ? ORDER BY mem_id;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_COUNT
//RIG rows of a scope with a vector of one dimension (sq_rig_count); ?1 scope_hash, ?2 dim
//------------------------------------------------------------
#define QML_SQL_MEMORY_COUNT "SELECT COUNT(*) FROM qml_memory WHERE scope_hash = ? AND dim = ?;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_LEX
//BM25 search of RIG, best first (sq_rig_lex); ?1 FTS5 match expression, ?2 limit
//------------------------------------------------------------
#define QML_SQL_MEMORY_LEX                                                                                 \
    "SELECT rowid FROM qml_memory_fts WHERE qml_memory_fts MATCH ? ORDER BY bm25(qml_memory_fts) LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_LEX_IN
//BM25 search of RIG inside one session, best first (sq_rig_lex_in): the session is applied before the limit, so
//another session's rows of the same scope cannot take the places; ?1 FTS5 match expression, ?2 owner_hash, ?3 limit
//------------------------------------------------------------
#define QML_SQL_MEMORY_LEX_IN                                                                              \
    "SELECT qml_memory_fts.rowid FROM qml_memory_fts JOIN qml_memory ON qml_memory.mem_id = qml_memory_fts.rowid " \
    "WHERE qml_memory_fts MATCH ? AND qml_memory.owner_hash = ? ORDER BY bm25(qml_memory_fts) LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_TEXT
//text of one RIG row (sq_rig_text); ?1 mem_id
//------------------------------------------------------------
#define QML_SQL_MEMORY_TEXT "SELECT text FROM qml_memory WHERE mem_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_MEMORY_TEXTS
//texts of the RIG rows of a scope, oldest first (mo_rig_texts); ?1 scope_hash, ?2 after mem_id
//------------------------------------------------------------
#define QML_SQL_MEMORY_TEXTS "SELECT mem_id, text FROM qml_memory WHERE scope_hash = ? AND mem_id > ? ORDER BY mem_id;"

//------------------------------------------------------------
//Func : QML_SQL_CONV_PUT
//prefix-caching hash of a session (sq_conv_put); ?1 owner_hash, ?2 scope_hash, ?3 conv_key, ?4 session_id, ?5 set_us
//------------------------------------------------------------
#define QML_SQL_CONV_PUT                                                                                     \
    "INSERT OR REPLACE INTO qml_conv (owner_hash, scope_hash, conv_key, session_id, set_us) VALUES (?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_CONV_FIND
//session of a prefix-caching hash, the one set last when several hold the same messages (sq_conv_find); ?1 scope_hash,
//?2 conv_key
//------------------------------------------------------------
#define QML_SQL_CONV_FIND                                                                                         \
    "SELECT session_id FROM qml_conv WHERE scope_hash = ? AND conv_key = ? ORDER BY set_us DESC, owner_hash LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_SET_ENCRYPTED
//marks a session encrypted (sq_session_set_encrypted); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_SET_ENCRYPTED "UPDATE qml_session SET encrypted = 1 WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_BLOCK_NEXT
//first free sequence of a block kind (block_next); ?1 owner_hash, ?2 kind
//------------------------------------------------------------
#define QML_SQL_BLOCK_NEXT "SELECT COALESCE(MAX(seq0 + n), 0) FROM qml_token_block WHERE owner_hash = ? AND kind = ?;"

//------------------------------------------------------------
//Func : QML_SQL_BLOCK_INSERT
//one encrypted block (sq_block_append); ?1 owner_hash, ?2 kind, ?3 seq0, ?4 n, ?5 body
//------------------------------------------------------------
#define QML_SQL_BLOCK_INSERT "INSERT INTO qml_token_block (owner_hash, kind, seq0, n, body) VALUES (?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_SET_TOKENS_BLOCK
//token count after a block append, last_token kept 0 (sq_block_append); ?1 n_tokens, ?2 last_pos, ?3 updated_at,
//?4 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_SET_TOKENS_BLOCK                                                                      \
    "UPDATE qml_session SET n_tokens = ?, last_pos = ?, last_token = 0, updated_at = ? WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_BLOCK_LIST
//blocks of a kind in sequence order (sq_block_list); ?1 owner_hash, ?2 kind
//------------------------------------------------------------
#define QML_SQL_BLOCK_LIST "SELECT seq0, n, body FROM qml_token_block WHERE owner_hash = ? AND kind = ? ORDER BY seq0;"

//------------------------------------------------------------
//Func : QML_SQL_BLOCK_DELETE_LOG
//token log blocks, kind 0 (sq_block_replace_log); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_BLOCK_DELETE_LOG "DELETE FROM qml_token_block WHERE owner_hash = ? AND kind = 0;"

//------------------------------------------------------------
//Func : QML_SQL_BLOCK_INSERT_LOG
//the whole token log as one block, kind 0 at seq 0 (sq_block_replace_log); ?1 owner_hash, ?2 n, ?3 body
//------------------------------------------------------------
#define QML_SQL_BLOCK_INSERT_LOG "INSERT INTO qml_token_block (owner_hash, kind, seq0, n, body) VALUES (?, 0, 0, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_SET_TOKENS_REPLACE
//token count after the log was replaced (sq_block_replace_log); ?1 n_tokens, ?2 last_pos, ?3 owner_hash
//------------------------------------------------------------
#define QML_SQL_SESSION_SET_TOKENS_REPLACE                                                           \
    "UPDATE qml_session SET n_tokens = ?, last_pos = ?, version = version + 1 WHERE owner_hash = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SESSION_ENSURE
//session row when absent (sq_session_ensure); ?1 owner_hash, ?2 tenant_id, ?3 user_id, ?4 agent_id, ?5 session_id,
//?6 created_at, ?7 updated_at
//------------------------------------------------------------
#define QML_SQL_SESSION_ENSURE                                                                              \
    "INSERT OR IGNORE INTO qml_session (owner_hash, tenant_id, user_id, agent_id, session_id, created_at, " \
    "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_READ
//archived tokens in sequence order (sq_archive_read); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_READ                                                                                  \
    "SELECT arch_seq, token_id, turn_no, role FROM qml_token_archive WHERE owner_hash = ? ORDER BY arch_seq;"

//------------------------------------------------------------
//Func : QML_SQL_ARCHIVE_INSERT
//one archived token (sq_archive_append); ?1 owner_hash, ?2 arch_seq, ?3 token_id, ?4 turn_no, ?5 role, ?6 archived_at
//------------------------------------------------------------
#define QML_SQL_ARCHIVE_INSERT                                                                    \
    "INSERT INTO qml_token_archive (owner_hash, arch_seq, token_id, turn_no, role, archived_at) " \
    "VALUES (?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_ARCHIVE_SEQS
//archive positions of one turn (mo_forget_turns); ?1 owner_hash, ?2 turn_no
//------------------------------------------------------------
#define QML_SQL_FORGET_ARCHIVE_SEQS "SELECT arch_seq FROM qml_token_archive WHERE owner_hash = ? AND turn_no = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_FTS_RANGES
//archive search rows of a session: first position and length (mo_forget_turns); ?1 tag
//------------------------------------------------------------
#define QML_SQL_FORGET_FTS_RANGES "SELECT arch_seq, n_tokens FROM qml_archive_fts WHERE tag = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_FTS_DELETE
//one archive search row (mo_forget_turns); ?1 tag, ?2 arch_seq
//------------------------------------------------------------
#define QML_SQL_FORGET_FTS_DELETE "DELETE FROM qml_archive_fts WHERE tag = ? AND arch_seq = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_ARCHIVE_DELETE
//archived tokens of one turn (mo_forget_turns); ?1 owner_hash, ?2 turn_no
//------------------------------------------------------------
#define QML_SQL_FORGET_ARCHIVE_DELETE "DELETE FROM qml_token_archive WHERE owner_hash = ? AND turn_no = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_ARCHIVE_VEC_DELETE
//embedding of one archive position (mo_forget_turns); ?1 owner_hash, ?2 arch_seq
//------------------------------------------------------------
#define QML_SQL_FORGET_ARCHIVE_VEC_DELETE "DELETE FROM qml_archive_vec WHERE owner_hash = ? AND arch_seq = ?;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_ARCHIVE_RANGE
//archived tokens of a position range in order (mo_forget_turns); ?1 owner_hash, ?2 first, ?3 end
//------------------------------------------------------------
#define QML_SQL_FORGET_ARCHIVE_RANGE                                                                      \
    "SELECT arch_seq, token_id, turn_no, role FROM qml_token_archive WHERE owner_hash = ? AND arch_seq >= ? " \
    "AND arch_seq < ? ORDER BY arch_seq;"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_MEMORY_FTS_DELETE
//search rows of a turn's memory rows (mo_forget_turns); ?1 owner_hash, ?2 turn_no
//------------------------------------------------------------
#define QML_SQL_FORGET_MEMORY_FTS_DELETE \
    "DELETE FROM qml_memory_fts WHERE rowid IN (SELECT mem_id FROM qml_memory WHERE owner_hash = ? AND turn_no = ?);"

//------------------------------------------------------------
//Func : QML_SQL_FORGET_MEMORY_DELETE
//memory rows of one turn (mo_forget_turns); ?1 owner_hash, ?2 turn_no
//------------------------------------------------------------
#define QML_SQL_FORGET_MEMORY_DELETE "DELETE FROM qml_memory WHERE owner_hash = ? AND turn_no = ?;"

//------------------------------------------------------------
//Func : QML_SQL_BLOCK_DELETE_ARCHIVE
//encrypted archive blocks of a session (mo_block_delete_archive); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_BLOCK_DELETE_ARCHIVE "DELETE FROM qml_token_block WHERE owner_hash = ? AND kind = 1;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_MAC_PUT
//MAC record of a segment (mo_seg_mac_put); ?1 mac, ?2 owner_hash, ?3 seg_id
//------------------------------------------------------------
#define QML_SQL_SEG_MAC_PUT "UPDATE qml_iskv_segment SET mac = ? WHERE owner_hash = ? AND seg_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_SEG_MAC_GET
//MAC record of a segment (mo_seg_mac_get); ?1 owner_hash, ?2 seg_id
//------------------------------------------------------------
#define QML_SQL_SEG_MAC_GET "SELECT mac FROM qml_iskv_segment WHERE owner_hash = ? AND seg_id = ?;"

//------------------------------------------------------------
//Func : QML_SQL_AUDIT_AT
//one audit record's link (mo_audit_head); ?1 seq
//------------------------------------------------------------
#define QML_SQL_AUDIT_AT "SELECT seq, hash FROM qml_audit WHERE seq = ?;"


//------------------------------------------------------------
//Func : QML_SQL_LOG_ROW_AT / QML_SQL_ARCHIVE_ROW_AT
//the first row at or after a position (turn_span, turn_rows: turn numbers grow with the position); ?1 owner_hash ?2 pos
//------------------------------------------------------------
#define QML_SQL_LOG_ROW_AT "SELECT pos, turn_no FROM qml_token_log WHERE owner_hash = ? AND pos >= ? ORDER BY pos LIMIT 1;"
#define QML_SQL_ARCHIVE_ROW_AT                                                                                  \
    "SELECT arch_seq, turn_no FROM qml_token_archive WHERE owner_hash = ? AND arch_seq >= ? ORDER BY arch_seq LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_LAST / QML_SQL_ARCHIVE_LAST
//the last row (its position and turn); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_LAST "SELECT pos, turn_no FROM qml_token_log WHERE owner_hash = ? ORDER BY pos DESC LIMIT 1;"
#define QML_SQL_ARCHIVE_LAST "SELECT arch_seq, turn_no FROM qml_token_archive WHERE owner_hash = ? ORDER BY arch_seq DESC LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_RANGE / QML_SQL_ARCHIVE_RANGE
//rows of a position range [?2, ?3) in order; ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_RANGE                                                                                       \
    "SELECT pos, token_id, turn_no, role, flags FROM qml_token_log WHERE owner_hash = ? AND pos >= ? AND pos < ? ORDER BY pos;"
#define QML_SQL_ARCHIVE_RANGE                                                                                   \
    "SELECT arch_seq, token_id, turn_no, role FROM qml_token_archive WHERE owner_hash = ? AND arch_seq >= ? AND arch_seq < ? " \
    "ORDER BY arch_seq;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_ROW_BEFORE / QML_SQL_ARCHIVE_ROW_BEFORE
//the last row before a position (turn_near); ?1 owner_hash ?2 pos
//------------------------------------------------------------
#define QML_SQL_LOG_ROW_BEFORE "SELECT pos, turn_no FROM qml_token_log WHERE owner_hash = ? AND pos < ? ORDER BY pos DESC LIMIT 1;"
#define QML_SQL_ARCHIVE_ROW_BEFORE                                                                              \
    "SELECT arch_seq, turn_no FROM qml_token_archive WHERE owner_hash = ? AND arch_seq < ? ORDER BY arch_seq DESC LIMIT 1;"

#endif // QML_SQLITE_SQL_H
