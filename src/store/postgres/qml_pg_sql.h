// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/postgres/qml_pg_sql.h
//
// Statements of the PostgreSQL meta backend: the QML_SQL_* of store/sqlite/qml_sqlite_sql.h that
// store/sql/qml_meta_sql.inc uses, same names, same parameters in the same binding order ($N), PostgreSQL text.
// Differences: INSERT OR REPLACE / OR IGNORE as ON CONFLICT, identities through RETURNING (last_id), the fence
// and the control claim lock their row (FOR UPDATE / FOR UPDATE SKIP LOCKED), FTS rows keyed by mem_id.
// Generated from the SQLite file and checked by hand; keep both in step.

#ifndef QML_PG_SQL_H
#define QML_PG_SQL_H

#include "store/postgres/qml_pg_schema.h"

#define QML_SQL_STR_(x) #x
#define QML_SQL_STR(x)  QML_SQL_STR_(x)

#define QML_SQL_ARCHIVE_TAG_FMT "o%016llx"
#define QML_SQL_MEMORY_TAG_FMT "s%016llx"

#define QML_SQL_ARCHIVE_FTS_INSERT "INSERT INTO qml_archive_fts (tag, body, turn_no, arch_seq, n_tokens) VALUES ($1, $2, $3, $4, $5);"

#define QML_SQL_ARCHIVE_INSERT \
    "INSERT INTO qml_token_archive (owner_hash, arch_seq, token_id, turn_no, role, archived_at) " \
    "VALUES ($1, $2, $3, $4, $5, $6);"

// recalled copies (flags & 64, QML_TOK_RECALLED) are dropped with the trim, not archived again
#define QML_SQL_ARCHIVE_MOVE \
    "INSERT INTO qml_token_archive (owner_hash, arch_seq, token_id, turn_no, role, archived_at) " \
    "SELECT owner_hash, $1 + pos - $2, token_id, turn_no, role, $3 FROM qml_token_log " \
    "WHERE owner_hash = $4 AND pos >= $5 AND pos < $6 AND (flags & 64) = 0;"

#define QML_SQL_ARCHIVE_NEXT_SEQ "SELECT COALESCE(MAX(arch_seq) + 1, 0) FROM qml_token_archive WHERE owner_hash = $1;"

#define QML_SQL_ARCHIVE_READ \
    "SELECT arch_seq, token_id, turn_no, role FROM qml_token_archive WHERE owner_hash = $1 " \
    "ORDER BY arch_seq;"

#define QML_SQL_ARCHIVE_TURN_AT "SELECT turn_no FROM qml_token_archive WHERE owner_hash = $1 AND arch_seq = $2;"

#define QML_SQL_AUDIT_ALL \
    "SELECT seq, ts_us, owner_hash, actor_hash, event, result, prev_hash, hash FROM qml_audit " \
    "ORDER BY seq;"

#define QML_SQL_AUDIT_INSERT \
    "INSERT INTO qml_audit (seq, ts_us, owner_hash, actor_hash, event, result, prev_hash, hash) " \
    "VALUES ($1,$2,$3,$4,$5,$6,$7,$8);"

#define QML_SQL_AUDIT_LAST "SELECT seq, hash FROM qml_audit ORDER BY seq DESC LIMIT 1;"

#define QML_SQL_BLOCK_DELETE_LOG "DELETE FROM qml_token_block WHERE owner_hash = $1 AND kind = 0;"

#define QML_SQL_BLOCK_INSERT "INSERT INTO qml_token_block (owner_hash, kind, seq0, n, body) VALUES ($1, $2, $3, $4, $5);"

#define QML_SQL_BLOCK_INSERT_LOG "INSERT INTO qml_token_block (owner_hash, kind, seq0, n, body) VALUES ($1, 0, 0, $2, $3);"

#define QML_SQL_BLOCK_LIST "SELECT seq0, n, body FROM qml_token_block WHERE owner_hash = $1 AND kind = $2 ORDER BY seq0;"

#define QML_SQL_BLOCK_NEXT "SELECT COALESCE(MAX(seq0 + n), 0) FROM qml_token_block WHERE owner_hash = $1 AND kind = $2;"

#define QML_SQL_CONTROL_CLAIM "UPDATE qml_control_cmd SET status = 1 WHERE cmd_id = $1 AND status = 0;"

#define QML_SQL_CONTROL_FINISH "UPDATE qml_control_cmd SET status = $1, result = $2, finished_at = $3 WHERE cmd_id = $4;"

#define QML_SQL_CONTROL_GET \
    "SELECT target_node, target_pid, cmd_type, status, target_hash, target_key, dest_key, result, " \
    "created_at, finished_at FROM qml_control_cmd WHERE cmd_id = $1;"

#define QML_SQL_CONTROL_NEXT \
    "SELECT cmd_id, target_node, target_pid, cmd_type, target_hash, target_key, dest_key, created_at " \
    "FROM qml_control_cmd WHERE status = 0 AND target_node IN ($1, 0) AND target_pid IN ($2, 0) " \
    "AND cmd_type <> 12 ORDER BY cmd_id LIMIT 1 FOR UPDATE SKIP LOCKED;"

#define QML_SQL_CONTROL_POST \
    "INSERT INTO qml_control_cmd (target_node, target_pid, cmd_type, status, target_hash, target_key, " \
    "dest_key, issuer, created_at) VALUES ($1,$2,$3,0,$4,$5,$6,$7,$8) RETURNING cmd_id;"

#define QML_SQL_CONV_DELETE "DELETE FROM qml_conv WHERE owner_hash = $1;"

#define QML_SQL_CONV_FIND \
    "SELECT session_id FROM qml_conv WHERE scope_hash = $1 AND conv_key = $2 ORDER BY set_us DESC, owner_hash LIMIT 1;"

#define QML_SQL_CONV_PUT \
    "INSERT INTO qml_conv (owner_hash, scope_hash, conv_key, session_id, set_us) VALUES ($1, $2, $3, $4, $5) " \
    "ON CONFLICT (owner_hash) DO UPDATE SET scope_hash = EXCLUDED.scope_hash, conv_key = EXCLUDED.conv_key, " \
    "session_id = EXCLUDED.session_id, set_us = EXCLUDED.set_us;"

#define QML_SQL_COUNTER_GET "SELECT next_seq FROM qml_session_counter WHERE tenant_id = $1 AND user_id = $2 AND agent_id = $3;"

#define QML_SQL_COUNTER_PUT \
    "INSERT INTO qml_session_counter (tenant_id, user_id, agent_id, next_seq) VALUES ($1, $2, $3, $4) " \
    "ON CONFLICT (tenant_id, user_id, agent_id) DO UPDATE SET next_seq = excluded.next_seq;"

#define QML_SQL_KEY_GET \
    "SELECT key_version, kek_id, wrapped_dek, created_at, revoked_at FROM qml_session_key " \
    "WHERE owner_hash = $1;"

#define QML_SQL_KEY_OWNERS "SELECT owner_hash FROM qml_session_key WHERE revoked_at = 0;"

#define QML_SQL_KEY_PUT \
    "INSERT INTO qml_session_key (owner_hash, key_version, kek_id, wrapped_dek, created_at, revoked_at) " \
    "VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (owner_hash) DO UPDATE SET key_version = EXCLUDED.key_version, " \
    "kek_id = EXCLUDED.kek_id, wrapped_dek = EXCLUDED.wrapped_dek, created_at = EXCLUDED.created_at, " \
    "revoked_at = EXCLUDED.revoked_at;"

#define QML_SQL_LOG_INSERT \
    "INSERT INTO qml_token_log (owner_hash, pos, seq_id, token_id, turn_no, role, flags) VALUES ($1, $2, " \
    "0, $3, $4, $5, $6);"

#define QML_SQL_LOG_NEXT_POS "SELECT COALESCE(MAX(pos) + 1, 0) FROM qml_token_log WHERE owner_hash = $1;"

#define QML_SQL_LOG_PREFIX_END "SELECT COALESCE(MIN(pos), $1) FROM qml_token_log WHERE owner_hash = $2 AND (flags & 4) = 0;"

#define QML_SQL_LOG_READ "SELECT pos, token_id, turn_no, role, flags FROM qml_token_log WHERE owner_hash = $1 ORDER BY pos;"

#define QML_SQL_MEMORY_COUNT "SELECT COUNT(*) FROM qml_memory WHERE scope_hash = $1 AND dim = $2;"

#define QML_SQL_MEMORY_FTS_INSERT "INSERT INTO qml_memory_fts (mem_id, tag, body) VALUES ($1, $2, $3);"

#define QML_SQL_MEMORY_INSERT \
    "INSERT INTO qml_memory (scope_hash, owner_hash, turn_no, created_us, text, dim, vec) VALUES ($1, $2, " \
    "$3, $4, $5, $6, $7) RETURNING mem_id;"

#define QML_SQL_MEMORY_ROW "SELECT owner_hash, turn_no, created_us, text FROM qml_memory WHERE mem_id = $1;"

#define QML_SQL_MEMORY_VEC "UPDATE qml_memory SET dim = $1, vec = $2 WHERE mem_id = $3 AND dim = 0;"

#define QML_SQL_MEMORY_SCAN \
    "SELECT mem_id, owner_hash, turn_no, created_us, vec FROM qml_memory " \
    "WHERE scope_hash = $1 AND dim = $2 AND mem_id > $3 ORDER BY mem_id;"

#define QML_SQL_MEMORY_TEXT "SELECT text FROM qml_memory WHERE mem_id = $1;"

#define QML_SQL_MEMORY_TEXTS "SELECT mem_id, text FROM qml_memory WHERE scope_hash = $1 AND mem_id > $2 ORDER BY mem_id;"

#define QML_SQL_REWIND_LOG_DELETE "DELETE FROM qml_token_log WHERE owner_hash = $1 AND pos >= $2;"
// the images a rewind takes off the log (before the log rows go): those of later turns, and of the first turn taken off the
// ones at or past the rewind (row0 counts from the turn's first row); $1 owner_hash, $2 first position taken off
#define QML_SQL_REWIND_IMAGE_DELETE                                                                                       \
    "DELETE FROM qml_image WHERE owner_hash = $1 AND (turn_no > (SELECT MIN(turn_no) FROM qml_token_log WHERE owner_hash = $1 AND pos >= $2) " \
    "OR (turn_no = (SELECT MIN(turn_no) FROM qml_token_log WHERE owner_hash = $1 AND pos >= $2) AND row0 + (SELECT MIN(pos) FROM "            \
    "qml_token_log WHERE owner_hash = $1 AND turn_no = qml_image.turn_no) >= $2));"

#define QML_SQL_REWIND_SESSION \
    "UPDATE qml_session SET n_tokens = $2, last_pos = $2 - 1, last_token = COALESCE((SELECT token_id " \
    "FROM qml_token_log WHERE owner_hash = $1 AND pos = $2 - 1), -1), version = version + 1, " \
    "updated_at = $3 WHERE owner_hash = $1;"

#define QML_SQL_SAVEPOINT "SAVEPOINT qml_w;"

#define QML_SQL_SAVEPOINT_RELEASE "RELEASE qml_w;"

#define QML_SQL_SAVEPOINT_ROLLBACK "ROLLBACK TO qml_w;"

#define QML_SQL_SEG_CHAIN \
    "SELECT owner_hash, seg_id, parent_seg_id, ref_owner_hash, ref_seg_id, kind, state, session_version, " \
    "pos0, n_tokens, turn_first, turn_last, payload_bytes, n_chunks, ref_count, encrypted, qtf_digest, " \
    "created_us, last_used_us FROM qml_iskv_segment WHERE owner_hash = $1 AND state = 1 ORDER BY pos0, " \
    "seg_id;"

#define QML_SQL_SEG_COLS \
    "owner_hash, seg_id, parent_seg_id, ref_owner_hash, ref_seg_id, kind, state, session_version, pos0, " \
    "n_tokens, turn_first, turn_last, payload_bytes, n_chunks, ref_count, encrypted, qtf_digest, " \
    "created_us, last_used_us"

#define QML_SQL_SEG_DELETE "DELETE FROM qml_iskv_segment WHERE owner_hash = $1 AND seg_id = $2;"

#define QML_SQL_SEG_GET \
    "SELECT owner_hash, seg_id, parent_seg_id, ref_owner_hash, ref_seg_id, kind, state, session_version, " \
    "pos0, n_tokens, turn_first, turn_last, payload_bytes, n_chunks, ref_count, encrypted, qtf_digest, " \
    "created_us, last_used_us FROM qml_iskv_segment WHERE owner_hash = $1 AND seg_id = $2;"

#define QML_SQL_SEG_INSERT \
    "INSERT INTO qml_iskv_segment (owner_hash, seg_id, parent_seg_id, ref_owner_hash, ref_seg_id, kind, " \
    "state, session_version, pos0, n_tokens, turn_first, turn_last, payload_bytes, n_chunks, ref_count, " \
    "encrypted, config, qtf_digest, created_us, last_used_us) " \
    "VALUES ($1,$2,$3,$4,$5,$6,0,$7,$8,$9,$10,$11,$12,$13,0,$14,$15,$16,$17,$18);"

#define QML_SQL_SEG_LIST_DEAD "SELECT owner_hash, seg_id FROM qml_iskv_segment WHERE state = 2 OR (state = 0 AND created_us < $1);"

#define QML_SQL_SEG_LIST_LIVE \
    "SELECT owner_hash, seg_id FROM qml_iskv_segment WHERE state = 1 OR (state = 0 AND created_us >= $1) " \
    "ORDER BY owner_hash, seg_id;"

#define QML_SQL_SEG_LIST_LRU \
    "SELECT g.owner_hash, g.seg_id, g.parent_seg_id, g.ref_owner_hash, g.ref_seg_id, g.kind, g.state, " \
    "g.session_version, g.pos0, g.n_tokens, g.turn_first, g.turn_last, g.payload_bytes, g.n_chunks, " \
    "g.ref_count, g.encrypted, g.qtf_digest, g.created_us, g.last_used_us " \
    "FROM qml_iskv_segment g JOIN qml_session s ON s.owner_hash = g.owner_hash " \
    "WHERE g.state = 1 AND s.lock_state != 1 ORDER BY g.last_used_us LIMIT $1;"

#define QML_SQL_SEG_SET_READY \
    "UPDATE qml_iskv_segment SET state = 1, payload_bytes = $1, n_chunks = $2, last_used_us = $3 " \
    "WHERE owner_hash = $4 AND seg_id = $5 AND state = 0;"

#define QML_SQL_SEG_STALE_FROM "UPDATE qml_iskv_segment SET state = 2 WHERE owner_hash = $1 AND state = 1 AND pos0 + n_tokens > $2;"

#define QML_SQL_SEG_SUPERSEDE \
    "UPDATE qml_iskv_segment SET state = 2 " \
    "WHERE owner_hash = $1 AND state = 1 AND seg_id < $2 AND pos0 + n_tokens <= $3;"

#define QML_SQL_SESSION_CHAIN_FIELDS \
    "UPDATE qml_session SET kv_tokens = (SELECT COALESCE(MAX(pos0 + n_tokens), 0) FROM qml_iskv_segment " \
    "WHERE owner_hash = $1 AND state = 1), kv_bytes = (SELECT COALESCE(SUM(payload_bytes), 0) " \
    "FROM qml_iskv_segment WHERE owner_hash = $1 AND state = 1), n_segments = (SELECT COUNT(*) " \
    "FROM qml_iskv_segment WHERE owner_hash = $1 AND state = 1) WHERE owner_hash = $1;"

#define QML_SQL_SESSION_COLS \
    "tenant_id, user_id, agent_id, session_id, n_tokens, version, last_pos, last_token, seq_id, kv_tokens, " \
    "kv_bytes, n_segments, last_seg_id, engine, state, owner_node, owner_pid, lock_state, lock_epoch, " \
    "lease_until_ms, share_scope, encrypted, template_id, created_at, updated_at, chat_fixed_day, " \
    "chat_last_day, vocab_fp"

#define QML_SQL_SESSION_DEL_ARCHIVE_FTS "DELETE FROM qml_archive_fts WHERE tag = $1;"

#define QML_SQL_SESSION_DEL_ARCHIVE_VEC "DELETE FROM qml_archive_vec WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_KEY "DELETE FROM qml_session_key WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_MEMORY "DELETE FROM qml_memory WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_MEMORY_FTS "DELETE FROM qml_memory_fts WHERE mem_id IN (SELECT mem_id FROM qml_memory WHERE owner_hash = $1);"

#define QML_SQL_SESSION_DEL_ROW "DELETE FROM qml_session WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_SEGMENTS "DELETE FROM qml_iskv_segment WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_TITLE "DELETE FROM qml_session_title WHERE owner_hash = $1;"

// segment starts of one label in one session, oldest first (mo_rig_segments); $1 owner_hash, $2 label, $3 limit
#define QML_SQL_RIG_SEGMENTS \
    "SELECT value, first_turn, first_us FROM qml_rig_segment WHERE owner_hash = $1 AND label = $2 ORDER BY first_turn LIMIT $3;"
// a segment start, only when the label had another value (or none) at that turn (mo_rig_segment_put); $1 owner_hash,
// $2 label, $3 value, $4 turn_no, $5 created_us
#define QML_SQL_RIG_SEGMENT_PUT                                                                                         \
    "INSERT INTO qml_rig_segment (owner_hash, label, value, first_turn, first_us) SELECT $1, $2, $3, $4, $5 "           \
    "WHERE COALESCE((SELECT value FROM qml_rig_segment WHERE owner_hash = $1 AND label = $2 AND first_turn <= $4 "      \
    "ORDER BY first_turn DESC LIMIT 1), '') <> $3 ON CONFLICT DO NOTHING;"
#define QML_SQL_SESSION_DEL_RIG_SEGMENT "DELETE FROM qml_rig_segment WHERE owner_hash = $1;"
// images of one session by turn and row (mo_images); $1 owner_hash
#define QML_SQL_IMAGES "SELECT turn_no, row0, n_rows, nx, ny, attach_id FROM qml_image WHERE owner_hash = $1 ORDER BY turn_no, row0;"
// an image of a turn (mo_image_put; the same turn and row again replaces it); $1 owner_hash, $2 turn_no, $3 row0, $4 n_rows,
// $5 nx, $6 ny, $7 attach_id
#define QML_SQL_IMAGE_PUT                                                                                               \
    "INSERT INTO qml_image (owner_hash, turn_no, row0, n_rows, nx, ny, attach_id) VALUES ($1, $2, $3, $4, $5, $6, $7) " \
    "ON CONFLICT (owner_hash, turn_no, row0) DO UPDATE SET n_rows = EXCLUDED.n_rows, nx = EXCLUDED.nx, ny = EXCLUDED.ny, " \
    "attach_id = EXCLUDED.attach_id;"
#define QML_SQL_SESSION_DEL_IMAGE "DELETE FROM qml_image WHERE owner_hash = $1;"
#define QML_SQL_FORGET_IMAGE_DELETE "DELETE FROM qml_image WHERE owner_hash = $1 AND turn_no = $2;"
#define QML_SQL_FORGET_RIG_SEGMENT_DELETE "DELETE FROM qml_rig_segment WHERE owner_hash = $1 AND first_turn = $2;"

// RIG rows of one session by time, oldest first (mo_rig_time_rows); $1 owner_hash, $2 from created_us, $3 to, $4 limit
#define QML_SQL_MEMORY_BY_TIME                                                                                        \
    "SELECT mem_id, turn_no, created_us FROM qml_memory WHERE owner_hash = $1 AND created_us >= $2 AND created_us <= $3 " \
    "ORDER BY created_us, mem_id LIMIT $4;"

#define QML_SQL_SESSION_DEL_TOKEN_ARCHIVE "DELETE FROM qml_token_archive WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_TOKEN_BLOCK "DELETE FROM qml_token_block WHERE owner_hash = $1;"

#define QML_SQL_SESSION_DEL_TOKEN_LOG "DELETE FROM qml_token_log WHERE owner_hash = $1;"

#define QML_SQL_SESSION_ENSURE \
    "INSERT INTO qml_session (owner_hash, tenant_id, user_id, agent_id, session_id, created_at, " \
    "updated_at) VALUES ($1, $2, $3, $4, $5, $6, $7) ON CONFLICT DO NOTHING;"

#define QML_SQL_SESSION_FENCE "SELECT lock_epoch, lock_state FROM qml_session WHERE owner_hash = $1 FOR UPDATE;"

#define QML_SQL_SESSION_GET \
    "SELECT tenant_id, user_id, agent_id, session_id, n_tokens, version, last_pos, last_token, seq_id, " \
    "kv_tokens, kv_bytes, n_segments, last_seg_id, engine, state, owner_node, owner_pid, lock_state, " \
    "lock_epoch, lease_until_ms, share_scope, encrypted, template_id, created_at, updated_at, " \
    "chat_fixed_day, chat_last_day, vocab_fp, t.title " \
    "FROM qml_session LEFT JOIN qml_session_title t ON t.owner_hash = qml_session.owner_hash " \
    "WHERE qml_session.owner_hash = $1;"

#define QML_SQL_SESSION_INSERT \
    "INSERT INTO qml_session (owner_hash, tenant_id, user_id, agent_id, session_id, created_at, " \
    "updated_at) VALUES ($1, $2, $3, $4, $5, $6, $7);"

#define QML_SQL_SESSION_LAST_SEG_GET "SELECT last_seg_id FROM qml_session WHERE owner_hash = $1;"

#define QML_SQL_SESSION_LAST_SEG_SET "UPDATE qml_session SET last_seg_id = $1 WHERE owner_hash = $2;"

#define QML_SQL_SESSION_LIST \
    "SELECT qml_session.owner_hash, tenant_id, user_id, agent_id, session_id, n_tokens, version, last_pos, " \
    "last_token, seq_id, kv_tokens, kv_bytes, n_segments, last_seg_id, engine, state, owner_node, " \
    "owner_pid, lock_state, lock_epoch, lease_until_ms, share_scope, encrypted, template_id, created_at, " \
    "updated_at, chat_fixed_day, chat_last_day, vocab_fp, t.title " \
    "FROM qml_session LEFT JOIN qml_session_title t ON t.owner_hash = qml_session.owner_hash " \
    "WHERE tenant_id = $1 AND user_id = $2 AND updated_at < $3 ORDER BY updated_at DESC, " \
    "qml_session.owner_hash LIMIT $4;"

#define QML_SQL_SESSION_LOCK_GET \
    "SELECT lock_state, owner_node, owner_pid, lease_until_ms, lock_epoch FROM qml_session " \
    "WHERE owner_hash = $1;"

#define QML_SQL_SESSION_LOCK_SET \
    "UPDATE qml_session SET lock_state = 1, owner_node = $1, owner_pid = $2, lease_until_ms = $3, " \
    "lock_epoch = $4 WHERE owner_hash = $5;"

#define QML_SQL_SESSION_PUT \
    "INSERT INTO qml_session (owner_hash, tenant_id, user_id, agent_id, session_id, n_tokens, version, " \
    "last_pos, last_token, seq_id, kv_tokens, kv_bytes, n_segments, last_seg_id, engine, state, " \
    "share_scope, encrypted, template_id, created_at, updated_at) " \
    "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21) " \
    "ON CONFLICT (owner_hash) DO UPDATE SET n_tokens = excluded.n_tokens, version = excluded.version, " \
    "last_pos = excluded.last_pos, last_token = excluded.last_token, seq_id = excluded.seq_id, " \
    "kv_tokens = excluded.kv_tokens, kv_bytes = excluded.kv_bytes, n_segments = excluded.n_segments, " \
    "last_seg_id = excluded.last_seg_id, engine = excluded.engine, state = excluded.state, " \
    "share_scope = excluded.share_scope, encrypted = excluded.encrypted, " \
    "template_id = excluded.template_id, updated_at = excluded.updated_at;"

#define QML_SQL_SESSION_RENEW \
    "UPDATE qml_session SET lease_until_ms = $1 " \
    "WHERE owner_hash = $2 AND lock_epoch = $3 AND lock_state = 1;"

#define QML_SQL_SESSION_SET_DATE "UPDATE qml_session SET chat_fixed_day = $1, chat_last_day = $2 WHERE owner_hash = $3;"
#define QML_SQL_SESSION_SET_VOCAB "UPDATE qml_session SET vocab_fp = $1 WHERE owner_hash = $2;"   // mo_session_set_vocab

#define QML_SQL_SESSION_SET_ENCRYPTED "UPDATE qml_session SET encrypted = 1 WHERE owner_hash = $1;"

#define QML_SQL_SESSION_SET_TOKENS \
    "UPDATE qml_session SET n_tokens = $1, last_pos = $2, last_token = $3, updated_at = $4 " \
    "WHERE owner_hash = $5;"

#define QML_SQL_SESSION_SET_TOKENS_BLOCK \
    "UPDATE qml_session SET n_tokens = $1, last_pos = $2, last_token = 0, updated_at = $3 " \
    "WHERE owner_hash = $4;"

#define QML_SQL_SESSION_SET_TOKENS_REPLACE "UPDATE qml_session SET n_tokens = $1, last_pos = $2, version = version + 1 WHERE owner_hash = $3;"

#define QML_SQL_SESSION_TITLE_FIRST \
    "INSERT INTO qml_session_title (owner_hash, title, title_at) VALUES ($1, $2, $3) " \
    "ON CONFLICT DO NOTHING;"

#define QML_SQL_SESSION_TITLE_SET \
    "INSERT INTO qml_session_title (owner_hash, title, title_at) VALUES ($1, $2, $3) " \
    "ON CONFLICT (owner_hash) DO UPDATE SET title = excluded.title, title_at = excluded.title_at;"

#define QML_SQL_SESSION_UNLOCK \
    "UPDATE qml_session SET lock_state = 0, owner_node = 0, owner_pid = 0, lease_until_ms = 0 " \
    "WHERE owner_hash = $1 AND lock_epoch = $2 AND lock_state = 1;"

#define QML_SQL_SESSION_VERSION_BUMP "UPDATE qml_session SET version = version + 1, state = 3, updated_at = $1 WHERE owner_hash = $2;"

#define QML_SQL_STATS \
    "SELECT (SELECT COUNT(*) FROM qml_session), (SELECT COUNT(*) FROM qml_iskv_segment WHERE state = 1), " \
    "(SELECT COUNT(*) FROM qml_iskv_segment WHERE state = 0), (SELECT COUNT(*) FROM qml_iskv_segment " \
    "WHERE state = 2), (SELECT COALESCE(SUM(payload_bytes), 0) FROM qml_iskv_segment WHERE state = 1);"

#define QML_SQL_TENANT_DOC_DEL "DELETE FROM qml_tenant_doc WHERE tenant_id = $1 AND kind = $2;"

#define QML_SQL_TENANT_DOC_GET "SELECT body FROM qml_tenant_doc WHERE tenant_id = $1 AND kind = $2;"

#define QML_SQL_TENANT_DOC_PUT \
    "INSERT INTO qml_tenant_doc (tenant_id, kind, body, updated_at) VALUES ($1, $2, $3, $4) " \
    "ON CONFLICT (tenant_id, kind) DO UPDATE SET body = excluded.body, updated_at = excluded.updated_at;"

#define QML_SQL_TENANT_GET \
    "SELECT max_store_bytes, max_sessions, max_resident_slots, max_ctx, max_rps, weight, share_scope, " \
    "encrypt_at_rest, retrieval_enabled, kek_id, adapter_id, max_tokens, max_n, max_grammar_bytes, grammar_ms " \
    "FROM qml_tenant WHERE tenant_id = $1;"

#define QML_SQL_TENANT_PUT \
    "INSERT INTO qml_tenant (tenant_id, max_store_bytes, max_sessions, max_resident_slots, max_ctx, " \
    "max_rps, weight, share_scope, encrypt_at_rest, retrieval_enabled, kek_id, adapter_id, max_tokens, max_n, " \
    "max_grammar_bytes, grammar_ms) " \
    "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16) ON CONFLICT (tenant_id) DO UPDATE " \
    "SET max_store_bytes = EXCLUDED.max_store_bytes, max_sessions = EXCLUDED.max_sessions, " \
    "max_resident_slots = EXCLUDED.max_resident_slots, max_ctx = EXCLUDED.max_ctx, " \
    "max_rps = EXCLUDED.max_rps, weight = EXCLUDED.weight, share_scope = EXCLUDED.share_scope, " \
    "encrypt_at_rest = EXCLUDED.encrypt_at_rest, retrieval_enabled = EXCLUDED.retrieval_enabled, " \
    "kek_id = EXCLUDED.kek_id, adapter_id = EXCLUDED.adapter_id, max_tokens = EXCLUDED.max_tokens, " \
    "max_n = EXCLUDED.max_n, max_grammar_bytes = EXCLUDED.max_grammar_bytes, grammar_ms = EXCLUDED.grammar_ms;"

#define QML_SQL_TENANT_USAGE \
    "SELECT (SELECT COUNT(*) FROM qml_session WHERE tenant_id = $1), " \
    "(SELECT COALESCE(SUM(g.payload_bytes), 0) " \
    "FROM qml_iskv_segment g JOIN qml_session s ON s.owner_hash = g.owner_hash " \
    "WHERE s.tenant_id = $1 AND g.state = 1);"

#define QML_SQL_TRIM_LOG_DELETE "DELETE FROM qml_token_log WHERE owner_hash = $1 AND pos >= $2 AND pos < $3;"

#define QML_SQL_TRIM_LOG_SHIFT_NEG "UPDATE qml_token_log SET pos = -(pos - $4) - 1 WHERE owner_hash = $1 AND pos >= $3;"

#define QML_SQL_TRIM_LOG_SHIFT_POS "UPDATE qml_token_log SET pos = -pos - 1 WHERE owner_hash = $1 AND pos < 0;"

#define QML_SQL_TRIM_SESSION \
    "UPDATE qml_session SET n_tokens = n_tokens - $4, last_pos = last_pos - $4, version = version + 1 " \
    "WHERE owner_hash = $1;"

// forget (mo_forget_turns, mo_block_delete_archive)
#define QML_SQL_FORGET_ARCHIVE_SEQS "SELECT arch_seq FROM qml_token_archive WHERE owner_hash = $1 AND turn_no = $2;"
#define QML_SQL_FORGET_FTS_RANGES "SELECT arch_seq, n_tokens FROM qml_archive_fts WHERE tag = $1;"
#define QML_SQL_FORGET_FTS_DELETE "DELETE FROM qml_archive_fts WHERE tag = $1 AND arch_seq = $2;"
#define QML_SQL_FORGET_ARCHIVE_DELETE "DELETE FROM qml_token_archive WHERE owner_hash = $1 AND turn_no = $2;"
#define QML_SQL_FORGET_ARCHIVE_VEC_DELETE "DELETE FROM qml_archive_vec WHERE owner_hash = $1 AND arch_seq = $2;"
#define QML_SQL_FORGET_ARCHIVE_RANGE \
    "SELECT arch_seq, token_id, turn_no, role FROM qml_token_archive WHERE owner_hash = $1 AND arch_seq >= $2 " \
    "AND arch_seq < $3 ORDER BY arch_seq;"
#define QML_SQL_FORGET_MEMORY_FTS_DELETE \
    "DELETE FROM qml_memory_fts WHERE mem_id IN (SELECT mem_id FROM qml_memory WHERE owner_hash = $1 AND turn_no = $2);"
#define QML_SQL_FORGET_MEMORY_DELETE "DELETE FROM qml_memory WHERE owner_hash = $1 AND turn_no = $2;"
#define QML_SQL_BLOCK_DELETE_ARCHIVE "DELETE FROM qml_token_block WHERE owner_hash = $1 AND kind = 1;"

// segment MAC (mo_seg_mac_put / mo_seg_mac_get)
#define QML_SQL_SEG_MAC_PUT "UPDATE qml_iskv_segment SET mac = $1 WHERE owner_hash = $2 AND seg_id = $3;"
#define QML_SQL_SEG_MAC_GET "SELECT mac FROM qml_iskv_segment WHERE owner_hash = $1 AND seg_id = $2;"

// audit link at a sequence (mo_audit_head)
#define QML_SQL_AUDIT_AT "SELECT seq, hash FROM qml_audit WHERE seq = $1;"


//------------------------------------------------------------
//Func : QML_SQL_LOG_ROW_AT / QML_SQL_ARCHIVE_ROW_AT
//the first row at or after a position (turn_span, turn_rows: turn numbers grow with the position); ?1 owner_hash ?2 pos
//------------------------------------------------------------
#define QML_SQL_LOG_ROW_AT "SELECT pos, turn_no FROM qml_token_log WHERE owner_hash = $1 AND pos >= $2 ORDER BY pos LIMIT 1;"
#define QML_SQL_ARCHIVE_ROW_AT                                                                                  \
    "SELECT arch_seq, turn_no FROM qml_token_archive WHERE owner_hash = $1 AND arch_seq >= $2 ORDER BY arch_seq LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_LAST / QML_SQL_ARCHIVE_LAST
//the last row (its position and turn); ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_LAST "SELECT pos, turn_no FROM qml_token_log WHERE owner_hash = $1 ORDER BY pos DESC LIMIT 1;"
#define QML_SQL_ARCHIVE_LAST "SELECT arch_seq, turn_no FROM qml_token_archive WHERE owner_hash = $1 ORDER BY arch_seq DESC LIMIT 1;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_RANGE / QML_SQL_ARCHIVE_RANGE
//rows of a position range [?2, ?3) in order; ?1 owner_hash
//------------------------------------------------------------
#define QML_SQL_LOG_RANGE                                                                                       \
    "SELECT pos, token_id, turn_no, role, flags FROM qml_token_log WHERE owner_hash = $1 AND pos >= $2 AND pos < $3 ORDER BY pos;"
#define QML_SQL_ARCHIVE_RANGE                                                                                   \
    "SELECT arch_seq, token_id, turn_no, role FROM qml_token_archive WHERE owner_hash = $1 AND arch_seq >= $2 AND arch_seq < $3 " \
    "ORDER BY arch_seq;"

//------------------------------------------------------------
//Func : QML_SQL_LOG_ROW_BEFORE / QML_SQL_ARCHIVE_ROW_BEFORE
//the last row before a position (turn_near); ?1 owner_hash ?2 pos
//------------------------------------------------------------
#define QML_SQL_LOG_ROW_BEFORE "SELECT pos, turn_no FROM qml_token_log WHERE owner_hash = $1 AND pos < $2 ORDER BY pos DESC LIMIT 1;"
#define QML_SQL_ARCHIVE_ROW_BEFORE                                                                              \
    "SELECT arch_seq, turn_no FROM qml_token_archive WHERE owner_hash = $1 AND arch_seq < $2 ORDER BY arch_seq DESC LIMIT 1;"

//------------------------------------------------------------
//Func : PostgreSQL-only statements (qml_pg_store.cpp): no SQLite counterpart
//------------------------------------------------------------
// one turn's rows in one INSERT: arrays as text ('{1,2,...}') unnested; log: $1 owner_hash, $2 pos[], $3 token_id[],
// $4 turn_no[], $5 role[], $6 flags[]; archive: $1 owner_hash, $2 arch_seq[], $3 token_id[], $4 turn_no[], $5 role[],
// $6 archived_at
#define QML_PG_SQL_LOG_APPEND_ROWS                                                                              \
    "INSERT INTO qml_token_log (owner_hash, pos, seq_id, token_id, turn_no, role, flags) "                       \
    "SELECT $1, unnest($2::bigint[]), 0, unnest($3::bigint[]), unnest($4::bigint[]), unnest($5::bigint[]), "     \
    "unnest($6::bigint[]);"
#define QML_PG_SQL_ARCHIVE_APPEND_ROWS                                                                          \
    "INSERT INTO qml_token_archive (owner_hash, arch_seq, token_id, turn_no, role, archived_at) "                \
    "SELECT $1, unnest($2::bigint[]), unnest($3::bigint[]), unnest($4::bigint[]), unnest($5::bigint[]), $6;"

// archive search of one session: $1 tag, $2 limit; with terms $3 (websearch syntax, ts_rank_cd; BM25 in SQLite)
#define QML_PG_SQL_ARCHIVE_SEARCH_ALL                                                                           \
    "SELECT 0, arch_seq, n_tokens, turn_no FROM qml_archive_fts WHERE tag = $1 ORDER BY arch_seq LIMIT $2;"
#define QML_PG_SQL_ARCHIVE_SEARCH_TERMS                                                                         \
    "SELECT ts_rank_cd(tsv, q), arch_seq, n_tokens, turn_no FROM qml_archive_fts, "                              \
    "websearch_to_tsquery('simple', $3) q WHERE tag = $1 AND tsv @@ q ORDER BY 1 DESC LIMIT $2;"

// memory rows of one scope by words: $1 tag, $2 terms (to_tsquery expression, tsquery_of), $3 limit
#define QML_PG_SQL_MEMORY_LEX                                                                                   \
    "SELECT mem_id FROM qml_memory_fts, to_tsquery('simple', $2) q WHERE tag = $1 AND tsv @@ q "                  \
    "ORDER BY ts_rank_cd(tsv, q) DESC, mem_id LIMIT $3;"

// memory rows of one session by words (the session applied before the limit): $1 tag, $2 terms, $3 limit, $4 owner_hash
#define QML_PG_SQL_MEMORY_LEX_IN                                                                                \
    "SELECT f.mem_id FROM qml_memory_fts f JOIN qml_memory r ON r.mem_id = f.mem_id, "                            \
    "to_tsquery('simple', $2) q WHERE f.tag = $1 AND r.owner_hash = $4 AND f.tsv @@ q "                           \
    "ORDER BY ts_rank_cd(f.tsv, q) DESC, f.mem_id LIMIT $3;"

// transactions: a write takes the transaction advisory lock (one writer at a time, as SQLite's BEGIN IMMEDIATE)
#define QML_PG_SQL_BEGIN "BEGIN;"
#define QML_PG_SQL_WRITE_LOCK "SELECT pg_advisory_xact_lock(" QML_PG_ADVISORY_KEY ");"
#define QML_PG_SQL_BEGIN_WRITE QML_PG_SQL_BEGIN " " QML_PG_SQL_WRITE_LOCK
#define QML_PG_SQL_COMMIT "COMMIT;"
#define QML_PG_SQL_ROLLBACK "ROLLBACK;"
#define QML_PG_SQL_COMMIT_TAG "COMMIT"   // PQcmdStatus of a COMMIT that committed (a failed transaction reports ROLLBACK)

// schema version (qml_meta): present, read, recorded
#define QML_PG_SQL_HAS_META "SELECT to_regclass('qml_meta') IS NOT NULL;"
#define QML_PG_SQL_SCHEMA_VERSION_GET "SELECT v FROM qml_meta WHERE k = 'schema_version';"
#define QML_PG_SQL_SCHEMA_VERSION_SET                                                                           \
    "INSERT INTO qml_meta (k, v) VALUES ('schema_version', '" QML_SQL_STR(QML_PG_SCHEMA_VERSION) "') "            \
    "ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v; COMMIT;"

// control commands: the connection that waits for them (trigger pg_notify, qml_pg_schema.h)
#define QML_PG_SQL_LISTEN_CONTROL "LISTEN qml_control;"

// questions by SQL (12 = QML_CMD_CHAT; tables, rights and procedures: QML_PG_DDL_REQUEST), as in qml_sqlite_sql.h
#define QML_SQL_REQUEST_NEXT                                                                                    \
    "SELECT cmd_id FROM qml_control_cmd WHERE status = 0 AND cmd_type = 12 AND target_node IN ($1, 0) "          \
    "AND target_pid IN ($2, 0) ORDER BY cmd_id LIMIT $3;"
#define QML_SQL_REQUEST_GET                                                                                     \
    "SELECT tenant_id, user_id, session_id, text, max_tokens, temperature, think, rig_off, stream "             \
    "FROM qml_request WHERE cmd_id = $1;"
#define QML_SQL_REQUEST_CLAIM "UPDATE qml_control_cmd SET status = 1, target_pid = $1 WHERE cmd_id = $2 AND status = 0;"
#define QML_SQL_REQUEST_CLAIMED "SELECT cmd_id, target_pid FROM qml_control_cmd WHERE status = 1 AND cmd_type = 12;"
#define QML_SQL_REQUEST_PUT                                                                                     \
    "UPDATE qml_request SET session_id = $1, reply = $2, error = $3, n_prompt = $4, n_generated = $5, "         \
    "n_restored = $6, n_archived = $7, n_injected = $8 WHERE cmd_id = $9;"
#define QML_SQL_REQUEST_PART                                                                                    \
    "INSERT INTO qml_request_part (cmd_id, seq, text) SELECT $1, $2, $3 "                                       \
    "WHERE EXISTS (SELECT 1 FROM qml_request WHERE cmd_id = $1);"
#define QML_SQL_REQUEST_WANTED "SELECT 1 FROM qml_request WHERE cmd_id = $1;"
#define QML_SQL_REQUEST_LOST                                                                                    \
    "UPDATE qml_request SET error = 'the engine stopped before the answer was written' WHERE cmd_id = $1;"
#define QML_SQL_SESSION_DEL_REQUEST "DELETE FROM qml_request WHERE tenant_id = $1 AND user_id = $2 AND session_id = $3;"
// rows of a CALL (kind 1, 2) that has ended without them: its lock is free. One question ($1), all of them
#define QML_PG_SQL_REQUEST_LEFT "DELETE FROM qml_request WHERE kind <> 0 AND pg_try_advisory_xact_lock(tableoid::integer, (cmd_id & 2147483647)::int)"
#define QML_PG_SQL_REQUEST_LEFT_ONE QML_PG_SQL_REQUEST_LEFT " AND cmd_id = $1;"
#define QML_PG_SQL_REQUEST_LEFT_ALL QML_PG_SQL_REQUEST_LEFT ";"

// commits that do not wait for the disk (pg_sync_full)
#define QML_PG_SQL_SYNC_OFF "SET synchronous_commit = off;"
#define QML_PG_SQL_SYNC_DEFAULT "SET synchronous_commit TO DEFAULT;"

// connection setup (qml_pg_connect): notices off; the store's schema (created when missing) as search_path, quoted
// ("%s" = schema name); the statement timeout ("%d" = ms)
#define QML_PG_SQL_QUIET "SET client_min_messages = warning;"
#define QML_PG_SQL_SCHEMA_FMT " CREATE SCHEMA IF NOT EXISTS \"%s\"; SET search_path = \"%s\";"
#define QML_PG_SQL_TIMEOUT_FMT " SET statement_timeout = %d;"

#endif // QML_PG_SQL_H
