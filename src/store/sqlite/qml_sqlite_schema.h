// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/sqlite/qml_sqlite_schema.h
//
// DDL of the meta store. Carried over from qml-router
// storage/sqlite/qml_session_schema.h, with these changes:
//   - key: session_id TEXT  ->  owner_hash INTEGER (qml_identity_t.hash)
//          plus tenant_id / user_id / agent_id / session_id columns
//   - per-engine _ext tables (llama / vllm / sglang) and the single
//     per-session blob are replaced by the I-SKV segment index
//     (qml_iskv_segment): one row per CHECKPOINT / DELTA / REF segment
//   - new tables: qml_tenant, qml_session_key, qml_audit
//   - token log carries turn_no / role / flags (TAWT and RIG need turns)
// Schema text only, no logic. The PostgreSQL dialect of the same tables
// is store/postgres/qml_pg_schema.h; keep both in step (same table and
// column names, same meaning).
// uint64 hashes (owner_hash, node_id) are stored as the signed 64-bit
// reinterpretation (SQLite INTEGER / PostgreSQL BIGINT are signed).

#ifndef QML_SQLITE_SCHEMA_H
#define QML_SQLITE_SCHEMA_H

#define QML_SCHEMA_VERSION 16  // 2: qml_session.chat_fixed_day / chat_last_day; 3: qml_memory (RIG index);
                               // 4: qml_conv (prefix caching of standard clients);
                               // 5: sealed -> encrypted, seal_at_rest -> encrypt_at_rest (column names);
                               // 6: qml_token_block (token log / archive of sessions with the encryption option);
                               // 7: qml_session_title (chat titles of the QML API);
                               // 8: qml_tenant_doc (per-tenant JSON documents: tool policy);
                               // 9: qml_conv.set_us (two sessions with the same messages: the last one set wins);
                               // 10: qml_iskv_segment.mac (keyed MAC of sessions without the encryption option);
                               // 11: qml_tenant generation caps (max_tokens, max_n, max_grammar_bytes, grammar_ms);
                               // 12: qml_session.vocab_fp (tokenizer of the token log);
                               // 13: qml_rig_segment (segment starts of --rig-segments);
                               // 14: qml_image (images of a session's rows);
                               // 15: qml_request (questions by SQL);
                               // 16: qml_request.stream, qml_request_part (answers read while they are written)

//------------------------------------------------------------
//Func : QML_DDL_CREATE_TENANT
//row = qml_tenant_policy_t
//------------------------------------------------------------
#define QML_DDL_CREATE_TENANT                                           \
    "CREATE TABLE IF NOT EXISTS qml_tenant ("                           \
    "  tenant_id          TEXT    PRIMARY KEY,"                         \
    "  max_store_bytes    INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_sessions       INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_resident_slots INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_ctx            INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_rps            INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_tokens         INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_n              INTEGER NOT NULL DEFAULT 0,"                  \
    "  max_grammar_bytes  INTEGER NOT NULL DEFAULT 0,"                  \
    "  grammar_ms         INTEGER NOT NULL DEFAULT 0,"                  \
    "  weight             INTEGER NOT NULL DEFAULT 1,"                  \
    "  share_scope        INTEGER NOT NULL DEFAULT 0,"                  \
    "  encrypt_at_rest    INTEGER NOT NULL DEFAULT 0,"                  \
    "  retrieval_enabled  INTEGER NOT NULL DEFAULT 1,"                  \
    "  kek_id             BLOB,"                                        \
    "  adapter_id         TEXT    NOT NULL DEFAULT ''"                  \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_SESSION
//row = qml_session_meta_t
//------------------------------------------------------------
#define QML_DDL_CREATE_SESSION                                          \
    "CREATE TABLE IF NOT EXISTS qml_session ("                          \
    "  owner_hash    INTEGER PRIMARY KEY,"                              \
    "  tenant_id     TEXT    NOT NULL,"                                 \
    "  user_id       TEXT    NOT NULL,"                                 \
    "  agent_id      TEXT    NOT NULL DEFAULT '',"                      \
    "  session_id    TEXT    NOT NULL,"                                 \
    "  n_tokens      INTEGER NOT NULL DEFAULT 0,"                       \
    "  version       INTEGER NOT NULL DEFAULT 0,"                       \
    "  last_pos      INTEGER NOT NULL DEFAULT -1,"                      \
    "  last_token    INTEGER NOT NULL DEFAULT -1,"                      \
    "  seq_id        INTEGER NOT NULL DEFAULT 0,"                       \
    "  kv_tokens     INTEGER NOT NULL DEFAULT 0,"                       \
    "  kv_bytes      INTEGER NOT NULL DEFAULT 0,"                       \
    "  n_segments    INTEGER NOT NULL DEFAULT 0,"                       \
    "  last_seg_id   INTEGER NOT NULL DEFAULT 0,"                       \
    "  engine        INTEGER NOT NULL DEFAULT 3,"                       \
    "  state         INTEGER NOT NULL DEFAULT 0,"                       \
    "  owner_node    INTEGER NOT NULL DEFAULT 0,"                       \
    "  owner_pid     INTEGER NOT NULL DEFAULT 0,"                       \
    "  lock_state    INTEGER NOT NULL DEFAULT 0,"                       \
    "  lock_epoch    INTEGER NOT NULL DEFAULT 0,"                       \
    "  lease_until_ms INTEGER NOT NULL DEFAULT 0,"                      \
    "  share_scope   INTEGER NOT NULL DEFAULT 0,"                       \
    "  encrypted     INTEGER NOT NULL DEFAULT 0,"                       \
    "  template_id   TEXT    NOT NULL DEFAULT '',"                      \
    "  chat_fixed_day INTEGER NOT NULL DEFAULT 0,"                      \
    "  chat_last_day INTEGER NOT NULL DEFAULT 0,"                       \
    "  vocab_fp      BLOB,"                                             \
    "  created_at    INTEGER NOT NULL,"                                 \
    "  updated_at    INTEGER NOT NULL,"                                 \
    "  UNIQUE (tenant_id, user_id, agent_id, session_id)"                         \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_SESSION_COUNTER
//next session number per (tenant, user, agent); never decreases, so a
//deleted session's number is not reused
//------------------------------------------------------------
#define QML_DDL_CREATE_SESSION_COUNTER                                  \
    "CREATE TABLE IF NOT EXISTS qml_session_counter ("                  \
    "  tenant_id TEXT    NOT NULL,"                                     \
    "  user_id   TEXT    NOT NULL,"                                     \
    "  agent_id  TEXT    NOT NULL DEFAULT '',"                          \
    "  next_seq  INTEGER NOT NULL,"                                     \
    "  PRIMARY KEY (tenant_id, user_id, agent_id)"                      \
    ") WITHOUT ROWID;"
#define QML_DDL_CREATE_SESSION_TENANT_IDX                               \
    "CREATE INDEX IF NOT EXISTS idx_session_tenant "                    \
    "ON qml_session (tenant_id, updated_at);"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_ISKV_SEGMENT
//row = qml_iskv_segment_t. the chain of a session is the READY rows
//ordered by pos0, linked by parent_seg_id. config = qml_kv_config_t bytes
//(copied from the QKVF header) so validation runs without reading LMDB.
//------------------------------------------------------------
#define QML_DDL_CREATE_ISKV_SEGMENT                                     \
    "CREATE TABLE IF NOT EXISTS qml_iskv_segment ("                     \
    "  owner_hash      INTEGER NOT NULL,"                               \
    "  seg_id          INTEGER NOT NULL,"                               \
    "  parent_seg_id   INTEGER NOT NULL DEFAULT 0,"                     \
    "  ref_owner_hash  INTEGER NOT NULL DEFAULT 0,"                     \
    "  ref_seg_id      INTEGER NOT NULL DEFAULT 0,"                     \
    "  kind            INTEGER NOT NULL,"                               \
    "  state           INTEGER NOT NULL DEFAULT 0,"                     \
    "  session_version INTEGER NOT NULL,"                               \
    "  pos0            INTEGER NOT NULL,"                               \
    "  n_tokens        INTEGER NOT NULL,"                               \
    "  turn_first      INTEGER NOT NULL DEFAULT 0,"                     \
    "  turn_last       INTEGER NOT NULL DEFAULT 0,"                     \
    "  payload_bytes   INTEGER NOT NULL DEFAULT 0,"                     \
    "  n_chunks        INTEGER NOT NULL DEFAULT 0,"                     \
    "  ref_count       INTEGER NOT NULL DEFAULT 0,"                     \
    "  encrypted       INTEGER NOT NULL DEFAULT 0,"                     \
    "  config          BLOB    NOT NULL,"                               \
    "  qtf_digest      BLOB    NOT NULL,"                               \
    "  created_us      INTEGER NOT NULL,"                               \
    "  last_used_us    INTEGER NOT NULL,"                               \
    "  mac             BLOB,"                                           \
    "  PRIMARY KEY (owner_hash, seg_id)"                                \
    ") WITHOUT ROWID;"

#define QML_DDL_CREATE_ISKV_CHAIN_IDX                                   \
    "CREATE INDEX IF NOT EXISTS idx_iskv_chain "                        \
    "ON qml_iskv_segment (owner_hash, state, pos0);"

#define QML_DDL_CREATE_ISKV_LRU_IDX                                     \
    "CREATE INDEX IF NOT EXISTS idx_iskv_lru "                          \
    "ON qml_iskv_segment (last_used_us);"

#define QML_DDL_CREATE_ISKV_REF_IDX                                     \
    "CREATE INDEX IF NOT EXISTS idx_iskv_ref "                          \
    "ON qml_iskv_segment (ref_owner_hash, ref_seg_id);"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_TOKEN_LOG
//row = qml_token_rec_t (QTF row form). the canonical session state.
//------------------------------------------------------------
#define QML_DDL_CREATE_TOKEN_LOG                                        \
    "CREATE TABLE IF NOT EXISTS qml_token_log ("                        \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  pos        INTEGER NOT NULL,"                                    \
    "  seq_id     INTEGER NOT NULL DEFAULT 0,"                          \
    "  token_id   INTEGER NOT NULL,"                                    \
    "  turn_no    INTEGER NOT NULL DEFAULT 0,"                          \
    "  role       INTEGER NOT NULL DEFAULT 0,"                          \
    "  flags      INTEGER NOT NULL DEFAULT 0,"                          \
    "  PRIMARY KEY (owner_hash, pos, seq_id)"                           \
    ") WITHOUT ROWID;"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_TOKEN_ARCHIVE
//turns moved out of the live window by TAWT or a context limit.
//history survives here although the KV no longer covers it.
//------------------------------------------------------------
#define QML_DDL_CREATE_TOKEN_ARCHIVE                                    \
    "CREATE TABLE IF NOT EXISTS qml_token_archive ("                    \
    "  owner_hash  INTEGER NOT NULL,"                                   \
    "  arch_seq    INTEGER NOT NULL,"                                   \
    "  token_id    INTEGER NOT NULL,"                                   \
    "  turn_no     INTEGER NOT NULL DEFAULT 0,"                         \
    "  role        INTEGER NOT NULL DEFAULT 0,"                         \
    "  archived_at INTEGER NOT NULL,"                                   \
    "  PRIMARY KEY (owner_hash, arch_seq)"                              \
    ") WITHOUT ROWID;"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_ARCHIVE_FTS
//FTS5 index over archived turns (one row per turn), scoped by owner tag.
//search is always "tag:<owner_hash hex> AND (<query>)" so one session
//never reads another's archive.
//------------------------------------------------------------
#define QML_DDL_CREATE_ARCHIVE_FTS                                      \
    "CREATE VIRTUAL TABLE IF NOT EXISTS qml_archive_fts USING fts5 ("   \
    "  tag, body, turn_no UNINDEXED, arch_seq UNINDEXED,"               \
    "  n_tokens UNINDEXED"                                              \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_ARCHIVE_VEC
//embedding per archived turn (semantic supplement of RIG)
//------------------------------------------------------------
#define QML_DDL_CREATE_ARCHIVE_VEC                                      \
    "CREATE TABLE IF NOT EXISTS qml_archive_vec ("                      \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  arch_seq   INTEGER NOT NULL,"                                    \
    "  dim        INTEGER NOT NULL,"                                    \
    "  vec        BLOB    NOT NULL,"                                    \
    "  PRIMARY KEY (owner_hash, arch_seq)"                              \
    ") WITHOUT ROWID;"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_SESSION_KEY
//row = qml_session_key_t
//------------------------------------------------------------
#define QML_DDL_CREATE_SESSION_KEY                                      \
    "CREATE TABLE IF NOT EXISTS qml_session_key ("                      \
    "  owner_hash  INTEGER PRIMARY KEY,"                                \
    "  key_version INTEGER NOT NULL,"                                   \
    "  kek_id      BLOB    NOT NULL,"                                   \
    "  wrapped_dek BLOB    NOT NULL,"                                   \
    "  created_at  INTEGER NOT NULL,"                                   \
    "  revoked_at  INTEGER NOT NULL DEFAULT 0"                          \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_CONTROL_CMD
//row = qml_control_cmd_t
//------------------------------------------------------------
#define QML_DDL_CREATE_CONTROL_CMD                                      \
    "CREATE TABLE IF NOT EXISTS qml_control_cmd ("                      \
    "  cmd_id       INTEGER PRIMARY KEY AUTOINCREMENT,"                 \
    "  target_node  INTEGER NOT NULL DEFAULT 0,"                        \
    "  target_pid   INTEGER NOT NULL,"                                  \
    "  cmd_type     INTEGER NOT NULL,"                                  \
    "  status       INTEGER NOT NULL DEFAULT 0,"                        \
    "  target_hash  INTEGER NOT NULL DEFAULT 0,"                        \
    "  target_key   TEXT    NOT NULL DEFAULT '',"                       \
    "  dest_key     TEXT    NOT NULL DEFAULT '',"                       \
    "  issuer       TEXT    NOT NULL DEFAULT '',"                       \
    "  result       INTEGER NOT NULL DEFAULT 0,"                        \
    "  created_at   INTEGER NOT NULL,"                                  \
    "  finished_at  INTEGER NOT NULL DEFAULT 0"                         \
    ");"

#define QML_DDL_CREATE_CONTROL_CMD_IDX                                  \
    "CREATE INDEX IF NOT EXISTS idx_control_cmd_pending "               \
    "ON qml_control_cmd (target_node, target_pid, status);"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_AUDIT
//row = qml_audit_rec_t (hash chain)
//------------------------------------------------------------
#define QML_DDL_CREATE_AUDIT                                            \
    "CREATE TABLE IF NOT EXISTS qml_audit ("                            \
    "  seq        INTEGER PRIMARY KEY,"                                 \
    "  ts_us      INTEGER NOT NULL,"                                    \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  actor_hash INTEGER NOT NULL,"                                    \
    "  event      INTEGER NOT NULL,"                                    \
    "  result     INTEGER NOT NULL,"                                    \
    "  prev_hash  BLOB    NOT NULL,"                                    \
    "  hash       BLOB    NOT NULL"                                     \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_MEMORY
//RIG index: one row per turn pair of a user (scope = tenant::user::agent), across sessions
//------------------------------------------------------------
#define QML_DDL_CREATE_MEMORY                                           \
    "CREATE TABLE IF NOT EXISTS qml_memory ("                           \
    "  mem_id     INTEGER PRIMARY KEY AUTOINCREMENT,"                   \
    "  scope_hash INTEGER NOT NULL,"                                    \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  turn_no    INTEGER NOT NULL,"                                    \
    "  created_us INTEGER NOT NULL,"                                    \
    "  text       TEXT    NOT NULL,"                                    \
    "  dim        INTEGER NOT NULL DEFAULT 0,"                          \
    "  vec        BLOB"                                                 \
    ");"                                                                \
    "CREATE INDEX IF NOT EXISTS idx_memory_scope ON qml_memory (scope_hash, dim);" \
    "CREATE INDEX IF NOT EXISTS idx_memory_owner ON qml_memory (owner_hash);"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_RIG_SEGMENT
//segment starts of a session's RIG rows: a row each time a counter word (label, "shift") takes a new value in the user
//text; a segment runs to the next row of the same label
//------------------------------------------------------------
#define QML_DDL_CREATE_RIG_SEGMENT                                      \
    "CREATE TABLE IF NOT EXISTS qml_rig_segment ("                      \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  label      TEXT    NOT NULL,"                                    \
    "  value      TEXT    NOT NULL,"                                    \
    "  first_turn INTEGER NOT NULL,"                                    \
    "  first_us   INTEGER NOT NULL,"                                    \
    "  PRIMARY KEY (owner_hash, label, first_turn)"                     \
    ");"

//------------------------------------------------------------
//images of a session's rows (qml_serve --vision): one row per image, row0 its first row counted from its turn's first row
//(TAWT renumbers the log, not a turn's rows among themselves), the k-th of a turn by row0 order; attach_id names the
//attachment the encoder reads again
//------------------------------------------------------------
#define QML_DDL_CREATE_IMAGE                                            \
    "CREATE TABLE IF NOT EXISTS qml_image ("                            \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  turn_no    INTEGER NOT NULL,"                                    \
    "  row0       INTEGER NOT NULL,"                                    \
    "  n_rows     INTEGER NOT NULL,"                                    \
    "  nx         INTEGER NOT NULL,"                                    \
    "  ny         INTEGER NOT NULL,"                                    \
    "  attach_id  TEXT    NOT NULL,"                                    \
    "  PRIMARY KEY (owner_hash, turn_no, row0)"                         \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_MEMORY_FTS
//lexical form of each memory row (rowid = mem_id); tag = scope, so a query stays in its user
//------------------------------------------------------------
#define QML_DDL_CREATE_MEMORY_FTS                                       \
    "CREATE VIRTUAL TABLE IF NOT EXISTS qml_memory_fts USING fts5 ("    \
    "  tag, body, tokenize = 'porter unicode61'"                        \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_CONV
//prefix caching of standard clients (whole message list on every request): the hash of the
//messages a session holds now -> the session (one row per session, replaced every turn)
//------------------------------------------------------------
#define QML_DDL_CREATE_CONV                                             \
    "CREATE TABLE IF NOT EXISTS qml_conv ("                             \
    "  owner_hash INTEGER PRIMARY KEY,"                                 \
    "  scope_hash INTEGER NOT NULL,"                                    \
    "  conv_key   INTEGER NOT NULL,"                                    \
    "  session_id TEXT    NOT NULL,"                                    \
    "  set_us     INTEGER NOT NULL DEFAULT 0"                           \
    ");"                                                                \
    "CREATE INDEX IF NOT EXISTS idx_conv_key ON qml_conv (scope_hash, conv_key);"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_SESSION_TITLE
//chat title of a session (QML API): its own table, so the session row upserts never touch it;
//deleted with the session
//------------------------------------------------------------
#define QML_DDL_CREATE_SESSION_TITLE                                    \
    "CREATE TABLE IF NOT EXISTS qml_session_title ("                    \
    "  owner_hash INTEGER PRIMARY KEY,"                                 \
    "  title      TEXT    NOT NULL,"                                    \
    "  title_at   INTEGER NOT NULL"                                     \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_TENANT_DOC
//per-tenant JSON documents by kind ("tools": tool policy, engine/tools/qml_tool_gate.h)
//------------------------------------------------------------
#define QML_DDL_CREATE_TENANT_DOC                                       \
    "CREATE TABLE IF NOT EXISTS qml_tenant_doc ("                       \
    "  tenant_id  TEXT    NOT NULL,"                                    \
    "  kind       TEXT    NOT NULL,"                                    \
    "  body       TEXT    NOT NULL,"                                    \
    "  updated_at INTEGER NOT NULL,"                                    \
    "  PRIMARY KEY (tenant_id, kind)"                                   \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_TOKEN_BLOCK
//token log (kind 0) and archive (kind 1) of a session with the encryption option: each append
//is one block of qml_token_rec_t rows encrypted under the session DEK (security/qml_keyring.h);
//seq0 = first position (log) / archive sequence (archive), n = rows. Such a session has no
//qml_token_log / qml_token_archive / qml_archive_fts rows.
//------------------------------------------------------------
#define QML_DDL_CREATE_TOKEN_BLOCK                                      \
    "CREATE TABLE IF NOT EXISTS qml_token_block ("                      \
    "  owner_hash INTEGER NOT NULL,"                                    \
    "  kind       INTEGER NOT NULL,"                                    \
    "  seq0       INTEGER NOT NULL,"                                    \
    "  n          INTEGER NOT NULL,"                                    \
    "  body       BLOB    NOT NULL,"                                    \
    "  PRIMARY KEY (owner_hash, kind, seq0)"                            \
    ") WITHOUT ROWID;"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_REQUEST
//a question by SQL: any process inserts the row and a PENDING qml_control_cmd row (QML_CMD_CHAT) of the same id in one
//transaction; the engine writes the answer into it
//------------------------------------------------------------
#define QML_DDL_CREATE_REQUEST                                          \
    "CREATE TABLE IF NOT EXISTS qml_request ("                          \
    "  cmd_id      INTEGER PRIMARY KEY,"                                \
    "  tenant_id   TEXT    NOT NULL,"                                   \
    "  user_id     TEXT    NOT NULL,"                                   \
    "  session_id  TEXT    NOT NULL DEFAULT '',"                        \
    "  text        TEXT    NOT NULL,"                                   \
    "  max_tokens  INTEGER NOT NULL DEFAULT 0,"                         \
    "  temperature REAL    NOT NULL DEFAULT 0,"                         \
    "  think       INTEGER NOT NULL DEFAULT 0,"                         \
    "  rig_off     INTEGER NOT NULL DEFAULT 0,"                         \
    "  reply       TEXT,"                                               \
    "  error       TEXT    NOT NULL DEFAULT '',"                        \
    "  n_prompt    INTEGER NOT NULL DEFAULT 0,"                         \
    "  n_generated INTEGER NOT NULL DEFAULT 0,"                         \
    "  n_restored  INTEGER NOT NULL DEFAULT 0,"                         \
    "  n_archived  INTEGER NOT NULL DEFAULT 0,"                         \
    "  n_injected  INTEGER NOT NULL DEFAULT 0,"                         \
    "  stream      INTEGER NOT NULL DEFAULT 0"                          \
    ");"

//------------------------------------------------------------
//Func : QML_DDL_CREATE_REQUEST_PART
//the pieces of an answer whose question has stream = 1, seq 1, 2, ..: together they are qml_request.reply. They go with their
//question's row
//------------------------------------------------------------
#define QML_DDL_CREATE_REQUEST_PART                                     \
    "CREATE TABLE IF NOT EXISTS qml_request_part ("                     \
    "  cmd_id      INTEGER NOT NULL,"                                   \
    "  seq         INTEGER NOT NULL,"                                   \
    "  text        TEXT    NOT NULL,"                                   \
    "  PRIMARY KEY (cmd_id, seq)"                                       \
    ") WITHOUT ROWID;"                                                  \
    "CREATE TRIGGER IF NOT EXISTS qml_request_part_del "                \
    "AFTER DELETE ON qml_request BEGIN "                                \
    "DELETE FROM qml_request_part WHERE cmd_id = OLD.cmd_id; END;"

//------------------------------------------------------------
//Func : QML_DDL_ALL
//creation order for a new database
//------------------------------------------------------------
#define QML_DDL_ALL                    \
    QML_DDL_CREATE_TENANT              \
    QML_DDL_CREATE_SESSION             \
    QML_DDL_CREATE_SESSION_COUNTER     \
    QML_DDL_CREATE_SESSION_TENANT_IDX  \
    QML_DDL_CREATE_ISKV_SEGMENT        \
    QML_DDL_CREATE_ISKV_CHAIN_IDX      \
    QML_DDL_CREATE_ISKV_LRU_IDX        \
    QML_DDL_CREATE_ISKV_REF_IDX        \
    QML_DDL_CREATE_TOKEN_LOG           \
    QML_DDL_CREATE_TOKEN_ARCHIVE       \
    QML_DDL_CREATE_ARCHIVE_FTS         \
    QML_DDL_CREATE_ARCHIVE_VEC         \
    QML_DDL_CREATE_SESSION_KEY         \
    QML_DDL_CREATE_CONTROL_CMD         \
    QML_DDL_CREATE_CONTROL_CMD_IDX     \
    QML_DDL_CREATE_AUDIT               \
    QML_DDL_CREATE_MEMORY              \
    QML_DDL_CREATE_MEMORY_FTS          \
    QML_DDL_CREATE_RIG_SEGMENT         \
    QML_DDL_CREATE_IMAGE               \
    QML_DDL_CREATE_CONV                \
    QML_DDL_CREATE_TOKEN_BLOCK         \
    QML_DDL_CREATE_SESSION_TITLE       \
    QML_DDL_CREATE_TENANT_DOC          \
    QML_DDL_CREATE_REQUEST             \
    QML_DDL_CREATE_REQUEST_PART

#endif // QML_SQLITE_SCHEMA_H
