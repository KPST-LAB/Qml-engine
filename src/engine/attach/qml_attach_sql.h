// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/attach/qml_attach_sql.h
//
// Schema and statements of the attachment store (engine/attach/qml_attach.cpp): connection pragmas, the
// table att (one row per attached file; the bytes are a file of the attachments directory) and
// every query and DML statement.
// Text only, no logic: every macro is one string literal. Parameters are listed as ?N in binding order.

#ifndef QML_ATTACH_SQL_H
#define QML_ATTACH_SQL_H

//------------------------------------------------------------
//Func : QML_ATT_DDL_ALL
//connection settings and the table (qml_attach_open)
//------------------------------------------------------------
#define QML_ATT_DDL_ALL                                                 \
    "PRAGMA journal_mode = WAL;"                                        \
    "PRAGMA synchronous = NORMAL;"                                      \
    "CREATE TABLE IF NOT EXISTS att ("                                  \
    "  att_id     TEXT    PRIMARY KEY,"                                 \
    "  tenant_id  TEXT    NOT NULL,"                                    \
    "  user_id    TEXT    NOT NULL,"                                    \
    "  agent_id   TEXT    NOT NULL DEFAULT '',"                         \
    "  chat_id    TEXT    NOT NULL DEFAULT '',"                         \
    "  name       TEXT    NOT NULL,"                                    \
    "  mime       TEXT    NOT NULL,"                                    \
    "  bytes      INTEGER NOT NULL,"                                    \
    "  sha256     TEXT    NOT NULL,"                                    \
    "  created_at INTEGER NOT NULL,"                                    \
    "  text       TEXT,"                                                \
    "  text_at    INTEGER NOT NULL DEFAULT 0"                           \
    ");"                                                                \
    "CREATE INDEX IF NOT EXISTS idx_att_owner ON att (tenant_id, user_id, chat_id, created_at);"         \
    "CREATE TABLE IF NOT EXISTS att_member ("                                                        \
    "  tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, can_write INTEGER NOT NULL DEFAULT 0,"        \
    "  PRIMARY KEY (tenant_id, user_id));"                                                         \
    "CREATE TABLE IF NOT EXISTS att_log ("                                                           \
    "  seq INTEGER PRIMARY KEY AUTOINCREMENT, t_us INTEGER NOT NULL, tenant_id TEXT NOT NULL,"      \
    "  actor TEXT NOT NULL, action TEXT NOT NULL, att_id TEXT NOT NULL DEFAULT '',"                \
    "  owner TEXT NOT NULL DEFAULT '', detail TEXT NOT NULL DEFAULT '');"                          \
    "CREATE INDEX IF NOT EXISTS idx_att_log ON att_log (tenant_id, seq);"                            \
    "CREATE TABLE IF NOT EXISTS att_agent ("                                                         \
    "  tenant_id TEXT NOT NULL, agent_id TEXT NOT NULL, att_ids TEXT NOT NULL,"                      \
    "  PRIMARY KEY (tenant_id, agent_id));"                                                          \
    "CREATE TABLE IF NOT EXISTS att_quota ("                                                         \
    "  tenant_id TEXT PRIMARY KEY, max_bytes INTEGER NOT NULL DEFAULT 0,"                            \
    "  max_bytes_user INTEGER NOT NULL DEFAULT 0);"

//------------------------------------------------------------
//Func : QML_ATT_DDL_COLUMNS
//columns added to att after its first layout (2026-10-09): each ALTER is run on its own and
//"duplicate column" ignored, so an older attachments.db opens as it is (its rows: library scope user, no tags)
//------------------------------------------------------------
#define QML_ATT_DDL_COLUMNS                                                                                    \
    { "ALTER TABLE att ADD COLUMN tags TEXT NOT NULL DEFAULT '';",                                             \
      "ALTER TABLE att ADD COLUMN description TEXT NOT NULL DEFAULT '';",                                      \
      "ALTER TABLE att ADD COLUMN updated_at INTEGER NOT NULL DEFAULT 0;",                                     \
      "ALTER TABLE att ADD COLUMN index_state TEXT NOT NULL DEFAULT '';",                                      \
      "ALTER TABLE att ADD COLUMN index_chunks INTEGER NOT NULL DEFAULT 0;",                                   \
      "ALTER TABLE att ADD COLUMN index_at INTEGER NOT NULL DEFAULT 0;",                                       \
      "ALTER TABLE att ADD COLUMN index_error TEXT NOT NULL DEFAULT '';",                                      \
      "ALTER TABLE att ADD COLUMN scope TEXT NOT NULL DEFAULT 'user';",                                        \
      "ALTER TABLE att ADD COLUMN num INTEGER NOT NULL DEFAULT 0;",                                            \
      "ALTER TABLE att ADD COLUMN dek BLOB;" }

//------------------------------------------------------------
//Func : QML_ATT_DDL_NUM
//the file number of the label FILE-n the model sees (unique in a tenant, never given again after a deletion): the last
//number of each tenant, and the lookup by number. Run after QML_ATT_DDL_COLUMNS (the column must exist)
//------------------------------------------------------------
#define QML_ATT_DDL_NUM                                                                                        \
    "CREATE TABLE IF NOT EXISTS att_seq (tenant_id TEXT PRIMARY KEY, last INTEGER NOT NULL);"                  \
    "CREATE INDEX IF NOT EXISTS idx_att_num ON att (tenant_id, num);"

//------------------------------------------------------------
//Func : QML_ATT_SQL_UPDATE
//name, tags, description of one row (NULL keeps the value); ?1 name ?2 tags ?3 description ?4 unix seconds ?5 att_id
//------------------------------------------------------------
#define QML_ATT_SQL_UPDATE                                                                                       \
    "UPDATE att SET name = COALESCE(?1, name), tags = COALESCE(?2, tags), description = COALESCE(?3, description), " \
    "updated_at = ?4 WHERE att_id = ?5;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_INDEX_PUT
//state of the file's reference index (RAG); ?1 state ?2 chunks ?3 unix seconds ?4 error ?5 att_id
//------------------------------------------------------------
#define QML_ATT_SQL_INDEX_PUT "UPDATE att SET index_state = ?1, index_chunks = ?2, index_at = ?3, index_error = ?4 WHERE att_id = ?5;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_FIND_LIST
//a user's attachments with filters, newest first; ?1 tenant ?2 user ?3 chat_id ('' = all) ?4 name part ('' = any)
//?5 MIME prefix ('' = any) ?6 tag ('' = any) ?7 created at or after ?8 created before (0 = no bound)
//?9 cursor created ?10 cursor att_id ('' = first page) ?11 limit ?12 scope (user / tenant / all)
//------------------------------------------------------------
#define QML_ATT_SQL_FIND_LIST                                                                                    \
    "SELECT att_id FROM att WHERE tenant_id = ?1 AND ((?12 IN ('user', 'all') AND scope = 'user' AND user_id = ?2) "  \
    "OR (?12 IN ('tenant', 'all') AND scope = 'tenant')) AND (?3 = '' OR chat_id = ?3) "                        \
    "AND (?4 = '' OR instr(lower(name), lower(?4)) > 0) AND (?5 = '' OR substr(mime, 1, length(?5)) = ?5) "      \
    "AND (?6 = '' OR (',' || tags || ',') LIKE '%,' || ?6 || ',%') AND created_at >= ?7 AND (?8 = 0 OR created_at < ?8) " \
    "AND (?10 = '' OR created_at < ?9 OR (created_at = ?9 AND att_id < ?10)) "                                    \
    "ORDER BY created_at DESC, att_id DESC LIMIT ?11;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_INSERT
//?1 att_id ?2 tenant ?3 user ?4 agent ?5 chat_id ?6 name ?7 mime ?8 bytes ?9 sha256 ?10 created_at ?11 scope ?12 num
//?13 dek (the wrapped DEK of an encrypted file, NULL = plain)
//------------------------------------------------------------
#define QML_ATT_SQL_INSERT                                                                                       \
    "INSERT INTO att (att_id, tenant_id, user_id, agent_id, chat_id, name, mime, bytes, sha256, created_at, scope, num, dek) " \
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_ATT_SQL_FIND
//the owner's attachment with these bytes (a file sent again is the same attachment), or the tenant file with them;
//?1 tenant ?2 user ?3 agent ?4 sha256 ?5 scope
//------------------------------------------------------------
#define QML_ATT_SQL_FIND \
    "SELECT att_id FROM att WHERE tenant_id = ?1 AND sha256 = ?4 AND ((?5 = 'user' AND scope = 'user' AND user_id = ?2 " \
    "AND agent_id = ?3) OR (?5 = 'tenant' AND scope = 'tenant')) LIMIT 1;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_GET
//one row by id; ?1 att_id. Columns: tenant, user, agent, chat_id, name, mime, bytes, sha256, created_at,
//text IS NOT NULL, tags, description, updated_at, text bytes, index_state, index_chunks, index_at, index_error, scope
//------------------------------------------------------------
#define QML_ATT_SQL_GET                                                                                          \
    "SELECT tenant_id, user_id, agent_id, chat_id, name, mime, bytes, sha256, created_at, text IS NOT NULL, "   \
    "tags, description, updated_at, COALESCE(length(text), 0), index_state, index_chunks, index_at, index_error, scope, " \
    "num, dek IS NOT NULL FROM att WHERE att_id = ?;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_LIST
//a user's attachments, newest first; ?1 tenant ?2 user ?3 chat_id ("" = every chat) ?4 limit.
//Columns: att_id, agent, chat_id, name, mime, bytes, sha256, created_at, text IS NOT NULL
//------------------------------------------------------------
#define QML_ATT_SQL_LIST                                                                                         \
    "SELECT att_id, agent_id, chat_id, name, mime, bytes, sha256, created_at, text IS NOT NULL, num FROM att "  \
    "WHERE tenant_id = ?1 AND user_id = ?2 AND (?3 = '' OR chat_id = ?3) ORDER BY created_at DESC LIMIT ?4;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_TEXT_GET
//the extracted text; ?1 att_id
//------------------------------------------------------------
#define QML_ATT_SQL_TEXT_GET "SELECT text FROM att WHERE att_id = ? AND text IS NOT NULL;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_TEXT_PUT
//keeps the extracted text; ?1 text ?2 unix seconds ?3 att_id
//------------------------------------------------------------
#define QML_ATT_SQL_TEXT_PUT "UPDATE att SET text = ?, text_at = ? WHERE att_id = ?;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_DELETE
//?1 att_id
//------------------------------------------------------------
#define QML_ATT_SQL_DELETE "DELETE FROM att WHERE att_id = ?;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_MEMBERS / _MEMBER_GET / _MEMBERS_CLEAR / _MEMBER_PUT
//who may read and write a tenant's shared files; ?1 tenant (?2 user, ?3 can_write)
//------------------------------------------------------------
#define QML_ATT_SQL_MEMBERS "SELECT user_id, can_write FROM att_member WHERE tenant_id = ? ORDER BY user_id;"
#define QML_ATT_SQL_MEMBER_GET "SELECT can_write FROM att_member WHERE tenant_id = ? AND user_id = ?;"
#define QML_ATT_SQL_MEMBERS_CLEAR "DELETE FROM att_member WHERE tenant_id = ?;"
#define QML_ATT_SQL_MEMBER_PUT "INSERT OR REPLACE INTO att_member (tenant_id, user_id, can_write) VALUES (?, ?, ?);"

//------------------------------------------------------------
//Func : QML_ATT_SQL_LOG_PUT / QML_ATT_SQL_LOG_LIST
//the library's change log; put: ?1 t_us ?2 tenant ?3 actor ?4 action ?5 att_id ?6 owner ?7 detail;
//list: ?1 tenant ?2 after seq ?3 owner ('' = every change of the tenant) ?4 limit
//------------------------------------------------------------
#define QML_ATT_SQL_LOG_PUT "INSERT INTO att_log (t_us, tenant_id, actor, action, att_id, owner, detail) VALUES (?, ?, ?, ?, ?, ?, ?);"
#define QML_ATT_SQL_LOG_LIST                                                                                     \
    "SELECT seq, t_us, actor, action, att_id, detail FROM att_log WHERE tenant_id = ?1 AND seq > ?2 "            \
    "AND (?3 = '' OR owner = ?3 OR actor = ?3) ORDER BY seq LIMIT ?4;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_AGENT_GET / _PUT / _DELETE
//an agent's default files (comma-separated attachment ids); ?1 tenant ?2 agent (?3 ids)
//------------------------------------------------------------
#define QML_ATT_SQL_AGENT_GET "SELECT att_ids FROM att_agent WHERE tenant_id = ? AND agent_id = ?;"
#define QML_ATT_SQL_AGENT_PUT "INSERT OR REPLACE INTO att_agent (tenant_id, agent_id, att_ids) VALUES (?, ?, ?);"
#define QML_ATT_SQL_AGENT_DELETE "DELETE FROM att_agent WHERE tenant_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_USAGE
//bytes of the attachments of a tenant (?2 '' = every user) or of one user; ?1 tenant ?2 user
//------------------------------------------------------------
#define QML_ATT_SQL_USAGE "SELECT COALESCE(SUM(bytes), 0) FROM att WHERE tenant_id = ?1 AND (?2 = '' OR (user_id = ?2 AND scope = 'user'));"

//------------------------------------------------------------
//Func : QML_ATT_SQL_QUOTA_GET / _PUT
//a tenant's attachment limits (tenant policy max_attach_bytes, max_attach_bytes_user); ?1 tenant (?2 ?3 limits)
//------------------------------------------------------------
#define QML_ATT_SQL_QUOTA_GET "SELECT max_bytes, max_bytes_user FROM att_quota WHERE tenant_id = ?;"
#define QML_ATT_SQL_QUOTA_PUT "INSERT OR REPLACE INTO att_quota (tenant_id, max_bytes, max_bytes_user) VALUES (?, ?, ?);"

//------------------------------------------------------------
//Func : QML_ATT_SQL_SEQ_NEXT / _GET / _SET, QML_ATT_SQL_BY_NUM, QML_ATT_SQL_UNNUMBERED, QML_ATT_SQL_NUM_SET
//file numbers: the tenant's counter up by one (?1 tenant), read (?1), raised to at least ?2 (?1 tenant); the attachment
//with a number (?1 tenant ?2 num); rows without one (older db), in upload order; set one (?1 num ?2 att_id)
//------------------------------------------------------------
#define QML_ATT_SQL_SEQ_NEXT "INSERT INTO att_seq (tenant_id, last) VALUES (?1, 1) ON CONFLICT(tenant_id) DO UPDATE SET last = last + 1;"
#define QML_ATT_SQL_SEQ_GET "SELECT last FROM att_seq WHERE tenant_id = ?1;"
#define QML_ATT_SQL_SEQ_SET "INSERT INTO att_seq (tenant_id, last) VALUES (?1, ?2) ON CONFLICT(tenant_id) DO UPDATE SET last = MAX(last, ?2);"
#define QML_ATT_SQL_BY_NUM "SELECT att_id FROM att WHERE tenant_id = ?1 AND num = ?2;"
#define QML_ATT_SQL_UNNUMBERED "SELECT att_id, tenant_id FROM att WHERE num = 0 ORDER BY tenant_id, created_at, rowid;"
#define QML_ATT_SQL_NUM_SET "UPDATE att SET num = ?1 WHERE att_id = ?2;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_DEK
//the wrapped DEK of an encrypted file (qml_session_key_t bytes); ?1 att_id
//------------------------------------------------------------
#define QML_ATT_SQL_DEK "SELECT dek FROM att WHERE att_id = ? AND dek IS NOT NULL;"

//------------------------------------------------------------
//Func : QML_ATT_SQL_BEGIN / QML_ATT_SQL_COMMIT / QML_ATT_SQL_ROLLBACK
//write transaction (one writer at a time)
//------------------------------------------------------------
#define QML_ATT_SQL_BEGIN "BEGIN IMMEDIATE;"
#define QML_ATT_SQL_COMMIT "COMMIT;"
#define QML_ATT_SQL_ROLLBACK "ROLLBACK;"

#endif // QML_ATTACH_SQL_H
