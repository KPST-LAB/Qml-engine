// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_knowledge_sql.h
//
// Schema and statements of the knowledge module (rig/qml_knowledge.cpp): connection
// pragmas, the DDL of its tables (kn_coll, kn_member, kn_rec, kn_rec_fts, kn_chat, kn_agent, kn_log),
// transactions, and every query and DML statement.
// Text only, no logic: every macro is one string literal (adjacent literals and other macros
// of this file concatenated by the compiler). Parameters are listed as ?N in binding order.
// A record delete selects by rec_id or by source; both forms are complete statements here
// (..._BY_ID / ..._BY_SOURCE), nothing is assembled at run time.
// Not here, because they are data bound to a parameter rather than SQL: the full-text tag
// "c<coll_pk>" of a record and the FTS5 MATCH expression qml_kn_select builds from the
// question's words at run time.

#ifndef QML_KNOWLEDGE_SQL_H
#define QML_KNOWLEDGE_SQL_H

//------------------------------------------------------------
//Func : QML_KN_DDL_PRAGMA
//connection settings applied with the schema (qml_kn_open)
//------------------------------------------------------------
#define QML_KN_DDL_PRAGMA                                               \
    "PRAGMA journal_mode = WAL;"                                        \
    "PRAGMA synchronous = NORMAL;"                                      \
    "PRAGMA foreign_keys = ON;"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_COLL
//row = one collection (coll_row_t)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_COLL                                          \
    "CREATE TABLE IF NOT EXISTS kn_coll ("                              \
    "  coll_pk     INTEGER PRIMARY KEY AUTOINCREMENT,"                  \
    "  tenant_id   TEXT    NOT NULL,"                                   \
    "  coll_id     TEXT    NOT NULL,"                                   \
    "  layer       INTEGER NOT NULL,"                                   \
    "  owner       TEXT    NOT NULL DEFAULT '',"                        \
    "  name        TEXT    NOT NULL DEFAULT '',"                        \
    "  description TEXT    NOT NULL DEFAULT '',"                        \
    "  created_us  INTEGER NOT NULL,"                                   \
    "  created_by  TEXT    NOT NULL DEFAULT '',"                        \
    "  version     INTEGER NOT NULL DEFAULT 0,"                         \
    "  UNIQUE (tenant_id, coll_id));"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_MEMBER
//row = one member of a task collection (qml_kn_member_t)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_MEMBER                                                   \
    "CREATE TABLE IF NOT EXISTS kn_member ("                                       \
    "  coll_pk   INTEGER NOT NULL REFERENCES kn_coll (coll_pk) ON DELETE CASCADE," \
    "  user_id   TEXT    NOT NULL,"                                                \
    "  can_write INTEGER NOT NULL DEFAULT 0,"                                      \
    "  PRIMARY KEY (coll_pk, user_id));"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_REC
//row = one record of a collection (qml_kn_rec_t plus text and vector)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_REC                                                       \
    "CREATE TABLE IF NOT EXISTS kn_rec ("                                           \
    "  rec_id     INTEGER PRIMARY KEY AUTOINCREMENT,"                               \
    "  coll_pk    INTEGER NOT NULL REFERENCES kn_coll (coll_pk) ON DELETE CASCADE," \
    "  source     TEXT    NOT NULL DEFAULT '',"                                     \
    "  title      TEXT    NOT NULL DEFAULT '',"                                     \
    "  text       TEXT    NOT NULL,"                                                \
    "  chars      INTEGER NOT NULL DEFAULT 0,"                                      \
    "  created_us INTEGER NOT NULL,"                                                \
    "  dim        INTEGER NOT NULL DEFAULT 0,"                                      \
    "  vec        BLOB);"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_REC_COLL_IDX
//records of a collection in id order
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_REC_COLL_IDX "CREATE INDEX IF NOT EXISTS idx_kn_rec_coll ON kn_rec (coll_pk, rec_id);"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_REC_SOURCE_IDX
//records of a collection by source (delete by source)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_REC_SOURCE_IDX "CREATE INDEX IF NOT EXISTS idx_kn_rec_source ON kn_rec (coll_pk, source);"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_REC_FTS
//full-text index of the records; rowid = rec_id, tag = "c<coll_pk>"
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_REC_FTS                                                                          \
    "CREATE VIRTUAL TABLE IF NOT EXISTS kn_rec_fts USING fts5 (tag, body, tokenize = 'porter unicode61');"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_CHAT
//row = the collections a chat refers to (qml_kn_settings_put)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_CHAT                                          \
    "CREATE TABLE IF NOT EXISTS kn_chat ("                              \
    "  tenant_id  TEXT    NOT NULL,"                                    \
    "  user_id    TEXT    NOT NULL,"                                    \
    "  chat_key   TEXT    NOT NULL,"                                    \
    "  colls      TEXT    NOT NULL DEFAULT '',"                         \
    "  memory     INTEGER NOT NULL DEFAULT 1,"                          \
    "  updated_us INTEGER NOT NULL,"                                    \
    "  PRIMARY KEY (tenant_id, user_id, chat_key));"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_AGENT
//row = the collections an agent's chats refer to by default (qml_kn_agent_put)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_AGENT                                         \
    "CREATE TABLE IF NOT EXISTS kn_agent ("                             \
    "  tenant_id  TEXT    NOT NULL,"                                    \
    "  agent_id   TEXT    NOT NULL,"                                    \
    "  colls      TEXT    NOT NULL DEFAULT '',"                         \
    "  memory     INTEGER NOT NULL DEFAULT 1,"                          \
    "  updated_us INTEGER NOT NULL,"                                    \
    "  PRIMARY KEY (tenant_id, agent_id));"

//------------------------------------------------------------
//Func : QML_KN_DDL_CREATE_LOG
//row = one change of the module (log_locked)
//------------------------------------------------------------
#define QML_KN_DDL_CREATE_LOG                                           \
    "CREATE TABLE IF NOT EXISTS kn_log ("                               \
    "  seq       INTEGER PRIMARY KEY AUTOINCREMENT,"                    \
    "  at_us     INTEGER NOT NULL,"                                     \
    "  actor     TEXT    NOT NULL,"                                     \
    "  action    TEXT    NOT NULL,"                                     \
    "  coll_key  TEXT    NOT NULL DEFAULT '',"                          \
    "  detail    TEXT    NOT NULL DEFAULT '');"

//------------------------------------------------------------
//Func : QML_KN_DDL_ALL
//settings and creation order of a new database, run as one script (qml_kn_open)
//------------------------------------------------------------
#define QML_KN_DDL_ALL                  \
    QML_KN_DDL_PRAGMA                   \
    QML_KN_DDL_CREATE_COLL              \
    QML_KN_DDL_CREATE_MEMBER            \
    QML_KN_DDL_CREATE_REC               \
    QML_KN_DDL_CREATE_REC_COLL_IDX      \
    QML_KN_DDL_CREATE_REC_SOURCE_IDX    \
    QML_KN_DDL_CREATE_REC_FTS           \
    QML_KN_DDL_CREATE_CHAT              \
    QML_KN_DDL_CREATE_AGENT             \
    QML_KN_DDL_CREATE_LOG

//------------------------------------------------------------
//Func : QML_KN_SQL_BEGIN
//write transaction (collection delete, record add / delete)
//------------------------------------------------------------
#define QML_KN_SQL_BEGIN "BEGIN IMMEDIATE;"

//------------------------------------------------------------
//Func : QML_KN_SQL_COMMIT
//commit
//------------------------------------------------------------
#define QML_KN_SQL_COMMIT "COMMIT;"

//------------------------------------------------------------
//Func : QML_KN_SQL_ROLLBACK
//roll back the open transaction
//------------------------------------------------------------
#define QML_KN_SQL_ROLLBACK "ROLLBACK;"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_COLS
//columns of a kn_coll row in the order row_of reads them
//------------------------------------------------------------
#define QML_KN_SQL_COLL_COLS "coll_pk, tenant_id, coll_id, layer, owner, name, description, created_us, version"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_FIND
//collection by tenant and id, QML_KN_SQL_COLL_COLS (find); ?1 tenant_id, ?2 coll_id
//------------------------------------------------------------
#define QML_KN_SQL_COLL_FIND "SELECT " QML_KN_SQL_COLL_COLS " FROM kn_coll WHERE tenant_id = ? AND coll_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_MEMBER_GET
//membership of a user (member_of); ?1 coll_pk, ?2 user_id
//------------------------------------------------------------
#define QML_KN_SQL_MEMBER_GET "SELECT can_write FROM kn_member WHERE coll_pk = ? AND user_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_COUNT
//records of a collection (view_of); ?1 coll_pk
//------------------------------------------------------------
#define QML_KN_SQL_REC_COUNT "SELECT COUNT(*) FROM kn_rec WHERE coll_pk = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_LOG_INSERT
//change log row (log_locked); ?1 at_us, ?2 actor, ?3 action, ?4 coll_key, ?5 detail
//------------------------------------------------------------
#define QML_KN_SQL_LOG_INSERT "INSERT INTO kn_log (at_us, actor, action, coll_key, detail) VALUES (?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_LOG_READ
//changes after a sequence number, oldest first; ?1 after seq, ?2 tenant prefix of the collection key or the actor
//("tenant/" and "tenant::", "" = every tenant), ?3 collection key ("" = any), ?4 limit
//------------------------------------------------------------
#define QML_KN_SQL_LOG_READ                                                                                      \
    "SELECT seq, at_us, actor, action, coll_key, detail FROM kn_log WHERE seq > ?1 "                            \
    "AND (?2 = '' OR substr(coll_key, 1, length(?2) + 1) = ?2 || '/' OR substr(actor, 1, length(?2) + 2) = ?2 || '::') " \
    "AND (?3 = '' OR coll_key = ?3) ORDER BY seq LIMIT ?4;"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_BUMP
//collection version +1, its cached vectors are stale (bump); ?1 coll_pk
//------------------------------------------------------------
#define QML_KN_SQL_COLL_BUMP "UPDATE kn_coll SET version = version + 1 WHERE coll_pk = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_INSERT
//new collection (qml_kn_coll_create); ?1 tenant_id, ?2 coll_id, ?3 layer, ?4 owner, ?5 name, ?6 description,
//?7 created_us, ?8 created_by
//------------------------------------------------------------
#define QML_KN_SQL_COLL_INSERT                                                                           \
    "INSERT INTO kn_coll (tenant_id, coll_id, layer, owner, name, description, created_us, created_by) " \
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_LIST_ALL
//every collection, QML_KN_SQL_COLL_COLS (qml_kn_coll_list for ROOT); no parameter
//------------------------------------------------------------
#define QML_KN_SQL_COLL_LIST_ALL "SELECT " QML_KN_SQL_COLL_COLS " FROM kn_coll ORDER BY tenant_id, layer, coll_id;"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_LIST_TENANT
//collections of a tenant and of "*", QML_KN_SQL_COLL_COLS (qml_kn_coll_list); ?1 tenant_id
//------------------------------------------------------------
#define QML_KN_SQL_COLL_LIST_TENANT                                                                                \
    "SELECT " QML_KN_SQL_COLL_COLS " FROM kn_coll WHERE tenant_id IN (?, '*') ORDER BY tenant_id, layer, coll_id;"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_FTS_DELETE
//full-text rows of a collection (qml_kn_coll_delete); ?1 coll_pk
//------------------------------------------------------------
#define QML_KN_SQL_COLL_FTS_DELETE "DELETE FROM kn_rec_fts WHERE rowid IN (SELECT rec_id FROM kn_rec WHERE coll_pk = ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_COLL_DELETE
//collection row, records and members cascade (qml_kn_coll_delete); ?1 coll_pk
//------------------------------------------------------------
#define QML_KN_SQL_COLL_DELETE "DELETE FROM kn_coll WHERE coll_pk = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_MEMBER_PUT
//member upsert (qml_kn_member_put); ?1 coll_pk, ?2 user_id, ?3 can_write
//------------------------------------------------------------
#define QML_KN_SQL_MEMBER_PUT                                                                              \
    "INSERT INTO kn_member (coll_pk, user_id, can_write) VALUES (?, ?, ?) ON CONFLICT (coll_pk, user_id) " \
    "DO UPDATE SET can_write = excluded.can_write;"

//------------------------------------------------------------
//Func : QML_KN_SQL_MEMBER_DELETE
//one member (qml_kn_member_delete); ?1 coll_pk, ?2 user_id
//------------------------------------------------------------
#define QML_KN_SQL_MEMBER_DELETE "DELETE FROM kn_member WHERE coll_pk = ? AND user_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_MEMBER_LIST
//members of a collection by user id (qml_kn_member_list); ?1 coll_pk
//------------------------------------------------------------
#define QML_KN_SQL_MEMBER_LIST "SELECT user_id, can_write FROM kn_member WHERE coll_pk = ? ORDER BY user_id;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_INSERT
//one record (qml_kn_rec_add); ?1 coll_pk, ?2 source, ?3 title, ?4 text, ?5 chars, ?6 created_us, ?7 dim, ?8 vec
//------------------------------------------------------------
#define QML_KN_SQL_REC_INSERT                                                                                         \
    "INSERT INTO kn_rec (coll_pk, source, title, text, chars, created_us, dim, vec) VALUES (?, ?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_FTS_INSERT
//full-text row of a record (qml_kn_rec_add); ?1 rec_id, ?2 tag "c<coll_pk>", ?3 lexical body
//------------------------------------------------------------
#define QML_KN_SQL_REC_FTS_INSERT "INSERT INTO kn_rec_fts (rowid, tag, body) VALUES (?, ?, ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_LIST
//record metadata after an id (qml_kn_rec_list); ?1 coll_pk, ?2 after rec_id, ?3 limit
//------------------------------------------------------------
#define QML_KN_SQL_REC_LIST                                                                              \
    "SELECT rec_id, created_us, chars, dim, source, title FROM kn_rec WHERE coll_pk = ? AND rec_id > ? " \
    "ORDER BY rec_id LIMIT ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_GET
//one record with its text (qml_kn_rec_get); ?1 coll_pk, ?2 rec_id
//------------------------------------------------------------
#define QML_KN_SQL_REC_GET                                                                                     \
    "SELECT rec_id, created_us, chars, dim, source, title, text FROM kn_rec WHERE coll_pk = ? AND rec_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_FTS_DELETE_BY_ID
//full-text row of one record (qml_kn_rec_delete by id); ?1 coll_pk, ?2 rec_id
//------------------------------------------------------------
#define QML_KN_SQL_REC_FTS_DELETE_BY_ID                                                                   \
    "DELETE FROM kn_rec_fts WHERE rowid IN (SELECT rec_id FROM kn_rec WHERE coll_pk = ? AND rec_id = ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_FTS_DELETE_BY_SOURCE
//full-text rows of the records of a source (qml_kn_rec_delete by source); ?1 coll_pk, ?2 source
//------------------------------------------------------------
#define QML_KN_SQL_REC_FTS_DELETE_BY_SOURCE                                                               \
    "DELETE FROM kn_rec_fts WHERE rowid IN (SELECT rec_id FROM kn_rec WHERE coll_pk = ? AND source = ?);"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_DELETE_BY_ID
//one record (qml_kn_rec_delete by id); ?1 coll_pk, ?2 rec_id
//------------------------------------------------------------
#define QML_KN_SQL_REC_DELETE_BY_ID "DELETE FROM kn_rec WHERE coll_pk = ? AND rec_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_DELETE_BY_SOURCE
//records of a source (qml_kn_rec_delete by source); ?1 coll_pk, ?2 source
//------------------------------------------------------------
#define QML_KN_SQL_REC_DELETE_BY_SOURCE "DELETE FROM kn_rec WHERE coll_pk = ? AND source = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_CHAT_PUT
//collections and memory option of a chat (qml_kn_settings_put); ?1 tenant_id, ?2 user_id, ?3 chat_key, ?4 colls,
//?5 memory, ?6 updated_us
//------------------------------------------------------------
#define QML_KN_SQL_CHAT_PUT                                                                                       \
    "INSERT INTO kn_chat (tenant_id, user_id, chat_key, colls, memory, updated_us) VALUES (?, ?, ?, ?, ?, ?) "    \
    "ON CONFLICT (tenant_id, user_id, chat_key) DO UPDATE SET colls = excluded.colls, memory = excluded.memory, " \
    "updated_us = excluded.updated_us;"

//------------------------------------------------------------
//Func : QML_KN_SQL_CHAT_GET
//settings of a chat (qml_kn_settings_get); ?1 tenant_id, ?2 user_id, ?3 chat_key
//------------------------------------------------------------
#define QML_KN_SQL_CHAT_GET "SELECT colls, memory FROM kn_chat WHERE tenant_id = ? AND user_id = ? AND chat_key = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_AGENT_PUT
//an agent's default collections, insert or replace; ?1 tenant_id, ?2 agent_id, ?3 colls, ?4 memory, ?5 updated_us
//------------------------------------------------------------
#define QML_KN_SQL_AGENT_PUT                                                                                      \
    "INSERT INTO kn_agent (tenant_id, agent_id, colls, memory, updated_us) VALUES (?, ?, ?, ?, ?) "                \
    "ON CONFLICT (tenant_id, agent_id) DO UPDATE SET colls = excluded.colls, memory = excluded.memory, "          \
    "updated_us = excluded.updated_us;"

//------------------------------------------------------------
//Func : QML_KN_SQL_AGENT_GET
//?1 tenant_id, ?2 agent_id
//------------------------------------------------------------
#define QML_KN_SQL_AGENT_GET "SELECT colls, memory FROM kn_agent WHERE tenant_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_AGENT_DELETE
//?1 tenant_id, ?2 agent_id
//------------------------------------------------------------
#define QML_KN_SQL_AGENT_DELETE "DELETE FROM kn_agent WHERE tenant_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_VECS
//record vectors of a collection with one dimension (qml_kn_select); ?1 coll_pk, ?2 dim
//------------------------------------------------------------
#define QML_KN_SQL_REC_VECS "SELECT rec_id, vec FROM kn_rec WHERE coll_pk = ? AND dim = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_LEX
//BM25 search of the records, best first (qml_kn_select); ?1 FTS5 match expression, ?2 limit
//------------------------------------------------------------
#define QML_KN_SQL_REC_LEX "SELECT rowid FROM kn_rec_fts WHERE kn_rec_fts MATCH ? ORDER BY bm25(kn_rec_fts) LIMIT ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_BLOCK
//collection, source, title and text of a ranked record (qml_kn_select); ?1 rec_id
//------------------------------------------------------------
#define QML_KN_SQL_REC_BLOCK "SELECT coll_pk, source, title, text FROM kn_rec WHERE rec_id = ?;"

//------------------------------------------------------------
//Func : QML_KN_SQL_REC_TEXTS
//record texts, sources and titles of a collection (qml_kn_select: their identifiers and the threshold, cached with the
//vectors; the word index); ?1 coll_pk
//------------------------------------------------------------
#define QML_KN_SQL_REC_TEXTS "SELECT rec_id, text, source, title FROM kn_rec WHERE coll_pk = ? ORDER BY rec_id;"

#endif // QML_KNOWLEDGE_SQL_H
