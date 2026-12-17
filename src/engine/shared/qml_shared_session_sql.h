// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/shared/qml_shared_session_sql.h
//
// Schema and statements of the shared_session store (engine/shared/qml_shared_session.cpp): connection pragmas, the tables
// shared_session (one row per shared_session), ss_member (participants and their roles), ss_record (posted records
// and messages, numbered per shared_session and per participant), ss_ledger (per session: the last record of
// each participant already put into that session) and ss_log (changes, posts, injections), and
// every query and DML statement.
// Text only, no logic: every macro is one string literal. Parameters are listed as ?N in binding order.

#ifndef QML_SHARED_SESSION_SQL_H
#define QML_SHARED_SESSION_SQL_H

//------------------------------------------------------------
//Func : QML_SS_DDL_ALL
//connection settings and the tables (qml_ss_open)
//------------------------------------------------------------
#define QML_SS_DDL_ALL                                                                    \
    "PRAGMA journal_mode = WAL;"                                                            \
    "PRAGMA synchronous = NORMAL;"                                                          \
    "PRAGMA foreign_keys = ON;"                                                             \
    "CREATE TABLE IF NOT EXISTS shared_session ("                                                     \
    "  tenant_id   TEXT    NOT NULL,"                                                       \
    "  shared_session_id     TEXT    NOT NULL,"                                                       \
    "  kind        INTEGER NOT NULL,"                                                       \
    "  name        TEXT    NOT NULL DEFAULT '',"                                            \
    "  owner_user  TEXT    NOT NULL,"                                                       \
    "  owner_agent TEXT    NOT NULL DEFAULT '',"                                            \
    "  history     INTEGER NOT NULL DEFAULT 0,"                                             \
    "  budget      INTEGER NOT NULL,"                                                       \
    "  max_peers   INTEGER NOT NULL,"                                                       \
    "  mode        INTEGER NOT NULL DEFAULT 0,"                                             \
    "  version     INTEGER NOT NULL DEFAULT 1,"                                             \
    "  created_at  INTEGER NOT NULL,"                                                       \
    "  next_gseq   INTEGER NOT NULL DEFAULT 1,"                                             \
    "  session_id  TEXT    NOT NULL DEFAULT '',"                                            \
    "  tag         TEXT    NOT NULL DEFAULT 'RECORD',"                                      \
    "  format_id   TEXT    NOT NULL DEFAULT '',"                                            \
    "  PRIMARY KEY (tenant_id, shared_session_id)"                                                    \
    ");"                                                                                    \
    "CREATE TABLE IF NOT EXISTS ss_member ("                                              \
    "  tenant_id   TEXT    NOT NULL,"                                                       \
    "  shared_session_id     TEXT    NOT NULL,"                                                       \
    "  user_id     TEXT    NOT NULL,"                                                       \
    "  agent_id    TEXT    NOT NULL DEFAULT '',"                                            \
    "  role        INTEGER NOT NULL,"                                                       \
    "  joined_at   INTEGER NOT NULL,"                                                       \
    "  last_seq    INTEGER NOT NULL DEFAULT 0,"                                             \
    "  PRIMARY KEY (tenant_id, shared_session_id, user_id, agent_id),"                                \
    "  FOREIGN KEY (tenant_id, shared_session_id) REFERENCES shared_session (tenant_id, shared_session_id) ON DELETE CASCADE" \
    ");"                                                                                    \
    "CREATE INDEX IF NOT EXISTS idx_ss_member_who ON ss_member (tenant_id, user_id, agent_id);" \
    "CREATE TABLE IF NOT EXISTS ss_record ("                                              \
    "  tenant_id   TEXT    NOT NULL,"                                                       \
    "  shared_session_id     TEXT    NOT NULL,"                                                       \
    "  gseq        INTEGER NOT NULL,"                                                       \
    "  from_user   TEXT    NOT NULL,"                                                       \
    "  from_agent  TEXT    NOT NULL DEFAULT '',"                                            \
    "  seq         INTEGER NOT NULL,"                                                       \
    "  kind        TEXT    NOT NULL,"                                                       \
    "  text        TEXT    NOT NULL,"                                                       \
    "  ts          INTEGER NOT NULL,"                                                       \
    "  superseded  INTEGER NOT NULL DEFAULT 0,"                                             \
    "  src_session TEXT    NOT NULL DEFAULT '',"                                            \
    "  src_turn    INTEGER NOT NULL DEFAULT -1,"                                            \
    "  PRIMARY KEY (tenant_id, shared_session_id, gseq),"                                             \
    "  FOREIGN KEY (tenant_id, shared_session_id) REFERENCES shared_session (tenant_id, shared_session_id) ON DELETE CASCADE" \
    ");"                                                                                    \
    "CREATE INDEX IF NOT EXISTS idx_ss_record_from ON ss_record (tenant_id, shared_session_id, from_user, from_agent, kind, seq);" \
    "CREATE TABLE IF NOT EXISTS ss_ledger ("                                              \
    "  tenant_id   TEXT    NOT NULL,"                                                       \
    "  shared_session_id     TEXT    NOT NULL,"                                                       \
    "  session_key TEXT    NOT NULL,"                                                       \
    "  last_gseq   INTEGER NOT NULL DEFAULT 0,"                                             \
    "  PRIMARY KEY (tenant_id, shared_session_id, session_key),"                                      \
    "  FOREIGN KEY (tenant_id, shared_session_id) REFERENCES shared_session (tenant_id, shared_session_id) ON DELETE CASCADE" \
    ");"                                                                                    \
    "CREATE TABLE IF NOT EXISTS ss_value ("                                                 \
    "  tenant_id   TEXT    NOT NULL,"                                                       \
    "  shared_session_id TEXT NOT NULL,"                                                    \
    "  user_id     TEXT    NOT NULL,"                                                       \
    "  agent_id    TEXT    NOT NULL DEFAULT '',"                                            \
    "  name        TEXT    NOT NULL,"                                                       \
    "  value       TEXT    NOT NULL,"                                                       \
    "  ts          INTEGER NOT NULL,"                                                       \
    "  PRIMARY KEY (tenant_id, shared_session_id, user_id, agent_id, name),"                \
    "  FOREIGN KEY (tenant_id, shared_session_id) REFERENCES shared_session (tenant_id, shared_session_id) ON DELETE CASCADE" \
    ");"                                                                                    \
    "CREATE TABLE IF NOT EXISTS ss_log ("                                                 \
    "  id          INTEGER PRIMARY KEY AUTOINCREMENT,"                                      \
    "  tenant_id   TEXT    NOT NULL,"                                                       \
    "  shared_session_id     TEXT    NOT NULL,"                                                       \
    "  ts          INTEGER NOT NULL,"                                                       \
    "  actor_user  TEXT    NOT NULL,"                                                       \
    "  actor_agent TEXT    NOT NULL DEFAULT '',"                                            \
    "  action      TEXT    NOT NULL,"                                                       \
    "  detail      TEXT    NOT NULL DEFAULT ''"                                             \
    ");"                                                                                    \
    "CREATE INDEX IF NOT EXISTS idx_ss_log_ss ON ss_log (tenant_id, shared_session_id, id);"

//------------------------------------------------------------
//Func : QML_SS_SQL_INSERT
//?1 tenant ?2 shared_session ?3 kind ?4 name ?5 owner_user ?6 owner_agent ?7 history ?8 budget ?9 max_peers ?10 mode
//?11 created_at ?12 tag ?13 format_id
//------------------------------------------------------------
#define QML_SS_SQL_INSERT                                                                                     \
    "INSERT INTO shared_session (tenant_id, shared_session_id, kind, name, owner_user, owner_agent, history, budget, max_peers, "   \
    "mode, created_at, tag, format_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SS_SQL_GET
//?1 tenant ?2 shared_session. Columns: kind, name, owner_user, owner_agent, history, budget, max_peers, mode, version,
//created_at, tag, format_id
//------------------------------------------------------------
#define QML_SS_SQL_GET                                                                                         \
    "SELECT kind, name, owner_user, owner_agent, history, budget, max_peers, mode, version, created_at, tag, format_id FROM shared_session " \
    "WHERE tenant_id = ? AND shared_session_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_UPDATE
//name and policy, only at the version the caller read; ?1 name ?2 history ?3 budget ?4 max_peers ?5 mode
//?6 tenant ?7 shared_session ?8 version ?9 tag ?10 format_id
//------------------------------------------------------------
#define QML_SS_SQL_UPDATE                                                                                      \
    "UPDATE shared_session SET name = ?1, history = ?2, budget = ?3, max_peers = ?4, mode = ?5, tag = ?9, format_id = ?10, "   \
    "version = version + 1 " \
    "WHERE tenant_id = ?6 AND shared_session_id = ?7 AND version = ?8;"

//------------------------------------------------------------
//Func : QML_SS_SQL_DELETE
//the shared_session; members, records and ledgers go with it (foreign keys); ?1 tenant ?2 shared_session
//------------------------------------------------------------
#define QML_SS_SQL_DELETE "DELETE FROM shared_session WHERE tenant_id = ? AND shared_session_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LIST_MINE
//shared sessions the identity is a participant of, newest first; ?1 tenant ?2 user ?3 agent ?4 limit. Columns: shared_session_id
//------------------------------------------------------------
#define QML_SS_SQL_LIST_MINE                                                                                   \
    "SELECT r.shared_session_id FROM shared_session r JOIN ss_member m ON m.tenant_id = r.tenant_id AND m.shared_session_id = r.shared_session_id "     \
    "WHERE r.tenant_id = ? AND m.user_id = ? AND m.agent_id = ? ORDER BY r.created_at DESC, r.shared_session_id LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LIST_TENANT
//every shared_session of a tenant (tenant administrators), newest first; ?1 tenant ?2 limit. Columns: shared_session_id
//------------------------------------------------------------
#define QML_SS_SQL_LIST_TENANT \
    "SELECT shared_session_id FROM shared_session WHERE tenant_id = ? ORDER BY created_at DESC, shared_session_id LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_MEMBERS
//?1 tenant ?2 shared_session. Columns: user_id, agent_id, role, joined_at
//------------------------------------------------------------
#define QML_SS_SQL_MEMBERS \
    "SELECT user_id, agent_id, role, joined_at FROM ss_member WHERE tenant_id = ? AND shared_session_id = ? ORDER BY joined_at, user_id, agent_id;"

//------------------------------------------------------------
//Func : QML_SS_SQL_MEMBER_PUT
//a participant added or its role changed (joined_at kept on a change); ?1 tenant ?2 shared_session ?3 user ?4 agent
//?5 role ?6 joined_at
//------------------------------------------------------------
#define QML_SS_SQL_MEMBER_PUT                                                                                  \
    "INSERT INTO ss_member (tenant_id, shared_session_id, user_id, agent_id, role, joined_at) VALUES (?, ?, ?, ?, ?, ?) " \
    "ON CONFLICT (tenant_id, shared_session_id, user_id, agent_id) DO UPDATE SET role = excluded.role;"

//------------------------------------------------------------
//Func : QML_SS_SQL_MEMBER_DEL
//?1 tenant ?2 shared_session ?3 user ?4 agent
//------------------------------------------------------------
#define QML_SS_SQL_MEMBER_DEL \
    "DELETE FROM ss_member WHERE tenant_id = ? AND shared_session_id = ? AND user_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_MEMBER_DEL_AGENTS
//the agents of a user leave with it; ?1 tenant ?2 shared_session ?3 user
//------------------------------------------------------------
#define QML_SS_SQL_MEMBER_DEL_AGENTS \
    "DELETE FROM ss_member WHERE tenant_id = ? AND shared_session_id = ? AND user_id = ? AND agent_id <> '';"

//------------------------------------------------------------
//Func : QML_SS_SQL_SEQ_GET
//the participant's last record number; ?1 tenant ?2 shared_session ?3 user ?4 agent. Columns: last_seq
//------------------------------------------------------------
#define QML_SS_SQL_SEQ_GET \
    "SELECT last_seq FROM ss_member WHERE tenant_id = ? AND shared_session_id = ? AND user_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_SEQ_SET
//?1 last_seq ?2 tenant ?3 shared_session ?4 user ?5 agent
//------------------------------------------------------------
#define QML_SS_SQL_SEQ_SET \
    "UPDATE ss_member SET last_seq = ? WHERE tenant_id = ? AND shared_session_id = ? AND user_id = ? AND agent_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_GSEQ_GET
//the shared_session's next record number; ?1 tenant ?2 shared_session. Columns: next_gseq
//------------------------------------------------------------
#define QML_SS_SQL_GSEQ_GET "SELECT next_gseq FROM shared_session WHERE tenant_id = ? AND shared_session_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_GSEQ_SET
//?1 next_gseq ?2 tenant ?3 shared_session
//------------------------------------------------------------
#define QML_SS_SQL_GSEQ_SET "UPDATE shared_session SET next_gseq = ? WHERE tenant_id = ? AND shared_session_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_SUPERSEDE
//earlier records of the same participant and kind (agents shared sessions: the newest one counts); ?1 tenant ?2 shared_session
//?3 user ?4 agent ?5 kind
//------------------------------------------------------------
#define QML_SS_SQL_SUPERSEDE                                                                                   \
    "UPDATE ss_record SET superseded = 1 WHERE tenant_id = ? AND shared_session_id = ? AND from_user = ? "               \
    "AND from_agent = ? AND kind = ? AND superseded = 0;"

//------------------------------------------------------------
//Func : QML_SS_SQL_RECORD_PUT
//?1 tenant ?2 shared_session ?3 gseq ?4 from_user ?5 from_agent ?6 seq ?7 kind ?8 text ?9 ts ?10 src_session
//?11 src_turn (a record that points into its poster's session: text "", source session and turn)
//------------------------------------------------------------
#define QML_SS_SQL_RECORD_PUT                                                                                  \
    "INSERT INTO ss_record (tenant_id, shared_session_id, gseq, from_user, from_agent, seq, kind, text, ts, src_session, "   \
    "src_turn) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SS_SQL_RECORDS
//records after a number, oldest first; ?1 tenant ?2 shared_session ?3 after gseq ?4 not before ts ?5 limit.
//Columns: gseq, from_user, from_agent, seq, kind, text, ts, superseded, src_session, src_turn
//------------------------------------------------------------
#define QML_SS_SQL_RECORDS                                                                                     \
    "SELECT gseq, from_user, from_agent, seq, kind, text, ts, superseded, src_session, src_turn FROM ss_record "                       \
    "WHERE tenant_id = ? AND shared_session_id = ? AND gseq > ? AND ts >= ? ORDER BY gseq LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LATEST
//per participant other than the caller, its newest record of a kind that is not superseded and newer than a
//number, newest participants first; ?1 tenant ?2 shared_session ?3 kind ?4 after gseq ?5 not before ts ?6 caller user
//?7 caller agent. Columns: as QML_SS_SQL_RECORDS
//------------------------------------------------------------
#define QML_SS_SQL_LATEST                                                                                      \
    "SELECT gseq, from_user, from_agent, seq, kind, text, ts, superseded, src_session, src_turn FROM ss_record "                       \
    "WHERE tenant_id = ?1 AND shared_session_id = ?2 AND kind = ?3 AND superseded = 0 AND gseq > ?4 AND ts >= ?5 "          \
    "AND NOT (from_user = ?6 AND from_agent = ?7) ORDER BY gseq DESC;"

//------------------------------------------------------------
//Func : QML_SS_SQL_SINCE_OWN
//messages of others after the caller's own last message (group shared sessions), oldest first; ?1 tenant ?2 shared_session
//?3 caller user ?4 caller agent ?5 after gseq ?6 not before ts. Columns: as QML_SS_SQL_RECORDS
//------------------------------------------------------------
#define QML_SS_SQL_SINCE_OWN                                                                                   \
    "SELECT gseq, from_user, from_agent, seq, kind, text, ts, superseded, src_session, src_turn FROM ss_record "                       \
    "WHERE tenant_id = ?1 AND shared_session_id = ?2 AND gseq > ?5 AND ts >= ?6 AND NOT (from_user = ?3 AND from_agent = ?4) " \
    "AND gseq > COALESCE((SELECT MAX(gseq) FROM ss_record WHERE tenant_id = ?1 AND shared_session_id = ?2 "               \
    "AND from_user = ?3 AND from_agent = ?4), 0) ORDER BY gseq;"

//------------------------------------------------------------
//Func : QML_SS_SQL_SESSION_GET
//the shared_session session of a G1 group shared_session; ?1 tenant ?2 shared_session. Columns: session_id ("" = none yet)
//------------------------------------------------------------
#define QML_SS_SQL_SESSION_GET "SELECT session_id FROM shared_session WHERE tenant_id = ? AND shared_session_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_SESSION_SET
//?1 session_id ?2 tenant ?3 shared_session
//------------------------------------------------------------
#define QML_SS_SQL_SESSION_SET "UPDATE shared_session SET session_id = ? WHERE tenant_id = ? AND shared_session_id = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_PENDING
//messages after a number from everyone but the shared_session assistant, oldest first; ?1 tenant ?2 shared_session ?3 after gseq
//?4 assistant user. Columns: as QML_SS_SQL_RECORDS
//------------------------------------------------------------
#define QML_SS_SQL_PENDING                                                                                     \
    "SELECT gseq, from_user, from_agent, seq, kind, text, ts, superseded, src_session, src_turn FROM ss_record "                       \
    "WHERE tenant_id = ? AND shared_session_id = ? AND gseq > ? AND from_user <> ? ORDER BY gseq;"

//------------------------------------------------------------
//Func : QML_SS_SQL_MAX_SEQ
//the last record number of a poster that is not a participant (the shared_session assistant); ?1 tenant ?2 shared_session ?3 user
//?4 agent. Columns: the number (0 = none)
//------------------------------------------------------------
#define QML_SS_SQL_MAX_SEQ                                                                                     \
    "SELECT COALESCE(MAX(seq), 0) FROM ss_record WHERE tenant_id = ? AND shared_session_id = ? AND from_user = ? AND from_agent = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_VALUE_PUT
//a participant's named value (collaboration inputs and saved results); ?1 tenant ?2 shared_session ?3 user ?4 agent
//?5 name ?6 value ?7 ts
//------------------------------------------------------------
#define QML_SS_SQL_VALUE_PUT                                                                                   \
    "INSERT INTO ss_value (tenant_id, shared_session_id, user_id, agent_id, name, value, ts) VALUES (?, ?, ?, ?, ?, ?, ?) " \
    "ON CONFLICT (tenant_id, shared_session_id, user_id, agent_id, name) DO UPDATE SET value = excluded.value, ts = excluded.ts;"

//------------------------------------------------------------
//Func : QML_SS_SQL_VALUE_GET
//?1 tenant ?2 shared_session ?3 user ?4 agent ?5 name. Columns: value
//------------------------------------------------------------
#define QML_SS_SQL_VALUE_GET \
    "SELECT value FROM ss_value WHERE tenant_id = ? AND shared_session_id = ? AND user_id = ? AND agent_id = ? AND name = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_VALUE_NAMES
//?1 tenant ?2 shared_session ?3 user ?4 agent. Columns: name
//------------------------------------------------------------
#define QML_SS_SQL_VALUE_NAMES \
    "SELECT name FROM ss_value WHERE tenant_id = ? AND shared_session_id = ? AND user_id = ? AND agent_id = ? ORDER BY name;"

//------------------------------------------------------------
//Func : QML_SS_SQL_HAS_RECORD
//whether a participant has a record of a kind that is not superseded; ?1 tenant ?2 shared_session ?3 user ?4 agent
//?5 kind. Columns: count
//------------------------------------------------------------
#define QML_SS_SQL_HAS_RECORD                                                                                  \
    "SELECT COUNT(*) FROM ss_record WHERE tenant_id = ? AND shared_session_id = ? AND from_user = ? AND from_agent = ? "   \
    "AND kind = ? AND superseded = 0;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LATEST_ALL
//every participant's newest record of a kind (the caller's included), oldest author first; ?1 tenant ?2 shared_session
//?3 kind. Columns: as QML_SS_SQL_RECORDS
//------------------------------------------------------------
#define QML_SS_SQL_LATEST_ALL                                                                                  \
    "SELECT gseq, from_user, from_agent, seq, kind, text, ts, superseded, src_session, src_turn FROM ss_record "  \
    "WHERE tenant_id = ? AND shared_session_id = ? AND kind = ? AND superseded = 0 ORDER BY gseq;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LEDGER_GET
//?1 tenant ?2 shared_session ?3 session_key. Columns: last_gseq
//------------------------------------------------------------
#define QML_SS_SQL_LEDGER_GET \
    "SELECT last_gseq FROM ss_ledger WHERE tenant_id = ? AND shared_session_id = ? AND session_key = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LEDGER_PUT
//the ledger moves forward only; ?1 tenant ?2 shared_session ?3 session_key ?4 last_gseq
//------------------------------------------------------------
#define QML_SS_SQL_LEDGER_PUT                                                                                  \
    "INSERT INTO ss_ledger (tenant_id, shared_session_id, session_key, last_gseq) VALUES (?, ?, ?, ?) "                   \
    "ON CONFLICT (tenant_id, shared_session_id, session_key) DO UPDATE SET last_gseq = MAX(last_gseq, excluded.last_gseq);"

//------------------------------------------------------------
//Func : QML_SS_SQL_LEDGER_DEL_SESSION
//a deleted session's ledgers; ?1 tenant ?2 session_key
//------------------------------------------------------------
#define QML_SS_SQL_LEDGER_DEL_SESSION "DELETE FROM ss_ledger WHERE tenant_id = ? AND session_key = ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_LOG
//?1 tenant ?2 shared_session ?3 ts ?4 actor_user ?5 actor_agent ?6 action ?7 detail
//------------------------------------------------------------
#define QML_SS_SQL_LOG \
    "INSERT INTO ss_log (tenant_id, shared_session_id, ts, actor_user, actor_agent, action, detail) VALUES (?, ?, ?, ?, ?, ?, ?);"

//------------------------------------------------------------
//Func : QML_SS_SQL_LOG_LIST
//newest first; ?1 tenant ?2 shared_session ?3 limit. Columns: id, ts, actor_user, actor_agent, action, detail
//------------------------------------------------------------
#define QML_SS_SQL_LOG_LIST \
    "SELECT id, ts, actor_user, actor_agent, action, detail FROM ss_log WHERE tenant_id = ? AND shared_session_id = ? ORDER BY id DESC LIMIT ?;"

//------------------------------------------------------------
//Func : QML_SS_SQL_BEGIN / QML_SS_SQL_COMMIT / QML_SS_SQL_ROLLBACK
//write transaction (one writer at a time)
//------------------------------------------------------------
#define QML_SS_SQL_BEGIN "BEGIN IMMEDIATE;"
#define QML_SS_SQL_COMMIT "COMMIT;"
#define QML_SS_SQL_ROLLBACK "ROLLBACK;"

#endif // QML_SHARED_SESSION_SQL_H
