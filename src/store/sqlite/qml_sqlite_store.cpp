// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/sqlite/qml_sqlite_store.cpp — SQLite meta backend (profile LOCAL).
//
// One connection per store. The facade (store/qml_store.cpp) serializes
// calls and opens the transactions (BEGIN IMMEDIATE); every entry here is a
// statement-level operation. uint64 hashes are stored as signed INTEGER.
// Durability (durable token log): WAL + synchronous=FULL makes a COMMIT return after the
// WAL fsync.

#include "qml/qml_platform.h"
#include "store/sqlite/qml_sqlite_store.h"
#include "store/sqlite/qml_sqlite_schema.h"
#include "store/sqlite/qml_sqlite_sql.h"
#include "common/qml_common.h"

#include <sqlite3.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : sq_t — backend state behind qml_sqlite_meta_t
//------------------------------------------------------------
struct sq_t
{
    qml_sqlite_meta_t                    pub;      // must be first
    std::map<std::string, sqlite3_stmt *> cache;
    std::string                          path;
};

//------------------------------------------------------------
//Func : S
//  in: m — backend
// out: derived state
//------------------------------------------------------------
inline sq_t * S(qml_meta_backend_t * m)
{
    return QML_PTR_CAST(sq_t *, m);
}

//------------------------------------------------------------
//Func : db_err
//  in: m — backend; what — operation
// out: QML_ERR_IO with the SQLite message as detail (BUSY -> QML_ERR_BUSY)
//------------------------------------------------------------
qml_status_t db_err(qml_meta_backend_t * m, const char * what)
{
    int ec = sqlite3_errcode(S(m)->pub.db);
    uint32_t code = (ec == SQLITE_BUSY || ec == SQLITE_LOCKED) ? QML_E_BUSY : QML_E_IO;
    return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, code), "sqlite %s: %s", what, sqlite3_errmsg(S(m)->pub.db));
}

//------------------------------------------------------------
//Func : st
//cached prepared statement, reset and with bindings cleared
//  in: m — backend; sql — statement text
// out: statement, NULL on a prepare error (detail set)
//------------------------------------------------------------
sqlite3_stmt * st(qml_meta_backend_t * m, const char * sql)
{
    sq_t * s = S(m);
    auto it = s->cache.find(sql);
    if (it != s->cache.end())
    {
        sqlite3_reset(it->second);
        sqlite3_clear_bindings(it->second);
        return it->second;
    }
    sqlite3_stmt * p = nullptr;
    if (sqlite3_prepare_v2(s->pub.db, sql, -1, &p, nullptr) != SQLITE_OK)
    {
        db_err(m, sql);
        return nullptr;
    }
    s->cache[sql] = p;
    return p;
}

//------------------------------------------------------------
//Type : stmt_t — a cached statement reset when the scope ends.
//An un-reset SELECT keeps its read snapshot in WAL mode; the next BEGIN
//IMMEDIATE of this connection then fails at once with SQLITE_BUSY_SNAPSHOT
//when another connection has written meanwhile, and reads see old data.
//------------------------------------------------------------
struct stmt_t
{
    sqlite3_stmt * p;

    //------------------------------------------------------------
    //Func : stmt_t::stmt_t
    //  in: m — backend; sql — statement text
    // out: none
    //------------------------------------------------------------
    stmt_t(qml_meta_backend_t * m, const char * sql) : p(st(m, sql)) {}

    //------------------------------------------------------------
    //Func : stmt_t::~stmt_t
    //releases the statement's read snapshot
    //  in: none
    // out: none
    //------------------------------------------------------------
    ~stmt_t()
    {
        if (p)
            sqlite3_reset(p);
    }

    //------------------------------------------------------------
    //Func : stmt_t::operator sqlite3_stmt *
    //  in: none
    // out: the statement
    //------------------------------------------------------------
    operator sqlite3_stmt *() const { return p; }
};

//------------------------------------------------------------
//Func : exec_sql
//  in: m — backend; sql — statements without results
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t exec_sql(qml_meta_backend_t * m, const char * sql)
{
    char * err = nullptr;
    if (sqlite3_exec(S(m)->pub.db, sql, nullptr, nullptr, &err) != SQLITE_OK)
    {
        qml_status_t r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "sqlite exec: %s", err ? err : "?");
        sqlite3_free(err);
        return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Driver of store/sql/qml_meta_sql.inc over sqlite3: statements are the cached prepared statements (stmt_t)
//------------------------------------------------------------
typedef sqlite3_stmt db_stmt;
const int DB_ROW = SQLITE_ROW, DB_DONE = SQLITE_DONE, DB_ERR = SQLITE_ERROR;

//------------------------------------------------------------
//Func : bind_i64
//  in: p — statement; i — parameter (1-based); v — value
// out: none
//------------------------------------------------------------
inline void bind_i64(db_stmt * p, int i, int64_t v)
{
    sqlite3_bind_int64(p, i, v);
}

//------------------------------------------------------------
//Func : bind_text
//  in: p — statement; i — parameter; v — NUL-terminated text (copied)
// out: none
//------------------------------------------------------------
inline void bind_text(db_stmt * p, int i, const char * v)
{
    sqlite3_bind_text(p, i, v, -1, SQLITE_TRANSIENT);
}

//------------------------------------------------------------
//Func : bind_blob
//  in: p — statement; i — parameter; v, n — bytes (copied; NULL = SQL NULL)
// out: none
//------------------------------------------------------------
inline void bind_blob(db_stmt * p, int i, const void * v, uint64_t n)
{
    sqlite3_bind_blob64(p, i, v, n, SQLITE_TRANSIENT);
}

//------------------------------------------------------------
//Func : bind_null
//  in: p — statement; i — parameter
// out: none
//------------------------------------------------------------
inline void bind_null(db_stmt * p, int i)
{
    sqlite3_bind_null(p, i);
}

//------------------------------------------------------------
//Func : step
//  in: p — statement (NULL: prepare failed)
// out: DB_ROW, DB_DONE, or an error code
//------------------------------------------------------------
inline int step(db_stmt * p)
{
    return p ? sqlite3_step(p) : DB_ERR;
}

//------------------------------------------------------------
//Func : col_i64 / col_int / col_double / col_text / col_blob / col_bytes
//  in: p — statement on a row; c — column (0-based)
// out: the value (text and blob valid until the next step / reset)
//------------------------------------------------------------
inline int64_t col_i64(db_stmt * p, int c)
{
    return sqlite3_column_int64(p, c);
}

inline int col_int(db_stmt * p, int c)
{
    return sqlite3_column_int(p, c);
}

inline double col_double(db_stmt * p, int c)
{
    return sqlite3_column_double(p, c);
}

inline const char * col_text(db_stmt * p, int c)
{
    return QML_PTR_CAST(const char *, sqlite3_column_text(p, c));
}

inline const void * col_blob(db_stmt * p, int c)
{
    return sqlite3_column_blob(p, c);
}

inline int col_bytes(db_stmt * p, int c)
{
    return sqlite3_column_bytes(p, c);
}

//------------------------------------------------------------
//Func : reset
//  in: p — statement, run again with new bindings
// out: none
//------------------------------------------------------------
inline void reset(db_stmt * p)
{
    sqlite3_reset(p);
}

//------------------------------------------------------------
//Func : changes
//  in: m — backend
// out: rows the last statement changed
//------------------------------------------------------------
inline int64_t changes(qml_meta_backend_t * m)
{
    return sqlite3_changes(S(m)->pub.db);
}

//------------------------------------------------------------
//Func : last_id
//  in: m — backend
// out: rowid of the last insert
//------------------------------------------------------------
inline int64_t last_id(qml_meta_backend_t * m)
{
    return sqlite3_last_insert_rowid(S(m)->pub.db);
}

//------------------------------------------------------------
//Func : insert_token_rows
//token rows of one append, one prepared statement per row (in-process: no round trip to save)
//  in: m — backend; kind — 0 log (positions of the rows), 1 archive (seq0 + i); owner — stored owner_hash
//  in: seq0 — first archive sequence; recs, n — rows; now — archived_at (archive)
// out: QML_OK, DB error (db_err holds the message)
//------------------------------------------------------------
qml_status_t insert_token_rows(qml_meta_backend_t * m, int kind, int64_t owner, int64_t seq0, const qml_token_rec_t * recs, size_t n,
                               int64_t now)
{
    stmt_t ins(m, kind ? QML_SQL_ARCHIVE_INSERT : QML_SQL_LOG_INSERT);
    for (size_t i = 0; i < n; i++)
    {
        reset(ins);
        bind_i64(ins, 1, owner);
        bind_i64(ins, 2, kind ? seq0 + QML_CAST(int64_t, i) : recs[i].pos);
        bind_i64(ins, 3, recs[i].token_id);
        bind_i64(ins, 4, recs[i].turn_no);
        bind_i64(ins, 5, recs[i].role);
        bind_i64(ins, 6, kind ? now : recs[i].flags);
        if (step(ins) != DB_DONE)
            return QML_ERR_IO;
    }
    return QML_OK;
}

#include "store/sql/qml_meta_sql.inc"

//------------------------------------------------------------
//Func : sq_open
//opens the DB file, sets journal / sync / busy policy, creates the schema
//  in: m — backend; p — store parameters
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_open(qml_meta_backend_t * m, const qml_store_params_t * p)
{
    sq_t * s = S(m);
    s->path = p->sqlite.path;
    // the store directory (the DB file's folder) is made when absent, as the LMDB environment's folder is
    const std::string dir = s->path.substr(0, s->path.rfind('/') == std::string::npos ? 0 : s->path.rfind('/'));
    if (!dir.empty() && mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "store directory %s: %s (its parent folder must exist)",
                             dir.c_str(), strerror(errno));
    if (sqlite3_open_v2(p->sqlite.path, &s->pub.db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
                        nullptr) != SQLITE_OK)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "sqlite open %s: %s", p->sqlite.path,
                             s->pub.db ? sqlite3_errmsg(s->pub.db) : "?");
    sqlite3_busy_timeout(s->pub.db, p->sqlite.busy_ms > 0 ? p->sqlite.busy_ms : 30000);
    sqlite3_exec(s->pub.db, "PRAGMA secure_delete = ON;", nullptr, nullptr, nullptr);   // deleted rows overwritten on disk (an SQLite built without SQLITE_SECURE_DELETE keeps them in free pages: RTX A6000)
    qml_status_t r = exec_sql(m, p->sqlite.wal ? QML_SQL_PRAGMA_JOURNAL_WAL : QML_SQL_PRAGMA_JOURNAL_DELETE);
    if (r == QML_OK)
        r = exec_sql(m, p->sqlite.durable ? QML_SQL_PRAGMA_SYNC_FULL : QML_SQL_PRAGMA_SYNC_NORMAL);
    int32_t v = 0;
    if (r == QML_OK)
        r = m->ops->migrate(m, &v);
    // control-plane wake-up: changes to the DB / WAL files of the directory
    s->pub.inotify_fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    s->pub.watch_fd = -1;
    if (s->pub.inotify_fd >= 0)
    {
        std::string dir = s->path.substr(0, s->path.find_last_of('/') == std::string::npos ? 0 : s->path.find_last_of('/'));
        s->pub.watch_fd = inotify_add_watch(s->pub.inotify_fd, dir.empty() ? "." : dir.c_str(), IN_MODIFY | IN_CLOSE_WRITE);
    }
    return r;
}

//------------------------------------------------------------
//Func : sq_close
//  in: m — backend
// out: none
//------------------------------------------------------------
void sq_close(qml_meta_backend_t * m)
{
    sq_t * s = S(m);
    for (auto & kv : s->cache)
        sqlite3_finalize(kv.second);
    s->cache.clear();
    if (s->pub.db)
        sqlite3_close(s->pub.db);
    if (s->pub.inotify_fd >= 0)
        close(s->pub.inotify_fd);
    s->pub.db = nullptr;
}

//------------------------------------------------------------
//Func : sq_migrate
//creates the tables of QML_DDL_ALL and records the schema version
//  in: m — backend; out_version (out) — schema version
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED (newer schema than this code)
//------------------------------------------------------------
qml_status_t sq_migrate(qml_meta_backend_t * m, int32_t * out_version)
{
    stmt_t p(m, QML_SQL_PRAGMA_USER_VERSION);
    int v = (p && sqlite3_step(p) == SQLITE_ROW) ? sqlite3_column_int(p, 0) : 0;
    if (v > QML_SCHEMA_VERSION)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "schema version %d newer than %d", v,
                             QML_SCHEMA_VERSION);
    // 1 -> 2: date policy C columns (tables of a fresh database already have them)
    if (v == 1)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_1_TO_2);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    // 1..4 -> 5: the encryption option columns renamed (a fresh database has the new names)
    if (v >= 1 && v <= 4)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_TO_5);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    // 4..8 -> 9: qml_conv.set_us (before 4 the table does not exist yet and is created with it)
    if (v >= 4 && v <= 8)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_TO_9);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    // 1..9 -> 10: qml_iskv_segment.mac (old segments keep NULL: CRC only, read as before); added only when missing
    stmt_t mc(m, QML_SQL_HAS_SEG_MAC);
    const bool has_mac = mc && sqlite3_step(mc) == SQLITE_ROW;
    if (v >= 1 && v <= 9 && !has_mac)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_TO_10);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    // 1..10 -> 11: qml_tenant generation caps; added only when missing
    stmt_t tc(m, QML_SQL_HAS_TENANT_CAPS);
    const bool has_caps = tc && sqlite3_step(tc) == SQLITE_ROW;
    if (v >= 1 && v <= 10 && !has_caps)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_TO_11);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    // 1..11 -> 12: qml_session.vocab_fp; added only when missing
    stmt_t vc(m, QML_SQL_HAS_SESSION_VOCAB);
    const bool has_vocab = vc && sqlite3_step(vc) == SQLITE_ROW;
    if (v >= 1 && v <= 11 && !has_vocab)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_TO_12);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    // 15 -> 16: qml_request.stream; added only when missing
    stmt_t rc(m, QML_SQL_HAS_REQUEST_STREAM);
    const bool has_stream = rc && sqlite3_step(rc) == SQLITE_ROW;
    if (v == 15 && !has_stream)
    {
        qml_status_t a = exec_sql(m, QML_SQL_MIGRATE_TO_16);
        if (a != QML_OK)
        {
            exec_sql(m, QML_SQL_ROLLBACK);
            return a;
        }
    }
    qml_status_t r = exec_sql(m, QML_SQL_BEGIN QML_DDL_ALL);
    if (r == QML_OK)
        r = exec_sql(m, QML_SQL_SET_VERSION_COMMIT);
    else
        exec_sql(m, QML_SQL_ROLLBACK);
    *out_version = QML_SCHEMA_VERSION;
    return r;
}

//------------------------------------------------------------
//Func : sq_begin
//  in: m — backend
// out: QML_OK, QML_ERR_BUSY (another writer past the busy timeout), QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_begin(qml_meta_backend_t * m)
{
    stmt_t b(m, QML_SQL_BEGIN);
    return step_done(m, b, "begin");
}

//------------------------------------------------------------
//Func : sq_commit
//  in: m — backend
// out: QML_OK (durable when synchronous=FULL), QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_commit(qml_meta_backend_t * m)
{
    stmt_t c(m, QML_SQL_COMMIT);
    return step_done(m, c, "commit");
}

//------------------------------------------------------------
//Func : sq_rollback
//  in: m — backend
// out: none
//------------------------------------------------------------
void sq_rollback(qml_meta_backend_t * m)
{
    if (!sqlite3_get_autocommit(S(m)->pub.db))
        sqlite3_exec(S(m)->pub.db, QML_SQL_ROLLBACK, nullptr, nullptr, nullptr);
}

//------------------------------------------------------------
//Func : fts_query
//quotes every word of a user query (no FTS operators reach the engine) and
//scopes it to one session's tag; the expression is data bound to ?1 of QML_SQL_ARCHIVE_SEARCH,
//so it is built here at run time (the tag term from QML_SQL_ARCHIVE_TAG_MATCH_FMT)
//  in: id — session; query — user text
// out: FTS5 match expression
//------------------------------------------------------------
std::string fts_query(const qml_identity_t * id, const char * query)
{
    std::string q;
    std::string w;
    auto flush = [&]() {
        if (w.empty()) return;
        if (!q.empty()) q += " OR ";
        q += "\"";
        for (char c : w) { if (c == '"') q += "\"\""; else q += c; }
        q += "\"";
        w.clear();
    };
    for (const char * c = query; *c; c++)
    {
        if (*c == ' ' || *c == '\t' || *c == '\n') flush();
        else w += *c;
    }
    flush();
    char tag[32];
    snprintf(tag, sizeof tag, QML_SQL_ARCHIVE_TAG_MATCH_FMT, QML_CAST(unsigned long long, id->hash));
    return q.empty() ? std::string(tag) : std::string(tag) + " AND (" + q + ")";
}

//------------------------------------------------------------
//Func : sq_archive_search
//  in: m — backend; id — session; query — text; k — limit
//  in: out (out), out_n (out) — hits, best first
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_archive_search(qml_meta_backend_t * m, const qml_identity_t * id, const char * query, int k,
                               qml_archive_hit_t * out, int * out_n)
{
    *out_n = 0;
    stmt_t p(m, QML_SQL_ARCHIVE_SEARCH);
    if (!p)
        return QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO);
    std::string q = fts_query(id, query);
    sqlite3_bind_text(p, 1, q.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 2, k);
    while (*out_n < k && sqlite3_step(p) == SQLITE_ROW)
    {
        qml_archive_hit_t & h = out[(*out_n)++];
        memset(&h, 0, sizeof h);
        h.score = -sqlite3_column_double(p, 0);
        h.arch_seq = sqlite3_column_int64(p, 1);
        h.n_tokens = QML_CAST(uint32_t, sqlite3_column_int64(p, 2));
        h.turn_no = sqlite3_column_int64(p, 3);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : sq_wait_control
//sleeps until the DB directory changes (a post by any process) or the timeout
//  in: m — backend; timeout_ms — limit
// out: QML_OK (woken), QML_TIMEOUT
//------------------------------------------------------------
qml_status_t sq_wait_control(qml_meta_backend_t * m, int32_t timeout_ms)
{
    int fd = S(m)->pub.inotify_fd;
    if (fd < 0)
    {
        usleep(QML_CAST(useconds_t, timeout_ms) * 1000);
        return QML_TIMEOUT;
    }
    struct pollfd pf = { fd, POLLIN, 0 };
    int rc = poll(&pf, 1, timeout_ms);
    if (rc <= 0)
        return QML_TIMEOUT;
    char buf[4096];
    while (read(fd, buf, sizeof buf) > 0)
    {
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : sq_set_tenant
//row-level security scope (PostgreSQL); SQLite has none
//  in: m — backend; tenant_id — tenant
// out: QML_OK
//------------------------------------------------------------
qml_status_t sq_set_tenant(qml_meta_backend_t * m, const char * tenant_id)
{
    (void) m;
    (void) tenant_id;
    return QML_OK;
}

//------------------------------------------------------------
//Func : sq_rig_lex
//BM25 search inside one scope
//  in: m — backend; scope_hash; fts_query — FTS5 expression of the terms; k
//  in: out_ids (out), out_n (out) — up to k mem_ids, best first
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_rig_lex(qml_meta_backend_t * m, uint64_t scope_hash, const char * fts_query, int k,
                           int64_t * out_ids, int * out_n)
{
    *out_n = 0;
    if (!fts_query || !*fts_query || k <= 0)
        return QML_OK;
    // the match expression is data bound to ?1 of QML_SQL_MEMORY_LEX: scope tag term AND the caller's terms
    char tag[24];
    std::string q = std::string("tag:\"") + scope_tag(scope_hash, tag) + "\" AND (" + fts_query + ")";
    stmt_t p(m, QML_SQL_MEMORY_LEX);
    sqlite3_bind_text(p, 1, q.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 2, k);
    int rc;
    while ((rc = sqlite3_step(p)) == SQLITE_ROW && *out_n < k)
        out_ids[(*out_n)++] = sqlite3_column_int64(p, 0);
    return rc == SQLITE_DONE || rc == SQLITE_ROW ? QML_OK : db_err(m, "memory lex");
}

//------------------------------------------------------------
//Func : sq_rig_lex_in
//BM25 search inside one session of a scope (owner_hash 0 = the whole scope, sq_rig_lex)
//  in: m — backend; scope_hash; owner_hash; fts_query — FTS5 expression of the terms; k
//  in: out_ids (out), out_n (out) — up to k mem_ids, best first
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_rig_lex_in(qml_meta_backend_t * m, uint64_t scope_hash, uint64_t owner_hash, const char * fts_query,
                           int k, int64_t * out_ids, int * out_n)
{
    if (!owner_hash)
        return sq_rig_lex(m, scope_hash, fts_query, k, out_ids, out_n);
    *out_n = 0;
    if (!fts_query || !*fts_query || k <= 0)
        return QML_OK;
    char tag[24];
    std::string q = std::string("tag:\"") + scope_tag(scope_hash, tag) + "\" AND (" + fts_query + ")";
    stmt_t p(m, QML_SQL_MEMORY_LEX_IN);
    sqlite3_bind_text(p, 1, q.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 2, QML_CAST(sqlite3_int64, owner_hash));
    sqlite3_bind_int(p, 3, k);
    int rc;
    while ((rc = sqlite3_step(p)) == SQLITE_ROW && *out_n < k)
        out_ids[(*out_n)++] = sqlite3_column_int64(p, 0);
    return rc == SQLITE_DONE || rc == SQLITE_ROW ? QML_OK : db_err(m, "memory lex session");
}

//------------------------------------------------------------
//Func : sq_sync_full
//  in: m — backend; on — 1 = a commit waits for the disk, 0 = it does not
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t sq_sync_full(qml_meta_backend_t * m, int on)
{
    return exec_sql(m, on ? QML_SQL_PRAGMA_SYNC_FULL : QML_SQL_PRAGMA_SYNC_NORMAL);
}

const qml_meta_ops_t k_sqlite_ops = {
    sq_open, sq_close, sq_migrate, sq_begin, sq_commit, sq_rollback, mo_savepoint, mo_fence, mo_session_alloc, mo_session_get,
    mo_session_put, mo_session_del, mo_session_lock, mo_session_renew, mo_session_unlock, mo_session_set_date, mo_log_append, mo_log_read,
    mo_log_trim_to_archive, sq_archive_search, mo_seg_insert, mo_seg_set_ready, mo_seg_get, mo_seg_chain,
    mo_seg_mark_stale, mo_seg_delete, mo_seg_list_live, mo_seg_list_dead, mo_seg_list_lru, mo_tenant_get, mo_tenant_put,
    mo_key_get, mo_key_put, mo_audit_append, mo_audit_verify, mo_control_post, mo_control_claim, mo_control_finish,
    sq_wait_control, sq_set_tenant, mo_stats, mo_rig_put, mo_rig_scan, mo_rig_count, sq_rig_lex,
    mo_rig_text, mo_conv_put, mo_conv_find, mo_session_set_encrypted, mo_block_append, mo_block_list,
    mo_block_replace_log, mo_control_get, mo_session_ensure, mo_archive_read, mo_archive_append, mo_session_list,
    mo_session_title, mo_tenant_doc_get, mo_tenant_doc_put, mo_tenant_usage, mo_rig_row, mo_log_rewind, mo_forget_turns,
    mo_block_delete_archive, mo_seg_mac_put, mo_seg_mac_get, mo_audit_head, mo_turn_span, mo_turn_rows, mo_turn_near,
    sq_rig_lex_in, mo_session_set_vocab, mo_rig_time_rows, mo_rig_segments, mo_rig_segment_put,
    mo_images, mo_image_put, mo_rig_vec_put, mo_key_owners,
    mo_request_claim, mo_request_put, mo_request_pending, mo_request_wanted, mo_request_recover, sq_sync_full,
    mo_request_part, nullptr, mo_rig_texts,
};
} // namespace

//------------------------------------------------------------
//Func : qml_sqlite_meta_create
//constructs the SQLite meta backend (open happens through ops->open)
//  in: out (out) — backend
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_sqlite_meta_create(qml_meta_backend_t ** out)
{
    sq_t * s = new sq_t;
    memset(&s->pub, 0, sizeof s->pub);
    s->pub.base.ops = &k_sqlite_ops;
    s->pub.base.kind = QML_META_SQLITE;
    s->pub.inotify_fd = -1;
    s->pub.watch_fd = -1;
    *out = &s->pub.base;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_sqlite_meta_free
//frees a backend made by qml_sqlite_meta_create (after ops->close)
//  in: m — backend
// out: none
//------------------------------------------------------------
void qml_sqlite_meta_free(qml_meta_backend_t * m)
{
    delete S(m);
}
