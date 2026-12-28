// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/postgres/qml_pg_store.cpp — PostgreSQL meta backend (profile PG_IPC).
//
// The operations are store/sql/qml_meta_sql.inc, shared with the SQLite backend; this file gives them a driver over
// libpq and the statements of store/postgres/qml_pg_sql.h. Statements run through PQexecParams with typed parameters
// (int8, text, bytea), results in text form. Write transactions take one transaction advisory lock, so writers go one
// at a time as with SQLite's BEGIN IMMEDIATE, also across engine processes sharing the database. A second connection
// LISTENs on qml_control (a trigger notifies on every new command) for the control-plane wait. The facade serializes
// calls on the main connection.
//
// Round trips: a server on another machine answers one statement in 10 to 40 ms, and a question took 43 of them. So the
// writes of a transaction wait in a queue and go together (libpq pipeline) with its next read or its COMMIT, and a read
// that others always follow takes them along (pg_fence, pg_rig_scan). An error of a queued write comes with that read or
// with the COMMIT; the transaction is rolled back either way.

#include "qml/qml_platform.h"
#include "store/postgres/qml_pg_store.h"
#include "store/postgres/qml_pg_sql.h"
#include "common/qml_common.h"
#include "common/qml_unicode.h"

#include <libpq-fe.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <signal.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : param_t — one bound parameter
//------------------------------------------------------------
struct param_t
{
    Oid         type = 0;       // 20 int8, 25 text, 17 bytea
    std::string val;
    int         fmt = 0;        // 1 = binary (bytea)
    bool        null = true;
};

//------------------------------------------------------------
//Type : cmd_t — one statement to send: text and parameters
//------------------------------------------------------------
struct cmd_t
{
    std::string           sql;
    std::vector<param_t>  prm;
};

//------------------------------------------------------------
//Type : ahead_t — a read sent along with the one before it, and its result
//------------------------------------------------------------
struct ahead_t
{
    cmd_t       c;
    PGresult *  res = nullptr;
};

const size_t  k_queue_max = 256;             // queued writes of a transaction sent without waiting for a read (an import)
const size_t  k_queue_bytes = 4u << 20;
const int64_t k_ahead_us = 1000000;          // a result read ahead and not asked for in this time is dropped
const int64_t k_claim_us = 2000000;          // the control commands are looked up this often without a notification

//------------------------------------------------------------
//Type : pg_t — backend state behind qml_pg_meta_t
//------------------------------------------------------------
struct pg_t
{
    qml_pg_meta_t pub;          // must be first (conn[0] = main, conn[QML_PG_CONN_CONTROL] = LISTEN)
    int64_t       n_changed;    // rows of the last statement
    int64_t       id_last;      // first column of the last INSERT ... RETURNING
    std::string   err;          // message of the last failed statement
    std::string   sqlstate;
    bool                  in_tx;        // between pg_begin and pg_commit / pg_rollback
    bool                  sent;         // the server has seen a statement of the transaction
    std::vector<cmd_t>    queue;        // the transaction's statements not sent yet
    size_t                queue_bytes;
    std::vector<cmd_t>    want;         // reads that go with the next read
    std::vector<ahead_t>  ahead;        // their results, in order, until they are asked for
    int64_t               ahead_us;     // when they came
    std::atomic<bool>     quiet;        // the last pg_wait_control ended without a notification
    int64_t               claim_us;     // when the control commands were last looked up
};

//------------------------------------------------------------
//Func : mono_us
// out: monotonic microseconds
//------------------------------------------------------------
int64_t mono_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : S
//  in: m — backend
// out: derived state
//------------------------------------------------------------
inline pg_t * S(qml_meta_backend_t * m)
{
    return QML_PTR_CAST(pg_t *, m);
}

//------------------------------------------------------------
//Func : conn
//  in: m — backend
// out: the main connection
//------------------------------------------------------------
inline PGconn * conn(qml_meta_backend_t * m)
{
    return QML_PTR_CAST(PGconn *, S(m)->pub.conn[QML_PG_CONN_REQUEST]);
}

//------------------------------------------------------------
//Func : db_err
//  in: m — backend; what — operation
// out: QML_ERR_IO with the server's message (lock / serialization conflicts -> QML_ERR_BUSY)
//------------------------------------------------------------
qml_status_t db_err(qml_meta_backend_t * m, const char * what)
{
    const std::string & c = S(m)->sqlstate;
    const uint32_t code = c == "40001" || c == "40P01" || c == "55P03" ? QML_E_BUSY : QML_E_IO;
    const char * msg = !S(m)->err.empty() ? S(m)->err.c_str() : conn(m) ? PQerrorMessage(conn(m)) : "no connection";
    return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, code), "postgres %.80s: %s", what, msg);
}

//------------------------------------------------------------
//Type : db_stmt — one statement of the driver: text, parameters, result and the current row
//------------------------------------------------------------
struct db_stmt
{
    pg_t *                    b = nullptr;
    const char *              sql = nullptr;
    std::vector<param_t>      prm;
    PGresult *                res = nullptr;
    bool                      queued = false;   // a write waiting in the transaction's queue
    int                       row = -1, nrows = 0;
    std::vector<std::string>  bytea;      // decoded bytea values of the current row
    std::vector<int>          bytea_row;
};

const int DB_ROW = 100, DB_DONE = 101, DB_ERR = 1;

//------------------------------------------------------------
//Type : stmt_t — a statement for one use (released when the scope ends)
//------------------------------------------------------------
struct stmt_t
{
    db_stmt s;

    //------------------------------------------------------------
    //Func : stmt_t::stmt_t
    //  in: m — backend; sql — statement text
    // out: none
    //------------------------------------------------------------
    stmt_t(qml_meta_backend_t * m, const char * sql)
    {
        s.b = S(m);
        s.sql = sql;
    }

    //------------------------------------------------------------
    //Func : stmt_t::~stmt_t
    //  in: none
    // out: none
    //------------------------------------------------------------
    ~stmt_t()
    {
        if (s.res)
            PQclear(s.res);
    }

    //------------------------------------------------------------
    //Func : stmt_t::operator db_stmt *
    //  in: none
    // out: the statement
    //------------------------------------------------------------
    operator db_stmt *() { return &s; }
};

//------------------------------------------------------------
//Func : slot
//  in: p — statement; i — parameter (1-based)
// out: the parameter, the list grown to i
//------------------------------------------------------------
param_t & slot(db_stmt * p, int i)
{
    if (QML_CAST(int, p->prm.size()) < i)
        p->prm.resize(QML_CAST(size_t, i));
    return p->prm[QML_CAST(size_t, i) - 1];
}

//------------------------------------------------------------
//Func : bind_i64 / bind_text / bind_blob / bind_null
//  in: p — statement; i — parameter (1-based); value (copied)
// out: none
//------------------------------------------------------------
inline void bind_i64(db_stmt * p, int i, int64_t v)
{
    param_t & x = slot(p, i);
    x.type = 20;
    x.val = std::to_string(v);
    x.fmt = 0;
    x.null = false;
}

inline void bind_text(db_stmt * p, int i, const char * v)
{
    param_t & x = slot(p, i);
    x.type = 25;
    x.fmt = 0;
    x.null = false;
    // PostgreSQL refuses invalid UTF-8 in text: such bytes become U+FFFD (SQLite keeps them as they are)
    const size_t n = v ? strlen(v) : 0;
    std::vector<qml_cp_t> cps;
    if (n && (qml_utf8_decode(QML_PTR_CAST(const uint8_t *, v), n, cps) & QML_UC_INVALID))
    {
        x.val.clear();
        qml_utf8_sanitize(QML_PTR_CAST(const uint8_t *, v), n, x.val);
    }
    else
        x.val.assign(v ? v : "", n);
}

inline void bind_blob(db_stmt * p, int i, const void * v, uint64_t n)
{
    param_t & x = slot(p, i);
    x.type = 17;
    x.fmt = 1;
    x.null = !v;
    x.val.assign(v ? QML_PTR_CAST(const char *, v) : "", v ? QML_CAST(size_t, n) : 0);
}

inline void bind_null(db_stmt * p, int i)
{
    param_t & x = slot(p, i);
    x.type = 17;
    x.null = true;
}

//------------------------------------------------------------
//Func : drop_ahead
//  in: b — backend
// out: none (results read ahead and not asked for are freed)
//------------------------------------------------------------
void drop_ahead(pg_t * b)
{
    for (ahead_t & a : b->ahead)
        PQclear(a.res);
    b->ahead.clear();
}

//------------------------------------------------------------
//Func : note
//an executed statement's outcome kept in the backend: its error, or its row count and returned identity
//  in: b — backend; sql — text; res — result (NULL: none came)
// out: true when it succeeded
//------------------------------------------------------------
bool note(pg_t * b, const char * sql, PGresult * res)
{
    const ExecStatusType st = PQresultStatus(res);
    if (st != PGRES_COMMAND_OK && st != PGRES_TUPLES_OK)
    {
        PGconn * c = QML_PTR_CAST(PGconn *, b->pub.conn[QML_PG_CONN_REQUEST]);
        const char * e = res ? PQresultErrorMessage(res) : c ? PQerrorMessage(c) : "no connection";
        const char * code = res ? PQresultErrorField(res, PG_DIAG_SQLSTATE) : nullptr;
        b->err = e && *e ? e : "?";
        while (!b->err.empty() && (b->err.back() == '\n' || b->err.back() == ' '))
            b->err.pop_back();
        b->sqlstate = code ? code : "";
        return false;
    }
    b->err.clear();
    b->sqlstate.clear();
    const char * ct = PQcmdTuples(res);
    b->n_changed = ct && *ct ? atoll(ct) : 0;
    if (st == PGRES_TUPLES_OK && PQntuples(res) > 0 && PQnfields(res) > 0 && !strncmp(sql, "INSERT", 6))
        b->id_last = atoll(PQgetvalue(res, 0, 0));                        // INSERT ... RETURNING id
    return true;
}

//------------------------------------------------------------
//Func : send_all
//runs statements in order in one round trip (every bound parameter passed with its type: a statement may leave one
//unused). After one that fails the server runs none of the rest
//  in: b — backend; cmds — statements; res (out) — a result each (the caller's to clear), NULL where none came
// out: none
//------------------------------------------------------------
void send_all(pg_t * b, const std::vector<cmd_t> & cmds, std::vector<PGresult *> & res)
{
    PGconn * c = QML_PTR_CAST(PGconn *, b->pub.conn[QML_PG_CONN_REQUEST]);
    res.assign(cmds.size(), nullptr);
    if (!c)
        return;
#ifdef LIBPQ_HAS_PIPELINING
    const bool pipe = cmds.size() > 1 && PQenterPipelineMode(c);
#else
    const bool pipe = false;
#endif
    for (size_t k = 0; k < cmds.size(); k++)
    {
        const std::vector<param_t> & prm = cmds[k].prm;
        std::vector<Oid> types(prm.size());
        std::vector<const char *> vals(prm.size());
        std::vector<int> lens(prm.size()), fmts(prm.size());
        for (size_t i = 0; i < prm.size(); i++)
        {
            types[i] = prm[i].type ? prm[i].type : 25;
            vals[i] = prm[i].null ? nullptr : prm[i].val.data();
            lens[i] = QML_CAST(int, prm[i].val.size());
            fmts[i] = prm[i].fmt;
        }
        const int n = QML_CAST(int, prm.size());
        if (pipe)
        {
            if (!PQsendQueryParams(c, cmds[k].sql.c_str(), n, types.data(), vals.data(), lens.data(), fmts.data(), 0))
                break;
        }
        else
        {
            res[k] = PQexecParams(c, cmds[k].sql.c_str(), n, types.data(), vals.data(), lens.data(), fmts.data(), 0);
            const ExecStatusType st = PQresultStatus(res[k]);
            if (st != PGRES_COMMAND_OK && st != PGRES_TUPLES_OK)
                break;
        }
    }
#ifdef LIBPQ_HAS_PIPELINING
    if (!pipe)
        return;
    const bool synced = PQpipelineSync(c) == 1;
    for (size_t k = 0; k < cmds.size() && PQstatus(c) == CONNECTION_OK; k++)
    {
        res[k] = PQgetResult(c);
        while (PGresult * more = res[k] ? PQgetResult(c) : nullptr)      // the NULL that ends each statement's results
            PQclear(more);
    }
    if (synced && PQstatus(c) == CONNECTION_OK)
        PQclear(PQgetResult(c));                                          // PGRES_PIPELINE_SYNC
    PQexitPipelineMode(c);
#endif
}

//------------------------------------------------------------
//Func : flush
//sends the transaction's queued statements
//  in: b — backend
// out: true when all of them succeeded (none queued: true); the first error is kept for db_err
//------------------------------------------------------------
bool flush(pg_t * b)
{
    if (b->queue.empty())
        return true;
    std::vector<cmd_t> cmds;
    cmds.swap(b->queue);
    b->queue_bytes = 0;
    b->sent = true;
    std::vector<PGresult *> res;
    send_all(b, cmds, res);
    bool ok = true;
    for (size_t k = 0; k < cmds.size(); k++)
    {
        ok = ok && note(b, cmds[k].sql.c_str(), res[k]);
        PQclear(res[k]);
    }
    if (!ok)
        b->n_changed = 0;
    return ok;
}

//------------------------------------------------------------
//Func : is_write
//  in: sql — statement text
// out: true for a statement whose result nobody reads (a write without RETURNING, a savepoint)
//------------------------------------------------------------
bool is_write(const char * sql)
{
    for (const char * w : { "INSERT", "UPDATE", "DELETE", "SAVEPOINT", "RELEASE", "ROLLBACK TO" })
        if (!strncmp(sql, w, strlen(w)))
            return !strstr(sql, "RETURNING");
    return false;
}

//------------------------------------------------------------
//Func : same_cmd
//  in: c — a statement sent; p — a statement asked for
// out: true when text and parameters are the same
//------------------------------------------------------------
bool same_cmd(const cmd_t & c, const db_stmt * p)
{
    if (c.sql != p->sql || c.prm.size() != p->prm.size())
        return false;
    for (size_t i = 0; i < c.prm.size(); i++)
        if (c.prm[i].type != p->prm[i].type || c.prm[i].null != p->prm[i].null || c.prm[i].val != p->prm[i].val)
            return false;
    return true;
}

//------------------------------------------------------------
//Func : step
//runs the statement at its first step, then walks its rows. A write of a transaction is queued instead (its error comes
//with the transaction's next read or COMMIT); a read sends the queue before itself, or takes a result read ahead
//  in: p — statement
// out: DB_ROW (a row is current), DB_DONE, DB_ERR (message kept for db_err)
//------------------------------------------------------------
int step(db_stmt * p)
{
    if (p->queued)
        return DB_DONE;
    if (!p->res)
    {
        pg_t * b = p->b;
        if (!b->pub.conn[QML_PG_CONN_REQUEST])
            return DB_ERR;
        if (b->in_tx && is_write(p->sql))
        {
            drop_ahead(b);
            b->queue.push_back({ p->sql, p->prm });
            for (const param_t & x : p->prm)
                b->queue_bytes += x.val.size();
            p->queued = true;
            return (b->queue.size() < k_queue_max && b->queue_bytes < k_queue_bytes) || flush(b) ? DB_DONE : DB_ERR;
        }
        for (size_t k = 0; k < b->ahead.size() && mono_us() - b->ahead_us < k_ahead_us; k++)
            if (same_cmd(b->ahead[k].c, p))
            {
                p->res = b->ahead[k].res;
                b->ahead[k].res = nullptr;
                for (size_t i = 0; i < k; i++)
                    PQclear(b->ahead[i].res);
                b->ahead.erase(b->ahead.begin(), b->ahead.begin() + QML_CAST(std::ptrdiff_t, k + 1));
                break;
            }
        if (!p->res)
        {
            drop_ahead(b);
            std::vector<cmd_t> cmds, want;
            cmds.swap(b->queue);
            want.swap(b->want);
            b->queue_bytes = 0;
            b->sent = b->sent || b->in_tx;
            const size_t at = cmds.size();
            cmds.push_back({ p->sql, p->prm });
            for (cmd_t & w : want)
                cmds.push_back(std::move(w));
            std::vector<PGresult *> res;
            send_all(b, cmds, res);
            bool ok = true;
            for (size_t k = 0; k < at; k++)
            {
                ok = ok && note(b, cmds[k].sql.c_str(), res[k]);
                PQclear(res[k]);
            }
            p->res = res[at];
            for (size_t k = at + 1; k < cmds.size(); k++)
                if (ok && PQresultStatus(res[k]) == PGRES_TUPLES_OK)
                    b->ahead.push_back({ std::move(cmds[k]), res[k] });
                else
                    PQclear(res[k]);
            b->ahead_us = mono_us();
            if (!ok)
                return DB_ERR;                                            // a queued write failed: this read did not run
        }
        if (!note(b, p->sql, p->res))
            return DB_ERR;
        p->nrows = PQresultStatus(p->res) == PGRES_TUPLES_OK ? PQntuples(p->res) : 0;
        p->row = -1;
    }
    return ++p->row < p->nrows ? DB_ROW : DB_DONE;
}

//------------------------------------------------------------
//Func : reset
//  in: p — statement, run again at the next step (bind the parameters again)
// out: none
//------------------------------------------------------------
inline void reset(db_stmt * p)
{
    if (p->res)
        PQclear(p->res);
    p->res = nullptr;
    p->queued = false;
    p->row = -1;
    p->nrows = 0;
}

//------------------------------------------------------------
//Func : col_null / col_i64 / col_int / col_double / col_text
//  in: p — statement on a row; c — column (0-based)
// out: the value (NULL: 0, text NULL)
//------------------------------------------------------------
inline bool col_null(db_stmt * p, int c)
{
    return !p->res || p->row < 0 || p->row >= p->nrows || PQgetisnull(p->res, p->row, c);
}

inline int64_t col_i64(db_stmt * p, int c)
{
    return col_null(p, c) ? 0 : atoll(PQgetvalue(p->res, p->row, c));
}

inline int col_int(db_stmt * p, int c)
{
    return QML_CAST(int, col_i64(p, c));
}

inline double col_double(db_stmt * p, int c)
{
    return col_null(p, c) ? 0.0 : strtod(PQgetvalue(p->res, p->row, c), nullptr);
}

inline const char * col_text(db_stmt * p, int c)
{
    return col_null(p, c) ? nullptr : PQgetvalue(p->res, p->row, c);
}

//------------------------------------------------------------
//Func : bytea_of
//a bytea column of the current row, decoded from the text form (\x hex) once per row
//  in: p — statement on a row; c — column
// out: the bytes
//------------------------------------------------------------
const std::string & bytea_of(db_stmt * p, int c)
{
    if (QML_CAST(int, p->bytea.size()) <= c)
    {
        p->bytea.resize(QML_CAST(size_t, c) + 1);
        p->bytea_row.resize(QML_CAST(size_t, c) + 1, -1);
    }
    std::string & out = p->bytea[QML_CAST(size_t, c)];
    if (p->bytea_row[QML_CAST(size_t, c)] == p->row)
        return out;
    p->bytea_row[QML_CAST(size_t, c)] = p->row;
    out.clear();
    if (col_null(p, c))
        return out;
    const char * t = PQgetvalue(p->res, p->row, c);
    if (t[0] == '\\' && t[1] == 'x')
    {
        auto hex = [](char h) { return h <= '9' ? h - '0' : (h | 0x20) - 'a' + 10; };
        for (const char * q = t + 2; q[0] && q[1]; q += 2)
            out.push_back(QML_CAST(char, hex(q[0]) << 4 | hex(q[1])));
    }
    else
        out.assign(t, QML_CAST(size_t, PQgetlength(p->res, p->row, c)));
    return out;
}

//------------------------------------------------------------
//Func : col_blob / col_bytes
//  in: p — statement on a row; c — column
// out: bytes of a bytea column (NULL for SQL NULL) / their count (text columns: the text length)
//------------------------------------------------------------
inline const void * col_blob(db_stmt * p, int c)
{
    return col_null(p, c) ? nullptr : bytea_of(p, c).data();
}

inline int col_bytes(db_stmt * p, int c)
{
    if (col_null(p, c))
        return 0;
    return PQftype(p->res, c) == 17 ? QML_CAST(int, bytea_of(p, c).size()) : PQgetlength(p->res, p->row, c);
}

//------------------------------------------------------------
//Func : changes / last_id
//  in: m — backend
// out: rows of the last statement (a queued one is sent first) / identity returned by the last INSERT
//------------------------------------------------------------
inline int64_t changes(qml_meta_backend_t * m)
{
    flush(S(m));
    return S(m)->n_changed;
}

inline int64_t last_id(qml_meta_backend_t * m)
{
    return S(m)->id_last;
}

//------------------------------------------------------------
//Func : insert_token_rows
//token rows of one append in one statement (unnest of int8 arrays): one round trip for a turn instead of one per row
//  in: m — backend; kind — 0 log (positions of the rows), 1 archive (seq0 + i); owner — stored owner_hash
//  in: seq0 — first archive sequence; recs, n — rows; now — archived_at (archive)
// out: QML_OK, DB error (db_err holds the message)
//------------------------------------------------------------
qml_status_t insert_token_rows(qml_meta_backend_t * m, int kind, int64_t owner, int64_t seq0, const qml_token_rec_t * recs, size_t n,
                               int64_t now)
{
    std::string a[5];
    for (std::string & x : a)
        x = "{";
    for (size_t i = 0; i < n; i++)
    {
        const char * sep = i ? "," : "";
        a[0] += sep + std::to_string(kind ? seq0 + QML_CAST(int64_t, i) : recs[i].pos);
        a[1] += sep + std::to_string(recs[i].token_id);
        a[2] += sep + std::to_string(recs[i].turn_no);
        a[3] += sep + std::to_string(recs[i].role);
        a[4] += sep + std::to_string(recs[i].flags);
    }
    for (std::string & x : a)
        x += "}";
    stmt_t p(m, kind ? QML_PG_SQL_ARCHIVE_APPEND_ROWS : QML_PG_SQL_LOG_APPEND_ROWS);
    bind_i64(p, 1, owner);
    for (int i = 0; i < 4; i++)
        bind_text(p, 2 + i, a[i].c_str());
    if (kind)
        bind_i64(p, 6, now);
    else
        bind_text(p, 6, a[4].c_str());
    return step(p) == DB_DONE ? QML_OK : QML_ERR_IO;
}

#include "store/sql/qml_meta_sql.inc"

//------------------------------------------------------------
//Func : exec_sql
//statements without parameters or results (several allowed)
//  in: c — connection; sql — text
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t exec_sql(PGconn * c, const char * sql)
{
    PGresult * r = PQexec(c, sql);
    const ExecStatusType st = PQresultStatus(r);
    qml_status_t out = QML_OK;
    if (st != PGRES_COMMAND_OK && st != PGRES_TUPLES_OK)
        out = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "postgres: %s", PQresultErrorMessage(r));
    PQclear(r);
    return out;
}

//------------------------------------------------------------
//Func : pg_open
//two connections (main, LISTEN), the schema, LISTEN qml_control
//  in: m — backend; p — store parameters (p->pg: socket directory / host, database, user, search_path)
// out: QML_OK, QML_ERR_IO, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t pg_open(qml_meta_backend_t * m, const qml_store_params_t * p)
{
    pg_t * s = S(m);
    s->pub.params = p->pg;
    for (int i : { QML_CAST(int, QML_PG_CONN_REQUEST), QML_CAST(int, QML_PG_CONN_CONTROL) })
    {
        qml_status_t r = qml_pg_connect(&p->pg, &s->pub.conn[i]);
        if (r != QML_OK)
            return r;
    }
    int32_t v = 0;
    qml_status_t r = m->ops->migrate(m, &v);
    if (r == QML_OK)
        r = exec_sql(QML_PTR_CAST(PGconn *, s->pub.conn[QML_PG_CONN_CONTROL]), QML_PG_SQL_LISTEN_CONTROL);
    s->pub.listening = r == QML_OK;
    s->pub.schema_version = v;
    return r;
}

//------------------------------------------------------------
//Func : pg_close
//  in: m — backend
// out: none
//------------------------------------------------------------
void pg_close(qml_meta_backend_t * m)
{
    drop_ahead(S(m));
    for (struct pg_conn *& c : S(m)->pub.conn)
    {
        if (c)
            PQfinish(QML_PTR_CAST(PGconn *, c));
        c = nullptr;
    }
}

//------------------------------------------------------------
//Func : pg_migrate
//creates the tables (QML_PG_DDL_ALL, idempotent) under the advisory lock and records the schema version
//  in: m — backend; out_version (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED (newer schema than this code)
//------------------------------------------------------------
qml_status_t pg_migrate(qml_meta_backend_t * m, int32_t * out_version)
{
    PGconn * c = conn(m);
    qml_status_t r = exec_sql(c, QML_PG_SQL_BEGIN_WRITE);
    if (r != QML_OK)
        return r;
    // a new database has no qml_meta yet: version 0
    int v = 0;
    PGresult * t = PQexec(c, QML_PG_SQL_HAS_META);
    const bool have = PQresultStatus(t) == PGRES_TUPLES_OK && PQntuples(t) == 1 && PQgetvalue(t, 0, 0)[0] == 't';
    PQclear(t);
    if (have)
    {
        PGresult * q = PQexec(c, QML_PG_SQL_SCHEMA_VERSION_GET);
        if (PQresultStatus(q) == PGRES_TUPLES_OK && PQntuples(q) == 1)
            v = atoi(PQgetvalue(q, 0, 0));
        PQclear(q);
    }
    if (v > QML_PG_SCHEMA_VERSION)
    {
        exec_sql(c, QML_PG_SQL_ROLLBACK);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_UNSUPPORTED), "schema version %d newer than %d", v, QML_PG_SCHEMA_VERSION);
    }
    r = exec_sql(c, QML_PG_DDL_ALL);
    if (r == QML_OK && v < 7)
        r = exec_sql(c, QML_PG_DDL_REQUEST);
    if (r == QML_OK)
        r = exec_sql(c, QML_PG_SQL_SCHEMA_VERSION_SET);
    if (r != QML_OK)
        exec_sql(c, QML_PG_SQL_ROLLBACK);
    *out_version = QML_PG_SCHEMA_VERSION;
    return r;
}

//------------------------------------------------------------
//Func : pg_begin
//write transaction: one writer at a time (transaction advisory lock), as SQLite's BEGIN IMMEDIATE. It goes to the server
//with the transaction's first read or its COMMIT; one that asks nothing of the server never goes
//  in: m — backend
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_begin(qml_meta_backend_t * m)
{
    pg_t * b = S(m);
    if (!conn(m))
        return db_err(m, "begin");
    drop_ahead(b);
    b->want.clear();
    b->queue.clear();
    b->queue_bytes = 0;
    b->queue.push_back({ QML_PG_SQL_BEGIN, {} });
    b->queue.push_back({ QML_PG_SQL_WRITE_LOCK, {} });
    b->in_tx = true;
    b->sent = false;
    return QML_OK;
}

//------------------------------------------------------------
//Func : pg_commit
//  in: m — backend
// out: QML_OK (durable: synchronous_commit), QML_ERR_BUSY, QML_ERR_IO (also: a queued write failed)
//------------------------------------------------------------
qml_status_t pg_commit(qml_meta_backend_t * m)
{
    pg_t * b = S(m);
    drop_ahead(b);
    b->in_tx = false;
    if (!b->sent && b->queue.size() == 2)                      // BEGIN and the lock alone
    {
        b->queue.clear();
        return QML_OK;
    }
    std::vector<cmd_t> cmds;
    cmds.swap(b->queue);
    b->queue_bytes = 0;
    cmds.push_back({ QML_PG_SQL_COMMIT, {} });
    std::vector<PGresult *> res;
    send_all(b, cmds, res);
    bool ok = true;
    for (size_t k = 0; k < cmds.size(); k++)
        ok = ok && note(b, cmds[k].sql.c_str(), res[k]);
    // a transaction that had a failed statement ends in ROLLBACK: COMMIT reports it as a command tag only
    if (ok && strcmp(PQcmdStatus(res.back()), QML_PG_SQL_COMMIT_TAG))
        ok = false, b->err = "rolled back";
    for (PGresult * r : res)
        PQclear(r);
    return ok ? QML_OK : db_err(m, "commit");
}

//------------------------------------------------------------
//Func : pg_rollback
//  in: m — backend
// out: none
//------------------------------------------------------------
void pg_rollback(qml_meta_backend_t * m)
{
    pg_t * b = S(m);
    drop_ahead(b);
    b->want.clear();
    b->queue.clear();
    b->queue_bytes = 0;
    b->in_tx = false;
    if (conn(m) && PQtransactionStatus(conn(m)) != PQTRANS_IDLE)
        exec_sql(conn(m), QML_PG_SQL_ROLLBACK);
}

//------------------------------------------------------------
//Func : pg_savepoint
//mo_savepoint, with the errors of the write's queued statements: they belong to this write, not to the next one of the
//group. A write that fails at its release is undone here
//  in: m — backend; action — 0 open, 1 release (keep), 2 roll back to it and release
// out: QML_OK, QML_ERR_BUSY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_savepoint(qml_meta_backend_t * m, int action)
{
    pg_t * b = S(m);
    if (action == 2)
        flush(b);                                              // SAVEPOINT itself may still be queued
    qml_status_t r = mo_savepoint(m, action);
    if (action != 1 || (r == QML_OK && flush(b)))
        return r;
    const std::string err = b->err, state = b->sqlstate;
    mo_savepoint(m, 2);
    flush(b);
    b->err = err;
    b->sqlstate = state;
    return db_err(m, "write");
}

//------------------------------------------------------------
//Func : ask_ahead
//  in: b — backend; p — a statement with its parameters, sent with the next read
// out: none
//------------------------------------------------------------
void ask_ahead(pg_t * b, const db_stmt * p)
{
    b->want.push_back({ p->sql, p->prm });
}

//------------------------------------------------------------
//Func : pg_fence
//mo_fence, with the log's next position in the same round trip (mo_log_append asks for it next)
//  in: m — backend; owner_hash — session; epoch — caller's epoch
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t pg_fence(qml_meta_backend_t * m, uint64_t owner_hash, int64_t epoch)
{
    stmt_t p(m, QML_SQL_LOG_NEXT_POS);
    bind_i64(p, 1, i64(owner_hash));
    S(m)->want.clear();
    ask_ahead(S(m), p);
    return mo_fence(m, owner_hash, epoch);
}

//------------------------------------------------------------
//Func : pg_rig_scan
//mo_rig_scan; when a cached scope looks for new rows, what the RIG index reads after it goes in the same round trip: the
//new rows without a vector, their texts and the scope's two counts
//  in: m — backend; scope_hash; dim; after_id; rows, vecs, out_n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_rig_scan(qml_meta_backend_t * m, uint64_t scope_hash, uint32_t dim, int64_t after_id, qml_rig_row_t ** rows, float ** vecs,
                         size_t * out_n)
{
    if (dim && after_id > 0)
    {
        stmt_t z(m, QML_SQL_MEMORY_SCAN), t(m, QML_SQL_MEMORY_TEXTS), c(m, QML_SQL_MEMORY_COUNT), c0(m, QML_SQL_MEMORY_COUNT);
        bind_i64(z, 1, i64(scope_hash));
        bind_i64(z, 2, 0);
        bind_i64(z, 3, after_id);
        bind_i64(t, 1, i64(scope_hash));
        bind_i64(t, 2, after_id);
        bind_i64(c, 1, i64(scope_hash));
        bind_i64(c, 2, QML_CAST(int, dim));
        bind_i64(c0, 1, i64(scope_hash));
        bind_i64(c0, 2, 0);
        S(m)->want.clear();
        for (const db_stmt * p : { &z.s, &t.s, &c.s, &c0.s })
            ask_ahead(S(m), p);
    }
    return mo_rig_scan(m, scope_hash, dim, after_id, rows, vecs, out_n);
}

//------------------------------------------------------------
//Func : web_terms
//the words of a text as a websearch_to_tsquery expression: each word quoted (no operator reaches the parser), words
//joined by "or" (the archive search of a question; the RIG word search takes FTS5 expressions: tsquery_of)
//  in: text — words, or an FTS5 OR expression
// out: expression, "" for no word
//------------------------------------------------------------
std::string web_terms(const char * text)
{
    std::string q, w;
    auto flush = [&]() {
        if (w.empty() || w == "OR")
        {
            w.clear();
            return;
        }
        if (!q.empty())
            q += " or ";
        q += '"' + w + '"';
        w.clear();
    };
    for (const char * c = text ? text : ""; *c; c++)
        if (*c == ' ' || *c == '\t' || *c == '\n')
            flush();
        else if (*c != '"')
            w += *c;
    flush();
    return q;
}

//------------------------------------------------------------
//Func : tsquery_of
//an FTS5 match expression of the RIG word search (qml_rig_lex: quoted terms joined by OR; the identifier query: quoted
//terms side by side, AND, parentheses) as a to_tsquery expression of the same meaning: each term single-quoted (the
//'simple' configuration splits it as the stored text, a term of several words becomes a phrase), AND and terms side by
//side as &, OR as |, NOT as & !, parentheses kept. web_terms joined everything by or: the identifier query (every
//identifier AND the question's words) matched rows that held any one word, unlike SQLite (on PostgreSQL rows of the context's turns came in, and the memo was not put in again at the question)
//  in: fts — FTS5 expression
// out: to_tsquery expression, "" for no term
//------------------------------------------------------------
std::string tsquery_of(const char * fts)
{
    std::vector<std::string> out;                               // terms, "&", "|", "!", "(", ")"
    bool operand = false;                                       // the last token ends an operand: a next operand is ANDed
    int depth = 0;
    auto term = [&](const std::string & t) {
        if (t.empty())
            return;
        if (operand)
            out.push_back("&");
        std::string q = "'";
        for (char c : t)
        {
            if (c == '\'' || c == '\\')
                q += c;                                         // doubled quote, escaped backslash
            q += c;
        }
        out.push_back(q + "'");
        operand = true;
    };
    for (const char * c = fts ? fts : ""; *c;)
    {
        if (*c == ' ' || *c == '\t' || *c == '\n')
            c++;
        else if (*c == '"')
        {
            std::string t;
            for (c++; *c; c++)
                if (*c == '"')
                {
                    if (c[1] != '"')
                        break;
                    t += *c++;                                  // "" inside a term: one quote
                }
                else
                    t += *c;
            if (*c)
                c++;
            term(t);
        }
        else if (*c == '(')
        {
            if (operand)
                out.push_back("&");
            out.push_back("(");
            operand = false;
            depth++;
            c++;
        }
        else if (*c == ')')
        {
            if (depth > 0 && operand)
            {
                out.push_back(")");
                depth--;
            }
            c++;
        }
        else
        {
            std::string w;
            for (; *c && *c != ' ' && *c != '\t' && *c != '\n' && *c != '"' && *c != '(' && *c != ')'; c++)
                w += *c;
            if ((w == "AND" || w == "OR" || w == "NOT") && operand)
            {
                out.push_back(w == "OR" ? "|" : "&");
                if (w == "NOT")
                    out.push_back("!");
                operand = false;
            }
            else if (w != "AND" && w != "OR" && w != "NOT")
                term(w);
        }
    }
    while (!out.empty() && !operand && out.back() != ")")
    {
        out.pop_back();                                         // a trailing operator or open parenthesis
        operand = !out.empty() && (out.back() == ")" || out.back()[0] == '\'');
    }
    for (; depth > 0; depth--)
        out.push_back(")");
    std::string q;
    for (const std::string & t : out)
        q += (q.empty() ? "" : " ") + t;
    return q;
}

//------------------------------------------------------------
//Func : pg_archive_search
//  in: m — backend; id — session; query — text; k — limit; out (out), out_n (out) — hits, best first
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_archive_search(qml_meta_backend_t * m, const qml_identity_t * id, const char * query, int k,
                               qml_archive_hit_t * out, int * out_n)
{
    *out_n = 0;
    char tag[24];
    snprintf(tag, sizeof tag, QML_SQL_ARCHIVE_TAG_FMT, QML_CAST(unsigned long long, id->hash));
    const std::string q = web_terms(query);
    stmt_t p(m, q.empty() ? QML_PG_SQL_ARCHIVE_SEARCH_ALL : QML_PG_SQL_ARCHIVE_SEARCH_TERMS);
    bind_text(p, 1, tag);
    bind_i64(p, 2, k);
    if (!q.empty())
        bind_text(p, 3, q.c_str());
    int rc;
    while (*out_n < k && (rc = step(p)) == DB_ROW)
    {
        qml_archive_hit_t & h = out[(*out_n)++];
        memset(&h, 0, sizeof h);
        h.score = col_double(p, 0);
        h.arch_seq = col_i64(p, 1);
        h.n_tokens = QML_CAST(uint32_t, col_i64(p, 2));
        h.turn_no = col_i64(p, 3);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : pg_rig_lex
//full-text search inside one scope (ts_rank_cd; BM25 in the SQLite backend)
//  in: m — backend; scope_hash; fts_query — terms (qml_rig_lex); k; out_ids (out), out_n (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_rig_lex(qml_meta_backend_t * m, uint64_t scope_hash, const char * fts_query, int k, int64_t * out_ids, int * out_n)
{
    *out_n = 0;
    const std::string q = tsquery_of(fts_query);
    if (q.empty() || k <= 0)
        return QML_OK;
    char tag[24];
    stmt_t p(m, QML_PG_SQL_MEMORY_LEX);
    bind_text(p, 1, scope_tag(scope_hash, tag));
    bind_text(p, 2, q.c_str());
    bind_i64(p, 3, k);
    int rc;
    while ((rc = step(p)) == DB_ROW && *out_n < k)
        out_ids[(*out_n)++] = col_i64(p, 0);
    return rc == DB_DONE || rc == DB_ROW ? QML_OK : db_err(m, "memory lex");
}

//------------------------------------------------------------
//Func : pg_rig_lex_in
//full-text search inside one session of a scope (owner_hash 0 = the whole scope, pg_rig_lex)
//  in: m — backend; scope_hash; owner_hash; fts_query — terms (qml_rig_lex); k; out_ids (out), out_n (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_rig_lex_in(qml_meta_backend_t * m, uint64_t scope_hash, uint64_t owner_hash, const char * fts_query, int k,
                           int64_t * out_ids, int * out_n)
{
    if (!owner_hash)
        return pg_rig_lex(m, scope_hash, fts_query, k, out_ids, out_n);
    *out_n = 0;
    const std::string q = tsquery_of(fts_query);
    if (q.empty() || k <= 0)
        return QML_OK;
    char tag[24];
    stmt_t p(m, QML_PG_SQL_MEMORY_LEX_IN);
    bind_text(p, 1, scope_tag(scope_hash, tag));
    bind_text(p, 2, q.c_str());
    bind_i64(p, 3, k);
    bind_i64(p, 4, QML_CAST(int64_t, owner_hash));
    int rc;
    while ((rc = step(p)) == DB_ROW && *out_n < k)
        out_ids[(*out_n)++] = col_i64(p, 0);
    return rc == DB_DONE || rc == DB_ROW ? QML_OK : db_err(m, "memory lex session");
}

//------------------------------------------------------------
//Func : wait_on
//sleeps until a notification on a listening connection (a command posted by any process) or the timeout
//  in: c — connection, NULL = only sleep; timeout_ms — limit
// out: QML_OK (woken), QML_TIMEOUT
//------------------------------------------------------------
qml_status_t wait_on(PGconn * c, int32_t timeout_ms)
{
    auto drain = [&]() {
        bool got = false;
        while (PGnotify * n = PQnotifies(c))
        {
            got = true;
            PQfreemem(n);
        }
        return got;
    };
    if (!c || !PQconsumeInput(c))                             // a lost connection is readable for ever
    {
        usleep(QML_CAST(useconds_t, timeout_ms) * 1000);
        return QML_TIMEOUT;
    }
    if (drain())
        return QML_OK;
    struct pollfd pf = { PQsocket(c), POLLIN, 0 };
    if (poll(&pf, 1, timeout_ms) <= 0 || !PQconsumeInput(c))
        return QML_TIMEOUT;
    return drain() ? QML_OK : QML_TIMEOUT;
}

//------------------------------------------------------------
//Func : pg_wait_control
//  in: m — backend; timeout_ms — limit
// out: QML_OK (woken), QML_TIMEOUT
//------------------------------------------------------------
qml_status_t pg_wait_control(qml_meta_backend_t * m, int32_t timeout_ms)
{
    pg_t * b = S(m);
    const qml_status_t r = wait_on(b->pub.listening ? QML_PTR_CAST(PGconn *, b->pub.conn[QML_PG_CONN_CONTROL]) : nullptr, timeout_ms);
    b->quiet.store(b->pub.listening && r != QML_OK);
    return r;
}

//------------------------------------------------------------
//Func : pg_control_claim
//mo_control_claim, but right after a wait that no command ended the server is asked only every k_claim_us: the control
//thread looks five times a second, and each look held the connection for three round trips
//  in: m — backend; node_id, pid — claimer; out (out) — command
// out: QML_OK, QML_EMPTY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_control_claim(qml_meta_backend_t * m, uint64_t node_id, int32_t pid, qml_control_cmd_t * out)
{
    pg_t * b = S(m);
    if (b->quiet.exchange(false) && mono_us() - b->claim_us < k_claim_us)
        return QML_EMPTY;
    b->claim_us = mono_us();
    return mo_control_claim(m, node_id, pid, out);
}

//------------------------------------------------------------
//Func : pg_request_wait
//as pg_wait_control on a connection of its own, opened by the first call: a notification wakes one waiter per connection
//  in: m — backend; timeout_ms — limit
// out: QML_OK (woken), QML_TIMEOUT
//------------------------------------------------------------
qml_status_t pg_request_wait(qml_meta_backend_t * m, int32_t timeout_ms)
{
    struct pg_conn *& c = S(m)->pub.conn[QML_PG_CONN_QUESTION];
    if (!c && qml_pg_connect(&S(m)->pub.params, &c) == QML_OK && exec_sql(QML_PTR_CAST(PGconn *, c), QML_PG_SQL_LISTEN_CONTROL) == QML_OK)
        return QML_OK;                                        // what came before LISTEN
    return wait_on(QML_PTR_CAST(PGconn *, c), timeout_ms);
}

//------------------------------------------------------------
//Func : pg_request_wanted
//a CALL that has ended leaves its row: removed here
//  in: m — backend; cmd_id
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t pg_request_wanted(qml_meta_backend_t * m, int64_t cmd_id)
{
    stmt_t p(m, QML_PG_SQL_REQUEST_LEFT_ONE);
    bind_i64(p, 1, cmd_id);
    step(p);
    return mo_request_wanted(m, cmd_id);
}

//------------------------------------------------------------
//Func : pg_request_recover
//mo_request_recover, and the rows of CALLs that have ended
//  in: m — backend; pid — this process; first — 1 = also claims under its own number
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_request_recover(qml_meta_backend_t * m, int32_t pid, int first)
{
    stmt_t p(m, QML_PG_SQL_REQUEST_LEFT_ALL);
    const qml_status_t r = step_done(m, p, "request rows left");
    return r == QML_OK ? mo_request_recover(m, pid, first) : r;
}

//------------------------------------------------------------
//Func : pg_sync_full
//  in: m — backend; on — 1 = a commit waits for the disk as the server is set, 0 = it does not
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_sync_full(qml_meta_backend_t * m, int on)
{
    return exec_sql(conn(m), on ? QML_PG_SQL_SYNC_DEFAULT : QML_PG_SQL_SYNC_OFF);
}

//------------------------------------------------------------
//Func : pg_set_tenant
//row-level security scope: not used yet (qml_pg_params_t.use_rls)
//  in: m — backend; tenant_id — tenant
// out: QML_OK
//------------------------------------------------------------
qml_status_t pg_set_tenant(qml_meta_backend_t * m, const char * tenant_id)
{
    (void) m;
    (void) tenant_id;
    return QML_OK;
}

const qml_meta_ops_t k_pg_ops = {
    pg_open, pg_close, pg_migrate, pg_begin, pg_commit, pg_rollback, pg_savepoint, pg_fence, mo_session_alloc, mo_session_get,
    mo_session_put, mo_session_del, mo_session_lock, mo_session_renew, mo_session_unlock, mo_session_set_date, mo_log_append, mo_log_read,
    mo_log_trim_to_archive, pg_archive_search, mo_seg_insert, mo_seg_set_ready, mo_seg_get, mo_seg_chain,
    mo_seg_mark_stale, mo_seg_delete, mo_seg_list_live, mo_seg_list_dead, mo_seg_list_lru, mo_tenant_get, mo_tenant_put,
    mo_key_get, mo_key_put, mo_audit_append, mo_audit_verify, mo_control_post, pg_control_claim, mo_control_finish,
    pg_wait_control, pg_set_tenant, mo_stats, mo_rig_put, pg_rig_scan, mo_rig_count, pg_rig_lex,
    mo_rig_text, mo_conv_put, mo_conv_find, mo_session_set_encrypted, mo_block_append, mo_block_list,
    mo_block_replace_log, mo_control_get, mo_session_ensure, mo_archive_read, mo_archive_append, mo_session_list,
    mo_session_title, mo_tenant_doc_get, mo_tenant_doc_put, mo_tenant_usage, mo_rig_row, mo_log_rewind, mo_forget_turns,
    mo_block_delete_archive, mo_seg_mac_put, mo_seg_mac_get, mo_audit_head, mo_turn_span, mo_turn_rows, mo_turn_near,
    pg_rig_lex_in, mo_session_set_vocab, mo_rig_time_rows, mo_rig_segments, mo_rig_segment_put,
    mo_images, mo_image_put, mo_rig_vec_put, mo_key_owners,
    mo_request_claim, mo_request_put, mo_request_pending, pg_request_wanted, pg_request_recover, pg_sync_full,
    mo_request_part, pg_request_wait, mo_rig_texts,
};
} // namespace

//------------------------------------------------------------
//Func : qml_pg_conninfo
//  in: p — parameters; buf (out), buf_size — conninfo (no password: libpq reads PGPASSFILE / .pgpass)
// out: QML_OK, QML_ERR_INVALID_ARG (empty host or database)
//------------------------------------------------------------
qml_status_t qml_pg_conninfo(const qml_pg_params_t * p, char * buf, size_t buf_size)
{
    if (!p->host[0] || !p->dbname[0])
        return qml_error_set(QML_ERR_INVALID_ARG, "postgres: host (socket directory) and database are required");
    std::string s = "host='" + std::string(p->host) + "' dbname='" + p->dbname + "' application_name='qml-engine'";
    if (p->user[0])
        s += " user='" + std::string(p->user) + "'";
    if (p->port)
        s += " port=" + std::to_string(p->port);
    s += " connect_timeout=" + std::to_string(p->connect_timeout_ms > 0 ? (p->connect_timeout_ms + 999) / 1000 : 10);
    if (s.size() + 1 > buf_size)
        return qml_error_set(QML_ERR_INVALID_ARG, "postgres: conninfo too long");
    snprintf(buf, buf_size, "%s", s.c_str());
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_pg_connect
//one connection: search_path and statement_timeout from the parameters
//  in: p — parameters; out (out) — connection
// out: QML_OK, QML_ERR_IO, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_pg_connect(const qml_pg_params_t * p, struct pg_conn ** out)
{
    *out = nullptr;
    char ci[1024];
    qml_status_t r = qml_pg_conninfo(p, ci, sizeof ci);
    if (r != QML_OK)
        return r;
    PGconn * c = PQconnectdb(ci);
    if (PQstatus(c) != CONNECTION_OK)
    {
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "postgres connect (%s / %s): %s", p->host, p->dbname, PQerrorMessage(c));
        PQfinish(c);
        return r;
    }
    std::string set = QML_PG_SQL_QUIET;
    char part[2 * sizeof p->schema + 128];
    if (p->schema[0])
    {
        snprintf(part, sizeof part, QML_PG_SQL_SCHEMA_FMT, p->schema, p->schema);
        set += part;
    }
    if (p->statement_timeout_ms > 0)
    {
        snprintf(part, sizeof part, QML_PG_SQL_TIMEOUT_FMT, QML_CAST(int, p->statement_timeout_ms));
        set += part;
    }
    if ((r = exec_sql(c, set.c_str())) != QML_OK)
    {
        PQfinish(c);
        return r;
    }
    *out = QML_PTR_CAST(struct pg_conn *, c);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_pg_meta_create
//  in: out (out) — backend (open through ops->open)
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_pg_meta_create(qml_meta_backend_t ** out)
{
    pg_t * s = new pg_t();
    memset(&s->pub, 0, sizeof s->pub);
    s->pub.base.ops = &k_pg_ops;
    s->pub.base.kind = QML_META_POSTGRES;
    *out = &s->pub.base;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_pg_meta_free
//  in: m — backend made by qml_pg_meta_create (after ops->close)
// out: none
//------------------------------------------------------------
void qml_pg_meta_free(qml_meta_backend_t * m)
{
    delete S(m);
}
