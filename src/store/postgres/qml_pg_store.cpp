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

#include "qml/qml_platform.h"
#include "store/postgres/qml_pg_store.h"
#include "store/postgres/qml_pg_sql.h"
#include "common/qml_common.h"
#include "common/qml_unicode.h"

#include <libpq-fe.h>

#include <algorithm>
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
//Type : pg_t — backend state behind qml_pg_meta_t
//------------------------------------------------------------
struct pg_t
{
    qml_pg_meta_t pub;          // must be first (conn[0] = main, conn[QML_PG_CONN_CONTROL] = LISTEN)
    int64_t       n_changed;    // rows of the last statement
    int64_t       id_last;      // first column of the last INSERT ... RETURNING
    std::string   err;          // message of the last failed statement
    std::string   sqlstate;
};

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
//Type : db_stmt — one statement of the driver: text, parameters, result and the current row
//------------------------------------------------------------
struct db_stmt
{
    pg_t *                    b = nullptr;
    const char *              sql = nullptr;
    std::vector<param_t>      prm;
    PGresult *                res = nullptr;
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
//Func : step
//runs the statement at its first step (every bound parameter passed with its type: a statement may leave one unused),
//then walks its rows
//  in: p — statement
// out: DB_ROW (a row is current), DB_DONE, DB_ERR (message kept for db_err)
//------------------------------------------------------------
int step(db_stmt * p)
{
    if (!p->res)
    {
        pg_t * b = p->b;
        PGconn * c = QML_PTR_CAST(PGconn *, b->pub.conn[QML_PG_CONN_REQUEST]);
        if (!c)
            return DB_ERR;
        const int n = QML_CAST(int, p->prm.size());
        std::vector<Oid> types(QML_CAST(size_t, n));
        std::vector<const char *> vals(QML_CAST(size_t, n));
        std::vector<int> lens(QML_CAST(size_t, n)), fmts(QML_CAST(size_t, n));
        for (int i = 0; i < n; i++)
        {
            const param_t & x = p->prm[QML_CAST(size_t, i)];
            types[QML_CAST(size_t, i)] = x.type ? x.type : 25;
            vals[QML_CAST(size_t, i)] = x.null ? nullptr : x.val.data();
            lens[QML_CAST(size_t, i)] = QML_CAST(int, x.val.size());
            fmts[QML_CAST(size_t, i)] = x.fmt;
        }
        p->res = PQexecParams(c, p->sql, n, types.data(), vals.data(), lens.data(), fmts.data(), 0);
        const ExecStatusType st = PQresultStatus(p->res);
        if (st != PGRES_COMMAND_OK && st != PGRES_TUPLES_OK)
        {
            const char * e = PQresultErrorMessage(p->res);
            const char * code = PQresultErrorField(p->res, PG_DIAG_SQLSTATE);
            b->err = e ? e : "?";
            while (!b->err.empty() && (b->err.back() == '\n' || b->err.back() == ' '))
                b->err.pop_back();
            b->sqlstate = code ? code : "";
            return DB_ERR;
        }
        b->err.clear();
        b->sqlstate.clear();
        const char * ct = PQcmdTuples(p->res);
        b->n_changed = ct && *ct ? atoll(ct) : 0;
        p->nrows = st == PGRES_TUPLES_OK ? PQntuples(p->res) : 0;
        p->row = -1;
        if (p->nrows > 0 && PQnfields(p->res) > 0 && !strncmp(p->sql, "INSERT", 6))
            b->id_last = atoll(PQgetvalue(p->res, 0, 0));                 // INSERT ... RETURNING id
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
// out: rows of the last statement / identity returned by the last INSERT
//------------------------------------------------------------
inline int64_t changes(qml_meta_backend_t * m)
{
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
//write transaction: one writer at a time (transaction advisory lock), as SQLite's BEGIN IMMEDIATE
//  in: m — backend
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_begin(qml_meta_backend_t * m)
{
    return exec_sql(conn(m), QML_PG_SQL_BEGIN_WRITE);
}

//------------------------------------------------------------
//Func : pg_commit
//  in: m — backend
// out: QML_OK (durable: synchronous_commit), QML_ERR_IO
//------------------------------------------------------------
qml_status_t pg_commit(qml_meta_backend_t * m)
{
    PGresult * r = PQexec(conn(m), QML_PG_SQL_COMMIT);
    // a transaction that had a failed statement ends in ROLLBACK: COMMIT reports it as a command tag only
    const bool ok = PQresultStatus(r) == PGRES_COMMAND_OK && !strcmp(PQcmdStatus(r), QML_PG_SQL_COMMIT_TAG);
    std::string e = ok ? "" : PQresultErrorMessage(r);
    PQclear(r);
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "postgres commit: %s", e.empty() ? "rolled back" : e.c_str());
    return QML_OK;
}

//------------------------------------------------------------
//Func : pg_rollback
//  in: m — backend
// out: none
//------------------------------------------------------------
void pg_rollback(qml_meta_backend_t * m)
{
    if (conn(m) && PQtransactionStatus(conn(m)) != PQTRANS_IDLE)
        exec_sql(conn(m), QML_PG_SQL_ROLLBACK);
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
    return wait_on(S(m)->pub.listening ? QML_PTR_CAST(PGconn *, S(m)->pub.conn[QML_PG_CONN_CONTROL]) : nullptr, timeout_ms);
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
    pg_open, pg_close, pg_migrate, pg_begin, pg_commit, pg_rollback, mo_savepoint, mo_fence, mo_session_alloc, mo_session_get,
    mo_session_put, mo_session_del, mo_session_lock, mo_session_renew, mo_session_unlock, mo_session_set_date, mo_log_append, mo_log_read,
    mo_log_trim_to_archive, pg_archive_search, mo_seg_insert, mo_seg_set_ready, mo_seg_get, mo_seg_chain,
    mo_seg_mark_stale, mo_seg_delete, mo_seg_list_live, mo_seg_list_dead, mo_seg_list_lru, mo_tenant_get, mo_tenant_put,
    mo_key_get, mo_key_put, mo_audit_append, mo_audit_verify, mo_control_post, mo_control_claim, mo_control_finish,
    pg_wait_control, pg_set_tenant, mo_stats, mo_rig_put, mo_rig_scan, mo_rig_count, pg_rig_lex,
    mo_rig_text, mo_conv_put, mo_conv_find, mo_session_set_encrypted, mo_block_append, mo_block_list,
    mo_block_replace_log, mo_control_get, mo_session_ensure, mo_archive_read, mo_archive_append, mo_session_list,
    mo_session_title, mo_tenant_doc_get, mo_tenant_doc_put, mo_tenant_usage, mo_rig_row, mo_log_rewind, mo_forget_turns,
    mo_block_delete_archive, mo_seg_mac_put, mo_seg_mac_get, mo_audit_head, mo_turn_span, mo_turn_rows, mo_turn_near,
    pg_rig_lex_in, mo_session_set_vocab, mo_rig_time_rows, mo_rig_segments, mo_rig_segment_put,
    mo_images, mo_image_put, mo_rig_vec_put, mo_key_owners,
    mo_request_claim, mo_request_put, mo_request_pending, pg_request_wanted, pg_request_recover, pg_sync_full,
    mo_request_part, pg_request_wait,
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
