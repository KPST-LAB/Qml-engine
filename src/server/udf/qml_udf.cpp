// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/udf/qml_udf.cpp
//
// qml_udf.so: SQLite functions that ask the engine through its own database (<store>/qml.db, qml_serve --interface db):
// a question is a row of qml_request with a PENDING qml_control_cmd row; the engine takes it, searches its memory once in the
// same database and writes the answer into the row. A client of the engine: linked with none of its libraries.
//
//   qml_session_open([session_id]) -> handle     qml_session_id(handle)     qml_session_close(handle)
//   qml_chat(handle, text [, max_tokens])        qml_session_delete(handle)
//   SELECT text FROM qml_chat_stream(handle, text [, max_tokens])     the answer in rows while it is made
//
// qml_udf.conf beside this file, "name = value" lines: database (required), tenant (local), user (the OS account),
// max_tokens (1024), timeout_ms (300000), think on | off (the model's default). docs/manual/db-interface.md

#include <sqlite3ext.h>
SQLITE_EXTENSION_INIT1
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <pwd.h>
#include <random>
#include <string>
#include <unistd.h>

namespace
{
const int k_cmd_delete = 8, k_cmd_chat = 12, k_done = 2, k_failed = 3, k_busy = 9;     // qml_control.h, qml_types.h
struct conf_t { std::string database, user, tenant = "local"; int max_tokens = 1024, timeout_ms = 300000, think = 0; };
conf_t g_conf;
struct conn_t                                              // one per session: its own connection
{
    std::mutex  mu;
    sqlite3 *   db = nullptr;
    std::string session;
    bool        reading = false;                           // a qml_chat_stream of it has not ended
    ~conn_t() { sqlite3_close(db); }
};
std::mutex g_mu;
std::map<sqlite3_int64, std::shared_ptr<conn_t>> g_open;

//------------------------------------------------------------
//Func : now_ms
//  in: none
// out: monotonic clock
//------------------------------------------------------------
int64_t now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000; }

struct stmt
{
    sqlite3_stmt * s = nullptr;
    int            n = 0;
    stmt(sqlite3 * d, const char * q) { sqlite3_prepare_v2(d, q, -1, &s, nullptr); }
    ~stmt() { sqlite3_finalize(s); }
    stmt & put(const std::string & v) { sqlite3_bind_text(s, ++n, v.data(), (int)v.size(), SQLITE_TRANSIENT); return *this; }
    stmt & put(sqlite3_int64 v) { sqlite3_bind_int64(s, ++n, v); return *this; }
    int step() { return s ? sqlite3_step(s) : SQLITE_ERROR; }
};

//------------------------------------------------------------
//Func : fail
//  in: c — call; w — reason
// out: none (the SQL error is set)
//------------------------------------------------------------
void fail(sqlite3_context * c, const std::string & w) { sqlite3_result_error(c, ("qml: " + w).c_str(), -1); }

//------------------------------------------------------------
//Func : find
//  in: c — call; v — handle
// out: the session, NULL = error reported
//------------------------------------------------------------
std::shared_ptr<conn_t> find(sqlite3_context * c, sqlite3_value * v)
{
    std::lock_guard<std::mutex> g(g_mu);
    auto i = g_open.find(sqlite3_value_int64(v));
    if (i != g_open.end()) return i->second;
    fail(c, "no such session handle");
    return nullptr;
}

//------------------------------------------------------------
//Func : post
//posts a command (with its question)
//  in: s — session; type — cmd_type; text — question or NULL; max_tokens; stream — 1 = the answer in pieces; id (out) — cmd_id
// out: "" or the reason it was not stored
//------------------------------------------------------------
std::string post(conn_t & s, int type, const std::string * text, int max_tokens, int stream, sqlite3_int64 * id)
{
    const std::string key = type == k_cmd_delete ? g_conf.tenant + "::" + g_conf.user + "::" + s.session : "";
    bool ok = sqlite3_exec(s.db, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr) == SQLITE_OK;
    if (ok)
    {
        ok = stmt(s.db, "INSERT INTO qml_control_cmd (target_pid, cmd_type, target_key, issuer, created_at) VALUES (0, ?, ?, ?, CAST(strftime('%s','now') AS INTEGER))")
                 .put(type).put(key).put(g_conf.tenant + "::" + g_conf.user).step() == SQLITE_DONE;
        *id = sqlite3_last_insert_rowid(s.db);
        if (ok && text)
            ok = stmt(s.db, "INSERT INTO qml_request (cmd_id, tenant_id, user_id, session_id, text, max_tokens, think, stream) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
                     .put(*id).put(g_conf.tenant).put(g_conf.user).put(s.session).put(*text).put(max_tokens).put(g_conf.think).put(stream).step() == SQLITE_DONE;
        const std::string why = ok ? "" : sqlite3_errmsg(s.db);
        ok = sqlite3_exec(s.db, ok ? "COMMIT" : "ROLLBACK", nullptr, nullptr, nullptr) == SQLITE_OK && ok;
        return ok ? "" : "the request was not stored: " + why;
    }
    return std::string("the engine's database is busy: ") + sqlite3_errmsg(s.db);
}

//------------------------------------------------------------
//Func : interrupted
//  in: d — the caller's connection
// out: its statement was told to stop (sqlite3_interrupt)
//------------------------------------------------------------
bool interrupted(sqlite3 * d)
{
#if SQLITE_VERSION_NUMBER >= 3041000
    return sqlite3_libversion_number() >= 3041000 && sqlite3_is_interrupted(d);
#else
    return (void)d, false;
#endif
}

//------------------------------------------------------------
//Func : drop_row
//removes a question with its answer and pieces; the engine cancels an answer that still runs
//  in: s — session; id — cmd_id
// out: none
//------------------------------------------------------------
void drop_row(conn_t & s, sqlite3_int64 id) { stmt(s.db, "DELETE FROM qml_request WHERE cmd_id = ?").put(id).step(); }

const char * const k_late = "no answer in time (is the engine running with --interface db?)";
const char * const k_reading = "an answer of this session is still being read (qml_chat_stream)";

//------------------------------------------------------------
//Func : run
//posts a command (with its question) and waits for its end
//  in: c — call; s — session; type — cmd_type; text — question or NULL; max_tokens; id (out) — cmd_id
// out: false = error reported
//------------------------------------------------------------
bool run(sqlite3_context * c, conn_t & s, int type, const std::string * text, int max_tokens, sqlite3_int64 * id)
{
    const std::string why = s.reading ? k_reading : post(s, type, text, max_tokens, 0, id);
    if (!why.empty()) return fail(c, why), false;
    const int64_t began = now_ms(), until = began + g_conf.timeout_ms;
    stmt q(s.db, "SELECT status FROM qml_control_cmd WHERE cmd_id = ?");
    q.put(*id);
    for (;;)
    {
        const int st = q.step() == SQLITE_ROW ? sqlite3_column_int(q.s, 0) : 0;
        sqlite3_reset(q.s);                                  // no read snapshot while waiting
        if (st == k_done || st == k_failed) return true;
        const bool stopped = interrupted(sqlite3_context_db_handle(c));
        if (stopped || now_ms() >= until)
        {
            drop_row(s, *id);
            if (stopped) return sqlite3_result_error_code(c, SQLITE_INTERRUPT), false;
            return fail(c, k_late), false;
        }
        usleep(now_ms() - began < 1000 ? 2000 : 5000);       // no file watch: an account has 128 of them, a session would take one
    }
}

//------------------------------------------------------------
//Func : f_open
//qml_session_open([session_id])
//  in: c, n, v — SQLite call
// out: none (handle)
//------------------------------------------------------------
void f_open(sqlite3_context * c, int n, sqlite3_value ** v)
{
    std::shared_ptr<conn_t> s(new conn_t);
    if (n && sqlite3_value_type(v[0]) != SQLITE_NULL) s->session = (const char *)sqlite3_value_text(v[0]);
    if (sqlite3_open_v2(g_conf.database.c_str(), &s->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK)
        return fail(c, g_conf.database + ": " + (s->db ? sqlite3_errmsg(s->db) : "cannot open"));
    sqlite3_busy_timeout(s->db, 10000);
    sqlite3_exec(s->db, "PRAGMA synchronous = NORMAL", nullptr, nullptr, nullptr);
    if (stmt(s->db, "SELECT 1 FROM sqlite_master WHERE name = 'qml_request_part'").step() != SQLITE_ROW) return fail(c, g_conf.database + ": no qml_request_part table (engine too old)");
    static std::random_device r;
    std::lock_guard<std::mutex> g(g_mu);
    sqlite3_int64 h;
    do h = (sqlite3_int64)((((uint64_t)r() << 32) | r()) >> 1); while (!h || g_open.count(h));
    g_open[h] = s;
    sqlite3_result_int64(c, h);
}

//------------------------------------------------------------
//Func : f_id
//qml_session_id(handle)
//  in: c, v — SQLite call
// out: none (session number, NULL before the first answer)
//------------------------------------------------------------
void f_id(sqlite3_context * c, int, sqlite3_value ** v)
{
    if (auto s = find(c, v[0])) { std::lock_guard<std::mutex> g(s->mu); if (!s->session.empty()) sqlite3_result_text(c, s->session.c_str(), -1, SQLITE_TRANSIENT); }
}

//------------------------------------------------------------
//Func : f_close
//qml_session_close(handle): the conversation stays in the store
//  in: c, v — SQLite call
// out: none (1 = it was open)
//------------------------------------------------------------
void f_close(sqlite3_context * c, int, sqlite3_value ** v)
{
    std::lock_guard<std::mutex> g(g_mu);
    sqlite3_result_int(c, (int)g_open.erase(sqlite3_value_int64(v[0])));
}

//------------------------------------------------------------
//Func : f_chat
//qml_chat(handle, text [, max_tokens])
//  in: c, n, v — SQLite call
// out: none (the answer)
//------------------------------------------------------------
void f_chat(sqlite3_context * c, int n, sqlite3_value ** v)
{
    auto s = find(c, v[0]);
    if (!s || sqlite3_value_type(v[1]) == SQLITE_NULL) return;
    const std::string text((const char *)sqlite3_value_text(v[1]), (size_t)sqlite3_value_bytes(v[1]));
    std::lock_guard<std::mutex> g(s->mu);
    sqlite3_int64 id;
    if (!run(c, *s, k_cmd_chat, &text, n > 2 ? sqlite3_value_int(v[2]) : g_conf.max_tokens, &id)) return;
    std::string reply, error;
    {
        stmt q(s->db, "SELECT session_id, reply, error FROM qml_request WHERE cmd_id = ?");
        if (q.put(id).step() != SQLITE_ROW) return fail(c, "the answer row is gone");
        const auto col = [&](int i) { const char * p = (const char *)sqlite3_column_text(q.s, i); return p ? std::string(p, (size_t)sqlite3_column_bytes(q.s, i)) : std::string(); };
        reply = col(1), error = col(2);
        if (error.empty()) s->session = col(0);
    }
    drop_row(*s, id);                                        // no second copy of the conversation stays
    if (!error.empty()) return fail(c, error);
    sqlite3_result_text(c, reply.data(), (int)reply.size(), SQLITE_TRANSIENT);
}

//------------------------------------------------------------
//Func : f_delete
//qml_session_delete(handle): the conversation leaves the store
//  in: c, v — SQLite call
// out: none (1)
//------------------------------------------------------------
void f_delete(sqlite3_context * c, int, sqlite3_value ** v)
{
    auto s = find(c, v[0]);
    if (!s) return;
    std::lock_guard<std::mutex> g(s->mu);
    sqlite3_int64 id;
    if (s->session.empty() || !run(c, *s, k_cmd_delete, nullptr, 0, &id)) return;
    stmt q(s->db, "SELECT status, result FROM qml_control_cmd WHERE cmd_id = ?");
    q.put(id).step();
    for (int k = 0; k < 100 && sqlite3_column_int(q.s, 0) != k_done && (-sqlite3_column_int(q.s, 1) & 0xffff) == k_busy; k++)
    {
        sqlite3_reset(q.s);
        usleep(50000);                                      // the last turn is still being stored
        if (!run(c, *s, k_cmd_delete, nullptr, 0, &id)) return;
        q.n = 0;
        q.put(id).step();
    }
    if (sqlite3_column_int(q.s, 0) != k_done) return fail(c, "the session was not deleted (" + std::to_string(sqlite3_column_int(q.s, 1)) + ")");
    s->session.clear();
    sqlite3_result_int(c, 1);
}

// qml_chat_stream(handle, text [, max_tokens]): a table-valued function, one row for each piece of the answer
struct tab_t { sqlite3_vtab base; sqlite3 * db; };         // db: the caller's connection
struct cur_t
{
    sqlite3_vtab_cursor     base {};
    std::shared_ptr<conn_t> s;                             // the session, NULL = no question
    sqlite3_int64           id = 0, seq = 0, row = 0;      // its cmd_id, last piece read, rows given
    std::deque<std::string> got;                           // got[0] = the current row
};

//------------------------------------------------------------
//Func : t_connect
//  in: db; out (out) — table
// out: SQLite code
//------------------------------------------------------------
int t_connect(sqlite3 * db, void *, int, const char * const *, sqlite3_vtab ** out, char **)
{
    const int r = sqlite3_declare_vtab(db, "CREATE TABLE x(text TEXT, handle HIDDEN, question HIDDEN, max_tokens HIDDEN)");
    if (r != SQLITE_OK) return r;
#ifdef SQLITE_VTAB_DIRECTONLY
    sqlite3_vtab_config(db, SQLITE_VTAB_DIRECTONLY);
#endif
    tab_t * t = new tab_t();
    t->db = db;
    *out = &t->base;
    return SQLITE_OK;
}

//------------------------------------------------------------
//Func : t_disconnect
//  in: t — table
// out: SQLITE_OK
//------------------------------------------------------------
int t_disconnect(sqlite3_vtab * t) { delete (tab_t *)t; return SQLITE_OK; }

//------------------------------------------------------------
//Func : t_fail
//  in: t — table; w — reason
// out: SQLITE_ERROR
//------------------------------------------------------------
int t_fail(sqlite3_vtab * t, const std::string & w)
{
    sqlite3_free(t->zErrMsg);
    t->zErrMsg = sqlite3_mprintf("qml: %s", w.c_str());
    return SQLITE_ERROR;
}

//------------------------------------------------------------
//Func : t_best
//  in: t — table; x — the arguments as constraints on the hidden columns 1 .. 3
// out: SQLite code
//------------------------------------------------------------
int t_best(sqlite3_vtab * t, sqlite3_index_info * x)
{
    int at[4] = {-1, -1, -1, -1};
    for (int i = 0; i < x->nConstraint; i++)
    {
        const auto & k = x->aConstraint[i];
        if (k.iColumn < 1 || k.op != SQLITE_INDEX_CONSTRAINT_EQ) continue;
        if (!k.usable) return SQLITE_CONSTRAINT;             // another join order
        at[k.iColumn] = i;
    }
    if (at[1] < 0 || at[2] < 0) return t_fail(t, "qml_chat_stream(handle, text [, max_tokens])");
    for (int c = 1, n = 0; c < 4; c++)
        if (at[c] >= 0) x->aConstraintUsage[at[c]].argvIndex = ++n, x->aConstraintUsage[at[c]].omit = 1;
    x->estimatedCost = 1e6;
    return SQLITE_OK;
}

//------------------------------------------------------------
//Func : t_end
//ends the reading: the question's row goes, an answer that still runs is cancelled
//  in: k — cursor
// out: none
//------------------------------------------------------------
void t_end(cur_t * k)
{
    if (!k->s) return;
    std::lock_guard<std::mutex> g(k->s->mu);
    drop_row(*k->s, k->id);
    k->s->reading = false;
}

//------------------------------------------------------------
//Func : t_next
//waits for the next piece; without one the answer has ended
//  in: c — cursor
// out: SQLite code (an answer that failed: its error, after the pieces it had)
//------------------------------------------------------------
int t_next(sqlite3_vtab_cursor * c)
{
    cur_t * k = (cur_t *)c;
    if (!k->got.empty()) k->got.pop_front();
    k->row++;
    const int64_t began = now_ms();
    std::string error;
    int code = SQLITE_OK;
    while (k->s && k->got.empty())
    {
        bool ended = false;
        {
            std::lock_guard<std::mutex> g(k->s->mu);
            {
                stmt q(k->s->db, "SELECT status FROM qml_control_cmd WHERE cmd_id = ?");   // before the pieces: the last ones come with it
                const int st = q.put(k->id).step() == SQLITE_ROW ? sqlite3_column_int(q.s, 0) : 0;
                ended = st == k_done || st == k_failed;
            }
            stmt p(k->s->db, "SELECT seq, text FROM qml_request_part WHERE cmd_id = ? AND seq > ? ORDER BY seq");
            p.put(k->id).put(k->seq);
            while (p.step() == SQLITE_ROW)
            {
                k->seq = sqlite3_column_int64(p.s, 0);
                k->got.emplace_back((const char *)sqlite3_column_text(p.s, 1), (size_t)sqlite3_column_bytes(p.s, 1));
            }
            if (!k->got.empty()) break;
            if (ended)
            {
                stmt q(k->s->db, "SELECT session_id, error FROM qml_request WHERE cmd_id = ?");
                if (q.put(k->id).step() != SQLITE_ROW) error = "the answer row is gone";
                else if (sqlite3_column_bytes(q.s, 1)) error = (const char *)sqlite3_column_text(q.s, 1);
                else k->s->session = (const char *)sqlite3_column_text(q.s, 0);
            }
        }
        if (!ended && interrupted(((tab_t *)c->pVtab)->db)) ended = true, code = SQLITE_INTERRUPT;
        if (!ended && now_ms() - began >= g_conf.timeout_ms) ended = true, error = k_late;
        if (ended)
        {
            t_end(k);
            k->s = nullptr;
        }
        else usleep(now_ms() - began < 1000 ? 2000 : 5000);
    }
    return error.empty() ? code : t_fail(c->pVtab, error);
}

//------------------------------------------------------------
//Func : t_filter
//asks the question and waits for the first piece
//  in: c — cursor; n, v — handle, text [, max_tokens]
// out: SQLite code
//------------------------------------------------------------
int t_filter(sqlite3_vtab_cursor * c, int, const char *, int n, sqlite3_value ** v)
{
    cur_t * k = (cur_t *)c;
    t_end(k);                                                // the same cursor for the next row of a join
    k->s = nullptr, k->got.clear(), k->seq = 0, k->row = 0;
    if (sqlite3_value_type(v[1]) == SQLITE_NULL) return SQLITE_OK;
    std::shared_ptr<conn_t> s;
    {
        std::lock_guard<std::mutex> g(g_mu);
        auto i = g_open.find(sqlite3_value_int64(v[0]));
        if (i != g_open.end()) s = i->second;
    }
    if (!s) return t_fail(c->pVtab, "no such session handle");
    const std::string text((const char *)sqlite3_value_text(v[1]), (size_t)sqlite3_value_bytes(v[1]));
    {
        std::lock_guard<std::mutex> g(s->mu);
        const std::string why = s->reading ? k_reading : post(*s, k_cmd_chat, &text, n > 2 ? sqlite3_value_int(v[2]) : g_conf.max_tokens, 1, &k->id);
        if (!why.empty()) return t_fail(c->pVtab, why);
        s->reading = true;
    }
    k->s = s;
    return t_next(c);
}

//------------------------------------------------------------
//Func : t_open, t_close, t_eof, t_column, t_rowid
//the cursor's other calls; closing it before the answer's end cancels the answer
//  in: c — cursor
// out: SQLite code; t_eof: 1 = no more rows
//------------------------------------------------------------
int t_open(sqlite3_vtab *, sqlite3_vtab_cursor ** out) { *out = &(new cur_t)->base; return SQLITE_OK; }
int t_close(sqlite3_vtab_cursor * c) { t_end((cur_t *)c); delete (cur_t *)c; return SQLITE_OK; }
int t_eof(sqlite3_vtab_cursor * c) { return ((cur_t *)c)->got.empty(); }
int t_column(sqlite3_vtab_cursor * c, sqlite3_context * x, int i)
{
    const std::string & t = ((cur_t *)c)->got.front();
    if (i == 0) sqlite3_result_text(x, t.data(), (int)t.size(), SQLITE_TRANSIENT);
    return SQLITE_OK;
}
int t_rowid(sqlite3_vtab_cursor * c, sqlite3_int64 * id) { *id = ((cur_t *)c)->row; return SQLITE_OK; }
}

//------------------------------------------------------------
//Func : sqlite3_qmludf_init
//entry point SQLite calls for load_extension
//  in: db; err (out); api
// out: SQLITE_OK_LOAD_PERMANENTLY, SQLITE_ERROR (no database in qml_udf.conf)
//------------------------------------------------------------
extern "C" __attribute__((visibility("default"))) int sqlite3_qmludf_init(sqlite3 * db, char ** err, const sqlite3_api_routines * api)
{
    SQLITE_EXTENSION_INIT2(api);
    Dl_info d;
    dladdr((void *)&sqlite3_qmludf_init, &d);
    std::string dir = d.dli_fname, line;
    dir = dir.substr(0, dir.rfind('/') + 1);
    std::lock_guard<std::mutex> g(g_mu);
    std::ifstream f(g_conf.database.empty() ? dir + "qml_udf.conf" : "");
    while (std::getline(f, line))
    {
        const size_t e = line.find(" = ");
        if (e == std::string::npos || line[0] == '#') continue;
        const std::string k = line.substr(0, e), v = line.substr(e + 3);
        if (k == "database") g_conf.database = v;
        else if (k == "tenant") g_conf.tenant = v;
        else if (k == "user") g_conf.user = v;
        else if (k == "max_tokens") g_conf.max_tokens = atoi(v.c_str());
        else if (k == "timeout_ms") g_conf.timeout_ms = atoi(v.c_str());
        else if (k == "think") g_conf.think = v == "off" ? 1 : 2;
    }
    if (g_conf.database.empty()) return *err = sqlite3_mprintf("%sqml_udf.conf: database is missing", dir.c_str()), SQLITE_ERROR;
    const passwd * p = getpwuid(geteuid());
    if (g_conf.user.empty()) g_conf.user = p ? p->pw_name : "uid" + std::to_string(geteuid());
    const struct { const char * n; int a; void (*f)(sqlite3_context *, int, sqlite3_value **); } t[] = {
        {"qml_session_open", 0, f_open}, {"qml_session_open", 1, f_open}, {"qml_session_id", 1, f_id}, {"qml_session_close", 1, f_close},
        {"qml_chat", 2, f_chat}, {"qml_chat", 3, f_chat}, {"qml_session_delete", 1, f_delete}};
    for (const auto & x : t)
        if (const int r = sqlite3_create_function_v2(db, x.n, x.a, SQLITE_UTF8 | SQLITE_DIRECTONLY, nullptr, x.f, nullptr, nullptr, nullptr)) return r;
    static const sqlite3_module m = [] {
        sqlite3_module x = {};
        x.xConnect = t_connect, x.xDisconnect = t_disconnect, x.xBestIndex = t_best, x.xOpen = t_open, x.xClose = t_close;
        x.xFilter = t_filter, x.xNext = t_next, x.xEof = t_eof, x.xColumn = t_column, x.xRowid = t_rowid;
        return x;
    }();
    if (const int r = sqlite3_create_module_v2(db, "qml_chat_stream", &m, nullptr, nullptr)) return r;
    return SQLITE_OK_LOAD_PERMANENTLY;
}
