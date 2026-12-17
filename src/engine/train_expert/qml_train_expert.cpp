// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/train_expert/qml_train_expert.cpp — work records for training data (qml_train_expert.h).
// train_expert.db (schema version 1): te_unit, te_signal, te_row, te_blob, te_note, te_log. Blobs as
// files blobs/<tenant hash>/<sha256>, written to a temporary name and renamed.

#include "engine/train_expert/qml_train_expert.h"
#include "common/qml_common.h"
#include "common/qml_json.h"

#include <openssl/rand.h>
#include <sqlite3.h>
#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

struct qml_train_expert
{
    sqlite3 *   db = nullptr;
    std::string dir;
    std::mutex  mu;                                            // one writer; SQLite serializes the rest
};

namespace
{
const char * const k_ddl =
    "PRAGMA journal_mode=WAL;"
    "CREATE TABLE IF NOT EXISTS te_unit (pk INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, id TEXT NOT NULL UNIQUE,"
    " owner TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', session_ids TEXT NOT NULL DEFAULT '[]',"
    " start_ms INTEGER NOT NULL, end_ms INTEGER, status TEXT NOT NULL DEFAULT 'open', judgment TEXT, meta TEXT NOT NULL DEFAULT '{}',"
    " n_rows INTEGER NOT NULL DEFAULT 0, created_us INTEGER NOT NULL);"
    "CREATE INDEX IF NOT EXISTS te_unit_tenant ON te_unit (tenant, start_ms);"
    "CREATE TABLE IF NOT EXISTS te_signal (tenant TEXT NOT NULL, name TEXT NOT NULL, unit TEXT NOT NULL DEFAULT '', type TEXT NOT NULL,"
    " rate_hz REAL, length INTEGER, PRIMARY KEY (tenant, name));"
    "CREATE TABLE IF NOT EXISTS te_row (id INTEGER PRIMARY KEY AUTOINCREMENT, unit_pk INTEGER NOT NULL, t_ms INTEGER NOT NULL,"
    " kind TEXT NOT NULL, source TEXT NOT NULL DEFAULT '', vals TEXT NOT NULL DEFAULT '{}', blob TEXT, blob_type TEXT NOT NULL DEFAULT '');"
    "CREATE INDEX IF NOT EXISTS te_row_unit ON te_row (unit_pk, t_ms, id);"
    "CREATE TABLE IF NOT EXISTS te_blob (tenant TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, type TEXT NOT NULL DEFAULT '',"
    " created_us INTEGER NOT NULL, PRIMARY KEY (tenant, sha256));"
    "CREATE TABLE IF NOT EXISTS te_note (id INTEGER PRIMARY KEY AUTOINCREMENT, unit_pk INTEGER NOT NULL, from_ms INTEGER, to_ms INTEGER,"
    " author TEXT NOT NULL, role TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'proposed', kn_rec INTEGER,"
    " collection TEXT, reviewer TEXT, reason TEXT, decided_us INTEGER, created_us INTEGER NOT NULL);"
    "CREATE INDEX IF NOT EXISTS te_note_unit ON te_note (unit_pk, id);"
    "CREATE TABLE IF NOT EXISTS te_log (id INTEGER PRIMARY KEY AUTOINCREMENT, t_us INTEGER NOT NULL, tenant TEXT NOT NULL, user TEXT NOT NULL,"
    " action TEXT NOT NULL, ref TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '');"
    "PRAGMA user_version=1;";
const size_t k_max_rows = 10000;

//------------------------------------------------------------
//Func : now_us
// out: unix time in microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : io_err
//  in: t; what — operation
// out: QML_ERR_IO of this module with the SQLite message
//------------------------------------------------------------
qml_status_t io_err(qml_train_expert_t * t, const char * what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert %s: %s", what, sqlite3_errmsg(t->db));
}

//------------------------------------------------------------
//Func : bad_arg
//  in: what — the reason
// out: QML_ERR_INVALID_ARG of this module
//------------------------------------------------------------
qml_status_t bad_arg(const std::string & what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_INVALID_ARG), "train_expert: %s", what.c_str());
}

//------------------------------------------------------------
//Func : not_found
//  in: what — the reference
// out: QML_ERR_NOT_FOUND of this module
//------------------------------------------------------------
qml_status_t not_found(const std::string & what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_NOT_FOUND), "train_expert: no %s", what.c_str());
}

//------------------------------------------------------------
//Func : dup_out
//  in: s
// out: malloc'd copy (NULL on allocation failure)
//------------------------------------------------------------
char * dup_out(const std::string & s)
{
    char * p = QML_PTR_CAST(char *, malloc(s.size() + 1));
    if (p)
        memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

//------------------------------------------------------------
//Func : is_admin
//  in: who
// out: true for a tenant administrator, a service or root (every unit of the tenant)
//------------------------------------------------------------
bool is_admin(const qml_principal_t * who)
{
    return who->role == QML_PRINCIPAL_TENANT || who->role == QML_PRINCIPAL_SERVICE || who->role == QML_PRINCIPAL_ROOT;
}

//------------------------------------------------------------
//Func : is_hex64
//  in: s
// out: true for 64 lower-case hex digits
//------------------------------------------------------------
bool is_hex64(const char * s)
{
    if (!s || strlen(s) != 64)
        return false;
    for (const char * c = s; *c; c++)
        if (!((*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'f')))
            return false;
    return true;
}

const double max_vector = 4096;  // the most numbers of one vector signal

//------------------------------------------------------------
//Func : is_vector
//  in: v — a parsed JSON value
// out: true when v is an array of 1 to max_vector numbers
//------------------------------------------------------------
bool is_vector(const qml_json_t & v)
{
    if (v.kind != qml_json_t::ARR || v.arr.empty() || QML_CAST(double, v.arr.size()) > max_vector)
        return false;
    for (const qml_json_t & x : v.arr)
        if (x.kind != qml_json_t::NUM)
            return false;
    return true;
}

//------------------------------------------------------------
//Func : json_kind_ok
//  in: text — JSON or NULL; kind — the wanted kind
// out: true when NULL or text parses to that kind
//------------------------------------------------------------
bool json_kind_ok(const char * text, qml_json_t::kind_t kind)
{
    if (!text)
        return true;
    qml_json_t j;
    return qml_json_parse(text, strlen(text), &j, nullptr) && j.kind == kind;
}

//------------------------------------------------------------
//Func : blob_dir
//  in: t; tenant
// out: the tenant's blob folder (blobs/<fnv-1a of the tenant id, hex>)
//------------------------------------------------------------
std::string blob_dir(const qml_train_expert_t * t, const std::string & tenant)
{
    char h[24];
    snprintf(h, sizeof h, "%016llx", QML_CAST(unsigned long long, qml_fnv1a64(0, tenant.data(), tenant.size())));
    return t->dir + "/blobs/" + h;
}

//------------------------------------------------------------
//Type : stmt_t — a prepared statement finalized on scope exit
//------------------------------------------------------------
struct stmt_t
{
    sqlite3_stmt * s = nullptr;
    stmt_t(sqlite3 * db, const char * sql) { sqlite3_prepare_v2(db, sql, -1, &s, nullptr); }
    ~stmt_t() { sqlite3_finalize(s); }
};

//------------------------------------------------------------
//Func : col_text
//  in: s; i
// out: the column as text ("" for NULL)
//------------------------------------------------------------
std::string col_text(sqlite3_stmt * s, int i)
{
    const unsigned char * v = sqlite3_column_text(s, i);
    return v ? std::string(QML_PTR_CAST(const char *, v)) : std::string();
}

//------------------------------------------------------------
//Func : unit_json
//a te_unit row selected as pk, tenant, id, owner, kind, source, title, session_ids, start_ms, end_ms, status, judgment,
//meta, n_rows
//  in: s
// out: the unit as JSON
//------------------------------------------------------------
std::string unit_json(sqlite3_stmt * s)
{
    std::string b = "{\"id\":";
    auto str = [&](const char * k, int i) {
        const std::string v = col_text(s, i);
        b += std::string(",\"") + k + "\":";
        qml_json_escape(b, v.data(), v.size());
    };
    const std::string id = col_text(s, 2);
    qml_json_escape(b, id.data(), id.size());
    str("tenant", 1);
    str("owner", 3);
    str("kind", 4);
    str("source", 5);
    str("title", 6);
    b += ",\"session_ids\":" + col_text(s, 7);
    b += ",\"start_ms\":" + std::to_string(sqlite3_column_int64(s, 8));
    b += ",\"end_ms\":" + (sqlite3_column_type(s, 9) == SQLITE_NULL ? std::string("null") : std::to_string(sqlite3_column_int64(s, 9)));
    str("status", 10);
    b += ",\"judgment\":" + (sqlite3_column_type(s, 11) == SQLITE_NULL ? std::string("null") : col_text(s, 11));
    b += ",\"meta\":" + col_text(s, 12);
    b += ",\"rows\":" + std::to_string(sqlite3_column_int64(s, 13)) + "}";
    return b;
}

const char * const k_unit_cols = "pk, tenant, id, owner, kind, source, title, session_ids, start_ms, end_ms, status, judgment, meta, n_rows";

//------------------------------------------------------------
//Func : find_unit
//the unit the caller may see: same tenant, and its owner unless the caller is an administrator (root: any tenant)
//  in: t; who; id; pk (out); open (out) — status is "open"
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t find_unit(qml_train_expert_t * t, const qml_principal_t * who, const char * id, int64_t * pk, bool * open)
{
    stmt_t q(t->db, "SELECT pk, tenant, owner, status FROM te_unit WHERE id = ?1");
    if (!q.s)
        return io_err(t, "find unit");
    sqlite3_bind_text(q.s, 1, id ? id : "", -1, SQLITE_TRANSIENT);
    if (sqlite3_step(q.s) != SQLITE_ROW)
        return not_found(std::string("unit ") + (id ? id : ""));
    const std::string tenant = col_text(q.s, 1), owner = col_text(q.s, 2);
    const bool may = who->role == QML_PRINCIPAL_ROOT ||
                     (tenant == who->tenant_id && (is_admin(who) || owner == who->user_id));
    if (!may)
        return not_found(std::string("unit ") + id);
    *pk = sqlite3_column_int64(q.s, 0);
    if (open)
        *open = col_text(q.s, 3) == "open";
    return QML_OK;
}

//------------------------------------------------------------
//Func : log_change
//one te_log row (who did what to which reference)
//  in: t; who; action; ref; detail
// out: none (a failed log write is reported by the caller's transaction)
//------------------------------------------------------------
void log_change(qml_train_expert_t * t, const qml_principal_t * who, const char * action, const std::string & ref, const std::string & detail)
{
    stmt_t q(t->db, "INSERT INTO te_log (t_us, tenant, user, action, ref, detail) VALUES (?1, ?2, ?3, ?4, ?5, ?6)");
    if (!q.s)
        return;
    sqlite3_bind_int64(q.s, 1, now_us());
    sqlite3_bind_text(q.s, 2, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 3, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 4, action, -1, SQLITE_STATIC);
    sqlite3_bind_text(q.s, 5, ref.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 6, detail.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(q.s);
}

//------------------------------------------------------------
//Func : unit_by_pk
//  in: t; pk; out (out) — the unit as JSON (malloc'd)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t unit_by_pk(qml_train_expert_t * t, int64_t pk, char ** out)
{
    const std::string sql = std::string("SELECT ") + k_unit_cols + " FROM te_unit WHERE pk = ?1";
    stmt_t q(t->db, sql.c_str());
    if (!q.s)
        return io_err(t, "read unit");
    sqlite3_bind_int64(q.s, 1, pk);
    if (sqlite3_step(q.s) != SQLITE_ROW)
        return io_err(t, "read unit");
    *out = dup_out(unit_json(q.s));
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}
} // namespace

//------------------------------------------------------------
//Func : qml_train_expert_open
//  in: dir; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_open(const char * dir, qml_train_expert_t ** out)
{
    *out = nullptr;
    if (!dir || !*dir)
        return bad_arg("no folder");
    mkdir(dir, 0700);
    const std::string blobs = std::string(dir) + "/blobs";
    mkdir(blobs.c_str(), 0700);
    struct stat st;
    if (stat(blobs.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert: cannot make %s", blobs.c_str());
    qml_train_expert_t * t = new (std::nothrow) qml_train_expert_t;
    if (!t)
        return QML_ERR_NO_MEMORY;
    t->dir = dir;
    const std::string path = t->dir + "/train_expert.db";
    if (sqlite3_open_v2(path.c_str(), &t->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK)
    {
        const qml_status_t r = io_err(t, "open");
        qml_train_expert_close(t);
        return r;
    }
    sqlite3_busy_timeout(t->db, 5000);
    sqlite3_exec(t->db, "PRAGMA secure_delete = ON;", nullptr, nullptr, nullptr);   // deleted rows overwritten on disk (an SQLite built without SQLITE_SECURE_DELETE keeps them in free pages: RTX A6000 2026-12-15)
    char * msg = nullptr;
    if (sqlite3_exec(t->db, k_ddl, nullptr, nullptr, &msg) != SQLITE_OK)
    {
        const qml_status_t r = qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert schema: %s", msg ? msg : "?");
        sqlite3_free(msg);
        qml_train_expert_close(t);
        return r;
    }
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_train_expert_close
//  in: t
// out: none
//------------------------------------------------------------
void qml_train_expert_close(qml_train_expert_t * t)
{
    if (!t)
        return;
    sqlite3_close(t->db);
    delete t;
}

//------------------------------------------------------------
//Func : qml_train_expert_unit_start
//  in: t; who; u; out (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_unit_start(qml_train_expert_t * t, const qml_principal_t * who, const qml_train_expert_unit_new_t * u, char ** out)
{
    *out = nullptr;
    static const std::set<std::string> kinds = { "robot", "process", "manual" };
    if (!u->kind || !kinds.count(u->kind))
        return bad_arg("kind: robot, process or manual");
    if (!u->source || !*u->source)
        return bad_arg("source required");
    if (!json_kind_ok(u->session_ids, qml_json_t::ARR))
        return bad_arg("session_ids: an array of session ids");
    if (!json_kind_ok(u->meta, qml_json_t::OBJ))
        return bad_arg("meta: an object");
    uint8_t rnd[12];
    if (RAND_bytes(rnd, sizeof rnd) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert: no random bytes for an id");
    char id[32] = "teu_";
    for (int i = 0; i < 12; i++)
        snprintf(id + 4 + 2 * i, 3, "%02x", rnd[i]);
    std::lock_guard<std::mutex> lk(t->mu);
    stmt_t q(t->db, "INSERT INTO te_unit (tenant, id, owner, kind, source, title, session_ids, start_ms, meta, created_us)"
                    " VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)");
    if (!q.s)
        return io_err(t, "start unit");
    const int64_t now = now_us();
    sqlite3_bind_text(q.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 2, id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 3, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 4, u->kind, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 5, u->source, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 6, u->title ? u->title : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 7, u->session_ids ? u->session_ids : "[]", -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(q.s, 8, u->start_ms ? u->start_ms : now / 1000);
    sqlite3_bind_text(q.s, 9, u->meta ? u->meta : "{}", -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(q.s, 10, now);
    if (sqlite3_step(q.s) != SQLITE_DONE)
        return io_err(t, "start unit");
    const int64_t pk = sqlite3_last_insert_rowid(t->db);
    log_change(t, who, "unit_start", id, u->kind);
    return unit_by_pk(t, pk, out);
}

//------------------------------------------------------------
//Func : qml_train_expert_unit_get
//  in: t; who; id; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_unit_get(qml_train_expert_t * t, const qml_principal_t * who, const char * id, char ** out)
{
    *out = nullptr;
    int64_t pk = 0;
    const qml_status_t r = find_unit(t, who, id, &pk, nullptr);
    return r != QML_OK ? r : unit_by_pk(t, pk, out);
}

//------------------------------------------------------------
//Func : qml_train_expert_unit_list
//  in: t; who; q; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_unit_list(qml_train_expert_t * t, const qml_principal_t * who, const qml_train_expert_query_t * q, char ** out)
{
    *out = nullptr;
    std::string sql = std::string("SELECT ") + k_unit_cols + " FROM te_unit WHERE tenant = ?1";
    if (!is_admin(who))
        sql += " AND owner = ?2";
    if (q->from_ms)
        sql += " AND start_ms >= ?3";
    if (q->to_ms)
        sql += " AND start_ms < ?4";
    if (q->source && *q->source)
        sql += " AND source = ?5";
    if (q->kind && *q->kind)
        sql += " AND kind = ?6";
    if (q->after && *q->after)
        sql += " AND pk < (SELECT pk FROM te_unit WHERE id = ?7)";
    sql += " ORDER BY pk DESC LIMIT ?8";
    stmt_t s(t->db, sql.c_str());
    if (!s.s)
        return io_err(t, "list units");
    sqlite3_bind_text(s.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s.s, 2, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(s.s, 3, q->from_ms);
    sqlite3_bind_int64(s.s, 4, q->to_ms);
    sqlite3_bind_text(s.s, 5, q->source ? q->source : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s.s, 6, q->kind ? q->kind : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s.s, 7, q->after ? q->after : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(s.s, 8, q->limit ? std::min<uint32_t>(q->limit, 1000) : 100);
    std::string b = "{\"units\":[";
    bool first = true;
    int rc;
    while ((rc = sqlite3_step(s.s)) == SQLITE_ROW)
    {
        b += first ? "" : ",";
        b += unit_json(s.s);
        first = false;
    }
    if (rc != SQLITE_DONE)
        return io_err(t, "list units");
    *out = dup_out(b + "]}");
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_train_expert_unit_end
//  in: t; who; id; status; end_ms; judgment; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_BUSY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_unit_end(qml_train_expert_t * t, const qml_principal_t * who, const char * id, const char * status,
                                       int64_t end_ms, const char * judgment, char ** out)
{
    *out = nullptr;
    if (!status || (strcmp(status, "done") != 0 && strcmp(status, "cancelled") != 0))
        return bad_arg("status: done or cancelled");
    if (!json_kind_ok(judgment, qml_json_t::OBJ))
        return bad_arg("judgment: an object");
    std::lock_guard<std::mutex> lk(t->mu);
    int64_t pk = 0;
    bool open = false;
    qml_status_t r = find_unit(t, who, id, &pk, &open);
    if (r != QML_OK)
        return r;
    if (!open)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_BUSY), "train_expert: unit %s has ended", id);
    stmt_t q(t->db, "UPDATE te_unit SET end_ms = ?1, status = ?2, judgment = ?3 WHERE pk = ?4 AND ?1 >= start_ms");
    if (!q.s)
        return io_err(t, "end unit");
    sqlite3_bind_int64(q.s, 1, end_ms ? end_ms : now_us() / 1000);
    sqlite3_bind_text(q.s, 2, status, -1, SQLITE_TRANSIENT);
    if (judgment)
        sqlite3_bind_text(q.s, 3, judgment, -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(q.s, 3);
    sqlite3_bind_int64(q.s, 4, pk);
    if (sqlite3_step(q.s) != SQLITE_DONE)
        return io_err(t, "end unit");
    if (sqlite3_changes(t->db) == 0)
        return bad_arg("end_ms before the unit's start");
    log_change(t, who, "unit_end", id, status);
    return unit_by_pk(t, pk, out);
}

//------------------------------------------------------------
//Func : qml_train_expert_rows_add
//  in: t; who; id; rows, n
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_BUSY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_rows_add(qml_train_expert_t * t, const qml_principal_t * who, const char * id, const qml_train_expert_row_t * rows,
                                       size_t n)
{
    if (!n)
        return QML_OK;
    if (n > k_max_rows)
        return bad_arg("at most 10,000 rows a call");
    static const std::set<std::string> kinds = { "observation", "action", "judgment", "event" };
    std::lock_guard<std::mutex> lk(t->mu);
    int64_t pk = 0;
    bool open = false;
    qml_status_t r = find_unit(t, who, id, &pk, &open);
    if (r != QML_OK)
        return r;
    if (!open)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_BUSY), "train_expert: unit %s has ended", id);
    // the tenant's signal list (empty: any names): name -> length of a vector signal, 0 for the other types
    std::map<std::string, int64_t> signals;
    {
        stmt_t s(t->db, "SELECT name, type, length FROM te_signal WHERE tenant = ?1");
        if (!s.s)
            return io_err(t, "signals");
        sqlite3_bind_text(s.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        while (sqlite3_step(s.s) == SQLITE_ROW)
            signals[col_text(s.s, 0)] = col_text(s.s, 1) == "vector" ? sqlite3_column_int64(s.s, 2) : 0;
    }
    for (size_t i = 0; i < n; i++)
    {
        const qml_train_expert_row_t & x = rows[i];
        const std::string at = "row " + std::to_string(i) + ": ";
        if (x.t_ms <= 0)
            return bad_arg(at + "t_ms required");
        if (!x.kind || !kinds.count(x.kind))
            return bad_arg(at + "kind: observation, action, judgment or event");
        if (x.blob && !is_hex64(x.blob))
            return bad_arg(at + "blob: the SHA-256 of a stored file (64 lower-case hex)");
        if (x.values)
        {
            qml_json_t v;
            if (!qml_json_parse(x.values, strlen(x.values), &v, nullptr) || v.kind != qml_json_t::OBJ)
                return bad_arg(at + "values: an object");
            for (const auto & kv : v.obj)
            {
                const auto sig = signals.find(kv.first);
                if (!signals.empty() && sig == signals.end())
                    return bad_arg(at + "values: " + kv.first + " is not in the signal list");
                const int64_t want = sig == signals.end() ? -1 : sig->second;  // -1 = no list, 0 = not a vector signal
                if (kv.second.kind == qml_json_t::ARR)
                {
                    if (!is_vector(kv.second) || want == 0 || (want > 0 && QML_CAST(int64_t, kv.second.arr.size()) != want))
                        return bad_arg(at + "values: " + kv.first + " is not a number array of its signal's length");
                }
                else if (want > 0)
                    return bad_arg(at + "values: " + kv.first + " is a vector signal (a number array)");
                else if (kv.second.kind != qml_json_t::NUM && kv.second.kind != qml_json_t::STR && kv.second.kind != qml_json_t::BOOL)
                    return bad_arg(at + "values: " + kv.first + " is not a number, text or number array");
            }
        }
        if (x.blob)
        {
            stmt_t b(t->db, "SELECT 1 FROM te_blob WHERE tenant = ?1 AND sha256 = ?2");
            if (!b.s)
                return io_err(t, "blob");
            sqlite3_bind_text(b.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(b.s, 2, x.blob, -1, SQLITE_TRANSIENT);
            if (sqlite3_step(b.s) != SQLITE_ROW)
                return bad_arg(at + "blob " + x.blob + " is not stored (PUT /v1/qml/train-expert/blobs first)");
        }
    }
    if (sqlite3_exec(t->db, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr) != SQLITE_OK)
        return io_err(t, "add rows");
    stmt_t ins(t->db, "INSERT INTO te_row (unit_pk, t_ms, kind, source, vals, blob, blob_type) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)");
    bool ok = ins.s != nullptr;
    for (size_t i = 0; ok && i < n; i++)
    {
        const qml_train_expert_row_t & x = rows[i];
        sqlite3_reset(ins.s);
        sqlite3_bind_int64(ins.s, 1, pk);
        sqlite3_bind_int64(ins.s, 2, x.t_ms);
        sqlite3_bind_text(ins.s, 3, x.kind, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(ins.s, 4, x.source ? x.source : "", -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(ins.s, 5, x.values ? x.values : "{}", -1, SQLITE_TRANSIENT);
        if (x.blob)
            sqlite3_bind_text(ins.s, 6, x.blob, -1, SQLITE_TRANSIENT);
        else
            sqlite3_bind_null(ins.s, 6);
        sqlite3_bind_text(ins.s, 7, x.blob_type ? x.blob_type : "", -1, SQLITE_TRANSIENT);
        ok = sqlite3_step(ins.s) == SQLITE_DONE;
    }
    if (ok)
    {
        stmt_t u(t->db, "UPDATE te_unit SET n_rows = n_rows + ?1 WHERE pk = ?2");
        ok = u.s && sqlite3_bind_int64(u.s, 1, QML_CAST(int64_t, n)) == SQLITE_OK && sqlite3_bind_int64(u.s, 2, pk) == SQLITE_OK &&
             sqlite3_step(u.s) == SQLITE_DONE;
    }
    if (!ok)
    {
        r = io_err(t, "add rows");
        sqlite3_exec(t->db, "ROLLBACK", nullptr, nullptr, nullptr);
        return r;
    }
    log_change(t, who, "rows_add", id, std::to_string(n));
    if (sqlite3_exec(t->db, "COMMIT", nullptr, nullptr, nullptr) != SQLITE_OK)
    {
        r = io_err(t, "add rows");
        sqlite3_exec(t->db, "ROLLBACK", nullptr, nullptr, nullptr);
        return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_train_expert_rows_list
//  in: t; who; id; q; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_rows_list(qml_train_expert_t * t, const qml_principal_t * who, const char * id, const qml_train_expert_query_t * q,
                                        char ** out)
{
    *out = nullptr;
    int64_t pk = 0;
    qml_status_t r = find_unit(t, who, id, &pk, nullptr);
    if (r != QML_OK)
        return r;
    std::string sql = "SELECT id, t_ms, kind, source, vals, blob, blob_type FROM te_row WHERE unit_pk = ?1";
    if (q->from_ms)
        sql += " AND t_ms >= ?2";
    if (q->to_ms)
        sql += " AND t_ms < ?3";
    if (q->kind && *q->kind)
        sql += " AND kind = ?4";
    if (q->after && *q->after)
        sql += " AND (t_ms, id) > (SELECT t_ms, id FROM te_row WHERE id = ?5)";
    sql += " ORDER BY t_ms, id LIMIT ?6";
    stmt_t s(t->db, sql.c_str());
    if (!s.s)
        return io_err(t, "list rows");
    sqlite3_bind_int64(s.s, 1, pk);
    sqlite3_bind_int64(s.s, 2, q->from_ms);
    sqlite3_bind_int64(s.s, 3, q->to_ms);
    sqlite3_bind_text(s.s, 4, q->kind ? q->kind : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(s.s, 5, q->after ? atoll(q->after) : 0);
    sqlite3_bind_int64(s.s, 6, q->limit ? std::min<uint32_t>(q->limit, 10000) : 1000);
    std::string b = "{\"rows\":[";
    bool first = true;
    int rc;
    while ((rc = sqlite3_step(s.s)) == SQLITE_ROW)
    {
        b += first ? "{\"id\":" : ",{\"id\":";
        first = false;
        b += std::to_string(sqlite3_column_int64(s.s, 0)) + ",\"t_ms\":" + std::to_string(sqlite3_column_int64(s.s, 1)) + ",\"kind\":";
        const std::string k = col_text(s.s, 2), src = col_text(s.s, 3), bt = col_text(s.s, 6);
        qml_json_escape(b, k.data(), k.size());
        b += ",\"source\":";
        qml_json_escape(b, src.data(), src.size());
        b += ",\"values\":" + col_text(s.s, 4) + ",\"blob\":";
        if (sqlite3_column_type(s.s, 5) == SQLITE_NULL)
            b += "null";
        else
        {
            const std::string h = col_text(s.s, 5);
            qml_json_escape(b, h.data(), h.size());
        }
        b += ",\"blob_type\":";
        qml_json_escape(b, bt.data(), bt.size());
        b += "}";
    }
    if (rc != SQLITE_DONE)
        return io_err(t, "list rows");
    *out = dup_out(b + "]}");
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_train_expert_blob_put
//  in: t; who; sha256; data, n; media_type
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_blob_put(qml_train_expert_t * t, const qml_principal_t * who, const char * sha256, const void * data, size_t n,
                                       const char * media_type)
{
    if (!is_hex64(sha256))
        return bad_arg("sha256: 64 lower-case hex");
    uint8_t h[32];
    qml_sha256(data, n, h);
    char hex[65];
    for (int i = 0; i < 32; i++)
        snprintf(hex + 2 * i, 3, "%02x", h[i]);
    if (strcmp(hex, sha256) != 0)
        return bad_arg(std::string("the bytes' SHA-256 is ") + hex);
    std::lock_guard<std::mutex> lk(t->mu);
    {
        stmt_t q(t->db, "SELECT 1 FROM te_blob WHERE tenant = ?1 AND sha256 = ?2");
        if (!q.s)
            return io_err(t, "blob");
        sqlite3_bind_text(q.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q.s, 2, sha256, -1, SQLITE_TRANSIENT);
        if (sqlite3_step(q.s) == SQLITE_ROW)
            return QML_OK;                                     // there already
    }
    const std::string d = blob_dir(t, who->tenant_id), path = d + "/" + sha256, tmp = path + ".tmp";
    mkdir(d.c_str(), 0700);
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert: cannot write %s", tmp.c_str());
    const bool wrote = (n == 0 || fwrite(data, 1, n, f) == n) && fflush(f) == 0;
    fclose(f);
    if (!wrote || rename(tmp.c_str(), path.c_str()) != 0)
    {
        remove(tmp.c_str());
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert: cannot write %s", path.c_str());
    }
    stmt_t q(t->db, "INSERT INTO te_blob (tenant, sha256, bytes, type, created_us) VALUES (?1, ?2, ?3, ?4, ?5)");
    if (!q.s)
        return io_err(t, "blob");
    sqlite3_bind_text(q.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 2, sha256, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(q.s, 3, QML_CAST(int64_t, n));
    sqlite3_bind_text(q.s, 4, media_type ? media_type : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(q.s, 5, now_us());
    if (sqlite3_step(q.s) != SQLITE_DONE)
        return io_err(t, "blob");
    log_change(t, who, "blob_put", sha256, std::to_string(n));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_train_expert_blob_get
//  in: t; who; sha256; data (out); n (out); media_type (out, may be NULL)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_blob_get(qml_train_expert_t * t, const qml_principal_t * who, const char * sha256, void ** data, size_t * n,
                                       char ** media_type)
{
    *data = nullptr;
    *n = 0;
    if (media_type)
        *media_type = nullptr;
    if (!is_hex64(sha256))
        return not_found("blob");
    std::string type;
    {
        stmt_t q(t->db, "SELECT type FROM te_blob WHERE tenant = ?1 AND sha256 = ?2");
        if (!q.s)
            return io_err(t, "blob");
        sqlite3_bind_text(q.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(q.s, 2, sha256, -1, SQLITE_TRANSIENT);
        if (sqlite3_step(q.s) != SQLITE_ROW)
            return not_found(std::string("blob ") + sha256);
        type = col_text(q.s, 0);
    }
    const std::string path = blob_dir(t, who->tenant_id) + "/" + sha256;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert: cannot read %s", path.c_str());
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void * buf = malloc(sz > 0 ? QML_CAST(size_t, sz) : 1);
    const bool ok = buf && (sz <= 0 || fread(buf, 1, QML_CAST(size_t, sz), f) == QML_CAST(size_t, sz));
    fclose(f);
    if (!ok)
    {
        free(buf);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_IO), "train_expert: cannot read %s", path.c_str());
    }
    *data = buf;
    *n = sz > 0 ? QML_CAST(size_t, sz) : 0;
    if (media_type)
        *media_type = dup_out(type);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_train_expert_signals_get
//  in: t; who; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_signals_get(qml_train_expert_t * t, const qml_principal_t * who, char ** out)
{
    *out = nullptr;
    stmt_t q(t->db, "SELECT name, unit, type, rate_hz, length FROM te_signal WHERE tenant = ?1 ORDER BY name");
    if (!q.s)
        return io_err(t, "signals");
    sqlite3_bind_text(q.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    std::string b = "{\"signals\":[";
    bool first = true;
    while (sqlite3_step(q.s) == SQLITE_ROW)
    {
        const std::string name = col_text(q.s, 0), unit = col_text(q.s, 1), type = col_text(q.s, 2);
        b += first ? "{\"name\":" : ",{\"name\":";
        first = false;
        qml_json_escape(b, name.data(), name.size());
        b += ",\"unit\":";
        qml_json_escape(b, unit.data(), unit.size());
        b += ",\"type\":";
        qml_json_escape(b, type.data(), type.size());
        if (sqlite3_column_type(q.s, 3) != SQLITE_NULL)
            b += ",\"rate_hz\":" + std::to_string(sqlite3_column_double(q.s, 3));
        if (sqlite3_column_type(q.s, 4) != SQLITE_NULL)
            b += ",\"length\":" + std::to_string(sqlite3_column_int64(q.s, 4));
        b += "}";
    }
    *out = dup_out(b + "]}");
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_train_expert_signals_put
//  in: t; who; json
// out: QML_OK, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_signals_put(qml_train_expert_t * t, const qml_principal_t * who, const char * json)
{
    if (who->role != QML_PRINCIPAL_TENANT && who->role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_DENIED), "train_expert: the signal list is set by a tenant administrator");
    qml_json_t j;
    const qml_json_t * list = json && qml_json_parse(json, strlen(json), &j, nullptr) ? j.get("signals") : nullptr;
    if (!list || list->kind != qml_json_t::ARR)
        return bad_arg("signals: an array");
    static const std::set<std::string> types = { "number", "text", "blob", "vector" };
    std::set<std::string> names;
    for (size_t i = 0; i < list->arr.size(); i++)
    {
        const qml_json_t & x = list->arr[i];
        const qml_json_t * name = x.get("name"), * type = x.get("type"), * rate = x.get("rate_hz"), * unit = x.get("unit");
        const std::string at = "signal " + std::to_string(i) + ": ";
        if (x.kind != qml_json_t::OBJ || !name || name->kind != qml_json_t::STR || name->str.empty())
            return bad_arg(at + "name required");
        if (!type || type->kind != qml_json_t::STR || !types.count(type->str))
            return bad_arg(at + "type: number, text, blob or vector");
        const qml_json_t * len = x.get("length");
        const bool vec = type->str == "vector";
        if (vec != (len != nullptr) || (len && (len->kind != qml_json_t::NUM || QML_FLOAT_NOT_EQ(len->num, QML_CAST(double, QML_CAST(int64_t, len->num))) || len->num < 1 || len->num > max_vector)))
            return bad_arg(at + "length: the number count (1 to 4096) of a vector signal, for it only");
        if ((rate && rate->kind != qml_json_t::NUM && rate->kind != qml_json_t::NUL) || (unit && unit->kind != qml_json_t::STR))
            return bad_arg(at + "rate_hz a number, unit a text");
        if (!names.insert(name->str).second)
            return bad_arg(at + name->str + " twice");
    }
    std::lock_guard<std::mutex> lk(t->mu);
    if (sqlite3_exec(t->db, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr) != SQLITE_OK)
        return io_err(t, "signals");
    bool ok;
    {
        stmt_t d(t->db, "DELETE FROM te_signal WHERE tenant = ?1");
        ok = d.s && sqlite3_bind_text(d.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT) == SQLITE_OK && sqlite3_step(d.s) == SQLITE_DONE;
    }
    stmt_t ins(t->db, "INSERT INTO te_signal (tenant, name, unit, type, rate_hz, length) VALUES (?1, ?2, ?3, ?4, ?5, ?6)");
    ok = ok && ins.s;
    for (size_t i = 0; ok && i < list->arr.size(); i++)
    {
        const qml_json_t & x = list->arr[i];
        const qml_json_t * unit = x.get("unit"), * rate = x.get("rate_hz");
        sqlite3_reset(ins.s);
        sqlite3_bind_text(ins.s, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(ins.s, 2, x.get("name")->str.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(ins.s, 3, unit ? unit->str.c_str() : "", -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(ins.s, 4, x.get("type")->str.c_str(), -1, SQLITE_TRANSIENT);
        if (rate && rate->kind == qml_json_t::NUM)
            sqlite3_bind_double(ins.s, 5, rate->num);
        else
            sqlite3_bind_null(ins.s, 5);
        if (const qml_json_t * len = x.get("length"))
            sqlite3_bind_int64(ins.s, 6, QML_CAST(int64_t, len->num));
        else
            sqlite3_bind_null(ins.s, 6);
        ok = sqlite3_step(ins.s) == SQLITE_DONE;
    }
    if (!ok)
    {
        const qml_status_t r = io_err(t, "signals");
        sqlite3_exec(t->db, "ROLLBACK", nullptr, nullptr, nullptr);
        return r;
    }
    log_change(t, who, "signals_put", who->tenant_id, std::to_string(list->arr.size()));
    if (sqlite3_exec(t->db, "COMMIT", nullptr, nullptr, nullptr) != SQLITE_OK)
    {
        const qml_status_t r = io_err(t, "signals");
        sqlite3_exec(t->db, "ROLLBACK", nullptr, nullptr, nullptr);
        return r;
    }
    return QML_OK;
}

namespace
{
const char * const k_note_cols = "n.id, u.id, n.from_ms, n.to_ms, n.author, n.role, n.text, n.status, n.kn_rec, n.collection, n.reviewer, n.reason, "
                                 "n.created_us, n.decided_us";

//------------------------------------------------------------
//Func : note_json
//a te_note row joined with its unit, selected as k_note_cols
//  in: s
// out: the note as JSON
//------------------------------------------------------------
std::string note_json(sqlite3_stmt * s)
{
    std::string b = "{\"id\":" + std::to_string(sqlite3_column_int64(s, 0)) + ",\"unit\":";
    auto str = [&](int i) {
        if (sqlite3_column_type(s, i) == SQLITE_NULL)
            return b += "null", void();
        const std::string v = col_text(s, i);
        qml_json_escape(b, v.data(), v.size());
    };
    auto num = [&](int i) { b += sqlite3_column_type(s, i) == SQLITE_NULL ? std::string("null") : std::to_string(sqlite3_column_int64(s, i)); };
    str(1);
    b += ",\"from_ms\":", num(2);
    b += ",\"to_ms\":", num(3);
    b += ",\"author\":", str(4);
    b += ",\"role\":", str(5);
    b += ",\"text\":", str(6);
    b += ",\"status\":", str(7);
    b += ",\"knowledge_record\":", num(8);
    b += ",\"collection\":", str(9);
    b += ",\"reviewer\":", str(10);
    b += ",\"reason\":", str(11);
    b += ",\"created_ms\":" + std::to_string(sqlite3_column_int64(s, 12) / 1000) + ",\"decided_ms\":";
    b += sqlite3_column_type(s, 13) == SQLITE_NULL ? std::string("null") : std::to_string(sqlite3_column_int64(s, 13) / 1000);
    return b + "}";
}

//------------------------------------------------------------
//Func : note_by_id
//a note the caller may see (through its unit, find_unit)
//  in: t; who; nid; out (out) — JSON (malloc'd, may be NULL); author (out, may be NULL); status (out, may be NULL)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t note_by_id(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid, char ** out, std::string * author, std::string * status)
{
    const std::string sql = std::string("SELECT ") + k_note_cols + " FROM te_note n JOIN te_unit u ON u.pk = n.unit_pk WHERE n.id = ?1";
    stmt_t q(t->db, sql.c_str());
    if (!q.s)
        return io_err(t, "note");
    sqlite3_bind_int64(q.s, 1, nid);
    if (sqlite3_step(q.s) != SQLITE_ROW)
        return not_found("note " + std::to_string(nid));
    int64_t pk = 0;
    const std::string unit = col_text(q.s, 1);
    if (find_unit(t, who, unit.c_str(), &pk, nullptr) != QML_OK)
        return not_found("note " + std::to_string(nid));
    if (author)
        *author = col_text(q.s, 4);
    if (status)
        *status = col_text(q.s, 7);
    if (out && !(*out = dup_out(note_json(q.s))))
        return QML_ERR_NO_MEMORY;
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_train_expert_note_add
//  in: t; who; unit_id; text; from_ms, to_ms (0 = none); role (NULL = ""); out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_note_add(qml_train_expert_t * t, const qml_principal_t * who, const char * unit_id, const char * text,
                                       int64_t from_ms, int64_t to_ms, const char * role, char ** out)
{
    *out = nullptr;
    if (!text || !*text)
        return bad_arg("text required");
    if (from_ms && to_ms && to_ms < from_ms)
        return bad_arg("to_ms before from_ms");
    std::lock_guard<std::mutex> lk(t->mu);
    int64_t pk = 0;
    const qml_status_t r = find_unit(t, who, unit_id, &pk, nullptr);
    if (r != QML_OK)
        return r;
    stmt_t q(t->db, "INSERT INTO te_note (unit_pk, from_ms, to_ms, author, role, text, created_us) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)");
    if (!q.s)
        return io_err(t, "add note");
    sqlite3_bind_int64(q.s, 1, pk);
    if (from_ms)
        sqlite3_bind_int64(q.s, 2, from_ms);
    else
        sqlite3_bind_null(q.s, 2);
    if (to_ms)
        sqlite3_bind_int64(q.s, 3, to_ms);
    else
        sqlite3_bind_null(q.s, 3);
    sqlite3_bind_text(q.s, 4, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 5, role ? role : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 6, text, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(q.s, 7, now_us());
    if (sqlite3_step(q.s) != SQLITE_DONE)
        return io_err(t, "add note");
    const int64_t nid = sqlite3_last_insert_rowid(t->db);
    log_change(t, who, "note_add", unit_id, std::to_string(nid));
    return note_by_id(t, who, nid, out, nullptr, nullptr);
}

//------------------------------------------------------------
//Func : qml_train_expert_note_list
//  in: t; who; unit_id; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_note_list(qml_train_expert_t * t, const qml_principal_t * who, const char * unit_id, char ** out)
{
    *out = nullptr;
    int64_t pk = 0;
    const qml_status_t r = find_unit(t, who, unit_id, &pk, nullptr);
    if (r != QML_OK)
        return r;
    const std::string sql = std::string("SELECT ") + k_note_cols + " FROM te_note n JOIN te_unit u ON u.pk = n.unit_pk WHERE n.unit_pk = ?1 ORDER BY n.id";
    stmt_t q(t->db, sql.c_str());
    if (!q.s)
        return io_err(t, "notes");
    sqlite3_bind_int64(q.s, 1, pk);
    std::string b = "{\"notes\":[";
    bool first = true;
    while (sqlite3_step(q.s) == SQLITE_ROW)
    {
        b += first ? "" : ",";
        b += note_json(q.s);
        first = false;
    }
    *out = dup_out(b + "]}");
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_train_expert_note_get
//  in: t; who; nid; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_note_get(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid, char ** out)
{
    *out = nullptr;
    return note_by_id(t, who, nid, out, nullptr, nullptr);
}

//------------------------------------------------------------
//Func : qml_train_expert_note_check
//whether the caller may decide a note: it is proposed, the caller sees it, and is not its author (tenant administrators
//and root may decide their own)
//  in: t; who; nid
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_BUSY (decided already), QML_ERR_DENIED (own note), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_note_check(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid)
{
    std::string author, status;
    const qml_status_t r = note_by_id(t, who, nid, nullptr, &author, &status);
    if (r != QML_OK)
        return r;
    if (status != "proposed")
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_BUSY), "train_expert: note %lld is %s already", QML_CAST(long long, nid),
                             status.c_str());
    if (author == who->user_id && who->role != QML_PRINCIPAL_TENANT && who->role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TRAIN_EXPERT, QML_E_DENIED), "train_expert: a note is reviewed by someone other than its author");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_train_expert_note_decide
//records the decision on a proposed note (after qml_train_expert_note_check, and for an approval after the knowledge record
//was added)
//  in: t; who; nid; approved — 1 approve, 0 reject; collection, kn_rec (approved; NULL / 0 otherwise); reason (NULL = ""); out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_BUSY, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_train_expert_note_decide(qml_train_expert_t * t, const qml_principal_t * who, int64_t nid, int approved, const char * collection,
                                          int64_t kn_rec, const char * reason, char ** out)
{
    *out = nullptr;
    std::lock_guard<std::mutex> lk(t->mu);
    qml_status_t r = qml_train_expert_note_check(t, who, nid);
    if (r != QML_OK)
        return r;
    stmt_t q(t->db, "UPDATE te_note SET status = ?1, collection = ?2, kn_rec = ?3, reviewer = ?4, reason = ?5, decided_us = ?6 "
                    "WHERE id = ?7 AND status = 'proposed'");
    if (!q.s)
        return io_err(t, "decide note");
    sqlite3_bind_text(q.s, 1, approved ? "approved" : "rejected", -1, SQLITE_STATIC);
    if (collection)
        sqlite3_bind_text(q.s, 2, collection, -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(q.s, 2);
    if (kn_rec)
        sqlite3_bind_int64(q.s, 3, kn_rec);
    else
        sqlite3_bind_null(q.s, 3);
    sqlite3_bind_text(q.s, 4, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(q.s, 5, reason ? reason : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(q.s, 6, now_us());
    sqlite3_bind_int64(q.s, 7, nid);
    if (sqlite3_step(q.s) != SQLITE_DONE)
        return io_err(t, "decide note");
    log_change(t, who, approved ? "note_approve" : "note_reject", std::to_string(nid), collection ? collection : (reason ? reason : ""));
    return note_by_id(t, who, nid, out, nullptr, nullptr);
}
