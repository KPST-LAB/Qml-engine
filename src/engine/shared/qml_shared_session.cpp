// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/shared/qml_shared_session.cpp — the shared session store (shared_sessions.db) and the permission rule (engine/shared/qml_shared_session.h)

#include "engine/shared/qml_shared_session.h"
#include "engine/shared/qml_shared_session_sql.h"
#include "common/qml_common.h"

#include <nlohmann/json.hpp>

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <strings.h>
#include <mutex>
#include <random>

//------------------------------------------------------------
//Type : qml_ss_store — database
//------------------------------------------------------------
struct qml_ss_store
{
    sqlite3 *  db = nullptr;
    qml_ss_resolve_fn resolve = nullptr;   // text of a record that points into its poster's session
    void *     resolve_user = nullptr;
    std::mutex mu;              // one writer transaction at a time (numbers taken inside it)
};

namespace
{
//------------------------------------------------------------
//Type : stmt_t — prepared statement, finalized with its scope
//------------------------------------------------------------
struct stmt_t
{
    sqlite3_stmt * p = nullptr;
    stmt_t(sqlite3 * db, const char * sql) { sqlite3_prepare_v2(db, sql, -1, &p, nullptr); }
    ~stmt_t() { sqlite3_finalize(p); }
    operator sqlite3_stmt *() const { return p; }
};

//------------------------------------------------------------
//Type : txn_t — BEGIN IMMEDIATE ... COMMIT, rolled back unless committed
//------------------------------------------------------------
struct txn_t
{
    sqlite3 * db;
    bool      open = false;
    explicit txn_t(sqlite3 * d) : db(d) { open = sqlite3_exec(db, QML_SS_SQL_BEGIN, nullptr, nullptr, nullptr) == SQLITE_OK; }
    bool commit()
    {
        const bool ok = open && sqlite3_exec(db, QML_SS_SQL_COMMIT, nullptr, nullptr, nullptr) == SQLITE_OK;
        open = !ok && open;
        return ok;
    }
    ~txn_t()
    {
        if (open)
            sqlite3_exec(db, QML_SS_SQL_ROLLBACK, nullptr, nullptr, nullptr);
    }
};

//------------------------------------------------------------
//Func : io_err
//  in: rs; what
// out: QML_ERR_IO of the shared sessions module with SQLite's message
//------------------------------------------------------------
qml_status_t io_err(qml_ss_store_t * rs, const char * what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_SHARED, QML_E_IO), "shared sessions: %s: %s", what, rs && rs->db ? sqlite3_errmsg(rs->db) : "no database");
}

//------------------------------------------------------------
//Func : err
//  in: code — QML_E_*; msg
// out: the status of the shared sessions module with the message as detail
//------------------------------------------------------------
qml_status_t err(int code, const char * msg)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_SHARED, code), "shared sessions: %s", msg);
}

//------------------------------------------------------------
//Func : col
//  in: p; c
// out: text column ("" for NULL)
//------------------------------------------------------------
std::string col(sqlite3_stmt * p, int c)
{
    const char * t = QML_PTR_CAST(const char *, sqlite3_column_text(p, c));
    return t ? std::string(t, QML_CAST(size_t, sqlite3_column_bytes(p, c))) : std::string();
}

//------------------------------------------------------------
//Func : bind
//binds text parameters 1.. in order
//  in: p; vals
// out: none
//------------------------------------------------------------
void bind(sqlite3_stmt * p, std::initializer_list<const std::string *> vals)
{
    int i = 1;
    for (const std::string * v : vals)
        sqlite3_bind_text(p, i++, v->c_str(), QML_CAST(int, v->size()), SQLITE_TRANSIENT);
}

//------------------------------------------------------------
//Func : now_ms
// out: milliseconds since 1970-01-01 UTC
//------------------------------------------------------------
int64_t now_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : name_ok
//  in: s; max — length
// out: true for 1..max characters of [A-Za-z0-9_.-] (ids, kinds: no path or SQL characters)
//------------------------------------------------------------
bool name_ok(const std::string & s, size_t max)
{
    if (s.empty() || s.size() > max)
        return false;
    for (char c : s)
        if (!(isalnum(QML_CAST(unsigned char, c)) || c == '_' || c == '-' || c == '.'))
            return false;
    return true;
}

//------------------------------------------------------------
//Func : policy_ok
//  in: r — shared session
// out: true when kind, history, budget, max_peers and mode are in range
//------------------------------------------------------------
bool policy_ok(const qml_ss_info_t & r)
{
    return (r.kind == QML_SS_AGENTS || r.kind == QML_SS_GROUP) && (r.history == QML_SHARED_SESSION_HIST_ALL || r.history == QML_SHARED_SESSION_HIST_SINCE_JOIN) &&
           r.budget >= 1 && r.budget <= 32000 && r.max_peers >= 1 && r.max_peers <= 64 && (r.mode == 0 || r.mode == 1) &&
           r.name.size() <= 200 && name_ok(r.tag, 32) && (r.format_id.empty() || name_ok(r.format_id, 64));
}

//------------------------------------------------------------
//Func : is_admin
//  in: who; tenant — the shared session's
// out: true for root, and for the tenant's administrators
//------------------------------------------------------------
bool is_admin(const qml_principal_t * who, const std::string & tenant)
{
    return who->role == QML_PRINCIPAL_ROOT || (who->role == QML_PRINCIPAL_TENANT && tenant == who->tenant_id);
}

//------------------------------------------------------------
//Func : load
//a shared session and its participants without a permission check
//  in: rs; tenant; id; r (out); members (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t load(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, qml_ss_info_t * r,
                  std::vector<qml_ss_member_t> * members)
{
    if (!name_ok(id, 64))
        return err(QML_E_NOT_FOUND, "no such shared session");
    {
        stmt_t p(rs->db, QML_SS_SQL_GET);
        bind(p, { &tenant, &id });
        if (sqlite3_step(p) != SQLITE_ROW)
            return err(QML_E_NOT_FOUND, "no such shared session");
        r->tenant = tenant;
        r->id = id;
        r->kind = sqlite3_column_int(p, 0);
        r->name = col(p, 1);
        r->owner_user = col(p, 2);
        r->owner_agent = col(p, 3);
        r->history = sqlite3_column_int(p, 4);
        r->budget = QML_CAST(uint32_t, sqlite3_column_int(p, 5));
        r->max_peers = QML_CAST(uint32_t, sqlite3_column_int(p, 6));
        r->mode = sqlite3_column_int(p, 7);
        r->version = sqlite3_column_int64(p, 8);
        r->created = sqlite3_column_int64(p, 9);
        r->tag = col(p, 10);
        r->format_id = col(p, 11);
    }
    members->clear();
    stmt_t p(rs->db, QML_SS_SQL_MEMBERS);
    bind(p, { &tenant, &id });
    while (sqlite3_step(p) == SQLITE_ROW)
    {
        qml_ss_member_t m;
        m.user = col(p, 0);
        m.agent = col(p, 1);
        m.role = sqlite3_column_int(p, 2);
        m.joined = sqlite3_column_int64(p, 3);
        members->push_back(m);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : find_member
//  in: members; user; agent
// out: the participant row, NULL when none
//------------------------------------------------------------
const qml_ss_member_t * find_member(const std::vector<qml_ss_member_t> & members, const std::string & user, const std::string & agent)
{
    for (const qml_ss_member_t & m : members)
        if (m.user == user && m.agent == agent)
            return &m;
    return nullptr;
}

//------------------------------------------------------------
//Func : log_row
//  in: rs; tenant; id; who; action; detail
// out: none (a log row that cannot be written fails the caller's transaction at commit)
//------------------------------------------------------------
void log_row(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const qml_principal_t * who, const char * action,
             const std::string & detail)
{
    stmt_t p(rs->db, QML_SS_SQL_LOG);
    const std::string u = who->user_id, a = who->agent_id, act = action;
    bind(p, { &tenant, &id });
    sqlite3_bind_int64(p, 3, now_ms());
    sqlite3_bind_text(p, 4, u.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 5, a.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 6, act.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 7, detail.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(p);
}

//------------------------------------------------------------
//Func : read_records
//  in: p — statement of the QML_SS_SQL_RECORDS columns, bound; out (out, appended)
// out: none
//------------------------------------------------------------
void read_records(sqlite3_stmt * p, std::vector<qml_ss_record_t> * out)
{
    while (sqlite3_step(p) == SQLITE_ROW)
    {
        qml_ss_record_t r;
        r.gseq = sqlite3_column_int64(p, 0);
        r.from_user = col(p, 1);
        r.from_agent = col(p, 2);
        r.seq = sqlite3_column_int64(p, 3);
        r.kind = col(p, 4);
        r.text = col(p, 5);
        r.ts = sqlite3_column_int64(p, 6);
        r.superseded = sqlite3_column_int(p, 7) != 0;
        r.src_session = col(p, 8);
        r.src_turn = sqlite3_column_int64(p, 9);
        out->push_back(r);
    }
}

//------------------------------------------------------------
//Func : resolve_recs
//the text of records that point into their poster's session (the tagged line of that turn, read through the
//resolver from the poster's token log: the line is kept there only)
//  in: rs; r — shared session (tenant, tag); recs (in / out); drop — remove a record whose text cannot be read
//      (else its text stays "")
// out: none
//------------------------------------------------------------
void resolve_recs(qml_ss_store_t * rs, const qml_ss_info_t & r, std::vector<qml_ss_record_t> * recs, bool drop)
{
    for (size_t k = 0; k < recs->size();)
    {
        qml_ss_record_t & x = (*recs)[k];
        bool ok = true;
        if (!x.src_session.empty())
        {
            std::string t;
            ok = rs->resolve && rs->resolve(rs->resolve_user, r.tenant, x.src_session, x.src_turn, r.tag, &t) && !t.empty();
            x.text = ok ? t : std::string();
        }
        if (!ok && drop)
            recs->erase(recs->begin() + QML_CAST(std::ptrdiff_t, k));
        else
            k++;
    }
}

//------------------------------------------------------------
//Func : cut_chars
//  in: s — UTF-8 text; n — characters kept
// out: the first n characters of s (never inside a character)
//------------------------------------------------------------
std::string cut_chars(const std::string & s, size_t n)
{
    size_t i = 0, k = 0;
    while (i < s.size() && k < n)
    {
        const unsigned char c = QML_CAST(unsigned char, s[i]);
        i += c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        k++;
    }
    return s.substr(0, std::min(i, s.size()));
}

//------------------------------------------------------------
//Func : n_chars
//  in: s — UTF-8 text
// out: characters (bytes that do not continue a character)
//------------------------------------------------------------
size_t n_chars(const std::string & s)
{
    size_t k = 0;
    for (char c : s)
        k += (QML_CAST(unsigned char, c) & 0xC0) != 0x80;
    return k;
}

//------------------------------------------------------------
//Func : since_ts
//  in: r — shared session; members; who
// out: the first record time the caller reads (since-join shared sessions: its join, else 0)
//------------------------------------------------------------
int64_t since_ts(const qml_ss_info_t & r, const std::vector<qml_ss_member_t> & members, const qml_principal_t * who)
{
    if (r.history != QML_SHARED_SESSION_HIST_SINCE_JOIN)
        return 0;
    const qml_ss_member_t * m = find_member(members, who->user_id, who->agent_id);
    return m ? m->joined : INT64_MAX;
}
} // namespace

//------------------------------------------------------------
//Func : qml_ss_role_of
//  in: members; who
// out: role, -1 when not a participant
//------------------------------------------------------------
int qml_ss_role_of(const std::vector<qml_ss_member_t> & members, const qml_principal_t * who)
{
    const qml_ss_member_t * m = find_member(members, who->user_id, who->agent_id);
    if (!m)
        return -1;
    if (who->agent_id[0] && !find_member(members, who->user_id, ""))
        return -1;                                     // the agent's user is not in the shared session
    return m->role;
}

//------------------------------------------------------------
//Func : qml_ss_allowed
//  in: r; members; who; act; why (out)
// out: true when allowed
//------------------------------------------------------------
bool qml_ss_allowed(const qml_ss_info_t & r, const std::vector<qml_ss_member_t> & members, const qml_principal_t * who,
                      int act, std::string * why)
{
    auto no = [&](const char * w) {
        if (why)
            *why = w;
        return false;
    };
    const bool admin = is_admin(who, r.tenant);
    if (r.tenant != who->tenant_id && !admin)
        return no("another tenant");
    const int role = r.tenant == who->tenant_id ? qml_ss_role_of(members, who) : -1;
    switch (act)
    {
    case QML_SS_READ:
        return role >= QML_SS_OBSERVER ? true : no("not a participant");
    case QML_SS_POST:
        return role >= QML_SS_AGENT ? true : no(role < 0 ? "not a participant" : "observers do not post");
    case QML_SS_MEMBERS:
        return admin || role >= QML_SS_ADMIN ? true : no("participants are changed by the owner and admins");
    case QML_SS_MANAGE:
        return admin || role == QML_SS_OWNER ? true : no("the shared session is managed by its owner");
    default:
        return no("unknown action");
    }
}

//------------------------------------------------------------
//Func : qml_ss_grant_ok
//  in: members; who; role
// out: true when allowed
//------------------------------------------------------------
bool qml_ss_grant_ok(const std::vector<qml_ss_member_t> & members, const qml_principal_t * who, int role)
{
    if (role < QML_SS_OBSERVER || role >= QML_SS_OWNER)
        return false;
    if (who->role == QML_PRINCIPAL_ROOT || who->role == QML_PRINCIPAL_TENANT)
        return true;                                   // the caller checked the tenant (qml_ss_allowed)
    const int my = qml_ss_role_of(members, who);
    return (my == QML_SS_OWNER && role <= QML_SS_ADMIN) || (my == QML_SS_ADMIN && role <= QML_SS_MEMBER);
}

//------------------------------------------------------------
//Func : qml_ss_open
//  in: dir; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_open(const char * dir, qml_ss_store_t ** out)
{
    *out = nullptr;
    qml_ss_store_t * rs = new qml_ss_store;
    const std::string db = std::string(dir) + "/shared_sessions.db";
    if (sqlite3_open_v2(db.c_str(), &rs->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK ||
        sqlite3_exec(rs->db, QML_SS_DDL_ALL, nullptr, nullptr, nullptr) != SQLITE_OK)
    {
        const qml_status_t r = io_err(rs, "open");
        qml_ss_close(rs);
        return r;
    }
    sqlite3_busy_timeout(rs->db, 5000);
    sqlite3_exec(rs->db, "PRAGMA secure_delete = ON;", nullptr, nullptr, nullptr);   // deleted rows overwritten on disk (an SQLite built without SQLITE_SECURE_DELETE keeps them in free pages: RTX A6000 2026-12-15)
    *out = rs;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_close
//  in: rs
// out: none
//------------------------------------------------------------
void qml_ss_close(qml_ss_store_t * rs)
{
    if (!rs)
        return;
    if (rs->db)
        sqlite3_close(rs->db);
    delete rs;
}

//------------------------------------------------------------
//Func : qml_ss_create
//  in: rs; who; in; out (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_STATE, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_create(qml_ss_store_t * rs, const qml_principal_t * who, const qml_ss_info_t & in, qml_ss_info_t * out)
{
    if (who->agent_id[0] || who->role == QML_PRINCIPAL_SERVICE || !who->user_id[0] || !who->tenant_id[0])
        return err(QML_E_DENIED, "shared sessions are created by users (an agent joins the shared session of its user)");
    qml_ss_info_t r = in;
    r.tenant = who->tenant_id;
    if (r.id.empty())
    {
        static thread_local std::mt19937_64 rng(std::random_device{}());
        char b[24];
        snprintf(b, sizeof b, "ss_%016llx", QML_CAST(unsigned long long, rng()));
        r.id = b;
    }
    if (!name_ok(r.id, 64) || !policy_ok(r))
        return err(QML_E_INVALID_ARG, "id ([A-Za-z0-9_.-], at most 64), kind, history, budget (1..32000), max_peers (1..64), mode");
    r.owner_user = who->user_id;
    r.owner_agent.clear();
    r.version = 1;
    r.created = now_ms();
    std::lock_guard<std::mutex> lk(rs->mu);
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_INSERT);
        bind(p, { &r.tenant, &r.id });
        sqlite3_bind_int(p, 3, r.kind);
        sqlite3_bind_text(p, 4, r.name.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 5, r.owner_user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 6, "", -1, SQLITE_STATIC);
        sqlite3_bind_int(p, 7, r.history);
        sqlite3_bind_int(p, 8, QML_CAST(int, r.budget));
        sqlite3_bind_int(p, 9, QML_CAST(int, r.max_peers));
        sqlite3_bind_int(p, 10, r.mode);
        sqlite3_bind_int64(p, 11, r.created);
        sqlite3_bind_text(p, 12, r.tag.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 13, r.format_id.c_str(), -1, SQLITE_TRANSIENT);
        const int rc = sqlite3_step(p);
        if (rc == SQLITE_CONSTRAINT)
            return err(QML_E_STATE, "a shared session with this id exists");
        if (rc != SQLITE_DONE)
            return io_err(rs, "create");
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_MEMBER_PUT);
        const std::string none;
        bind(p, { &r.tenant, &r.id, &r.owner_user, &none });
        sqlite3_bind_int(p, 5, QML_SS_OWNER);
        sqlite3_bind_int64(p, 6, r.created);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "owner");
    }
    log_row(rs, r.tenant, r.id, who, "create", r.kind == QML_SS_GROUP ? "group" : "agents");
    if (!t.commit())
        return io_err(rs, "create commit");
    *out = r;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_get
//  in: rs; who; id; out (out); members (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_get(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, qml_ss_info_t * out,
                          std::vector<qml_ss_member_t> * members)
{
    std::vector<qml_ss_member_t> mm;
    qml_ss_info_t r;
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    // administrators see the shared session and its participants (to manage them), participants see it too; others
    // do not learn that it exists
    if (!qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) && !qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, nullptr))
        return err(QML_E_NOT_FOUND, "no such shared session");
    *out = r;
    if (members)
        *members = mm;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_list
//  in: rs; who; limit; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_list(qml_ss_store_t * rs, const qml_principal_t * who, uint32_t limit, std::vector<qml_ss_info_t> * out)
{
    out->clear();
    const int lim = QML_CAST(int, limit ? std::min<uint32_t>(limit, 1000) : 100);
    std::vector<std::string> ids;
    std::lock_guard<std::mutex> lk(rs->mu);
    {
        const std::string tenant = who->tenant_id, user = who->user_id, agent = who->agent_id;
        const bool admin = who->role == QML_PRINCIPAL_ROOT || who->role == QML_PRINCIPAL_TENANT;
        stmt_t p(rs->db, admin ? QML_SS_SQL_LIST_TENANT : QML_SS_SQL_LIST_MINE);
        if (admin)
        {
            bind(p, { &tenant });
            sqlite3_bind_int(p, 2, lim);
        }
        else
        {
            bind(p, { &tenant, &user, &agent });
            sqlite3_bind_int(p, 4, lim);
        }
        while (sqlite3_step(p) == SQLITE_ROW)
            ids.push_back(col(p, 0));
    }
    for (const std::string & id : ids)
    {
        qml_ss_info_t r;
        std::vector<qml_ss_member_t> mm;
        if (load(rs, who->tenant_id, id, &r, &mm) == QML_OK &&
            (qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) || qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, nullptr)))
            out->push_back(r);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_update
//  in: rs; who; in; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_MISMATCH, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_update(qml_ss_store_t * rs, const qml_principal_t * who, const qml_ss_info_t & in, qml_ss_info_t * out)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, in.id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_MANAGE, &why))
        return err(QML_E_DENIED, why.c_str());
    qml_ss_info_t n = r;
    n.name = in.name;
    n.history = in.history;
    n.budget = in.budget;
    n.max_peers = in.max_peers;
    n.mode = in.mode;
    n.tag = in.tag;
    n.format_id = in.format_id;
    if (!policy_ok(n))
        return err(QML_E_INVALID_ARG, "history, budget (1..32000), max_peers (1..64), mode, name");
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_UPDATE);
        sqlite3_bind_text(p, 1, n.name.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(p, 2, n.history);
        sqlite3_bind_int(p, 3, QML_CAST(int, n.budget));
        sqlite3_bind_int(p, 4, QML_CAST(int, n.max_peers));
        sqlite3_bind_int(p, 5, n.mode);
        sqlite3_bind_text(p, 6, r.tenant.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 7, r.id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 8, in.version);
        sqlite3_bind_text(p, 9, n.tag.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 10, n.format_id.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "update");
        if (sqlite3_changes(rs->db) != 1)
            return err(QML_E_MISMATCH, "the shared session changed since it was read (version)");
    }
    log_row(rs, r.tenant, r.id, who, "policy", "budget " + std::to_string(n.budget) + ", max_peers " + std::to_string(n.max_peers) +
                                                   ", history " + std::to_string(n.history) + ", mode " + std::to_string(n.mode));
    if (!t.commit())
        return io_err(rs, "update commit");
    n.version = r.version + 1;
    *out = n;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_delete
//  in: rs; who; id
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_delete(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_MANAGE, &why))
        return qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) ? err(QML_E_DENIED, why.c_str()) : err(QML_E_NOT_FOUND, "no such shared session");
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_DELETE);
        bind(p, { &r.tenant, &r.id });
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "delete");
    }
    log_row(rs, r.tenant, r.id, who, "delete", "");
    return t.commit() ? QML_OK : io_err(rs, "delete commit");
}

//------------------------------------------------------------
//Func : qml_ss_member_put
//  in: rs; who; id; user, agent; role
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_member_put(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & user,
                                 const std::string & agent, int role)
{
    if (!name_ok(user, QML_USER_ID_MAX - 1) || (!agent.empty() && !name_ok(agent, QML_AGENT_ID_MAX - 1)))
        return err(QML_E_INVALID_ARG, "user / agent id");
    // an agent takes part as an agent (or observes); a user as observer, member or admin
    if (agent.empty() ? role == QML_SS_AGENT : (role != QML_SS_AGENT && role != QML_SS_OBSERVER))
        return err(QML_E_INVALID_ARG, "role: users observer / member / admin, agents agent / observer");
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    // a participant user lets its own agents in
    const int my = qml_ss_role_of(mm, who);
    const bool own_agent = !agent.empty() && user == who->user_id && !who->agent_id[0] && my >= QML_SS_MEMBER;
    std::string why;
    if (!own_agent)
    {
        if (!qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, &why))
            return qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) ? err(QML_E_DENIED, why.c_str()) : err(QML_E_NOT_FOUND, "no such shared session");
        if (!qml_ss_grant_ok(mm, who, role))
            return err(QML_E_DENIED, "a role is given only below the giver's own (the owner role never)");
    }
    const qml_ss_member_t * cur = find_member(mm, user, agent);
    if (cur && cur->role == QML_SS_OWNER)
        return err(QML_E_DENIED, "the owner's role does not change");
    // an admin changes only participants below it
    if (cur && !own_agent && !is_admin(who, r.tenant) && my <= cur->role)
        return err(QML_E_DENIED, "a participant with the same or a higher role");
    if (!agent.empty() && !find_member(mm, user, ""))
        return err(QML_E_INVALID_ARG, "an agent joins after its user");
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_MEMBER_PUT);
        bind(p, { &r.tenant, &r.id, &user, &agent });
        sqlite3_bind_int(p, 5, role);
        sqlite3_bind_int64(p, 6, now_ms());
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "member");
    }
    log_row(rs, r.tenant, r.id, who, cur ? "role" : "join", user + (agent.empty() ? "" : "/" + agent) + " " + std::to_string(role));
    return t.commit() ? QML_OK : io_err(rs, "member commit");
}

//------------------------------------------------------------
//Func : qml_ss_member_del
//  in: rs; who; id; user, agent
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_member_del(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & user,
                                 const std::string & agent)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    const qml_ss_member_t * cur = find_member(mm, user, agent);
    const bool readable = qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) || qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, nullptr);
    if (!readable)
        return err(QML_E_NOT_FOUND, "no such shared session");
    if (!cur)
        return err(QML_E_NOT_FOUND, "not a participant");
    if (cur->role == QML_SS_OWNER)
        return err(QML_E_DENIED, "the owner does not leave (delete the shared session)");
    const bool self = user == who->user_id && agent == who->agent_id;
    const bool own_agent = !agent.empty() && user == who->user_id && !who->agent_id[0];
    const int my = qml_ss_role_of(mm, who);
    std::string why;
    if (!self && !own_agent && !(qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, &why) && (is_admin(who, r.tenant) || my > cur->role)))
        return err(QML_E_DENIED, why.empty() ? "a participant with the same or a higher role" : why.c_str());
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_MEMBER_DEL);
        bind(p, { &r.tenant, &r.id, &user, &agent });
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "leave");
    }
    if (agent.empty())
    {
        stmt_t p(rs->db, QML_SS_SQL_MEMBER_DEL_AGENTS);
        bind(p, { &r.tenant, &r.id, &user });
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "leave agents");
    }
    log_row(rs, r.tenant, r.id, who, "leave", user + (agent.empty() ? "" : "/" + agent));
    return t.commit() ? QML_OK : io_err(rs, "leave commit");
}

//------------------------------------------------------------
//Func : qml_ss_post
//  in: rs; who; id; kind; text; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
namespace
{
//------------------------------------------------------------
//Func : post_impl
//a record of the caller: its text, or a pointer to one of its own turns (src_session, src_turn)
//  in: rs; who; id; kind; text; src_session ("" = text record); src_turn; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t post_impl(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                       const std::string & text, const std::string & src_session, int64_t src_turn, qml_ss_record_t * out)
{
    if ((src_session.empty() && text.empty()) || text.size() > (64u << 10))
        return err(QML_E_INVALID_ARG, "text: 1 byte .. 64 KiB");
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_POST, &why))
        return qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) ? err(QML_E_DENIED, why.c_str()) : err(QML_E_NOT_FOUND, "no such shared session");
    qml_ss_record_t rec;
    rec.kind = kind.empty() ? (r.kind == QML_SS_GROUP ? "message" : "record") : kind;
    if (!name_ok(rec.kind, 32))
        return err(QML_E_INVALID_ARG, "kind: [A-Za-z0-9_.-], at most 32");
    rec.from_user = who->user_id;
    rec.from_agent = who->agent_id;
    rec.text = text;
    rec.src_session = src_session;
    rec.src_turn = src_turn;
    rec.ts = now_ms();
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_GSEQ_GET);
        bind(p, { &r.tenant, &r.id });
        if (sqlite3_step(p) != SQLITE_ROW)
            return io_err(rs, "number");
        rec.gseq = sqlite3_column_int64(p, 0);
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_GSEQ_SET);
        sqlite3_bind_int64(p, 1, rec.gseq + 1);
        sqlite3_bind_text(p, 2, r.tenant.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 3, r.id.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "number");
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_SEQ_GET);
        bind(p, { &r.tenant, &r.id, &rec.from_user, &rec.from_agent });
        if (sqlite3_step(p) != SQLITE_ROW)
            return io_err(rs, "participant number");
        rec.seq = sqlite3_column_int64(p, 0) + 1;
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_SEQ_SET);
        sqlite3_bind_int64(p, 1, rec.seq);
        sqlite3_bind_text(p, 2, r.tenant.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 3, r.id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 4, rec.from_user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 5, rec.from_agent.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "participant number");
    }
    if (r.kind == QML_SS_AGENTS)
    {
        stmt_t p(rs->db, QML_SS_SQL_SUPERSEDE);
        bind(p, { &r.tenant, &r.id, &rec.from_user, &rec.from_agent, &rec.kind });
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "supersede");
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_RECORD_PUT);
        bind(p, { &r.tenant, &r.id });
        sqlite3_bind_int64(p, 3, rec.gseq);
        sqlite3_bind_text(p, 4, rec.from_user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 5, rec.from_agent.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 6, rec.seq);
        sqlite3_bind_text(p, 7, rec.kind.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 8, rec.text.c_str(), QML_CAST(int, rec.text.size()), SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 9, rec.ts);
        sqlite3_bind_text(p, 10, rec.src_session.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 11, rec.src_turn);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "post");
    }
    log_row(rs, r.tenant, r.id, who, "post", rec.kind + " #" + std::to_string(rec.gseq) +
                                                 (rec.src_session.empty() ? " (" + std::to_string(rec.text.size()) + " B)"
                                                                          : " (turn " + std::to_string(rec.src_turn) + " of " + rec.src_session + ")"));
    if (!t.commit())
        return io_err(rs, "post commit");
    *out = rec;
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
//Func : qml_ss_post
//  in: rs; who; id; kind; text; out (out)
// out: as post_impl
//------------------------------------------------------------
qml_status_t qml_ss_post(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                         const std::string & text, qml_ss_record_t * out)
{
    return post_impl(rs, who, id, kind, text, "", -1, out);
}

//------------------------------------------------------------
//Func : qml_ss_post_ref
//  in: rs; who; id; kind; session_key; turn; out (out)
// out: as post_impl (QML_ERR_INVALID_ARG: no session / turn)
//------------------------------------------------------------
qml_status_t qml_ss_post_ref(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                             const std::string & session_key, int64_t turn, qml_ss_record_t * out)
{
    if (session_key.empty() || turn < 0)
        return err(QML_E_INVALID_ARG, "a record points to a session and one of its turns");
    return post_impl(rs, who, id, kind, "", session_key, turn, out);
}

//------------------------------------------------------------
//Func : qml_ss_record_text
//  in: text; tag
// out: record text, "" when none
//------------------------------------------------------------
std::string qml_ss_record_text(const std::string & text, const std::string & tag)
{
    // a JSON object from the first "{" to the end (a turn read from a token log may start with its header text)
    const size_t a = text.find('{');
    if (a != std::string::npos)
    {
        const nlohmann::json j = nlohmann::json::parse(text.begin() + QML_CAST(std::ptrdiff_t, a), text.end(), nullptr, false);
        if (j.is_object())
        {
            std::string key;
            for (char ch : tag)
                key.push_back(QML_CAST(char, tolower(QML_CAST(unsigned char, ch))));
            const auto act = j.find("action");
            if (act != j.end() && act->is_string() && act->get<std::string>() != key)
                return "";
            const auto rec = j.find(key);
            return rec == j.end() || rec->is_null() ? std::string() : rec->dump();
        }
    }
    return qml_ss_tag_line(text, tag);
}

//------------------------------------------------------------
//Func : qml_ss_set_resolver
//  in: rs; fn; user
// out: none
//------------------------------------------------------------
void qml_ss_set_resolver(qml_ss_store_t * rs, qml_ss_resolve_fn fn, void * user)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    rs->resolve = fn;
    rs->resolve_user = user;
}

//------------------------------------------------------------
//Func : qml_ss_tag_line
//  in: text; tag
// out: the value of the last line "TAG: value" (markdown emphasis removed; an empty value takes the next
//      non-empty line), "" when none
//------------------------------------------------------------
std::string qml_ss_tag_line(const std::string & text, const std::string & tag)
{
    std::vector<std::string> lines;
    size_t a = 0;
    while (a <= text.size())
    {
        size_t b = text.find('\n', a);
        if (b == std::string::npos)
            b = text.size();
        std::string l;
        for (size_t k = a; k < b; k++)
            if (text[k] != '*' && text[k] != '\r')
                l.push_back(text[k]);
        const size_t f = l.find_first_not_of(" \t#>-"), e2 = l.find_last_not_of(" \t");
        lines.push_back(f == std::string::npos ? std::string() : l.substr(f, e2 - f + 1));
        a = b + 1;
    }
    std::string found;
    for (size_t k = 0; k < lines.size(); k++)
    {
        const std::string & l = lines[k];
        if (l.size() < tag.size() + 1 || strncasecmp(l.c_str(), tag.c_str(), tag.size()) != 0)
            continue;
        size_t c = tag.size();
        while (c < l.size() && (l[c] == ' ' || l[c] == '\t'))
            c++;
        if (c >= l.size() || l[c] != ':')
            continue;
        std::string v = l.substr(c + 1);
        const size_t f = v.find_first_not_of(" \t");
        v = f == std::string::npos ? std::string() : v.substr(f);
        for (size_t j = k + 1; v.empty() && j < lines.size(); j++)
            v = lines[j];
        found = v;
    }
    return found;
}

//------------------------------------------------------------
//Func : qml_ss_records
//  in: rs; who; id; after; limit; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_records(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, int64_t after, uint32_t limit,
                              std::vector<qml_ss_record_t> * out)
{
    out->clear();
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_READ, &why))
        return qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, nullptr) ? err(QML_E_DENIED, "records are read by participants")
                                                                        : err(QML_E_NOT_FOUND, "no such shared session");
    stmt_t p(rs->db, QML_SS_SQL_RECORDS);
    bind(p, { &r.tenant, &r.id });
    sqlite3_bind_int64(p, 3, after);
    sqlite3_bind_int64(p, 4, since_ts(r, mm, who));
    sqlite3_bind_int(p, 5, QML_CAST(int, limit ? std::min<uint32_t>(limit, 1000) : 100));
    read_records(p, out);
    resolve_recs(rs, r, out, false);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_select
//  in: rs; who; id; session_key; kind; out (out); block (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_select(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & session_key,
                           const std::string & kind, std::vector<qml_ss_record_t> * out, std::string * block, qml_ss_info_t * info)
{
    out->clear();
    block->clear();
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_READ, &why))
        return qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, nullptr) ? err(QML_E_DENIED, why.c_str()) : err(QML_E_NOT_FOUND, "no such shared session");
    if (info)
        *info = r;
    int64_t after = 0;
    if (r.kind == QML_SS_GROUP)
    {
        // group: messages are conversation kept in the session, each one once
        stmt_t p(rs->db, QML_SS_SQL_LEDGER_GET);
        bind(p, { &r.tenant, &r.id, &session_key });
        if (sqlite3_step(p) == SQLITE_ROW)
            after = sqlite3_column_int64(p, 0);
    }
    const std::string user = who->user_id, agent = who->agent_id;
    const int64_t since = since_ts(r, mm, who);
    std::vector<qml_ss_record_t> cand;
    if (r.kind == QML_SS_AGENTS)
    {
        const std::string k = kind.empty() ? "record" : kind;
        stmt_t p(rs->db, QML_SS_SQL_LATEST);
        bind(p, { &r.tenant, &r.id, &k });
        sqlite3_bind_int64(p, 4, after);
        sqlite3_bind_int64(p, 5, since);
        sqlite3_bind_text(p, 6, user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 7, agent.c_str(), -1, SQLITE_TRANSIENT);
        std::vector<qml_ss_record_t> all;
        read_records(p, &all);
        // one record per participant (the newest), current participants only, at most max_peers
        for (const qml_ss_record_t & x : all)
        {
            if (cand.size() >= r.max_peers)
                break;
            bool seen = false;
            for (const qml_ss_record_t & c : cand)
                seen = seen || (c.from_user == x.from_user && c.from_agent == x.from_agent);
            if (seen || !find_member(mm, x.from_user, x.from_agent) || (!x.from_agent.empty() && !find_member(mm, x.from_user, "")))
                continue;
            cand.push_back(x);
        }
        resolve_recs(rs, r, &cand, true);
    }
    else
    {
        stmt_t p(rs->db, QML_SS_SQL_SINCE_OWN);
        bind(p, { &r.tenant, &r.id, &user, &agent });
        sqlite3_bind_int64(p, 5, after);
        sqlite3_bind_int64(p, 6, since);
        read_records(p, &cand);
        resolve_recs(rs, r, &cand, true);
        // the newest that fit the budget, kept in time order
        size_t used = 0, first = cand.size();
        while (first > 0 && used + n_chars(cand[first - 1].text) <= r.budget)
            used += n_chars(cand[--first].text);
        if (first == cand.size() && !cand.empty())
            first = cand.size() - 1;                   // one message longer than the budget: cut below
        cand.erase(cand.begin(), cand.begin() + QML_CAST(std::ptrdiff_t, first));
    }
    size_t left = r.budget;
    for (qml_ss_record_t & x : cand)
    {
        if (!left)
            break;
        const size_t n = n_chars(x.text);
        if (n > left)
            x.text = cut_chars(x.text, left);
        left -= std::min(n, left);
        *block += "[" + x.from_user + (x.from_agent.empty() ? "" : "/" + x.from_agent) + " \xc2\xb7 " + std::to_string(x.seq) + "] " + x.text + "\n";
        out->push_back(x);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_ledger_commit
//  in: rs; who; id; session_key; recs
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_ledger_commit(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id,
                                    const std::string & session_key, const std::vector<qml_ss_record_t> & recs)
{
    if (recs.empty())
        return QML_OK;
    int64_t last = 0;
    std::string detail;
    for (const qml_ss_record_t & x : recs)
    {
        last = std::max(last, x.gseq);
        detail += (detail.empty() ? "" : ",") + std::to_string(x.gseq);
    }
    const std::string tenant = who->tenant_id;
    std::lock_guard<std::mutex> lk(rs->mu);
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_LEDGER_PUT);
        bind(p, { &tenant, &id, &session_key });
        sqlite3_bind_int64(p, 4, last);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "ledger");
    }
    log_row(rs, tenant, id, who, "inject", "session " + session_key + ": #" + detail);
    return t.commit() ? QML_OK : io_err(rs, "ledger commit");
}

//------------------------------------------------------------
//Func : qml_ss_ledger_get
//  in: rs; tenant; id; session_key
// out: last record number received (0 = none)
//------------------------------------------------------------
int64_t qml_ss_ledger_get(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & session_key)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    stmt_t p(rs->db, QML_SS_SQL_LEDGER_GET);
    bind(p, { &tenant, &id, &session_key });
    return sqlite3_step(p) == SQLITE_ROW ? sqlite3_column_int64(p, 0) : 0;
}

//------------------------------------------------------------
//Func : qml_ss_forget_session
//  in: rs; tenant; session_key
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_forget_session(qml_ss_store_t * rs, const std::string & tenant, const std::string & session_key)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    stmt_t p(rs->db, QML_SS_SQL_LEDGER_DEL_SESSION);
    bind(p, { &tenant, &session_key });
    return sqlite3_step(p) == SQLITE_DONE ? QML_OK : io_err(rs, "forget session");
}

//------------------------------------------------------------
//Func : qml_ss_session_get
//  in: rs; tenant; id; session (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_ss_session_get(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, std::string * session)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    stmt_t p(rs->db, QML_SS_SQL_SESSION_GET);
    bind(p, { &tenant, &id });
    if (sqlite3_step(p) != SQLITE_ROW)
        return err(QML_E_NOT_FOUND, "no such shared session");
    *session = col(p, 0);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_session_set
//  in: rs; tenant; id; session
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_session_set(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & session)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    stmt_t p(rs->db, QML_SS_SQL_SESSION_SET);
    bind(p, { &session, &tenant, &id });
    return sqlite3_step(p) == SQLITE_DONE ? QML_OK : io_err(rs, "assistant session");
}

//------------------------------------------------------------
//Func : qml_ss_pending
//  in: rs; tenant; id; session_key; out (out); block (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_pending(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & session_key,
                              std::vector<qml_ss_record_t> * out, std::string * block)
{
    out->clear();
    block->clear();
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, tenant, id, &r, &mm);
    if (st != QML_OK)
        return st;
    int64_t after = 0;
    {
        stmt_t p(rs->db, QML_SS_SQL_LEDGER_GET);
        bind(p, { &tenant, &id, &session_key });
        if (sqlite3_step(p) == SQLITE_ROW)
            after = sqlite3_column_int64(p, 0);
    }
    std::vector<qml_ss_record_t> cand;
    {
        const std::string as = QML_SS_ASSISTANT;
        stmt_t p(rs->db, QML_SS_SQL_PENDING);
        bind(p, { &tenant, &id });
        sqlite3_bind_int64(p, 3, after);
        sqlite3_bind_text(p, 4, as.c_str(), -1, SQLITE_TRANSIENT);
        read_records(p, &cand);
        resolve_recs(rs, r, &cand, true);
    }
    size_t used = 0, first = cand.size();
    while (first > 0 && used + n_chars(cand[first - 1].text) <= r.budget)
        used += n_chars(cand[--first].text);
    if (first == cand.size() && !cand.empty())
        first = cand.size() - 1;
    size_t left = r.budget;
    for (size_t k = first; k < cand.size() && left; k++)
    {
        qml_ss_record_t x = cand[k];
        const size_t n = n_chars(x.text);
        if (n > left)
            x.text = cut_chars(x.text, left);
        left -= std::min(n, left);
        *block += "[" + x.from_user + (x.from_agent.empty() ? "" : "/" + x.from_agent) + " \xc2\xb7 " + std::to_string(x.seq) + "] " + x.text + "\n";
        out->push_back(x);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_post_assistant
//  in: rs; tenant; id; text; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_post_assistant(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & text,
                                     qml_ss_record_t * out)
{
    if (text.empty() || text.size() > (64u << 10))
        return err(QML_E_INVALID_ARG, "text: 1 byte .. 64 KiB");
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, tenant, id, &r, &mm);
    if (st != QML_OK)
        return st;
    if (r.kind != QML_SS_GROUP)
        return err(QML_E_INVALID_ARG, "the shared session assistant speaks in group shared sessions");
    qml_ss_record_t rec;
    rec.kind = "message";
    rec.from_user = QML_SS_ASSISTANT;
    rec.text = text;
    rec.ts = now_ms();
    txn_t t(rs->db);
    {
        stmt_t p(rs->db, QML_SS_SQL_GSEQ_GET);
        bind(p, { &tenant, &id });
        if (sqlite3_step(p) != SQLITE_ROW)
            return io_err(rs, "number");
        rec.gseq = sqlite3_column_int64(p, 0);
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_GSEQ_SET);
        sqlite3_bind_int64(p, 1, rec.gseq + 1);
        sqlite3_bind_text(p, 2, tenant.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 3, id.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "number");
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_MAX_SEQ);
        bind(p, { &tenant, &id, &rec.from_user, &rec.from_agent });
        if (sqlite3_step(p) != SQLITE_ROW)
            return io_err(rs, "assistant number");
        rec.seq = sqlite3_column_int64(p, 0) + 1;
    }
    {
        stmt_t p(rs->db, QML_SS_SQL_RECORD_PUT);
        bind(p, { &tenant, &id });
        sqlite3_bind_int64(p, 3, rec.gseq);
        sqlite3_bind_text(p, 4, rec.from_user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 5, "", -1, SQLITE_STATIC);
        sqlite3_bind_int64(p, 6, rec.seq);
        sqlite3_bind_text(p, 7, rec.kind.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 8, rec.text.c_str(), QML_CAST(int, rec.text.size()), SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 9, rec.ts);
        sqlite3_bind_text(p, 10, "", -1, SQLITE_STATIC);
        sqlite3_bind_int64(p, 11, -1);
        if (sqlite3_step(p) != SQLITE_DONE)
            return io_err(rs, "assistant post");
    }
    qml_principal_t as;
    memset(&as, 0, sizeof as);
    snprintf(as.user_id, sizeof as.user_id, "%s", QML_SS_ASSISTANT);
    log_row(rs, tenant, id, &as, "post", "message #" + std::to_string(rec.gseq) + " (" + std::to_string(rec.text.size()) + " B)");
    if (!t.commit())
        return io_err(rs, "assistant post commit");
    *out = rec;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_value_put
//  in: rs; who; id; name; value
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_value_put(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & name,
                              const std::string & value)
{
    if (!name_ok(name, 64) || value.empty() || value.size() > (1u << 20))
        return err(QML_E_INVALID_ARG, "value name ([A-Za-z0-9_.-], at most 64) and JSON text (at most 1 MiB)");
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_POST, &why))
        return qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) ? err(QML_E_DENIED, why.c_str()) : err(QML_E_NOT_FOUND, "no such shared session");
    const std::string u = who->user_id, a = who->agent_id;
    stmt_t p(rs->db, QML_SS_SQL_VALUE_PUT);
    bind(p, { &r.tenant, &r.id, &u, &a, &name, &value });
    sqlite3_bind_int64(p, 7, now_ms());
    return sqlite3_step(p) == SQLITE_DONE ? QML_OK : io_err(rs, "value");
}

//------------------------------------------------------------
//Func : qml_ss_value_get
//  in: rs; who; id; name; value (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_value_get(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & name,
                              std::string * value)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    if (!qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr))
        return err(QML_E_NOT_FOUND, "no such shared session");
    const std::string u = who->user_id, a = who->agent_id;
    stmt_t p(rs->db, QML_SS_SQL_VALUE_GET);
    bind(p, { &r.tenant, &r.id, &u, &a, &name });
    if (sqlite3_step(p) != SQLITE_ROW)
        return err(QML_E_NOT_FOUND, "no such value");
    *value = col(p, 0);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_value_names
//  in: rs; who; id; names (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_ss_value_names(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, std::vector<std::string> * names)
{
    names->clear();
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    if (!qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr))
        return err(QML_E_NOT_FOUND, "no such shared session");
    const std::string u = who->user_id, a = who->agent_id;
    stmt_t p(rs->db, QML_SS_SQL_VALUE_NAMES);
    bind(p, { &r.tenant, &r.id, &u, &a });
    while (sqlite3_step(p) == SQLITE_ROW)
        names->push_back(col(p, 0));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_has_record
//  in: rs; who; id; kind
// out: true when the caller has a record of the kind that is not superseded
//------------------------------------------------------------
bool qml_ss_has_record(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind)
{
    std::lock_guard<std::mutex> lk(rs->mu);
    const std::string t = who->tenant_id, u = who->user_id, a = who->agent_id, k = kind.empty() ? "record" : kind;
    stmt_t p(rs->db, QML_SS_SQL_HAS_RECORD);
    bind(p, { &t, &id, &u, &a, &k });
    return sqlite3_step(p) == SQLITE_ROW && sqlite3_column_int64(p, 0) > 0;
}

//------------------------------------------------------------
//Func : qml_ss_latest_all
//  in: rs; who; id; kind; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_latest_all(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                               std::vector<qml_ss_record_t> * out)
{
    out->clear();
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    if (!qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr))
        return err(QML_E_NOT_FOUND, "no such shared session");
    const std::string k = kind.empty() ? "record" : kind;
    stmt_t p(rs->db, QML_SS_SQL_LATEST_ALL);
    bind(p, { &r.tenant, &r.id, &k });
    std::vector<qml_ss_record_t> all;
    read_records(p, &all);
    const int64_t since = since_ts(r, mm, who);
    for (const qml_ss_record_t & x : all)
        if (x.ts >= since && find_member(mm, x.from_user, x.from_agent))
            out->push_back(x);
    resolve_recs(rs, r, out, true);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ss_log
//  in: rs; who; id; limit; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_log(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, uint32_t limit,
                          std::vector<qml_ss_log_t> * out)
{
    out->clear();
    std::lock_guard<std::mutex> lk(rs->mu);
    qml_ss_info_t r;
    std::vector<qml_ss_member_t> mm;
    qml_status_t st = load(rs, who->tenant_id, id, &r, &mm);
    if (st != QML_OK)
        return st;
    std::string why;
    if (!qml_ss_allowed(r, mm, who, QML_SS_MEMBERS, &why))
        return qml_ss_allowed(r, mm, who, QML_SS_READ, nullptr) ? err(QML_E_DENIED, why.c_str()) : err(QML_E_NOT_FOUND, "no such shared session");
    stmt_t p(rs->db, QML_SS_SQL_LOG_LIST);
    bind(p, { &r.tenant, &r.id });
    sqlite3_bind_int(p, 3, QML_CAST(int, limit ? std::min<uint32_t>(limit, 1000) : 100));
    while (sqlite3_step(p) == SQLITE_ROW)
    {
        qml_ss_log_t g;
        g.id = sqlite3_column_int64(p, 0);
        g.ts = sqlite3_column_int64(p, 1);
        g.actor_user = col(p, 2);
        g.actor_agent = col(p, 3);
        g.action = col(p, 4);
        g.detail = col(p, 5);
        out->push_back(g);
    }
    return QML_OK;
}
