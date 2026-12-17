// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/interop/qml_interop.cpp — JSON and qml-router imports / exports (see qml_interop.h)

#include "engine/interop/qml_interop.h"
#include "engine/interop/qml_interop_sql.h"
#include "common/qml_json.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "common/qml_common.h"

#include <sqlite3.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : turn_t — one owned turn
//------------------------------------------------------------
struct turn_t
{
    uint8_t     role = 0;
    uint8_t     archived = 0;
    std::string text;
};

//------------------------------------------------------------
//Func : role_name
//  in: role — qml_turn_role_t
// out: JSON role name
//------------------------------------------------------------
const char * role_name(uint8_t role)
{
    switch (role)
    {
    case QML_TURN_SYSTEM: return "system";
    case QML_TURN_USER: return "user";
    case QML_TURN_ASSISTANT: return "assistant";
    case QML_TURN_TOOL: return "tool";
    default: return "";
    }
}

//------------------------------------------------------------
//Func : role_of
//  in: name — role name (JSON / template header)
// out: qml_turn_role_t, QML_TURN_NONE when unknown
//------------------------------------------------------------
uint8_t role_of(const std::string & name)
{
    if (name == "system" || name == "developer")
        return QML_TURN_SYSTEM;
    if (name == "user")
        return QML_TURN_USER;
    if (name == "assistant")
        return QML_TURN_ASSISTANT;
    if (name == "tool" || name == "ipython")
        return QML_TURN_TOOL;
    return QML_TURN_NONE;
}

//------------------------------------------------------------
//Func : collect
//qml_engine_export_turns callback
//  in: user — std::vector<turn_t>; t — turn
// out: none
//------------------------------------------------------------
void collect(void * user, const qml_turn_text_t * t)
{
    turn_t x;
    x.role = t->role;
    x.archived = t->archived;
    x.text = t->text;
    (QML_PTR_CAST(std::vector<turn_t> *, user))->push_back(x);
}

//------------------------------------------------------------
//Func : import_owned
//  in: e; who; dest; turns; out_id (out)
// out: qml_engine_import_turns result
//------------------------------------------------------------
qml_status_t import_owned(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                          const std::vector<turn_t> & turns, qml_identity_t * out_id)
{
    std::vector<qml_turn_text_t> v;
    for (const turn_t & t : turns)
        v.push_back({ t.role, t.archived, t.text.c_str() });
    return qml_engine_import_turns(e, who, dest, v.data(), v.size(), out_id);
}
} // namespace

//------------------------------------------------------------
//Func : qml_interop_export_json
//  in: e; who; id; path
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_interop_export_json(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id, const char * path)
{
    std::vector<turn_t> turns;
    qml_status_t r = qml_engine_export_turns(e, who, id, collect, &turns);
    if (r != QML_OK)
        return r;
    char key[QML_SESSION_ID_MAX + 300];
    qml_identity_format(id, key, sizeof key);
    std::string j = "{\"format\":\"qml-turns-1\",\"session\":";
    qml_json_escape(j, key, strlen(key));
    j += ",\"turns\":[";
    for (size_t i = 0; i < turns.size(); i++)
    {
        j += i ? ",\n" : "\n";
        j += "{\"role\":\"" + std::string(role_name(turns[i].role)) + "\",\"text\":";
        qml_json_escape(j, turns[i].text.data(), turns[i].text.size());
        if (turns[i].archived)
            j += ",\"archived\":true";
        j += "}";
    }
    j += "\n]}\n";
    FILE * f = fopen(path, "w");
    if (!f || fwrite(j.data(), 1, j.size(), f) != j.size())
    {
        if (f)
            fclose(f);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "JSON export %s: write failed", path);
    }
    fclose(f);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_interop_import_json
//  in: e; who; dest; path; out_id (out)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_IO, import errors
//------------------------------------------------------------
qml_status_t qml_interop_import_json(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                                     const char * path, qml_identity_t * out_id)
{
    FILE * f = fopen(path, "r");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "JSON import %s: cannot open", path);
    std::string body;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0)
        body.append(buf, n);
    fclose(f);
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body.data(), body.size(), &j, &err) || j.kind != qml_json_t::OBJ)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "JSON import %s: %s", path, err.c_str());
    const qml_json_t * fmt = j.get("format");
    const qml_json_t * arr = j.get("turns");
    if (!fmt || fmt->kind != qml_json_t::STR || fmt->str != "qml-turns-1" || !arr || arr->kind != qml_json_t::ARR)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "JSON import %s: not a qml-turns-1 document", path);
    std::vector<turn_t> turns;
    for (const qml_json_t & t : arr->arr)
    {
        const qml_json_t * ro = t.get("role");
        const qml_json_t * tx = t.get("text");
        const qml_json_t * ar = t.get("archived");
        turn_t x;
        x.role = ro && ro->kind == qml_json_t::STR ? role_of(ro->str) : QML_CAST(uint8_t, QML_TURN_NONE);
        if (x.role == QML_TURN_NONE || !tx || tx->kind != qml_json_t::STR)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_FORMAT), "JSON import %s: turn %zu", path, turns.size());
        x.text = tx->str;
        x.archived = ar && ar->kind == qml_json_t::BOOL && ar->b;
        turns.push_back(x);
    }
    return import_owned(e, who, dest, turns, out_id);
}

namespace
{
//------------------------------------------------------------
//Func : push_turn
//qml_interop_split_turns callback into a turn list (archived flag from the list's current setting)
//  in: user — std::pair<std::vector<turn_t> *, uint8_t>; role; s, n
// out: none
//------------------------------------------------------------
void push_turn(void * user, uint8_t role, const char * s, size_t n)
{
    using sink_t = std::pair<std::vector<turn_t> *, uint8_t>;   // an alias: the cast takes a type without a comma
    auto * p = QML_CAST(sink_t *, user);
    turn_t x;
    x.role = role;
    x.archived = p->second;
    x.text.assign(s, n);
    p->first->push_back(x);
}

//------------------------------------------------------------
//Func : router_tokens
//  in: db; sql — query returning token ids in order; sid — router session id; out — tokens
// out: none
//------------------------------------------------------------
void router_tokens(sqlite3 * db, const char * sql, const std::string & sid, std::vector<int32_t> & out)
{
    sqlite3_stmt * p = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &p, nullptr) != SQLITE_OK)
        return;
    sqlite3_bind_text(p, 1, sid.c_str(), -1, SQLITE_TRANSIENT);
    while (sqlite3_step(p) == SQLITE_ROW)
        out.push_back(sqlite3_column_int(p, 0));
    sqlite3_finalize(p);
}
} // namespace

//------------------------------------------------------------
//Func : qml_interop_import_router_db
//  in: e; who; src_db_path; tenant_id; out_n (out); out_skipped (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_interop_import_router_db(qml_engine_t * e, const qml_principal_t * who, const char * src_db_path,
                                          const char * tenant_id, uint32_t * out_n, uint32_t * out_skipped)
{
    *out_n = 0;
    *out_skipped = 0;
    if (who->role != QML_PRINCIPAL_SERVICE && who->role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_DENIED), "router import: service / root only");
    sqlite3 * db = nullptr;
    if (sqlite3_open_v2(src_db_path, &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK)
    {
        sqlite3_close(db);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "router store %s: cannot open", src_db_path);
    }
    std::vector<std::pair<std::string, std::string>> sessions;   // router session id, user id
    sqlite3_stmt * p = nullptr;
    if (sqlite3_prepare_v2(db, QML_IOP_SQL_ROUTER_SESSIONS, -1, &p, nullptr) == SQLITE_OK)
        while (sqlite3_step(p) == SQLITE_ROW)
            sessions.push_back({ QML_PTR_CAST(const char *, sqlite3_column_text(p, 0)), QML_PTR_CAST(const char *, sqlite3_column_text(p, 1)) });
    sqlite3_finalize(p);
    qml_status_t r = QML_OK;
    for (const auto & ss : sessions)
    {
        std::vector<int32_t> live, arch;
        router_tokens(db, QML_IOP_SQL_ROUTER_ARCHIVE, ss.first, arch);
        router_tokens(db, QML_IOP_SQL_ROUTER_LOG, ss.first, live);
        std::vector<turn_t> turns;
        for (int part = 0; part < 2; part++)
        {
            const std::vector<int32_t> & toks = part ? live : arch;
            if (toks.empty())
                continue;
            char * text = nullptr;
            if (qml_engine_token_text(e, toks.data(), toks.size(), 1, &text) != QML_OK)
                continue;
            std::pair<std::vector<turn_t> *, uint8_t> ctx(&turns, QML_CAST(uint8_t, part ? 0 : 1));
            qml_chat_split_turns(text, push_turn, &ctx);
            free(text);
        }
        qml_identity_t dest;
        const size_t sep = ss.first.rfind("::");
        const std::string sid = sep == std::string::npos ? ss.first : ss.first.substr(sep + 2);
        if (turns.empty() || qml_identity_set(&dest, tenant_id, ss.second.c_str(), "", sid.c_str()) != QML_OK)
        {
            (*out_skipped)++;
            continue;
        }
        r = import_owned(e, who, &dest, turns, nullptr);
        if (r == QML_OK)
            (*out_n)++;
        else
        {
            qml_log(QML_LOG_WARN, "interop", "router session %s: %s", ss.first.c_str(), qml_last_error_detail());
            (*out_skipped)++;
            r = QML_OK;
        }
    }
    sqlite3_close(db);
    return r;
}

//------------------------------------------------------------
//Func : qml_interop_router_read
//  in: db_path; session_id; out (out), n (out); locked (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_interop_router_read(const char * db_path, const char * session_id, int32_t ** out, size_t * n, int * locked)
{
    *out = nullptr;
    *n = 0;
    *locked = 0;
    sqlite3 * db = nullptr;
    if (sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK)
    {
        sqlite3_close(db);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "router store %s: cannot open", db_path);
    }
    sqlite3_busy_timeout(db, 5000);
    std::vector<int32_t> ids;
    router_tokens(db, QML_IOP_SQL_ROUTER_LOG, session_id, ids);
    sqlite3_stmt * p = nullptr;
    if (sqlite3_prepare_v2(db, QML_IOP_SQL_ROUTER_ROW, -1, &p, nullptr) == SQLITE_OK)
    {
        sqlite3_bind_text(p, 1, session_id, -1, SQLITE_TRANSIENT);
        if (sqlite3_step(p) == SQLITE_ROW)
        {
            const char * st = QML_PTR_CAST(const char *, sqlite3_column_text(p, 0));
            const int pid = sqlite3_column_int(p, 1);
            // held by another process that still runs (a dead owner's lock is stale, as qml-router treats it)
            *locked = st && !strcmp(st, "LOCKED") && pid > 0 && pid != getpid() && (kill(pid, 0) == 0 || errno == EPERM);
        }
    }
    sqlite3_finalize(p);
    sqlite3_close(db);
    *out = QML_PTR_CAST(int32_t *, malloc(sizeof(int32_t) * std::max<size_t>(ids.size(), 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!ids.empty())
        memcpy(*out, ids.data(), sizeof(int32_t) * ids.size());
    *n = ids.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_interop_router_write
//  in: db_path; session_id; user_id; from; ids, n
// out: QML_OK, QML_ERR_IO, QML_ERR_BUSY
//------------------------------------------------------------
qml_status_t qml_interop_router_write(const char * db_path, const char * session_id, const char * user_id, uint32_t from,
                                      const int32_t * ids, size_t n)
{
    sqlite3 * db = nullptr;
    if (sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READWRITE, nullptr) != SQLITE_OK)
    {
        sqlite3_close(db);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "router store %s: cannot open for writing", db_path);
    }
    sqlite3_busy_timeout(db, 5000);
    auto exec = [&](const char * sql, const std::function<void(sqlite3_stmt *)> & bind) {
        sqlite3_stmt * p = nullptr;
        if (sqlite3_prepare_v2(db, sql, -1, &p, nullptr) != SQLITE_OK)
            return SQLITE_ERROR;
        bind(p);
        const int rc = sqlite3_step(p);
        sqlite3_finalize(p);
        return rc == SQLITE_DONE || rc == SQLITE_ROW ? SQLITE_OK : rc;
    };
    int rc = sqlite3_exec(db, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr);
    if (rc == SQLITE_OK)
        rc = exec(QML_IOP_SQL_ROUTER_ROW_ENSURE, [&](sqlite3_stmt * p) {
            sqlite3_bind_text(p, 1, session_id, -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(p, 2, user_id, -1, SQLITE_TRANSIENT);
        });
    if (rc == SQLITE_OK)
        rc = exec(QML_IOP_SQL_ROUTER_TRUNCATE, [&](sqlite3_stmt * p) {
            sqlite3_bind_text(p, 1, session_id, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(p, 2, from);
        });
    for (size_t k = 0; rc == SQLITE_OK && k < n; k++)
        rc = exec(QML_IOP_SQL_ROUTER_TOKEN_PUT, [&](sqlite3_stmt * p) {
            sqlite3_bind_text(p, 1, session_id, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(p, 2, QML_CAST(int64_t, from) + QML_CAST(int64_t, k));
            sqlite3_bind_int(p, 3, ids[k]);
        });
    const int64_t total = QML_CAST(int64_t, from) + QML_CAST(int64_t, n);
    if (rc == SQLITE_OK)
        rc = exec(QML_IOP_SQL_ROUTER_ROW_UPDATE, [&](sqlite3_stmt * p) {
            sqlite3_bind_int64(p, 1, total);
            sqlite3_bind_int64(p, 2, total - 1);
            sqlite3_bind_int(p, 3, n ? ids[n - 1] : -1);
            sqlite3_bind_text(p, 4, session_id, -1, SQLITE_TRANSIENT);
        });
    const int rc_end = sqlite3_exec(db, rc == SQLITE_OK ? "COMMIT;" : "ROLLBACK;", nullptr, nullptr, nullptr);
    const std::string why = sqlite3_errmsg(db);
    sqlite3_close(db);
    if (rc == SQLITE_BUSY || rc == SQLITE_LOCKED)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_BUSY), "router store %s: busy", db_path);
    if (rc != SQLITE_OK || rc_end != SQLITE_OK)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_IO), "router store %s: %s", db_path, why.c_str());
    return QML_OK;
}
