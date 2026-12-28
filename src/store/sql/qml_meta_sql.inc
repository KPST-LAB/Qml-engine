// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// store/sql/qml_meta_sql.inc — the meta operations shared by the SQL backends (SQLite: store/sqlite, PostgreSQL:
// store/postgres). Included inside an anonymous namespace of a backend translation unit after:
//   - its statements (QML_SQL_* of the same names and meaning, its dialect's text),
//   - its driver: db_stmt, stmt_t (cached or one-shot statement, converts to db_stmt *), bind_i64 / bind_text /
//     bind_blob / bind_null (1-based), step (DB_ROW / DB_DONE / DB_ERR), col_i64 / col_int / col_double / col_text /
//     col_blob / col_bytes (0-based), reset (the next execution, bindings kept), changes (rows of the last statement),
//     last_id (identity of the last insert), db_err, insert_token_rows (a turn's token rows: one statement per row
//     in SQLite, one statement for all in PostgreSQL).
// What differs per backend stays there: open / close / migrate, transactions, the control-plane wait, full-text
// search (FTS5 vs tsvector).

//------------------------------------------------------------
//Func : now_ms
// out: unix time in milliseconds
//------------------------------------------------------------
int64_t now_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : now_us
// out: unix time in microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : i64
//  in: v — unsigned 64-bit hash
// out: the signed reinterpretation stored in INTEGER columns
//------------------------------------------------------------
inline int64_t i64(uint64_t v)
{
    int64_t r;
    memcpy(&r, &v, 8);
    return r;
}

//------------------------------------------------------------
//Func : u64
//  in: v — INTEGER column value
// out: unsigned 64-bit hash
//------------------------------------------------------------
inline uint64_t u64(int64_t v)
{
    uint64_t r;
    memcpy(&r, &v, 8);
    return r;
}

//------------------------------------------------------------
//Func : col_copy
//  in: p — statement; c — column; dst, size — destination
// out: none (NUL-terminated copy)
//------------------------------------------------------------
void col_copy(db_stmt * p, int c, char * dst, size_t size)
{
    const char * t = col_text(p, c);
    snprintf(dst, size, "%s", t ? t : "");
}

//------------------------------------------------------------
//Func : step_done
//runs a statement that returns no rows
//  in: m — backend; p — statement; what — label
// out: QML_OK, QML_ERR_IO / QML_ERR_BUSY
//------------------------------------------------------------
qml_status_t step_done(qml_meta_backend_t * m, db_stmt * p, const char * what)
{
    if (!p)
        return QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO);
    int rc = step(p);
    if (rc != DB_DONE && rc != DB_ROW)
        return db_err(m, what);
    return QML_OK;
}

qml_status_t session_chain_fields(qml_meta_backend_t * m, uint64_t owner_hash);

//------------------------------------------------------------
//Func : mo_savepoint
//one write of a group commit inside the open transaction
//  in: m — backend; action — 0 open, 1 release (keep), 2 roll back to it and release
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_savepoint(qml_meta_backend_t * m, int action)
{
    if (action < 0 || action > 2)
        return QML_ERR_INVALID_ARG;
    qml_status_t r;
    {
        stmt_t p(m, action == 0 ? QML_SQL_SAVEPOINT : action == 1 ? QML_SQL_SAVEPOINT_RELEASE : QML_SQL_SAVEPOINT_ROLLBACK);
        r = step_done(m, p, "savepoint");
    }
    if (r == QML_OK && action == 2)
    {
        stmt_t p(m, QML_SQL_SAVEPOINT_RELEASE);
        r = step_done(m, p, "savepoint");
    }
    return r;
}

//------------------------------------------------------------
//Func : mo_fence
//lock epoch fencing: the session row still carries this lock epoch and is held
//  in: m — backend; owner_hash — session; epoch — caller's epoch
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_fence(qml_meta_backend_t * m, uint64_t owner_hash, int64_t epoch)
{
    stmt_t p(m, QML_SQL_SESSION_FENCE);
    bind_i64(p, 1, i64(owner_hash));
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "session %016llx not found",
                             QML_CAST(unsigned long long, owner_hash));
    int64_t e = col_i64(p, 0);
    int ls = col_int(p, 1);
    if (e != epoch || ls != QML_LOCK_HELD)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_BUSY), "fenced: epoch %lld, lock epoch %lld (state %d)",
                             QML_CAST(long long, epoch), QML_CAST(long long, e), ls);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_session_alloc
//next session number of (tenant, user, agent) from the counter (never reused)
//and the session row
//  in: m — backend; tenant_id, user_id, agent_id — owner
//  in: out (out) — identity with the new session number
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_alloc(qml_meta_backend_t * m, const char * tenant_id, const char * user_id, const char * agent_id,
                              qml_identity_t * out)
{
    stmt_t p(m, QML_SQL_COUNTER_GET);
    bind_text(p, 1, tenant_id);
    bind_text(p, 2, user_id);
    bind_text(p, 3, agent_id ? agent_id : "");
    int64_t seq = step(p) == DB_ROW ? col_i64(p, 0) : 1;
    stmt_t u(m, QML_SQL_COUNTER_PUT);
    bind_text(u, 1, tenant_id);
    bind_text(u, 2, user_id);
    bind_text(u, 3, agent_id ? agent_id : "");
    bind_i64(u, 4, seq + 1);
    qml_status_t r = step_done(m, u, "session counter");
    if (r != QML_OK)
        return r;
    char sid[32];
    snprintf(sid, sizeof sid, "%lld", QML_CAST(long long, seq));
    r = qml_identity_set(out, tenant_id, user_id, agent_id ? agent_id : "", sid);
    if (r != QML_OK)
        return r;
    int64_t now = now_ms() / 1000;
    stmt_t i(m, QML_SQL_SESSION_INSERT);
    bind_i64(i, 1, i64(out->hash));
    bind_text(i, 2, out->tenant_id);
    bind_text(i, 3, out->user_id);
    bind_text(i, 4, out->agent_id);
    bind_text(i, 5, out->session_id);
    bind_i64(i, 6, now);
    bind_i64(i, 7, now);
    return step_done(m, i, "session insert");
}

//------------------------------------------------------------
//Func : session_row
//a session row read with QML_SQL_SESSION_COLS starting at column c0
//  in: p — statement on the row; c0 — first column; out (out) — row (id.hash is the caller's)
// out: none
//------------------------------------------------------------
void session_row(db_stmt * p, int c0, qml_session_meta_t * out)
{
    col_copy(p, c0 + 0, out->id.tenant_id, sizeof out->id.tenant_id);
    col_copy(p, c0 + 1, out->id.user_id, sizeof out->id.user_id);
    col_copy(p, c0 + 2, out->id.agent_id, sizeof out->id.agent_id);
    col_copy(p, c0 + 3, out->id.session_id, sizeof out->id.session_id);
    out->n_tokens = col_i64(p, c0 + 4);
    out->version = col_i64(p, c0 + 5);
    out->last_pos = col_int(p, c0 + 6);
    out->last_token = col_int(p, c0 + 7);
    out->seq_id = col_int(p, c0 + 8);
    out->kv_tokens = QML_CAST(uint32_t, col_i64(p, c0 + 9));
    out->kv_bytes = col_i64(p, c0 + 10);
    out->n_segments = QML_CAST(uint32_t, col_i64(p, c0 + 11));
    out->last_seg_id = QML_CAST(uint32_t, col_i64(p, c0 + 12));
    out->engine = QML_CAST(uint16_t, col_int(p, c0 + 13));
    out->state = QML_CAST(uint8_t, col_int(p, c0 + 14));
    out->owner_node = u64(col_i64(p, c0 + 15));
    out->owner_pid = col_int(p, c0 + 16);
    out->lock_state = QML_CAST(uint8_t, col_int(p, c0 + 17));
    out->lock_epoch = col_i64(p, c0 + 18);
    out->lease_until_ms = col_i64(p, c0 + 19);
    out->share_scope = QML_CAST(uint8_t, col_int(p, c0 + 20));
    out->encrypted = QML_CAST(uint8_t, col_int(p, c0 + 21));
    col_copy(p, c0 + 22, out->template_id, sizeof out->template_id);
    out->created_at = col_i64(p, c0 + 23);
    out->updated_at = col_i64(p, c0 + 24);
    out->chat_fixed_day = col_int(p, c0 + 25);
    out->chat_last_day = col_int(p, c0 + 26);
    memset(out->vocab_fp, 0, sizeof out->vocab_fp);           // NULL (not set yet) or 32 bytes
    if (col_bytes(p, c0 + 27) == QML_CAST(int, sizeof out->vocab_fp))
        memcpy(out->vocab_fp, col_blob(p, c0 + 27), sizeof out->vocab_fp);
    col_copy(p, c0 + 28, out->title, sizeof out->title);      // LEFT JOIN qml_session_title: NULL = ""
}

//------------------------------------------------------------
//Func : mo_session_get
//  in: m — backend; id — session; out (out) — row
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_session_get(qml_meta_backend_t * m, const qml_identity_t * id, qml_session_meta_t * out)
{
    stmt_t p(m, QML_SQL_SESSION_GET);
    bind_i64(p, 1, i64(id->hash));
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "session %016llx not found",
                             QML_CAST(unsigned long long, id->hash));
    memset(out, 0, sizeof *out);
    out->id = *id;
    session_row(p, 0, out);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_session_title
//  in: m — backend; owner_hash; title; first_only — keep an existing title
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_title(qml_meta_backend_t * m, uint64_t owner_hash, const char * title, int first_only)
{
    stmt_t p(m, first_only ? QML_SQL_SESSION_TITLE_FIRST : QML_SQL_SESSION_TITLE_SET);
    bind_i64(p, 1, i64(owner_hash));
    bind_text(p, 2, title ? title : "");
    bind_i64(p, 3, time(nullptr));
    return step_done(m, p, "session title");
}

//------------------------------------------------------------
//Func : mo_rig_row
//  in: m — backend; mem_id; owner_hash (out), turn_no (out), created_us (out), text (out) — malloc'd
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_rig_row(qml_meta_backend_t * m, int64_t mem_id, uint64_t * owner_hash, int64_t * turn_no, int64_t * created_us,
                           char ** text)
{
    *text = nullptr;
    stmt_t p(m, QML_SQL_MEMORY_ROW);
    bind_i64(p, 1, mem_id);
    if (step(p) != DB_ROW)
        return QML_ERR_NOT_FOUND;
    *owner_hash = u64(col_i64(p, 0));
    *turn_no = col_i64(p, 1);
    *created_us = col_i64(p, 2);
    const char * t = col_text(p, 3);
    const size_t n = QML_CAST(size_t, col_bytes(p, 3));
    if (!(*text = QML_PTR_CAST(char *, malloc(n + 1))))
        return QML_ERR_NO_MEMORY;
    memcpy(*text, t ? t : "", n);
    (*text)[n] = 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_tenant_usage
//  in: m — backend; tenant_id; sessions (out), bytes (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_tenant_usage(qml_meta_backend_t * m, const char * tenant_id, uint64_t * sessions, uint64_t * bytes)
{
    stmt_t p(m, QML_SQL_TENANT_USAGE);
    bind_text(p, 1, tenant_id);
    if (step(p) != DB_ROW)
        return db_err(m, "tenant usage");
    *sessions = QML_CAST(uint64_t, col_i64(p, 0));
    *bytes = QML_CAST(uint64_t, col_i64(p, 1));
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_tenant_doc_get
//  in: m — backend; tenant_id, kind; out (out) — malloc'd NUL-terminated body
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_tenant_doc_get(qml_meta_backend_t * m, const char * tenant_id, const char * kind, char ** out)
{
    *out = nullptr;
    stmt_t p(m, QML_SQL_TENANT_DOC_GET);
    bind_text(p, 1, tenant_id);
    bind_text(p, 2, kind);
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "tenant document %s/%s not found", tenant_id, kind);
    const char * t = col_text(p, 0);
    const size_t n = QML_CAST(size_t, col_bytes(p, 0));
    if (!(*out = QML_PTR_CAST(char *, malloc(n + 1))))
        return QML_ERR_NO_MEMORY;
    memcpy(*out, t ? t : "", n);
    (*out)[n] = 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_tenant_doc_put
//  in: m — backend; tenant_id, kind; body — NULL / "" = remove
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_tenant_doc_put(qml_meta_backend_t * m, const char * tenant_id, const char * kind, const char * body)
{
    const bool del = !body || !*body;
    stmt_t p(m, del ? QML_SQL_TENANT_DOC_DEL : QML_SQL_TENANT_DOC_PUT);
    bind_text(p, 1, tenant_id);
    bind_text(p, 2, kind);
    if (!del)
    {
        bind_text(p, 3, body);
        bind_i64(p, 4, time(nullptr));
    }
    return step_done(m, p, "tenant document");
}

//------------------------------------------------------------
//Func : mo_session_list
//  in: m — backend; tenant_id, user_id; before_updated — 0 = no bound; limit; out (out), n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_list(qml_meta_backend_t * m, const char * tenant_id, const char * user_id, int64_t before_updated,
                             uint32_t limit, qml_session_meta_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    std::vector<qml_session_meta_t> v;
    stmt_t p(m, QML_SQL_SESSION_LIST);
    bind_text(p, 1, tenant_id);
    bind_text(p, 2, user_id);
    bind_i64(p, 3, before_updated > 0 ? before_updated : INT64_MAX);
    bind_i64(p, 4, QML_CAST(int, limit ? limit : 50));
    int rc;
    while ((rc = step(p)) == DB_ROW)
    {
        qml_session_meta_t x;
        memset(&x, 0, sizeof x);
        session_row(p, 1, &x);
        x.id.hash = u64(col_i64(p, 0));
        v.push_back(x);
    }
    if (rc != DB_DONE)
        return db_err(m, "session list");
    if (v.empty())
        return QML_OK;
    *out = QML_PTR_CAST(qml_session_meta_t *, malloc(v.size() * sizeof(qml_session_meta_t)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    memcpy(*out, v.data(), v.size() * sizeof(qml_session_meta_t));
    *n = v.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_session_put
//upserts the row; lock columns are owned by session_lock / unlock and kept
//  in: m — backend; meta — row
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_put(qml_meta_backend_t * m, const qml_session_meta_t * meta)
{
    stmt_t p(m, QML_SQL_SESSION_PUT);
    if (!p)
        return QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO);
    int k = 1;
    bind_i64(p, k++, i64(meta->id.hash));
    bind_text(p, k++, meta->id.tenant_id);
    bind_text(p, k++, meta->id.user_id);
    bind_text(p, k++, meta->id.agent_id);
    bind_text(p, k++, meta->id.session_id);
    bind_i64(p, k++, meta->n_tokens);
    bind_i64(p, k++, meta->version);
    bind_i64(p, k++, meta->last_pos);
    bind_i64(p, k++, meta->last_token);
    bind_i64(p, k++, meta->seq_id);
    bind_i64(p, k++, meta->kv_tokens);
    bind_i64(p, k++, meta->kv_bytes);
    bind_i64(p, k++, meta->n_segments);
    bind_i64(p, k++, meta->last_seg_id);
    bind_i64(p, k++, meta->engine);
    bind_i64(p, k++, meta->state);
    bind_i64(p, k++, meta->share_scope);
    bind_i64(p, k++, meta->encrypted);
    bind_text(p, k++, meta->template_id);
    bind_i64(p, k++, meta->created_at ? meta->created_at : now_ms() / 1000);
    bind_i64(p, k++, now_ms() / 1000);
    return step_done(m, p, "session put");
}

//------------------------------------------------------------
//Func : del_owner
//one statement of a session delete
//  in: m — backend; sql — statement with ?1 = owner_hash (also the error label); owner_hash — signed key
// out: QML_OK, QML_ERR_IO / QML_ERR_BUSY
//------------------------------------------------------------
qml_status_t del_owner(qml_meta_backend_t * m, const char * sql, int64_t owner_hash)
{
    stmt_t p(m, sql);
    bind_i64(p, 1, owner_hash);
    return step_done(m, p, sql);
}

//------------------------------------------------------------
//Func : mo_session_del
//removes the session's rows from every table (payloads go through sweep), its questions by SQL too: their text is conversation
//  in: m — backend; id — session
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_del(qml_meta_backend_t * m, const qml_identity_t * id)
{
    const int64_t oh = i64(id->hash);
    qml_status_t r;
    if ((r = del_owner(m, QML_SQL_SESSION_DEL_TOKEN_LOG, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_TOKEN_ARCHIVE, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_ARCHIVE_VEC, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_SEGMENTS, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_KEY, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_MEMORY_FTS, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_MEMORY, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_RIG_SEGMENT, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_IMAGE, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_CONV_DELETE, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_TOKEN_BLOCK, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_TITLE, oh)) != QML_OK ||
        (r = del_owner(m, QML_SQL_SESSION_DEL_ROW, oh)) != QML_OK)
        return r;
    char tag[24];
    snprintf(tag, sizeof tag, QML_SQL_ARCHIVE_TAG_FMT, QML_CAST(unsigned long long, id->hash));
    stmt_t f(m, QML_SQL_SESSION_DEL_ARCHIVE_FTS);
    bind_text(f, 1, tag);
    if ((r = step_done(m, f, "archive fts delete")) != QML_OK)
        return r;
    stmt_t p(m, QML_SQL_SESSION_DEL_REQUEST);
    bind_text(p, 1, id->tenant_id);
    bind_text(p, 2, id->user_id);
    bind_text(p, 3, id->session_id);
    return step_done(m, p, "request rows of a session");
}

//------------------------------------------------------------
//Func : pid_alive
//  in: pid — process on this node
// out: true when the process exists
//------------------------------------------------------------
bool pid_alive(int32_t pid)
{
    if (pid <= 0)
        return false;
    return kill(pid, 0) == 0 || errno == EPERM;
}

//------------------------------------------------------------
//Func : mo_session_lock
//takes the lock when free, already ours (lease refreshed, epoch kept), held by
//a dead pid on this node, or past its lease; a new owner increments the epoch
//  in: m — backend; id — session; node_id, pid — owner; lease_ms — lease
//  in: out_epoch (out) — epoch of this ownership
// out: QML_OK, QML_ERR_BUSY, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_session_lock(qml_meta_backend_t * m, const qml_identity_t * id, uint64_t node_id, int32_t pid,
                             int32_t lease_ms, int64_t * out_epoch)
{
    stmt_t p(m, QML_SQL_SESSION_LOCK_GET);
    bind_i64(p, 1, i64(id->hash));
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "session %016llx not found",
                             QML_CAST(unsigned long long, id->hash));
    int ls = col_int(p, 0);
    uint64_t on = u64(col_i64(p, 1));
    int32_t op = col_int(p, 2);
    int64_t lease = col_i64(p, 3), epoch = col_i64(p, 4);
    int64_t now = now_ms();
    bool mine = ls == QML_LOCK_HELD && on == node_id && op == pid;
    bool take = ls != QML_LOCK_HELD || mine || (on == node_id && !pid_alive(op)) || now > lease;
    if (!take)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_BUSY), "session %016llx held by node %016llx pid %d",
                             QML_CAST(unsigned long long, id->hash), QML_CAST(unsigned long long, on), op);
    int64_t ne = mine ? epoch : epoch + 1;
    stmt_t u(m, QML_SQL_SESSION_LOCK_SET);
    bind_i64(u, 1, i64(node_id));
    bind_i64(u, 2, pid);
    bind_i64(u, 3, now + lease_ms);
    bind_i64(u, 4, ne);
    bind_i64(u, 5, i64(id->hash));
    qml_status_t r = step_done(m, u, "session lock");
    if (r == QML_OK)
        *out_epoch = ne;
    return r;
}

//------------------------------------------------------------
//Func : mo_session_renew
//  in: m — backend; id — session; epoch — owner's epoch; lease_ms — new lease
// out: QML_OK, QML_ERR_BUSY (fenced)
//------------------------------------------------------------
qml_status_t mo_session_renew(qml_meta_backend_t * m, const qml_identity_t * id, int64_t epoch, int32_t lease_ms)
{
    stmt_t u(m, QML_SQL_SESSION_RENEW);
    bind_i64(u, 1, now_ms() + lease_ms);
    bind_i64(u, 2, i64(id->hash));
    bind_i64(u, 3, epoch);
    qml_status_t r = step_done(m, u, "session renew");
    if (r == QML_OK && changes(m) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_BUSY), "renew: fenced");
    return r;
}

//------------------------------------------------------------
//Func : mo_session_set_vocab
//the tokenizer fingerprint of a session's token log (narrow update)
//  in: m — backend; id — session; vocab_fp — 32 bytes
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_set_vocab(qml_meta_backend_t * m, const qml_identity_t * id, const uint8_t vocab_fp[32])
{
    stmt_t u(m, QML_SQL_SESSION_SET_VOCAB);
    bind_blob(u, 1, vocab_fp, 32);
    bind_i64(u, 2, i64(id->hash));
    qml_status_t r = step_done(m, u, "session set_vocab");
    if (r == QML_OK && changes(m) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "set_vocab: no session %016llx",
                             QML_CAST(unsigned long long, id->hash));
    return r;
}

//------------------------------------------------------------
//Func : mo_session_set_date
//date policy C state of a session (narrow update: version and chain fields untouched)
//  in: m — backend; id — session; fixed_day, last_day — days since 1970-01-01
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_set_date(qml_meta_backend_t * m, const qml_identity_t * id, int32_t fixed_day, int32_t last_day)
{
    stmt_t u(m, QML_SQL_SESSION_SET_DATE);
    bind_i64(u, 1, fixed_day);
    bind_i64(u, 2, last_day);
    bind_i64(u, 3, i64(id->hash));
    qml_status_t r = step_done(m, u, "session set_date");
    if (r == QML_OK && changes(m) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "set_date: no session %016llx",
                             QML_CAST(unsigned long long, id->hash));
    return r;
}

//------------------------------------------------------------
//Func : mo_session_unlock
//  in: m — backend; id — session; epoch — owner's epoch
// out: QML_OK, QML_ERR_BUSY (not the current owner)
//------------------------------------------------------------
qml_status_t mo_session_unlock(qml_meta_backend_t * m, const qml_identity_t * id, int64_t epoch)
{
    stmt_t u(m, QML_SQL_SESSION_UNLOCK);
    bind_i64(u, 1, i64(id->hash));
    bind_i64(u, 2, epoch);
    qml_status_t r = step_done(m, u, "session unlock");
    if (r == QML_OK && changes(m) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_BUSY), "unlock: not the owner");
    return r;
}

//------------------------------------------------------------
//Func : mo_log_append
//appends rows that continue the log (no gap, no overlap), updates the session row, drops the
//session's prefix-caching hash
//  in: m — backend; id — session; recs, n — rows
// out: QML_OK, QML_ERR_INVALID_ARG (position gap), QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_log_append(qml_meta_backend_t * m, const qml_identity_t * id, const qml_token_rec_t * recs, size_t n)
{
    if (!n)
        return QML_OK;
    stmt_t p(m, QML_SQL_LOG_NEXT_POS);
    bind_i64(p, 1, i64(id->hash));
    int64_t next = step(p) == DB_ROW ? col_i64(p, 0) : 0;
    for (size_t i = 0; i < n; i++)
        if (recs[i].pos != next + QML_CAST(int64_t, i))
            return qml_error_set(QML_ERR_INVALID_ARG, "log append: pos %d, expected %lld", recs[i].pos, QML_CAST(long long, QML_CAST(size_t, next) + i));
    if (insert_token_rows(m, 0, i64(id->hash), 0, recs, n, 0) != QML_OK)
        return db_err(m, "log insert");
    // the session holds more than the messages its prefix-caching hash stood for: the hash goes
    // (conv_put after the turn's commit sets the new one)
    stmt_t c(m, QML_SQL_CONV_DELETE);
    bind_i64(c, 1, i64(id->hash));
    qml_status_t r = step_done(m, c, "conv clear");
    if (r != QML_OK)
        return r;
    stmt_t u(m, QML_SQL_SESSION_SET_TOKENS);
    bind_i64(u, 1, next + QML_CAST(int64_t, n));
    bind_i64(u, 2, recs[n - 1].pos);
    bind_i64(u, 3, recs[n - 1].token_id);
    bind_i64(u, 4, now_ms() / 1000);
    bind_i64(u, 5, i64(id->hash));
    return step_done(m, u, "session tokens");
}

//------------------------------------------------------------
//Func : mo_log_read
//  in: m — backend; id — session; out (out), out_n (out) — rows in position order (malloc'd)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_log_read(qml_meta_backend_t * m, const qml_identity_t * id, qml_token_rec_t ** out, size_t * out_n)
{
    stmt_t p(m, QML_SQL_LOG_READ);
    bind_i64(p, 1, i64(id->hash));
    std::vector<qml_token_rec_t> v;
    while (step(p) == DB_ROW)
    {
        qml_token_rec_t r;
        memset(&r, 0, sizeof r);
        r.pos = col_int(p, 0);
        r.token_id = col_int(p, 1);
        r.turn_no = col_i64(p, 2);
        r.role = QML_CAST(uint8_t, col_int(p, 3));
        r.flags = QML_CAST(uint8_t, col_int(p, 4));
        v.push_back(r);
    }
    *out_n = v.size();
    *out = QML_PTR_CAST(qml_token_rec_t *, malloc(sizeof(qml_token_rec_t) * (v.size() ? v.size() : 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!v.empty())
        memcpy(*out, v.data(), sizeof(qml_token_rec_t) * v.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : trim_step
//one statement of the TAWT renumbering; every statement gets the same four parameters and uses those it names
//  in: m — backend; sql — statement (also the error label); oh — owner_hash (?1); pfx — prefix end (?2)
//  in: keep_from_pos — first kept position (?3); d — rows removed (?4)
// out: QML_OK, QML_ERR_IO / QML_ERR_BUSY
//------------------------------------------------------------
qml_status_t trim_step(qml_meta_backend_t * m, const char * sql, int64_t oh, int32_t pfx, int32_t keep_from_pos, int64_t d)
{
    stmt_t s(m, sql);
    bind_i64(s, 1, oh);
    bind_i64(s, 2, pfx);
    bind_i64(s, 3, keep_from_pos);
    bind_i64(s, 4, d);
    return step_done(m, s, sql);
}

//------------------------------------------------------------
//Func : mo_log_trim_to_archive
//TAWT: the rows between the system prefix and keep_from_pos move to the
//archive (and the archived turn text to the full-text index); later rows are
//renumbered down so the live log stays contiguous; segments from the prefix
//end become STALE
//  in: m — backend; id — session; keep_from_pos — first kept position after the prefix
//  in: turn_text_utf8 — text of the archived turns for search (NULL = not indexed)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_log_trim_to_archive(qml_meta_backend_t * m, const qml_identity_t * id, int32_t keep_from_pos,
                                    const char * turn_text_utf8)
{
    const int64_t oh = i64(id->hash);
    stmt_t p(m, QML_SQL_LOG_PREFIX_END);
    bind_i64(p, 1, keep_from_pos);
    bind_i64(p, 2, oh);
    int32_t pfx = step(p) == DB_ROW ? col_int(p, 0) : keep_from_pos;
    if (keep_from_pos <= pfx)
        return QML_OK;                                       // nothing between the prefix and the kept range
    stmt_t a(m, QML_SQL_ARCHIVE_NEXT_SEQ);
    bind_i64(a, 1, oh);
    int64_t arch0 = step(a) == DB_ROW ? col_i64(a, 0) : 0;
    stmt_t mv(m, QML_SQL_ARCHIVE_MOVE);
    bind_i64(mv, 1, arch0);
    bind_i64(mv, 2, pfx);
    bind_i64(mv, 3, now_ms() / 1000);
    bind_i64(mv, 4, oh);
    bind_i64(mv, 5, pfx);
    bind_i64(mv, 6, keep_from_pos);
    qml_status_t r = step_done(m, mv, "archive insert");
    if (r != QML_OK)
        return r;
    int64_t moved = changes(m);
    if (turn_text_utf8 && *turn_text_utf8)
    {
        stmt_t t(m, QML_SQL_ARCHIVE_TURN_AT);
        bind_i64(t, 1, oh);
        bind_i64(t, 2, arch0);
        int64_t turn = step(t) == DB_ROW ? col_i64(t, 0) : 0;
        char tag[24];
        snprintf(tag, sizeof tag, QML_SQL_ARCHIVE_TAG_FMT, QML_CAST(unsigned long long, id->hash));
        stmt_t f(m, QML_SQL_ARCHIVE_FTS_INSERT);
        bind_text(f, 1, tag);
        bind_text(f, 2, turn_text_utf8);
        bind_i64(f, 3, turn);
        bind_i64(f, 4, arch0);
        bind_i64(f, 5, moved);
        if ((r = step_done(m, f, "archive fts")) != QML_OK)
            return r;
    }
    const int64_t d = keep_from_pos - pfx;
    // the renumbering takes two steps: negative temporary positions keep the primary key free of collisions
    if ((r = trim_step(m, QML_SQL_TRIM_LOG_DELETE, oh, pfx, keep_from_pos, d)) != QML_OK ||
        (r = trim_step(m, QML_SQL_TRIM_LOG_SHIFT_NEG, oh, pfx, keep_from_pos, d)) != QML_OK ||
        (r = trim_step(m, QML_SQL_TRIM_LOG_SHIFT_POS, oh, pfx, keep_from_pos, d)) != QML_OK ||
        (r = trim_step(m, QML_SQL_TRIM_SESSION, oh, pfx, keep_from_pos, d)) != QML_OK)
        return r;
    // positions from the prefix end were renumbered: segments reaching there are STALE (K stored after RoPE)
    stmt_t g(m, QML_SQL_SEG_STALE_FROM);
    bind_i64(g, 1, oh);
    bind_i64(g, 2, pfx);
    if ((r = step_done(m, g, "segment stale")) != QML_OK)
        return r;
    return session_chain_fields(m, id->hash);
}

//------------------------------------------------------------
//Func : session_chain_fields
//recomputes kv_tokens / kv_bytes / n_segments of a session from its READY rows
//  in: m — backend; owner_hash — session
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t session_chain_fields(qml_meta_backend_t * m, uint64_t owner_hash)
{
    stmt_t u(m, QML_SQL_SESSION_CHAIN_FIELDS);
    bind_i64(u, 1, i64(owner_hash));
    return step_done(m, u, "session chain fields");
}

//------------------------------------------------------------
//Func : mo_seg_insert
//WRITING row; seg_id 0 takes the session's next id
//  in: m — backend; seg — segment (key.seg_id written back); config — KV config of the payload
// out: QML_OK, QML_ERR_NOT_FOUND (no session), QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_seg_insert(qml_meta_backend_t * m, qml_iskv_segment_t * seg, const qml_kv_config_t * config)
{
    const int64_t oh = i64(seg->key.owner_hash);
    if (!seg->key.seg_id)
    {
        stmt_t p(m, QML_SQL_SESSION_LAST_SEG_GET);
        bind_i64(p, 1, oh);
        if (step(p) != DB_ROW)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "segment of unknown session");
        seg->key.seg_id = QML_CAST(uint32_t, col_i64(p, 0)) + 1;
        stmt_t u(m, QML_SQL_SESSION_LAST_SEG_SET);
        bind_i64(u, 1, seg->key.seg_id);
        bind_i64(u, 2, oh);
        qml_status_t r = step_done(m, u, "last_seg_id");
        if (r != QML_OK)
            return r;
    }
    int64_t now = now_us();
    seg->state = QML_SEG_WRITING;
    seg->created_us = seg->last_used_us = now;
    stmt_t i(m, QML_SQL_SEG_INSERT);
    int k = 1;
    bind_i64(i, k++, oh);
    bind_i64(i, k++, seg->key.seg_id);
    bind_i64(i, k++, seg->parent.seg_id);
    bind_i64(i, k++, i64(seg->ref_target.owner_hash));
    bind_i64(i, k++, seg->ref_target.seg_id);
    bind_i64(i, k++, seg->kind);
    bind_i64(i, k++, seg->session_version);
    bind_i64(i, k++, seg->pos0);
    bind_i64(i, k++, seg->n_tokens);
    bind_i64(i, k++, seg->turn_first);
    bind_i64(i, k++, seg->turn_last);
    bind_i64(i, k++, QML_CAST(int64_t, seg->payload_bytes));
    bind_i64(i, k++, seg->n_chunks);
    bind_i64(i, k++, seg->encrypted);
    bind_blob(i, k++, config, config ? QML_CAST(int, sizeof *config) : 0);
    bind_blob(i, k++, seg->qtf_digest, 32);
    bind_i64(i, k++, now);
    bind_i64(i, k++, now);
    return step_done(m, i, "segment insert");
}

//------------------------------------------------------------
//Func : mo_seg_set_ready
//READY + version in one transaction (inside the facade's transaction): row READY with its payload size, the
//session's version +1 and chain fields recomputed
//  in: m — backend; seg — segment
// out: QML_OK, QML_ERR_NOT_FOUND (row vanished), QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_seg_set_ready(qml_meta_backend_t * m, const qml_iskv_segment_t * seg)
{
    stmt_t u(m, QML_SQL_SEG_SET_READY);
    bind_i64(u, 1, QML_CAST(int64_t, seg->payload_bytes));
    bind_i64(u, 2, seg->n_chunks);
    bind_i64(u, 3, now_us());
    bind_i64(u, 4, i64(seg->key.owner_hash));
    bind_i64(u, 5, seg->key.seg_id);
    qml_status_t r = step_done(m, u, "segment ready");
    if (r != QML_OK)
        return r;
    if (changes(m) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "segment %u not WRITING", seg->key.seg_id);
    stmt_t v(m, QML_SQL_SESSION_VERSION_BUMP);
    bind_i64(v, 1, now_ms() / 1000);
    bind_i64(v, 2, i64(seg->key.owner_hash));
    if ((r = step_done(m, v, "session version")) != QML_OK)
        return r;
    if (seg->kind == QML_SEG_CHECKPOINT)
    {
        // compaction: a CHECKPOINT covers everything before it; the older segments become STALE
        // (sweep reclaims them after its grace time, so a restore reading them now still can)
        stmt_t o(m, QML_SQL_SEG_SUPERSEDE);
        bind_i64(o, 1, i64(seg->key.owner_hash));
        bind_i64(o, 2, seg->key.seg_id);
        bind_i64(o, 3, QML_CAST(int64_t, seg->pos0) + seg->n_tokens);
        if ((r = step_done(m, o, "segments superseded")) != QML_OK)
            return r;
    }
    return session_chain_fields(m, seg->key.owner_hash);
}

//------------------------------------------------------------
//Func : seg_row
//  in: p — statement positioned on a row of QML_SQL_SEG_COLS; out (out) — segment
// out: none
//------------------------------------------------------------
void seg_row(db_stmt * p, qml_iskv_segment_t * out)
{
    memset(out, 0, sizeof *out);
    out->key.owner_hash = u64(col_i64(p, 0));
    out->key.seg_id = QML_CAST(uint32_t, col_i64(p, 1));
    out->parent.owner_hash = out->key.owner_hash;
    out->parent.seg_id = QML_CAST(uint32_t, col_i64(p, 2));
    out->ref_target.owner_hash = u64(col_i64(p, 3));
    out->ref_target.seg_id = QML_CAST(uint32_t, col_i64(p, 4));
    out->kind = QML_CAST(uint8_t, col_int(p, 5));
    out->state = QML_CAST(uint8_t, col_int(p, 6));
    out->session_version = col_i64(p, 7);
    out->pos0 = col_int(p, 8);
    out->n_tokens = QML_CAST(uint32_t, col_i64(p, 9));
    out->turn_first = col_i64(p, 10);
    out->turn_last = col_i64(p, 11);
    out->payload_bytes = QML_CAST(uint64_t, col_i64(p, 12));
    out->n_chunks = QML_CAST(uint32_t, col_i64(p, 13));
    out->ref_count = QML_CAST(uint32_t, col_i64(p, 14));
    out->encrypted = QML_CAST(uint8_t, col_int(p, 15));
    if (col_bytes(p, 16) == 32)
        memcpy(out->qtf_digest, col_blob(p, 16), 32);
    out->created_us = col_i64(p, 17);
    out->last_used_us = col_i64(p, 18);
    out->tier = QML_TIER_L3;
}

//------------------------------------------------------------
//Func : mo_seg_get
//  in: m — backend; key — segment; out (out) — row
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_seg_get(qml_meta_backend_t * m, const qml_seg_key_t * key, qml_iskv_segment_t * out)
{
    stmt_t p(m, QML_SQL_SEG_GET);
    bind_i64(p, 1, i64(key->owner_hash));
    bind_i64(p, 2, key->seg_id);
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "segment %u not found", key->seg_id);
    seg_row(p, out);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_seg_chain
//READY rows of a session ordered by position (segs malloc'd)
//  in: m — backend; owner_hash — session; out (out) — chain
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_seg_chain(qml_meta_backend_t * m, uint64_t owner_hash, qml_iskv_chain_t * out)
{
    stmt_t p(m, QML_SQL_SEG_CHAIN);
    bind_i64(p, 1, i64(owner_hash));
    std::vector<qml_iskv_segment_t> v;
    while (step(p) == DB_ROW)
    {
        qml_iskv_segment_t s;
        seg_row(p, &s);
        v.push_back(s);
    }
    memset(out, 0, sizeof *out);
    out->owner_hash = owner_hash;
    out->n_segs = out->max_segs = QML_CAST(uint32_t, v.size());
    out->segs = QML_PTR_CAST(qml_iskv_segment_t *, malloc(sizeof(qml_iskv_segment_t) * (v.size() ? v.size() : 1)));
    if (!out->segs)
        return QML_ERR_NO_MEMORY;
    if (!v.empty())
        memcpy(out->segs, v.data(), sizeof(qml_iskv_segment_t) * v.size());
    out->n_tokens = v.empty() ? 0 : QML_CAST(uint32_t, v.back().pos0 + QML_CAST(int32_t, v.back().n_tokens));
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_seg_mark_stale
//READY rows that reach from_pos or beyond become STALE (K is stored after RoPE)
//  in: m — backend; owner_hash — session; from_pos — first changed position
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_seg_mark_stale(qml_meta_backend_t * m, uint64_t owner_hash, int32_t from_pos)
{
    stmt_t u(m, QML_SQL_SEG_STALE_FROM);
    bind_i64(u, 1, i64(owner_hash));
    bind_i64(u, 2, from_pos);
    qml_status_t r = step_done(m, u, "segment stale");
    return r == QML_OK ? session_chain_fields(m, owner_hash) : r;
}

//------------------------------------------------------------
//Func : mo_seg_delete
//  in: m — backend; key — segment
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_seg_delete(qml_meta_backend_t * m, const qml_seg_key_t * key)
{
    stmt_t d(m, QML_SQL_SEG_DELETE);
    bind_i64(d, 1, i64(key->owner_hash));
    bind_i64(d, 2, key->seg_id);
    qml_status_t r = step_done(m, d, "segment delete");
    return r == QML_OK ? session_chain_fields(m, key->owner_hash) : r;
}

//------------------------------------------------------------
//Func : list_keys
//  in: m — backend; sql — statement selecting (owner_hash, seg_id) with ?1 = cutoff_us
//  in: cutoff_us — WRITING rows created before it are old
//  in: out (out), out_n (out) — keys (malloc'd)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t list_keys(qml_meta_backend_t * m, const char * sql, int64_t cutoff_us, qml_seg_key_t ** out, size_t * out_n)
{
    stmt_t p(m, sql);
    bind_i64(p, 1, cutoff_us);
    std::vector<qml_seg_key_t> v;
    while (step(p) == DB_ROW)
    {
        qml_seg_key_t k;
        memset(&k, 0, sizeof k);
        k.owner_hash = u64(col_i64(p, 0));
        k.seg_id = QML_CAST(uint32_t, col_i64(p, 1));
        v.push_back(k);
    }
    *out_n = v.size();
    *out = QML_PTR_CAST(qml_seg_key_t *, malloc(sizeof(qml_seg_key_t) * (v.size() ? v.size() : 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!v.empty())
        memcpy(*out, v.data(), sizeof(qml_seg_key_t) * v.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_seg_list_live
//payloads that must stay: READY, and WRITING younger than grace (sweep grace)
//  in: m — backend; grace_ms — WRITING age limit; out (out), out_n (out) — keys
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_seg_list_live(qml_meta_backend_t * m, int32_t grace_ms, qml_seg_key_t ** out, size_t * out_n)
{
    return list_keys(m, QML_SQL_SEG_LIST_LIVE, now_us() - QML_CAST(int64_t, grace_ms) * 1000, out, out_n);
}

//------------------------------------------------------------
//Func : mo_seg_list_dead
//rows sweep removes: STALE, and WRITING older than grace
//  in: m — backend; grace_ms — WRITING age limit; out (out), out_n (out) — keys
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_seg_list_dead(qml_meta_backend_t * m, int32_t grace_ms, qml_seg_key_t ** out, size_t * out_n)
{
    return list_keys(m, QML_SQL_SEG_LIST_DEAD, now_us() - QML_CAST(int64_t, grace_ms) * 1000, out, out_n);
}

//------------------------------------------------------------
//Func : mo_seg_list_lru
//eviction candidates: READY segments of sessions nobody holds, least recently used first
//  in: m — backend; max_n — limit; out (out), out_n (out) — segments (malloc'd)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_seg_list_lru(qml_meta_backend_t * m, size_t max_n, qml_iskv_segment_t ** out, size_t * out_n)
{
    stmt_t p(m, QML_SQL_SEG_LIST_LRU);
    bind_i64(p, 1, QML_CAST(int64_t, max_n));
    std::vector<qml_iskv_segment_t> v;
    while (step(p) == DB_ROW)
    {
        qml_iskv_segment_t s;
        seg_row(p, &s);
        v.push_back(s);
    }
    *out_n = v.size();
    *out = QML_PTR_CAST(qml_iskv_segment_t *, malloc(sizeof(qml_iskv_segment_t) * (v.size() ? v.size() : 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!v.empty())
        memcpy(*out, v.data(), sizeof(qml_iskv_segment_t) * v.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_tenant_get
//  in: m — backend; tenant_id — tenant; out (out) — policy
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_tenant_get(qml_meta_backend_t * m, const char * tenant_id, qml_tenant_policy_t * out)
{
    stmt_t p(m, QML_SQL_TENANT_GET);
    bind_text(p, 1, tenant_id);
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "tenant %s not found", tenant_id);
    memset(out, 0, sizeof *out);
    out->max_store_bytes = QML_CAST(uint64_t, col_i64(p, 0));
    out->max_sessions = QML_CAST(uint32_t, col_i64(p, 1));
    out->max_resident_slots = QML_CAST(uint32_t, col_i64(p, 2));
    out->max_ctx = QML_CAST(uint32_t, col_i64(p, 3));
    out->max_rps = QML_CAST(uint32_t, col_i64(p, 4));
    out->weight = QML_CAST(uint16_t, col_int(p, 5));
    out->share_scope = QML_CAST(uint8_t, col_int(p, 6));
    out->encrypt_at_rest = QML_CAST(uint8_t, col_int(p, 7));
    out->retrieval_enabled = QML_CAST(uint8_t, col_int(p, 8));
    if (const void * kek = col_blob(p, 9); kek && col_bytes(p, 9) == 16)
        memcpy(out->kek_id, kek, 16);
    col_copy(p, 10, out->adapter_id, sizeof out->adapter_id);
    out->max_tokens = QML_CAST(uint32_t, col_i64(p, 11));
    out->max_n = QML_CAST(uint32_t, col_i64(p, 12));
    out->max_grammar_bytes = QML_CAST(uint32_t, col_i64(p, 13));
    out->grammar_ms = QML_CAST(uint32_t, col_i64(p, 14));
    snprintf(out->tenant_id, sizeof out->tenant_id, "%s", tenant_id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_tenant_put
//  in: m — backend; t — policy
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_tenant_put(qml_meta_backend_t * m, const qml_tenant_policy_t * t)
{
    stmt_t p(m, QML_SQL_TENANT_PUT);
    int k = 1;
    bind_text(p, k++, t->tenant_id);
    bind_i64(p, k++, QML_CAST(int64_t, t->max_store_bytes));
    bind_i64(p, k++, t->max_sessions);
    bind_i64(p, k++, t->max_resident_slots);
    bind_i64(p, k++, t->max_ctx);
    bind_i64(p, k++, t->max_rps);
    bind_i64(p, k++, t->weight);
    bind_i64(p, k++, t->share_scope);
    bind_i64(p, k++, t->encrypt_at_rest);
    bind_i64(p, k++, t->retrieval_enabled);
    bind_blob(p, k++, t->kek_id, 16);
    bind_text(p, k++, t->adapter_id);
    bind_i64(p, k++, t->max_tokens);
    bind_i64(p, k++, t->max_n);
    bind_i64(p, k++, t->max_grammar_bytes);
    bind_i64(p, k++, t->grammar_ms);
    return step_done(m, p, "tenant put");
}

//------------------------------------------------------------
//Func : mo_key_get
//  in: m — backend; owner_hash — session; out (out) — key row
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_key_get(qml_meta_backend_t * m, uint64_t owner_hash, qml_session_key_t * out)
{
    stmt_t p(m, QML_SQL_KEY_GET);
    bind_i64(p, 1, i64(owner_hash));
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "no key for %016llx", QML_CAST(unsigned long long, owner_hash));
    memset(out, 0, sizeof *out);
    out->owner_hash = owner_hash;
    out->key_version = col_i64(p, 0);
    if (const void * kek = col_blob(p, 1); kek && col_bytes(p, 1) == 16)
        memcpy(out->kek_id, kek, 16);
    if (col_bytes(p, 2) == QML_CAST(int, sizeof out->wrapped_dek))
        memcpy(out->wrapped_dek, col_blob(p, 2), sizeof out->wrapped_dek);
    out->created_at = col_i64(p, 3);
    out->revoked_at = col_i64(p, 4);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_key_owners
//  in: m — backend; out (out, malloc'd), out_n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_key_owners(qml_meta_backend_t * m, uint64_t ** out, size_t * out_n)
{
    *out = nullptr;
    *out_n = 0;
    std::vector<uint64_t> v;
    stmt_t p(m, QML_SQL_KEY_OWNERS);
    int rc;
    while ((rc = step(p)) == DB_ROW)
        v.push_back(QML_CAST(uint64_t, col_i64(p, 0)));
    if (rc != DB_DONE)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_IO), "key owners");
    if (v.empty())
        return QML_OK;
    *out = QML_PTR_CAST(uint64_t *, malloc(v.size() * sizeof(uint64_t)));
    if (!*out)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NO_MEMORY), "key owners");
    memcpy(*out, v.data(), v.size() * sizeof(uint64_t));
    *out_n = v.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_key_put
//  in: m — backend; k — key row
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_key_put(qml_meta_backend_t * m, const qml_session_key_t * k)
{
    stmt_t p(m, QML_SQL_KEY_PUT);
    bind_i64(p, 1, i64(k->owner_hash));
    bind_i64(p, 2, k->key_version);
    bind_blob(p, 3, k->kek_id, 16);
    bind_blob(p, 4, k->wrapped_dek, QML_CAST(int, sizeof k->wrapped_dek));
    bind_i64(p, 5, k->created_at);
    bind_i64(p, 6, k->revoked_at);
    return step_done(m, p, "key put");
}

//------------------------------------------------------------
//Func : audit_hash
//SHA-256 over prev_hash and the record's fields
//  in: r — record with seq / timestamp / ids / event / result / prev_hash set
//  in: out (out) — 32 bytes
// out: none
//------------------------------------------------------------
void audit_hash(const qml_audit_rec_t * r, uint8_t out[32])
{
    qml_sha256_t * h = qml_sha256_new();
    qml_sha256_update(h, r->prev_hash, 32);
    qml_sha256_update(h, &r->seq, 8);
    qml_sha256_update(h, &r->timestamp, 8);
    qml_sha256_update(h, &r->owner_hash, 8);
    qml_sha256_update(h, &r->actor_hash, 8);
    qml_sha256_update(h, &r->event, 1);
    qml_sha256_update(h, &r->result, 1);
    qml_sha256_final(h, out);
}

//------------------------------------------------------------
//Func : mo_audit_append
//appends to the hash chain (seq, prev_hash, hash filled)
//  in: m — backend; rec — record (in / out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_audit_append(qml_meta_backend_t * m, qml_audit_rec_t * rec)
{
    stmt_t p(m, QML_SQL_AUDIT_LAST);
    memset(rec->prev_hash, 0, 32);
    rec->seq = 1;
    if (step(p) == DB_ROW)
    {
        rec->seq = col_i64(p, 0) + 1;
        if (col_bytes(p, 1) == 32)
            memcpy(rec->prev_hash, col_blob(p, 1), 32);
    }
    if (!rec->timestamp)
        rec->timestamp = now_us();
    audit_hash(rec, rec->hash);
    stmt_t i(m, QML_SQL_AUDIT_INSERT);
    bind_i64(i, 1, rec->seq);
    bind_i64(i, 2, rec->timestamp);
    bind_i64(i, 3, i64(rec->owner_hash));
    bind_i64(i, 4, i64(rec->actor_hash));
    bind_i64(i, 5, rec->event);
    bind_i64(i, 6, rec->result);
    bind_blob(i, 7, rec->prev_hash, 32);
    bind_blob(i, 8, rec->hash, 32);
    return step_done(m, i, "audit insert");
}

//------------------------------------------------------------
//Func : mo_audit_verify
//recomputes the hash chain from the first record
//  in: m — backend; out_n (out) — records checked
// out: QML_OK, QML_ERR_INTEGRITY (first broken link in the detail)
//------------------------------------------------------------
qml_status_t mo_audit_verify(qml_meta_backend_t * m, int64_t * out_n)
{
    stmt_t p(m, QML_SQL_AUDIT_ALL);
    uint8_t prev[32] = { 0 };
    *out_n = 0;
    while (step(p) == DB_ROW)
    {
        qml_audit_rec_t r;
        memset(&r, 0, sizeof r);
        r.seq = col_i64(p, 0);
        r.timestamp = col_i64(p, 1);
        r.owner_hash = u64(col_i64(p, 2));
        r.actor_hash = u64(col_i64(p, 3));
        r.event = QML_CAST(uint8_t, col_int(p, 4));
        r.result = QML_CAST(uint8_t, col_int(p, 5));
        if (col_bytes(p, 6) != 32 || col_bytes(p, 7) != 32 ||
            memcmp(col_blob(p, 6), prev, 32) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "audit chain broken before seq %lld", QML_CAST(long long, r.seq));
        memcpy(r.prev_hash, prev, 32);
        uint8_t h[32];
        audit_hash(&r, h);
        if (memcmp(h, col_blob(p, 7), 32) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INTEGRITY), "audit record %lld altered", QML_CAST(long long, r.seq));
        memcpy(prev, h, 32);
        (*out_n)++;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_control_post
//  in: m — backend; cmd — command (cmd_id written back)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_control_post(qml_meta_backend_t * m, qml_control_cmd_t * cmd)
{
    char tk[600] = "", dk[600] = "";
    if (cmd->target.hash) qml_identity_format(&cmd->target, tk, sizeof tk);
    if (cmd->dest.hash) qml_identity_format(&cmd->dest, dk, sizeof dk);
    char issuer[256];
    snprintf(issuer, sizeof issuer, "%s::%s", cmd->issuer.tenant_id, cmd->issuer.user_id);
    stmt_t p(m, QML_SQL_CONTROL_POST);
    bind_i64(p, 1, i64(cmd->target_node));
    bind_i64(p, 2, cmd->target_pid);
    bind_i64(p, 3, cmd->cmd_type);
    bind_i64(p, 4, i64(cmd->target.hash));
    bind_text(p, 5, tk);
    bind_text(p, 6, dk);
    bind_text(p, 7, issuer);
    bind_i64(p, 8, now_ms() / 1000);
    qml_status_t r = step_done(m, p, "control post");
    if (r == QML_OK)
    {
        cmd->cmd_id = last_id(m);
        cmd->status = QML_CMD_PENDING;
    }
    return r;
}

//------------------------------------------------------------
//Func : mo_control_claim
//takes the oldest PENDING command for this node / pid (or any)
//  in: m — backend; node_id, pid — claimer; out (out) — command
// out: QML_OK, QML_EMPTY (none pending), QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_control_claim(qml_meta_backend_t * m, uint64_t node_id, int32_t pid, qml_control_cmd_t * out)
{
    stmt_t p(m, QML_SQL_CONTROL_NEXT);
    bind_i64(p, 1, i64(node_id));
    bind_i64(p, 2, pid);
    if (step(p) != DB_ROW)
        return QML_EMPTY;
    memset(out, 0, sizeof *out);
    out->cmd_id = col_i64(p, 0);
    out->target_node = u64(col_i64(p, 1));
    out->target_pid = col_int(p, 2);
    out->cmd_type = QML_CAST(uint8_t, col_int(p, 3));
    out->target.hash = u64(col_i64(p, 4));
    const char * tk = col_text(p, 5);
    const char * dk = col_text(p, 6);
    if (tk && *tk) qml_identity_parse(&out->target, tk, "");
    if (dk && *dk) qml_identity_parse(&out->dest, dk, "");
    out->created_at = col_i64(p, 7);
    stmt_t u(m, QML_SQL_CONTROL_CLAIM);
    bind_i64(u, 1, out->cmd_id);
    qml_status_t r = step_done(m, u, "control claim");
    if (r != QML_OK)
        return r;
    if (changes(m) != 1)
        return QML_EMPTY;
    out->status = QML_CMD_CLAIMED;
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_control_finish
//  in: m — backend; cmd_id — command; result — qml_status_t of the execution
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_control_finish(qml_meta_backend_t * m, int64_t cmd_id, int32_t result)
{
    stmt_t u(m, QML_SQL_CONTROL_FINISH);
    bind_i64(u, 1, result == QML_OK ? QML_CMD_DONE : QML_CMD_FAILED);
    bind_i64(u, 2, result);
    bind_i64(u, 3, now_ms() / 1000);
    bind_i64(u, 4, cmd_id);
    return step_done(m, u, "control finish");
}

//------------------------------------------------------------
//Func : mo_request_pending
//  in: m — backend; node_id, pid — claimer
// out: QML_OK, QML_EMPTY
//------------------------------------------------------------
qml_status_t mo_request_pending(qml_meta_backend_t * m, uint64_t node_id, int32_t pid)
{
    stmt_t p(m, QML_SQL_REQUEST_NEXT);
    bind_i64(p, 1, i64(node_id));
    bind_i64(p, 2, pid);
    bind_i64(p, 3, 1);
    return step(p) == DB_ROW ? QML_OK : QML_EMPTY;
}

//------------------------------------------------------------
//Func : mo_request_claim
//the oldest PENDING questions become CLAIMED, target_pid = the claimer (mo_request_recover); a command whose question was
//removed before it was taken ends here
//  in: m — backend; node_id, pid — claimer; max; rows, text, n (out) — the questions, their texts malloc'd (also on an error)
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_request_claim(qml_meta_backend_t * m, uint64_t node_id, int32_t pid, size_t max, qml_request_row_t * rows, char ** text, size_t * n)
{
    std::vector<int64_t> ids;
    {
        stmt_t p(m, QML_SQL_REQUEST_NEXT);
        bind_i64(p, 1, i64(node_id));
        bind_i64(p, 2, pid);
        bind_i64(p, 3, QML_CAST(int64_t, max));
        while (step(p) == DB_ROW)
            ids.push_back(col_i64(p, 0));
    }
    for (const int64_t id : ids)
    {
        stmt_t p(m, QML_SQL_REQUEST_GET);
        bind_i64(p, 1, id);
        if (step(p) != DB_ROW)
        {
            const qml_status_t r = mo_control_finish(m, id, QML_ERR_NOT_FOUND);
            if (r != QML_OK)
                return r;
            continue;
        }
        qml_request_row_t * o = &rows[*n];
        memset(o, 0, sizeof *o);
        o->cmd_id = id;
        snprintf(o->tenant_id, sizeof o->tenant_id, "%s", col_text(p, 0));
        snprintf(o->user_id, sizeof o->user_id, "%s", col_text(p, 1));
        snprintf(o->session_id, sizeof o->session_id, "%s", col_text(p, 2));
        if (!(text[*n] = strdup(col_text(p, 3))))
            return QML_ERR_NO_MEMORY;
        ++*n;
        o->max_tokens = col_int(p, 4);
        o->temperature = QML_CAST(float, col_double(p, 5));
        o->think = QML_CAST(uint8_t, col_int(p, 6));
        o->rig_off = QML_CAST(uint8_t, col_int(p, 7));
        o->stream = QML_CAST(uint8_t, col_int(p, 8) != 0);
        stmt_t u(m, QML_SQL_REQUEST_CLAIM);
        bind_i64(u, 1, pid);
        bind_i64(u, 2, id);
        const qml_status_t r = step_done(m, u, "request claim");
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_request_wanted
//  in: m — backend; cmd_id
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_request_wanted(qml_meta_backend_t * m, int64_t cmd_id)
{
    stmt_t p(m, QML_SQL_REQUEST_WANTED);
    bind_i64(p, 1, cmd_id);
    return step(p) == DB_DONE ? QML_ERR_NOT_FOUND : QML_OK;   // an error is not "removed"
}

//------------------------------------------------------------
//Func : mo_request_put
//the answer of a question by SQL and its command's end
//  in: m — backend; row; reply; error
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_request_put(qml_meta_backend_t * m, const qml_request_row_t * row, const char * reply, const char * error)
{
    stmt_t p(m, QML_SQL_REQUEST_PUT);
    bind_text(p, 1, row->session_id);
    bind_text(p, 2, reply);
    bind_text(p, 3, error);
    bind_i64(p, 4, row->n_prompt);
    bind_i64(p, 5, row->n_generated);
    bind_i64(p, 6, row->n_restored);
    bind_i64(p, 7, row->n_archived);
    bind_i64(p, 8, row->n_injected);
    bind_i64(p, 9, row->cmd_id);
    const qml_status_t r = step_done(m, p, "request put");
    return r == QML_OK ? mo_control_finish(m, row->cmd_id, row->result) : r;
}

//------------------------------------------------------------
//Func : mo_request_part
//  in: m — backend; cmd_id, seq, text — a piece of a running answer
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_request_part(qml_meta_backend_t * m, int64_t cmd_id, int64_t seq, const char * text)
{
    stmt_t p(m, QML_SQL_REQUEST_PART);
    bind_i64(p, 1, cmd_id);
    bind_i64(p, 2, seq);
    bind_text(p, 3, text);
    return step_done(m, p, "request part");
}

//------------------------------------------------------------
//Func : mo_request_recover
//questions claimed by a process that is gone: FAILED, with the reason in their rows
//  in: m — backend; pid — this process; first — 1 = also claims under its own number
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_request_recover(qml_meta_backend_t * m, int32_t pid, int first)
{
    std::vector<int64_t> lost;
    {
        stmt_t p(m, QML_SQL_REQUEST_CLAIMED);
        while (step(p) == DB_ROW)
        {
            const int32_t by = col_int(p, 1);
            if (by == pid ? first != 0 : !pid_alive(by))
                lost.push_back(col_i64(p, 0));
        }
    }
    for (const int64_t id : lost)
    {
        stmt_t u(m, QML_SQL_REQUEST_LOST);
        bind_i64(u, 1, id);
        qml_status_t r = step_done(m, u, "request recover");
        if (r == QML_OK)
            r = mo_control_finish(m, id, QML_ERR_CANCELLED);
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_control_get
//  in: m — backend; cmd_id; out (out) — status, result, type, target, times
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_control_get(qml_meta_backend_t * m, int64_t cmd_id, qml_control_cmd_t * out)
{
    stmt_t p(m, QML_SQL_CONTROL_GET);
    bind_i64(p, 1, cmd_id);
    if (step(p) != DB_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "control command %lld", QML_CAST(long long, cmd_id));
    memset(out, 0, sizeof *out);
    out->cmd_id = cmd_id;
    out->target_node = u64(col_i64(p, 0));
    out->target_pid = col_int(p, 1);
    out->cmd_type = QML_CAST(uint8_t, col_int(p, 2));
    out->status = QML_CAST(uint8_t, col_int(p, 3));
    out->target.hash = u64(col_i64(p, 4));
    const char * tk = col_text(p, 5);
    const char * dk = col_text(p, 6);
    if (tk && *tk) qml_identity_parse(&out->target, tk, "");
    if (dk && *dk) qml_identity_parse(&out->dest, dk, "");
    out->result = col_int(p, 7);
    out->created_at = col_i64(p, 8);
    out->finished_at = col_i64(p, 9);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_stats
//  in: m — backend; out (out) — counters filled from the tables
// out: none
//------------------------------------------------------------
void mo_stats(qml_meta_backend_t * m, qml_store_stats_t * out)
{
    stmt_t p(m, QML_SQL_STATS);
    if (p && step(p) == DB_ROW)
    {
        out->sessions = QML_CAST(uint32_t, col_i64(p, 0));
        out->segments_ready = QML_CAST(uint32_t, col_i64(p, 1));
        out->segments_writing = QML_CAST(uint32_t, col_i64(p, 2));
        out->segments_stale = QML_CAST(uint32_t, col_i64(p, 3));
        out->blob_bytes = QML_CAST(uint64_t, col_i64(p, 4));
    }
}

//------------------------------------------------------------
//Func : scope_tag
//FTS tag of a memory scope
//  in: scope_hash; buf (out) — 24 bytes
// out: buf
//------------------------------------------------------------
const char * scope_tag(uint64_t scope_hash, char * buf)
{
    snprintf(buf, 24, QML_SQL_MEMORY_TAG_FMT, QML_CAST(unsigned long long, scope_hash));
    return buf;
}

//------------------------------------------------------------
//Func : mo_rig_put
//one RIG row and its FTS row (inside the facade's transaction)
//  in: m — backend; scope_hash, owner_hash, turn_no, created_us; text, lex; vec, dim
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_put(qml_meta_backend_t * m, uint64_t scope_hash, uint64_t owner_hash, int64_t turn_no,
                           int64_t created_us, const char * text, const char * lex, const float * vec, uint32_t dim)
{
    int64_t id = 0;
    {
        stmt_t p(m, QML_SQL_MEMORY_INSERT);
        bind_i64(p, 1, i64(scope_hash));
        bind_i64(p, 2, i64(owner_hash));
        bind_i64(p, 3, turn_no);
        bind_i64(p, 4, created_us);
        bind_text(p, 5, text ? text : "");
        bind_i64(p, 6, vec ? QML_CAST(int, dim) : 0);
        if (vec && dim)
            bind_blob(p, 7, vec, QML_CAST(size_t, dim) * sizeof(float));
        else
            bind_null(p, 7);
        qml_status_t r = step_done(m, p, "memory insert");
        if (r != QML_OK)
            return r;
        id = last_id(m);
    }
    char tag[24];
    stmt_t f(m, QML_SQL_MEMORY_FTS_INSERT);
    bind_i64(f, 1, id);
    bind_text(f, 2, scope_tag(scope_hash, tag));
    bind_text(f, 3, lex ? lex : "");
    return step_done(m, f, "memory fts insert");
}

//------------------------------------------------------------
//Func : mo_rig_scan
//rows of a scope with a vector of this dimension past after_id, oldest first
//  in: m — backend; scope_hash; dim; after_id — 0 = all
//  in: rows (out), vecs (out), out_n (out) — malloc'd (vecs: n * dim floats)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_scan(qml_meta_backend_t * m, uint64_t scope_hash, uint32_t dim, int64_t after_id,
                            qml_rig_row_t ** rows, float ** vecs, size_t * out_n)
{
    *rows = nullptr;
    *vecs = nullptr;
    *out_n = 0;
    std::vector<qml_rig_row_t> r;
    std::vector<float> v;
    stmt_t p(m, QML_SQL_MEMORY_SCAN);
    bind_i64(p, 1, i64(scope_hash));
    bind_i64(p, 2, QML_CAST(int, dim));
    bind_i64(p, 3, after_id);
    int rc;
    while ((rc = step(p)) == DB_ROW)
    {
        if (col_bytes(p, 4) != QML_CAST(int, QML_CAST(size_t, dim) * sizeof(float)))
            continue;
        qml_rig_row_t x;
        memset(&x, 0, sizeof x);
        x.mem_id = col_i64(p, 0);
        x.owner_hash = u64(col_i64(p, 1));
        x.turn_no = col_i64(p, 2);
        x.created_us = col_i64(p, 3);
        r.push_back(x);
        const float * f = QML_PTR_CAST(const float *, col_blob(p, 4));
        v.insert(v.end(), f, f + dim);
    }
    if (rc != DB_DONE)
        return db_err(m, "memory scan");
    if (r.empty())
        return QML_OK;
    *rows = QML_PTR_CAST(qml_rig_row_t *, malloc(r.size() * sizeof(qml_rig_row_t)));
    *vecs = QML_PTR_CAST(float *, malloc(std::max<size_t>(v.size(), 1) * sizeof(float)));   // dim 0: the rows without a vector
    if (!*rows || !*vecs)
    {
        free(*rows);
        free(*vecs);
        *rows = nullptr;
        *vecs = nullptr;
        return QML_ERR_NO_MEMORY;
    }
    memcpy(*rows, r.data(), r.size() * sizeof(qml_rig_row_t));
    if (!v.empty())                                   // rows without a vector: no source to copy from
        memcpy(*vecs, v.data(), v.size() * sizeof(float));
    *out_n = r.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_rig_vec_put
//the vector of a RIG row put without one (inside the facade's transaction); a row with a vector or a row that is
//gone is left as it is
//  in: m — backend; mem_id; vec, dim
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_vec_put(qml_meta_backend_t * m, int64_t mem_id, const float * vec, uint32_t dim)
{
    stmt_t p(m, QML_SQL_MEMORY_VEC);
    bind_i64(p, 1, QML_CAST(int, dim));
    bind_blob(p, 2, vec, QML_CAST(size_t, dim) * sizeof(float));
    bind_i64(p, 3, mem_id);
    return step_done(m, p, "memory vector");
}

//------------------------------------------------------------
//Func : mo_rig_count
//  in: m — backend; scope_hash; dim; out_n (out) — rows of the scope with a dim-vector
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_count(qml_meta_backend_t * m, uint64_t scope_hash, uint32_t dim, int64_t * out_n)
{
    stmt_t p(m, QML_SQL_MEMORY_COUNT);
    bind_i64(p, 1, i64(scope_hash));
    bind_i64(p, 2, QML_CAST(int, dim));
    if (step(p) != DB_ROW)
        return db_err(m, "memory count");
    *out_n = col_i64(p, 0);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_rig_text
//  in: m — backend; mem_id; out (out) — malloc'd text
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_rig_text(qml_meta_backend_t * m, int64_t mem_id, char ** out)
{
    *out = nullptr;
    stmt_t p(m, QML_SQL_MEMORY_TEXT);
    bind_i64(p, 1, mem_id);
    if (step(p) != DB_ROW)
        return QML_ERR_NOT_FOUND;
    const char * t = col_text(p, 0);
    *out = strdup(t ? t : "");
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : mo_rig_texts
//the texts of a scope's rows past after_id by one query, oldest first
//  in: m — backend; scope_hash; after_id — 0 = all
//  in: ids (out), texts (out), out_n (out) — malloc'd (texts: n NUL-terminated strings one after another)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_texts(qml_meta_backend_t * m, uint64_t scope_hash, int64_t after_id, int64_t ** ids, char ** texts, size_t * out_n)
{
    *ids = nullptr;
    *texts = nullptr;
    *out_n = 0;
    std::vector<int64_t> r;
    std::string t;
    stmt_t p(m, QML_SQL_MEMORY_TEXTS);
    bind_i64(p, 1, i64(scope_hash));
    bind_i64(p, 2, after_id);
    int rc;
    while ((rc = step(p)) == DB_ROW)
    {
        const char * x = col_text(p, 1);
        r.push_back(col_i64(p, 0));
        t.append(x ? x : "").push_back('\0');
    }
    if (rc != DB_DONE)
        return db_err(m, "memory texts");
    if (r.empty())
        return QML_OK;
    *ids = QML_PTR_CAST(int64_t *, malloc(r.size() * sizeof(int64_t)));
    *texts = QML_PTR_CAST(char *, malloc(t.size()));
    if (!*ids || !*texts)
    {
        free(*ids);
        free(*texts);
        *ids = nullptr;
        *texts = nullptr;
        return QML_ERR_NO_MEMORY;
    }
    memcpy(*ids, r.data(), r.size() * sizeof(int64_t));
    memcpy(*texts, t.data(), t.size());
    *out_n = r.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_conv_put
//the session's current message hash (replaces its earlier one; inside the facade's transaction)
//  in: m — backend; id — session; conv_key
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_conv_put(qml_meta_backend_t * m, const qml_identity_t * id, uint64_t conv_key)
{
    stmt_t p(m, QML_SQL_CONV_PUT);
    bind_i64(p, 1, i64(id->hash));
    bind_i64(p, 2, i64(qml_identity_scope_hash(id)));
    bind_i64(p, 3, i64(conv_key));
    bind_text(p, 4, id->session_id);
    bind_i64(p, 5, now_us());
    return step_done(m, p, "conv put");
}

//------------------------------------------------------------
//Func : mo_conv_find
//  in: m — backend; scope_hash; conv_key; session_id (out, QML_SESSION_ID_MAX)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_conv_find(qml_meta_backend_t * m, uint64_t scope_hash, uint64_t conv_key, char * session_id)
{
    stmt_t p(m, QML_SQL_CONV_FIND);
    bind_i64(p, 1, i64(scope_hash));
    bind_i64(p, 2, i64(conv_key));
    if (step(p) != DB_ROW)
        return QML_ERR_NOT_FOUND;
    const char * t = col_text(p, 0);
    snprintf(session_id, QML_SESSION_ID_MAX, "%s", t ? t : "");
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_session_set_encrypted
//  in: m — backend; owner_hash — session
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_set_encrypted(qml_meta_backend_t * m, uint64_t owner_hash)
{
    stmt_t p(m, QML_SQL_SESSION_SET_ENCRYPTED);
    bind_i64(p, 1, i64(owner_hash));
    qml_status_t r = step_done(m, p, "session encrypted");
    if (r == QML_OK && changes(m) != 1)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_NOT_FOUND), "session %016llx", QML_CAST(unsigned long long, owner_hash));
    return r;
}

//------------------------------------------------------------
//Func : block_next
//  in: m — backend; owner_hash; kind
// out: first free seq of that kind (end of the last block)
//------------------------------------------------------------
int64_t block_next(qml_meta_backend_t * m, uint64_t owner_hash, int kind)
{
    stmt_t p(m, QML_SQL_BLOCK_NEXT);
    bind_i64(p, 1, i64(owner_hash));
    bind_i64(p, 2, kind);
    return step(p) == DB_ROW ? col_i64(p, 0) : 0;
}

//------------------------------------------------------------
//Func : mo_block_append
//  in: m — backend; id — session; kind; seq0, n; body, bytes — encrypted rows
// out: QML_OK, QML_ERR_INVALID_ARG (gap), QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_block_append(qml_meta_backend_t * m, const qml_identity_t * id, int kind, int64_t seq0, uint32_t n,
                             const void * body, uint64_t bytes)
{
    if (!n)
        return QML_OK;
    const int64_t next = block_next(m, id->hash, kind);
    if (seq0 != next)
        return qml_error_set(QML_ERR_INVALID_ARG, "block append (kind %d): seq %lld, expected %lld", kind, QML_CAST(long long, seq0),
                             QML_CAST(long long, next));
    stmt_t p(m, QML_SQL_BLOCK_INSERT);
    bind_i64(p, 1, i64(id->hash));
    bind_i64(p, 2, kind);
    bind_i64(p, 3, seq0);
    bind_i64(p, 4, n);
    bind_blob(p, 5, body, bytes);
    qml_status_t r = step_done(m, p, "block insert");
    if (r != QML_OK || kind != 0)
        return r;
    stmt_t c(m, QML_SQL_CONV_DELETE);             // as log_append
    bind_i64(c, 1, i64(id->hash));
    if ((r = step_done(m, c, "conv clear")) != QML_OK)
        return r;
    // last_token stays 0: the session row does not show a token of an encrypted session
    stmt_t u(m, QML_SQL_SESSION_SET_TOKENS_BLOCK);
    bind_i64(u, 1, seq0 + n);
    bind_i64(u, 2, seq0 + n - 1);
    bind_i64(u, 3, now_ms() / 1000);
    bind_i64(u, 4, i64(id->hash));
    return step_done(m, u, "session tokens");
}

//------------------------------------------------------------
//Func : mo_block_list
//  in: m — backend; owner_hash; kind; fn, user — called per block in seq order
// out: QML_OK, fn's error
//------------------------------------------------------------
qml_status_t mo_block_list(qml_meta_backend_t * m, uint64_t owner_hash, int kind,
                           qml_status_t (*fn)(void * user, int64_t seq0, uint32_t n, const void * body, uint64_t bytes),
                           void * user)
{
    stmt_t p(m, QML_SQL_BLOCK_LIST);
    bind_i64(p, 1, i64(owner_hash));
    bind_i64(p, 2, kind);
    while (step(p) == DB_ROW)
    {
        qml_status_t r = fn(user, col_i64(p, 0), QML_CAST(uint32_t, col_i64(p, 1)), col_blob(p, 2),
                            QML_CAST(uint64_t, col_bytes(p, 2)));
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_block_replace_log
//  in: m — backend; id — session; n — rows; body, bytes — encrypted rows; stale_from — first renumbered position
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_block_replace_log(qml_meta_backend_t * m, const qml_identity_t * id, uint32_t n, const void * body,
                                  uint64_t bytes, int32_t stale_from)
{
    const int64_t oh = i64(id->hash);
    stmt_t d(m, QML_SQL_BLOCK_DELETE_LOG);
    bind_i64(d, 1, oh);
    qml_status_t r = step_done(m, d, "block delete");
    if (r != QML_OK)
        return r;
    if (n)
    {
        stmt_t p(m, QML_SQL_BLOCK_INSERT_LOG);
        bind_i64(p, 1, oh);
        bind_i64(p, 2, n);
        bind_blob(p, 3, body, bytes);
        if ((r = step_done(m, p, "block insert")) != QML_OK)
            return r;
    }
    stmt_t u(m, QML_SQL_SESSION_SET_TOKENS_REPLACE);
    bind_i64(u, 1, n);
    bind_i64(u, 2, QML_CAST(int64_t, n) - 1);
    bind_i64(u, 3, oh);
    if ((r = step_done(m, u, "session tokens")) != QML_OK)
        return r;
    stmt_t g(m, QML_SQL_SEG_STALE_FROM);
    bind_i64(g, 1, oh);
    bind_i64(g, 2, stale_from);
    if ((r = step_done(m, g, "segment stale")) != QML_OK)
        return r;
    return session_chain_fields(m, id->hash);
}

//------------------------------------------------------------
//Func : mo_session_ensure
//  in: m — backend; id — session (hash set)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_session_ensure(qml_meta_backend_t * m, const qml_identity_t * id)
{
    const int64_t now = now_ms() / 1000;
    stmt_t i(m, QML_SQL_SESSION_ENSURE);
    bind_i64(i, 1, i64(id->hash));
    bind_text(i, 2, id->tenant_id);
    bind_text(i, 3, id->user_id);
    bind_text(i, 4, id->agent_id);
    bind_text(i, 5, id->session_id);
    bind_i64(i, 6, now);
    bind_i64(i, 7, now);
    return step_done(m, i, "session ensure");
}

//------------------------------------------------------------
//Func : mo_archive_read
//  in: m — backend; owner_hash; out (out), out_n (out) — rows, pos = arch_seq (malloc'd)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_archive_read(qml_meta_backend_t * m, uint64_t owner_hash, qml_token_rec_t ** out, size_t * out_n)
{
    stmt_t p(m, QML_SQL_ARCHIVE_READ);
    bind_i64(p, 1, i64(owner_hash));
    std::vector<qml_token_rec_t> v;
    while (step(p) == DB_ROW)
    {
        qml_token_rec_t r;
        memset(&r, 0, sizeof r);
        r.pos = QML_CAST(int32_t, col_i64(p, 0));
        r.token_id = col_int(p, 1);
        r.turn_no = col_i64(p, 2);
        r.role = QML_CAST(uint8_t, col_int(p, 3));
        v.push_back(r);
    }
    *out_n = v.size();
    *out = QML_PTR_CAST(qml_token_rec_t *, malloc(sizeof(qml_token_rec_t) * (v.size() ? v.size() : 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!v.empty())
        memcpy(*out, v.data(), sizeof(qml_token_rec_t) * v.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_archive_append
//  in: m — backend; owner_hash; recs, n — rows (pos = arch_seq, continuing the archive)
// out: QML_OK, QML_ERR_INVALID_ARG (gap), QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_archive_append(qml_meta_backend_t * m, uint64_t owner_hash, const qml_token_rec_t * recs, size_t n)
{
    if (!n)
        return QML_OK;
    stmt_t a(m, QML_SQL_ARCHIVE_NEXT_SEQ);
    bind_i64(a, 1, i64(owner_hash));
    const int64_t next = step(a) == DB_ROW ? col_i64(a, 0) : 0;
    if (recs[0].pos != next)
        return qml_error_set(QML_ERR_INVALID_ARG, "archive append: seq %d, expected %lld", recs[0].pos, QML_CAST(long long, next));
    return insert_token_rows(m, 1, i64(owner_hash), next, recs, n, now_ms() / 1000) == QML_OK ? QML_OK : db_err(m, "archive insert");
}

//------------------------------------------------------------
//Func : mo_log_rewind
//the log back to its first from_pos rows (the caller holds the transaction and the fence)
//  in: m — backend; id — session; from_pos — rows kept
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_log_rewind(qml_meta_backend_t * m, const qml_identity_t * id, int32_t from_pos)
{
    if (from_pos < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_STORE, QML_E_INVALID_ARG), "rewind to %d", from_pos);
    const int64_t oh = i64(id->hash);
    stmt_t im(m, QML_SQL_REWIND_IMAGE_DELETE);                 // the images of the turns taken off (qml_image)
    bind_i64(im, 1, oh);
    bind_i64(im, 2, from_pos);
    qml_status_t r = step_done(m, im, "rewind images");
    if (r != QML_OK)
        return r;
    stmt_t d(m, QML_SQL_REWIND_LOG_DELETE);
    bind_i64(d, 1, oh);
    bind_i64(d, 2, from_pos);
    r = step_done(m, d, "rewind log");
    if (r != QML_OK)
        return r;
    stmt_t u(m, QML_SQL_REWIND_SESSION);
    bind_i64(u, 1, oh);
    bind_i64(u, 2, from_pos);
    bind_i64(u, 3, now_ms() / 1000);
    if ((r = step_done(m, u, "rewind session")) != QML_OK)
        return r;
    stmt_t c(m, QML_SQL_CONV_DELETE);
    bind_i64(c, 1, oh);
    if ((r = step_done(m, c, "rewind conv")) != QML_OK)
        return r;
    stmt_t g(m, QML_SQL_SEG_STALE_FROM);
    bind_i64(g, 1, oh);
    bind_i64(g, 2, from_pos);
    if ((r = step_done(m, g, "rewind segments")) != QML_OK)
        return r;
    return session_chain_fields(m, id->hash);
}

//------------------------------------------------------------
//Func : forget_reindex
//search rows for the archived turns left in [a0, a1) after a forget: one row per turn (text from text_fn)
//  in: m — backend; oh — owner; tag — search tag; a0, a1 — archive range of a removed search row
//  in: text_fn, user — text of a turn's rows (NULL: nothing indexed)
// out: QML_OK, text_fn's error, QML_ERR_IO
//------------------------------------------------------------
qml_status_t forget_reindex(qml_meta_backend_t * m, int64_t oh, const char * tag, int64_t a0, int64_t a1,
                            qml_forget_text_fn text_fn, void * user)
{
    if (!text_fn)
        return QML_OK;
    std::vector<qml_token_rec_t> rows;
    {
        stmt_t p(m, QML_SQL_FORGET_ARCHIVE_RANGE);
        bind_i64(p, 1, oh);
        bind_i64(p, 2, a0);
        bind_i64(p, 3, a1);
        while (step(p) == DB_ROW)
        {
            qml_token_rec_t r;
            memset(&r, 0, sizeof r);
            r.pos = QML_CAST(int32_t, col_i64(p, 0));
            r.token_id = col_int(p, 1);
            r.turn_no = col_i64(p, 2);
            r.role = QML_CAST(uint8_t, col_int(p, 3));
            rows.push_back(r);
        }
    }
    for (size_t i = 0; i < rows.size();)
    {
        size_t j = i + 1;
        while (j < rows.size() && rows[j].turn_no == rows[i].turn_no)
            j++;
        char * text = nullptr;
        qml_status_t r = text_fn(user, rows.data() + i, j - i, &text);
        if (r == QML_OK && text && *text)
        {
            stmt_t f(m, QML_SQL_ARCHIVE_FTS_INSERT);
            bind_text(f, 1, tag);
            bind_text(f, 2, text);
            bind_i64(f, 3, rows[i].turn_no);
            bind_i64(f, 4, rows[i].pos);
            bind_i64(f, 5, QML_CAST(int64_t, rows[j - 1].pos) - rows[i].pos + 1);
            r = step_done(m, f, "archive fts");
        }
        free(text);
        if (r != QML_OK)
            return r;
        i = j;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_forget_turns
//the archive and index part of a forget (the facade rewrote the log; the caller holds the transaction and the fence)
//  in: m — backend; id — session; turns, n — forgotten turns; mem_turns, n_mem — turns whose memory rows go
//  in: clear_title — the title row goes; text_fn, user — text of remaining archived turns for the search index
// out: QML_OK, text_fn's error, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_forget_turns(qml_meta_backend_t * m, const qml_identity_t * id, const int64_t * turns, size_t n,
                             const int64_t * mem_turns, size_t n_mem, int clear_title, qml_forget_text_fn text_fn, void * user)
{
    const int64_t oh = i64(id->hash);
    qml_status_t r = QML_OK;
    std::vector<int64_t> gone;                               // archive positions of the forgotten turns
    for (size_t i = 0; i < n; i++)
    {
        stmt_t p(m, QML_SQL_FORGET_ARCHIVE_SEQS);
        bind_i64(p, 1, oh);
        bind_i64(p, 2, turns[i]);
        while (step(p) == DB_ROW)
            gone.push_back(col_i64(p, 0));
    }
    if (!gone.empty())
    {
        std::sort(gone.begin(), gone.end());
        char tag[24];
        snprintf(tag, sizeof tag, QML_SQL_ARCHIVE_TAG_FMT, QML_CAST(unsigned long long, id->hash));
        std::vector<std::pair<int64_t, int64_t>> hit;        // search rows holding a forgotten position
        {
            stmt_t p(m, QML_SQL_FORGET_FTS_RANGES);
            bind_text(p, 1, tag);
            while (step(p) == DB_ROW)
            {
                const int64_t a0 = col_i64(p, 0), a1 = a0 + col_i64(p, 1);
                auto it = std::lower_bound(gone.begin(), gone.end(), a0);
                if (it != gone.end() && *it < a1)
                    hit.emplace_back(a0, a1);
            }
        }
        for (size_t i = 0; i < n && r == QML_OK; i++)
        {
            stmt_t d(m, QML_SQL_FORGET_ARCHIVE_DELETE);
            bind_i64(d, 1, oh);
            bind_i64(d, 2, turns[i]);
            r = step_done(m, d, "forget archive");
        }
        for (size_t i = 0; i < gone.size() && r == QML_OK; i++)
        {
            stmt_t d(m, QML_SQL_FORGET_ARCHIVE_VEC_DELETE);
            bind_i64(d, 1, oh);
            bind_i64(d, 2, gone[i]);
            r = step_done(m, d, "forget archive vector");
        }
        for (size_t i = 0; i < hit.size() && r == QML_OK; i++)
        {
            stmt_t d(m, QML_SQL_FORGET_FTS_DELETE);
            bind_text(d, 1, tag);
            bind_i64(d, 2, hit[i].first);
            r = step_done(m, d, "forget archive fts");
            if (r == QML_OK)
                r = forget_reindex(m, oh, tag, hit[i].first, hit[i].second, text_fn, user);
        }
        if (r != QML_OK)
            return r;
    }
    for (size_t i = 0; i < n_mem && r == QML_OK; i++)
    {
        stmt_t f(m, QML_SQL_FORGET_MEMORY_FTS_DELETE);
        bind_i64(f, 1, oh);
        bind_i64(f, 2, mem_turns[i]);
        r = step_done(m, f, "forget memory fts");
        if (r != QML_OK)
            break;
        stmt_t d(m, QML_SQL_FORGET_MEMORY_DELETE);
        bind_i64(d, 1, oh);
        bind_i64(d, 2, mem_turns[i]);
        r = step_done(m, d, "forget memory");
        if (r != QML_OK)
            break;
        stmt_t g(m, QML_SQL_FORGET_RIG_SEGMENT_DELETE);
        bind_i64(g, 1, oh);
        bind_i64(g, 2, mem_turns[i]);
        r = step_done(m, g, "forget segments");
    }
    for (size_t i = 0; r == QML_OK && i < n; i++)
    {
        stmt_t g(m, QML_SQL_FORGET_IMAGE_DELETE);              // the forgotten turns' images
        bind_i64(g, 1, oh);
        bind_i64(g, 2, turns[i]);
        r = step_done(m, g, "forget images");
    }
    if (r != QML_OK)
        return r;
    stmt_t c(m, QML_SQL_CONV_DELETE);
    bind_i64(c, 1, oh);
    if ((r = step_done(m, c, "forget conv")) != QML_OK || !clear_title)
        return r;
    stmt_t t(m, QML_SQL_SESSION_DEL_TITLE);
    bind_i64(t, 1, oh);
    return step_done(m, t, "forget title");
}

//------------------------------------------------------------
//Func : mo_block_delete_archive
//  in: m — backend; owner_hash — session
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_block_delete_archive(qml_meta_backend_t * m, uint64_t owner_hash)
{
    stmt_t d(m, QML_SQL_BLOCK_DELETE_ARCHIVE);
    bind_i64(d, 1, i64(owner_hash));
    return step_done(m, d, "block delete archive");
}

//------------------------------------------------------------
//Func : mo_seg_mac_put
//the MAC record of a segment (inside the facade's READY transaction)
//  in: m — backend; key — segment; mac, n — record (NULL / 0 = none)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_seg_mac_put(qml_meta_backend_t * m, const qml_seg_key_t * key, const void * mac, size_t n)
{
    stmt_t p(m, QML_SQL_SEG_MAC_PUT);
    if (mac && n)
        bind_blob(p, 1, mac, n);
    else
        bind_null(p, 1);
    bind_i64(p, 2, i64(key->owner_hash));
    bind_i64(p, 3, key->seg_id);
    return step_done(m, p, "segment mac");
}

//------------------------------------------------------------
//Func : mo_seg_mac_get
//  in: m — backend; key — segment; out (out) — malloc'd record, NULL when the segment has none; n (out)
// out: QML_OK, QML_ERR_NOT_FOUND (no segment), QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_seg_mac_get(qml_meta_backend_t * m, const qml_seg_key_t * key, uint8_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    stmt_t p(m, QML_SQL_SEG_MAC_GET);
    bind_i64(p, 1, i64(key->owner_hash));
    bind_i64(p, 2, key->seg_id);
    if (step(p) != DB_ROW)
        return QML_ERR_NOT_FOUND;
    const size_t k = QML_CAST(size_t, col_bytes(p, 0));
    if (!k)
        return QML_OK;
    *out = QML_PTR_CAST(uint8_t *, malloc(k));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    memcpy(*out, col_blob(p, 0), k);
    *n = k;
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_audit_head
//one link of the audit chain: the last one, or the one at a sequence number
//  in: m — backend; at — sequence (< 0 = the last); seq (out); hash (out, 32 bytes)
// out: QML_OK, QML_ERR_NOT_FOUND (empty chain / no such record)
//------------------------------------------------------------
qml_status_t mo_audit_head(qml_meta_backend_t * m, int64_t at, int64_t * seq, uint8_t hash[32])
{
    stmt_t p(m, at < 0 ? QML_SQL_AUDIT_LAST : QML_SQL_AUDIT_AT);
    if (at >= 0)
        bind_i64(p, 1, at);
    if (step(p) != DB_ROW || col_bytes(p, 1) != 32)
        return QML_ERR_NOT_FOUND;
    *seq = col_i64(p, 0);
    memcpy(hash, col_blob(p, 1), 32);
    return QML_OK;
}

//------------------------------------------------------------
//Func : row_at
//the first row of a table at or after a position
//  in: m; owner_hash; kind — 0 log, 1 archive; pos; at (out) — its position; turn (out)
// out: true when there is one
//------------------------------------------------------------
bool row_at(qml_meta_backend_t * m, uint64_t owner_hash, int kind, int64_t pos, int64_t * at, int64_t * turn)
{
    stmt_t p(m, kind ? QML_SQL_ARCHIVE_ROW_AT : QML_SQL_LOG_ROW_AT);
    bind_i64(p, 1, i64(owner_hash));
    bind_i64(p, 2, pos);
    if (step(p) != DB_ROW)
        return false;
    *at = col_i64(p, 0);
    *turn = col_i64(p, 1);
    return true;
}

//------------------------------------------------------------
//Func : row_last
//  in: m; owner_hash; kind; at (out); turn (out)
// out: true when the table holds rows of the session
//------------------------------------------------------------
bool row_last(qml_meta_backend_t * m, uint64_t owner_hash, int kind, int64_t * at, int64_t * turn)
{
    stmt_t p(m, kind ? QML_SQL_ARCHIVE_LAST : QML_SQL_LOG_LAST);
    bind_i64(p, 1, i64(owner_hash));
    if (step(p) != DB_ROW)
        return false;
    *at = col_i64(p, 0);
    *turn = col_i64(p, 1);
    return true;
}

//------------------------------------------------------------
//Func : first_pos_of
//the first position whose turn number is at least `turn` (end + 1 when none): binary search over positions, each
//probe one primary-key lookup
//  in: m; owner_hash; kind; turn; end — the last position
// out: position
//------------------------------------------------------------
int64_t first_pos_of(qml_meta_backend_t * m, uint64_t owner_hash, int kind, int64_t turn, int64_t end)
{
    int64_t lo = 0, hi = end + 1;                              // answer in [lo, hi]
    while (lo < hi)
    {
        const int64_t mid = lo + (hi - lo) / 2;
        int64_t at = 0;
        int64_t t = 0;
        if (!row_at(m, owner_hash, kind, mid, &at, &t))
        {
            hi = mid;
            continue;
        }
        if (t >= turn)
            hi = mid;
        else
            lo = at + 1;
    }
    return lo;
}

//------------------------------------------------------------
//Func : mo_turn_span
//  in: m; owner_hash; kind; first (out); last (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_turn_span(qml_meta_backend_t * m, uint64_t owner_hash, int kind, int64_t * first, int64_t * last)
{
    int64_t at = 0;
    if (!row_at(m, owner_hash, kind, 0, &at, first) || !row_last(m, owner_hash, kind, &at, last))
        return QML_ERR_NOT_FOUND;
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_turn_rows
//  in: m; owner_hash; kind; lo, hi — turns; out (out), out_n (out) — rows (malloc'd; pos = position / arch_seq)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t mo_turn_rows(qml_meta_backend_t * m, uint64_t owner_hash, int kind, int64_t lo, int64_t hi, qml_token_rec_t ** out,
                          size_t * out_n)
{
    *out = nullptr;
    *out_n = 0;
    std::vector<qml_token_rec_t> v;
    int64_t end = 0;
    int64_t lt = 0;
    if (lo <= hi && row_last(m, owner_hash, kind, &end, &lt))
    {
        const int64_t a = first_pos_of(m, owner_hash, kind, lo, end), b = first_pos_of(m, owner_hash, kind, hi + 1, end);
        stmt_t p(m, kind ? QML_SQL_ARCHIVE_RANGE : QML_SQL_LOG_RANGE);
        bind_i64(p, 1, i64(owner_hash));
        bind_i64(p, 2, a);
        bind_i64(p, 3, b);
        while (step(p) == DB_ROW)
        {
            qml_token_rec_t r;
            memset(&r, 0, sizeof r);
            r.pos = QML_CAST(int32_t, col_i64(p, 0));
            r.token_id = col_int(p, 1);
            r.turn_no = col_i64(p, 2);
            r.role = QML_CAST(uint8_t, col_int(p, 3));
            if (!kind)
                r.flags = QML_CAST(uint8_t, col_int(p, 4));
            v.push_back(r);
        }
    }
    *out_n = v.size();
    *out = QML_PTR_CAST(qml_token_rec_t *, malloc(sizeof(qml_token_rec_t) * (v.size() ? v.size() : 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!v.empty())
        memcpy(*out, v.data(), sizeof(qml_token_rec_t) * v.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_turn_near
//  in: m; owner_hash; kind; turn; dir — < 0 the nearest turn below it, > 0 above it; found (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t mo_turn_near(qml_meta_backend_t * m, uint64_t owner_hash, int kind, int64_t turn, int dir, int64_t * found)
{
    int64_t end = 0, at = 0;
    int64_t t = 0;
    if (!row_last(m, owner_hash, kind, &end, &t))
        return QML_ERR_NOT_FOUND;
    if (dir > 0)
    {
        if (!row_at(m, owner_hash, kind, first_pos_of(m, owner_hash, kind, turn + 1, end), &at, &t))
            return QML_ERR_NOT_FOUND;
        *found = t;
        return QML_OK;
    }
    stmt_t p(m, kind ? QML_SQL_ARCHIVE_ROW_BEFORE : QML_SQL_LOG_ROW_BEFORE);
    bind_i64(p, 1, i64(owner_hash));
    bind_i64(p, 2, first_pos_of(m, owner_hash, kind, turn, end));
    if (step(p) != DB_ROW)
        return QML_ERR_NOT_FOUND;
    *found = col_i64(p, 1);
    return QML_OK;
}

//------------------------------------------------------------
//Func : mo_rig_time_rows
//  in: m — backend; owner_hash — session; from_us, to_us — created_us range; max — rows
//  in: mem_ids, turn_no, created_us (out) — max each; n (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_time_rows(qml_meta_backend_t * m, uint64_t owner_hash, int64_t from_us, int64_t to_us, int max, int64_t * mem_ids,
                              int64_t * turn_no, int64_t * created_us, int * n)
{
    *n = 0;
    stmt_t p(m, QML_SQL_MEMORY_BY_TIME);
    bind_i64(p, 1, i64(owner_hash));
    bind_i64(p, 2, from_us);
    bind_i64(p, 3, to_us);
    bind_i64(p, 4, max);
    int rc = DB_DONE;
    while (*n < max && (rc = step(p)) == DB_ROW)
    {
        mem_ids[*n] = col_i64(p, 0), turn_no[*n] = col_i64(p, 1), created_us[*n] = col_i64(p, 2);
        (*n)++;
    }
    return rc == DB_ROW || rc == DB_DONE ? QML_OK : db_err(m, "memory by time");
}

//------------------------------------------------------------
//Func : mo_rig_segments
//  in: m — backend; owner_hash — session; label; max — rows
//  in: values (out) — max, malloc'd strings the caller frees; first_turn, first_us (out) — max each; n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_segments(qml_meta_backend_t * m, uint64_t owner_hash, const char * label, int max, char ** values,
                             int64_t * first_turn, int64_t * first_us, int * n)
{
    *n = 0;
    stmt_t p(m, QML_SQL_RIG_SEGMENTS);
    bind_i64(p, 1, i64(owner_hash));
    bind_text(p, 2, label);
    bind_i64(p, 3, max);
    int rc = DB_DONE;
    while (*n < max && (rc = step(p)) == DB_ROW)
    {
        const char * v = col_text(p, 0);
        if (!(values[*n] = strdup(v ? v : "")))
        {
            for (int i = 0; i < *n; i++)
                free(values[i]);
            *n = 0;
            return QML_ERR_NO_MEMORY;
        }
        first_turn[*n] = col_i64(p, 1), first_us[*n] = col_i64(p, 2);
        (*n)++;
    }
    return rc == DB_ROW || rc == DB_DONE ? QML_OK : db_err(m, "segments");
}

//------------------------------------------------------------
//Func : mo_images
//  in: m — backend; owner_hash — session; max — rows
//  in: turn_no, row0, n_rows, nx, ny, attach_ids (out) — max each (attach_ids malloc'd, the caller frees); n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_images(qml_meta_backend_t * m, uint64_t owner_hash, int max, int64_t * turn_no, int64_t * row0, uint32_t * n_rows,
                       uint32_t * nx, uint32_t * ny, char ** attach_ids, int * n)
{
    *n = 0;
    stmt_t p(m, QML_SQL_IMAGES);
    bind_i64(p, 1, i64(owner_hash));
    int rc = DB_DONE;
    while (*n < max && (rc = step(p)) == DB_ROW)
    {
        const char * v = col_text(p, 5);
        if (!(attach_ids[*n] = strdup(v ? v : "")))
        {
            for (int i = 0; i < *n; i++)
                free(attach_ids[i]);
            *n = 0;
            return QML_ERR_NO_MEMORY;
        }
        turn_no[*n] = col_i64(p, 0), row0[*n] = col_i64(p, 1);
        n_rows[*n] = QML_CAST(uint32_t, col_i64(p, 2)), nx[*n] = QML_CAST(uint32_t, col_i64(p, 3)), ny[*n] = QML_CAST(uint32_t, col_i64(p, 4));
        (*n)++;
    }
    return rc == DB_ROW || rc == DB_DONE ? QML_OK : db_err(m, "images");
}

//------------------------------------------------------------
//Func : mo_image_put
//  in: m — backend; owner_hash — session; turn_no, row0, n_rows, nx, ny, attach_id — the image
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_image_put(qml_meta_backend_t * m, uint64_t owner_hash, int64_t turn_no, int64_t row0, uint32_t n_rows, uint32_t nx, uint32_t ny,
                          const char * attach_id)
{
    stmt_t p(m, QML_SQL_IMAGE_PUT);
    bind_i64(p, 1, i64(owner_hash));
    bind_i64(p, 2, turn_no);
    bind_i64(p, 3, row0);
    bind_i64(p, 4, n_rows);
    bind_i64(p, 5, nx);
    bind_i64(p, 6, ny);
    bind_text(p, 7, attach_id);
    return step_done(m, p, "image put");
}

//------------------------------------------------------------
//Func : mo_rig_segment_put
//  in: m — backend; owner_hash — session; label, value; turn_no, created_us — the row that names them
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t mo_rig_segment_put(qml_meta_backend_t * m, uint64_t owner_hash, const char * label, const char * value, int64_t turn_no,
                                int64_t created_us)
{
    stmt_t p(m, QML_SQL_RIG_SEGMENT_PUT);
    bind_i64(p, 1, i64(owner_hash));
    bind_text(p, 2, label);
    bind_text(p, 3, value);
    bind_i64(p, 4, turn_no);
    bind_i64(p, 5, created_us);
    return step_done(m, p, "segment put");
}
