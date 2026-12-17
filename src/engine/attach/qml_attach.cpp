// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/attach/qml_attach.cpp — files attached to chats (see qml_attach.h)

#include "engine/attach/qml_attach.h"
#include "engine/attach/qml_attach_sql.h"
#include "common/qml_common.h"
#include "security/qml_secret.h"

#include <openssl/crypto.h>
#include <sqlite3.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <mutex>
#include <unistd.h>

//------------------------------------------------------------
//Type : qml_attach — database and file directory
//------------------------------------------------------------
struct qml_attach
{
    sqlite3 *   db = nullptr;
    std::string dir;            // <store>/attachments
    std::mutex  quota_mu;       // an upload's limit check and its row, under a tenant limit
    std::mutex  num_mu;         // the file number counter (seq_next: two statements)
    qml_keyring_t * kr = nullptr;                          // encryption at rest (qml_attach_set_crypto)
    int (*encrypts)(void * user, const char * tenant) = nullptr;
    void *      enc_user = nullptr;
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
//Func : io_err
//  in: a; what
// out: QML_ERR_IO with SQLite's message
//------------------------------------------------------------
qml_status_t io_err(qml_attach_t * a, const char * what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_IO), "attachments: %s: %s", what, a->db ? sqlite3_errmsg(a->db) : "no database");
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
//Func : owner_ok
//  in: who; m — row
// out: true when who may read it: the owner (an agent principal: its agent's), or a service of the tenant
//------------------------------------------------------------
bool owner_ok(const qml_principal_t * who, const qml_attach_meta_t & m)
{
    if (m.tenant != who->tenant_id)
        return false;
    if (who->role == QML_PRINCIPAL_SERVICE)
        return true;
    if (m.user != who->user_id)
        return false;
    return !who->agent_id[0] || m.agent == who->agent_id;
}

//------------------------------------------------------------
//Func : file_of
//  in: a; id
// out: path of the attachment's bytes
//------------------------------------------------------------
std::string file_of(const qml_attach_t * a, const std::string & id)
{
    return a->dir + "/" + id;
}

//------------------------------------------------------------
//Func : id_ok
//  in: id
// out: true for "att_" + 16 lowercase hex digits (no path characters)
//------------------------------------------------------------
bool id_ok(const std::string & id)
{
    return id.size() == 20 && id.compare(0, 4, "att_") == 0 && id.find_first_not_of("0123456789abcdef", 4) == std::string::npos;
}

//------------------------------------------------------------
//Func : row_of
//reads the row of QML_ATT_SQL_GET
//  in: a; id; m (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t row_of(qml_attach_t * a, const std::string & id, qml_attach_meta_t * m)
{
    if (!id_ok(id))
        return QML_ERR_NOT_FOUND;
    stmt_t p(a->db, QML_ATT_SQL_GET);
    sqlite3_bind_text(p, 1, id.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_ROW)
        return QML_ERR_NOT_FOUND;
    m->id = id;
    m->tenant = col(p, 0);
    m->user = col(p, 1);
    m->agent = col(p, 2);
    m->chat_id = col(p, 3);
    m->name = col(p, 4);
    m->mime = col(p, 5);
    m->bytes = QML_CAST(uint64_t, sqlite3_column_int64(p, 6));
    m->sha256 = col(p, 7);
    m->created = sqlite3_column_int64(p, 8);
    m->has_text = sqlite3_column_int(p, 9) != 0;
    m->tags = col(p, 10);
    m->description = col(p, 11);
    m->updated = sqlite3_column_int64(p, 12);
    m->text_bytes = QML_CAST(uint64_t, sqlite3_column_int64(p, 13));
    m->index_state = col(p, 14);
    m->index_chunks = QML_CAST(uint32_t, sqlite3_column_int64(p, 15));
    m->index_at = sqlite3_column_int64(p, 16);
    m->index_error = col(p, 17);
    m->scope = col(p, 18).empty() ? "user" : col(p, 18);
    m->num = QML_CAST(uint32_t, sqlite3_column_int64(p, 19));
    m->encrypted = sqlite3_column_int(p, 20) != 0;
    return QML_OK;
}

//------------------------------------------------------------
//Func : is_admin
//  in: who; tenant
// out: true for root, or a tenant administrator of that tenant
//------------------------------------------------------------
bool is_admin(const qml_principal_t * who, const std::string & tenant)
{
    return who->role == QML_PRINCIPAL_ROOT || (who->role == QML_PRINCIPAL_TENANT && tenant == who->tenant_id);
}

//------------------------------------------------------------
//Func : member_of
//  in: a; tenant; user
// out: -1 not a member (or no member list), 0 a reader, 1 a writer; *any (out, may be NULL) = the tenant has a list
//------------------------------------------------------------
int member_of(qml_attach_t * a, const std::string & tenant, const std::string & user, bool * any)
{
    if (any)
    {
        stmt_t c(a->db, QML_ATT_SQL_MEMBERS);
        sqlite3_bind_text(c, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
        *any = sqlite3_step(c) == SQLITE_ROW;
    }
    stmt_t p(a->db, QML_ATT_SQL_MEMBER_GET);
    sqlite3_bind_text(p, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, user.c_str(), -1, SQLITE_TRANSIENT);
    return sqlite3_step(p) == SQLITE_ROW ? (sqlite3_column_int(p, 0) ? 1 : 0) : -1;
}

//------------------------------------------------------------
//Func : can_read
//  in: a; who; m
// out: user files: owner_ok; tenant files: root, the tenant's administrators and services, and its users (only the
//      members when the tenant has a member list)
//------------------------------------------------------------
bool can_read(qml_attach_t * a, const qml_principal_t * who, const qml_attach_meta_t & m)
{
    if (m.scope != "tenant")
        return owner_ok(who, m);
    if (who->role == QML_PRINCIPAL_ROOT)
        return true;
    if (m.tenant != who->tenant_id)
        return false;
    if (who->role == QML_PRINCIPAL_TENANT || who->role == QML_PRINCIPAL_SERVICE)
        return true;
    bool any = false;
    const int k = member_of(a, m.tenant, who->user_id, &any);
    return !any || k >= 0;
}

//------------------------------------------------------------
//Func : tenant_writer
//  in: a; who; tenant
// out: true when who may add or change the tenant's shared files: its administrators, root, members with write
//------------------------------------------------------------
bool tenant_writer(qml_attach_t * a, const qml_principal_t * who, const std::string & tenant)
{
    return is_admin(who, tenant) || (tenant == who->tenant_id && who->role == QML_PRINCIPAL_USER &&
                                     member_of(a, tenant, who->user_id, nullptr) == 1);
}

//------------------------------------------------------------
//Func : log_put
//one change of the library (att_log); failures are not the caller's (best effort)
//  in: a; who — actor; action; m — the file; detail
// out: none
//------------------------------------------------------------
void log_put(qml_attach_t * a, const qml_principal_t * who, const char * action, const qml_attach_meta_t & m, const std::string & detail)
{
    stmt_t p(a->db, QML_ATT_SQL_LOG_PUT);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    const std::string actor = std::string(who->tenant_id) + "::" + who->user_id;
    sqlite3_bind_int64(p, 1, QML_CAST(int64_t, ts.tv_sec) * 1000000 + ts.tv_nsec / 1000);
    sqlite3_bind_text(p, 2, (m.tenant.empty() ? std::string(who->tenant_id) : m.tenant).c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, actor.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 4, action, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 5, m.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 6, m.scope == "tenant" ? "" : m.user.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 7, detail.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(p);
}

//------------------------------------------------------------
//Func : tags_norm
//  in: t — comma-separated tags as given
// out: the tags trimmed, empty ones and commas inside dropped, at most 32 of 40 characters each
//------------------------------------------------------------
std::string tags_norm(const std::string & t)
{
    std::string o;
    int n = 0;
    size_t a = 0;
    while (a <= t.size() && n < 32)
    {
        size_t b = t.find(',', a);
        if (b == std::string::npos)
            b = t.size();
        std::string x = t.substr(a, b - a);
        while (!x.empty() && isspace(QML_CAST(unsigned char, x.front())))
            x.erase(0, 1);
        while (!x.empty() && isspace(QML_CAST(unsigned char, x.back())))
            x.pop_back();
        if (!x.empty() && x.size() <= 40)
        {
            o += (o.empty() ? "" : ",") + x;
            n++;
        }
        a = b + 1;
    }
    return o;
}
} // namespace

//------------------------------------------------------------
//Func : qml_attach_sniff
//  in: data, n; name
// out: MIME type
//------------------------------------------------------------
std::string qml_attach_sniff(const void * data, size_t n, const std::string & name)
{
    const uint8_t * b = QML_PTR_CAST(const uint8_t *, data);
    auto starts = [&](const char * sig, size_t len, size_t off = 0) { return n >= off + len && memcmp(b + off, sig, len) == 0; };
    if (starts("\x89PNG\r\n\x1a\n", 8))
        return "image/png";
    if (starts("\xff\xd8\xff", 3))
        return "image/jpeg";
    if (starts("GIF87a", 6) || starts("GIF89a", 6))
        return "image/gif";
    if (starts("RIFF", 4) && starts("WEBP", 4, 8))
        return "image/webp";
    if (starts("II*\0", 4) || starts("MM\0*", 4))
        return "image/tiff";
    if (starts("BM", 2))
        return "image/bmp";
    if (starts("%PDF-", 5))
        return "application/pdf";
    std::string ext;
    const size_t dot = name.rfind('.');
    if (dot != std::string::npos)
        for (size_t i = dot + 1; i < name.size(); i++)
            ext.push_back(QML_CAST(char, tolower(QML_CAST(unsigned char, name[i]))));
    if (starts("PK\x03\x04", 4))
        return ext == "docx" ? "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
               : ext == "pptx" ? "application/vnd.openxmlformats-officedocument.presentationml.presentation"
               : ext == "xlsx" ? "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                               : "application/zip";
    // text: valid UTF-8 without NUL
    size_t i = 0;
    while (i < n)
    {
        const uint8_t c = b[i];
        size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!len || c == 0 || i + len > n)
            return "application/octet-stream";
        for (size_t k = 1; k < len; k++)
            if ((b[i + k] & 0xC0) != 0x80)
                return "application/octet-stream";
        i += len;
    }
    return ext == "html" || ext == "htm" ? "text/html" : ext == "md" ? "text/markdown" : ext == "csv" ? "text/csv" : "text/plain";
}

namespace
{
//------------------------------------------------------------
//Func : ad_of
//associated data of an encrypted file's chunks (part 0) or its kept text (part 1): the attachment's hash, so a chunk
//moved to another file or part fails the tag check
//  in: id — attachment id; part
// out: associated data
//------------------------------------------------------------
qml_aead_ad_t ad_of(const std::string & id, uint32_t part)
{
    qml_aead_ad_t ad;
    memset(&ad, 0, sizeof ad);
    ad.owner_hash = qml_fnv1a64(QML_FNV1A64_INIT, id.data(), id.size());
    ad.seg_id = part;
    return ad;
}

//------------------------------------------------------------
//Func : dek_of
//the plaintext DEK of an encrypted file
//  in: a; id; dek (out)
// out: QML_OK, QML_ERR_NOT_FOUND (plain file), QML_ERR_UNSUPPORTED (no keyring), keyring errors
//------------------------------------------------------------
qml_status_t dek_of(qml_attach_t * a, const std::string & id, uint8_t dek[QML_DEK_BYTES])
{
    stmt_t p(a->db, QML_ATT_SQL_DEK);
    sqlite3_bind_text(p, 1, id.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_ROW)
        return QML_ERR_NOT_FOUND;
    if (!a->kr)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_UNSUPPORTED), "attachment %s is encrypted and this server has no KEK", id.c_str());
    qml_session_key_t key;
    if (sqlite3_column_bytes(p, 0) != QML_CAST(int, sizeof key))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INTEGRITY), "attachment %s: key row", id.c_str());
    memcpy(&key, sqlite3_column_blob(p, 0), sizeof key);
    return qml_keyring_unwrap(a->kr, &key, dek);
}

//------------------------------------------------------------
//Func : open_payload
//plaintext of an encrypted payload (chunks of QML_ENC_CHUNK_BYTES, the last shorter)
//  in: dek; ad — base; enc, n_enc — stored bytes; out (out)
// out: QML_OK, QML_ERR_INTEGRITY
//------------------------------------------------------------
qml_status_t open_payload(const uint8_t dek[QML_DEK_BYTES], qml_aead_ad_t ad, const uint8_t * enc, uint64_t n_enc, std::string * out)
{
    const uint64_t n = qml_runner_size(n_enc);
    if (n_enc && !n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INTEGRITY), "attachment: encrypted size");
    out->resize(n);
    uint64_t at = 0, wr = 0;
    for (uint32_t k = 0; at < n_enc; k++)
    {
        const uint64_t c = std::min<uint64_t>(QML_ENC_CHUNK_BYTES, n_enc - at);
        ad.chunk_index = k;
        qml_status_t r = qml_decrypt_chunk(dek, &ad, enc + at, c, n ? &(*out)[wr] : nullptr, c - QML_ENC_OVERHEAD);
        if (r != QML_OK)
            return r;
        at += c;
        wr += c - QML_ENC_OVERHEAD;
    }
    return QML_OK;
}
} // namespace

namespace
{
//------------------------------------------------------------
//Func : seq_next
//the tenant's next file number (counter up by one)
//  in: a; tenant
// out: the number, 0 on a database error
//------------------------------------------------------------
uint32_t seq_next(qml_attach_t * a, const std::string & tenant)
{
    std::lock_guard<std::mutex> lk(a->num_mu);
    {
        stmt_t p(a->db, QML_ATT_SQL_SEQ_NEXT);
        sqlite3_bind_text(p, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(p) != SQLITE_DONE)
            return 0;
    }
    stmt_t g(a->db, QML_ATT_SQL_SEQ_GET);
    sqlite3_bind_text(g, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
    return sqlite3_step(g) == SQLITE_ROW ? QML_CAST(uint32_t, sqlite3_column_int64(g, 0)) : 0;
}

//------------------------------------------------------------
//Func : number_rows
//rows without a file number (attachments.db before labels) get one, tenant by tenant in upload order
//  in: a
// out: false on a database error
//------------------------------------------------------------
bool number_rows(qml_attach_t * a)
{
    std::vector<std::pair<std::string, std::string>> rows;
    {
        stmt_t p(a->db, QML_ATT_SQL_UNNUMBERED);
        while (sqlite3_step(p) == SQLITE_ROW)
            rows.emplace_back(col(p, 0), col(p, 1));
    }
    if (rows.empty())
        return true;
    sqlite3_exec(a->db, QML_ATT_SQL_BEGIN, nullptr, nullptr, nullptr);
    bool ok = true;
    for (const auto & r : rows)
    {
        const uint32_t n = seq_next(a, r.second);
        stmt_t u(a->db, QML_ATT_SQL_NUM_SET);
        sqlite3_bind_int64(u, 1, n);
        sqlite3_bind_text(u, 2, r.first.c_str(), -1, SQLITE_TRANSIENT);
        ok = ok && n && sqlite3_step(u) == SQLITE_DONE;
    }
    sqlite3_exec(a->db, ok ? QML_ATT_SQL_COMMIT : QML_ATT_SQL_ROLLBACK, nullptr, nullptr, nullptr);
    return ok;
}

} // namespace

//------------------------------------------------------------
//Func : qml_attach_open
//  in: dir; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_attach_open(const char * dir, qml_attach_t ** out)
{
    *out = nullptr;
    qml_attach_t * a = new qml_attach;
    a->dir = std::string(dir) + "/attachments";
    if (mkdir(a->dir.c_str(), 0700) != 0 && errno != EEXIST)
    {
        delete a;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_IO), "attachments: cannot make %s", dir);
    }
    const std::string db = std::string(dir) + "/attachments.db";
    if (sqlite3_open_v2(db.c_str(), &a->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK ||
        sqlite3_exec(a->db, QML_ATT_DDL_ALL, nullptr, nullptr, nullptr) != SQLITE_OK)
    {
        const qml_status_t r = io_err(a, "open");
        qml_attach_close(a);
        return r;
    }
    sqlite3_exec(a->db, "PRAGMA secure_delete = ON;", nullptr, nullptr, nullptr);   // deleted rows overwritten on disk (an SQLite built without SQLITE_SECURE_DELETE keeps them in free pages: RTX A6000 2026-12-15)
    // columns added later: each on its own, an existing column ignored (older attachments.db)
    static const char * const k_cols[] = QML_ATT_DDL_COLUMNS;
    for (const char * c : k_cols)
        sqlite3_exec(a->db, c, nullptr, nullptr, nullptr);
    sqlite3_busy_timeout(a->db, 5000);
    // file numbers (labels FILE-n): rows of an older db get theirs in upload order, after the tenant's last one
    if (sqlite3_exec(a->db, QML_ATT_DDL_NUM, nullptr, nullptr, nullptr) != SQLITE_OK || !number_rows(a))
    {
        const qml_status_t r = io_err(a, "file numbers");
        qml_attach_close(a);
        return r;
    }
    *out = a;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_close
//  in: a
// out: none
//------------------------------------------------------------
void qml_attach_close(qml_attach_t * a)
{
    if (!a)
        return;
    sqlite3_close(a->db);
    delete a;
}

//------------------------------------------------------------
//Func : qml_attach_put
//  in: a; who; chat_id; name; mime; data, n; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_put(qml_attach_t * a, const qml_principal_t * who, const std::string & chat_id, const std::string & name,
                            const std::string & mime, const void * data, size_t n, qml_attach_meta_t * out, const std::string & scope)
{
    if (scope != "user" && scope != "tenant")
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "attachment: scope user or tenant");
    if (scope == "tenant" && !tenant_writer(a, who, who->tenant_id))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "attachment: tenant files need a tenant administrator or a member with write");
    if (!n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "attachment: empty file");
    if (name.empty() || name.size() > 200 || name.find('/') != std::string::npos || chat_id.size() > 200)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "attachment: a file name of 1..200 characters without '/'");
    qml_attach_meta_t m;
    uint8_t rnd[8];
    qml_secret_random(rnd, sizeof rnd);
    char id[24] = "att_";
    for (int i = 0; i < 8; i++)
        snprintf(id + 4 + 2 * i, 3, "%02x", rnd[i]);
    m.id = id;
    m.tenant = who->tenant_id;
    m.user = who->user_id;
    m.agent = who->agent_id;
    m.chat_id = chat_id;
    m.scope = scope;
    m.name = name;
    m.mime = mime.empty() || mime == "application/octet-stream" ? qml_attach_sniff(data, n, name) : mime.substr(0, mime.find(';'));
    m.bytes = n;
    m.created = time(nullptr);
    qml_sha256_t * h = qml_sha256_new();
    qml_sha256_update(h, data, n);
    uint8_t d[32];
    qml_sha256_final(h, d);
    char hx[65];
    for (int i = 0; i < 32; i++)
        snprintf(hx + 2 * i, 3, "%02x", d[i]);
    m.sha256 = hx;
    {
        // the same bytes of the same owner: that attachment (clients send a whole conversation again)
        stmt_t f(a->db, QML_ATT_SQL_FIND);
        sqlite3_bind_text(f, 1, m.tenant.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f, 2, m.user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f, 3, m.agent.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f, 4, m.sha256.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f, 5, scope.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(f) == SQLITE_ROW && row_of(a, col(f, 0), out) == QML_OK)
            return QML_OK;
    }
    // a tenant limit: the check and the row under one lock (two uploads do not pass it together)
    uint64_t max_t = 0, max_u = 0;
    qml_attach_quota_get(a, m.tenant, &max_t, &max_u);
    std::unique_lock<std::mutex> ql(a->quota_mu, std::defer_lock);
    if (max_t || max_u)
    {
        ql.lock();
        const uint64_t used_t = max_t ? qml_attach_usage(a, m.tenant, "") : 0;
        if (max_t && used_t + n > max_t)
            return qml_error_set(QML_ERR_QUOTA, "attachment: the tenant's files would take %llu bytes, over max_attach_bytes %llu",
                                 QML_CAST(unsigned long long, used_t + n), QML_CAST(unsigned long long, max_t));
        const uint64_t used_u = max_u && scope == "user" ? qml_attach_usage(a, m.tenant, m.user) : 0;
        if (max_u && scope == "user" && used_u + n > max_u)
            return qml_error_set(QML_ERR_QUOTA, "attachment: your files would take %llu bytes, over max_attach_bytes_user %llu",
                                 QML_CAST(unsigned long long, used_u + n), QML_CAST(unsigned long long, max_u));
    }
    // a tenant that encrypts at rest: the file under a new DEK of its own, wrapped by the KEK (the row keeps it)
    std::vector<uint8_t> sealed;
    qml_session_key_t key;
    memset(&key, 0, sizeof key);
    const bool enc = a->encrypts && a->encrypts(a->enc_user, m.tenant.c_str());
    if (enc)
    {
        if (!a->kr)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_UNSUPPORTED), "attachment: the tenant encrypts at rest and this server has no KEK");
        uint8_t dek[QML_DEK_BYTES];
        qml_status_t r = qml_keyring_new_key(a->kr, qml_fnv1a64(QML_FNV1A64_INIT, m.id.data(), m.id.size()), &key, dek);
        if (r == QML_OK)
        {
            sealed.resize(qml_enc_size(n));
            const qml_aead_ad_t ad = ad_of(m.id, 0);
            r = qml_encrypt_payload(dek, &ad, data, n, sealed.data(), sealed.size(), 1);
        }
        qml_secret_cleanse(dek, sizeof dek);
        if (r != QML_OK)
            return r;
        m.encrypted = true;
    }
    const uint8_t * wbuf = enc ? sealed.data() : QML_PTR_CAST(const uint8_t *, data);
    const size_t wn = enc ? sealed.size() : n;
    // the bytes first (a row never points to a missing file)
    const std::string path = file_of(a, m.id);
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_IO), "attachment: cannot create %s", path.c_str());
    size_t off = 0;
    while (off < wn)
    {
        const ssize_t w = write(fd, wbuf + off, wn - off);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            break;
        off += QML_CAST(size_t, w);
    }
    const bool ok = off == wn && fdatasync(fd) == 0;
    close(fd);
    if (!ok)
    {
        unlink(path.c_str());
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_IO), "attachment: write failed");
    }
    stmt_t p(a->db, QML_ATT_SQL_INSERT);
    sqlite3_bind_text(p, 1, m.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, m.tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, m.user.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 4, m.agent.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 5, m.chat_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 6, m.name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 7, m.mime.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 8, QML_CAST(int64_t, m.bytes));
    sqlite3_bind_text(p, 9, m.sha256.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 10, m.created);
    sqlite3_bind_text(p, 11, m.scope.c_str(), -1, SQLITE_TRANSIENT);
    m.num = seq_next(a, m.tenant);
    sqlite3_bind_int64(p, 12, m.num);
    if (enc)
        sqlite3_bind_blob(p, 13, &key, QML_CAST(int, sizeof key), SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(p, 13);
    if (!m.num || sqlite3_step(p) != SQLITE_DONE)
    {
        unlink(path.c_str());
        return io_err(a, "insert");
    }
    log_put(a, who, "upload", m, m.name);
    *out = m;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_get
//  in: a; who; id; meta (out); data (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_get(qml_attach_t * a, const qml_principal_t * who, const std::string & id, qml_attach_meta_t * meta,
                            std::string * data)
{
    qml_attach_meta_t m;
    if (row_of(a, id, &m) != QML_OK || !can_read(a, who, m))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_NOT_FOUND), "no attachment %s", id.c_str());
    if (data)
    {
        FILE * f = fopen(file_of(a, id).c_str(), "rb");
        if (!f)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_IO), "attachment %s: file missing", id.c_str());
        const uint64_t stored = m.encrypted ? qml_enc_size(m.bytes) : m.bytes;
        std::string raw;
        std::string & buf = m.encrypted ? raw : *data;
        buf.resize(stored);
        const size_t r = stored ? fread(&buf[0], 1, stored, f) : 0;
        fclose(f);
        if (r != stored)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_IO), "attachment %s: short read", id.c_str());
        if (m.encrypted)
        {
            uint8_t dek[QML_DEK_BYTES];
            qml_status_t st = dek_of(a, id, dek);
            if (st == QML_OK)
                st = open_payload(dek, ad_of(id, 0), QML_PTR_CAST(const uint8_t *, raw.data()), raw.size(), data);
            qml_secret_cleanse(dek, sizeof dek);
            if (st != QML_OK)
                return st;
        }
    }
    *meta = m;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_list
//  in: a; who; chat_id; limit; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_list(qml_attach_t * a, const qml_principal_t * who, const std::string & chat_id, uint32_t limit,
                             std::vector<qml_attach_meta_t> * out)
{
    out->clear();
    stmt_t p(a->db, QML_ATT_SQL_LIST);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, chat_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 4, QML_CAST(int, limit ? limit : 100));
    int rc;
    while ((rc = sqlite3_step(p)) == SQLITE_ROW)
    {
        qml_attach_meta_t m;
        m.id = col(p, 0);
        m.tenant = who->tenant_id;
        m.user = who->user_id;
        m.agent = col(p, 1);
        if (who->agent_id[0] && m.agent != who->agent_id)
            continue;
        m.chat_id = col(p, 2);
        m.name = col(p, 3);
        m.mime = col(p, 4);
        m.bytes = QML_CAST(uint64_t, sqlite3_column_int64(p, 5));
        m.sha256 = col(p, 6);
        m.created = sqlite3_column_int64(p, 7);
        m.has_text = sqlite3_column_int(p, 8) != 0;
        m.num = QML_CAST(uint32_t, sqlite3_column_int64(p, 9));
        out->push_back(m);
    }
    return rc == SQLITE_DONE ? QML_OK : io_err(a, "list");
}

//------------------------------------------------------------
//Func : qml_attach_delete
//  in: a; who; id
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_delete(qml_attach_t * a, const qml_principal_t * who, const std::string & id)
{
    qml_attach_meta_t m;
    if (row_of(a, id, &m) != QML_OK || !can_read(a, who, m))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_NOT_FOUND), "no attachment %s", id.c_str());
    if (!qml_attach_can_write(a, who, m))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "attachment %s: not allowed to delete", id.c_str());
    log_put(a, who, "delete", m, m.name);
    stmt_t p(a->db, QML_ATT_SQL_DELETE);
    sqlite3_bind_text(p, 1, id.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(a, "delete");
    unlink(file_of(a, id).c_str());
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_text_get
//  in: a; id; text (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_attach_text_get(qml_attach_t * a, const std::string & id, std::string * text)
{
    stmt_t p(a->db, QML_ATT_SQL_TEXT_GET);
    sqlite3_bind_text(p, 1, id.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_ROW)
        return QML_ERR_NOT_FOUND;
    uint8_t dek[QML_DEK_BYTES];
    qml_status_t r = dek_of(a, id, dek);
    if (r == QML_ERR_NOT_FOUND)
    {
        *text = col(p, 0);                                     // a plain file
        return QML_OK;
    }
    if (r == QML_OK)
        r = open_payload(dek, ad_of(id, 1), QML_PTR_CAST(const uint8_t *, sqlite3_column_blob(p, 0)), QML_CAST(uint64_t, sqlite3_column_bytes(p, 0)), text);
    qml_secret_cleanse(dek, sizeof dek);
    return r;
}

//------------------------------------------------------------
//Func : qml_attach_text_put
//  in: a; id; text
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_attach_text_put(qml_attach_t * a, const std::string & id, const std::string & text)
{
    stmt_t p(a->db, QML_ATT_SQL_TEXT_PUT);
    // an encrypted file's text under its DEK (part 1)
    uint8_t dek[QML_DEK_BYTES];
    qml_status_t r = dek_of(a, id, dek);
    std::vector<uint8_t> sealed;
    if (r == QML_OK)
    {
        sealed.resize(qml_enc_size(text.size()));
        const qml_aead_ad_t ad = ad_of(id, 1);
        r = qml_encrypt_payload(dek, &ad, text.data(), text.size(), sealed.data(), sealed.size(), 1);
    }
    qml_secret_cleanse(dek, sizeof dek);
    if (r != QML_OK && r != QML_ERR_NOT_FOUND)
        return r;
    if (r == QML_OK)
        sqlite3_bind_blob(p, 1, sealed.data(), QML_CAST(int, sealed.size()), SQLITE_TRANSIENT);
    else
        sqlite3_bind_text(p, 1, text.c_str(), QML_CAST(int, text.size()), SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 2, time(nullptr));
    sqlite3_bind_text(p, 3, id.c_str(), -1, SQLITE_TRANSIENT);
    return sqlite3_step(p) == SQLITE_DONE ? QML_OK : io_err(a, "text");
}

//------------------------------------------------------------
//Func : qml_attach_find
//  in: a; who; f; out (out); more (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_find(qml_attach_t * a, const qml_principal_t * who, const qml_attach_filter_t & f,
                             std::vector<qml_attach_meta_t> * out, bool * more)
{
    out->clear();
    *more = false;
    const uint32_t lim = std::min<uint32_t>(f.limit ? f.limit : 100, 500);
    std::vector<std::string> ids;
    {
        stmt_t p(a->db, QML_ATT_SQL_FIND_LIST);
        sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 2, who->user_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 3, f.chat_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 4, f.name_part.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 5, f.mime_prefix.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 6, f.tag.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 7, f.after);
        sqlite3_bind_int64(p, 8, f.before);
        sqlite3_bind_int64(p, 9, f.cursor_created);
        sqlite3_bind_text(p, 10, f.cursor_id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(p, 11, QML_CAST(int, lim) + 1);
        sqlite3_bind_text(p, 12, f.scope.c_str(), -1, SQLITE_TRANSIENT);
        int rc;
        while ((rc = sqlite3_step(p)) == SQLITE_ROW)
            ids.push_back(col(p, 0));
        if (rc != SQLITE_DONE)
            return io_err(a, "find");
    }
    *more = ids.size() > lim;
    for (size_t i = 0; i < ids.size() && i < lim; i++)
    {
        qml_attach_meta_t m;
        if (row_of(a, ids[i], &m) == QML_OK && can_read(a, who, m))
            out->push_back(m);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_update
//  in: a; who; id; name, tags, description (NULL = kept); out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_update(qml_attach_t * a, const qml_principal_t * who, const std::string & id, const std::string * name,
                               const std::string * tags, const std::string * description, qml_attach_meta_t * out)
{
    qml_attach_meta_t m;
    if (row_of(a, id, &m) != QML_OK || !can_read(a, who, m))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_NOT_FOUND), "no attachment %s", id.c_str());
    if (!qml_attach_can_write(a, who, m))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "attachment %s: not allowed to change", id.c_str());
    if (name && (name->empty() || name->size() > 200 || name->find('/') != std::string::npos))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "attachment: a file name of 1..200 characters without '/'");
    if (description && description->size() > 2000)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "attachment: a description of 2000 bytes at most");
    const std::string tg = tags ? tags_norm(*tags) : std::string();
    stmt_t p(a->db, QML_ATT_SQL_UPDATE);
    if (name)
        sqlite3_bind_text(p, 1, name->c_str(), -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(p, 1);
    if (tags)
        sqlite3_bind_text(p, 2, tg.c_str(), -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(p, 2);
    if (description)
        sqlite3_bind_text(p, 3, description->c_str(), -1, SQLITE_TRANSIENT);
    else
        sqlite3_bind_null(p, 3);
    sqlite3_bind_int64(p, 4, time(nullptr));
    sqlite3_bind_text(p, 5, id.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(a, "update");
    log_put(a, who, "change", m, std::string(name ? "name " : "") + (tags ? "tags " : "") + (description ? "description" : ""));
    return row_of(a, id, out);
}

//------------------------------------------------------------
//Func : qml_attach_index_put
//  in: a; id; state; chunks; error
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_index_put(qml_attach_t * a, const std::string & id, const std::string & state, uint32_t chunks,
                                  const std::string & error)
{
    stmt_t p(a->db, QML_ATT_SQL_INDEX_PUT);
    sqlite3_bind_text(p, 1, state.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 2, QML_CAST(int64_t, chunks));
    sqlite3_bind_int64(p, 3, time(nullptr));
    sqlite3_bind_text(p, 4, error.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 5, id.c_str(), -1, SQLITE_TRANSIENT);
    return sqlite3_step(p) == SQLITE_DONE ? QML_OK : io_err(a, "index");
}

//------------------------------------------------------------
//Func : qml_attach_can_write
//  in: a; who; m
// out: see qml_attach.h
//------------------------------------------------------------
bool qml_attach_can_write(qml_attach_t * a, const qml_principal_t * who, const qml_attach_meta_t & m)
{
    if (m.scope == "tenant")
        return tenant_writer(a, who, m.tenant);
    return owner_ok(who, m) && who->role != QML_PRINCIPAL_SERVICE;
}

//------------------------------------------------------------
//Func : qml_attach_copy
//  in: a; who; id; scope; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_copy(qml_attach_t * a, const qml_principal_t * who, const std::string & id, const std::string & scope,
                             qml_attach_meta_t * out)
{
    qml_attach_meta_t m;
    std::string data;
    qml_status_t r = qml_attach_get(a, who, id, &m, &data);
    if (r != QML_OK)
        return r;
    if (scope == m.scope || (scope != "user" && scope != "tenant"))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "copy: scope user or tenant, other than the file's (%s)", m.scope.c_str());
    if (scope == "user" && who->role != QML_PRINCIPAL_USER && who->role != QML_PRINCIPAL_TENANT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "copy: a user's own files need a user");
    r = qml_attach_put(a, who, "", m.name, m.mime, data.data(), data.size(), out, scope);
    if (r != QML_OK)
        return r;
    std::string t;
    if (qml_attach_text_get(a, m.id, &t) == QML_OK)
        qml_attach_text_put(a, out->id, t);
    if (!m.tags.empty() || !m.description.empty())
    {
        stmt_t p(a->db, QML_ATT_SQL_UPDATE);
        sqlite3_bind_null(p, 1);
        sqlite3_bind_text(p, 2, m.tags.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 3, m.description.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 4, 0);
        sqlite3_bind_text(p, 5, out->id.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(p);
    }
    log_put(a, who, "copy", *out, m.id + " -> " + scope);
    return row_of(a, out->id, out);
}

//------------------------------------------------------------
//Func : qml_attach_members_get
//  in: a; who; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_members_get(qml_attach_t * a, const qml_principal_t * who, std::vector<qml_attach_member_t> * out)
{
    out->clear();
    stmt_t p(a->db, QML_ATT_SQL_MEMBERS);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    int rc;
    while ((rc = sqlite3_step(p)) == SQLITE_ROW)
    {
        qml_attach_member_t x;
        x.user = col(p, 0);
        x.can_write = sqlite3_column_int(p, 1) != 0;
        out->push_back(x);
    }
    return rc == SQLITE_DONE ? QML_OK : io_err(a, "members");
}

//------------------------------------------------------------
//Func : qml_attach_members_put
//  in: a; who; members
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_members_put(qml_attach_t * a, const qml_principal_t * who, const std::vector<qml_attach_member_t> & members)
{
    if (!is_admin(who, who->tenant_id))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "members: tenant administrators only");
    sqlite3_exec(a->db, QML_ATT_SQL_BEGIN, nullptr, nullptr, nullptr);
    {
        stmt_t c(a->db, QML_ATT_SQL_MEMBERS_CLEAR);
        sqlite3_bind_text(c, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_step(c);
    }
    std::string detail;
    for (const qml_attach_member_t & x : members)
    {
        if (x.user.empty() || x.user.size() >= QML_USER_ID_MAX)
        {
            sqlite3_exec(a->db, QML_ATT_SQL_ROLLBACK, nullptr, nullptr, nullptr);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "members: a user id of 1..%d characters", QML_USER_ID_MAX - 1);
        }
        stmt_t p(a->db, QML_ATT_SQL_MEMBER_PUT);
        sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 2, x.user.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(p, 3, x.can_write ? 1 : 0);
        sqlite3_step(p);
        detail += (detail.empty() ? "" : ",") + x.user + (x.can_write ? ":write" : "");
    }
    qml_attach_meta_t none;
    none.tenant = who->tenant_id;
    none.scope = "tenant";
    log_put(a, who, "members", none, detail);
    return sqlite3_exec(a->db, QML_ATT_SQL_COMMIT, nullptr, nullptr, nullptr) == SQLITE_OK ? QML_OK : io_err(a, "members");
}

//------------------------------------------------------------
//Func : qml_attach_changes
//  in: a; who; after; limit; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_changes(qml_attach_t * a, const qml_principal_t * who, int64_t after, uint32_t limit,
                                std::vector<qml_attach_change_t> * out)
{
    out->clear();
    stmt_t p(a->db, QML_ATT_SQL_LOG_LIST);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 2, after);
    // administrators: every change of the tenant; others: their own files' and their own changes
    const std::string mine = is_admin(who, who->tenant_id) || who->role == QML_PRINCIPAL_SERVICE ? std::string()
                                                                                                : std::string(who->user_id);
    sqlite3_bind_text(p, 3, mine.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 4, QML_CAST(int, std::min<uint32_t>(limit ? limit : 200, 1000)));
    int rc;
    while ((rc = sqlite3_step(p)) == SQLITE_ROW)
    {
        qml_attach_change_t c;
        c.seq = sqlite3_column_int64(p, 0);
        c.t_us = sqlite3_column_int64(p, 1);
        c.actor = col(p, 2);
        c.action = col(p, 3);
        c.att_id = col(p, 4);
        c.detail = col(p, 5);
        out->push_back(c);
    }
    return rc == SQLITE_DONE ? QML_OK : io_err(a, "changes");
}

//------------------------------------------------------------
//Func : qml_attach_agent_get
//  in: a; who; agent; ids (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_agent_get(qml_attach_t * a, const qml_principal_t * who, const std::string & agent, std::vector<std::string> * ids)
{
    ids->clear();
    stmt_t p(a->db, QML_ATT_SQL_AGENT_GET);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, agent.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_ROW)
        return QML_ERR_NOT_FOUND;
    const std::string v = col(p, 0);
    for (size_t at = 0; at < v.size();)
    {
        size_t e = v.find(',', at);
        if (e == std::string::npos)
            e = v.size();
        if (e > at)
            ids->push_back(v.substr(at, e - at));
        at = e + 1;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_agent_put
//  in: a; who; agent; ids
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_agent_put(qml_attach_t * a, const qml_principal_t * who, const std::string & agent, const std::vector<std::string> & ids)
{
    if (!is_admin(who, who->tenant_id))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "agent files: tenant administrators only");
    if (agent.empty() || agent.size() >= QML_AGENT_ID_MAX || ids.size() > 64)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "agent files: an agent id and at most 64 files");
    std::string v;
    for (const std::string & id : ids)
    {
        qml_attach_meta_t m;
        if (row_of(a, id, &m) != QML_OK || m.scope != "tenant" || m.tenant != who->tenant_id)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_INVALID_ARG), "agent files: %s is not a tenant file of this tenant", id.c_str());
        v += (v.empty() ? "" : ",") + id;
    }
    stmt_t p(a->db, QML_ATT_SQL_AGENT_PUT);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, agent.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, v.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(a, "agent files");
    qml_attach_meta_t none;
    none.tenant = who->tenant_id;
    none.scope = "tenant";
    log_put(a, who, "agent", none, agent + ": " + v);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_agent_delete
//  in: a; who; agent
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_agent_delete(qml_attach_t * a, const qml_principal_t * who, const std::string & agent)
{
    if (!is_admin(who, who->tenant_id))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_EXT, QML_E_DENIED), "agent files: tenant administrators only");
    stmt_t p(a->db, QML_ATT_SQL_AGENT_DELETE);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, agent.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(a, "agent files");
    qml_attach_meta_t none;
    none.tenant = who->tenant_id;
    none.scope = "tenant";
    log_put(a, who, "agent", none, agent + ": removed");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_attach_usage
//  in: a; tenant; user
// out: bytes
//------------------------------------------------------------
uint64_t qml_attach_usage(qml_attach_t * a, const std::string & tenant, const std::string & user)
{
    stmt_t p(a->db, QML_ATT_SQL_USAGE);
    sqlite3_bind_text(p, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, user.c_str(), -1, SQLITE_TRANSIENT);
    return sqlite3_step(p) == SQLITE_ROW ? QML_CAST(uint64_t, sqlite3_column_int64(p, 0)) : 0;
}

//------------------------------------------------------------
//Func : qml_attach_quota_get
//  in: a; tenant; max_bytes, max_bytes_user (out)
// out: none (0 / 0 when not set)
//------------------------------------------------------------
void qml_attach_quota_get(qml_attach_t * a, const std::string & tenant, uint64_t * max_bytes, uint64_t * max_bytes_user)
{
    *max_bytes = 0;
    *max_bytes_user = 0;
    stmt_t p(a->db, QML_ATT_SQL_QUOTA_GET);
    sqlite3_bind_text(p, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) == SQLITE_ROW)
    {
        *max_bytes = QML_CAST(uint64_t, sqlite3_column_int64(p, 0));
        *max_bytes_user = QML_CAST(uint64_t, sqlite3_column_int64(p, 1));
    }
}

//------------------------------------------------------------
//Func : qml_attach_quota_put
//  in: a; tenant; max_bytes; max_bytes_user
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_quota_put(qml_attach_t * a, const std::string & tenant, uint64_t max_bytes, uint64_t max_bytes_user)
{
    stmt_t p(a->db, QML_ATT_SQL_QUOTA_PUT);
    sqlite3_bind_text(p, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 2, QML_CAST(sqlite3_int64, max_bytes));
    sqlite3_bind_int64(p, 3, QML_CAST(sqlite3_int64, max_bytes_user));
    return sqlite3_step(p) == SQLITE_DONE ? QML_OK : io_err(a, "attachment limits");
}

//------------------------------------------------------------
//Func : qml_attach_label
//  in: m
// out: "FILE-<num>", or the id
//------------------------------------------------------------
std::string qml_attach_label(const qml_attach_meta_t & m)
{
    return m.num ? "FILE-" + std::to_string(m.num) : m.id;
}

//------------------------------------------------------------
//Func : qml_attach_resolve
//  in: a; who; ref; id (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_attach_resolve(qml_attach_t * a, const qml_principal_t * who, const std::string & ref, std::string * id)
{
    id->clear();
    // a label: FILE then '-', ' ' or '_' (or nothing) then digits, not inside a longer word
    std::string up = ref;
    for (char & c : up)
        c = QML_CAST(char, toupper(QML_CAST(unsigned char, c)));
    for (size_t p = up.find("FILE"); p != std::string::npos; p = up.find("FILE", p + 1))
    {
        if (p && isalnum(QML_CAST(unsigned char, up[p - 1])))
            continue;
        size_t q = p + 4;
        if (q < up.size() && (up[q] == '-' || up[q] == ' ' || up[q] == '_'))
            q++;
        size_t e = q;
        while (e < up.size() && isdigit(QML_CAST(unsigned char, up[e])) && e - q < 9)
            e++;
        if (e == q || (e < up.size() && isalnum(QML_CAST(unsigned char, up[e]))))
            continue;
        stmt_t g(a->db, QML_ATT_SQL_BY_NUM);
        sqlite3_bind_text(g, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(g, 2, strtoll(up.c_str() + q, nullptr, 10));
        if (sqlite3_step(g) == SQLITE_ROW)
        {
            *id = col(g, 0);
            return QML_OK;
        }
    }
    // an id, within whatever was written around it (small models copy the whole marker)
    for (size_t p = ref.find("att_"); p != std::string::npos; p = ref.find("att_", p + 1))
    {
        size_t e = p + 4;
        while (e < ref.size() && e - p < 20 && strchr("0123456789abcdef", ref[e]) && ref[e])
            e++;
        if (e - p == 20 && (e == ref.size() || !isalnum(QML_CAST(unsigned char, ref[e]))))
        {
            *id = ref.substr(p, 20);
            return QML_OK;
        }
    }
    // the 16 hex digits of an id without its prefix
    for (size_t p = 0; p + 16 <= ref.size(); p++)
    {
        size_t e = p;
        while (e < ref.size() && e - p < 16 && strchr("0123456789abcdef", ref[e]) && ref[e])
            e++;
        if (e - p == 16 && (p == 0 || !isalnum(QML_CAST(unsigned char, ref[p - 1]))) && (e == ref.size() || !isalnum(QML_CAST(unsigned char, ref[e]))))
        {
            *id = "att_" + ref.substr(p, 16);
            return QML_OK;
        }
    }
    return QML_ERR_NOT_FOUND;
}

//------------------------------------------------------------
//Func : qml_attach_set_crypto
//  in: a; kr; encrypts; user
// out: none
//------------------------------------------------------------
void qml_attach_set_crypto(qml_attach_t * a, qml_keyring_t * kr, int (*encrypts)(void * user, const char * tenant), void * user)
{
    a->kr = kr;
    a->encrypts = encrypts;
    a->enc_user = user;
}
