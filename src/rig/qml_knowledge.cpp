// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_knowledge.cpp — reference data for retrieval (see qml_knowledge.h)

#include "rig/qml_knowledge.h"
#include "common/qml_text.h"
#include "rig/qml_knowledge_sql.h"
#include "rig/qml_retrieval.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : coll_row_t — kn_coll row
//------------------------------------------------------------
struct coll_row_t
{
    int64_t     pk = 0;
    std::string tenant, id, owner, name, desc;
    int         layer = 0;
    int64_t     created_us = 0, version = 0;
};

//------------------------------------------------------------
//Type : vec_cache_t — vectors of one collection at one version
//------------------------------------------------------------
struct vec_cache_t
{
    int64_t              version = -1;
    uint32_t             dim = 0;
    std::vector<int64_t> ids;
    std::vector<float>   vecs;
    float                threshold = -1.0f;  // relevance threshold from the probes (qml_kn_params_t), -1 = min_cos
    std::vector<float>   name_vec;           // the collection's name + description embedded (qml_kn_params_t embed)
    float                name_thr = -1.0f;   // a question this close to name_vec asks about the collection, -1 = none
    float                name_top = -1.0f;   // the closest an unrelated probe came to name_vec
    float                unrelated = -1.0f;  // the closest an unrelated probe came to a record, -1 = not measured
    std::vector<std::vector<std::string>> idents;   // each record's identifiers (qml_text_idents), sorted, as ids
    std::vector<uint64_t> codes;             // sign bits of each vector (k_code_words), the prefilter above k_bits_from
};

//------------------------------------------------------------
//Type : lex_cache_t — word index of one collection at one version (RIG's, qml_words_t)
//------------------------------------------------------------
struct lex_cache_t
{
    int64_t                                                          version = -1;
    std::unique_ptr<qml_words_t, void (*)(qml_words_t *)>            words{ nullptr, qml_words_destroy };
    std::vector<int64_t>                                             ids;   // row -> rec_id
    std::vector<std::vector<std::string>>                            idents; // row -> identifiers (qml_text_idents), sorted
};

// RIG's sign-bit prefilter (qml_retrieval): above this many records of a collection the Hamming distance of the sign
// bits keeps k_bits_keep of them for the cosine
const size_t   k_bits_from = 2048;
const size_t   k_bits_keep = 256;
const uint32_t k_code_words = 16;      // 1024 sign bits

//------------------------------------------------------------
//Func : now_us
// out: unix microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : utf8_chars
//  in: s — UTF-8
// out: code points
//------------------------------------------------------------
size_t utf8_chars(const std::string & s)
{
    size_t n = 0;
    for (const char c_raw : s)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        n += (c & 0xC0) != 0x80;
    }
    return n;
}

//------------------------------------------------------------
//Func : cut_utf8
//  in: s; max — code points
// out: s cut at a code point boundary (with "…" when cut)
//------------------------------------------------------------
std::string cut_utf8(const std::string & s, size_t max)
{
    size_t n = 0, i = 0;
    for (; i < s.size(); i++)
        if ((QML_CAST(unsigned char, s[i]) & 0xC0) != 0x80 && n++ == max)
            return s.substr(0, i) + "…";
    return s;
}

//------------------------------------------------------------
//Func : lines_of
//  in: s — malloc'd lines (freed here) or NULL
// out: the lines, sorted
//------------------------------------------------------------
std::vector<std::string> lines_of(char * s)
{
    std::vector<std::string> v;
    for (const char * a = s ? s : ""; *a;)
    {
        const char * e = strchr(a, '\n');
        v.emplace_back(a, e ? QML_CAST(size_t, e - a) : strlen(a));
        a = e ? e + 1 : a + strlen(a);
    }
    free(s);
    std::sort(v.begin(), v.end());
    return v;
}

//------------------------------------------------------------
//Func : unit_phrases
//a number of two or more digits with the Hangul syllable after it ("39조", "15일", "2024년") as one quoted phrase of
//the lexical form's bigrams ("39 9조"): the bigram terms alone match "9조" / "19조" too, the phrase only the same
//number with the same unit
//  in: text
// out: the phrases, quoted, joined by " OR " ("" when none)
//------------------------------------------------------------
std::string unit_phrases(const char * text)
{
    std::string o;
    const size_t n = strlen(text);
    for (size_t i = 0; i < n;)
    {
        if (!isdigit(QML_CAST(unsigned char, text[i])) || (i > 0 && isdigit(QML_CAST(unsigned char, text[i - 1]))))
        {
            i++;
            continue;
        }
        size_t e = i;
        while (e < n && isdigit(QML_CAST(unsigned char, text[e])))
            e++;
        // a Hangul syllable U+AC00..U+D7A3 is three bytes 0xEA..0xED, 0x80..0xBF, 0x80..0xBF
        const unsigned char * u = QML_PTR_CAST(const unsigned char *, text) + e;
        const uint32_t cp = e + 3 <= n && u[0] >= 0xEA && u[0] <= 0xED && (u[1] & 0xC0) == 0x80 && (u[2] & 0xC0) == 0x80
                                ? (QML_CAST(uint32_t, u[0] & 0x0F) << 12) | (QML_CAST(uint32_t, u[1] & 0x3F) << 6) | (u[2] & 0x3F)
                                : 0;
        if (e - i >= 2 && cp >= 0xAC00 && cp <= 0xD7A3)
        {
            std::string p;
            for (size_t a = i; a + 1 < e; a++)
                p += (p.empty() ? "" : " ") + std::string(text + a, 2);
            p += " " + std::string(1, text[e - 1]) + std::string(text + e, 3);
            o += (o.empty() ? "\"" : " OR \"") + p + "\"";
        }
        i = e;
    }
    return o;
}

//------------------------------------------------------------
//Func : cut_around
//a long record cut to max code points around the first place one of the identifiers stands as a word of its own (no
//letter or digit right before it, no digit right after: "제7" in "제7조", not in "제17조" or "제70조"), from the start of
//its line when that fits; the start of the record without one
//  in: s; ids — lower-case identifiers; max — code points
// out: the cut text ("…" where cut)
//------------------------------------------------------------
std::string cut_around(const std::string & s, const std::vector<std::string> & ids, size_t max)
{
    std::string low = s;
    for (char & c : low)
        c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
    size_t at = std::string::npos;
    for (const std::string & id : ids)
        for (size_t f = low.find(id); !id.empty() && f != std::string::npos; f = low.find(id, f + 1))
        {
            const unsigned char before = f ? QML_CAST(unsigned char, low[f - 1]) : ' ', after = f + id.size() < low.size() ? QML_CAST(unsigned char, low[f + id.size()]) : ' ';
            if ((before < 0x80 && isalnum(before)) || (after >= '0' && after <= '9'))
                continue;
            at = std::min(at, f);
            break;
        }
    if (at == std::string::npos || utf8_chars(s.substr(0, at)) + 16 < max)
        return cut_utf8(s, max);
    // from the start of the identifier's line, or a quarter of the window before it
    size_t from = s.rfind('\n', at);
    from = from == std::string::npos ? 0 : from + 1;
    if (utf8_chars(s.substr(from, at - from)) > max / 4)
    {
        from = at;
        for (size_t back = 0; from > 0 && back < max / 4;)
            if ((QML_CAST(unsigned char, s[--from]) & 0xC0) != 0x80)
                back++;
    }
    return "…" + cut_utf8(s.substr(from), max);
}

//------------------------------------------------------------
//Func : valid_id
//  in: s — collection id
// out: true for [A-Za-z0-9_.-], 1..QML_KN_ID_MAX-1 characters
//------------------------------------------------------------
bool valid_id(const char * s)
{
    const size_t n = s ? strlen(s) : 0;
    if (!n || n >= QML_KN_ID_MAX)
        return false;
    for (size_t i = 0; i < n; i++)
    {
        const char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-'))
            return false;
    }
    return true;
}
} // namespace

//------------------------------------------------------------
//Type : qml_knowledge — module state
//------------------------------------------------------------
struct qml_knowledge
{
    sqlite3 *                                    db = nullptr;
    std::mutex                                   mu;      // one connection, one statement at a time
    std::unordered_map<int64_t, vec_cache_t>     cache;   // coll_pk -> vectors
    std::unordered_map<int64_t, lex_cache_t>     lex;     // coll_pk -> word index
};

namespace
{
//------------------------------------------------------------
//Type : stmt_t — prepared statement, finalized on scope exit
//------------------------------------------------------------
struct stmt_t
{
    sqlite3_stmt * p = nullptr;

    stmt_t(sqlite3 * db, const char * sql)
    {
        if (sqlite3_prepare_v2(db, sql, -1, &p, nullptr) != SQLITE_OK)
            p = nullptr;
    }
    ~stmt_t()
    {
        sqlite3_finalize(p);
    }
    operator sqlite3_stmt *() const
    {
        return p;
    }
};

//------------------------------------------------------------
//Func : col_text
//  in: p — statement; i — column
// out: text ("" for NULL)
//------------------------------------------------------------
std::string col_text(sqlite3_stmt * p, int i)
{
    const unsigned char * t = sqlite3_column_text(p, i);
    return t ? QML_PTR_CAST(const char *, t) : "";
}

//------------------------------------------------------------
//Func : io_err
//  in: k; what — operation
// out: QML_ERR_IO with the SQLite message
//------------------------------------------------------------
qml_status_t io_err(qml_knowledge_t * k, const char * what)
{
    return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "knowledge %s: %s", what, sqlite3_errmsg(k->db));
}

//------------------------------------------------------------
//Func : exec
//  in: k; sql
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t exec(qml_knowledge_t * k, const char * sql)
{
    char * msg = nullptr;
    if (sqlite3_exec(k->db, sql, nullptr, nullptr, &msg) != SQLITE_OK)
    {
        qml_status_t r = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "knowledge: %s", msg ? msg : "?");
        sqlite3_free(msg);
        return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : row_of
//  in: p — statement positioned on a kn_coll row of QML_KN_SQL_COLL_COLS (coll_pk, tenant_id, coll_id,
//      layer, owner, name, description, created_us, version); out (out)
// out: none
//------------------------------------------------------------
void row_of(sqlite3_stmt * p, coll_row_t * out)
{
    out->pk = sqlite3_column_int64(p, 0);
    out->tenant = col_text(p, 1);
    out->id = col_text(p, 2);
    out->layer = sqlite3_column_int(p, 3);
    out->owner = col_text(p, 4);
    out->name = col_text(p, 5);
    out->desc = col_text(p, 6);
    out->created_us = sqlite3_column_int64(p, 7);
    out->version = sqlite3_column_int64(p, 8);
}

//------------------------------------------------------------
//Func : find
//a collection by (tenant, id)
//  in: k; tenant; id; out (out)
// out: true when found
//------------------------------------------------------------
bool find(qml_knowledge_t * k, const std::string & tenant, const std::string & id, coll_row_t * out)
{
    stmt_t p(k->db, QML_KN_SQL_COLL_FIND);
    sqlite3_bind_text(p, 1, tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, id.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_ROW)
        return false;
    row_of(p, out);
    return true;
}

//------------------------------------------------------------
//Func : member_of
//  in: k; pk; user; can_write (out, may be NULL)
// out: true when the user is a member
//------------------------------------------------------------
bool member_of(qml_knowledge_t * k, int64_t pk, const char * user, int * can_write)
{
    stmt_t p(k->db, QML_KN_SQL_MEMBER_GET);
    sqlite3_bind_int64(p, 1, pk);
    sqlite3_bind_text(p, 2, user, -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_ROW)
        return false;
    if (can_write)
        *can_write = sqlite3_column_int(p, 0);
    return true;
}

//------------------------------------------------------------
//Func : may_manage
//  in: who; c
// out: true when the caller creates / deletes it and edits its members
//------------------------------------------------------------
bool may_manage(const qml_principal_t * who, const coll_row_t & c)
{
    if (who->role == QML_PRINCIPAL_ROOT)
        return true;
    if (c.tenant != who->tenant_id)
        return false;                                         // "*" too: ROOT only
    if (who->role == QML_PRINCIPAL_TENANT)
        return true;
    return c.layer == QML_KN_USER && c.owner == who->user_id;
}

//------------------------------------------------------------
//Func : may_refer
//  in: k; who; c
// out: true when the caller may use the collection in a chat, search it and read its records
//------------------------------------------------------------
bool may_refer(qml_knowledge_t * k, const qml_principal_t * who, const coll_row_t & c)
{
    if (who->role == QML_PRINCIPAL_ROOT)
        return true;
    if (c.layer == QML_KN_SYSTEM)
        return c.tenant == "*" || c.tenant == who->tenant_id;
    if (c.tenant != who->tenant_id)
        return false;
    if (who->role == QML_PRINCIPAL_TENANT)
        return true;
    if (c.layer == QML_KN_USER)
        return c.owner == who->user_id;
    if (c.layer == QML_KN_AGENT)
        return c.owner == who->agent_id;                      // requests made as that agent
    return member_of(k, c.pk, who->user_id, nullptr);
}

//------------------------------------------------------------
//Func : may_write
//  in: k; who; c
// out: true when the caller adds / deletes records
//------------------------------------------------------------
bool may_write(qml_knowledge_t * k, const qml_principal_t * who, const coll_row_t & c)
{
    if (may_manage(who, c))
        return true;
    int w = 0;
    return c.layer == QML_KN_TASK && c.tenant == who->tenant_id && member_of(k, c.pk, who->user_id, &w) && w;
}

//------------------------------------------------------------
//Func : resolve_ref
//"coll_id" (the caller's tenant, then "*") or "tenant/coll_id"
//  in: k; who; ref; out (out)
// out: true when the row exists (visibility is the caller's check)
//------------------------------------------------------------
bool resolve_ref(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, coll_row_t * out)
{
    if (!ref || !*ref)
        return false;
    const char * slash = strrchr(ref, '/');
    if (slash)
        return valid_id(slash + 1) && find(k, std::string(ref, QML_CAST(size_t, slash - ref)), slash + 1, out);
    if (!valid_id(ref))
        return false;
    return find(k, who->tenant_id, ref, out) || find(k, "*", ref, out);
}

//------------------------------------------------------------
//Func : visible
//  in: k; who; ref; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND (missing or not visible: refer or manage)
//------------------------------------------------------------
qml_status_t visible(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, coll_row_t * out)
{
    if (!resolve_ref(k, who, ref, out) || !(may_refer(k, who, *out) || may_manage(who, *out)))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no collection %s", ref ? ref : "");
    return QML_OK;
}

//------------------------------------------------------------
//Func : key_of
//  in: c
// out: "tenant/coll_id"
//------------------------------------------------------------
std::string key_of(const coll_row_t & c)
{
    return c.tenant + "/" + c.id;
}

//------------------------------------------------------------
//Func : view_of
//  in: k; who; c; out (out)
// out: none
//------------------------------------------------------------
void view_of(qml_knowledge_t * k, const qml_principal_t * who, const coll_row_t & c, qml_kn_coll_t * out)
{
    memset(out, 0, sizeof *out);
    snprintf(out->tenant_id, sizeof out->tenant_id, "%s", c.tenant.c_str());
    snprintf(out->coll_id, sizeof out->coll_id, "%s", c.id.c_str());
    snprintf(out->owner, sizeof out->owner, "%s", c.owner.c_str());
    snprintf(out->name, sizeof out->name, "%s", c.name.c_str());
    snprintf(out->description, sizeof out->description, "%s", c.desc.c_str());
    out->layer = QML_CAST(uint8_t, c.layer);
    out->can_refer = may_refer(k, who, c) ? 1 : 0;
    out->can_write = may_write(k, who, c) ? 1 : 0;
    out->can_manage = may_manage(who, c) ? 1 : 0;
    out->created_us = c.created_us;
    stmt_t p(k->db, QML_KN_SQL_REC_COUNT);
    sqlite3_bind_int64(p, 1, c.pk);
    if (sqlite3_step(p) == SQLITE_ROW)
        out->n_records = QML_CAST(uint32_t, sqlite3_column_int64(p, 0));
}

//------------------------------------------------------------
//Func : log_locked
//  in: k (locked); who; action; key; detail
// out: none
//------------------------------------------------------------
void log_locked(qml_knowledge_t * k, const qml_principal_t * who, const char * action, const std::string & key,
                const std::string & detail)
{
    stmt_t p(k->db, QML_KN_SQL_LOG_INSERT);
    const std::string actor = std::string(who->tenant_id) + "::" + who->user_id;
    sqlite3_bind_int64(p, 1, now_us());
    sqlite3_bind_text(p, 2, actor.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, action, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 4, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 5, detail.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(p);
}

//------------------------------------------------------------
//Func : bump
//a collection's records changed: its cached vectors are stale
//  in: k (locked); pk
// out: none
//------------------------------------------------------------
void bump(qml_knowledge_t * k, int64_t pk)
{
    stmt_t p(k->db, QML_KN_SQL_COLL_BUMP);
    sqlite3_bind_int64(p, 1, pk);
    sqlite3_step(p);
    k->cache.erase(pk);
}

//------------------------------------------------------------
//Func : dup
//  in: s
// out: malloc'd copy
//------------------------------------------------------------
char * dup(const std::string & s)
{
    char * o = QML_PTR_CAST(char *, malloc(s.size() + 1));
    if (o)
        memcpy(o, s.c_str(), s.size() + 1);
    return o;
}

//------------------------------------------------------------
//Func : split_lines
//  in: s — "a\nb"
// out: non-empty lines
//------------------------------------------------------------
std::vector<std::string> split_lines(const std::string & s)
{
    std::vector<std::string> o;
    size_t i = 0;
    while (i <= s.size())
    {
        size_t j = s.find('\n', i);
        if (j == std::string::npos)
            j = s.size();
        if (j > i)
            o.push_back(s.substr(i, j - i));
        i = j + 1;
    }
    return o;
}
//------------------------------------------------------------
//Func : sign_code
//sign bits of a vector (RIG's codes)
//  in: v, dim; c (out) — k_code_words words
// out: none
//------------------------------------------------------------
void sign_code(const float * v, uint32_t dim, uint64_t * c)
{
    std::fill(c, c + k_code_words, 0ull);
    for (uint32_t j = 0; j < dim && j < 64 * k_code_words; j++)
        if (v[j] > 0)
            c[j / 64] |= 1ull << (j % 64);
}

//------------------------------------------------------------
//Func : near_rows
//records of a collection to take the cosine with: every one, or above k_bits_from records the k_bits_keep closest by
//the Hamming distance of the sign bits (RIG: 50K rows 7.8 ms against 45 ms, top 5 the same)
//  in: vc; q — vector (vc.dim)
// out: record places
//------------------------------------------------------------
std::vector<size_t> near_rows(const vec_cache_t & vc, const float * q)
{
    const size_t n = vc.ids.size();
    std::vector<size_t> out;
    if (n <= k_bits_from || vc.codes.size() != n * k_code_words)
    {
        out.resize(n);
        for (size_t i = 0; i < n; i++)
            out[i] = i;
        return out;
    }
    uint64_t qc[k_code_words];
    sign_code(q, vc.dim, qc);
    std::vector<uint32_t> dist(n);
    qml_cpu_ops()->hamming_rows(vc.codes.data(), n, k_code_words, qc, dist.data());
    std::vector<std::pair<uint32_t, size_t>> h(n);
    for (size_t i = 0; i < n; i++)
        h[i] = { dist[i], i };
    std::partial_sort(h.begin(), h.begin() + QML_CAST(ptrdiff_t, k_bits_keep), h.end());
    for (size_t i = 0; i < k_bits_keep; i++)
        out.push_back(h[i].second);
    std::sort(out.begin(), out.end());
    return out;
}

//------------------------------------------------------------
//Func : words_of
//a collection's word index, built again when the collection changed: each record's title and text in the lexical
//form its FTS5 row has (qml_kn_rec_add)
//  in: k (its mutex held); c
// out: the cache entry (words NULL when it could not be built)
//------------------------------------------------------------
lex_cache_t & words_of(qml_knowledge_t * k, const coll_row_t & c)
{
    lex_cache_t & lc = k->lex[c.pk];
    if (lc.version == c.version && lc.words)
        return lc;
    lc.version = c.version;
    lc.ids.clear();
    lc.idents.clear();
    lc.words.reset(qml_words_create());
    if (!lc.words)
        return lc;
    stmt_t t(k->db, QML_KN_SQL_REC_TEXTS);
    sqlite3_bind_int64(t, 1, c.pk);
    while (sqlite3_step(t) == SQLITE_ROW)
    {
        const std::string body = col_text(t, 3) + "\n" + col_text(t, 1);
        char * lex = qml_rig_lex(body.c_str(), 0);
        qml_words_add(lc.words.get(), lex ? lex : "");
        free(lex);
        lc.ids.push_back(sqlite3_column_int64(t, 0));
        lc.idents.push_back(lines_of(qml_text_idents(col_text(t, 1).c_str())));
    }
    return lc;
}

} // namespace

//------------------------------------------------------------
//Func : qml_kn_open
//  in: path; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_open(const char * path, qml_knowledge_t ** out)
{
    *out = nullptr;
    qml_knowledge_t * k = new (std::nothrow) qml_knowledge_t;
    if (!k)
        return QML_ERR_NO_MEMORY;
    if (sqlite3_open_v2(path, &k->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK)
    {
        qml_status_t r = io_err(k, "open");
        qml_kn_close(k);
        return r;
    }
    sqlite3_busy_timeout(k->db, 5000);
    sqlite3_exec(k->db, "PRAGMA secure_delete = ON;", nullptr, nullptr, nullptr);   // deleted rows overwritten on disk (an SQLite built without SQLITE_SECURE_DELETE keeps them in free pages: RTX A6000 2026-12-15)
    qml_status_t r = exec(k, QML_KN_DDL_ALL);
    if (r != QML_OK)
    {
        qml_kn_close(k);
        return r;
    }
    *out = k;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_close
//  in: k
// out: none
//------------------------------------------------------------
void qml_kn_close(qml_knowledge_t * k)
{
    if (!k)
        return;
    sqlite3_close(k->db);
    delete k;
}

//------------------------------------------------------------
//Func : qml_kn_params_default
//  in: p (out)
// out: none
//------------------------------------------------------------
void qml_kn_params_default(qml_kn_params_t * p)
{
    memset(p, 0, sizeof *p);
    p->top_k = 5;
    p->lex_k = 30;
    p->record_chars = 800;
    p->max_chars = 3000;
    p->min_cos = 0.55f;
    p->probe_margin = 0.0f;
}

//------------------------------------------------------------
//Func : qml_kn_coll_create
//  in: k; who; c
// out: QML_OK, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_BUSY, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_coll_create(qml_knowledge_t * k, const qml_principal_t * who, const qml_kn_coll_t * c)
{
    if (!valid_id(c->coll_id) || c->layer > QML_KN_AGENT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG),
                             "knowledge: collection id must be 1-63 of [A-Za-z0-9_.-], layer system / task / user / agent");
    if (c->layer == QML_KN_AGENT && !c->owner[0])
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "knowledge: an agent collection names its agent (owner)");
    coll_row_t row;
    row.tenant = c->tenant_id[0] ? c->tenant_id : who->tenant_id;
    row.id = c->coll_id;
    row.layer = c->layer;
    row.owner = c->layer == QML_KN_USER ? (c->owner[0] ? c->owner : who->user_id) : c->layer == QML_KN_AGENT ? c->owner : "";
    row.name = c->name[0] ? c->name : c->coll_id;
    row.desc = c->description;
    if (row.tenant == "*" && c->layer != QML_KN_SYSTEM)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "knowledge: only system collections span every tenant");
    // the creator must be allowed to manage what it creates; a user creates only its own USER collection
    if (!may_manage(who, row))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: %s may not create %s",
                             who->user_id, key_of(row).c_str());
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t old;
    if (find(k, row.tenant, row.id, &old))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_BUSY), "knowledge: %s exists", key_of(row).c_str());
    stmt_t p(k->db, QML_KN_SQL_COLL_INSERT);
    sqlite3_bind_text(p, 1, row.tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, row.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 3, row.layer);
    sqlite3_bind_text(p, 4, row.owner.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 5, row.name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 6, row.desc.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(p, 7, now_us());
    sqlite3_bind_text(p, 8, who->user_id, -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(k, "create");
    log_locked(k, who, "collection.create", key_of(row), row.name);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_coll_get
//  in: k; who; ref; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_kn_coll_get(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, qml_kn_coll_t * out)
{
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r == QML_OK)
        view_of(k, who, c, out);
    return r;
}

//------------------------------------------------------------
//Func : qml_kn_coll_list
//  in: k; who; out (out); n (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_kn_coll_list(qml_knowledge_t * k, const qml_principal_t * who, qml_kn_coll_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    std::lock_guard<std::mutex> g(k->mu);
    std::vector<coll_row_t> rows;
    {
        stmt_t p(k->db, who->role == QML_PRINCIPAL_ROOT ? QML_KN_SQL_COLL_LIST_ALL : QML_KN_SQL_COLL_LIST_TENANT);
        if (who->role != QML_PRINCIPAL_ROOT)
            sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
        int rc;
        while ((rc = sqlite3_step(p)) == SQLITE_ROW)
        {
            coll_row_t c;
            row_of(p, &c);
            rows.push_back(c);
        }
        if (rc != SQLITE_DONE)
            return io_err(k, "list");
    }
    std::vector<qml_kn_coll_t> v;
    for (const coll_row_t & c : rows)
        if (may_refer(k, who, c) || may_manage(who, c))
        {
            v.emplace_back();
            view_of(k, who, c, &v.back());
        }
    if (v.empty())
        return QML_OK;
    *out = QML_PTR_CAST(qml_kn_coll_t *, malloc(v.size() * sizeof(qml_kn_coll_t)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    memcpy(*out, v.data(), v.size() * sizeof(qml_kn_coll_t));
    *n = v.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_coll_delete
//  in: k; who; ref
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_coll_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * ref)
{
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    if (!may_manage(who, c))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not delete %s", key_of(c).c_str());
    const std::string tag = "c" + std::to_string(c.pk);
    if ((r = exec(k, QML_KN_SQL_BEGIN)) != QML_OK)
        return r;
    bool ok;
    {
        stmt_t f(k->db, QML_KN_SQL_COLL_FTS_DELETE);
        sqlite3_bind_int64(f, 1, c.pk);
        stmt_t d(k->db, QML_KN_SQL_COLL_DELETE);      // records and members cascade
        sqlite3_bind_int64(d, 1, c.pk);
        ok = sqlite3_step(f) == SQLITE_DONE && sqlite3_step(d) == SQLITE_DONE;
    }
    if (!ok)
    {
        r = io_err(k, "delete");
        exec(k, QML_KN_SQL_ROLLBACK);
        return r;
    }
    log_locked(k, who, "collection.delete", key_of(c), "");
    k->cache.erase(c.pk);
    return exec(k, QML_KN_SQL_COMMIT);
}

//------------------------------------------------------------
//Func : qml_kn_member_put
//  in: k; who; ref; user_id; can_write
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_member_put(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, const char * user_id,
                               int can_write)
{
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    if (!may_manage(who, c))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not edit the members of %s",
                             key_of(c).c_str());
    if (c.layer != QML_KN_TASK || !user_id || !*user_id || strlen(user_id) >= QML_USER_ID_MAX)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "knowledge: members belong to task collections");
    stmt_t p(k->db, QML_KN_SQL_MEMBER_PUT);
    sqlite3_bind_int64(p, 1, c.pk);
    sqlite3_bind_text(p, 2, user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 3, can_write ? 1 : 0);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(k, "member");
    log_locked(k, who, "member.put", key_of(c), std::string(user_id) + (can_write ? " write" : " refer"));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_member_delete
//  in: k; who; ref; user_id
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_member_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, const char * user_id)
{
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    if (!may_manage(who, c))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not edit the members of %s",
                             key_of(c).c_str());
    stmt_t p(k->db, QML_KN_SQL_MEMBER_DELETE);
    sqlite3_bind_int64(p, 1, c.pk);
    sqlite3_bind_text(p, 2, user_id ? user_id : "", -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(k, "member delete");
    if (!sqlite3_changes(k->db))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: %s is no member", user_id ? user_id : "");
    log_locked(k, who, "member.delete", key_of(c), user_id);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_member_list
//  in: k; who; ref; out (out); n (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_kn_member_list(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, qml_kn_member_t ** out,
                                size_t * n)
{
    *out = nullptr;
    *n = 0;
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    if (!may_manage(who, c))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not list the members of %s",
                             key_of(c).c_str());
    std::vector<qml_kn_member_t> v;
    stmt_t p(k->db, QML_KN_SQL_MEMBER_LIST);
    sqlite3_bind_int64(p, 1, c.pk);
    while (sqlite3_step(p) == SQLITE_ROW)
    {
        qml_kn_member_t m;
        memset(&m, 0, sizeof m);
        snprintf(m.user_id, sizeof m.user_id, "%s", col_text(p, 0).c_str());
        m.can_write = QML_CAST(uint8_t, sqlite3_column_int(p, 1));
        v.push_back(m);
    }
    if (v.empty())
        return QML_OK;
    *out = QML_PTR_CAST(qml_kn_member_t *, malloc(v.size() * sizeof(qml_kn_member_t)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    memcpy(*out, v.data(), v.size() * sizeof(qml_kn_member_t));
    *n = v.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_rec_add
//  in: k; who; ref; n; texts, sources, titles; vecs, dim; out_ids (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_rec_add(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, size_t n,
                            const char * const * texts, const char * const * sources, const char * const * titles,
                            const float * vecs, uint32_t dim, int64_t * out_ids)
{
    for (size_t i = 0; i < n; i++)
        if (!texts[i] || !*texts[i])
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "knowledge: record %zu has no text", i);
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    if (!may_write(k, who, c))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not write to %s", key_of(c).c_str());
    if ((r = exec(k, QML_KN_SQL_BEGIN)) != QML_OK)
        return r;
    const std::string tag = "c" + std::to_string(c.pk);
    const int64_t t = now_us();
    for (size_t i = 0; i < n && r == QML_OK; i++)
    {
        stmt_t p(k->db, QML_KN_SQL_REC_INSERT);
        sqlite3_bind_int64(p, 1, c.pk);
        sqlite3_bind_text(p, 2, sources && sources[i] ? sources[i] : "", -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 3, titles && titles[i] ? titles[i] : "", -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(p, 4, texts[i], -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(p, 5, QML_CAST(int64_t, utf8_chars(texts[i])));
        sqlite3_bind_int64(p, 6, t);
        sqlite3_bind_int(p, 7, vecs ? QML_CAST(int, dim) : 0);
        if (vecs && dim)
            sqlite3_bind_blob(p, 8, vecs + i * dim, QML_CAST(int, dim * sizeof(float)), SQLITE_TRANSIENT);
        else
            sqlite3_bind_null(p, 8);
        if (sqlite3_step(p) != SQLITE_DONE)
        {
            r = io_err(k, "record insert");
            break;
        }
        const int64_t id = sqlite3_last_insert_rowid(k->db);
        if (out_ids)
            out_ids[i] = id;
        // lexical form: title + text (Korean as character bigrams, as RIG)
        std::string body = std::string(titles && titles[i] ? titles[i] : "") + "\n" + texts[i];
        char * lex = qml_rig_lex(body.c_str(), 0);
        stmt_t f(k->db, QML_KN_SQL_REC_FTS_INSERT);
        sqlite3_bind_int64(f, 1, id);
        sqlite3_bind_text(f, 2, tag.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(f, 3, lex ? lex : "", -1, SQLITE_TRANSIENT);
        free(lex);
        if (sqlite3_step(f) != SQLITE_DONE)
            r = io_err(k, "record fts insert");
    }
    if (r != QML_OK)
    {
        exec(k, QML_KN_SQL_ROLLBACK);
        return r;
    }
    bump(k, c.pk);
    log_locked(k, who, "record.add", key_of(c), std::to_string(n) + " records");
    return exec(k, QML_KN_SQL_COMMIT);
}

//------------------------------------------------------------
//Func : qml_kn_rec_list
//  in: k; who; ref; after_id; limit; out (out); n (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_kn_rec_list(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, int64_t after_id,
                             uint32_t limit, qml_kn_rec_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    std::vector<qml_kn_rec_t> v;
    stmt_t p(k->db, QML_KN_SQL_REC_LIST);
    sqlite3_bind_int64(p, 1, c.pk);
    sqlite3_bind_int64(p, 2, after_id);
    sqlite3_bind_int(p, 3, QML_CAST(int, std::min<uint32_t>(limit ? limit : 100, 1000)));
    while (sqlite3_step(p) == SQLITE_ROW)
    {
        qml_kn_rec_t x;
        memset(&x, 0, sizeof x);
        x.rec_id = sqlite3_column_int64(p, 0);
        x.created_us = sqlite3_column_int64(p, 1);
        x.chars = QML_CAST(uint32_t, sqlite3_column_int64(p, 2));
        x.dim = QML_CAST(uint32_t, sqlite3_column_int(p, 3));
        snprintf(x.source, sizeof x.source, "%s", col_text(p, 4).c_str());
        snprintf(x.title, sizeof x.title, "%s", col_text(p, 5).c_str());
        v.push_back(x);
    }
    if (v.empty())
        return QML_OK;
    *out = QML_PTR_CAST(qml_kn_rec_t *, malloc(v.size() * sizeof(qml_kn_rec_t)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    memcpy(*out, v.data(), v.size() * sizeof(qml_kn_rec_t));
    *n = v.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_rec_get
//  in: k; who; ref; rec_id; meta (out); text (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_rec_get(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, int64_t rec_id,
                            qml_kn_rec_t * meta, char ** text)
{
    *text = nullptr;
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    stmt_t p(k->db, QML_KN_SQL_REC_GET);
    sqlite3_bind_int64(p, 1, c.pk);
    sqlite3_bind_int64(p, 2, rec_id);
    if (sqlite3_step(p) != SQLITE_ROW)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no record %lld", QML_CAST(long long, rec_id));
    if (meta)
    {
        memset(meta, 0, sizeof *meta);
        meta->rec_id = sqlite3_column_int64(p, 0);
        meta->created_us = sqlite3_column_int64(p, 1);
        meta->chars = QML_CAST(uint32_t, sqlite3_column_int64(p, 2));
        meta->dim = QML_CAST(uint32_t, sqlite3_column_int(p, 3));
        snprintf(meta->source, sizeof meta->source, "%s", col_text(p, 4).c_str());
        snprintf(meta->title, sizeof meta->title, "%s", col_text(p, 5).c_str());
    }
    *text = dup(col_text(p, 6));
    return *text ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_kn_rec_delete
//  in: k; who; ref; rec_id; source; n_deleted (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_rec_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * ref, int64_t rec_id,
                               const char * source, size_t * n_deleted)
{
    if (n_deleted)
        *n_deleted = 0;
    if (rec_id <= 0 && (!source || !*source))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "knowledge: a record id or a source");
    std::lock_guard<std::mutex> g(k->mu);
    coll_row_t c;
    qml_status_t r = visible(k, who, ref, &c);
    if (r != QML_OK)
        return r;
    if (!may_write(k, who, c))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not write to %s", key_of(c).c_str());
    if ((r = exec(k, QML_KN_SQL_BEGIN)) != QML_OK)
        return r;
    bool ok;
    size_t changed = 0;
    {
        stmt_t f(k->db, rec_id > 0 ? QML_KN_SQL_REC_FTS_DELETE_BY_ID : QML_KN_SQL_REC_FTS_DELETE_BY_SOURCE);
        stmt_t d(k->db, rec_id > 0 ? QML_KN_SQL_REC_DELETE_BY_ID : QML_KN_SQL_REC_DELETE_BY_SOURCE);
        for (sqlite3_stmt * s : { QML_CAST(sqlite3_stmt *, f), QML_CAST(sqlite3_stmt *, d) })
        {
            sqlite3_bind_int64(s, 1, c.pk);
            if (rec_id > 0)
                sqlite3_bind_int64(s, 2, rec_id);
            else
                sqlite3_bind_text(s, 2, source, -1, SQLITE_TRANSIENT);
        }
        ok = sqlite3_step(f) == SQLITE_DONE && sqlite3_step(d) == SQLITE_DONE;
        changed = QML_CAST(size_t, sqlite3_changes(k->db));
    }
    if (!ok)
    {
        r = io_err(k, "record delete");
        exec(k, QML_KN_SQL_ROLLBACK);
        return r;
    }
    if (!changed)
    {
        exec(k, QML_KN_SQL_ROLLBACK);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no such record");
    }
    bump(k, c.pk);
    log_locked(k, who, "record.delete", key_of(c),
               rec_id > 0 ? "record " + std::to_string(rec_id) : "source " + std::string(source) + ": " + std::to_string(changed));
    if (n_deleted)
        *n_deleted = changed;
    return exec(k, QML_KN_SQL_COMMIT);
}

//------------------------------------------------------------
//Func : qml_kn_settings_put
//  in: k; who; chat_key; refs, n_refs; rig
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_settings_put(qml_knowledge_t * k, const qml_principal_t * who, const char * chat_key,
                                 const char * const * refs, size_t n_refs, int rig)
{
    std::lock_guard<std::mutex> g(k->mu);
    std::string keys;
    for (size_t i = 0; i < n_refs; i++)
    {
        coll_row_t c;
        if (!resolve_ref(k, who, refs[i], &c))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no collection %s", refs[i]);
        if (!may_refer(k, who, c))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not refer to %s", refs[i]);
        const std::string kk = key_of(c);
        if (("\n" + keys).find("\n" + kk + "\n") == std::string::npos)
            keys += kk + "\n";
    }
    stmt_t p(k->db, QML_KN_SQL_CHAT_PUT);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, chat_key ? chat_key : "", -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 4, keys.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 5, rig ? 1 : 0);
    sqlite3_bind_int64(p, 6, now_us());
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(k, "settings");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_settings_get
//  in: k; who; chat_key; keys (out); rig (out); found (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_settings_get(qml_knowledge_t * k, const qml_principal_t * who, const char * chat_key, char ** keys,
                                 int * rig, int * found)
{
    *keys = nullptr;
    *rig = 1;
    *found = 0;
    std::lock_guard<std::mutex> g(k->mu);
    stmt_t p(k->db, QML_KN_SQL_CHAT_GET);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, who->user_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, chat_key ? chat_key : "", -1, SQLITE_TRANSIENT);
    std::string v;
    const int rc = sqlite3_step(p);
    if (rc == SQLITE_ROW)
    {
        v = col_text(p, 0);
        *rig = sqlite3_column_int(p, 1);
        *found = 1;
    }
    else if (rc != SQLITE_DONE)
        return io_err(k, "settings");
    *keys = dup(v);
    return *keys ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_kn_changes
//  in: k; who; coll_ref; after; limit; out (out); n (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_changes(qml_knowledge_t * k, const qml_principal_t * who, const char * coll_ref, int64_t after, uint32_t limit,
                            qml_kn_change_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    if (who->role != QML_PRINCIPAL_ROOT && who->role != QML_PRINCIPAL_TENANT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: the change log is for tenant administrators and root");
    std::lock_guard<std::mutex> g(k->mu);
    std::string key;
    if (coll_ref && *coll_ref)
    {
        coll_row_t c;
        if (!resolve_ref(k, who, coll_ref, &c) || !may_manage(who, c))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no collection %s", coll_ref);
        key = key_of(c);
    }
    const std::string tenant = who->role == QML_PRINCIPAL_ROOT ? "" : who->tenant_id;
    stmt_t p(k->db, QML_KN_SQL_LOG_READ);
    sqlite3_bind_int64(p, 1, after);
    sqlite3_bind_text(p, 2, tenant.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 4, QML_CAST(int, std::min<uint32_t>(std::max<uint32_t>(limit, 1), 1000)));
    std::vector<qml_kn_change_t> v;
    int rc;
    while ((rc = sqlite3_step(p)) == SQLITE_ROW)
    {
        qml_kn_change_t x;
        memset(&x, 0, sizeof x);
        x.seq = sqlite3_column_int64(p, 0);
        x.at_us = sqlite3_column_int64(p, 1);
        snprintf(x.actor, sizeof x.actor, "%s", col_text(p, 2).c_str());
        snprintf(x.action, sizeof x.action, "%s", col_text(p, 3).c_str());
        snprintf(x.coll_key, sizeof x.coll_key, "%s", col_text(p, 4).c_str());
        snprintf(x.detail, sizeof x.detail, "%s", col_text(p, 5).c_str());
        v.push_back(x);
    }
    if (rc != SQLITE_DONE)
        return io_err(k, "change log");
    if (!v.empty())
    {
        *out = QML_PTR_CAST(qml_kn_change_t *, malloc(sizeof(qml_kn_change_t) * v.size()));
        if (!*out)
            return QML_ERR_NO_MEMORY;
        memcpy(*out, v.data(), sizeof(qml_kn_change_t) * v.size());
    }
    *n = v.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_agent_put
//  in: k; who; agent; refs, n_refs; rig
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_agent_put(qml_knowledge_t * k, const qml_principal_t * who, const char * agent, const char * const * refs,
                              size_t n_refs, int rig)
{
    if (!agent || !valid_id(agent))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_INVALID_ARG), "knowledge: agent id must be 1-63 of [A-Za-z0-9_.-]");
    if (who->role != QML_PRINCIPAL_TENANT && who->role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: an agent's defaults are set by the tenant's administrators");
    std::lock_guard<std::mutex> g(k->mu);
    std::string keys;
    for (size_t i = 0; i < n_refs; i++)
    {
        // the tenant's (or every tenant's) system and task collections and the agent's own; no user's personal
        // collection. Each use checks again that the requester may refer to them
        coll_row_t c;
        if (!resolve_ref(k, who, refs[i], &c))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no collection %s", refs[i]);
        const bool ok = (c.tenant == "*" && c.layer == QML_KN_SYSTEM) ||
                        (c.tenant == who->tenant_id &&
                         (c.layer == QML_KN_SYSTEM || c.layer == QML_KN_TASK || (c.layer == QML_KN_AGENT && c.owner == agent)));
        if (!ok)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: %s is not a collection agent %s may default to",
                                 refs[i], agent);
        const std::string kk = key_of(c);
        if (("\n" + keys).find("\n" + kk + "\n") == std::string::npos)
            keys += kk + "\n";
    }
    stmt_t p(k->db, QML_KN_SQL_AGENT_PUT);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, agent, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 3, keys.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(p, 4, rig ? 1 : 0);
    sqlite3_bind_int64(p, 5, now_us());
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(k, "agent settings");
    log_locked(k, who, "agent.settings", std::string(who->tenant_id) + "/" + agent, keys);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_agent_get
//  in: k; who; agent; keys (out); rig (out); found (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_agent_get(qml_knowledge_t * k, const qml_principal_t * who, const char * agent, char ** keys, int * rig,
                              int * found)
{
    *keys = nullptr;
    *rig = 1;
    *found = 0;
    std::lock_guard<std::mutex> g(k->mu);
    stmt_t p(k->db, QML_KN_SQL_AGENT_GET);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, agent ? agent : "", -1, SQLITE_TRANSIENT);
    std::string v;
    const int rc = sqlite3_step(p);
    if (rc == SQLITE_ROW)
    {
        v = col_text(p, 0);
        *rig = sqlite3_column_int(p, 1);
        *found = 1;
    }
    else if (rc != SQLITE_DONE)
        return io_err(k, "agent settings");
    *keys = dup(v);
    return *keys ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_kn_agent_delete
//  in: k; who; agent
// out: QML_OK, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_agent_delete(qml_knowledge_t * k, const qml_principal_t * who, const char * agent)
{
    if (who->role != QML_PRINCIPAL_TENANT && who->role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: an agent's defaults are set by the tenant's administrators");
    std::lock_guard<std::mutex> g(k->mu);
    stmt_t p(k->db, QML_KN_SQL_AGENT_DELETE);
    sqlite3_bind_text(p, 1, who->tenant_id, -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(p, 2, agent ? agent : "", -1, SQLITE_TRANSIENT);
    if (sqlite3_step(p) != SQLITE_DONE)
        return io_err(k, "agent settings");
    log_locked(k, who, "agent.settings.delete", std::string(who->tenant_id) + "/" + (agent ? agent : ""), "");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_kn_resolve
//  in: k; who; refs, n_refs; chat_key; keys (out); rig (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_kn_resolve(qml_knowledge_t * k, const qml_principal_t * who, const char * const * refs, size_t n_refs,
                            const char * chat_key, char ** keys, int * rig)
{
    *keys = nullptr;
    *rig = 1;
    std::string out;
    if (n_refs)
    {
        std::lock_guard<std::mutex> g(k->mu);
        for (size_t i = 0; i < n_refs; i++)
        {
            coll_row_t c;
            if (!resolve_ref(k, who, refs[i], &c))
                return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_NOT_FOUND), "knowledge: no collection %s", refs[i]);
            if (!may_refer(k, who, c))
                return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_DENIED), "knowledge: may not refer to %s", refs[i]);
            out += key_of(c) + "\n";
        }
        *keys = dup(out);
        return *keys ? QML_OK : QML_ERR_NO_MEMORY;
    }
    // the chat's setting, else the agent's default (a request made as an agent), else the caller's default
    char * v = nullptr;
    int found = 0;
    qml_status_t r = QML_OK;
    if (chat_key && *chat_key)
        r = qml_kn_settings_get(k, who, chat_key, &v, rig, &found);
    if (r == QML_OK && !found && who->agent_id[0])
    {
        free(v);
        r = qml_kn_agent_get(k, who, who->agent_id, &v, rig, &found);
    }
    if (r == QML_OK && !found)
    {
        free(v);
        r = qml_kn_settings_get(k, who, "", &v, rig, &found);
    }
    if (r != QML_OK)
        return r;
    // settings saved earlier: every collection checked again (deleted, member removed)
    {
        std::lock_guard<std::mutex> g(k->mu);
        for (const std::string & key : split_lines(v ? v : ""))
        {
            coll_row_t c;
            if (resolve_ref(k, who, key.c_str(), &c) && may_refer(k, who, c))
                out += key + "\n";
        }
    }
    free(v);
    *keys = dup(out);
    return *keys ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : names_collection
//whether a question calls a collection by its name: every word of the name (two characters or more, the parts in
//parentheses left out: "인사 규정 (샘플)" -> 인사, 규정) appears in the question ("인사 관련 규정 알려줘")
//  in: c — collection; question; found (out, may be NULL) — how many of the name's words the question has
// out: true when it has all of them
//------------------------------------------------------------
static bool names_collection(const coll_row_t & c, const std::string & question, int * found)
{
    std::string name;
    int depth = 0;
    for (char ch : c.name.empty() ? c.id : c.name)
    {
        depth += ch == '(' || ch == '[';
        if (!depth)
            name += ch == '-' || ch == '_' || ch == '/' ? ' ' : ch;
        depth -= (ch == ')' || ch == ']') && depth > 0;
    }
    std::string q = question;
    for (char & ch : q)
        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
    int words = 0, hit = 0;
    size_t at = 0;
    while (at < name.size())
    {
        while (at < name.size() && isspace(QML_CAST(unsigned char, name[at])))
            at++;
        size_t e = at;
        while (e < name.size() && !isspace(QML_CAST(unsigned char, name[e])))
            e++;
        std::string w = name.substr(at, e - at);
        for (char & ch : w)
            ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
        at = e;
        if (w.size() < 2)
            continue;
        words++;
        // an ASCII word as a whole word ("IT" is not the "it" of "capital"); Korean words take particles: contained
        bool ascii = true;
        for (char ch : w)
            ascii = ascii && QML_CAST(unsigned char, ch) < 0x80;
        bool in = false;
        for (size_t f = q.find(w); f != std::string::npos && !in; f = q.find(w, f + 1))
            in = !ascii || ((f == 0 || !isalnum(QML_CAST(unsigned char, q[f - 1]))) &&
                            (f + w.size() >= q.size() || !isalnum(QML_CAST(unsigned char, q[f + w.size()]))));
        hit += in;
    }
    if (found)
        *found = hit;
    return words > 0 && hit == words;
}

//------------------------------------------------------------
//Func : qml_kn_select
//  in: k; who; keys; question; qvec, dim; p; block (out); n_rows (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_kn_select(qml_knowledge_t * k, const qml_principal_t * who, const char * keys, const char * question,
                           const float * qvec, uint32_t dim, const qml_kn_params_t * p, char ** block, int * n_rows)
{
    *block = nullptr;
    *n_rows = 0;
    std::lock_guard<std::mutex> g(k->mu);
    std::vector<coll_row_t> colls;
    for (const std::string & key : split_lines(keys ? keys : ""))
    {
        coll_row_t c;
        if (resolve_ref(k, who, key.c_str(), &c) && may_refer(k, who, c))
            colls.push_back(c);
    }
    if (colls.empty() || !question || !*question)
    {
        *block = dup("");
        return *block ? QML_OK : QML_ERR_NO_MEMORY;
    }
    const size_t want = std::max<uint32_t>(p->lex_k, p->top_k);
    // 1. cosine over the collections' vectors (cached per collection version); a collection the question names
    // ("인사 규정 알려줘") gives its closest records whatever their score
    std::vector<std::pair<float, int64_t>> cos, named, ident;
    std::vector<std::pair<float, std::pair<int64_t, const std::vector<std::string> *>>> some;   // records with some of them
    // the question's identifiers; digits alone ("1부터 100까지") match amounts and dates everywhere and do not count, as
    // in the BM25 query below
    std::vector<std::string> qid = lines_of(qml_text_idents(question));
    qid.erase(std::remove_if(qid.begin(), qid.end(), [](const std::string & x) { return x.find_first_not_of("0123456789.,") == std::string::npos; }),
              qid.end());
    std::map<int64_t, float> thr_of;                          // each record's threshold (its collection's)
    if (qvec && dim)
        for (const coll_row_t & c : colls)
        {
            vec_cache_t & vc = k->cache[c.pk];
            if (vc.version != c.version || vc.dim != dim)
            {
                vc = vec_cache_t();
                vc.version = c.version;
                vc.dim = dim;
                stmt_t s(k->db, QML_KN_SQL_REC_VECS);
                sqlite3_bind_int64(s, 1, c.pk);
                sqlite3_bind_int(s, 2, QML_CAST(int, dim));
                while (sqlite3_step(s) == SQLITE_ROW)
                    if (sqlite3_column_bytes(s, 1) == QML_CAST(int, dim * sizeof(float)))
                    {
                        vc.ids.push_back(sqlite3_column_int64(s, 0));
                        const float * f = QML_PTR_CAST(const float *, sqlite3_column_blob(s, 1));
                        vc.vecs.insert(vc.vecs.end(), f, f + dim);
                        vc.codes.resize(vc.codes.size() + k_code_words);
                        sign_code(f, dim, vc.codes.data() + vc.codes.size() - k_code_words);
                    }
                // each record's identifiers (a question that names them all: qml_kn_select below) and source
                std::vector<std::string> src;
                {
                    std::unordered_map<int64_t, size_t> at;
                    for (size_t i = 0; i < vc.ids.size(); i++)
                        at[vc.ids[i]] = i;
                    vc.idents.assign(vc.ids.size(), {});
                    src.assign(vc.ids.size(), std::string());
                    stmt_t t(k->db, QML_KN_SQL_REC_TEXTS);
                    sqlite3_bind_int64(t, 1, c.pk);
                    while (sqlite3_step(t) == SQLITE_ROW)
                    {
                        auto it = at.find(sqlite3_column_int64(t, 0));
                        if (it != at.end())
                        {
                            vc.idents[it->second] = lines_of(qml_text_idents(col_text(t, 1).c_str()));
                            src[it->second] = col_text(t, 2);
                        }
                    }
                }
                // the collection's threshold, between two sides the engine measures:
                // unrelated questions (the probes: the closest record for each) - their highest plus the spread above
                // their median; related text - how close each record is to its nearest other record (median). The
                // threshold is the middle of the two (unrelated side alone below 3 records); a fixed probe_margin
                // instead puts it at the probes' 75th percentile + that margin
                if (p->probes && p->n_probes >= 4 && !vc.ids.empty())
                {
                    std::vector<float> best(p->n_probes, -1.0f);
                    for (uint32_t pi = 0; pi < p->n_probes; pi++)
                        for (size_t i : near_rows(vc, p->probes + QML_CAST(size_t, pi) * dim))
                            best[pi] = std::max(best[pi], QML_CAST(float, qml_cpu_ops()->dot_f32(&vc.vecs[i * dim], p->probes + QML_CAST(size_t, pi) * dim, dim)));
                    std::sort(best.begin(), best.end(), std::greater<float>());
                    const float top = best[0], med = 0.5f * (best[(p->n_probes - 1) / 2] + best[p->n_probes / 2]);
                    const float unrelated = top + (top - med);
                    // nearest other record of up to 128 records (spread over the collection), of another source when the
                    // collection has more than one: the pieces of one document are alike (nearest 0.90 for a 40-article
                    // document split in three) and set the threshold above every question about it (0.70 against
                    // 0.52-0.63). An attached file's index (one file) has the unrelated side alone; a collection of one
                    // source otherwise keeps every pair (records written apart: the related side kept "1부터 100까지
                    // 더하면?" out of the purchase rules, the unrelated side alone let it in)
                    const bool one_file = c.id.size() == 18 && c.id.compare(0, 2, "f-") == 0;
                    const bool sources = std::find_if(src.begin(), src.end(), [&](const std::string & x) { return x != src[0]; }) != src.end();
                    std::vector<float> near;
                    const size_t n = vc.ids.size(), step = std::max<size_t>(1, n / 128);
                    for (size_t a = 0; n >= 3 && !one_file && a < n; a += step)
                    {
                        float m = -1.0f;
                        for (size_t b : near_rows(vc, &vc.vecs[a * dim]))
                            if (a != b && (!sources || src[a] != src[b]))
                                m = std::max(m, QML_CAST(float, qml_cpu_ops()->dot_f32(&vc.vecs[a * dim], &vc.vecs[b * dim], dim)));
                        if (m > -1.0f)
                            near.push_back(m);
                    }
                    std::sort(near.begin(), near.end());
                    const float related = near.empty() ? -1.0f : 0.5f * (near[(near.size() - 1) / 2] + near[near.size() / 2]);
                    float t = p->probe_margin > 0.0f ? best[p->n_probes / 4] + p->probe_margin
                              : related > 0.0f       ? 0.5f * (unrelated + related)
                                                     : unrelated;
                    vc.threshold = std::min(0.85f, std::max(0.30f, t));
                    vc.unrelated = top;
                    // the collection's name and description: how close the unrelated probes come to them
                    const std::string nm = (c.name.empty() ? c.id : c.name) + (c.desc.empty() ? "" : ". " + c.desc);
                    vc.name_vec.assign(dim, 0.0f);
                    if (p->embed && p->embed(p->embed_ctx, nm.c_str(), vc.name_vec.data(), dim) == 0)
                    {
                        std::vector<float> pn(p->n_probes);
                        for (uint32_t pi = 0; pi < p->n_probes; pi++)
                        {
                            float d = 0.0f;
                            for (uint32_t j = 0; j < dim; j++)
                                d += vc.name_vec[j] * p->probes[QML_CAST(size_t, pi) * dim + j];
                            pn[pi] = d;
                        }
                        std::sort(pn.begin(), pn.end(), std::greater<float>());
                        const float ntop = pn[0], nmed = 0.5f * (pn[(p->n_probes - 1) / 2] + pn[p->n_probes / 2]);
                        vc.name_thr = std::min(0.85f, std::max(0.30f, ntop + (ntop - nmed)));
                        vc.name_top = ntop;
                    }
                    else
                        vc.name_vec.clear();
                    qml_log(QML_LOG_INFO, "knowledge",
                            "collection %s/%s (%zu records): unrelated questions reach %.3f (median %.3f), records' nearest %.3f, threshold %.3f; "
                            "its name: threshold %.3f",
                            c.tenant.c_str(), c.id.c_str(), n, QML_CAST(double, top), QML_CAST(double, med), QML_CAST(double, related), QML_CAST(double, vc.threshold), QML_CAST(double, vc.name_thr));
                }
            }
            const float thr = vc.threshold >= 0.0f ? vc.threshold : p->min_cos;
            // named: its name's words are in the question, or the question is about it (close to its name)
            float name_cos = -1.0f;
            if (!vc.name_vec.empty() && vc.name_vec.size() == dim)
                name_cos = QML_CAST(float, qml_cpu_ops()->dot_f32(vc.name_vec.data(), qvec, dim));
            // three ways: every word of the name; the meaning of the name (above where unrelated questions reach); or one
            // of its words together with a meaning closer than any unrelated probe (a typo or another word for the rest:
            // "인사관리 쥬정" for "인사 규정")
            int name_words = 0;
            const bool all_words = names_collection(c, question, &name_words);
            const bool is_named = all_words || (vc.name_thr > 0.0f && name_cos >= vc.name_thr) ||
                                  (name_words > 0 && vc.name_top > 0.0f && name_cos > vc.name_top);
            if (name_cos >= 0.0f)
                qml_log(QML_LOG_DEBUG, "knowledge", "question to the name of %s: %.3f (threshold %.3f, probes reach %.3f, name words %d)%s",
                        c.id.c_str(), QML_CAST(double, name_cos), QML_CAST(double, vc.name_thr), QML_CAST(double, vc.name_top), name_words, is_named ? " named" : "");
            // the records near the question (all up to k_bits_from), and every record holding one of its identifiers
            std::vector<size_t> rows = near_rows(vc, qvec);
            if (rows.size() < vc.ids.size() && !qid.empty())
            {
                for (size_t i = 0; i < vc.idents.size(); i++)
                    for (const std::string & x : qid)
                        if (std::binary_search(vc.idents[i].begin(), vc.idents[i].end(), x))
                        {
                            rows.push_back(i);
                            break;
                        }
                std::sort(rows.begin(), rows.end());
                rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            }
            for (size_t i : rows)
            {
                const float d = QML_CAST(float, qml_cpu_ops()->dot_f32(vc.vecs.data() + i * dim, qvec, dim));
                cos.emplace_back(d, vc.ids[i]);
                thr_of[vc.ids[i]] = thr;
                if (!qid.empty() && i < vc.idents.size() && d >= (vc.unrelated >= 0.0f ? vc.unrelated : thr - 0.1f))
                {
                    if (std::includes(vc.idents[i].begin(), vc.idents[i].end(), qid.begin(), qid.end()))
                        ident.emplace_back(d, vc.ids[i]);
                    else if (qid.size() > 1)
                        some.push_back({ d, { vc.ids[i], &vc.idents[i] } });
                }
                if (is_named)
                    named.emplace_back(d, vc.ids[i]);
            }
        }
    if (cos.size() > want)
    {
        std::partial_sort(cos.begin(), cos.begin() + QML_CAST(ptrdiff_t, want), cos.end(),
                          [](const std::pair<float, int64_t> & a, const std::pair<float, int64_t> & b) { return a.first > b.first; });
        cos.resize(want);
    }
    else
        std::sort(cos.begin(), cos.end(),
                  [](const std::pair<float, int64_t> & a, const std::pair<float, int64_t> & b) { return a.first > b.first; });
    // 2. BM25 of the question terms inside the collections
    std::vector<int64_t> lex;
    if (char * q0 = qml_rig_lex(question, 1))
    {
        // terms of digits only ("100", "1") match amounts and dates everywhere: they do not count as a shared term
        // (the multi-agent rule search left pure numbers out of the BM25 query too)
        std::string qs;
        for (size_t a = 0; a < strlen(q0);)
        {
            size_t e = std::string(q0).find(" OR ", a);
            const std::string term = std::string(q0).substr(a, e == std::string::npos ? std::string::npos : e - a);
            if (term.find_first_not_of("\"0123456789.,") != std::string::npos)
                qs += (qs.empty() ? "" : " OR ") + term;
            a = e == std::string::npos ? strlen(q0) : e + 4;
        }
        free(q0);
        const std::string up = unit_phrases(question);
        if (!up.empty())
            qs += (qs.empty() ? "" : " OR ") + up;
        char * q = dup(qs);
        if (q && *q)
        {
            // each collection's word index (RIG's), the best of them all by bm25; a query the index does not read goes
            // to the FTS5 table
            std::vector<std::pair<double, int64_t>> hits;
            bool read = true;
            std::vector<uint32_t> rows(want);
            std::vector<double> scores(want);
            for (const coll_row_t & c : colls)
            {
                lex_cache_t & lc = words_of(k, c);
                uint32_t m = 0;
                if (!lc.words || qml_words_find(lc.words.get(), q, QML_CAST(uint32_t, want), rows.data(), scores.data(), &m) != 0)
                {
                    read = false;
                    break;
                }
                for (uint32_t j = 0; j < m; j++)
                    hits.emplace_back(scores[j], lc.ids[rows[j]]);
            }
            if (read)
            {
                std::sort(hits.begin(), hits.end(), [](const std::pair<double, int64_t> & x, const std::pair<double, int64_t> & y) {
                    return QML_FLOAT_NOT_EQ(x.first, y.first) ? x.first > y.first : x.second < y.second;
                });
                for (size_t j = 0; j < hits.size() && j < want; j++)
                    lex.push_back(hits[j].second);
            }
            else
            {
                std::string tags;
                for (const coll_row_t & c : colls)
                    tags += (tags.empty() ? "" : " OR ") + std::string("tag:\"c") + std::to_string(c.pk) + "\"";
                // the match expression is data bound to ?1 of QML_KN_SQL_REC_LEX: collection tag terms AND question terms
                const std::string mx = "(" + tags + ") AND (" + q + ")";
                stmt_t s(k->db, QML_KN_SQL_REC_LEX);
                sqlite3_bind_text(s, 1, mx.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int(s, 2, QML_CAST(int, want));
                while (sqlite3_step(s) == SQLITE_ROW)
                    lex.push_back(sqlite3_column_int64(s, 0));
            }
        }
        free(q);
    }
    // no vectors (no embedding model): the identifier rule on the word ranks alone. A question naming identifiers
    // ("제7", "a-12") takes the records holding every one of them, in word rank order; none holds them all: for each
    // identifier the best record holding it; an identifier no record holds: the word ranks as they are
    if (!(qvec && dim) && !qid.empty())
    {
        std::map<int64_t, const std::vector<std::string> *> held;
        for (const coll_row_t & c : colls)
        {
            const lex_cache_t & lc = words_of(k, c);
            for (size_t i = 0; i < lc.ids.size() && i < lc.idents.size(); i++)
                for (const std::string & x : qid)
                    if (std::binary_search(lc.idents[i].begin(), lc.idents[i].end(), x))
                    {
                        held[lc.ids[i]] = &lc.idents[i];
                        break;
                    }
        }
        auto has = [&](int64_t id, const std::string & x) {
            auto it = held.find(id);
            return it != held.end() && std::binary_search(it->second->begin(), it->second->end(), x);
        };
        std::vector<int64_t> order = lex, all;
        for (const auto & kv : held)
            if (std::find(lex.begin(), lex.end(), kv.first) == lex.end())
                order.push_back(kv.first);
        for (int64_t id : order)
            if (std::all_of(qid.begin(), qid.end(), [&](const std::string & x) { return has(id, x); }))
                all.push_back(id);
        if (all.empty() && qid.size() > 1)
            for (const std::string & x : qid)
            {
                auto it = std::find_if(order.begin(), order.end(), [&](int64_t id) { return has(id, x); });
                if (it == order.end())
                {
                    all.clear();
                    break;
                }
                if (std::find(all.begin(), all.end(), *it) == all.end())
                    all.push_back(*it);
            }
        if (!all.empty())
            lex.swap(all);
    }
    // relevance gate: a record the question is not close to stays out (a turn about something else gets no block)
    std::map<int64_t, float> cos_of;
    for (const auto & c : cos)
        cos_of[c.second] = c.first;
    auto thr = [&](int64_t id) {
        auto it = thr_of.find(id);
        return it != thr_of.end() ? it->second : p->min_cos;
    };
    if (qvec && dim && !cos.empty())
        qml_log(QML_LOG_DEBUG, "knowledge", "question closest %.3f (threshold %.3f), lexical hits %zu", QML_CAST(double, cos[0].first), QML_CAST(double, thr(cos[0].second)),
                lex.size());
    if (qvec && dim && (p->min_cos > 0.0f || p->probes))
    {
        std::vector<std::pair<float, int64_t>> keep;
        for (const auto & c : cos)
            // a shared term lowers the fixed min_cos by 0.1; a threshold measured for the collection is used as it is
            if (c.first >= thr(c.second) ||
                (!thr_of.count(c.second) && c.first >= thr(c.second) - 0.1f && std::find(lex.begin(), lex.end(), c.second) != lex.end()))
                keep.push_back(c);
        // the named collections' closest records stay (top_k of them)
        std::sort(named.begin(), named.end(), [](const std::pair<float, int64_t> & a, const std::pair<float, int64_t> & b) { return a.first > b.first; });
        for (size_t i = 0; i < named.size() && i < p->top_k; i++)
            if (std::find_if(keep.begin(), keep.end(), [&](const std::pair<float, int64_t> & x) { return x.second == named[i].second; }) == keep.end())
                keep.push_back(named[i]);
        std::sort(keep.begin(), keep.end(), [](const std::pair<float, int64_t> & a, const std::pair<float, int64_t> & b) { return a.first > b.first; });
        cos.swap(keep);
        std::vector<int64_t> lkeep;
        for (int64_t id : lex)
        {
            auto it = cos_of.find(id);
            if (it != cos_of.end() && it->second >= thr(id) - (thr_of.count(id) ? 0.0f : 0.1f))
                lkeep.push_back(id);
        }
        lex.swap(lkeep);
    }
    // a question that names identifiers ("제7조", a part number): the records holding every one of them, closer to it than
    // any unrelated probe came, are where its answer is (RIG's identifier filter); the rest stay out. Before, a document's
    // pieces were all alike (nearest 0.90), its measured threshold 0.70 kept every piece out and an attached 40-article
    // document answered none of five article questions
    // no record holds them all ("제38조와 제39조" in two pieces): for each identifier the closest record holding it
    if (ident.empty() && !some.empty())
    {
        std::sort(some.begin(), some.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        size_t found = 0;
        for (const std::string & q : qid)
            for (const auto & r : some)
                if (std::binary_search(r.second.second->begin(), r.second.second->end(), q))
                {
                    if (std::find_if(ident.begin(), ident.end(), [&](const std::pair<float, int64_t> & x) { return x.second == r.second.first; }) ==
                        ident.end())
                        ident.emplace_back(r.first, r.second.first);
                    found++;
                    break;
                }
        if (found < qid.size())
            ident.clear();                                     // an identifier no record holds: the question is not about these
    }
    if (!ident.empty())
    {
        std::sort(ident.begin(), ident.end(), [](const std::pair<float, int64_t> & a, const std::pair<float, int64_t> & b) { return a.first > b.first; });
        std::vector<int64_t> lkeep;
        for (int64_t id : lex)
            if (std::find_if(ident.begin(), ident.end(), [&](const std::pair<float, int64_t> & x) { return x.second == id; }) != ident.end())
                lkeep.push_back(id);
        cos.swap(ident);
        lex.swap(lkeep);
    }
    // 3. reciprocal-rank fusion
    std::map<int64_t, double> score;
    for (size_t i = 0; i < cos.size(); i++)
        score[cos[i].second] += 1.0 / (60.0 + QML_CAST(double, i) + 1.0);
    for (size_t i = 0; i < lex.size(); i++)
        score[lex[i]] += 1.0 / (60.0 + QML_CAST(double, i) + 1.0);
    std::vector<std::pair<double, int64_t>> ranked;
    for (const auto & kv : score)
        ranked.emplace_back(kv.second, kv.first);
    std::sort(ranked.begin(), ranked.end(), [](const std::pair<double, int64_t> & a, const std::pair<double, int64_t> & b) {
        return QML_FLOAT_NOT_EQ(a.first, b.first) ? a.first > b.first : a.second < b.second;
    });
    // 4. the block: records in rank order while they fit
    std::map<int64_t, std::string> names;
    for (const coll_row_t & c : colls)
        names[c.pk] = c.name.empty() ? c.id : c.name;
    std::string o;
    size_t used = 0;
    int n = 0;
    for (const auto & r : ranked)
    {
        if (QML_CAST(uint32_t, n) >= p->top_k)
            break;
        stmt_t s(k->db, QML_KN_SQL_REC_BLOCK);
        sqlite3_bind_int64(s, 1, r.second);
        if (sqlite3_step(s) != SQLITE_ROW)
            continue;
        const std::string src = col_text(s, 1), title = col_text(s, 2);
        std::string line = "- [" + names[sqlite3_column_int64(s, 0)] + (src.empty() ? "" : " / " + src) + "] " +
                           (title.empty() ? "" : title + ": ") + cut_around(col_text(s, 3), qid, p->record_chars);
        for (char & ch : line)
            if (ch == '\n')
                ch = ' ';
        const size_t cost = utf8_chars(line) + 1;
        if (p->max_chars && n && used + cost > p->max_chars)
            continue;                                         // a shorter lower-ranked record may still fit
        used += cost;
        o += line + "\n";
        n++;
    }
    if (n)
        o = qml_text("knowledge.header", QML_LANG_KO) + o;
    *block = dup(o);
    *n_rows = n;
    return *block ? QML_OK : QML_ERR_NO_MEMORY;
}
