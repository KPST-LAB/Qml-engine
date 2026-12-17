// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_ugm.cpp — SentencePiece unigram tokenizer (see qml_ugm.h)

#include "model/tokenizer/qml_ugm.h"
#include "common/qml_common.h"
#include "common/qml_json.h"

#include "model/gguf/qml_gguf_file.h"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace
{
const char k_space[] = "\xE2\x96\x81";          // U+2581, how SentencePiece writes a space
const double k_unk_penalty = 10.0;

//------------------------------------------------------------
//Func : utf8_len
//  in: b — first byte of a UTF-8 sequence
// out: sequence length (1 for a stray continuation byte)
//------------------------------------------------------------
inline size_t utf8_len(uint8_t b)
{
    static const uint8_t k_len[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    return k_len[b >> 4];
}

//------------------------------------------------------------
//Type : node_t — node of the piece trie: its children are the nodes kid .. kid + n - 1, in ascending order of byte
//------------------------------------------------------------
struct node_t
{
    uint32_t kid = 0;     // first child
    int32_t  id = -1;     // piece that ends here, -1: none
    uint16_t n = 0;       // children
    uint8_t  byte = 0;    // byte of the edge into this node
};
} // namespace

//------------------------------------------------------------
//Type : qml_ugm — vocabulary, piece lookup and the normalization map
//------------------------------------------------------------
struct qml_ugm
{
    std::vector<std::string>                     text;    // piece bytes by id
    std::vector<float>                           score;
    std::vector<int32_t>                         type;    // GGUF token type (1 normal, 2 unknown, 3 control, 4 user, 5 unused, 6 byte)
    std::vector<node_t>                          trie;    // matchable pieces (normal, user-defined, unused) by their bytes, node 0 = root
    double                                       unk_score = 0;
    int32_t                                      bos = 0, eos = 2, unk = 3;
    bool                                         add_bos = true, add_eos = true;
    bool                                         add_space_prefix = true, merge_spaces = true;
    // precompiled character map: XCDA (uint32 units) + NUL-separated replacement strings
    std::vector<uint32_t>                        xcda;
    std::string                                  repl;
};

namespace
{
//------------------------------------------------------------
//Func : xcda_base / xcda_lcheck / xcda_leaf / xcda_value
//fields of a packed XCDA unit (SentencePiece normalizer, as llama.cpp reads it)
//  in: u — unit
// out: field
//------------------------------------------------------------
inline uint32_t xcda_base(uint32_t u)
{
    return (u >> 10) << ((u & (1U << 9)) >> 6);
}
inline uint32_t xcda_lcheck(uint32_t u)
{
    return u & ((1U << 31) | 0xff);
}
inline bool xcda_leaf(uint32_t u)
{
    return (u >> 8) & 1;
}
inline uint32_t xcda_value(uint32_t u)
{
    return u & ((1U << 31) - 1);
}

//------------------------------------------------------------
//Func : normalize_prefix
//the normalized form of the input at off: the longest match in the character map, else the
//code point itself (an invalid sequence becomes U+FFFD)
//  in: t — tokenizer; s, n — input; off — position
//  in: rep (out), rep_n (out) — replacement bytes; out: consumed input bytes
// out: input bytes consumed
//------------------------------------------------------------
size_t normalize_prefix(const qml_ugm * t, const char * s, size_t n, size_t off, const char ** rep, size_t * rep_n)
{
    if (!t->xcda.empty())
    {
        size_t best_len = 0, best_val = 0;
        uint32_t node = xcda_base(t->xcda[0]);
        for (size_t p = off; p < n; p++)
        {
            const uint8_t c = QML_CAST(uint8_t, s[p]);
            if (!c)
                break;
            node ^= c;
            if (node >= t->xcda.size() || xcda_lcheck(t->xcda[node]) != c)
                break;
            const bool leaf = xcda_leaf(t->xcda[node]);
            node ^= xcda_base(t->xcda[node]);
            if (node >= t->xcda.size())
                break;
            if (leaf)
            {
                best_len = p - off + 1;
                best_val = xcda_value(t->xcda[node]);
            }
        }
        if (best_len && best_val < t->repl.size())
        {
            *rep = t->repl.data() + best_val;
            *rep_n = strlen(*rep);
            return best_len;
        }
    }
    size_t l = utf8_len(QML_CAST(uint8_t, s[off]));
    bool ok = off + l <= n;
    for (size_t k = 1; ok && k < l; k++)
        ok = (QML_CAST(uint8_t, s[off + k]) & 0xC0) == 0x80;
    if (!ok)
    {
        static const char k_fffd[] = "\xEF\xBF\xBD";
        *rep = k_fffd;
        *rep_n = 3;
        return 1;
    }
    *rep = s + off;
    *rep_n = l;
    return l;
}

//------------------------------------------------------------
//Func : normalize
//character map, space folding, space prefix, spaces as U+2581
//  in: t — tokenizer; s, n — input
// out: normalized bytes
//------------------------------------------------------------
std::string normalize(const qml_ugm * t, const char * s, size_t n)
{
    std::string out;
    out.reserve(n * 3 / 2 + 8);
    bool prepended = false, in_word = false;
    for (size_t off = 0; off < n;)
    {
        const char * rep = nullptr;
        size_t rep_n = 0;
        off += normalize_prefix(t, s, n, off, &rep, &rep_n);
        for (size_t i = 0; i < rep_n; i++)
        {
            const char c = rep[i];
            if (c != ' ')
            {
                if (!in_word)
                {
                    in_word = true;
                    if ((t->add_space_prefix && !prepended) || t->merge_spaces)
                    {
                        out += k_space;
                        prepended = true;
                    }
                }
                out.push_back(c);
            }
            else
            {
                in_word = false;
                if (!t->merge_spaces)
                    out += k_space;
            }
        }
    }
    return out;
}

//------------------------------------------------------------
//Type : best_t — Viterbi cell: best path ending at a byte position
//------------------------------------------------------------
struct best_t
{
    int32_t id;
    size_t  from;
    double  score;
};

//------------------------------------------------------------
//Func : trie_build
//the trie of the given pieces, level by level; of pieces with the same bytes the lowest id stays
//  in: t — tokenizer (text filled); ids — matchable piece ids (sorted here)
// out: none (t->trie)
//------------------------------------------------------------
void trie_build(qml_ugm * t, std::vector<int32_t> & ids)
{
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        const std::string & x = t->text[QML_CAST(size_t, a)], & y = t->text[QML_CAST(size_t, b)];
        const int c = memcmp(x.data(), y.data(), std::min(x.size(), y.size()));
        return c ? c < 0 : x.size() != y.size() ? x.size() < y.size() : a < b;
    });
    struct span_t
    {
        uint32_t node;
        size_t   lo, hi, depth;                           // ids[lo .. hi - 1] share their first depth bytes
    };
    std::vector<span_t> todo;
    t->trie.assign(1, node_t {});
    todo.push_back({ 0, 0, ids.size(), 0 });
    for (size_t q = 0; q < todo.size(); q++)
    {
        const span_t sp = todo[q];
        size_t lo = sp.lo;
        if (lo < sp.hi && t->text[QML_CAST(size_t, ids[lo])].size() == sp.depth)
        {
            t->trie[sp.node].id = ids[lo];
            while (lo < sp.hi && t->text[QML_CAST(size_t, ids[lo])].size() == sp.depth)
                lo++;
        }
        const uint32_t kid = QML_CAST(uint32_t, t->trie.size());
        uint32_t nk = 0;
        for (size_t a = lo; a < sp.hi;)
        {
            const uint8_t c = QML_CAST(uint8_t, t->text[QML_CAST(size_t, ids[a])][sp.depth]);
            size_t b = a + 1;
            while (b < sp.hi && QML_CAST(uint8_t, t->text[QML_CAST(size_t, ids[b])][sp.depth]) == c)
                b++;
            node_t nd;
            nd.byte = c;
            t->trie.push_back(nd);
            todo.push_back({ kid + nk, a, b, sp.depth + 1 });
            nk++;
            a = b;
        }
        t->trie[sp.node].kid = kid;
        t->trie[sp.node].n = QML_CAST(uint16_t, nk);
    }
}

//------------------------------------------------------------
//Func : trie_child
//  in: t — tokenizer; nd — node; c — next byte
// out: child node, 0 when no piece goes on with c (the root is no node's child)
//------------------------------------------------------------
inline uint32_t trie_child(const qml_ugm * t, uint32_t nd, uint8_t c)
{
    const node_t & p = t->trie[nd];
    uint32_t lo = p.kid, hi = p.kid + p.n;
    while (lo < hi)
    {
        const uint32_t mid = (lo + hi) / 2;
        if (t->trie[mid].byte < c)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < p.kid + p.n && t->trie[lo].byte == c ? lo : 0;
}
} // namespace

//------------------------------------------------------------
//Func : qml_ugm_create
//  in: gguf — qml_gguf_t; out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_ugm_create(const void * gguf, qml_ugm_t ** out)
{
    *out = nullptr;
    const qml_gguf_t * g = QML_PTR_CAST(const qml_gguf_t *, gguf);
    const int64_t km = qml_gguf_find_key(g, "tokenizer.ggml.model");
    if (km < 0 || strcmp(qml_gguf_get_val_str(g, km), "t5"))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "not a unigram (t5) vocabulary");
    const int64_t kt = qml_gguf_find_key(g, "tokenizer.ggml.tokens"), ks = qml_gguf_find_key(g, "tokenizer.ggml.scores"),
                  ky = qml_gguf_find_key(g, "tokenizer.ggml.token_type");
    if (kt < 0 || ks < 0 || ky < 0 || qml_gguf_get_arr_n(g, kt) != qml_gguf_get_arr_n(g, ks) ||
        qml_gguf_get_arr_n(g, kt) != qml_gguf_get_arr_n(g, ky))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokens / scores / token_type missing");
    qml_ugm * t = new (std::nothrow) qml_ugm;
    if (!t)
        return QML_ERR_NO_MEMORY;
    const size_t nv = qml_gguf_get_arr_n(g, kt);
    const float * sc = QML_PTR_CAST(const float *, qml_gguf_get_arr_data(g, ks));
    const int32_t * ty = QML_PTR_CAST(const int32_t *, qml_gguf_get_arr_data(g, ky));
    t->text.resize(nv);
    t->score.assign(sc, sc + nv);
    t->type.assign(ty, ty + nv);
    double min_score = DBL_MAX;
    for (size_t i = 0; i < nv; i++)
        t->text[i] = qml_gguf_get_arr_str(g, kt, i);
    std::vector<int32_t> match;
    for (size_t i = 0; i < nv; i++)
    {
        const int32_t y = t->type[i];
        if (y == 1)
            min_score = std::min(min_score, QML_CAST(double, t->score[i]));
        if ((y == 1 || y == 4 || y == 5) && !t->text[i].empty())
            match.push_back(QML_CAST(int32_t, i));
    }
    trie_build(t, match);
    t->unk_score = (QML_FLOAT_EQ(min_score, DBL_MAX) ? 0.0 : min_score) - k_unk_penalty;
    auto i32 = [&](const char * k, int32_t def) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? QML_CAST(int32_t, qml_gguf_get_val_u32(g, i)) : def;
    };
    auto flag = [&](const char * k, bool def) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? qml_gguf_get_val_bool(g, i) : def;
    };
    t->bos = i32("tokenizer.ggml.bos_token_id", 0);
    t->eos = i32("tokenizer.ggml.eos_token_id", 2);
    t->unk = i32("tokenizer.ggml.unknown_token_id", 3);
    t->add_bos = flag("tokenizer.ggml.add_bos_token", true);
    t->add_eos = flag("tokenizer.ggml.add_eos_token", true);
    t->add_space_prefix = flag("tokenizer.ggml.add_space_prefix", true);
    t->merge_spaces = flag("tokenizer.ggml.remove_extra_whitespaces", true);
    const int64_t kc = qml_gguf_find_key(g, "tokenizer.ggml.precompiled_charsmap");
    if (kc >= 0)
    {
        const size_t n = qml_gguf_get_arr_n(g, kc);
        const uint8_t * p = QML_PTR_CAST(const uint8_t *, qml_gguf_get_arr_data(g, kc));
        uint32_t xbytes = 0;
        if (n >= 4)
            memcpy(&xbytes, p, 4);
        if (n < 4 || QML_CAST(size_t, xbytes) + 4 > n || xbytes % 4)
        {
            delete t;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "precompiled_charsmap: bad size");
        }
        t->xcda.resize(xbytes / 4);
        memcpy(t->xcda.data(), p + 4, xbytes);
        t->repl.assign(QML_PTR_CAST(const char *, p) + 4 + xbytes, n - 4 - xbytes);
    }
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ugm_create_json
//  in: path — tokenizer.json; out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (not a Unigram model), QML_ERR_FORMAT, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_ugm_create_json(const char * path, qml_ugm_t ** out)
{
    *out = nullptr;
    std::string txt;
    qml_json_t j;
    if (!path || !qml_file_read(path, txt))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "tokenizer.json: read");
    if (!qml_json_parse(txt.data(), txt.size(), &j, nullptr))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: JSON");
    const qml_json_t * m = j.get("model");
    const qml_json_t * ty = m ? m->get("type") : nullptr, * vo = m ? m->get("vocab") : nullptr, * uk = m ? m->get("unk_id") : nullptr;
    if (!ty || ty->str != "Unigram" || !vo || vo->kind != qml_json_t::ARR || vo->arr.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tokenizer.json: not a Unigram model");
    qml_ugm * t = new (std::nothrow) qml_ugm;
    if (!t)
        return QML_ERR_NO_MEMORY;
    const size_t nv = vo->arr.size();
    t->text.resize(nv), t->score.resize(nv), t->type.assign(nv, 1);
    for (size_t i = 0; i < nv; i++)
    {
        const qml_json_t & e = vo->arr[i];
        if (e.kind != qml_json_t::ARR || e.arr.size() != 2 || e.arr[0].kind != qml_json_t::STR || e.arr[1].kind != qml_json_t::NUM)
        {
            delete t;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: vocab entry %zu", i);
        }
        t->text[i] = e.arr[0].str, t->score[i] = QML_CAST(float, e.arr[1].num);
    }
    // the added tokens (special) are control pieces, never matched in text; the unknown piece by unk_id
    if (const qml_json_t * ad = j.get("added_tokens"))
        for (const qml_json_t & a : ad->arr)
        {
            const qml_json_t * id = a.get("id"), * sp = a.get("special");
            if (id && id->num >= 0 && QML_CAST(size_t, id->num) < nv && sp && sp->b)
                t->type[QML_CAST(size_t, id->num)] = 3;
        }
    t->unk = uk && uk->kind == qml_json_t::NUM ? QML_CAST(int32_t, uk->num) : 0;
    if (t->unk >= 0 && QML_CAST(size_t, t->unk) < nv)
        t->type[QML_CAST(size_t, t->unk)] = 2;
    double min_score = DBL_MAX;
    std::vector<int32_t> match;
    for (size_t i = 0; i < nv; i++)
    {
        if (t->type[i] == 1)
            min_score = std::min(min_score, QML_CAST(double, t->score[i]));
        if (t->type[i] == 1 && !t->text[i].empty())
            match.push_back(QML_CAST(int32_t, i));
    }
    trie_build(t, match);
    t->unk_score = (QML_FLOAT_EQ(min_score, DBL_MAX) ? 0.0 : min_score) - k_unk_penalty;
    // T5 (TemplateProcessing "A </s>"): no <s>, </s> at the end; spaces merged and a space prefix (Replace " {2,}", Metaspace)
    t->add_bos = false, t->add_eos = true, t->bos = -1, t->eos = 1;
    for (size_t i = 0; i < nv; i++)
        if (t->text[i] == "</s>")
            t->eos = QML_CAST(int32_t, i);
    t->add_space_prefix = true, t->merge_spaces = true;
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_ugm_destroy
//  in: t — tokenizer (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_ugm_destroy(qml_ugm_t * t)
{
    delete t;
}

//------------------------------------------------------------
//Func : qml_ugm_tokenize
//  in: t — tokenizer; text, len — UTF-8; add_special — <s> ... </s>
//  in: out (out), max_out — token ids
// out: token count, or a negative status
//------------------------------------------------------------
int32_t qml_ugm_tokenize(const qml_ugm_t * t, const char * text, size_t len, int add_special, int32_t * out,
                         int32_t max_out)
{
    std::vector<int32_t> ids;
    if (add_special && t->add_bos)
        ids.push_back(t->bos);
    const std::string s = normalize(t, text, len);
    const size_t n = s.size();
    if (n)
    {
        std::vector<best_t> best;                            // [0] the start (score 0), the rest not reached yet
        best.reserve(n + 1);
        best.push_back({ t->unk, 0, 0.0 });
        best.resize(n + 1, best_t { t->unk, 0, -DBL_MAX });
        for (size_t off = 0; off < n;)
        {
            const size_t cp = std::min(utf8_len(QML_CAST(uint8_t, s[off])), n - off);
            const double base = best[off].score;
            bool single = false;
            // the pieces that start at off, shortest first: the walk ends where no piece goes on
            uint32_t nd = 0;
            for (size_t l = 1; off + l <= n; l++)
            {
                nd = trie_child(t, nd, QML_CAST(uint8_t, s[off + l - 1]));
                if (!nd)
                    break;
                const int32_t id = t->trie[nd].id;
                if (id < 0)
                    continue;
                if (l == cp)
                    single = true;
                const double sc = base + (t->type[QML_CAST(size_t, id)] == 4 ? 0.0 : QML_CAST(double, t->score[QML_CAST(size_t, id)]));
                if (sc > best[off + l].score)
                    best[off + l] = { id, off, sc };
            }
            if (!single)
            {
                const double sc = base + t->unk_score;
                if (sc > best[off + cp].score)
                    best[off + cp] = { t->unk, off, sc };
            }
            off += cp;
        }
        std::vector<int32_t> rev;
        bool prev_unk = false;
        for (size_t p = n;;)
        {
            const best_t & b = best[p];
            const bool is_unk = b.id == t->unk;
            if (!(prev_unk && is_unk))
                rev.push_back(b.id);
            if (b.from == 0)
                break;
            prev_unk = is_unk;
            p = b.from;
        }
        ids.insert(ids.end(), rev.rbegin(), rev.rend());
    }
    if (add_special && t->add_eos)
        ids.push_back(t->eos);
    for (size_t i = 0; i < ids.size() && QML_CAST(int32_t, i) < max_out; i++)
        out[i] = ids[i];
    return QML_CAST(int32_t, ids.size());
}
