// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_tokenizer.cpp — native byte-level BPE tokenizer.
//
// The tokenizer is held as a canonical IR (vocabulary text + types, merges in
// rank order, normalizer, pre-tokenizer stages); the fingerprint is SHA-256
// of that IR, so the same tokenizer reached from GGUF or another container
// has the same fingerprint. Runtime tables are derived from the IR.
//
// Pipeline of qml_tokenize():
//   1. trusted source only: split out special-token strings (leftmost-longest)
//   2. NFC when the family has it and the text is not already NFC-stable
//   3. pre-tokenizer stages (qml_pretok.h)
//   4. ignore_merges: a piece whose raw bytes are a vocabulary token is emitted
//   5. otherwise BPE over single-byte tokens: merge the lowest-rank pair
//
// CPU path: all scratch is thread-local and reused (no allocation per call
// once warm); vocabulary and merge lookups are open-addressing tables keyed
// by raw bytes / id pairs (no byte-level re-encoding, no std::string keys);
// short pieces use an array BPE, long ones a heap.

#include "model/tokenizer/qml_tokenizer_ir.h"
#include "common/qml_unicode.h"
#include "model/tokenizer/qml_chat_spec.h"
#include "qml/qml_qmlt.h"
#include "model/gguf/qml_gguf_model.h"
#include "model/hf/qml_st_model.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#include "model/gguf/qml_gguf_file.h"

#include <algorithm>
#include <deque>
#include <map>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : hash_bytes
//64-bit hash of a short byte string, 8 bytes per step
//  in: p, n — bytes
// out: hash
//------------------------------------------------------------
inline uint64_t hash_bytes(const uint8_t * p, size_t n)
{
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (QML_CAST(uint64_t, n) * 0xFF51AFD7ED558CCDull);
    while (n >= 8)
    {
        uint64_t v;
        memcpy(&v, p, 8);
        h = (h ^ v) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
        p += 8;
        n -= 8;
    }
    uint64_t v = 0;
    memcpy(&v, p, n);
    h = (h ^ v) * 0x94D049BB133111EBull;
    return h ^ (h >> 32);
}

//------------------------------------------------------------
//Func : pair_key
//  in: l, r — token ids
// out: map key
//------------------------------------------------------------
inline uint64_t pair_key(int32_t l, int32_t r)
{
    return (QML_CAST(uint64_t, QML_CAST(uint32_t, l)) << 32) | QML_CAST(uint32_t, r);
}

//------------------------------------------------------------
//Func : pair_find
//  in: m — merge map
//  in: k — pair_key
//  in: rank (out), merged (out) — merge rank and result
// out: true when the pair merges
//------------------------------------------------------------
inline bool pair_find(const qml_tok_pair_map_t & m, uint64_t k, int32_t * rank, int32_t * merged)
{
    uint64_t i = (k * 0x9E3779B97F4A7C15ull) >> m.shift;
    for (;;)
    {
        uint64_t kk = m.key[i];
        if (kk == k)
        {
            *rank = QML_CAST(int32_t, m.val[i] >> 32);
            *merged = QML_CAST(int32_t, QML_CAST(uint32_t, m.val[i]));
            return true;
        }
        if (kk == ~0ull)
            return false;
        i = (i + 1) & m.mask;
    }
}
} // namespace

namespace
{
//------------------------------------------------------------
//Type : scratch_t — per-thread buffers reused by every call
//------------------------------------------------------------
struct scratch_t
{
    std::vector<qml_cp_t> cps;
    std::string           norm;       // NFC output
    std::string           clean;      // ill-formed UTF-8 replaced (vocabularies without every byte)
    qml_spans_t           spans, spans_tmp;
    std::vector<int32_t>  sym;        // array BPE: symbol ids
    std::vector<int32_t>  rank;       // array BPE: rank of (sym[i], sym[i+1])
    std::vector<int32_t>  mid;        // array BPE: merged id of that pair
    std::vector<int32_t>  ids;
    std::string           joined;     // plain text between special tokens, across segments
};
thread_local scratch_t t_scratch;

//------------------------------------------------------------
//Type : seg_t — one piece of text with its trust (template markers, content)
//------------------------------------------------------------
struct seg_t
{
    const char * p;
    size_t       n;
    bool         trusted;     // special-token strings are parsed only here
    bool         content;     // counts toward n_control of the turn
};

//------------------------------------------------------------
//Func : raw_find
//  in: t — tokenizer
//  in: p, n — raw bytes
// out: NORMAL token id with exactly these bytes, or -1
//------------------------------------------------------------
inline int32_t raw_find(const qml_tokenizer * t, const uint8_t * p, size_t n)
{
    const qml_tok_bytes_map_t & m = t->raw_map;
    uint64_t h = hash_bytes(p, n);
    uint64_t i = h & m.mask;
    for (;;)
    {
        uint32_t s = m.slot[i];
        if (!s)
            return -1;
        const qml_tok_bytes_map_t::ent_t & e = m.ents[s - 1];
        if (e.h == h && e.len == n && memcmp(t->raw.data() + e.off, p, n) == 0)
            return e.id;
        i = (i + 1) & m.mask;
    }
}

//------------------------------------------------------------
//Func : bpe_array
//BPE of a short piece: arrays of symbols and pair ranks, the lowest rank
//merged first (leftmost on ties), O(n^2) worst case on small n
//  in: t — tokenizer
//  in: bytes, n — raw bytes of the piece
//  in: s — scratch
//  in: out (out) — token ids (appended)
// out: none
//------------------------------------------------------------
void bpe_array(const qml_tokenizer * t, const uint8_t * bytes, size_t n, scratch_t & s, std::vector<int32_t> & out)
{
    s.sym.resize(n);
    s.rank.resize(n);
    s.mid.resize(n);
    int32_t * sym = s.sym.data(), * rank = s.rank.data(), * mid = s.mid.data();
    for (size_t i = 0; i < n; i++)
        sym[i] = t->byte_tok[bytes[i]];
    size_t m = n;
    auto pr = [&](size_t i) {
        if (!pair_find(t->merges, pair_key(sym[i], sym[i + 1]), &rank[i], &mid[i]))
            rank[i] = INT32_MAX;
    };
    for (size_t i = 0; i + 1 < m; i++)
        pr(i);
    while (m > 1)
    {
        size_t best = 0;
        int32_t br = rank[0];
        for (size_t i = 1; i + 1 < m; i++)
            if (rank[i] < br)
            {
                br = rank[i];
                best = i;
            }
        if (br == INT32_MAX)
            break;
        sym[best] = mid[best];
        for (size_t i = best + 1; i + 1 < m; i++)
        {
            sym[i] = sym[i + 1];
            rank[i] = rank[i + 1];
            mid[i] = mid[i + 1];
        }
        m--;
        if (best > 0)
            pr(best - 1);
        if (best + 1 < m)
            pr(best);
    }
    out.insert(out.end(), sym, sym + m);
}

//------------------------------------------------------------
//Func : bpe_heap
//BPE of a long piece: linked symbols and a priority queue of pair ranks
//  in: t — tokenizer
//  in: bytes, n — raw bytes of the piece
//  in: out (out) — token ids (appended)
// out: none
//------------------------------------------------------------
void bpe_heap(const qml_tokenizer * t, const uint8_t * bytes, size_t n, std::vector<int32_t> & out)
{
    struct sym_t { int32_t id; int prev, next; bool alive; };
    std::vector<sym_t> sy(n);
    for (size_t i = 0; i < n; i++)
        sy[i] = { t->byte_tok[bytes[i]], QML_CAST(int, i) - 1, i + 1 < n ? QML_CAST(int, i) + 1 : -1, true };
    struct cand_t { int32_t rank; int left; int32_t lid, rid, mid; };
    auto cmp = [](const cand_t & a, const cand_t & b) { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; };
    std::priority_queue<cand_t, std::vector<cand_t>, decltype(cmp)> pq(cmp);
    auto push = [&](int l) {
        if (l < 0)
            return;
        int r = sy[QML_CAST(size_t, l)].next;
        int32_t rk, md;
        if (r >= 0 && pair_find(t->merges, pair_key(sy[QML_CAST(size_t, l)].id, sy[QML_CAST(size_t, r)].id), &rk, &md))
            pq.push({ rk, l, sy[QML_CAST(size_t, l)].id, sy[QML_CAST(size_t, r)].id, md });
    };
    for (size_t i = 0; i + 1 < n; i++)
        push(QML_CAST(int, i));
    while (!pq.empty())
    {
        cand_t c = pq.top();
        pq.pop();
        int l = c.left;
        if (!sy[QML_CAST(size_t, l)].alive || sy[QML_CAST(size_t, l)].id != c.lid)
            continue;
        int r = sy[QML_CAST(size_t, l)].next;
        if (r < 0 || sy[QML_CAST(size_t, r)].id != c.rid)
            continue;
        sy[QML_CAST(size_t, l)].id = c.mid;
        sy[QML_CAST(size_t, r)].alive = false;
        sy[QML_CAST(size_t, l)].next = sy[QML_CAST(size_t, r)].next;
        if (sy[QML_CAST(size_t, r)].next >= 0)
            sy[QML_CAST(size_t, sy[QML_CAST(size_t, r)].next)].prev = l;
        push(sy[QML_CAST(size_t, l)].prev);
        push(l);
    }
    for (int i = 0; i >= 0 && i < QML_CAST(int, n); i = sy[QML_CAST(size_t, i)].next)
        out.push_back(sy[QML_CAST(size_t, i)].id);
}

void encode_spm(const qml_tokenizer * t, const char * text, size_t n, std::vector<int32_t> & out);

//------------------------------------------------------------
//Func : encode_plain
//normalizes, pre-tokenizes and BPE-encodes a span without special tokens
//  in: t — tokenizer
//  in: text, n — bytes
//  in: out (out) — token ids (appended)
// out: none
//------------------------------------------------------------
void encode_plain(const qml_tokenizer * t, const char * text, size_t n, std::vector<int32_t> & out)
{
    if (!n)
        return;
    if (t->spm)
    {
        encode_spm(t, text, n, out);
        return;
    }
    scratch_t & s = t_scratch;
    uint8_t fl = qml_utf8_decode(QML_PTR_CAST(const uint8_t *, text), n, s.cps);
    if ((fl & QML_UC_INVALID) && !t->all_bytes)
    {
        // no token for some bytes: ill-formed UTF-8 becomes U+FFFD per maximal subpart
        qml_utf8_sanitize(QML_PTR_CAST(const uint8_t *, text), n, s.clean);
        text = s.clean.data();
        n = s.clean.size();
        fl = qml_utf8_decode(QML_PTR_CAST(const uint8_t *, text), n, s.cps);
    }
    if ((fl & QML_UC_NFC_SLOW) && t->nfc)
    {
        qml_nfc(s.cps, s.norm);
        text = s.norm.data();
        n = s.norm.size();
        qml_utf8_decode(QML_PTR_CAST(const uint8_t *, text), n, s.cps);
    }
    qml_pretok_split(t->pretok, s.cps, s.spans, s.spans_tmp, 1);
    const uint8_t * bytes = QML_PTR_CAST(const uint8_t *, text);
    for (const auto & sp : s.spans)
    {
        uint32_t b = s.cps[sp.first].off;
        uint32_t e = s.cps[sp.second - 1].off + s.cps[sp.second - 1].len;
        size_t len = e - b;
        if (len == 1)
        {
            out.push_back(t->byte_tok[bytes[b]]);
            continue;
        }
        if (t->info.ignore_merges)
        {
            int32_t id = raw_find(t, bytes + b, len);
            if (id >= 0)
            {
                out.push_back(id);
                continue;
            }
        }
        if (len <= 128)
            bpe_array(t, bytes + b, len, s, out);
        else
            bpe_heap(t, bytes + b, len, out);
    }
}

//------------------------------------------------------------
//Func : encode_spm
//SentencePiece BPE as llama.cpp's llm_tokenizer_spm: spaces become "▁" (and one in front when
//add_space_prefix), the text splits into characters, the adjacent pair whose join is a token
//with the highest score merges first (ties: the leftmost), repeatedly; a character without a
//token becomes <0xXX> byte tokens
//  in: t — tokenizer; text, n; out (out) — ids appended
// out: none
//------------------------------------------------------------
void encode_spm_ranked(const qml_tokenizer * t, const char * text, size_t n, std::vector<int32_t> & out);

// set while a turn continues the text of the turn before it (QML_TURN_F_OPEN_HEADER of a template without a
// system role, or a row of text before it: qml_tokenizer_text_scope): its first text follows text, not a special
// token, so llama.cpp puts no "▁" in front of it
thread_local bool t_spm_continue = false;

// a row of text (not a special token) before the next turn on this thread (qml_tokenizer_text_scope, build_rows)
thread_local int t_after_text = 0;

void encode_spm(const qml_tokenizer * t, const char * text, size_t n, std::vector<int32_t> & out)
{
    if (t->spm == 2)
        return encode_spm_ranked(t, text, n, out);
    std::string s;
    if (t->add_space_prefix && !t_spm_continue)
        s = "\xe2\x96\x81";
    t_spm_continue = false;
    for (size_t i = 0; i < n; i++)
        if (text[i] == ' ')
            s += "\xe2\x96\x81";
        else
            s += text[i];
    struct sym_t
    {
        int32_t prev, next;
        size_t  off, len;
    };
    std::vector<sym_t> sym;
    for (size_t i = 0; i < s.size();)
    {
        static const uint8_t k_len[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };   // llama.cpp utf8_len
        const size_t l = std::min<size_t>(k_len[QML_CAST(uint8_t, s[i]) >> 4], s.size() - i);
        sym.push_back({ QML_CAST(int32_t, sym.size()) - 1, QML_CAST(int32_t, sym.size()) + 1, i, l });
        i += l;
    }
    if (sym.empty())
        return;
    sym.back().next = -1;
    struct big_t
    {
        int32_t left, right;
        float   score;
        size_t  size;
    };
    auto cmp = [](const big_t & a, const big_t & b) { return a.score < b.score || (QML_FLOAT_EQ(a.score, b.score) && a.left > b.left); };
    std::priority_queue<big_t, std::vector<big_t>, decltype(cmp)> q(cmp);
    auto add = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0)
            return;
        const std::string piece = s.substr(sym[QML_CAST(size_t, l)].off, sym[QML_CAST(size_t, l)].len + sym[QML_CAST(size_t, r)].len);
        auto it = t->by_text.find(piece);
        if (it == t->by_text.end())
            return;
        q.push({ l, r, t->score[QML_CAST(size_t, it->second)], piece.size() });
    };
    for (size_t i = 1; i < sym.size(); i++)
        add(QML_CAST(int32_t, i) - 1, QML_CAST(int32_t, i));
    while (!q.empty())
    {
        const big_t b = q.top();
        q.pop();
        sym_t & l = sym[QML_CAST(size_t, b.left)];
        sym_t & r = sym[QML_CAST(size_t, b.right)];
        if (l.len == 0 || r.len == 0 || l.len + r.len != b.size)
            continue;                                         // a stale pair
        l.len += r.len;
        r.len = 0;
        l.next = r.next;
        if (r.next >= 0)
            sym[QML_CAST(size_t, r.next)].prev = b.left;
        add(l.prev, b.left);
        add(b.left, l.next);
    }
    // every merge made a token, so a symbol is a token or one character without one: bytes
    auto emit = [&](size_t off, size_t len) {
        auto it = t->by_text.find(s.substr(off, len));
        if (it != t->by_text.end())
        {
            out.push_back(it->second);
            return;
        }
        for (size_t i = 0; i < len; i++)
            out.push_back(t->byte_tok[QML_CAST(uint8_t, s[off + i])]);
    };
    for (int32_t i = 0; i >= 0; i = sym[QML_CAST(size_t, i)].next)
        if (sym[QML_CAST(size_t, i)].len)
            emit(sym[QML_CAST(size_t, i)].off, sym[QML_CAST(size_t, i)].len);
}

//------------------------------------------------------------
//Func : encode_spm_ranked
//SentencePiece-style BPE ranked by merges, as llama.cpp's BPE session with the Gemma 4 pre-tokenizer: spaces
//become "▁", the text splits into runs of newlines and runs of anything else ("[^\n]+|[\n]+"); a run of
//newlines that is a token stays whole; any other run splits into characters, and the adjacent pair with the
//lowest merge rank joins first (ties: the leftmost), repeatedly; a symbol without a token becomes <0xXX> bytes.
//Ill-formed UTF-8: U+FFFD per byte, as llama.cpp
//  in: t — tokenizer; text, n; out (out) — ids appended
// out: none
//------------------------------------------------------------
void encode_spm_ranked(const qml_tokenizer * t, const char * text, size_t n, std::vector<int32_t> & out)
{
    std::string s;
    s.reserve(n + n / 2);
    for (size_t i = 0; i < n;)
    {
        // a byte that does not start a valid UTF-8 sequence becomes U+FFFD, one per byte (llama.cpp
        // unicode_cpts_from_utf8)
        const uint8_t c = QML_CAST(uint8_t, text[i]);
        size_t l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = l && i + l <= n;
        for (size_t k = 1; ok && k < l; k++)
            ok = (QML_CAST(uint8_t, text[i + k]) >> 6) == 2;
        if (!ok)
        {
            s += "\xef\xbf\xbd";
            i++;
            continue;
        }
        if (c == ' ')
            s += "\xe2\x96\x81";
        else
            s.append(text + i, l);
        i += l;
    }
    struct sym_t
    {
        int32_t prev, next, id;
        size_t  off, len;
    };
    std::vector<sym_t> sym;
    auto emit = [&](size_t off, size_t len, int32_t id) {
        if (id >= 0)
        {
            out.push_back(id);
            return;
        }
        for (size_t i = 0; i < len; i++)
            out.push_back(t->byte_tok[QML_CAST(uint8_t, s[off + i])]);
    };
    auto find = [&](size_t off, size_t len) -> int32_t {
        auto it = t->by_text.find(s.substr(off, len));
        return it != t->by_text.end() ? it->second : -1;
    };
    for (size_t w = 0; w < s.size();)
    {
        const bool nl = s[w] == '\n';
        size_t e = w;
        while (e < s.size() && (s[e] == '\n') == nl)
            e++;
        if (nl)
        {
            const int32_t id = find(w, e - w);
            if (id >= 0)
            {
                out.push_back(id);
                w = e;
                continue;
            }
        }
        sym.clear();
        for (size_t i = w; i < e;)
        {
            static const uint8_t k_len[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };   // llama.cpp unicode_len_utf8
            const size_t l = std::min<size_t>(k_len[QML_CAST(uint8_t, s[i]) >> 4], e - i);
            sym.push_back({ QML_CAST(int32_t, sym.size()) - 1, QML_CAST(int32_t, sym.size()) + 1, find(i, l), i, l });
            i += l;
        }
        sym.back().next = -1;
        struct big_t
        {
            int32_t left, right, rank, merged;
            size_t  size;
        };
        auto cmp = [](const big_t & a, const big_t & b) { return a.rank > b.rank || (a.rank == b.rank && a.left > b.left); };
        std::priority_queue<big_t, std::vector<big_t>, decltype(cmp)> q(cmp);
        auto add = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0 || sym[QML_CAST(size_t, l)].id < 0 || sym[QML_CAST(size_t, r)].id < 0)
                return;
            int32_t rank, merged;
            if (pair_find(t->merges, pair_key(sym[QML_CAST(size_t, l)].id, sym[QML_CAST(size_t, r)].id), &rank, &merged))
                q.push({ l, r, rank, merged, sym[QML_CAST(size_t, l)].len + sym[QML_CAST(size_t, r)].len });
        };
        for (size_t i = 1; i < sym.size(); i++)
            add(QML_CAST(int32_t, i) - 1, QML_CAST(int32_t, i));
        while (!q.empty())
        {
            const big_t b = q.top();
            q.pop();
            sym_t & l = sym[QML_CAST(size_t, b.left)];
            sym_t & r = sym[QML_CAST(size_t, b.right)];
            if (l.len == 0 || r.len == 0 || l.len + r.len != b.size || l.next != b.right)
                continue;                                     // a stale pair
            l.len += r.len;
            l.id = b.merged;
            r.len = 0;
            l.next = r.next;
            if (r.next >= 0)
                sym[QML_CAST(size_t, r.next)].prev = b.left;
            add(l.prev, b.left);
            add(b.left, l.next);
        }
        for (int32_t i = 0; i >= 0; i = sym[QML_CAST(size_t, i)].next)
            if (sym[QML_CAST(size_t, i)].len)
                emit(sym[QML_CAST(size_t, i)].off, sym[QML_CAST(size_t, i)].len, sym[QML_CAST(size_t, i)].id);
        w = e;
    }
}

//------------------------------------------------------------
//Func : find_special
//longest special token starting at text[i] (candidates bucketed by first byte)
//  in: t — tokenizer
//  in: text, len, i — text and position
// out: token id, or -1
//------------------------------------------------------------
int32_t find_special(const qml_tokenizer * t, const char * text, size_t len, size_t i)
{
    uint8_t fb = QML_CAST(uint8_t, text[i]);
    if (!((t->special_first[fb >> 6] >> (fb & 63)) & 1))
        return -1;
    for (int32_t id : t->special_by_byte[fb])
    {
        const std::string & s = t->text[QML_CAST(size_t, id)];
        if (s.size() <= len - i && memcmp(text + i, s.data(), s.size()) == 0)
            return id;
    }
    return -1;
}

//------------------------------------------------------------
//Func : ids_in_vocab
//every id an encoder gave lies in the vocabulary: a byte without a token (a vocabulary with no byte tokens, or
//bytes that never occur in UTF-8) becomes <unk> when there is one, else the text cannot be encoded (llama.cpp
//fails the tokenization too). The ids index the token tables and the model's embedding
//  in: t — tokenizer; ids (in/out)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t ids_in_vocab(const qml_tokenizer * t, std::vector<int32_t> & ids)
{
    for (int32_t & id : ids)
        if (id < 0 || QML_CAST(size_t, id) >= t->attr.size())
        {
            if (t->unk_id < 0)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT),
                                     "text has a byte the vocabulary has no token for (and no <unk>)");
            id = t->unk_id;
        }
    return QML_OK;
}

//------------------------------------------------------------
//Func : encode_segments
//tokenizes a sequence of segments the way HF tokenizes one template string:
//special tokens split the text, and the plain text between two special
//tokens is encoded as one span even when it crosses segments (a template
//marker's "\n\n" and content starting with "\n" give the same tokens as
//the joined string). Special-token strings are parsed only inside trusted
//segments.
//  in: t — tokenizer
//  in: segs, n_seg — segments in order
//  in: out (out) — token ids (appended)
//  in: n_control (out) — special tokens found in content segments (NULL = not counted)
// out: none
//------------------------------------------------------------
void encode_segments(const qml_tokenizer * t, const seg_t * segs, size_t n_seg, std::vector<int32_t> & out,
                     uint32_t * n_control)
{
    std::string & buf = t_scratch.joined;
    buf.clear();
    for (size_t k = 0; k < n_seg; k++)
    {
        const seg_t & g = segs[k];
        if (!g.trusted)
        {
            // untrusted: only white-space user-defined tokens split the text
            size_t start = 0;
            for (size_t i = 0; i < g.n;)
            {
                int32_t hit = -1;
                for (int32_t id : t->ws_by_byte[QML_CAST(uint8_t, g.p[i])])
                {
                    const std::string & s = t->text[QML_CAST(size_t, id)];
                    if (s.size() <= g.n - i && memcmp(g.p + i, s.data(), s.size()) == 0)
                    {
                        hit = id;
                        break;
                    }
                }
                if (hit < 0)
                {
                    i++;
                    continue;
                }
                buf.append(g.p + start, i - start);
                encode_plain(t, buf.data(), buf.size(), out);
                buf.clear();
                out.push_back(hit);
                i += t->text[QML_CAST(size_t, hit)].size();
                start = i;
            }
            buf.append(g.p + start, g.n - start);
            continue;
        }
        size_t start = 0, i = 0;
        while (i < g.n)
        {
            int32_t hit = find_special(t, g.p, g.n, i);
            if (hit < 0)
            {
                i++;
                continue;
            }
            buf.append(g.p + start, i - start);
            encode_plain(t, buf.data(), buf.size(), out);
            buf.clear();
            out.push_back(hit);
            if (g.content && n_control)
                (*n_control)++;
            i += t->text[QML_CAST(size_t, hit)].size();
            start = i;
        }
        buf.append(g.p + start, g.n - start);
    }
    encode_plain(t, buf.data(), buf.size(), out);
    buf.clear();
}

//------------------------------------------------------------
//Func : byte_level_decode
//GPT-2 bytes_to_unicode inverse: byte-level token text to raw bytes
//  in: s — token text
//  in: out (out) — raw bytes (appended)
// out: false when a code point is outside the byte-level alphabet
//------------------------------------------------------------
bool byte_level_decode(const std::string & s, std::string & out)
{
    static int16_t dec[0x144];
    static bool init = [] {
        for (int i = 0; i < 0x144; i++)
            dec[i] = -1;
        uint32_t next = 256;
        for (int b = 0; b < 256; b++)
        {
            bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            dec[keep ? QML_CAST(uint32_t, b) : next++] = QML_CAST(int16_t, b);
        }
        return true;
    }();
    (void) init;
    std::vector<qml_cp_t> cps;
    qml_utf8_decode(QML_PTR_CAST(const uint8_t *, s.data()), s.size(), cps);
    for (const qml_cp_t & c : cps)
    {
        if (c.cp >= 0x144 || dec[c.cp] < 0)
            return false;
        out += QML_CAST(char, dec[c.cp]);
    }
    return true;
}

//------------------------------------------------------------
//Func : spm_build
//SentencePiece runtime from tokens, scores and types (GGUF "llama" vocabulary, or a tokenizer.model
//as convert_hf_to_gguf reads it)
//  in: text, score, attr — per token; add_space_prefix — "▁" before the text; bos_id, eos_id, add_bos
//  in: out (out) — tokenizer
// out: QML_OK, a build status
//------------------------------------------------------------
qml_status_t spm_build(std::vector<std::string> text, std::vector<float> score, std::vector<uint8_t> attr, int add_space_prefix,
                       int32_t bos_id, int32_t eos_id, int add_bos, qml_tokenizer ** out,
                       const std::vector<std::pair<std::string, std::string>> * merges = nullptr)
{
    qml_tokenizer * t = new qml_tokenizer;
    memset(&t->info, 0, sizeof t->info);
    t->spm = merges ? 2 : 1;
    t->add_space_prefix = QML_CAST(uint8_t, add_space_prefix ? 1 : 0);
    t->pre = merges ? "gemma4" : "spm";
    t->family = t->pre;
    t->unicode = qml_uc_table_tag();
    t->text = std::move(text);
    t->attr = std::move(attr);
    t->score = std::move(score);
    t->by_text.reserve(t->text.size());
    for (size_t i = 0; i < t->text.size(); i++)
        t->by_text.emplace(t->text[i], QML_CAST(int32_t, i));
    if (merges)
    {
        // merges in rank order as token id pairs (a pair with a side outside the vocabulary never applies)
        t->merge.reserve(merges->size());
        for (const auto & m : *merges)
        {
            auto ia = t->by_text.find(m.first), ib = t->by_text.find(m.second);
            if (ia != t->by_text.end() && ib != t->by_text.end())
                t->merge.emplace_back(ia->second, ib->second);
            else
                t->merge.emplace_back(-1, -1);            // keeps the ranks of the later pairs
        }
    }
    t->info.bos_id = bos_id;
    t->info.add_bos = QML_CAST(uint8_t, add_bos ? 1 : 0);
    t->eos_id = eos_id;
    qml_status_t st = qml_tokenizer_build(t);
    if (st != QML_OK)
    {
        delete t;
        return st;
    }
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Type : pb_t — protobuf reader over a byte range
//------------------------------------------------------------
struct pb_t
{
    const uint8_t * p;
    const uint8_t * e;

    //------------------------------------------------------------
    //Func : varint
    //  in: v (out)
    // out: false at the end / on a bad varint
    //------------------------------------------------------------
    bool varint(uint64_t & v)
    {
        v = 0;
        for (int s = 0; s < 64 && p < e; s += 7)
        {
            const uint8_t b = *p++;
            v |= QML_CAST(uint64_t, b & 0x7F) << s;
            if (!(b & 0x80))
                return true;
        }
        return false;
    }

    //------------------------------------------------------------
    //Func : field
    //next field header and value: varint value, or the bytes of a length-delimited / 32-bit field
    //  in: num (out), wire (out), v (out), sub (out)
    // out: false at the end / on bad data
    //------------------------------------------------------------
    bool field(uint32_t & num, uint32_t & wire, uint64_t & v, pb_t & sub)
    {
        uint64_t k;
        if (p >= e || !varint(k))
            return false;
        num = QML_CAST(uint32_t, k >> 3);
        wire = QML_CAST(uint32_t, k & 7);
        switch (wire)
        {
        case 0: return varint(v);
        case 1: if (e - p < 8) return false; sub = { p, p + 8 }; p += 8; return true;
        case 2: if (!varint(v) || QML_CAST(uint64_t, e - p) < v) return false; sub = { p, p + v }; p += v; return true;
        case 5: if (e - p < 4) return false; sub = { p, p + 4 }; p += 4; return true;
        default: return false;
        }
    }
};

//------------------------------------------------------------
//Func : looks_special
//convert_hf_to_gguf does_token_look_special
//  in: s — token text
// out: true for texts the converter makes control tokens
//------------------------------------------------------------
bool looks_special(const std::string & s)
{
    auto ends = [&](const char * x) { const size_t n = strlen(x); return s.size() >= n && s.compare(s.size() - n, n, x) == 0; };
    return s == "<pad>" || s == "<mask>" || s == "<2mass>" || s == "[@BOS@]" || (s.compare(0, 2, "<|") == 0 && ends("|>")) ||
           (s.compare(0, 4, "<\xef\xbd\x9c") == 0 && ends("\xef\xbd\x9c>")) || (s.compare(0, 7, "<unused") == 0 && ends(">"));
}

//------------------------------------------------------------
//Func : from_spm_dir
//SentencePiece vocabulary of an HF directory as convert_hf_to_gguf _set_vocab_sentencepiece builds
//it: tokenizer.model pieces / scores / types, padded with "[PAD<id>]" to vocab_size, then
//added_tokens.json (user-defined) and tokenizer_config.json added_tokens_decoder (special or
//special-looking: control, else user-defined, "▁" as space)
//  in: dir — model directory; n_vocab — embedding rows; bos_id, eos_id, add_bos; out (out)
// out: QML_OK, QML_ERR_IO, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t from_spm_dir(const char * dir, int32_t n_vocab, int32_t bos_id, int32_t eos_id, int add_bos, qml_tokenizer ** out)
{
    *out = nullptr;
    std::string mb;
    {
        FILE * f = fopen((std::string(dir) + "/tokenizer.model").c_str(), "rb");
        if (!f)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "%s/tokenizer.model", dir);
        char buf[1 << 16];
        size_t k;
        while ((k = fread(buf, 1, sizeof buf, f)) > 0)
            mb.append(buf, k);
        fclose(f);
    }
    std::vector<std::string> pieces;
    std::vector<float> scores;
    std::vector<uint8_t> types;
    int add_dummy_prefix = 1;
    pb_t top = { QML_PTR_CAST(const uint8_t *, mb.data()), QML_PTR_CAST(const uint8_t *, mb.data()) + mb.size() };
    uint32_t num, wire;
    uint64_t v;
    pb_t sub;
    while (top.field(num, wire, v, sub))
    {
        if (num == 1 && wire == 2)
        {
            // SentencePiece { piece = 1; score = 2; type = 3 (NORMAL 1, UNKNOWN 2, CONTROL 3, USER_DEFINED 4, UNUSED 5, BYTE 6) }
            std::string piece;
            float score = 0.0f;
            uint64_t type = 1;
            uint32_t n2, w2;
            uint64_t v2;
            pb_t s2;
            while (sub.field(n2, w2, v2, s2))
            {
                if (n2 == 1 && w2 == 2)
                    piece.assign(QML_PTR_CAST(const char *, s2.p), QML_CAST(size_t, s2.e - s2.p));
                else if (n2 == 2 && w2 == 5)
                    memcpy(&score, s2.p, 4);
                else if (n2 == 3 && w2 == 0)
                    type = v2;
            }
            pieces.push_back(piece);
            scores.push_back(score);
            // the converter keeps NORMAL for user-defined pieces of the model file
            types.push_back(QML_CAST(uint8_t, type == 2 ? QML_TOKATTR_UNKNOWN : type == 3 ? QML_TOKATTR_CONTROL
                                       : type == 5 ? QML_TOKATTR_UNUSED : type == 6 ? QML_TOKATTR_BYTE : QML_TOKATTR_NORMAL));
        }
        else if (num == 3 && wire == 2)
        {
            // NormalizerSpec { add_dummy_prefix = 3 }
            uint32_t n2, w2;
            uint64_t v2;
            pb_t s2;
            while (sub.field(n2, w2, v2, s2))
                if (n2 == 3 && w2 == 0)
                    add_dummy_prefix = v2 != 0;
        }
    }
    if (pieces.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "%s/tokenizer.model: no pieces", dir);
    const size_t nv = std::max<size_t>(QML_CAST(size_t, std::max(n_vocab, 0)), pieces.size());
    std::vector<std::string> text(nv);
    std::vector<float> score(nv, -10000.0f);
    std::vector<uint8_t> attr(nv, QML_TOKATTR_UNUSED);
    for (size_t i = 0; i < nv; i++)
        text[i] = i < pieces.size() ? pieces[i] : "[PAD" + std::to_string(i) + "]";
    for (size_t i = 0; i < pieces.size() && i < nv; i++)
    {
        score[i] = scores[i];
        attr[i] = types[i];
    }
    std::string js;
    qml_json_t j;
    auto read = [&](const char * name) {
        js.clear();
        FILE * f = fopen((std::string(dir) + "/" + name).c_str(), "rb");
        if (!f)
            return false;
        char buf[1 << 16];
        size_t k;
        while ((k = fread(buf, 1, sizeof buf, f)) > 0)
            js.append(buf, k);
        fclose(f);
        return qml_json_parse(js.data(), js.size(), &j, nullptr);
    };
    if (read("added_tokens.json") && j.kind == qml_json_t::OBJ)
        for (const auto & kv : j.obj)
        {
            int64_t id = -1;
            if (!qml_json_int(&kv.second, 0, QML_CAST(int64_t, nv) - 1, &id))
                continue;
            text[QML_CAST(size_t, id)] = kv.first;
            score[QML_CAST(size_t, id)] = -1000.0f;
            attr[QML_CAST(size_t, id)] = QML_TOKATTR_USER_DEFINED;
        }
    if (read("tokenizer_config.json"))
        if (const qml_json_t * atd = j.get("added_tokens_decoder"))
            for (const auto & kv : atd->obj)
            {
                const int64_t id = strtoll(kv.first.c_str(), nullptr, 10);
                const qml_json_t * c = kv.second.get("content");
                if (id < 0 || QML_CAST(size_t, id) >= nv || !c || c->kind != qml_json_t::STR)
                    continue;
                const qml_json_t * sp = kv.second.get("special");
                std::string tok = c->str;
                if ((sp && sp->kind == qml_json_t::BOOL && sp->b) || looks_special(tok))
                    attr[QML_CAST(size_t, id)] = QML_TOKATTR_CONTROL;
                else
                {
                    for (size_t q; (q = tok.find("\xe2\x96\x81")) != std::string::npos;)
                        tok.replace(q, 3, " ");
                    attr[QML_CAST(size_t, id)] = QML_TOKATTR_USER_DEFINED;
                }
                score[QML_CAST(size_t, id)] = -1000.0f;
                text[QML_CAST(size_t, id)] = tok;
            }
    return spm_build(std::move(text), std::move(score), std::move(attr), add_dummy_prefix, bos_id, eos_id, add_bos, out);
}

//------------------------------------------------------------
//Func : from_gguf
//reads the IR from GGUF tokenizer keys and builds the runtime
//  in: gg — GGUF context
//  in: bos_id, eos_id, add_bos — from the model (or the file's keys); -1 = none
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t from_gguf(qml_gguf_t * gg, int32_t bos_id, int32_t eos_id, int add_bos, qml_tokenizer ** out)
{
    *out = nullptr;
    int64_t k_model = qml_gguf_find_key(gg, "tokenizer.ggml.model");
    int64_t k_pre = qml_gguf_find_key(gg, "tokenizer.ggml.pre");
    int64_t k_tok = qml_gguf_find_key(gg, "tokenizer.ggml.tokens");
    int64_t k_type = qml_gguf_find_key(gg, "tokenizer.ggml.token_type");
    int64_t k_merges = qml_gguf_find_key(gg, "tokenizer.ggml.merges");
    const char * model = k_model >= 0 ? qml_gguf_get_val_str(gg, k_model) : "";
    const char * pre = k_pre >= 0 ? qml_gguf_get_val_str(gg, k_pre) : "";
    if (!strcmp(model, "llama") && k_tok >= 0)
    {
        // SentencePiece BPE: tokens, scores, types; spaces as "▁"
        const int64_t k_score = qml_gguf_find_key(gg, "tokenizer.ggml.scores");
        const int64_t k_sp = qml_gguf_find_key(gg, "tokenizer.ggml.add_space_prefix");
        if (k_score < 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "SPM vocabulary without scores");
        const size_t nv = qml_gguf_get_arr_n(gg, k_tok);
        const float * sc = QML_PTR_CAST(const float *, qml_gguf_get_arr_data(gg, k_score));
        const int32_t * types = k_type >= 0 ? QML_PTR_CAST(const int32_t *, qml_gguf_get_arr_data(gg, k_type)) : nullptr;
        std::vector<std::string> text(nv);
        std::vector<uint8_t> attr(nv, QML_TOKATTR_NORMAL);
        for (size_t i = 0; i < nv; i++)
        {
            text[i] = qml_gguf_get_arr_str(gg, k_tok, i);
            if (types)
                attr[i] = QML_CAST(uint8_t, types[i]);
        }
        return spm_build(std::move(text), std::vector<float>(sc, sc + nv), std::move(attr), k_sp >= 0 ? qml_gguf_get_val_bool(gg, k_sp) : 1,
                         bos_id, eos_id, add_bos, out);
    }
    if (!strcmp(model, "gemma4") && k_tok >= 0 && k_merges >= 0)
    {
        // SentencePiece-style BPE ranked by the merges list (llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4): raw UTF-8,
        // "▁" for spaces, no space prefix, BOS always (llama.cpp turns add_bos on for it)
        const int64_t k_score = qml_gguf_find_key(gg, "tokenizer.ggml.scores");
        const size_t nv = qml_gguf_get_arr_n(gg, k_tok);
        const float * sc = k_score >= 0 ? QML_PTR_CAST(const float *, qml_gguf_get_arr_data(gg, k_score)) : nullptr;
        const int32_t * types = k_type >= 0 ? QML_PTR_CAST(const int32_t *, qml_gguf_get_arr_data(gg, k_type)) : nullptr;
        std::vector<std::string> text(nv);
        std::vector<uint8_t> attr(nv, QML_TOKATTR_NORMAL);
        for (size_t i = 0; i < nv; i++)
        {
            text[i] = qml_gguf_get_arr_str(gg, k_tok, i);
            if (types)
                attr[i] = QML_CAST(uint8_t, types[i]);
        }
        const size_t nm = qml_gguf_get_arr_n(gg, k_merges);
        std::vector<std::pair<std::string, std::string>> merges;
        merges.reserve(nm);
        for (size_t r = 0; r < nm; r++)
        {
            const std::string w = qml_gguf_get_arr_str(gg, k_merges, r);
            const size_t sp = w.find(' ', 1);                  // as llama.cpp: a pair may start with a space
            if (sp == std::string::npos)
                merges.emplace_back("", "");
            else
                merges.emplace_back(w.substr(0, sp), w.substr(sp + 1));
        }
        return spm_build(std::move(text), sc ? std::vector<float>(sc, sc + nv) : std::vector<float>(), std::move(attr), 0, bos_id, eos_id, 1,
                         out, &merges);
    }
    if (strcmp(model, "gpt2") != 0 || k_tok < 0 || k_merges < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED),
                             "tokenizer model '%s' not supported (byte-level BPE only)", model);
    const qml_pretok_spec_t * spec = qml_pretok_spec_find(pre);
    if (!spec)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED),
                             "pre-tokenizer '%s' has no spec (tools/tok_families.py)", pre);
    qml_tokenizer * t = new qml_tokenizer;
    memset(&t->info, 0, sizeof t->info);
    t->pre = spec->pre;
    t->family = spec->family;
    t->nfc = spec->nfc;
    t->ignore_merges = spec->ignore_merges;
    for (uint8_t k = 0; k < spec->n_stage; k++)
        t->stages.emplace_back(spec->stage[k]);
    t->unicode = qml_uc_table_tag();
    size_t nv = qml_gguf_get_arr_n(gg, k_tok);
    t->text.resize(nv);
    t->attr.assign(nv, QML_TOKATTR_NORMAL);
    const int32_t * types = k_type >= 0 ? QML_PTR_CAST(const int32_t *, qml_gguf_get_arr_data(gg, k_type)) : nullptr;
    t->by_text.reserve(nv);
    for (size_t i = 0; i < nv; i++)
    {
        t->text[i] = qml_gguf_get_arr_str(gg, k_tok, i);
        if (types)
            t->attr[i] = QML_CAST(uint8_t, types[i]);
        t->by_text.emplace(t->text[i], QML_CAST(int32_t, i));
    }
    size_t nm = qml_gguf_get_arr_n(gg, k_merges);
    t->merge.reserve(nm);
    for (size_t r = 0; r < nm; r++)
    {
        const char * s = qml_gguf_get_arr_str(gg, k_merges, r);
        const char * sp = strchr(s, ' ');
        if (!sp)
            continue;
        auto ia = t->by_text.find(std::string(s, QML_CAST(size_t, sp - s)));
        auto ib = t->by_text.find(std::string(sp + 1));
        if (ia == t->by_text.end() || ib == t->by_text.end())
            continue;
        t->merge.emplace_back(ia->second, ib->second);
    }
    t->info.bos_id = bos_id;
    t->info.add_bos = QML_CAST(uint8_t, add_bos ? 1 : 0);
    t->eos_id = eos_id;
    qml_status_t st = qml_tokenizer_build(t);
    if (st != QML_OK)
    {
        delete t;
        return st;
    }
    *out = t;
    return QML_OK;
}

//------------------------------------------------------------
//Func : from_hf_gemma4
//the Gemma 4 vocabulary of a HF tokenizer.json (a SentencePiece BPE: vocab, merges in rank order, byte fallback) as
//llama.cpp's convert writes it into GGUF (conversion/gemma.py Gemma4Model.set_vocab, LlamaHfVocab): every token's
//text by id, "<0xXX>" bytes BYTE, special added tokens CONTROL except the seven the chat parser must see
//(USER_DEFINED), the rest NORMAL, scores -1000, merges as they are; then the same runtime as a GGUF "gemma4"
//vocabulary (spm_build with merges). Checked against the GGUF of the same model: texts, types and merges equal
//  in: json — tokenizer.json text; n_vocab — embedding rows; bos_id, eos_id, add_bos; out (out)
// out: QML_OK, QML_ERR_FORMAT (ids out of range, missing parts), build status
//------------------------------------------------------------
qml_status_t from_hf_gemma4(const char * json, int32_t n_vocab, int32_t bos_id, int32_t eos_id, int add_bos, qml_tokenizer ** out)
{
    *out = nullptr;
    qml_json_t j;
    std::string err;
    if (!json || !qml_json_parse(json, strlen(json), &j, &err))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: %s", err.c_str());
    const qml_json_t * model = j.get("model");
    const qml_json_t * vocab = model ? model->get("vocab") : nullptr;
    const qml_json_t * mg = model ? model->get("merges") : nullptr;
    if (!vocab || vocab->kind != qml_json_t::OBJ || !mg || mg->kind != qml_json_t::ARR)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tokenizer.json: BPE vocabulary and merges required");
    const int64_t k_max_id = (1 << 24) - 1;
    int32_t nv = n_vocab;
    for (const auto & kv : vocab->obj)
    {
        int64_t id = 0;
        if (!qml_json_int(&kv.second, 0, k_max_id, &id))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: vocabulary id of '%.40s' out of range",
                                 kv.first.c_str());
        nv = std::max(nv, QML_CAST(int32_t, id) + 1);
    }
    const qml_json_t * added = j.get("added_tokens");
    if (added && added->kind == qml_json_t::ARR)
        for (const qml_json_t & a : added->arr)
        {
            int64_t id = 0;
            const qml_json_t * c = a.get("content");
            if (!qml_json_int(a.get("id"), 0, k_max_id, &id) || !c || c->kind != qml_json_t::STR)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: added token id or content");
            nv = std::max(nv, QML_CAST(int32_t, id) + 1);
        }
    std::vector<std::string> text(QML_CAST(size_t, nv));
    std::vector<uint8_t> attr(QML_CAST(size_t, nv), QML_TOKATTR_NORMAL);
    for (const auto & kv : vocab->obj)
    {
        const size_t id = QML_CAST(size_t, kv.second.num);
        text[id] = kv.first;
        const std::string & x = kv.first;
        if (x.size() == 6 && !x.compare(0, 3, "<0x") && x[5] == '>')
            attr[id] = QML_TOKATTR_BYTE;
    }
    static const char * const visible[] = { "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>",
                                            "<tool_response|>", "<|\"|>" };
    if (added && added->kind == qml_json_t::ARR)
        for (const qml_json_t & a : added->arr)
        {
            const size_t id = QML_CAST(size_t, a.get("id")->num);
            const std::string & x = a.get("content")->str;
            text[id] = x;
            const qml_json_t * sp = a.get("special");
            bool vis = false;
            for (const char * v : visible)
                vis = vis || x == v;
            attr[id] = vis ? QML_TOKATTR_USER_DEFINED : sp && sp->kind == qml_json_t::BOOL && sp->b ? QML_TOKATTR_CONTROL : QML_TOKATTR_USER_DEFINED;
        }
    for (int32_t i = 0; i < nv; i++)
        if (text[QML_CAST(size_t, i)].empty())
        {
            text[QML_CAST(size_t, i)] = "[PAD" + std::to_string(i) + "]";
            attr[QML_CAST(size_t, i)] = QML_TOKATTR_UNUSED;
        }
    std::vector<std::pair<std::string, std::string>> merges;
    merges.reserve(mg->arr.size());
    for (const qml_json_t & m : mg->arr)
    {
        if (m.kind == qml_json_t::STR)
        {
            const size_t sp = m.str.find(' ', 1);                // as llama.cpp: a pair may start with a space
            if (sp == std::string::npos)
                merges.emplace_back("", "");
            else
                merges.emplace_back(m.str.substr(0, sp), m.str.substr(sp + 1));
        }
        else if (m.kind == qml_json_t::ARR && m.arr.size() == 2 && m.arr[0].kind == qml_json_t::STR && m.arr[1].kind == qml_json_t::STR)
            merges.emplace_back(m.arr[0].str, m.arr[1].str);
        else
            merges.emplace_back("", "");
    }
    return spm_build(std::move(text), std::vector<float>(QML_CAST(size_t, nv), -1000.0f), std::move(attr), 0, bos_id, eos_id, add_bos, out, &merges);
}

//------------------------------------------------------------
//Func : from_hf
//reads the IR from a Hugging Face tokenizer.json (byte-level BPE): vocabulary, merges, added
//tokens (special -> control, others user-defined), the same IR a GGUF conversion stores
//  as convert_hf_to_gguf: ids up to the model's vocabulary size without a token are "[PAD<id>]"
//  (unused); an added token that is not special but looks special ("<|...|>") is control
//  tokenizer_config.json added_tokens_decoder entries are added tokens too (transformers reads them,
//  and they may list tokens tokenizer.json lacks: Qwen3.5's audio / TTS markers)
//  in: json — tokenizer.json text; tc_json — tokenizer_config.json text (NULL = none)
//  in: pre — pre-tokenizer family; n_vocab — model vocabulary size
//  in: bos_id, eos_id, add_bos; out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t from_hf(const char * json, const char * tc_json, const char * pre, int32_t n_vocab, int32_t bos_id, int32_t eos_id,
                     int add_bos, qml_tokenizer ** out)
{
    *out = nullptr;
    qml_json_t j;
    std::string err;
    if (!json || !qml_json_parse(json, strlen(json), &j, &err))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: %s", err.c_str());
    const qml_json_t * model = j.get("model");
    const qml_json_t * vocab = model ? model->get("vocab") : nullptr;
    const qml_json_t * merges = model ? model->get("merges") : nullptr;
    if (!vocab || vocab->kind != qml_json_t::OBJ || !merges || merges->kind != qml_json_t::ARR)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tokenizer.json: BPE vocabulary and merges required");
    const qml_pretok_spec_t * spec = qml_pretok_spec_find(pre);
    if (!spec)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "pre-tokenizer '%s' has no spec", pre);
    // token ids are indices of the tables below: every one checked first (a model's tokenizer.json is not trusted:
    // an id outside the vocabulary would index outside them)
    const int64_t k_max_id = (1 << 24) - 1;
    int32_t nv = 0;
    for (const auto & kv : vocab->obj)
    {
        int64_t id = 0;
        if (!qml_json_int(&kv.second, 0, k_max_id, &id))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: vocabulary id of '%.40s' out of range",
                                 kv.first.c_str());
        nv = std::max(nv, QML_CAST(int32_t, id) + 1);
    }
    const qml_json_t * added = j.get("added_tokens");
    if (added)
        for (const qml_json_t & a : added->arr)
            if (const qml_json_t * id = a.get("id"))
            {
                int64_t v = 0;
                const qml_json_t * c = a.get("content");
                if (!qml_json_int(id, 0, k_max_id, &v) || !c || c->kind != qml_json_t::STR)
                    return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "tokenizer.json: added token id or content");
                nv = std::max(nv, QML_CAST(int32_t, v) + 1);
            }
    // tokenizer_config.json added_tokens_decoder: {"<id>": {"content": ..., "special": ...}}
    qml_json_t tc;
    std::vector<std::pair<int32_t, const qml_json_t *>> extra;
    if (tc_json && qml_json_parse(tc_json, strlen(tc_json), &tc, nullptr))
        if (const qml_json_t * atd = tc.get("added_tokens_decoder"))
            if (atd->kind == qml_json_t::OBJ)
                for (const auto & kv : atd->obj)
                {
                    char * end = nullptr;
                    const long lid = strtol(kv.first.c_str(), &end, 10);
                    const qml_json_t * c = kv.second.get("content");
                    if (end == kv.first.c_str() || *end || lid < 0 || lid > k_max_id || !c || c->kind != qml_json_t::STR)
                        continue;                              // not an id, or no text
                    const int32_t id = QML_CAST(int32_t, lid);
                    {
                        extra.emplace_back(id, &kv.second);
                        nv = std::max(nv, id + 1);
                    }
                }
    const int32_t n_tok = nv;
    nv = std::max(nv, n_vocab);
    qml_tokenizer * t = new qml_tokenizer;
    memset(&t->info, 0, sizeof t->info);
    t->pre = spec->pre;
    t->family = spec->family;
    t->nfc = spec->nfc;
    t->ignore_merges = spec->ignore_merges;
    for (uint8_t k = 0; k < spec->n_stage; k++)
        t->stages.emplace_back(spec->stage[k]);
    t->unicode = qml_uc_table_tag();
    t->text.assign(QML_CAST(size_t, nv), std::string());
    t->attr.assign(QML_CAST(size_t, nv), QML_TOKATTR_UNUSED);
    for (const auto & kv : vocab->obj)
    {
        t->text[QML_CAST(size_t, kv.second.num)] = kv.first;
        t->attr[QML_CAST(size_t, kv.second.num)] = QML_TOKATTR_NORMAL;
    }
    auto add_token = [&](int32_t id, const qml_json_t & a) {
        const qml_json_t * c = a.get("content");
        const qml_json_t * sp = a.get("special");
        t->text[QML_CAST(size_t, id)] = c->str;
        const std::string & x = c->str;
        const bool looks = (x.size() >= 4 && !x.compare(0, 2, "<|") && !x.compare(x.size() - 2, 2, "|>")) || x == "<pad>" ||
                           x == "<mask>";
        t->attr[QML_CAST(size_t, id)] = (sp && sp->kind == qml_json_t::BOOL && sp->b) || looks ? QML_TOKATTR_CONTROL : QML_TOKATTR_USER_DEFINED;
    };
    if (added)
        for (const qml_json_t & a : added->arr)
        {
            const qml_json_t * id = a.get("id");
            if (id && a.get("content"))
                add_token(QML_CAST(int32_t, id->num), a);
        }
    for (const auto & x : extra)
        add_token(x.first, *x.second);
    for (int32_t i = 0; i < nv; i++)
        if (t->text[QML_CAST(size_t, i)].empty())
            t->text[QML_CAST(size_t, i)] = "[PAD" + std::to_string(i) + "]";
    (void) n_tok;
    t->by_text.reserve(QML_CAST(size_t, nv));
    for (int32_t i = 0; i < nv; i++)
        t->by_text.emplace(t->text[QML_CAST(size_t, i)], i);
    t->merge.reserve(merges->arr.size());
    for (const qml_json_t & m : merges->arr)
    {
        std::string a, b;
        if (m.kind == qml_json_t::STR)
        {
            const size_t sp = m.str.find(' ');
            if (sp == std::string::npos)
                continue;
            a = m.str.substr(0, sp);
            b = m.str.substr(sp + 1);
        }
        else if (m.kind == qml_json_t::ARR && m.arr.size() == 2)
        {
            a = m.arr[0].str;
            b = m.arr[1].str;
        }
        else
            continue;
        auto ia = t->by_text.find(a);
        auto ib = t->by_text.find(b);
        if (ia == t->by_text.end() || ib == t->by_text.end())
            continue;
        t->merge.emplace_back(ia->second, ib->second);
    }
    t->info.bos_id = bos_id;
    t->info.add_bos = QML_CAST(uint8_t, add_bos ? 1 : 0);
    t->eos_id = eos_id;
    qml_status_t st = qml_tokenizer_build(t);
    if (st != QML_OK)
    {
        delete t;
        return st;
    }
    *out = t;
    return QML_OK;
}
} // namespace

//------------------------------------------------------------
qml_status_t qml_tokenizer_build(qml_tokenizer * t)
{
    size_t nv = t->text.size();
    // spec view over the owned IR strings
    memset(&t->spec, 0, sizeof t->spec);
    if (t->stages.size() > QML_PRETOK_MAX_STAGES)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "%zu pre-tokenizer stages",
                             t->stages.size());
    t->spec.pre = t->pre.c_str();
    t->spec.family = t->family.c_str();
    t->spec.nfc = t->nfc;
    t->spec.ignore_merges = t->ignore_merges;
    t->spec.n_stage = QML_CAST(uint8_t, t->stages.size());
    for (size_t k = 0; k < t->stages.size(); k++)
        t->spec.stage[k] = t->stages[k].c_str();
    qml_pretok_destroy(t->pretok);
    t->pretok = nullptr;
    qml_status_t st = t->spm ? QML_OK : qml_pretok_compile(&t->spec, &t->pretok);
    if (st != QML_OK)
        return st;
    // raw bytes per token
    t->raw.clear();
    t->raw_off.assign(nv + 1, 0);
    for (size_t i = 0; i < nv; i++)
    {
        t->raw_off[i] = QML_CAST(uint32_t, t->raw.size());
        uint8_t a = t->attr[i];
        if (t->spm)
        {
            // "▁" is a space; <0xXX> byte tokens are their byte
            const std::string & x = t->text[i];
            unsigned bv = 0;
            if (a == QML_TOKATTR_BYTE && x.size() == 6 && sscanf(x.c_str(), "<0x%02X>", &bv) == 1)
                t->raw += QML_CAST(char, bv);
            else if (a == QML_TOKATTR_CONTROL)
                t->raw += x;
            else
                for (size_t k = 0; k < x.size(); k++)
                {
                    if (k + 2 < x.size() && QML_CAST(uint8_t, x[k]) == 0xE2 && QML_CAST(uint8_t, x[k + 1]) == 0x96 && QML_CAST(uint8_t, x[k + 2]) == 0x81)
                    {
                        t->raw += ' ';
                        k += 2;
                    }
                    else
                        t->raw += x[k];
                }
        }
        else if (a == QML_TOKATTR_CONTROL || a == QML_TOKATTR_USER_DEFINED || !byte_level_decode(t->text[i], t->raw))
        {
            t->raw.resize(t->raw_off[i]);
            t->raw += t->text[i];                 // markers are their own text
        }
    }
    t->raw_off[nv] = QML_CAST(uint32_t, t->raw.size());
    // raw bytes -> NORMAL id
    size_t cap = 1;
    while (cap < nv * 2)
        cap <<= 1;
    t->raw_map.slot.assign(cap, 0);
    t->raw_map.mask = cap - 1;
    t->raw_map.ents.clear();
    for (size_t i = 0; i < nv; i++)
    {
        if (t->attr[i] != QML_TOKATTR_NORMAL)
            continue;
        uint32_t off = t->raw_off[i], len = t->raw_off[i + 1] - off;
        const uint8_t * p = QML_PTR_CAST(const uint8_t *, t->raw.data()) + off;
        if (raw_find(t, p, len) >= 0)
            continue;                             // duplicate bytes: first id wins
        uint64_t h = hash_bytes(p, len);
        uint64_t k = h & t->raw_map.mask;
        while (t->raw_map.slot[k])
            k = (k + 1) & t->raw_map.mask;
        t->raw_map.ents.push_back({ h, off, len, QML_CAST(int32_t, i) });
        t->raw_map.slot[k] = QML_CAST(uint32_t, t->raw_map.ents.size());
    }
    t->all_bytes = 1;
    {
        auto u = t->by_text.find("<unk>");
        t->unk_id = u != t->by_text.end() ? u->second : -1;
    }
    for (int b = 0; b < 256 && t->spm; b++)
    {
        char hx[8];
        snprintf(hx, sizeof hx, "<0x%02X>", QML_CAST(unsigned, b));
        auto it = t->by_text.find(hx);
        t->byte_tok[b] = it != t->by_text.end() ? it->second : -1;
        if (t->byte_tok[b] < 0)
            t->all_bytes = 0;
    }
    for (int b = 0; b < 256 && !t->spm; b++)
    {
        uint8_t c = QML_CAST(uint8_t, b);
        t->byte_tok[b] = raw_find(t, &c, 1);
        if (t->byte_tok[b] >= 0)
            continue;
        t->all_bytes = 0;
        // a byte without a token: one that never occurs in UTF-8, an ASCII control other than tab, newline and carriage
        // return, or the first byte of a 4-byte sequence (SmolVLM2's vocabulary has none for 4, 6, 19, 20, 22, 29, 241,
        // 242); a text with it fails to encode (no <unk>), as llama.cpp does
        const bool never_in_utf8 = b == 0xC0 || b == 0xC1 || b >= 0xF5;
        const bool rare = (b < 0x20 && b != '\t' && b != '\n' && b != '\r') || b == 0x7F || (b >= 0xF0 && b <= 0xF4);
        if (!never_in_utf8 && !rare)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "byte %d has no token", b);
    }
    // merges
    size_t mc = 1;
    int shift = 64;
    while (mc < t->merge.size() * 2 + 2)
    {
        mc <<= 1;
        shift--;
    }
    t->merges.key.assign(mc, ~0ull);
    t->merges.val.assign(mc, 0);
    t->merges.mask = mc - 1;
    t->merges.shift = shift;
    uint32_t n_merge = 0;
    for (size_t r = 0; r < t->merge.size(); r++)
    {
        int32_t l = t->merge[r].first, rr = t->merge[r].second;
        if (l < 0 || rr < 0)
            continue;
        auto it = t->by_text.find(t->text[QML_CAST(size_t, l)] + t->text[QML_CAST(size_t, rr)]);
        if (it == t->by_text.end())
            continue;
        uint64_t k = pair_key(l, rr);
        uint64_t i = (k * 0x9E3779B97F4A7C15ull) >> shift;
        while (t->merges.key[i] != ~0ull && t->merges.key[i] != k)
            i = (i + 1) & t->merges.mask;
        if (t->merges.key[i] == k)
            continue;                             // duplicate merge: the lower rank stays
        t->merges.key[i] = k;
        t->merges.val[i] = (QML_CAST(uint64_t, r) << 32) | QML_CAST(uint32_t, it->second);
        n_merge++;
    }
    // special tokens by first byte, longest first
    t->special_by_byte.assign(256, {});
    memset(t->special_first, 0, sizeof t->special_first);
    uint32_t n_special = 0;
    for (size_t i = 0; i < nv; i++)
        if ((t->attr[i] == QML_TOKATTR_CONTROL || t->attr[i] == QML_TOKATTR_USER_DEFINED) && !t->text[i].empty())
        {
            uint8_t fb = QML_CAST(uint8_t, t->text[i][0]);
            t->special_by_byte[fb].push_back(QML_CAST(int32_t, i));
            t->special_first[fb >> 6] |= 1ull << (fb & 63);
            n_special++;
        }
    t->ws_by_byte.assign(256, {});
    for (size_t i = 0; i < nv; i++)
        if (t->attr[i] == QML_TOKATTR_USER_DEFINED && !t->text[i].empty() &&
            t->text[i].find_first_not_of(" \t\n\r") == std::string::npos)
            t->ws_by_byte[QML_CAST(uint8_t, t->text[i][0])].push_back(QML_CAST(int32_t, i));
    for (auto * vv : { &t->special_by_byte, &t->ws_by_byte })
        for (auto & v : *vv)
            std::stable_sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
                return t->text[QML_CAST(size_t, a)].size() > t->text[QML_CAST(size_t, b)].size();
            });
    // fingerprint of the IR
    qml_sha256_t * fp = qml_sha256_new();
    auto put_str = [&](const std::string & s) { qml_sha256_update(fp, s.data(), s.size() + 1); };
    put_str(QML_QMLT_IR_TAG);
    put_str(QML_QMLT_DIALECT);
    put_str(t->unicode);
    put_str(t->spm == 2 ? "spm-bpe-ranked" : t->spm ? (t->add_space_prefix ? "spm-space-prefix" : "spm") : "bpe-byte-level");
    put_str(t->nfc ? "nfc" : "none");
    put_str(t->ignore_merges ? "ignore_merges" : "merges");
    for (const std::string & st_k : t->stages)
        put_str(st_k);
    uint32_t nv32 = QML_CAST(uint32_t, nv);
    qml_sha256_update(fp, &nv32, 4);
    for (size_t i = 0; i < nv; i++)
    {
        put_str(t->text[i]);
        qml_sha256_update(fp, &t->attr[i], 1);
    }
    for (auto & m : t->merge)
    {
        int32_t v[2] = { m.first, m.second };
        qml_sha256_update(fp, v, sizeof v);
    }
    if (!t->score.empty())
        qml_sha256_update(fp, t->score.data(), t->score.size() * sizeof(float));
    qml_sha256_final(fp, t->info.fingerprint);
    t->info.n_vocab = QML_CAST(uint32_t, nv);
    t->info.n_merges = n_merge;
    t->info.n_special = n_special;
    t->info.kind = QML_VOCAB_BPE;
    t->info.pretok = t->pre == "llama-bpe" ? QML_PRETOK_LLAMA3 : t->pre == "qwen2" ? QML_PRETOK_QWEN2 : QML_PRETOK_NONE;
    t->info.ignore_merges = t->ignore_merges;
    t->info.nfc = t->nfc;
    t->info.n_stage = QML_CAST(uint8_t, t->stages.size());
    t->info.all_bytes = t->all_bytes;
    snprintf(t->info.pre, sizeof t->info.pre, "%s", t->pre.c_str());
    return QML_OK;
}

namespace
{
void jinja_attach(qml_tokenizer * t, const char * tmpl, int32_t bos_id, int32_t eos_id, int add_bos);
std::string jinja_trim(const char * text);
}

//------------------------------------------------------------
//Func : qml_tokenizer_create
//builds the tokenizer from the model's GGUF vocabulary
//  in: m — opened model
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (vocabulary kind or pre-tokenizer), QML_ERR_FORMAT
//------------------------------------------------------------
extern "C" qml_status_t qml_tokenizer_create(const qml_model_base_t * m, qml_tokenizer_t ** out)
{
    *out = nullptr;
    qml_status_t st;
    if (qml_st_model_t * s = qml_st_cast(const_cast<qml_model_base_t *>(m)))
        st = !strcmp(s->pre, "spm")      ? from_spm_dir(s->dir, QML_CAST(int32_t, m->vocab.n_vocab), m->vocab.bos_id, m->vocab.eos_id, m->vocab.add_bos, out)
             : !strcmp(s->pre, "gemma4") ? from_hf_gemma4(s->tokenizer_json, QML_CAST(int32_t, m->vocab.n_vocab), m->vocab.bos_id, m->vocab.eos_id,
                                                          m->vocab.add_bos, out)
                                         : from_hf(s->tokenizer_json, s->tokenizer_config, s->pre, QML_CAST(int32_t, m->vocab.n_vocab), m->vocab.bos_id,
                                              m->vocab.eos_id, m->vocab.add_bos, out);
    else
    {
        qml_gguf_model_t * g = qml_gguf_cast(const_cast<qml_model_base_t *>(m));
        if (!g)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tokenizer: GGUF or safetensors model required");
        st = from_gguf(g->gguf, m->vocab.bos_id, m->vocab.eos_id, m->vocab.add_bos, out);
    }
    // the chat template the same way for both formats (HF: tokenizer_config.json / chat_template.jinja): derived turn
    // pieces, a ChatML template's own tool format (Qwen3.5), enable_thinking (Qwen3 / Qwen3.5 from HF had neither)
    if (st == QML_OK && m->ops->chat_template)
        jinja_attach(*out, m->ops->chat_template(const_cast<qml_model_base_t *>(m)), m->vocab.bos_id, m->vocab.eos_id,
                     m->vocab.add_bos);
    return st;
}

//------------------------------------------------------------
//Func : qml_tokenizer_open_file
//builds a tokenizer from a file without opening a model: a QMLT file
//(qml_qmlt.h, by magic) or the tokenizer keys of a GGUF file
//  in: path — .qmlt or .gguf
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_INTEGRITY, QML_ERR_MISMATCH
//------------------------------------------------------------
extern "C" qml_status_t qml_tokenizer_open_file(const char * path, qml_tokenizer_t ** out)
{
    *out = nullptr;
    uint32_t magic = 0;
    FILE * f = fopen(path, "rb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "cannot open %s", path);
    size_t got = fread(&magic, 1, 4, f);
    fclose(f);
    if (got == 4 && magic == QML_QMLT_MAGIC)
        return qml_tokenizer_load_qmlt(path, out);
    char why[256];
    qml_gguf_t * gg = qml_gguf_read(path, why, sizeof why);
    if (!gg)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_IO), "cannot read GGUF %s: %s", path, why);
    int64_t kb = qml_gguf_find_key(gg, "tokenizer.ggml.bos_token_id");
    int64_t ke = qml_gguf_find_key(gg, "tokenizer.ggml.eos_token_id");
    int64_t ka = qml_gguf_find_key(gg, "tokenizer.ggml.add_bos_token");
    int32_t bos = kb >= 0 ? QML_CAST(int32_t, qml_gguf_get_val_u32(gg, kb)) : -1;
    int32_t eos = ke >= 0 ? QML_CAST(int32_t, qml_gguf_get_val_u32(gg, ke)) : -1;
    int add_bos = ka >= 0 ? QML_CAST(int, qml_gguf_get_val_bool(gg, ka)) : 0;
    qml_status_t st = from_gguf(gg, bos, eos, add_bos, out);
    qml_gguf_free(gg);
    return st;
}

//------------------------------------------------------------
//Func : qml_tokenizer_destroy
//frees the tokenizer
//  in: t — tokenizer (NULL is a no-op)
// out: none
//------------------------------------------------------------
extern "C" void qml_tokenizer_destroy(qml_tokenizer_t * t)
{
    delete t;
}

//------------------------------------------------------------
//Func : qml_tokenizer_info
//vocabulary facts and fingerprint (goes into QTF / QSF headers)
//  in: t — tokenizer
//  in: out (out) — info
// out: none
//------------------------------------------------------------
extern "C" void qml_tokenizer_info(const qml_tokenizer_t * t, qml_tokenizer_info_t * out)
{
    *out = t->info;
}

//------------------------------------------------------------
//Func : qml_tokenize
//text to token ids. Special-token strings are parsed into control tokens
//only when the source is trusted (qml_tok_source_trust).
//  in: t — tokenizer
//  in: text, len — UTF-8 text (invalid bytes are encoded byte by byte)
//  in: source — qml_tok_source_t of the text
//  in: add_bos — 1 = prepend BOS
//  in: out (out), max_out — token ids
// out: token count (may exceed max_out: then nothing beyond max_out is written
//      and the caller retries with a larger buffer), or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_tokenize(const qml_tokenizer_t * t, const char * text, size_t len, qml_tok_source_t source,
                                int add_bos, int32_t * out, int32_t max_out)
{
    if (!t || (!text && len))
        return QML_ERR_INVALID_ARG;
    std::vector<int32_t> & ids = t_scratch.ids;
    ids.clear();
    if (add_bos && t->info.bos_id >= 0)
        ids.push_back(t->info.bos_id);
    seg_t g = { text, len, qml_tok_source_trust(source) == QML_TRUST_TRUSTED, true };
    encode_segments(t, &g, 1, ids, nullptr);
    const qml_status_t vr = ids_in_vocab(t, ids);
    if (vr != QML_OK)
        return QML_CAST(int32_t, vr);
    int32_t n = QML_CAST(int32_t, ids.size());
    if (out)
        memcpy(out, ids.data(), sizeof(int32_t) * QML_CAST(size_t, std::min(n, std::max(max_out, 0))));
    return n;
}

//------------------------------------------------------------
//Func : qml_token_attr
//  in: t — tokenizer
//  in: token — token id
// out: qml_tok_attr_t, QML_TOKATTR_UNKNOWN for an id out of range
//------------------------------------------------------------
extern "C" qml_tok_attr_t qml_token_attr(const qml_tokenizer_t * t, int32_t token)
{
    if (token < 0 || QML_CAST(size_t, token) >= t->attr.size())
        return QML_TOKATTR_UNKNOWN;
    return QML_CAST(qml_tok_attr_t, t->attr[QML_CAST(size_t, token)]);
}

//------------------------------------------------------------
//Func : qml_token_find
//id of a token by its exact vocabulary text (template rendering, tool tags)
//  in: t — tokenizer
//  in: text — token text as stored ("<|eot_id|>", "<tool_call>")
// out: token id, or QML_ERR_NOT_FOUND
//------------------------------------------------------------
extern "C" int32_t qml_token_find(const qml_tokenizer_t * t, const char * text)
{
    auto it = t->by_text.find(text);
    return it == t->by_text.end() ? QML_ERR_NOT_FOUND : it->second;
}

//------------------------------------------------------------
//Func : qml_token_piece
//bytes of one token
//  in: t — tokenizer
//  in: token — token id
//  in: render_control — 1 = control tokens are written as their text, 0 = as nothing
//  in: buf (out), buf_size — destination (not NUL-terminated)
// out: bytes written, 0 for a suppressed control token, QML_ERR_SHORT_BUFFER, QML_ERR_INVALID_ARG
//------------------------------------------------------------
extern "C" int32_t qml_token_piece(const qml_tokenizer_t * t, int32_t token, int render_control, char * buf,
                                   size_t buf_size)
{
    if (token < 0 || QML_CAST(size_t, token) >= t->text.size())
        return QML_ERR_INVALID_ARG;
    uint8_t a = t->attr[QML_CAST(size_t, token)];
    // user-defined markers (<think>, <tool_call>) are visible text, control tokens only on request
    if ((a == QML_TOKATTR_CONTROL || a == QML_TOKATTR_UNUSED) && !render_control)
        return 0;
    uint32_t off = t->raw_off[QML_CAST(size_t, token)], n = t->raw_off[QML_CAST(size_t, token) + 1] - off;
    if (n > buf_size)
        return QML_ERR_SHORT_BUFFER;
    memcpy(buf, t->raw.data() + off, n);
    return QML_CAST(int32_t, n);
}

//------------------------------------------------------------
//Func : qml_detok_init
//resets the state
//  in: d (out) — state
//  in: render_control — passed to qml_token_piece
// out: none
//------------------------------------------------------------
extern "C" void qml_detok_init(qml_detok_t * d, int render_control)
{
    memset(d, 0, sizeof *d);
    d->render_control = QML_CAST(uint8_t, render_control ? 1 : 0);
}

namespace
{
//------------------------------------------------------------
//Func : utf8_seq_len
//  in: b — leading byte
// out: expected sequence length (1..4), 0 for a continuation or invalid byte
//------------------------------------------------------------
int utf8_seq_len(uint8_t b)
{
    if (b < 0x80) return 1;
    if (b >= 0xC2 && b <= 0xDF) return 2;
    if (b >= 0xE0 && b <= 0xEF) return 3;
    if (b >= 0xF0 && b <= 0xF4) return 4;
    return 0;
}
} // namespace

//------------------------------------------------------------
//Func : qml_detok_push
//appends one token; writes the complete UTF-8 bytes now available
//  in: t — tokenizer
//  in: d — state
//  in: token — next generated token
//  in: buf (out), buf_size — destination (>= 64 + longest token is always enough)
// out: bytes written (0 while a character is incomplete), QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
extern "C" int32_t qml_detok_push(const qml_tokenizer_t * t, qml_detok_t * d, int32_t token, char * buf, size_t buf_size)
{
    char piece[512];
    int32_t pn = qml_token_piece(t, token, d->render_control, piece, sizeof piece);
    if (pn < 0)
        return pn;
    std::string all(QML_PTR_CAST(const char *, d->pending), d->n_pending);
    all.append(piece, QML_CAST(size_t, pn));
    d->n_pending = 0;
    size_t o = 0, i = 0;
    static const char repl[] = "\xEF\xBF\xBD";
    while (i < all.size())
    {
        int l = utf8_seq_len(QML_CAST(uint8_t, all[i]));
        if (l == 0)
        {
            if (o + 3 > buf_size) return QML_ERR_SHORT_BUFFER;
            memcpy(buf + o, repl, 3); o += 3; i++;
            continue;
        }
        if (i + QML_CAST(size_t, l) > all.size())
        {
            // incomplete sequence at the end: hold it for the next token
            d->n_pending = QML_CAST(uint8_t, all.size() - i);
            memcpy(d->pending, all.data() + i, d->n_pending);
            break;
        }
        bool ok = true;
        for (int k = 1; k < l; k++) ok &= (QML_CAST(uint8_t, all[i + QML_CAST(size_t, k)]) & 0xC0) == 0x80;
        if (!ok)
        {
            if (o + 3 > buf_size) return QML_ERR_SHORT_BUFFER;
            memcpy(buf + o, repl, 3); o += 3; i++;
            continue;
        }
        if (o + QML_CAST(size_t, l) > buf_size) return QML_ERR_SHORT_BUFFER;
        memcpy(buf + o, all.data() + i, QML_CAST(size_t, l));
        o += QML_CAST(size_t, l);
        i += QML_CAST(size_t, l);
    }
    return QML_CAST(int32_t, o);
}

//------------------------------------------------------------
//Func : qml_detok_flush
//end of stream: writes held bytes as U+FFFD replacement characters
//  in: d — state
//  in: buf (out), buf_size — destination (>= 24)
// out: bytes written
//------------------------------------------------------------
extern "C" int32_t qml_detok_flush(qml_detok_t * d, char * buf, size_t buf_size)
{
    size_t o = 0;
    for (uint8_t k = 0; k < d->n_pending && o + 3 <= buf_size; k++)
    {
        memcpy(buf + o, "\xEF\xBF\xBD", 3);
        o += 3;
    }
    d->n_pending = 0;
    return QML_CAST(int32_t, o);
}

namespace
{
//------------------------------------------------------------
//Func : has_token
//  in: user — tokenizer; text — token text
// out: 1 when the vocabulary has it and the model's template (if any) writes it (qml_chat_spec_select: a vocabulary
//      with ChatML's tokens whose template writes other turns, SmolVLM's User: ... <end_of_utterance>, is not ChatML)
//------------------------------------------------------------
int has_token(void * user, const char * text)
{
    const qml_tokenizer * t = QML_PTR_CAST(const qml_tokenizer *, user);
    if (t->tmpl_turns)
        return 0;                                               // only the derived format (no marks) fits
    return t->by_text.count(text) && (t->tmpl.empty() || t->tmpl.find(text) != std::string::npos) ? 1 : 0;
}

//------------------------------------------------------------
//Func : spec_of
//the chat format spec of a vocabulary (src/model/chat: the first one, by priority, whose tokens it has and its template writes)
//  in: t — tokenizer
// out: spec, NULL when the specs did not read
//------------------------------------------------------------
const qml_chat_spec_t * spec_of(const qml_tokenizer * t)
{
    return qml_chat_spec_select(has_token, QML_CONST_CAST(qml_tokenizer *, t));
}

//------------------------------------------------------------
//Func : chat_of
//  in: t — tokenizer
// out: its chat format, NULL when there is none it can use (a derived format whose template gave no pieces)
//------------------------------------------------------------
const qml_chat_spec_t * chat_of(const qml_tokenizer * t)
{
    const qml_chat_spec_t * cs = spec_of(t);
    return cs && (cs->style != "derived" || t->jinja) ? cs : nullptr;
}

//------------------------------------------------------------
//Func : derived
//  in: cs — chat format
// out: true for turn pieces taken from the model's template
//------------------------------------------------------------
bool derived(const qml_chat_spec_t * cs)
{
    return cs && cs->style == "derived";
}

//------------------------------------------------------------
//Func : reasoning_open
//whether an answer after this generation prompt starts inside its reasoning block: the prompt ends (white space after it
//ignored) with "<think>", or with the open marker of the chat format's think rule for the model's template (Ergo "<ctrl1>")
//  in: t — tokenizer (its template text); cs — chat format (NULL = the common rules); gen — generation prompt text
// out: true when so
//------------------------------------------------------------
bool reasoning_open(const qml_tokenizer * t, const qml_chat_spec_t * cs, const std::string & gen)
{
    const std::string g = jinja_trim(gen.c_str());
    auto ends = [&](const std::string & m) { return !m.empty() && g.size() >= m.size() && g.compare(g.size() - m.size(), m.size(), m) == 0; };
    if (ends("<think>"))
        return true;
    const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(cs, t->tmpl.empty() ? nullptr : t->tmpl.c_str());
    return rr && rr->style == "think" && ends(rr->open);
}

//------------------------------------------------------------
//Func : jinja_attach
//the model's own template as turn pieces (qml_jinja.h) when no built-in family fits; the BOS the
//template writes first is dropped when the engine adds it (vocabulary add_bos)
//  in: t — tokenizer; tmpl — chat template (NULL = none); bos_id, eos_id; add_bos
// out: none (t->jinja set when the pieces rebuild the template)
//------------------------------------------------------------
//------------------------------------------------------------
//Func : base_kwargs
//the template variables every render gets, as llama.cpp's server sets them by default: preserve_reasoning true
//(common/jinja/caps.cpp: preserve_thinking true, clear_thinking / truncate_history_thinking / drop_thinking false)
//for templates that read them (GLM-4.7 keeps earlier answers' reasoning in history then)
//  in: tmpl; think — -1 none, 0 / 1 enable_thinking
// out: JSON object text ("" = none)
//------------------------------------------------------------
std::string base_kwargs(const char * tmpl, int think)
{
    std::string kv;
    for (const char * v : { "preserve_thinking", "clear_thinking", "truncate_history_thinking", "drop_thinking" })
        if (strstr(tmpl, v))
        {
            kv = "\"preserve_thinking\":true,\"clear_thinking\":false,\"truncate_history_thinking\":false,\"drop_thinking\":false";
            break;
        }
    if (think >= 0)
        kv += std::string(kv.empty() ? "" : ",") + "\"enable_thinking\":" + (think ? "true" : "false");
    return kv.empty() ? std::string() : "{" + kv + "}";
}

//------------------------------------------------------------
//Func : chatml_tools_check
//a ChatML model whose template writes tools its own way (Qwen3.5: <function=...> instead of Qwen3's JSON): the
//template renders a probe system turn with tools; when its tokens differ from the built-in ChatML turn, tools,
//calls and results of this model go through the template (pieces of ChatML's own turn texts)
//  in: t — tokenizer (built-in ChatML); tmpl, bos, eos
// out: none (tmpl_tools / tmpl_r set)
//------------------------------------------------------------
void chatml_tools_check(qml_tokenizer * t, const qml_chat_spec_t * cs, const char * tmpl, const std::string & bos, const std::string & eos)
{
    for (int v = 0; v < 3; v++)
    {
        auto p = std::make_unique<qml_jinja_pieces_t>();
        p->sys_head = cs->system.head;
        p->sys_tail = cs->system.tail;
        p->user_tail = cs->user.tail;
        p->asst_tail = cs->assistant.tail;
        p->user_head = p->first_user_head = cs->user.head;
        p->asst_head = cs->assistant.head;
        p->gen = cs->generation;
        p->has_system = true;
        p->tmpl = tmpl;
        p->bos = bos;
        p->eos = eos;
        p->kwargs = base_kwargs(tmpl, v == 2 ? -1 : v);
        qml_jinja_probe_tools(p.get());
        if (!p->tools)
            return;
        t->tmpl_r[v] = std::move(p);
    }
    static const char * probe = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get the weather\","
                                "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City\"}},"
                                "\"required\":[\"city\"]}}}]";
    std::vector<qml_token_rec_t> a(4096), b(4096);
    const int32_t na = qml_context_system_turn_tools(t, QML_SRC_OPERATOR, "You are helpful.", probe, nullptr, 0, 0, a.data(), 4096, nullptr);
    t->tmpl_tools = 1;                                         // the template's rendering, for the comparison
    const int32_t nb = qml_context_system_turn_tools(t, QML_SRC_OPERATOR, "You are helpful.", probe, nullptr, 0, 0, b.data(), 4096, nullptr);
    bool same = na > 0 && na == nb;
    for (int32_t k = 0; same && k < na; k++)
        same = a[QML_CAST(size_t, k)].token_id == b[QML_CAST(size_t, k)].token_id;
    t->tmpl_tools = !same && nb > 0;
    qml_log(QML_LOG_INFO, "tokenizer", "ChatML tools: %s", t->tmpl_tools ? "the model's template (it differs from the built-in format)"
                                                                         : "built-in format (equal to the template)");
}

//------------------------------------------------------------
//Func : turns_differ
//a built-in family chosen by its marks against the model's template: the template renders a probe conversation
//(system, user, answer, user); when its text is not the family's own turn texts, the family does not fit this model.
//Only families that write the system text as given (Llama 3 adds dates, Gemma moves it into the user turn: their own
//rules make those differences)
//  in: cs — built-in family; tmpl, bos, eos
// out: true when the template writes these turns differently (false when it does not render)
//------------------------------------------------------------
bool turns_differ(const qml_chat_spec_t * cs, const char * tmpl, const std::string & bos, const std::string & eos)
{
    static const char * k_sys = "You are helpful.";
    static const char * k_u1 = "Hi";
    static const char * k_a1 = "Hello.";
    static const char * k_u2 = "Bye";
    qml_jinja_pieces_t p;
    p.tmpl = tmpl;
    p.bos = bos;
    p.eos = eos;                                                // the template's own defaults (no preserve_thinking: Qwen3.6
                                                                // writes empty think blocks in history only with it)
    const std::string messages = std::string("[{\"role\":\"system\",\"content\":\"") + k_sys + "\"},{\"role\":\"user\",\"content\":\"" + k_u1 +
                                 "\"},{\"role\":\"assistant\",\"content\":\"" + k_a1 + "\"},{\"role\":\"user\",\"content\":\"" + k_u2 + "\"}]";
    std::string out, why;
    if (!qml_jinja_render(p, messages, "", false, &out, &why))
        return false;
    if (!bos.empty() && out.compare(0, bos.size(), bos) == 0)
        out.erase(0, bos.size());
    const std::string own = cs->system.head + k_sys + cs->system.tail + cs->user.head + k_u1 + cs->user.tail + cs->assistant.head + k_a1 +
                            cs->assistant.tail + cs->user.head + k_u2 + cs->user.tail;
    return out != own;
}

void jinja_attach(qml_tokenizer * t, const char * tmpl, int32_t bos_id, int32_t eos_id, int add_bos)
{
    if (!tmpl || !*tmpl)
        return;
    t->tmpl = tmpl;
    const int32_t n = QML_CAST(int32_t, t->text.size());
    const std::string bos = bos_id >= 0 && bos_id < n ? t->text[QML_CAST(size_t, bos_id)] : "";
    const std::string eos = eos_id >= 0 && eos_id < n ? t->text[QML_CAST(size_t, eos_id)] : "";
    auto drop_bos = [&](qml_jinja_pieces_t * p) {
        for (std::string * s : { &p->start, &p->no_sys_start })
            if (add_bos && !bos.empty() && s->compare(0, bos.size(), bos) == 0)
                s->erase(0, bos.size());
        if (p->no_sys_start.empty())
            p->no_sys_start = p->start;
    };
    // the vocabulary's chat format (src/model/chat): a derived one takes its pieces from the template
    const qml_chat_spec_t * cs = spec_of(t);
    if (!cs)
        return;
    if (!derived(cs) && cs->style == "pieces" && cs->system_text == "plain" && !cs->system_opens_user && turns_differ(cs, tmpl, bos, eos))
    {
        qml_log(QML_LOG_INFO, "tokenizer", "chat turns: the model's template (it differs from the built-in %s format)", cs->id.c_str());
        t->tmpl_turns = 1;
        cs = spec_of(t);
        if (!cs)
            return;
    }
    const bool own = derived(cs);
    if (own)
    {
        auto p = std::make_unique<qml_jinja_pieces_t>();
        std::string why;
        if (!qml_jinja_derive(tmpl, bos, eos, p.get(), &why, base_kwargs(tmpl, -1)))
        {
            qml_log(QML_LOG_WARN, "tokenizer", "chat template not usable as turns: %s", why.c_str());
            return;
        }
        drop_bos(p.get());
        t->jinja = std::move(p);
        // reasoning_effort: what each level writes; a level the template refuses keeps the default pieces
        static const char * const k_level[4] = { "", "low", "medium", "high" };
        for (int v = 1; strstr(tmpl, "reasoning_effort") && v < 4; v++)
        {
            std::string kw = base_kwargs(tmpl, strstr(tmpl, "enable_thinking") ? 1 : -1);
            kw = (kw.empty() ? std::string("{") : kw.substr(0, kw.size() - 1) + ",") + "\"reasoning_effort\":\"" + k_level[v] + "\"}";
            auto q = std::make_unique<qml_jinja_pieces_t>();
            if (!qml_jinja_derive(tmpl, bos, eos, q.get(), &why, kw))
            {
                qml_log(QML_LOG_INFO, "tokenizer", "reasoning_effort %s: the template's default is used: %s", k_level[v], why.c_str());
                continue;
            }
            drop_bos(q.get());
            t->jinja_effort[v] = std::move(q);
        }
    }
    if (cs->tools_probe && strstr(tmpl, "tools"))
        chatml_tools_check(t, cs, tmpl, bos, eos);
    // the tool call syntax from the template's own renders: the server reads calls of a
    // syntax its fixed parsers do not know with it
    if (strstr(tmpl, "tool_call"))
    {
        auto p = std::make_shared<qml_jinja_pieces_t>();
        p->tmpl = tmpl;
        p->bos = bos;
        p->eos = eos;
        p->kwargs = base_kwargs(tmpl, -1);
        // messages that name their recipient (Muse Glimmer): the server reads the calls in the messages' texts
        // (qml_chat_answer_split), so the heads and ends between an assistant's messages are taken out of the renders
        const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(cs, tmpl);
        const bool rcpt = rr && qml_chat_by_recipient(rr->open.c_str());
        std::string refused;
        const bool found = qml_call_syntax_find([p, rcpt, &refused](const std::string & messages, const std::string & tools, std::string * out) {
            std::string why;
            const bool ok = qml_jinja_render(*p, messages, tools, false, out, &why);
            if (!ok && refused.empty())
                refused = why.substr(0, why.find('\n'));
            static const std::string head = "<|start|>assistant to=", msg = "<|message|>", eom = "<|eom|>";
            for (size_t b = 0; ok && rcpt && (b = out->find(head, b)) != std::string::npos;)
            {
                const size_t e = out->find(msg, b);
                if (e == std::string::npos)
                    break;
                out->erase(b, e + msg.size() - b);
                if (b >= eom.size() && out->compare(b - eom.size(), eom.size(), eom) == 0)
                    out->erase(b -= eom.size(), eom.size());
            }
            return ok;
        }, &t->call_syntax);
        if (!found && !refused.empty())
            t->call_syntax.why += ": " + refused;
        qml_log(QML_LOG_INFO, "tokenizer", "tool call syntax from the template: %s%s", qml_call_syntax_json(t->call_syntax).c_str(),
                found ? "" : " (not used)");
    }
    // enable_thinking: what each setting writes (own templates: their pieces; a built-in format that takes it from the
    // template: the text after its generation prompt); kept only when both settings are understood
    if (!strstr(tmpl, "enable_thinking") || (!own && !cs->think_from_template) || (own && !t->jinja))
        return;
    for (int v = 0; v < 2; v++)
    {
        const std::string kw = base_kwargs(tmpl, v);
        std::string gen;
        if (own)
        {
            auto p = std::make_unique<qml_jinja_pieces_t>();
            std::string why;
            if (!qml_jinja_derive(tmpl, bos, eos, p.get(), &why, kw))
            {
                qml_log(QML_LOG_WARN, "tokenizer", "enable_thinking %s: template not usable as turns: %s", v ? "true" : "false", why.c_str());
                return;
            }
            drop_bos(p.get());
            gen = p->gen;
            t->jinja_think[v] = std::move(p);
        }
        else
        {
            const std::string & head = cs->generation;
            if (!qml_jinja_gen(tmpl, bos, eos, kw, &gen) || gen.compare(0, head.size(), head) != 0)
                return;
            t->think_prefill[v] = gen.substr(head.size());
        }
        t->think_open[v] = reasoning_open(t, cs, gen);
    }
    t->think_vars = 1;
}

//------------------------------------------------------------
//Func : qml_tokenizer_think_scope
//  in: think — enable_thinking of the turns built next on this thread: 0 false, 1 true, -1 the template's own default
// out: the previous setting (to restore)
//------------------------------------------------------------
thread_local int t_think = -1;

//------------------------------------------------------------
//Var : t_effort — reasoning effort of the system turns built on this thread (qml_tokenizer_effort_scope)
//------------------------------------------------------------
thread_local int t_effort = 0;

//------------------------------------------------------------
//Func : effort_line
//  in: none
// out: the harmony system message's reasoning line for this thread's effort ("\nReasoning: medium\n\n" by default)
//------------------------------------------------------------
std::string effort_line()
{
    static const char * const k_word[4] = { "medium", "low", "medium", "high" };
    return std::string("\nReasoning: ") + k_word[t_effort >= 0 && t_effort <= 3 ? t_effort : 0] + "\n\n";
}

//------------------------------------------------------------
//Var : k_ergo_system — the Ergo template's default_system_prompt: the system text of the tools component ergo_json when the
//request has none (the template writes a system turn with it before the first message)
//------------------------------------------------------------
const char * const k_ergo_system = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present "
                                   "yourself as a real human being; act as a helpful assistant.";

//------------------------------------------------------------
//Func : jp
//  in: t — tokenizer with turn pieces
// out: the pieces of this thread's enable_thinking and reasoning_effort settings (the default pieces without one)
//------------------------------------------------------------
const qml_jinja_pieces_t & jp(const qml_tokenizer * t)
{
    if (t_think != 0 && t_effort > 0 && t_effort < 4 && t->jinja_effort[t_effort])
        return *t->jinja_effort[t_effort];
    return t_think >= 0 && t_think < 2 && t->jinja_think[t_think] ? *t->jinja_think[t_think] : *t->jinja;
}

//------------------------------------------------------------
//Func : tmpl_tools_of
//  in: t — tokenizer; cs — its chat format
// out: true when tools, calls and results go through the template (a format whose tools are the template's, or a
//      built-in one whose tool rendering differs from the model's template)
//------------------------------------------------------------
bool tmpl_tools_of(const qml_tokenizer * t, const qml_chat_spec_t * cs)
{
    return cs->tools == "template" || (t->tmpl_tools && t->tmpl_r[2]);
}

//------------------------------------------------------------
//Func : tp
//  in: t — tokenizer (tmpl_tools_of true)
// out: the pieces tool renders use under this thread's enable_thinking setting
//------------------------------------------------------------
const qml_jinja_pieces_t & tp(const qml_tokenizer * t)
{
    if (t->jinja)
        return jp(t);
    return t_think >= 0 && t_think < 2 && t->tmpl_r[t_think] ? *t->tmpl_r[t_think] : *t->tmpl_r[2];
}

//------------------------------------------------------------
//Func : py_space
//  in: cp — code point
// out: true for Python str.isspace() code points (Jinja "trim" removes them)
//------------------------------------------------------------
bool py_space(uint32_t cp)
{
    if (cp >= 0x1C && cp <= 0x1F)
        return true;                    // isspace() but not White_Space
    return cp < 0xFFFFFF00u && (qml_uc_props(cp) & QML_UC_SPACE);
}

//------------------------------------------------------------
//Func : jinja_trim
//Jinja2 "trim" (Python str.strip()): leading and trailing whitespace removed
//  in: text — UTF-8 text
// out: trimmed copy
//------------------------------------------------------------
std::string jinja_trim(const char * text)
{
    std::vector<qml_cp_t> cps;
    size_t n = strlen(text);
    qml_utf8_decode(QML_PTR_CAST(const uint8_t *, text), n, cps);
    size_t b = 0, e = cps.size();
    while (b < e && py_space(cps[b].cp))
        b++;
    while (e > b && py_space(cps[e - 1].cp))
        e--;
    if (b == e)
        return std::string();
    size_t ob = cps[b].off, oe = cps[e - 1].off + cps[e - 1].len;
    return std::string(text + ob, oe - ob);
}

int32_t build_rows(const qml_tokenizer * t, const seg_t * segs, size_t ns, const char * eog_text, qml_turn_role_t role,
                   qml_tok_source_t source, int64_t turn_no, int32_t pos0, qml_token_rec_t * out, int32_t max_out,
                   qml_turn_meta_t * meta);

//------------------------------------------------------------
//Func : build_turn
//formats one turn as segments (markers trusted, prefix trusted, content with
//its own trust), tokenizes it and fills QTF rows and the provenance row.
//The turn texts come from the chat format spec (pieces: head and tail per role, the generation prompt, trimming),
//or from the harmony / derived turn styles.
//  in: t — tokenizer
//  in: cs — chat format
//  in: role — qml_turn_role_t
//  in: source — qml_tok_source_t of the content
//  in: prefix — engine text placed before the content inside the turn ("" = none)
//  in: text — content, NULL = generation prompt (header only)
//  in: turn_no, pos0 — numbering continued from the session's QTF
//  in: out (out), max_out — rows
//  in: meta (out) — provenance row (NULL = not written)
//  in: flags — QML_TURN_F_*
// out: row count, or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
int32_t build_turn(const qml_tokenizer * t, const qml_chat_spec_t * cs, qml_turn_role_t role, qml_tok_source_t source,
                   const std::string & prefix, const char * text, int64_t turn_no, int32_t pos0,
                   qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta, uint32_t flags = 0)
{
    std::string head, tail;
    bool prefix_done = false;
    const bool harmony = cs->style == "harmony", own = derived(cs);
    bool trim = false;
    if (own)
    {
        // the model's own template (qml_jinja.h): the start text goes before the system turn, a
        // system turn without text is what the template writes before the first user turn
        const qml_jinja_pieces_t & p = jp(t);
        if (role == QML_TURN_SYSTEM && p.sys_last)
        {
            head = prefix + p.start;                            // the system text goes into the last user turn (engine)
            text = nullptr;
        }
        else if (role == QML_TURN_SYSTEM)
        {
            head = prefix + (text && *text ? p.start + p.sys_head : p.no_sys_start);
            tail = text && *text ? p.sys_tail : "";
            if (!text || !*text)
                text = nullptr;
        }
        else if (role == QML_TURN_ASSISTANT)
        {
            head = text ? p.asst_head : p.gen;
            tail = p.asst_tail;
        }
        else if (role == QML_TURN_USER)
        {
            // no system role in the template: the first user turn goes on from the system text
            head = p.sys_opens_user && (flags & QML_TURN_F_OPEN_HEADER) ? std::string() : p.user_head;
            tail = p.user_tail;
        }
        else
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tool turns: not in the derived template pieces");
        prefix_done = true;
        trim = p.trim;
    }
    else if (harmony)
    {
        // gpt-oss: the system turn is the template's system message (prefix, built by
        // qml_context_system_turn) and the system text as the developer message; an assistant
        // turn is a final-channel message ending with "<|end|>" as the template writes history
        // (the model samples "<|return|>"; the engine keeps "<|end|>" in its place)
        if (role == QML_TURN_SYSTEM)
        {
            head = prefix;
            if (text && *text)
            {
                head += "<|start|>developer<|message|># Instructions\n\n";
                tail = "\n\n<|end|>";
            }
        }
        else if (role == QML_TURN_ASSISTANT)
        {
            head = text ? "<|start|>assistant<|channel|>final<|message|>" : "<|start|>assistant";
            tail = "<|end|>";
        }
        else
        {
            head = "<|start|>user<|message|>";
            tail = "<|end|>";
        }
        prefix_done = true;
    }
    else
    {
        // pieces of the spec; a format without a system role (Gemma) writes the system text at the start of the
        // first user turn, which is then built without its header (QML_TURN_F_OPEN_HEADER)
        const qml_chat_turn_t & r = role == QML_TURN_SYSTEM ? cs->system : role == QML_TURN_ASSISTANT ? cs->assistant
                                  : role == QML_TURN_TOOL && text ? cs->tool : cs->user;
        head = cs->system_opens_user && (flags & QML_TURN_F_OPEN_HEADER) ? std::string()
             : !text && role == QML_TURN_ASSISTANT ? cs->generation : r.head;
        tail = r.tail;
        trim = cs->trim == "all" || (cs->trim == "except_system" && role != QML_TURN_SYSTEM);
    }
    if (!prefix_done)
        head += prefix;
    std::string trimmed;
    if (trim && text)
    {
        trimmed = jinja_trim(text);     // the template's "| trim" (Llama 3 every content, Gemma all but the system text)
        text = trimmed.c_str();
    }
    bool trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    seg_t segs[3];
    size_t ns = 0;
    segs[ns++] = { head.data(), head.size(), true, false };
    if (text)
    {
        segs[ns++] = { text, strlen(text), trusted, true };
        segs[ns++] = { tail.data(), tail.size(), true, false };
    }
    std::string eog_text = cs->eog;
    if (own)
    {
        eog_text.clear();
        for (size_t i = 0; i < tail.size() && eog_text.empty(); i++)
            if (int32_t id = find_special(t, tail.data(), tail.size(), i); id >= 0)
                eog_text = t->text[QML_CAST(size_t, id)];           // the first special token of the tail ends the turn
    }
    // a derived template without a system role: the first user turn goes on from the system text; a turn whose first text
    // follows a row of text (Vicuna's "ASSISTANT:" after the user turn's "\n")
    const std::string & lead = head.empty() && text ? std::string(text) : head;
    t_spm_continue = (own && role == QML_TURN_USER && head.empty() && (flags & QML_TURN_F_OPEN_HEADER) && jp(t).sys_opens_user) ||
                     (t_after_text && !lead.empty() && find_special(t, lead.data(), lead.size(), 0) < 0);
    const int32_t n = build_rows(t, segs, ns, text && !eog_text.empty() ? eog_text.c_str() : nullptr, role, source, turn_no, pos0, out, max_out,
                                 meta);
    t_spm_continue = false;
    return n;
}

//------------------------------------------------------------
//Func : build_rows
//tokenizes the segments of a turn and fills its QTF rows and provenance row
//  in: t — tokenizer; segs, ns — segments; eog_text — end marker of the turn (NULL = open turn)
//  in: role, source, turn_no, pos0 — row fields; out (out), max_out; meta (out, NULL allowed)
// out: row count, or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
int32_t build_rows(const qml_tokenizer * t, const seg_t * segs, size_t ns, const char * eog_text, qml_turn_role_t role,
                   qml_tok_source_t source, int64_t turn_no, int32_t pos0, qml_token_rec_t * out, int32_t max_out,
                   qml_turn_meta_t * meta)
{
    std::vector<int32_t> ids;
    uint32_t content_control = 0;
    encode_segments(t, segs, ns, ids, &content_control);
    if (!ids.empty())
    {
        const uint8_t a = ids.back() >= 0 && QML_CAST(size_t, ids.back()) < t->attr.size() ? t->attr[QML_CAST(size_t, ids.back())] : 0;
        t_after_text = a != QML_TOKATTR_CONTROL && a != QML_TOKATTR_USER_DEFINED;
    }
    const qml_status_t vr = ids_in_vocab(t, ids);
    if (vr != QML_OK)
        return QML_CAST(int32_t, vr);
    int32_t eog = eog_text ? qml_token_find(t, eog_text) : -1;
    size_t last_eog = SIZE_MAX;
    for (size_t i = 0; i < ids.size(); i++)
        if (ids[i] == eog)
            last_eog = i;                            // the template's own end marker is the last one
    int32_t n = QML_CAST(int32_t, ids.size());
    for (int32_t i = 0; i < n && out && i < max_out; i++)
    {
        qml_token_rec_t & r = out[i];
        memset(&r, 0, sizeof r);
        r.pos = pos0 + i;
        r.token_id = ids[QML_CAST(size_t, i)];
        r.turn_no = turn_no;
        r.role = QML_CAST(uint8_t, role);
        uint8_t a = t->attr[QML_CAST(size_t, ids[QML_CAST(size_t, i)])];
        if (a == QML_TOKATTR_CONTROL || a == QML_TOKATTR_USER_DEFINED)
            r.flags |= QML_TOK_CONTROL;
        if (i == 0)
            r.flags |= QML_TOK_TURN_START;
        if (QML_CAST(size_t, i) == last_eog)
            r.flags |= QML_TOK_EOG;
        if (role == QML_TURN_SYSTEM)
            r.flags |= QML_TOK_SYSTEM_PFX;
    }
    if (meta)
    {
        memset(meta, 0, sizeof *meta);
        meta->pos0 = pos0;
        meta->n_tokens = QML_CAST(uint32_t, n);
        meta->turn_no = turn_no;
        meta->role = QML_CAST(uint8_t, role);
        meta->source = QML_CAST(uint8_t, source);
        meta->trust = QML_CAST(uint8_t, qml_tok_source_trust(source));
        meta->n_control = QML_CAST(uint8_t, std::min<uint32_t>(content_control, 255));
    }
    return n > max_out ? QML_ERR_SHORT_BUFFER : n;
}

//------------------------------------------------------------
//Func : chat_or_error
//  in: t — tokenizer
//  in: cs (out) — its chat format
// out: QML_OK, QML_ERR_UNSUPPORTED (no chat format for the vocabulary), the chat specs' error
//------------------------------------------------------------
qml_status_t chat_or_error(const qml_tokenizer * t, const qml_chat_spec_t ** cs)
{
    const qml_status_t ss = qml_chat_spec_status();
    if (ss != QML_OK)
        return ss;
    *cs = chat_of(t);
    if (!*cs)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "no built-in chat template for this vocabulary");
    return QML_OK;
}
//------------------------------------------------------------
//Func : iso_day
//day number as the gpt-oss template writes it: strftime "%Y-%m-%d"
//  in: day — days since 1970-01-01
//  in: buf (out), size — destination (>= 11)
// out: none
//------------------------------------------------------------
void iso_day(int32_t day, char * buf, size_t size)
{
    time_t ts = QML_CAST(time_t, day) * 86400;
    struct tm tmv;
    gmtime_r(&ts, &tmv);
    strftime(buf, size, "%Y-%m-%d", &tmv);
}
} // namespace

//------------------------------------------------------------
//Func : qml_context_new_turn
//formats one turn with the model's chat template and tokenizes it into QTF
//rows: template markers as ENGINE (trusted), the content with its own source
//  in: t — tokenizer
//  in: role — qml_turn_role_t
//  in: source — qml_tok_source_t of the content
//  in: text — content
//  in: turn_no, pos0 — numbering continued from the session's QTF
//  in: out (out), max_out — rows with role / flags / EOG marks set
//  in: meta (out) — provenance row of the turn
// out: row count, or a negative qml_status_t (QML_ERR_SHORT_BUFFER)
//------------------------------------------------------------
extern "C" int32_t qml_context_new_turn(const qml_tokenizer_t * t, qml_turn_role_t role, qml_tok_source_t source,
                                        const char * text, int64_t turn_no, int32_t pos0,
                                        qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    return build_turn(t, cs, role, source, "", text, turn_no, pos0, out, max_out, meta);
}

//------------------------------------------------------------
//Func : qml_context_new_turn_ex
//qml_context_new_turn with flags
//  in: as qml_context_new_turn; flags — QML_TURN_F_*
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_context_new_turn_ex(const qml_tokenizer_t * t, qml_turn_role_t role, qml_tok_source_t source,
                                           const char * text, int64_t turn_no, int32_t pos0, uint32_t flags,
                                           qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    return build_turn(t, cs, role, source, "", text, turn_no, pos0, out, max_out, meta, flags);
}

//------------------------------------------------------------
//Func : qml_template_system_open
//  in: t — tokenizer
// out: 1 when the template has no system turn of its own (Gemma, a derived template without a system role):
//      a system turn leaves the first user turn's header open and that turn is built with QML_TURN_F_OPEN_HEADER;
//      1 for a derived template that writes text before the first user turn without a system
//      message (the system turn then carries that text; the flag is ignored there)
//------------------------------------------------------------
extern "C" int qml_template_system_open(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    return cs && (cs->system_opens_user || (derived(cs) && (jp(t).sys_opens_user || !jp(t).no_sys_start.empty()))) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_template_system_always
//  in: t — tokenizer
// out: 1 when the chat format writes a system turn without a system text (DeepSeek-V4.1 with thinking: its reasoning-effort
//      line; Ergo, tools component ergo_json: the template's default system text; qml_context_system_turn decides, 0 rows
//      when it writes none)
//------------------------------------------------------------
extern "C" int qml_template_system_always(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    return cs && (cs->system_text == "deepseek41" || cs->tools == "ergo_json") ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_chat_day
//calendar day of a time in a fixed UTC offset
//  in: unix_s — seconds since 1970-01-01 UTC
//  in: tz_offset_min — minutes east of UTC
// out: days since 1970-01-01 in that offset
//------------------------------------------------------------
extern "C" int32_t qml_chat_day(int64_t unix_s, int16_t tz_offset_min)
{
    int64_t s = unix_s + QML_CAST(int64_t, tz_offset_min) * 60;
    return QML_CAST(int32_t, s >= 0 ? s / 86400 : (s - 86399) / 86400);
}

//------------------------------------------------------------
//Func : qml_chat_date_format
//day number as the Llama 3.1+ template writes it: "%d %b %Y" in the C locale
//  in: day — days since 1970-01-01
//  in: buf (out), size — destination (>= 12)
// out: characters written (excluding NUL), or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
extern "C" int32_t qml_chat_date_format(int32_t day, char * buf, size_t size)
{
    // civil date from days (H. Hinnant's algorithm)
    int64_t z = QML_CAST(int64_t, day) + 719468;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    int64_t doe = z - era * 146097;
    int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y = yoe + era * 400;
    int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    int64_t mp = (5 * doy + 2) / 153;
    int64_t d = doy - (153 * mp + 2) / 5 + 1;
    int64_t m = mp < 10 ? mp + 3 : mp - 9;
    y += m <= 2;
    static const char * const mon[12] = { "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec" };
    int n = snprintf(buf, size, "%02d %s %04d", QML_CAST(int, d), mon[m - 1], QML_CAST(int, y));
    return (n < 0 || QML_CAST(size_t, n) >= size) ? QML_ERR_SHORT_BUFFER : n;
}

//------------------------------------------------------------
//Func : qml_chat_date_init
//date state of a new session: the creation day is fixed for the session
//  in: d (out) — state
//  in: now_unix_s — creation time
//  in: tz_offset_min — minutes east of UTC (tenant setting)
//  in: enabled — 1 = the model's template carries a date (qml_chat_template_has_date)
// out: none
//------------------------------------------------------------
extern "C" void qml_chat_date_init(qml_chat_date_t * d, int64_t now_unix_s, int16_t tz_offset_min, int enabled)
{
    memset(d, 0, sizeof *d);
    d->fixed_day = qml_chat_day(now_unix_s, tz_offset_min);
    d->last_day = d->fixed_day;
    d->tz_offset_min = tz_offset_min;
    d->enabled = QML_CAST(uint8_t, enabled ? 1 : 0);
}

//------------------------------------------------------------
//Func : qml_chat_template_has_date
//  in: tmpl — chat template text (GGUF tokenizer.chat_template), NULL allowed
// out: 1 when the template writes "Today Date" (Llama 3.1 / 3.2 / 3.3) or "Current date:" (gpt-oss), else 0
//------------------------------------------------------------
extern "C" int qml_chat_template_has_date(const char * tmpl)
{
    return tmpl && (strstr(tmpl, "Today Date") || strstr(tmpl, "Current date:")) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_context_system_turn
//the session's system turn. For the Llama 3 template with dates enabled the
//content is preceded by "Cutting Knowledge Date: December 2023\nToday Date:
//<fixed day>\n\n" exactly as the template writes it; the date is the
//session's creation day and the turn is never re-tokenized (policy A).
//With the Llama 3 template and dates enabled the turn exists even when
//text is "" (the template always emits it).
//  in: t — tokenizer
//  in: source — qml_tok_source_t of the system text (OPERATOR / ENGINE / USER)
//  in: text — system text ("" allowed)
//  in: d — date state (NULL = no date lines)
//  in: turn_no, pos0 — numbering (normally 0, after BOS)
//  in: out (out), max_out — rows
//  in: meta (out) — provenance row
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_context_system_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const char * text,
                                           const qml_chat_date_t * d, int64_t turn_no, int32_t pos0,
                                           qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const qml_chat_spec_t * cs = nullptr;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    if (!cs)
        return QML_ERR_INVALID_ARG;
    std::string prefix;
    if (cs->tools == "ergo_json" && (!text || !*text))
        text = k_ergo_system;                        // Ergo: the template's default system text when the request has none
    if ((cs->system_opens_user || (derived(cs) && jp(t).sys_opens_user)) && (!text || !*text))
        return 0;                                    // no system text: the first user turn has its header
    if (cs->system_text == "harmony")
    {
        // the gpt-oss template's system message, always written (reasoning: the request's effort, medium by default)
        prefix = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n";
        if (d && d->enabled)
        {
            char day[16];
            iso_day(d->fixed_day, day, sizeof day);
            prefix += std::string("Current date: ") + day + "\n";
        }
        prefix += effort_line() + "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";
    }
    if (cs->system_text == "deepseek41")
    {
        // DeepSeek-V4.1 (its chat template): with thinking (the template's default) the reasoning-effort line opens the system
        // turn, written even without a system text (effort_map: low 50, medium / high / default 75); without thinking no line,
        // and no system turn without a text
        const bool thinking = t_think != 0;
        if (!thinking && (!text || !*text))
            return 0;
        if (thinking)
            prefix = std::string("Reasoning Effort: ") + (t_effort == 1 ? "50" : "75") + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }
    if (cs->system_text == "llama3_dates" && d && d->enabled)
    {
        char day[16];
        qml_chat_date_format(d->fixed_day, day, sizeof day);
        prefix = std::string("Cutting Knowledge Date: December 2023\nToday Date: ") + day + "\n\n";
    }
    return build_turn(t, cs, QML_TURN_SYSTEM, source, prefix, text ? text : "", turn_no, pos0, out, max_out, meta);
}

//------------------------------------------------------------
//Func : qml_context_date_turn
//policy C: on the first request after the calendar day changed, a system
//turn "Today Date: <day>" is appended (the system turn itself is never
//changed, so the token log stays append-only). No-op on the same day or
//when dates are disabled.
//  in: t — tokenizer
//  in: d — date state (last_day updated when a turn is produced)
//  in: now_unix_s — request time
//  in: turn_no, pos0 — numbering continued from the session's QTF
//  in: out (out), max_out — rows
//  in: meta (out) — provenance row (source ENGINE)
// out: row count (0 = no notice needed), or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_context_date_turn(const qml_tokenizer_t * t, qml_chat_date_t * d, int64_t now_unix_s,
                                         int64_t turn_no, int32_t pos0, qml_token_rec_t * out, int32_t max_out,
                                         qml_turn_meta_t * meta)
{
    if (!d || !d->enabled)
        return 0;
    int32_t today = qml_chat_day(now_unix_s, d->tz_offset_min);
    if (today == d->last_day)
        return 0;
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    if (cs->date_turn == "none")
        return 0;                                    // e.g. a derived template has no system turn after the start
    char day[16];
    const bool iso = cs->date_turn == "harmony";
    if (iso)
        iso_day(today, day, sizeof day);
    else
        qml_chat_date_format(today, day, sizeof day);
    std::string text = std::string(iso ? "Current date: " : "Today Date: ") + day;
    int32_t n = build_turn(t, cs, QML_TURN_SYSTEM, QML_SRC_ENGINE, "", text.c_str(), turn_no, pos0, out, max_out, meta);
    if (n > 0)
        d->last_day = today;
    return n;
}

// ---- tools (function calling): rendered as each model's chat template writes them ----------------
namespace
{
//------------------------------------------------------------
//Func : py_str
//string as Python json.dumps(ensure_ascii=False) writes it (Jinja tojson of the HF templates)
//  in: s — text; o (out) — appended
// out: none
//------------------------------------------------------------
void py_str(const std::string & s, std::string & o)
{
    o += '"';
    for (const char c_raw : s)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        switch (c)
        {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        default:
            if (c < 0x20)
            {
                char b[8];
                snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            }
            else
                o += QML_CAST(char, c);
        }
    }
    o += '"';
}

//------------------------------------------------------------
//Func : py_json
//value as Python json.dumps writes it: separators ", " / ": ", or indent with ",\n", or compact "," / ":"
//  in: v — value; indent — spaces per level (0 = one line); level — depth; o (out) — appended
//  in: compact — separators (",", ":") on one line (indent 0)
// out: none
//------------------------------------------------------------
void py_json(const qml_json_t & v, int indent, int level, std::string & o, bool compact = false)
{
    const std::string nl = indent ? "\n" + std::string(QML_CAST(size_t, indent * (level + 1)), ' ') : "";
    const std::string end = indent ? "\n" + std::string(QML_CAST(size_t, indent * level), ' ') : "";
    switch (v.kind)
    {
    case qml_json_t::NUL: o += "null"; return;
    case qml_json_t::BOOL: o += v.b ? "true" : "false"; return;
    case qml_json_t::NUM:
    {
        char b[40];
        if (QML_FLOAT_EQ(v.num, QML_CAST(double, QML_CAST(long long, v.num))) && v.num > -1e15 && v.num < 1e15)
            snprintf(b, sizeof b, "%lld", QML_CAST(long long, v.num));
        else
            for (int p = 15; p <= 17; p++)
            {
                snprintf(b, sizeof b, "%.*g", p, v.num);
                if (QML_FLOAT_EQ(strtod(b, nullptr), v.num))
                    break;
            }
        o += b;
        return;
    }
    case qml_json_t::STR: py_str(v.str, o); return;
    case qml_json_t::ARR:
        if (v.arr.empty())
        {
            o += "[]";
            return;
        }
        o += "[";
        for (size_t i = 0; i < v.arr.size(); i++)
        {
            o += i ? (indent || compact ? "," : ", ") : "";
            o += nl;
            py_json(v.arr[i], indent, level + 1, o, compact);
        }
        o += end + "]";
        return;
    case qml_json_t::OBJ:
    default:
        if (v.obj.empty())
        {
            o += "{}";
            return;
        }
        o += "{";
        for (size_t i = 0; i < v.obj.size(); i++)
        {
            o += i ? (indent || compact ? "," : ", ") : "";
            o += nl;
            py_str(v.obj[i].first, o);
            o += compact ? ":" : ": ";
            py_json(v.obj[i].second, indent, level + 1, o, compact);
        }
        o += end + "}";
    }
}

//------------------------------------------------------------
//Func : ts_type
//TypeScript-like type of a JSON Schema as the gpt-oss template renders it (render_typescript_type)
//  in: p — parameter schema
// out: type text
//------------------------------------------------------------
std::string ts_type(const qml_json_t & p)
{
    const qml_json_t * t = p.get("type");
    const std::string ty = t && t->kind == qml_json_t::STR ? t->str : "";
    const qml_json_t * nul = p.get("nullable");
    const bool nullable = nul && nul->kind == qml_json_t::BOOL && nul->b;
    if (ty == "array")
    {
        const qml_json_t * it = p.get("items");
        std::string r = "any[]";
        if (it && it->kind == qml_json_t::OBJ && !it->obj.empty())
        {
            const qml_json_t * itt = it->get("type");
            const std::string is = itt && itt->kind == qml_json_t::STR ? itt->str : "";
            if (is == "string" || is == "boolean")
                r = is + "[]";
            else if (is == "number" || is == "integer")
                r = "number[]";
            else
            {
                const std::string in = ts_type(*it);
                r = in == "object | object" || in.size() > 50 ? "any[]" : in + "[]";
            }
        }
        return nullable ? r + " | null" : r;
    }
    if (t && t->kind == qml_json_t::ARR && !t->arr.empty())
    {
        std::string r;
        for (size_t i = 0; i < t->arr.size(); i++)
            r += (i ? " | " : "") + (t->arr[i].kind == qml_json_t::STR ? t->arr[i].str : std::string("any"));
        return r;
    }
    if (const qml_json_t * one = p.get("oneOf"))
        if (one->kind == qml_json_t::ARR && !one->arr.empty())
        {
            bool objects = false;
            for (const auto & v : one->arr)
                if (const qml_json_t * vt = v.get("type"))
                    objects = objects || (vt->kind == qml_json_t::STR && vt->str == "object");
            if (objects && one->arr.size() > 1)
                return "any";
            std::string r;
            for (size_t i = 0; i < one->arr.size(); i++)
            {
                r += ts_type(one->arr[i]);
                if (const qml_json_t * d = one->arr[i].get("description"))
                    if (d->kind == qml_json_t::STR)
                        r += "// " + d->str;
                if (i + 1 < one->arr.size())
                    r += " | ";
            }
            return r;
        }
    if (ty == "string")
    {
        if (const qml_json_t * en = p.get("enum"))
            if (en->kind == qml_json_t::ARR && !en->arr.empty())
            {
                std::string r = "\"";
                for (size_t i = 0; i < en->arr.size(); i++)
                    r += (i ? "\" | \"" : "") + (en->arr[i].kind == qml_json_t::STR ? en->arr[i].str : std::string());
                return r + "\"";
            }
        return nullable ? "string | null" : "string";
    }
    if (ty == "number" || ty == "integer")
        return "number";
    if (ty == "boolean")
        return "boolean";
    if (ty == "object")
    {
        const qml_json_t * props = p.get("properties");
        if (!props || props->kind != qml_json_t::OBJ || props->obj.empty())
            return "object";
        const qml_json_t * req = p.get("required");
        std::string r = "{\n";
        for (size_t i = 0; i < props->obj.size(); i++)
        {
            bool required = false;
            if (req && req->kind == qml_json_t::ARR)
                for (const auto & x : req->arr)
                    required = required || (x.kind == qml_json_t::STR && x.str == props->obj[i].first);
            r += props->obj[i].first + (required ? "" : "?") + ": " + ts_type(props->obj[i].second);
            if (i + 1 < props->obj.size())
                r += ", ";
        }
        return r + "}";
    }
    return "any";
}

//------------------------------------------------------------
//Func : harmony_namespace
//"## functions ... } // namespace functions" of the gpt-oss developer message
//  in: tools — OpenAI tools array
// out: text
//------------------------------------------------------------
std::string harmony_namespace(const qml_json_t & tools)
{
    std::string o = "## functions\n\nnamespace functions {\n\n";
    for (const auto & tool : tools.arr)
    {
        const qml_json_t * f = tool.get("function");
        if (!f)
            continue;
        const qml_json_t * nm = f->get("name"), * ds = f->get("description"), * pa = f->get("parameters");
        o += "// " + (ds && ds->kind == qml_json_t::STR ? ds->str : std::string()) + "\n";
        o += "type " + (nm && nm->kind == qml_json_t::STR ? nm->str : std::string()) + " = ";
        const qml_json_t * props = pa ? pa->get("properties") : nullptr;
        if (props && props->kind == qml_json_t::OBJ && !props->obj.empty())
        {
            const qml_json_t * req = pa->get("required");
            o += "(_: {\n";
            for (const auto & kv : props->obj)
            {
                if (const qml_json_t * d = kv.second.get("description"))
                    if (d->kind == qml_json_t::STR)
                        o += "// " + d->str + "\n";
                bool required = false;
                if (req && req->kind == qml_json_t::ARR)
                    for (const auto & x : req->arr)
                        required = required || (x.kind == qml_json_t::STR && x.str == kv.first);
                o += kv.first + (required ? "" : "?") + ": " + ts_type(kv.second);
                if (const qml_json_t * dv = kv.second.get("default"))
                {
                    std::string d;
                    py_json(*dv, 0, 0, d);
                    o += kv.second.get("enum") || kv.second.get("oneOf")
                             ? (kv.second.get("enum") ? ", // default: " : "// default: ") + (dv->kind == qml_json_t::STR ? dv->str : d)
                             : ", // default: " + d;
                }
                o += ",\n";
            }
            o += "}) => any;\n\n";
        }
        else
            o += "() => any;\n\n";
    }
    return o + "} // namespace functions";
}

//------------------------------------------------------------
//Func : parse_tools
//  in: tools_json — OpenAI tools array text; v (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t parse_tools(const char * tools_json, qml_json_t & v)
{
    std::string err;
    if (!tools_json || !qml_json_parse(tools_json, strlen(tools_json), &v, &err) || v.kind != qml_json_t::ARR || v.arr.empty())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tools: a non-empty JSON array %s", err.c_str());
    return QML_OK;
}

//------------------------------------------------------------
//Func : definitions_of
//the Ergo template's tool definitions (tools component ergo_json, its macro tool_definitions): per tool
//{"type":"function","function":{"name","description","parameters"}}, the description "" when it has none (Jinja "or ''"),
//the parameters in the client's key order with "type":"object" first when they have no type and "properties":{} (after
//the type) when they have none; no parameters are {}
//  in: tools — OpenAI tools array; out (out) — the definitions array
// out: QML_OK, QML_ERR_INVALID_ARG (a tool without "function", parameters that are not an object)
//------------------------------------------------------------
qml_status_t definitions_of(const qml_json_t & tools, qml_json_t * out)
{
    auto make = [](qml_json_t::kind_t k) {
        qml_json_t v;
        v.kind = k;
        return v;
    };
    auto text = [&](const char * s) {
        qml_json_t v = make(qml_json_t::STR);
        v.str = s;
        return v;
    };
    // Python truth of a value (Jinja "x or ''")
    auto truthy = [](const qml_json_t * v) {
        if (!v)
            return false;
        switch (v->kind)
        {
        case qml_json_t::NUL: return false;
        case qml_json_t::BOOL: return v->b;
        case qml_json_t::NUM: return !QML_FLOAT_EQ(v->num, 0.0);
        case qml_json_t::STR: return !v->str.empty();
        case qml_json_t::ARR: return !v->arr.empty();
        case qml_json_t::OBJ:
        default: return !v->obj.empty();
        }
    };
    *out = make(qml_json_t::ARR);
    for (const qml_json_t & tool : tools.arr)
    {
        const qml_json_t * f = tool.get("function");
        if (!f || f->kind != qml_json_t::OBJ)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tools: an item without \"function\"");
        const qml_json_t * params = f->get("parameters");
        if (params && params->kind != qml_json_t::NUL && params->kind != qml_json_t::OBJ)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tools: parameters must be a JSON object");
        const bool typed = params && params->get("type"), has_props = params && params->get("properties");
        qml_json_t schema = make(qml_json_t::OBJ);
        if (!typed)
        {
            schema.obj.emplace_back("type", text("object"));
            if (!has_props)
                schema.obj.emplace_back("properties", make(qml_json_t::OBJ));
        }
        for (size_t k = 0; params && params->kind == qml_json_t::OBJ && k < params->obj.size(); k++)
        {
            schema.obj.push_back(params->obj[k]);
            if (params->obj[k].first == "type" && !has_props)
                schema.obj.emplace_back("properties", make(qml_json_t::OBJ));
        }
        const qml_json_t * name = f->get("name");
        const qml_json_t * desc = f->get("description");
        qml_json_t fn = make(qml_json_t::OBJ);
        fn.obj.emplace_back("name", name ? *name : text(""));
        fn.obj.emplace_back("description", truthy(desc) ? *desc : text(""));
        fn.obj.emplace_back("parameters", schema);
        qml_json_t def = make(qml_json_t::OBJ);
        def.obj.emplace_back("type", text("function"));
        def.obj.emplace_back("function", fn);
        out->arr.push_back(def);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : build_ergo_turn
//an Ergo assistant turn as its template writes it (calls component ergo_ctrl): the generation prompt "\nAssistant<ctrl0><ctrl1>",
//the reasoning, the rest of the assistant head ("<ctrl2>"), the content, then per call <ctrl3>{"name":NAME,"arguments":ARGS}<ctrl4>
//(compact JSON; arguments that are not JSON as they are, as the template writes a string; none: {}), then the tail "<ctrl100>"
//  in: t; cs — chat format; source — of content, reasoning, names and arguments; content, reasoning ("" allowed)
//  in: calls, n_calls (0 allowed); turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
int32_t build_ergo_turn(const qml_tokenizer * t, const qml_chat_spec_t * cs, qml_tok_source_t source, const std::string & content,
                        const std::string & reasoning, const qml_tool_call_t * calls, uint32_t n_calls, int64_t turn_no, int32_t pos0,
                        qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const std::string & gen = cs->generation, & head = cs->assistant.head;
    if (head.compare(0, gen.size(), gen) != 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "ergo_ctrl: the assistant head does not start with the generation prompt");
    const bool trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    std::vector<std::string> keep;                          // texts the segments point into
    keep.reserve(8 * n_calls + 8);
    std::vector<seg_t> segs;
    auto add = [&](const std::string & s, bool tr) {
        keep.push_back(s);
        segs.push_back({ keep.back().data(), keep.back().size(), tr, !tr });
    };
    add(gen, true);
    add(reasoning, trusted);
    add(head.substr(gen.size()), true);
    add(content, trusted);
    for (uint32_t i = 0; i < n_calls; i++)
    {
        const char * a = calls[i].arguments && *calls[i].arguments ? calls[i].arguments : "{}";
        std::string name, args;
        py_str(calls[i].name ? calls[i].name : "", name);
        qml_json_t v;
        if (qml_json_parse(a, strlen(a), &v, nullptr))
            py_json(v, 0, 0, args, true);
        else
            args = a;
        add("<ctrl3>{\"name\":", true);
        add(name, trusted);
        add(",\"arguments\":", true);
        add(args, trusted);
        add("}<ctrl4>", true);
    }
    add(cs->assistant.tail, true);
    return build_rows(t, segs.data(), segs.size(), cs->eog.c_str(), QML_TURN_ASSISTANT, source, turn_no, pos0, out, max_out, meta);
}

//------------------------------------------------------------
//Var : DeepSeek-V4.1 tool marks (its encoding/encoding.py: dsml_token "｜DSML｜", tag names with a leading space)
//------------------------------------------------------------
const char * const k_dsml_calls = "<｜DSML｜ calls>";
const char * const k_dsml_calls_end = "</｜DSML｜ calls>";
const char * const k_dsml_invoke = "<｜DSML｜ invoke name=\"";
const char * const k_dsml_invoke_end = "</｜DSML｜ invoke>";
const char * const k_dsml_param = "<｜DSML｜ parameter name=\"";
const char * const k_dsml_param_end = "</｜DSML｜ parameter>";

//------------------------------------------------------------
//Func : dsml_schemas
//the tool schemas of DeepSeek-V4.1's "## Tools" section (tools component dsml): per tool its "function" object as the client
//gave it (tools_from_openai_format), one json.dumps(ensure_ascii=False) line each
//  in: tools — OpenAI tools array; out (out) — the lines joined by "\n"
// out: QML_OK, QML_ERR_INVALID_ARG (a tool without "function")
//------------------------------------------------------------
qml_status_t dsml_schemas(const qml_json_t & tools, std::string * out)
{
    out->clear();
    for (size_t i = 0; i < tools.arr.size(); i++)
    {
        const qml_json_t * f = tools.arr[i].get("function");
        if (!f || f->kind != qml_json_t::OBJ)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tools: an item without \"function\"");
        if (i)
            *out += "\n";
        py_json(*f, 0, 0, *out);
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : dsml_tools_head / dsml_tools_tail
//DeepSeek-V4.1's TOOLS_TEMPLATE around the schemas (after the system text and "\n\n")
//------------------------------------------------------------
const char * const k_dsml_tools_head =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a "
    "\"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, "
    "objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE "
    "any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n";
const char * const k_dsml_tools_tail = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

//------------------------------------------------------------
//Func : build_dsml_turn
//a DeepSeek-V4.1 assistant turn with calls as its encoder writes it (calls component dsml; the request has tools, so the
//reasoning stays): "<｜Assistant｜>", with thinking "<think>" REASONING "</think>" (else "</think>"), the content, then
//"\n\n<｜DSML｜ calls>\n" and per call <｜DSML｜ invoke name="NAME">\n PARAMETERS \n</｜DSML｜ invoke> (calls joined by "\n"), a
//parameter <｜DSML｜ parameter name="KEY" string="true">TEXT</…> for a string, string="false" with its JSON for any other
//value (arguments that are no JSON object, also once more decoded from a JSON string: {"arguments": them}), then
//"\n</｜DSML｜ calls>" and the end of sentence
//  in: t; cs — chat format; source; content, reasoning ("" allowed); calls, n_calls; turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
int32_t build_dsml_turn(const qml_tokenizer * t, const qml_chat_spec_t * cs, qml_tok_source_t source, const std::string & content,
                        const std::string & reasoning, const qml_tool_call_t * calls, uint32_t n_calls, int64_t turn_no, int32_t pos0,
                        qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const bool trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    std::deque<std::string> keep;                           // texts the segments point into (stable addresses)
    std::vector<seg_t> segs;
    auto add = [&](const std::string & s, bool tr) {
        keep.push_back(s);
        segs.push_back({ keep.back().data(), keep.back().size(), tr, !tr });
    };
    add(cs->generation, true);
    if (t_think != 0)
    {
        add("<think>", true);
        add(reasoning, trusted);
    }
    add("</think>", true);
    add(content, trusted);
    if (n_calls)
        add(std::string("\n\n") + k_dsml_calls + "\n", true);
    for (uint32_t i = 0; i < n_calls; i++)
    {
        const std::string raw = calls[i].arguments ? calls[i].arguments : "";
        qml_json_t v;
        bool obj = qml_json_parse(raw.data(), raw.size(), &v, nullptr);
        if (obj && v.kind == qml_json_t::STR)
        {
            qml_json_t w;                                    // a JSON string that holds the object (double-encoded)
            obj = qml_json_parse(v.str.data(), v.str.size(), &w, nullptr);
            if (obj)
                v = w;
        }
        if (!obj || v.kind != qml_json_t::OBJ)
        {
            v = qml_json_t();
            v.kind = qml_json_t::OBJ;
            qml_json_t a;
            a.kind = qml_json_t::STR;
            a.str = raw;
            v.obj.emplace_back("arguments", a);
        }
        if (i)
            add("\n", true);
        add(k_dsml_invoke, true);
        add(calls[i].name ? calls[i].name : "", trusted);
        add("\">\n", true);
        for (size_t k = 0; k < v.obj.size(); k++)
        {
            const bool str = v.obj[k].second.kind == qml_json_t::STR;
            std::string val;
            if (str)
                val = v.obj[k].second.str;
            else
                py_json(v.obj[k].second, 0, 0, val);
            if (k)
                add("\n", true);
            add(k_dsml_param, true);
            add(v.obj[k].first, trusted);
            add(str ? "\" string=\"true\">" : "\" string=\"false\">", true);
            add(val, trusted);
            add(k_dsml_param_end, true);
        }
        add(std::string("\n") + k_dsml_invoke_end, true);
    }
    if (n_calls)
        add(std::string("\n") + k_dsml_calls_end, true);
    add(cs->assistant.tail, true);
    return build_rows(t, segs.data(), segs.size(), cs->eog.c_str(), QML_TURN_ASSISTANT, source, turn_no, pos0, out, max_out, meta);
}
} // namespace

//------------------------------------------------------------
//Func : qml_template_kind
//  in: t — tokenizer
// out: qml_template_kind_t of its built-in chat template
//------------------------------------------------------------
extern "C" int qml_template_kind(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    return cs ? cs->kind : QML_TMPL_NONE;
}

//------------------------------------------------------------
//Func : qml_tokenizer_chat
//  in: t — tokenizer
// out: chat format spec or NULL
//------------------------------------------------------------
extern "C" const qml_chat_spec_t * qml_tokenizer_chat(const qml_tokenizer_t * t)
{
    return chat_of(t);
}

//------------------------------------------------------------
//Func : qml_tokenizer_turn_marks
//  in: t — tokenizer; out (out) — role heads and tails of its chat format
// out: true when the format has user and assistant heads, or answers without a head between the user tail and their own
//------------------------------------------------------------
bool qml_tokenizer_turn_marks(const qml_tokenizer_t * t, qml_turn_marks_t * out)
{
    *out = qml_turn_marks_t();
    std::string gen;
    const qml_chat_spec_t * cs = chat_of(t);
    if (cs && cs->style == "pieces")
    {
        const qml_chat_turn_t * r[4] = { &cs->system, &cs->user, &cs->assistant, &cs->tool };
        for (int i = 0; i < 4; i++)
        {
            out->head[i] = r[i]->head;
            out->tail[i] = r[i]->tail;
        }
        gen = cs->generation;
    }
    else if (t->jinja && (!cs || cs->style == "derived"))
    {
        const qml_jinja_pieces_t & p = *t->jinja;
        if (p.has_system)
        {
            out->head[0] = p.sys_head;
            out->tail[0] = p.sys_tail;
        }
        out->head[1] = p.user_head;
        out->tail[1] = p.user_tail;
        out->head[2] = p.asst_head;
        out->tail[2] = p.asst_tail;
        out->head[3] = p.tool_head;
        out->tail[3] = p.tool_tail;
        gen = p.gen;
    }
    if (gen.size() < out->head[2].size() && out->head[2].compare(0, gen.size(), gen) == 0)
        out->gen = gen;
    return !out->head[1].empty() && (!out->head[2].empty() || (!out->tail[1].empty() && !out->tail[2].empty()));
}

//------------------------------------------------------------
//Func : qml_tokenizer_call_syntax
//  in: t — tokenizer
// out: the tool call syntax found from the template
//------------------------------------------------------------
extern "C" const qml_call_syntax_t * qml_tokenizer_call_syntax(const qml_tokenizer_t * t)
{
    return &t->call_syntax;
}

//------------------------------------------------------------
//Func : qml_template_gen_think
//  in: t — tokenizer
// out: 1 when the generation prompt (a derived template's, or a spec's pieces) ends with "<think>" or with the open
//      marker of the format's think rule (white space after it ignored; reasoning_open), else 0
//------------------------------------------------------------
extern "C" int qml_template_gen_think(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    if (derived(cs))
        return reasoning_open(t, cs, jp(t).gen) ? 1 : 0;
    return cs && cs->style == "pieces" && reasoning_open(t, cs, cs->generation) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_template_tool_cont
//  in: t — tokenizer
// out: the end-of-generation token after which tool results go on inside the same assistant turn (Gemma 4
//      "<|tool_response>"); -1 when the template closes the turn after calls
//------------------------------------------------------------
extern "C" int32_t qml_template_tool_cont(const qml_tokenizer_t * t)
{
    if (!derived(chat_of(t)) || jp(t).tool_cont.empty())
        return -1;
    auto it = t->by_text.find(jp(t).tool_cont);
    if (it == t->by_text.end())
        return -1;
    const uint8_t a = t->attr[QML_CAST(size_t, it->second)];
    return a == QML_TOKATTR_CONTROL || a == QML_TOKATTR_USER_DEFINED ? it->second : -1;   // Gemma 4: user-defined
}

//------------------------------------------------------------
//Func : qml_template_tool_opens_answer
//  in: t — tokenizer
// out: 1 when the rows of tool results (qml_context_tool_turn) already end with what comes before the answer
//      (the model's own template: its generation prompt after results, possibly none), so no assistant header follows
//------------------------------------------------------------
extern "C" int qml_template_tool_opens_answer(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    return cs && tmpl_tools_of(t, cs) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_template_tools
//  in: t — tokenizer
// out: 1 when the chat template has a tool format the tokenizer writes (built-in families, or a model template
//      that writes the tools it is given)
//------------------------------------------------------------
extern "C" int qml_template_tools(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    if (!cs || cs->tools == "none")
        return 0;
    return cs->tools != "template" || (derived(cs) && jp(t).tools) ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_tokenizer_text_scope
//  in: text — 1 a row of text before the next turn, 0 a special token or nothing
// out: the previous setting of this thread
//------------------------------------------------------------
extern "C" int qml_tokenizer_text_scope(int text)
{
    const int prev = t_after_text;
    t_after_text = text ? 1 : 0;
    return prev;
}

//------------------------------------------------------------
//Func : qml_template_system_last
//  in: t
// out: see qml_tokenizer.h
//------------------------------------------------------------
extern "C" const char * qml_template_system_last(const qml_tokenizer_t * t)
{
    const qml_chat_spec_t * cs = chat_of(t);
    return cs && derived(cs) && jp(t).sys_last ? jp(t).sys_sep.c_str() : nullptr;
}

//------------------------------------------------------------
//Func : qml_template_user_tail
//  in: t; out (out), max_out
// out: see qml_tokenizer.h
//------------------------------------------------------------
extern "C" int32_t qml_template_user_tail(const qml_tokenizer_t * t, int32_t * out, int32_t max_out)
{
    const qml_chat_spec_t * cs = chat_of(t);
    if (!cs)
        return 0;
    const std::string tail = derived(cs) ? jp(t).user_tail : cs->user.tail;
    for (size_t i = 0; i < tail.size(); i++)
        if (find_special(t, tail.data(), tail.size(), i) >= 0)
            return 0;
    if (tail.empty())
        return 0;
    // the tail follows the content's text: no "▁" in front of it
    const bool keep = t_spm_continue;
    t_spm_continue = true;
    seg_t seg = { tail.data(), tail.size(), true, false };
    std::vector<int32_t> ids;
    encode_segments(t, &seg, 1, ids, nullptr);
    t_spm_continue = keep;
    for (size_t i = 0; i < ids.size() && QML_CAST(int32_t, i) < max_out; i++)
        out[i] = ids[i];
    return QML_CAST(int32_t, ids.size()) > max_out ? QML_ERR_SHORT_BUFFER : QML_CAST(int32_t, ids.size());
}

//------------------------------------------------------------
//Func : qml_tokenizer_think_scope
//  in: think — 0 false, 1 true, -1 the template's own default
// out: the previous setting of this thread
//------------------------------------------------------------
extern "C" int qml_tokenizer_think_scope(int think)
{
    const int prev = t_think;
    t_think = think < 0 ? -1 : think ? 1 : 0;
    return prev;
}

//------------------------------------------------------------
//Func : qml_tokenizer_effort_scope
//  in: effort — 0 default, 1 low, 2 medium, 3 high
// out: the previous setting of this thread
//------------------------------------------------------------
extern "C" int qml_tokenizer_effort_scope(int effort)
{
    const int prev = t_effort;
    t_effort = effort >= 0 && effort <= 3 ? effort : 0;
    return prev;
}

//------------------------------------------------------------
//Func : qml_template_think_vars
//  in: t — tokenizer
// out: 1 when the template reads enable_thinking and both settings are understood
//------------------------------------------------------------
extern "C" int qml_template_think_vars(const qml_tokenizer_t * t)
{
    return t->think_vars;
}

//------------------------------------------------------------
//Func : qml_template_think_prefill
//  in: t — tokenizer; think — 0 / 1
// out: the text after the family's generation prompt under that setting (built-in families; "" for a model's own
//      template, whose pieces carry it)
//------------------------------------------------------------
extern "C" const char * qml_template_think_prefill(const qml_tokenizer_t * t, int think)
{
    return t->think_vars && (think == 0 || think == 1) ? t->think_prefill[think].c_str() : "";
}

//------------------------------------------------------------
//Func : qml_template_think_open
//  in: t — tokenizer; think — 0 / 1 (-1: the default pieces)
// out: 1 when the answer starts inside a think block under that setting
//------------------------------------------------------------
extern "C" int qml_template_think_open(const qml_tokenizer_t * t, int think)
{
    if (t->think_vars && (think == 0 || think == 1))
        return t->think_open[think];
    return qml_template_gen_think(t);
}

//------------------------------------------------------------
//Func : qml_template_think_off
//  in: t — tokenizer
// out: the rest of the empty reasoning block after the generation prompt (templates without enable_thinking). A format with
//      other markers: what its reasoning's close marker writes after the generation prompt (Muse Glimmer
//      " to=user<|message|>": the head of an answer without reasoning in its template; the empty "<think>" block made it
//      write "</toolassistant" and then reason all the same); "" when that marker holds no generation prompt (Mistral 5
//      [/THINK]: it cannot answer without reasoning)
//------------------------------------------------------------
extern "C" const char * qml_template_think_off(const qml_tokenizer_t * t)
{
    static const std::string full = "<think>\n\n</think>\n\n";
    const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(chat_of(t), t->tmpl.empty() ? nullptr : t->tmpl.c_str());
    if (rr && rr->style == "think" && rr->open != "<think>")
    {
        const std::string gen = derived(chat_of(t)) ? jp(t).gen : std::string();
        const size_t at = gen.empty() ? std::string::npos : rr->close.find(gen);
        return at == std::string::npos ? "" : rr->close.c_str() + at + gen.size();
    }
    if (!derived(chat_of(t)))
        return full.c_str();                                    // a built-in family's generation prompt opens no block
    const std::string & g = jp(t).gen;
    const size_t k = g.rfind("<think>");
    if (k == std::string::npos || g.find_first_not_of(" \t\r\n", k + 7) != std::string::npos)
        return full.c_str();
    const std::string open = g.substr(k);                      // "<think>" and the white space the prompt wrote
    if (full.compare(0, open.size(), open) == 0)
        return full.c_str() + open.size();
    return full.c_str() + 7;                                    // other white space: the block without its marker
}

//------------------------------------------------------------
//Func : has_special
//  in: t — tokenizer; s — text
// out: true when s contains the text of a special token (it would act as a marker in trusted text)
//------------------------------------------------------------
static bool has_special(const qml_tokenizer * t, const std::string & s)
{
    for (size_t i = 0; i < s.size(); i++)
        if (find_special(t, s.data(), s.size(), i) >= 0)
            return true;
    return false;
}

//------------------------------------------------------------
//Type : jinja_val_t — what a marker of a render stands for
//------------------------------------------------------------
struct jinja_val_t
{
    std::string text;
    bool        trusted = false;
};

//------------------------------------------------------------
//Func : marked_segs
//the segments of a render: the template's text trusted, each marker replaced by its value with the value's trust
//  in: r — render; vals — marker number -> value; keep (out) — texts the segments point into; segs (out)
// out: QML_OK, QML_ERR_INVALID_ARG (a marker without a value)
//------------------------------------------------------------
static qml_status_t marked_segs(const std::string & r, const std::map<int, jinja_val_t> & vals, std::deque<std::string> & keep,
                         std::vector<seg_t> & segs)
{
    static const std::string open = "\xEE\x80\x80" "QMLJ", close = "\xEE\x80\x81";
    size_t at = 0;
    while (at < r.size())
    {
        const size_t m = r.find(open, at);
        const size_t e = m == std::string::npos ? std::string::npos : r.find(close, m);
        const size_t stop = m == std::string::npos || e == std::string::npos ? r.size() : m;
        if (stop > at)
        {
            keep.push_back(r.substr(at, stop - at));
            segs.push_back({ keep.back().data(), keep.back().size(), true, false });
        }
        if (stop == r.size())
            break;
        const int num = atoi(r.c_str() + m + open.size());
        auto it = vals.find(num);
        if (it == vals.end())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "template render: marker %d without a value", num);
        keep.push_back(it->second.text);
        segs.push_back({ keep.back().data(), keep.back().size(), it->second.trusted, true });
        at = e + close.size();
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : jinja_msg
//  in: role; content — JSON text of the content ("" = none); extra — further members (",\"k\":v...")
// out: one message as JSON text
//------------------------------------------------------------
static std::string jinja_msg(const char * role, const std::string & content, const std::string & extra = "")
{
    return std::string("{\"role\":\"") + role + "\"" + (content.empty() ? "" : ",\"content\":" + content) + extra + "}";
}

//------------------------------------------------------------
//Func : jinja_str
//  in: s
// out: s as a JSON string
//------------------------------------------------------------
static std::string jinja_str(const std::string & s)
{
    std::string o;
    qml_json_escape(o, s.data(), s.size());
    return o;
}

//------------------------------------------------------------
//Func : mark_args
//tool call arguments with every string value replaced by a marker (the caller's values stay untrusted)
//  in: v (in/out) — arguments; next (in/out) — marker number; vals (out); others (out) — member names
// out: none
//------------------------------------------------------------
static void mark_args(qml_json_t & v, int & next, std::map<int, jinja_val_t> & vals, std::vector<std::string> & others)
{
    if (v.kind == qml_json_t::STR)
    {
        vals[next] = { v.str, false };
        v.str = qml_jinja_mark(next++);
    }
    else if (v.kind == qml_json_t::ARR)
        for (auto & x : v.arr)
            mark_args(x, next, vals, others);
    else if (v.kind == qml_json_t::OBJ)
        for (auto & m : v.obj)
        {
            others.push_back(m.first);
            mark_args(m.second, next, vals, others);
        }
}

//------------------------------------------------------------
//Func : jinja_calls
//an assistant message with tool calls for a render: names as given, arguments as objects with marked strings
//  in: t; content — JSON text of the content; calls, n; next (in/out); vals (out)
// out: the message JSON, "" when a name or member carries special-token text
//------------------------------------------------------------
static std::string jinja_calls(const qml_tokenizer * t, const std::string & content, const qml_tool_call_t * calls, uint32_t n, int & next,
                        std::map<int, jinja_val_t> & vals)
{
    std::string tc = "[";
    std::vector<std::string> others;
    for (uint32_t i = 0; i < n; i++)
    {
        const char * a = calls[i].arguments ? calls[i].arguments : "{}";
        qml_json_t v;
        if (!qml_json_parse(a, strlen(a), &v, nullptr) || v.kind != qml_json_t::OBJ)
        {
            v = qml_json_t();
            v.kind = qml_json_t::OBJ;
        }
        mark_args(v, next, vals, others);
        const std::string nm = calls[i].name ? calls[i].name : "";
        others.push_back(nm);
        tc += std::string(i ? "," : "") + "{\"type\":\"function\",\"id\":\"call_" + std::to_string(i) + "\",\"function\":{\"name\":" + jinja_str(nm) +
              ",\"arguments\":" + qml_json_dump(v) + "}}";
    }
    for (const std::string & o : others)
        if (has_special(t, o))
            return "";
    return jinja_msg("assistant", content.empty() ? "\"\"" : content, ",\"tool_calls\":" + tc + "]");
}

//------------------------------------------------------------
//Func : jinja_turn_eog
//  in: t; text — template text (a tail)
// out: the first special token in it ("" = none): the turn's end of generation
//------------------------------------------------------------
static std::string jinja_turn_eog(const qml_tokenizer * t, const std::string & text)
{
    for (size_t i = 0; i < text.size(); i++)
        if (int32_t id = find_special(t, text.data(), text.size(), i); id >= 0)
            return t->text[QML_CAST(size_t, id)];
    return "";
}

//------------------------------------------------------------
//Func : jinja_delta
//the text one render adds to another (the template is append-only there)
//  in: t; prev, full — messages JSON; tools — "" or JSON; gen_full — the generation prompt in full; out (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (the template refuses, or full does not start with prev)
//------------------------------------------------------------
static qml_status_t jinja_delta(const qml_tokenizer * t, const std::string & prev, const std::string & full, const std::string & tools, bool gen_full,
                         std::string * out)
{
    std::string a, b, why;
    if (!qml_jinja_render(tp(t), prev, tools, false, &a, &why) || !qml_jinja_render(tp(t), full, tools, gen_full, &b, &why))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "%s", why.c_str());
    if (b.compare(0, a.size(), a) != 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "template: the render does not continue the earlier one");
    *out = b.substr(a.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : jinja_system_tools
//the system turn of a new session with tools, as the model's own template writes it: the render of a system
//message and a user message with the tools, up to the user turn's head (descriptions untrusted)
//  in: as qml_context_system_turn_tools
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
static int32_t jinja_system_tools(const qml_tokenizer * t, qml_tok_source_t source, const char * text, const char * tools_json, int64_t turn_no,
                           int32_t pos0, qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const qml_jinja_pieces_t & p = tp(t);
    if (!p.tools)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: the model's chat template writes no tools");
    std::string marked;
    std::vector<std::string> descs, others;
    if (!qml_jinja_mark_tools(tools_json, 1000, &marked, &descs, &others))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tools: a JSON array");
    for (const std::string & o : others)
        if (has_special(t, o))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tools: a name, type or key carries special-token text");
    std::map<int, jinja_val_t> vals;
    for (size_t k = 0; k < descs.size(); k++)
        vals[1000 + QML_CAST(int, k)] = { descs[k], false };
    const std::string sys = text ? (p.trim ? jinja_trim(text) : std::string(text)) : "";
    vals[0] = { sys, qml_tok_source_trust(source) == QML_TRUST_TRUSTED };
    const std::string msgs = "[" + (sys.empty() ? std::string() : jinja_msg("system", jinja_str(qml_jinja_mark(0))) + ",") +
                             jinja_msg("user", jinja_str(qml_jinja_mark(1))) + "]";
    std::string r, why;
    if (!qml_jinja_render(p, msgs, marked, false, &r, &why))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "%s", why.c_str());
    // the BOS text the template writes stays only where the plain system turn keeps it (the start piece)
    if (!p.bos.empty() && p.start != p.bos && r.compare(0, p.bos.size(), p.bos) == 0)
        r.erase(0, p.bos.size());
    // the system part ends where the user turn's head starts
    const size_t u = r.find(qml_jinja_mark(1));
    size_t end = std::string::npos;
    for (const std::string * h : { &p.user_head, &p.first_user_head })
        if (u != std::string::npos && u >= h->size() && r.compare(u - h->size(), h->size(), *h) == 0)
        {
            end = u - h->size();
            break;
        }
    if (end == std::string::npos)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: no user turn head after the system part");
    std::deque<std::string> keep;
    std::vector<seg_t> segs;
    qml_status_t st = marked_segs(r.substr(0, end), vals, keep, segs);
    if (st != QML_OK)
        return st;
    const std::string eog = jinja_turn_eog(t, p.sys_tail);
    return build_rows(t, segs.data(), segs.size(), eog.empty() ? nullptr : eog.c_str(), QML_TURN_SYSTEM, source, turn_no, pos0, out, max_out,
                      meta);
}

//------------------------------------------------------------
//Func : qml_context_system_turn_tools
//the system turn of a new session with the tools of the request (qml_context_system_turn plus the
//tools as the template places them): Llama 3 "Environment: ipython" (the list goes in the first user
//turn, qml_chat_tools_user_prefix), ChatML the "# Tools" block after the system text, harmony the
//functions namespace in the developer message and the commentary line in the system message.
//The template text is trusted; tool names, descriptions and schemas are the request's text.
//  in: as qml_context_system_turn; tools_json — OpenAI tools array (NULL = qml_context_system_turn)
// out: row count, or a negative qml_status_t (QML_ERR_UNSUPPORTED: no tools in this template)
//------------------------------------------------------------
extern "C" int32_t qml_context_system_turn_tools(const qml_tokenizer_t * t, qml_tok_source_t source, const char * text,
                                                 const char * tools_json, const qml_chat_date_t * d, int64_t turn_no,
                                                 int32_t pos0, qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    if (!tools_json)
        return qml_context_system_turn(t, source, text, d, turn_no, pos0, out, max_out, meta);
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    if (tmpl_tools_of(t, cs))
        return jinja_system_tools(t, source, text, tools_json, turn_no, pos0, out, max_out, meta);
    qml_json_t tools;
    if ((st = parse_tools(tools_json, tools)) != QML_OK)
        return st;
    const bool user_trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    const std::string sys = text ? text : "";
    std::vector<std::string> keep;                          // texts the segments point into
    keep.reserve(4 * tools.arr.size() + 16);
    std::vector<seg_t> segs;
    auto add = [&](const std::string & s, bool trusted) {
        keep.push_back(s);
        segs.push_back({ keep.back().data(), keep.back().size(), trusted, !trusted });
    };
    if (cs->tools == "llama3_ipython")
    {
        std::string head = cs->system.head + "Environment: ipython\n";
        if (d && d->enabled)
        {
            char day[16];
            qml_chat_date_format(d->fixed_day, day, sizeof day);
            head += std::string("Cutting Knowledge Date: December 2023\nToday Date: ") + day + "\n\n";
        }
        add(head, true);
        add(jinja_trim(sys.c_str()), user_trusted);
        add(cs->system.tail, true);
        return build_rows(t, segs.data(), segs.size(), cs->eog.c_str(), QML_TURN_SYSTEM, source, turn_no, pos0, out, max_out, meta);
    }
    if (cs->tools == "qwen")
    {
        add(cs->system.head, true);
        if (!sys.empty())
        {
            add(sys, user_trusted);
            add("\n\n", true);
        }
        add("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>", true);
        for (const auto & tool : tools.arr)
        {
            std::string j;
            py_json(tool, 0, 0, j);
            add("\n", true);
            add(j, false);
        }
        add("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>", true);
        add(cs->system.tail, true);
        return build_rows(t, segs.data(), segs.size(), cs->eog.c_str(), QML_TURN_SYSTEM, source, turn_no, pos0, out, max_out, meta);
    }
    if (cs->tools == "dsml")
    {
        // DeepSeek-V4.1: "<｜System｜>", with thinking the reasoning-effort line (as qml_context_system_turn), the system text
        // ("" when the request has none: its encoder writes tools only in a system message), "\n\n", then the "## Tools"
        // section with one schema line per tool
        std::string schemas;
        if ((st = dsml_schemas(tools, &schemas)) != QML_OK)
            return st;
        add(cs->system.head, true);
        if (t_think != 0)
            add(std::string("Reasoning Effort: ") + (t_effort == 1 ? "50" : "75") + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n", true);
        add(sys, user_trusted);
        add(std::string("\n\n") + k_dsml_tools_head, true);
        add(schemas, false);
        add(k_dsml_tools_tail, true);
        add(cs->system.tail, true);
        return build_rows(t, segs.data(), segs.size(), cs->eog.c_str(), QML_TURN_SYSTEM, source, turn_no, pos0, out, max_out, meta);
    }
    if (cs->tools == "ergo_json")
    {
        // Ergo: the system text (the template's default when the request has none), then the tool definitions as the
        // template writes them at the end of the first system turn: a compact JSON array (ensure_ascii false)
        qml_json_t defs;
        if ((st = definitions_of(tools, &defs)) != QML_OK)
            return st;
        std::string j;
        py_json(defs, 0, 0, j, true);
        add(cs->system.head, true);
        if (sys.empty())
            add(k_ergo_system, true);
        else
            add(sys, user_trusted);
        add("\nThe tool definition is:\n\n```json\n", true);
        add(j, false);
        add("\n```", true);
        add(cs->system.tail, true);
        return build_rows(t, segs.data(), segs.size(), cs->eog.c_str(), QML_TURN_SYSTEM, source, turn_no, pos0, out, max_out, meta);
    }
    if (cs->tools == "harmony_ts")
    {
        std::string head = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n";
        if (d && d->enabled)
        {
            char day[16];
            iso_day(d->fixed_day, day, sizeof day);
            head += std::string("Current date: ") + day + "\n";
        }
        head += effort_line() + "# Valid channels: analysis, commentary, final. Channel must be included for every message.\n"
                "Calls to these tools must go to the commentary channel: 'functions'.<|end|><|start|>developer<|message|>";
        add(head, true);
        if (!sys.empty())
        {
            add("# Instructions\n\n", true);
            add(sys, user_trusted);
            add("\n\n", true);
        }
        add("# Tools\n\n", true);
        add(harmony_namespace(tools), false);
        add("<|end|>", true);
        return build_rows(t, segs.data(), segs.size(), "<|end|>", QML_TURN_SYSTEM, source, turn_no, pos0, out, max_out, meta);
    }
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: the model's chat template has no tool format");
}

//------------------------------------------------------------
//Func : qml_context_tool_call_turn
//an earlier assistant turn that called tools, as the template renders it: ChatML content then
//<tool_call> blocks, Llama 3 {"name": ..., "parameters": ...} (one call), harmony one commentary
//message per call ending with <|call|>
//  in: t; source — of content / names / arguments; content — text before the calls ("" allowed)
//  in: calls, n_calls — name and arguments (JSON text); turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_context_tool_call_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const char * content,
                                              const qml_tool_call_t * calls, uint32_t n_calls, int64_t turn_no, int32_t pos0,
                                              qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    if (!n_calls)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tool call turn without calls");
    const bool trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    const std::string c = content ? content : "";
    if (cs->calls == "ergo_ctrl")
        return build_ergo_turn(t, cs, source, c, std::string(), calls, n_calls, turn_no, pos0, out, max_out, meta);
    if (cs->calls == "dsml")
        return build_dsml_turn(t, cs, source, c, std::string(), calls, n_calls, turn_no, pos0, out, max_out, meta);
    if (tmpl_tools_of(t, cs))
    {
        // the model's template: what the assistant message with its calls adds after a user turn
        const qml_jinja_pieces_t & p = tp(t);
        if (!p.tools)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: the model's chat template writes no tools");
        std::map<int, jinja_val_t> vals;
        vals[2] = { p.trim ? jinja_trim(c.c_str()) : c, trusted };
        int next = 100;
        const std::string user = jinja_msg("user", jinja_str(qml_jinja_mark(1)));
        const std::string asst = jinja_calls(t, c.empty() ? std::string() : jinja_str(qml_jinja_mark(2)), calls, n_calls, next, vals);
        if (asst.empty())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tool call: a name or key carries special-token text");
        std::string d;
        if ((st = jinja_delta(t, "[" + user + "]", "[" + user + "," + asst + "]", "", false, &d)) != QML_OK)
            return st;
        std::deque<std::string> keep;
        std::vector<seg_t> js;
        if ((st = marked_segs(d, vals, keep, js)) != QML_OK)
            return st;
        const std::string eog = p.tool_cont.empty() ? jinja_turn_eog(t, p.asst_tail) : p.tool_cont;
        return build_rows(t, js.data(), js.size(), eog.empty() ? nullptr : eog.c_str(), QML_TURN_ASSISTANT, source, turn_no, pos0, out, max_out,
                          meta);
    }
    std::vector<seg_t> segs;
    std::vector<std::string> keep;
    keep.reserve(8 * n_calls + 8);
    // arguments as the template writes them: llama.cpp parses a JSON argument string into an
    // object, which Jinja tojson renders Python-style ({"city": "Seoul"})
    std::vector<std::string> args(n_calls);
    for (uint32_t i = 0; i < n_calls; i++)
    {
        const char * a = calls[i].arguments ? calls[i].arguments : "{}";
        qml_json_t v;
        if (qml_json_parse(a, strlen(a), &v, nullptr))
            py_json(v, 0, 0, args[i]);
        else
            args[i] = a;
    }
    auto add = [&](const std::string & s, bool tr) {
        keep.push_back(s);
        segs.push_back({ keep.back().data(), keep.back().size(), tr, !tr });
    };
    const char * eog = nullptr;
    if (cs->calls == "qwen_tag")
    {
        add(cs->assistant.head, true);
        add(c, trusted);
        for (uint32_t i = 0; i < n_calls; i++)
        {
            if (i || !c.empty())
                add("\n", true);
            add("<tool_call>\n{\"name\": \"", true);
            add(calls[i].name ? calls[i].name : "", trusted);
            add("\", \"arguments\": ", true);
            add(args[i], trusted);
            add("}\n</tool_call>", true);
        }
        add(cs->assistant.tail, true);
        eog = cs->eog.c_str();
    }
    else if (cs->calls == "llama3_params")
    {
        if (n_calls != 1)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "Llama 3: one tool call per message");
        add(cs->assistant.head, true);
        add(std::string("{\"name\": \"") + (calls[0].name ? calls[0].name : "") + "\", \"parameters\": " + args[0] + "}", trusted);
        add(cs->assistant.tail, true);
        eog = cs->eog.c_str();
    }
    else if (cs->calls == "harmony_commentary")
    {
        for (uint32_t i = 0; i < n_calls; i++)
        {
            add("<|start|>assistant to=functions.", true);
            add(calls[i].name ? calls[i].name : "", trusted);
            add("<|channel|>commentary json<|message|>", true);
            add(args[i], trusted);
            add("<|call|>", true);
        }
        eog = "<|call|>";
    }
    else
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: the model's chat template has no tool format");
    return build_rows(t, segs.data(), segs.size(), eog, QML_TURN_ASSISTANT, source, turn_no, pos0, out, max_out, meta);
}

//------------------------------------------------------------
//Func : qml_context_assistant_turn
//  in: t; source; content; reasoning; calls, n_calls; turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_context_assistant_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const char * content, const char * reasoning,
                                              const qml_tool_call_t * calls, uint32_t n_calls, int64_t turn_no, int32_t pos0,
                                              qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta)
{
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    const std::string c = content ? content : "", rs = reasoning ? reasoning : "";
    if (cs->calls == "ergo_ctrl")
        return build_ergo_turn(t, cs, source, c, rs, calls, n_calls, turn_no, pos0, out, max_out, meta);   // reasoning kept in history
    if (cs->calls == "dsml" && n_calls)
        return build_dsml_turn(t, cs, source, c, rs, calls, n_calls, turn_no, pos0, out, max_out, meta);   // reasoning kept with calls
    if (rs.empty() || !tmpl_tools_of(t, cs))
        return n_calls ? qml_context_tool_call_turn(t, source, c.c_str(), calls, n_calls, turn_no, pos0, out, max_out, meta)
                       : qml_context_new_turn(t, QML_TURN_ASSISTANT, source, c.c_str(), turn_no, pos0, out, max_out, meta);
    // the template's render of the message after a user turn, contents and reasoning as untrusted markers
    const qml_jinja_pieces_t & p = tp(t);
    const bool trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    std::map<int, jinja_val_t> vals;
    vals[2] = { p.trim ? jinja_trim(c.c_str()) : c, trusted };
    vals[3] = { rs, trusted };
    int next = 100;
    const std::string user = jinja_msg("user", jinja_str(qml_jinja_mark(1)));
    std::string asst;
    if (n_calls)
    {
        asst = jinja_calls(t, c.empty() ? std::string() : jinja_str(qml_jinja_mark(2)), calls, n_calls, next, vals);
        if (asst.empty())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tool call: a name or key carries special-token text");
        asst.pop_back();                                        // "}" of the message: the reasoning goes in
        asst += ",\"reasoning_content\":" + jinja_str(qml_jinja_mark(3)) + "}";
    }
    else
        asst = jinja_msg("assistant", jinja_str(qml_jinja_mark(2)), ",\"reasoning_content\":" + jinja_str(qml_jinja_mark(3)));
    // in the context it stands in: a question follows (templates drop the reasoning of answers before the last
    // question, Qwen3.5) or, after calls, a result (they keep it within a tool loop); the render up to that message
    const std::string follow = n_calls ? jinja_msg("tool", jinja_str(qml_jinja_mark(4)), ",\"name\":" + jinja_str(calls[0].name ? calls[0].name : "") +
                                                                                    ",\"tool_call_id\":\"call_0\"")
                                     : jinja_msg("user", jinja_str(qml_jinja_mark(4)));
    std::string a0, full, why;
    if (!qml_jinja_render(p, "[" + user + "]", "", false, &a0, &why) ||
        !qml_jinja_render(p, "[" + user + "," + asst + "," + follow + "]", "", false, &full, &why))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "%s", why.c_str());
    // the message's part ends where the following message's head starts (the user head; for a result, the text the
    // calls' render ends with)
    std::string calls_only;
    size_t end = full.find(qml_jinja_mark(4));
    if (end != std::string::npos && !n_calls && end >= p.user_head.size() && full.compare(end - p.user_head.size(), p.user_head.size(), p.user_head) == 0)
        end -= p.user_head.size();
    else if (end != std::string::npos && n_calls)
    {
        if (!qml_jinja_render(p, "[" + user + "," + asst + "]", "", false, &calls_only, &why))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "%s", why.c_str());
        size_t k = 0;
        while (k < calls_only.size() && k < full.size() && calls_only[k] == full[k])
            k++;
        end = k;                                                // where the result's text starts
    }
    else
        end = std::string::npos;
    if (end == std::string::npos || full.compare(0, a0.size(), a0) != 0 || end < a0.size())
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "template: the answer's render is not where expected");
    const std::string d = full.substr(a0.size(), end - a0.size());
    std::deque<std::string> keep;
    std::vector<seg_t> js;
    if ((st = marked_segs(d, vals, keep, js)) != QML_OK)
        return st;
    const std::string eog = n_calls && !p.tool_cont.empty() ? p.tool_cont : jinja_turn_eog(t, p.asst_tail);
    return build_rows(t, js.data(), js.size(), eog.empty() ? nullptr : eog.c_str(), QML_TURN_ASSISTANT, source, turn_no, pos0, out, max_out,
                      meta);
}

//------------------------------------------------------------
//Func : qml_context_tool_turn
//tool results, as the template renders them: ChatML one user turn with a <tool_response> block per
//result, Llama 3 one ipython message each, harmony one functions.NAME message each (content as a
//JSON string)
//  in: t; source; results, n — name (harmony) and content of each; turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
extern "C" int32_t qml_context_tool_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const qml_tool_call_t * results,
                                         uint32_t n, int64_t turn_no, int32_t pos0, qml_token_rec_t * out, int32_t max_out,
                                         qml_turn_meta_t * meta)
{
    const qml_chat_spec_t * cs;
    qml_status_t st = chat_or_error(t, &cs);
    if (st != QML_OK)
        return st;
    if (!n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tool turn without results");
    const bool trusted = qml_tok_source_trust(source) == QML_TRUST_TRUSTED;
    if (tmpl_tools_of(t, cs))
    {
        // the model's template: what the results add after the assistant's calls, with the generation prompt
        // that follows them (Gemma 4: the results go on inside the model turn, nothing follows)
        const qml_jinja_pieces_t & p = tp(t);
        if (!p.tools)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: the model's chat template writes no tools");
        std::vector<qml_tool_call_t> calls(n);
        for (uint32_t i = 0; i < n; i++)
            calls[i] = { results[i].name, "{}" };
        std::map<int, jinja_val_t> vals;
        int next = 100;
        const std::string user = jinja_msg("user", jinja_str(qml_jinja_mark(1)));
        const std::string asst = jinja_calls(t, std::string(), calls.data(), n, next, vals);
        if (asst.empty())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "tool result: a name carries special-token text");
        std::string res;
        for (uint32_t i = 0; i < n; i++)
        {
            const std::string body = results[i].arguments ? results[i].arguments : "";
            vals[500 + QML_CAST(int, i)] = { p.trim ? jinja_trim(body.c_str()) : body, trusted };
            res += "," + jinja_msg("tool", jinja_str(qml_jinja_mark(500 + QML_CAST(int, i))),
                                   ",\"name\":" + jinja_str(results[i].name ? results[i].name : "") + ",\"tool_call_id\":\"call_" +
                                       std::to_string(i) + "\"");
        }
        std::string d;
        if ((st = jinja_delta(t, "[" + user + "," + asst + "]", "[" + user + "," + asst + res + "]", "", true, &d)) != QML_OK)
            return st;
        std::deque<std::string> keep;
        std::vector<seg_t> js;
        if ((st = marked_segs(d, vals, keep, js)) != QML_OK)
            return st;
        return build_rows(t, js.data(), js.size(), nullptr, QML_TURN_TOOL, source, turn_no, pos0, out, max_out, meta);
    }
    std::vector<seg_t> segs;
    std::vector<std::string> keep;
    keep.reserve(4 * n + 8);
    auto add = [&](const std::string & s, bool tr) {
        keep.push_back(s);
        segs.push_back({ keep.back().data(), keep.back().size(), tr, !tr });
    };
    const char * eog = nullptr;
    if (cs->calls == "ergo_ctrl")
    {
        // Ergo: one CodeExecutor turn per result, in the order given (the template orders the results by the calls' ids;
        // the engine's results come in the order of the calls)
        for (uint32_t i = 0; i < n; i++)
        {
            add(cs->tool.head, true);
            add(results[i].arguments ? results[i].arguments : "", trusted);
            add(cs->tool.tail, true);
        }
        eog = cs->eog.c_str();
    }
    else if (cs->results == "dsml_result")
    {
        // DeepSeek-V4.1 (merge_tool_messages): one user turn, its results as <tool_result> blocks joined by "\n\n"
        add(cs->user.head, true);
        for (uint32_t i = 0; i < n; i++)
        {
            add(i ? "\n\n<tool_result>" : "<tool_result>", true);
            add(results[i].arguments ? results[i].arguments : "", trusted);
            add("</tool_result>", true);
        }
        add(cs->user.tail, true);
        eog = cs->eog.c_str();
    }
    else if (cs->results == "chatml_response")
    {
        // the user head without its line break: each result starts on a new line
        std::string h = cs->user.head;
        if (!h.empty() && h.back() == '\n')
            h.pop_back();
        add(h, true);
        for (uint32_t i = 0; i < n; i++)
        {
            add("\n<tool_response>\n", true);
            add(results[i].arguments ? results[i].arguments : "", trusted);
            add("\n</tool_response>", true);
        }
        add(cs->user.tail, true);
        eog = cs->eog.c_str();
    }
    else if (cs->results == "llama3_ipython")
    {
        for (uint32_t i = 0; i < n; i++)
        {
            // the template writes message.content | tojson (a string is iterable in Jinja): a JSON string
            std::string js;
            py_str(results[i].arguments ? results[i].arguments : "", js);
            add(cs->tool.head, true);
            add(js, trusted);
            add(cs->tool.tail, true);
        }
        eog = cs->eog.c_str();
    }
    else if (cs->results == "harmony_functions")
    {
        for (uint32_t i = 0; i < n; i++)
        {
            std::string js;
            py_str(results[i].arguments ? results[i].arguments : "", js);
            add("<|start|>functions.", true);
            add(results[i].name ? results[i].name : "", trusted);
            add(" to=assistant<|channel|>commentary<|message|>", true);
            add(js, trusted);
            add("<|end|>", true);
        }
        eog = "<|end|>";
    }
    else if (cs->results == "user_text")
    {
        add(cs->user.head, true);
        for (uint32_t i = 0; i < n; i++)
            add(std::string(i ? "\n" : "") + (results[i].arguments ? results[i].arguments : ""), trusted);
        add(cs->user.tail, true);
        eog = cs->eog.c_str();
    }
    else
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "tools: the model's chat template has no tool format");
    return build_rows(t, segs.data(), segs.size(), eog, QML_TURN_TOOL, source, turn_no, pos0, out, max_out, meta);
}

//------------------------------------------------------------
//Func : qml_chat_tools_user_prefix
//Llama 3: the tool list the template writes into the first user turn ("" for other templates)
//  in: t; tools_json — OpenAI tools array; out (out) — text placed before the first user message
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_chat_tools_user_prefix(const qml_tokenizer_t * t, const char * tools_json, std::string & out)
{
    out.clear();
    const qml_chat_spec_t * cs = chat_of(t);
    if (!cs || cs->user_prefix != "llama3")
        return QML_OK;
    qml_json_t tools;
    qml_status_t st = parse_tools(tools_json, tools);
    if (st != QML_OK)
        return st;
    out = "Given the following functions, please respond with a JSON for a function call with its proper arguments that best "
          "answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name "
          "and its value}.Do not use variables.\n\n";
    for (const auto & tool : tools.arr)
    {
        py_json(tool, 4, 0, out);
        out += "\n\n";
    }
    return QML_OK;
}
