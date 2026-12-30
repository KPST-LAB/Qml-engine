// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_retrieval.cpp — RIG selection and the injected block (see qml_retrieval.h)

#include "rig/qml_retrieval.h"
#include "common/qml_text.h"
#include "common/qml_env.h"
#include "common/qml_common.h"
#include "common/cpu/qml_cpu.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace
{
const uint32_t k_max_terms = 32;
const double   k_rrf = 60.0;

//------------------------------------------------------------
//Func : text_set
//  in: key — a word list of src/model/text
// out: its entries as a set
//------------------------------------------------------------
std::unordered_set<std::string> text_set(const char * key)
{
    std::unordered_set<std::string> out;
    for (size_t i = 0; i < qml_text_list_n(key); i++)
        out.insert(qml_text_list_at(key, i));
    return out;
}

//------------------------------------------------------------
//Func : next_cp
//decodes one UTF-8 code point
//  in: s, n — text; i — position (advanced)
// out: code point (U+FFFD for a bad sequence)
//------------------------------------------------------------
uint32_t next_cp(const char * s, size_t n, size_t & i)
{
    const uint8_t b = QML_CAST(uint8_t, s[i]);
    size_t l = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
    if (!l || i + l > n)
    {
        i++;
        return 0xFFFD;
    }
    uint32_t c = l == 1 ? b : l == 2 ? (b & 0x1F) : l == 3 ? (b & 0x0F) : (b & 0x07);
    for (size_t k = 1; k < l; k++)
        c = (c << 6) | (QML_CAST(uint8_t, s[i + k]) & 0x3F);
    i += l;
    return c;
}

//------------------------------------------------------------
//Func : word_char
//  in: c — code point
// out: true for a character of a word (ASCII letters, digits, '-', letters past ASCII that are
//      not spaces or punctuation)
//------------------------------------------------------------
bool word_char(uint32_t c)
{
    if (c < 0x80)
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-';
    if (c == 0xFFFD || c == 0xA0 || (c >= 0x2000 && c <= 0x206F) || (c >= 0x3000 && c <= 0x303F) ||
        (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) ||
        (c >= 0xFF5B && c <= 0xFF65) || (c >= 0x2E00 && c <= 0x2E7F))
        return false;
    return true;
}

//------------------------------------------------------------
//Func : put_cp
//  in: o — output; c — code point
// out: none (UTF-8 appended)
//------------------------------------------------------------
void put_cp(std::string & o, uint32_t c)
{
    if (c < 0x80)
        o.push_back(QML_CAST(char, c));
    else if (c < 0x800)
    {
        o.push_back(QML_CAST(char, 0xC0 | (c >> 6)));
        o.push_back(QML_CAST(char, 0x80 | (c & 0x3F)));
    }
    else if (c < 0x10000)
    {
        o.push_back(QML_CAST(char, 0xE0 | (c >> 12)));
        o.push_back(QML_CAST(char, 0x80 | ((c >> 6) & 0x3F)));
        o.push_back(QML_CAST(char, 0x80 | (c & 0x3F)));
    }
    else
    {
        o.push_back(QML_CAST(char, 0xF0 | (c >> 18)));
        o.push_back(QML_CAST(char, 0x80 | ((c >> 12) & 0x3F)));
        o.push_back(QML_CAST(char, 0x80 | ((c >> 6) & 0x3F)));
        o.push_back(QML_CAST(char, 0x80 | (c & 0x3F)));
    }
}

//------------------------------------------------------------
//Func : terms_of
//words of a text; a word with a Hangul syllable becomes its character bigrams (and, when it has a number, also the
//whole word without its trailing Hangul)
//  in: text; as_query — drop question words / bigrams
// out: terms in order (duplicates kept for documents, removed for queries)
//------------------------------------------------------------
std::vector<std::string> terms_of(const char * text, bool as_query)
{
    // question words left out of a lexical query (Korean words and their bigrams, English words: src/model/text)
    static const std::unordered_set<std::string> stop = text_set("memory.stop_words");
    static const std::unordered_set<std::string> stop2 = text_set("memory.stop_bigrams");
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    auto add = [&](const std::string & t) {
        if (t.empty() || (as_query && !seen.insert(t).second))
            return;
        out.push_back(t);
    };
    const size_t n = strlen(text);
    std::vector<uint32_t> w;
    auto flush = [&] {
        if (w.empty())
            return;
        bool hangul = false;
        std::string word;
        for (uint32_t c : w)
        {
            hangul |= c >= 0xAC00 && c <= 0xD7A3;
            put_cp(word, c < 0x80 ? QML_CAST(uint32_t, tolower(QML_CAST(int, c))) : c);
        }
        if (as_query && stop.count(word))
        {
            w.clear();
            return;
        }
        if (!hangul)
            add(word);
        else if (w.size() == 1)
            add(word);
        else
        {
            // a word with a number (a name's number, a code, a plate: "나래1의", "EPH9DU입니다", "12가3456이야") is
            // also one term without its trailing Hangul (the particle): its bigrams do not tell "나래1" from "나래13"
            size_t e = w.size();
            while (e > 0 && w[e - 1] >= 0xAC00 && w[e - 1] <= 0xD7A3)
                e--;
            bool digit = false;
            for (size_t k = 0; k < e; k++)
                digit |= w[k] >= '0' && w[k] <= '9';
            if (digit && e >= 2)
            {
                std::string whole;
                for (size_t k = 0; k < e; k++)
                    put_cp(whole, w[k] < 0x80 ? QML_CAST(uint32_t, tolower(QML_CAST(int, w[k]))) : w[k]);
                add(whole);
            }
            for (size_t k = 0; k + 1 < w.size(); k++)
            {
                if (w[k] == '-' || w[k + 1] == '-')
                    continue;
                std::string b;
                put_cp(b, w[k] < 0x80 ? QML_CAST(uint32_t, tolower(QML_CAST(int, w[k]))) : w[k]);
                put_cp(b, w[k + 1] < 0x80 ? QML_CAST(uint32_t, tolower(QML_CAST(int, w[k + 1]))) : w[k + 1]);
                if (!(as_query && stop2.count(b)))
                    add(b);
            }
        }
        w.clear();
    };
    for (size_t i = 0; i < n;)
    {
        const uint32_t c = next_cp(text, n, i);
        if (word_char(c))
            w.push_back(c);
        else
            flush();
    }
    flush();
    return out;
}

//------------------------------------------------------------
//Func : idents_of
//identifiers of a text: its whole words with a number, without trailing Hangul (the particle), lower case: "찬솔1의" ->
//"찬솔1", "EPH9DU입니다" -> "eph9du", "Room 101" -> "101" (bigrams such as "솔1" are not: "해솔1" has it too)
//  in: text
// out: identifiers
//------------------------------------------------------------
std::unordered_set<std::string> idents_of(const char * text)
{
    std::unordered_set<std::string> out;
    const size_t n = strlen(text);
    std::vector<uint32_t> w;
    auto flush = [&] {
        size_t e = w.size();
        while (e > 0 && w[e - 1] >= 0xAC00 && w[e - 1] <= 0xD7A3)
            e--;
        bool digit = false;
        for (size_t k = 0; k < e; k++)
            digit |= w[k] >= '0' && w[k] <= '9';
        if (digit)
        {
            std::string id;
            for (size_t k = 0; k < e; k++)
                put_cp(id, w[k] < 0x80 ? QML_CAST(uint32_t, tolower(QML_CAST(int, w[k]))) : w[k]);
            out.insert(id);
        }
        w.clear();
    };
    for (size_t i = 0; i < n;)
    {
        const uint32_t c = next_cp(text, n, i);
        if (word_char(c))
            w.push_back(c);
        else
            flush();
    }
    flush();
    return out;
}

//------------------------------------------------------------
//Func : entities_of
//entities of a text, as the qml-router entity index takes them: 1 to 4 ASCII capitals, '-', 2 or more digits ("P-107",
//"ACME-2041"), not inside a longer word; lower case, each once, in text order. A number alone (a tick, a date) is none
//  in: text
// out: entities
//------------------------------------------------------------
std::vector<std::string> entities_of(const char * text)
{
    std::vector<std::string> out;
    const size_t n = strlen(text);
    auto alnum = [](char c) { return isalnum(QML_CAST(unsigned char, c)) != 0; };
    for (size_t i = 0; i < n; i++)
    {
        if (!isupper(QML_CAST(unsigned char, text[i])) || (i > 0 && alnum(text[i - 1])))
            continue;
        size_t j = i;
        while (j < n && isupper(QML_CAST(unsigned char, text[j])))
            j++;
        if (j - i > 4 || j >= n || text[j] != '-')
            continue;
        size_t k = j + 1;
        while (k < n && isdigit(QML_CAST(unsigned char, text[k])))
            k++;
        if (k - j - 1 < 2 || (k < n && alnum(text[k])))
            continue;
        std::string ent;
        for (size_t c = i; c < k; c++)
            ent += QML_CAST(char, tolower(QML_CAST(unsigned char, text[c])));
        if (std::find(out.begin(), out.end(), ent) == out.end())
            out.push_back(ent);
        i = k - 1;
    }
    return out;
}

//------------------------------------------------------------
//Func : labels_of
//counters named in a text: each English word of letters (two or more) right before a number of digits, the word in lower
//case, in text order ("Shift 3, job 2" -> (shift, 3), (job, 2)); other characters only separate words
//  in: text
// out: (word, number) pairs
//------------------------------------------------------------
std::vector<std::pair<std::string, std::string>> labels_of(const char * text)
{
    std::vector<std::pair<std::string, std::string>> out;
    std::string prev, w;
    auto flush = [&] {
        if (w.empty())
            return;
        bool letters = w.size() >= 2, digits = true;
        for (char c : w)
        {
            letters = letters && isalpha(QML_CAST(unsigned char, c));
            digits = digits && isdigit(QML_CAST(unsigned char, c));
        }
        if (digits && !prev.empty())
            out.emplace_back(prev, w);
        prev.clear();
        if (letters)
            for (char c : w)
                prev.push_back(QML_CAST(char, tolower(QML_CAST(unsigned char, c))));
        w.clear();
    };
    for (const char * c = text; *c; c++)
        if (isalnum(QML_CAST(unsigned char, *c)))
            w.push_back(*c);
        else
            flush();
    flush();
    return out;
}

//------------------------------------------------------------
//Type : seg_row_t — a RIG row of a segment
//------------------------------------------------------------
struct seg_row_t
{
    int64_t mem_id;
    int64_t turn_no;
    int64_t created_us;
};

//------------------------------------------------------------
//Func : first_labels
//the first value of each counter word a user text names, in text order
//  in: text
// out: (word, value) pairs, one per word
//------------------------------------------------------------
std::vector<std::pair<std::string, std::string>> first_labels(const char * text)
{
    std::vector<std::pair<std::string, std::string>> first;
    for (const auto & l : labels_of(text))
        if (std::none_of(first.begin(), first.end(), [&](const std::pair<std::string, std::string> & f) { return f.first == l.first; }))
            first.push_back(l);
    return first;
}

//------------------------------------------------------------
//Type : seg_list_t — the segment starts of one counter word in a session, oldest first
//------------------------------------------------------------
struct seg_list_t
{
    std::vector<std::string> value;
    std::vector<int64_t> first_turn, first_us;
};

//------------------------------------------------------------
//Func : segments_of
//the segment starts of one counter word in a session (qml_rig_segment). Words with more than 65,536 starts are not read
//  in: s — store; owner_hash — session; label; g (out)
// out: QML_OK, QML_ERR_UNSUPPORTED (no segment table, or too many starts), store errors
//------------------------------------------------------------
qml_status_t segments_of(qml_store_t * s, uint64_t owner_hash, const std::string & label, seg_list_t & g)
{
    constexpr int k_segment_max = 65536;
    if (!s->ops->rig_segments)
        return QML_ERR_UNSUPPORTED;
    std::vector<char *> v(k_segment_max);
    g.first_turn.resize(k_segment_max);
    g.first_us.resize(k_segment_max);
    int n = 0;
    qml_status_t r = s->ops->rig_segments(s, owner_hash, label.c_str(), k_segment_max, v.data(), g.first_turn.data(), g.first_us.data(), &n);
    for (int i = 0; i < n; i++)
    {
        g.value.emplace_back(v[QML_CAST(size_t, i)]);
        free(v[QML_CAST(size_t, i)]);
    }
    g.first_turn.resize(QML_CAST(size_t, n));
    g.first_us.resize(QML_CAST(size_t, n));
    if (r == QML_OK && n >= k_segment_max)
        return QML_ERR_UNSUPPORTED;
    return r;
}

//------------------------------------------------------------
//Func : units_of
//numbers of a text with their unit: a word that starts with a digit, its digits and the first Hangul syllable after them
//("10월" -> "10월", "10일에" -> "10일", "2026년" -> "2026년"). idents_of drops the unit with the particle, so "10월 1일"
//and "10월 10일" share every identifier ({10}, with the year {2026, 10}); compared in memory only (the stored index
//keeps idents_of's terms)
//  in: text
// out: numbers with their units
//------------------------------------------------------------
std::unordered_set<std::string> units_of(const char * text)
{
    std::unordered_set<std::string> out;
    const size_t n = strlen(text);
    std::vector<uint32_t> w;
    auto flush = [&] {
        size_t e = 0;
        while (e < w.size() && ((w[e] >= '0' && w[e] <= '9') || (e && w[e] == '.')))
            e++;
        if (e && e < w.size() && w[e] >= 0xAC00 && w[e] <= 0xD7A3)
        {
            std::string id;
            for (size_t k = 0; k <= e; k++)
                put_cp(id, w[k]);
            out.insert(id);
        }
        w.clear();
    };
    for (size_t i = 0; i < n;)
    {
        const uint32_t c = next_cp(text, n, i);
        if (word_char(c))
            w.push_back(c);
        else
            flush();
    }
    flush();
    return out;
}

//------------------------------------------------------------
//Func : dup
//  in: s — text
// out: malloc'd copy
//------------------------------------------------------------
char * dup(const std::string & s)
{
    char * p = QML_PTR_CAST(char *, malloc(s.size() + 1));
    if (p)
        memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

//------------------------------------------------------------
//Func : cut_utf8
//  in: s — text; max_chars — code points kept
// out: s cut at a character boundary, "…" appended when cut
//------------------------------------------------------------
std::string cut_utf8(const std::string & s, uint32_t max_chars)
{
    size_t i = 0;
    uint32_t k = 0;
    while (i < s.size() && k < max_chars)
    {
        next_cp(s.data(), s.size(), i);
        k++;
    }
    return i < s.size() ? s.substr(0, i) + "…" : s;
}

//------------------------------------------------------------
//Func : utf8_chars
//  in: s — text
// out: code points
//------------------------------------------------------------
size_t utf8_chars(const std::string & s)
{
    size_t i = 0, k = 0;
    while (i < s.size())
    {
        next_cp(s.data(), s.size(), i);
        k++;
    }
    return k;
}

const size_t   k_bits_from = 2048;     // above this many candidates the sign-bit prefilter runs
const size_t   k_bits_keep = 256;      // candidates the prefilter keeps for the cosine
const uint32_t k_code_words = 16;      // 1024 sign bits

//------------------------------------------------------------
// Word index of a cached scope: the rows' lexical forms (qml_rig_lex) as SQLite FTS5 'porter unicode61' tokenizes
// them, with positions, ranked by the same BM25 (k1 1.2, b 0.75). It answers the word queries RIG sends (OR / AND of
// quoted phrases) from memory: FTS5 scored every row of the scope that had one of the question's words before the
// session filter (H200 20K-turn real path: 43 of 54 ms of a question's selection). Statistics are the scope's (FTS5:
// the whole table); a scope's ranking no longer depends on other scopes' rows.
//------------------------------------------------------------

//------------------------------------------------------------
//Func : fold_cp
//case and diacritic folding (unicode61 remove_diacritics 1) for ASCII, Latin-1, Greek and Cyrillic capitals; other
//code points as they are (Latin Extended and other scripts' capitals are not folded here, unlike FTS5)
//  in: c
// out: folded code point
//------------------------------------------------------------
uint32_t fold_cp(uint32_t c)
{
    if (c < 0x80)
        return c >= 'A' && c <= 'Z' ? c + 32 : c;
    // 0xC0-0xFF; '*' = no decomposition (folded by case only)
    static const char k_latin1[] = "aaaaaa*ceeeeiiii*nooooo*ouuuuy**"
                                   "aaaaaa*ceeeeiiii*nooooo*ouuuuy*y";
    if (c >= 0xC0 && c <= 0xFF)
    {
        const char f = k_latin1[c - 0xC0];
        if (f != '*' && !(c == 0xD8 || c == 0xF8))
            return QML_CAST(uint32_t, QML_CAST(unsigned char, f));
        return c >= 0xC0 && c <= 0xDE && c != 0xD7 ? c + 32 : c;
    }
    if ((c >= 0x391 && c <= 0x3A9) || (c >= 0x410 && c <= 0x42F))
        return c + 32;
    if (c >= 0x400 && c <= 0x40F)
        return c + 80;
    return c;
}

//------------------------------------------------------------
//Func : token_cp
//whether a code point is part of a token (unicode61: letters, numbers, private use). The lexical forms are made of
//word_char code points; of those, ASCII '-' and the symbol / punctuation blocks below separate tokens
//  in: c
// out: true inside a token
//------------------------------------------------------------
bool token_cp(uint32_t c)
{
    if (c < 0x80)
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (c < 0xC0)
        return c == 0xAA || c == 0xB5 || c == 0xBA || c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
    if (c == 0xD7 || c == 0xF7 || (c >= 0x2B9 && c <= 0x2FF && c != 0x2C6 && c != 0x2C7) || (c >= 0x2100 && c <= 0x2BFF) ||
        c == 0x30FB || (c >= 0xFE10 && c <= 0xFE6F) || (c >= 0xFF00 && c <= 0xFF0F) || (c >= 0x1F000 && c <= 0x1FAFF))
        return false;
    return word_char(c);
}

//------------------------------------------------------------
//Func : porter_*
//the Porter stemmer as SQLite FTS5 runs it (tokens of 3 to 64 bytes, byte by byte; 'y' a vowel after a consonant)
//------------------------------------------------------------
bool porter_vowel(char c, bool y_vowel)
{
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || (y_vowel && c == 'y');
}

//Func : porter_vc — in: stem, n, prev_cons; out: length up to the end of the first vowel-consonant pair, 0 = none
int porter_vc(const char * z, int n, bool prev_cons)
{
    bool cons = prev_cons;
    int i = 0;
    for (; i < n; i++)
    {
        cons = !porter_vowel(z[i], cons);
        if (!cons)
            break;
    }
    for (i++; i < n; i++)
    {
        cons = !porter_vowel(z[i], cons);
        if (cons)
            return i + 1;
    }
    return 0;
}

//Func : porter_m_gt0 / porter_m_gt1 / porter_m_eq1 — in: stem, n; out: the stem's measure condition
bool porter_m_gt0(const char * z, int n)
{
    return porter_vc(z, n, false) != 0;
}

bool porter_m_gt1(const char * z, int n)
{
    const int k = porter_vc(z, n, false);
    return k && porter_vc(z + k, n - k, true) != 0;
}

bool porter_m_eq1(const char * z, int n)
{
    const int k = porter_vc(z, n, false);
    return k && porter_vc(z + k, n - k, true) == 0;
}

//Func : porter_ostar — in: stem, n; out: ends consonant-vowel-consonant, the last not w, x or y
bool porter_ostar(const char * z, int n)
{
    if (z[n - 1] == 'w' || z[n - 1] == 'x' || z[n - 1] == 'y')
        return false;
    int mask = 0;
    bool cons = false;
    for (int i = 0; i < n; i++)
    {
        cons = !porter_vowel(z[i], cons);
        mask = (mask << 1) + (cons ? 1 : 0);
    }
    return (mask & 7) == 5;
}

//Func : porter_has_vowel — in: stem, n; out: a vowel in it
bool porter_has_vowel(const char * z, int n)
{
    for (int i = 0; i < n; i++)
        if (porter_vowel(z[i], i > 0))
            return true;
    return false;
}

//------------------------------------------------------------
//Func : porter_rule
//one suffix rule: the word ends with suf (and is longer), the condition holds on the stem -> rep replaces suf
//  in: w — word (in/out); suf; rep; cond — 0 none, 1 m > 0, 2 m > 1, 3 m > 1 and stem ends s or t, 4 stem has a vowel
// out: -1 suffix absent, 0 present but the condition failed, 1 replaced
//------------------------------------------------------------
int porter_rule(std::string & w, const char * suf, const char * rep, int cond)
{
    const size_t ls = strlen(suf);
    if (w.size() <= ls || w.compare(w.size() - ls, ls, suf) != 0)
        return -1;
    const int n = QML_CAST(int, w.size() - ls);
    const char * z = w.data();
    const bool ok = cond == 0 || (cond == 1 && porter_m_gt0(z, n)) || (cond == 2 && porter_m_gt1(z, n)) ||
                    (cond == 3 && (z[n - 1] == 's' || z[n - 1] == 't') && porter_m_gt1(z, n)) || (cond == 4 && porter_has_vowel(z, n));
    if (!ok)
        return 0;
    w.resize(QML_CAST(size_t, n));
    w += rep;
    return 1;
}

//------------------------------------------------------------
//Func : porter_list
//the first rule of a list whose suffix the word has (longest first within the list), applied or not by its condition
//  in: w (in/out); rules — {suffix, replacement} pairs, NULL-terminated; cond
// out: whether one replaced
//------------------------------------------------------------
bool porter_list(std::string & w, const char * const * rules, int cond)
{
    for (int i = 0; rules[i]; i += 2)
    {
        const int r = porter_rule(w, rules[i], rules[i + 1], cond);
        if (r >= 0)
            return r == 1;
    }
    return false;
}

//------------------------------------------------------------
//Func : porter
//  in: w — lower-case token (in/out)
// out: none
//------------------------------------------------------------
void porter(std::string & w)
{
    if (w.size() < 3 || w.size() > 64)
        return;
    // 1a
    if (w.back() == 's')
    {
        const size_t n = w.size();
        if (w[n - 2] == 'e')
            w.resize((n > 4 && w[n - 4] == 's' && w[n - 3] == 's') || (n > 3 && w[n - 3] == 'i') ? n - 2 : n - 1);
        else if (w[n - 2] != 's')
            w.resize(n - 1);
    }
    // 1b
    bool b2 = false;
    const int r_eed = porter_rule(w, "eed", "ee", 1);
    if (r_eed < 0)
        b2 = porter_rule(w, "ed", "", 4) == 1 || porter_rule(w, "ing", "", 4) == 1;
    if (b2 && w.size() >= 2)
    {
        static const char * const k_1b2[] = { "at", "ate", "bl", "ble", "iz", "ize", nullptr };
        if (!porter_list(w, k_1b2, 0))
        {
            const char c = w.back();
            if (!porter_vowel(c, false) && c != 'l' && c != 's' && c != 'z' && c == w[w.size() - 2])
                w.pop_back();
            else if (porter_m_eq1(w.data(), QML_CAST(int, w.size())) && porter_ostar(w.data(), QML_CAST(int, w.size())))
                w += 'e';
        }
    }
    // 1c
    if (w.back() == 'y' && porter_has_vowel(w.data(), QML_CAST(int, w.size()) - 1))
        w.back() = 'i';
    // 2 (m > 0), 3 (m > 0), 4 (m > 1): one list per second-to-last letter, as the rules are grouped
    static const char * const k_2[] = { "ational", "ate", "tional", "tion", "enci", "ence", "anci", "ance", "izer", "ize", "logi", "log",
                                        "bli", "ble", "alli", "al", "entli", "ent", "eli", "e", "ousli", "ous", "ization", "ize",
                                        "ation", "ate", "ator", "ate", "alism", "al", "iveness", "ive", "fulness", "ful",
                                        "ousness", "ous", "aliti", "al", "iviti", "ive", "biliti", "ble", nullptr };
    static const char * const k_3[] = { "ical", "ic", "ness", "", "icate", "ic", "iciti", "ic", "ful", "", "ative", "", "alize", "al", nullptr };
    static const char * const k_4[] = { "al", "", "ance", "", "ence", "", "er", "", "ic", "", "able", "", "ible", "", "ant", "",
                                        "ement", "", "ment", "", "ent", "", "ion", "", "ou", "", "ism", "", "ate", "", "iti", "",
                                        "ous", "", "ive", "", "ize", "", nullptr };
    auto step = [&](const char * const * rules, int cond) {
        if (w.size() < 2)
            return;
        const char key = w[w.size() - 2];
        std::vector<const char *> sub;
        for (int i = 0; rules[i]; i += 2)
        {
            const size_t ls = strlen(rules[i]);
            if (rules[i][ls - 2] == key)
            {
                sub.push_back(rules[i]);
                sub.push_back(rules[i + 1]);
            }
        }
        sub.push_back(nullptr);
        // step 4's "ion" takes the stem condition s / t
        for (size_t i = 0; sub[i]; i += 2)
        {
            const int r = porter_rule(w, sub[i], sub[i + 1], cond == 2 && strcmp(sub[i], "ion") == 0 ? 3 : cond);
            if (r >= 0)
                return;
        }
    };
    step(k_2, 1);
    step(k_3, 1);
    step(k_4, 2);
    // 5a
    if (w.back() == 'e')
    {
        const int n = QML_CAST(int, w.size()) - 1;
        if (porter_m_gt1(w.data(), n) || (porter_m_eq1(w.data(), n) && !porter_ostar(w.data(), n)))
            w.pop_back();
    }
    // 5b
    if (w.size() > 1 && w.back() == 'l' && w[w.size() - 2] == 'l' && porter_m_gt1(w.data(), QML_CAST(int, w.size()) - 1))
        w.pop_back();
}

//------------------------------------------------------------
//Func : fts_tokens
//tokens of a text as FTS5 'porter unicode61' makes them
//  in: text, n
// out: tokens in order
//------------------------------------------------------------
std::vector<std::string> fts_tokens(const char * text, size_t n)
{
    std::vector<std::string> out;
    std::string t;
    auto flush = [&] {
        if (t.empty())
            return;
        porter(t);
        out.push_back(t);
        t.clear();
    };
    for (size_t i = 0; i < n;)
    {
        const uint32_t c = next_cp(text, n, i);
        if (token_cp(c))
            put_cp(t, fold_cp(c));
        else
            flush();
    }
    flush();
    return out;
}

//------------------------------------------------------------
//Type : words_t — postings of a scope's rows (row = place in scope_t::rows)
//------------------------------------------------------------
struct words_t
{
    struct post_t
    {
        uint32_t row;
        uint32_t first;   // the row's positions of the term start at pos[first]
        uint32_t tf;
    };
    struct term_t
    {
        std::vector<post_t>   post;   // rows in order
        std::vector<uint32_t> pos;
    };
    std::unordered_map<std::string, term_t> terms;
    std::vector<uint32_t>                   len;     // tokens of each row
    std::vector<std::string>                text;    // each row's text (the selection's row checks read it here)
    struct info_t                                     // what the selection's row checks take from a row's text
    {
        bool                            done = false;
        bool                            answered = false; // has an assistant part
        bool                            asks = false;     // a question kept without an answer
        std::unordered_set<std::string> terms;            // distinct words
        std::unordered_set<std::string> idents;           // idents_of
        std::unordered_set<std::string> units;            // units_of
        std::string                     u;                // the text without "user: " and spaces
        std::string                     uu;               // its user part, lower case, without line breaks and tabs
    };
    std::vector<info_t>                     info;    // made on first use, kept with the row
    uint64_t                                total = 0;
    bool                                    ok = false;  // every cached row is in (else the store's word search runs)
    uint64_t                                bytes = 0;
};

//------------------------------------------------------------
//Func : words_add
//one row's lexical form into the postings (rows come in order)
//  in: w — postings; row — its place; lex — lexical form
// out: none
//------------------------------------------------------------
void words_add(words_t & w, uint32_t row, const char * lex)
{
    const std::vector<std::string> t = fts_tokens(lex, strlen(lex));
    if (w.len.size() <= row)
        w.len.resize(QML_CAST(size_t, row) + 1, 0);
    w.len[row] = QML_CAST(uint32_t, t.size());
    w.total += t.size();
    for (uint32_t p = 0; p < QML_CAST(uint32_t, t.size()); p++)
    {
        words_t::term_t & e = w.terms[t[p]];
        if (e.post.empty() || e.post.back().row != row)
        {
            e.post.push_back({ row, QML_CAST(uint32_t, e.pos.size()), 0 });
            w.bytes += sizeof(words_t::post_t) + (e.post.size() == 1 ? t[p].size() + 64 : 0);
        }
        e.post.back().tf++;
        e.pos.push_back(p);
        w.bytes += sizeof(uint32_t);
    }
}

//------------------------------------------------------------
//Func : row_info
//what the selection's row checks take from a row's text (no question in it: kept with the row)
//  in: text; o (out)
// out: none
//------------------------------------------------------------
void row_info(const char * text, words_t::info_t & o)
{
    const std::vector<std::string> t = terms_of(text, false);
    o.terms = std::unordered_set<std::string>(t.begin(), t.end());
    o.idents = idents_of(text);
    o.units = units_of(text);
    o.answered = strstr(text, "\nassistant: ") != nullptr;
    o.asks = !o.answered && (strchr(text, '?') || strstr(text, "\xEF\xBC\x9F"));
    o.u = strncmp(text, "user: ", 6) == 0 ? text + 6 : text;
    o.u.erase(std::remove(o.u.begin(), o.u.end(), ' '), o.u.end());
    o.uu = o.u.substr(0, o.u.find("\nassistant:"));
    o.uu.erase(std::remove_if(o.uu.begin(), o.uu.end(), [](char c) { return c == '\n' || c == '\t' || c == '\r'; }), o.uu.end());
    for (char & c : o.uu)
        c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
    o.done = true;
}

//------------------------------------------------------------
//Type : fq_node_t — a parsed word query: a phrase, or AND / OR of nodes
//------------------------------------------------------------
struct fq_node_t
{
    int                      kind = 0;   // 0 phrase, 1 AND, 2 OR
    size_t                   phrase = 0; // index into the query's phrases
    std::vector<fq_node_t>   kids;
};

//------------------------------------------------------------
//Func : fq_parse
//the word queries RIG builds: "phrase", AND / OR (AND binds first, a space between phrases is AND), parentheses
//  in: q, i — position (in/out); phrases (out, appended)
// out: node; kind -1 on a syntax RIG does not build
//------------------------------------------------------------
fq_node_t fq_parse_or(const std::string & q, size_t & i, std::vector<std::vector<std::string>> & phrases);

void fq_space(const std::string & q, size_t & i)
{
    while (i < q.size() && q[i] == ' ')
        i++;
}

fq_node_t fq_parse_prim(const std::string & q, size_t & i, std::vector<std::vector<std::string>> & phrases)
{
    fq_node_t n;
    fq_space(q, i);
    if (i < q.size() && q[i] == '(')
    {
        i++;
        n = fq_parse_or(q, i, phrases);
        fq_space(q, i);
        if (i >= q.size() || q[i] != ')')
            n.kind = -1;
        else
            i++;
        return n;
    }
    if (i >= q.size() || q[i] != '"')
    {
        n.kind = -1;
        return n;
    }
    const size_t e = q.find('"', i + 1);
    if (e == std::string::npos)
    {
        n.kind = -1;
        return n;
    }
    n.phrase = phrases.size();
    phrases.push_back(fts_tokens(q.data() + i + 1, e - i - 1));
    i = e + 1;
    return n;
}

fq_node_t fq_parse_and(const std::string & q, size_t & i, std::vector<std::vector<std::string>> & phrases)
{
    fq_node_t n;
    n.kind = 1;
    for (;;)
    {
        fq_node_t k = fq_parse_prim(q, i, phrases);
        if (k.kind < 0)
            return k;
        n.kids.push_back(std::move(k));
        fq_space(q, i);
        if (q.compare(i, 4, "AND ") == 0)
            i += 4;
        else if (i >= q.size() || q[i] == ')' || q.compare(i, 3, "OR ") == 0)
            break;
    }
    return n.kids.size() == 1 ? n.kids[0] : n;
}

fq_node_t fq_parse_or(const std::string & q, size_t & i, std::vector<std::vector<std::string>> & phrases)
{
    fq_node_t n;
    n.kind = 2;
    for (;;)
    {
        fq_node_t k = fq_parse_and(q, i, phrases);
        if (k.kind < 0)
            return k;
        n.kids.push_back(std::move(k));
        fq_space(q, i);
        if (q.compare(i, 3, "OR ") != 0)
            break;
        i += 3;
    }
    return n.kids.size() == 1 ? n.kids[0] : n;
}

//------------------------------------------------------------
//Func : phrase_rows
//rows holding a phrase and how often (the tokens at consecutive positions)
//  in: w; ph — tokens
// out: (row, frequency) in row order; empty when a token is unknown
//------------------------------------------------------------
std::vector<std::pair<uint32_t, uint32_t>> phrase_rows(const words_t & w, const std::vector<std::string> & ph)
{
    std::vector<std::pair<uint32_t, uint32_t>> out;
    if (ph.empty())
        return out;
    std::vector<const words_t::term_t *> t;
    for (const std::string & s : ph)
    {
        auto it = w.terms.find(s);
        if (it == w.terms.end())
            return out;
        t.push_back(&it->second);
    }
    if (t.size() == 1)
    {
        out.reserve(t[0]->post.size());
        for (const words_t::post_t & p : t[0]->post)
            out.push_back({ p.row, p.tf });
        return out;
    }
    std::vector<size_t> at(t.size(), 0);
    for (const words_t::post_t & p0 : t[0]->post)
    {
        bool all = true;
        std::vector<const words_t::post_t *> ps(t.size(), &p0);   // [0] stays p0, the others are set below
        for (size_t j = 1; j < t.size() && all; j++)
        {
            const std::vector<words_t::post_t> & v = t[j]->post;
            while (at[j] < v.size() && v[at[j]].row < p0.row)
                at[j]++;
            all = at[j] < v.size() && v[at[j]].row == p0.row;
            if (all)
                ps[j] = &v[at[j]];
        }
        if (!all)
            continue;
        uint32_t f = 0;
        for (uint32_t a = 0; a < p0.tf; a++)
        {
            const uint32_t start = t[0]->pos[p0.first + a];
            bool m = true;
            for (size_t j = 1; j < t.size() && m; j++)
            {
                const uint32_t * b = t[j]->pos.data() + ps[j]->first;
                m = std::binary_search(b, b + ps[j]->tf, start + QML_CAST(uint32_t, j));
            }
            f += m ? 1 : 0;
        }
        if (f)
            out.push_back({ p0.row, f });
    }
    return out;
}

//------------------------------------------------------------
//Func : fq_match
//whether a row matches a node, from the phrases it has
//  in: n; has — bit j set when the row holds phrase j
// out: match
//------------------------------------------------------------
bool fq_match(const fq_node_t & n, uint64_t has)
{
    if (n.kind == 0)
        return (has >> n.phrase) & 1;
    for (const fq_node_t & k : n.kids)
        if (fq_match(k, has) != (n.kind == 1))
            return n.kind != 1;
    return n.kind == 1;
}

//------------------------------------------------------------
//Type : scope_t — one user's rows in memory (vectors, sign-bit codes, mem_id index)
//------------------------------------------------------------
struct scope_t
{
    std::mutex                              mu;
    std::vector<qml_rig_row_t>           rows;
    std::vector<float>                      vecs;
    std::vector<uint64_t>                   codes;     // k_code_words per row
    std::vector<uint8_t>                    has;       // 1 = the row has its vector (0: put without one, vecs / codes zero)
    size_t                                  n_vec = 0; // rows with a vector
    std::unordered_map<int64_t, size_t>     index;     // mem_id -> row
    int64_t                                 last_id = 0;
    uint64_t                                bytes = 0;
    uint64_t                                last_use = 0;
    float                                   threshold = -1.0f; // relevance threshold measured on the rows (gate_of)
    size_t                                  measured = 0;      // rows when it was measured
    words_t                                 words;             // word index of the rows (cached scopes)
};

//------------------------------------------------------------
//Func : set_vec
//a row's vector and sign-bit code
//  in: sc — scope; i — row (has no vector yet); v — D floats; D
// out: none
//------------------------------------------------------------
void set_vec(scope_t & sc, size_t i, const float * v, uint32_t D)
{
    memcpy(&sc.vecs[i * D], v, D * sizeof(float));
    uint64_t * c = &sc.codes[i * k_code_words];
    for (uint32_t k = 0; k < D && k < 64 * k_code_words; k++)
        if (v[k] > 0)
            c[k / 64] |= 1ull << (k % 64);
    sc.has[i] = 1;
    sc.n_vec++;
}

//------------------------------------------------------------
//Func : append_rows
//adds scanned rows to a scope, in the order of their ids: the rows with a vector and the rows put without one
//  in: sc — scope; mr, mv, n — rows with a vector; nr, n0 — rows without; D — dimension
// out: none
//------------------------------------------------------------
void append_rows(scope_t & sc, const qml_rig_row_t * mr, const float * mv, size_t n, const qml_rig_row_t * nr, size_t n0, uint32_t D)
{
    for (size_t i = 0, j = 0; i < n || j < n0;)
    {
        const bool vec = j == n0 || (i < n && mr[i].mem_id < nr[j].mem_id);
        const qml_rig_row_t & x = vec ? mr[i] : nr[j];
        const size_t at = sc.rows.size();
        sc.index[x.mem_id] = at;
        sc.rows.push_back(x);
        sc.last_id = std::max(sc.last_id, x.mem_id);
        sc.vecs.resize((at + 1) * D, 0.0f);
        sc.codes.resize((at + 1) * k_code_words, 0);
        sc.has.push_back(0);
        if (vec)
            set_vec(sc, at, mv + i * D, D);
        vec ? i++ : j++;
    }
    sc.bytes = sc.rows.size() * (sizeof(qml_rig_row_t) + D * sizeof(float) + k_code_words * 8 + 32);
}

//------------------------------------------------------------
//Func : nearest
//the highest cosine of a vector to the scope's rows (sign-bit prefilter above k_bits_from rows), one row left out
//  in: sc; q — vector; D; skip — row index left out (SIZE_MAX: none)
// out: cosine, -1 without rows
//------------------------------------------------------------
float nearest(const scope_t & sc, const float * q, uint32_t D, size_t skip)
{
    const size_t n = sc.rows.size();
    std::vector<size_t> cand;
    if (n > k_bits_from)
    {
        uint64_t qc[k_code_words] = {};
        for (uint32_t i = 0; i < D && i < 64 * k_code_words; i++)
            if (q[i] > 0)
                qc[i / 64] |= 1ull << (i % 64);
        std::vector<uint32_t> dist(n);
        qml_cpu_ops()->hamming_rows(sc.codes.data(), n, k_code_words, qc, dist.data());
        std::vector<std::pair<int, size_t>> h(n);
        for (size_t r = 0; r < n; r++)
            h[r] = { sc.has[r] ? QML_CAST(int, dist[r]) : INT_MAX, r };
        std::partial_sort(h.begin(), h.begin() + QML_CAST(long, k_bits_keep), h.end());
        for (size_t c = 0; c < k_bits_keep; c++)
            cand.push_back(h[c].second);
    }
    else
        for (size_t r = 0; r < n; r++)
            cand.push_back(r);
    float best = -1.0f;
    for (size_t r : cand)
    {
        if (r == skip || !sc.has[r])
            continue;
        best = std::max(best, QML_CAST(float, qml_cpu_ops()->dot_f32(&sc.vecs[r * D], q, D)));
    }
    return best;
}

//------------------------------------------------------------
//Func : gate_of
//a user's relevance threshold for conversation memory, measured with the unrelated questions of reference data
//(qml_knowledge): the closest any of them comes to a row. Measured again when the rows grew by an eighth. Fewer than 3 rows or no probes: none (every row ranks, as before)
//  in: sc (its mutex held); p; D
// out: none (sc.threshold, sc.measured)
//------------------------------------------------------------
void gate_of(scope_t & sc, const qml_rig_params_t * p, uint32_t D)
{
    const size_t n = sc.n_vec;   // rows with a vector
    if (!p->probes || p->n_probes < 4 || n < 3 || p->no_filter)
    {
        sc.threshold = -1.0f;
        return;
    }
    if (sc.measured && n < sc.measured + sc.measured / 8 + 1)
        return;
    std::vector<float> best(p->n_probes);
    for (uint32_t pi = 0; pi < p->n_probes; pi++)
        best[pi] = nearest(sc, p->probes + QML_CAST(size_t, pi) * D, D, SIZE_MAX);
    if (qml_env_flag(QML_ENV_RIG_TRACE, 0))
        for (uint32_t pi = 0; pi < p->n_probes; pi++)
            fprintf(stderr, "[rig] probe %u best %.3f\n", pi, QML_CAST(double, best[pi]));
    std::sort(best.begin(), best.end(), std::greater<float>());
    const float top = best[0], med = 0.5f * (best[(p->n_probes - 1) / 2] + best[p->n_probes / 2]);
    // a row must be closer to the question than any unrelated question comes to any row. Not the reference data's
    // threshold: how close rows come to one another says little here (a conversation repeats itself: hundreds of
    // near-identical turns put that side near 1), and the spread added above the highest put it at 0.83 where a
    // question about a fact reached 0.80 (a probe, "점심 메뉴 추천해 줘", is close to turns about lunch: 0.645;
    // "write a sentence about the sea" 0.386, the fact's record 0.80 to 0.89, the 5th row 0.43)
    sc.threshold = std::min(0.85f, std::max(0.30f, top));
    sc.measured = n;
    qml_log(QML_LOG_DEBUG, "rig", "%zu rows: unrelated questions reach %.3f (median %.3f), threshold %.3f", n, QML_CAST(double, top), QML_CAST(double, med), QML_CAST(double, sc.threshold));
}

//------------------------------------------------------------
//Func : refresh
//brings a scope up to the store: rows past the last cached one appended; then, when the store
//holds fewer rows than the cache (a session deleted), everything is read again
//  in: s — store; scope; D; sc — scope (its mutex held); words — keep the word index (cached scopes)
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t refresh(qml_store_t * s, uint64_t scope, uint32_t D, scope_t & sc, bool words)
{
    for (int pass = 0; pass < 2; pass++)
    {
        qml_rig_row_t * mr = nullptr, * nr = nullptr;
        float * mv = nullptr, * nv = nullptr;
        size_t n = 0, n0 = 0;
        const size_t had = sc.rows.size();
        const int64_t after = sc.last_id;
        if (words && had == 0)
            sc.words = words_t(), sc.words.ok = true;
        qml_status_t r = s->ops->rig_scan(s, scope, D, sc.last_id, &mr, &mv, &n);
        if (r == QML_OK && D)
            r = s->ops->rig_scan(s, scope, 0, sc.last_id, &nr, &nv, &n0);
        if (r == QML_OK)
            append_rows(sc, mr, mv, n, nr, n0, D);
        free(mr);
        free(mv);
        free(nr);
        free(nv);
        if (r != QML_OK)
            return r;
        // the new rows' words, from their text (all by one query: a store over the network) as qml_rig_lex makes the
        // stored lexical form; a row whose text cannot be read leaves the scope to the store's word search
        int64_t * tid = nullptr;
        char * texts = nullptr;
        size_t nt = 0;
        if (words && sc.words.ok && had < sc.rows.size() && s->ops->rig_texts(s, scope, after, &tid, &texts, &nt) != QML_OK)
            sc.words.ok = false;
        const char * t = texts;
        for (size_t i = had, k = 0; words && sc.words.ok && i < sc.rows.size(); i++)
        {
            for (; k < nt && tid[k] < sc.rows[i].mem_id; k++)   // rows of another dimension, put after the scan
                t += strlen(t) + 1;
            if (k == nt || tid[k] != sc.rows[i].mem_id)
            {
                sc.words.ok = false;
                break;
            }
            char * lex = qml_rig_lex(t, 0);
            words_add(sc.words, QML_CAST(uint32_t, i), lex ? lex : "");
            free(lex);
            if (sc.words.text.size() <= i)
                sc.words.text.resize(i + 1);
            sc.words.text[i] = t;
            sc.words.bytes += sc.words.text[i].size() + 32;
        }
        free(tid);
        free(texts);
        sc.bytes += sc.words.bytes;
        // rows with a vector and rows put without one, each against the store (a session deleted, a vector set elsewhere)
        int64_t count = 0, count0 = 0;
        r = s->ops->rig_count(s, scope, D, &count);
        if (r == QML_OK && D)
            r = s->ops->rig_count(s, scope, 0, &count0);
        if (r != QML_OK)
            return r;
        if ((QML_CAST(size_t, count) == sc.n_vec && QML_CAST(size_t, count0) == sc.rows.size() - sc.n_vec) || pass == 1)
            return QML_OK;
        sc.rows.clear();
        sc.vecs.clear();
        sc.codes.clear();
        sc.has.clear();
        sc.n_vec = 0;
        sc.index.clear();
        sc.last_id = 0;
        sc.words = words_t();
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : fill_vecs
//vectors of the candidate rows that were put without one (the engine leaves a turn's vector until the turn is a
//candidate: out of its session's context), k_fill_texts texts per embedding call; written to the store (rig_vec_put)
//and the scope. A row whose vector cannot be made or written leaves the candidates (the word search still has it)
//  in: s — store; e — embedder; sc — scope (its mutex held); cand — candidate rows (in / out); D
// out: none
//------------------------------------------------------------
void fill_vecs(qml_store_t * s, qml_embedder_t * e, scope_t & sc, std::vector<size_t> & cand, uint32_t D)
{
    constexpr size_t k_fill_texts = 64;
    std::vector<size_t> need;
    for (size_t i : cand)
        if (!sc.has[i])
            need.push_back(i);
    if (need.empty())
        return;
    for (size_t a = 0; s->ops->rig_vec_put && a < need.size(); a += k_fill_texts)
    {
        const size_t n = std::min(k_fill_texts, need.size() - a);
        std::vector<std::string> text(n);
        std::vector<const char *> ptr(n);
        std::vector<size_t> len(n);
        for (size_t k = 0; k < n; k++)
        {
            char * t = nullptr;
            if (sc.words.ok && need[a + k] < sc.words.text.size())   // read with the word index
                text[k] = sc.words.text[need[a + k]];
            else if (s->ops->rig_text(s, sc.rows[need[a + k]].mem_id, &t) == QML_OK && t)
                text[k] = t;
            free(t);
            ptr[k] = text[k].c_str();
            len[k] = text[k].size();
        }
        std::vector<float> v(n * D);
        if (qml_embed_texts(e, ptr.data(), len.data(), n, v.data()) != QML_OK)
            break;
        for (size_t k = 0; k < n; k++)
            if (s->ops->rig_vec_put(s, sc.rows[need[a + k]].mem_id, &v[k * D], D) == QML_OK)
                set_vec(sc, need[a + k], &v[k * D], D);
    }
    cand.erase(std::remove_if(cand.begin(), cand.end(), [&](size_t i) { return !sc.has[i]; }), cand.end());
}

//------------------------------------------------------------
//Func : words_rank
//rows matching a word query RIG builds (OR / AND of quoted phrases), scored with FTS5's bm25 (k1 1.2, b 0.75; the
//index's row count, document frequencies and mean length)
//  in: w — word index; R — rows that count (row numbers from R on are left out); fq — query
//  in: out (out) — (score, row) of every matching row, unordered
// out: false when the query is not one the index reads
//------------------------------------------------------------
bool words_rank(const words_t & w, size_t R, const char * fq, std::vector<std::pair<double, uint32_t>> & out)
{
    out.clear();
    const std::string q = fq ? fq : "";
    std::vector<std::vector<std::string>> ph;
    size_t i = 0;
    const fq_node_t root = fq_parse_or(q, i, ph);
    fq_space(q, i);
    if (root.kind < 0 || i != q.size() || ph.empty())
        return false;
    if (ph.size() > 64)
        return false;
    // scores summed phrase by phrase into one slot per row; which phrases a row has, as bits for the query's AND / OR
    const double N = QML_CAST(double, w.len.size()), avg = N > 0 ? QML_CAST(double, w.total) / N : 1.0;
    std::vector<double> score(R, 0.0);
    std::vector<uint64_t> mask(R, 0);
    std::vector<uint32_t> touched;
    std::vector<std::pair<uint32_t, uint32_t>> multi;
    for (size_t j = 0; j < ph.size(); j++)
    {
        const words_t::term_t * one = nullptr;
        size_t nj = 0;
        if (ph[j].size() == 1)
        {
            auto it = w.terms.find(ph[j][0]);
            one = it == w.terms.end() ? nullptr : &it->second;
            nj = one ? one->post.size() : 0;
        }
        else
        {
            multi = phrase_rows(w, ph[j]);
            nj = multi.size();
        }
        double idf = std::log((N - QML_CAST(double, nj) + 0.5) / (QML_CAST(double, nj) + 0.5));
        if (idf <= 0.0)
            idf = 1e-6;
        auto add = [&](uint32_t r, uint32_t tf) {
            if (r >= R)
                return;
            if (!mask[r])
                touched.push_back(r);
            mask[r] |= 1ull << j;
            const double f = tf, norm = 1.2 * (0.25 + 0.75 * QML_CAST(double, w.len[r]) / avg);
            score[r] += idf * f * 2.2 / (f + norm);
        };
        if (one)
            for (const words_t::post_t & p : one->post)
                add(p.row, p.tf);
        else if (ph[j].size() > 1)
            for (const auto & h : multi)
                add(h.first, h.second);
    }
    out.reserve(touched.size());
    for (uint32_t r : touched)
        if (fq_match(root, mask[r]))
            out.push_back({ score[r], r });
    return true;
}

//------------------------------------------------------------
//Func : words_query
//a word query RIG builds, answered from a scope's word index (words_rank); ties to the older row
//  in: sc — scope (its mutex held, words.ok); owner — session (0 = every row of the scope); fq — query; k
//  in: ids (out), n (out) — up to k mem_ids, best first
// out: false when the query is not one the index reads (the caller asks the store)
//------------------------------------------------------------
bool words_query(const scope_t & sc, uint64_t owner, const char * fq, int k, int64_t * ids, int * n)
{
    *n = 0;
    std::vector<std::pair<double, uint32_t>> hits;
    if (!words_rank(sc.words, sc.rows.size(), fq, hits))
        return false;
    std::vector<std::pair<double, int64_t>> sc_rows;
    sc_rows.reserve(hits.size());
    for (const auto & h : hits)
        if (!owner || sc.rows[h.second].owner_hash == owner)
            sc_rows.push_back({ h.first, sc.rows[h.second].mem_id });
    const size_t m = std::min<size_t>(sc_rows.size(), QML_CAST(size_t, std::max(k, 0)));
    std::partial_sort(sc_rows.begin(), sc_rows.begin() + QML_CAST(ptrdiff_t, m), sc_rows.end(), [](const auto & a, const auto & b) {
        return QML_FLOAT_NOT_EQ(a.first, b.first) ? a.first > b.first : a.second < b.second;
    });
    for (size_t j = 0; j < m; j++)
        ids[j] = sc_rows[j].second;
    *n = QML_CAST(int, m);
    return true;
}

//------------------------------------------------------------
//Func : lex_in
//the word search of a session: the scope's word index when it has one, else the store's FTS5
//  in: s — store; sc — the scope (NULL: none cached); scope; owner — session (0 = the whole scope); fq — query; k
//  in: ids (out), n (out)
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t lex_in(qml_store_t * s, const scope_t * sc, uint64_t scope, uint64_t owner, const char * fq, int k, int64_t * ids, int * n)
{
    if (sc && sc->words.ok && words_query(*sc, owner, fq, k, ids, n))
        return QML_OK;
    return s->ops->rig_lex_in(s, scope, owner, fq, k, ids, n);
}
} // namespace

//------------------------------------------------------------
//Type : qml_rig_cache — scopes kept in memory, LRU over a byte budget; a scope over the budget by itself is not kept (its
//selections read the store, as without a cache)
//------------------------------------------------------------
struct qml_rig_cache
{
    std::mutex                                              mu;
    uint64_t                                                max_bytes = 1ull << 30;
    uint64_t                                                tick = 0;
    std::unordered_map<uint64_t, std::shared_ptr<scope_t>>  map;
    std::unordered_set<uint64_t>                            over;   // scopes larger than the budget alone: not cached

    //------------------------------------------------------------
    //Func : qml_rig_cache::is_over
    //  in: scope
    // out: true when the scope was larger than the budget by itself (its selections run without the cache)
    //------------------------------------------------------------
    bool is_over(uint64_t scope)
    {
        std::lock_guard<std::mutex> g(mu);
        return over.count(scope) != 0;
    }

    //------------------------------------------------------------
    //Func : qml_rig_cache::get
    //  in: scope
    // out: the scope's entry (created empty)
    //------------------------------------------------------------
    std::shared_ptr<scope_t> get(uint64_t scope)
    {
        std::lock_guard<std::mutex> g(mu);
        std::shared_ptr<scope_t> & e = map[scope];
        if (!e)
            e = std::make_shared<scope_t>();
        e->last_use = ++tick;
        return e;
    }

    //------------------------------------------------------------
    //Func : qml_rig_cache::account
    //drops the least recently used other scopes while the cache is over its budget; the scope just refreshed is dropped too
    //when it alone is over the budget (it grew with every turn of its user and was never dropped: the memory of a long
    //running engine grew without end), and its later selections read the store (a reader holding it keeps its copy alive)
    //  in: scope — the scope just refreshed; sc — it
    // out: none
    //------------------------------------------------------------
    void account(uint64_t scope, const scope_t & sc)
    {
        std::lock_guard<std::mutex> g(mu);
        if (sc.bytes > max_bytes)
        {
            map.erase(scope);
            if (over.insert(scope).second)
                qml_log(QML_LOG_INFO, "rig", "scope %016llx: %zu rows, %.1f MiB in memory over the cache budget %.1f MiB: its selections read the store",
                        QML_CAST(unsigned long long, scope), sc.rows.size(), QML_CAST(double, sc.bytes) / 1048576.0, QML_CAST(double, max_bytes) / 1048576.0);
            return;
        }
        for (;;)
        {
            uint64_t total = 0;
            uint64_t victim = 0, oldest = UINT64_MAX;
            for (auto & kv : map)
            {
                total += kv.second->bytes;
                if (kv.first != scope && kv.second->last_use < oldest)
                {
                    oldest = kv.second->last_use;
                    victim = kv.first;
                }
            }
            if (total <= max_bytes || oldest == UINT64_MAX)
                return;
            qml_log(QML_LOG_DEBUG, "rig", "cache: scope %016llx dropped (least recently used, %.1f MiB; cache %.1f of %.1f MiB, %zu scopes)",
                    QML_CAST(unsigned long long, victim), QML_CAST(double, map[victim]->bytes) / 1048576.0, QML_CAST(double, total) / 1048576.0, QML_CAST(double, max_bytes) / 1048576.0, map.size());
            map.erase(victim);                              // a reader holding it keeps its copy alive
        }
    }
};

//------------------------------------------------------------
//Func : qml_rig_cache_create
//  in: max_bytes — memory budget (0 -> 1 GiB)
// out: cache
//------------------------------------------------------------
qml_rig_cache_t * qml_rig_cache_create(uint64_t max_bytes)
{
    qml_rig_cache * c = new qml_rig_cache;
    if (max_bytes)
        c->max_bytes = max_bytes;
    return c;
}

//------------------------------------------------------------
//Func : qml_rig_cache_destroy
//  in: c — cache (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_rig_cache_destroy(qml_rig_cache_t * c)
{
    delete c;
}

//------------------------------------------------------------
//Func : qml_rig_params_default
//  in: p (out) — parameters
// out: none
//------------------------------------------------------------
void qml_rig_params_default(qml_rig_params_t * p)
{
    memset(p, 0, sizeof *p);
    p->top_k = 5;
    p->lex_k = 30;
    p->user_chars = 600;
    p->answer_chars = 300;
    p->max_chars = 3000;
    p->live_cut = 1;
}

//------------------------------------------------------------
//Func : qml_rig_lex
//  in: text; as_query
// out: malloc'd lexical form / FTS5 query
//------------------------------------------------------------
char * qml_rig_lex(const char * text, int as_query)
{
    std::vector<std::string> t = terms_of(text ? text : "", as_query != 0);
    std::string o;
    for (size_t i = 0; i < t.size() && (!as_query || i < k_max_terms); i++)
    {
        if (!o.empty())
            o += as_query ? " OR " : " ";
        if (as_query)
        {
            o += '"';
            for (char c : t[i])
                if (c != '"')
                    o += c;
            o += '"';
        }
        else
            o += t[i];
    }
    return dup(o);
}

//------------------------------------------------------------
//Func : qml_text_idents
//  in: text
// out: malloc'd identifiers, one per line
//------------------------------------------------------------
char * qml_text_idents(const char * text)
{
    const std::unordered_set<std::string> s = idents_of(text ? text : "");
    std::vector<std::string> v(s.begin(), s.end());
    std::sort(v.begin(), v.end());
    std::string o;
    for (const std::string & x : v)
        o += (o.empty() ? "" : "\n") + x;
    return dup(o);
}

//------------------------------------------------------------
//Type : qml_words — a word index outside RIG's scopes (reference data, qml_knowledge)
//------------------------------------------------------------
struct qml_words
{
    words_t w;
};

//------------------------------------------------------------
//Func : qml_words_create
// out: empty index, NULL on allocation failure
//------------------------------------------------------------
qml_words_t * qml_words_create(void)
{
    qml_words_t * w = new (std::nothrow) qml_words_t();
    if (w)
        w->w.ok = true;
    return w;
}

//------------------------------------------------------------
//Func : qml_words_destroy
//  in: w (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_words_destroy(qml_words_t * w)
{
    delete w;
}

//------------------------------------------------------------
//Func : qml_words_add
//  in: w; lex — the next row's lexical form (qml_rig_lex)
// out: the row's number
//------------------------------------------------------------
uint32_t qml_words_add(qml_words_t * w, const char * lex)
{
    const uint32_t row = QML_CAST(uint32_t, w->w.len.size());
    words_add(w->w, row, lex ? lex : "");
    return row;
}

//------------------------------------------------------------
//Func : qml_words_find
//  in: w; fq — word query (qml_rig_lex as_query); k; rows, scores (out, k each) — best first, ties to the lower row
//  in: n (out)
// out: 0, -1 when the query is not one the index reads
//------------------------------------------------------------
int qml_words_find(const qml_words_t * w, const char * fq, uint32_t k, uint32_t * rows, double * scores, uint32_t * n)
{
    *n = 0;
    std::vector<std::pair<double, uint32_t>> hits;
    if (!words_rank(w->w, w->w.len.size(), fq, hits))
        return -1;
    const size_t m = std::min<size_t>(hits.size(), k);
    std::partial_sort(hits.begin(), hits.begin() + QML_CAST(ptrdiff_t, m), hits.end(), [](const auto & a, const auto & b) {
        return QML_FLOAT_NOT_EQ(a.first, b.first) ? a.first > b.first : a.second < b.second;
    });
    for (size_t j = 0; j < m; j++)
    {
        rows[j] = hits[j].second;
        scores[j] = hits[j].first;
    }
    *n = QML_CAST(uint32_t, m);
    return 0;
}

//------------------------------------------------------------
//Func : qml_rig_select
//  in: s, e, cache (NULL = scan the store each time), id, question, live_min_turn, skip, n_skip, p;
//  in: out (out), out_n (out)
// out: QML_OK, store / embedder errors
//------------------------------------------------------------
qml_status_t qml_rig_select(qml_store_t * s, qml_embedder_t * e, qml_rig_cache_t * cache, const qml_identity_t * id,
                            const char * question, int64_t live_min_turn, const int64_t * skip, size_t n_skip,
                            const qml_rig_params_t * p, qml_rig_hit_t * out, int * out_n)
{
    *out_n = 0;
    if (!question || !*question || !p->top_k)
        return QML_OK;
    const uint64_t scope = qml_identity_scope_hash(id);
    std::unordered_set<int64_t> skipped(skip, skip + n_skip);
    const auto t_a = std::chrono::steady_clock::now();
    auto ms = [&](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    double t_embed = 0, t_scan = 0, t_lex = 0, t_refresh = 0;
    // the scope's cached rows and word index, held for the whole selection (every word search below reads them)
    const uint32_t D = e ? qml_embedder_dim(e) : 0;
    std::shared_ptr<scope_t> sc;                              // cached rows of the scope, or a one-off scan
    std::unique_lock<std::mutex> sc_lock;
    if (e && cache && !cache->is_over(scope))
    {
        sc = cache->get(scope);
        sc_lock = std::unique_lock<std::mutex>(sc->mu);
        const qml_status_t r = refresh(s, scope, D, *sc, true);
        if (r != QML_OK)
            return r;
        t_refresh = ms(t_a);
    }
    // segments (p->segments): a question naming a counter's value with one segment (an address:
    // "shift 1" asked in shift 6) gets that segment's archived rows; one that changes a counter's value (the next job, the
    // next attempt) is a new instruction and gets none (the look-alike rows of earlier jobs went in at every job start:
    // 175 of 240 in the robot operation); any other question goes on below
    if (p->segments && p->session_only)
    {
        const std::vector<std::pair<std::string, std::string>> ql = labels_of(question);
        std::map<std::string, seg_list_t> g;                   // word of the question -> its segment starts
        for (const auto & l : ql)
            if (!g.count(l.first) && segments_of(s, id->hash, l.first, g[l.first]) != QML_OK)
                g[l.first] = seg_list_t();
        std::unordered_map<int64_t, seg_row_t> cand;
        for (const auto & l : ql)
        {
            const seg_list_t & w = g[l.first];
            const std::unordered_set<std::string> vals(w.value.begin(), w.value.end());
            if (vals.size() < 2 || std::count(w.value.begin(), w.value.end(), l.second) != 1)
                continue;
            const size_t i = QML_CAST(size_t, std::find(w.value.begin(), w.value.end(), l.second) - w.value.begin());
            const bool last = i + 1 == w.value.size();
            const int64_t t_end = last ? INT64_MAX : w.first_turn[i + 1];
            // the segment's rows: created from its start to the next start (turn numbers checked too)
            constexpr int k_segment_rows = 4096;
            std::vector<int64_t> ids(k_segment_rows), turns(k_segment_rows), cus(k_segment_rows);
            int n = 0;
            const qml_status_t r = s->ops->rig_time_rows(s, id->hash, w.first_us[i], last ? INT64_MAX : w.first_us[i + 1] - 1,
                                                         k_segment_rows, ids.data(), turns.data(), cus.data(), &n);
            if (r != QML_OK)
                return r;
            for (int k = 0; k < n; k++)
                if (turns[QML_CAST(size_t, k)] >= w.first_turn[i] && turns[QML_CAST(size_t, k)] < t_end && turns[QML_CAST(size_t, k)] < live_min_turn &&
                    !skipped.count(ids[QML_CAST(size_t, k)]))
                    cand[ids[QML_CAST(size_t, k)]] = { ids[QML_CAST(size_t, k)], turns[QML_CAST(size_t, k)], cus[QML_CAST(size_t, k)] };
        }
        if (!cand.empty())
        {
            // the segment's rows in the question's BM25 order (rows without a word of the question stay out); the word
            // search widens until it has every candidate or no more rows
            char * fq = qml_rig_lex(question, 1);
            std::vector<int64_t> ids;
            int n = 0;
            for (int k = QML_CAST(int, std::max<size_t>(64, 4 * cand.size())); fq && *fq; k *= 2)
            {
                ids.resize(QML_CAST(size_t, k));
                const qml_status_t r = lex_in(s, sc.get(), scope, id->hash, fq, k, ids.data(), &n);
                if (r != QML_OK)
                {
                    free(fq);
                    return r;
                }
                size_t got = 0;
                for (int i = 0; i < n; i++)
                    got += cand.count(ids[QML_CAST(size_t, i)]);
                if (n < k || got == cand.size())
                    break;
            }
            free(fq);
            for (int i = 0; i < n && *out_n < QML_CAST(int, p->segments); i++)
            {
                auto it = cand.find(ids[QML_CAST(size_t, i)]);
                if (it == cand.end())
                    continue;
                qml_rig_hit_t & h = out[(*out_n)++];
                memset(&h, 0, sizeof h);
                h.mem_id = it->second.mem_id;
                h.owner_hash = id->hash;
                h.created_us = it->second.created_us;
                h.turn_no = it->second.turn_no;
                h.score = -1.0f;
            }
            return QML_OK;
        }
        std::unordered_set<std::string> seen;
        for (const auto & l : ql)
            if (seen.insert(l.first).second)
            {
                const seg_list_t & w = g[l.first];
                if (!w.value.empty() && w.value.back() != l.second)
                    return QML_OK;
            }
    }
    std::unordered_map<int64_t, qml_rig_row_t> rows;
    std::unordered_map<int64_t, double> score;
    std::unordered_map<int64_t, size_t> rank_e, rank_l;       // place in the embedding / lexical list (live_cut)
    auto live = [&](const qml_rig_row_t & r) { return r.owner_hash == id->hash && r.turn_no >= live_min_turn; };
    auto excluded = [&](const qml_rig_row_t & r) {
        return skipped.count(r.mem_id) || ((!p->live_cut || p->skip_live) && live(r)) ||
               (p->session_only && r.owner_hash != id->hash);
    };
    size_t n_live = 0;                                         // rows of the context left out (skip_live)
    std::vector<int64_t> live_lex;                             // rows of the context the word index returned
    static const bool trace = qml_env_flag(QML_ENV_RIG_TRACE, 0) != 0;
    // entities (p->entities): the archived rows with one of the question's entities go in
    // before any ranking, the newest p->entities. In a long run of look-alike reports the row of "P-164" was ranked
    // out by the others, and the identifier rule (every number of the question) found no row once each message carried
    // its tick ("[tick 1880] ... P-164"): recurrence recall 76 / 107 (qml-router: the same lookup 5 -> 51 / 53)
    if (p->entities)
    {
        std::vector<qml_rig_row_t> got;
        for (const std::string & ent : entities_of(question))
        {
            const std::string fq = "\"" + ent + "\"";             // one phrase: the index splits "p-164" into p 164
            std::vector<int64_t> ids;
            int n = 0;
            for (int k = 64; k <= 65536; k *= 2)                    // rows in the context take places too: widened
            {
                ids.resize(QML_CAST(size_t, k));
                if (lex_in(s, sc.get(), scope, p->session_only ? id->hash : 0, fq.c_str(), k, ids.data(), &n) != QML_OK)
                    n = 0;
                if (n < k)
                    break;
            }
            for (int i = 0; i < n; i++)
            {
                qml_rig_row_t x;
                memset(&x, 0, sizeof x);
                x.mem_id = ids[QML_CAST(size_t, i)];
                char * t = nullptr;
                if (s->ops->rig_row(s, x.mem_id, &x.owner_hash, &x.turn_no, &x.created_us, &t) != QML_OK)
                    continue;
                free(t);
                if (excluded(x) || std::any_of(got.begin(), got.end(), [&](const qml_rig_row_t & g) { return g.mem_id == x.mem_id; }))
                    continue;
                got.push_back(x);
            }
        }
        if (!got.empty())
        {
            std::sort(got.begin(), got.end(), [](const qml_rig_row_t & a, const qml_rig_row_t & b) {
                return a.turn_no != b.turn_no ? a.turn_no > b.turn_no : a.mem_id > b.mem_id;
            });
            got.resize(std::min<size_t>(got.size(), p->entities));
            std::reverse(got.begin(), got.end());              // oldest first, as RIG puts records in
            for (const qml_rig_row_t & x : got)
            {
                qml_rig_hit_t & h = out[(*out_n)++];
                memset(&h, 0, sizeof h);
                h.mem_id = x.mem_id;
                h.owner_hash = x.owner_hash;
                h.created_us = x.created_us;
                h.turn_no = x.turn_no;
                h.score = -1.0f;
                if (trace)
                    fprintf(stderr, "[rig] entity row turn %lld\n", QML_CAST(long long, x.turn_no));
            }
            return QML_OK;
        }
    }
    // 1. embedding rank (the scan first: a user without rows costs no embedding)
    std::vector<float> q;                                     // the question's vector
    if (e && !sc)
    {
        sc = std::make_shared<scope_t>();
        sc_lock = std::unique_lock<std::mutex>(sc->mu);
        const qml_status_t r = refresh(s, scope, D, *sc, false);
        if (r != QML_OK)
            return r;
    }
    if (e && p->lexical_only)
    {
        // the rows' owners and turns (live rows), no vectors ranked
        sc->threshold = -1.0f;
        for (size_t i = 0; i < sc->rows.size(); i++)
            if (excluded(sc->rows[i]) && p->skip_live && live(sc->rows[i]))
                n_live++;
    }
    else if (e)
    {
        if (cache)
            cache->account(scope, *sc);
        t_scan = ms(t_a);
        std::vector<size_t> cand;
        cand.reserve(sc->rows.size());
        bool outside = false;
        for (size_t i = 0; i < sc->rows.size(); i++)
            if (!excluded(sc->rows[i]))
            {
                cand.push_back(i);
                outside |= !live(sc->rows[i]);
            }
            else if (p->skip_live && live(sc->rows[i]))
                n_live++;
        // no candidate at all: no embedding (it runs one question at a time and made concurrent turns wait,
        // chat_check users). Live rows are candidates too (live_cut): a conversation wholly in the context still has
        // its matching turns put next to the question; returning here whenever nothing was outside the context kept
        // every long-context model (no TAWT yet) from any record (the memory test across models, Llama-3.1-8B 16 of 30)
        if (cand.empty() || (!p->live_cut && !outside))
            return QML_OK;
        // the candidates put without a vector get theirs now; the relevance threshold is measured on rows with one
        fill_vecs(s, e, *sc, cand, D);
        if (cand.empty())
            return QML_OK;
        gate_of(*sc, p, D);
        q.assign(D, 0.0f);
        const auto t_b = std::chrono::steady_clock::now();
        const qml_status_t r = qml_embed_text(e, question, strlen(question), q.data());
        t_embed = ms(t_b);
        if (r != QML_OK)
            return r;
        if (cand.size() > k_bits_from)
        {
            // sign-bit codes: Hamming distance picks k_bits_keep candidates for the cosine
            // (50K rows 7.8 ms vs 45 ms for every cosine, top 5 equal 250/250)
            uint64_t qc[k_code_words] = {};
            for (uint32_t i = 0; i < D && i < 64 * k_code_words; i++)
                if (q[i] > 0)
                    qc[i / 64] |= 1ull << (i % 64);
            // candidates are the scope's rows in order but for a few left out: all rows at once, then picked
            std::vector<uint32_t> dist(sc->rows.size());
            qml_cpu_ops()->hamming_rows(sc->codes.data(), sc->rows.size(), k_code_words, qc, dist.data());
            std::vector<std::pair<int, size_t>> h(cand.size());
            for (size_t c = 0; c < cand.size(); c++)
                h[c] = { QML_CAST(int, dist[cand[c]]), cand[c] };
            std::partial_sort(h.begin(), h.begin() + QML_CAST(long, k_bits_keep), h.end());
            cand.clear();
            for (size_t c = 0; c < k_bits_keep; c++)
                cand.push_back(h[c].second);
        }
        std::vector<std::pair<double, size_t>> cos;
        cos.reserve(cand.size());
        for (size_t i : cand)
        {
            cos.push_back({ qml_cpu_ops()->dot_f32(&sc->vecs[i * D], q.data(), D), i });
        }
        std::sort(cos.begin(), cos.end(), [&](const auto & a, const auto & b) {
            return QML_FLOAT_NOT_EQ(a.first, b.first) ? a.first > b.first : sc->rows[a.second].mem_id > sc->rows[b.second].mem_id;
        });
        if (trace && !cos.empty())
            fprintf(stderr, "[rig] question best %.3f, 5th %.3f, median %.3f (threshold %.3f): %.60s\n", cos[0].first,
                    cos[std::min<size_t>(4, cos.size() - 1)].first, cos[cos.size() / 2].first, QML_CAST(double, sc->threshold), question);
        for (size_t r2 = 0; r2 < cos.size(); r2++)
        {
            const qml_rig_row_t & x = sc->rows[cos[r2].second];
            rows[x.mem_id] = x;
            score[x.mem_id] += 1.0 / (k_rrf + QML_CAST(double, r2) + 1.0);
            rank_e[x.mem_id] = r2;
        }
    }
    // 2. lexical rank (rows without a vector come in here too). lexical_only: every word of the question, as the
    // qml-router recall (an FTS5 OR-query of the turn's text, no question words dropped): a short bulletin scores on
    // its function words too, which is how the qml-router run reached its paraphrase questions
    std::string all_words;
    if (p->lexical_only)
    {
        std::unordered_set<std::string> seen;
        for (const std::string & w : terms_of(question, false))
            if (seen.insert(w).second && seen.size() <= 64)
                all_words += (all_words.empty() ? "\"" : " OR \"") + w + "\"";
    }
    const auto t_c = std::chrono::steady_clock::now();
    char * fq = qml_rig_lex(question, 1);
    const std::string q_words = fq ? fq : "";                 // the question's words (OR), for the identifier query's order
    if (p->lexical_only && !all_words.empty())
    {
        free(fq);
        fq = dup(all_words);
    }
    if (fq && *fq)
    {
        // the context's rows come back from the word index too and are dropped below: asked for on top of lex_k, so
        // they do not take the places of archived rows (a memory test: 300 questions of one form in the context).
        // session_only: the word index is searched inside the session (the index is tagged by scope; a scope-wide
        // top-k was filled by 200 kept question rows of an older session, H200, and the session got no row)
        const size_t lex_k = p->lex_k + std::min<size_t>(n_live, 1024);
        std::vector<int64_t> ids(lex_k);
        int n = 0;
        if (lex_in(s, sc.get(), scope, p->session_only ? id->hash : 0, fq, QML_CAST(int, lex_k), ids.data(), &n) == QML_OK)
        {
            int rank = 0;
            for (int i = 0; i < n; i++)
            {
                const int64_t mid = ids[QML_CAST(size_t, i)];
                if (!rows.count(mid))
                {
                    qml_rig_row_t x;
                    memset(&x, 0, sizeof x);
                    x.mem_id = mid;
                    if (sc)
                    {
                        auto it = sc->index.find(mid);
                        if (it == sc->index.end())
                            continue;                       // another dimension, or gone
                        x = sc->rows[it->second];
                        if (excluded(x))
                        {
                            if (p->skip_live && live(x))
                                live_lex.push_back(mid);
                            continue;
                        }
                    }
                    else if (skipped.count(mid) || p->session_only)
                        continue;                           // BM25 only: owner / turn unknown here
                    rows[mid] = x;
                }
                score[mid] += 1.0 / (k_rrf + QML_CAST(double, rank) + 1.0);
                rank_l[mid] = QML_CAST(size_t, rank);
                rank++;
            }
        }
    }
    free(fq);
    // 2b. rows with every identifier of the question (an AND query of them: "하늘12"), ranked in first. Questions of
    // one form asked before (answered from memory: the user's text alone) share the form's words and filled the word
    // and meaning lists once the window had archived them (the memory test with questions and answers kept, Qwen3-30B:
    // from question 253 the fact's row was in neither list, five other names' questions went in, 421 / 500); with
    // the fact's row in the list the identifier rule below leaves the others out. Only rows missing from both lists are
    // added (a row the lists have keeps its score: raised here, the same name's other turns passed the fused-score cut
    // and went in next to a fact of the context, and the model answered another name's code: the standard memory test
    // 1,997 / 2,000), and a row only this query found goes in only above the relevance threshold
    std::unordered_set<int64_t> id_only;                       // rows found by the identifier query alone
    int64_t id_best = -1;                                      // the identifier query's best row
    bool id_best_listed = false;                               // ... found in the embedding or word list already
    const std::unordered_set<std::string> qid_terms = idents_of(question);
    if (!qid_terms.empty() && !p->no_filter)
    {
        std::string iq;
        for (const std::string & t : qid_terms)
        {
            iq += iq.empty() ? "\"" : " \"";
            for (char c : t)
                if (c != '"')
                    iq += c;
            iq += '"';
        }
        // ordered by the question's words too (its best row is the fact asked about, id_best below): on the identifier
        // alone bm25 put short rows first and the fact ("온유10 프로젝트의 배포 키는 EGR82Z로 정했습니다", longer by its
        // code) came 70th of the 71 rows with "온유10"
        if (!q_words.empty())
            iq = "(" + iq + ") AND (" + q_words + ")";
        const size_t id_k = 16 + std::min<size_t>(n_live, 1024);
        std::vector<int64_t> ids(id_k);
        int n = 0;
        if (lex_in(s, sc.get(), scope, p->session_only ? id->hash : 0, iq.c_str(), QML_CAST(int, id_k), ids.data(), &n) == QML_OK)
        {
            int rank = 0;
            for (int i = 0; i < n; i++)
            {
                const int64_t mid = ids[QML_CAST(size_t, i)];
                if (sc && id_best < 0 && sc->index.count(mid) && !skipped.count(mid))
                {
                    id_best = mid;
                    id_best_listed = rows.count(mid) != 0;
                }
                if (rows.count(mid) || !sc)
                    continue;                                   // in a list already (its place stays); no cache: owner unknown
                auto it = sc->index.find(mid);
                if (it == sc->index.end())
                    continue;
                const qml_rig_row_t & x = sc->rows[it->second];
                if (excluded(x))
                {
                    if (p->skip_live && live(x))
                        live_lex.push_back(mid);
                    continue;
                }
                rows[mid] = x;
                id_only.insert(mid);
                score[mid] += 1.0 / (k_rrf + QML_CAST(double, rank) + 1.0);
                rank_l[mid] = QML_CAST(size_t, rank);
                rank++;
            }
        }
    }
    t_lex = ms(t_c);
    if (trace)
        fprintf(stderr, "[rig] refresh %.2f ms, embed %.2f ms, scan %.2f ms (%zu rows), lex %.2f ms, total %.2f ms\n", t_refresh, t_embed, t_scan,
                rows.size(), t_lex, ms(t_a));
    // 3. fused order, ties to the newer row
    std::vector<int64_t> order;
    for (const auto & kv : score)
        order.push_back(kv.first);
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return QML_FLOAT_NOT_EQ(score[a], score[b]) ? score[a] > score[b] : a > b;
    });
    // place of a row in the embedding / lexical list (SIZE_MAX: not in it)
    auto place = [](const std::unordered_map<int64_t, size_t> & m, int64_t rid) {
        auto it = m.find(rid);
        return it == m.end() ? SIZE_MAX : it->second;
    };
    // words of the question a row has (question words left out), read for the rows compared below
    const std::vector<std::string> qterms = terms_of(question, true);
    std::unordered_map<int64_t, std::unordered_set<std::string>> words, idents;
    std::unordered_map<int64_t, size_t> nterms;                // the row's words in all
    std::unordered_map<int64_t, bool> answered;                // the row has an assistant part
    std::unordered_map<int64_t, bool> same_text;               // the row is the question's text alone
    std::unordered_map<int64_t, bool> same_user;               // the row's user text is the question's, answered or not
    std::unordered_map<int64_t, std::unordered_set<std::string>> units;   // the row's numbers with their units (units_of)
    std::unordered_map<int64_t, bool> asks;                    // a question kept without an answer (answered from memory)
    // the question as the row checks compare it: without spaces; and lower case without line breaks and tabs
    std::string q_nospace = question, q_user;
    q_nospace.erase(std::remove(q_nospace.begin(), q_nospace.end(), ' '), q_nospace.end());
    q_user = q_nospace;
    q_user.erase(std::remove_if(q_user.begin(), q_user.end(), [](char c) { return c == '\n' || c == '\t' || c == '\r'; }), q_user.end());
    for (char & c : q_user)
        c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
    double t_rows = 0;                                        // time reading and parsing compared rows (trace)
    size_t n_rows_read = 0;
    auto words_of = [&](int64_t rid) -> const std::unordered_set<std::string> * {
        auto it = words.find(rid);
        if (it != words.end())
            return &it->second;
        const auto t_w = std::chrono::steady_clock::now();
        n_rows_read++;
        struct add_t
        {
            double & acc;
            std::chrono::steady_clock::time_point t;
            ~add_t() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
        } add_w{ t_rows, t_w };
        // the cached scope's row (its checks made once and kept), else the store's text
        words_t::info_t local;
        const words_t::info_t * ri = nullptr;
        if (sc && sc->words.ok)
        {
            auto ct = sc->index.find(rid);
            if (ct != sc->index.end() && ct->second < sc->words.text.size())
            {
                std::vector<words_t::info_t> & inf = sc->words.info;
                if (inf.size() <= ct->second)
                    inf.resize(ct->second + 1);
                if (!inf[ct->second].done)
                {
                    row_info(sc->words.text[ct->second].c_str(), inf[ct->second]);
                    sc->words.bytes += 64 * (inf[ct->second].terms.size() + 4) + sc->words.text[ct->second].size();
                }
                ri = &inf[ct->second];
            }
        }
        if (!ri)
        {
            uint64_t oh = 0;
            int64_t tn = 0;
            int64_t cu = 0;
            char * text = nullptr;
            if (s->ops->rig_row(s, rid, &oh, &tn, &cu, &text) != QML_OK || !text)
                return nullptr;
            row_info(text, local);
            free(text);
            ri = &local;
        }
        idents[rid] = ri->idents;
        nterms[rid] = ri->terms.size();   // distinct: Korean terms repeat ("회사" twice)
        answered[rid] = ri->answered;
        // the user's text alone equal to the question: the question asked before (compared without spaces)
        same_text[rid] = !ri->answered && ri->u == q_nospace;
        same_user[rid] = !ri->uu.empty() && ri->uu == q_user;
        units[rid] = ri->units;
        asks[rid] = ri->asks;
        std::unordered_set<std::string> mine;
        for (const std::string & w : qterms)
            if (ri->terms.count(w))
                mine.insert(w);
        return &(words[rid] = mine);
    };
    // identifiers of the question: its words with a number (a name's number, a code, a room, a year: "아라1", "EPH9DU",
    // "2024"). When some row has one, a row with none is about another one of the same form ("해솔5" for a question
    // about "해솔2") or about something else: left out. The meaning cannot tell such names apart, and next to the right
    // record the model took the other's code or mixed two (the memory test: another person's code answered, a code cut
    // short; a value that changed answered as a blend of old and new among unrelated turns). A row of the same one
    // stays, also when its value changed (both go in; the block says to follow the newer). A question without one:
    // as before
    const std::unordered_set<std::string> qids = idents_of(question), qunits = units_of(question);
    // every identifier of the question (a date is three: "2021년 5월 11일" -> 2021, 5, 11): with any one enough, a record of
    // another day sharing the month or the day number stood next to the question and the model took its value over
    // the fact it had, and repeated it when asked again (a memory test with dates, Llama-3.3-70B 101 / 120, Llama-3.1-8B
    // forget 405 / 433: the misses were other days' values)
    auto has_id = [&](int64_t rid) {
        if (!words_of(rid))
            return false;
        const std::unordered_set<std::string> & w = idents[rid];
        for (const std::string & t : qids)
            if (!w.count(t))
                return false;
        return true;
    };
    // every number of the question with its unit too (units_of): the identifier rule alone took "강릉의 2026년 10월 1일
    // 풍속은?" for the fact of a question about 10월 10일 (H200 weather data, 20,000 turns with the questions kept, question
    // 14: nothing went in, the model said there was no record or made one up, gpt-oss-20b and Llama-3.2-3B)
    auto has_units = [&](int64_t rid) {
        if (!words_of(rid))
            return false;
        const std::unordered_set<std::string> & u = units[rid];
        for (const std::string & t : qunits)
            if (!u.count(t))
                return false;
        return true;
    };
    // a question kept without its answer (a turn answered from memory joins with the user's text only) says no fact
    auto is_ask = [&](int64_t rid) { return words_of(rid) && asks[rid]; };
    // the same question asked before: a turn answered from memory joins with the user's text only (commit_turn), so
    // its row is the question itself without an answer. Once archived it is the closest row to the question again, has
    // its identifier, and set the gate for the fact's row while saying nothing (memory tests through the web UI:
    // "가람6 프로젝트의 배포 키는 무엇인가요?" injected alone, the model answered that the key was not given). Such a
    // row counts for nothing here and goes last
    auto same_q = [&](int64_t rid) {
        if (!words_of(rid) || answered[rid])
            return false;
        if (same_text[rid])
            return true;
        for (const std::string & t : idents[rid])               // a value of its own ("WJC3LK", "7.8m"): a statement
            if (!qids.count(t))
                return false;
        return nterms[rid] <= words[rid].size() + 2;
    };
    // the fact asked about still in the context: a row of the context with the question's identifier (not the question
    // itself asked before) anchors the identifier rule as a row outside would, without going in itself. TAWT logic puts
    // nothing of the context next to the question, and without the anchor rows of the same form about others went in
    // and the model took their value over the fact it had (a memory test, Llama-3.3-70B: "라온4 팀의 출입 코드"
    // answered with 찬솔4's code, 6 of 6 misses). With the anchor those rows stay out, and nothing goes in: the answer
    // is in the context
    bool id_rows = false;
    if (p->live_cut && !p->no_filter && !qids.empty())
    {
        for (const auto & kv : rank_l)                         // a row with the identifier is in the word list
            if (!same_q(kv.first) && !is_ask(kv.first) && (id_rows = has_id(kv.first) && has_units(kv.first)))
                break;
        for (size_t i = 0; !id_rows && i < live_lex.size(); i++)
            if (!same_q(live_lex[i]) && !is_ask(live_lex[i]) && has_id(live_lex[i]) && has_units(live_lex[i]))
            {
                id_rows = true;
                if (trace)
                    fprintf(stderr, "[rig] the fact asked about is in the context (turn %lld): rows about others stay out\n",
                            QML_CAST(long long, sc->rows[sc->index[live_lex[i]]].turn_no));
            }
    }
    // the question's cosine to a row (-1 without its vector)
    auto cos_of = [&](int64_t rid) {
        if (!sc || q.size() != D)
            return -1.0f;
        auto it = sc->index.find(rid);
        if (it == sc->index.end() || !sc->has[it->second])
            return -1.0f;
        return QML_CAST(float, qml_cpu_ops()->dot_f32(&sc->vecs[it->second * D], q.data(), D));
    };
    // some row with an identifier of the question is also close enough
    bool id_close = false;
    if (id_rows && sc && sc->threshold >= 0.0f)
        for (const auto & kv : rank_l)
            if (!same_q(kv.first) && has_id(kv.first) && cos_of(kv.first) >= sc->threshold && (id_close = true))
                break;
    // the identifier query's best row (every identifier of the question, most of its words: the fact asked about) found
    // in a list already gets the identifier query's first place too. Kept as it was, it stood behind the same name's rows
    // about other things that only the identifier query found (places 0, 1, 2 of that query), one of them went in, and the
    // fused-score cut left the fact out (the memory test 20,000 turns with the questions and answers kept, ctx 8192, Qwen4
    // UD-Q4_K_XL on the RTX 4070 Laptop: the fact 22nd to 134th in the embedding list only, the archived questions of its
    // form on top; 494 / 500, every miss so). Only this row: raising every listed row put the same name's other turns in
    // next to a fact of the context (the standard memory test 1,997 / 2,000, above). A question asked before is not raised
    if (id_best >= 0 && id_best_listed && rows.count(id_best) && !same_q(id_best) && !is_ask(id_best))
    {
        score[id_best] += 1.0 / (k_rrf + 1.0);
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            return QML_FLOAT_NOT_EQ(score[a], score[b]) ? score[a] > score[b] : a > b;
        });
        if (trace)
            fprintf(stderr, "[rig] the identifier query's best row (turn %lld) is in a list: raised to its first place\n",
                    QML_CAST(long long, rows[id_best].turn_no));
    }
    // the same message as the question (keep_same_text off): out before anything is taken, also out of the score the
    // others are measured against below (its old answer belongs to another moment)
    if (!p->keep_same_text)
        order.erase(std::remove_if(order.begin(), order.end(), [&](int64_t rid) {
                        const bool dst_out = words_of(rid) && same_user[rid];
                        if (dst_out && trace)
                            fprintf(stderr, "[rig] row turn %lld: the question's text itself, left out\n", QML_CAST(long long, rows[rid].turn_no));
                        return dst_out;
                    }), order.end());
    std::stable_partition(order.begin(), order.end(), [&](int64_t rid) { return !same_q(rid); });
    // a live turn that matches goes in as a record too, in front of the question: the model finds a fact among dozens
    // of the same form in its context unreliably (the memory test, Qwen3-30B: another person's code of the same sentence
    // form answered; llama.cpp the same) and reliably when the line is next to the question (archived facts, injected so:
    // 47 / 47). Not the session's last exchange: it stands right before the question already
    int64_t last_live = 0;
    if (p->live_cut && sc)
        for (const qml_rig_row_t & r : sc->rows)
            if (live(r))
                last_live = std::max(last_live, r.turn_no);
    // the fact asked about in the context: the identifier query's best row (every identifier of the question, most of
    // its words) is a live turn. The same name's rows about other things stay out: nothing goes in (skip_live, TAWT
    // logic) or the fact alone, in front of the question (not the last exchange: it stands there already). The old
    // anchor above took any row with the identifier, these rows too, and they went in next to the fact of the context;
    // the model answered a made-up code (B200 real path, Qwen3-30B, 20,000 turns with the questions and answers kept,
    // question 199: 199 / 200; the same request with RIG off answered the fact)
    if (p->live_cut && !p->no_filter && sc && id_best >= 0)
    {
        const qml_rig_row_t & x = sc->rows[sc->index[id_best]];
        if (live(x) && has_id(id_best) && has_units(id_best) && !same_q(id_best) && !is_ask(id_best))
        {
            if (trace)
                fprintf(stderr, "[rig] the fact asked about is in the context (turn %lld): %s\n", QML_CAST(long long, x.turn_no),
                        (p->skip_live && !p->live_fact) || x.turn_no >= last_live ? "nothing goes in" : "only it goes in");
            if ((!p->skip_live || p->live_fact) && x.turn_no < last_live)
            {
                qml_rig_hit_t & h = out[(*out_n)++];
                memset(&h, 0, sizeof h);
                h.mem_id = x.mem_id;
                h.owner_hash = x.owner_hash;
                h.created_us = x.created_us;
                h.turn_no = x.turn_no;
                h.score = rows.count(x.mem_id) ? QML_CAST(float, score[x.mem_id]) : 0.0f;
            }
            return QML_OK;
        }
    }
    for (size_t i = 0; i < order.size() && *out_n < QML_CAST(int, p->top_k); i++)
    {
        const qml_rig_row_t & x = rows[order[i]];
        if (live(x) && (x.turn_no >= last_live || p->skip_live))
            continue;                                          // TAWT logic: what is in the context is not injected again
        if (same_q(order[i]) || is_ask(order[i]))
            continue;                                          // a question asked before, without its answer: says nothing
        // far below the best row in the fused score: a row in one list only (1 / 62) against one in both (2 / 61) is
        // left out; two rows the lists disagree on both stay. With a fixed count the 2nd to 5th rows were records of
        // other days of the same year, and the model took their values (a memory test with dates, Llama-3.1-8B
        // 9 misses, all with 2 to 4 such rows next to the record)
        if (*out_n > 0 && score[order[i]] < 0.7 * score[order[0]])
            break;
        if (trace)
            fprintf(stderr, "[rig] row turn %lld%s%s, cosine %.3f (threshold %.3f), identifier %d, embedding place %zd, word place %zd\n",
                    QML_CAST(long long, x.turn_no), live(x) ? " (live)" : "", same_q(order[i]) ? " (the question itself)" : "", QML_CAST(double, cos_of(x.mem_id)),
                    QML_CAST(double, sc ? sc->threshold : -1.0f), QML_CAST(int, has_id(order[i])),
                    QML_CAST(ssize_t, place(rank_e, x.mem_id)), QML_CAST(ssize_t, place(rank_l, x.mem_id)));
        // only a row that goes in can leave another out (what replaces it is shown); better in both lists: earlier in
        // the fused order, so among the rows taken already
        if (id_rows && !has_id(order[i]))
            continue;
        // the user's relevance threshold (gate_of): a row the question is not close to stays out (a request about
        // something else - "write a sentence about the sea" - got five unrelated records and the block's "say you do
        // not know" made the model answer "I don't know."). A row with an identifier of the question stays below it
        // only while no row with one passes it: otherwise turns about the same one but something else went in after
        // the value asked for (newest last: one of them stood next to the question and the model took the old value)
        if (p->live_cut && sc && sc->threshold >= 0.0f && q.size() == D && (!(id_rows && !id_close && has_id(order[i])) || id_only.count(order[i])) &&
            cos_of(x.mem_id) < sc->threshold)
            continue;
        if (trace)
            fprintf(stderr, "[rig] hit turn %lld%s, embedding place %zd, word place %zd\n", QML_CAST(long long, x.turn_no), live(x) ? " (live)" : "",
                    QML_CAST(ssize_t, place(rank_e, x.mem_id)), QML_CAST(ssize_t, place(rank_l, x.mem_id)));
        qml_rig_hit_t & h = out[(*out_n)++];
        memset(&h, 0, sizeof h);
        h.mem_id = x.mem_id;
        h.owner_hash = x.owner_hash;
        h.created_us = x.created_us;
        h.turn_no = x.turn_no;
        h.score = QML_CAST(float, score[x.mem_id]);
    }
    if (trace)
        fprintf(stderr, "[rig] rows read %zu in %.2f ms, selection %.2f ms\n", n_rows_read, t_rows, ms(t_a));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_rig_block_header
// out: the first line of every records block
//------------------------------------------------------------
const char * qml_rig_block_header()
{
    // "모른다고 답하라" ("say you do not know") only for questions about earlier conversations: unscoped, a model with tools
    // read it as "answer only from the records" and refused live questions (weather) it had a tool for
    return qml_text("records.header", QML_LANG_KO);
}

//------------------------------------------------------------
//Func : qml_rig_block_header_en
// out: the first line of an English records block
//------------------------------------------------------------
const char * qml_rig_block_header_en()
{
    return qml_text("records.header", QML_LANG_EN);
}

//------------------------------------------------------------
//Func : qml_rig_block_header_in_context
//  in: english
// out: the first line of a records block whose rows are all in the asking session's context
//------------------------------------------------------------
const char * qml_rig_block_header_in_context(int english)
{
    return qml_text("records.header_in_context", english ? QML_LANG_EN : QML_LANG_KO);
}

//------------------------------------------------------------
//Func : qml_rig_english
//  in: text
// out: 1 = no Hangul
//------------------------------------------------------------
int qml_rig_english(const char * text)
{
    // three-byte UTF-8 sequences: Hangul syllables U+AC00..U+D7A3, compatibility jamo U+3131..U+318E
    for (const unsigned char * p = QML_PTR_CAST(const unsigned char *, text ? text : ""); *p; p++)
        if ((p[0] & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80)
        {
            const uint32_t cp = (QML_CAST(uint32_t, p[0] & 0x0F) << 12) | (QML_CAST(uint32_t, p[1] & 0x3F) << 6) | QML_CAST(uint32_t, p[2] & 0x3F);
            if ((cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0x3131 && cp <= 0x318E))
                return 0;
            p += 2;
        }
    return 1;
}

//------------------------------------------------------------
//Func : qml_rig_block
//  in: s, hits, n (in/out), p; out (out) — malloc'd text
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_rig_block(qml_store_t * s, qml_rig_hit_t * hits, int * n, const qml_rig_params_t * p, char ** out)
{
    *out = nullptr;
    // rows in rank order until the budget is spent, then shown oldest first: the newest stands last, next to the question
    // (a changed value listed first - the newest - with the old one just before the question: the model took the old one)
    struct line_t
    {
        qml_rig_hit_t hit;
        int           rank;
        std::string   place, date, user, answer;
    };
    std::vector<line_t> kept;
    size_t used = 0;
    for (int i = 0; i < *n; i++)
    {
        const qml_rig_hit_t & x = hits[i];
        char * text = nullptr;
        if (s->ops->rig_text(s, x.mem_id, &text) != QML_OK || !text)
            continue;
        std::string t = text;
        free(text);
        // stored as "user: ...\nassistant: ..."
        std::string user = t, answer;
        const size_t a = t.find("\nassistant: ");
        if (a != std::string::npos)
        {
            user = t.substr(0, a);
            answer = t.substr(a + 12);
        }
        if (user.compare(0, 6, "user: ") == 0)
            user = user.substr(6);
        line_t l;
        l.hit = x;
        l.rank = i;
        l.place = p->places ? p->places[i] : "";
        l.user = cut_utf8(user, p->user_chars);
        l.answer = cut_utf8(answer, p->answer_chars);
        const size_t cost = utf8_chars(l.user) + utf8_chars(l.answer) + 40;
        if (p->max_chars && !kept.empty() && used + cost > p->max_chars)
            continue;                                       // a shorter lower-ranked row may still fit
        used += cost;
        const time_t sec = (x.created_us / 1000000) + QML_CAST(time_t, p->tz_offset_min) * 60;
        struct tm tmv;
        gmtime_r(&sec, &tmv);
        char date[32];
        strftime(date, sizeof date, "%Y-%m-%d %H:%M", &tmv);
        l.date = date;
        kept.push_back(std::move(l));
    }
    std::sort(kept.begin(), kept.end(), [](const line_t & a, const line_t & b) {
        return a.hit.created_us != b.hit.created_us ? a.hit.created_us < b.hit.created_us : a.hit.mem_id < b.hit.mem_id;
    });
    // the "latest" mark: on the newest line that holds a value - a word with a number that is not an identifier of the
    // question (a code, a number); none such: the last line. Without a mark the model answered a value that changed with
    // the old one (the memory test, dates: 3 of 20); on the newest line whatever it says, a newer line about the same name
    // but something else ("the access card changes next month" for "the access code?") was answered (5 of 300)
    const std::unordered_set<std::string> qids = p->question ? idents_of(p->question) : std::unordered_set<std::string>();
    size_t mark = kept.size() - 1;
    for (size_t i = kept.size(); i-- > 0;)
    {
        bool value = false;
        for (const std::string & w : idents_of((kept[i].user + " " + kept[i].answer).c_str()))
            value = value || !qids.count(w);
        if (value)
        {
            mark = i;
            break;
        }
    }
    std::string o;
    *n = QML_CAST(int, kept.size());
    if (p->ranked && !kept.empty())                                       // the tool's result: best first, the mark stays on its row
    {
        const int64_t marked = kept[mark].hit.mem_id;
        std::stable_sort(kept.begin(), kept.end(), [](const line_t & x, const line_t & y) { return x.rank < y.rank; });
        for (size_t i = 0; i < kept.size(); i++)
            if (kept[i].hit.mem_id == marked)
                mark = i;
    }
    for (size_t i = 0; i < kept.size(); i++)
    {
        hits[i] = kept[i].hit;
        o += "- " + kept[i].place + (i == mark ? qml_text("records.latest_mark", p->english ? QML_LANG_EN : QML_LANG_KO) : "") + kept[i].date + " user: " + kept[i].user;
        if (!kept[i].answer.empty())
            o += " / assistant: " + kept[i].answer;
        o += "\n";
    }
    if (!o.empty())
        o = std::string(p->in_context ? qml_rig_block_header_in_context(p->english)
                                      : p->english ? qml_rig_block_header_en() : qml_rig_block_header()) + o;
    if (qml_env_flag(QML_ENV_RIG_TRACE, 0))                               // diagnosis only: the block holds the user's records
        fprintf(stderr, "[rig] block:\n%s[rig] block end\n", o.c_str());
    *out = dup(o);
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}

//------------------------------------------------------------
//Func : qml_rig_segment_put
//  in: s, id, epoch, turn_no, created_us, user_text
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t qml_rig_segment_put(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int64_t turn_no, int64_t created_us,
                                 const char * user_text)
{
    if (!s->ops->rig_segment_put)
        return QML_ERR_UNSUPPORTED;
    for (const auto & l : first_labels(user_text))
    {
        const qml_status_t r = s->ops->rig_segment_put(s, id, epoch, l.first.c_str(), l.second.c_str(), turn_no, created_us);
        if (r != QML_OK)
            return r;
    }
    return QML_OK;
}
