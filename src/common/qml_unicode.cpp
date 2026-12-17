// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_unicode.cpp — Unicode tables, UTF-8 decoding, NFC.

#include "common/cpu/qml_cpu.h"
#include "common/qml_unicode.h"

#include <algorithm>
#include <cstring>

namespace
{
#include "common/qml_unicode_tables.inc"

//------------------------------------------------------------
//Type : NFC table rows (generated)
//------------------------------------------------------------
struct qml_nfc_ccc_t
{
    uint32_t first, last;
    uint8_t  ccc;
};
struct qml_nfc_dec_t
{
    uint32_t cp;
    uint16_t off, len;     // into k_nfc_dec_pool
};
struct qml_nfc_pair_t
{
    uint32_t a, b, c;      // a + b composes to c
};

#include "common/qml_nfc_tables.inc"

const uint32_t SBASE = 0xAC00, LBASE = 0x1100, VBASE = 0x1161, TBASE = 0x11A7;
const uint32_t LCOUNT = 19, VCOUNT = 21, TCOUNT = 28, NCOUNT = VCOUNT * TCOUNT, SCOUNT = LCOUNT * NCOUNT;
const uint32_t INVALID_BASE = 0xFFFFFF00u;

//------------------------------------------------------------
//Type : ascii_props_t — table values of the 128 ASCII code points
//------------------------------------------------------------
struct ascii_props_t
{
    uint8_t v[128];
    ascii_props_t()
    {
        for (uint32_t c = 0; c < 128; c++)
            v[c] = k_uc_stage2[k_uc_stage1[0]][c];
    }
};
const ascii_props_t g_ascii;

//------------------------------------------------------------
//Func : ccc_of
//  in: cp — code point
// out: canonical combining class (0 for starters and pseudo code points)
//------------------------------------------------------------
uint8_t ccc_of(uint32_t cp)
{
    size_t lo = 0, hi = sizeof(k_nfc_ccc) / sizeof(k_nfc_ccc[0]);
    while (lo < hi)
    {
        size_t mid = (lo + hi) / 2;
        if (cp < k_nfc_ccc[mid].first)
            hi = mid;
        else if (cp > k_nfc_ccc[mid].last)
            lo = mid + 1;
        else
            return k_nfc_ccc[mid].ccc;
    }
    return 0;
}

//------------------------------------------------------------
//Func : decompose_into
//appends the full canonical decomposition of one code point
//  in: cp — code point
//  in: out (out) — code points
// out: none
//------------------------------------------------------------
void decompose_into(uint32_t cp, std::vector<uint32_t> & out)
{
    if (cp >= SBASE && cp < SBASE + SCOUNT)
    {
        uint32_t s = cp - SBASE;
        out.push_back(LBASE + s / NCOUNT);
        out.push_back(VBASE + (s % NCOUNT) / TCOUNT);
        if (s % TCOUNT)
            out.push_back(TBASE + s % TCOUNT);
        return;
    }
    const qml_nfc_dec_t * b = k_nfc_dec, * e = k_nfc_dec + sizeof(k_nfc_dec) / sizeof(k_nfc_dec[0]);
    const qml_nfc_dec_t * it = std::lower_bound(b, e, cp, [](const qml_nfc_dec_t & d, uint32_t v) { return d.cp < v; });
    if (it != e && it->cp == cp)
        out.insert(out.end(), k_nfc_dec_pool + it->off, k_nfc_dec_pool + it->off + it->len);
    else
        out.push_back(cp);
}

//------------------------------------------------------------
//Func : compose_pair
//  in: a, b — starter and following code point
// out: primary composite, or 0 when the pair does not compose
//------------------------------------------------------------
uint32_t compose_pair(uint32_t a, uint32_t b)
{
    if (a >= LBASE && a < LBASE + LCOUNT && b >= VBASE && b < VBASE + VCOUNT)
        return SBASE + ((a - LBASE) * VCOUNT + (b - VBASE)) * TCOUNT;
    if (a >= SBASE && a < SBASE + SCOUNT && (a - SBASE) % TCOUNT == 0 && b > TBASE && b < TBASE + TCOUNT)
        return a + (b - TBASE);
    const qml_nfc_pair_t * s = k_nfc_pair, * e = k_nfc_pair + sizeof(k_nfc_pair) / sizeof(k_nfc_pair[0]);
    const qml_nfc_pair_t * it = std::lower_bound(s, e, std::make_pair(a, b), [](const qml_nfc_pair_t & p,
                                                                                const std::pair<uint32_t, uint32_t> & v) {
        return p.a != v.first ? p.a < v.first : p.b < v.second;
    });
    return (it != e && it->a == a && it->b == b) ? it->c : 0;
}
} // namespace

//------------------------------------------------------------
//Func : qml_uc_props
//table value of a code point
//  in: cp — code point (<= 0x10FFFF)
// out: general category | QML_UC_SPACE | QML_UC_NFC_SLOW
//------------------------------------------------------------
uint8_t qml_uc_props(uint32_t cp)
{
    if (cp > 0x10FFFF)
        return QML_GC_CN;
    return k_uc_stage2[k_uc_stage1[cp >> 8]][cp & 0xFF];
}


//------------------------------------------------------------
//Func : qml_utf8_decode
//decodes UTF-8 into code points; every invalid byte becomes one pseudo code
//point (QML_UC_INVALID, category Cn) so byte-level encoding still covers it.
//ASCII runs are found through the CPU tier table (common/cpu).
//  in: s, n — bytes
//  in: out (out) — code points (cleared first)
// out: QML_UC_NFC_SLOW / QML_UC_INVALID bits when any code point has them
//------------------------------------------------------------
uint8_t qml_utf8_decode(const uint8_t * s, size_t n, std::vector<qml_cp_t> & out)
{
    size_t (*const ascii_run)(const uint8_t *, size_t) = qml_cpu_ops()->ascii_run;
    out.resize(n);                  // upper bound: one code point per byte
    qml_cp_t * o = out.data();
    uint8_t any = 0;
    size_t i = 0;
    while (i < n)
    {
        if (s[i] < 0x80 && n - i >= 32)
        {
            // ASCII run through the CPU tier table (32 bytes per step with AVX2, 64 with AVX-512)
            size_t r = i + ascii_run(s + i, n - i);
            for (; i < r; i++, o++)
            {
                uint8_t v = g_ascii.v[s[i]];
                o->cp = s[i]; o->off = QML_CAST(uint32_t, i); o->len = 1; o->uc = v; o->gc = v & QML_UC_GC_MASK; o->reserved = 0;
            }
            if (i >= n)
                break;
        }
        uint8_t c = s[i];
        uint32_t cp = INVALID_BASE | c;
        int len = 1;
        if (c < 0x80)
            cp = c;
        else if (c >= 0xC2 && c <= 0xDF && i + 1 < n && (s[i + 1] & 0xC0) == 0x80)
        {
            cp = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu);
            len = 2;
        }
        else if ((c & 0xF0) == 0xE0 && i + 2 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80)
        {
            uint32_t v = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu);
            if (v >= 0x800 && (v < 0xD800 || v > 0xDFFF))
            {
                cp = v;
                len = 3;
            }
        }
        else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80
                 && (s[i + 3] & 0xC0) == 0x80)
        {
            uint32_t v = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3Fu);
            if (v >= 0x10000 && v <= 0x10FFFF)
            {
                cp = v;
                len = 4;
            }
        }
        uint8_t v = cp < 0x80 ? g_ascii.v[cp] : cp >= INVALID_BASE ? QML_CAST(uint8_t, QML_UC_INVALID) : qml_uc_props(cp);
        any |= v;
        o->cp = cp;
        o->off = QML_CAST(uint32_t, i);
        o->len = QML_CAST(uint8_t, len);
        o->uc = v;
        o->gc = v & QML_UC_GC_MASK;
        o->reserved = 0;
        o++;
        i += QML_CAST(size_t, len);
    }
    out.resize(QML_CAST(size_t, o - out.data()));
    return any & (QML_UC_NFC_SLOW | QML_UC_INVALID);
}

//------------------------------------------------------------
//Func : qml_uc_table_tag
//identity of the generated tables (goes into the tokenizer fingerprint)
//  in: (none)
// out: tag string ("gc=regex-... nfc=tokenizers-... ccc=unicodedata-...")
//------------------------------------------------------------
const char * qml_uc_table_tag()
{
    return k_uc_table_tag;
}

//------------------------------------------------------------
//Func : qml_utf8_cut
//  in: s — text; n — byte limit
// out: at most n bytes of s, not ending inside a multi-byte character
//------------------------------------------------------------
std::string qml_utf8_cut(const std::string & s, size_t n)
{
    if (s.size() <= n)
        return s;
    while (n > 0 && (QML_CAST(unsigned char, s[n]) & 0xC0) == 0x80)
        n--;
    return s.substr(0, n);
}

//------------------------------------------------------------
//Func : qml_utf8_sanitize
//replaces ill-formed UTF-8 with U+FFFD, one per maximal subpart (Unicode
//"best practice", the rule of Python errors="replace" and WHATWG)
//  in: s, n — bytes
//  in: out (out) — well-formed UTF-8 (cleared first)
// out: none
//------------------------------------------------------------
void qml_utf8_sanitize(const uint8_t * s, size_t n, std::string & out)
{
    out.clear();
    out.reserve(n + 8);
    size_t i = 0;
    while (i < n)
    {
        uint8_t c = s[i];
        if (c < 0x80)
        {
            out += QML_CAST(char, c);
            i++;
            continue;
        }
        // expected length and the valid range of the second byte (Unicode Table 3-7)
        int len = 0;
        uint8_t lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c == 0xE0) { len = 3; lo = 0xA0; }
        else if (c == 0xED) { len = 3; hi = 0x9F; }
        else if (c >= 0xE1 && c <= 0xEF) len = 3;
        else if (c == 0xF0) { len = 4; lo = 0x90; }
        else if (c == 0xF4) { len = 4; hi = 0x8F; }
        else if (c >= 0xF1 && c <= 0xF3) len = 4;
        size_t k = 1;
        if (len)
        {
            if (i + 1 < n && s[i + 1] >= lo && s[i + 1] <= hi)
            {
                k = 2;
                while (QML_CAST(int, k) < len && i + k < n && (s[i + k] & 0xC0) == 0x80)
                    k++;
            }
        }
        if (len && QML_CAST(int, k) == len)
            out.append(QML_PTR_CAST(const char *, s) + i, k);       // well-formed sequence
        else
            out += "\xEF\xBF\xBD";                      // maximal subpart -> one U+FFFD
        i += k;
    }
}

//------------------------------------------------------------
//Func : qml_utf8_put
//appends the UTF-8 encoding of a code point (a pseudo code point appends its byte)
//  in: s — destination
//  in: cp — code point
// out: none
//------------------------------------------------------------
void qml_utf8_put(std::string & s, uint32_t cp)
{
    if (cp >= INVALID_BASE)
        s += QML_CAST(char, cp & 0xFF);
    else if (cp < 0x80)
        s += QML_CAST(char, cp);
    else if (cp < 0x800)
    {
        s += QML_CAST(char, 0xC0 | (cp >> 6));
        s += QML_CAST(char, 0x80 | (cp & 0x3F));
    }
    else if (cp < 0x10000)
    {
        s += QML_CAST(char, 0xE0 | (cp >> 12));
        s += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F));
        s += QML_CAST(char, 0x80 | (cp & 0x3F));
    }
    else
    {
        s += QML_CAST(char, 0xF0 | (cp >> 18));
        s += QML_CAST(char, 0x80 | ((cp >> 12) & 0x3F));
        s += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F));
        s += QML_CAST(char, 0x80 | (cp & 0x3F));
    }
}

//------------------------------------------------------------
//Func : qml_nfc
//Unicode NFC (canonical decomposition, canonical ordering, canonical
//composition; Hangul algorithmic). Invalid bytes pass through unchanged.
//  in: cps — decoded text
//  in: out (out) — NFC text as UTF-8 (cleared first)
// out: none
//------------------------------------------------------------
void qml_nfc(const std::vector<qml_cp_t> & cps, std::string & out)
{
    out.clear();
    std::vector<uint32_t> d;
    d.reserve(cps.size() + 8);
    for (const qml_cp_t & c : cps)
    {
        if (c.cp >= INVALID_BASE || (!(c.uc & QML_UC_NFC_SLOW) && !(c.cp >= SBASE && c.cp < SBASE + SCOUNT)))
            d.push_back(c.cp);
        else
            decompose_into(c.cp, d);
    }
    // canonical ordering: stable sort of every run of non-starters by class
    std::vector<uint8_t> cc(d.size());
    for (size_t i = 0; i < d.size(); i++)
        cc[i] = d[i] >= INVALID_BASE ? 0 : ccc_of(d[i]);
    for (size_t i = 0; i < d.size();)
    {
        if (!cc[i])
        {
            i++;
            continue;
        }
        size_t j = i;
        while (j < d.size() && cc[j]) j++;
        for (size_t a = i + 1; a < j; a++)          // insertion sort, runs are short
            for (size_t b = a; b > i && cc[b - 1] > cc[b]; b--)
            {
                std::swap(cc[b - 1], cc[b]);
                std::swap(d[b - 1], d[b]);
            }
        i = j;
    }
    // canonical composition
    std::vector<uint32_t> r;
    std::vector<uint8_t> rc;
    r.reserve(d.size());
    rc.reserve(d.size());
    long starter = -1;
    int last = -1;
    for (size_t i = 0; i < d.size(); i++)
    {
        uint32_t ch = d[i];
        int k = cc[i];
        if (starter >= 0 && ch < INVALID_BASE && (last < k || last == 0))
        {
            uint32_t comp = compose_pair(r[QML_CAST(size_t, starter)], ch);
            if (comp && (last < k || (last == 0 && QML_CAST(size_t, starter) == r.size() - 1)))
            {
                r[QML_CAST(size_t, starter)] = comp;
                continue;
            }
        }
        if (k == 0)
        {
            starter = QML_CAST(long, r.size());
            if (ch >= INVALID_BASE)
                starter = -1;
        }
        last = k;
        r.push_back(ch);
        rc.push_back(QML_CAST(uint8_t, k));
    }
    for (uint32_t ch : r)
        qml_utf8_put(out, ch);
}
