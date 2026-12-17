// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_extract.cpp — text of an uploaded reference file (see qml_extract.h)

#include "rig/qml_extract.h"
#include "common/qml_common.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

extern char ** environ;

namespace
{
const size_t k_entry_max = 64u << 20;      // unpacked bytes of one zip entry
const size_t k_total_max = 256u << 20;     // unpacked bytes of one archive
const size_t k_pdf_out_max = 32u << 20;    // text a PDF tool may print
const int    k_pdf_timeout_ms = 30000;

//------------------------------------------------------------
//Type : bits_t — LSB-first bit reader of a DEFLATE stream
//------------------------------------------------------------
struct bits_t
{
    const uint8_t * p;
    size_t          n, pos = 0;
    uint32_t        buf = 0;
    int             cnt = 0;
    bool            bad = false;

    //------------------------------------------------------------
    //Func : get
    //  in: k — bits (0..16)
    // out: value (0 and bad set past the end)
    //------------------------------------------------------------
    uint32_t get(int k)
    {
        while (cnt < k)
        {
            if (pos >= n)
            {
                bad = true;
                return 0;
            }
            buf |= QML_CAST(uint32_t, p[pos++]) << cnt;
            cnt += 8;
        }
        const uint32_t v = buf & ((1u << k) - 1);
        buf >>= k;
        cnt -= k;
        return v;
    }
};

//------------------------------------------------------------
//Type : huff_t — canonical Huffman decoder (counts per length, symbols in order)
//------------------------------------------------------------
struct huff_t
{
    uint16_t count[16] = {};
    uint16_t sym[320] = {};

    //------------------------------------------------------------
    //Func : build
    //  in: len — code length of each symbol; n — symbols
    // out: false for an over-subscribed set
    //------------------------------------------------------------
    bool build(const uint8_t * len, int n)
    {
        memset(count, 0, sizeof count);
        for (int i = 0; i < n; i++)
            count[len[i]]++;
        count[0] = 0;
        int left = 1;
        for (int l = 1; l < 16; l++)
        {
            left <<= 1;
            left -= count[l];
            if (left < 0)
                return false;
        }
        uint16_t off[16];
        off[1] = 0;
        for (int l = 1; l < 15; l++)
            off[l + 1] = QML_CAST(uint16_t, off[l] + count[l]);
        for (int i = 0; i < n; i++)
            if (len[i])
                sym[off[len[i]]++] = QML_CAST(uint16_t, i);
        return true;
    }

    //------------------------------------------------------------
    //Func : decode
    //  in: b — bit reader
    // out: symbol, -1 for an invalid code
    //------------------------------------------------------------
    int decode(bits_t & b) const
    {
        int code = 0, first = 0, index = 0;
        for (int l = 1; l < 16; l++)
        {
            code |= QML_CAST(int, b.get(1));
            const int c = count[l];
            if (code - c < first)
                return b.bad ? -1 : sym[index + (code - first)];
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        return -1;
    }
};

const uint16_t k_len_base[] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
const uint8_t k_len_extra[] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
const uint16_t k_dist_base[] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
                                 4097, 6145, 8193, 12289, 16385, 24577 };
const uint8_t k_dist_extra[] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };

//------------------------------------------------------------
//Func : codes
//one Huffman-coded block
//  in: b; lit, dist — decoders; out (in/out); max_out
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_TOO_LARGE
//------------------------------------------------------------
qml_status_t codes(bits_t & b, const huff_t & lit, const huff_t & dist, std::string & out, size_t max_out)
{
    for (;;)
    {
        int s = lit.decode(b);
        if (s < 0)
            return QML_ERR_FORMAT;
        if (s < 256)
        {
            if (out.size() >= max_out)
                return QML_ERR_TOO_LARGE;
            out.push_back(QML_CAST(char, s));
            continue;
        }
        if (s == 256)
            return QML_OK;
        s -= 257;
        if (s >= 29)
            return QML_ERR_FORMAT;
        const size_t len = k_len_base[s] + b.get(k_len_extra[s]);
        const int d = dist.decode(b);
        if (d < 0 || d >= 30)
            return QML_ERR_FORMAT;
        const size_t back = k_dist_base[d] + b.get(k_dist_extra[d]);
        if (b.bad || back > out.size())
            return QML_ERR_FORMAT;
        if (out.size() + len > max_out)
            return QML_ERR_TOO_LARGE;
        const size_t from = out.size() - back;
        for (size_t i = 0; i < len; i++)
            out.push_back(out[from + i]);
    }
}

//------------------------------------------------------------
//Func : u16
//  in: p — little-endian bytes
// out: value
//------------------------------------------------------------
uint32_t u16(const uint8_t * p)
{
    return QML_CAST(uint32_t, p[0]) | QML_CAST(uint32_t, p[1]) << 8;
}

//------------------------------------------------------------
//Func : u32
//  in: p — little-endian bytes
// out: value
//------------------------------------------------------------
uint32_t u32(const uint8_t * p)
{
    return u16(p) | u16(p + 2) << 16;
}

//------------------------------------------------------------
//Type : zip_t — entries of a zip archive (central directory)
//------------------------------------------------------------
struct zip_t
{
    struct entry_t
    {
        std::string name;
        uint32_t    method = 0, csize = 0, usize = 0, local = 0;
    };
    const uint8_t *      d = nullptr;
    size_t               n = 0;
    size_t               total = 0;   // unpacked so far
    std::vector<entry_t> entries;

    //------------------------------------------------------------
    //Func : open
    //  in: data, size
    // out: true when the central directory reads
    //------------------------------------------------------------
    bool open(const uint8_t * data, size_t size)
    {
        d = data;
        n = size;
        if (n < 22)
            return false;
        size_t e = n - 22;
        const size_t stop = n > 22 + 65535 ? n - 22 - 65535 : 0;
        for (;; e--)
        {
            if (u32(d + e) == 0x06054b50)
                break;
            if (e == stop)
                return false;
        }
        const uint32_t count = u16(d + e + 10), cd_size = u32(d + e + 12), cd_off = u32(d + e + 16);
        if (QML_CAST(size_t, cd_off) + cd_size > n || count > 20000)
            return false;
        size_t p = cd_off;
        for (uint32_t i = 0; i < count; i++)
        {
            if (p + 46 > n || u32(d + p) != 0x02014b50)
                return false;
            entry_t x;
            x.method = u16(d + p + 10);
            x.csize = u32(d + p + 20);
            x.usize = u32(d + p + 24);
            const uint32_t nl = u16(d + p + 28), el = u16(d + p + 30), cl = u16(d + p + 32);
            x.local = u32(d + p + 42);
            if (p + 46 + nl > n)
                return false;
            x.name.assign(QML_PTR_CAST(const char *, d) + p + 46, nl);
            entries.push_back(x);
            p += 46 + QML_CAST(size_t, nl) + el + cl;
        }
        return true;
    }

    //------------------------------------------------------------
    //Func : find
    //  in: name
    // out: entry, NULL when missing
    //------------------------------------------------------------
    const entry_t * find(const std::string & name) const
    {
        for (const entry_t & x : entries)
            if (x.name == name)
                return &x;
        return nullptr;
    }

    //------------------------------------------------------------
    //Func : read_named
    //  in: name — entry name; out (out) — unpacked bytes
    // out: as read; QML_ERR_FORMAT when the archive has no such entry
    //------------------------------------------------------------
    qml_status_t read_named(const std::string & name, std::string * out)
    {
        const entry_t * x = find(name);
        if (!x)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "archive entry %s is missing", name.c_str());
        return read(*x, out);
    }

    //------------------------------------------------------------
    //Func : read
    //  in: x — entry; out (out) — unpacked bytes
    // out: QML_OK, QML_ERR_FORMAT, QML_ERR_TOO_LARGE, QML_ERR_UNSUPPORTED (method)
    //------------------------------------------------------------
    qml_status_t read(const entry_t & x, std::string * out)
    {
        if (QML_CAST(size_t, x.local) + 30 > n || u32(d + x.local) != 0x04034b50)
            return QML_ERR_FORMAT;
        const size_t data = QML_CAST(size_t, x.local) + 30 + u16(d + x.local + 26) + u16(d + x.local + 28);
        if (data + x.csize > n)
            return QML_ERR_FORMAT;
        if (x.usize > k_entry_max || total + x.usize > k_total_max)
            return QML_ERR_TOO_LARGE;
        qml_status_t r;
        if (x.method == 0)
        {
            out->assign(QML_PTR_CAST(const char *, d) + data, x.csize);
            r = QML_OK;
        }
        else if (x.method == 8)
            r = qml_inflate(d + data, x.csize, std::min(k_entry_max, k_total_max - total), out);
        else
            return QML_ERR_UNSUPPORTED;
        total += out->size();
        return r;
    }
};

//------------------------------------------------------------
//Func : put_utf8
//  in: o (in/out); cp — code point
// out: none
//------------------------------------------------------------
void put_utf8(std::string & o, uint32_t cp)
{
    if (cp == 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        return;
    if (cp < 0x80)
        o += QML_CAST(char, cp);
    else if (cp < 0x800)
    {
        o += QML_CAST(char, 0xC0 | (cp >> 6));
        o += QML_CAST(char, 0x80 | (cp & 0x3F));
    }
    else if (cp < 0x10000)
    {
        o += QML_CAST(char, 0xE0 | (cp >> 12));
        o += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F));
        o += QML_CAST(char, 0x80 | (cp & 0x3F));
    }
    else
    {
        o += QML_CAST(char, 0xF0 | (cp >> 18));
        o += QML_CAST(char, 0x80 | ((cp >> 12) & 0x3F));
        o += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F));
        o += QML_CAST(char, 0x80 | (cp & 0x3F));
    }
}

//------------------------------------------------------------
//Func : entity
//an XML / HTML entity at s[i] ('&'): appended decoded
//  in: s; i (in/out) — index of '&', moved past the entity; o (in/out)
// out: none ("&" kept as text when it is not an entity)
//------------------------------------------------------------
void entity(const std::string & s, size_t & i, std::string & o)
{
    const size_t e = s.find(';', i);
    if (e == std::string::npos || e - i > 10)
    {
        o += '&';
        return;
    }
    const std::string name = s.substr(i + 1, e - i - 1);
    static const std::map<std::string, uint32_t> named = { { "amp", '&' },   { "lt", '<' },      { "gt", '>' },
                                                           { "quot", '"' },  { "apos", '\'' },   { "nbsp", 0xA0 },
                                                           { "middot", 0xB7 }, { "hellip", 0x2026 } };
    uint32_t cp = 0;
    if (!name.empty() && name[0] == '#')
        cp = QML_CAST(uint32_t, name.size() > 1 && (name[1] == 'x' || name[1] == 'X') ? strtoul(name.c_str() + 2, nullptr, 16)
                                                                                : strtoul(name.c_str() + 1, nullptr, 10));
    else
    {
        auto it = named.find(name);
        if (it == named.end())
        {
            o += '&';
            return;
        }
        cp = it->second;
    }
    put_utf8(o, cp == 0xA0 ? ' ' : cp);
    i = e;
}

//------------------------------------------------------------
//Func : tag_name
//  in: s; i — index of '<'
// out: the element name without a prefix ("w:p" -> "p", "/w:p" -> "/p")
//------------------------------------------------------------
std::string tag_name(const std::string & s, size_t i)
{
    size_t a = i + 1;
    std::string close = "";
    if (a < s.size() && s[a] == '/')
    {
        close = "/";
        a++;
    }
    size_t b = a;
    while (b < s.size() && s[b] != ' ' && s[b] != '>' && s[b] != '/' && s[b] != '\t' && s[b] != '\n' && s[b] != '\r')
        b++;
    std::string nm = s.substr(a, b - a);
    const size_t c = nm.find(':');
    if (c != std::string::npos)
        nm = nm.substr(c + 1);
    for (char & ch : nm)
        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
    return close + nm;
}

//------------------------------------------------------------
//Func : ooxml_text
//text of an Office XML part: runs <t>, paragraph ends as lines, <tab/> / <br/> as tab / line
//  in: x — XML; para — element ending a paragraph ("p")
// out: text
//------------------------------------------------------------
std::string ooxml_text(const std::string & x, const char * para)
{
    std::string o;
    bool in_t = false;
    for (size_t i = 0; i < x.size(); i++)
    {
        const char c = x[i];
        if (c == '<')
        {
            const std::string t = tag_name(x, i);
            const size_t e = x.find('>', i);
            if (e == std::string::npos)
                break;
            const bool self = e > 0 && x[e - 1] == '/';
            if (t == "t")
                in_t = !self;
            else if (t == "/t")
                in_t = false;
            else if (t == "/" + std::string(para))
                o += '\n';
            else if (t == "tab")
                o += '\t';
            else if (t == "br" || t == "cr")
                o += '\n';
            i = e;
            continue;
        }
        if (!in_t)
            continue;
        if (c == '&')
            entity(x, i, o);
        else
            o += c;
    }
    return o;
}

//------------------------------------------------------------
//Func : numbered
//entries "dir/<stem>N.xml" in number order
//  in: z; dir — e.g. "ppt/slides/"; stem — e.g. "slide"
// out: names
//------------------------------------------------------------
std::vector<std::string> numbered(const zip_t & z, const std::string & dir, const std::string & stem)
{
    std::vector<std::pair<long, std::string>> v;
    for (const auto & x : z.entries)
        if (x.name.compare(0, dir.size() + stem.size(), dir + stem) == 0 && x.name.size() > 4 &&
            x.name.compare(x.name.size() - 4, 4, ".xml") == 0 && x.name.find('/', dir.size()) == std::string::npos)
            v.emplace_back(strtol(x.name.c_str() + dir.size() + stem.size(), nullptr, 10), x.name);
    std::sort(v.begin(), v.end());
    std::vector<std::string> o;
    for (const auto & p : v)
        o.push_back(p.second);
    return o;
}

//------------------------------------------------------------
//Func : attr
//  in: x — XML; i — index of a '<'; name — attribute
// out: its value ("" when absent)
//------------------------------------------------------------
std::string attr(const std::string & x, size_t i, const char * name)
{
    const size_t e = x.find('>', i);
    const std::string key = std::string(" ") + name + "=\"";
    const size_t a = x.find(key, i);
    if (a == std::string::npos || a > e)
        return "";
    const size_t b = x.find('"', a + key.size());
    return b == std::string::npos ? "" : x.substr(a + key.size(), b - a - key.size());
}

//------------------------------------------------------------
//Func : xlsx_text
//  in: z — archive
// out: rows as lines, cells joined by tabs, sheets separated by a blank line
//------------------------------------------------------------
qml_status_t xlsx_text(zip_t & z, std::string * out)
{
    std::vector<std::string> shared;
    if (const auto * e = z.find("xl/sharedStrings.xml"))
    {
        std::string x;
        qml_status_t r = z.read(*e, &x);
        if (r != QML_OK)
            return r;
        size_t i = 0;
        while ((i = x.find("<si", i)) != std::string::npos)
        {
            const size_t end = x.find("</si>", i);
            if (end == std::string::npos)
                break;
            std::string t = ooxml_text(x.substr(i, end - i), "si");
            while (!t.empty() && t.back() == '\n')
                t.pop_back();
            shared.push_back(t);
            i = end + 5;
        }
    }
    for (const std::string & name : numbered(z, "xl/worksheets/", "sheet"))
    {
        std::string x;
        qml_status_t r = z.read_named(name, &x);
        if (r != QML_OK)
            return r;
        size_t i = 0;
        while ((i = x.find("<row", i)) != std::string::npos)
        {
            const size_t end = x.find("</row>", i);
            if (end == std::string::npos)
                break;
            std::string line;
            size_t c = i;
            while ((c = x.find("<c", c)) != std::string::npos && c < end)
            {
                if (x[c + 2] != ' ' && x[c + 2] != '>')
                {
                    c += 2;
                    continue;
                }
                const size_t ce = x.find("</c>", c);
                const size_t se = x.find("/>", c);
                const size_t gt = x.find('>', c);
                const bool empty = se != std::string::npos && se + 1 == gt;
                std::string v;
                if (!empty && ce != std::string::npos && ce < end)
                {
                    const std::string type = attr(x, c, "t");
                    const std::string body = x.substr(gt + 1, ce - gt - 1);
                    if (type == "inlineStr")
                        v = ooxml_text(body, "is");
                    else
                    {
                        const size_t a = body.find("<v>"), b = body.find("</v>");
                        if (a != std::string::npos && b != std::string::npos)
                        {
                            const std::string raw = body.substr(a + 3, b - a - 3);
                            if (type == "s")
                            {
                                const size_t k = strtoul(raw.c_str(), nullptr, 10);
                                v = k < shared.size() ? shared[k] : "";
                            }
                            else
                                for (size_t q = 0; q < raw.size(); q++)
                                {
                                    if (raw[q] == '&')
                                        entity(raw, q, v);
                                    else
                                        v += raw[q];
                                }
                        }
                    }
                }
                while (!v.empty() && v.back() == '\n')
                    v.pop_back();
                for (char & ch : v)
                    if (ch == '\n' || ch == '\t')
                        ch = ' ';
                line += (line.empty() ? "" : "\t") + v;
                c = gt + 1;
            }
            while (!line.empty() && line.back() == '\t')
                line.pop_back();
            if (!line.empty())
                *out += line + "\n";
            i = end + 6;
        }
        *out += "\n";
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : html_text
//  in: x — HTML
// out: text: tags removed, script / style dropped, entities decoded, block ends as lines
//------------------------------------------------------------
std::string html_text(const std::string & x)
{
    static const char * const blocks[] = { "p", "/p", "br", "div", "/div", "li", "/li", "tr", "/tr", "h1", "h2", "h3", "h4",
                                           "/h1", "/h2", "/h3", "/h4", "table", "/table" };
    std::string o;
    for (size_t i = 0; i < x.size(); i++)
    {
        const char c = x[i];
        if (c == '<')
        {
            if (x.compare(i, 4, "<!--") == 0)
            {
                const size_t e = x.find("-->", i);
                i = e == std::string::npos ? x.size() : e + 2;
                continue;
            }
            const std::string t = tag_name(x, i);
            if (t == "script" || t == "style")
            {
                const size_t e = x.find("</" + t, i);
                const size_t g = e == std::string::npos ? std::string::npos : x.find('>', e);
                i = g == std::string::npos ? x.size() : g;
                continue;
            }
            for (const char * b : blocks)
                if (t == b)
                {
                    o += '\n';
                    break;
                }
            if (t == "td" || t == "th")
                o += '\t';
            const size_t e = x.find('>', i);
            i = e == std::string::npos ? x.size() : e;
            continue;
        }
        if (c == '&')
            entity(x, i, o);
        else
            o += c == '\r' ? '\n' : c;
    }
    return o;
}

//------------------------------------------------------------
//Func : valid_utf8
//well-formed UTF-8 (RFC 3629): no overlong form, no surrogate (U+D800..DFFF), nothing above U+10FFFF, no cut sequence
//(the lead / continuation shape alone let encoded surrogates through, which PostgreSQL refuses later)
//  in: s
// out: true for well-formed UTF-8
//------------------------------------------------------------
bool valid_utf8(const std::string & s)
{
    const unsigned char * p = QML_PTR_CAST(const unsigned char *, s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n)
    {
        const unsigned char c = p[i];
        if (c < 0x80)
        {
            i++;
            continue;
        }
        int k;
        uint32_t cp, lo;
        if (c >= 0xC2 && c <= 0xDF)
            k = 1, cp = c & 0x1F, lo = 0x80;
        else if ((c & 0xF0) == 0xE0)
            k = 2, cp = c & 0x0F, lo = 0x800;
        else if (c >= 0xF0 && c <= 0xF4)
            k = 3, cp = c & 0x07, lo = 0x10000;
        else
            return false;
        if (i + QML_CAST(size_t, k) >= n)
            return false;                                    // a cut sequence
        for (int j = 1; j <= k; j++)
        {
            if ((p[i + QML_CAST(size_t, j)] & 0xC0) != 0x80)
                return false;
            cp = (cp << 6) | (p[i + QML_CAST(size_t, j)] & 0x3F);
        }
        if (cp < lo || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        i += QML_CAST(size_t, k) + 1;
    }
    return true;
}

//------------------------------------------------------------
//Func : tidy
//  in: t — extracted text
// out: line ends unified, trailing blanks dropped, more than two blank lines folded
//------------------------------------------------------------
std::string tidy(const std::string & t)
{
    std::string o;
    int blank = 0;
    size_t i = 0;
    while (i <= t.size())
    {
        size_t j = t.find('\n', i);
        if (j == std::string::npos)
            j = t.size();
        std::string line = t.substr(i, j - i);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r'))
            line.pop_back();
        if (line.empty())
        {
            if (++blank <= 1 && !o.empty())
                o += '\n';
        }
        else
        {
            blank = 0;
            o += line + '\n';
        }
        i = j + 1;
    }
    while (!o.empty() && o.back() == '\n')
        o.pop_back();
    return o;
}

//------------------------------------------------------------
//Func : pdf_text
//the PDF through the configured tool: pdftotext -enc UTF-8 -nopgbrk <file> - (no shell)
//  in: data, n; tool; out (out)
// out: QML_OK, QML_ERR_IO (tool missing, failed, timed out), QML_ERR_TOO_LARGE
//------------------------------------------------------------
qml_status_t pdf_text(const uint8_t * data, size_t n, const std::string & tool, std::string * out)
{
    char path[] = "/tmp/qml_pdf_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "pdf: temporary file");
    size_t w = 0;
    while (w < n)
    {
        const ssize_t k = write(fd, data + w, n - w);
        if (k <= 0)
            break;
        w += QML_CAST(size_t, k);
    }
    close(fd);
    qml_status_t r = QML_OK;
    int pipefd[2];
    if (w != n || pipe(pipefd) != 0)
    {
        unlink(path);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "pdf: temporary file");
    }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, pipefd[1], 1);
    posix_spawn_file_actions_addclose(&fa, pipefd[0]);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclosefrom_np(&fa, 3);   // none of the engine's other descriptors go to the reader
    char a0[] = "pdftotext", a1[] = "-enc", a2[] = "UTF-8", a3[] = "-nopgbrk", a5[] = "-";
    char * argv[] = { a0, a1, a2, a3, path, a5, nullptr };
    pid_t pid = 0;
    const int sp = posix_spawn(&pid, tool.c_str(), &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(pipefd[1]);
    if (sp != 0)
    {
        close(pipefd[0]);
        unlink(path);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "pdf: cannot run %s", tool.c_str());
    }
    const auto t0 = std::chrono::steady_clock::now();
    char buf[65536];
    for (;;)
    {
        const int left = k_pdf_timeout_ms -
                         QML_CAST(int, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
        if (left <= 0)
        {
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_IO), "pdf: %s timed out", tool.c_str());
            break;
        }
        pollfd pf = { pipefd[0], POLLIN, 0 };
        if (poll(&pf, 1, left) <= 0)
            continue;
        const ssize_t k = read(pipefd[0], buf, sizeof buf);
        if (k <= 0)
            break;
        if (out->size() + QML_CAST(size_t, k) > k_pdf_out_max)
        {
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_TOO_LARGE), "pdf: more than %zu bytes of text", k_pdf_out_max);
            break;
        }
        out->append(buf, QML_CAST(size_t, k));
    }
    close(pipefd[0]);
    if (r != QML_OK)
        kill(pid, SIGKILL);
    int status = 0;
    waitpid(pid, &status, 0);
    unlink(path);
    if (r == QML_OK && !(WIFEXITED(status) && WEXITSTATUS(status) == 0))
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "pdf: %s could not read the file", tool.c_str());
    return r;
}

//------------------------------------------------------------
//Func : lower_ext
//  in: hint — "report.DOCX", "docx", "application/pdf"
// out: lower-case format name guess ("" when none)
//------------------------------------------------------------
std::string lower_ext(const std::string & hint)
{
    std::string h;
    for (char c : hint)
        h += QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
    static const std::pair<const char *, const char *> mime[] = {
        { "application/pdf", "pdf" },
        { "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx" },
        { "application/vnd.openxmlformats-officedocument.presentationml.presentation", "pptx" },
        { "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx" },
        { "text/html", "html" }, { "text/markdown", "md" }, { "text/csv", "csv" }, { "application/json", "json" },
        { "text/plain", "txt" },
    };
    for (const auto & m : mime)
        if (h.compare(0, strlen(m.first), m.first) == 0)
            return m.second;
    const size_t dot = h.rfind('.');
    return dot == std::string::npos ? h : h.substr(dot + 1);
}
} // namespace

//------------------------------------------------------------
//Func : qml_inflate
//  in: in, n; max_out; out (out)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_TOO_LARGE
//------------------------------------------------------------
qml_status_t qml_inflate(const uint8_t * in, size_t n, size_t max_out, std::string * out)
{
    out->clear();
    bits_t b;
    b.p = in;
    b.n = n;
    int last;
    do
    {
        last = QML_CAST(int, b.get(1));
        const uint32_t type = b.get(2);
        if (b.bad)
            return QML_ERR_FORMAT;
        if (type == 0)
        {
            // stored: byte-aligned LEN, NLEN, then LEN bytes
            b.buf = 0;
            b.cnt = 0;
            if (b.pos + 4 > n)
                return QML_ERR_FORMAT;
            const uint32_t len = u16(in + b.pos), nlen = u16(in + b.pos + 2);
            b.pos += 4;
            if ((len ^ 0xFFFF) != nlen || b.pos + len > n)
                return QML_ERR_FORMAT;
            if (out->size() + len > max_out)
                return QML_ERR_TOO_LARGE;
            out->append(QML_PTR_CAST(const char *, in) + b.pos, len);
            b.pos += len;
        }
        else if (type == 1 || type == 2)
        {
            huff_t lit, dist;
            uint8_t lens[320];
            if (type == 1)
            {
                // fixed codes
                for (int i = 0; i < 144; i++)
                    lens[i] = 8;
                for (int i = 144; i < 256; i++)
                    lens[i] = 9;
                for (int i = 256; i < 280; i++)
                    lens[i] = 7;
                for (int i = 280; i < 288; i++)
                    lens[i] = 8;
                lit.build(lens, 288);
                for (int i = 0; i < 30; i++)
                    lens[i] = 5;
                dist.build(lens, 30);
            }
            else
            {
                // dynamic codes: code-length code, then literal / length and distance lengths
                const int nlen = QML_CAST(int, b.get(5)) + 257, ndist = QML_CAST(int, b.get(5)) + 1, ncode = QML_CAST(int, b.get(4)) + 4;
                if (nlen > 286 || ndist > 30 || b.bad)
                    return QML_ERR_FORMAT;
                static const uint8_t order[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
                uint8_t cl[19] = {};
                for (int i = 0; i < ncode; i++)
                    cl[order[i]] = QML_CAST(uint8_t, b.get(3));
                huff_t lc;
                if (!lc.build(cl, 19))
                    return QML_ERR_FORMAT;
                int i = 0;
                while (i < nlen + ndist)
                {
                    const int s = lc.decode(b);
                    if (s < 0)
                        return QML_ERR_FORMAT;
                    if (s < 16)
                        lens[i++] = QML_CAST(uint8_t, s);
                    else
                    {
                        int rep;
                        uint8_t v = 0;
                        if (s == 16)
                        {
                            if (i == 0)
                                return QML_ERR_FORMAT;
                            v = lens[i - 1];
                            rep = 3 + QML_CAST(int, b.get(2));
                        }
                        else if (s == 17)
                            rep = 3 + QML_CAST(int, b.get(3));
                        else
                            rep = 11 + QML_CAST(int, b.get(7));
                        if (i + rep > nlen + ndist)
                            return QML_ERR_FORMAT;
                        while (rep--)
                            lens[i++] = v;
                    }
                }
                if (!lit.build(lens, nlen) || !dist.build(lens + nlen, ndist))
                    return QML_ERR_FORMAT;
            }
            const qml_status_t r = codes(b, lit, dist, *out, max_out);
            if (r != QML_OK)
                return r;
        }
        else
            return QML_ERR_FORMAT;
    } while (!last);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_extract_text
//  in: data, n; hint; pdf_tool; out (out); format (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_TOO_LARGE, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_extract_text(const uint8_t * data, size_t n, const std::string & hint, const std::string & pdf_tool,
                              std::string * out, std::string * format)
{
    out->clear();
    std::string f = lower_ext(hint);
    if (n >= 4 && !memcmp(data, "%PDF", 4))
        f = "pdf";
    else if (n >= 4 && u32(data) == 0x04034b50)
    {
        zip_t z;
        if (!z.open(data, n))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "upload: damaged zip archive");
        f = z.find("word/document.xml") ? "docx" : z.find("ppt/presentation.xml") ? "pptx" : z.find("xl/workbook.xml") ? "xlsx" : "zip";
        *format = f;
        std::string text;
        qml_status_t r = QML_OK;
        if (f == "docx")
        {
            std::string x;
            r = z.read_named("word/document.xml", &x);
            text = ooxml_text(x, "p");
        }
        else if (f == "pptx")
            for (const std::string & name : numbered(z, "ppt/slides/", "slide"))
            {
                std::string x;
                if ((r = z.read_named(name, &x)) != QML_OK)
                    break;
                text += ooxml_text(x, "p") + "\n";
            }
        else if (f == "xlsx")
            r = xlsx_text(z, &text);
        else
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED), "upload: a zip that is not docx / pptx / xlsx");
        if (r != QML_OK)
            return qml_error_set(r, "upload: %s entry %s", f.c_str(), QML_STATUS_CODE(r) == QML_E_TOO_LARGE ? "too large" : "damaged");
        if (!valid_utf8(text))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "upload: %s text is not UTF-8", f.c_str());
        *out = tidy(text);
        return QML_OK;
    }
    *format = f.empty() ? "txt" : f;
    if (f == "pdf")
    {
        if (pdf_tool.empty())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED),
                                 "upload: PDF needs a PDF tool on the server (qml_serve --pdf-tool), or send the text");
        std::string t;
        const qml_status_t r = pdf_text(data, n, pdf_tool, &t);
        if (r != QML_OK)
            return r;
        if (!valid_utf8(t))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "upload: the PDF tool's text is not UTF-8");
        *out = tidy(t);
        return QML_OK;
    }
    if (f == "doc" || f == "ppt" || f == "xls" || f == "hwp" || f == "rtf")
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_UNSUPPORTED),
                             "upload: %s is not read (send docx / pptx / xlsx / pdf / text)", f.c_str());
    std::string t(QML_PTR_CAST(const char *, data), n);
    if (t.size() >= 3 && QML_CAST(unsigned char, t[0]) == 0xEF && QML_CAST(unsigned char, t[1]) == 0xBB && QML_CAST(unsigned char, t[2]) == 0xBF)
        t.erase(0, 3);
    if (!valid_utf8(t))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_RETRIEVAL, QML_E_FORMAT), "upload: text must be UTF-8");
    *out = tidy(f == "html" || f == "htm" ? html_text(t) : t);
    if (f == "html" || f == "htm")
        *format = "html";
    return QML_OK;
}
