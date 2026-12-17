// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_json.cpp — JSON reader and string escaper (see qml_json.h)

#include "common/qml_json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

//------------------------------------------------------------
//Func : qml_json_t::get
//  in: key — member name
// out: member value, NULL when absent or not an object
//------------------------------------------------------------
const qml_json_t * qml_json_t::get(const char * key) const
{
    if (kind != OBJ)
        return nullptr;
    for (const auto & kv : obj)
        if (kv.first == key)
            return &kv.second;
    return nullptr;
}

namespace
{
//------------------------------------------------------------
//Type : rd_t — reader state
//------------------------------------------------------------
struct rd_t
{
    const char * p;
    const char * end;
    std::string  err;
};

//------------------------------------------------------------
//Func : ws
//skips white space
//  in: r — reader
// out: none
//------------------------------------------------------------
void ws(rd_t & r)
{
    while (r.p < r.end && (*r.p == ' ' || *r.p == '\t' || *r.p == '\n' || *r.p == '\r'))
        r.p++;
}

//------------------------------------------------------------
//Func : fail
//  in: r — reader; msg — message
// out: false
//------------------------------------------------------------
bool fail(rd_t & r, const char * msg)
{
    if (r.err.empty())
        r.err = msg;
    return false;
}

//------------------------------------------------------------
//Func : put_utf8
//  in: s — destination; cp — code point
// out: none
//------------------------------------------------------------
void put_utf8(std::string & s, uint32_t cp)
{
    if (cp < 0x80)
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
//Func : hex4
//  in: r — reader at four hex digits; out (out) — value
// out: true when four hex digits were read
//------------------------------------------------------------
bool hex4(rd_t & r, uint32_t & out)
{
    if (r.end - r.p < 4)
        return false;
    out = 0;
    for (int i = 0; i < 4; i++)
    {
        char c = *r.p++;
        out <<= 4;
        if (c >= '0' && c <= '9') out |= QML_CAST(uint32_t, c - '0');
        else if (c >= 'a' && c <= 'f') out |= QML_CAST(uint32_t, c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') out |= QML_CAST(uint32_t, c - 'A' + 10);
        else return false;
    }
    return true;
}

//------------------------------------------------------------
//Func : str
//  in: r — reader at '"'; out (out) — decoded text
// out: true on success
//------------------------------------------------------------
bool str(rd_t & r, std::string & out)
{
    r.p++;
    out.clear();
    while (r.p < r.end)
    {
        unsigned char c = QML_CAST(unsigned char, *r.p++);
        if (c == '"')
            return true;
        if (c < 0x20)
            return fail(r, "control character in string");
        if (c != '\\')
        {
            out += QML_CAST(char, c);
            continue;
        }
        if (r.p >= r.end)
            break;
        char e = *r.p++;
        switch (e)
        {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u':
        {
            uint32_t cp;
            if (!hex4(r, cp))
                return fail(r, "bad \\u escape");
            if (cp >= 0xD800 && cp < 0xDC00)
            {
                uint32_t lo;
                if (r.end - r.p >= 6 && r.p[0] == '\\' && r.p[1] == 'u')
                {
                    r.p += 2;
                    if (!hex4(r, lo))
                        return fail(r, "bad \\u escape");
                    if (lo >= 0xDC00 && lo < 0xE000)
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    else
                    {
                        put_utf8(out, 0xFFFD);
                        cp = lo >= 0xD800 && lo < 0xE000 ? 0xFFFD : lo;
                    }
                }
                else
                    cp = 0xFFFD;                  // lone high surrogate
            }
            else if (cp >= 0xDC00 && cp < 0xE000)
                cp = 0xFFFD;                      // lone low surrogate
            put_utf8(out, cp);
            break;
        }
        default:
            return fail(r, "bad escape");
        }
    }
    return fail(r, "unterminated string");
}

bool value(rd_t & r, qml_json_t & v, int depth);

//------------------------------------------------------------
//Func : number
//  in: r — reader; v (out) — number value
// out: true on success
//------------------------------------------------------------
bool number(rd_t & r, qml_json_t & v)
{
    const char * s = r.p;
    if (r.p < r.end && *r.p == '-')
        r.p++;
    if (r.p >= r.end || !(*r.p >= '0' && *r.p <= '9'))
        return fail(r, "bad number");
    if (*r.p == '0')
        r.p++;
    else
        while (r.p < r.end && *r.p >= '0' && *r.p <= '9')
            r.p++;
    if (r.p < r.end && *r.p == '.')
    {
        r.p++;
        if (r.p >= r.end || !(*r.p >= '0' && *r.p <= '9'))
            return fail(r, "bad number");
        while (r.p < r.end && *r.p >= '0' && *r.p <= '9')
            r.p++;
    }
    if (r.p < r.end && (*r.p == 'e' || *r.p == 'E'))
    {
        r.p++;
        if (r.p < r.end && (*r.p == '+' || *r.p == '-'))
            r.p++;
        if (r.p >= r.end || !(*r.p >= '0' && *r.p <= '9'))
            return fail(r, "bad number");
        while (r.p < r.end && *r.p >= '0' && *r.p <= '9')
            r.p++;
    }
    std::string t(s, QML_CAST(size_t, r.p - s));
    v.kind = qml_json_t::NUM;
    v.num = strtod(t.c_str(), nullptr);
    if (!std::isfinite(v.num))
        return fail(r, "number out of range");               // as nlohmann::json (llama.cpp): no infinity
    return true;
}

//------------------------------------------------------------
//Func : lit
//  in: r — reader; w — literal word
// out: true when the input continues with w
//------------------------------------------------------------
bool lit(rd_t & r, const char * w)
{
    size_t n = strlen(w);
    if (QML_CAST(size_t, r.end - r.p) < n || memcmp(r.p, w, n))
        return false;
    r.p += n;
    return true;
}

//------------------------------------------------------------
//Func : value
//  in: r — reader; v (out) — value; depth — nesting so far
// out: true on success
//------------------------------------------------------------
bool value(rd_t & r, qml_json_t & v, int depth)
{
    if (depth > QML_JSON_MAX_DEPTH)
        return fail(r, "nesting too deep");
    ws(r);
    if (r.p >= r.end)
        return fail(r, "unexpected end");
    char c = *r.p;
    if (c == '{')
    {
        v.kind = qml_json_t::OBJ;
        r.p++;
        ws(r);
        if (r.p < r.end && *r.p == '}')
        {
            r.p++;
            return true;
        }
        for (;;)
        {
            ws(r);
            if (r.p >= r.end || *r.p != '"')
                return fail(r, "object key expected");
            std::string k;
            if (!str(r, k))
                return false;
            ws(r);
            if (r.p >= r.end || *r.p != ':')
                return fail(r, "':' expected");
            r.p++;
            v.obj.emplace_back(std::move(k), qml_json_t());
            if (!value(r, v.obj.back().second, depth + 1))
                return false;
            ws(r);
            if (r.p < r.end && *r.p == ',')
            {
                r.p++;
                continue;
            }
            if (r.p < r.end && *r.p == '}')
            {
                r.p++;
                return true;
            }
            return fail(r, "',' or '}' expected");
        }
    }
    if (c == '[')
    {
        v.kind = qml_json_t::ARR;
        r.p++;
        ws(r);
        if (r.p < r.end && *r.p == ']')
        {
            r.p++;
            return true;
        }
        for (;;)
        {
            v.arr.emplace_back();
            if (!value(r, v.arr.back(), depth + 1))
                return false;
            ws(r);
            if (r.p < r.end && *r.p == ',')
            {
                r.p++;
                continue;
            }
            if (r.p < r.end && *r.p == ']')
            {
                r.p++;
                return true;
            }
            return fail(r, "',' or ']' expected");
        }
    }
    if (c == '"')
    {
        v.kind = qml_json_t::STR;
        return str(r, v.str);
    }
    if (lit(r, "true"))
    {
        v.kind = qml_json_t::BOOL;
        v.b = true;
        return true;
    }
    if (lit(r, "false"))
    {
        v.kind = qml_json_t::BOOL;
        return true;
    }
    if (lit(r, "null"))
    {
        v.kind = qml_json_t::NUL;
        return true;
    }
    return number(r, v);
}
} // namespace

//------------------------------------------------------------
//Func : qml_json_parse
//  in: text, len — input; out (out) — value; err (out) — message (NULL allowed)
// out: true on success
//------------------------------------------------------------
bool qml_json_parse(const char * text, size_t len, qml_json_t * out, std::string * err)
{
    rd_t r { text, text + len, std::string() };
    *out = qml_json_t();
    bool ok = value(r, *out, 0);
    if (ok)
    {
        ws(r);
        if (r.p != r.end)
            ok = fail(r, "trailing characters");
    }
    if (!ok && err)
        *err = r.err;
    return ok;
}

//------------------------------------------------------------
//Func : qml_json_escape
//  in: out — destination; s, n — text
// out: none
//------------------------------------------------------------
void qml_json_escape(std::string & out, const char * s, size_t n)
{
    out += '"';
    const unsigned char * p = QML_PTR_CAST(const unsigned char *, s), * end = p + n;
    while (p < end)
    {
        unsigned char c = *p;
        if (c < 0x80)
        {
            switch (c)
            {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20)
                {
                    char b[8];
                    snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                }
                else
                    out += QML_CAST(char, c);
            }
            p++;
            continue;
        }
        // validate one UTF-8 sequence (shortest form, no surrogates, <= U+10FFFF)
        int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 ? 2 : 0;
        bool ok = len && end - p >= len;
        for (int i = 1; ok && i < len; i++)
            ok = (p[i] & 0xC0) == 0x80;
        if (ok && len == 3)
            ok = !(c == 0xE0 && p[1] < 0xA0) && !(c == 0xED && p[1] >= 0xA0);
        if (ok && len == 4)
            ok = c <= 0xF4 && !(c == 0xF0 && p[1] < 0x90) && !(c == 0xF4 && p[1] >= 0x90);
        if (ok)
        {
            out.append(QML_PTR_CAST(const char *, p), QML_CAST(size_t, len));
            p += len;
        }
        else
        {
            out += "\xEF\xBF\xBD";
            p++;
        }
    }
    out += '"';
}

//------------------------------------------------------------
//Func : qml_json_dump
//  in: v — value
// out: text
//------------------------------------------------------------
std::string qml_json_dump(const qml_json_t & v)
{
    switch (v.kind)
    {
    case qml_json_t::NUL: return "null";
    case qml_json_t::BOOL: return v.b ? "true" : "false";
    case qml_json_t::NUM:
    {
        char b[40];
        if (!std::isfinite(v.num))
            return "null";                                   // JSON has no infinity / NaN
        if (QML_FLOAT_EQ(v.num, std::floor(v.num)) && std::fabs(v.num) < 1e15)
            snprintf(b, sizeof b, "%lld", QML_CAST(long long, v.num));
        else
            snprintf(b, sizeof b, "%.17g", v.num);
        return b;
    }
    case qml_json_t::STR:
    {
        std::string o;
        qml_json_escape(o, v.str.data(), v.str.size());
        return o;
    }
    case qml_json_t::ARR:
    {
        std::string o = "[";
        for (size_t i = 0; i < v.arr.size(); i++)
            o += (i ? "," : "") + qml_json_dump(v.arr[i]);
        return o + "]";
    }
    case qml_json_t::OBJ:
    default:
    {
        std::string o = "{";
        for (size_t i = 0; i < v.obj.size(); i++)
        {
            if (i)
                o += ",";
            qml_json_escape(o, v.obj[i].first.data(), v.obj[i].first.size());
            o += ":" + qml_json_dump(v.obj[i].second);
        }
        return o + "}";
    }
    }
}

//------------------------------------------------------------
//Func : qml_json_int
//  in: v; lo, hi; out (out)
// out: true when v is a whole number in [lo, hi]
//------------------------------------------------------------
bool qml_json_int(const qml_json_t * v, int64_t lo, int64_t hi, int64_t * out)
{
    if (!v || v->kind != qml_json_t::NUM || !std::isfinite(v->num) || QML_FLOAT_NOT_EQ(v->num, std::floor(v->num)) || v->num < -9.2e18 ||
        v->num > 9.2e18)
        return false;
    const int64_t x = QML_CAST(int64_t, v->num);
    if (x < lo || x > hi)
        return false;
    *out = x;
    return true;
}

