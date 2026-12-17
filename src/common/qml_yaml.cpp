// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_yaml.cpp — YAML text to JSON text (common/qml_yaml.h): a recursive parser over the document's lines for the
// block styles, a character parser for the flow styles, a node tree written out as compact JSON.

#include "common/qml_yaml.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : node_t — one YAML node
//------------------------------------------------------------
struct node_t
{
    enum kind_t { NUL, BOOL, INT, FLT, STR, SEQ, MAP } kind = NUL;
    std::string                                   s;      // STR: the text; BOOL / INT / FLT: the JSON text
    std::vector<node_t>                           seq;
    std::vector<std::pair<std::string, node_t>>   map;
};

//------------------------------------------------------------
//Func : trim
//  in: s
// out: s without leading and trailing spaces and tabs
//------------------------------------------------------------
std::string trim(const std::string & s)
{
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t'))
        a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r'))
        b--;
    return s.substr(a, b - a);
}

//------------------------------------------------------------
//Func : scalar_of
//a plain scalar with its YAML 1.2 core type
//  in: t — the scalar text (trimmed)
// out: node
//------------------------------------------------------------
node_t scalar_of(const std::string & t)
{
    node_t n;
    if (t.empty() || t == "~" || t == "null" || t == "Null" || t == "NULL")
        return n;
    if (t == "true" || t == "True" || t == "TRUE" || t == "false" || t == "False" || t == "FALSE")
    {
        n.kind = node_t::BOOL, n.s = (t[0] == 't' || t[0] == 'T') ? "true" : "false";
        return n;
    }
    const char * c = t.c_str();
    size_t k = (c[0] == '-' || c[0] == '+') ? 1 : 0;
    // integers: decimal, 0x, 0o
    if (k < t.size() && t.find_first_not_of("0123456789", k) == std::string::npos)
    {
        errno = 0;
        const long long v = strtoll(c, nullptr, 10);
        n.kind = node_t::INT;
        n.s = errno == ERANGE ? std::string(c[0] == '+' ? c + 1 : c) : std::to_string(v);
        return n;
    }
    if (t.size() > 2 && t[0] == '0' && (t[1] == 'x' || t[1] == 'o') &&
        t.find_first_not_of(t[1] == 'x' ? "0123456789abcdefABCDEF" : "01234567", 2) == std::string::npos)
    {
        n.kind = node_t::INT, n.s = std::to_string(strtoll(c + 2, nullptr, t[1] == 'x' ? 16 : 8));
        return n;
    }
    // floats: [-+]?(.[0-9]+|[0-9]+(.[0-9]*)?)([eE][-+]?[0-9]+)?, .inf, .nan (no JSON number: kept as the text)
    {
        size_t p = k, digits = 0;
        while (p < t.size() && isdigit(QML_CAST(unsigned char, t[p])))
            p++, digits++;
        bool ok = true;
        if (p < t.size() && t[p] == '.')
        {
            p++;
            while (p < t.size() && isdigit(QML_CAST(unsigned char, t[p])))
                p++, digits++;
        }
        if (digits && p < t.size() && (t[p] == 'e' || t[p] == 'E'))
        {
            p++;
            if (p < t.size() && (t[p] == '-' || t[p] == '+'))
                p++;
            const size_t e0 = p;
            while (p < t.size() && isdigit(QML_CAST(unsigned char, t[p])))
                p++;
            ok = p > e0;
        }
        if (ok && digits && p == t.size())
        {
            char b[40];
            snprintf(b, sizeof b, "%.17g", strtod(c, nullptr));
            n.kind = node_t::FLT, n.s = b;
            return n;
        }
    }
    n.kind = node_t::STR, n.s = t;
    return n;
}

//------------------------------------------------------------
//Func : put_utf8
//  in: o (in/out); cp — a code point
// out: none
//------------------------------------------------------------
void put_utf8(std::string & o, uint32_t cp)
{
    if (cp < 0x80)
        o += QML_CAST(char, cp);
    else if (cp < 0x800)
        o += QML_CAST(char, 0xC0 | (cp >> 6)), o += QML_CAST(char, 0x80 | (cp & 0x3F));
    else if (cp < 0x10000)
        o += QML_CAST(char, 0xE0 | (cp >> 12)), o += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F)), o += QML_CAST(char, 0x80 | (cp & 0x3F));
    else
        o += QML_CAST(char, 0xF0 | (cp >> 18)), o += QML_CAST(char, 0x80 | ((cp >> 12) & 0x3F)), o += QML_CAST(char, 0x80 | ((cp >> 6) & 0x3F)),
            o += QML_CAST(char, 0x80 | (cp & 0x3F));
}

//------------------------------------------------------------
//Func : fold_lines
//the line folding of quoted and plain scalars over several lines: a line break between two lines is a space, each empty
//line between them a newline; lines are trimmed
//  in: parts — the lines
// out: folded text
//------------------------------------------------------------
std::string fold_lines(const std::vector<std::string> & parts)
{
    std::string o;
    bool pending = false;                                       // a line ended: a space unless an empty line follows
    for (size_t i = 0; i < parts.size(); i++)
    {
        const std::string t = i ? trim(parts[i]) : parts[i];
        if (i && t.empty())
        {
            o += '\n', pending = false;
            continue;
        }
        if (pending && !(o.size() && o.back() == '\n'))
            o += ' ';
        o += t;
        pending = true;
    }
    return o;
}

//------------------------------------------------------------
//Type : flow_t — the flow-style parser over one piece of text
//------------------------------------------------------------
struct flow_t
{
    const std::string & s;
    size_t              p = 0;
    std::string         err;

    explicit flow_t(const std::string & text) : s(text) {}

    //Func : ws — skips spaces, tabs and line breaks; in: none; out: none
    void ws()
    {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r'))
            p++;
    }

    //Func : quoted — a quoted scalar from s[p]; in: none; out: its text (err set when unclosed)
    std::string quoted()
    {
        const char q = s[p++];
        std::vector<std::string> lines(1);
        while (p < s.size())
        {
            const char c = s[p++];
            if (q == '\'' && c == '\'')
            {
                if (p < s.size() && s[p] == '\'')
                {
                    lines.back() += '\'', p++;
                    continue;
                }
                return fold_lines(lines);
            }
            if (q == '"' && c == '"')
                return fold_lines(lines);
            if (c == '\n')
            {
                lines.emplace_back();
                continue;
            }
            if (q == '"' && c == '\\' && p < s.size())
            {
                const char e = s[p++];
                auto hex = [&](int n) {
                    uint32_t v = 0;
                    for (int i = 0; i < n && p < s.size(); i++, p++)
                        v = v * 16 + QML_CAST(uint32_t, isdigit(QML_CAST(unsigned char, s[p])) ? s[p] - '0' : (tolower(s[p]) - 'a' + 10));
                    return v;
                };
                std::string & o = lines.back();
                switch (e)
                {
                case 'n': o += '\n'; break;
                case 't': case '\t': o += '\t'; break;
                case 'r': o += '\r'; break;
                case '0': o += '\0'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'a': o += '\a'; break;
                case 'v': o += '\v'; break;
                case 'e': o += '\x1b'; break;
                case ' ': o += ' '; break;
                case '/': o += '/'; break;
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case 'N': put_utf8(o, 0x85); break;
                case '_': put_utf8(o, 0xA0); break;
                case 'L': put_utf8(o, 0x2028); break;
                case 'P': put_utf8(o, 0x2029); break;
                case 'x': put_utf8(o, hex(2)); break;
                case 'u': put_utf8(o, hex(4)); break;
                case 'U': put_utf8(o, hex(8)); break;
                case '\n':                                          // an escaped line break: the lines join without a space
                    while (p < s.size() && (s[p] == ' ' || s[p] == '\t'))
                        p++;
                    break;
                default: o += '\\', o += e;
                }
                continue;
            }
            lines.back() += c;
        }
        err = "unclosed quoted scalar";
        return std::string();
    }

    //Func : plain — a plain scalar up to a flow indicator; in: key — a mapping key (ends at ": "); out: trimmed text
    std::string plain(bool key)
    {
        const size_t a = p;
        while (p < s.size())
        {
            const char c = s[p];
            if (c == ',' || c == ']' || c == '}')
                break;
            if (c == ':' && (p + 1 >= s.size() || s[p + 1] == ' ' || s[p + 1] == ',' || s[p + 1] == ']' || s[p + 1] == '}' || s[p + 1] == '\n') &&
                key)
                break;
            if (c == '#' && p > a && (s[p - 1] == ' ' || s[p - 1] == '\t'))
                break;
            p++;
        }
        std::vector<std::string> lines;
        size_t b = a;
        for (size_t i = a; i <= p; i++)
            if (i == p || s[i] == '\n')
            {
                lines.push_back(trim(s.substr(b, i - b)));
                b = i + 1;
            }
        return trim(fold_lines(lines));
    }

    //Func : value — one flow node; in: none; out: node (err set on a syntax error)
    node_t value()
    {
        ws();
        node_t n;
        if (p >= s.size())
            return n;
        if (s[p] == '{')
        {
            p++;
            n.kind = node_t::MAP;
            for (;;)
            {
                ws();
                if (p < s.size() && s[p] == '}')
                {
                    p++;
                    return n;
                }
                std::string k = (p < s.size() && (s[p] == '"' || s[p] == '\'')) ? quoted() : plain(true);
                if (!err.empty())
                    return n;
                ws();
                node_t v;
                if (p < s.size() && s[p] == ':')
                {
                    p++;
                    ws();
                    if (p < s.size() && s[p] != ',' && s[p] != '}')
                        v = value();
                }
                n.map.emplace_back(std::move(k), std::move(v));
                ws();
                if (p < s.size() && s[p] == ',')
                {
                    p++;
                    continue;
                }
                if (p < s.size() && s[p] == '}')
                {
                    p++;
                    return n;
                }
                err = "flow mapping: ',' or '}' expected";
                return n;
            }
        }
        if (s[p] == '[')
        {
            p++;
            n.kind = node_t::SEQ;
            for (;;)
            {
                ws();
                if (p < s.size() && s[p] == ']')
                {
                    p++;
                    return n;
                }
                n.seq.push_back(value());
                if (!err.empty())
                    return n;
                ws();
                if (p < s.size() && s[p] == ',')
                {
                    p++;
                    continue;
                }
                if (p < s.size() && s[p] == ']')
                {
                    p++;
                    return n;
                }
                err = "flow sequence: ',' or ']' expected";
                return n;
            }
        }
        if (s[p] == '"' || s[p] == '\'')
        {
            n.kind = node_t::STR;
            n.s = quoted();
            return n;
        }
        return scalar_of(plain(false));
    }
};

//------------------------------------------------------------
//Type : block_t — the block-style parser over the document's lines
//------------------------------------------------------------
struct block_t
{
    std::vector<std::string> L;
    size_t                   i = 0;
    std::string              err;
    size_t                   err_line = 0;

    //Func : indent — in: k — line; out: leading spaces
    size_t indent(size_t k) const
    {
        size_t n = 0;
        while (n < L[k].size() && L[k][n] == ' ')
            n++;
        return n;
    }

    //Func : empty — in: k — line; out: true for a blank or comment-only line
    bool empty(size_t k) const
    {
        const std::string t = trim(L[k]);
        return t.empty() || t[0] == '#';
    }

    //Func : skip — moves i past blank and comment lines; in: none; out: none
    void skip()
    {
        while (i < L.size() && empty(i))
            i++;
    }

    //Func : fail — in: why; out: an empty node (err set once, with the line)
    node_t fail(const char * why)
    {
        if (err.empty())
            err = why, err_line = i + 1;
        return node_t();
    }

    //Func : uncomment — a line's content without its comment (a '#' after a space, outside quotes); in: s; out: text
    static std::string uncomment(const std::string & s)
    {
        char q = 0;
        for (size_t k = 0; k < s.size(); k++)
        {
            const char c = s[k];
            if (q)
            {
                if (c == q)
                {
                    if (q == '\'' && k + 1 < s.size() && s[k + 1] == '\'')
                        k++;
                    else
                        q = 0;
                }
                else if (q == '"' && c == '\\')
                    k++;
                continue;
            }
            if ((c == '"' || c == '\'') && (k == 0 || s[k - 1] == ' ' || s[k - 1] == '[' || s[k - 1] == '{' || s[k - 1] == ',' || s[k - 1] == ':'))
                q = c;
            else if (c == '#' && (k == 0 || s[k - 1] == ' ' || s[k - 1] == '\t'))
                return trim(s.substr(0, k));
        }
        return trim(s);
    }

    //Func : key_end — where a mapping key ends in a line's content; in: c; out: index of its ':' or npos (not a mapping line)
    static size_t key_end(const std::string & c)
    {
        if (c.empty() || c[0] == '[' || c[0] == '{' || c[0] == '#' || (c[0] == '-' && (c.size() == 1 || c[1] == ' ')))
            return std::string::npos;
        size_t k = 0;
        if (c[0] == '"' || c[0] == '\'')
        {
            const char q = c[0];
            for (k = 1; k < c.size(); k++)
            {
                if (c[k] == '\\' && q == '"')
                {
                    k++;
                    continue;
                }
                if (c[k] == q)
                {
                    if (q == '\'' && k + 1 < c.size() && c[k + 1] == '\'')
                    {
                        k++;
                        continue;
                    }
                    break;
                }
            }
            k++;
            while (k < c.size() && c[k] == ' ')
                k++;
            return k < c.size() && c[k] == ':' && (k + 1 == c.size() || c[k + 1] == ' ') ? k : std::string::npos;
        }
        for (; k < c.size(); k++)
        {
            if (c[k] == ':' && (k + 1 == c.size() || c[k + 1] == ' ' || c[k + 1] == '\t'))
                return k;
            if (c[k] == '#' && k && c[k - 1] == ' ')
                return std::string::npos;
        }
        return std::string::npos;
    }

    //Func : key_text — in: raw — the key as written; out: its text (quoted keys unquoted)
    static std::string key_text(const std::string & raw)
    {
        const std::string t = trim(raw);
        if (!t.empty() && (t[0] == '"' || t[0] == '\''))
        {
            flow_t f(t);
            return f.quoted();
        }
        return t;
    }

    //Func : node — the node starting at the next content line deeper than parent; in: parent — its indent (-1: top); out: node
    node_t node(long parent)
    {
        skip();
        if (i >= L.size() || QML_CAST(long, indent(i)) <= parent)
            return node_t();
        const size_t ind = indent(i);
        const std::string c = L[i].substr(ind);
        if (c[0] == '-' && (c.size() == 1 || c[1] == ' '))
            return seq(ind);
        if (key_end(c) != std::string::npos)
            return map(ind);
        // a scalar on lines of its own (the value of a key above)
        const std::string first = c;
        i++;
        return value(first, QML_CAST(long, ind) - 1);
    }

    //Func : map — the block mapping whose keys stand at ind; in: ind; out: node
    node_t map(size_t ind)
    {
        node_t n;
        n.kind = node_t::MAP;
        for (;;)
        {
            skip();
            if (i >= L.size() || indent(i) < ind)
                return n;
            if (indent(i) > ind)
                return fail("mapping: a line indented more than its keys");
            const std::string c = L[i].substr(ind);
            const size_t k = key_end(c);
            if (k == std::string::npos)
            {
                if (c[0] == '-')
                    return n;                                           // a sequence at the indent of the keys: the parent's
                return fail("mapping: 'key: value' expected");
            }
            std::string key = key_text(c.substr(0, k));
            i++;
            node_t v = value(c.substr(k + 1), QML_CAST(long, ind), true);
            if (!err.empty())
                return n;
            n.map.emplace_back(std::move(key), std::move(v));
        }
    }

    //Func : seq — the block sequence whose dashes stand at ind; in: ind; out: node
    node_t seq(size_t ind)
    {
        node_t n;
        n.kind = node_t::SEQ;
        for (;;)
        {
            skip();
            if (i >= L.size() || indent(i) != ind)
                return n;
            const std::string c = L[i].substr(ind);
            if (!(c[0] == '-' && (c.size() == 1 || c[1] == ' ')))
                return n;
            size_t r = 1;
            while (r < c.size() && c[r] == ' ')
                r++;
            const std::string rest = c.substr(r);
            if (rest.empty() || rest[0] == '#')
            {
                i++;
                n.seq.push_back(node(QML_CAST(long, ind)));
            }
            else if (key_end(rest) != std::string::npos || (rest[0] == '-' && (rest.size() == 1 || rest[1] == ' ')))
            {
                // "- key: value" / "- - x": the item's node starts at the column after the dash
                L[i][ind] = ' ';
                n.seq.push_back(node(QML_CAST(long, ind)));
            }
            else
            {
                i++;
                n.seq.push_back(value(rest, QML_CAST(long, ind)));
            }
            if (!err.empty())
                return n;
        }
    }

    //Func : block_scalar — a literal (|) or folded (>) scalar under parent; in: head — "|", ">-" ...; parent; out: node
    node_t block_scalar(const std::string & head, long parent)
    {
        const bool folded = head[0] == '>';
        char chomp = 0;
        size_t explicit_ind = 0;
        for (size_t k = 1; k < head.size(); k++)
            if (head[k] == '-' || head[k] == '+')
                chomp = head[k];
            else if (isdigit(QML_CAST(unsigned char, head[k])))
                explicit_ind = QML_CAST(size_t, head[k] - '0');
        // the lines: blank ones, and those indented past the parent; the block's indent from its first content line
        std::vector<std::string> lines;
        size_t bind = explicit_ind ? QML_CAST(size_t, parent + 1) + explicit_ind - 1 : 0;
        while (i < L.size())
        {
            const std::string & l = L[i];
            if (trim(l).empty())
            {
                lines.push_back(std::string());
                i++;
                continue;
            }
            const size_t in = indent(i);
            if (QML_CAST(long, in) <= parent)
                break;
            if (!bind)
                bind = in;
            if (in < bind)
                break;
            lines.push_back(l.substr(bind));
            i++;
        }
        size_t trailing = 0;                                            // the blank lines at the end
        while (trailing < lines.size() && lines[lines.size() - 1 - trailing].empty())
            trailing++;
        std::vector<std::string> body(lines.begin(), lines.end() - QML_CAST(long, trailing));
        std::string o;
        if (!folded)
        {
            for (size_t k = 0; k < body.size(); k++)
                o += body[k] + (k + 1 < body.size() ? "\n" : "");
        }
        else
        {
            // folding: a line break between two text lines at the block's indent is a space, between lines where one is
            // indented more a newline; a break followed by empty lines is dropped and each empty line is a newline
            for (size_t k = 0; k < body.size(); k++)
            {
                const std::string & l = body[k];
                if (k && l.empty())
                {
                    o += '\n';
                    continue;
                }
                if (k && !body[k - 1].empty())
                {
                    const bool more = l[0] == ' ' || l[0] == '\t', prev_more = body[k - 1][0] == ' ' || body[k - 1][0] == '\t';
                    o += more || prev_more ? '\n' : ' ';
                }
                o += l;
            }
        }
        if (chomp == '+')
        {
            if (!body.empty())
                o += '\n';
            o.append(trailing, '\n');
        }
        else if (chomp == 0 && !body.empty())
            o += '\n';
        node_t n;
        n.kind = node_t::STR, n.s = o;
        return n;
    }

    //Func : value — the value after a key's ':' or a dash; in: rest — the text on that line; parent — the indent of the
    //       key or dash; is_map — a mapping value (a sequence may stand at the key's indent); out: node
    node_t value(const std::string & rest_raw, long parent, bool is_map = false)
    {
        const std::string rest = uncomment(rest_raw);
        if (rest.empty())
        {
            skip();
            if (i < L.size() && is_map && QML_CAST(long, indent(i)) == parent)
            {
                const std::string c = L[i].substr(indent(i));
                if (c[0] == '-' && (c.size() == 1 || c[1] == ' '))
                    return seq(indent(i));
            }
            return node(parent);
        }
        if (rest[0] == '|' || rest[0] == '>')
            return block_scalar(rest, parent);
        if (rest[0] == '[' || rest[0] == '{' || rest[0] == '"' || rest[0] == '\'')
        {
            // flow node or quoted scalar: more lines while it is not closed (lines deeper than the parent)
            std::string text = rest;
            for (;;)
            {
                flow_t f(text);
                node_t n = f.value();
                if (f.err.empty())
                {
                    f.ws();
                    if (f.p < text.size() && text[f.p] != '#')
                        return fail("text after a flow node or quoted scalar");
                    return n;
                }
                if (i >= L.size() || (!trim(L[i]).empty() && QML_CAST(long, indent(i)) <= parent))
                    return fail(f.err.c_str());
                text += "\n" + L[i++];
            }
        }
        // a plain scalar, continued on the deeper lines below it
        std::vector<std::string> parts{ rest };
        while (i < L.size())
        {
            if (trim(L[i]).empty())
            {
                size_t j = i;
                while (j < L.size() && trim(L[j]).empty())
                    j++;
                if (j >= L.size() || QML_CAST(long, indent(j)) <= parent)
                    break;
                parts.push_back(std::string());
                i++;
                continue;
            }
            if (QML_CAST(long, indent(i)) <= parent || trim(L[i])[0] == '#')
                break;
            parts.push_back(uncomment(L[i]));
            i++;
        }
        if (parts.size() == 1)
            return scalar_of(rest);
        node_t n;
        n.kind = node_t::STR, n.s = fold_lines(parts);
        return n;
    }
};

//------------------------------------------------------------
//Func : put_string
//  in: o (in/out); s — text
// out: none (s as a JSON string)
//------------------------------------------------------------
void put_string(std::string & o, const std::string & s)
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
//Func : put_node
//  in: o (in/out); n
// out: none (n as compact JSON)
//------------------------------------------------------------
void put_node(std::string & o, const node_t & n)
{
    switch (n.kind)
    {
    case node_t::NUL: o += "null"; break;
    case node_t::BOOL:
    case node_t::INT: o += n.s; break;
    case node_t::FLT:
        if (n.s == "inf" || n.s == "-inf" || n.s == "nan")
            put_string(o, n.s);
        else
            o += n.s;
        break;
    case node_t::STR: put_string(o, n.s); break;
    case node_t::SEQ:
        o += '[';
        for (size_t k = 0; k < n.seq.size(); k++)
        {
            if (k)
                o += ',';
            put_node(o, n.seq[k]);
        }
        o += ']';
        break;
    case node_t::MAP:
        o += '{';
        for (size_t k = 0; k < n.map.size(); k++)
        {
            if (k)
                o += ',';
            put_string(o, n.map[k].first);
            o += ':';
            put_node(o, n.map[k].second);
        }
        o += '}';
        break;
    default: break;
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_yaml_to_json
//  in: text, n; json (out); err (out)
// out: true when converted
//------------------------------------------------------------
bool qml_yaml_to_json(const char * text, size_t n, std::string * json, std::string * err)
{
    block_t b;
    size_t a = 0;
    for (size_t k = 0; k <= n; k++)
        if (k == n || text[k] == '\n')
        {
            std::string l(text + a, k - a);
            if (!l.empty() && l.back() == '\r')
                l.pop_back();
            b.L.push_back(l);
            a = k + 1;
        }
    if (!b.L.empty() && trim(b.L[0]) == "---")
        b.L[0].clear();
    node_t root = b.node(-1);
    b.skip();
    if (b.err.empty() && b.i < b.L.size())
        b.err = "text after the document's top node", b.err_line = b.i + 1;
    if (!b.err.empty())
    {
        if (err)
            *err = "line " + std::to_string(b.err_line) + ": " + b.err;
        return false;
    }
    json->clear();
    put_node(*json, root);
    return true;
}
