// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_call_syntax.cpp — tool call syntax from template renders (model/tokenizer/qml_call_syntax.h)

#include "model/tokenizer/qml_call_syntax.h"
#include "common/qml_json.h"

#include <algorithm>
#include <cstring>

namespace
{
//------------------------------------------------------------
//Type : probe_call_t — a call rendered for the analysis
//------------------------------------------------------------
struct probe_call_t
{
    std::string name;
    std::string args;           // JSON object text
};

//------------------------------------------------------------
//Func : trim
//  in: s
// out: s without white space at both ends
//------------------------------------------------------------
std::string trim(const std::string & s)
{
    size_t a = 0, b = s.size();
    while (a < b && isspace(QML_CAST(unsigned char, s[a])))
        a++;
    while (b > a && isspace(QML_CAST(unsigned char, s[b - 1])))
        b--;
    return s.substr(a, b - a);
}

//------------------------------------------------------------
//Func : common_prefix / common_suffix
//  in: a, b
// out: length of the longest common prefix / suffix
//------------------------------------------------------------
size_t common_prefix(const std::string & a, const std::string & b)
{
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n])
        n++;
    return n;
}
size_t common_suffix(const std::string & a, const std::string & b)
{
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[a.size() - 1 - n] == b[b.size() - 1 - n])
        n++;
    return n;
}

//------------------------------------------------------------
//Func : json_end
//the end of the JSON value (object or array) starting at text[i], strings and escapes respected
//  in: text; i — position of '{' or '['
// out: one past its closing bracket, npos when unbalanced
//------------------------------------------------------------
size_t json_end(const std::string & text, size_t i)
{
    int depth = 0;
    bool str = false;
    for (size_t k = i; k < text.size(); k++)
    {
        const char c = text[k];
        if (str)
        {
            if (c == '\\')
                k++;
            else if (c == '"')
                str = false;
            continue;
        }
        if (c == '"')
            str = true;
        else if (c == '{' || c == '[')
            depth++;
        else if (c == '}' || c == ']')
        {
            if (--depth == 0)
                return k + 1;
        }
    }
    return std::string::npos;
}

//------------------------------------------------------------
//Func : member
//  in: v — object; path — "a" or "a.b"
// out: the member, NULL when absent
//------------------------------------------------------------
const qml_json_t * member(const qml_json_t & v, const std::string & path)
{
    const size_t dot = path.find('.');
    const qml_json_t * m = v.get(path.substr(0, dot).c_str());
    if (!m || dot == std::string::npos)
        return m;
    return m->kind == qml_json_t::OBJ ? member(*m, path.substr(dot + 1)) : nullptr;
}

//------------------------------------------------------------
//Func : args_of
//the arguments object of a JSON call: an object, or a string holding one
//  in: a — member value; string (out) — it was a string
// out: object text, "" when it is neither
//------------------------------------------------------------
std::string args_of(const qml_json_t & a, bool * string)
{
    *string = false;
    if (a.kind == qml_json_t::OBJ)
        return qml_json_dump(a);
    qml_json_t inner;
    if (a.kind == qml_json_t::STR && qml_json_parse(a.str.data(), a.str.size(), &inner, nullptr) && inner.kind == qml_json_t::OBJ)
    {
        *string = true;
        return qml_json_dump(inner);
    }
    return "";
}

//------------------------------------------------------------
//Func : arg_value
//an argument value written between markers: JSON when it reads as JSON (numbers, booleans, objects), else text
//  in: text; exact — the white space around a text value belongs to it
// out: JSON value text
//------------------------------------------------------------
std::string arg_value(const std::string & text, bool exact)
{
    const std::string t = trim(text);
    qml_json_t v;
    if (!t.empty() && qml_json_parse(t.data(), t.size(), &v, nullptr) && v.kind != qml_json_t::STR)
        return qml_json_dump(v);
    std::string out;
    const std::string & as = exact ? text : t;
    qml_json_escape(out, as.data(), as.size());
    return out;
}

//------------------------------------------------------------
//Func : messages_with / tools_for
//  in: calls (none = an assistant message with plain content); content; args_as_string — arguments as JSON strings
// out: JSON texts for the render
//------------------------------------------------------------
std::string messages_with(const std::vector<probe_call_t> & calls, const std::string & content, bool args_as_string)
{
    std::string m = "[{\"role\":\"user\",\"content\":\"QMLQU3STION\"},{\"role\":\"assistant\",\"content\":";
    qml_json_escape(m, content.data(), content.size());
    if (!calls.empty())
    {
        m += ",\"tool_calls\":[";
        for (size_t i = 0; i < calls.size(); i++)
        {
            std::string a = calls[i].args;
            if (args_as_string)
            {
                std::string q;
                qml_json_escape(q, a.data(), a.size());
                a = q;
            }
            m += std::string(i ? "," : "") + "{\"type\":\"function\",\"id\":\"call_" + std::to_string(i) + "\",\"function\":{\"name\":";
            qml_json_escape(m, calls[i].name.data(), calls[i].name.size());
            m += ",\"arguments\":" + a + "}}";
        }
        m += "]";
    }
    return m + "}]";
}
std::string tools_for(const std::vector<probe_call_t> & calls)
{
    std::string t = "[";
    for (size_t i = 0; i < calls.size(); i++)
    {
        t += std::string(i ? "," : "") + "{\"type\":\"function\",\"function\":{\"name\":";
        qml_json_escape(t, calls[i].name.data(), calls[i].name.size());
        t += ",\"description\":\"probe\",\"parameters\":{\"type\":\"object\",\"properties\":{";
        qml_json_t a;
        qml_json_parse(calls[i].args.data(), calls[i].args.size(), &a, nullptr);
        for (size_t k = 0; k < a.obj.size(); k++)
        {
            const qml_json_t & v = a.obj[k].second;
            const char * ty = v.kind == qml_json_t::NUM ? "number" : v.kind == qml_json_t::OBJ ? "object" : v.kind == qml_json_t::ARR ? "array"
                            : v.kind == qml_json_t::BOOL ? "boolean" : "string";
            t += k ? "," : "";
            qml_json_escape(t, a.obj[k].first.data(), a.obj[k].first.size());
            t += std::string(":{\"type\":\"") + ty + "\"}";
        }
        t += "}}}}";
    }
    return t + "]";
}

//------------------------------------------------------------
//Type : prober_t — renders probe conversations, the arguments as objects or (when the template wants it) strings
//------------------------------------------------------------
struct prober_t
{
    const qml_call_render_fn & render;
    int args_string = -1;      // -1 unknown, 0 objects, 1 strings

    //------------------------------------------------------------
    //Func : run
    //  in: calls; content; out (out)
    // out: true when the template rendered it
    //------------------------------------------------------------
    bool run(const std::vector<probe_call_t> & calls, const std::string & content, const std::vector<probe_call_t> & tools, std::string * out)
    {
        const std::string tl = tools_for(tools);
        for (int as = args_string < 0 ? 0 : args_string; as <= (args_string < 0 ? 1 : args_string); as++)
            if (render(messages_with(calls, content, as == 1), tl, out))
            {
                if (!calls.empty())
                    args_string = as;
                return true;
            }
        return false;
    }
};

//------------------------------------------------------------
//Func : call_text
//the text a template writes for the calls: the render with them minus the render with plain content
//  in: p; calls; tools; out (out)
// out: true when both rendered and the calls changed the text
//------------------------------------------------------------
bool call_text(prober_t & p, const std::vector<probe_call_t> & calls, const std::vector<probe_call_t> & tools, std::string * out)
{
    std::string a, b;
    if (!p.run({}, "QMLC0NTENT", tools, &a) || !p.run(calls, "", tools, &b))
        return false;
    const size_t pre = common_prefix(a, b);
    const size_t suf = common_suffix(a.substr(pre), b.substr(pre));
    *out = b.substr(pre, b.size() - pre - suf);
    return !out->empty();
}

//------------------------------------------------------------
//Func : json_call_at
//a JSON object around position `at` of text that holds a call's name and arguments
//  in: text; at — where the name was found; name; key, value — one argument; s (out) — members found
//  in: obj_start (out), obj_end (out)
// out: true when found
//------------------------------------------------------------
bool json_call_at(const std::string & text, size_t at, const std::string & name, const std::string & key, const std::string & value,
                  qml_call_syntax_t * s, size_t * obj_start, size_t * obj_end)
{
    for (size_t i = at; i-- > 0;)
    {
        if (text[i] != '{')
            continue;
        const size_t e = json_end(text, i);
        if (e == std::string::npos || e <= at)
            continue;
        qml_json_t v;
        if (!qml_json_parse(text.data() + i, e - i, &v, nullptr) || v.kind != qml_json_t::OBJ)
            continue;
        for (const char * nm : { "name", "function.name" })
            for (const char * am : { "arguments", "parameters", "function.arguments", "function.parameters", "args" })
            {
                const qml_json_t * n = member(v, nm), * a = member(v, am);
                bool as_string = false;
                if (!n || n->kind != qml_json_t::STR || n->str != name || !a)
                    continue;
                const std::string args = args_of(*a, &as_string);
                qml_json_t av;
                const qml_json_t * kv = nullptr;
                if (args.empty() || !qml_json_parse(args.data(), args.size(), &av, nullptr) || !(kv = av.get(key.c_str())) ||
                    kv->kind != qml_json_t::STR || kv->str != value)
                    continue;
                s->name_member = nm;
                s->args_member = am;
                s->args_string = as_string;
                *obj_start = i;
                *obj_end = e;
                return true;
            }
    }
    return false;
}

//------------------------------------------------------------
//Func : find_syntax
//the analysis on probe renders
//  in: p; s (out)
// out: true when a syntax was found (not yet read back)
//------------------------------------------------------------
bool find_syntax(prober_t & p, qml_call_syntax_t * s)
{
    const probe_call_t c1 = { "qml_probe_alpha", "{\"qml_probe_k1\":\"QMLV4LUE1\"}" };
    const probe_call_t c2 = { "qml_probe_beta", "{\"qml_probe_k2\":\"QMLV4LUE2\",\"qml_probe_k3\":\"QMLV4LUE3\"}" };
    std::string h1, h2;
    if (!call_text(p, { c1 }, { c1, c2 }, &h1))
        return s->why = "the template writes no tool calls (or refuses the probe)", false;
    // some templates take one call per message (Llama 3.1): the JSON form needs only the first render
    s->multi = call_text(p, { c1, c2 }, { c1, c2 }, &h2);
    const size_t n1 = h1.find(c1.name);
    if (n1 == std::string::npos)
        return s->why = "the call text does not hold the call name", false;
    // JSON: the name and the arguments in one object
    size_t o1 = 0, e1 = 0;
    if (json_call_at(h1, n1, c1.name, "qml_probe_k1", "QMLV4LUE1", s, &o1, &e1))
    {
        s->mode = qml_call_syntax_t::JSON;
        std::string before = trim(h1.substr(0, o1));
        if (!before.empty() && before.back() == '[')
        {
            s->array = true;
            before = trim(before.substr(0, before.size() - 1));
        }
        s->start = before;
        return true;
    }
    const size_t n2a = h2.find(c1.name), n2b = h2.find(c2.name);
    if (!s->multi || n2a == std::string::npos || n2b == std::string::npos || n2b < n2a)
        return s->why = "the template writes no two calls with their names (needed to find the markers)", false;
    // tags: the second call's text after its name, with two arguments
    const std::string after2 = h2.substr(n2b + c2.name.size());
    const size_t k2 = after2.find("qml_probe_k2"), v2 = after2.find("QMLV4LUE2"), k3 = after2.find("qml_probe_k3"), v3 = after2.find("QMLV4LUE3");
    // the start of a call: what precedes the name both in the first render and before the second call
    const std::string pre1 = h1.substr(0, n1), between = h2.substr(n2a + c1.name.size(), n2b - n2a - c1.name.size());
    s->start = trim(pre1.substr(pre1.size() - common_suffix(pre1, between)));
    if (s->start.empty())
        return s->why = "no marker opens a call", false;
    const std::string post1 = h1.substr(n1 + c1.name.size());
    const size_t brace = post1.find('{');
    if (brace != std::string::npos)
    {
        const size_t be = json_end(post1, brace);
        qml_json_t av;
        const qml_json_t * kv = nullptr;
        if (be != std::string::npos && qml_json_parse(post1.data() + brace, be - brace, &av, nullptr) && (kv = av.get("qml_probe_k1")) &&
            kv->kind == qml_json_t::STR && kv->str == "QMLV4LUE1")
        {
            s->mode = qml_call_syntax_t::TAG_JSON;
            s->name_end = trim(post1.substr(0, brace));
            // the close: what follows the arguments in the first render and after the first call's arguments in the second
            const std::string rest1 = post1.substr(be);
            const size_t b2 = between.find('{'), b2e = b2 == std::string::npos ? std::string::npos : json_end(between, b2);
            const std::string rest2 = b2e == std::string::npos ? std::string() : between.substr(b2e);
            s->close = trim(rest1.substr(0, common_prefix(rest1, rest2)));
            return true;
        }
    }
    if (k2 == std::string::npos || v2 == std::string::npos || k3 == std::string::npos || v3 == std::string::npos || !(k2 < v2 && v2 < k3 && k3 < v3))
        return s->why = "the arguments are neither a JSON object nor between markers", false;
    const std::string head = after2.substr(0, k2), mid = after2.substr(k2 + 12, v2 - k2 - 12), mid3 = after2.substr(k3 + 12, v3 - k3 - 12);
    const std::string betw = after2.substr(v2 + 9, k3 - v2 - 9), tail = after2.substr(v3 + 9);
    if (trim(mid) != trim(mid3))
        return s->why = "the two arguments are written differently", false;
    s->mode = qml_call_syntax_t::TAG_ARGS;
    // between two arguments = the first's end + the second's start: the start is what also precedes the first
    // argument name; the end is the rest, cut to what also follows the last value
    // the argument start is the part shared by the text before the first argument name and the text between two
    // arguments, cut where a marker opens ("<", "[", "{"): "><parameter=" (a name ending in ">" and a value ending in
    // "</parameter>") splits as ">" + "<parameter=", "\n<arg_key>" as "\n" + "<arg_key>". When no cut leaves a name
    // end, the name ends where the first argument starts (name_end empty)
    const size_t shared = common_suffix(head, betw);
    auto opens = [](char c) { return c == '<' || c == '[' || c == '{'; };
    size_t sfx = 0;
    for (size_t k = shared; k > 0 && !sfx; k--)
    {
        const size_t pos = head.size() - k;
        if (pos > 0 && opens(head[pos]))
            sfx = k;
    }
    const bool name_open = !sfx && shared == head.size() && !trim(head).empty() && opens(trim(head)[0]);
    if (name_open)
        sfx = shared;
    else if (!sfx)
        sfx = shared;
    s->arg_start = trim(head.substr(head.size() - sfx));
    s->arg_mid = trim(mid);
    s->arg_exact = !mid.empty() && !betw.empty() && !isspace(QML_CAST(unsigned char, mid.back())) && !isspace(QML_CAST(unsigned char, betw[0]));
    const std::string end_part = betw.substr(0, betw.size() - sfx);
    s->arg_end = trim(end_part.substr(0, common_prefix(end_part, tail)));
    const std::string ne = head.substr(0, head.size() - sfx);
    s->name_end = name_open ? std::string() : trim(ne).empty() ? ne : trim(ne);   // a line end alone stays (GLM)
    // the close: after the last argument's end, in the first render and in the second
    const size_t ae1 = post1.find(s->arg_end, post1.find("QMLV4LUE1"));
    const std::string rest1 = ae1 == std::string::npos ? std::string() : trim(post1.substr(ae1 + s->arg_end.size()));
    const size_t ae2 = tail.find(s->arg_end);
    const std::string rest2 = ae2 == std::string::npos ? std::string() : trim(tail.substr(ae2 + s->arg_end.size()));
    s->close = trim(rest1.substr(0, common_prefix(rest1, rest2)));
    if (s->arg_start.empty() || s->arg_mid.empty())
        return s->mode = qml_call_syntax_t::NONE, s->why = "no marker around argument names", false;
    return true;
}

//------------------------------------------------------------
//Func : skip_ws
//  in: t; i
// out: first position at or after i that is not white space
//------------------------------------------------------------
size_t skip_ws(const std::string & t, size_t i)
{
    while (i < t.size() && isspace(QML_CAST(unsigned char, t[i])))
        i++;
    return i;
}

//------------------------------------------------------------
//Func : json_call
//one JSON call object
//  in: s; v — the object; calls (out)
// out: true when it holds a name and arguments as the syntax says
//------------------------------------------------------------
bool json_call(const qml_call_syntax_t & s, const qml_json_t & v, std::vector<std::pair<std::string, std::string>> * calls)
{
    const qml_json_t * n = member(v, s.name_member), * a = member(v, s.args_member);
    bool as_string = false;
    if (!n || n->kind != qml_json_t::STR)
        return false;
    const std::string args = a ? args_of(*a, &as_string) : std::string("{}");
    if (args.empty())
        return false;
    calls->emplace_back(n->str, args);
    return true;
}
} // namespace

//------------------------------------------------------------
//Func : qml_call_syntax_parse
//  in: s; text; content (out); calls (out); value
// out: number of calls
//------------------------------------------------------------
size_t qml_call_syntax_parse(const qml_call_syntax_t & s, const std::string & text, std::string * content,
                             std::vector<std::pair<std::string, std::string>> * calls, const qml_call_value_fn & value)
{
    calls->clear();
    content->clear();
    if (s.mode == qml_call_syntax_t::NONE)
    {
        *content = trim(text);
        return 0;
    }
    // a tag call without the wrapper around its tag: a start "<tool_call>\n<function=" written as "<function=", closed by
    // "</function>" with or without "</tool_call>". Qwen3-Coder writes such calls now and then; vLLM's and llama.cpp's
    // parsers of that format read them too
    const bool tag = s.mode == qml_call_syntax_t::TAG_JSON || s.mode == qml_call_syntax_t::TAG_ARGS;
    const size_t sp = tag ? s.start.rfind('<') : std::string::npos, cp = tag ? s.close.rfind('<') : std::string::npos;
    const std::string start_in = sp != std::string::npos && sp > 0 ? s.start.substr(sp) : std::string();
    const std::string close_in = cp != std::string::npos && cp > 0 ? trim(s.close.substr(0, cp)) : std::string();
    std::string out;
    size_t at = 0;
    for (;;)
    {
        size_t b = s.start.empty() ? (at == 0 ? skip_ws(text, 0) : std::string::npos) : text.find(s.start, at);
        const size_t bi = start_in.empty() ? std::string::npos : text.find(start_in, at);
        const bool bare = bi < b;                               // the tag comes first and no wrapper opens it
        if (bare)
            b = bi;
        if (b == std::string::npos || b >= text.size())
        {
            out += text.substr(std::min(at, text.size()));
            break;
        }
        const size_t start_n = bare ? start_in.size() : s.start.size();
        size_t i = skip_ws(text, b + start_n);
        size_t end = std::string::npos;
        std::vector<std::pair<std::string, std::string>> got;
        if (s.mode == qml_call_syntax_t::JSON)
        {
            // the object (or, for an array syntax, the array of objects) after the start
            if (s.start.empty() || s.array || (i < text.size() && text[i] == '{'))
            {
                if (s.array && i < text.size() && text[i] != '[' && !s.start.empty() && s.start.back() != '[')
                    i = std::string::npos;
                if (i != std::string::npos && i < text.size() && (text[i] == '{' || text[i] == '['))
                {
                    const size_t e = json_end(text, i);
                    qml_json_t v;
                    if (e != std::string::npos && qml_json_parse(text.data() + i, e - i, &v, nullptr))
                    {
                        bool ok = true;
                        if (v.kind == qml_json_t::ARR)
                            for (const qml_json_t & x : v.arr)
                                ok = ok && json_call(s, x, &got);
                        else
                            ok = json_call(s, v, &got);
                        if (ok && !got.empty())
                        {
                            end = e;
                            // a closing marker right after the object (</tool_call>, ]) is part of the call
                            const size_t k = skip_ws(text, end);
                            for (const char * close : { "</tool_call>", "]" })
                                if (text.compare(k, strlen(close), close) == 0)
                                    end = k + strlen(close);
                        }
                    }
                }
            }
            if (s.start.empty() && end != std::string::npos && trim(text.substr(end)).size())
                end = std::string::npos;                       // a bare JSON call is the whole answer
        }
        else
        {
            const std::string & close_at = bare && !close_in.empty() ? close_in : s.close;   // the nearer end of the call
            const size_t ce = close_at.empty() ? std::string::npos : text.find(close_at, i);
            // the name ends at its own marker, or (no such marker) where the first argument or the close starts
            size_t ne = s.name_end.empty() ? std::min(s.arg_start.empty() ? std::string::npos : text.find(s.arg_start, i), ce)
                                           : text.find(s.name_end, i);
            if (ne != std::string::npos && (ce == std::string::npos || ne < ce))
            {
                const std::string name = trim(text.substr(i, ne - i));
                size_t j = skip_ws(text, ne + s.name_end.size());
                std::string args;
                if (s.mode == qml_call_syntax_t::TAG_JSON && j < text.size() && text[j] == '{')
                {
                    const size_t e = json_end(text, j);
                    qml_json_t v;
                    if (e != std::string::npos && qml_json_parse(text.data() + j, e - j, &v, nullptr) && v.kind == qml_json_t::OBJ)
                    {
                        args = qml_json_dump(v);
                        j = e;
                    }
                }
                else if (s.mode == qml_call_syntax_t::TAG_ARGS)
                {
                    args = "{";
                    for (;;)
                    {
                        const size_t k = skip_ws(text, j);
                        if (text.compare(k, s.arg_start.size(), s.arg_start) != 0)
                            break;
                        const size_t m = text.find(s.arg_mid, k + s.arg_start.size());
                        const size_t ve = m == std::string::npos ? std::string::npos : text.find(s.arg_end, m + s.arg_mid.size());
                        if (ve == std::string::npos)
                        {
                            args.clear();
                            break;
                        }
                        const std::string key = trim(text.substr(k + s.arg_start.size(), m - k - s.arg_start.size()));
                        args += args.size() > 1 ? "," : "";
                        qml_json_escape(args, key.data(), key.size());
                        args += ":";
                        const std::string v = text.substr(m + s.arg_mid.size(), ve - m - s.arg_mid.size());
                        if (value)
                            value(name, key, s.arg_exact ? v : trim(v), args);
                        else
                            args += arg_value(v, s.arg_exact);
                        j = ve + s.arg_end.size();
                    }
                    if (!args.empty())
                        args += "}";
                }
                if (!name.empty() && !args.empty())
                {
                    j = skip_ws(text, j);
                    if (!s.close.empty() && text.compare(j, s.close.size(), s.close) == 0)
                        j += s.close.size();
                    else if (bare && !close_in.empty() && text.compare(j, close_in.size(), close_in) == 0)
                        j += close_in.size();
                    else if (!s.close.empty())
                        j = std::string::npos;                  // a call without its close is not taken
                    if (j != std::string::npos)
                    {
                        got.emplace_back(name, args);
                        end = j;
                    }
                }
            }
        }
        if (end == std::string::npos)
        {
            // not a call: the text stays content
            const size_t step = s.start.empty() ? text.size() : b + start_n;
            out += text.substr(at, step - at);
            at = step;
            if (s.start.empty())
                break;
            continue;
        }
        out += text.substr(at, b - at);
        calls->insert(calls->end(), got.begin(), got.end());
        at = end;
    }
    *content = trim(out);
    return calls->size();
}

//------------------------------------------------------------
//Func : qml_call_syntax_find
//  in: render; out (out)
// out: true when found and read back
//------------------------------------------------------------
bool qml_call_syntax_find(const qml_call_render_fn & render, qml_call_syntax_t * out)
{
    *out = qml_call_syntax_t();
    prober_t p { render };
    qml_call_syntax_t s;
    if (!find_syntax(p, &s))
    {
        out->why = s.why;
        return false;
    }
    // read back: other names, values with quotes, a newline, markup characters, numbers and a nested object
    const std::vector<std::vector<probe_call_t>> cases = {
        { { "get_weather", "{\"city\":\"Seoul \\\"Gangnam\\\"\",\"days\":3}" } },
        { { "lookup_v2", "{\"q\":\"a<b> & c\\nnext line\"}" }, { "save_note", "{\"text\":\"ok\",\"tags\":{\"k\":[1,2]}}" } },
    };
    for (const auto & calls : cases)
    {
        if (calls.size() > 1 && !s.multi)
            continue;
        std::string text;
        if (!call_text(p, calls, calls, &text))
        {
            out->why = "the template refuses a read-back probe";
            return false;
        }
        std::string content;
        std::vector<std::pair<std::string, std::string>> got;
        qml_call_syntax_parse(s, text, &content, &got);
        bool same = got.size() == calls.size() && content.empty();
        for (size_t i = 0; same && i < calls.size(); i++)
        {
            qml_json_t a, b;
            same = got[i].first == calls[i].name && qml_json_parse(got[i].second.data(), got[i].second.size(), &a, nullptr) &&
                   qml_json_parse(calls[i].args.data(), calls[i].args.size(), &b, nullptr) && qml_json_dump(a) == qml_json_dump(b);
        }
        if (!same)
        {
            // the candidate stays in out for diagnostics (mode NONE: not used)
            *out = s;
            out->mode = qml_call_syntax_t::NONE;
            out->why = "the syntax found does not read back the template's own calls (" + calls[0].name + ")";
            return false;
        }
    }
    *out = s;
    out->why.clear();
    return true;
}

//------------------------------------------------------------
//Func : qml_call_syntax_json
//  in: s
// out: JSON object text
//------------------------------------------------------------
std::string qml_call_syntax_json(const qml_call_syntax_t & s)
{
    static const char * const modes[] = { "none", "json", "tag_json", "tag_args" };
    std::string j = std::string("{\"mode\":\"") + modes[s.mode] + "\"";
    auto add = [&](const char * k, const std::string & v) {
        if (v.empty())
            return;
        j += std::string(",\"") + k + "\":";
        qml_json_escape(j, v.data(), v.size());
    };
    add("start", s.start);
    add("name_member", s.name_member);
    add("args_member", s.args_member);
    if (s.mode == qml_call_syntax_t::JSON)
        j += std::string(",\"args_string\":") + (s.args_string ? "true" : "false") + ",\"array\":" + (s.array ? "true" : "false");
    add("name_end", s.name_end);
    add("close", s.close);
    add("arg_start", s.arg_start);
    add("arg_mid", s.arg_mid);
    add("arg_end", s.arg_end);
    add("why", s.why);
    return j + "}";
}
