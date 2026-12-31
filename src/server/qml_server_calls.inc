// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_calls.inc — tool-call text of the models: parsing, gate checks, call JSON, message conversion.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : trim_ws
//  in: t — text
// out: t without ASCII white space at both ends
//------------------------------------------------------------
std::string trim_ws(const std::string & t)
{
    const size_t a = t.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : t.substr(a, t.find_last_not_of(" \t\r\n") - a + 1);
}

//------------------------------------------------------------
//Func : img_key_text
//a text's image places "\x1e" k "\x1f" written with their attachment ids, as the engine holds the text (its prefix-caching
//hash tells images apart)
//  in: text; ids — the request's attachments
// out: text
//------------------------------------------------------------
std::string img_key_text(const std::string & text, const std::vector<std::string> & ids)
{
    if (ids.empty() || text.find('\x1e') == std::string::npos)
        return text;
    std::string o;
    for (size_t i = 0; i < text.size(); i++)
    {
        const size_t z = text[i] == '\x1e' ? text.find('\x1f', i + 1) : std::string::npos;
        size_t k = 0;
        bool num = z != std::string::npos && z > i + 1 && z - i - 1 <= 6;
        for (size_t j = i + 1; num && j < z; j++)
            num = isdigit(QML_CAST(unsigned char, text[j])) != 0, k = k * 10 + QML_CAST(size_t, text[j] - '0');
        if (!num || k >= ids.size())
        {
            o += text[i];
            continue;
        }
        o += "\x1e" + ids[k] + "\x1f";
        i = z;
    }
    return o;
}

//------------------------------------------------------------
//Func : canon
//text a message stands for in the prefix-caching hash: the content, then each tool call's name and
//arguments as the server returned them (the client sends them back)
//  in: text — content; calls — tool calls
// out: text
//------------------------------------------------------------
std::string canon(const std::string & text, const std::vector<std::pair<std::string, std::string>> & calls)
{
    if (calls.empty())
        return text;
    std::string o = text + "\n<tool_calls>";
    for (const auto & c : calls)
        o += "\n" + c.first + " " + c.second;
    return o;
}

//------------------------------------------------------------
//Func : args_text
//  in: v — arguments as the model or the client wrote them (object, or a string holding JSON)
// out: compact JSON text of the arguments
//------------------------------------------------------------
std::string args_text(const qml_json_t & v)
{
    if (v.kind == qml_json_t::STR)
    {
        qml_json_t p;
        if (qml_json_parse(v.str.data(), v.str.size(), &p, nullptr))
            return qml_json_dump(p);
        return v.str;
    }
    return qml_json_dump(v);
}

//------------------------------------------------------------
//Func : raw_args
//the arguments text as the model wrote it inside a call object (the value of "key")
//  in: js — call object text; key — member name; v — parsed value of the member
// out: the raw text of the value when it can be found and parses to the same value, else its dump
//------------------------------------------------------------
std::string raw_args(const std::string & js, const char * key, const qml_json_t & v)
{
    if (v.kind == qml_json_t::OBJ || v.kind == qml_json_t::ARR)
    {
        const size_t k = js.find(std::string("\"") + key + "\"");
        const size_t colon = k == std::string::npos ? k : js.find(':', k);
        const char open = v.kind == qml_json_t::OBJ ? '{' : '[', close = v.kind == qml_json_t::OBJ ? '}' : ']';
        const size_t a = colon == std::string::npos ? colon : js.find(open, colon);
        if (a != std::string::npos)
        {
            // the matching bracket, strings skipped
            int depth = 0;
            bool in_str = false;
            for (size_t i = a; i < js.size(); i++)
            {
                const char ch = js[i];
                if (in_str)
                {
                    if (ch == '\\')
                        i++;
                    else if (ch == '"')
                        in_str = false;
                    continue;
                }
                if (ch == '"')
                    in_str = true;
                else if (ch == open)
                    depth++;
                else if (ch == close && --depth == 0)
                {
                    const std::string r = js.substr(a, i - a + 1);
                    qml_json_t p;
                    if (qml_json_parse(r.data(), r.size(), &p, nullptr) && qml_json_dump(p) == qml_json_dump(v))
                        return r;
                    break;
                }
            }
        }
    }
    return args_text(v);
}

//------------------------------------------------------------
//Func : parse_answer
//an answer split into reasoning, content and tool calls as each template writes them: harmony
//messages with to=functions.NAME, ChatML <tool_call> blocks, Llama 3 a {"name", "parameters"} object
//  in: kind — qml_template_kind_t; raw — answer with control tokens rendered; tools — calls looked for
//  in: content (out), reasoning (out), calls (out); defs — the request's tools (argument types)
//  in: r_open, r_close — reasoning markers of the model (chat spec reasoning rule)
// out: none
//------------------------------------------------------------
//------------------------------------------------------------
//Func : param_value
//a parameter value written as text (Qwen3.5 "<parameter=K>", GLM "<arg_value>") as JSON: a string when the tool's
//schema says so (or the text is no JSON value), else the JSON value the text is (llama.cpp reads them by schema)
//  in: defs — the request's tools (JSON); name — function; key — parameter; text — value; out (out) — JSON appended
// out: none
//------------------------------------------------------------
void param_value(const std::string & defs, const std::string & name, const std::string & key, const std::string & text, std::string & out)
{
    std::string type;
    qml_json_t d;
    if (!defs.empty() && qml_json_parse(defs.data(), defs.size(), &d, nullptr) && d.kind == qml_json_t::ARR)
        for (const qml_json_t & t : d.arr)
        {
            const qml_json_t * f = t.get("function");
            const qml_json_t * n = f ? f->get("name") : nullptr;
            const qml_json_t * pr = f && f->get("parameters") ? f->get("parameters")->get("properties") : nullptr;
            const qml_json_t * pk = pr ? pr->get(key.c_str()) : nullptr;
            if (n && n->str == name && pk && pk->get("type") && pk->get("type")->kind == qml_json_t::STR)
                type = pk->get("type")->str;
        }
    qml_json_t v;
    if (type != "string" && qml_json_parse(text.data(), text.size(), &v, nullptr))
        out += qml_json_dump(v);
    else
        qml_json_escape(out, text.data(), text.size());
}

//------------------------------------------------------------
//Func : dsml_calls
//the calls of a DeepSeek-V4.1 <｜DSML｜ calls> block (its encoder's parse_tool_calls): per <｜DSML｜ invoke name="NAME"> its
//<｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter> items as the arguments object, string="true" values
//as JSON strings, string="false" values as the JSON they are (a value that is no JSON goes in as a string)
//A call whose own end tag the model left out (</｜DSML｜ invoke>; H200 service 2026-12-23) reads too when nothing of it can be missing: the
//block is closed, the call has parameters, each closed, and right after them comes the next call or the block's end
//  in: body — the block's text between its open and close tags; closed — the block's close tag was there; calls (out) — (name,
//      arguments JSON) appended
// out: true when the block held at least one call and every call read
//------------------------------------------------------------
bool dsml_calls(const std::string & body, bool closed, std::vector<std::pair<std::string, std::string>> & calls)
{
    static const std::string inv = "<｜DSML｜ invoke name=\"", inv_end = "</｜DSML｜ invoke>", par = "<｜DSML｜ parameter name=\"",
                             par_end = "</｜DSML｜ parameter>";
    std::vector<std::pair<std::string, std::string>> got;
    // the first byte that is no white space after the closed parameters from p on; npos without parameters
    auto after_params = [&](size_t p) {
        for (bool any = false;; any = true)
        {
            p = std::min(body.find_first_not_of(" \t\r\n", p), body.size());
            if (body.compare(p, par.size(), par) != 0)
                return any ? p : std::string::npos;
            const size_t g = body.find("\">", p + par.size()), pe = g == std::string::npos ? g : body.find(par_end, g);
            if (pe == std::string::npos)
                return pe;
            p = pe + par_end.size();
        }
    };
    size_t at = 0;
    for (;;)
    {
        const size_t b = body.find(inv, at);
        if (b == std::string::npos)
            break;
        const size_t q = body.find("\">", b + inv.size());
        const size_t s = closed && q != std::string::npos ? after_params(q + 2) : std::string::npos;
        const bool no_end = s != std::string::npos && (s == body.size() || body.compare(s, inv.size(), inv) == 0);
        const size_t e = no_end ? s : q == std::string::npos ? std::string::npos : body.find(inv_end, q);
        if (e == std::string::npos)
            return false;
        const std::string name = body.substr(b + inv.size(), q - b - inv.size());
        std::string args = "{";
        size_t p = q + 2;
        int n = 0;
        for (;;)
        {
            const size_t pb = body.find(par, p);
            if (pb == std::string::npos || pb > e)
                break;
            const size_t kq = body.find('"', pb + par.size());
            const size_t sq = kq == std::string::npos ? std::string::npos : body.find("string=\"", kq);
            const size_t gt = sq == std::string::npos ? std::string::npos : body.find("\">", sq);
            const size_t pe = gt == std::string::npos ? std::string::npos : body.find(par_end, gt);
            if (pe == std::string::npos || pe > e)
                return false;
            const std::string key = body.substr(pb + par.size(), kq - pb - par.size());
            const std::string flag = body.substr(sq + 8, gt - sq - 8);
            const std::string val = body.substr(gt + 2, pe - gt - 2);
            args += n++ ? ", " : "";
            qml_json_escape(args, key.data(), key.size());
            args += ": ";
            qml_json_t v;
            if (flag == "false" && qml_json_parse(val.data(), val.size(), &v, nullptr))
                args += val;                                   // the JSON as the model wrote it
            else
                qml_json_escape(args, val.data(), val.size());
            p = pe + par_end.size();
        }
        got.emplace_back(name, args + "}");
        at = no_end ? e : e + inv_end.size();
    }
    if (got.empty())
        return false;
    calls.insert(calls.end(), got.begin(), got.end());
    return true;
}

//------------------------------------------------------------
//Func : xml_call
//one call in the XML forms inside <tool_call>: Qwen3.5 / Qwen3-Coder "<function=NAME><parameter=K>V</parameter>..."
//and GLM "NAME<arg_key>K</arg_key><arg_value>V</arg_value>..."
//  in: body — text inside <tool_call> ... </tool_call>; defs — tools; name (out), args (out) — JSON object
// out: true when body is one of them
//------------------------------------------------------------
bool xml_call(const std::string & body, const std::string & defs, std::string * name, std::string * args)
{
    auto strip_nl = [](std::string v) {
        if (!v.empty() && v.front() == '\n')
            v.erase(0, 1);
        if (!v.empty() && v.back() == '\n')
            v.pop_back();
        return v;
    };
    const std::string b = trim_ws(body);
    std::string a = "{";
    if (b.compare(0, 10, "<function=") == 0)
    {
        const size_t ne = b.find('>');
        if (ne == std::string::npos)
            return false;
        *name = trim_ws(b.substr(10, ne - 10));
        size_t at = ne + 1;
        for (bool first = true;; first = false)
        {
            const size_t p = b.find("<parameter=", at);
            if (p == std::string::npos)
                break;
            const size_t ke = b.find('>', p);
            const size_t ve = b.find("</parameter>", ke);
            if (ke == std::string::npos || ve == std::string::npos)
                return false;
            const std::string key = trim_ws(b.substr(p + 11, ke - p - 11));
            a += first ? "" : ",";
            qml_json_escape(a, key.data(), key.size());
            a += ":";
            param_value(defs, *name, key, strip_nl(b.substr(ke + 1, ve - ke - 1)), a);
            at = ve + 12;
        }
        *args = a + "}";
        return !name->empty();
    }
    const size_t k0 = b.find("<arg_key>");
    if (k0 == std::string::npos && b.find('<') != std::string::npos)
        return false;
    *name = trim_ws(b.substr(0, k0 == std::string::npos ? b.size() : k0));
    if (name->empty() || name->find_first_of("{}\"") != std::string::npos)
        return false;
    size_t at = k0 == std::string::npos ? b.size() : k0;
    for (bool first = true;; first = false)
    {
        const size_t k = b.find("<arg_key>", at);
        if (k == std::string::npos)
            break;
        const size_t ke = b.find("</arg_key>", k);
        const size_t v = b.find("<arg_value>", ke);
        const size_t ve = b.find("</arg_value>", v);
        if (ke == std::string::npos || v == std::string::npos || ve == std::string::npos)
            return false;
        const std::string key = trim_ws(b.substr(k + 9, ke - k - 9));
        a += first ? "" : ",";
        qml_json_escape(a, key.data(), key.size());
        a += ":";
        param_value(defs, *name, key, b.substr(v + 11, ve - v - 11), a);
        at = ve + 12;
    }
    *args = a + "}";
    return true;
}

//------------------------------------------------------------
//Func : gemma4_value
//one value of Gemma 4's call syntax as JSON (llama.cpp gemma4 rules): strings in <|"|> quotes, objects with bare
//keys up to ':', arrays, numbers, true / false / null
//  in: s — text; i (in/out) — position; out (out) — JSON appended; depth
// out: true when a value was read
//------------------------------------------------------------
bool gemma4_value(const std::string & s, size_t & i, std::string & out, int depth)
{
    static const std::string q = "<|\"|>";
    auto ws = [&]() {
        while (i < s.size() && isspace(QML_CAST(unsigned char, s[i])))
            i++;
    };
    ws();
    if (i >= s.size() || depth > 32)
        return false;
    if (s.compare(i, q.size(), q) == 0)
    {
        const size_t e = s.find(q, i + q.size());
        if (e == std::string::npos)
            return false;
        qml_json_escape(out, s.data() + i + q.size(), e - i - q.size());
        i = e + q.size();
        return true;
    }
    if (s[i] == '{' || s[i] == '[')
    {
        const bool obj = s[i] == '{';
        out += s[i++];
        ws();
        if (i < s.size() && s[i] == (obj ? '}' : ']'))
        {
            out += s[i++];
            return true;
        }
        for (bool first = true;; first = false)
        {
            ws();
            if (!first)
                out += ',';
            if (obj)
            {
                const size_t c = s.find(':', i);
                if (c == std::string::npos)
                    return false;
                std::string key = s.substr(i, c - i);
                while (!key.empty() && isspace(QML_CAST(unsigned char, key.back())))
                    key.pop_back();
                if (key.empty() || key.find_first_of("{}[],<>\"") != std::string::npos)
                    return false;                     // a bare key, not text past a bracket ("{accent" after a wrong "]")
                qml_json_escape(out, key.data(), key.size());
                out += ':';
                i = c + 1;
            }
            if (!gemma4_value(s, i, out, depth + 1))
                return false;
            ws();
            if (i < s.size() && s[i] == ',')
            {
                i++;
                continue;
            }
            if (i < s.size() && s[i] == (obj ? '}' : ']'))
            {
                out += s[i++];
                return true;
            }
            return false;
        }
    }
    size_t e = i;
    while (e < s.size() && (isalnum(QML_CAST(unsigned char, s[e])) || s[e] == '.' || s[e] == '-' || s[e] == '+'))
        e++;
    const std::string tok = s.substr(i, e - i);
    qml_json_t v;
    if (tok.empty() || !qml_json_parse(tok.data(), tok.size(), &v, nullptr))
        return false;
    out += tok;
    i = e;
    return true;
}

//------------------------------------------------------------
//Func : gemma4_trim
//arguments with closing brackets too many, as in trim_closers of the tool gate: the read stops at the place where a
//closer came too early (`columns:[{..}],{..}],` : the object after "]," is no key), so the closers before that place,
//nearest first, are taken out one at a time. Only ']' and '}' outside strings are removed; nothing is added (Gemma 4
//31B slide__create, H200: the raw call text went out as the answer)
//  in: s — "{...}" in Gemma 4's call syntax; out (out) — JSON object text; tries — read attempts left (in / out)
// out: true when out holds an object
//------------------------------------------------------------
bool gemma4_trim(const std::string & s, std::string * out, int * tries)
{
    static const std::string q = "<|\"|>";
    if ((*tries)-- <= 0)
        return false;
    size_t i = 0;
    std::string o;
    if (gemma4_value(s, i, o, 0) && !o.empty() && o[0] == '{')
    {
        *out = o;
        return true;
    }
    std::vector<size_t> closers;                    // outside strings, before the place the read stopped
    for (size_t k = 0; k < std::min(i, s.size()); ++k)
    {
        if (s.compare(k, q.size(), q) == 0)
        {
            const size_t e = s.find(q, k + q.size());
            if (e == std::string::npos)
                break;
            k = e + q.size() - 1;
        }
        else if (s[k] == ']' || s[k] == '}')
            closers.push_back(k);
    }
    for (size_t n = 0; n < closers.size() && n < 4; ++n)
    {
        const size_t k = closers[closers.size() - 1 - n];
        if (gemma4_trim(s.substr(0, k) + s.substr(k + 1), out, tries))
            return true;
    }
    return false;
}

//------------------------------------------------------------
//Func : gemma4_args
//  in: s — "{...}" in Gemma 4's call syntax; out (out) — JSON object text
// out: true when s is one object, also after gemma4_trim
//------------------------------------------------------------
bool gemma4_args(const std::string & s, std::string * out)
{
    int tries = 16;
    return gemma4_trim(s, out, &tries);
}

//------------------------------------------------------------
//Func : gemma4_unclosed
//arguments whose string value was not closed: the model wrote the next argument right after the text, without the
//closing <|"|> (Gemma 4 31B slide__create, H200: `template:<|"|><style>..</style>,title:<|"|>..` four times
//in one chat, each refused). A closing <|"|> is put in front of a ",KEY:" whose KEY is a parameter of the tool and
//whose value starts there (a string, an object, an array, a number, true / false / null); the first such place, of
//at most 8, that reads as one object whose top-level keys are all parameters of the tool, each once, is taken.
//Nothing is removed or changed; a call that reads as written never comes here
//  in: defs — the request's tools (JSON); name — function; s — "{...}" in Gemma 4's call syntax
//  in: out (out) — JSON object text; key (out) — the parameter in front of which the string was closed
// out: true when out holds such an object
//------------------------------------------------------------
bool gemma4_unclosed(const std::string & defs, const std::string & name, const std::string & s, std::string * out, std::string * key)
{
    static const std::string q = "<|\"|>";
    std::set<std::string> params;
    qml_json_t d;
    if (!defs.empty() && qml_json_parse(defs.data(), defs.size(), &d, nullptr) && d.kind == qml_json_t::ARR)
        for (const qml_json_t & t : d.arr)
        {
            const qml_json_t * f = t.get("function");
            const qml_json_t * n = f ? f->get("name") : nullptr;
            const qml_json_t * pr = f && f->get("parameters") ? f->get("parameters")->get("properties") : nullptr;
            if (n && n->str == name && pr && pr->kind == qml_json_t::OBJ)
                for (const auto & m : pr->obj)
                    params.insert(m.first);
        }
    if (params.empty())
        return false;
    int tried = 0;
    for (size_t at = s.find(','); at != std::string::npos && tried < 8; at = s.find(',', at + 1))
    {
        size_t c = s.find(':', at + 1);
        if (c == std::string::npos)
            break;
        const std::string k = trim_ws(s.substr(at + 1, c - at - 1));
        if (!params.count(k))
            continue;
        size_t v = c + 1;
        while (v < s.size() && isspace(QML_CAST(unsigned char, s[v])))
            v++;
        const bool starts = v < s.size() && (s.compare(v, q.size(), q) == 0 || s[v] == '{' || s[v] == '[' || s[v] == '-' ||
                                             isdigit(QML_CAST(unsigned char, s[v])) || s.compare(v, 4, "true") == 0 ||
                                             s.compare(v, 5, "false") == 0 || s.compare(v, 4, "null") == 0);
        if (!starts)
            continue;
        tried++;
        std::string j;
        if (!gemma4_args(s.substr(0, at) + q + s.substr(at), &j))
            continue;
        qml_json_t o;
        if (!qml_json_parse(j.data(), j.size(), &o, nullptr) || o.kind != qml_json_t::OBJ)
            continue;
        std::set<std::string> seen;
        bool ok = true;
        for (const auto & m : o.obj)
            ok = ok && params.count(m.first) && seen.insert(m.first).second;
        if (!ok)
            continue;
        *out = j;
        *key = k;
        return true;
    }
    return false;
}

//------------------------------------------------------------
//Func : gbnf_text
//  in: v — text
// out: it as a GBNF literal
//------------------------------------------------------------
std::string gbnf_text(const std::string & v)
{
    std::string o = "\"";
    for (const char ch : v)
        o += ch == '"' ? std::string("\\\"") : ch == '\\' ? std::string("\\\\") : ch == '\n' ? std::string("\\n") : std::string(1, ch);
    return o + "\"";
}

//------------------------------------------------------------
//Func : schema_is_json
//  in: v — a parameter's schema; params — the tool's parameters schema (its $defs); depth — references followed
// out: true when every value of it is written as JSON (numbers, booleans, null, objects, arrays); false when text may come
//------------------------------------------------------------
bool schema_is_json(const qml_json_t & v, const qml_json_t & params, int depth = 0)
{
    if (v.kind != qml_json_t::OBJ || depth > 8)
        return false;
    if (const qml_json_t * r = v.get("$ref"))
    {
        const size_t at = r->kind == qml_json_t::STR ? r->str.rfind('/') : std::string::npos;
        const qml_json_t * defs = params.get(r->str.compare(0, 8, "#/$defs/") == 0 ? "$defs" : "definitions");
        const qml_json_t * d = defs && at != std::string::npos ? defs->get(r->str.substr(at + 1).c_str()) : nullptr;
        return d && schema_is_json(*d, params, depth + 1);
    }
    for (const char * k : { "anyOf", "oneOf" })
        if (const qml_json_t * a = v.get(k))
        {
            bool all = a->kind == qml_json_t::ARR && !a->arr.empty();
            for (size_t i = 0; all && i < a->arr.size(); i++)
                all = schema_is_json(a->arr[i], params, depth + 1);
            return all;
        }
    const qml_json_t * t = v.get("type");
    if (t && t->kind == qml_json_t::ARR)
    {
        bool all = !t->arr.empty();
        for (const qml_json_t & x : t->arr)
            all = all && x.kind == qml_json_t::STR && x.str != "string";
        return all;
    }
    return t && t->kind == qml_json_t::STR && t->str != "string";
}

//------------------------------------------------------------
//Func : recipient_grammar
//the grammar of a forced call for a format whose messages name their recipient (Muse Glimmer): an answer from its first
//token on, reasoning (to=self) if any (with thinking off too, as think_off leaves it to a request with tools), then one message per call, each to one of the tools, with the call as the template
//writes it (syn): the parameters in the schema's order, the required ones always; text as it is, other values as JSON of
//their schema
//  in: syn — call syntax (TAG_ARGS); tools — the request's tools; want — only this function ("" = any)
//  in: out (out) — grammar
// out: "" or the reason it cannot be made
//------------------------------------------------------------
std::string recipient_grammar(const qml_call_syntax_t & syn, const qml_json_t & tools, const std::string & want, std::string * out)
{
    // the schemas of the JSON values go through qml_json_schema_to_gbnf at once, as the alternatives of one rule
    std::string any, defs[2], rules, alts;
    std::set<std::string> def_seen[2];
    struct arg_t
    {
        std::string key, value;
        int         json = -1;                               // alternative of the JSON values' rule
        bool        must = false;
    };
    std::vector<std::pair<std::string, std::vector<arg_t>>> fns;
    int n_json = 0;
    for (const qml_json_t & tool : tools.arr)
    {
        const qml_json_t * f = tool.get("function");
        const qml_json_t * nm = f ? f->get("name") : nullptr;
        if (!nm || nm->kind != qml_json_t::STR || (!want.empty() && nm->str != want))
            continue;
        fns.emplace_back(nm->str, std::vector<arg_t>());
        const qml_json_t * pa = f->get("parameters");
        const qml_json_t * pr = pa ? pa->get("properties") : nullptr;
        const qml_json_t * rq = pa ? pa->get("required") : nullptr;
        for (int d = 0; d < 2 && pa; d++)
            if (const qml_json_t * o = pa->get(d ? "definitions" : "$defs"))
                for (const auto & m : o->obj)
                    if (def_seen[d].insert(m.first).second)
                    {
                        defs[d] += defs[d].empty() ? "" : ",";
                        qml_json_escape(defs[d], m.first.data(), m.first.size());
                        defs[d] += ":" + qml_json_dump(m.second);
                    }
        for (size_t k = 0; pr && pr->kind == qml_json_t::OBJ && k < pr->obj.size(); k++)
        {
            const qml_json_t & v = pr->obj[k].second;
            arg_t a;
            a.key = pr->obj[k].first;
            for (size_t i = 0; rq && rq->kind == qml_json_t::ARR && i < rq->arr.size(); i++)
                a.must = a.must || (rq->arr[i].kind == qml_json_t::STR && rq->arr[i].str == a.key);
            const qml_json_t * en = v.kind == qml_json_t::OBJ ? v.get("enum") : nullptr;
            const qml_json_t * co = v.kind == qml_json_t::OBJ ? v.get("const") : nullptr;
            auto word = [](const qml_json_t & x) { return gbnf_text(x.kind == qml_json_t::STR ? x.str : qml_json_dump(x)); };
            if (en && en->kind == qml_json_t::ARR && !en->arr.empty())
                for (const qml_json_t & x : en->arr)
                    a.value += (a.value.empty() ? "(" : " | ") + word(x);
            else if (co)
                a.value = "(" + word(*co);
            if (!a.value.empty())
                a.value += ")";
            else if (schema_is_json(v, *pa))
            {
                a.json = n_json++;
                any += (any.empty() ? "" : ",") + qml_json_dump(v);
            }
            else
                a.value = "text-value";
            fns.back().second.push_back(a);
        }
    }
    if (fns.empty())
        return "no such tool";
    std::vector<std::string> json;
    if (n_json)
    {
        std::string gb, err;
        if (qml_json_schema_to_gbnf(("{\"$defs\":{" + defs[0] + "},\"definitions\":{" + defs[1] + "},\"anyOf\":[" + any + "]}").c_str(), gb, &err) != QML_OK)
            return err;
        // "root-value ::= A | B | ...": every alternative is the name of the rule of one value
        const std::string head = "root-value ::= ";
        const size_t b = gb.find("\n" + head), e = b == std::string::npos ? b : gb.find('\n', b + 1);
        for (size_t at = b == std::string::npos ? b : b + 1 + head.size(); at != std::string::npos && at < e;)
        {
            const size_t n = std::min(gb.find(" | ", at), e);
            json.push_back(gb.substr(at, n - at));
            at = n + 3;
        }
        if (json.size() != QML_CAST(size_t, n_json))
            return "a parameter's schema cannot be read";
        rules = gb.substr(gb.find('\n') + 1);                 // without its root rule
    }
    for (size_t i = 0; i < fns.size(); i++)
    {
        const std::string id = "call-" + std::to_string(i);
        alts += (i ? " | " : "") + id;
        rules += id + " ::= " + gbnf_text(" to=" + fns[i].first) + " <|message|> " + gbnf_text(syn.start + fns[i].first + syn.name_end + "\n");
        for (const arg_t & a : fns[i].second)
            rules += std::string(" (") + gbnf_text(syn.arg_start + a.key + syn.arg_mid) + " " + (a.json >= 0 ? json[QML_CAST(size_t, a.json)] : a.value) +
                     " " + gbnf_text(syn.arg_end + "\n") + (a.must ? ")" : ")?");
        rules += " " + gbnf_text(syn.close) + "\n";
    }
    // text: anything but "</at", the start of the parameter's end tag as far as other tags ("</a>", "</article>") need it
    const std::string & end = syn.arg_end;
    if (end.size() < 5 || end.compare(0, 2, "</") != 0)
        return "the format's calls cannot be forced";
    const std::string text = "[^<] | \"<\"+ ([^/<] | \"/\" ([^<" + end.substr(2, 1) + "] | \"" + end.substr(2, 1) + "\" [^<" + end.substr(3, 1) + "]))";
    *out = std::string("root ::= ") + "(\" to=self\" <|message|> .* <|eom|> <|start|> \"assistant\")? "
           "call (<|eom|> <|start|> \"assistant\" call)*\ncall ::= " + alts + "\ntext-value ::= (" + text + ")*\n" + rules;
    return std::string();
}

void parse_fixed(int kind, const std::string & raw, bool tools, std::string & content, std::string & reasoning,
                 std::vector<std::pair<std::string, std::string>> & calls, const std::string & defs, const std::string & r_open,
                 const std::string & r_close, bad_calls_t * bad, const std::string & call_open, const std::string & call_close);

//------------------------------------------------------------
//Func : parse_answer
//an answer as content, reasoning and tool calls: the fixed parser of the template kind, then, when it found no call,
//the call syntax found from the model's template (model/tokenizer/qml_call_syntax.h) on the content
//  in: kind; raw; tools; content (out); reasoning (out); calls (out); defs; r_open, r_close; syn — the syntax (NULL = none)
//  in: bad (in/out) — unreadable calls of these tools come back as calls (NULL = their text stays in the content)
//  in: call_open, call_close — the ChatML parser's call tags ("<tool_call>" "</tool_call>"; Ergo "<ctrl3>" "<ctrl4>")
// out: none
//------------------------------------------------------------
void parse_answer(int kind, const std::string & raw, bool tools, std::string & content, std::string & reasoning,
                  std::vector<std::pair<std::string, std::string>> & calls, const std::string & defs, const std::string & r_open,
                  const std::string & r_close, const qml_call_syntax_t * syn, bad_calls_t * bad, const std::string & call_open,
                  const std::string & call_close)
{
    parse_fixed(kind, raw, tools, content, reasoning, calls, defs, r_open, r_close, bad, call_open, call_close);
    if (!tools || !calls.empty() || !syn || syn->mode == qml_call_syntax_t::NONE || syn->start.empty())
        return;
    std::string rest;
    std::vector<std::pair<std::string, std::string>> found;
    const auto value = [&defs](const std::string & name, const std::string & key, const std::string & text, std::string & out) {
        param_value(defs, name, key, text, out);
    };
    if (qml_call_syntax_parse(*syn, content, &rest, &found, value))
    {
        content = rest;
        calls.swap(found);
    }
}

//------------------------------------------------------------
//Func : parse_fixed
//the fixed parsers: harmony channels, Gemma 4 channels and calls, ChatML <tool_call> JSON / XML (or the JSON between other
//call tags: Ergo <ctrl3> <ctrl4>; DeepSeek-V4.1's <｜DSML｜ calls> blocks, dsml_calls), Llama 3 JSON
//  in / out: as parse_answer
//------------------------------------------------------------
void parse_fixed(int kind, const std::string & raw, bool tools, std::string & content, std::string & reasoning,
                 std::vector<std::pair<std::string, std::string>> & calls, const std::string & defs, const std::string & r_open,
                 const std::string & r_close, bad_calls_t * bad, const std::string & call_open, const std::string & call_close)
{
    content.clear();
    reasoning.clear();
    calls.clear();
    if (kind == QML_TMPL_HARMONY)
    {
        size_t at = 0;
        while (at < raw.size())
        {
            const size_t m = raw.find("<|message|>", at);
            if (m == std::string::npos)
                break;
            const std::string header = raw.substr(at, m - at);
            size_t e = raw.size();
            for (const char * end : { "<|end|>", "<|return|>", "<|call|>", "<|start|>" })
                e = std::min(e, raw.find(end, m + 11));
            const std::string body = raw.substr(m + 11, e - m - 11);
            const size_t to = header.find("to=functions.");
            const size_t ch = header.find("<|channel|>");
            const std::string chan = ch == std::string::npos ? "" : header.substr(ch + 11);
            if (tools && to != std::string::npos)
            {
                size_t ne = to + 13;
                while (ne < header.size() && header[ne] != ' ' && header[ne] != '<')
                    ne++;
                calls.emplace_back(header.substr(to + 13, ne - to - 13), trim_ws(body));   // the message is the arguments
            }
            else if (chan.compare(0, 5, "final") == 0 || (chan.compare(0, 10, "commentary") == 0 && to == std::string::npos))
                content += body;                      // a preamble (commentary, no recipient) is answer text, as llama.cpp,
            else                                      // vLLM and SGLang give it
                reasoning += body;
            at = e;
            if (at < raw.size() && raw.compare(at, 9, "<|start|>") != 0)
                at = raw.find("<|start|>", at) == std::string::npos ? raw.size() : raw.find("<|start|>", at);
            if (at < raw.size())
                at += 9;
        }
        if (!calls.empty())
            content = trim_ws(content);
        return;
    }
    if (kind == QML_TMPL_JINJA && raw.find("<|channel>") == std::string::npos && raw.find("<|tool_call>") == std::string::npos)
        kind = QML_TMPL_CHATML;                                   // GLM and others: <think> and <tool_call> blocks
    if (kind == QML_TMPL_JINJA || raw.find("<|channel>thought") != std::string::npos)
    {
        // Gemma 4: "<|channel>thought ... <channel|>" blocks are reasoning; "<|tool_call>call:NAME{...}<tool_call|>"
        // are calls, their arguments in the template's own syntax (gemma4_args)
        std::string rest;
        size_t at = 0;
        for (;;)
        {
            const size_t b = raw.find("<|channel>thought", at);
            if (b == std::string::npos)
            {
                rest += raw.substr(at);
                break;
            }
            rest += raw.substr(at, b - at);
            const size_t e = raw.find("<channel|>", b);
            reasoning += trim_ws(raw.substr(b + 17, (e == std::string::npos ? raw.size() : e) - b - 17));
            if (e == std::string::npos)
                break;
            at = e + 10;
        }
        content.clear();
        at = 0;
        for (;;)
        {
            const size_t b = tools ? rest.find("<|tool_call>call:", at) : std::string::npos;
            if (b == std::string::npos)
            {
                content += rest.substr(at);
                break;
            }
            content += rest.substr(at, b - at);
            const size_t e = rest.find("<tool_call|>", b);
            const std::string body = rest.substr(b + 17, (e == std::string::npos ? rest.size() : e) - b - 17);
            const size_t brace = body.find('{');
            std::string args;
            const std::string name = brace == std::string::npos ? std::string() : trim_ws(body.substr(0, brace));
            std::string closed_at;
            if (brace != std::string::npos && gemma4_args(body.substr(brace), &args))
                calls.emplace_back(name, args);
            else if (brace != std::string::npos && gemma4_unclosed(defs, name, body.substr(brace), &args, &closed_at))
            {
                qml_log(QML_LOG_INFO, "server", "tool call %s: a string argument without its closing mark was closed before \"%s\"",
                        name.c_str(), closed_at.c_str());
                calls.emplace_back(name, args);
            }
            else if (bad && bad->names.count(name))
            {
                calls.emplace_back(name, body.substr(brace));
                bad->why[name + "\n" + body.substr(brace)] =
                    "the call's arguments could not be read: their brackets or quotes do not match. Write the call again with "
                    "every '{' and '[' closed once, in order";
            }
            else
                content += rest.substr(b, (e == std::string::npos ? rest.size() : e + 12) - b);
            if (e == std::string::npos)
                break;
            at = e + 12;
        }
        for (const char * m : { "<|tool_response>", "<channel|>", "<|channel>" })
            for (size_t k; (k = content.find(m)) != std::string::npos;)
                content.erase(k, strlen(m));
        content = trim_ws(content);
        return;
    }
    qml_chat_answer_split(raw.data(), raw.size(), content, reasoning, r_open.c_str(), r_close.c_str());
    if (!tools)
        return;
    if (kind == QML_TMPL_CHATML)
    {
        std::string rest;
        size_t at = 0;
        const size_t ol = call_open.size(), cl = call_close.size();
        for (;;)
        {
            const size_t b = content.find(call_open, at);
            if (b == std::string::npos)
            {
                rest += content.substr(at);
                break;
            }
            const size_t e = content.find(call_close, b);
            const std::string js = trim_ws(content.substr(b + ol, (e == std::string::npos ? content.size() : e) - b - ol));
            qml_json_t v;
            const qml_json_t * nm = nullptr;
            std::string xn, xa;
            if (call_open == "<｜DSML｜ calls>")
            {
                // DeepSeek-V4.1: one block holds every call
                if (dsml_calls(js, e != std::string::npos, calls))
                    rest += content.substr(at, b - at);
                else
                    rest += content.substr(at, (e == std::string::npos ? content.size() : e + cl) - at);
            }
            else if (qml_json_parse(js.data(), js.size(), &v, nullptr) && (nm = v.get("name")) && nm->kind == qml_json_t::STR)
            {
                const qml_json_t * a = v.get("arguments");
                calls.emplace_back(nm->str, a ? raw_args(js, "arguments", *a) : "{}");
                rest += content.substr(at, b - at);
            }
            else if (xml_call(js, defs, &xn, &xa))
            {
                calls.emplace_back(xn, xa);                       // Qwen3.5 / GLM: the template's XML form
                rest += content.substr(at, b - at);
            }
            else
                rest += content.substr(at, (e == std::string::npos ? content.size() : e + cl) - at);
            if (e == std::string::npos)
                break;
            at = e + cl;
        }
        if (!calls.empty())
            content = trim_ws(rest);
        return;
    }
    if (kind == QML_TMPL_LLAMA3)
    {
        std::string t = trim_ws(content);
        if (t.compare(0, 14, "<|python_tag|>") == 0)
            t = trim_ws(t.substr(14));
        qml_json_t v;
        const qml_json_t * nm = nullptr;
        if (!t.empty() && t[0] == '{' && qml_json_parse(t.data(), t.size(), &v, nullptr) && (nm = v.get("name")) &&
            nm->kind == qml_json_t::STR)
        {
            const char * key = v.get("parameters") ? "parameters" : "arguments";
            const qml_json_t * a = v.get(key);
            if (a)
            {
                calls.emplace_back(nm->str, raw_args(t, key, *a));
                content.clear();
            }
        }
    }
}

//------------------------------------------------------------
//Func : answer_key_cb
//engine commit thread: the text the answer stands for in the prefix-caching hash
//  in: user — chat; answer, n — the answer; out (out), cap
// out: bytes written
//------------------------------------------------------------
size_t answer_key_cb(void * user, const char * answer, size_t n, char * out, size_t cap)
{
    const chat_t * c = QML_PTR_CAST(const chat_t *, user);
    std::string content, reasoning;
    std::vector<std::pair<std::string, std::string>> calls;
    parse_answer(c->tkind, std::string(answer, n), c->tools_parse, content, reasoning, calls, c->tools, c->r_open, c->r_close,
                 c->io->srv->syntax, nullptr, c->io->srv->call_open, c->io->srv->call_close);
    if (calls.empty() && thinks_to_end(c, std::string(answer, n)))
        content.clear();                                      // the client got it as reasoning (answer_done)
    if (c->gate)
    {
        // the calls the gateway returns (the client sends those back); the budget is not judged here
        std::vector<std::pair<std::string, std::string>> kept;
        std::string why;
        for (const auto & call : calls)
            if (gate_static_ok(c, call.first, call.second, &why))
                kept.push_back(call);
        calls.swap(kept);
    }
    if (!c->said_before.empty())
        content = c->said_before + "\n\n" + content.substr(std::min(content.find_first_not_of(" \t\r\n"), content.size()));
    const std::string k = canon(content, calls);
    const size_t w = std::min(k.size(), cap);
    memcpy(out, k.data(), w);
    return w;
}

//------------------------------------------------------------
//Func : role_name
//  in: role — qml_principal_role_t
// out: name as the API and the tool policy rules use it
//------------------------------------------------------------
const char * role_name(uint8_t role);

const int64_t k_policy_ttl_s = 10;          // a tenant's tool policy is read again after this

//------------------------------------------------------------
//Func : local_policy_of
//the tool policy of one local user (qml_server.tools_local): every tool server of --mcp-config allowed and named in
//server_tools, so a client that sends only OpenAI fields gets them; the engine's own tools stay asked for by name.
//Made again when the servers' providers change. The caller holds tp_mu
//  in: s — server
// out: the policy, NULL without tool servers
//------------------------------------------------------------
static std::shared_ptr<const qml_tool_policy_t> local_policy_of(qml_server * s)
{
    std::vector<std::string> prov;
    for (const qml_mcp_tool_t & t : qml_mcp_catalog(s->mcp))
        if (std::find(prov.begin(), prov.end(), t.provider) == prov.end())
            prov.push_back(t.provider);
    if (prov.empty())
        return nullptr;
    if (!s->local_policy || s->local_policy->server_tools != prov)
    {
        auto x = std::make_shared<qml_tool_policy_t>();
        x->enforce = true;
        qml_tool_rule_t r;
        r.effect = QML_TOOL_ALLOW;
        x->rules.push_back(r);
        x->server_tools = prov;
        s->local_policy = x;
    }
    return s->local_policy;
}

//------------------------------------------------------------
//Func : tool_policy_is_local
//  in: s — server; p — a policy tool_policy_of gave
// out: true for the local user's policy (local_policy_of), not a stored one
//------------------------------------------------------------
bool tool_policy_is_local(qml_server * s, const std::shared_ptr<const qml_tool_policy_t> & p)
{
    std::lock_guard<std::mutex> g(s->tp_mu);
    return p && p == s->local_policy;
}

//------------------------------------------------------------
//Func : tool_policy_of
//the tenant's tool policy (cached); a stored document that does not parse enforces with no rules
//(every tool denied); one local user (qml_server.tools_local) without a stored policy gets local_policy_of
//  in: s — server; tenant
// out: the policy when it enforces, NULL when the tenant has none or it is off
//------------------------------------------------------------
std::shared_ptr<const qml_tool_policy_t> tool_policy_of(qml_server * s, const std::string & tenant)
{
    const int64_t now = now_s();
    {
        std::lock_guard<std::mutex> g(s->tp_mu);
        auto it = s->tool_policies.find(tenant);
        if (it != s->tool_policies.end() && now - it->second.first < k_policy_ttl_s)
            return it->second.second;
    }
    std::shared_ptr<const qml_tool_policy_t> p;
    qml_store_t * st = qml_engine_store(s->e);
    char * doc = nullptr;
    if (st->ops->tenant_doc_get && st->ops->tenant_doc_get(st, tenant.c_str(), "tools", &doc) == QML_OK && doc)
    {
        auto x = std::make_shared<qml_tool_policy_t>();
        std::string err;
        if (qml_tool_policy_parse(doc, strlen(doc), x.get(), &err) != QML_OK)
        {
            qml_log(QML_LOG_WARN, "server", "tool policy of %s does not parse (%s): every tool denied", tenant.c_str(), err.c_str());
            *x = qml_tool_policy_t();
            x->enforce = true;
        }
        if (x->enforce)
            p = x;
    }
    free(doc);
    std::lock_guard<std::mutex> g(s->tp_mu);
    if (!p && s->tools_local && s->mcp)
        p = local_policy_of(s);
    if (s->tool_policies.size() > 4096)
        s->tool_policies.clear();
    s->tool_policies[tenant] = { now, p };
    return p;
}

//------------------------------------------------------------
//Func : caller_hash
//  in: who — principal
// out: hash the call tokens are bound to (tenant, user, agent)
//------------------------------------------------------------
uint64_t caller_hash(const qml_principal_t & who)
{
    const std::string k = std::string(who.tenant_id) + "::" + who.user_id + "::" + who.agent_id;
    return qml_fnv1a64(QML_FNV1A64_INIT, k.data(), k.size());
}

//------------------------------------------------------------
//Func : unspend
//a request refused before it ran gives back the result tokens it checked
//  in: s — server; c — chat
// out: none
//------------------------------------------------------------
void unspend(qml_server * s, chat_t * c)
{
    if (qml_tool_gate_t * g = qml_engine_tool_gate(s->e))
        for (const std::string & id : c->spent)
            qml_tool_token_unspend(g, id);
    c->spent.clear();
}

//------------------------------------------------------------
//Func : gate_static_ok
//the checks of a call that do not depend on state: an exposed tool, arguments within its schema and limits
//  in: c — chat (gateway on); name, args; why (out); fixed (out, may be NULL) — arguments with number-like strings
//      turned into numbers (qml_tool_args_check), empty when unchanged
// out: true when they pass
//------------------------------------------------------------
bool gate_static_ok(const chat_t * c, const std::string & name, const std::string & args, std::string * why, std::string * fixed)
{
    auto it = c->exposed.find(name);
    if (it == c->exposed.end())
    {
        *why = "not a tool of this request";
        return false;
    }
    const chat_t::exposed_t & x = it->second;
    return qml_tool_args_check(x.meta, x.params.kind == qml_json_t::NUL ? nullptr : &x.params, args, why, fixed);
}

//------------------------------------------------------------
//Func : gate_calls
//an answer's tool calls through the gateway: refused ones are dropped, the rest get capability-token
//ids (gateway off: plain ids); refused and approval-needing calls are listed for qml.tool_gate
//  in: c — chat; session — owner hash of the answer's session; choice — answer index (ids unique per answer)
//  in: calls (in/out); ids (out); note (in/out) — JSON members appended ("{...},{...}")
// out: none
//------------------------------------------------------------
void gate_calls(chat_t * c, uint64_t session, uint32_t choice, std::vector<std::pair<std::string, std::string>> & calls,
                std::vector<std::string> & ids, std::string & note)
{
    ids.clear();
    qml_tool_gate_t * g = qml_engine_tool_gate(c->io->srv->e);
    if (!c->gate || !g)
    {
        for (size_t i = 0; i < calls.size(); i++)
            ids.push_back("call_" + std::to_string(c->req_id) + (choice ? "_" + std::to_string(choice) : std::string()) + "_" +
                          std::to_string(i));
        return;
    }
    auto add_note = [&](const std::string & name, const char * decision, const std::string & reason, const std::string & id) {
        note += note.empty() ? "" : ",";
        note += "{\"choice\":" + std::to_string(choice) + ",\"name\":";
        qml_json_escape(note, name.data(), name.size());
        note += std::string(",\"decision\":\"") + decision + "\"";
        if (!reason.empty())
        {
            note += ",\"reason\":";
            qml_json_escape(note, reason.data(), reason.size());
        }
        if (!id.empty())
            note += ",\"id\":\"" + id + "\"";
        note += "}";
    };
    std::vector<std::pair<std::string, std::string>> kept;
    const int64_t exp = now_s() + c->gate->token_ttl_s;
    for (const auto & call0 : calls)
    {
        std::pair<std::string, std::string> call = call0;      // the arguments may be rewritten (number-like strings)
        std::string why, fixed;
        if (!gate_static_ok(c, call.first, call.second, &why, &fixed))
        {
            add_note(call.first, "deny", why, "");
            // a server tool of the answer (choice 0), or a name no tool has while server tools are shown
            // (Qwen3 writes web_search for web__search): the call stays for the round, which gives the
            // model the reason as the tool's result (an MCP server answers bad arguments the same way),
            // so the model can call again or answer; otherwise the answer would end with nothing
            auto sv = c->exposed.find(call.first);
            bool any_server = false;
            for (const auto & e : c->exposed)
                any_server = any_server || e.second.server;
            if (choice == 0 && (sv != c->exposed.end() ? sv->second.server : any_server))
            {
                if (sv == c->exposed.end())
                {
                    why = "no tool named " + call.first + "; the tools are:";
                    for (const auto & e : c->exposed)
                        why += " " + e.first;
                }
                c->call_errors.emplace(call.first + "\n" + call.second, why);   // the parser's reason stays (bad_calls_t)
                kept.push_back(call);
                ids.push_back(std::string());
            }
            continue;
        }
        if (!fixed.empty())
            call.second = fixed;
        const chat_t::exposed_t & x = c->exposed.at(call.first);
        const qml_tool_decision_t d = qml_tool_gate_call(g, session, *c->gate, x.decision, x.meta, QML_CAST(uint32_t, kept.size()));
        if (d == QML_TOOL_DENY)
        {
            // the decision was allow or approve, so the budget refused it: the call of one answer, or of this session
            const bool turn = kept.size() >= c->gate->per_turn;
            const std::string why = turn ? "call budget: " + std::to_string(c->gate->per_turn) + " tool calls in one answer"
                                         : "call budget: " + std::to_string(c->gate->per_session) +
                                               " tool calls in this chat session are used; a new chat starts a new budget";
            add_note(call.first, "deny", why, "");
            // a server tool of the answer: the call stays for the round with the reason as its result (as a refused
            // argument above), so the model tells the user why instead of guessing that the tool is broken
            if (choice == 0 && x.server)
            {
                c->call_errors.emplace(call.first + "\n" + call.second, why);
                kept.push_back(call);
                ids.push_back(std::string());
            }
            continue;
        }
        const std::string id = qml_tool_token_issue(g, c->caller, session, call.first, call.second, exp);
        if (d == QML_TOOL_APPROVE && !(c->gate->approval_wait && x.server))
            add_note(call.first, "approve", "a person must approve this call before it runs", id);
        kept.push_back(call);
        ids.push_back(id);
    }
    calls.swap(kept);
}

//------------------------------------------------------------
//Func : calls_json
//  in: c — request; calls; ids — their ids (gate_calls); stream — delta form (index members)
// out: OpenAI tool_calls array text
//------------------------------------------------------------
std::string calls_json(const chat_t * c, const std::vector<std::pair<std::string, std::string>> & calls,
                       const std::vector<std::string> & ids, bool stream)
{
    std::string b = "[";
    for (size_t i = 0; i < calls.size(); i++)
    {
        b += i ? "," : "";
        b += "{";
        if (stream)
            b += "\"index\":" + std::to_string(i) + ",";
        const std::string id = i < ids.size() ? ids[i] : "call_" + std::to_string(c->req_id) + "_" + std::to_string(i);
        b += "\"id\":";
        qml_json_escape(b, id.data(), id.size());
        b += ",\"type\":\"function\",\"function\":{\"name\":";
        qml_json_escape(b, calls[i].first.data(), calls[i].first.size());
        b += ",\"arguments\":";
        qml_json_escape(b, calls[i].second.data(), calls[i].second.size());
        b += "}}";
    }
    return b + "]";
}

//------------------------------------------------------------
//Func : msg_from_json
//one OpenAI message: system / developer / user / assistant (content, tool_calls) / tool
//  in: m — message; ids (in/out) — tool call id -> function name; out (out)
// out: "" or the error
//------------------------------------------------------------
std::string msg_from_json(const qml_json_t & m, std::map<std::string, std::string> & ids, smsg_t & out)
{
    const qml_json_t * r = m.get("role");
    if (!r || r->kind != qml_json_t::STR)
        return "messages: role required";
    const qml_json_t * cj = m.get("content");
    const bool no_content = !cj || cj->kind == qml_json_t::NUL;
    if (r->str == "system" || r->str == "developer")
        out.role = QML_TURN_SYSTEM;
    else if (r->str == "user")
        out.role = QML_TURN_USER;
    else if (r->str == "assistant")
        out.role = QML_TURN_ASSISTANT;
    else if (r->str == "tool")
        out.role = QML_TURN_TOOL;
    else
        return "messages: role " + r->str + " not supported";
    if (const qml_json_t * ca = cj && cj->kind == qml_json_t::ARR ? cj : nullptr)
        for (const auto & part : ca->arr)
            if (const qml_json_t * pt = part.get("type"))
                if (pt->kind == qml_json_t::STR && (pt->str == "input_audio" || pt->str == "audio"))
                    return "messages: this model takes no audio (see modalities of GET /v1/qml/props)";
    if (!(no_content && out.role == QML_TURN_ASSISTANT) &&
        !content_text(m, out.text, out.role == QML_TURN_USER ? &out.parts : nullptr))
        return "messages: text content required (user messages may also carry image_url / video_url data: URLs and file parts)";
    if (out.role == QML_TURN_ASSISTANT)
        if (const qml_json_t * tc = m.get("tool_calls"))
            if (tc->kind == qml_json_t::ARR)
                for (const auto & call : tc->arr)
                {
                    const qml_json_t * f = call.get("function");
                    const qml_json_t * nm = f ? f->get("name") : nullptr;
                    if (!nm || nm->kind != qml_json_t::STR)
                        return "tool_calls: function.name required";
                    const qml_json_t * a = f->get("arguments");
                    out.calls.emplace_back(nm->str, !a ? std::string("{}") : a->kind == qml_json_t::STR ? a->str : qml_json_dump(*a));
                    if (const qml_json_t * id = call.get("id"))
                        if (id->kind == qml_json_t::STR)
                            ids[id->str] = nm->str;
                }
    if (out.role == QML_TURN_ASSISTANT && no_content && out.calls.empty())
        return "messages: assistant content or tool_calls required";
    if (out.role == QML_TURN_ASSISTANT)
        if (const qml_json_t * rc = m.get("reasoning_content"))
            if (rc->kind == qml_json_t::STR)
                out.reasoning = rc->str;
    if (out.role == QML_TURN_TOOL)
    {
        const qml_json_t * nm = m.get("name");
        const qml_json_t * id = m.get("tool_call_id");
        if (id && id->kind == qml_json_t::STR)
            out.call_id = id->str;
        if (nm && nm->kind == qml_json_t::STR)
            out.name = nm->str;
        else if (id && id->kind == qml_json_t::STR && ids.count(id->str))
            out.name = ids[id->str];
    }
    return "";
}

//------------------------------------------------------------
//Func : engine_msgs
//engine views of messages (the strings stay in the chat)
//  in: c — chat (call arrays kept); in — messages; out (out)
// out: none
//------------------------------------------------------------
void engine_msgs(chat_t * c, const std::vector<smsg_t> & in, std::vector<qml_chat_msg_t> & out)
{
    out.clear();
    for (const smsg_t & m : in)
    {
        c->call_arrays.emplace_back();
        for (const auto & k : m.calls)
            c->call_arrays.back().push_back({ k.first.c_str(), k.second.c_str() });
        out.push_back({ m.role, m.text.c_str(), m.name.c_str(), c->call_arrays.back().data(), QML_CAST(uint32_t, m.calls.size()),
                        m.reasoning.empty() ? nullptr : m.reasoning.c_str() });
    }
}

const size_t   k_tool_workers = 4;          // threads that run server tool calls

//------------------------------------------------------------
//Func : round_of
//whether the server runs this answer's calls: all of them go to server tools (MCP), one answer
//(not n > 1), within the server's tool_rounds. Server calls mixed with client calls, or over the round limit,
//are dropped (listed in qml.tool_gate) and the rest is returned as usual.
//  in: c — chat (mu held); res — the answer's result
// out: true when a round starts (c->run_calls holds the calls, c->calls is empty)
//------------------------------------------------------------
bool round_of(chat_t * c, const qml_result_t * res)
{
    if (c->calls.empty() || res->status != QML_OK || c->gone.load() || c->aborted.load())
        return false;
    // a server call: to a server tool, or one the gateway refused that the round answers (gate_calls)
    auto is_server = [&](const std::pair<std::string, std::string> & call) {
        auto it = c->exposed.find(call.first);
        return (it != c->exposed.end() && it->second.server) || c->call_errors.count(call.first + "\n" + call.second) != 0;
    };
    size_t n_server = 0;
    for (const auto & call : c->calls)
        n_server += is_server(call);
    if (!n_server)
        return false;
    if (n_server == c->calls.size() && apr_round(c, res))
        return false;                                          // the calls wait for a person: the answer returns them
    size_t n_builtin = 0;
    for (const auto & call : c->calls)
    {
        auto it = c->exposed.find(call.first);
        n_builtin += it != c->exposed.end() && it->second.builtin;
    }
    const uint32_t lim = c->collab ? c->cf.max_steps : c->io->srv->p.tool_rounds;
    const bool run = n_server == c->calls.size() && c->extra.empty() && c->rounds < lim &&
                     (c->io->srv->mcp || n_builtin == n_server);
    if (run)
    {
        c->run_calls.swap(c->calls);
        c->calls.clear();
        c->call_ids.clear();
        c->rounds++;
        return true;
    }
    const char * why = n_server < c->calls.size() ? "a server tool call next to client tool calls is not run"
                       : c->rounds >= lim ? "server tool rounds of this request used up" : "server tools are not run here";
    std::vector<std::pair<std::string, std::string>> kept;
    std::vector<std::string> ids;
    for (size_t i = 0; i < c->calls.size(); i++)
    {
        if (is_server(c->calls[i]))
        {
            c->gate_note += c->gate_note.empty() ? "" : ",";
            c->gate_note += "{\"choice\":0,\"name\":";
            qml_json_escape(c->gate_note, c->calls[i].first.data(), c->calls[i].first.size());
            c->gate_note += std::string(",\"decision\":\"deny\",\"reason\":\"") + why + "\"}";
            continue;
        }
        kept.push_back(c->calls[i]);
        if (i < c->call_ids.size())
            ids.push_back(c->call_ids[i]);
    }
    c->calls.swap(kept);
    c->call_ids.swap(ids);
    return false;
}

std::string base64(const uint8_t * p, size_t n);

const size_t k_att_text_model = 24000;      // bytes of an attachment's text one tool result carries at least (more with a
                                            // longer context: att_text_part)
const size_t k_att_text_keep = 1u << 20;    // text kept with the attachment
