// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/tools/qml_tool_gate.cpp — tool gateway (see qml_tool_gate.h)

#include "engine/tools/qml_tool_gate.h"
#include "security/qml_secret.h"

#include <openssl/crypto.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <map>
#include <mutex>
#include <unistd.h>
#include <unordered_map>

//------------------------------------------------------------
//Type : qml_tool_gate — token key, nonce store, per-session call state
//------------------------------------------------------------
struct qml_tool_gate
{
    uint8_t    key[32];
    size_t     nonce_cap = 65536;
    int        nonce_fd = -1;                       // <key>.nonces: spent nonces kept across restarts (append-only)
    std::string nonce_path;
    std::mutex mu;
    std::map<std::string, int64_t> nonces;          // nonce -> expiry
    struct sess_t
    {
        uint32_t calls = 0;
        bool     tainted = false;
        int64_t  used = 0;
    };
    std::unordered_map<uint64_t, sess_t> sessions;
};

namespace
{
const size_t k_max_sessions = 1u << 16;            // per-session state kept (oldest dropped)

//------------------------------------------------------------
//Func : hex
//  in: p, n — bytes
// out: lowercase hex
//------------------------------------------------------------
std::string hex(const uint8_t * p, size_t n)
{
    static const char * h = "0123456789abcdef";
    std::string o;
    for (size_t i = 0; i < n; i++)
    {
        o.push_back(h[p[i] >> 4]);
        o.push_back(h[p[i] & 15]);
    }
    return o;
}

//------------------------------------------------------------
//Func : sha256_hex
//  in: s — bytes
// out: hex SHA-256
//------------------------------------------------------------
std::string sha256_hex(const std::string & s)
{
    qml_sha256_t * h = qml_sha256_new();
    qml_sha256_update(h, s.data(), s.size());
    uint8_t d[32];
    qml_sha256_final(h, d);
    return hex(d, 32);
}

//------------------------------------------------------------
//Func : json_str
//  in: s — text
// out: JSON string literal
//------------------------------------------------------------
std::string json_str(const std::string & s)
{
    std::string o;
    qml_json_escape(o, s.data(), s.size());
    return o;
}

//------------------------------------------------------------
//Func : str_of / int_of / bool_of
//  in: o — object; k — member; d — default
// out: the member as that type, d when absent or of another type
//------------------------------------------------------------
std::string str_of(const qml_json_t & o, const char * k, const char * d)
{
    const qml_json_t * v = o.get(k);
    return v && v->kind == qml_json_t::STR ? v->str : std::string(d);
}
int64_t int_of(const qml_json_t & o, const char * k, int64_t d)
{
    int64_t x = d;
    return qml_json_int(o.get(k), INT64_MIN / 2, INT64_MAX / 2, &x) ? x : d;
}
bool bool_of(const qml_json_t & o, const char * k, bool d)
{
    const qml_json_t * v = o.get(k);
    return v && v->kind == qml_json_t::BOOL ? v->b : d;
}

//------------------------------------------------------------
//Func : effect_of
//  in: s — "allow" / "approve" / "deny"; out (out)
// out: false for another word
//------------------------------------------------------------
bool effect_of(const std::string & s, qml_tool_decision_t * out)
{
    if (s == "allow")
        *out = QML_TOOL_ALLOW;
    else if (s == "approve")
        *out = QML_TOOL_APPROVE;
    else if (s == "deny")
        *out = QML_TOOL_DENY;
    else
        return false;
    return true;
}

//------------------------------------------------------------
//Func : match
//  in: pat — "*", "prefix*" or exact; v
// out: true when v matches
//------------------------------------------------------------
bool match(const std::string & pat, const std::string & v)
{
    if (pat == "*")
        return true;
    if (!pat.empty() && pat.back() == '*')
        return v.compare(0, pat.size() - 1, pat, 0, pat.size() - 1) == 0;
    return pat == v;
}

//------------------------------------------------------------
//Func : pct_decode
//  in: s
// out: one round of %XX decoding
//------------------------------------------------------------
std::string pct_decode(const std::string & s)
{
    std::string o;
    for (size_t i = 0; i < s.size(); i++)
        if (s[i] == '%' && i + 2 < s.size() && isxdigit(QML_CAST(unsigned char, s[i + 1])) && isxdigit(QML_CAST(unsigned char, s[i + 2])))
        {
            o.push_back(QML_CAST(char, strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)));
            i += 2;
        }
        else
            o.push_back(s[i]);
    return o;
}

//------------------------------------------------------------
//Func : utf8_len
//  in: s — text
// out: code points (JSON schema lengths count characters)
//------------------------------------------------------------
size_t utf8_len(const std::string & s)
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
//Func : type_ok
//  in: t — schema "type" word; v — value
// out: true when v is of that type
//------------------------------------------------------------
bool type_ok(const std::string & t, const qml_json_t & v)
{
    if (t == "object")
        return v.kind == qml_json_t::OBJ;
    if (t == "array")
        return v.kind == qml_json_t::ARR;
    if (t == "string")
        return v.kind == qml_json_t::STR;
    if (t == "boolean")
        return v.kind == qml_json_t::BOOL;
    if (t == "null")
        return v.kind == qml_json_t::NUL;
    if (t == "number")
        return v.kind == qml_json_t::NUM;
    if (t == "integer")
        return v.kind == qml_json_t::NUM && QML_FLOAT_EQ(std::floor(v.num), v.num);
    return true;                                         // unknown word: not enforced
}

//------------------------------------------------------------
//Func : coerce_numbers
//a string that is wholly a number where the schema says "integer" / "number" becomes that number (small models write
//"count": "5"); objects and arrays are walked with their properties / items schema
//  in: s — schema; v — value (changed in place); depth
// out: true when a value was changed
//------------------------------------------------------------
static bool coerce_numbers(const qml_json_t & s, qml_json_t & v, int depth)
{
    if (depth > 32 || s.kind != qml_json_t::OBJ)
        return false;
    bool changed = false;
    const qml_json_t * t = s.get("type");
    if (t && v.kind == qml_json_t::STR && !v.str.empty())
    {
        bool want_num = false, want_int = false;
        auto want = [&](const qml_json_t & x) {
            if (x.kind != qml_json_t::STR)
                return;
            want_num = want_num || x.str == "number" || x.str == "integer";
            want_int = want_int || x.str == "integer";
        };
        if (t->kind == qml_json_t::ARR)
        {
            for (const auto & x : t->arr)
            {
                if (x.kind == qml_json_t::STR && x.str == "string")
                    return false;                            // a string is allowed as it is
                want(x);
            }
        }
        else
            want(*t);
        if (want_num)
        {
            const std::string & w = v.str;
            if (w.find_first_not_of("0123456789+-.eE") == std::string::npos)
            {
                char * end = nullptr;
                const double d = strtod(w.c_str(), &end);
                if (end && *end == 0 && std::isfinite(d) && (!want_int || QML_FLOAT_EQ(std::floor(d), d)))
                {
                    v.kind = qml_json_t::NUM;
                    v.num = d;
                    v.str.clear();
                    return true;
                }
            }
        }
        return false;
    }
    if (v.kind == qml_json_t::OBJ)
    {
        const qml_json_t * props = s.get("properties");
        for (auto & kv : v.obj)
            if (const qml_json_t * sub = props ? props->get(kv.first.c_str()) : nullptr)
                changed = coerce_numbers(*sub, kv.second, depth + 1) || changed;
    }
    else if (v.kind == qml_json_t::ARR)
    {
        if (const qml_json_t * it = s.get("items"))
            for (auto & x : v.arr)
                changed = coerce_numbers(*it, x, depth + 1) || changed;
    }
    return changed;
}

//------------------------------------------------------------
//Func : trim_closers
//an object / array a model wrote as text with closing brackets too many: the value "complete" in the middle of its own
//content (`"cards": [..]}]}, {"title": ..`), or closers left over at the end. Returns the value of the text without them
//when that is valid JSON. Only ']' and '}' are removed: nothing is added, no other character changes, and a text cut short
//(brackets still open) is not completed (Qwen3.5-35B-A3B slide__create, H200 2026-11-17: 8 of 90 requests, and every
//repeated call of those requests failed the same way)
//  in: text; out (out) — the value; tries — parse attempts left (in / out)
// out: true when out holds an object or array
//------------------------------------------------------------
bool trim_closers(const std::string & text, qml_json_t * out, int * tries)
{
    if ((*tries)-- <= 0)
        return false;
    if (qml_json_parse(text.data(), text.size(), out, nullptr))
        return out->kind == qml_json_t::OBJ || out->kind == qml_json_t::ARR;
    // the closer at which the value is complete
    std::string open;
    bool in_str = false;
    size_t i = 0;
    for (; i < text.size(); ++i)
    {
        const char c = text[i];
        if (in_str)
        {
            if (c == '\\')
                ++i;
            else if (c == '"')
                in_str = false;
            continue;
        }
        if (c == '"')
            in_str = true;
        else if (c == '{' || c == '[')
            open += c;
        else if (c == '}' || c == ']')
        {
            if (open.empty() || open.back() != (c == '}' ? '{' : '['))
                return false;
            open.pop_back();
            if (open.empty())
                break;
        }
    }
    if (i >= text.size())
        return false;
    size_t k = i + 1;
    while (k < text.size() && isspace(QML_CAST(unsigned char, text[k])))
        ++k;
    if (text.find_first_not_of("]} \t\r\n", k) == std::string::npos)
        return trim_closers(text.substr(0, i + 1), out, tries);          // closers left over at the end
    if (text[k] != ',')
        return false;
    // more members follow: without the last one, two, .. closers before them
    size_t b = i + 1;
    for (int n = 0; n < 4; ++n)
    {
        while (b > 0 && isspace(QML_CAST(unsigned char, text[b - 1])))
            --b;
        if (b == 0 || (text[b - 1] != ']' && text[b - 1] != '}'))
            break;
        --b;
        if (trim_closers(text.substr(0, b) + text.substr(i + 1), out, tries))
            return true;
    }
    return false;
}

//------------------------------------------------------------
//Func : coerce_objects
//members the schema wants as an object or array and the call holds as text (a model's parameter written as JSON text):
//the text's value when it is valid JSON, also after trim_closers
//  in: s — schema of the arguments; v — arguments (in / out)
// out: true when a member changed
//------------------------------------------------------------
bool coerce_objects(const qml_json_t & s, qml_json_t & v)
{
    const qml_json_t * props = s.kind == qml_json_t::OBJ ? s.get("properties") : nullptr;
    if (!props || v.kind != qml_json_t::OBJ)
        return false;
    bool changed = false;
    for (auto & kv : v.obj)
    {
        const qml_json_t * sub = kv.second.kind == qml_json_t::STR ? props->get(kv.first.c_str()) : nullptr;
        const qml_json_t * t = sub && sub->kind == qml_json_t::OBJ ? sub->get("type") : nullptr;
        if (!t || t->kind != qml_json_t::STR || (t->str != "object" && t->str != "array"))
            continue;
        qml_json_t val;
        int tries = 24;
        if (trim_closers(kv.second.str, &val, &tries) && type_ok(t->str, val))
            kv.second = val, changed = true;
    }
    return changed;
}

//------------------------------------------------------------
//Func : json_fault_of
//where a text that should be a JSON object or array stops being one. A model wrote the value of an object parameter with a
//bracket too many; the reason "wrong type" alone made it repeat the same call in every tool round (H200 2026-11-17)
//  in: text — the value as the model wrote it
// out: one sentence for the refusal; empty when the text is valid JSON
//------------------------------------------------------------
std::string json_fault_of(const std::string & text)
{
    qml_json_t j;
    std::string pe;
    if (qml_json_parse(text.data(), text.size(), &j, &pe))
        return std::string();
    // up to 48 bytes ending at byte i / starting at byte k, cut at the start of a UTF-8 character
    auto before = [&](size_t i) {
        size_t b = i + 1 > 48 ? i + 1 - 48 : 0;
        while (b < i && (QML_CAST(unsigned char, text[b]) & 0xC0) == 0x80)
            ++b;
        return text.substr(b, i + 1 - b);
    };
    auto after = [&](size_t k) {
        size_t e = std::min(text.size(), k + 48);
        while (e > k && e < text.size() && (QML_CAST(unsigned char, text[e]) & 0xC0) == 0x80)
            --e;
        return text.substr(k, e - k);
    };
    std::string open;                                    // brackets not closed yet
    bool in_str = false;
    for (size_t i = 0; i < text.size(); ++i)
    {
        const char c = text[i];
        if (in_str)
        {
            if (c == '\\')
                ++i;
            else if (c == '"')
                in_str = false;
            continue;
        }
        if (c == '"')
            in_str = true;
        else if (c == '{' || c == '[')
            open += c;
        else if (c == '}' || c == ']')
        {
            if (open.empty() || open.back() != (c == '}' ? '{' : '['))
                return std::string("'") + c + "' after `" + before(i ? i - 1 : 0) + "` closes no open bracket";
            open.pop_back();
            size_t k = i + 1;
            while (k < text.size() && isspace(QML_CAST(unsigned char, text[k])))
                ++k;
            if (open.empty() && k < text.size())
                return "the value is complete at `" + before(i) + "` but the text goes on with `" + after(k) +
                       "`: a ']' or '}' too many before that point";
        }
    }
    if (in_str)
        return "a string is not closed";
    if (!open.empty())
        return "the text ends with " + std::to_string(open.size()) + " of '{' / '[' not closed";
    return pe.empty() ? std::string("not a JSON value") : pe;
}

//------------------------------------------------------------
//Func : schema_ok
//the subset of JSON schema in qml_tool_gate.h
//  in: s — schema; v — value; path — where (for the reason); why (out); depth
// out: true when v passes
//------------------------------------------------------------
bool schema_ok(const qml_json_t & s, const qml_json_t & v, const std::string & path, std::string * why, int depth)
{
    if (depth > 32 || s.kind != qml_json_t::OBJ)
        return true;
    auto fail = [&](const std::string & m) {
        *why = (path.empty() ? std::string("arguments") : path) + ": " + m;
        return false;
    };
    if (const qml_json_t * t = s.get("type"))
    {
        bool ok = t->kind != qml_json_t::STR && t->kind != qml_json_t::ARR;
        if (t->kind == qml_json_t::STR)
            ok = type_ok(t->str, v);
        else if (t->kind == qml_json_t::ARR)
            for (const auto & x : t->arr)
                ok = ok || (x.kind == qml_json_t::STR && type_ok(x.str, v));
        if (!ok)
        {
            // an object / array written as text that does not parse: say where, so the next call can be corrected
            bool wants = t->kind == qml_json_t::STR && (t->str == "object" || t->str == "array");
            if (t->kind == qml_json_t::ARR)
                for (const auto & x : t->arr)
                    wants = wants || (x.kind == qml_json_t::STR && (x.str == "object" || x.str == "array"));
            const std::string fault = wants && v.kind == qml_json_t::STR ? json_fault_of(v.str) : std::string();
            return fail(fault.empty() ? "wrong type" : "not valid JSON: " + fault);
        }
    }
    if (const qml_json_t * c = s.get("const"))
        if (qml_tool_canon(*c) != qml_tool_canon(v))
            return fail("not the constant value");
    if (const qml_json_t * en = s.get("enum"))
        if (en->kind == qml_json_t::ARR)
        {
            const std::string cv = qml_tool_canon(v);
            bool in = false;
            for (const auto & x : en->arr)
                in = in || qml_tool_canon(x) == cv;
            if (!in)
                return fail("not one of the allowed values");
        }
    for (const char * k : { "anyOf", "oneOf" })
        if (const qml_json_t * a = s.get(k))
            if (a->kind == qml_json_t::ARR && !a->arr.empty())
            {
                bool one = false;
                std::string w;
                for (const auto & b : a->arr)
                    one = one || schema_ok(b, v, path, &w, depth + 1);
                if (!one)
                    return fail(std::string("no ") + k + " branch matches");
            }
    if (v.kind == qml_json_t::STR)
    {
        const size_t n = utf8_len(v.str);
        if (int_of(s, "minLength", 0) > QML_CAST(int64_t, n))
            return fail("too short");
        if (const qml_json_t * mx = s.get("maxLength"))
            if (mx->kind == qml_json_t::NUM && QML_CAST(double, n) > mx->num)
                return fail("too long");
    }
    if (v.kind == qml_json_t::NUM)
    {
        if (const qml_json_t * mn = s.get("minimum"))
            if (mn->kind == qml_json_t::NUM && v.num < mn->num)
                return fail("below the minimum");
        if (const qml_json_t * mx = s.get("maximum"))
            if (mx->kind == qml_json_t::NUM && v.num > mx->num)
                return fail("above the maximum");
    }
    if (v.kind == qml_json_t::ARR)
    {
        if (int_of(s, "minItems", 0) > QML_CAST(int64_t, v.arr.size()))
            return fail("too few items");
        if (const qml_json_t * mx = s.get("maxItems"))
            if (mx->kind == qml_json_t::NUM && QML_CAST(double, v.arr.size()) > mx->num)
                return fail("too many items");
        if (const qml_json_t * it = s.get("items"))
            for (size_t i = 0; i < v.arr.size(); i++)
                if (!schema_ok(*it, v.arr[i], path + "[" + std::to_string(i) + "]", why, depth + 1))
                    return false;
    }
    if (v.kind == qml_json_t::OBJ)
    {
        const qml_json_t * props = s.get("properties");
        if (const qml_json_t * req = s.get("required"))
            if (req->kind == qml_json_t::ARR)
                for (const auto & r : req->arr)
                    if (r.kind == qml_json_t::STR && !v.get(r.str.c_str()))
                        return fail("\"" + r.str + "\" missing");
        const qml_json_t * ap = s.get("additionalProperties");
        const bool closed = ap && ap->kind == qml_json_t::BOOL && !ap->b;
        for (const auto & kv : v.obj)
        {
            const qml_json_t * ps = props && props->kind == qml_json_t::OBJ ? props->get(kv.first.c_str()) : nullptr;
            if (!ps && closed)
                return fail("\"" + kv.first + "\" not allowed");
            const qml_json_t * sub = ps ? ps : (ap && ap->kind == qml_json_t::OBJ ? ap : nullptr);
            if (sub && !schema_ok(*sub, kv.second, path.empty() ? kv.first : path + "." + kv.first, why, depth + 1))
                return false;
        }
    }
    return true;
}
} // namespace

//------------------------------------------------------------
//Func : qml_tool_decision_name
//  in: d
// out: word
//------------------------------------------------------------
const char * qml_tool_decision_name(qml_tool_decision_t d)
{
    return d == QML_TOOL_ALLOW ? "allow" : d == QML_TOOL_APPROVE ? "approve" : "deny";
}

//------------------------------------------------------------
//Func : qml_tool_canon
//canonical JSON: object keys sorted, no white space, integers without a fraction
//  in: j — value
// out: text
//------------------------------------------------------------
std::string qml_tool_canon(const qml_json_t & j)
{
    switch (j.kind)
    {
    case qml_json_t::NUL: return "null";
    case qml_json_t::BOOL: return j.b ? "true" : "false";
    case qml_json_t::NUM:
    {
        char b[40];
        if (QML_FLOAT_EQ(j.num, QML_CAST(double, QML_CAST(int64_t, j.num))) && j.num > -9e15 && j.num < 9e15)
            snprintf(b, sizeof b, "%lld", QML_CAST(long long, j.num));
        else
            snprintf(b, sizeof b, "%.17g", j.num);
        return b;
    }
    case qml_json_t::STR: return json_str(j.str);
    case qml_json_t::ARR:
    {
        std::string o = "[";
        for (size_t i = 0; i < j.arr.size(); i++)
            o += (i ? "," : "") + qml_tool_canon(j.arr[i]);
        return o + "]";
    }
    case qml_json_t::OBJ:
    {
        std::vector<std::pair<std::string, const qml_json_t *>> kv;
        for (const auto & p : j.obj)
            kv.emplace_back(p.first, &p.second);
        std::sort(kv.begin(), kv.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        std::string o = "{";
        for (size_t i = 0; i < kv.size(); i++)
            o += (i ? "," : "") + json_str(kv[i].first) + ":" + qml_tool_canon(*kv[i].second);
        return o + "}";
    }
    default: break;
    }
    return "";
}

//------------------------------------------------------------
//Func : qml_tool_def_hash
//pin of a tool definition: canonical JSON of name, description, parameters / inputSchema, annotations
//  in: def — OpenAI function object or MCP tool object
// out: hex SHA-256
//------------------------------------------------------------
std::string qml_tool_def_hash(const qml_json_t & def)
{
    qml_json_t o;
    o.kind = qml_json_t::OBJ;
    for (const char * k : { "name", "description", "parameters", "inputSchema", "annotations" })
        if (const qml_json_t * v = def.get(k))
            o.obj.emplace_back(k, *v);
    return sha256_hex(qml_tool_canon(o));
}

//------------------------------------------------------------
//Func : qml_tool_args_hash
//  in: args — JSON text (not JSON: the text itself)
// out: 16 hex digits
//------------------------------------------------------------
std::string qml_tool_args_hash(const std::string & args)
{
    qml_json_t j;
    const std::string c = qml_json_parse(args.data(), args.size(), &j, nullptr) ? qml_tool_canon(j) : args;
    return sha256_hex(c).substr(0, 16);
}

//------------------------------------------------------------
//Func : qml_tool_policy_parse
//  in: json, n; out (out); err (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_tool_policy_parse(const char * json, size_t n, qml_tool_policy_t * out, std::string * err)
{
    qml_json_t j;
    std::string pe;
    *out = qml_tool_policy_t();
    auto bad = [&](const std::string & m) {
        *err = m;
        return QML_ERR_INVALID_ARG;
    };
    if (!qml_json_parse(json, n, &j, &pe) || j.kind != qml_json_t::OBJ)
        return bad("tool policy: a JSON object required" + (pe.empty() ? std::string() : " (" + pe + ")"));
    qml_tool_policy_t p;
    p.enforce = bool_of(j, "enforce", true);
    p.require_token = bool_of(j, "require_token", true);
    p.default_risk = QML_CAST(int, int_of(j, "default_risk", 1));
    p.token_ttl_s = QML_CAST(uint32_t, std::max<int64_t>(60, int_of(j, "token_ttl_s", 3600)));
    if (const qml_json_t * b = j.get("budget"))
    {
        p.per_turn = QML_CAST(uint32_t, std::max<int64_t>(0, int_of(*b, "per_turn", p.per_turn)));
        p.per_session = QML_CAST(uint32_t, std::max<int64_t>(0, int_of(*b, "per_session", p.per_session)));
    }
    if (p.default_risk < 0 || p.default_risk > 3)
        return bad("tool policy: default_risk 0 .. 3");
    if (const qml_json_t * rs = j.get("rules"))
    {
        if (rs->kind != qml_json_t::ARR)
            return bad("tool policy: rules must be an array");
        for (const auto & r : rs->arr)
        {
            qml_tool_rule_t x;
            if (r.kind != qml_json_t::OBJ || !effect_of(str_of(r, "effect", ""), &x.effect))
                return bad("tool policy: each rule needs effect allow / approve / deny");
            x.role = str_of(r, "role", "*");
            x.agent = str_of(r, "agent", "*");
            x.provider = str_of(r, "provider", "*");
            x.tool = str_of(r, "tool", "*");
            x.max_risk = QML_CAST(int, int_of(r, "max_risk", 3));
            p.rules.push_back(x);
        }
    }
    if (const qml_json_t * ts = j.get("tools"))
    {
        if (ts->kind != qml_json_t::ARR)
            return bad("tool policy: tools must be an array");
        for (const auto & t : ts->arr)
        {
            qml_tool_meta_t m;
            m.name = str_of(t, "name", "");
            if (t.kind != qml_json_t::OBJ || m.name.empty())
                return bad("tool policy: each tool needs a name");
            m.provider = str_of(t, "provider", "client");
            m.risk = QML_CAST(int, int_of(t, "risk", -1));
            if (m.risk < -1 || m.risk > 3)
                return bad("tool policy: risk 0 .. 3 (" + m.name + ")");
            m.egress = bool_of(t, "egress", false);
            m.sensitive = bool_of(t, "sensitive", false);
            m.idempotent = bool_of(t, "idempotent", false);
            if (const qml_json_t * as = t.get("args"))
            {
                if (as->kind != qml_json_t::OBJ)
                    return bad("tool policy: args must be an object (" + m.name + ")");
                for (const auto & kv : as->obj)
                {
                    qml_tool_arg_rule_t a;
                    a.arg = kv.first;
                    const std::string kind = str_of(kv.second, "kind", "");
                    if (kind != "path" && kind != "url")
                        return bad("tool policy: args." + kv.first + ".kind path / url (" + m.name + ")");
                    a.kind = kind == "url";
                    if (const qml_json_t * al = kv.second.get("allow"))
                        if (al->kind == qml_json_t::ARR)
                            for (const auto & x : al->arr)
                                if (x.kind == qml_json_t::STR)
                                    a.allow.push_back(x.str);
                    if (a.allow.empty())
                        return bad("tool policy: args." + kv.first + ".allow needs entries (" + m.name + ")");
                    m.args.push_back(a);
                }
            }
            p.tools.push_back(m);
        }
    }
    const std::string ap = str_of(j, "approval", "hide"), ar = str_of(j, "approver", "admin");
    if ((ap != "hide" && ap != "wait") || (ar != "admin" && ar != "user"))
        return bad("tool policy: approval is \"hide\" or \"wait\", approver is \"admin\" or \"user\"");
    p.approval_wait = ap == "wait";
    p.approver_user = ar == "user";
    p.approval_ttl_s = QML_CAST(uint32_t, std::min<int64_t>(7 * 86400, std::max<int64_t>(60, int_of(j, "approval_ttl_s", 3600))));
    const std::string rm = str_of(j, "request_mcp", "off");
    if (rm != "off" && rm != "allow")
        return bad("tool policy: request_mcp is \"off\" or \"allow\"");
    p.request_mcp = rm == "allow";
    if (const qml_json_t * rh = j.get("request_mcp_hosts"))
    {
        if (rh->kind != qml_json_t::ARR)
            return bad("tool policy: request_mcp_hosts must be an array of host names");
        for (const auto & x : rh->arr)
        {
            if (x.kind != qml_json_t::STR || x.str.empty())
                return bad("tool policy: request_mcp_hosts entries are host names");
            p.request_mcp_hosts.push_back(x.str);
        }
    }
    if (const qml_json_t * sv = j.get("server_tools"))
    {
        if (sv->kind != qml_json_t::ARR)
            return bad("tool policy: server_tools must be an array");
        for (const auto & x : sv->arr)
        {
            if (x.kind != qml_json_t::STR || x.str.empty())
                return bad("tool policy: server_tools entries are names, providers or \"*\"");
            p.server_tools.push_back(x.str);
        }
    }
    *out = p;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_tool_policy_json
//  in: p — policy
// out: document text
//------------------------------------------------------------
std::string qml_tool_policy_json(const qml_tool_policy_t & p)
{
    std::string o = std::string("{\"enforce\":") + (p.enforce ? "true" : "false") + ",\"require_token\":" +
                    (p.require_token ? "true" : "false") + ",\"default_risk\":" + std::to_string(p.default_risk) +
                    ",\"token_ttl_s\":" + std::to_string(p.token_ttl_s) + ",\"budget\":{\"per_turn\":" + std::to_string(p.per_turn) +
                    ",\"per_session\":" + std::to_string(p.per_session) + "}";
    if (p.approval_wait || p.approver_user || p.approval_ttl_s != 3600)   // written only when set: older documents read back as they were
        o += std::string(",\"approval\":\"") + (p.approval_wait ? "wait" : "hide") + "\",\"approver\":\"" + (p.approver_user ? "user" : "admin") +
             "\",\"approval_ttl_s\":" + std::to_string(p.approval_ttl_s);
    if (p.request_mcp || !p.request_mcp_hosts.empty())     // written only when set, as approval above
    {
        o += std::string(",\"request_mcp\":\"") + (p.request_mcp ? "allow" : "off") + "\",\"request_mcp_hosts\":[";
        for (size_t i = 0; i < p.request_mcp_hosts.size(); i++)
            o += std::string(i ? "," : "") + json_str(p.request_mcp_hosts[i]);
        o += "]";
    }
    o += ",\"rules\":[";
    for (size_t i = 0; i < p.rules.size(); i++)
    {
        const qml_tool_rule_t & r = p.rules[i];
        o += std::string(i ? "," : "") + "{\"effect\":\"" + qml_tool_decision_name(r.effect) + "\",\"role\":" + json_str(r.role) +
             ",\"agent\":" + json_str(r.agent) + ",\"provider\":" + json_str(r.provider) + ",\"tool\":" + json_str(r.tool) +
             ",\"max_risk\":" + std::to_string(r.max_risk) + "}";
    }
    o += "],\"tools\":[";
    for (size_t i = 0; i < p.tools.size(); i++)
    {
        const qml_tool_meta_t & t = p.tools[i];
        o += std::string(i ? "," : "") + "{\"name\":" + json_str(t.name) + ",\"provider\":" + json_str(t.provider);
        if (t.risk >= 0)
            o += ",\"risk\":" + std::to_string(t.risk);
        o += std::string(",\"egress\":") + (t.egress ? "true" : "false") + ",\"sensitive\":" + (t.sensitive ? "true" : "false") +
             ",\"idempotent\":" + (t.idempotent ? "true" : "false");
        if (!t.args.empty())
        {
            o += ",\"args\":{";
            for (size_t k = 0; k < t.args.size(); k++)
            {
                o += std::string(k ? "," : "") + json_str(t.args[k].arg) + ":{\"kind\":\"" + (t.args[k].kind ? "url" : "path") +
                     "\",\"allow\":[";
                for (size_t a = 0; a < t.args[k].allow.size(); a++)
                    o += std::string(a ? "," : "") + json_str(t.args[k].allow[a]);
                o += "]}";
            }
            o += "}";
        }
        o += "}";
    }
    o += "],\"server_tools\":[";
    for (size_t i = 0; i < p.server_tools.size(); i++)
        o += std::string(i ? "," : "") + json_str(p.server_tools[i]);
    return o + "]}";
}

//------------------------------------------------------------
//Func : qml_tool_meta_of
//  in: p; provider, name
// out: entry or defaults
//------------------------------------------------------------
qml_tool_meta_t qml_tool_meta_of(const qml_tool_policy_t & p, const std::string & provider, const std::string & name)
{
    for (const qml_tool_meta_t & t : p.tools)
        if (t.name == name && t.provider == provider)
            return t;
    qml_tool_meta_t t;
    t.provider = provider;
    t.name = name;
    return t;
}

//------------------------------------------------------------
//Func : qml_tool_decide
//  in: p; role; agent; t
// out: decision
//------------------------------------------------------------
qml_tool_decision_t qml_tool_decide(const qml_tool_policy_t & p, const std::string & role, const std::string & agent,
                                    const qml_tool_meta_t & t)
{
    const int risk = t.risk >= 0 ? t.risk : p.default_risk;
    bool allow = false, approve = false;
    for (const qml_tool_rule_t & r : p.rules)
    {
        if (!match(r.role, role) || !match(r.agent, agent) || !match(r.provider, t.provider) || !match(r.tool, t.name) || risk > r.max_risk)
            continue;
        if (r.effect == QML_TOOL_DENY)
            return QML_TOOL_DENY;
        approve = approve || r.effect == QML_TOOL_APPROVE;
        allow = allow || r.effect == QML_TOOL_ALLOW;
    }
    return approve ? QML_TOOL_APPROVE : allow ? QML_TOOL_ALLOW : QML_TOOL_DENY;
}

//------------------------------------------------------------
//Func : qml_tool_path_ok
//decoded until stable (4 rounds; still encoded = refused), absolute, no NUL / backslash / control
//characters, "." and ".." resolved, prefix compared on a directory boundary. Symbolic links cannot
//be judged here: the executor opens with O_NOFOLLOW or inside a chroot.
//  in: v — argument; prefix — allowed directory
// out: true when allowed
//------------------------------------------------------------
bool qml_tool_path_ok(const std::string & v, const std::string & prefix)
{
    std::string s = v, prev;
    for (int i = 0; i < 4 && s != prev; i++)
    {
        prev = s;
        s = pct_decode(s);
    }
    if (s != prev || s.empty() || s[0] != '/')
        return false;
    for (const char c_raw : s)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        if (c < 0x20 || c == '\\' || c == 0x7f)
            return false;
    }
    std::vector<std::string> parts;
    size_t i = 0;
    while (i <= s.size())
    {
        size_t j = s.find('/', i);
        if (j == std::string::npos)
            j = s.size();
        const std::string seg = s.substr(i, j - i);
        if (seg == "..")
        {
            if (parts.empty())
                return false;
            parts.pop_back();
        }
        else if (!seg.empty() && seg != ".")
            parts.push_back(seg);
        i = j + 1;
    }
    std::string norm;
    for (const auto & x : parts)
        norm += "/" + x;
    std::string pre = prefix;
    while (pre.size() > 1 && pre.back() == '/')
        pre.pop_back();
    return norm == pre || norm.compare(0, pre.size() + 1, pre + "/") == 0 || pre == "/";
}

//------------------------------------------------------------
//Func : qml_tool_url_ok
//an https URL whose host is on the allowlist ("host" exact, "*.domain" subdomains only): userinfo
//refused, host lowercased, trailing dot dropped, IP literals (any v4 form, v6) and non-ASCII hosts
//refused (an IDN must be allowlisted as its A-label)
//  in: u — argument; allow — patterns
// out: true when allowed
//------------------------------------------------------------
bool qml_tool_url_ok(const std::string & u, const std::vector<std::string> & allow)
{
    if (u.compare(0, 8, "https://") != 0)
        return false;
    const size_t a0 = 8;
    size_t a1 = u.find_first_of("/?#", a0);
    if (a1 == std::string::npos)
        a1 = u.size();
    const std::string auth = u.substr(a0, a1 - a0);
    if (auth.find('@') != std::string::npos || auth.find('\\') != std::string::npos || auth.find('%') != std::string::npos)
        return false;
    if (!auth.empty() && auth[0] == '[')
        return false;
    const size_t colon = auth.rfind(':');
    std::string host = colon == std::string::npos ? auth : auth.substr(0, colon);
    if (colon != std::string::npos)
    {
        const std::string port = auth.substr(colon + 1);
        if (port.empty() || port.find_first_not_of("0123456789") != std::string::npos)
            return false;
    }
    for (char & c : host)
    {
        if (QML_CAST(unsigned char, c) >= 0x80)
            return false;
        c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
    }
    if (!host.empty() && host.back() == '.')
        host.pop_back();
    if (host.empty() || host.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-.") != std::string::npos)
        return false;
    bool numeric = true;
    size_t i = 0;
    while (i <= host.size())
    {
        size_t j = host.find('.', i);
        if (j == std::string::npos)
            j = host.size();
        const std::string l = host.substr(i, j - i);
        const bool hexl = l.size() > 2 && l[0] == '0' && l[1] == 'x' && l.find_first_not_of("0123456789abcdef", 2) == std::string::npos;
        numeric = numeric && !l.empty() && (l.find_first_not_of("0123456789") == std::string::npos || hexl);
        i = j + 1;
    }
    if (numeric)
        return false;
    for (const std::string & p : allow)
        if (p.compare(0, 2, "*.") == 0 ? (host.size() > p.size() - 1 && host.compare(host.size() - (p.size() - 1), p.size() - 1, p, 1, p.size() - 1) == 0)
                                       : host == p)
            return true;
    return false;
}

//------------------------------------------------------------
//Func : qml_tool_args_check
//  in: t; schema; args; why (out); fixed (out, may be NULL) — the arguments after number-like strings became numbers
// out: true when the call may go out
//------------------------------------------------------------
bool qml_tool_args_check(const qml_tool_meta_t & t, const qml_json_t * schema, const std::string & args, std::string * why,
                         std::string * fixed)
{
    qml_json_t j;
    std::string pe;
    if (fixed)
        fixed->clear();
    if (!qml_json_parse(args.data(), args.size(), &j, &pe) || j.kind != qml_json_t::OBJ)
    {
        *why = "arguments are not a JSON object";
        return false;
    }
    bool changed = schema && coerce_objects(*schema, j);
    changed = (schema && coerce_numbers(*schema, j, 0)) || changed;
    if (changed && fixed)
        *fixed = qml_json_dump(j);
    if (schema && !schema_ok(*schema, j, "", why, 0))
        return false;
    for (const qml_tool_arg_rule_t & a : t.args)
    {
        const qml_json_t * v = j.get(a.arg.c_str());
        if (!v)
            continue;
        if (v->kind != qml_json_t::STR)
        {
            *why = a.arg + ": a string required";
            return false;
        }
        bool ok = false;
        if (a.kind == 0)
            for (const std::string & pre : a.allow)
                ok = ok || qml_tool_path_ok(v->str, pre);
        else
            ok = qml_tool_url_ok(v->str, a.allow);
        if (!ok)
        {
            *why = a.arg + (a.kind == 0 ? ": path outside the allowed directories" : ": URL host not allowed");
            return false;
        }
    }
    return true;
}

//------------------------------------------------------------
//Func : qml_tool_gate_create
//  in: key_path; nonce_cap; out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_tool_gate_create(const char * key_path, size_t nonce_cap, qml_tool_gate_t ** out)
{
    *out = nullptr;
    qml_tool_gate * g = new qml_tool_gate;
    g->nonce_cap = nonce_cap ? nonce_cap : 65536;
    int fd = open(key_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
    {
        // first start: a new key (exclusive create; a concurrent creator wins and is read below)
        uint8_t k[32];
        if (!qml_secret_random(k, sizeof k))
        {
            delete g;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "tool gate: no random bytes");
        }
        int w = open(key_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (w >= 0)
        {
            const bool ok = write(w, k, sizeof k) == QML_CAST(ssize_t, sizeof k) && fsync(w) == 0;
            close(w);
            if (!ok)
            {
                unlink(key_path);
                delete g;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "tool gate: cannot write %s", key_path);
            }
        }
        qml_secret_cleanse(k, sizeof k);
        fd = open(key_path, O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0 || read(fd, g->key, sizeof g->key) != QML_CAST(ssize_t, sizeof g->key))
    {
        if (fd >= 0)
            close(fd);
        delete g;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOOLS, QML_E_IO), "tool gate: cannot read the key %s", key_path);
    }
    close(fd);
    // spent nonces of earlier runs (still unexpired): a result cannot be replayed after a restart
    g->nonce_path = std::string(key_path) + ".nonces";
    const int64_t now = time(nullptr);
    if (FILE * f = fopen(g->nonce_path.c_str(), "r"))
    {
        char line[128];
        while (fgets(line, sizeof line, f))
        {
            char n[40];
            long long exp = 0;
            if (line[0] == '+' && sscanf(line + 1, "%39s %lld", n, &exp) == 2 && exp >= now)
                g->nonces[n] = exp;
            else if (line[0] == '-' && sscanf(line + 1, "%39s", n) == 1)
                g->nonces.erase(n);
        }
        fclose(f);
    }
    // written again with the live ones only, then appended to
    const std::string tmp = g->nonce_path + ".tmp";
    if (FILE * f = fopen(tmp.c_str(), "w"))
    {
        for (const auto & kv : g->nonces)
            fprintf(f, "+%s %lld\n", kv.first.c_str(), QML_CAST(long long, kv.second));
        const bool ok = fflush(f) == 0 && fsync(fileno(f)) == 0;
        fclose(f);
        chmod(tmp.c_str(), 0600);
        if (ok)
            rename(tmp.c_str(), g->nonce_path.c_str());
    }
    g->nonce_fd = open(g->nonce_path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
    if (g->nonce_fd < 0)
        qml_log(QML_LOG_WARN, "tools", "cannot write %s: spent call tokens are kept in memory only", g->nonce_path.c_str());
    *out = g;
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : nonce_log
//  in: g; line — "+nonce exp" / "-nonce" (gate mu held)
// out: none (written and flushed to disk; a failure leaves the memory store as the only record)
//------------------------------------------------------------
void nonce_log(qml_tool_gate_t * g, const std::string & line)
{
    if (g->nonce_fd < 0)
        return;
    const std::string l = line + "\n";
    if (write(g->nonce_fd, l.data(), l.size()) == QML_CAST(ssize_t, l.size()))
        fdatasync(g->nonce_fd);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tool_gate_destroy
//  in: g
// out: none
//------------------------------------------------------------
void qml_tool_gate_destroy(qml_tool_gate_t * g)
{
    if (!g)
        return;
    qml_secret_cleanse(g->key, sizeof g->key);
    if (g->nonce_fd >= 0)
        close(g->nonce_fd);
    delete g;
}

namespace
{
//------------------------------------------------------------
//Func : token_mac
//  in: g; caller; exp, nonce, args_hash, session, name — token fields
// out: 32 hex digits (HMAC-SHA-256, first 16 bytes)
//------------------------------------------------------------
std::string token_mac(const qml_tool_gate_t * g, uint64_t caller, const std::string & exp, const std::string & nonce,
                      const std::string & args_hash, const std::string & session, const std::string & name)
{
    char c[24];
    snprintf(c, sizeof c, "%016llx", QML_CAST(unsigned long long, caller));
    const std::string f = std::string("q1|") + c + "|" + exp + "|" + nonce + "|" + args_hash + "|" + session + "|" + name;
    uint8_t mac[32];
    if (!qml_secret_hmac(g->key, sizeof g->key, f.data(), f.size(), mac))
        return std::string();
    return hex(mac, 16);
}
} // namespace

//------------------------------------------------------------
//Func : qml_tool_token_issue
//  in: g; caller; session; name; args; exp
// out: call id
//------------------------------------------------------------
std::string qml_tool_token_issue(qml_tool_gate_t * g, uint64_t caller, uint64_t session, const std::string & name,
                                 const std::string & args, int64_t exp)
{
    uint8_t nb[8];
    qml_secret_random(nb, sizeof nb);
    char sh[24];
    snprintf(sh, sizeof sh, "%016llx", QML_CAST(unsigned long long, session));
    const std::string e = std::to_string(exp), nonce = hex(nb, sizeof nb), ah = qml_tool_args_hash(args);
    return "call_q1_" + e + "_" + nonce + "_" + ah + "_" + sh + "_" + token_mac(g, caller, e, nonce, ah, sh, name) + "_" + name;
}

//------------------------------------------------------------
//Func : qml_tool_token_check
//  in: g; caller; id; now; name (out); session (out); args_hash (out)
// out: "" or the reason
//------------------------------------------------------------
std::string qml_tool_token_check(qml_tool_gate_t * g, uint64_t caller, const std::string & id, int64_t now, std::string * name,
                                 uint64_t * session, std::string * args_hash)
{
    if (id.compare(0, 8, "call_q1_") != 0)
        return "format";
    // fields: exp _ nonce(16) _ args(16) _ session(16) _ mac(32) _ name (the name may hold '_')
    std::vector<std::string> f;
    size_t i = 8;
    for (int k = 0; k < 5; k++)
    {
        const size_t j = id.find('_', i);
        if (j == std::string::npos)
            return "format";
        f.push_back(id.substr(i, j - i));
        i = j + 1;
    }
    const std::string nm = id.substr(i);
    if (nm.empty() || f[0].empty() || f[0].find_first_not_of("0123456789") != std::string::npos || f[1].size() != 16 ||
        f[2].size() != 16 || f[3].size() != 16 || f[3].find_first_not_of("0123456789abcdef") != std::string::npos || f[4].size() != 32)
        return "format";
    const std::string want = token_mac(g, caller, f[0], f[1], f[2], f[3], nm);
    if (CRYPTO_memcmp(want.data(), f[4].data(), want.size()) != 0)
        return "mac";
    const int64_t exp = atoll(f[0].c_str());
    if (now > exp)
        return "expired";
    {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->nonces.count(f[1]))
            return "replay";
        if (g->nonces.size() >= g->nonce_cap)
            for (auto it = g->nonces.begin(); it != g->nonces.end();)
                it = it->second < now ? g->nonces.erase(it) : std::next(it);
        if (g->nonces.size() >= g->nonce_cap)
            return "nonce store full";
        g->nonces[f[1]] = exp;
        nonce_log(g, "+" + f[1] + " " + std::to_string(exp));
    }
    *name = nm;
    *session = strtoull(f[3].c_str(), nullptr, 16);
    if (args_hash)
        *args_hash = f[2];
    return "";
}

//------------------------------------------------------------
//Func : qml_tool_token_unspend
//  in: g; id
// out: none
//------------------------------------------------------------
void qml_tool_token_unspend(qml_tool_gate_t * g, const std::string & id)
{
    // the nonce is the second field: call_q1_<exp>_<nonce>_...
    const size_t a = id.find('_', 8);
    if (id.compare(0, 8, "call_q1_") != 0 || a == std::string::npos)
        return;
    std::lock_guard<std::mutex> lk(g->mu);
    if (g->nonces.erase(id.substr(a + 1, 16)))
        nonce_log(g, "-" + id.substr(a + 1, 16));
}

//------------------------------------------------------------
//Func : qml_tool_gate_call
//  in: g; session; p; d; t; in_turn
// out: final decision
//------------------------------------------------------------
qml_tool_decision_t qml_tool_gate_call(qml_tool_gate_t * g, uint64_t session, const qml_tool_policy_t & p, qml_tool_decision_t d,
                                       const qml_tool_meta_t & t, uint32_t in_turn)
{
    if (d == QML_TOOL_DENY || in_turn >= p.per_turn)
        return QML_TOOL_DENY;
    std::lock_guard<std::mutex> lk(g->mu);
    if (g->sessions.size() >= k_max_sessions && !g->sessions.count(session))
    {
        auto old = g->sessions.begin();
        for (auto it = g->sessions.begin(); it != g->sessions.end(); ++it)
            if (it->second.used < old->second.used)
                old = it;
        if (old != g->sessions.end())                        // not empty here (k_max_sessions entries)
            g->sessions.erase(old);
    }
    qml_tool_gate::sess_t & s = g->sessions[session];
    s.used = time(nullptr);
    if (s.calls >= p.per_session)
        return QML_TOOL_DENY;
    if (s.tainted && t.egress)
        d = QML_TOOL_APPROVE;
    s.calls++;
    return d;
}

//------------------------------------------------------------
//Func : qml_tool_gate_result
//  in: g; session; t
// out: none
//------------------------------------------------------------
void qml_tool_gate_result(qml_tool_gate_t * g, uint64_t session, const qml_tool_meta_t & t)
{
    if (!t.sensitive)
        return;
    std::lock_guard<std::mutex> lk(g->mu);
    qml_tool_gate::sess_t & s = g->sessions[session];
    s.tainted = true;
    s.used = time(nullptr);
}
