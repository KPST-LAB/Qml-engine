// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sampling/qml_json_schema.cpp — JSON Schema to GBNF (qml_json_schema_to_gbnf)
// Primitive rules as llama.cpp's json-schema-to-grammar writes them.

#include "engine/sampling/qml_grammar.h"
#include "common/qml_json.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : jv
//  in: k — kind
// out: an empty value of that kind
//------------------------------------------------------------
qml_json_t jv(qml_json_t::kind_t k)
{
    qml_json_t v;
    v.kind = k;
    return v;
}

//------------------------------------------------------------
//Func : jstr
//  in: s — text
// out: a string value
//------------------------------------------------------------
qml_json_t jstr(const std::string & s)
{
    qml_json_t v = jv(qml_json_t::STR);
    v.str = s;
    return v;
}

const char * const k_primitives =
    "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n"
    "boolean ::= (\"true\" | \"false\") space\n"
    "null ::= \"null\" space\n"
    "integral-part ::= [0] | [1-9] [0-9]{0,15}\n"
    "decimal-part ::= [0-9]{1,16}\n"
    "number ::= (\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space\n"
    "integer ::= (\"-\"? integral-part) space\n"
    "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
    "string ::= \"\\\"\" char* \"\\\"\" space\n"
    "value ::= object | array | string | number | boolean | null\n"
    "object ::= \"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space\n"
    "array ::= \"[\" space ( value (\",\" space value)* )? \"]\" space\n";

//------------------------------------------------------------
//Func : literal
//  in: s — text
// out: GBNF string literal of s
//------------------------------------------------------------
std::string literal(const std::string & s)
{
    std::string o = "\"";
    for (const char c_raw : s)
    {
        const unsigned char c = QML_CAST(unsigned char, c_raw);        // the bytes of the text, unsigned
        if (c == '"' || c == '\\')
        {
            o += '\\';
            o += QML_CAST(char, c);
        }
        else if (c == '\n')
            o += "\\n";
        else if (c == '\r')
            o += "\\r";
        else if (c == '\t')
            o += "\\t";
        else if (c < 0x20)
        {
            char b[8];
            snprintf(b, sizeof b, "\\x%02X", c);
            o += b;
        }
        else
            o += QML_CAST(char, c);
    }
    return o + "\"";
}

//------------------------------------------------------------
//Type : conv_t — converter state
//------------------------------------------------------------
struct conv_t
{
    const qml_json_t *                 root = nullptr;
    std::map<std::string, std::string> rules;   // name -> body
    std::vector<std::string>           order;
    std::set<std::string>              refs;    // $ref rules made (or being made)
    std::string                        err;

    //------------------------------------------------------------
    //Func : add
    //  in: name — wanted name; body — alternatives
    // out: the rule's name (a numbered one when the name is taken by another body)
    //------------------------------------------------------------
    std::string add(std::string name, const std::string & body)
    {
        for (char & c : name)
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-'))
                c = '-';
        std::string n = name;
        for (int i = 1; rules.count(n) && rules[n] != body; i++)
            n = name + std::to_string(i);
        if (!rules.count(n))
            order.push_back(n);
        rules[n] = body;
        return n;
    }

    //------------------------------------------------------------
    //Func : str
    //  in: o — object; key
    // out: string member or ""
    //------------------------------------------------------------
    static std::string str(const qml_json_t & o, const char * key)
    {
        const qml_json_t * v = o.get(key);
        return v && v->kind == qml_json_t::STR ? v->str : "";
    }

    //------------------------------------------------------------
    //Func : number_of
    //  in: o — object; key; def
    // out: number member or def
    //------------------------------------------------------------
    static double number_of(const qml_json_t & o, const char * key, double def)
    {
        const qml_json_t * v = o.get(key);
        return v && v->kind == qml_json_t::NUM ? v->num : def;
    }

    //------------------------------------------------------------
    //Func : ref
    //  in: r — "#/$defs/Name" or "#/definitions/Name"
    // out: rule name of the definition
    //------------------------------------------------------------
    std::string ref(const std::string & r)
    {
        const char * pre[] = { "#/$defs/", "#/definitions/" };
        for (const char * p : pre)
            if (r.compare(0, strlen(p), p) == 0)
            {
                const std::string name = r.substr(strlen(p));
                const qml_json_t * defs = root->get(p[2] == '$' ? "$defs" : "definitions");
                const qml_json_t * d = defs ? defs->get(name.c_str()) : nullptr;
                if (!d)
                    break;
                std::string rn = "ref-" + name;
                for (char & c : rn)
                    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-'))
                        c = '-';
                if (refs.insert(rn).second)
                {
                    order.push_back(rn);
                    rules[rn] = "";                          // placeholder: recursive references
                    rules[rn] = visit(*d, rn);
                }
                return rn;
            }
        err = "unsupported $ref " + r;
        return "value";
    }

    //------------------------------------------------------------
    //Func : object
    //  in: s — object schema; name — rule name base
    // out: expression of the object
    //------------------------------------------------------------
    std::string object(const qml_json_t & s, const std::string & name)
    {
        const qml_json_t * props = s.get("properties");
        const qml_json_t * req = s.get("required");
        const qml_json_t * addl = s.get("additionalProperties");
        std::set<std::string> required;
        if (req && req->kind == qml_json_t::ARR)
            for (const auto & r : req->arr)
                if (r.kind == qml_json_t::STR)
                    required.insert(r.str);
        std::vector<std::string> kv;
        std::vector<bool> must;
        if (props && props->kind == qml_json_t::OBJ)
            for (const auto & p : props->obj)
            {
                kv.push_back(literal(qml_json_dump(jstr(p.first))) + " space \":\" space " + visit(p.second, name + "-" + p.first));
                must.push_back(required.count(p.first) != 0);
            }
        // extra members: additionalProperties true / a schema (false or absent with properties: none)
        std::string extra;
        if (addl && (addl->kind == qml_json_t::OBJ || (addl->kind == qml_json_t::BOOL && addl->b)))
            extra = "string \":\" space " + (addl->kind == qml_json_t::OBJ ? visit(*addl, name + "-additional") : std::string("value"));
        else if (!props && !addl)
            return "object";
        // R_i: properties i.. ; "first" = nothing written yet, "rest" = a member before (comma needed)
        const size_t n = kv.size();
        std::string tail_first = extra.empty() ? "" : "( " + extra + " (\",\" space " + extra + ")* )?";
        std::string tail_rest = extra.empty() ? "" : "(\",\" space " + extra + ")*";
        bool all_required = true;
        for (bool m : must)
            all_required = all_required && m;
        if (all_required)
        {
            std::string b = "\"{\" space";
            for (size_t i = 0; i < n; i++)
                b += (i ? " \",\" space " : " ") + kv[i];
            if (!extra.empty())
                b += " " + (n ? tail_rest : tail_first);
            return add(name, b + " \"}\" space");
        }
        std::string next_first = add(name + "-t-f", tail_first), next_rest = add(name + "-t-r", tail_rest);
        for (size_t k = n; k-- > 0;)
        {
            std::string f = kv[k] + " " + next_rest, r = "\",\" space " + kv[k] + " " + next_rest;
            if (!must[k])
            {
                f += " | " + next_first;
                r += " | " + next_rest;
            }
            next_first = add(name + "-p" + std::to_string(k) + "-f", f);
            next_rest = add(name + "-p" + std::to_string(k) + "-r", r);
        }
        return add(name, "\"{\" space " + next_first + " \"}\" space");
    }

    //------------------------------------------------------------
    //Func : visit
    //  in: s — schema; name — rule name base
    // out: GBNF expression for the schema (a rule name or a group)
    //------------------------------------------------------------
    std::string visit(const qml_json_t & s, const std::string & name)
    {
        if (s.kind == qml_json_t::BOOL)
            return s.b ? "value" : (err = "schema false", "value");
        if (s.kind != qml_json_t::OBJ)
            return "value";
        const std::string r = str(s, "$ref");
        if (!r.empty())
            return ref(r);
        if (const qml_json_t * c = s.get("const"))
            return add(name, literal(qml_json_dump(*c)) + " space");
        if (const qml_json_t * en = s.get("enum"))
            if (en->kind == qml_json_t::ARR && !en->arr.empty())
            {
                std::string b = "(";
                for (size_t i = 0; i < en->arr.size(); i++)
                    b += (i ? " | " : "") + literal(qml_json_dump(en->arr[i]));
                return add(name, b + ") space");
            }
        for (const char * k : { "anyOf", "oneOf" })
            if (const qml_json_t * a = s.get(k))
                if (a->kind == qml_json_t::ARR && !a->arr.empty())
                {
                    std::string b;
                    for (size_t i = 0; i < a->arr.size(); i++)
                        b += (i ? " | " : "") + visit(a->arr[i], name + "-" + std::to_string(i));
                    return add(name, b);
                }
        if (const qml_json_t * a = s.get("allOf"))
            if (a->kind == qml_json_t::ARR && !a->arr.empty())
            {
                // members of the object parts merged into one object schema
                qml_json_t merged = jv(qml_json_t::OBJ);
                qml_json_t props = jv(qml_json_t::OBJ), req = jv(qml_json_t::ARR);
                for (const auto & part : a->arr)
                {
                    const qml_json_t * p = part.kind == qml_json_t::OBJ && part.get("$ref") ? nullptr : &part;
                    if (!p)
                        continue;
                    if (const qml_json_t * pp = p->get("properties"))
                        for (const auto & kv : pp->obj)
                            props.obj.push_back(kv);
                    if (const qml_json_t * rr = p->get("required"))
                        for (const auto & x : rr->arr)
                            req.arr.push_back(x);
                }
                merged.obj.push_back({ "type", jstr("object") });
                merged.obj.push_back({ "properties", props });
                merged.obj.push_back({ "required", req });
                return object(merged, name);
            }
        const qml_json_t * t = s.get("type");
        if (t && t->kind == qml_json_t::ARR)
        {
            std::string b;
            for (size_t i = 0; i < t->arr.size(); i++)
            {
                qml_json_t one = s;
                for (auto & kv : one.obj)
                    if (kv.first == "type")
                        kv.second = t->arr[i];
                b += (i ? " | " : "") + visit(one, name + "-" + (t->arr[i].kind == qml_json_t::STR ? t->arr[i].str : "t"));
            }
            return add(name, b);
        }
        std::string ty = t && t->kind == qml_json_t::STR ? t->str : "";
        if (ty.empty())
            ty = s.get("properties") ? "object" : s.get("items") ? "array" : "";
        if (ty == "object")
            return object(s, name);
        if (ty == "array")
        {
            const qml_json_t * it = s.get("items");
            const std::string item = it ? visit(*it, name + "-item") : "value";
            const int64_t mn = QML_CAST(int64_t, number_of(s, "minItems", 0)), mx = QML_CAST(int64_t, number_of(s, "maxItems", -1));
            std::string b = "\"[\" space ";
            if (mx == 0)
                return add(name, b + "\"]\" space");
            const std::string more = "(\",\" space " + item + ")";
            const std::string rep = mx < 0 ? (mn > 1 ? more + "{" + std::to_string(mn - 1) + ",}" : more + "*")
                                           : more + "{" + std::to_string(mn > 0 ? mn - 1 : 0) + "," + std::to_string(mx - 1) + "}";
            const std::string seq = item + " " + rep;
            b += mn > 0 ? seq : "( " + seq + " )?";
            return add(name, b + " \"]\" space");
        }
        if (ty == "string")
        {
            const int64_t mn = QML_CAST(int64_t, number_of(s, "minLength", 0)), mx = QML_CAST(int64_t, number_of(s, "maxLength", -1));
            if (mn == 0 && mx < 0)
                return "string";
            return add(name, "\"\\\"\" char{" + std::to_string(mn) + "," + (mx >= 0 ? std::to_string(mx) : std::string()) + "} \"\\\"\" space");
        }
        if (ty == "number")
            return "number";
        if (ty == "integer")
            return "integer";
        if (ty == "boolean")
            return "boolean";
        if (ty == "null")
            return "null";
        return "value";
    }
};
} // namespace

//------------------------------------------------------------
//Func : qml_json_schema_to_gbnf
//  in: schema; out (out); err (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_json_schema_to_gbnf(const char * schema, std::string & out, std::string * err)
{
    qml_json_t j;
    std::string e;
    if (!qml_json_parse(schema ? schema : "", schema ? strlen(schema) : 0, &j, &e))
    {
        if (err)
            *err = "schema: " + e;
        return QML_ERR_INVALID_ARG;
    }
    conv_t c;
    c.root = &j;
    const std::string top = c.visit(j, "root-value");
    if (!c.err.empty())
    {
        if (err)
            *err = c.err;
        return QML_ERR_INVALID_ARG;
    }
    out = "root ::= " + top + "\n";
    for (const std::string & n : c.order)
        out += n + " ::= " + c.rules[n] + "\n";
    out += k_primitives;
    return QML_OK;
}
