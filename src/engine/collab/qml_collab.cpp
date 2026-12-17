// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/collab/qml_collab.cpp — collaboration formats: parsing, reply schema, start text, data references

#include "engine/collab/qml_collab.h"

#include <cctype>

namespace
{
//------------------------------------------------------------
//Func : id_ok
//  in: s
// out: true for 1..64 characters of [A-Za-z0-9_.-]
//------------------------------------------------------------
bool id_ok(const std::string & s)
{
    if (s.empty() || s.size() > 64)
        return false;
    for (char c : s)
        if (!(isalnum(QML_CAST(unsigned char, c)) || c == '_' || c == '.' || c == '-'))
            return false;
    return true;
}

//------------------------------------------------------------
//Func : esc
//  in: s
// out: s as a JSON string literal
//------------------------------------------------------------
std::string esc(const std::string & s)
{
    std::string o;
    qml_json_escape(o, s.data(), s.size());
    return o;
}

//------------------------------------------------------------
//Func : branch
//  in: action; members — (name, schema JSON) of the branch, all required
// out: the branch object schema
//------------------------------------------------------------
std::string branch(const char * action, const std::vector<std::pair<std::string, std::string>> & members,
                   const std::vector<std::pair<std::string, std::string>> & optional = {})
{
    std::string p = "{\"reasoning\":{\"type\":\"string\"},\"action\":{\"const\":" + esc(action) + "}";
    std::string req = "[\"reasoning\",\"action\"";
    for (const auto & m : members)
    {
        p += "," + esc(m.first) + ":" + m.second;
        req += "," + esc(m.first);
    }
    for (const auto & m : optional)
        p += "," + esc(m.first) + ":" + m.second;
    return "{\"type\":\"object\",\"properties\":" + p + "},\"required\":" + req + "],\"additionalProperties\":false}";
}

const char * const k_ref_schema =
    "{\"type\":\"object\",\"properties\":{\"source\":{\"enum\":[\"inputs\",\"records\",\"store\"]},\"name\":{\"type\":\"string\"},"
    "\"field\":{\"type\":\"string\"},\"column\":{\"type\":\"string\"}},\"required\":[\"source\"],\"additionalProperties\":false}";
} // namespace

//------------------------------------------------------------
//Func : qml_collab_format_parse
//  in: j; f (out); err (out)
// out: true when valid
//------------------------------------------------------------
bool qml_collab_format_parse(const qml_json_t & j, qml_collab_format_t * f, std::string * err)
{
    auto no = [&](const char * w) {
        *err = w;
        return false;
    };
    if (j.kind != qml_json_t::OBJ)
        return no("a format is a JSON object");
    qml_collab_format_t o;
    const qml_json_t * v;
    if (!(v = j.get("id")) || v->kind != qml_json_t::STR || !id_ok(v->str))
        return no("id: [A-Za-z0-9_.-], at most 64");
    o.id = v->str;
    if ((v = j.get("name")))
        o.name = v->str.substr(0, 200);
    if ((v = j.get("instructions")))
    {
        if (v->kind != qml_json_t::STR || v->str.size() > 8000)
            return no("instructions: a string of at most 8,000 bytes");
        o.instructions = v->str;
    }
    if (!(v = j.get("record")) || v->kind != qml_json_t::OBJ)
        return no("record: the JSON Schema of a record (an object)");
    o.record = *v;
    if (!(v = j.get("answer")) || v->kind != qml_json_t::OBJ)
        return no("answer: the JSON Schema of an answer (an object)");
    o.answer = *v;
    if ((v = j.get("tools")))
    {
        if (v->kind != qml_json_t::ARR || v->arr.size() > 16)
            return no("tools: a list of at most 16 tool names or {name, data_arg}");
        for (const qml_json_t & t : v->arr)
        {
            std::string name, arg = "values";
            if (t.kind == qml_json_t::STR)
                name = t.str;
            else if (t.kind == qml_json_t::OBJ && t.get("name") && t.get("name")->kind == qml_json_t::STR)
            {
                name = t.get("name")->str;
                if (const qml_json_t * a = t.get("data_arg"))
                    arg = a->str;
            }
            if (name.empty() || name.size() > 128 || arg.empty() || arg.size() > 64)
                return no("tools: a tool name (provider__tool) and an argument name");
            o.tools.emplace_back(name, arg);
        }
    }
    if ((v = j.get("max_steps")))
    {
        if (v->kind != qml_json_t::NUM || v->num < 1 || v->num > 12)
            return no("max_steps: 1..12");
        o.max_steps = QML_CAST(uint32_t, v->num);
    }
    if ((v = j.get("record_first")))
    {
        if (v->kind != qml_json_t::BOOL)
            return no("record_first: true or false");
        o.record_first = v->b;
    }
    *f = o;
    return true;
}

//------------------------------------------------------------
//Func : qml_collab_format_json
//  in: f
// out: normalized JSON
//------------------------------------------------------------
std::string qml_collab_format_json(const qml_collab_format_t & f)
{
    std::string b = "{\"id\":" + esc(f.id) + ",\"name\":" + esc(f.name) + ",\"record\":" + qml_json_dump(f.record) + ",\"answer\":" +
                    qml_json_dump(f.answer) + ",\"tools\":[";
    for (size_t i = 0; i < f.tools.size(); i++)
        b += (i ? "," : "") + std::string("{\"name\":") + esc(f.tools[i].first) + ",\"data_arg\":" + esc(f.tools[i].second) + "}";
    return b + "],\"max_steps\":" + std::to_string(f.max_steps) + ",\"record_first\":" + (f.record_first ? "true" : "false") +
           ",\"instructions\":" + esc(f.instructions) + "}";
}

//------------------------------------------------------------
//Func : qml_collab_reply_schema
//  in: f; tools; record_key; recorded; allow_tool
// out: JSON Schema text
//------------------------------------------------------------
std::string qml_collab_reply_schema(const qml_collab_format_t & f, const std::vector<qml_collab_tool_t> & tools, const std::string & record_key,
                                    bool recorded, bool allow_tool)
{
    std::vector<std::string> b;
    if (allow_tool)
        for (const qml_collab_tool_t & t : tools)
            // "data" comes before "args" and is always written (a reference or null): the agent decides where its data
            // comes from before it writes the arguments (left optional, models copied names into the arguments)
            b.push_back(branch("tool", { { "tool", "{\"const\":" + esc(t.name) + "}" },
                                         { "data", std::string("{\"anyOf\":[") + k_ref_schema + ",{\"type\":\"array\",\"items\":" + k_ref_schema +
                                                       ",\"minItems\":1,\"maxItems\":8},{\"type\":\"null\"}]}" },
                                         { "args", t.schema.kind == qml_json_t::OBJ ? qml_json_dump(t.schema) : std::string("{\"type\":\"object\"}") } },
                               { { "save_as", "{\"type\":\"string\"}" } }));
    if (!recorded || !f.record_first)
        b.push_back(branch("record", { { record_key, qml_json_dump(f.record) } }));
    if (recorded || !f.record_first)
    {
        b.push_back(branch("submit", { { "answer", qml_json_dump(f.answer) } }));
        b.push_back(branch("wait", {}));
    }
    if (b.size() == 1)
        return b[0];
    std::string s = "{\"anyOf\":[";
    for (size_t i = 0; i < b.size(); i++)
        s += (i ? "," : "") + b[i];
    return s + "]}";
}

//------------------------------------------------------------
//Func : qml_collab_intro
//  in: f; tools; record_key; inputs
// out: text
//------------------------------------------------------------
std::string qml_collab_intro(const qml_collab_format_t & f, const std::vector<qml_collab_tool_t> & tools, const std::string & record_key,
                             const std::vector<std::string> & inputs)
{
    std::string t = "You work with other agents in a shared session. Each reply is one JSON object with \"reasoning\" (a few "
                    "sentences) and one \"action\":\n";
    if (!tools.empty())
    {
        t += "- \"tool\": call a tool: \"tool\" (its name), \"data\" and \"args\". \"data\" points to the data the tool works on "
             "(given to it as \"" + tools[0].data_arg + "\"); never copy data into the arguments: {\"source\": \"inputs\", \"name\": N} "
             "(your input N), {\"source\": \"records\", \"field\": F} (field F of every participant's latest record, yours "
             "included), {\"source\": \"store\", \"name\": N} (a result you saved with \"save_as\": N); add \"column\": C to "
             "take one column of a table; a list of references gives the list of their values (e.g. [{\"source\": \"store\", "
             "\"name\": \"a\"}, {\"source\": \"store\", \"name\": \"b\"}] for two saved results); null when the arguments "
             "hold everything. A reference may also stand for a value inside the arguments. The result comes in the next "
             "message.\n";
        t += "  Example: {\"reasoning\": \"...\", \"action\": \"tool\", \"tool\": \"" + tools[0].name + "\", \"data\": {\"source\": "
             "\"inputs\", \"name\": \"" + (inputs.empty() ? std::string("N") : inputs[0]) + "\"}, \"args\": {...}, \"save_as\": \"x\"}\n";
    }
    t += "- \"record\": your result for the others in \"" + record_key + "\"" + (f.record_first ? ", once" : "") +
         ". Before each of your turns you see the latest record of every other participant when there are any; "
         "those are theirs: your own data is in your inputs and your messages.\n"
         "- \"submit\": your answer in \"answer\"" + std::string(f.record_first ? " (after your record; you may submit again)" : "") + ".\n"
         "- \"wait\": nothing to do until more records come.\n";
    if (!inputs.empty())
    {
        t += "Your inputs:";
        for (size_t i = 0; i < inputs.size(); i++)
            t += (i ? ", " : " ") + inputs[i];
        t += ".\n";
    }
    if (!tools.empty())
    {
        t += "Tools:\n";
        for (const qml_collab_tool_t & x : tools)
            t += "- " + x.name + ": " + x.description.substr(0, 1500) + "\n";
    }
    if (!f.instructions.empty())
        t += "Task: " + f.instructions + "\n";
    return t;
}

//------------------------------------------------------------
//Func : qml_collab_select
//  in: v; field; column; out (out)
// out: true when applied
//------------------------------------------------------------
bool qml_collab_select(const qml_json_t & v, const std::string & field, const std::string & column, qml_json_t * out)
{
    qml_json_t cur = v;
    auto pick = [](const qml_json_t & list, const std::string & path, qml_json_t * res) {
        if (list.kind != qml_json_t::ARR)
            return false;
        res->kind = qml_json_t::ARR;
        res->arr.clear();
        for (const qml_json_t & item : list.arr)
        {
            const qml_json_t * x = &item;
            size_t a = 0;
            while (x && a <= path.size())
            {
                size_t b = path.find('.', a);
                if (b == std::string::npos)
                    b = path.size();
                x = x->get(path.substr(a, b - a).c_str());
                a = b + 1;
            }
            if (x)
                res->arr.push_back(*x);
        }
        return true;
    };
    if (!field.empty())
    {
        qml_json_t r;
        if (!pick(cur, field, &r))
            return false;
        cur = r;
    }
    if (!column.empty())
    {
        qml_json_t r;
        if (!pick(cur, column, &r))
            return false;
        cur = r;
    }
    *out = cur;
    return true;
}

//------------------------------------------------------------
//Func : qml_collab_data
//  in: data; one; out (out); err (out)
// out: 1 set, 0 no data, -1 failed
//------------------------------------------------------------
int qml_collab_data(const qml_json_t * data, const qml_collab_ref_fn & one, qml_json_t * out, std::string * err)
{
    if (!data || data->kind == qml_json_t::NUL)
        return 0;
    if (data->kind != qml_json_t::ARR)
        return one(*data, out, err) ? 1 : -1;
    qml_json_t v;
    v.kind = qml_json_t::ARR;
    for (const qml_json_t & r : data->arr)
    {
        qml_json_t x;
        if (!one(r, &x, err))
            return -1;
        v.arr.push_back(x);
    }
    *out = v;
    return 1;
}

namespace
{
//------------------------------------------------------------
//Func : is_ref
//  in: v
// out: true when v is a reference object
//------------------------------------------------------------
bool is_ref(const qml_json_t & v)
{
    if (v.kind != qml_json_t::OBJ || !v.get("source") || v.get("source")->kind != qml_json_t::STR)
        return false;
    const std::string & src = v.get("source")->str;
    if (src != "inputs" && src != "records" && src != "store")
        return false;
    for (const auto & m : v.obj)
        if (m.first != "source" && m.first != "name" && m.first != "field" && m.first != "column")
            return false;
    return true;
}

//------------------------------------------------------------
//Func : replace_refs
//  in: v (changed in place); one; err (out); depth
// out: references replaced, -1 on a failure
//------------------------------------------------------------
int replace_refs(qml_json_t * v, const qml_collab_ref_fn & one, std::string * err, int depth)
{
    if (depth > 8)
        return 0;
    if (is_ref(*v))
    {
        qml_json_t x;
        if (!one(*v, &x, err))
            return -1;
        *v = x;
        return 1;
    }
    int n = 0;
    if (v->kind == qml_json_t::ARR)
        for (qml_json_t & x : v->arr)
        {
            const int k = replace_refs(&x, one, err, depth + 1);
            if (k < 0)
                return -1;
            n += k;
        }
    else if (v->kind == qml_json_t::OBJ)
        for (auto & m : v->obj)
        {
            const int k = replace_refs(&m.second, one, err, depth + 1);
            if (k < 0)
                return -1;
            n += k;
        }
    return n;
}
} // namespace

//------------------------------------------------------------
//Func : qml_collab_args
//  in: args; one; err (out)
// out: references replaced, -1 failed
//------------------------------------------------------------
int qml_collab_args(qml_json_t * args, const qml_collab_ref_fn & one, std::string * err)
{
    return replace_refs(args, one, err, 0);
}
