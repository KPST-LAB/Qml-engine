// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_jinja.cpp — the turn pieces of a model's own chat template (see qml_jinja.h)

#include "qml/qml_platform.h"
#include "model/tokenizer/qml_jinja.h"

#include <nlohmann/json.hpp>
#include <minja/chat-template.hpp>

#include <string>
#include <vector>

using json = nlohmann::ordered_json;

namespace
{
//------------------------------------------------------------
//Func : mark
//  in: i — content number
// out: a marker string templates leave as is (private-use code points)
//------------------------------------------------------------
std::string mark(int i)
{
    return "\xEE\x80\x80" "QMLJ" + std::to_string(i) + "\xEE\x80\x81";
}

//------------------------------------------------------------
//Func : msgs_of
//  in: roles — "s", "u", "a" letters; merge_sys — a system message goes into the next message as
//      "system\nnext" (llama.cpp common/chat.cpp system_message_not_supported, for templates without a system role)
// out: messages whose contents are markers 0..n-1
//------------------------------------------------------------
json msgs_of(const std::string & roles, bool merge_sys = false)
{
    json m = json::array();
    for (size_t i = 0; i < roles.size(); i++)
    {
        if (merge_sys && roles[i] == 's' && i + 1 < roles.size())
        {
            m.push_back({ { "role", roles[i + 1] == 'u' ? "user" : "assistant" }, { "content", mark(QML_CAST(int, i)) + "\n" + mark(QML_CAST(int, i) + 1) } });
            i++;
            continue;
        }
        m.push_back({ { "role", roles[i] == 's' ? "system" : roles[i] == 'u' ? "user" : "assistant" }, { "content", mark(QML_CAST(int, i)) } });
    }
    return m;
}

//------------------------------------------------------------
//Func : between
//text between the end of marker a (or the start, a = -1) and marker b (or the end, b = -1)
//  in: r — render; a, b; ok (in/out) — false when a marker is missing or repeated
// out: text
//------------------------------------------------------------
std::string between(const std::string & r, int a, int b, bool & ok)
{
    size_t from = 0, to = r.size();
    if (a >= 0)
    {
        const std::string m = mark(a);
        const size_t p = r.find(m);
        if (p == std::string::npos || r.find(m, p + 1) != std::string::npos)
        {
            ok = false;
            return "";
        }
        from = p + m.size();
    }
    if (b >= 0)
    {
        const std::string m = mark(b);
        const size_t p = r.find(m);
        if (p == std::string::npos || p < from)
        {
            ok = false;
            return "";
        }
        to = p;
    }
    return r.substr(from, to - from);
}

//------------------------------------------------------------
//Func : strip_prefix
//  in: s; p; ok (in/out) — false when s does not start with p
// out: s without p
//------------------------------------------------------------
std::string strip_prefix(const std::string & s, const std::string & p, bool & ok)
{
    if (s.compare(0, p.size(), p) != 0)
    {
        ok = false;
        return s;
    }
    return s.substr(p.size());
}

//------------------------------------------------------------
//Func : strip_suffix
//  in: s; p; ok (in/out) — false when s does not end with p
// out: s without p
//------------------------------------------------------------
std::string strip_suffix(const std::string & s, const std::string & p, bool & ok)
{
    if (s.size() < p.size() || s.compare(s.size() - p.size(), p.size(), p) != 0)
    {
        ok = false;
        return s;
    }
    return s.substr(0, s.size() - p.size());
}

//------------------------------------------------------------
//Func : rebuild
//a probe conversation from the pieces (contents stay markers)
//  in: p — pieces; roles — "s", "u", "a" letters; gen — generation prompt
// out: text the template should give
//------------------------------------------------------------
std::string rebuild(const qml_jinja_pieces_t & p, const std::string & roles, bool gen)
{
    std::string o = roles.empty() || roles[0] != 's' ? (p.no_sys_start.empty() ? p.start : p.no_sys_start) : p.start;
    bool first_user = true;
    for (size_t i = 0; i < roles.size(); i++)
    {
        const char r = roles[i];
        if (r == 's' && p.sys_last)
            continue;                                           // in the last user turn, if the conversation ends with one
        if (r == 's')
            o += p.sys_head + mark(QML_CAST(int, i)) + p.sys_tail;
        else if (r == 'u' && p.sys_last && roles[0] == 's' && i + 1 == roles.size())
            o += p.user_head + mark(0) + p.sys_sep + mark(QML_CAST(int, i)) + p.user_tail;
        else if (r == 'u')
        {
            const bool open = first_user && roles[0] == 's' && p.sys_opens_user;
            o += (open ? std::string() : first_user && roles[0] != 's' ? p.first_user_head : p.user_head) + mark(QML_CAST(int, i)) + p.user_tail;
            first_user = false;
        }
        else
            o += p.asst_head + mark(QML_CAST(int, i)) + p.asst_tail;
    }
    return gen ? o + p.gen : o + p.end;
}

//------------------------------------------------------------
//Func : as_written
//render options: the template as written, except that a template reading only typed content ([{"type": "text", ...}],
//SmolVLM) gets the text contents in that form (minja's typed-content polyfill; no other polyfill)
//  in: none
// out: options
//------------------------------------------------------------
minja::chat_template_options as_written()
{
    minja::chat_template_options o;
    o.polyfill_tools = o.polyfill_tool_call_examples = o.polyfill_tool_calls = o.polyfill_tool_responses = false;
    o.polyfill_system_role = o.polyfill_object_arguments = false;
    o.polyfill_typed_content = true;
    return o;
}
} // namespace

//------------------------------------------------------------
//Func : qml_jinja_derive
//  in: tmpl; bos, eos; out (out); why (out)
// out: true when the pieces rebuild every probe render
//------------------------------------------------------------
bool qml_jinja_derive(const std::string & tmpl, const std::string & bos, const std::string & eos, qml_jinja_pieces_t * out,
                      std::string * why, const std::string & kwargs)
{
    *out = qml_jinja_pieces_t();
    if (tmpl.empty())
    {
        *why = "no chat template";
        return false;
    }
    try
    {
        minja::chat_template ct(tmpl, bos, eos);
        const minja::chat_template_options opt = as_written();
        const json extra = kwargs.empty() ? json() : json::parse(kwargs);
        bool merge_sys = false;
        auto render = [&](const std::string & roles, bool gen) {
            minja::chat_template_inputs in;
            in.messages = msgs_of(roles, merge_sys);
            in.add_generation_prompt = gen;
            in.extra_context = extra;
            return ct.apply(in, opt);
        };
        // a template without a system role (it refuses one or leaves its text out, Mistral v0.1 / v0.2): the system
        // text goes into the first user message as llama.cpp does
        try
        {
            merge_sys = render("su", false).find(mark(0)) == std::string::npos;
        }
        catch (const std::exception &)
        {
            merge_sys = true;
        }
        // the system text in the last user message (Mistral v3 / Pixtral: "[INST]" + system + "\n\n" + content, on the
        // last user message only): the pieces from conversations without one, then its place in that turn
        bool sys_last = false;
        if (!merge_sys)
            try
            {
                const std::string q = render("suau", false);
                sys_last = q.find(mark(0)) != std::string::npos && q.find(mark(2)) != std::string::npos && q.find(mark(0)) > q.find(mark(2));
            }
            catch (const std::exception &)
            {
            }
        bool ok = true;
        qml_jinja_pieces_t p;
        if (sys_last)
        {
            // user / assistant pieces from conversations without a system message
            const std::string ru = render("uau", false), ra = render("uaua", false), gu = render("uau", true), rs = render("su", false);
            p.user_tail = between(ru, 2, -1, ok);
            p.asst_tail = between(ra, 3, -1, ok);
            p.asst_head = strip_prefix(between(ru, 0, 1, ok), p.user_tail, ok);
            p.user_head = strip_prefix(between(ra, 1, 2, ok), p.asst_tail, ok);
            p.first_user_head = p.user_head;
            p.start = strip_suffix(between(ru, -1, 0, ok), p.user_head, ok);
            p.gen = strip_prefix(gu, ru, ok);
            // the last user turn with a system text: head, system, separator, content
            ok = ok && between(rs, -1, 0, ok) == p.start + p.user_head;
            p.sys_sep = between(rs, 0, 1, ok);
            p.sys_last = true;
        }
        else
        {
            std::string r1 = render("suaua", false), r3 = render("sua", false), r2 = render("uau", false);
            const std::string g1 = render("suaua", true);
            // a template that closes a conversation without the generation prompt with the EOS text (Phi-3): every
            // render ends with it and the generation prompt replaces it; kept apart so the turn tails do not hold it
            auto ends_eos = [&](const std::string & r) {
                return r.size() >= eos.size() && r.compare(r.size() - eos.size(), eos.size(), eos) == 0;
            };
            if (!eos.empty() && g1.compare(0, r1.size(), r1) != 0 && ends_eos(r1) && ends_eos(r2) && ends_eos(r3) &&
                g1.compare(0, r1.size() - eos.size(), r1, 0, r1.size() - eos.size()) == 0)
            {
                p.end = eos;
                for (std::string * r : { &r1, &r2, &r3 })
                    r->resize(r->size() - eos.size());
            }
            // tails: the text after the last marker of a conversation ending with that role
            p.user_tail = between(r2, 2, -1, ok);                  // "uau" ends with user 2
            p.asst_tail = between(r3, 2, -1, ok);                  // "sua" ends with assistant 2
            // heads: between two markers, minus the tail of the first
            p.asst_head = strip_prefix(between(r1, 1, 2, ok), p.user_tail, ok);
            p.user_head = strip_prefix(between(r1, 2, 3, ok), p.asst_tail, ok);
            const std::string sys_to_user = between(r1, 0, 1, ok);
            if (merge_sys)
            {
                ok = ok && sys_to_user == "\n";
                p.sys_tail = sys_to_user;
                p.sys_opens_user = true;
            }
            else
                p.sys_tail = strip_suffix(sys_to_user, p.user_head, ok);
            const std::string before_sys = between(r1, -1, 0, ok);
            p.start = before_sys;
            p.sys_head.clear();
            if (!bos.empty() && before_sys.compare(0, bos.size(), bos) == 0)
            {
                p.start = bos;
                p.sys_head = before_sys.substr(bos.size());
            }
            else
            {
                p.start.clear();
                p.sys_head = before_sys;
            }
            // without a system message: what comes before the first user content
            const std::string before_user = between(r2, -1, 0, ok);
            p.first_user_head = p.user_head;
            p.no_sys_start = strip_suffix(before_user, p.user_head, ok);
            if (p.no_sys_start == p.start)
                p.no_sys_start.clear();
            // generation prompt: what add_generation_prompt adds
            p.gen = strip_prefix(g1, r1, ok);
            p.has_system = !merge_sys;
        }
        if (!ok)
        {
            *why = "markers not found where expected (the template merges or reorders turns)";
            return false;
        }
        // every probe must come back exactly from the pieces
        for (const char * roles : { "suaua", "sua", "uau", "su", "u", "suauau" })
            for (bool gen : { false, true })
            {
                std::string want;
                try
                {
                    want = render(roles, gen);
                }
                catch (const std::exception &)
                {
                    continue;                                   // a probe the template refuses (e.g. ends with assistant)
                }
                if (rebuild(p, roles, gen) != want)
                {
                    *why = std::string("the pieces do not rebuild \"") + roles + (gen ? "\" with" : "\" without") +
                           " the generation prompt (position-dependent template)";
                    return false;
                }
            }
        // contents must pass unchanged (no trim / escaping): spaces around a content survive
        minja::chat_template_inputs in;
        in.messages = json::array({ { { "role", "user" }, { "content", "  x  " } } });
        in.add_generation_prompt = true;
        in.extra_context = extra;
        const std::string sp = ct.apply(in, opt);
        if (sp.find("  x  ") == std::string::npos)
        {
            // a template that trims every content (Jinja "| trim") renders "  x  " as "x": the turns take trimmed
            // contents (as the built-in Llama 3 / Gemma families do); anything else changes contents
            in.messages = json::array({ { { "role", "user" }, { "content", "x" } } });
            if (sp != ct.apply(in, opt))
            {
                *why = "the template changes contents (escaping)";
                return false;
            }
            p.trim = true;
        }
        // tools: written when given (a definition's name shows up), and what follows an assistant's calls when
        // the results go on in the same turn (the render with calls ends with it and continues with a result)
        p.tmpl = tmpl;
        p.bos = bos;
        p.eos = eos;
        p.kwargs = kwargs;
        qml_jinja_probe_tools(&p);
        *out = p;
        return true;
    }
    catch (const std::exception & e)
    {
        *why = std::string("template: ") + e.what();
        return false;
    }
}

//------------------------------------------------------------
//Func : qml_jinja_mark
//  in: i
// out: marker
//------------------------------------------------------------
std::string qml_jinja_mark(int i)
{
    return mark(i);
}

//------------------------------------------------------------
//Func : qml_jinja_render
//  in: p; messages; tools; gen; out (out); why (out)
// out: true on success
//------------------------------------------------------------
bool qml_jinja_render(const qml_jinja_pieces_t & p, const std::string & messages, const std::string & tools, bool gen, std::string * out,
                      std::string * why)
{
    try
    {
        minja::chat_template ct(p.tmpl, p.bos, p.eos);
        const minja::chat_template_options opt = as_written();
        minja::chat_template_inputs in;
        in.messages = json::parse(messages);
        if (!tools.empty())
            in.tools = json::parse(tools);
        in.add_generation_prompt = gen;
        if (!p.kwargs.empty())
            in.extra_context = json::parse(p.kwargs);
        *out = ct.apply(in, opt);
        return true;
    }
    catch (const std::exception & e)
    {
        *why = std::string("template: ") + e.what();
        return false;
    }
}

namespace
{
//------------------------------------------------------------
//Func : mark_walk
//  in: v (in/out); key — the member name v is under; next (in/out) — marker number; texts, others (out)
// out: none
//------------------------------------------------------------
void mark_walk(json & v, const std::string & key, int & next, std::vector<std::string> * texts, std::vector<std::string> * others)
{
    if (v.is_string())
    {
        if (key == "description")
        {
            texts->push_back(v.get<std::string>());
            v = mark(next++);
        }
        else
            others->push_back(v.get<std::string>());
        return;
    }
    if (v.is_object())
        for (auto it = v.begin(); it != v.end(); ++it)
        {
            others->push_back(it.key());
            mark_walk(it.value(), it.key(), next, texts, others);
        }
    else if (v.is_array())
        for (auto & x : v)
            mark_walk(x, key == "description" ? std::string() : key, next, texts, others);
}
} // namespace

//------------------------------------------------------------
//Func : qml_jinja_mark_tools
//  in: tools; first; marked (out); texts (out); others (out)
// out: true when tools is a JSON array
//------------------------------------------------------------
bool qml_jinja_mark_tools(const std::string & tools, int first, std::string * marked, std::vector<std::string> * texts,
                          std::vector<std::string> * others)
{
    try
    {
        json t = json::parse(tools);
        if (!t.is_array())
            return false;
        int next = first;
        mark_walk(t, "", next, texts, others);
        *marked = t.dump();
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

//------------------------------------------------------------
//Func : qml_jinja_gen
//  in: tmpl, bos, eos, kwargs; out (out)
// out: true on success
//------------------------------------------------------------
bool qml_jinja_gen(const std::string & tmpl, const std::string & bos, const std::string & eos, const std::string & kwargs, std::string * out)
{
    try
    {
        minja::chat_template ct(tmpl, bos, eos);
        const minja::chat_template_options opt = as_written();
        minja::chat_template_inputs in;
        in.messages = json::array({ { { "role", "user" }, { "content", "x" } } });
        if (!kwargs.empty())
            in.extra_context = json::parse(kwargs);
        in.add_generation_prompt = false;
        const std::string a = ct.apply(in, opt);
        in.add_generation_prompt = true;
        const std::string b = ct.apply(in, opt);
        if (b.compare(0, a.size(), a) != 0)
            return false;
        *out = b.substr(a.size());
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

//------------------------------------------------------------
//Func : qml_jinja_probe_tools
//  in: p (in/out) — pieces with the template source and the assistant tail set; tools / tool_cont set here
// out: none
//------------------------------------------------------------
void qml_jinja_probe_tools(qml_jinja_pieces_t * pp)
{
    qml_jinja_pieces_t & p = *pp;
    p.tools = false;
    p.tool_cont.clear();
    try
    {
        minja::chat_template ct(p.tmpl, p.bos, p.eos);
        const minja::chat_template_options opt = as_written();
        const json tools = json::parse("[{\"type\":\"function\",\"function\":{\"name\":\"qmlprobe\",\"description\":\"d\","
                                       "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]");
        minja::chat_template_inputs ti;
        ti.messages = msgs_of("su");
        ti.tools = tools;
        if (!p.kwargs.empty())
            ti.extra_context = json::parse(p.kwargs);
        p.tools = ct.apply(ti, opt).find("qmlprobe") != std::string::npos;
        if (!p.tools)
            return;
        json m = msgs_of("su");
        m.push_back({ { "role", "assistant" }, { "content", "" },
                      { "tool_calls", json::array({ { { "type", "function" }, { "id", "c1" },
                                                      { "function", { { "name", "qmlprobe" }, { "arguments", json::object() } } } } }) } });
        ti.messages = m;
        const std::string calls = ct.apply(ti, opt);
        m.push_back({ { "role", "tool" }, { "name", "qmlprobe" }, { "tool_call_id", "c1" }, { "content", mark(9) } });
        ti.messages = m;
        const std::string res = ct.apply(ti, opt);
        const size_t cp = calls.rfind("qmlprobe");
        // the results continue the turn when the render with them starts with the one without and the calls'
        // render ends with a marker of its own ("<|tool_response>"), not with the assistant tail
        if (cp != std::string::npos && res.compare(0, calls.size(), calls) == 0)
        {
            const std::string after = calls.substr(cp + 8);
            const size_t close = p.asst_tail.empty() ? std::string::npos : after.rfind(p.asst_tail);
            if (close == std::string::npos || close + p.asst_tail.size() != after.size())
            {
                const size_t lt = after.rfind('<');
                if (lt != std::string::npos && after.find('>', lt) == after.size() - 1 && after.compare(lt, 2, "</") != 0)
                    p.tool_cont = after.substr(lt);
            }
        }
    }
    catch (const std::exception &)
    {
        p.tools = false;                                        // the template refuses tools
    }
}
