// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_chat_spec.cpp — chat format spec files: strict reading, the registry and selection by
// vocabulary.

#include "model/tokenizer/qml_chat_spec.h"
#include "common/qml_env.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <memory>
#include <mutex>

namespace
{
//------------------------------------------------------------
//Type : builtin_t — a format file built into the binary (src/model/chat, CMake)
//------------------------------------------------------------
struct builtin_t
{
    const char * name;
    const char * text;
};

const builtin_t k_builtin[] = {
#include "qml_chat_builtin.inc"
};

// names a spec may use (each is code: the turn styles and the components)
const char * const k_styles[] = { "pieces", "harmony", "derived" };
const char * const k_system_text[] = { "plain", "llama3_dates", "harmony", "deepseek41" };
const char * const k_date_turn[] = { "llama3", "harmony", "none" };
const char * const k_tools[] = { "llama3_ipython", "qwen", "harmony_ts", "ergo_json", "dsml", "template", "none" };
const char * const k_calls[] = { "llama3_params", "qwen_tag", "harmony_commentary", "ergo_ctrl", "dsml", "template", "none" };
const char * const k_results[] = { "llama3_ipython", "chatml_response", "harmony_functions", "user_text", "dsml_result", "template", "none" };
const char * const k_user_prefix[] = { "llama3", "none" };
const char * const k_trim[] = { "all", "except_system", "none" };
const char * const k_answer[] = { "harmony_channels", "channel_or_tag", "qwen_tag", "llama3_json", "ergo_ctrl", "dsml", "none" };
const char * const k_forced[] = { "tag_json", "json_params", "dsml", "none" };
const char * const k_reason[] = { "think", "channel", "harmony" };

// the common reasoning rules (a file without "reasoning"): as the server found them in the template text before
const std::vector<qml_chat_reasoning_t> & common_reasoning()
{
    static const std::vector<qml_chat_reasoning_t> r = {
        { "<|channel|>", "harmony", "", "" },
        { "<|channel>thought", "channel", "<|channel>thought", "<channel|>" },
        { "</think>", "think", "<think>", "</think>" },
    };
    return r;
}
const struct { const char * name; int kind; } k_kinds[] = {
    { "llama3", QML_TMPL_LLAMA3 }, { "chatml", QML_TMPL_CHATML }, { "gemma", QML_TMPL_GEMMA }, { "harmony", QML_TMPL_HARMONY },
    { "jinja", QML_TMPL_JINJA },
};

//------------------------------------------------------------
//Func : in_list
//  in: list — names; s
// out: true when s is one of them
//------------------------------------------------------------
template <size_t N> bool in_list(const char * const (&list)[N], const std::string & s)
{
    for (const char * x : list)
        if (s == x)
            return true;
    return false;
}

//------------------------------------------------------------
//Type : reader_t — strict reading of one file
//------------------------------------------------------------
struct reader_t
{
    std::string file, err;

    //Func : fail — the first error
    //  in: m — message
    // out: false
    bool fail(const std::string & m)
    {
        if (err.empty())
            err = file + ": " + m;
        return false;
    }

    //Func : members — every member of o is one of the names
    //  in: o; where; names
    // out: true when so
    bool members(const qml_json_t & o, const char * where, std::initializer_list<const char *> names)
    {
        if (o.kind != qml_json_t::OBJ)
            return fail(std::string(where) + ": an object required");
        for (const auto & kv : o.obj)
        {
            bool known = false;
            for (const char * n : names)
                known = known || kv.first == n;
            if (!known)
                return fail(std::string(where) + ": unknown member \"" + kv.first + "\"");
        }
        return true;
    }

    //Func : str — a string member (absent: unchanged)
    //  in: o; key; out (in/out)
    // out: true when absent or a string
    bool str(const qml_json_t & o, const char * key, std::string * out)
    {
        const qml_json_t * v = o.get(key);
        if (!v)
            return true;
        if (v->kind != qml_json_t::STR)
            return fail(std::string(key) + ": a string required");
        *out = v->str;
        return true;
    }

    //Func : name — a string member that must be one of the names (absent: unchanged)
    //  in: o; key; list; out (in/out)
    // out: true when absent or known
    template <size_t N> bool name(const qml_json_t & o, const char * key, const char * const (&list)[N], std::string * out)
    {
        std::string v = *out;
        if (!str(o, key, &v))
            return false;
        if (o.get(key) && !in_list(list, v))
            return fail(std::string(key) + ": unknown \"" + v + "\"");
        *out = v;
        return true;
    }

    //Func : flag — a boolean member (absent: unchanged)
    //  in: o; key; out (in/out)
    // out: true when absent or a boolean
    bool flag(const qml_json_t & o, const char * key, int * out)
    {
        const qml_json_t * v = o.get(key);
        if (!v)
            return true;
        if (v->kind != qml_json_t::BOOL)
            return fail(std::string(key) + ": true / false required");
        *out = v->b ? 1 : 0;
        return true;
    }

    //Func : turn — a role's head and tail
    //  in: o — turns object; key; out (out)
    // out: true when absent or it reads
    bool turn(const qml_json_t & o, const char * key, qml_chat_turn_t * out)
    {
        const qml_json_t * v = o.get(key);
        if (!v)
            return true;
        return members(*v, key, { "head", "tail" }) && str(*v, "head", &out->head) && str(*v, "tail", &out->tail);
    }

    //Func : spec — one file
    //  in: j — the file's JSON; out (out)
    // out: true when it reads
    bool spec(const qml_json_t & j, qml_chat_spec_t * s)
    {
        if (!members(j, "format", { "format", "note", "priority", "match", "kind", "turns", "system_text", "date_turn", "tools", "calls",
                                    "results", "user_prefix", "tools_probe", "think_from_template", "answer", "call_markers",
                                    "forced_call", "reasoning" }))
            return false;
        const qml_json_t * id = j.get("format");
        if (!id || id->kind != qml_json_t::STR || id->str.empty())
            return fail("\"format\" required");
        s->id = id->str;
        if (const qml_json_t * p = j.get("priority"))
        {
            int64_t x = 0;
            if (!qml_json_int(p, -100000, 100000, &x))
                return fail("priority: a whole number");
            s->priority = QML_CAST(int, x);
        }
        if (const qml_json_t * m = j.get("match"))
        {
            if (!members(*m, "match", { "vocab" }))
                return false;
            if (const qml_json_t * v = m->get("vocab"))
            {
                if (v->kind != qml_json_t::ARR)
                    return fail("match.vocab: a string array");
                for (const qml_json_t & x : v->arr)
                {
                    if (x.kind != qml_json_t::STR || x.str.empty())
                        return fail("match.vocab: a string array");
                    s->vocab.push_back(x.str);
                }
            }
        }
        std::string kind;
        if (!str(j, "kind", &kind))
            return false;
        bool known = false;
        for (const auto & k : k_kinds)
            if (kind == k.name)
                s->kind = k.kind, known = true;
        if (!known)
            return fail("kind: llama3 / chatml / gemma / harmony / jinja");
        const qml_json_t * t = j.get("turns");
        if (!t || !members(*t, "turns", { "style", "system", "user", "assistant", "tool", "generation", "eog", "trim", "system_opens_user" }))
            return t ? false : fail("turns required");
        if (!name(*t, "style", k_styles, &s->style) || s->style.empty())
            return fail("turns.style: pieces / harmony / derived");
        s->trim = "none";
        if (!turn(*t, "system", &s->system) || !turn(*t, "user", &s->user) || !turn(*t, "assistant", &s->assistant) ||
            !turn(*t, "tool", &s->tool) || !str(*t, "generation", &s->generation) || !str(*t, "eog", &s->eog) ||
            !name(*t, "trim", k_trim, &s->trim) || !flag(*t, "system_opens_user", &s->system_opens_user))
            return false;
        // an empty assistant head only after a user tail that closes the turn (Mistral: [/INST], then the answer)
        if (s->style == "pieces" && (s->user.head.empty() || (s->assistant.head.empty() && s->user.tail.empty()) || s->eog.empty()))
            return fail("turns: pieces need a user head, an assistant head (or a user tail) and eog");
        if (s->generation.empty())
            s->generation = s->assistant.head;
        s->system_text = "plain";
        s->date_turn = "none";
        s->tools = s->calls = s->results = s->user_prefix = s->answer = s->forced_call = "none";
        if (const qml_json_t * cm = j.get("call_markers"))
        {
            if (cm->kind != qml_json_t::ARR)
                return fail("call_markers: a string array");
            for (const qml_json_t & x : cm->arr)
            {
                if (x.kind != qml_json_t::STR || x.str.empty())
                    return fail("call_markers: a string array");
                s->call_markers.push_back(x.str);
            }
        }
        s->reasoning = common_reasoning();
        if (const qml_json_t * rs = j.get("reasoning"))
        {
            if (rs->kind != qml_json_t::ARR)
                return fail("reasoning: an array of rules");
            s->reasoning.clear();
            for (const qml_json_t & x : rs->arr)
            {
                qml_chat_reasoning_t r;
                if (!members(x, "reasoning", { "contains", "style", "open", "close" }) || !str(x, "contains", &r.contains) ||
                    !name(x, "style", k_reason, &r.style) || !str(x, "open", &r.open) || !str(x, "close", &r.close))
                    return false;
                if (r.style.empty() || (r.style != "harmony" && (r.open.empty() || r.close.empty())))
                    return fail("reasoning: style, and open / close for think and channel");
                s->reasoning.push_back(r);
            }
        }
        return name(j, "system_text", k_system_text, &s->system_text) && name(j, "date_turn", k_date_turn, &s->date_turn) &&
               name(j, "tools", k_tools, &s->tools) && name(j, "calls", k_calls, &s->calls) && name(j, "results", k_results, &s->results) &&
               name(j, "user_prefix", k_user_prefix, &s->user_prefix) && flag(j, "tools_probe", &s->tools_probe) &&
               flag(j, "think_from_template", &s->think_from_template) && name(j, "answer", k_answer, &s->answer) &&
               name(j, "forced_call", k_forced, &s->forced_call);
    }
};

//------------------------------------------------------------
//Type : registry_t — every format, read once, in priority order
//------------------------------------------------------------
struct registry_t
{
    std::vector<std::unique_ptr<qml_chat_spec_t>> specs;
    std::string                                   err;
};

//------------------------------------------------------------
//Func : load_registry
//the built-in formats, then QML_CHAT_SPEC_DIR (same format name: the file there wins)
//  in: g (out)
// out: none (g->err on the first error)
//------------------------------------------------------------
void load_registry(registry_t * g)
{
    std::map<std::string, std::unique_ptr<qml_chat_spec_t>> by_id;
    reader_t rd;
    auto add = [&](const std::string & file, const std::string & text) {
        rd.file = file;
        qml_json_t j;
        std::string pe;
        if (!qml_json_parse(text.data(), text.size(), &j, &pe))
            return rd.fail("not JSON (" + pe + ")");
        auto s = std::make_unique<qml_chat_spec_t>();
        s->file = file;
        if (!rd.spec(j, s.get()))
            return false;
        by_id[s->id] = std::move(s);
        return true;
    };
    for (const builtin_t & b : k_builtin)
        if (!add(std::string("built-in ") + b.name, b.text))
            break;
    const char * dir = qml_env_get(QML_ENV_CHAT_SPEC_DIR);
    if (rd.err.empty() && dir && *dir)
    {
        DIR * d = opendir(dir);
        if (!d)
            rd.err = std::string("QML_CHAT_SPEC_DIR ") + dir + ": not a directory";
        std::vector<std::string> names;
        for (dirent * e; d && (e = readdir(d));)
        {
            const std::string n = e->d_name;
            if (n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0)
                names.push_back(n);
        }
        if (d)
            closedir(d);
        std::sort(names.begin(), names.end());
        for (const std::string & n : names)
        {
            const std::string path = std::string(dir) + "/" + n;
            std::string text;
            FILE * f = fopen(path.c_str(), "rb");
            char buf[65536];
            for (size_t k; f && (k = fread(buf, 1, sizeof buf, f)) > 0;)
                text.append(buf, k);
            if (f)
                fclose(f);
            if (!f)
            {
                rd.err = path + ": not readable";
                break;
            }
            if (!add(path, text))
                break;
        }
    }
    for (auto & kv : by_id)
        g->specs.push_back(std::move(kv.second));
    std::stable_sort(g->specs.begin(), g->specs.end(), [](const auto & a, const auto & b) { return a->priority < b->priority; });
    g->err = rd.err;
}

//------------------------------------------------------------
//Func : registry
//  in: none
// out: the registry (read on first use)
//------------------------------------------------------------
const registry_t & registry()
{
    static registry_t g;
    static std::once_flag once;
    std::call_once(once, [] { load_registry(&g); });
    return g;
}
} // namespace

//------------------------------------------------------------
//Func : qml_chat_spec_status
//  in: none
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_chat_spec_status()
{
    const registry_t & g = registry();
    if (g.err.empty())
        return QML_OK;
    return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_FORMAT), "chat spec: %s", g.err.c_str());
}

//------------------------------------------------------------
//Func : qml_chat_reasoning_of
//  in: cs; tmpl
// out: the first rule whose text the template has, NULL = none
//------------------------------------------------------------
const qml_chat_reasoning_t * qml_chat_reasoning_of(const qml_chat_spec_t * cs, const char * tmpl)
{
    const std::vector<qml_chat_reasoning_t> & rs = cs ? cs->reasoning : common_reasoning();
    for (const qml_chat_reasoning_t & r : rs)
        if (r.contains.empty() || (tmpl && strstr(tmpl, r.contains.c_str())))
            return &r;
    return nullptr;
}

//------------------------------------------------------------
//Func : qml_chat_spec_select
//  in: has_token; user
// out: the first spec (priority order) whose tokens the vocabulary has, NULL when none or the specs did not read
//------------------------------------------------------------
const qml_chat_spec_t * qml_chat_spec_select(int (*has_token)(void * user, const char * text), void * user)
{
    const registry_t & g = registry();
    if (!g.err.empty())
        return nullptr;
    for (const auto & s : g.specs)
    {
        bool all = true;
        for (const std::string & v : s->vocab)
            all = all && has_token(user, v.c_str());
        if (all)
            return s.get();
    }
    return nullptr;
}
