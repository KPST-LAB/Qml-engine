// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_text.cpp — model-facing text and word lists from src/model/text (see qml_text.h)

#include "common/qml_text.h"
#include "common/qml_env.h"
#include "common/qml_json.h"

#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace
{
//------------------------------------------------------------
//Type : builtin_t — one built-in text file (src/model/text/*.json, qml_text_builtin.inc)
//------------------------------------------------------------
struct builtin_t
{
    const char * name;
    const char * text;
};
const builtin_t k_builtin[] = {
#include "qml_text_builtin.inc"
};

//------------------------------------------------------------
//Type : texts_t — every language's texts and lists
//------------------------------------------------------------
struct texts_t
{
    std::map<std::string, std::string>              text[QML_LANG_COUNT];
    std::map<std::string, std::vector<std::string>> list[QML_LANG_COUNT];
    std::map<std::string, std::vector<std::string>> merged;
    std::string                                     err;
};

//------------------------------------------------------------
//Func : lang_of
//  in: name — file name ("ko.json") or the file's "lang"
// out: language, QML_LANG_COUNT when unknown
//------------------------------------------------------------
qml_lang_t lang_of(const std::string & name)
{
    if (name.compare(0, 2, "ko") == 0)
        return QML_LANG_KO;
    if (name.compare(0, 2, "en") == 0)
        return QML_LANG_EN;
    return QML_LANG_COUNT;
}

//------------------------------------------------------------
//Func : add
//one file's keys over the ones read before
//  in: t; where — for the error; body — JSON
// out: none (t.err set on a file that does not parse)
//------------------------------------------------------------
void add(texts_t & t, const std::string & where, const std::string & body)
{
    qml_json_t j;
    std::string e;
    if (!qml_json_parse(body.data(), body.size(), &j, &e) || j.kind != qml_json_t::OBJ || !j.get("lang"))
    {
        t.err = where + ": " + (e.empty() ? "no \"lang\"" : e);
        return;
    }
    const qml_lang_t l = lang_of(j.get("lang")->str);
    if (l == QML_LANG_COUNT)
    {
        t.err = where + ": unknown lang " + j.get("lang")->str;
        return;
    }
    if (const qml_json_t * x = j.get("text"))
        for (const auto & kv : x->obj)
            if (kv.second.kind == qml_json_t::STR)
                t.text[l][kv.first] = kv.second.str;
    if (const qml_json_t * x = j.get("lists"))
        for (const auto & kv : x->obj)
            if (kv.second.kind == qml_json_t::ARR)
            {
                std::vector<std::string> & v = t.list[l][kv.first];
                v.clear();
                for (const qml_json_t & w : kv.second.arr)
                    if (w.kind == qml_json_t::STR)
                        v.push_back(w.str);
            }
}

//------------------------------------------------------------
//Func : texts
// out: the texts, loaded on first use (built-in files, then QML_TEXT_DIR's)
//------------------------------------------------------------
const texts_t & texts()
{
    static texts_t t;
    static std::once_flag once;
    std::call_once(once, [] {
        for (const builtin_t & b : k_builtin)
            add(t, std::string("built-in ") + b.name, b.text);
        if (const char * dir = qml_env_get(QML_ENV_TEXT_DIR); dir && *dir)   // empty = unset
            for (const char * f : { "ko.json", "en.json" })
            {
                std::ifstream in(std::string(dir) + "/" + f);
                if (!in)
                    continue;
                std::stringstream ss;
                ss << in.rdbuf();
                add(t, std::string(dir) + "/" + f, ss.str());
            }
        for (int l = 0; l < QML_LANG_COUNT; l++)
            for (const auto & kv : t.list[l])
                t.merged[kv.first].insert(t.merged[kv.first].end(), kv.second.begin(), kv.second.end());
    });
    return t;
}
} // namespace

//------------------------------------------------------------
//Func : qml_text
//  in: key; lang
// out: text (never NULL)
//------------------------------------------------------------
extern "C" const char * qml_text(const char * key, qml_lang_t lang)
{
    const texts_t & t = texts();
    const int first = lang == QML_LANG_EN ? QML_LANG_EN : QML_LANG_KO;
    for (int l : { first, 1 - first })
    {
        auto it = t.text[l].find(key);
        if (it != t.text[l].end())
            return it->second.c_str();
    }
    return "";
}

//------------------------------------------------------------
//Func : qml_text_list_n
//  in: key
// out: entries
//------------------------------------------------------------
extern "C" size_t qml_text_list_n(const char * key)
{
    const texts_t & t = texts();
    auto it = t.merged.find(key);
    return it == t.merged.end() ? 0 : it->second.size();
}

//------------------------------------------------------------
//Func : qml_text_list_at
//  in: key; i
// out: entry or NULL
//------------------------------------------------------------
extern "C" const char * qml_text_list_at(const char * key, size_t i)
{
    const texts_t & t = texts();
    auto it = t.merged.find(key);
    return it == t.merged.end() || i >= it->second.size() ? nullptr : it->second[i].c_str();
}

//------------------------------------------------------------
//Func : qml_text_status
// out: "" or the load error
//------------------------------------------------------------
extern "C" const char * qml_text_status(void)
{
    return texts().err.c_str();
}
