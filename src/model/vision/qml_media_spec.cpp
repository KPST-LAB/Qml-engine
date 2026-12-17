// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/vision/qml_media_spec.cpp — the media spec files built into the binary (src/model/media, CMake)

#include "model/vision/qml_media_spec.h"
#include "common/qml_common.h"
#include "common/qml_json.h"

#include <cstdio>
#include <cstring>

namespace
{
//------------------------------------------------------------
//Type : builtin_t — a spec file built into the binary
//------------------------------------------------------------
struct builtin_t
{
    const char * name;
    const char * text;
};

const builtin_t k_builtin[] = {
#include "qml_media_builtin.inc"
};

//------------------------------------------------------------
//Func : text_of
//  in: o — object; key
// out: the member's string, "" when it is none
//------------------------------------------------------------
std::string text_of(const qml_json_t * o, const char * key)
{
    const qml_json_t * v = o ? o->get(key) : nullptr;
    return v && v->kind == qml_json_t::STR ? v->str : std::string();
}

//------------------------------------------------------------
//Func : count_of
//  in: o — object; key
// out: the member's whole number, 0 when it is none
//------------------------------------------------------------
uint32_t count_of(const qml_json_t * o, const char * key)
{
    const qml_json_t * v = o ? o->get(key) : nullptr;
    return v && v->kind == qml_json_t::NUM && v->num > 0 ? QML_CAST(uint32_t, v->num) : 0;
}
} // namespace

//------------------------------------------------------------
//Func : qml_media_spec_find
//  in: projector; out (out)
// out: see qml_media_spec.h
//------------------------------------------------------------
bool qml_media_spec_find(const char * projector, qml_media_spec_t * out)
{
    *out = qml_media_spec_t();
    out->image = projector && *projector;
    if (!out->image)
        return false;
    for (const builtin_t & b : k_builtin)
    {
        qml_json_t j;
        if (!qml_json_parse(b.text, strlen(b.text), &j, nullptr) || j.kind != qml_json_t::OBJ)
        {
            qml_log(QML_LOG_WARN, "media", "spec %s: not a JSON object", b.name);
            continue;
        }
        const qml_json_t * m = j.get("match");
        const qml_json_t * p = m ? m->get("projector") : nullptr;
        bool hit = false;
        for (size_t i = 0; p && p->kind == qml_json_t::ARR && i < p->arr.size(); i++)
            hit = hit || (p->arr[i].kind == qml_json_t::STR && p->arr[i].str == projector);
        if (!hit)
            continue;
        out->name = text_of(&j, "media");
        out->image = j.get("image") != nullptr;
        const qml_json_t * a = j.get("audio");
        out->audio = a && a->kind == qml_json_t::OBJ;
        const qml_json_t * v = j.get("video");
        if (v && v->kind == qml_json_t::OBJ)
        {
            const qml_json_t * l = v->get("layout");
            const qml_json_t * w = l ? l->get("wrap") : nullptr;
            out->video.on = true;
            out->video.encoder = text_of(v, "encoder");
            out->video.frames_max = count_of(v, "frames_max");
            out->video.rows_max = count_of(v, "rows_max");
            out->video.wrap = w && w->kind == qml_json_t::BOOL && w->b;
            out->video.frame_text = text_of(l, "frame_text");
            out->video.join = text_of(l, "join");
            out->video.pad = text_of(l, "pad");
        }
        return true;
    }
    return false;
}

//------------------------------------------------------------
//Func : qml_media_frame_text
//  in: fmt; seconds
// out: see qml_media_spec.h
//------------------------------------------------------------
std::string qml_media_frame_text(const std::string & fmt, double seconds)
{
    char mm[16], ss[16], s1[32];
    const int whole = seconds > 0 ? QML_CAST(int, seconds) : 0;
    snprintf(mm, sizeof mm, "%02d", whole / 60);
    snprintf(ss, sizeof ss, "%02d", whole % 60);
    snprintf(s1, sizeof s1, "%.1f", seconds);
    std::string out = fmt;
    const struct { const char * key; const char * val; } subs[] = { { "{mm}", mm }, { "{ss}", ss }, { "{s1}", s1 } };
    for (const auto & r : subs)
        for (size_t at; (at = out.find(r.key)) != std::string::npos;)
            out.replace(at, strlen(r.key), r.val);
    return out;
}
