// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_call_syntax.h — a model's tool call syntax found from its chat template
//
// The template is rendered with probe conversations (an assistant message with plain content, with one call, with
// two calls) and the call text is the difference. Three forms, as llama.cpp's template analysis
// (common/chat-diff-analyzer.cpp) names them:
//   JSON      the call is one JSON object holding the name and the arguments ({"name": "f", "arguments": {...}}),
//             possibly inside markers (<tool_call> ... </tool_call>, [TOOL_CALLS][ ... ])
//   TAG_JSON  the name between markers, the arguments a JSON object (<function=f>{...}</function>)
//   TAG_ARGS  the name between markers, each argument's name and value between markers
//             (<function=f><parameter=k>v</parameter></function>)
// A syntax is kept only when reading probe renders back (other names, values with quotes, newlines, numbers, nested
// objects) gives the calls that were rendered.

#ifndef QML_CALL_SYNTAX_H
#define QML_CALL_SYNTAX_H

#include "qml/qml_platform.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

//------------------------------------------------------------
//Type : qml_call_syntax_t
//------------------------------------------------------------
struct qml_call_syntax
{
    enum mode_t { NONE = 0, JSON = 1, TAG_JSON = 2, TAG_ARGS = 3 } mode = NONE;
    std::string start;          // what opens one call in an answer ("<tool_call>\n{", "<function="); "" = none (JSON only:
                                // then the whole answer must be the call)
    // JSON
    std::string name_member;    // member holding the name ("name"; "function.name" for a nested one)
    std::string args_member;    // member holding the arguments ("arguments", "parameters")
    bool        args_string = false;   // the arguments are a JSON string holding the object
    bool        array = false;  // several calls are one JSON array
    // TAG_JSON / TAG_ARGS
    std::string name_end;       // what ends the name ("> ", ">\n")
    std::string close;          // what ends one call ("</function>")
    // TAG_ARGS
    std::string arg_start;      // before an argument name ("<parameter=")
    std::string arg_mid;        // between an argument name and its value (">\n")
    std::string arg_end;        // after a value ("\n</parameter>")
    bool        arg_exact = false;     // no white space stands between the markers and a value: the value's own is kept
    bool        multi = false;  // the template writes several calls in one message
    std::string why;            // NONE: why no syntax was found
};
typedef struct qml_call_syntax qml_call_syntax_t;

//------------------------------------------------------------
//Type : qml_call_render_fn — renders a conversation with the template
//  in: messages — JSON array; tools — JSON array of tool definitions; out (out)
// out: true on success
//------------------------------------------------------------
typedef std::function<bool(const std::string & messages, const std::string & tools, std::string * out)> qml_call_render_fn;

//------------------------------------------------------------
//Type : qml_call_value_fn — a value written between markers as JSON (by the tool's schema)
//  in: name — function; key — argument; text — the value as written; out (in/out) — JSON appended
// out: none
//------------------------------------------------------------
typedef std::function<void(const std::string & name, const std::string & key, const std::string & text, std::string & out)> qml_call_value_fn;

//------------------------------------------------------------
//Func : qml_call_syntax_find
//  in: render — the template; out (out)
// out: true when a syntax was found and read its probe renders back (out->mode != NONE)
//------------------------------------------------------------
bool qml_call_syntax_find(const qml_call_render_fn & render, qml_call_syntax_t * out);

//------------------------------------------------------------
//Func : qml_call_syntax_parse
//the calls in an answer
//  in: s — syntax; text — the answer (reasoning removed); content (out) — the text outside calls (trimmed);
//      calls (out) — (name, arguments as JSON object text)
//  in: value — reads a value between markers (empty = JSON when it reads as JSON, else text)
// out: number of calls
//------------------------------------------------------------
QML_API size_t qml_call_syntax_parse(const qml_call_syntax_t & s, const std::string & text, std::string * content,
                             std::vector<std::pair<std::string, std::string>> * calls, const qml_call_value_fn & value = nullptr);

//------------------------------------------------------------
//Func : qml_call_syntax_json
//  in: s
// out: the syntax as a JSON object (diagnostics, chat format spec files)
//------------------------------------------------------------
QML_API std::string qml_call_syntax_json(const qml_call_syntax_t & s);

#endif // QML_CALL_SYNTAX_H
