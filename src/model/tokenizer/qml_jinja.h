// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_jinja.h — the turn pieces of a model's own chat template
//
// For a template outside QML's own families the template is run once (minja, third_party) on short
// conversations whose contents are marker strings. The text around the markers gives, per role, the
// head written before a content and the tail after it, the text the conversation starts with and the
// generation prompt. The tokenizer then builds turns from these pieces like its own families
// (contents keep their source: user text stays untrusted). The pieces are kept only when they rebuild
// every probe render exactly; otherwise the template is not used.

#ifndef QML_JINJA_H
#define QML_JINJA_H

#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_jinja_pieces_t — what a template writes around contents
//------------------------------------------------------------
struct qml_jinja_pieces_t
{
    std::string start;          // text before the first turn (BOS text as the template writes it)
    std::string sys_head, sys_tail;
    std::string user_head, user_tail;
    std::string first_user_head; // the first user turn's head when it differs (no system turn)
    std::string asst_head, asst_tail;
    std::string tool_head, tool_tail;   // "" when the template has no tool role
    std::string gen;            // generation prompt (assistant header of the answer)
    std::string end;            // text that closes a conversation without the generation prompt (Phi-3: the EOS
                                // text, "{% else %}{{ eos_token }}"); "" = none
    std::string no_sys_start;   // start of a conversation without a system message (a default system prompt
                                // some templates write); "" = same as start
    bool        has_system = false;
    bool        sys_opens_user = false; // no system role in the template: the system text opens the first user
                                // turn (sys_head is the user head, sys_tail "\n", as llama.cpp merges it into the
                                // first user message) and that turn goes on without its head
    bool        trim = false;   // the template applies "| trim" to every content (Gemma 4)
    bool        sys_last = false; // the system text goes into the conversation's last message when it is a user one
                                // (Mistral / Pixtral: user_head + system + sys_sep + content); the system turn writes the
                                // start only, earlier user turns have no system text
    std::string sys_sep;        // what follows the system text in that turn (Pixtral "\n\n")
    // tools through the template itself (qml_jinja_render): the source is kept for renders with tools
    std::string tmpl, bos, eos;
    std::string kwargs;         // template variables the pieces were rendered with (JSON object, "" = none)
    bool        tools = false;  // the template writes the tool definitions it is given
    std::string tool_cont;      // what follows an assistant's tool calls when the results go on in the same
                                // turn (Gemma 4 "<|tool_response>", a token that ends generation); "" = the
                                // template closes the turn after the calls
};

//------------------------------------------------------------
//Func : qml_jinja_mark
//  in: i — content number
// out: the marker string a content stands as in a render (private-use code points: templates leave it as is)
//------------------------------------------------------------
std::string qml_jinja_mark(int i);

//------------------------------------------------------------
//Func : qml_jinja_render
//renders a conversation with the template (minja), contents being marker strings or plain text
//  in: p — pieces (template source); messages, tools — JSON texts (tools "" = none); gen — generation prompt
//  in: out (out) — the text; why (out) — the template's error
// out: true on success
//------------------------------------------------------------
bool qml_jinja_render(const qml_jinja_pieces_t & p, const std::string & messages, const std::string & tools, bool gen, std::string * out,
                      std::string * why);

//------------------------------------------------------------
//Func : qml_jinja_mark_tools
//tool definitions with every "description" string replaced by a marker (free text from the caller, which
//the tokenizer keeps untrusted); every other string is returned for a check
//  in: tools — JSON array; first — number of the first marker; marked (out) — JSON text
//  in: texts (out) — the descriptions, marker first + k for texts[k]; others (out) — names, types, enums, keys
// out: true when tools is a JSON array
//------------------------------------------------------------
bool qml_jinja_mark_tools(const std::string & tools, int first, std::string * marked, std::vector<std::string> * texts,
                          std::vector<std::string> * others);

//------------------------------------------------------------
//Func : qml_jinja_derive
//  in: tmpl — chat template (Jinja); bos, eos — token texts; out (out) — pieces
//  in: why (out) — reason when the template cannot be used this way; kwargs — template variables (JSON object, "" = none)
// out: true when the pieces rebuild every probe render
//------------------------------------------------------------
bool qml_jinja_derive(const std::string & tmpl, const std::string & bos, const std::string & eos, qml_jinja_pieces_t * out,
                      std::string * why, const std::string & kwargs = "");

//------------------------------------------------------------
//Func : qml_jinja_probe_tools
//whether the template writes the tools it is given, and what follows an assistant's calls when the results go
//on in the same turn (a marker at the end of the calls' render that is not a closing tag)
//  in: p (in/out) — pieces with tmpl / bos / eos / kwargs / asst_tail; tools and tool_cont set
// out: none
//------------------------------------------------------------
void qml_jinja_probe_tools(qml_jinja_pieces_t * p);

//------------------------------------------------------------
//Func : qml_jinja_gen
//the generation prompt the template writes after one user message under template variables
//  in: tmpl, bos, eos; kwargs — JSON object ("" = none); out (out)
// out: true on success
//------------------------------------------------------------
bool qml_jinja_gen(const std::string & tmpl, const std::string & bos, const std::string & eos, const std::string & kwargs, std::string * out);

#endif // QML_JINJA_H
