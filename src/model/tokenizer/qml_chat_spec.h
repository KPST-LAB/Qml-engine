// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_chat_spec.h — chat format specs: one JSON file per conversation format.
// A chat format follows the model's template, not its architecture (one llama architecture carries Llama 2 /
// Llama 3 / Mistral templates), so these files are apart from the model specs and are selected by the vocabulary: the
// spec of the lowest priority whose tokens are all in it.
//
// A spec gives the turn texts as data (head and tail per role, generation prompt, end-of-turn text, trimming) for the
// formats that are plain pieces, or names a turn style with its own code (harmony, or "derived": the turn pieces taken
// from the model's jinja template). Everything else is a named component: system text, the day-change turn, tool
// definitions, rendering of earlier calls and of results, the Llama 3 tool prefix of the first user turn.
//
// Built into the binary (src/model/chat/*.json); QML_CHAT_SPEC_DIR adds files and replaces a built-in format of the
// same name. A file that does not read stops every tokenizer with the file and the reason.

#ifndef QML_CHAT_SPEC_H
#define QML_CHAT_SPEC_H

#include "qml/qml_types.h"

#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_chat_turn_t — the texts around one role's content
//------------------------------------------------------------
struct qml_chat_turn_t
{
    std::string head;
    std::string tail;
};

//------------------------------------------------------------
//Type : qml_chat_reasoning_t — how answers carry reasoning, chosen by the model's template text
//------------------------------------------------------------
struct qml_chat_reasoning_t
{
    std::string contains;                        // the rule applies when the template has this text ("" = always)
    std::string style;                           // think (open ... close) / channel (Gemma 4 kind: open ... close) / harmony
    std::string open, close;                     // markers of think / channel
};

//------------------------------------------------------------
//Type : qml_chat_spec — one conversation format (qml_chat_spec_t)
//------------------------------------------------------------
struct qml_chat_spec
{
    std::string              id;                 // "format" of the file
    std::string              file;
    int                      priority = 0;       // lower is tried first
    std::vector<std::string> vocab;              // tokens the vocabulary must have (none = any vocabulary)
    int                      kind = 0;           // qml_template_kind_t the API reports
    std::string              style;              // pieces / harmony / derived
    // pieces
    qml_chat_turn_t          system, user, assistant, tool;
    std::string              generation;         // generation prompt ("" = the assistant head)
    std::string              eog;                // text that ends a turn
    std::string              trim;               // all / except_system / none ("| trim" of the template)
    int                      system_opens_user = 0;   // no system role: the system text opens the first user turn (Gemma)
    // named components
    std::string              system_text;        // plain / llama3_dates / harmony
    std::string              date_turn;          // llama3 / harmony / none
    std::string              tools;              // llama3_ipython / qwen / harmony_ts / ergo_json / dsml / template / none (ergo_json also
                                                 // writes the template's default system text when the request has none)
    std::string              calls;              // llama3_params / qwen_tag / harmony_commentary / ergo_ctrl / dsml / template / none
                                                 // (ergo_ctrl also writes the tool results: one tool turn per result)
    std::string              results;            // llama3_ipython / chatml_response / harmony_functions / user_text /
                                                 // dsml_result (DeepSeek-V4.1: one user turn of <tool_result> blocks) / template
    std::string              user_prefix;        // llama3 / none
    int                      tools_probe = 0;    // compare the template's own tool rendering (Qwen3.5)
    int                      think_from_template = 0; // enable_thinking texts after the generation prompt, from the template
    // the server's side
    std::string              answer;             // parser of an answer: harmony_channels / channel_or_tag / qwen_tag / llama3_json /
                                                 // ergo_ctrl (calls in <ctrl3> <ctrl4>) / dsml (DeepSeek-V4.1 <｜DSML｜ calls>) / none
    std::vector<std::string> call_markers;       // tools only when the template has one of these (a format whose calls the
                                                 // server reads only in some templates; none = whenever it has tools)
    std::string              forced_call;        // grammar of a forced call: tag_json (<tool_call> + arguments) / json_params /
                                                 // dsml (a <｜DSML｜ calls> block of the tools' names and parameter names) / none
    // reasoning rules in order (the first whose text the template has); without "reasoning" in the file the common
    // rules: harmony on "<|channel|>", Gemma 4 channel on "<|channel>thought", <think> on "</think>"
    std::vector<qml_chat_reasoning_t> reasoning;
};
typedef struct qml_chat_spec qml_chat_spec_t;

//------------------------------------------------------------
//Func : qml_chat_spec_select
//the format of a vocabulary
//  in: has_token — callback: 1 when the vocabulary has this token text; user — its argument
// out: spec (the derived format when no other matches), NULL when the specs did not read (qml_chat_spec_status)
//------------------------------------------------------------
const qml_chat_spec_t * qml_chat_spec_select(int (*has_token)(void * user, const char * text), void * user);

//------------------------------------------------------------
//Func : qml_chat_reasoning_of
//  in: cs — chat format (NULL = the common rules); tmpl — the model's chat template text (NULL = none)
// out: the reasoning rule that applies, NULL = answers carry no reasoning markers
//------------------------------------------------------------
QML_API const qml_chat_reasoning_t * qml_chat_reasoning_of(const qml_chat_spec_t * cs, const char * tmpl);

//------------------------------------------------------------
//Func : qml_chat_spec_status
//  in: none
// out: QML_OK, QML_ERR_FORMAT (detail: file and reason)
//------------------------------------------------------------
qml_status_t qml_chat_spec_status();

#endif // QML_CHAT_SPEC_H
