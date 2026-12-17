// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/collab/qml_collab.h — collaboration formats
//
// A collaboration format is a tenant document that says what the agents of a shared session exchange: the
// schema of a record, the schema of an answer, the tools they may call and instructions. With a format the
// server forces every reply of an agent into one JSON action (grammar from the reply schema built here):
//   tool    {"tool": name, "args": {...}, "data"?: reference, "save_as"?: name} — the server runs the tool and
//           the session goes on with its result (the tool loop), at most max_steps per request
//   record  {"record": ...} — the agent's record (the engine registers it, pointing to that turn)
//   submit  {"answer": ...}
//   wait    nothing to do until more records come
// With record_first, an agent records once before it may submit or wait (the multi-agent state rule).
// A reference {"source": "inputs" | "records" | "store", "name"?, "field"?, "column"?} points to data instead of
// copying it into the arguments: the agent's inputs, every participant's latest record (a field of each), or a
// tool result the agent saved; "column" takes one column of a table (a list of objects). The server replaces it
// by the value (qml_collab_select) before the call; tools stay pure functions. A list of references gives the
// list of their values (two saved results for one operation).

#ifndef QML_COLLAB_H
#define QML_COLLAB_H

#include "common/qml_json.h"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

//------------------------------------------------------------
//Type : qml_collab_format_t — one collaboration format
//------------------------------------------------------------
struct qml_collab_format_t
{
    std::string id, name, instructions;
    qml_json_t  record, answer;                                  // JSON Schemas
    std::vector<std::pair<std::string, std::string>> tools;      // (exposed tool name, argument a reference fills)
    uint32_t    max_steps = 6;                                   // replies of one request (tool steps + the last)
    bool        record_first = true;                             // record before submit / wait, once
};

//------------------------------------------------------------
//Type : qml_collab_tool_t — a tool as a format's agents see it
//------------------------------------------------------------
struct qml_collab_tool_t
{
    std::string name, description;
    qml_json_t  schema;                                          // its arguments (MCP inputSchema); NUL = any object
    std::string data_arg = "values";
};

//------------------------------------------------------------
//Func : qml_collab_format_parse
//  in: j — the format document; f (out); err (out)
// out: true when it is a valid format: id ([A-Za-z0-9_.-], at most 64), record / answer objects (JSON Schemas),
//      tools (at most 16: names or {name, data_arg}), max_steps 1..12, instructions at most 8,000 bytes
//------------------------------------------------------------
QML_API bool qml_collab_format_parse(const qml_json_t & j, qml_collab_format_t * f, std::string * err);

//------------------------------------------------------------
//Func : qml_collab_format_json
//  in: f
// out: the format as stored (normalized JSON)
//------------------------------------------------------------
QML_API std::string qml_collab_format_json(const qml_collab_format_t & f);

//------------------------------------------------------------
//Func : qml_collab_reply_schema
//the JSON Schema of one reply: one branch per action (and per tool), each with only its own members
//  in: f; tools — the tools the agent may call now; record_key — the record member ("record" for the default tag);
//      recorded — the agent has its record; allow_tool — tool branches offered (false after a repeated call or
//      the last step)
// out: JSON text
//------------------------------------------------------------
QML_API std::string qml_collab_reply_schema(const qml_collab_format_t & f, const std::vector<qml_collab_tool_t> & tools, const std::string & record_key,
                                    bool recorded, bool allow_tool);

//------------------------------------------------------------
//Func : qml_collab_intro
//what the agent is told at the start of its session (the system text)
//  in: f; tools; record_key; inputs — names of its inputs
// out: text
//------------------------------------------------------------
QML_API std::string qml_collab_intro(const qml_collab_format_t & f, const std::vector<qml_collab_tool_t> & tools, const std::string & record_key,
                             const std::vector<std::string> & inputs);

//------------------------------------------------------------
//Func : qml_collab_select
//a field of every item of a list (dotted path; items without it are left out), then a column of a table
//  in: v — value; field ("" = none); column ("" = none); out (out)
// out: true (out set), false when field or column is asked of something that is not a list
//------------------------------------------------------------
QML_API bool qml_collab_select(const qml_json_t & v, const std::string & field, const std::string & column, qml_json_t * out);

//------------------------------------------------------------
//Type : qml_collab_ref_fn — resolves one reference {"source", "name"?, "field"?, "column"?}
//  in: ref; out (out); err (out)
// out: true when resolved
//------------------------------------------------------------
typedef std::function<bool(const qml_json_t & ref, qml_json_t * out, std::string * err)> qml_collab_ref_fn;

//------------------------------------------------------------
//Func : qml_collab_data
//the value the "data" of a tool step points to: one reference gives its value, a list of references the list of
//their values; absent or null gives no data (the arguments hold everything)
//  in: data — the step's "data" (nullptr = absent); one — resolves one reference; out (out); err (out)
// out: 1 when out is set, 0 when there is no data, -1 when a reference does not resolve (err says why)
//------------------------------------------------------------
QML_API int qml_collab_data(const qml_json_t * data, const qml_collab_ref_fn & one, qml_json_t * out, std::string * err);

//------------------------------------------------------------
//Func : qml_collab_args
//references written inside the arguments (models put them in "values" next to numbers): every object whose
//members are only source / name / field / column, with source inputs / records / store, is replaced by its value
//  in: args — the step's arguments (changed in place); one — resolves one reference; err (out)
// out: number of references replaced, -1 when one does not resolve (err says why)
//------------------------------------------------------------
QML_API int qml_collab_args(qml_json_t * args, const qml_collab_ref_fn & one, std::string * err);

#endif // QML_COLLAB_H
