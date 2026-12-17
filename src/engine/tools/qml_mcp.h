// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/tools/qml_mcp.h — MCP client: the tool servers the operator configures run as child
// processes over stdio (JSON-RPC 2.0, one message per line), or are remote MCP servers over Streamable HTTP (kind mcp-http).
//
// Configuration (qml_serve --mcp-config FILE):
//   {"servers": [{"name": "weather", "command": ["python3", "/opt/qml/tools/mcp/weather.py"],
//                 "env": {"KEY": "VALUE"}, "timeout_s": 60, "max_result_bytes": 32768}]}
// The child gets PATH, HOME, LANG and the listed env only. Sandboxing (another uid, no network but
// an allowlist, a read-only file system) is the command's job: put the wrapper first in "command"
// (bwrap, firejail, systemd-run, a container runtime).
//
// Each tool is exposed to models as "<server>__<tool>" (characters outside [A-Za-z0-9_-] as '_', at
// most 64). Definitions are pinned when first listed (qml_tool_def_hash): after a server announces a
// change (notifications/tools/list_changed) or restarts, a tool whose definition differs from its pin
// is hidden until the server process of qml_serve restarts (a changed definition is not trusted).
// A server of "kind": "http" is no process: a REST tool declared in the configuration (base_url, key_file, tools with input_schema,
// request, poll, result, cleanup) that qml_serve runs itself (engine/tools/qml_mcp.cpp, kind http: the request, the job polled to its
// end, its result kept as the call's file, the job deleted).
// A server of "kind": "mcp-http" is a remote MCP server over Streamable HTTP (MCP 2025-06-18): every message
// a POST of its JSON-RPC text to "url" (http:// or https://, TLS with the system's certificates and the host name checked), the
// answer application/json or a text/event-stream whose events carry it (and notifications such as tools/list_changed), the
// session kept by its Mcp-Session-Id header (an expired session, HTTP 404, is initialized again and the call sent again).
//   {"name": "wiki", "kind": "mcp-http", "url": "https://mcp.example.com/mcp", "key_file": "/path/wiki.key",
//    "headers": {"X-Tenant": "kpst"}, "timeout_s": 60, "max_result_bytes": 32768}
// key_file: its first line goes as "Authorization: Bearer ..." (read at each connection start); headers: extra header lines.

#ifndef QML_MCP_H
#define QML_MCP_H

#include "common/qml_common.h"
#include "common/qml_json.h"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

//------------------------------------------------------------
//Type : qml_mcp_server_cfg_t — one configured MCP server
//------------------------------------------------------------
struct qml_mcp_server_cfg_t
{
    std::string                                      name;
    std::vector<std::string>                         argv;
    std::vector<std::pair<std::string, std::string>> env;
    uint32_t                                         timeout_ms = 60000;      // per call
    uint32_t                                         max_result_bytes = 32768;
    std::string                                      kind;                    // "" (a command over stdio), "http" (a REST tool qml_serve runs) or
                                                                              // "mcp-http" (a remote MCP server over Streamable HTTP)
    qml_json_t                                       http;                    // kind http: the server's configuration object
    std::string                                      url;                     // kind mcp-http: the server's endpoint
    std::string                                      key_file;                // kind mcp-http: bearer key file ("" = none)
    std::vector<std::pair<std::string, std::string>> headers;                 // kind mcp-http: extra request headers
};

//------------------------------------------------------------
//Type : qml_mcp_tool_t — a tool of the catalog
//------------------------------------------------------------
struct qml_mcp_tool_t
{
    std::string provider;       // server name
    std::string name;           // the server's tool name
    std::string exposed;        // name the model sees
    std::string description;
    qml_json_t  schema;         // inputSchema
    qml_json_t  annotations;
    std::string def_hash;
};

//------------------------------------------------------------
//Type : qml_mcp_file_t — a file in a tool result (MCP content "image", or "resource" with a blob)
//------------------------------------------------------------
struct qml_mcp_file_t
{
    std::string name;           // the resource URI's last part, or "image-<n>.<subtype>"
    std::string mime;
    std::string b64;            // the bytes, base64 as the result carried them
    std::string data;           // or the bytes themselves (a kind-http tool's result: no base64 round trip)
};

struct qml_mcp;
typedef struct qml_mcp qml_mcp_t;

//------------------------------------------------------------
//Type : qml_mcp_local_fn — a tool the server process runs itself (qml_mcp_add_local): as qml_mcp_call's outputs
//  in: args — arguments (JSON object text); text, is_error, err, files (out) — as qml_mcp_call
// out: QML_OK (text / is_error set) or a failure (err set)
//------------------------------------------------------------
typedef std::function<qml_status_t(const std::string & args, std::string * text, bool * is_error, std::string * err,
                                   std::vector<qml_mcp_file_t> * files)> qml_mcp_local_fn;

//------------------------------------------------------------
//Func : qml_mcp_config_parse
//  in: json, n; out (out); err (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_mcp_config_parse(const char * json, size_t n, std::vector<qml_mcp_server_cfg_t> * out, std::string * err);

//------------------------------------------------------------
//Func : qml_mcp_open
//starts every server and reads its tools (a server that fails is logged and tried again on use)
//  in: cfg; out (out)
// out: QML_OK, QML_ERR_INVALID_ARG (duplicate names)
//------------------------------------------------------------
QML_API qml_status_t qml_mcp_open(const std::vector<qml_mcp_server_cfg_t> & cfg, qml_mcp_t ** out);

//------------------------------------------------------------
//Func : qml_mcp_close
//  in: m — client (NULL allowed); the child processes are stopped
// out: none
//------------------------------------------------------------
QML_API void qml_mcp_close(qml_mcp_t * m);

//------------------------------------------------------------
//Func : qml_mcp_catalog
//  in: m
// out: the last listed tools whose definitions match their pins (no waiting; a stopped server is
//      started again and a changed list read again by the next call to that server)
//------------------------------------------------------------
QML_API std::vector<qml_mcp_tool_t> qml_mcp_catalog(qml_mcp_t * m);

//------------------------------------------------------------
//Func : qml_mcp_call
//tools/call on the tool's server (restarted first when it is not running); waits up to the server's
//timeout, then cancels the request. A server that goes on working after the cancellation (it does not answer a ping)
//is stopped, so no work stays behind a call nobody waits for; calls that waited behind it run again on the new process
//  in: m; exposed — tool name as the model sees it; args — arguments (JSON object text)
//  in: text (out) — text content of the result (cut at max_result_bytes); is_error (out) — the tool
//      reported an error (isError); err (out) — why the call could not be made; files (out) — its image and blob
//      parts (NULL: they show in text as "[image content omitted]"); stopped — true when the caller no longer wants
//      the result (its request was aborted or its client left): the call is cancelled as at the timeout (empty = never)
// out: QML_OK (text / is_error set), QML_ERR_NOT_FOUND (no such tool), QML_ERR_CANCELLED (timeout, stopped), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_mcp_call(qml_mcp_t * m, const std::string & exposed, const std::string & args, std::string * text, bool * is_error,
                          std::string * err, std::vector<qml_mcp_file_t> * files = nullptr,
                          const std::function<bool()> & stopped = std::function<bool()>());

//------------------------------------------------------------
//Func : qml_mcp_add_local
//a tool the server process runs itself, in the catalog and called as an MCP server's tool (qml_serve --image-gen:
//image__create on the model's generation layers). It takes the place of a server's tool of the same exposed name
//  in: m; tool — its catalog entry (provider, name, exposed, description, schema); fn — the call
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_mcp_add_local(qml_mcp_t * m, const qml_mcp_tool_t & tool, qml_mcp_local_fn fn);

//------------------------------------------------------------
//Func : qml_tool_norm_name
//  in: provider, tool
// out: provider__tool, characters outside [A-Za-z0-9_-] as '_', at most 64 (longer: a 55-character
//      head and 8 hex digits of the full name's hash)
//------------------------------------------------------------
QML_API std::string qml_tool_norm_name(const std::string & provider, const std::string & tool);

#endif // QML_MCP_H
