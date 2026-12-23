// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/tools/qml_tool_gate.h — tool gateway: policy, decisions, argument limits, capability
// tokens, call budget and taint
//
// A tenant's tool policy is a JSON document of the store (tenant_doc kind "tools"). Without one
// the gateway is off and tools behave as llama.cpp / vLLM serve them (the client names and runs
// them). With one ("enforce": true):
//   - exposure  : each tool of a request is decided by the rules (deny > approve > allow, no
//                 matching rule = deny); denied tools are not shown to the model
//   - calls     : a call of the answer must name an exposed tool, its arguments must be a JSON
//                 object that passes the tool's parameters schema (the subset below) and the
//                 policy's path / URL limits, within the turn / session budget; refused calls are
//                 not returned as tool calls
//   - tokens    : each returned call's id is a capability token (HMAC over the caller, the tool,
//                 the arguments' hash, an expiry and a single-use nonce); a tool result must answer
//                 with such an id ("require_token"), so a result cannot be forged or replayed
//   - taint     : a result of a "sensitive" tool marks the session; afterwards "egress" tools need
//                 approval
// Approval: for tools the client runs, the engine cannot hold a call back; an "approve" decision
// returns the call marked so (qml.tool_gate) and the client must ask its user before running it.
//
// Schema subset checked on arguments: type, properties, required, additionalProperties: false,
// enum, const, items, minItems / maxItems, minLength / maxLength, minimum / maximum, anyOf / oneOf
// (one branch passes). Other keywords (pattern, format, allOf, $ref, ...) are not enforced here.

#ifndef QML_TOOL_GATE_H
#define QML_TOOL_GATE_H

#include "common/qml_common.h"
#include "common/qml_json.h"

#include <cstdint>
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_tool_decision_t
//------------------------------------------------------------
enum qml_tool_decision_t
{
    QML_TOOL_DENY    = 0,
    QML_TOOL_ALLOW   = 1,
    QML_TOOL_APPROVE = 2,   // allowed after a person approves the call
};

//------------------------------------------------------------
//Type : qml_tool_arg_rule_t — a limit on one argument
//------------------------------------------------------------
struct qml_tool_arg_rule_t
{
    std::string              arg;     // top-level argument name
    uint8_t                  kind = 0;   // 0 path (allow = directory prefixes), 1 url (allow = hosts / "*.domain")
    std::vector<std::string> allow;
};

//------------------------------------------------------------
//Type : qml_tool_meta_t — what the policy knows about a tool
//------------------------------------------------------------
struct qml_tool_meta_t
{
    std::string                      provider = "client";
    std::string                      name;
    int                              risk = -1;          // 0 read .. 3 execute; -1 = the policy's default_risk
    bool                             egress = false;     // can send data out (network, mail)
    bool                             sensitive = false;  // results carry confidential data
    bool                             idempotent = false; // safe to call again (resume after a restart)
    std::vector<qml_tool_arg_rule_t> args;
};

//------------------------------------------------------------
//Type : qml_tool_rule_t — one ACL rule ("*" = any, "prefix*" = names starting so)
//------------------------------------------------------------
struct qml_tool_rule_t
{
    qml_tool_decision_t effect = QML_TOOL_DENY;
    std::string         role = "*", agent = "*", provider = "*", tool = "*";
    int                 max_risk = 3;   // applies to tools of this risk or lower
};

//------------------------------------------------------------
//Type : qml_tool_policy_t — a tenant's tool policy
//------------------------------------------------------------
struct qml_tool_policy_t
{
    bool                         enforce = false;       // false: gateway off (compatibility)
    bool                         require_token = true;  // tool results must carry a capability token id
    uint32_t                     per_turn = 8;          // calls returned in one answer
    uint32_t                     per_session = 256;     // calls in a chat session (this server's life); a web UI chat with search
                                                        // and pictures passed 64 in a day
    int                          default_risk = 1;
    uint32_t                     token_ttl_s = 3600;
    std::vector<qml_tool_rule_t> rules;
    std::vector<qml_tool_meta_t> tools;
    std::vector<std::string>     server_tools;          // server tools of a request that names none (name, provider or "*")
    // approval of server tool calls: "approval": "hide" (default: server tools whose decision is approve are
    // not shown) or "wait" (shown; a call waits as a pending approval, /v1/qml/approvals); "approver": "admin" (default:
    // tenant administrator, service, root) or "user" (also the session's owner); "approval_ttl_s": pending time
    bool                         approval_wait = false;
    bool                         approver_user = false;
    uint32_t                     approval_ttl_s = 3600;
    // MCP servers a request brings (OpenAI tools[] {"type": "mcp", ...}):
    // "request_mcp": "off" (default: refused) or "allow"; "request_mcp_hosts": host names whose addresses may be private
    bool                         request_mcp = false;
    std::vector<std::string>     request_mcp_hosts;
};

//------------------------------------------------------------
//Func : qml_tool_policy_parse
//  in: json, n — policy document; out (out); err (out) — reason
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_tool_policy_parse(const char * json, size_t n, qml_tool_policy_t * out, std::string * err);

//------------------------------------------------------------
//Func : qml_tool_policy_json
//  in: p — policy
// out: the document (what qml_tool_policy_parse reads back)
//------------------------------------------------------------
QML_API std::string qml_tool_policy_json(const qml_tool_policy_t & p);

//------------------------------------------------------------
//Func : qml_tool_meta_of
//  in: p — policy; provider, name
// out: the tool's entry, or one with defaults (provider, name set) when the policy has none
//------------------------------------------------------------
QML_API qml_tool_meta_t qml_tool_meta_of(const qml_tool_policy_t & p, const std::string & provider, const std::string & name);

//------------------------------------------------------------
//Func : qml_tool_decide
//deny > approve > allow; no matching rule: deny
//  in: p — policy; role — principal role name; agent; t — tool
// out: decision
//------------------------------------------------------------
QML_API qml_tool_decision_t qml_tool_decide(const qml_tool_policy_t & p, const std::string & role, const std::string & agent,
                                    const qml_tool_meta_t & t);

//------------------------------------------------------------
//Func : qml_tool_path_ok / qml_tool_url_ok
//  in: v — argument; allow — directory prefixes / host patterns
// out: true when allowed (rules in the implementation)
//------------------------------------------------------------
bool qml_tool_path_ok(const std::string & v, const std::string & prefix);
bool qml_tool_url_ok(const std::string & v, const std::vector<std::string> & allow);

//------------------------------------------------------------
//Func : qml_tool_args_check
//  in: t — tool (argument limits); schema — the tool's parameters (NULL = object only); args — call
//      arguments (JSON text); why (out)
// out: true when the call may go out
//------------------------------------------------------------
//  in: fixed (out, may be NULL) — the arguments with number-like strings of "integer" / "number" members turned into
//      numbers ("count": "5" from Llama-3.1-8B), and "object" / "array" members held as JSON text turned into
//      their value, closing brackets too many dropped (Qwen3.5-35B-A3B); empty when nothing was changed; the
//      caller sends this text
QML_API bool qml_tool_args_check(const qml_tool_meta_t & t, const qml_json_t * schema, const std::string & args, std::string * why,
                         std::string * fixed = nullptr);

//------------------------------------------------------------
//Func : qml_tool_canon / qml_tool_def_hash
//  in: j — value / a tool definition (name, description, parameters or inputSchema, annotations)
// out: canonical JSON (keys sorted, no white space) / its SHA-256 (hex)
//------------------------------------------------------------
std::string qml_tool_canon(const qml_json_t & j);
QML_API std::string qml_tool_def_hash(const qml_json_t & def);

struct qml_tool_gate;
typedef struct qml_tool_gate qml_tool_gate_t;

//------------------------------------------------------------
//Func : qml_tool_gate_create
//  in: key_path — token key file (32 random bytes, created 0600 when missing); nonce_cap — single-use
//      nonces kept (spent ones also in key_path + ".nonces", read back at the next start); out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_tool_gate_create(const char * key_path, size_t nonce_cap, qml_tool_gate_t ** out);

//------------------------------------------------------------
//Func : qml_tool_gate_destroy
//  in: g — gateway (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_tool_gate_destroy(qml_tool_gate_t * g);

//------------------------------------------------------------
//Func : qml_tool_token_issue
//  in: g; caller — principal hash; session — owner hash of the session the call came from; name — tool;
//      args — arguments (JSON text); exp — unix seconds
// out: call id "call_q1_<exp>_<nonce>_<args hash>_<session>_<mac>_<name>"
//------------------------------------------------------------
QML_API std::string qml_tool_token_issue(qml_tool_gate_t * g, uint64_t caller, uint64_t session, const std::string & name,
                                 const std::string & args, int64_t exp);

//------------------------------------------------------------
//Func : qml_tool_token_check
//a result's call id: MAC, caller, expiry; the nonce is spent (single use)
//  in: g; caller; id; now; name (out) — the tool the token is for; session (out) — where the call came
//      from; args_hash (out, NULL allowed)
// out: "" when valid, else the reason (format, mac, expired, replay, nonce store full)
//------------------------------------------------------------
QML_API std::string qml_tool_token_check(qml_tool_gate_t * g, uint64_t caller, const std::string & id, int64_t now, std::string * name,
                                 uint64_t * session, std::string * args_hash);

//------------------------------------------------------------
//Func : qml_tool_token_unspend
//gives back the nonce of a checked id (the request carrying the result was refused before it ran,
//e.g. 429, so the client may send the same result again)
//  in: g; id
// out: none
//------------------------------------------------------------
QML_API void qml_tool_token_unspend(qml_tool_gate_t * g, const std::string & id);

//------------------------------------------------------------
//Func : qml_tool_args_hash
//  in: args — arguments (JSON text; not JSON: the text itself)
// out: 16 hex digits of SHA-256 over the canonical form
//------------------------------------------------------------
std::string qml_tool_args_hash(const std::string & args);

//------------------------------------------------------------
//Func : qml_tool_gate_call
//budget and taint for one call that the rules allowed
//  in: g; session — owner hash; p — policy; d — rule decision; t — tool; in_turn — calls already taken
//      in this answer
// out: final decision (DENY over budget; APPROVE for egress after a sensitive result); counted when not denied
//------------------------------------------------------------
QML_API qml_tool_decision_t qml_tool_gate_call(qml_tool_gate_t * g, uint64_t session, const qml_tool_policy_t & p, qml_tool_decision_t d,
                                       const qml_tool_meta_t & t, uint32_t in_turn);

//------------------------------------------------------------
//Func : qml_tool_gate_result
//  in: g; session; t — the tool a result came from
// out: none (a sensitive tool taints the session)
//------------------------------------------------------------
QML_API void qml_tool_gate_result(qml_tool_gate_t * g, uint64_t session, const qml_tool_meta_t & t);

//------------------------------------------------------------
//Func : qml_tool_decision_name
//  in: d
// out: "deny" / "allow" / "approve"
//------------------------------------------------------------
QML_API const char * qml_tool_decision_name(qml_tool_decision_t d);

#endif // QML_TOOL_GATE_H
