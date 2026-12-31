// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server.cpp — libevent evhttp front of the engine (see qml_server.h)
//
// Lifetime of one chat request (chat_t):
//   chat worker : parse (JSON, base64, video frames, attachments); the I/O thread
//                 only receives and sends, so one request's body does not hold
//                 the other connections of its loop
//   I/O thread  : submit to the engine, register in the server's live set
//   engine      : on_token appends output under chat_t::mu and wakes the I/O
//                 thread (event_active); on_done marks it done and wakes it
//   I/O thread  : sends what is queued; after on_done it ends the reply and
//                 frees chat_t (the engine never touches it after on_done)
//   client gone : the connection close callback marks it gone and cancels the
//                 engine request; chat_t is still freed only after on_done
// libevent detaches an unanswered request from a failed connection
// (req->evcon = NULL); evhttp_send_reply / _end then only free it.

#include "server/qml_server.h"
#include "common/qml_env.h"
#include "common/qml_yaml.h"
#include "common/qml_json.h"
#include "model/tokenizer/qml_call_syntax.h"
#include "model/vision/qml_media_spec.h"
#include "security/qml_auth.h"
#include "rig/qml_knowledge.h"
#include "engine/train_expert/qml_train_expert.h"
#include "rig/qml_extract.h"
#include "server/qml_api.h"
#include "engine/sampling/qml_grammar.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "engine/tools/qml_tool_gate.h"
#include "engine/runtime/qml_cost.h"
#include "model/tokenizer/qml_chat_spec.h"
#include "engine/tools/qml_mcp.h"
#include "engine/attach/qml_attach.h"
#include "engine/vla/qml_vla.h"
#include "gen/qml_gen_image.h"
#include "gen/qml_gen_music.h"
#include "gen/qml_gen_video.h"
#include "model/gguf/qml_gguf_file.h"
#include "engine/shared/qml_shared_session.h"
#include "engine/collab/qml_collab.h"
#include "engine/interop/qml_interop.h"
#include "rig/qml_retrieval.h"
#include "qml/qml_telemetry.h"
#include "qml/qml_control.h"
#include "engine/bus/qml_topic.h"
#include "common/qml_common.h"
#include "common/qml_unicode.h"
#include "common/qml_han_simplified.inc"
#include "common/qml_script_other.inc"

#include <event2/buffer.h>
#include <event2/bufferevent.h>
#include <event2/event.h>
#include <event2/http.h>
#include <event2/keyvalq_struct.h>
#include <event2/thread.h>

#include <arpa/inet.h>
#include <netdb.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <dlfcn.h>
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>
#include <openssl/crypto.h>
#include <openssl/rand.h>

#ifdef QML_VIDEO_AV
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct qml_server;

namespace
{
#include "qml_openapi_doc.h"
#include "qml_docs_page.h"                                      // k_docs_html: server/qml_docs.html (/docs)

//------------------------------------------------------------
//Func : openapi_json
//the API document as JSON (/openapi.json), converted once on first use
//  in: none
// out: the JSON text, or "" when the built-in YAML could not be converted (logged once)
//------------------------------------------------------------
const std::string & openapi_json()
{
    static const std::string j = [] {
        std::string out, err;
        if (!qml_yaml_to_json(k_openapi_yaml, sizeof k_openapi_yaml - 1, &out, &err))
        {
            qml_log(QML_LOG_ERROR, "server", "openapi.json: the built-in document is not taken: %s", err.c_str());
            out.clear();
        }
        return out;
    }();
    return j;
}

struct io_t;

//------------------------------------------------------------
//Type : conn_wait_t — a connection's request without a response yet (conn_closed logs it when the connection closes)
//------------------------------------------------------------
struct conn_wait_t
{
    io_t *        io = nullptr;
    bufferevent * bev = nullptr;
    int64_t       t_us = 0;             // first byte of the request (steady clock us), 0 = no request
    size_t        n_in = 0;             // its bytes read
    bool          answered = false;     // the first byte of a response is written
    std::string   path;                 // set once the request is read completely (handle)
};

//------------------------------------------------------------
//Type : io_t — one event loop
//------------------------------------------------------------
struct io_t
{
    qml_server *        srv = nullptr;
    event_base *        base = nullptr;
    evhttp *            http = nullptr;
    std::thread         th;
    std::unordered_map<bufferevent *, conn_wait_t> waits;   // by connection, this loop's thread only; a freed connection's entry is
                                                            // reused with its address
};

//------------------------------------------------------------
//Type : cjob_t — one request waiting for a chat worker: a chat, or an import / a fork (minutes for a long conversation: every
//exchange is embedded)
//------------------------------------------------------------
enum cjob_kind_t : uint8_t
{
    CJOB_CHAT = 0,
    CJOB_IMPORT,
    CJOB_FORK
};

struct cjob_t
{
    cjob_kind_t      kind = CJOB_CHAT;
    std::string      key;               // CJOB_FORK: session id of the path
    io_t *           io = nullptr;
    evhttp_request * req = nullptr;
    qml_principal_t  who;
};

//------------------------------------------------------------
//Type : smsg_t — one message of a chat request (owning copy for the engine request)
//------------------------------------------------------------
struct att_part_t
{
    std::string file_id;        // {"type": "file", "file": {"file_id"}}: an attachment already stored
    std::string data, mime, name;   // image_url data: URL / file_data: bytes to store
};

struct smsg_t
{
    uint8_t                                          role = 0;
    std::vector<att_part_t>                          parts;     // attachments of the message (placeholders in text)
    std::string                                      text, name;
    std::string                                      call_id;   // tool result: tool_call_id
    std::vector<std::pair<std::string, std::string>> calls;   // tool calls: name, arguments (JSON text)
    std::string                                      reasoning; // assistant: reasoning_content sent back
};

//------------------------------------------------------------
//Type : chat_t — one /v1/chat/completions request
//------------------------------------------------------------
struct chat_t
{
    io_t *               io = nullptr;
    evhttp_request *     req = nullptr;
    evhttp_connection *  conn = nullptr;
    event *              ev = nullptr;         // woken by the engine thread
    event *              drain = nullptr;      // slow-client poll while paused
    std::mutex           mu;
    std::string          out;                  // queued SSE text (stream) / generated text (not stream)
    bool                 done = false;
    // early reply (qml_request_t.on_reply): the answer came before the engine's commit ended; the reply is sent then and
    // the chat is freed when on_done follows (engine_end)
    bool                 early = false;
    bool                 engine_end = false;
    bool                 sent = false;
    bool                 sid_given = false;    // the client named the session (its next request queues behind this one)
    qml_result_t         res;
    std::string          err;                  // the engine's error detail of a failed answer (read on the engine thread)
    bool                 stream = false;
    bool                 started = false;      // stream headers sent
    // usage in the OpenAI meaning, summed over the model's passes of the request (the rounds of a server tool loop): the
    // input the model saw (the session before each answer), the part of it that was computed, the output
    uint64_t             use_in = 0, use_new = 0, use_out = 0;
    int64_t              use_decode_us = 0;   // the passes' decode time, summed as use_out (qml.decode_ms)
    int64_t              use_prefill_us = 0;  // the passes' prompt time, summed as use_new (timings.prompt_ms)
    uint32_t             use_passes = 0;      // passes that made a token (each one's first token is prompt time)
    event *              wait_ev = nullptr;    // a streamed chat: the wait signal while nothing goes out (chat_wait)
    int64_t              t_out_us = 0;         // I/O thread: when the last chunk went out
    std::string          tool_now;             // under mu: the server tool running now ("" = none)
    std::atomic<bool>    gone { false };       // client disconnected
    std::atomic<bool>    aborted { false };    // POST QML_API_REQUESTS /{id}/abort: ends like a disconnect, the response is sent
    std::atomic<int64_t> t_tok_us { 0 };       // engine thread: when the last token of this round came, 0 = none yet (a round's
                                               // slot wait and prompt, and the server tools after it, are never a stall)
    std::atomic<bool>    stalled { false };    // stopped by --stall-ms (no token for stall_ms): finish_reason "error"
    qml_principal_t      owner {};             // who sent it (QML_API_REQUESTS)
    std::string          rid;                  // the client's X-Request-Id ("" = none)
    std::string          run_tag;              // X-QML-Run: the caller's run id (agents), kept in the request list
    std::string          client;               // qml.client of the request: "name/version"
    std::vector<std::string> client_ext;       // QML-only client extensions applied to this request (qml.client_ext)
    int                  auth = 0;             // qml_auth_mode_t the request was authenticated with
    uint64_t             req_id0 = 0;          // req_id of the first round (the response id)
    int64_t              t_start_us = 0;
    int64_t              t_recv_us = 0, t_done_us = 0;   // QML_REQ_TRACE: request read, engine done (steady clock us)
    uint64_t             req_id = 0;
    std::atomic<int64_t> unsent { 0 };         // queued + in the connection's output buffer
    std::atomic<bool>    paused { false };
    int64_t              created = 0;
    std::string          user_text, system_text;
    std::string          recall_query;         // "qml_recall_query": the memory question in place of the user's text (multi-agent runs)
    std::string          rig_match;            // the session's RIG policy match lines (qml_request_t rig_match)
    std::vector<smsg_t>  history;              // earlier user / assistant / tool messages
    std::vector<smsg_t>  turns;                // tool results after the last assistant message
    std::vector<std::string> images;           // --vision: the attachments of the messages' images ("\x1e" k "\x1f" in the texts)
    std::vector<const char *> image_ids;       //   as qml_request_t.images
    std::vector<std::string> round_images;     // --tool-images: the images of this tool round's results ("\x1e" k "\x1f" in them)
    std::vector<const char *> round_image_ids; //   as qml_request_t.images of the next round
    std::vector<qml_chat_msg_t> hist_msgs, turn_msgs;
    std::vector<std::vector<qml_tool_call_t>> call_arrays;
    std::string          tools;                // OpenAI tools array (JSON) of the request
    std::string          knowledge;            // reference-data collections of this turn ("tenant/coll_id" lines)
    std::string          shared_session_id, shared_kind;   // the shared session whose records go in front of this turn
    std::string          title_seed;           // the request's first user message (chat title when it has none)
    bool                 tools_on = false;     // the request has tools (rendered in a new session's prompt)
    bool                 tools_parse = false;  // answers are parsed for tool calls (tool_choice not "none")
    int                  tkind = 0;            // qml_template_kind_t of the model
    std::string          r_open, r_close;      // reasoning markers of the model (server r_open / r_close)
    std::string          raw_all;              // the whole answer text (tools on)
    std::string          call_buf;             // tools on, stream: content held back (call_push)
    std::string          call_sent;            // tools on, stream: content already sent before the parse at the end
    bool                 call_hold = false;    // tools on, stream: a call marker came, the rest waits for the parse
    bool                 grammar_all = false;  // the grammar reads the whole answer, its reasoning too (recipient_grammar): no trigger
    std::string          said;                 // server tool loop: the content the client has so far, all rounds
    std::string          said_before;          // and what it had when this round began
    bool                 msg_text = false;     // messages by recipient: this answer has content already
    bool                 msg_next = false;     // and a new message began after it
    std::string          hdr;                  // harmony: header text of the message being read
    std::vector<std::pair<std::string, std::string>> calls;   // parsed tool calls of the answer
    std::vector<std::string> call_ids;         // their ids (capability tokens when the tool gateway is on)
    // tool gateway (engine/tools/qml_tool_gate.h): the tenant's policy when it enforces one
    std::shared_ptr<const qml_tool_policy_t> gate;
    uint64_t             caller = 0;           // principal hash the call tokens are bound to
    std::string          role, agent;          // the principal, as the policy rules name it
    struct exposed_t
    {
        qml_tool_meta_t     meta;
        qml_json_t          params;            // the tool's parameters schema (kind NUL: none)
        qml_tool_decision_t decision = QML_TOOL_ALLOW;
        bool                server = false;    // a tool of an MCP server the server runs (qml_mcp)
        bool                builtin = false;   // a tool the server itself runs (qml__read_attachment)
        std::shared_ptr<qml_mcp_t> via;        // the MCP client of an admin connection's or the request's own tool (NULL: s->mcp)
    };
    std::map<std::string, exposed_t> exposed;  // tools the model was shown, by name
    std::string          gate_note;            // qml.tool_gate of the answer: refused / approval-needing calls
    std::vector<std::string> spent;            // result tokens checked by this request (given back if it is refused)
    // server tool loop: an answer whose calls all go to server tools is not returned; the server runs
    // the calls (MCP) and the session continues with their results (rounds <= tool_rounds)
    qml_request_t        q0 {};                // the request as submitted (follow-up rounds copy it)
    uint32_t             rounds = 0;
    std::vector<std::pair<std::string, std::string>> run_calls;   // calls of the round being run
    std::map<std::string, std::string> call_errors;   // "name\nargs" -> why: a server tool call whose arguments the gateway
                                                      // refused; the round gives the model the reason, not the tool
    std::vector<smsg_t>  run_results;
    std::vector<std::string> ran_calls;       // name + "\n" + arguments of the server calls run in this request: a repeat is
                                              // not run again but answered with a note (a model asking the same thing round
                                              // after round ended with an empty answer when the rounds were used up)
    std::vector<qml_chat_msg_t> run_msgs;
    std::string          runs_note;            // qml.tool_runs: {"name", "ms", "error"}
    std::string          outputs_note;         // qml.outputs: files server tools made for this answer {"id", "name", "mime", "bytes", "url"}
    std::string          chat_id;              // the app's chat (chat_id / X-QML-Chat-Id / X-OpenWebUI-Chat-Id): files tools make go there
    bool                 has_att = false;      // the messages carry attachments
    bool                 housekeeping = false; // a client's own request (Open WebUI title / follow-up / tag task):
                                               // no RIG in or out, no server tools
    // collaboration format of the shared session (engine/collab/qml_collab.h): every reply one JSON action, tool steps run here
    bool                 collab = false;
    // thinking off (chat_template_kwargs enable_thinking false; a collaboration format): the empty reasoning block
    // after the assistant header, grammar and reasoning split from the start
    bool                 no_think = false;
    int                  think = -1;           // enable_thinking given to the template: 0 / 1, -1 = its default
    uint8_t              effort = 0;           // reasoning_effort: 0 none, 1 low, 2 medium, 3 high
    qml_collab_format_t  cf;
    std::vector<qml_collab_tool_t> cf_tools;
    std::string          cf_key;               // the record member (the shared session's tag in lower case)
    bool                 cf_recorded = false;  // the agent had its record when the request came
    uint32_t             cf_repeats = 0;       // the same tool step again in a row
    std::string          cf_last;              // the last tool step (tool, args, data)
    // OpenAI n: the forked answers 1 .. n-1 (collected whole, sent at the end)
    struct extra_t
    {
        std::string  raw;
        qml_result_t res {};
        bool         done = false;
    };
    std::vector<extra_t> extra;
    std::vector<int32_t> hist;                 // /v1/completions: prompt token ids
    qml_identity_t       sess;                 // session (number allocated at submit for a new one)
    std::vector<std::string>  stops;           // "stop"
    std::vector<const char *> stop_ptrs;
    // reasoning split (llama.cpp reasoning_format auto): <think> / harmony channels to reasoning_content
    uint8_t              fam = 0;              // reasoning_fam_t of the model, 0 = no split
    int                  sstate = 0;           // split_state_t
    std::string          sbuf;                 // text held back (may start a marker)
    std::string          chan;                 // harmony channel name being read
    bool                 strip_lead = false;   // drop white space at the start of the content (after </think>)
    std::string          content_all, reasoning_all;   // not stream
    // logprobs
    bool                 logprobs = false;
    uint8_t              top_logprobs = 0;
    std::string          lp_pending;           // entries not sent yet (stream), comma separated
    std::string          lp_all;               // entries (not stream)
    bool                 include_usage = false;
    std::string          grammar, trigger;     // constrained decoding (response_format / json_schema / grammar)
    // /v1/completions (ephemeral raw prompt)
    bool                 completion = false;
    // /v1/qml/vla/actions: the action tokens drawn, the image rows given to the prompt, the dataset, the encoder's time
    bool                 vla = false;
    std::vector<int32_t> vla_tokens;
    std::vector<float>   vla_rows;
    std::string          vla_key;
    double               vla_ms = 0.0;
    bool                 vla_reason = false;   // the answer starts with reasoning (ECoT): the action is the last 7 tokens before EOS
    bool                 vla_oft = false;      // OpenVLA-OFT: the action chunk from the hidden rows of one bidirectional pass
    std::vector<float>   vla_hidden;           //   their last hidden state [chunk * action_dim][n_embd]
    uint32_t             vla_images = 0;       //   images given
    // /v1/completions with a router store's session (--router-store): its id and user, the qml session, the router log's
    // length before this turn (the turn's tokens are written back from there)
    std::string          router_sid, router_user;
    qml_identity_t       router_id{};
    qml_principal_t      router_who{};
    size_t               router_base = 0;
    bool                 router = false;
    std::string          echo;                 // prompt text returned before the answer ("echo": true)
    std::string          lp_tokens, lp_token_lps, lp_tops, lp_offsets;   // legacy logprobs arrays (comma separated)
    size_t               lp_text_off = 0;
};

//------------------------------------------------------------
//Type : reasoning_fam_t — how a model marks its reasoning
//------------------------------------------------------------
enum reasoning_fam_t { FAM_NONE = 0, FAM_THINK = 1, FAM_HARMONY = 2, FAM_CHANNEL = 3 };   // FAM_CHANNEL: Gemma 4 "<|channel>thought"

//------------------------------------------------------------
//Type : split_state_t — where the answer text is (reasoning split)
//------------------------------------------------------------
enum split_state_t
{
    SS_CONTENT = 0,   // content
    SS_THINK   = 1,   // inside <think> ... </think>
    SS_HEADER  = 2,   // harmony: after <|start|>, role text up to <|channel|> / <|message|>
    SS_CHANNEL = 3,   // harmony: channel name up to <|message|>
    SS_REASON  = 4,   // harmony: analysis / commentary message
    SS_FINAL   = 5,   // harmony: final message
    SS_BETWEEN = 6,   // harmony: after a message end, before the next header
};

//------------------------------------------------------------
//Type : events_t — one /v1/qml/events server-sent event stream
//------------------------------------------------------------
struct events_t
{
    io_t *             io = nullptr;
    evhttp_request *   req = nullptr;
    evhttp_connection * conn = nullptr;
    event *            timer = nullptr;
    qml_principal_t    who;
    uint64_t           after = 0;
    int                idle_ticks = 0;
    std::string        ss;            // a shared session's records (QML_API_SHARED /{id}/events) instead of telemetry
    bool               ended = false; // the shared session stream told the client it is over (no more ticks)
    bool               logs = false;  // the recent log (QML_API_LOGS) instead of telemetry
    int                log_level = 1; // QML_API_LOGS: lowest level sent
    std::string        log_module;    // QML_API_LOGS: one module ("" = all)
};

//------------------------------------------------------------
//Type : asst_t — one call of a G1 shared session's assistant (QML_API_SHARED /{id}/assistant)
//the engine thread fills text / res and wakes the I/O thread (ev), which posts the answer to the shared session and replies
//------------------------------------------------------------
struct asst_t
{
    io_t *                         io = nullptr;
    evhttp_request *               req = nullptr;
    evhttp_connection *            conn = nullptr;
    event *                        ev = nullptr;
    std::mutex                     mu;
    std::string                    text;          // the answer
    qml_result_t                   res {};
    bool                           gone = false;  // the client left (I/O thread)
    uint64_t                       req_id = 0;
    std::string                    tenant, ss, session;   // session: "" = the shared session's first call (new session)
    std::vector<qml_ss_record_t> recs;          // the messages this call put into the assistant session
    std::string                    system_text, user_text;
};
//------------------------------------------------------------
//Type : vjob_t — one job of POST /v1/videos (qml_server_video.inc); status and the file under qml_server.vj_mu
//------------------------------------------------------------
struct vjob_t
{
    std::string           id;                  // "video_" + 32 hex digits
    std::string           tenant, user;        // who made it (only they, their tenant's administrators, services and root see it)
    video_req_t           r;                   // filled (video_fill)
    std::atomic<uint32_t> progress { 0 };      // percent
    std::string           status = "queued";   // queued, in_progress, completed, failed
    int64_t               created_at = 0, completed_at = 0;   // unix seconds
    std::string           err;                 // failed: why
    std::string           mp4;                 // completed: the file
    std::atomic<bool>     stop { false };      // DELETE of the job in work: the worker ends it at the next step and frees it
};

//------------------------------------------------------------
//Type : mjob_t — one job of POST /v1/audio/music (qml_server_music.inc); status and the file under qml_server.mj_mu
//------------------------------------------------------------
struct mjob_t
{
    std::string           id;                  // "music_" + 32 hex digits
    std::string           tenant, user;
    music_req_t           r;
    std::atomic<uint32_t> progress { 0 };
    std::string           status = "queued";   // queued, in_progress, completed, failed
    int64_t               created_at = 0, completed_at = 0;
    std::string           err, wav;
    std::atomic<bool>     stop { false };      // DELETE of the job in work
};

//------------------------------------------------------------
//Type : ijob_t — one request of POST /v1/images/generations waiting for the image worker (qml_server_image.inc)
//------------------------------------------------------------
struct ijob_t
{
    io_t *           io = nullptr;
    evhttp_request * req = nullptr;
    image_req_t      r;
    uint32_t         n = 1;                    // pictures
};
} // namespace

//------------------------------------------------------------
//Type : qml_server — server state
//------------------------------------------------------------
//------------------------------------------------------------
//Type : mcp_conn_t — a remote MCP server in OpenAI's form (qml_server_mcp.inc): an admin connection or a request's own
//------------------------------------------------------------
struct mcp_conn_t
{
    std::string label, url, description;            // server_label, server_url, server_description
    std::vector<std::string> allowed;               // allowed_tools (empty = every tool)
    qml_json_t  approval;                           // require_approval as given (NUL = its default)
    std::vector<std::pair<std::string, std::string>> headers;
    std::string auth;                               // authorization in clear, only while it is read (sealed, or the request's)
    bool        auth_given = false;                 // the object named authorization (PATCH: changed)
    std::string sealed;                             // admin connection: the key sealed by the store's KEK ("" = none)
    bool        access_all = true;                  // access "tenant", else the user ids of access
    std::vector<std::string> access;
};

//------------------------------------------------------------
//Type : mcp_tenant_t — a tenant's admin MCP connections (document "mcp") and their MCP client
//------------------------------------------------------------
struct mcp_tenant_t
{
    int64_t                    read_s = 0;          // when the document was read
    std::string                text;                // the document as read ("" = none)
    std::vector<mcp_conn_t>    conns;
    std::shared_ptr<qml_mcp_t> client;              // NULL without connections
};

//------------------------------------------------------------
//Type : approval_t — one server tool call waiting for a person (QML_API_APPROVALS)
//------------------------------------------------------------
struct approval_t
{
    std::string     id;                  // "apr_" + 16 hex digits
    std::string     call_id;             // the call's id in the answer (capability token when the gateway issues one)
    std::string     name, args;          // exposed tool name, arguments (JSON text)
    std::string     session_id;          // the session's id as the client names it
    uint64_t        session = 0;         // owner hash of the session
    qml_principal_t owner {};            // who sent the request whose answer made the call
    qml_tool_meta_t meta;
    std::shared_ptr<qml_mcp_t> via;      // the MCP client of an admin connection's or a request's own tool (NULL: --mcp-config)
    bool            approver_user = false;   // policy "approver": "user"
    int             state = 0;           // 0 pending, 1 approved (running or done), 2 rejected, 3 expired
    bool            ran = false;         // approved: the tool finished (content, is_error, ms)
    int64_t         created_at = 0, expires_at = 0, decided_at = 0;
    std::string     decided_by, note;    // decided_by "policy": allowed calls of the same answer, run at once
    std::string     content;             // the tool result (approved and ran), or the text the model gets (rejected, expired)
    bool            is_error = false;
    double          ms = 0;
};

struct qml_server
{
    qml_engine_t *       e = nullptr;
    qml_server_params_t  p;
    qml_auth *           auth = nullptr;       // identity verification (security/qml_auth.h), freed with the server
    std::mutex           video_mu;             // media, video_frames
    // --price-file: prices of the cost API per million input / output tokens and per GPU hour (priced: the file was given)
    bool                 priced = false;
    double               in_per_mtok = 0.0, out_per_mtok = 0.0, gpu_per_hour = 0.0;
    bool                 media_read = false;   // media is read (has_video_input)
    qml_media_spec_t     media;                // what the model takes besides text: the media spec of the vision file's projector
    std::unordered_map<std::string, std::string> video_frames;   // a decoded video's attachment -> its frames' attachment
                                               // (decode_video)
    qml_auth *           auth_by[3] = { nullptr, nullptr, nullptr };   // auth_modes: one verifier per mode (qml_auth_mode_t)
    std::mutex           rig_mu;               // sessions' RIG policies read so far (rig_policy_get): identity hash ->
    std::unordered_map<uint64_t, std::pair<uint8_t, std::string>> rig_pol;   //   mode, match lines

    ~qml_server()
    {
        {
            std::lock_guard<std::mutex> g(vj_mu);
            vj_stop = true;
            vj_cv.notify_all();
        }
        if (vj_th.joinable())
            vj_th.join();
        {
            std::lock_guard<std::mutex> g(ij_mu);
            ij_stop = true;
            ij_cv.notify_all();
        }
        if (ij_th.joinable())
            ij_th.join();
        image_close(image);
        {
            std::lock_guard<std::mutex> g(mj_mu);
            mj_stop = true;
            mj_cv.notify_all();
        }
        if (mj_th.joinable())
            mj_th.join();
        for (auto & kv : mjobs)
            delete kv.second;
        music_close(music);
        for (auto & kv : vjobs)
            delete kv.second;
        video_close(video);
        {
            std::lock_guard<std::mutex> g(ix_mu);
            ix_stop = true;
            ix_cv.notify_all();
        }
        if (ix_th.joinable())
            ix_th.join();
        {
            std::lock_guard<std::mutex> g(tw_mu);
            tw_stop = true;
            tw_cv.notify_all();
        }
        for (std::thread & t : tool_workers)
            t.join();
        {
            // chat workers still running: a server whose creation failed after they started (a key file that cannot be
            // read). Without this they waited on cw_cv while it was destroyed, and the failed start never returned
            // (qml_serve with a bad --api-key-file stopped answering instead of ending).
            // qml_server_destroy has joined and cleared them already
            std::lock_guard<std::mutex> g(cw_mu);
            cw_stop = true;
            cw_cv.notify_all();
        }
        for (std::thread & t : chat_workers)
            if (t.joinable())
                t.join();
        qml_mcp_close(mcp);
        for (qml_auth * a : auth_by)
            if (a != auth)
                qml_auth_destroy(a);
        qml_auth_destroy(auth);
        qml_vla_destroy(vla);
        qml_train_expert_close(te);
    }
    qml_vla_t *          vla = nullptr;        // the model's vision part and action head when it is a VLA model
    qml_train_expert_t * te = nullptr;         // work records for training data (qml_serve --train-expert-dir)
    // a video model folder (qml_server_params_t.video_dir): OpenAI's Videos API (qml_server_video.inc); e is NULL then
    video_model *        video = nullptr;
    std::mutex           vj_mu;                // vjobs, vj_order, vj_queue, the jobs' status and files
    std::condition_variable vj_cv;
    std::map<std::string, vjob_t *> vjobs;     // by id
    std::vector<std::string> vj_order;         // ids, oldest first (the list)
    std::deque<std::string> vj_queue;          // ids waiting for the worker
    std::thread          vj_th;                // the worker (video_worker): one video at a time
    bool                 vj_stop = false;
    // an image model folder beside it (qml_server_params_t.image_dir): OpenAI's Images API (qml_server_image.inc)
    image_model *        image = nullptr;      // opened at the first request (image_worker, under gpu_mu)
    std::mutex           gpu_mu;               // one of the video worker and the image worker computes at a time
    std::mutex           ij_mu;                // ij_queue
    std::condition_variable ij_cv;
    std::deque<ijob_t *> ij_queue;             // requests waiting for the image worker
    std::thread          ij_th;
    bool                 ij_stop = false;
    // a music model folder beside it (qml_server_params_t.music_dir): the music API (qml_server_music.inc)
    music_model *        music = nullptr;      // opened at the first job (music_worker, under gpu_mu)
    std::mutex           mj_mu;                // mjobs, mj_order, mj_queue, the jobs' status and files
    std::condition_variable mj_cv;
    std::map<std::string, mjob_t *> mjobs;
    std::vector<std::string> mj_order;
    std::deque<std::string> mj_queue;
    std::thread          mj_th;
    bool                 mj_stop = false;
    // the monitor of GET /v1/qml/monitor (qml_server_monitor.inc): its samples, its thread
    void *               mon = nullptr;        // mon_t (qml_server_monitor.inc)
    std::mutex           mon_mu;               // mon_stop
    std::condition_variable mon_cv;
    std::thread          mon_th;
    bool                 mon_stop = false;
    int                  fd = -1;
    uint16_t             port = 0;
    std::vector<io_t *>  io;
    std::mutex           mu;                   // live sets
    std::condition_variable cv;
    std::mutex           apr_mu;               // approvals, apr_by_call
    std::map<std::string, approval_t> approvals;        // server tool calls waiting for a person, by id
    std::map<std::string, std::string> apr_by_call;     // call id -> approval id
    std::unordered_set<chat_t *> chats;
    std::unordered_map<evhttp_connection *, chat_t *> by_conn;
    std::unordered_map<evhttp_connection *, events_t *> ev_by_conn;
    std::unordered_map<evhttp_connection *, asst_t *>   asst_by_conn;   // shared session assistant calls waiting for the engine
    std::unordered_set<asst_t *>                        assts;
    std::atomic<bool>    stopping { false };
    uint8_t              fam = 0;              // reasoning_fam_t of the model (from its chat template)
    int                  tkind = 0;            // qml_template_kind_t whose parser reads answers (chat spec "answer")
    std::string          call_open = "<tool_call>", call_close = "</tool_call>";   // the ChatML parser's call tags (chat spec
                                                                                  // answer qwen_tag; ergo_ctrl "<ctrl3>" "<ctrl4>")
    bool                 tools_ok = false;     // the chat format has a tool format the server writes and reads
    std::string          r_open = "<think>", r_close = "</think>";   // reasoning markers (chat spec reasoning rule)
    std::string          forced;               // grammar of a forced call (chat spec "forced_call")
    const qml_call_syntax_t * syntax = nullptr; // tool call syntax found from the model's template (qml_engine_call_syntax)
    bool                 gen_think = false;    // the generation prompt opens <think>: answers start in the reasoning
    // sampling of a request that names none: the model's recommended values (GGUF general.sampling.*, as llama.cpp; vLLM
    // reads generation_config.json), OpenAI's defaults where the model has none
    float                def_temp = 1.0f, def_top_p = 1.0f, def_min_p = 0.0f;
    int32_t              def_top_k = 0;
    uint32_t             n_emb = 0;            // /v1/embeddings in flight (under mu)
    std::unordered_map<std::string, uint32_t> emb_by_tenant;   // in flight per tenant, waiting ones too (under mu)
    std::unordered_map<std::string, uint32_t> emb_run_by_tenant; // computing per tenant (under mu)
    // tool policies by tenant (store tenant_doc "tools"), read again after k_policy_ttl_s or a PUT here
    std::mutex           tp_mu;
    std::unordered_map<std::string, std::pair<int64_t, std::shared_ptr<const qml_tool_policy_t>>> tool_policies;
    // one local user (key authentication alone, no key, bound to loopback, identity headers not trusted: whoever reaches the
    // port is the host's user): a tenant without a stored tool policy gets every tool server of --mcp-config (local_policy,
    // under tp_mu; for requests that bring no tools of their own)
    bool                 tools_local = false;
    std::shared_ptr<const qml_tool_policy_t> local_policy;
    // reference index of attachments (RAG): files queued for their text, chunks and vectors
    std::mutex           ix_mu;
    std::condition_variable ix_cv;
    std::deque<std::pair<qml_principal_t, std::string>> ix_q;
    bool                 ix_stop = false;
    std::thread          ix_th;
    // tool servers (MCP, --mcp-config) and the workers that run their calls for the tool loop
    qml_mcp_t *          mcp = nullptr;
    std::vector<std::string> mcp_names;        // the server names of --mcp-config (an admin connection may not take one)
    // admin MCP connections by tenant (store tenant_doc "mcp", qml_server_mcp.inc), read again after k_policy_ttl_s
    std::mutex           mc_mu;
    std::unordered_map<std::string, std::shared_ptr<const mcp_tenant_t>> mcp_tenants;
    std::vector<std::thread> tool_workers;
    std::mutex           tw_mu;
    std::condition_variable tw_cv;
    std::deque<chat_t *> tw_queue;
    bool                 tw_stop = false;
    // chat requests, imports and forks wait here for a worker (chat_work)
    std::vector<std::thread> chat_workers;
    std::mutex           cw_mu;
    std::condition_variable cw_cv;
    std::deque<cjob_t *> cw_queue;
    size_t               cw_long = 0;          // imports and forks in work, under cw_mu
    size_t               cw_long_max = 1;      // at most so many at a time: the other workers stay free for chats
    bool                 cw_stop = false;
};

namespace
{
//------------------------------------------------------------
//Func : now_s
// out: unix seconds
//------------------------------------------------------------
int64_t now_s()
{
    return time(nullptr);
}

//------------------------------------------------------------
//Func : http_code
//  in: st — status
// out: HTTP status code for an error
//------------------------------------------------------------
int http_code(qml_status_t st)
{
    switch (QML_STATUS_CODE(st))
    {
    case QML_E_INVALID_ARG: return 400;
    case QML_E_TOO_LARGE: return 400;                      // as llama.cpp / vLLM: the request does not fit the context
    case QML_E_DENIED: return 403;
    case QML_E_NOT_FOUND: return 404;
    case QML_E_QUOTA: return 429;
    case QML_E_STATE: return 503;
    case QML_E_BUSY: return 409;
    case QML_E_MISMATCH: return 409;                       // stored state of another tokenizer or model
    default: return 500;
    }
}

//------------------------------------------------------------
//Func : reason
//  in: code — HTTP status
// out: reason phrase
//------------------------------------------------------------
const char * reason(int code)
{
    switch (code)
    {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 409: return "Conflict";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 429: return "Too Many Requests";
    case 499: return "Client Closed Request";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
    }
}

thread_local io_t * t_io = nullptr;         // on a chat worker: the loop of the request it handles (nullptr on a loop's thread)

//------------------------------------------------------------
//Func : io_run
//runs a call on a loop's thread and waits for it (libevent replies and connection calls belong to that thread)
//  in: io — loop (running); fn — call
// out: none
//------------------------------------------------------------
void io_run(io_t * io, const std::function<void()> & fn)
{
    struct call_t
    {
        const std::function<void()> * fn;
        std::mutex                    mu;
        std::condition_variable       cv;
        bool                          done = false;
    } k;
    k.fn = &fn;
    event_base_once(io->base, -1, EV_TIMEOUT,
                    [](evutil_socket_t, short, void * arg) {
                        call_t * call_k = QML_PTR_CAST(call_t *, arg);
                        (*call_k->fn)();
                        std::lock_guard<std::mutex> g(call_k->mu);
                        call_k->done = true;
                        call_k->cv.notify_one();
                    },
                    &k, nullptr);
    std::unique_lock<std::mutex> g(k.mu);
    k.cv.wait(g, [&] { return k.done; });
}

//------------------------------------------------------------
//Func : send_json
//  in: req — request; code — HTTP status; body — JSON text
// out: none (from a chat worker the reply is sent on the request's loop)
//------------------------------------------------------------
void send_json(evhttp_request * req, int code, const std::string & body)
{
    evkeyvalq * h = evhttp_request_get_output_headers(req);
    evhttp_add_header(h, "Content-Type", code == 200 ? "application/json" : "application/json; charset=utf-8");
    evbuffer * b = evbuffer_new();
    evbuffer_add(b, body.data(), body.size());
    const auto send = [&] { evhttp_send_reply(req, code, reason(code), b); };
    if (t_io)
        io_run(t_io, send);
    else
        send();
    evbuffer_free(b);
}

//------------------------------------------------------------
//Func : send_text
//200 with a fixed body (the API document and its page)
//  in: req — request; ctype — Content-Type; body — bytes
// out: none
//------------------------------------------------------------
void send_text(evhttp_request * req, const char * ctype, const std::string & body)
{
    evhttp_add_header(evhttp_request_get_output_headers(req), "Content-Type", ctype);
    evbuffer * b = evbuffer_new();
    evbuffer_add(b, body.data(), body.size());
    evhttp_send_reply(req, 200, "OK", b);
    evbuffer_free(b);
}

//------------------------------------------------------------
//Func : send_error
//OpenAI-style error object
//  in: req — request; code — HTTP status; msg — message; type — error type
// out: none
//------------------------------------------------------------
void send_error(evhttp_request * req, int code, const std::string & msg, const char * type)
{
    std::string b = "{\"error\":{\"message\":";
    qml_json_escape(b, msg.data(), msg.size());
    b += ",\"type\":\"";
    b += type;
    b += "\",\"code\":" + std::to_string(code) + "}}";
    if (code == 429)
        evhttp_add_header(evhttp_request_get_output_headers(req), "Retry-After", "1");   // admission retries soon
    send_json(req, code, b);
}

//------------------------------------------------------------
//Func : cors_allowed
//  in: list — qml_server_params_t.cors_origin ("" off, "*" any, else comma-separated origins); origin
// out: true when a browser of that origin may call the API
//------------------------------------------------------------
bool cors_allowed(const char * list, const std::string & origin)
{
    if (!list || !*list || origin.empty())
        return false;
    if (!strcmp(list, "*"))
        return true;
    const std::string l = list;
    size_t a = 0;
    while (a <= l.size())
    {
        size_t b = l.find(',', a);
        if (b == std::string::npos)
            b = l.size();
        std::string x = l.substr(a, b - a);
        while (!x.empty() && x.front() == ' ')
            x.erase(0, 1);
        while (!x.empty() && (x.back() == ' ' || x.back() == '/'))
            x.pop_back();
        if (x == origin)
            return true;
        a = b + 1;
    }
    return false;
}

//------------------------------------------------------------
//Func : send_status
//  in: req — request; st — engine / store status; detail — the error detail, NULL = this thread's last one (a status of
//      the engine's thread brings its own: this thread's belongs to something else)
// out: none
//------------------------------------------------------------
void send_status(evhttp_request * req, qml_status_t st, const char * detail = nullptr)
{
    const char * d = detail ? detail : qml_last_error_detail();
    // an encrypted session on an engine started without a KEK: a refusal, as the admin API's 409 (not a server error)
    const bool no_kek = QML_STATUS_CODE(st) == QML_E_UNSUPPORTED && d && strstr(d, "the engine has no KEK");
    const int code = no_kek ? 409 : http_code(st);
    std::string msg = qml_status_str(st);
    if (QML_STATUS_CODE(st) == QML_E_TOO_LARGE)
        msg += ": the last message alone does not fit the context window (earlier turns go to the archive; this one is too long)";
    else if (QML_STATUS_CODE(st) == QML_E_MISMATCH)
        msg += ": the session was written under another tokenizer; its token log is not read under this model's vocabulary";
    else if (d && *d)
        msg += std::string(": ") + d;
    send_error(req, code, msg, QML_STATUS_CODE(st) == QML_E_TOO_LARGE ? "context_length_exceeded"
                               : code == 429                            ? "rate_limit_exceeded"
                               : code == 403                            ? "permission_denied"
                               : no_kek                                 ? "conflict"
                               : code < 500                             ? "invalid_request_error"
                                                                        : "server_error");
}

//------------------------------------------------------------
//Func : send_result_error
//the error of a request that ended before its reply started: the grammar time budget by name, else as send_status
//  in: req — request; res — result (status != QML_OK); detail — the engine's error detail
// out: none
//------------------------------------------------------------
void send_result_error(evhttp_request * req, const qml_result_t & res, const std::string & detail)
{
    if (res.finish == QML_FINISH_GRAMMAR_TIME)
        return send_error(req, 400, "grammar: the request's grammar processing time ran out (tenant policy grammar_ms, qml_serve --grammar-ms)",
                          "invalid_request_error");
    send_status(req, res.status, detail.c_str());
}

//------------------------------------------------------------
//Func : header
//  in: req — request; name — header
// out: value or ""
//------------------------------------------------------------
std::string header(evhttp_request * req, const char * name)
{
    const char * v = evhttp_find_header(evhttp_request_get_input_headers(req), name);
    return v ? v : "";
}

//------------------------------------------------------------
//Func : principal_of
//verifies who is calling (security/qml_auth.h: API key, JWT or signed gateway headers) and builds
//the principal
//  in: s — server; req — request; who (out) — principal; why (out) — reason when refused
// out: 0 on success, else the HTTP status to answer (401 / 403 / 400)
//------------------------------------------------------------
//------------------------------------------------------------
//Func : auth_used
//the authentication mode a request goes through: with several modes on, the request's form decides:
//X-QML-Signature = gateway, a JWT-shaped bearer (two dots, base64url, a JSON header "eyJ...") = jwt, any other = key
//  in: s — server; req — request
// out: qml_auth_mode_t
//------------------------------------------------------------
int auth_used(const qml_server * s, evhttp_request * req)
{
    if (!s->p.auth_modes)
        return s->p.auth_mode;
    if (!header(req, "X-QML-Signature").empty())
        return QML_AUTH_GATEWAY;
    const std::string a = header(req, "Authorization");
    if (a.compare(0, 7, "Bearer ") == 0)
    {
        const std::string t = a.substr(7);
        size_t dots = 0;
        bool b64 = t.compare(0, 3, "eyJ") == 0;
        for (char c : t)
        {
            dots += c == '.';
            b64 = b64 && (isalnum(QML_CAST(unsigned char, c)) || c == '-' || c == '_' || c == '.');
        }
        if (b64 && dots == 2)
            return QML_AUTH_JWT;
    }
    return QML_AUTH_KEY;
}

//------------------------------------------------------------
//Func : auth_name
//  in: m — qml_auth_mode_t
// out: "key" / "jwt" / "gateway"
//------------------------------------------------------------
const char * auth_name(int m)
{
    return m == QML_AUTH_JWT ? "jwt" : m == QML_AUTH_GATEWAY ? "gateway" : "key";
}

int principal_of(qml_server * s, evhttp_request * req, qml_principal_t * who, std::string * why)
{
    const evhttp_cmd_type cmd = evhttp_request_get_command(req);
    const char * method = cmd == EVHTTP_REQ_GET ? "GET" : cmd == EVHTTP_REQ_POST ? "POST" : cmd == EVHTTP_REQ_DELETE ? "DELETE"
                        : cmd == EVHTTP_REQ_PUT ? "PUT" : cmd == EVHTTP_REQ_PATCH ? "PATCH" : "OTHER";
    const char * uri = evhttp_request_get_uri(req);
    const qml_auth * a = s->auth;
    if (s->p.auth_modes)
    {
        // several modes: the request's form picks one; its failure is final (no weaker mode is tried)
        const int m = auth_used(s, req);
        a = s->auth_by[m];
        if (!a)
        {
            *why = std::string("authentication mode ") + auth_name(m) + " is not enabled on this server";
            return 401;
        }
    }
    return qml_auth_check(a, method, uri ? uri : "", [&](const char * name) { return header(req, name); }, QML_CAST(uint64_t, now_s()),
                          who, why);
}

//------------------------------------------------------------
//Func : session_key
//identity from a path / header value: a full key ("tenant::user[::agent]::session")
//or a session number of the principal
//  in: s — server; who — principal; key — text; id (out) — identity
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t session_key(qml_server * s, const qml_principal_t * who, const std::string & key, qml_identity_t * id)
{
    if (key.find("::") != std::string::npos)
        return qml_identity_parse(id, key.c_str(), s->p.default_tenant);
    return qml_identity_set(id, who->tenant_id, who->user_id, who->agent_id, key.c_str());
}

//------------------------------------------------------------
//Func : finish_reason
//  in: f — qml_finish_t
// out: OpenAI finish_reason
//------------------------------------------------------------
const char * finish_reason(uint8_t f)
{
    switch (f)
    {
    case QML_FINISH_EOG:
    case QML_FINISH_STOP: return "stop";
    case QML_FINISH_LENGTH:
    case QML_FINISH_CONTEXT: return "length";
    case QML_FINISH_CANCELLED: return "cancelled";
    default: return "error";
    }
}

//------------------------------------------------------------
//Func : qml_ext
//"qml" extension object of a response
//  in: r — result; gate_note, runs — tool gateway decisions and server tool runs (JSON members, "" = none)
//  in: cext — QML-only client extensions applied to the request (NULL = none); outputs — files server tools made (JSON
//      objects, "" = none)
// out: JSON text
//------------------------------------------------------------
std::string qml_ext(const qml_result_t & r, const std::string & gate_note = std::string(), const std::string & runs = std::string(),
                    const std::vector<std::string> * cext = nullptr, const std::string & outputs = std::string())
{
    char key[QML_SESSION_ID_MAX + 300];
    qml_identity_format(&r.id, key, sizeof key);
    std::string b = "{\"session_id\":";
    qml_json_escape(b, r.id.session_id, strlen(r.id.session_id));
    b += ",\"session_key\":";
    qml_json_escape(b, key, strlen(key));
    char t[512];
    snprintf(t, sizeof t,
             ",\"context_tokens\":%u,\"restored_tokens\":%u,\"prefill_tokens\":%u,\"archived_tokens\":%u,\"realigned_tokens\":%u,\"injected_tokens\":%u,"
             "\"knowledge_records\":%u,\"shared_records\":%u,\"resident\":%s,\"restore_path\":%d,\"queue_ms\":%.3f,\"restore_ms\":%.3f,\"ttft_ms\":%.3f,"
             "\"decode_ms\":%.3f,\"recall_turns\":%u}",
             r.n_context, r.n_restored, r.n_prefill, r.n_archived, r.n_realigned, r.n_injected, r.n_knowledge, r.n_shared, r.resident ? "true" : "false",
             r.restore_path == 0xFF ? -1 : r.restore_path, QML_CAST(double, r.t_queue_us) / 1000.0, QML_CAST(double, r.t_restore_us) / 1000.0, QML_CAST(double, r.t_ttft_us) / 1000.0,
             QML_CAST(double, r.t_decode_us) / 1000.0, r.n_recall_turns);
    b += t;
    b.pop_back();
    b += ",\"client_ext\":[";
    for (size_t k = 0; cext && k < cext->size(); k++)
    {
        if (k)
            b += ",";
        qml_json_escape(b, (*cext)[k].data(), (*cext)[k].size());
    }
    b += "]}";
    if (!gate_note.empty())
    {
        b.pop_back();                                        // the tool gateway's decisions on this answer's calls
        b += ",\"tool_gate\":[" + gate_note + "]}";
    }
    if (!runs.empty())
    {
        b.pop_back();                                        // server tool calls run for this answer
        b += ",\"tool_runs\":[" + runs + "]}";
    }
    if (!outputs.empty())
    {
        b.pop_back();                                        // files the server tools made, in the chat's attachments
        b += ",\"outputs\":[" + outputs + "]}";
    }
    return b;
}

//------------------------------------------------------------
//Func : usage
//  in: r — result (c: usage(c, r) below, the chat's sums in the OpenAI meaning)
// out: OpenAI usage object
//------------------------------------------------------------
std::string usage(const qml_result_t & r)
{
    char t[256];
    int n = snprintf(t, sizeof t, "{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u", r.n_prompt, r.n_generated,
                     r.n_prompt + r.n_generated);
    if (r.n_draft && n > 0 && QML_CAST(size_t, n) < sizeof t)   // MTP: proposals checked and kept
        n += snprintf(t + n, sizeof t - QML_CAST(size_t, n), ",\"completion_tokens_details\":{\"draft_tokens\":%u,\"accepted_tokens\":%u}", r.n_draft,
                      r.n_accepted);
    if (n > 0 && QML_CAST(size_t, n) < sizeof t - 1)
        t[n] = '}', t[n + 1] = 0;
    return t;
}

struct chat_t;
std::string usage(const chat_t * c, const qml_result_t & r);

// calls the parser could not read (Gemma 4 call syntax): for the named tools they come back as calls with their text as
// arguments, so the tool round gives the model the reason instead of the call text going out as the answer
struct bad_calls_t
{
    std::set<std::string>              names;   // tools whose unreadable calls come back (the request's server tools)
    std::map<std::string, std::string> why;     // (out) "name\nargs" -> reason
};

void parse_answer(int kind, const std::string & raw, bool tools, std::string & content, std::string & reasoning,
                  std::vector<std::pair<std::string, std::string>> & calls, const std::string & defs = std::string(),
                  const std::string & r_open = "<think>", const std::string & r_close = "</think>",
                  const qml_call_syntax_t * syn = nullptr, bad_calls_t * bad = nullptr,
                  const std::string & call_open = "<tool_call>", const std::string & call_close = "</tool_call>");
bool think_starts_open(const chat_t * c);
bool thinks_to_end(const chat_t * c, const std::string & raw);
std::string calls_json(const chat_t * c, const std::vector<std::pair<std::string, std::string>> & calls,
                       const std::vector<std::string> & ids, bool stream);
void gate_calls(chat_t * c, uint64_t session, uint32_t choice, std::vector<std::pair<std::string, std::string>> & calls,
                std::vector<std::string> & ids, std::string & note);
bool gate_static_ok(const chat_t * c, const std::string & name, const std::string & args, std::string * why,
                    std::string * fixed = nullptr);
void unspend(qml_server * s, chat_t * c);
void ss_status(evhttp_request * req, qml_status_t st);
bool round_of(chat_t * c, const qml_result_t * res);
bool apr_round(chat_t * c, const qml_result_t * res);
int apr_fill(qml_server * s, const qml_principal_t & who, uint64_t session, bool sid_given, smsg_t & m, std::string * why);
void extra_parts(const chat_t * c, const chat_t::extra_t & x, std::string & content, std::string & reasoning,
                 std::vector<std::pair<std::string, std::string>> & calls);

//------------------------------------------------------------
//Func : usage
//the usage of a chat in the OpenAI meaning: prompt_tokens = the input the model saw (the whole conversation with its
//system part, tool definitions and image rows, every pass of a server tool loop counted), prompt_tokens_details
//.cached_tokens = the part of it the engine did not compute again (the session's KV, a shared prefix), completion_tokens
//= every generated token (the calls of the tool rounds and the forked answers too). prompt_tokens - cached_tokens is
//what the engine computed for the input (qml.prefill_tokens of the last pass)
//  in: c — chat (its sums; none yet: the result alone); r — the result (n_generated with the forked answers added)
// out: OpenAI usage object
//------------------------------------------------------------
std::string usage(const chat_t * c, const qml_result_t & r)
{
    if (!c->use_in)
        return usage(r);
    const uint64_t out = c->use_out + (r.n_generated > c->res.n_generated ? r.n_generated - c->res.n_generated : 0);
    const uint64_t cached = c->use_in > c->use_new ? c->use_in - c->use_new : 0;
    char t[384];
    int n = snprintf(t, sizeof t, "{\"prompt_tokens\":%llu,\"completion_tokens\":%llu,\"total_tokens\":%llu,\"prompt_tokens_details\":{\"cached_tokens\":%llu}",
                     QML_CAST(unsigned long long, c->use_in), QML_CAST(unsigned long long, out), QML_CAST(unsigned long long, c->use_in + out), QML_CAST(unsigned long long, cached));
    if (r.n_draft && n > 0 && QML_CAST(size_t, n) < sizeof t)   // MTP: proposals checked and kept (this result's)
        n += snprintf(t + n, sizeof t - QML_CAST(size_t, n), ",\"completion_tokens_details\":{\"draft_tokens\":%u,\"accepted_tokens\":%u}", r.n_draft,
                      r.n_accepted);
    if (n > 0 && QML_CAST(size_t, n) < sizeof t - 1)
        t[n] = '}', t[n + 1] = 0;
    return t;
}

//------------------------------------------------------------
//Func : timings
//the speed object beside the usage, with llama.cpp's names, which benchmark clients read: the prompt tokens computed and
//their time (from the start of the prompt pass to the first token; waiting, restore and memory search are not in it), the
//tokens after the first and their time, the proposals of --mtp-tokens / --draft-model. Summed over the model's passes
//  in: c — chat (its sums); r — the result
// out: ",\"timings\":{..}", "" when no pass ended
//------------------------------------------------------------
std::string timings(const chat_t * c, const qml_result_t & r)
{
    if (!c->use_in)
        return std::string();
    const double pms = QML_CAST(double, c->use_prefill_us) / 1e3, dms = QML_CAST(double, c->use_decode_us) / 1e3;
    const double pn = QML_CAST(double, c->use_new), dn = QML_CAST(double, c->use_out > c->use_passes ? c->use_out - c->use_passes : 0);
    char t[512];
    int n = snprintf(t, sizeof t,
                     ",\"timings\":{\"cache_n\":%llu,\"prompt_n\":%llu,\"prompt_ms\":%.3f,\"prompt_per_second\":%.3f,\"predicted_n\":%llu,"
                     "\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f",
                     QML_CAST(unsigned long long, c->use_in > c->use_new ? c->use_in - c->use_new : 0), QML_CAST(unsigned long long, c->use_new), pms,
                     pms > 0 ? pn * 1e3 / pms : 0.0, QML_CAST(unsigned long long, c->use_out), dms, dms > 0 ? dn * 1e3 / dms : 0.0);
    if (r.n_draft && n > 0 && QML_CAST(size_t, n) < sizeof t)
        snprintf(t + n, sizeof t - QML_CAST(size_t, n), ",\"draft_n\":%u,\"draft_n_accepted\":%u", r.n_draft, r.n_accepted);
    return std::string(t) + "}";
}

//------------------------------------------------------------
//Func : passes_res
//the result for the qml extension object of a chat: decode_ms summed over the model's passes like usage.completion_tokens
//(a server tool loop has several passes; the last pass alone made output / decode_ms read too fast)
//  in: c — chat (its sums; none yet: the result as it is); r — the result
// out: copy of r with t_decode_us the passes' sum
//------------------------------------------------------------
qml_result_t passes_res(const chat_t * c, const qml_result_t & r)
{
    qml_result_t x = r;
    if (c->use_in && c->use_decode_us > x.t_decode_us)
        x.t_decode_us = c->use_decode_us;
    return x;
}

//------------------------------------------------------------
//Func : chunk_json
//one chat.completion.chunk
//  in: c — chat; delta — delta object text; finish — finish_reason or NULL; extra — trailing members
// out: SSE event text
//------------------------------------------------------------
std::string chunk_json(const chat_t * c, const std::string & delta, const char * finish, const std::string & extra,
                       const std::string & choice_extra = "", uint32_t index = 0)
{
    std::string b = "data: {\"id\":\"chatcmpl-" + std::to_string(c->req_id0) + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(c->created) + ",\"model\":";
    qml_json_escape(b, c->io->srv->p.model_name, strlen(c->io->srv->p.model_name));
    b += ",\"choices\":[{\"index\":" + std::to_string(index) + ",\"delta\":" + delta + choice_extra + ",\"finish_reason\":";
    b += finish ? std::string("\"") + finish + "\"" : "null";
    b += "}]" + extra + "}\n\n";
    return b;
}

//------------------------------------------------------------
//Func : cmpl_chunk
//one text_completion chunk (/v1/completions stream)
//  in: c — request; text — delta; finish — finish_reason or NULL; extra — trailing members
// out: SSE event text
//------------------------------------------------------------
std::string cmpl_chunk(const chat_t * c, const std::string & text, const char * finish, const std::string & extra, uint32_t index = 0)
{
    std::string b = "data: {\"id\":\"cmpl-" + std::to_string(c->req_id0) + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(c->created) + ",\"model\":";
    qml_json_escape(b, c->io->srv->p.model_name, strlen(c->io->srv->p.model_name));
    b += ",\"choices\":[{\"text\":";
    qml_json_escape(b, text.data(), text.size());
    b += ",\"index\":" + std::to_string(index) + ",\"logprobs\":null,\"finish_reason\":";
    b += finish ? std::string("\"") + finish + "\"" : "null";
    return b + "}]" + extra + "}\n\n";
}

//------------------------------------------------------------
//Func : split_push
//reasoning split of streamed answer text: text before the earliest marker goes to the current
//sink, the marker changes the state; a tail that may start a marker is held back
//  in: c — chat (fam, state, held text); p, n — new text; final — no more text (flush)
//  in: reasoning (out), content (out) — text for each (appended)
// out: none
//------------------------------------------------------------
void split_push(chat_t * c, const char * p, size_t n, bool final, std::string & reasoning, std::string & content)
{
    // think / channel: the model's two markers (chat spec reasoning rule: "<think>" "</think>", Gemma 4
    // "<|channel>thought" "<channel|>"); harmony: its message markers
    static const char * const harm_m[] = { "<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|return|>", "<|call|>" };
    // messages that name their recipient (Muse Glimmer, qml_chat_by_recipient): to=self is reasoning, the others content
    static const char * const rcpt_m[] = { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" };
    const bool rcpt = c->fam == FAM_THINK && qml_chat_by_recipient(c->r_open.c_str());
    const bool two = !rcpt && (c->fam == FAM_THINK || c->fam == FAM_CHANNEL);
    const char * const two_m[] = { c->r_open.c_str(), c->r_close.c_str() };
    const char * const * mk = rcpt ? rcpt_m : two ? two_m : harm_m;
    const size_t n_mk = rcpt ? 4 : two ? 2 : 6;
    c->sbuf.append(p, n);
    if (rcpt && c->sstate == SS_CONTENT)
    {
        // the start of an answer: inside its first message's head, or (the head was the prefill) in its text
        const size_t k = std::min<size_t>(4, c->sbuf.size());
        const bool head = c->sbuf.compare(0, k, " to=", k) == 0;
        if (head && k < 4 && !final)
            return;
        c->sstate = head && k == 4 ? SS_HEADER : SS_FINAL;
        c->strip_lead = c->sstate == SS_HEADER;
    }
    auto sink = [&](const std::string & t) {
        if (t.empty())
            return;
        switch (c->sstate)
        {
        case SS_THINK:
        case SS_REASON: reasoning += t; break;
        case SS_CHANNEL: c->chan += t; break;
        case SS_HEADER: c->hdr += t; break;           // role text (harmony: "assistant to=functions.NAME")
        case SS_BETWEEN: break;                       // text between messages
        default:
            if (rcpt && c->msg_next)
            {
                c->msg_next = false;                  // the text of a further message: a blank line before it (recipient_split)
                content += "\n\n";
            }
            if (c->strip_lead)
            {
                const size_t k = t.find_first_not_of(" \t\r\n");
                if (k == std::string::npos)
                    return;
                c->strip_lead = false;
                content.append(t, k, std::string::npos);
            }
            else
                content += t;
            c->msg_text = true;
        }
    };
    for (;;)
    {
        size_t at = std::string::npos, mlen = 0, mi = 0;
        for (size_t i = 0; i < n_mk; i++)
        {
            const size_t f = c->sbuf.find(mk[i]);
            if (f < at)
            {
                at = f;
                mlen = strlen(mk[i]);
                mi = i;
            }
        }
        if (at == std::string::npos)
            break;
        sink(c->sbuf.substr(0, at));
        c->sbuf.erase(0, at + mlen);
        if (two)
        {
            if (mi == 0)
                c->sstate = SS_THINK;
            else
            {
                c->sstate = SS_CONTENT;
                c->strip_lead = true;
            }
            continue;
        }
        if (rcpt)
        {
            if (mi == 1)
                c->sstate = c->hdr.size() >= 7 && c->hdr.compare(c->hdr.size() - 7, 7, "to=self") == 0 ? SS_REASON : SS_FINAL, c->msg_next = c->msg_text;
            else
                c->sstate = mi == 0 ? SS_HEADER : SS_BETWEEN;
            c->hdr.clear();
            continue;
        }
        switch (mi)
        {
        case 0: c->sstate = SS_CHANNEL; c->chan.clear(); break;                                    // <|channel|>
        case 1:                                                                                    // <|message|>
            if ((c->hdr + c->chan).find("to=") != std::string::npos)
                c->sstate = SS_BETWEEN;               // a tool call: parsed from the whole answer at the end
            else                                      // final and commentary without a recipient (a preamble) are the
                                                      // answer, as llama.cpp, vLLM and SGLang parse them
                c->sstate = c->sstate == SS_CHANNEL && c->chan.compare(0, 5, "final") != 0 &&
                            c->chan.compare(0, 10, "commentary") != 0 ? SS_REASON : SS_FINAL;
            c->hdr.clear();
            break;
        case 3: c->sstate = SS_HEADER; c->hdr.clear(); break;                                      // <|start|>
        default: c->sstate = SS_BETWEEN; break;                                                    // message end
        }
    }
    size_t keep = 0;
    if (!final)
        for (size_t i = 0; i < n_mk; i++)
        {
            const size_t ml = strlen(mk[i]);
            for (size_t k = std::min(ml - 1, c->sbuf.size()); k > keep; k--)
                if (c->sbuf.compare(c->sbuf.size() - k, k, mk[i], k) == 0)
                {
                    keep = k;
                    break;
                }
        }
    sink(c->sbuf.substr(0, c->sbuf.size() - keep));
    c->sbuf.erase(0, c->sbuf.size() - keep);
}

//------------------------------------------------------------
//Func : delta_json
//delta object of a chunk
//  in: reasoning, content — text of this chunk
// out: JSON object text
//------------------------------------------------------------
std::string delta_json(const std::string & reasoning, const std::string & content)
{
    std::string d = "{";
    if (!reasoning.empty())
    {
        d += "\"reasoning_content\":";
        qml_json_escape(d, reasoning.data(), reasoning.size());
    }
    if (!content.empty())
    {
        d += reasoning.empty() ? "\"content\":" : ",\"content\":";
        qml_json_escape(d, content.data(), content.size());
    }
    return d + "}";
}

//------------------------------------------------------------
//Func : logprob_entry
//one OpenAI logprobs entry: token text, logprob, UTF-8 bytes
//  in: e — engine; tok — token id; lp — log probability; top (out, NULL = no top list)
// out: JSON object text without the closing brace when top is set
//------------------------------------------------------------
std::string logprob_entry(qml_engine_t * e, int32_t tok, float lp)
{
    char * t = nullptr;
    std::string b = "{\"token\":";
    if (qml_engine_token_text(e, &tok, 1, 1, &t) == QML_OK)
    {
        qml_json_escape(b, t, strlen(t));
        char num[64];
        snprintf(num, sizeof num, ",\"logprob\":%.6g,\"bytes\":[", QML_CAST(double, lp));
        b += num;
        for (const char * q = t; *q; q++)
            b += std::to_string(QML_CAST(unsigned, QML_CAST(unsigned char, *q))) + (q[1] ? "," : "");
        b += "]";
        free(t);
    }
    else
        b += "\"\",\"logprob\":0,\"bytes\":[]";
    return b;
}

//------------------------------------------------------------
//Func : on_logprob
//engine thread: the logprobs entry of a generated token
//  in: user — chat; token, logprob; top_ids, top_lps, n_top — alternatives
// out: none
//------------------------------------------------------------
void on_logprob(void * user, int32_t token, float logprob, const int32_t * top_ids, const float * top_lps, uint32_t n_top)
{
    chat_t * c = QML_PTR_CAST(chat_t *, user);
    qml_engine_t * e = c->io->srv->e;
    if (c->completion)
    {
        // legacy completions logprobs: tokens, token_logprobs, top_logprobs (token -> logprob), text_offset
        auto text = [&](int32_t id) {
            char * t = nullptr;
            std::string s;
            if (qml_engine_token_text(e, &id, 1, 1, &t) == QML_OK)
            {
                s = t;
                free(t);
            }
            return s;
        };
        const std::string tt = text(token);
        std::string tj, top = "{";
        qml_json_escape(tj, tt.data(), tt.size());
        for (uint32_t i = 0; i < n_top; i++)
        {
            const std::string a = text(top_ids[i]);
            if (top.size() > 1)
                top += ",";
            qml_json_escape(top, a.data(), a.size());
            char num[48];
            snprintf(num, sizeof num, ":%.6g", QML_CAST(double, top_lps[i]));
            top += num;
        }
        top += "}";
        char num[48];
        snprintf(num, sizeof num, "%.6g", QML_CAST(double, logprob));
        std::lock_guard<std::mutex> g(c->mu);
        const bool first = c->lp_tokens.empty();
        c->lp_tokens += (first ? "" : ",") + tj;
        c->lp_token_lps += (first ? "" : ",") + std::string(num);
        c->lp_tops += (first ? "" : ",") + top;
        c->lp_offsets += (first ? "" : ",") + std::to_string(c->lp_text_off);
        c->lp_text_off += tt.size();
        return;
    }
    std::string b = logprob_entry(e, token, logprob) + ",\"top_logprobs\":[";
    for (uint32_t i = 0; i < n_top; i++)
        b += logprob_entry(e, top_ids[i], top_lps[i]) + "}" + (i + 1 < n_top ? "," : "");
    b += "]}";
    std::lock_guard<std::mutex> g(c->mu);
    std::string & dst = c->stream ? c->lp_pending : c->lp_all;
    dst += (dst.empty() ? "" : ",") + b;
}

//------------------------------------------------------------
//Func : out_len
//  in: c — chat
// out: bytes in the connection's output buffer (0 when gone)
//------------------------------------------------------------
int64_t out_len(const chat_t * c)
{
    if (c->gone.load() || !c->conn)
        return 0;
    bufferevent * bev = evhttp_connection_get_bufferevent(c->conn);
    return bev ? QML_CAST(int64_t, evbuffer_get_length(bufferevent_get_output(bev))) : 0;
}

void chat_wake(evutil_socket_t, short, void * arg);

const int k_wait_s = 10;                       // a streamed chat that sent nothing this long sends a wait signal

//------------------------------------------------------------
//Func : chat_wait
//I/O thread, every k_wait_s of a streamed chat: when nothing went out since the last time (the request waits for a
//slot, a long prompt is read, a server tool runs), one chunk without choices and with qml.wait = {state, tool}: state
//"tool" while a server tool runs (tool = its name), "engine" otherwise. A client shows that the request is alive, and a
//proxy that ends silent connections (100 s on some tunnels) keeps this one. The stream's headers go out with the first
//signal when no answer piece has gone yet
//  in: arg — chat
// out: none
//------------------------------------------------------------
void chat_wait(evutil_socket_t, short, void * arg)
{
    chat_t * c = QML_PTR_CAST(chat_t *, arg);
    if (c->gone.load() || !c->conn || !c->req)
        return;
    const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    timeval tv = { k_wait_s, 0 };
    evtimer_add(c->wait_ev, &tv);
    const uint32_t stall_ms = c->io->srv->p.stall_ms;
    const int64_t t_tok = c->t_tok_us.load();
    if (stall_ms && t_tok && now - t_tok >= QML_CAST(int64_t, stall_ms) * 1000 && !c->stalled.load() && !c->aborted.load() && !c->paused.load())
    {
        bool idle;
        {
            std::lock_guard<std::mutex> g(c->mu);
            idle = !c->done && c->tool_now.empty();                // a server tool has its own time limit
        }
        if (idle)
        {
            // stopped as the abort API does; the stream ends with finish_reason "error"
            c->stalled.store(true);
            c->aborted.store(true);
            qml_engine_cancel(c->io->srv->e, c->req_id);
            qml_log(QML_LOG_WARN, "server", "request chatcmpl-%llu stopped: no token for %lld s (--stall-ms %u)",
                    QML_CAST(unsigned long long, c->req_id0), QML_CAST(long long, (now - t_tok) / 1000000), stall_ms);
        }
    }
    if (now - c->t_out_us < QML_CAST(int64_t, k_wait_s) * 1000000 || !c->sess.session_id[0])
        return;                                                // pieces go out, or the session is not named yet
    std::string tool;
    {
        std::lock_guard<std::mutex> g(c->mu);
        if (c->done)
            return;                                            // the answer is complete: its last chunks are on the way
        tool = c->tool_now;
    }
    std::string out;
    if (!c->started)
    {
        evkeyvalq * h = evhttp_request_get_output_headers(c->req);
        evhttp_add_header(h, "Content-Type", "text/event-stream");
        evhttp_add_header(h, "Cache-Control", "no-cache");
        evhttp_add_header(h, "X-QML-Session", c->sess.session_id);
        evhttp_send_reply_start(c->req, 200, "OK");
        c->started = true;
        out = chunk_json(c, "{\"role\":\"assistant\",\"content\":\"\"}", nullptr, "");
    }
    out += "data: {\"id\":\"chatcmpl-" + std::to_string(c->req_id0) + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
           std::to_string(c->created) + ",\"model\":";
    qml_json_escape(out, c->io->srv->p.model_name, strlen(c->io->srv->p.model_name));
    out += std::string(",\"choices\":[],\"qml\":{\"wait\":{\"state\":\"") + (tool.empty() ? "engine" : "tool") + "\"";
    if (!tool.empty())
    {
        out += ",\"tool\":";
        qml_json_escape(out, tool.data(), tool.size());
    }
    out += "}}}\n\n";
    evbuffer * b = evbuffer_new();
    evbuffer_add(b, out.data(), out.size());
    evhttp_send_reply_chunk(c->req, b);
    evbuffer_free(b);
    c->t_out_us = now;
}

//------------------------------------------------------------
//Func : chat_free
//  in: c — chat (engine done, reply ended or client gone)
// out: none
//------------------------------------------------------------
void chat_free(chat_t * c)
{
    qml_server * s = c->io->srv;
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->chats.erase(c);
        auto it = s->by_conn.find(c->conn);
        if (it != s->by_conn.end() && it->second == c)
            s->by_conn.erase(it);
    }
    s->cv.notify_all();
    event_free(c->ev);
    if (c->drain)
        event_free(c->drain);
    if (c->wait_ev)
        event_free(c->wait_ev);
    delete c;
}

//------------------------------------------------------------
//Func : chat_drain
//slow-client poll: resumes the engine when the output buffer drained
//  in: arg — chat
// out: none
//------------------------------------------------------------
void chat_drain(evutil_socket_t, short, void * arg)
{
    chat_t * c = QML_PTR_CAST(chat_t *, arg);
    const int64_t pend = out_len(c);
    if (c->paused.load() && (c->gone.load() || pend < QML_CAST(int64_t, c->io->srv->p.max_pending_bytes) / 2))
    {
        c->unsent.store(pend);
        c->paused.store(false);
        qml_engine_resume(c->io->srv->e, c->req_id);
        return;
    }
    timeval tv = { 0, 10000 };
    evtimer_add(c->drain, &tv);
}

void router_write_back(chat_t * c);

//------------------------------------------------------------
//Func : chat_end
//the reply is out: the chat is freed now, or (early reply) when the engine's on_done comes; until then it leaves its
//connection, so a close or the connection's next request does not touch it
//  in: c — chat (I/O thread)
// out: none
//------------------------------------------------------------
void chat_end(chat_t * c)
{
    {
        std::lock_guard<std::mutex> g(c->mu);
        if (c->early && !c->engine_end)
        {
            c->sent = true;
            qml_server * s = c->io->srv;
            std::lock_guard<std::mutex> g2(s->mu);
            auto it = s->by_conn.find(c->conn);
            if (it != s->by_conn.end() && it->second == c)
                s->by_conn.erase(it);
            c->conn = nullptr;
            return;
        }
    }
    chat_free(c);
}

//------------------------------------------------------------
//Func : send_vla_chunk
//the reply of POST /v1/qml/vla/actions for an OpenVLA-OFT model: the action chunk of the pass's hidden rows,
//with the times; one [qml][vla] log line
//  in: c — a VLA chat, done; res — its result
// out: none
//------------------------------------------------------------
void send_vla_chunk(chat_t * c, const qml_result_t & res)
{
    qml_server * s = c->io->srv;
    qml_vla_info_t vi;
    qml_vla_get_info(s->vla, &vi);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> act(QML_CAST(size_t, vi.chunk) * vi.action_dim);
    if (qml_vla_chunk(s->vla, c->vla_key.c_str(), c->vla_hidden.data(), act.data()) != QML_OK)
        return send_error(c->req, 500, std::string("action head: ") + qml_last_error_detail(), "server_error");
    const double head_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double total = c->vla_ms + QML_CAST(double, res.t_queue_us) / 1000.0 + QML_CAST(double, res.t_ttft_us) / 1000.0 + head_ms;
    std::string b = "{\"object\":\"qml.vla.action\",\"model\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    char t[64];
    std::string first;
    b += ",\"actions\":[";
    for (uint32_t k = 0; k < vi.chunk; k++)
    {
        std::string row = "[";
        for (uint32_t i = 0; i < vi.action_dim; i++)
        {
            snprintf(t, sizeof t, "%s%.9g", i ? "," : "", QML_CAST(double, act[QML_CAST(size_t, k) * vi.action_dim + i]));
            row += t;
        }
        row += "]";
        if (!k)
            first = row;
        b += (k ? "," : "") + row;
    }
    b += "],\"action\":" + first + ",\"unnorm_key\":";
    qml_json_escape(b, c->vla_key.data(), c->vla_key.size());
    char q[320];
    snprintf(q, sizeof q, ",\"qml\":{\"vision_ms\":%.3f,\"queue_ms\":%.3f,\"ttft_ms\":%.3f,\"head_ms\":%.3f,\"total_ms\":%.3f,\"prompt_tokens\":%u}}",
             c->vla_ms, QML_CAST(double, res.t_queue_us) / 1000.0, QML_CAST(double, res.t_ttft_us) / 1000.0, head_ms, total, res.n_prefill);
    b += q;
    qml_log(QML_LOG_INFO, "vla", "act %llu: %s, OFT, %u prompt rows (%u images), vision %.1f ms, bidirectional pass %.1f ms, action head %.1f ms, "
            "%u actions, first %.4f %.4f %.4f %.4f %.4f %.4f %.4f", QML_CAST(unsigned long long, c->req_id0), c->vla_key.c_str(), res.n_prefill, c->vla_images,
            c->vla_ms, QML_CAST(double, res.t_ttft_us) / 1000.0, head_ms, vi.chunk, QML_CAST(double, act[0]), QML_CAST(double, act[1]), QML_CAST(double, act[2]), QML_CAST(double, act[3]), QML_CAST(double, act[4]), QML_CAST(double, act[5]), QML_CAST(double, act[6]));
    send_json(c->req, 200, b);
}

//------------------------------------------------------------
//Func : send_vla_action
//the reply of POST /v1/qml/vla/actions: the drawn tokens as an action, with the times; one [qml][vla] log line
//  in: c — a VLA chat, done; res — its result
// out: none
//------------------------------------------------------------
void send_vla_action(chat_t * c, const qml_result_t & res)
{
    qml_server * s = c->io->srv;
    qml_vla_info_t vi;
    qml_vla_get_info(s->vla, &vi);
    std::vector<float> act(vi.action_dim);
    // with reasoning the action is the last action_dim tokens before EOS (OpenVLA predict_action), the text before them
    // the reasoning; without, the tokens are the action
    std::vector<int32_t> & tk = c->vla_tokens;
    const int32_t eos = qml_engine_model(s->e)->vocab.eos_id;
    if (c->vla_reason && !tk.empty() && tk.back() == eos)
        tk.pop_back();
    if (tk.size() < vi.action_dim || (!c->vla_reason && tk.size() != vi.action_dim))
        return send_error(c->req, 500, "the model drew " + std::to_string(tk.size()) + " tokens, not an action", "server_error");
    const int32_t * at = tk.data() + tk.size() - vi.action_dim;
    if (qml_vla_action(s->vla, c->vla_key.c_str(), at, vi.action_dim, act.data()) != QML_OK)
        return send_error(c->req, 500, std::string("action: ") + qml_last_error_detail(), "server_error");
    std::string reasoning;
    if (c->vla_reason && tk.size() > vi.action_dim)
    {
        char * text = nullptr;
        if (qml_engine_token_text(s->e, tk.data(), tk.size() - vi.action_dim, 1, &text) == QML_OK && text)
            reasoning = text;
        free(text);
    }
    const double total = c->vla_ms + QML_CAST(double, res.t_queue_us) / 1000.0 + QML_CAST(double, res.t_ttft_us) / 1000.0 + QML_CAST(double, res.t_decode_us) / 1000.0;
    std::string b = "{\"object\":\"qml.vla.action\",\"model\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    b += ",\"action\":[";
    char t[64];
    for (size_t i = 0; i < act.size(); i++)
    {
        snprintf(t, sizeof t, "%s%.9g", i ? "," : "", QML_CAST(double, act[i]));
        b += t;
    }
    b += "],\"tokens\":[";
    for (uint32_t i = 0; i < vi.action_dim; i++)
        b += (i ? "," : "") + std::to_string(at[i]);
    b += "]";
    if (c->vla_reason)
    {
        // the reasoning, and its part a later step may keep (ECoT prompt freezing: up to " MOVE REASONING:", else up to
        // " GRIPPER POSITION:")
        size_t k = reasoning.find(" MOVE REASONING:");
        if (k == std::string::npos)
            k = reasoning.find(" GRIPPER POSITION:");
        const std::string keep = k == std::string::npos ? std::string() : reasoning.substr(0, k);
        b += ",\"reasoning\":";
        qml_json_escape(b, reasoning.data(), reasoning.size());
        b += ",\"reasoning_keep\":";
        qml_json_escape(b, keep.data(), keep.size());
        b += ",\"generated_tokens\":" + std::to_string(tk.size() + 1);
    }
    b += ",\"unnorm_key\":";
    qml_json_escape(b, c->vla_key.data(), c->vla_key.size());
    char q[320];
    snprintf(q, sizeof q, ",\"qml\":{\"vision_ms\":%.3f,\"queue_ms\":%.3f,\"ttft_ms\":%.3f,\"decode_ms\":%.3f,\"total_ms\":%.3f,\"prompt_tokens\":%u}}",
             c->vla_ms, QML_CAST(double, res.t_queue_us) / 1000.0, QML_CAST(double, res.t_ttft_us) / 1000.0, QML_CAST(double, res.t_decode_us) / 1000.0, total, res.n_prefill);
    b += q;
    qml_log(QML_LOG_INFO, "vla", "act %llu: %s, %u prompt rows (256 image), vision %.1f ms, first token %.1f ms, decode %.1f ms (%zu tokens%s), action "
            "tokens %d %d %d %d %d %d %d", QML_CAST(unsigned long long, c->req_id0), c->vla_key.c_str(), res.n_prefill, c->vla_ms, QML_CAST(double, res.t_ttft_us) / 1000.0,
            QML_CAST(double, res.t_decode_us) / 1000.0, tk.size(), c->vla_reason ? " with reasoning" : "", at[0], at[1], at[2], at[3], at[4], at[5], at[6]);
    send_json(c->req, 200, b);
}

//------------------------------------------------------------
//Func : chat_wake
//I/O side of a chat: sends what the engine queued; ends the reply after on_done
//  in: arg — chat
// out: none
//------------------------------------------------------------
void chat_wake(evutil_socket_t, short, void * arg)
{
    chat_t * c = QML_PTR_CAST(chat_t *, arg);
    {
        std::unique_lock<std::mutex> g(c->mu);
        if (c->sent)
        {
            // early reply already sent: only the engine's end is awaited
            const bool end = c->engine_end;
            g.unlock();
            if (end)
                chat_free(c);
            return;
        }
    }
    std::string out;
    bool done;
    qml_result_t res;
    std::string err;
    {
        std::lock_guard<std::mutex> g(c->mu);
        done = c->done;
        for (const auto & x : c->extra)
            done = done && x.done;                        // OpenAI n: every answer ended
        res = c->res;
        err = c->err;
        if (c->stream)
            out.swap(c->out);
    }
    if (done && c->router && res.status == QML_OK)
        router_write_back(c);                             // before the reply ends: the client sees the store with its turn
    if (done && !c->title_seed.empty() && res.id.session_id[0] && res.status == QML_OK)
    {
        // a chat without a title gets its first user message (QML API: sessions list)
        qml_store_t * st = qml_engine_store(c->io->srv->e);
        if (st->ops->session_title)
            st->ops->session_title(st, res.id.hash, c->title_seed.c_str(), 1);
        c->title_seed.clear();
    }
    // usage over all answers
    for (const auto & x : c->extra)
        res.n_generated += x.res.n_generated;
    if (c->gone.load())
    {
        if (done)
        {
            // the request was detached from the failed connection: this frees it
            if (c->started)
                evhttp_send_reply_end(c->req);
            else
                evhttp_send_reply(c->req, 499, "Client Closed Request", nullptr);
            chat_end(c);
        }
        return;
    }
    if (!c->stream)
    {
        if (!done)
            return;
        evkeyvalq * h = evhttp_request_get_output_headers(c->req);
        if (!c->completion)
            evhttp_add_header(h, "X-QML-Session", res.id.session_id);
        if (res.status != QML_OK && res.status != QML_ERR_CANCELLED)
        {
            send_result_error(c->req, res, err);
            return chat_end(c);
        }
        if (c->vla)
        {
            if (c->vla_oft)
                send_vla_chunk(c, res);
            else
                send_vla_action(c, res);
            return chat_end(c);
        }
        if (c->completion)
        {
            std::string b = "{\"id\":\"cmpl-" + std::to_string(c->req_id0) + "\",\"object\":\"text_completion\",\"created\":" +
                            std::to_string(c->created) + ",\"model\":";
            qml_json_escape(b, c->io->srv->p.model_name, strlen(c->io->srv->p.model_name));
            const std::string text = c->echo + c->out;
            b += ",\"choices\":[{\"text\":";
            qml_json_escape(b, text.data(), text.size());
            b += ",\"index\":0,\"logprobs\":";
            b += c->logprobs ? "{\"tokens\":[" + c->lp_tokens + "],\"token_logprobs\":[" + c->lp_token_lps + "],\"top_logprobs\":[" +
                                   c->lp_tops + "],\"text_offset\":[" + c->lp_offsets + "]}"
                             : std::string("null");
            b += ",\"finish_reason\":\"" + std::string(finish_reason(res.finish)) + "\"}";
            for (size_t i = 0; i < c->extra.size(); i++)
            {
                const std::string t = c->echo + c->extra[i].raw;
                b += ",{\"text\":";
                qml_json_escape(b, t.data(), t.size());
                b += ",\"index\":" + std::to_string(i + 1) + ",\"logprobs\":null,\"finish_reason\":\"" +
                     std::string(c->extra[i].res.status == QML_OK ? finish_reason(c->extra[i].res.finish) : "error") + "\"}";
            }
            b += "],\"usage\":" + usage(c, res) + timings(c, res) + (c->router_sid.empty() ? std::string() : ",\"qml\":" + qml_ext(res, std::string(), std::string(), &c->client_ext)) + "}";
            send_json(c->req, 200, b);
            return chat_end(c);
        }
        std::string b = "{\"id\":\"chatcmpl-" + std::to_string(c->req_id0) +
                        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(c->created) + ",\"model\":";
        qml_json_escape(b, c->io->srv->p.model_name, strlen(c->io->srv->p.model_name));
        b += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
        if (c->out.empty() && !c->calls.empty())
            b += "null";
        else
            qml_json_escape(b, c->out.data(), c->out.size());
        if (!c->calls.empty())
            b += ",\"tool_calls\":" + calls_json(c, c->calls, c->call_ids, false);
        if (!c->reasoning_all.empty())
        {
            b += ",\"reasoning_content\":";
            qml_json_escape(b, c->reasoning_all.data(), c->reasoning_all.size());
        }
        b += "}";
        if (c->logprobs)
            b += ",\"logprobs\":{\"content\":[" + c->lp_all + "]}";
        b += ",\"finish_reason\":\"" + std::string(c->calls.empty() ? finish_reason(res.finish) : "tool_calls") + "\"}";
        for (size_t i = 0; i < c->extra.size(); i++)
        {
            std::string content, reasoning;
            std::vector<std::pair<std::string, std::string>> calls;
            extra_parts(c, c->extra[i], content, reasoning, calls);
            std::vector<std::string> ids;
            gate_calls(c, res.id.hash, QML_CAST(uint32_t, i) + 1, calls, ids, c->gate_note);
            b += ",{\"index\":" + std::to_string(i + 1) + ",\"message\":{\"role\":\"assistant\",\"content\":";
            if (content.empty() && !calls.empty())
                b += "null";
            else
                qml_json_escape(b, content.data(), content.size());
            if (!calls.empty())
                b += ",\"tool_calls\":" + calls_json(c, calls, ids, false);
            if (!reasoning.empty())
            {
                b += ",\"reasoning_content\":";
                qml_json_escape(b, reasoning.data(), reasoning.size());
            }
            b += "},\"finish_reason\":\"" +
                 std::string(c->extra[i].res.status != QML_OK ? "error" : calls.empty() ? finish_reason(c->extra[i].res.finish) : "tool_calls") +
                 "\"}";
        }
        b += "],\"usage\":" + usage(c, res) + timings(c, res) + ",\"qml\":" + qml_ext(passes_res(c, res), c->gate_note, c->runs_note, &c->client_ext, c->outputs_note) + "}";
        send_json(c->req, 200, b);
        static const bool k_trace = qml_env_flag(QML_ENV_REQ_TRACE, 0) != 0;
        if (k_trace && c->t_recv_us)
        {
            const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            qml_log(QML_LOG_INFO, "trace", "chat %s: read>submit %.1f, submit>done %.1f, done>reply %.1f ms (body %zu B)", res.id.session_id,
                    QML_CAST(double, c->t_start_us - c->t_recv_us) / 1000.0, QML_CAST(double, c->t_done_us - c->t_start_us) / 1000.0, QML_CAST(double, now - c->t_done_us) / 1000.0, b.size());
        }
        return chat_end(c);
    }
    if (!c->started)
    {
        if (done && res.status != QML_OK && res.status != QML_ERR_CANCELLED && out.empty())
        {
            evhttp_add_header(evhttp_request_get_output_headers(c->req), "X-QML-Session", res.id.session_id);
            send_result_error(c->req, res, err);
            return chat_end(c);
        }
        if (out.empty() && !done)
            return;
        evkeyvalq * h = evhttp_request_get_output_headers(c->req);
        evhttp_add_header(h, "Content-Type", "text/event-stream");
        evhttp_add_header(h, "Cache-Control", "no-cache");
        if (!c->completion)
            evhttp_add_header(h, "X-QML-Session", c->sess.session_id);
        evhttp_send_reply_start(c->req, 200, "OK");
        c->started = true;
        out = (c->completion ? (c->echo.empty() ? std::string() : cmpl_chunk(c, c->echo, nullptr, ""))
                             : chunk_json(c, "{\"role\":\"assistant\",\"content\":\"\"}", nullptr, "")) + out;
    }
    if (done)
        for (size_t i = 0; i < c->extra.size(); i++)
        {
            // the forked answers, each whole, after answer 0
            const uint32_t ix = QML_CAST(uint32_t, i) + 1;
            const char * fin = c->extra[i].res.status != QML_OK ? "error" : finish_reason(c->extra[i].res.finish);
            if (c->completion)
            {
                out += cmpl_chunk(c, c->echo + c->extra[i].raw, nullptr, "", ix) + cmpl_chunk(c, "", fin, "", ix);
                continue;
            }
            std::string content, reasoning;
            std::vector<std::pair<std::string, std::string>> calls;
            extra_parts(c, c->extra[i], content, reasoning, calls);
            std::vector<std::string> ids;
            gate_calls(c, res.id.hash, ix, calls, ids, c->gate_note);
            std::string d = delta_json(reasoning, content);
            d.insert(1, std::string("\"role\":\"assistant\"") + (d.size() > 2 ? "," : ""));
            out += chunk_json(c, d, nullptr, "", "", ix);
            if (!calls.empty())
                out += chunk_json(c, "{\"tool_calls\":" + calls_json(c, calls, ids, true) + "}", nullptr, "", "", ix);
            out += chunk_json(c, "{}", calls.empty() ? fin : "tool_calls", "", "", ix);
        }
    if (done && c->completion)
        out += cmpl_chunk(c, "", finish_reason(res.finish), ",\"usage\":" + usage(c, res) + timings(c, res)) + "data: [DONE]\n\n";
    else if (done)
    {
        // the usage goes out once: on the chunk with no choices when the client asked for it (stream_options.include_usage),
        // otherwise on the last choice chunk
        out += chunk_json(c, "{}", c->stalled.load() ? "error" : c->calls.empty() ? finish_reason(res.finish) : "tool_calls",
                          (c->include_usage ? std::string() : ",\"usage\":" + usage(c, res) + timings(c, res)) + ",\"qml\":" +
                              qml_ext(passes_res(c, res), c->gate_note, c->runs_note, &c->client_ext, c->outputs_note));
        if (c->include_usage)
        {
            // stream_options.include_usage: a last chunk with no choices carries the usage (OpenAI)
            std::string u = "data: {\"id\":\"chatcmpl-" + std::to_string(c->req_id0) +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(c->created) + ",\"model\":";
            qml_json_escape(u, c->io->srv->p.model_name, strlen(c->io->srv->p.model_name));
            out += u + ",\"choices\":[],\"usage\":" + usage(c, res) + timings(c, res) + "}\n\n";
        }
        out += "data: [DONE]\n\n";
    }
    if (!out.empty())
    {
        evbuffer * b = evbuffer_new();
        evbuffer_add(b, out.data(), out.size());
        evhttp_send_reply_chunk(c->req, b);
        evbuffer_free(b);
        c->t_out_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    if (done)
    {
        evhttp_send_reply_end(c->req);
        return chat_end(c);
    }
    c->unsent.store(out_len(c));
    if (c->paused.load() && !evtimer_pending(c->drain, nullptr))
    {
        timeval tv = { 0, 10000 };
        evtimer_add(c->drain, &tv);
    }
}

//------------------------------------------------------------
//Func : call_push
//engine thread (chat lock held): the content of a tools answer while it streams. The text before the first marker
//that may start a call goes out now; a tail that may start a marker and trailing white space are held (an answer
//with calls has its content trimmed); after a marker everything waits for the parse at the end (answer_done).
//Only a streamed chat answer without forked answers, read by the ChatML / template parsers; otherwise nothing is sent
//  in: c — chat (call_buf, call_sent, call_hold); content — new content text (in), the part to send now (out)
// out: none
//------------------------------------------------------------
void call_push(chat_t * c, std::string & content)
{
    if (!c->stream || c->completion || !c->extra.empty() || c->call_hold || (c->tkind != QML_TMPL_CHATML && c->tkind != QML_TMPL_JINJA))
    {
        content.clear();
        return;
    }
    c->call_buf += content;
    const qml_call_syntax_t * syn = c->io->srv->syntax;
    // what parse_answer reads or removes: ChatML and Gemma 4 calls, Gemma 4 channels, the template's call start, reasoning
    // a tag call may come without the wrapper around its tag (qml_call_syntax_parse): the tag's own start is held back too
    const size_t sp = syn && (syn->mode == qml_call_syntax_t::TAG_JSON || syn->mode == qml_call_syntax_t::TAG_ARGS)
                          ? syn->start.rfind('<') : std::string::npos;
    const std::string mk[] = { c->io->srv->call_open, "<|tool_call>", "<|channel>", "<channel|>", "<|tool_response>", "<|python_tag|>",
                               syn && syn->mode != qml_call_syntax_t::NONE ? syn->start : std::string(),
                               sp != std::string::npos && sp > 0 ? syn->start.substr(sp) : std::string(), c->r_open };
    size_t keep = c->call_buf.size();
    for (const std::string & m : mk)
    {
        if (m.empty())
            continue;
        const size_t f = c->call_buf.find(m);
        if (f != std::string::npos)
        {
            c->call_hold = true;
            keep = std::min(keep, f);
            continue;
        }
        for (size_t k = std::min(m.size() - 1, c->call_buf.size()); k > 0; k--)
            if (c->call_buf.compare(c->call_buf.size() - k, k, m, 0, k) == 0)
            {
                keep = std::min(keep, c->call_buf.size() - k);
                break;
            }
    }
    while (keep > 0 && strchr(" \t\r\n", c->call_buf[keep - 1]) && c->call_buf[keep - 1])
        keep--;
    content.assign(c->call_buf, 0, keep);
    c->call_buf.erase(0, keep);
    c->call_sent += content;
}

//------------------------------------------------------------
//Func : round_text
//content on its way to the client: the first text of a round after tool calls the server ran starts a paragraph of its own
//when earlier rounds wrote text
//  in: c — chat (said, said_before); content (in/out)
// out: none
//------------------------------------------------------------
void round_text(chat_t * c, std::string & content)
{
    if (c->collab || c->completion || content.empty())
        return;
    if (!c->said_before.empty() && c->said.size() == c->said_before.size())
    {
        const size_t k = content.find_first_not_of(" \t\r\n");
        if (k == std::string::npos)
            return content.clear();
        content = "\n\n" + content.substr(k);
    }
    c->said += content;
}

//------------------------------------------------------------
//Func : on_token
//engine thread: queue a piece and wake the I/O thread
//  in: user — chat; token_id — id; piece, len — text
// out: 0 continue, 1 pause (slow client), -1 stop (client gone)
//------------------------------------------------------------
int on_token(void * user, int32_t token_id, const char * piece, size_t len)
{
    chat_t * c = QML_PTR_CAST(chat_t *, user);
    int64_t add = 0;
    c->t_tok_us.store(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    {
        std::lock_guard<std::mutex> g(c->mu);
        if (c->vla)
            c->vla_tokens.push_back(token_id);
        std::string reasoning, content;
        if (c->fam)
            split_push(c, piece, len, false, reasoning, content);
        else
            content.assign(piece, len);
        if (c->tools_on)
        {
            c->raw_all.append(piece, len);              // calls are parsed at the end; content before them goes out now
            call_push(c, content);
            round_text(c, content);
        }
        if (c->completion && c->stream)
        {
            std::string ev = cmpl_chunk(c, content, nullptr, "");
            add = QML_CAST(int64_t, ev.size());
            c->out += ev;
        }
        else if (c->stream)
        {
            if (!reasoning.empty() || !content.empty() || !c->lp_pending.empty())
            {
                const std::string lp = c->lp_pending.empty() ? "" : ",\"logprobs\":{\"content\":[" + c->lp_pending + "]}";
                c->lp_pending.clear();
                std::string ev = chunk_json(c, delta_json(reasoning, content), nullptr, "", lp);
                add = QML_CAST(int64_t, ev.size());
                c->out += ev;
            }
        }
        else
        {
            c->out += content;
            c->reasoning_all += reasoning;
        }
    }
    int ret = 0;
    if (c->gone.load())
        ret = -1;
    else if (c->stream && c->unsent.fetch_add(add) + add > QML_CAST(int64_t, c->io->srv->p.max_pending_bytes))
    {
        c->paused.store(true);                 // set before the wake-up: the I/O thread starts the drain poll
        ret = 1;
    }
    event_active(c->ev, EV_READ, 0);
    return ret;
}

//------------------------------------------------------------
//Func : collab_step
//engine thread (chat lock held): reads a reply of a collaboration format; a tool action becomes the round's call
//(the whole reply is kept as its arguments: run_round resolves its data reference)
//  in: c — chat; res — result; text — the whole reply
// out: true when a tool round starts
//------------------------------------------------------------
bool collab_step(chat_t * c, const qml_result_t * res, const std::string & text)
{
    qml_json_t j;
    if (!qml_json_parse(text.data(), text.size(), &j, nullptr) || j.kind != qml_json_t::OBJ)
        return false;
    const qml_json_t * act = j.get("action");
    const qml_json_t * tool = j.get("tool");
    if (!act || act->str != "tool" || !tool || tool->kind != qml_json_t::STR)
        return false;
    auto it = c->exposed.find(tool->str);
    if (it == c->exposed.end() || !it->second.server)
        return false;
    // the same step twice in a row: the next reply has no tool branch (the agent moves on)
    std::string key = tool->str + "|" + (j.get("args") ? qml_json_dump(*j.get("args")) : "") + "|" + (j.get("data") ? qml_json_dump(*j.get("data")) : "");
    c->cf_repeats = key == c->cf_last ? c->cf_repeats + 1 : 0;
    c->cf_last = key;
    c->calls.clear();
    c->calls.emplace_back(tool->str, text);
    return round_of(c, res);
}

//------------------------------------------------------------
//Func : think_off
//an answer without reasoning on a reasoning template: the rest of the empty block "<think>\n\n</think>\n\n"
//(or the format's own head of such an answer: qml_template_think_off) as the request's prefill, so the answer (and its
//grammar) starts at once
//  in: s; c — chat (no_think); q — request (prefill, grammar_trigger)
// out: none
//------------------------------------------------------------
void think_off(qml_server * s, chat_t * c, qml_request_t & q)
{
    q.think = QML_CAST(uint8_t, c->think < 0 ? 0 : c->think + 1);
    if (c->think >= 0 && qml_engine_think_vars(s->e))
    {
        // the template's own text for the setting (engine); the answer starts in a think block when it opens one
        const bool open = qml_engine_think_open(s->e, c->think) != 0;
        c->sstate = c->fam == FAM_THINK && open ? SS_THINK : 0;
        if (!open && c->fam == FAM_THINK && c->think == 0)
        {
            c->trigger.clear();
            q.grammar_trigger = nullptr;
        }
        return;
    }
    if (!c->no_think)
        return;
    const std::string head = qml_engine_think_off(s->e);
    if (c->tools_parse && head.find(c->r_open) == std::string::npos && head.find(c->r_close) == std::string::npos)
    {
        // no empty block but the head of an answer to the user (Muse Glimmer " to=user<|message|>"): the model names a call's
        // tool in that place, so with tools the answer keeps its own head, and its reasoning
        c->no_think = false;
        return;
    }
    q.prefill = qml_engine_think_off(s->e);
    c->trigger.clear();
    q.grammar_trigger = nullptr;
    c->sstate = 0;
}

//------------------------------------------------------------
//Func : collab_grammar
//the grammar of the next reply of a collaboration format
//  in: c — chat; allow_tool — tool branches offered
// out: "" or the reason it cannot be made (c->grammar set)
//------------------------------------------------------------
std::string collab_grammar(chat_t * c, bool allow_tool)
{
    const std::string schema = qml_collab_reply_schema(c->cf, c->cf_tools, c->cf_key, c->cf_recorded, allow_tool);
    std::string g, err;
    if (qml_json_schema_to_gbnf(schema.c_str(), g, &err) != QML_OK)
        return "collaboration format " + c->cf.id + ": reply schema: " + err;
    c->grammar = g;
    return "";
}

//------------------------------------------------------------
//Func : collab_data
//tool worker: the value a data reference points to
//  in: s; c; ref — {"source", "name"?, "field"?, "column"?}; out (out); err (out)
// out: true when resolved
//------------------------------------------------------------
bool collab_data(qml_server * s, chat_t * c, const qml_json_t & ref, qml_json_t * out, std::string * err)
{
    qml_ss_store_t * rs = qml_engine_shared_sessions(s->e);
    const qml_json_t * src = ref.get("source");
    const std::string name = ref.get("name") ? ref.get("name")->str : "", field = ref.get("field") ? ref.get("field")->str : "",
                      column = ref.get("column") ? ref.get("column")->str : "";
    if (!rs || !src)
        return *err = "no shared session data", false;
    qml_json_t v;
    if (src->str == "records")
    {
        std::vector<qml_ss_record_t> recs;
        if (qml_ss_latest_all(rs, &c->q0.who, c->shared_session_id, "", &recs) != QML_OK)
            return *err = "records: " + std::string(qml_last_error_detail()), false;
        v.kind = qml_json_t::ARR;
        for (const qml_ss_record_t & r : recs)
        {
            qml_json_t x;
            if (!qml_json_parse(r.text.data(), r.text.size(), &x, nullptr))
            {
                x = qml_json_t();
                x.kind = qml_json_t::STR;
                x.str = r.text;
            }
            v.arr.push_back(x);
        }
    }
    else if (src->str == "inputs" || src->str == "store")
    {
        std::string text;
        const std::string key = (src->str == "inputs" ? "input." : "store.") + name;
        if (name.empty() || qml_ss_value_get(rs, &c->q0.who, c->shared_session_id, key, &text) != QML_OK)
            return *err = src->str + ": nothing named " + (name.empty() ? std::string("(no name)") : name), false;
        if (!qml_json_parse(text.data(), text.size(), &v, nullptr))
            return *err = src->str + " " + name + ": not JSON", false;
    }
    else
        return *err = "source: inputs, records or store", false;
    if (!qml_collab_select(v, field, column, out))
        return *err = "field / column of something that is not a list", false;
    return true;
}

//------------------------------------------------------------
//Func : collab_call
//tool worker: one tool step of a collaboration format — the reference resolved into the arguments, the tool run,
//the result saved when asked
//  in: s; c; reply — the agent's whole reply; text (out) — the result; is_err (out); err (out)
// out: QML_OK, or the tool call's failure
//------------------------------------------------------------
qml_status_t collab_call(qml_server * s, chat_t * c, const std::string & reply, std::string * text, bool * is_err, std::string * err);

//------------------------------------------------------------
//Func : answer_done
//the answer is complete (from on_done, or earlier from on_reply): text, tool calls, the reply state; the I/O thread is woken
//  in: c — chat; res — result
// out: none
//------------------------------------------------------------
void answer_done(chat_t * c, const qml_result_t * res)
{
    c->t_done_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    bool loop = false;
    {
        std::lock_guard<std::mutex> g(c->mu);
        std::string reasoning, content;
        if (c->fam)
            split_push(c, "", 0, true, reasoning, content);       // held text: no marker came
        if (c->collab && !c->stream && res->status == QML_OK)
        {
            // a tool action: the server runs it and the session goes on; the action is not part of the reply
            loop = collab_step(c, res, c->out + content);
            if (loop)
            {
                c->out.clear();
                content.clear();
                reasoning.clear();
            }
        }
        if (c->tools_on)
        {
            // the answer as content and tool calls; the reasoning was already streamed / kept
            std::string r2;
            bad_calls_t bad;                                  // an unreadable call to a server tool: the round tells the model
            for (const auto & e : c->exposed)
                if (e.second.server && !c->collab)
                    bad.names.insert(e.first);
            parse_answer(c->tkind, c->raw_all, c->tools_parse, content, r2, c->calls, c->tools, c->r_open, c->r_close, c->io->srv->syntax,
                         &bad, c->io->srv->call_open, c->io->srv->call_close);
            // cut inside the reasoning the prompt opened: the parser saw no marker and took the text for the answer
            const bool cut = c->calls.empty() && thinks_to_end(c, c->raw_all);
            if (cut)
            {
                r2.swap(content);
                content.clear();
            }
            for (const auto & b : bad.why)
                c->call_errors[b.first] = b.second;
            if (!c->call_sent.empty())
            {
                // the content already sent (call_push) is not sent again; with calls the parser trimmed leading white space
                const size_t lead = std::min(c->call_sent.find_first_not_of(" \t\r\n"), c->call_sent.size());
                if (content.compare(0, c->call_sent.size(), c->call_sent) == 0)
                    content.erase(0, c->call_sent.size());
                else if (content.compare(0, c->call_sent.size() - lead, c->call_sent, lead, std::string::npos) == 0)
                    content.erase(0, c->call_sent.size() - lead);
                else
                    content.clear();
            }
            c->call_buf.clear();
            c->call_sent.clear();
            c->call_hold = false;
            gate_calls(c, res->id.hash, 0, c->calls, c->call_ids, c->gate_note);
            loop = round_of(c, res);
            round_text(c, content);
            if (!c->stream)
                reasoning = r2, c->reasoning_all.clear();
            else if (!cut)                                    // cut: the held end of the reasoning still goes out
                reasoning.clear();
        }
        if (c->completion && c->stream)
        {
            if (!content.empty())
                c->out += cmpl_chunk(c, content, nullptr, "");
        }
        else if (c->stream)
        {
            if (!reasoning.empty() || !content.empty() || !c->lp_pending.empty())
            {
                const std::string lp = c->lp_pending.empty() ? "" : ",\"logprobs\":{\"content\":[" + c->lp_pending + "]}";
                c->lp_pending.clear();
                c->out += chunk_json(c, delta_json(reasoning, content), nullptr, "", lp);
            }
            if (!c->calls.empty())
                c->out += chunk_json(c, "{\"tool_calls\":" + calls_json(c, c->calls, c->call_ids, true) + "}", nullptr, "");
        }
        else
        {
            c->out += content;
            c->reasoning_all += reasoning;
        }
        c->res = *res;
        c->use_in += res->n_context > res->n_generated + res->n_closed ? res->n_context - res->n_generated - res->n_closed : res->n_prompt;
        c->use_new += res->n_prefill;
        c->use_out += res->n_generated;
        c->use_decode_us += res->t_decode_us;
        c->use_prefill_us += res->t_prefill_us;
        c->use_passes += res->n_generated ? 1u : 0u;
        if (res->status != QML_OK)
            c->err = qml_last_error_detail();
        c->done = !loop;                                  // a tool round: the answer continues after it
        // the I/O thread may end and free the chat as soon as it sees done: woken while the lock is held, nothing of
        // the chat is touched after it (a wake-up after the unlock hit a freed chat: evhttp crashes, B200 real-path runs)
        if (!loop)
        {
            event_active(c->ev, EV_READ, 0);
            return;
        }
    }
    {
        // the calls run on a tool worker (not on the engine thread)
        qml_server * s = c->io->srv;
        std::lock_guard<std::mutex> g(s->tw_mu);
        s->tw_queue.push_back(c);
        s->tw_cv.notify_one();
    }
    event_active(c->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : on_done
//engine: the request ended (after its commit). After an early reply only the end is marked (the I/O thread frees the
//chat); otherwise the answer is completed here
//  in: user — chat; res — result
// out: none
//------------------------------------------------------------
void on_done(void * user, const qml_result_t * res)
{
    chat_t * c = QML_PTR_CAST(chat_t *, user);
    {
        std::lock_guard<std::mutex> g(c->mu);
        if (c->early)
        {
            // marked and woken under the lock: once the I/O thread sees the end it frees the chat (chat_end / chat_wake),
            // so nothing of it is read after the unlock
            c->engine_end = true;
            event_active(c->ev, EV_READ, 0);
            return;
        }
    }
    answer_done(c, res);
}

//------------------------------------------------------------
//Func : on_reply
//engine commit thread: the turn's rows are in the log; the answer is completed and replied now (on_done follows)
//  in: user — chat; res — result
// out: none
//------------------------------------------------------------
void on_reply(void * user, const qml_result_t * res)
{
    chat_t * c = QML_PTR_CAST(chat_t *, user);
    {
        std::lock_guard<std::mutex> g(c->mu);
        c->early = true;
    }
    answer_done(c, res);
}

//------------------------------------------------------------
//Func : on_choice_token
//engine thread: text of a forked answer (OpenAI n)
//  in: user — chat; choice — answer index; piece, len — text
// out: 0 continue, -1 stop (client gone)
//------------------------------------------------------------
int on_choice_token(void * user, uint32_t choice, int32_t, const char * piece, size_t len)
{
    chat_t * c = QML_PTR_CAST(chat_t *, user);
    std::lock_guard<std::mutex> g(c->mu);
    if (choice >= 1 && choice <= c->extra.size())
        c->extra[choice - 1].raw.append(piece, len);
    return c->gone.load() ? -1 : 0;
}

//------------------------------------------------------------
//Func : on_choice_done
//engine thread: a forked answer ended
//  in: user — chat; choice — answer index; res — its result
// out: none
//------------------------------------------------------------
void on_choice_done(void * user, uint32_t choice, const qml_result_t * res)
{
    chat_t * c = QML_PTR_CAST(chat_t *, user);
    {
        std::lock_guard<std::mutex> g(c->mu);
        if (choice >= 1 && choice <= c->extra.size())
        {
            c->extra[choice - 1].res = *res;
            c->extra[choice - 1].done = true;
        }
    }
    event_active(c->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : think_starts_open
//whether the model's answer starts inside the reasoning: the generation prompt ends with the opening marker (Qwen3.5,
//Qwen4) and the request did not turn the reasoning off
//  in: c — chat (fam, think, no_think)
// out: true = the answer starts in the reasoning
//------------------------------------------------------------
bool think_starts_open(const chat_t * c)
{
    const qml_server * s = c->io->srv;
    return c->fam == FAM_THINK &&
           (c->think >= 0 && qml_engine_think_vars(s->e) ? qml_engine_think_open(s->e, c->think) != 0 : s->gen_think && !c->no_think);
}

//------------------------------------------------------------
//Func : thinks_to_end
//an answer that ended (max_tokens, stop) inside the reasoning its prompt opened: it holds no marker at all, so the
//parsers of a whole answer cannot tell it from an answer without reasoning
//  in: c — chat; raw — the answer as generated
// out: true = the whole text is unfinished reasoning
//------------------------------------------------------------
bool thinks_to_end(const chat_t * c, const std::string & raw)
{
    return think_starts_open(c) && !qml_chat_by_recipient(c->r_open.c_str()) && raw.find(c->r_open) == std::string::npos &&
           raw.find(c->r_close) == std::string::npos;
}

//------------------------------------------------------------
//Func : extra_parts
//a forked answer as content, reasoning and tool calls (the rules of answer 0)
//  in: c — chat; x — answer; content (out), reasoning (out), calls (out)
// out: none
//------------------------------------------------------------
void extra_parts(const chat_t * c, const chat_t::extra_t & x, std::string & content, std::string & reasoning,
                 std::vector<std::pair<std::string, std::string>> & calls)
{
    calls.clear();
    reasoning.clear();
    if (c->completion || (!c->fam && !c->tools_on))
    {
        content = x.raw;
        return;
    }
    parse_answer(c->tkind, x.raw, c->tools_parse, content, reasoning, calls, c->tools, c->r_open, c->r_close, c->io->srv->syntax, nullptr,
                 c->io->srv->call_open, c->io->srv->call_close);
    if (calls.empty() && thinks_to_end(c, x.raw))
    {
        reasoning.swap(content);
        content.clear();
    }
}

//------------------------------------------------------------
//Func : conn_wait_log
//logs a connection that closes with a request and no response, and the side that closed it
//  in: s — server; conn — connection being closed
// out: none
//------------------------------------------------------------
void conn_wait_log(qml_server * s, evhttp_connection * conn)
{
    bufferevent * bev = evhttp_connection_get_bufferevent(conn);
    const event_base * base = evhttp_connection_get_base(conn);
    conn_wait_t * w = nullptr;
    for (io_t * io : s->io)
        if (io->base == base)
        {
            auto it = io->waits.find(bev);
            w = it != io->waits.end() ? &it->second : nullptr;
        }
    if (!w || !w->t_us)
        return;
    if (!w->answered)
    {
        char b;
        const ssize_t k = recv(bufferevent_getfd(bev), &b, 1, MSG_PEEK | MSG_DONTWAIT);
        const bool by_server = k > 0 || (k < 0 && errno == EAGAIN);   // else end of stream or a reset
        char * peer = nullptr;
        ev_uint16_t port = 0;
        evhttp_connection_get_peer(conn, &peer, &port);
        const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        qml_log(QML_LOG_WARN, "server", "connection %s:%u closed by the %s without a response: %s, %zu bytes read, %.0f ms after the first byte",
                peer ? peer : "?", port, by_server ? "server" : "client", w->path.empty() ? "request not read completely" : w->path.c_str(),
                w->n_in, QML_CAST(double, now - w->t_us) / 1000.0);
    }
    w->t_us = 0;
}

//------------------------------------------------------------
//Func : conn_closed
//connection close callback: a running chat on it is cancelled; a request without a response is logged
//  in: conn — connection; arg — server
// out: none
//------------------------------------------------------------
void conn_closed(evhttp_connection * conn, void * arg)
{
    qml_server * s = QML_PTR_CAST(qml_server *, arg);
    conn_wait_log(s, conn);
    chat_t * c = nullptr;
    events_t * ev = nullptr;
    {
        std::lock_guard<std::mutex> g(s->mu);
        auto at = s->asst_by_conn.find(conn);
        if (at != s->asst_by_conn.end())
        {
            at->second->gone = true;              // freed when the engine is done with it (asst_wake)
            s->asst_by_conn.erase(at);
        }
        auto it = s->by_conn.find(conn);
        if (it != s->by_conn.end())
        {
            c = it->second;
            s->by_conn.erase(it);
        }
        auto et = s->ev_by_conn.find(conn);
        if (et != s->ev_by_conn.end())
        {
            ev = et->second;
            s->ev_by_conn.erase(et);
        }
    }
    if (c)
    {
        {
            std::lock_guard<std::mutex> lk(c->mu);
            if (!c->sent && !c->done)
                qml_log(QML_LOG_INFO, "server", "request chatcmpl-%llu session %s: the client left before the end (round %u)",
                        QML_CAST(unsigned long long, c->req_id0), c->res.id.session_id, c->rounds);
        }
        c->gone.store(true);
        c->conn = nullptr;
        qml_engine_cancel(s->e, c->req_id);
        if (c->paused.load())
            qml_engine_resume(s->e, c->req_id);
    }
    if (ev)
    {
        evhttp_send_reply_end(ev->req);          // detached request: freed here
        event_free(ev->timer);
        delete ev;
    }
}

#include "server/qml_server_media.inc"

#include "server/qml_server_calls.inc"

#include "server/qml_server_attach.inc"

#include "server/qml_server_tools.inc"

#include "server/qml_server_embed.inc"

#include "server/qml_server_knowledge.inc"

#include "server/qml_server_mcp.inc"

#include "server/qml_server_chat.inc"

#include "server/qml_server_control.inc"

#include "server/qml_server_admin.inc"

#include "server/qml_server_shared.inc"

#include "server/qml_server_sessions.inc"

#include "server/qml_server_video.inc"
#include "server/qml_server_image.inc"
#include "server/qml_server_music.inc"
#include "server/qml_server_monitor.inc"

//------------------------------------------------------------
//Func : conn_in
//bytes read from a connection: the first ones of a request start its conn_wait_t
//  in: info — bytes added; arg — conn_wait_t
// out: none
//------------------------------------------------------------
void conn_in(evbuffer *, const evbuffer_cb_info * info, void * arg)
{
    conn_wait_t * w = QML_PTR_CAST(conn_wait_t *, arg);
    if (!info->n_added)
        return;
    if (!w->t_us)
    {
        void * conn = nullptr;                                 // evhttp's callback argument is its connection
        bufferevent_getcb(w->bev, nullptr, nullptr, nullptr, &conn);
        if (!conn)
            return;
        w->t_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        w->n_in = 0;
        w->answered = false;
        w->path.clear();
        evhttp_connection_set_closecb(QML_PTR_CAST(evhttp_connection *, conn), conn_closed, w->io->srv);
    }
    w->n_in += info->n_added;
}

//------------------------------------------------------------
//Func : conn_out
//bytes of a response queued on a connection
//  in: info — bytes added; arg — conn_wait_t
// out: none
//------------------------------------------------------------
void conn_out(evbuffer *, const evbuffer_cb_info * info, void * arg)
{
    if (info->n_added)
        QML_PTR_CAST(conn_wait_t *, arg)->answered = true;
}

//------------------------------------------------------------
//Func : conn_bev
//makes an accepted connection's bufferevent (as evhttp does itself) with its conn_wait_t
//  in: base — event loop; arg — io loop
// out: bufferevent, owned by evhttp
//------------------------------------------------------------
bufferevent * conn_bev(event_base * base, void * arg)
{
    io_t * io = QML_PTR_CAST(io_t *, arg);
    bufferevent * bev = bufferevent_socket_new(base, -1, 0);
    if (!bev)
        return nullptr;
    conn_wait_t & w = io->waits[bev];
    w = conn_wait_t();
    w.io = io;
    w.bev = bev;
    evbuffer_add_cb(bufferevent_get_input(bev), conn_in, &w);
    evbuffer_add_cb(bufferevent_get_output(bev), conn_out, &w);
    return bev;
}

//------------------------------------------------------------
//Func : conn_answered
//request completion callback: the response is written, the connection waits for its next request
//  in: req — request; arg — io loop
// out: none
//------------------------------------------------------------
void conn_answered(evhttp_request * req, void * arg)
{
    io_t * io = QML_PTR_CAST(io_t *, arg);
    auto it = io->waits.find(evhttp_connection_get_bufferevent(evhttp_request_get_connection(req)));
    if (it != io->waits.end())
        it->second.t_us = 0;
}

//------------------------------------------------------------
//Func : handle
//request router (generic callback)
//  in: req — request; arg — io loop
// out: none
//------------------------------------------------------------
void handle(evhttp_request * req, void * arg)
{
    io_t * io = QML_PTR_CAST(io_t *, arg);
    qml_server * s = io->srv;
    const char * path0 = evhttp_uri_get_path(evhttp_request_get_evhttp_uri(req));
    char * dec = evhttp_uridecode(path0 ? path0 : "/", 0, nullptr);
    std::string path = dec ? dec : "/";
    free(dec);
    auto wt = io->waits.find(evhttp_connection_get_bufferevent(evhttp_request_get_connection(req)));
    if (wt != io->waits.end())
        wt->second.path = path;
    evhttp_request_set_on_complete_cb(req, conn_answered, io);
    const evhttp_cmd_type cmd = evhttp_request_get_command(req);
    // every answer: the API version, and for an allowed browser origin the CORS headers; a preflight
    // (OPTIONS) is answered here without authentication
    evkeyvalq * oh = evhttp_request_get_output_headers(req);
    evhttp_add_header(oh, "X-QML-API-Version", QML_API_VERSION);
    const std::string origin = header(req, "Origin");
    const bool cors = cors_allowed(s->p.cors_origin, origin);
    if (cors)
    {
        evhttp_add_header(oh, "Access-Control-Allow-Origin", origin.c_str());
        evhttp_add_header(oh, "Vary", "Origin");
        evhttp_add_header(oh, "Access-Control-Expose-Headers", QML_API_CORS_EXPOSE_HEADERS);
    }
    if (cmd == EVHTTP_REQ_OPTIONS)
    {
        if (cors)
        {
            evhttp_add_header(oh, "Access-Control-Allow-Methods", QML_API_CORS_METHODS);
            evhttp_add_header(oh, "Access-Control-Allow-Headers", QML_API_CORS_ALLOW_HEADERS);
            evhttp_add_header(oh, "Access-Control-Max-Age", "600");
        }
        evhttp_send_reply(req, cors ? 204 : 403, cors ? "No Content" : "Forbidden", nullptr);
        return;
    }
    if (path == QML_API_HEALTH)
        return send_json(req, 200, "{\"status\":\"ok\"}");
    if (path == QML_API_OPENAPI)
        return send_text(req, "application/yaml; charset=utf-8", std::string(k_openapi_yaml, sizeof k_openapi_yaml - 1));
    if (path == QML_API_OPENAPI_JSON)
        return openapi_json().empty() ? send_error(req, 500, "openapi.json: the built-in document could not be converted", "server_error")
                                      : send_json(req, 200, openapi_json());
    if (path == QML_API_DOCS)
        return send_text(req, "text/html; charset=utf-8", std::string(k_docs_html, sizeof k_docs_html - 1));
    if (s->stopping.load())
        return send_error(req, 503, "shutting down", "server_error");
    qml_principal_t who;
    std::string why;
    int auth = principal_of(s, req, &who, &why);
    if (auth)
        return send_error(req, auth, why.c_str(), auth == 401 ? "authentication_error" : auth == 403 ? "permission_error"
                                                                                                    : "invalid_request_error");
    const size_t vdl = strlen(QML_API_OAI_VIDEOS);
    if (path.compare(0, vdl, QML_API_OAI_VIDEOS) == 0 && (path.size() == vdl || path[vdl] == '/'))
        return handle_videos(s, req, who, path.substr(vdl), cmd);
    const size_t mdl = strlen(QML_API_QML_MUSIC);
    if (path.compare(0, mdl, QML_API_QML_MUSIC) == 0 && (path.size() == mdl || path[mdl] == '/'))
        return handle_music(s, req, who, path.substr(mdl), cmd);
    if (path == QML_API_OAI_IMAGES)
    {
        if (!s->p.image_dir[0])
            return send_error(req, 404, "this server has no image model (qml_serve --image-model)", "invalid_request_error");
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        return image_create(s, io, req, who);
    }
    if (!s->e)
    {
        // a video model's server: the Videos API, the Images API with an image model, the model list and the documents only
        if (path == QML_API_OAI_MODELS && cmd == EVHTTP_REQ_GET)
        {
            // each model with its request limits; a MiniMax-H3 folder also under the names of its two
            // transformers (minimax-h3-fl2va; minimax-h3-ref2va when the folder has transformer_ref/)
            const std::string lim = video_limits(s->video), tail = ",\"object\":\"model\",\"owned_by\":\"qml\",\"limits\":";
            std::string b = "{\"object\":\"list\",\"data\":[{\"id\":";
            qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
            b += tail + lim + "}";
            if (video_about(s->video).compare(0, 10, "MiniMax-H3") == 0)
            {
                b += ",{\"id\":\"minimax-h3-fl2va\"" + tail + lim + "}";
                if (lim.find("\"max_references\":0") == std::string::npos)
                    b += ",{\"id\":\"minimax-h3-ref2va\"" + tail + lim + "}";
            }
            if (s->p.image_dir[0])
            {
                uint32_t side = 0, rows = 0;
                image_limits(nullptr, &side, &rows);
                b += ",{\"id\":\"qwen-image\"" + tail + "{\"max_width\":" + std::to_string(side) + ",\"max_height\":" + std::to_string(side) +
                     ",\"max_rows\":" + std::to_string(rows) + ",\"max_n\":4,\"default_steps\":50}}";
            }
            if (s->p.music_dir[0])
            {
                uint32_t ms = 0;
                music_limits(&ms);
                b += ",{\"id\":\"ace-step-1.5\"" + tail + "{\"max_seconds\":" + std::to_string(ms) + ",\"default_steps\":50,\"sample_rate\":48000,\"channels\":2}}";
            }
            return send_json(req, 200, b + "]}");
        }
        if (path == QML_API_MONITOR && cmd == EVHTTP_REQ_GET)
            return handle_monitor(s, req, who);
        return send_error(req, 404, std::string("this server runs a video model: ") + QML_API_OAI_VIDEOS, "invalid_request_error");
    }
    if (path == QML_API_OAI_CHAT)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        // the body is parsed on a chat worker: this loop goes on receiving and sending
        return work_push(io, req, who, CJOB_CHAT, "");
    }
    if (path == QML_API_OAI_EMBEDDINGS)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        return handle_embeddings(io, req, who);
    }
    if (path == QML_API_OAI_COMPLETIONS)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        return handle_completions(io, req, who);
    }
    if (path == QML_API_VLA)
    {
        if (cmd != EVHTTP_REQ_GET)
            return send_error(req, 405, "GET required", "invalid_request_error");
        return handle_vla_info(s, req);
    }
    if (path == QML_API_VLA_ACTIONS)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        return handle_vla_actions(io, req, who);
    }
    if (path == QML_API_IMPORT)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        // on a chat worker: a long conversation takes minutes, and on the loop it held every other connection of that loop
        // and its own reply past the connection timeout
        return work_push(io, req, who, CJOB_IMPORT, "");
    }
    if (path == QML_API_CONTROL)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        return handle_control_post(s, req, who);
    }
    // diagnostics: tokenizer and chat template application without generating (llama.cpp / vLLM names and the QML paths)
    if (path == QML_API_TOKENIZE || path == "/tokenize" || path == QML_API_DETOKENIZE || path == "/detokenize" ||
        path == QML_API_APPLY_TEMPLATE || path == "/apply-template")
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        if (path == QML_API_TOKENIZE || path == "/tokenize")
            return handle_tokenize(s, req, who);
        if (path == QML_API_DETOKENIZE || path == "/detokenize")
            return handle_detokenize(s, req, who);
        return handle_apply_template(s, req, who);
    }
    // a health check that generates one token (SGLang /health_generate): the engine answers, not only the HTTP layer
    if (path == QML_API_HEALTH_GENERATE)
    {
        evbuffer * hb = evhttp_request_get_input_buffer(req);
        evbuffer_drain(hb, evbuffer_get_length(hb));
        static const char k_probe[] = "{\"prompt\":\"Hi\",\"max_tokens\":1,\"temperature\":0}";
        evbuffer_add(hb, k_probe, sizeof k_probe - 1);
        return handle_completions(io, req, who);
    }
    const size_t kl = strlen(QML_API_KNOWLEDGE);
    if (path.compare(0, kl, QML_API_KNOWLEDGE) == 0 && (path.size() == kl || path[kl] == '/'))
        return handle_knowledge(io, req, who, path.substr(kl), cmd);
    const size_t tl = strlen(QML_API_TRAIN_EXPERT);
    if (path.compare(0, tl, QML_API_TRAIN_EXPERT) == 0 && (path.size() == tl || path[tl] == '/'))
        return handle_train_expert(s, req, who, path.substr(tl), cmd);
    const size_t al = strlen(QML_API_ATTACHMENTS);
    if (path.compare(0, al, QML_API_ATTACHMENTS) == 0 && (path.size() == al || path[al] == '/'))
        return handle_attachments(s, req, who, path.substr(al), cmd);
    const size_t rl = strlen(QML_API_SHARED);
    if (path.compare(0, rl, QML_API_SHARED) == 0 && (path.size() == rl || path[rl] == '/'))
        return handle_shared_sessions(io, req, who, path.substr(rl), cmd);
    const std::string tlp = std::string(QML_API_TOOLS) + "/";
    if (path.compare(0, tlp.size(), tlp) == 0 && path.size() > tlp.size() + 5 && path.compare(path.size() - 5, 5, "/call") == 0)
    {
        if (cmd != EVHTTP_REQ_POST)
            return send_error(req, 405, "POST required", "invalid_request_error");
        const std::string name = path.substr(tlp.size(), path.size() - tlp.size() - 5);
        if (name.empty() || name.find('/') != std::string::npos)
            return send_error(req, 404, "unknown tools path", "invalid_request_error");
        return handle_tool_call(io, req, who, name);
    }
    const size_t mcl = strlen(QML_API_MCP_CONNECTIONS);
    if (path.compare(0, mcl, QML_API_MCP_CONNECTIONS) == 0 && (path.size() == mcl || path[mcl] == '/'))
        return handle_mcp_connections(s, req, who, path.substr(mcl), cmd);
    if (path == std::string(QML_API_KEK) + "/rewrap")
        return handle_kek_rewrap(io, req, who, cmd);
    const size_t apl = strlen(QML_API_APPROVALS);
    if (path.compare(0, apl, QML_API_APPROVALS) == 0 && (path.size() == apl || path[apl] == '/'))
        return handle_approvals(io, req, who, path.substr(apl), cmd);
    const size_t ql = strlen(QML_API_REQUESTS);
    if (path.compare(0, ql, QML_API_REQUESTS) == 0 && (path.size() == ql || path[ql] == '/'))
        return handle_requests(s, req, who, path.substr(ql), cmd);
    const std::string sp = QML_API_SESSION, tp = QML_API_TENANT, cp = std::string(QML_API_CONTROL) + "/";
    if (cmd == EVHTTP_REQ_DELETE && path.compare(0, sp.size(), sp) == 0 && path.find('/', sp.size()) == std::string::npos)
        return handle_session_delete(s, req, who, path.substr(sp.size()));
    if (cmd == EVHTTP_REQ_PUT && path.compare(0, sp.size(), sp) == 0 && path.find('/', sp.size()) == std::string::npos)
        return handle_session_title(s, req, who, path.substr(sp.size()));
    if (cmd == EVHTTP_REQ_POST && path.compare(0, sp.size(), sp) == 0 && path.size() > sp.size() + 5 &&
        path.compare(path.size() - 5, 5, "/fork") == 0)
        return work_push(io, req, who, CJOB_FORK, path.substr(sp.size(), path.size() - sp.size() - 5));   // copies as an import does
    if (cmd == EVHTTP_REQ_POST && path.compare(0, sp.size(), sp) == 0 && path.size() > sp.size() + 7 &&
        path.compare(path.size() - 7, 7, "/forget") == 0)
        return handle_session_forget(s, req, who, path.substr(sp.size(), path.size() - sp.size() - 7));
    if (cmd == EVHTTP_REQ_POST && path.compare(0, sp.size(), sp) == 0 && path.size() > sp.size() + 10 &&
        path.compare(path.size() - 10, 10, "/kv-import") == 0)
        return handle_session_kv_import(s, req, who, path.substr(sp.size(), path.size() - sp.size() - 10));
    if (path.compare(0, tp.size(), tp) == 0 && path.size() > tp.size() + 7 && path.compare(path.size() - 7, 7, "/policy") == 0)
        return handle_tenant_policy(s, req, who, path.substr(tp.size(), path.size() - tp.size() - 7), cmd);
    if (path.compare(0, tp.size(), tp) == 0 && path.find("/collab-formats", tp.size()) != std::string::npos)
    {
        // {t}/collab-formats[/{id}]
        const size_t cf = path.find("/collab-formats", tp.size());
        std::string rest = path.substr(cf + 15);
        if (!rest.empty() && rest[0] == '/')
            rest.erase(0, 1);
        if (rest.find('/') == std::string::npos)
            return handle_collab_formats(s, req, who, path.substr(tp.size(), cf - tp.size()), rest, cmd);
    }
    if (path.compare(0, tp.size(), tp) == 0 && path.size() > tp.size() + 6 && path.compare(path.size() - 6, 6, "/tools") == 0)
        return handle_tenant_tools(s, req, who, path.substr(tp.size(), path.size() - tp.size() - 6), cmd);
    if (cmd != EVHTTP_REQ_GET)
        return send_error(req, 405, "GET required", "invalid_request_error");
    if (path == QML_API_ME)
        return handle_me(s, req, who);
    if (path == QML_API_PROPS || path == QML_API_PROPS_COMPAT)
        return handle_props(s, req, who);
    if (path == QML_API_ENV)
        return handle_env(s, req, who);
    if (path == QML_API_LOAD)
        return handle_load(s, req, who);
    if (path == QML_API_MONITOR)
        return handle_monitor(s, req, who);
    if (path == QML_API_SESSIONS)
        return handle_session_list(s, req, who);
    if (path == QML_API_SEARCH)
        return handle_search(s, req, who);
    if (path == QML_API_OAI_MODELS)
    {
        std::string b = "{\"object\":\"list\",\"data\":[{\"id\":";
        qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
        b += ",\"object\":\"model\",\"owned_by\":\"qml\",\"max_model_len\":" + std::to_string(qml_engine_max_ctx(s->e)) + "}]}";
        return send_json(req, 200, b);
    }
    if (path == QML_API_METRICS)
    {
        std::vector<char> buf(1 << 20);
        int64_t n = qml_telemetry_prometheus(qml_engine_telemetry(s->e), &who, buf.data(), buf.size());
        if (n < 0)
            return send_status(req, QML_CAST(qml_status_t, n));
        if (who.role == QML_PRINCIPAL_ROOT || who.role == QML_PRINCIPAL_SERVICE)
        {
            const int64_t k = qml_bus_prometheus(qml_engine_bus(s->e), buf.data() + n, buf.size() - QML_CAST(size_t, n));
            if (k > 0)
                n += k;                                     // engine topics (depth, published, refused)
            // the store's disk: free and total bytes of its volume, session KV kept
            qml_store_t * st = qml_engine_store(s->e);
            struct statvfs fs;
            qml_store_stats_t ss;
            memset(&ss, 0, sizeof ss);
            st->ops->stats(st, &ss);
            if (statvfs(st->params.lmdb.path[0] ? st->params.lmdb.path : st->params.sqlite.path, &fs) == 0)
            {
                const unsigned long long fr = QML_CAST(unsigned long long, fs.f_bavail) * fs.f_frsize, tot = QML_CAST(unsigned long long, fs.f_blocks) * fs.f_frsize;
                const int k2 = snprintf(buf.data() + n, buf.size() - QML_CAST(size_t, n),
                                        "# HELP qml_store_disk_free_bytes free bytes of the store's volume\n# TYPE qml_store_disk_free_bytes gauge\n"
                                        "qml_store_disk_free_bytes %llu\n"
                                        "# HELP qml_store_disk_total_bytes size of the store's volume\n# TYPE qml_store_disk_total_bytes gauge\n"
                                        "qml_store_disk_total_bytes %llu\n"
                                        "# HELP qml_store_blob_bytes session KV bytes the store keeps\n# TYPE qml_store_blob_bytes gauge\n"
                                        "qml_store_blob_bytes %llu\n", fr, tot, QML_CAST(unsigned long long, ss.blob_bytes));
                if (k2 > 0 && QML_CAST(size_t, k2) < buf.size() - QML_CAST(size_t, n))
                    n += k2;
            }
        }
        evhttp_add_header(evhttp_request_get_output_headers(req), "Content-Type", "text/plain; version=0.0.4");
        evbuffer * b = evbuffer_new();
        evbuffer_add(b, buf.data(), QML_CAST(size_t, n));
        evhttp_send_reply(req, 200, "OK", b);
        evbuffer_free(b);
        return;
    }
    if (path == QML_API_EVENTS)
    {
        const uint64_t after = query_u64(req, "after", 0);
        if (query_u64(req, "once", 0))
        {
            std::vector<qml_tm_event_t> buf(1024);
            int32_t n = qml_telemetry_events(qml_engine_telemetry(s->e), &who, after, buf.data(), QML_CAST(int32_t, buf.size()));
            std::string b = "{\"events\":[";
            for (int32_t i = 0; i < n; i++)
                b += (i ? "," : "") + event_json(buf[QML_CAST(size_t, i)]);
            return send_json(req, 200, b + "]}");
        }
        events_t * ev = new events_t;
        ev->io = io;
        ev->req = req;
        ev->conn = evhttp_request_get_connection(req);
        ev->who = who;
        ev->after = after;
        ev->timer = evtimer_new(io->base, events_tick, ev);
        {
            std::lock_guard<std::mutex> g(s->mu);
            s->ev_by_conn[ev->conn] = ev;
        }
        evhttp_connection_set_closecb(ev->conn, conn_closed, s);
        evhttp_add_header(evhttp_request_get_output_headers(req), "Content-Type", "text/event-stream");
        evhttp_send_reply_start(req, 200, "OK");
        events_tick(-1, 0, ev);
        return;
    }
    if (path == QML_API_LOGS)
    {
        // the process' recent log: operators only (it names every tenant's sessions)
        if (who.role != QML_PRINCIPAL_ROOT && who.role != QML_PRINCIPAL_SERVICE)
            return send_error(req, 403, "the server log is for root and service principals", "permission_error");
        const std::string lv = query_text(req, "level");
        const int level = lv.empty() || lv == "info" ? QML_LOG_INFO : lv == "debug" ? QML_LOG_DEBUG : lv == "warn" ? QML_LOG_WARN
                        : lv == "error" ? QML_LOG_ERROR : -1;
        if (level < 0)
            return send_error(req, 400, "level: debug, info, warn or error", "invalid_request_error");
        const std::string module = query_text(req, "module");
        const uint64_t after = query_u64(req, "after", 0);
        if (query_u64(req, "once", 0))
        {
            const uint64_t lim = std::min<uint64_t>(std::max<uint64_t>(query_u64(req, "limit", 500), 1), 4096);
            std::vector<qml_log_line_t> v;
            const uint64_t last = qml_log_recent(after, level, module, QML_CAST(size_t, lim), &v);
            std::string b = "{\"lines\":[";
            for (size_t i = 0; i < v.size(); i++)
                b += (i ? "," : "") + log_line_json(v[i]);
            // next: the seq to pass as after= for the following page
            return send_json(req, 200, b + "],\"next\":" + std::to_string(v.size() == lim ? v.back().seq : last) + "}");
        }
        events_t * ev = new events_t;
        ev->io = io;
        ev->req = req;
        ev->conn = evhttp_request_get_connection(req);
        ev->who = who;
        ev->after = after;
        ev->logs = true;
        ev->log_level = level;
        ev->log_module = module;
        ev->timer = evtimer_new(io->base, events_tick, ev);
        {
            std::lock_guard<std::mutex> g(s->mu);
            s->ev_by_conn[ev->conn] = ev;
        }
        evhttp_connection_set_closecb(ev->conn, conn_closed, s);
        evhttp_add_header(evhttp_request_get_output_headers(req), "Content-Type", "text/event-stream");
        evhttp_send_reply_start(req, 200, "OK");
        events_tick(-1, 0, ev);
        return;
    }
    if (path.compare(0, cp.size(), cp) == 0)
        return handle_control_get(s, req, who, path.substr(cp.size()));
    if (path.compare(0, sp.size(), sp) == 0)
    {
        std::string key = path.substr(sp.size());
        const bool tm = key.size() > 10 && key.compare(key.size() - 10, 10, "/telemetry") == 0;
        if (tm)
            key.resize(key.size() - 10);
        const bool cost = key.size() > 5 && key.compare(key.size() - 5, 5, "/cost") == 0;
        if (cost)
            key.resize(key.size() - 5);
        const bool ex = key.size() > 7 && key.compare(key.size() - 7, 7, "/export") == 0;
        if (ex)
            key.resize(key.size() - 7);
        // {id}/messages (a page) or {id}/messages/{mid} (one message in parts)
        const size_t mp = key.find("/messages");
        const bool msgs = mp != std::string::npos && (key.size() == mp + 9 || key[mp + 9] == '/');
        std::string mid;
        if (msgs)
        {
            mid = key.size() > mp + 10 ? key.substr(mp + 10) : "";
            key.resize(mp);
        }
        qml_identity_t id;
        if (key.empty() || key.find('/') != std::string::npos || session_key(s, &who, key, &id) != QML_OK)
            return send_error(req, 400, "bad session id", "invalid_request_error");
        const bool own = !strncmp(who.tenant_id, id.tenant_id, QML_TENANT_ID_MAX) && !strncmp(who.user_id, id.user_id, QML_USER_ID_MAX);
        if ((ex || msgs) && !own)
        {
            // an admin reading another user's conversation: a stated reason, kept with an audit record
            const std::string reason = query_text(req, "reason");
            if (reason.empty() || reason.size() > 200)
                return send_error(req, 400, "another user's conversation: ?reason= (1..200 characters) required", "invalid_request_error");
            if (qml_engine_authorize(&who, &id) != QML_OK)
                return send_error(req, 403, "not allowed on this session", "permission_error");
            char k[QML_SESSION_ID_MAX + 300];
            qml_identity_format(&id, k, sizeof k);
            qml_log(QML_LOG_INFO, "audit", "admin read: %s::%s exported %s, reason: %s", who.tenant_id, who.user_id, k, reason.c_str());
            kn_audit(s, who, k, true, QML_AUDIT_ADMIN_READ);
        }
        if (msgs)
            return handle_session_messages(s, req, who, id, mid);
        if (ex)
        {
            // engine-neutral export: the turns as text (POST /v1/qml/import reads it back)
            std::string b = "{\"format\":\"qml-turns-1\",\"session\":";
            char k2[QML_SESSION_ID_MAX + 300];
            qml_identity_format(&id, k2, sizeof k2);
            qml_json_escape(b, k2, strlen(k2));
            b += ",\"turns\":[";
            qml_status_t r = qml_engine_export_turns(s->e, &who, &id, turn_json, &b);
            return r == QML_OK ? send_json(req, 200, b + "]}") : send_status(req, r);
        }
        if (cost)
            return session_cost(s, req, who, id);
        if (tm)
        {
            qml_tm_session_t t;
            qml_status_t r = qml_telemetry_get_session(qml_engine_telemetry(s->e), &who, &id, &t);
            return r == QML_OK ? send_json(req, 200, session_tm_json(t)) : send_status(req, r);
        }
        qml_session_meta_t m;
        qml_status_t r = qml_engine_session_info(s->e, &who, &id, &m);
        if (r != QML_OK)
            return send_status(req, r);
        uint8_t mode = 0;
        std::string match;
        rig_policy_get(s, id, mode, match);
        std::string b = meta_json(m);
        b.pop_back();                                            // the object's "}"
        return send_json(req, 200, b + ",\"rig\":" + rig_policy_json(mode, match) + "}");
    }
    if (path.compare(0, tp.size(), tp) == 0 && path.size() > tp.size() + 10 &&
        path.compare(path.size() - 10, 10, "/telemetry") == 0)
    {
        std::string tenant = path.substr(tp.size(), path.size() - tp.size() - 10);
        qml_tm_tenant_t t;
        qml_status_t r = qml_telemetry_get_tenant(qml_engine_telemetry(s->e), &who, tenant.c_str(), &t);
        if (QML_IS(r, QML_E_NOT_FOUND) && tenant.size() < sizeof t.tenant_id)
        {
            // no request of the tenant since the server started: its counters are zero (tenants have no registry, so a
            // tenant nobody used reads the same)
            memset(&t, 0, sizeof t);
            snprintf(t.tenant_id, sizeof t.tenant_id, "%s", tenant.c_str());
            r = QML_OK;
        }
        if (r != QML_OK)
            return send_status(req, r);
        char b[1024];
        snprintf(b, sizeof b,
                 "{\"tenant\":\"%s\",\"requests\":%llu,\"rejected\":%llu,\"tokens_in\":%llu,\"tokens_out\":%llu,"
                 "\"tokens_reused\":%llu,\"tokens_recomputed\":%llu,\"sessions_resident\":%u,\"queued\":%u,\"in_flight\":%u,"
                 "\"ttft_count\":%u,\"ttft_mean_ms\":%.3f}",
                 t.tenant_id, QML_CAST(unsigned long long, t.requests), QML_CAST(unsigned long long, t.rejected),
                 QML_CAST(unsigned long long, t.tokens_in), QML_CAST(unsigned long long, t.tokens_out), QML_CAST(unsigned long long, t.tokens_reused),
                 QML_CAST(unsigned long long, t.tokens_recomputed), t.sessions_resident, t.queued, t.in_flight, t.ttft.count,
                 t.ttft.count ? QML_CAST(double, t.ttft.sum_us) / 1000.0 / t.ttft.count : 0.0);
        return send_json(req, 200, b);
    }
    send_error(req, 404, "not found", "invalid_request_error");
}

//------------------------------------------------------------
//Func : io_main
//  in: io — loop
// out: none
//------------------------------------------------------------
void io_main(io_t * io)
{
    event_base_loop(io->base, EVLOOP_NO_EXIT_ON_EMPTY);
}
} // namespace

//------------------------------------------------------------
//Func : qml_server_params_default
//  in: p (out) — parameters
// out: none
//------------------------------------------------------------
void qml_server_params_default(qml_server_params_t * p)
{
    memset(p, 0, sizeof *p);
    p->max_body_bytes = 4u << 20;
    p->max_pending_bytes = 256u << 10;
    p->timeout_s = 300;
    p->port = 8080;
    p->n_io_threads = 2;
    p->tool_rounds = 4;
    p->file_inline_tokens = 4096;              // a message's document text is read when the message comes (engine inlines it)
    snprintf(p->bind_addr, sizeof p->bind_addr, "127.0.0.1");
    snprintf(p->model_name, sizeof p->model_name, "qml");
    snprintf(p->default_tenant, sizeof p->default_tenant, "default");
}

//------------------------------------------------------------
//Func : qml_server_create
//  in: e — engine; p — parameters; out (out) — server
// out: QML_OK, QML_ERR_IO, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_server_create(qml_engine_t * e, const qml_server_params_t * p, qml_server_t ** out)
{
    if (!out)
        return qml_error_set(QML_ERR_INVALID_ARG, "server: no place for the result");
    *out = nullptr;
    if ((!e && !(p && p->video_dir[0])) || !p)
        return qml_error_set(QML_ERR_INVALID_ARG, "server: %s", !p ? "no parameters" : "no engine");
    static std::once_flag once;
    std::call_once(once, [] { evthread_use_pthreads(); });
    qml_server * s = new (std::nothrow) qml_server;
    if (!s)
        return QML_ERR_NO_MEMORY;
    s->e = e;
    s->p = *p;
    if (s->p.price_file[0])
    {
        // prices of the cost API: a file that cannot be read or is not the three numbers stops the start
        std::string text;
        if (FILE * f = fopen(s->p.price_file, "rb"))
        {
            char b[1024];
            size_t n;
            while ((n = fread(b, 1, sizeof b, f)) > 0)
                text.append(b, n);
            fclose(f);
        }
        qml_json_t j;
        auto price = [&](const char * name, double * dst_out) {
            const qml_json_t * v = j.kind == qml_json_t::OBJ ? j.get(name) : nullptr;
            if (!v || v->kind != qml_json_t::NUM || !(v->num >= 0.0))
                return false;
            *dst_out = v->num;
            return true;
        };
        if (!qml_json_parse(text.data(), text.size(), &j, nullptr) || !price("in_per_mtok", &s->in_per_mtok) ||
            !price("out_per_mtok", &s->out_per_mtok) || !price("gpu_per_hour", &s->gpu_per_hour))
        {
            const qml_status_t pr = qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG),
                                                  "--price-file %s: a JSON object {in_per_mtok, out_per_mtok, gpu_per_hour} of numbers >= 0",
                                                  s->p.price_file);
            delete s;
            return pr;
        }
        s->priced = true;
    }
    if (s->p.mcp_config[0])
    {
        // tool servers: a configuration that cannot be read stops the start (the operator asked for them)
        FILE * f = fopen(s->p.mcp_config, "rb");
        std::string text;
        if (f)
        {
            char b[4096];
            size_t n;
            while ((n = fread(b, 1, sizeof b, f)) > 0)
                text.append(b, n);
            fclose(f);
        }
        std::vector<qml_mcp_server_cfg_t> cfg;
        std::string err;
        const qml_status_t cr = !f ? qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_IO), "cannot read %s", s->p.mcp_config)
                                   : qml_mcp_config_parse(text.data(), text.size(), &cfg, &err);
        if (cr != QML_OK)
        {
            if (f)
                qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "%s", err.c_str());
            delete s;
            return cr;
        }
        for (const qml_mcp_server_cfg_t & c : cfg)
            s->mcp_names.push_back(c.name);
        qml_mcp_open(cfg, &s->mcp);
    }
    if (s->p.image_gen)
    {
        // image__create on the model's generation layers, in place of an MCP server's image tool
        if (!s->mcp)
            qml_mcp_open({}, &s->mcp);
        qml_json_t d;
        qml_json_parse(k_image_tool, strlen(k_image_tool), &d, nullptr);
        qml_mcp_tool_t t;
        t.provider = "image", t.name = "create", t.exposed = qml_tool_norm_name("image", "create");
        t.description = d.get("description")->str, t.schema = *d.get("inputSchema"), t.annotations = *d.get("annotations");
        t.def_hash = qml_tool_def_hash(d);
        qml_mcp_add_local(s->mcp, t, [s](const std::string & args, std::string * text, bool * is_error, std::string * err,
                                         std::vector<qml_mcp_file_t> * files) {
            std::vector<qml_mcp_file_t> none;
            return image_create(s, args, text, is_error, err, files ? files : &none);
        });
    }
    // tool rounds run on these threads: MCP tools and the server's own (qml__search_chats, qml__read_attachment), so
    // also without --mcp-config (before, a call of an own tool on such a server waited for ever and held the stop)
    for (size_t i = 0; i < k_tool_workers; i++)
        s->tool_workers.emplace_back(tool_worker, s);
    // one chat worker per CPU (at least 4): requests arrive together, and a video request waits for its ffmpeg process
    const size_t n_chat_workers = std::max<size_t>(4, std::thread::hardware_concurrency());
    s->cw_long_max = n_chat_workers / 2;
    for (size_t i = 0; i < n_chat_workers; i++)
        s->chat_workers.emplace_back(chat_work, s);
    s->ix_th = std::thread(ix_worker, s);                     // reference index of attached files (RAG)
    if (e)
    {
        // reasoning markers of the model, from its chat template (llama.cpp detects the format the same way)
        const qml_model_base_t * m = qml_engine_model(e);
        const char * t = m && m->ops->chat_template ? m->ops->chat_template(QML_CONST_CAST(qml_model_base_t *, m)) : nullptr;
        // reasoning: the chat format's rule for this template (src/model/chat "reasoning"; by default harmony on
        // "<|channel|>", the Gemma 4 channel on "<|channel>thought", <think> on "</think>")
        // a rule without "contains" holds for a model without a template too (Mistral 5: "[THINK]")
        const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(qml_engine_chat(e), t);
        s->fam = !rr ? FAM_NONE : rr->style == "harmony" ? FAM_HARMONY : rr->style == "channel" ? FAM_CHANNEL : FAM_THINK;
        if (rr && rr->style != "harmony")
        {
            s->r_open = rr->open;
            s->r_close = rr->close;
        }
        s->gen_think = qml_engine_gen_think(e) != 0;
        // the model's recommended sampling (GGUF general.sampling.*) for requests that name none
        auto meta = [&](const char * key, double * v) {
            char b[64];
            return m && m->ops->get_meta_str && m->ops->get_meta_str(QML_CONST_CAST(qml_model_base_t *, m), key, b, sizeof b) == QML_OK &&
                   sscanf(b, "%lf", v) == 1;
        };
        double v;
        if (meta("general.sampling.temp", &v) && v >= 0 && v <= 2)
            s->def_temp = QML_CAST(float, v);
        if (meta("general.sampling.top_p", &v) && v > 0 && v <= 1)
            s->def_top_p = QML_CAST(float, v);
        if (meta("general.sampling.min_p", &v) && v >= 0 && v <= 1)
            s->def_min_p = QML_CAST(float, v);
        if (meta("general.sampling.top_k", &v) && v >= 0 && v <= 1000)
            s->def_top_k = QML_CAST(int32_t, v);
        qml_log(QML_LOG_INFO, "server", "sampling of requests that name none: temperature %.2f, top_p %.2f, min_p %.2f, top_k %d%s",
                QML_CAST(double, s->def_temp), QML_CAST(double, s->def_top_p), QML_CAST(double, s->def_min_p), s->def_top_k,
                s->def_top_k || s->def_top_p < 1.0f || s->def_min_p > 0.0f ? " (the model's general.sampling)" : "");
        // the chat format spec (src/model/chat) of the tokenizer: the answer's parser, whether tools are on (a format
        // with tools; for one whose calls the server reads only in some templates, one of its call markers in the
        // template; tools the template renders: the template writes them), the grammar of a forced call
        const qml_chat_spec_t * cs = t ? qml_engine_chat(e) : nullptr;
        bool marked = cs && cs->call_markers.empty();
        for (size_t i = 0; cs && i < cs->call_markers.size(); i++)
            marked = marked || strstr(t, cs->call_markers[i].c_str());
        // a syntax found from the template's own renders also marks a template whose calls the server reads
        s->syntax = qml_engine_call_syntax(e);
        marked = marked || (s->syntax && s->syntax->mode != qml_call_syntax_t::NONE);
        s->tools_ok = cs && cs->tools != "none" && marked && (cs->tools != "template" || qml_engine_template_tools(e));
        s->forced = cs && s->tools_ok ? cs->forced_call : "none";
        const std::string an = cs ? cs->answer : "none";
        // ergo_ctrl: the ChatML parser with Ergo's call tags (JSON {"name", "arguments"} between <ctrl3> and <ctrl4>); dsml: with
        // DeepSeek-V4.1's call block
        s->tkind = an == "harmony_channels" ? QML_TMPL_HARMONY : an == "llama3_json" ? QML_TMPL_LLAMA3
                 : an == "qwen_tag" || an == "ergo_ctrl" || an == "dsml" ? QML_TMPL_CHATML
                 : an == "channel_or_tag" && s->tools_ok   ? QML_TMPL_JINJA : QML_TMPL_NONE;
        if (an == "ergo_ctrl")
        {
            s->call_open = "<ctrl3>";
            s->call_close = "<ctrl4>";
        }
        if (an == "dsml")
        {
            s->call_open = "<｜DSML｜ calls>";             // DeepSeek-V4.1: the block of every call (dsml_calls)
            s->call_close = "</｜DSML｜ calls>";
        }
    }
    {
        // key mode without any key checks nothing: allowed only where nothing but this host can connect
        const std::string ba = s->p.bind_addr[0] ? s->p.bind_addr : "127.0.0.1";
        const bool loopback = ba.compare(0, 4, "127.") == 0 || ba == "::1" || ba == "localhost";
        const bool key_on = s->p.auth_modes ? (s->p.auth_modes & (1u << QML_AUTH_KEY)) != 0 : s->p.auth_mode == QML_AUTH_KEY;
        const char * kf = s->p.auth_modes && s->p.api_key_file[0] ? s->p.api_key_file : s->p.auth_mode == QML_AUTH_KEY ? s->p.auth_file : "";
        if (key_on && !s->p.api_key[0] && !kf[0] && !loopback)
        {
            delete s;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG),
                                 "auth key without an API key on %s: give --api-key-file (or bind 127.0.0.1)", ba.c_str());
        }
        // key authentication alone with no key on loopback, identity headers not trusted (those name many users): one local
        // user (tool servers usable without a tool policy)
        const bool key_only = s->p.auth_modes ? s->p.auth_modes == (1u << QML_AUTH_KEY) : s->p.auth_mode == QML_AUTH_KEY;
        s->tools_local = key_only && !s->p.api_key[0] && !kf[0] && loopback && !s->p.trust_identity_headers;
    }
    {
        qml_auth_config_t ac;
        ac.mode = s->p.auth_mode;
        ac.trust_headers = s->p.trust_identity_headers != 0;
        ac.api_key = s->p.api_key;
        ac.file = s->p.auth_file;
        ac.issuer = s->p.jwt_issuer;
        ac.audience = s->p.jwt_audience;
        ac.default_tenant = s->p.default_tenant;
        std::string err;
        if (!s->p.auth_modes)
        {
            if (!qml_auth_create(ac, &s->auth, &err))
            {
                delete s;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "authentication: %s", err.c_str());
            }
        }
        else
        {
            // one verifier per mode on; a mode's file is its own option, or auth_file for auth_mode
            int n_nonkey = 0;
            for (int m = QML_AUTH_JWT; m <= QML_AUTH_GATEWAY; m++)
                n_nonkey += (s->p.auth_modes >> m) & 1;
            for (int m = QML_AUTH_KEY; m <= QML_AUTH_GATEWAY; m++)
            {
                if (!((s->p.auth_modes >> m) & 1))
                    continue;
                qml_auth_config_t mc = ac;
                mc.mode = m;
                const char * own = m == QML_AUTH_KEY ? s->p.api_key_file : m == QML_AUTH_JWT ? s->p.jwks_file : s->p.gateway_secret_file;
                mc.file = own[0] ? own : (m == s->p.auth_mode && (m == QML_AUTH_KEY || n_nonkey == 1)) ? s->p.auth_file : "";
                if (m != QML_AUTH_KEY && mc.file.empty())
                    err = std::string(auth_name(m)) + ": no file (--jwks-file / --gateway-secret-file)";
                else if (qml_auth_create(mc, &s->auth_by[m], &err))
                    err.clear();
                if (!err.empty())
                {
                    delete s;
                    return qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "authentication %s: %s", auth_name(m), err.c_str());
                }
            }
            s->auth = s->auth_by[s->p.auth_mode];
            if (!s->auth)
                for (qml_auth * x : s->auth_by)
                    if (!s->auth)
                        s->auth = x;
        }
    }
    if (s->p.video_dir[0])
    {
        // the video model, loaded before the port opens (its experts, LoRA, text encoder and VAE on its GPUs)
        const auto t0 = std::chrono::steady_clock::now();
        const std::string why = video_open(s->p.video_dir, &s->video);
        if (!why.empty())
        {
            delete s;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "video model %s: %s", p->video_dir, why.c_str());
        }
        qml_log(QML_LOG_INFO, "video", "%s loaded in %.1f s: %s", p->video_dir,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), video_about(s->video).c_str());
        s->vj_th = std::thread(video_worker, s);
        if (s->p.image_dir[0])
            s->ij_th = std::thread(image_worker, s);
        if (s->p.music_dir[0])
            s->mj_th = std::thread(music_worker, s);
    }
    else if (s->p.music_dir[0])
    {
        // beside a language model: opened now, so a GPU without room for it is known before the port opens
        const std::string why = music_open(s->p.music_dir, s->p.music_device, &s->music);
        if (!why.empty())
        {
            delete s;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "music model %s on GPU %d: %s", p->music_dir, p->music_device, why.c_str());
        }
        qml_log(QML_LOG_INFO, "music", "%s opened on GPU %d", s->p.music_dir, s->p.music_device);
        s->mj_th = std::thread(music_worker, s);
    }
    mon_start(s);
    if (!s->p.n_io_threads)
        s->p.n_io_threads = 1;
    if (!s->p.max_pending_bytes)
        s->p.max_pending_bytes = 256u << 10;
    sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons(p->port);
    if (inet_pton(AF_INET, p->bind_addr[0] ? p->bind_addr : "127.0.0.1", &a.sin_addr) != 1)
    {
        delete s;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_INVALID_ARG), "bind address %s", p->bind_addr);
    }
    s->fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    int one = 1;
    setsockopt(s->fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (p->sock_sndbuf)
        setsockopt(s->fd, SOL_SOCKET, SO_SNDBUF, &p->sock_sndbuf, sizeof p->sock_sndbuf);   // inherited by accepted sockets
    if (s->fd < 0 || bind(s->fd, QML_PTR_CAST(sockaddr *, &a), sizeof a) != 0 || listen(s->fd, 1024) != 0)
    {
        qml_status_t r = qml_error_set(QML_ERR_MAKE(QML_MOD_SERVER, QML_E_IO), "bind %s:%u: %s", p->bind_addr, p->port,
                                       strerror(errno));
        if (s->fd >= 0)
            close(s->fd);
        delete s;
        return r;
    }
    evutil_make_socket_nonblocking(s->fd);
    socklen_t al = sizeof a;
    getsockname(s->fd, QML_PTR_CAST(sockaddr *, &a), &al);
    s->port = ntohs(a.sin_port);
    for (uint16_t i = 0; i < s->p.n_io_threads; i++)
    {
        io_t * io = new io_t;
        io->srv = s;
        io->base = event_base_new();
        io->http = evhttp_new(io->base);
        evhttp_set_max_body_size(io->http, s->p.max_body_bytes);
        evhttp_set_timeout(io->http, QML_CAST(int, s->p.timeout_s));
        evhttp_set_allowed_methods(io->http, EVHTTP_REQ_GET | EVHTTP_REQ_POST | EVHTTP_REQ_PUT | EVHTTP_REQ_DELETE |
                                                 EVHTTP_REQ_HEAD | EVHTTP_REQ_PATCH | EVHTTP_REQ_OPTIONS);   // 405 in handle()
        evhttp_set_gencb(io->http, handle, io);
        evhttp_set_bevcb(io->http, conn_bev, io);
        evhttp_accept_socket(io->http, dup(s->fd));       // each listener closes its own descriptor
        s->io.push_back(io);
    }
    for (io_t * io : s->io)
        io->th = std::thread(io_main, io);
    for (int i = 0; i < QML_ENV_COUNT; i++)                      // the switches set for this process (GET QML_API_ENV)
        if (const char * v = qml_env_get(QML_CAST(qml_env_id_t, i)))
            qml_log(qml_env_desc(QML_CAST(qml_env_id_t, i))->kind == QML_ENV_DIAGNOSIS ? QML_LOG_WARN : QML_LOG_INFO, "server", "env %s=%s%s",
                    qml_env_desc(QML_CAST(qml_env_id_t, i))->name, v, qml_env_desc(QML_CAST(qml_env_id_t, i))->kind == QML_ENV_DIAGNOSIS ? " (diagnosis)" : "");
    // a VLA policy of its own (qml_serve --vla DIR: a flow matching policy), else a VLA model
    // (OpenVLA): its vision part and action head next to the language model the engine runs
    if (s->p.train_expert_dir[0])
    {
        const qml_status_t ts = qml_train_expert_open(s->p.train_expert_dir, &s->te);
        if (ts != QML_OK)
            qml_log(QML_LOG_WARN, "train_expert", "%s: work records off (%s)", s->p.train_expert_dir, qml_last_error_detail());
        else
            qml_log(QML_LOG_INFO, "train_expert", "work records in %s", s->p.train_expert_dir);
    }
    if (s->p.vla_dir[0])
    {
        const qml_status_t vs = qml_vla_create(s->p.vla_dir, 0, &s->vla);
        if (vs != QML_OK)
            qml_log(QML_LOG_WARN, "vla", "%s: no action API (%s)", s->p.vla_dir, qml_last_error_detail());
    }
    else if (const qml_model_base_t * mb = e ? qml_engine_model(e) : nullptr)
    {
        const qml_status_t vs = qml_vla_create(mb->path, 0, &s->vla);
        if (vs != QML_OK)
            qml_log(QML_IS(vs, QML_E_UNSUPPORTED) ? QML_LOG_DEBUG : QML_LOG_WARN, "vla", "%s: no action API (%s)", mb->path, qml_last_error_detail());
    }
    *out = s;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_server_port
//  in: s — server
// out: bound TCP port
//------------------------------------------------------------
uint16_t qml_server_port(const qml_server_t * s)
{
    return s->port;
}

//------------------------------------------------------------
//Func : qml_server_destroy
//  in: s — server (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_server_destroy(qml_server_t * s)
{
    if (!s)
        return;
    s->stopping.store(true);
    mon_stop(s);                                                // the monitor's thread ends, its samples are freed
    {
        std::lock_guard<std::mutex> g(s->mu);                   // embeddings waiting their turn end with 503
    }
    s->cv.notify_all();
    {
        // tool workers finish the round they run (its chat ends as cancelled) and stop
        std::lock_guard<std::mutex> g(s->tw_mu);
        s->tw_stop = true;
        s->tw_cv.notify_all();
    }
    {
        // chat workers answer what still waits (503) and stop; the loops run until they have
        std::lock_guard<std::mutex> g(s->cw_mu);
        s->cw_stop = true;
        s->cw_cv.notify_all();
    }
    for (std::thread & t : s->chat_workers)
        t.join();
    s->chat_workers.clear();
    // running chats: cancel and wait for their on_done (the loops still run and free them)
    {
        std::unique_lock<std::mutex> g(s->mu);
        for (chat_t * c : s->chats)
            if (c->req_id)
            {
                qml_engine_cancel(s->e, c->req_id);
                qml_engine_resume(s->e, c->req_id);
            }
        for (asst_t * a : s->assts)
            if (a->req_id)
                qml_engine_cancel(s->e, a->req_id);
        s->cv.wait_for(g, std::chrono::seconds(30), [&] { return s->chats.empty() && !s->n_emb && s->assts.empty(); });
    }
    for (io_t * io : s->io)
        event_base_loopexit(io->base, nullptr);
    for (io_t * io : s->io)
    {
        io->th.join();
        evhttp_free(io->http);
        event_base_free(io->base);
        delete io;
    }
    for (auto & kv : s->ev_by_conn)
    {
        event_free(kv.second->timer);
        delete kv.second;
    }
    close(s->fd);
    delete s;                                                  // tool workers and tool servers stop with it
}
