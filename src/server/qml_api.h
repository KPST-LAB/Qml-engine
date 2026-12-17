// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_api.h — the HTTP API of qml_serve, in two parts (docs/manual/api.md has examples)
//
//   1. OpenAI-compatible (any OpenAI client, e.g. Open WebUI): /v1/models, /v1/chat/completions,
//      /v1/completions, /v1/embeddings. Standard requests and answers; QML adds an optional "qml"
//      object to answers and reads a few optional members / headers (marked "QML extension").
//   2. QML API (/v1/qml/...): what the OpenAI API has no place for — identity, sessions, reference
//      data, chat settings, tenant administration, operations. A QML chat app or an admin console
//      is built on it; an OpenAI client does not need it.
//
// Every request is authenticated first (security/qml_auth.h: API key, JWT or signed gateway
// headers) and carries a principal: role user / tenant (tenant admin) / service / root. Errors are
// OpenAI-shaped: {"error": {"message", "type", "code"}} with 400 / 401 / 403 / 404 / 405 / 409 /
// 429 / 5xx. Paths below are the only routes; the router (server/qml_server.cpp) uses these names.

#ifndef QML_API_H
#define QML_API_H

//------------------------------------------------------------
//Func : QML_API_VERSION
//version of the QML API (this file): every answer carries it in X-QML-API-Version and /v1/qml/me
//reports it. A change that breaks a client raises it; added members and routes do not.
//------------------------------------------------------------
#define QML_API_VERSION "1"

//------------------------------------------------------------
//Func : QML_API_CORS_HEADERS
//CORS (qml_serve --cors-origin): headers a browser may send and read
//------------------------------------------------------------
#define QML_API_CORS_ALLOW_HEADERS  "Authorization, Content-Type, X-QML-Session, X-QML-Knowledge, X-QML-Chat-Id, X-QML-Encrypt"
#define QML_API_CORS_EXPOSE_HEADERS "X-QML-Session, X-QML-API-Version, Retry-After"
#define QML_API_CORS_METHODS        "GET, POST, PUT, PATCH, DELETE, OPTIONS"

//============================================================
// 0. liveness and the API document (no authentication)
//============================================================

//------------------------------------------------------------
//Func : QML_API_HEALTH
//GET -> {"status": "ok"}
//------------------------------------------------------------
#define QML_API_HEALTH "/health"

//------------------------------------------------------------
//Func : QML_API_OPENAPI
//GET -> docs/qml-openapi.yaml (embedded at build time), application/yaml
//------------------------------------------------------------
#define QML_API_OPENAPI "/openapi.yaml"

//------------------------------------------------------------
//Func : QML_API_OPENAPI_JSON
//GET -> the same document as JSON (converted by the server at its first request), application/json
//------------------------------------------------------------
#define QML_API_OPENAPI_JSON "/openapi.json"

//------------------------------------------------------------
//Func : QML_API_DOCS
//GET -> the qml API reference page for /openapi.json (no external resource)
//------------------------------------------------------------
#define QML_API_DOCS "/docs"

//============================================================
// 1. OpenAI-compatible
//============================================================

//------------------------------------------------------------
//Func : QML_API_OAI_MODELS
//GET -> {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "qml"}]}
//------------------------------------------------------------
#define QML_API_OAI_MODELS "/v1/models"

//------------------------------------------------------------
//Func : QML_API_OAI_CHAT
//POST OpenAI chat completion (messages, stream, tools, response_format, n, stop, logprobs, ...).
//Standard clients send the whole message list; QML continues the session holding those messages
//(prefix caching, KV reused). QML extensions:
//  "session_id" / X-QML-Session — continue that session; send only the new message (a QML chat app)
//  "knowledge" / X-QML-Knowledge — reference collections for this turn (else the chat's settings)
//  "chat_id" / X-QML-Chat-Id (X-OpenWebUI-Chat-Id) — whose chat settings apply
//  "encrypt" / X-QML-Encrypt: 1 — a new session with the encryption option
//  "reasoning_format" — llama.cpp's (auto / none)
//answer: the OpenAI object plus "qml": {session_id, session_key, context_tokens, restored_tokens,
//prefill_tokens, archived_tokens, injected_tokens, knowledge_records, resident, restore_path,
//queue_ms, restore_ms, ttft_ms, decode_ms}; header X-QML-Session
//------------------------------------------------------------
#define QML_API_OAI_CHAT "/v1/chat/completions"

//------------------------------------------------------------
//Func : QML_API_OAI_COMPLETIONS
//POST OpenAI text completion: a raw prompt, nothing stored (no session, no RIG)
//------------------------------------------------------------
#define QML_API_OAI_COMPLETIONS "/v1/completions"

//------------------------------------------------------------
//Func : QML_API_OAI_EMBEDDINGS
//POST {input, encoding_format} with the engine's embedding model (qml_serve --embed-model); 501 without
//------------------------------------------------------------
#define QML_API_OAI_EMBEDDINGS "/v1/embeddings"

//------------------------------------------------------------
//Func : QML_API_OAI_VIDEOS
//OpenAI's Videos API on a video model folder (qml_serve --model DIR with Wan2.2 T2V-A14B): POST (create a job: prompt, model,
//seconds, size; vLLM-Omni's negative_prompt, seed, num_inference_steps, num_frames, fps, width, height), GET (list),
//GET / DELETE /{id}, GET /{id}/content (the MP4); 404 on a language model's server
//------------------------------------------------------------
#define QML_API_OAI_VIDEOS "/v1/videos"
#define QML_API_QML_MUSIC "/v1/audio/music"               // a music model beside a video model (qml_serve --music-model)
#define QML_API_OAI_IMAGES "/v1/images/generations"   // an image model beside a video model (qml_serve --image-model)

//============================================================
// 2. QML API
//============================================================

//------------------------------------------------------------
//Func : QML_API_ME
//GET -> the caller only, for a client to shape its screens:
//{"tenant", "user", "agent", "role": "user|tenant|service|root",
// "can": {"manage_tenant", "manage_all", "knowledge_system", "knowledge_task", "operations"},
// "tools": [{"name", "provider", "description", "default", "kind": "builtin|mcp"}]}: the server tools the caller's chats
// can use (MCP tools the tenant's tool policy allows, "default" = on when a request names no server_tools; the server's
// own qml__ tools). The server's properties are QML_API_PROPS (2026-10-11: the "server" member was removed)
//any principal
//------------------------------------------------------------
#define QML_API_ME "/v1/qml/me"

//------------------------------------------------------------
//Func : QML_API_PROPS / QML_API_PROPS_COMPAT
//GET -> the server's properties, the same for every caller; QML_API_PROPS_COMPAT is llama.cpp's path with the same body:
//{"default_generation_settings": {"n_ctx"}, "total_slots", "model_path" (the model's name), "model_alias",
// "chat_template", "modalities": {"vision", "audio"}, "build_info", "is_sleeping", "api_version", "model", "auth", "auth_modes",
// "call_syntax", "embedding", "knowledge", "encryption", "ocr"}
//any principal
//------------------------------------------------------------
#define QML_API_PROPS        "/v1/qml/props"
#define QML_API_PROPS_COMPAT "/props"

//------------------------------------------------------------
//Func : QML_API_SESSIONS
//GET ?before=&limit=&user=&tenant= -> {"sessions": [{"id", "title", "agent", "tokens", "created", "updated", "encrypted"}],
//"next_before"}: the caller's chats, most recently updated first (page with next_before);
//user= another user of the caller's tenant (tenant admins), tenant= another tenant (root)
//------------------------------------------------------------
#define QML_API_SESSIONS "/v1/qml/sessions"

//------------------------------------------------------------
//Func : QML_API_SESSION
//sessions of the caller ("/v1/qml/sessions/{id}", id = the session number of X-QML-Session):
//  GET {id}            -> session info (title, tokens, version, segments, lock, encrypted, dates)
//  PUT {id}            {"title"} -> renames the chat (a chat is titled with its first user message)
//  GET {id}/telemetry  -> its counters (turns, tokens, reuse, restores, times)
//  GET {id}/cost       -> {"session_id", "tokens_in", "tokens_out", "gpu_seconds", "cost"}: the session's usage record since
//                         it began (kept in the store) and its cost at the prices of --price-file (null without the file)
//  GET {id}/export     -> {"format": "qml-turns-1", "session", "turns": [{role, text, ...}]} (history for a UI)
//  DELETE {id}         -> 202 {"cmd_id", "command": "delete", "status": "pending"}: KV, segments, token log,
//                         RIG rows and keys of the session are removed (poll QML_API_CONTROL/{cmd_id})
//  POST {id}/forget    {"turns": [i, ...]} -> {"session_id", "forgotten", "from_pos"}: those turns (indices of
//                         {id}/export) leave the log, archive and RIG index; the KV is recomputed from the first
//                         of them (409 while a request of the session runs, 400 for a system turn)
//the session's user, or tenant / root for sessions of their tenant
//------------------------------------------------------------
#define QML_API_SESSION "/v1/qml/sessions/"

//------------------------------------------------------------
//Func : QML_API_IMPORT
//POST {"format": "qml-turns-1", "turns": [...], "rig"?: true} -> a new session holding those turns (the export above);
//"rig": the question / answer pairs also join the conversation memory, as finished turns do ("indexed": pairs)
//------------------------------------------------------------
#define QML_API_IMPORT "/v1/qml/import"

//------------------------------------------------------------
//Func : QML_API_KNOWLEDGE
//reference data, "/v1/qml/knowledge" +
//  /collections                      GET list (can_refer / can_write / can_manage), POST create {id, layer, name, ...}
//  /collections/{id}                 GET, DELETE                       (?tenant= another tenant's, root)
//  /collections/{id}/members         GET                               (task collections)
//  /collections/{id}/members/{user}  PUT {write}, DELETE
//  /collections/{id}/records         GET ?after=&limit=, POST {records: [{text, source, title}], chunk_chars},
//                                    DELETE ?source=
//  /collections/{id}/records/{rec}   GET (text), DELETE
//  /collections/{id}/files           POST a file (?source= &title= &chunk_chars= &replace=true; raw body or
//                                    multipart/form-data): txt / md / csv / json / html / docx / pptx / xlsx,
//                                    pdf with qml_serve --pdf-tool; 400 damaged, 413 too large, 415 format
//  /settings                         GET ?chat_id=, PUT {chat_id, collections, rig}: what a chat refers to
//  /log                              GET ?collection=&after=&limit= -> {"changes": [{seq, t_us, actor, action, collection,
//                                    detail}], "next"}: the change log (tenant administrators: their tenant's; root: all)
//  /agents/{agent}                   GET, PUT {collections, rig} (tenant administrators), DELETE: an agent's default
//                                    (its chats without a setting of their own; before the user's default)
//                                    (chat_id "" = the caller's default), rig = RIG on / off
//  /search                           POST {query, collections | chat_id, k} -> the block a turn would get
//create / members: tenant admins (system "*" = root); records: managers and task members with write;
//refer: system = every user of the tenant, task = members, user = the owner (admins: their tenant)
//------------------------------------------------------------
#define QML_API_KNOWLEDGE "/v1/qml/knowledge"
//------------------------------------------------------------
//Func : QML_API_TRAIN_EXPERT
//work records for training data (qml_serve --train-expert-dir, else 501), "/v1/qml/train-expert" +
//  /units                            POST {kind, source, title?, session_ids?, start_ms?, meta?}, GET ?from_ms=&to_ms=&source=
//                                    &kind=&after=&limit= (own units; tenant administrators and services: the tenant's)
//  /units/{id}                       GET
//  /units/{id}/rows                  POST {rows: [{t_ms, kind, source?, values?, blob?, blob_type?}]} (append, open unit),
//                                    GET ?from_ms=&to_ms=&kind=&after=&limit= (time order)
//  /units/{id}/end                   POST {status, end_ms?, judgment?}
//  /blobs/{sha256}                   PUT the bytes (their SHA-256), GET
//  /signals                          GET, PUT {signals: [{name, unit?, type, rate_hz?}]} (tenant administrators)
//------------------------------------------------------------
#define QML_API_TRAIN_EXPERT "/v1/qml/train-expert"
#define QML_API_VLA "/v1/qml/vla"                         // GET: VLA model settings
#define QML_API_VLA_ACTIONS "/v1/qml/vla/actions"         // POST: one action from an image and an instruction

//------------------------------------------------------------
//Func : QML_API_SEARCH
//GET ?q=&limit= -> {"results": [{session_id, title, turn, created, text}]}: the caller's conversations by
//words, best first (the RIG index: needs qml_serve --embed-model; sessions with the
//encryption option are not indexed)
//Sessions also take POST QML_API_SESSION{id}/fork {"turns": N} -> 201 {session_id, from, turns}: a new
//session of the caller with the first N turns (edit a message / regenerate an answer: fork before it,
//then send the message with the new session_id)
//------------------------------------------------------------
#define QML_API_SEARCH "/v1/qml/search"

//------------------------------------------------------------
//Func : QML_API_ATTACHMENTS
//files attached to chats (engine/attach/qml_attach.h), the caller's own:
//  POST ?name=&chat_id= body = the file (Content-Type) or multipart/form-data -> 201 {id, name, type, bytes,
//       sha256} (the same bytes again: the same attachment)
//  GET ?chat_id=&limit= -> {"attachments": [...]}, newest first
//  GET /{id} -> the row; GET /{id}/content -> the bytes; DELETE /{id}
//A chat message refers to one as a content part {"type": "file", "file": {"file_id": "att_..."}}; image_url
//parts with data: URLs and file parts with file_data are stored the same way. The model reads one with the
//server tool qml__read_attachment (documents: text extraction; images / scanned PDFs: the OCR tool server).
//------------------------------------------------------------
#define QML_API_ATTACHMENTS "/v1/qml/attachments"

//------------------------------------------------------------
//Func : QML_API_SHARED
//shared sessions (engine/shared/qml_shared_session.h): participants (user, agent) share what they post, never their sessions
//  POST {id?, kind: agents|group, name, policy: {history: all|since_join, budget, max_peers, mode: G1|G2}} -> 201 shared session
//  GET -> {"shared sessions": [...]} (participants: their shared sessions; tenant administrators / root: every shared session of the tenant)
//  GET /{id} -> the shared session with "members"; PUT /{id} {version, name?, policy?} (owner); DELETE /{id} (owner, admins)
//  PUT /{id}/members/{user}[:{agent}] {role: observer|agent|member|admin}; DELETE the same (owner / admins
//      below their role; a member for its own agents; anyone for itself)
//  POST /{id}/records {kind?, text} -> 201 record; GET /{id}/records?after=&limit= (participants)
//  GET /{id}/log (owner, admins, tenant administrators); GET /{id}/events?after= -> server-sent events, one
//      record per event, "event: closed" when the caller is no longer a participant
//A chat turn takes "shared_session_id" (and "shared_kind") in the body or X-QML-Shared-Session: the records the session has not
//received are put in front of the question (qml.shared_records in the reply counts them)
//------------------------------------------------------------
#define QML_API_SHARED "/v1/qml/shared-sessions"

//------------------------------------------------------------
//Func : QML_API_TENANT
//tenant administration, "/v1/qml/tenants/{tenant}" +
//  /policy     GET -> the stored policy (or the defaults, "stored": false);
//              PUT {max_sessions, max_resident_slots, max_ctx, max_rps, weight, share_scope: none|tenant|global,
//                   encrypt_at_rest, retrieval_enabled, max_store_bytes, max_tokens, max_n, max_grammar_bytes,
//                   grammar_ms} (members left out keep their value; 0 = no cap);
//              the engine applies it from the tenant's next request
//  /telemetry  GET -> the tenant's counters (requests, tokens in / out / reused, TTFT, resident sessions)
//  /tools      GET -> {"stored", "policy"}; PUT the tool policy (engine/tools/qml_tool_gate.h: enforce,
//              require_token, budget {per_turn, per_session}, default_risk, token_ttl_s, rules [{effect
//              allow|approve|deny, role, agent, provider, tool, max_risk}], tools [{name, provider, risk, egress,
//              sensitive, idempotent, args {name: {kind path|url, allow [...]}}}]) -> the stored document;
//              DELETE -> no policy (tools served as llama.cpp does). Applies within 10 s on every server.
//tenant admins for their own tenant, root for any
//------------------------------------------------------------
#define QML_API_TENANT "/v1/qml/tenants/"

//------------------------------------------------------------
//Func : QML_API_CONTROL
//operations on sessions through the store's control plane (any engine process may run them):
//  POST {"command": prewarm|purge_cache|backup_now|delete|sweep_blobs|compact|copy_session|migrate|
//        export_qsf|import_qsf|restore, "session_id", "dest_session_id"?} -> 202 {"cmd_id", "status": "pending"}
//  GET /v1/qml/control/{cmd_id} -> {"status": pending|claimed|done|failed, "result", "error"?}
//users: delete of their own sessions; tenant / service / root: the rest (sweep_blobs: service / root)
//------------------------------------------------------------
#define QML_API_CONTROL "/v1/qml/control"

//------------------------------------------------------------
//Func : QML_API_EVENTS
//GET ?after=N -> server-sent events of the telemetry ring (restores, evictions, rejections, TAWT, ...)
//scoped to the caller (users: their sessions; tenant: the tenant; root / service: all)
//------------------------------------------------------------
#define QML_API_EVENTS "/v1/qml/events"

//------------------------------------------------------------
//Func : QML_API_LOAD
//GET -> {t_us, state: ok|draining, api_version, model {id, ctx, embedding}, slots {total, busy}, queued,
//background {queued, running, max}, kv {pages_total, pages_free}, gpu {mem_total, mem_used}}: this engine's load from
//in-memory counters (no store access), for qml-router choosing among engines (polled about every second). The numbers
//are those /metrics exports (qml_engine_queue_depth, qml_engine_slots, qml_engine_background). service and root only
//------------------------------------------------------------
#define QML_API_LOAD "/v1/qml/load"

//------------------------------------------------------------
//Func : QML_API_MONITOR
//GET -> {t_us, started_us, period_ms, api_version, build {sm}, model {id, kind: text|video},
//host {cores, cpu_percent, memory_total_gb, memory_available_gb, swap_total_gb, swap_used_gb, disk_read_mb_s, disk_write_mb_s},
//process {pid, rss_gb, rss_anon_gb, rss_file_gb, rss_shmem_gb, children_rss_gb},
//gpus [{index, name, utilization_percent, memory_used_gb, memory_total_gb, temperature_c, power_w, power_limit_w, pcie {generation, width}}],
//engine {state, ctx, slots, queued, kv, gpu_memory, decode_tokens_s, prefill_tokens_s, step_ms, tokens_out, decode_steps, errors} (a text engine),
//warnings [{code: low_memory|swap_in_use, message}], low_memory_samples, series {…}}: the machine and the process this engine
//runs on, read by the engine every 2 s (period_ms); series holds the last 150 samples, oldest first, one array a value of
//host / process / engine and one object of arrays a GPU. For a monitor screen. A tenant administrator, service and root
//------------------------------------------------------------
#define QML_API_MONITOR "/v1/qml/monitor"

//------------------------------------------------------------
//Func : QML_API_ENV
//GET -> {switches: [{name, kind: operation|diagnosis, value (null = unset), default, description}]}: the QML_*
//environment variables the engine reads (common/qml_env.h). service and root only
//------------------------------------------------------------
#define QML_API_ENV "/v1/qml/env"

//------------------------------------------------------------
//Func : QML_API_REQUESTS
//GET -> {"requests": [{id, request_id, run, tenant, user, agent, session_id, kind, priority, stream, auth, round, aborted, age_ms}]}:
//the chat / completion requests in flight that the caller may see (users: their own, agents included; tenant
//admins: their tenant; service / root: all). POST /{id}/abort: the request ends now, as a client disconnect ends it,
//but its response is still sent (finish_reason "cancelled"; a server tool loop does not start another round).
//{id} is the response id "chatcmpl-N" / "cmpl-N" of the request's first round, or the client's X-Request-Id
//------------------------------------------------------------
#define QML_API_REQUESTS "/v1/qml/requests"

//------------------------------------------------------------
//Func : QML_API_MCP_CONNECTIONS
//a tenant's admin connections to remote MCP servers, each OpenAI's MCP tool object
//{"type": "mcp", "server_label", "server_url", "server_description", "allowed_tools", "require_approval", "headers",
//"authorization"} with "access" ("tenant" or user ids). GET -> {"object": "list", "data": [...]}, POST (201) adds one;
///{server_label}: GET, PATCH (members given change; the label stays), DELETE; /{server_label}/verify: POST, connects now
//-> {"ok", "tools": [{"name", "exposed", "description", "allowed"}], "error"?}. The key is sealed by the store's KEK
//(no KEK: a connection with a key is refused) and never returned ("authorization": "set"). Tenant administrator or root
//(?tenant=); one local user: the caller. A connection's tools are on for its users when a request names no server_tools
//------------------------------------------------------------
#define QML_API_MCP_CONNECTIONS "/v1/qml/mcp-connections"

//------------------------------------------------------------
//Func : QML_API_TOOLS
//POST /{name}/call {"arguments": {...}, "session_id"?, "approved_by"?} -> {"name", "content", "is_error", "ms"}: one
//server tool (MCP, provider__tool) called on its own, as an agent's action calls it. It goes through the tool gateway
//as calls of a chat do: the tenant's tool policy (no policy: 403), the argument check (400), the call budget of the
//session (session_id given, else of the caller; 429). A tool the policy marks approve runs only when a tenant admin /
//service / root caller names the person who approved it ("approved_by"; else 403 approval_required). The call is in
//the store's audit chain (QML_AUDIT_TOOL_CALL). A tool that fails answers 502; its own error result is is_error true
//------------------------------------------------------------
#define QML_API_TOOLS "/v1/qml/tools"

//------------------------------------------------------------
//Func : QML_API_APPROVALS
//server tool calls waiting for a person (tenant tool policy "approval": "wait"): GET ?state=&session_id=
//lists them (users: their own; tenant admins: their tenant; service / root: all), GET /{id} one, POST /{id}/approve
//{note?} runs the tool and answers when it finished, POST /{id}/reject {reason?}. Who may decide: "approver" of the policy
//("admin": tenant admin, service, root; "user": also the session's owner without an agent). The client's next request in
//the session sends the call's tool message (tool_call_id = the call id); the server puts the recorded result in it.
//Waiting calls live in this server's memory (lost at a restart); decisions are in the audit chain (QML_AUDIT_TOOL_APPROVAL)
//------------------------------------------------------------
#define QML_API_APPROVALS "/v1/qml/approvals"

//------------------------------------------------------------
//Func : QML_API_KEK
//POST /rewrap (root): every live session DEK wrapped by an older KEK is wrapped again by the current one (the first
//line of --kek-wrapped-file, or the --kek-file KEK) -> {"rewrapped", "failed"}. The DEKs and the stored data stay as
//they are. 409 when the engine has no KEK
//------------------------------------------------------------
#define QML_API_KEK "/v1/qml/kek"

//------------------------------------------------------------
//Func : QML_API_LOGS
//GET ?after=SEQ&level=debug|info|warn|error&module=TAG -> server-sent events, one line of the server log each
//({"seq", "t_us", "level", "module", "text"}; Bearer tokens masked); ?once=1&limit=N -> {"lines": [...], "next": seq}
//(the next page from after=next). The process keeps its last 4,096 lines (stderr has all of them).
//root and service principals only
//------------------------------------------------------------
#define QML_API_LOGS "/v1/qml/logs"

//------------------------------------------------------------
//Func : QML_API_TOKENIZE / QML_API_DETOKENIZE / QML_API_APPLY_TEMPLATE / QML_API_HEALTH_GENERATE
//diagnostics (also at llama.cpp's / vLLM's paths /tokenize, /detokenize, /apply-template):
//  tokenize    POST {"content" | "prompt", "add_special", "with_pieces"} or {"messages", "add_generation_prompt",
//              "chat_template_kwargs"} -> {"tokens", "count", "max_model_len"}
//  detokenize  POST {"tokens"} -> {"content", "prompt"}
//  apply-template  POST {"messages", "add_generation_prompt", "chat_template_kwargs"} -> {"prompt", "tokens"}: the
//              chat template applied, the text the model gets (control tokens as text); nothing generated or stored
//  /health_generate  GET: one token generated without a session (a /v1/completions answer); 200 when the engine answers
//any principal
//------------------------------------------------------------
#define QML_API_TOKENIZE "/v1/qml/tokenize"
#define QML_API_DETOKENIZE "/v1/qml/detokenize"
#define QML_API_APPLY_TEMPLATE "/v1/qml/apply-template"
#define QML_API_HEALTH_GENERATE "/health_generate"

//------------------------------------------------------------
//Func : QML_API_METRICS
//GET -> Prometheus text (engine, tenants; root / service also the internal topics)
//------------------------------------------------------------
#define QML_API_METRICS "/metrics"

#endif // QML_API_H
