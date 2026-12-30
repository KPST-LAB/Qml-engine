// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server.h
//
// HTTP front of the engine on libevent evhttp.
//
//   POST /v1/chat/completions          OpenAI-compatible; auto-continue: the
//                                      last "user" message is the new turn,
//                                      a "system" message is used only for a
//                                      new session; earlier messages are
//                                      ignored (the engine holds the history).
//                                      Session: header X-QML-Session or body
//                                      "session_id"; none = new session, its
//                                      number is returned in X-QML-Session
//                                      and in the body ("qml.session_id").
//                                      "stream": true -> server-sent events
//   GET  /v1/models
//   GET  /v1/qml/sessions/{id}         session row ({id}: session number of
//   GET  /v1/qml/sessions/{id}/telemetry  the caller, or a full identity key)
//   GET  /v1/qml/tenants/{tenant}/telemetry
//   GET  /v1/qml/events?after=N        server-sent events of the telemetry ring
//   GET  /metrics                      Prometheus text (TENANT / SERVICE / ROOT)
//   GET  /health
//
// Principal (gateway trust mode): headers X-QML-Tenant, X-QML-User,
// X-QML-Agent, X-QML-Role (user | tenant | service | root; default user).
// With api_key set, "Authorization: Bearer <api_key>" is required first.
//
// Threads: n_io_threads event loops share one listening socket. The engine
// thread hands tokens to the connection's loop through a per-request queue
// and event_active. When a client reads slower than the model writes
// (queued + unsent bytes above max_pending_bytes) the engine pauses that
// request only; it resumes when the output drains. A client that goes away
// cancels its request (the turn is closed and kept in the session).
// Errors: 400 bad request, 401 key, 403 denied, 404, 413 body, 429 quota,
// 503 shutting down, 500 other.

#ifndef QML_SERVER_H
#define QML_SERVER_H

#include "qml/qml_engine.h"

QML_EXTERN_C_BEGIN

typedef struct qml_server qml_server_t; // opaque

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_server_params_t
//------------------------------------------------------------
typedef struct
{
    uint32_t max_body_bytes;      // request body limit (default 4 MiB)
    uint32_t max_pending_bytes;   // per streaming request: pause the engine above this (default 256 KiB)
    uint32_t timeout_s;           // idle connection timeout (default 300)
    uint32_t sock_sndbuf;         // SO_SNDBUF of accepted sockets, 0 = kernel autotuning (tests: small)
    uint16_t port;                // 0 = any free port (qml_server_port)
    uint16_t n_io_threads;        // event loops (default 2)
    uint8_t  auth_mode;           // qml_auth_mode_t (security/qml_auth.h): 0 KEY, 1 JWT, 2 GATEWAY
    uint8_t  trust_identity_headers; // KEY: accept X-QML-Role above user (development only)
    uint8_t  reserved[2];
    char     bind_addr[64];       // default "127.0.0.1"
    char     api_key[128];        // KEY: one key, "" = none (no keys at all: no key check)
    char     auth_file[256];      // KEY: key file ("KEY" / "TENANT KEY" lines), JWT: JWKS, GATEWAY: secret
    char     jwt_issuer[128];     // JWT: required "iss", "" = not checked
    char     jwt_audience[128];   // JWT: required "aud", "" = not checked
    char     model_name[64];      // "model" reported to clients
    char     default_tenant[QML_TENANT_ID_MAX];
    // browsers calling the API from another origin (CORS): "" = off (default; an app's own backend
    // calls the API), "*" = any origin, else a comma-separated list of origins ("https://app.example.com")
    char     cors_origin[512];
    char     pdf_tool[256];       // knowledge file upload: pdftotext path ("" = PDF refused with 415)
    char     mcp_config[256];     // tool servers the server runs (engine/tools/qml_mcp.h), "" = none
    // fields added later go here, after the fixed layout of the earlier ones
    // several authentication modes at once: bit 1 << qml_auth_mode_t for each mode on; 0 = auth_mode
    // alone (as before). With bits set, each request's form picks one mode (X-QML-Signature: gateway, a JWT-shaped
    // bearer: jwt, any other bearer: key) and a failure is final (no other mode is tried). Files per mode below;
    // auth_file still serves the one non-key mode when only one is on
    uint8_t  auth_modes;
    uint8_t  reserved2[3];
    char     api_key_file[256];   // KEY with auth_modes: key file ("" = auth_file when key is auth_mode)
    char     jwks_file[256];      // JWT with auth_modes
    char     gateway_secret_file[256]; // GATEWAY with auth_modes
    // router store (qml-router): /v1/completions with a session_id continues that store's session,
    // shared with llama.cpp, vLLM and SGLang through its token log ("" = off); tenant of those sessions here
    char     router_store[256];   // the store's directory (its qml.db)
    char     router_tenant[QML_TENANT_ID_MAX];   // "" = "router"
    // a VLA policy of its own next to the language model (qml_serve --vla): a flow matching policy's
    // directory ("" = the engine's model is checked for an OpenVLA VLA as before)
    char     vla_dir[512];
    // work records for training data (qml_serve --train-expert-dir): the folder of
    // train_expert.db and its blobs ("" = off: /v1/qml/train-expert answers 501)
    char     train_expert_dir[512];
    // the model's vision file (qml_serve --vision; the engine's qml_engine_params_t.vision_path): image_url
    // images go to the engine as images (qml_request_t.images), not as attachment markers ("" = off: attachments + OCR)
    char     vision_path[512];
    // qml_serve --file-inline-tokens (the engine's qml_engine_params_t.file_inline_tokens): > 0 = the text
    // of a document attached in a message is read when the message comes (not by the first qml__read_attachment), so the
    // engine finds it kept and puts it after the file's marker (default 4096); 0 = off
    uint32_t file_inline_tokens;
    // qml_serve --video-fps / --video-max-frames: the frames taken from a video_url video on a --vision
    // server with a Qwen3-VL vision file: video_fps per second of video (0 = 2), at most video_max_frames (0 = 32), at least 4
    float    video_fps;
    uint32_t video_max_frames;
    // qml_serve --price-file: a JSON file {"in_per_mtok", "out_per_mtok", "gpu_per_hour"} with the
    // prices GET /v1/qml/sessions/{id}/cost applies to the session's usage record; "" = "cost" is null
    char     price_file[512];
    // qml_serve --stall-ms: a chat whose round generated a token and then none for stall_ms, while no
    // server tool runs (a round's slot wait and prompt never count), is stopped as an error ("no token for N s"); 0 = off (default)
    uint32_t stall_ms;
    // qml_serve --tool-images: 1 = the images a server tool returns (a slide deck's preview, a made
    // picture) go to a --vision model as images in the next tool round, so it sees what it made; 0 = off (default: the
    // model reads only the tool's text)
    uint32_t tool_images;
    // qml_serve --image-gen: 1 = the tool image__create runs in the server on the model's generation
    // layers (qml_engine_gen_image) in place of an MCP server's; 0 = off (default)
    uint32_t image_gen;
    // qml_serve --block-char-china: 1 = a request that does not name block_char_china is drawn without the tokens
    // holding a Han ideograph or kana (qml_sampling_params_t.block_char_china: Korean answers without Hanzi / Hanja / Japanese);
    // 0 = off (default); 2 = auto (appended value: so unless the request's last user message asks for Japanese (then
    // none) or Hanja (then the kana only), script_asked
    uint32_t block_char_china;
    // a video model folder (qml_serve --model DIR holding Wan2.2 T2V-A14B's expert folders;
    // gen/qml_gen_video.h): the server runs it for OpenAI's Videos API (QML_API_OAI_VIDEOS) with no language model
    // (qml_server_create's engine NULL); "" = none
    char     video_dir[512];
    // qml_serve --block-char-other: 1 = a request that does not name block_char_other is drawn without the
    // tokens holding a letter of a script other than Hangul, Latin, Greek and Han / kana (qml_sampling_params_t.block_char_other:
    // Korean answers without Cyrillic / Arabic / Thai ... letters); 0 = off (default); 2 = auto: so unless the request's last user
    // message holds such a letter or names such a language (other_asked)
    uint32_t block_char_other;
    // qml_serve --image-model DIR: an image model folder (Qwen-Image; engine/gen/
    // qml_gen_image.h) beside a video model's server: OpenAI's Images API (QML_API_OAI_IMAGES), the folder opened at the first
    // request; "" = none
    char     image_dir[512];
    // qml_serve --music-model DIR: a music model folder (ACE-Step 1.5: acestep-v15-base/,
    // Qwen3-Embedding-0.6B/, vae/; gen/qml_gen_music.h) beside a video model's or a language model's server: the music API
    // (QML_API_QML_MUSIC), jobs like the videos'; the folder opened at the first job, beside a language model before the port
    // opens; "" = none
    char     music_dir[512];
    int32_t  music_device;                                // its visible GPU; GPU 0 when there are not as many
    // qml_serve --tool-rounds: how many times one request may call server tools and go on with their results, 1..64
    // (default 4). A collaboration's steps have their own limit
    uint32_t tool_rounds;
} qml_server_params_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_server_params_default
//  in: p (out) — parameters
// out: none
//------------------------------------------------------------
QML_API void qml_server_params_default(qml_server_params_t * p);

//------------------------------------------------------------
//Func : qml_server_create
//binds, listens and starts the I/O threads
//  in: e — engine (outlives the server)
//  in: p — parameters
//  in: out (out) — server
// out: QML_OK, QML_ERR_IO (bind / listen), QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_server_create(qml_engine_t * e, const qml_server_params_t * p, qml_server_t ** out);

//------------------------------------------------------------
//Func : qml_server_port
//  in: s — server
// out: the bound TCP port
//------------------------------------------------------------
QML_API uint16_t qml_server_port(const qml_server_t * s);

//------------------------------------------------------------
//Func : qml_server_destroy
//stops the I/O threads and closes the socket; requests still running in
//the engine are cancelled first
//  in: s — server (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_server_destroy(qml_server_t * s);

QML_EXTERN_C_END

#endif // QML_SERVER_H
