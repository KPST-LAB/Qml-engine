// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml_engine.h
//
// Public engine API of the qml Native Engine (execution plane).
// One process = one model + one physical KV pool + one store, serving
// many tenants. server/ (and a qml-router control plane in front of it)
// calls only this header.
//
// Request flow (auto-continue): the client sends only the new turn with an
// identity; the engine resolves the session, restores or keeps its KV,
// appends the new turn, generates, captures, and returns.
//
// Threads (M7): submit from any thread -> scheduler (per-session serial
// queue, tenant fair share, admission caps) -> one engine thread runs
// continuous batching (decode steps and prefill chunks of every running
// request in one forward pass) and calls on_token / on_done.

#ifndef QML_ENGINE_H
#define QML_ENGINE_H

#include "qml_store.h"
#include "qml_control.h"

QML_EXTERN_C_BEGIN

typedef struct qml_engine qml_engine_t; // opaque, defined in engine/runtime

//------------------------------------------------------------
//Type : qml_backend_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_BACKEND_CPU  = 0,
    QML_BACKEND_CUDA = 1,
    QML_BACKEND_ROCM = 2, // ggml HIP backend
    QML_BACKEND_NPU  = 3, // vendor backend (to be selected)
} qml_backend_kind_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_engine_params_t
//------------------------------------------------------------
typedef struct
{
    qml_model_params_t model;
    qml_store_params_t store;
    uint64_t kv_budget_bytes;    // physical KV memory (span layout), 0 = 85% of the device memory left after the weights
    uint64_t reserved_u64;       // not used (was kv_l2_bytes, never read; the host RAM tier is l2_mb)
    uint64_t node_id;            // this process in the store's lock rows (0 = store params node_id)
    uint32_t max_ctx;            // per-session context limit: virtual span per slot, pages mapped on use
                                 // (0 = the model's trained length, default; above it: lowered to it)
    uint32_t n_slots;            // sessions resident at once (spans) = requests running at once
    uint32_t n_batch;            // max tokens per forward pass (decode steps + prefill chunks); 0: by the device, 8192 on GPUs of
                                 // 80 GiB or more (n_batch_prefill when set, at least 512), else 512 (the default)
    uint32_t capture_min_delta;  // I-SKV: no new DELTA below this growth (qml-router: 512)
    uint32_t max_chain;          // I-SKV: compact into a CHECKPOINT above this chain length
    uint32_t restore_window;     // TAWT window: a turn that would take the session past it first moves the
                                 // middle of the history to the archive (0 = off; UINT32_MAX = at max_ctx, default).
                                 // Inside the window the history is also archived when the KV pool cannot hold
                                 // the turn after idle sessions were evicted
    uint32_t tawt_keep;          // TAWT: most tokens of recent history kept after the prefix (0 = window / 2)
    uint32_t tawt_repair_chunk;  // TAWT repair rows per pass while requests run (0 -> 16); idle: n_batch
    uint32_t max_queued_tenant;  // waiting requests per tenant before QML_ERR_QUOTA (HTTP 429), 0 = unlimited
    uint32_t max_queued_session; // waiting requests per session, 0 = unlimited
    uint32_t max_tm_sessions;    // telemetry session records
    uint32_t n_predict_default;  // n_predict <= 0 in a request: this many tokens at most (0 = until the end of the turn or
                                 // the context, as llama.cpp / vLLM; default)
    int16_t  tz_offset_min;      // date policy: minutes east of UTC of the default tenant
    uint16_t kv_dtype_k;         // qml_dtype_t of the K rows the GPU holds: QML_DTYPE_F16 (default), or QML_DTYPE_I8 with
    uint16_t kv_dtype_v;         // kv_dtype_v the same: uint8 codes and one f16 scale per (token, KV head), 0.56 of the F16
                                 // bytes at head width 128 (qml_qkvf.h; the values differ slightly from F16's). QML_DTYPE_I8:
                                 // sm90 GPUs, plain attention layers of head width 128 with at most 8 KV heads,
                                 // batch_invariant 0 and kv_codec RAW; anything else is refused at qml_engine_create
    uint8_t  backend;            // qml_backend_kind_t
    uint8_t  n_gpu;              // not used (set to 1 by the defaults, never read; the GPU count is n_gpus below)
    uint8_t  reserved_u8;        // not used (was archive_recall, never read; RIG is on with embed_model)
    uint8_t  sync_start;         // 1 = the store work of a request start runs on the engine thread (the
                                 //     path before qml/turn/prepare; kept for comparison)
    uint8_t  tawt_repair_first;  // 1 = a turn that cuts finishes the repair of the kept tail before its own
                                 //     prefill (its answer sees REBUILD-equal KV); 0 = repair in the background
    uint8_t  rig_top_k;       // RIG: earlier turns of the user injected per turn (0 -> 3; 5)
    uint32_t rig_cache_mb;    // RIG: vectors of the users kept in memory, MiB (0 -> 1024)
    uint32_t l2_mb;              // L2 host tier: captured segment images kept in host RAM, MiB (0 = off)
    uint32_t share_min_tokens;   // shared system prefix: shortest prefix worth sharing (0 -> 1024)
    uint8_t  share_scope;        // qml_share_scope_t for tenants without a stored policy (default NONE)
    uint8_t  rig_scope;       // RIG: 0 = the user's sessions, 1 = the requesting session only (default)
                                 //     (RIG per chat; the user's other sessions through qml_engine_recall)
    uint8_t  kv_codec;           // qml_kv_codec_t of stored KV: RAW (default: as computed, restores bit-identical, as llama.cpp /
                                 //     vLLM / SGLang keep KV) or INT8_ABSMAX (storage option: F16 KV as int8 + a scale per head,
                                 //     about half the bytes; compute stays F16; restored logits differ slightly)
    uint8_t  restore_cost;       // 1 = a restore whose segments would take longer than computing the session again
                                 //     (measured rates, qml_engine_stats) computes it from the token log instead (default 1)
    uint32_t grammar_ms;         // grammar processing time a request may use (0 = no limit); a tenant policy may lower it
    uint32_t sweep_ms;           // store sweep every this long on the control thread: superseded (STALE) segments
                                 //     freed, session files mostly free space rewritten smaller (0 = only on SWEEP_BLOBS)
    char     model_path[QML_PATH_MAX];
    char     default_tenant[QML_TENANT_ID_MAX];
    char     system_prompt[1024]; // system text of new sessions (operator: trusted), "" = none
    char     embed_model[QML_PATH_MAX]; // RIG embedding model (bge-m3 GGUF); "" = RIG off
    char     kek_path[QML_PATH_MAX];     // KEK file for sessions with the encryption option (security/qml_keyring.h);
                                         // "" = no keyring: such sessions are refused. With a KEK the segments of
                                         // the other sessions carry a MAC and the state anchor is on
    char     anchor_path[QML_PATH_MAX];  // state anchor file (needs kek_path); "" = state.anchor in
                                         // the store directory. Another volume than the store is recommended
    // fields added later go here, after the fixed layout of the earlier ones
    uint32_t restore_min_ms;     // no KV capture for a session the measured prefill rate computes again within this
                                 //     long (its restore computes it from the token log; the store keeps no KV of it); 0 = off;
                                 //     default 150
    uint32_t max_background;     // background requests (qml_request_t priority 1) running at once; 0 = n_slots / 4, at least 1
    // RIG blocks: 0 = for their turn only, with the reference data (transient rows taken out of the KV before the turn is
    // stored; selected again for every question, never piling up in the conversation); 1 = kept as turns of the
    // session (a new session's system text, a running session's user turn + reply), as
    uint8_t  rig_keep_blocks;
    // date line: 0 = only templates that write a date (Llama 3.x "Today Date", gpt-oss "Current date"); 1 = every model (default):
    // a template without one gets "Current date: YYYY-MM-DD (Weekday)" at the start of the system text (Qwen3 and
    // others otherwise do not know the day), and a later day of a running session adds a date turn as for Llama 3
    uint8_t  date_line;
    // RIG selection filters: 0 = on (the identifier filter: rows without the question's identifier left out when some
    // row has one; the relevance threshold measured on the user's rows); 1 = off (qml_serve --rig-filter off: the
    // archived rows rank by embedding + BM25 alone, as the qml-router recall of its 20,000-turn test)
    uint8_t  rig_no_filter;
    // RIG selection: 0 = embedding + BM25 fused (default); 1 = lexical only (qml_serve --rig-select lexical): every word of
    // the question in one FTS5 OR-query, BM25 order, the top rig_top_k rows, as the qml-router recall of its earlier
    // runs
    uint8_t  rig_lexical;
    // RIG decision selection (experimental): the folder tools/decide_prep.py wrote for a decision
    // model (H2O-Lightning-4B); NULL or "" = off. The model reads the question and the top rig_decide_k candidates of
    // this session and picks one turn or none: with probability >= rig_decide_min its choice replaces the filtered rows
    // (none: nothing injected); below it nothing is injected either
    const char * rig_decide_dir;
    float    rig_decide_min;     // 0 = 0.5
    uint32_t rig_decide_k;       // 0 = 10 (at most 10)
    // max tokens per forward pass while no request decodes (prefill only); n_batch stays the budget of passes that
    // carry decode steps, so a long prompt does not hold up other sessions' tokens. Larger passes give the MoE experts
    // more tokens each (32K TTFT, B200 Qwen3-30B-A3B: 5.1 s at 512, 4.2 s at 2048). 0 = by the device (default): 8192 on a
    // GPU of 80 GiB or more, else 2048
    uint32_t n_batch_prefill;
    // TAWT archive first: 1 (default) = a session whose next turn would cross the window (the next turn taken as twice
    // its last one, at most an eighth of the window) moves its history to the archive when its turn has ended and no request
    // runs, and its kept tail is repaired in prefill-sized passes before its next turn; 0 = archive when the next turn starts. Needs
    // tawt_repair_first
    uint8_t  tawt_archive_first;
    // RIG, turn mode (as the qml-router recall: top 3 within 1,024 tokens, an optional trigger):
    // rig_budget = tokens of recalled turns per turn at most (0 = 1024; the window's budget applies as well);
    // rig_trigger = only a turn whose text contains it is searched (NULL or "" = every turn). Without either, a turn of
    // reports alone (no question) took five similar archived reports each time and the conversation grew sixfold
    uint32_t rig_budget;
    const char * rig_trigger;
    // 1 = rows whose user text is the new turn's text keep their place as before (qml_serve --rig-same-text keep); 0 (default,
    //) = they are no candidates: a repeated message (an executor's "Step 'X': done. Next step?") brought back its
    // old exchanges with their old answers and the model copied them (H200 Qwen3-30B: jobs
    // ended after their first step)
    uint8_t  rig_keep_same_text;
    // 1 = RIG by segments of counters (qml_serve --rig-segments on, experimental; qml_rig_params_t
    // segments): a question naming one segment's value gets that segment's archived turns, a
    // turn that changes a counter's value gets none; 0 (default) = off
    uint8_t  rig_segments;
    // 1 = RIG entity lookup (qml_serve --rig-entities on, experimental; qml_rig_params_t
    // entities): the archived turns with a question's entity ("P-107") go in before any ranking;
    // 0 (default) = off
    uint8_t  rig_entities;
    // vision file of the model (qml_serve --vision): an mmproj GGUF whose encoder the engine runs for
    // the images of requests (qml_request_t.images): Qwen3.5 / Qwen3-VL (projector qwen3vl_merger, interleaved M-RoPE) or
    // Gemma 3 (projector gemma3) on a CUDA backend. NULL = none: requests with images are refused
    const char * vision_path;
    // reference data of a follow-up question (qml_serve --knowledge-query, default on
    //: 0 ("turn") = the question alone selects; 1 (default, "history") = a question that selects nothing is tried again
    // together with the session's last question that selected records ("그 조의 담당 부서는?" after "제7조의 기준 금액은?")
    uint8_t  knowledge_query;
    // a file's text in its message (qml_serve --file-inline-tokens, default 4096:
    // a user message's attachment marker ("[attachment FILE-n: ...]") of a file whose kept text is at most this many tokens
    // is followed by that text in the turn, so it stays in the session's KV; RIG indexes the client's text (the marker)
    // only (default 4096). 0 = off: the model reads files with qml__read_attachment
    uint32_t file_inline_tokens;
    // 1 = the fact asked about in the context goes in (qml_serve --rig-live-fact, default on;
    // qml_rig_params_t live_fact): when the identifier query's best row is a turn still in
    // the session's context and not its last exchange, that row alone goes in front of the question (the model took
    // another one's value of the same sentence form from the context); 0 = such a turn puts nothing in (TAWT logic)
    uint8_t  rig_live_fact;
    // chat template file (qml_serve --chat-template-file): a Jinja template the engine uses in place of
    // the model's own (GGUF tokenizer.chat_template, tokenizer_config.json), for models without one (LLaVA-1.5 GGUF) as
    // vLLM's --chat-template; the built-in chat format is chosen against its text as well. NULL = the model's
    const char * chat_template_path;
    // batch invariance (qml_serve --batch-invariant, default on): 1 = a row's
    // results do not depend on the other rows of its pass or step (every sum in one fixed order); 0 = passes and decode steps take faster kernels
    // whose sums run in any order (router logits by cuBLAS, prefill attention in one pass): the same request can give other
    // bits in another batch, as vLLM / SGLang without their batch-invariant modes
    uint8_t      batch_invariant;
    // qml_serve --image-cache-mb: encoder rows of images and videos kept in host memory for the next
    // request with the same attachment, MiB (0 -> 4096); the last 8 are kept whatever their size
    uint32_t     image_cache_mb;
    // qml_serve --image-gen (default off): 1 = pictures from text on the model's own generation layers
    // (gen, SenseNova U1.5: qml_engine_gen_image); the open fails when the model has none
    uint8_t      image_gen;
    // qml_serve --graph-cache: decode step CUDA graphs kept (one per step size, sampling kernel and
    // attention rows), the least recently used dropped past it (0 -> 64; a graph takes about 1.5-2 MB of host memory)
    uint32_t     graph_cache;
    // qml_serve --kv-wait-ms (qml_serve default 30000, this field 0 = off): a request the KV pool cannot hold beside the running
    // requests starts when they leave room, for at most this long (ms); after it the request ends with QML_E_STATE
    // (HTTP 503). 0: it starts at once, as before (TAWT archive, or QML_E_NO_MEMORY when the pool is taken)
    uint32_t     kv_wait_ms;
    // qml_serve --weight-cache-mb (0 = off): GPU memory (MiB) for the BF16 form of quantized weights the
    // prefill weight matmuls convert: kept after the first conversion instead of converting at every call (the same values;
    // H200, Llama-3.1-8B Q8_0, batch_invariant 1: first token of a 44-token prompt 20 -> 12 ms, 13.1 GiB). Weights past the
    // limit are converted per call as before. The KV budget leaves this memory out
    uint32_t     weight_cache_mb;
    // KEK through a PKCS#11 HSM (qml_serve --kek-pkcs11-module / -token / -pin-file / -key,
    // --kek-wrapped-file; security/qml_keyring.h qml_kek_pkcs11_t): used when kek_pkcs11_module is set (kek_path then
    // empty). The wrapped KEK file's first line is the current KEK, the others earlier ones (rotation)
    char         kek_pkcs11_module[QML_PATH_MAX];
    char         kek_pkcs11_token[64];
    char         kek_pkcs11_pin_path[QML_PATH_MAX];
    char         kek_pkcs11_key[64];
    char         kek_wrapped_path[QML_PATH_MAX];
    // qml_serve --rig-long-turn (its default is part since 2026-12-30; 0 here = skip): a recalled turn longer than rig_budget is left
    // out (0), goes in as the budget-sized part that shares the most letter pairs with the question (1, part), or goes in
    // whole when the window has room (2, whole)
    uint32_t     rig_long_turn;
    // qml_serve --conv-branch (0 = off = as before): prefix caching of standard clients keeps, in
    // memory, where each turn of a session ended (its message hash and token position). A request whose earlier messages
    // match such a point of a session that has gone on since (another request was answered in it, as an app's helper call)
    // starts a new session with that session's stored KV up to the point instead of computing the whole history again
    uint32_t     conv_branch;
    // qml_serve --mtp-tokens (0 = off = as before): tokens the model's own MTP layer proposes per decode
    // step (Qwen4 mtp_num_hidden_layers). 1 = the MTP layer runs on every decode step with GPU sampling and proposes the token
    // after the one drawn; the open fails on a model without MTP layers
    uint32_t     mtp_tokens;
    // qml_serve --ple-host (0 = off = as before): 1 = the tables of a per-layer embedding of kind ngram
    // (Qwen4: 38 GiB) in pinned host memory instead of device memory; the GPU reads the rows a step needs over PCIe (vLLM's
    // engram cpu_offload). Same values; the device memory goes to the KV pool and to other processes on the GPU. 2
    // = they stay in the model file's mapping (pageable, no pinned memory) and the host gathers the rows of each pass
    uint8_t      ple_host;
    // qml_serve --expert-host (0 = off = as before): 1 = the experts of the MoE layers (their gate / up /
    // down tensors) in pinned host memory the GPU reads, and a device cache of the experts used last (LRU) in the memory left
    // after the KV pool: a model larger than the GPU runs with the same values; 2 (lend,
    //) = 1, and the prefill passes' buffers in the cache's memory: decode steps use it as cache, a prefill
    // pass borrows it; 3 (hybrid) = 1 within one host memory budget (the smaller of the container's
    // limit and the memory available at the start, less min(48 GiB, a quarter of the machine's)): the n-gram tables (Qwen4)
    // in pinned host memory when they and the experts fit it, else their rows read from the model file's mapping into a 1 GiB row cache, the pages let go after;
    // the experts in pinned host memory while they fit the rest, else GPU / RAM tiers. ple_host is not given with it
    uint8_t      expert_host;
    // qml_serve --expert-host-cpu N (formerly --expert-cpu; 0 = off = as before): with expert_host, N CPU threads (on the GPU's NUMA
    // node) compute the experts the device cache lacks from host memory, and a decode call copies at most two of them into the
    // cache; the arena on 2 MB pages
    uint16_t     expert_cpu;
    // qml_serve --expert-store PATH, --engram PATH (NULL = none = as before): DeepSeek-V4.1 runs on its own
    // executor (engine/deepseek41) with its routed experts from this LMDB store and its engram
    // hash table from this file; expert_store_cpu gives its CPU expert workers
    const char * expert_store;
    const char * engram_path;
    // qml_serve --gpus N (0 or 1 = one GPU = as before): the model's layers split over GPUs 0 .. N - 1 (each
    // GPU the weights, KV and buffers of its layers; the hidden state handed on at the boundary over NVLink)
    uint32_t     n_gpus;
    // qml_serve --expert-peer on (0 = off = as before): with expert_host and n_gpus above 1, the next GPU
    // copies half of the experts a GPU's cache lacks over its own PCIe and writes them into that GPU's cache over NVLink
    uint8_t      expert_peer;
    // qml_serve --expert-store-cpu N (0 = off = as before): with expert_store, N CPU workers of the
    // DeepSeek-V4.1 executor compute the routed experts in its RAM tier (formerly expert_cpu)
    uint16_t     expert_store_cpu;
    // qml_serve --draft-model FILE (NULL = off = as before): a DFlash-2 drafter (GGUF arch dflash) beside the model; with
    // mtp_tokens N (2 .. the drafter's block - 1) a request checks the N tokens it proposed in one pass a step. batch_invariant
    // 1: any sampling, up to 4 requests at once, the tokens of decoding without it; 0: one greedy request (the greedy ids of
    // that pass; where two logits nearly tie the pick can differ from the step-by-step decode)
    const char * draft_model;
    // qml_serve --draft-lookup (0 = off = as before): where an answer repeats tokens of its conversation, the tokens that
    // followed them there are checked as proposals (up to 15) in one decode step; the answer is the one without it.
    // batch_invariant 1, one GPU, not Mistral 5 or Nemotron; not with draft_model or expert_store. With mtp_tokens 1 the MTP
    // layer proposes where nothing is repeated
    uint8_t      draft_lookup;
} qml_engine_params_t;

//------------------------------------------------------------
//Type : qml_sampling_params_t
//------------------------------------------------------------
typedef struct
{
    float    temperature;     // <= 0: greedy
    float    top_p;           // 1 = off
    float    min_p;           // 0 = off
    float    repeat_penalty;  // 1 = off
    uint64_t seed;
    int32_t  top_k;           // <= 0 = off
    int32_t  n_predict;       // <= 0 = engine default
    float    frequency_penalty; // 0 = off; logit -= count in the last tokens * this (OpenAI, llama.cpp penalty_freq)
    float    presence_penalty;  // 0 = off; logit -= this when the token is in the last tokens
    uint8_t  ignore_eos;        // 1 = end-of-generation tokens are never drawn: the answer runs to n_predict (vLLM /
                                //     llama.cpp ignore_eos; benchmarks of a fixed length)
    uint8_t  block_char_china;  // 1 = tokens holding a Han ideograph (CJK U+3400-4DBF, U+4E00-9FFF, U+F900-FAFF,
                                //     U+20000-323AF) or kana (U+3041-30FF but U+30FB, U+31F0-31FF, U+FF66-FF9F,
                                //     U+1AFF0-1B16F) are never drawn: Korean answers without Hanzi /
                                //     Hanja / Japanese (QML request field qml.block_char_china); 2 = the kana only (since
                                //    : qml_serve --block-char-china auto for a request that asks for Chinese);
                                //     3 = the kana and the simplified-only ideographs (in GB 2312, in none of the Japanese,
                                //     Korean and Big5 sets; auto, Hanja asked); 4 = the simplified-only
                                //     ideographs only (auto, Japanese asked)
    uint8_t  block_char_other;  // 1 = tokens holding a letter of a script other than Hangul, Latin,
                                //     Greek and those of block_char_china (Cyrillic, Arabic / Persian, Hebrew, Syriac, Thaana,
                                //     the Indic scripts, Thai, Lao, Tibetan, Myanmar, Georgian, Armenian, Ethiopic, Khmer,
                                //     Mongolian and the like: common/qml_script_other.inc) are never drawn: Korean answers
                                //     without "секрет" (QML request field qml.block_char_other); 0 = off
} qml_sampling_params_t;

//------------------------------------------------------------
//Type : qml_finish_t — why generation ended
//------------------------------------------------------------
typedef enum
{
    QML_FINISH_NONE      = 0,
    QML_FINISH_EOG       = 1, // the model ended the turn
    QML_FINISH_LENGTH    = 2, // n_predict reached
    QML_FINISH_CONTEXT   = 3, // max_ctx reached
    QML_FINISH_CANCELLED = 4, // client stop / disconnect / shutdown (the turn is closed and kept)
    QML_FINISH_ERROR     = 5,
    QML_FINISH_STOP      = 6, // a stop string of the request appeared (the text before it is streamed)
    QML_FINISH_GRAMMAR_TIME = 7, // the grammar's processing time budget ran out (status: QML_E_INVALID_ARG)
} qml_finish_t;
QML_PACK_END

//------------------------------------------------------------
//Type : qml_chat_msg_t — one earlier message of a standard client (not packed: holds a pointer)
//------------------------------------------------------------
typedef struct
{
    uint8_t                 role;       // qml_turn_role_t: QML_TURN_USER / QML_TURN_ASSISTANT / QML_TURN_TOOL
    const char *            text;       // content ("" allowed for an assistant message with calls)
    const char *            name;       // QML_TURN_TOOL: the function the result is for (harmony needs it)
    const qml_tool_call_t * calls;      // QML_TURN_ASSISTANT: tool calls of the message
    uint32_t                n_calls;
    const char *            reasoning;  // QML_TURN_ASSISTANT: reasoning_content the client sent back (NULL = none); the
                                        // model's template decides whether history shows it (GLM-4.7 keeps it)
} qml_chat_msg_t;

//------------------------------------------------------------
//Type : qml_request_t
//one generation request (not packed: holds pointers and callbacks).
//Auto-continue: only the new turn is sent; the engine holds the history.
//------------------------------------------------------------
typedef struct
{
    qml_principal_t       who;
    qml_identity_t        id;           // session_id "" = new session (number allocated, returned in the result)
    const char *          user_text;    // new user turn; source USER (untrusted: special-token text stays text)
    const char *          system_text;  // system turn of a NEW session, NULL = engine system_prompt;
                                        // client-supplied text is untrusted (source USER) like user_text
    const int32_t *       new_tokens;   // pre-tokenized user turn content instead of user_text
    size_t                n_new_tokens; // (SERVICE / ROOT principals only)
    qml_sampling_params_t sampling;
    // streaming callback on the engine thread; return 0 = continue, > 0 = pause this
    // request (qml_engine_resume), < 0 = stop (the turn is closed and kept)
    int                 (*on_token)(void * user, int32_t token_id, const char * piece, size_t len);
    // completion callback on the engine thread; called exactly once after a QML_OK submit
    void                (*on_done)(void * user, const struct qml_result * res);
    void *                user;
    // prefix caching for standard clients (the whole message list on every request, no session
    // id): with conv = 1 and id.session_id "", the session whose messages hash to conv_key
    // continues (its KV is reused); none: a new session gets history as its earlier turns.
    // After the turn the session's hash becomes conv_key + this user turn + the answer.
    uint8_t               conv;
    uint64_t              conv_key;     // qml_conv_hash chain of the messages before the new user turn
    const qml_chat_msg_t * history;     // those messages without the system one (user / assistant)
    size_t                n_history;
    // with a session id and conv = 1: after the turn the session's hash becomes conv_key + the answer only
    // (a server tool loop's last answer: the client holds its question and that answer, not the calls)
    uint8_t               conv_answer_only;
    // encryption option of a NEW session (fixed for its life; the tenant's encrypt_at_rest turns it
    // on for all its new sessions): segments stored as AES-256-GCM chunks under the session DEK,
    // no RIG index rows. Ignored for an existing session.
    uint8_t               encrypt;
    // stop strings (OpenAI "stop"): generation ends when the answer text contains one; text that
    // may be the start of one is held back, the stop string itself is not streamed
    const char * const *  stop;
    uint32_t              n_stop;       // <= QML_MAX_STOP
    // log probabilities of the model distribution (raw logits, before penalties and sampling):
    // on_logprob is called on the engine thread for every generated token before its text
    uint8_t               top_logprobs; // alternatives per token, <= QML_MAX_TOP_LOGPROBS
    uint8_t               render_control; // 1 = control tokens are streamed as their text (chat servers split
                                        // reasoning and tool markers from it, as llama.cpp's chat parser does)
    // no session (OpenAI /v1/completions): user_text is a raw prompt (no chat template; special-token
    // text is parsed, BOS as the model adds it) or new_tokens are its ids; it runs in a free slot and
    // nothing is stored (no token log, no KV segments, no RIG); id.session_id is ignored
    uint8_t               ephemeral;
    void                (*on_logprob)(void * user, int32_t token, float logprob, const int32_t * top_ids,
                                      const float * top_logprobs, uint32_t n_top);
    // constrained decoding: the answer follows this grammar (llama.cpp GBNF, root rule "root");
    // with grammar_trigger it applies only after that text appeared in the answer (reasoning
    // models: after </think>, or the harmony final channel header)
    const char *          grammar;
    const char *          grammar_trigger;
    // text the answer starts with: placed right after the assistant header as rows of the answer turn
    // (the engine's text: special-token text is parsed). An empty reasoning block "<think>\n\n</think>\n\n"
    // turns a reasoning template's thinking off, as chat_template_kwargs enable_thinking false renders
    // it. NULL = none
    const char *          prefill;
    // template variable enable_thinking for this request's turns (llama.cpp / vLLM chat_template_kwargs), for
    // templates that read it: 0 = the template's own default, 1 = false, 2 = true. The engine builds the turns
    // with the matching pieces and writes what the template writes after the generation prompt (unless prefill
    // is given)
    uint8_t               think;
    // tools (function calling): OpenAI "tools" array (JSON). A NEW session's system turn carries
    // them as the model's template places them (Llama 3: also the first user turn); they are fixed
    // for the session.
    const char *          tools;
    // turns after the session's last answer, before user_text: tool results (QML_TURN_TOOL; the
    // consecutive ones form one tool turn), and earlier user messages of the same request
    // (QML_TURN_USER, one user turn each). user_text may be NULL when the last of them is a result.
    const qml_chat_msg_t * turns;
    size_t                n_turns;
    // text standing for the answer in the prefix-caching hash (a server parses tool calls out of the
    // answer and hashes them as the client sends them back); NULL = the content after the reasoning
    // split. Called on the commit thread: out (cap bytes), returns the length used.
    size_t              (*answer_key)(void * user, const char * answer, size_t n, char * out, size_t cap);
    // OpenAI n: answers 1 .. n_choices-1 are forked from the prompt's KV when answer 0 draws its first
    // token (copied into free slots, own seeds, nothing stored); their text and end come through
    // on_choice_token / on_choice_done (engine thread). 0 / 1 = one answer.
    uint32_t              n_choices;
    int                 (*on_choice_token)(void * user, uint32_t choice, int32_t token_id, const char * piece, size_t len);
    void                (*on_choice_done)(void * user, uint32_t choice, const struct qml_result * res);
    // reference data (rig/qml_knowledge.h): "tenant/coll_id" lines of the collections this turn
    // refers to (the server resolves the chat's settings and checks the caller; the engine checks
    // again); records of them are injected in front of the turn with RIG
    const char *          knowledge;
    uint8_t               rig_off;   // 1 = no RIG for this turn (chat settings)
    uint8_t               rig_skip;  // 1 = this turn does not join RIG (a client's own
                                        //     requests such as Open WebUI's title / follow-up / tag tasks)
    // shared session (engine/shared/qml_shared_session.h): what other participants posted that this session has not
    // received yet goes in front of the turn as untrusted peer text (a user turn and a short reply, kept
    // in the session like every turn); the server checks that the caller takes part, the engine again
    const char *          shared_session_id;      // NULL / "" = none
    const char *          shared_kind;    // agents shared sessions: the record kind referred to (NULL / "" = "record")
    // fields added later go here, after the fixed layout of the earlier ones
    // priority class: 0 = foreground (chats); 1 = background (agents, batch work): it starts only when no foreground
    // request can start, and at most max_background of them run at once (engine params). A running request is not
    // preempted
    uint8_t               priority;
    // reasoning_effort (OpenAI / vLLM / SGLang; llama.cpp chat_template_kwargs): gpt-oss (harmony) "Reasoning:" line of
    // the system message. 0 = the template's default (medium), 1 low, 2 medium, 3 high. A running session asked with
    // another level writes the line again and computes its KV from there. A model's own template that reads
    // reasoning_effort (Qwen4) gets it when the session's system turn is written; a running session keeps its level
    uint8_t               reasoning_effort;
    // 1 = new_tokens are appended to the session id.session_id as they are (no chat template, no RIG, no alignment of
    // earlier answers) and the answer's tokens follow without the template's end-of-turn rows; the session is created
    // with that id when it does not exist (qml_serve --router-store: a session shared with other engines through the
    // router store's token log)
    uint8_t               raw_session;
    // the question put to the conversation memory (RIG) in place of the user's text: the earlier multi-agent runs' qml_recall_query
    // (the rule id, or the case's condition slots); NULL = the user's text
    const char *          recall_query;
    // early reply: called once from the engine's commit thread as soon as the turn's rows are in the log,
    // before the KV capture and the memory index (about a second after a 32K prompt); on_done still follows when those
    // are done and the request is gone. NULL = no early reply. Not called for a request with several answers, an internal
    // one, or one that failed or ran out of grammar time
    void                (*on_reply)(void * user, const struct qml_result * res);
    // input rows in place of prompt rows (VLA image rows): an ephemeral request with new_tokens only.
    // Rows [embd_row0, embd_row0 + embd_n_rows) of the prompt take these rows of the model's n_embd fp32 values (copied at
    // submit); their tokens only hold the places. Runs on the runner's prefill path only. NULL = none
    const float *         embd_rows;
    uint32_t              embd_row0;
    uint32_t              embd_n_rows;
    // OpenVLA-OFT, ephemeral requests with new_tokens only, on the runner's prefill path:
    // full_attention = 1: the prompt runs in one pass in which each row attends all of the prompt's rows (bidirectional);
    // hidden_out: the final-norm hidden state of prompt rows [hidden_row0, hidden_row0 + hidden_n_rows), host
    // [hidden_n_rows][n_embd] fp32 written before on_done (the caller's buffer, alive until then). NULL = none
    uint8_t               full_attention;
    float *               hidden_out;
    uint32_t              hidden_row0;
    uint32_t              hidden_n_rows;
    // prompt rows [zero_row0, zero_row0 + zero_n_rows) take all-zero input rows (OpenVLA-OFT's empty action rows); their
    // tokens only hold the places. Ephemeral requests with new_tokens only, the runner's prefill path. 0 rows = none
    uint32_t              zero_row0;
    uint32_t              zero_n_rows;
    // the session's RIG policy (PUT /v1/qml/sessions/{id} rig): 0 = the engine's (rig_trigger), 1 = every turn,
    // 2 = only a turn whose text contains one of rig_match's lines (case-insensitive), 3 = none. rig_off still turns it off
    uint8_t               rig_mode;
    const char *          rig_match;      // mode 2: one string per line (copied at submit)
    // time range recall: recall_range = 1 puts the exchanges of this session whose
    // requests came in within [recall_from_ms, recall_to_ms) (Unix ms, the end left out) in front of the question as RIG puts
    // its turns, oldest first, before them and whatever rig_mode says; rows still in the context are left out.
    // recall_budget: tokens for them apart from the RIG budget (0 = 4096), capped by the window
    uint8_t               recall_range;
    uint32_t              recall_budget;
    int64_t               recall_from_ms;
    int64_t               recall_to_ms;
    // images of the messages (needs qml_engine_params_t.vision_path): the attachment ids (att_ + 16
    // hex digits) the caller may read. A message's text holds the place of image k as "\x1e" k "\x1f" (k in decimal, as
    // the server's own placeholders); the image's rows go there (Qwen3.5: <|vision_start|>, one <|image_pad|> per row of the
    // encoder, <|vision_end|>; Gemma 3: <start_of_image>, 256 rows, <end_of_image>), the text after it tokenized apart as
    // llama.cpp's mtmd does. An attachment of a video's frames (PNG files of one size back to back, each with its time in
    // seconds in a tEXt chunk "Frame Time") goes there as the HF Qwen3-VL processor writes a video: <|vision_start|>, each
    // pair of frames as "<t seconds>", <|vision_start|>, one <|video_pad|> per row of the pair, <|vision_end|>, then
    // <|vision_end|>. Copied at submit. NULL / 0 = none
    const char * const *  images;
    uint32_t              n_images;
} qml_request_t;

#define QML_MAX_CHOICES 8

#define QML_MAX_STOP          16
#define QML_MAX_TOP_LOGPROBS  20

//------------------------------------------------------------
//Type : qml_result_t
//------------------------------------------------------------
QML_PACK_BEGIN
typedef struct qml_result
{
    qml_identity_t id;        // the session (allocated number for a new session)
    uint64_t req_id;
    int64_t  t_queue_us;      // admission -> start
    int64_t  t_restore_us;    // 0 if the session was resident
    int64_t  t_prefill_us;
    int64_t  t_decode_us;
    int64_t  t_ttft_us;       // admission -> first token
    uint32_t n_context;       // tokens of the session after this turn
    uint32_t n_prompt;        // tokens appended before generation (system / date / user turn, headers)
    uint32_t n_prefill;       // tokens computed (not restored), restore tail included
    uint32_t n_restored;      // tokens materialized from I-SKV segments
    uint32_t n_generated;
    uint32_t n_injected;      // RIG: tokens of the turns carrying the records (new session: its whole system turn)
    int32_t  status;          // qml_status_t
    uint8_t  finish;          // qml_finish_t
    uint8_t  restore_path;    // qml_restore_path_t, 0xFF = none (resident or new session)
    uint8_t  resident;        // 1 = KV was already in a slot
    uint8_t  reserved[1];
    uint32_t n_archived;      // TAWT: tokens moved to the archive before this turn
    uint32_t n_realigned;     // prefix caching: rows rewound because the template renders an earlier turn otherwise
    uint32_t n_knowledge;     // reference records injected in front of this turn
    uint32_t n_shared;          // shared records injected in front of this turn
    uint32_t n_recall_turns;    // time range recall: exchanges put in front of this turn (qml_request_t recall_range)
    uint32_t n_closed;          // rows the engine added after the answer to close the turn (end-of-turn token when not
                                // sampled, the template's suffix); in n_context, not in n_generated
    uint32_t n_draft;           // MTP (--mtp-tokens): tokens the MTP layer proposed that a decode step checked (usage
    uint32_t n_accepted;        //   completion_tokens_details.draft_tokens), and of them those kept (accepted_tokens)
} qml_result_t;
QML_PACK_END

QML_PACK_BEGIN
//------------------------------------------------------------
//Type : qml_engine_stats_t — where the engine thread spends its time (cumulative)
//------------------------------------------------------------
typedef struct
{
    uint64_t n_steps;           // forward passes of the batching loop
    uint64_t n_step_tokens;     // tokens in them
    uint64_t n_requests;        // requests started
    int64_t  us_loop;           // engine thread running (not waiting)
    int64_t  us_wait;           // engine thread waiting for work
    int64_t  us_forward;        // qml_exec_forward of the loop (us_fwd_* split it)
    int64_t  us_fwd_build;      //   graph construction
    int64_t  us_fwd_alloc;      //   graph allocation
    int64_t  us_fwd_inputs;     //   tokens / positions / masks to the device
    int64_t  us_fwd_compute;    //   device compute
    int64_t  us_fwd_logits;     //   logits to the host
    int64_t  us_sample;         // sampling
    int64_t  us_emit;           // detokenize + on_token callbacks
    int64_t  us_start;          // request start (us_start_* split it)
    int64_t  us_start_slot;     //   slot choice (eviction of an idle session included)
    int64_t  us_start_restore;  //   slot lock + token log read + materialize
    int64_t  us_start_rows;     //   new turn rows (template, tokenizer)
    int64_t  us_start_log;      //   new turn rows: hand-off to the commit topic (durable append there)
    int64_t  us_finish;         // request end (us_finish_* split it)
    int64_t  us_finish_log;     //   durable append of the generated rows
    int64_t  us_finish_capture; //   KV capture to the persister (device to host copy)
    int64_t  us_repair;         // TAWT repair passes (kept-tail rows recomputed in place)
    uint64_t n_repair_tokens;   // rows recomputed by them
    uint32_t n_repair_pending;  // slots whose repair is not finished (now)
    uint32_t reserved;
    int64_t  us_start_log_async; // durable append of the new turn rows on the commit topic (off the engine thread)
    uint64_t store_commits;     // store meta transactions committed (group commit: one per group)
    uint64_t store_writes;      // write calls those transactions carried
    int64_t  us_prepare;        // store part of restores on qml/turn/prepare (lock, row, log; off the engine thread)
    int64_t  us_rig_select;     // RIG selection (question embedding, scan, BM25, block) on qml/turn/prepare
    int64_t  us_rig_index;      // RIG indexing of finished turns (embedding + store) on qml/turn/commit
    uint64_t n_rig_injected;    // rows injected
    uint64_t n_rig_indexed;     // turns indexed
    uint64_t n_l2_hits;         // segment reads served by the L2 host tier
    uint64_t n_l2_misses;       // segment reads that went to the store
    uint64_t l2_bytes;          // held in L2 now
    uint64_t n_prefix_shared;   // new sessions whose system prefix KV was read from a shared prefix
    uint64_t n_prefix_stored;   // shared prefixes written
    uint64_t n_state_reset;     // recurrent layers: turns recomputed from position 0 (states stood elsewhere)
    uint64_t n_restore_by_prefill; // restores computed from the token log because that was cheaper (restore_cost)
    uint64_t n_capture_skipped; // turn captures left out: the session is computed again within restore_min_ms
    uint32_t restore_ns_token;  // measured restore cost per token from stored KV (0 = not measured yet)
    uint32_t prefill_ns_token;  // measured prefill cost per token (0 = not measured yet)
    uint64_t n_answer_aligned;  // session mode: last answers written again as the template has them in history
                                // (reasoning dropped) before the next turn
    uint64_t n_prefix_mapped;   // of n_prefix_shared: system prefix KV mapped from GPU memory (no copy)
    uint64_t n_logits_bad;      // draws refused for NaN or +inf logits (the request failed, the session's KV dropped)
} qml_engine_stats_t;
QML_PACK_END

//------------------------------------------------------------
//Func : qml_engine_stats
//cumulative engine-thread time per phase (read while running: values may lag)
//  in: e — engine; out (out) — stats
// out: none
//------------------------------------------------------------
QML_API void qml_engine_stats(const qml_engine_t * e, qml_engine_stats_t * out);

//------------------------------------------------------------
//Func : qml_engine_set_restore_rates
//seeds the measured costs the restore choice and restore_min_ms use (a benchmark of the deployment, or tests);
//later measurements move them as usual
//  in: e — engine; restore_ns_token — restore from stored KV per token; prefill_ns_token — prefill per token
//  (0 = leave that one)
// out: none
//------------------------------------------------------------
QML_API void qml_engine_set_restore_rates(qml_engine_t * e, uint32_t restore_ns_token, uint32_t prefill_ns_token);

//------------------------------------------------------------
//Func : qml_engine_params_default
//defaults: the service values (those of qml_serve without options): context at the model's trained length, 4 slots,
//n_batch 512 (prefill-only passes by the device: 8192 / 2048), answers until the end of the turn, TAWT at the context, stored KV int8, restore
//cost on, no KV kept for sessions recomputed within 150 ms, RIG per chat, date line on, F16 KV, capture delta 512,
//chain 8. RIG stays off until embed_model is set (qml_serve looks for bge-m3-f16.gguf next to the model)
//  in: p (out) — parameters
//  in: model_path — GGUF file
//  in: store_dir — LOCAL store directory (SQLite + LMDB)
// out: none
//------------------------------------------------------------
QML_API void qml_engine_params_default(qml_engine_params_t * p, const char * model_path, const char * store_dir);

//------------------------------------------------------------
//Func : qml_engine_create
//loads the model, opens the store, allocates the KV pool and slots, starts the engine thread
//  in: p — parameters
//  in: out (out) — engine
// out: QML_OK or an error code
//------------------------------------------------------------
QML_API qml_status_t qml_engine_create(const qml_engine_params_t * p, qml_engine_t ** out);

//------------------------------------------------------------
//Func : qml_engine_destroy
//cancels waiting requests, closes running turns, persists, unlocks sessions, frees everything
//  in: e — engine (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_engine_destroy(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_conv_hash
//one step of the prefix-caching hash chain (qml_request_t.conv_key): the message is hashed with
//its role, surrounding white space ignored
//  in: h — chain so far (0 = start); role — qml_turn_role_t; text, len — message text
// out: new chain value (never 0)
//------------------------------------------------------------
QML_API uint64_t qml_conv_hash(uint64_t h, uint8_t role, const char * text, size_t len);

//------------------------------------------------------------
//Func : qml_engine_submit_async
//authorizes and queues a request; the result arrives through req->on_done
//  in: e — engine
//  in: req — request (strings and tokens copied)
//  in: out_req_id (out) — request id for resume / cancel (NULL allowed)
//  in: out_session (out) — the session (number allocated for a new one) (NULL allowed)
// out: QML_OK (on_done will be called), QML_ERR_DENIED, QML_ERR_QUOTA, QML_ERR_INVALID_ARG,
//      QML_ERR_NOT_FOUND (session_id not issued by the store), QML_ERR_STATE (shutting down);
//      on_done is not called on an error. A new session's number is allocated before
//      admission, so a refused request may use up a number (numbers are never reused).
//------------------------------------------------------------
QML_API qml_status_t qml_engine_submit_async(qml_engine_t * e, const qml_request_t * req, uint64_t * out_req_id,
                                             qml_identity_t * out_session);

//------------------------------------------------------------
//Func : qml_engine_submit
//queues a request and blocks until generation ends
//  in: e — engine
//  in: req — request (on_done ignored)
//  in: res (out) — timings and counts
// out: QML_OK, QML_ERR_DENIED, QML_ERR_QUOTA, ... (res->status for errors after admission)
//------------------------------------------------------------
QML_API qml_status_t qml_engine_submit(qml_engine_t * e, const qml_request_t * req, qml_result_t * res);

//------------------------------------------------------------
//Func : qml_engine_resume
//continues a request paused by its on_token callback (slow client drained)
//  in: e — engine; req_id — request
// out: QML_OK, QML_ERR_NOT_FOUND (finished or unknown)
//------------------------------------------------------------
QML_API qml_status_t qml_engine_resume(qml_engine_t * e, uint64_t req_id);

//------------------------------------------------------------
//Func : qml_engine_cancel
//stops a request: a waiting one ends with QML_ERR_CANCELLED, a running one
//closes its turn (kept in the session) and ends with finish CANCELLED
//  in: e — engine; req_id — request
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API qml_status_t qml_engine_cancel(qml_engine_t * e, uint64_t req_id);

//------------------------------------------------------------
//Type : qml_turn_text_t — one turn of a session as text (interop; not packed: holds a pointer)
//------------------------------------------------------------
typedef struct
{
    uint8_t      role;      // qml_turn_role_t
    uint8_t      archived;  // 1 = moved out of the live window by TAWT
    const char * text;      // content without template markers (system turn: without the date lines)
} qml_turn_text_t;

//------------------------------------------------------------
//Func : qml_engine_export_turns
//a session's turns as text, archived ones first (engine-neutral export)
//  in: e; who — principal (authorized for id); id — session; fn, user — called once per turn
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_export_turns(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                             void (*fn)(void * user, const qml_turn_text_t * t), void * user);

//------------------------------------------------------------
//Func : qml_engine_import_turns
//a new session from turns given as text: the token rows are built with this model's chat template
//as a conversation would have built them (a leading system turn becomes the system text, else the
//operator's system prompt; client text is untrusted), archived turns go to the archive. No KV is
//computed: the first request rebuilds it. The tenant's encrypt_at_rest applies.
//  in: e; who; dest — identity (session_id "" = a new number; an existing session must be empty)
//  in: turns, n; out_id (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_STATE (dest not empty), QML_ERR_INVALID_ARG, store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_import_turns(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                                             const qml_turn_text_t * turns, size_t n, qml_identity_t * out_id);

//------------------------------------------------------------
//Func : qml_engine_import_turns_ex
//qml_engine_import_turns with options. QML_IMPORT_RIG: every question and its answer also join the user's
//conversation memory (RIG), as a finished turn does (not for sessions with the encryption option, a tenant with
//retrieval off, or a server without an embedding model; reasoning left out of the answer)
//  in: e; who; dest; turns, n — as qml_engine_import_turns; flags — QML_IMPORT_*
//  in: out_id (out, may be NULL); out_indexed (out, may be NULL) — question / answer pairs indexed
// out: as qml_engine_import_turns
//------------------------------------------------------------
#define QML_IMPORT_RIG 1u
QML_API qml_status_t qml_engine_import_turns_ex(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                                                const qml_turn_text_t * turns, size_t n, uint32_t flags, qml_identity_t * out_id,
                                                size_t * out_indexed);

//------------------------------------------------------------
//Func : qml_engine_forget_turns
//forget request: turns of a session leave its token log, archive and RIG index, and its
//KV is recomputed from the first forgotten row (from the system prefix end when an archived turn is forgotten:
//the tail KV was computed over the archived middle). Runs on the engine thread.
//  in: e; who — principal (authorized for id, as a delete); id — session
//  in: idx, n — indices into qml_engine_export_turns' list. A stored turn is an exchange (the user message and the
//      answer): an index of either forgets both. Records blocks (RIG) that copied a forgotten turn are forgotten too
//  in: out_from_pos (out, may be NULL) — first position recomputed
// out: QML_OK, QML_ERR_DENIED, QML_ERR_BUSY (a request of the session runs), QML_ERR_INVALID_ARG (an index out of
//      range, a system prefix turn), store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_forget_turns(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                             const uint32_t * idx, size_t n, int32_t * out_from_pos);

//------------------------------------------------------------
//Type : qml_kv_import_t — result of qml_engine_kv_import
//------------------------------------------------------------
typedef struct
{
    uint32_t rows;         // token rows added to the target session
    int32_t  at;           // position of the first of them in the target
    int32_t  reserved;
    int64_t  turn_first;   // the source turns taken (turn numbers of its token log; int64)
    int64_t  turn_last;
    double   ms;
} qml_kv_import_t;

//------------------------------------------------------------
//Func : qml_engine_kv_import
//turns of one session put at the end of another as KV: the source's KV rows of those turns
//are copied to the target's slot and their K rotated to the new positions; the tokens join the target's log
//(QML_TOK_KV_IMPORTED) without being computed again, and the target is captured. tokens_mode 1 adds the same rows
//to be computed by the target's next request instead. Runs on the engine thread.
//  in: e; who — authorized for both; dst, src — sessions; turn_first, turn_last — source turn numbers (-1 = every
//      turn after its system part); tokens_mode; out (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND, QML_ERR_BUSY (a request of either runs, no slot),
//      QML_ERR_UNSUPPORTED (recurrent layers, a sliding-window ring, K not F16), QML_ERR_TOO_LARGE (context),
//      QML_ERR_INVALID_ARG (no rows in the range, the same session), store / pool errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_kv_import(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dst,
                                          const qml_identity_t * src, int64_t turn_first, int64_t turn_last, int tokens_mode,
                                          qml_kv_import_t * out);

//------------------------------------------------------------
//Func : qml_engine_export_qsf
//QSF file of a session (include/qml/qml_qsf.h) with this engine's model and tokenizer fingerprints
//  in: e; who; id; with_kv; path
// out: QML_OK, QML_ERR_DENIED, store / I/O errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_export_qsf(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                           int with_kv, const char * path);

//------------------------------------------------------------
//Func : qml_engine_import_qsf
//a QSF file into the store as dest (NULL = the file's identity); its KV only for this model
//  in: e; who; path; dest; out_id (out, may be NULL)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_MISMATCH (another tokenizer), qml_qsf_read errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_import_qsf(qml_engine_t * e, const qml_principal_t * who, const char * path,
                                           const qml_identity_t * dest, qml_identity_t * out_id);

//------------------------------------------------------------
//Func : qml_engine_tokenize
//token ids of a text with this engine's tokenizer (special tokens written as text are read as those tokens)
//  in: e; text, len; add_special — 1 = BOS when the model adds one; out (out) — malloc'd ids; n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, tokenizer errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_tokenize(qml_engine_t * e, const char * text, size_t len, int add_special, int32_t ** out, size_t * n);

//------------------------------------------------------------
//Func : qml_engine_apply_template
//the token ids of messages with this engine's chat template applied, as a request builds them (system text: the first
//message when it is a system one, else the operator's system prompt; the date policy), nothing computed
//  in: e; turns, n — not archived; add_gen — 1 = with the generation prompt; out (out) — malloc'd ids; n_out (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, tokenizer errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_apply_template(qml_engine_t * e, const qml_turn_text_t * turns, size_t n, int add_gen, int32_t ** out,
                                       size_t * n_out);

//------------------------------------------------------------
//Func : qml_engine_token_text
//text of token ids with this engine's tokenizer
//  in: e; tokens, n; render_control — 1 = control tokens as their text; out (out) — malloc'd, NUL-terminated
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_engine_token_text(qml_engine_t * e, const int32_t * tokens, size_t n, int render_control, char ** out);

//------------------------------------------------------------
//Func : qml_engine_session_tokens
//a session's token ids in position order: the slot's rows when it is resident, else the store's token log
//  in: e; who — authorized for id; id; out (out) — malloc'd ids; n (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND (no such session), store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_session_tokens(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                               int32_t ** out, size_t * n);

//------------------------------------------------------------
//Func : qml_engine_session_truncate
//the session goes back to its first n_keep tokens (token log and KV): a resident session leaves its slot (its KV is
//captured), the store's log is rewound; the next request computes from there
//  in: e; who — authorized for id; id; n_keep
// out: QML_OK (nothing to do when the session holds no more), QML_ERR_DENIED, QML_ERR_BUSY (a request of it runs),
//      QML_ERR_NOT_FOUND, store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_session_truncate(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                                 uint32_t n_keep);

//------------------------------------------------------------
//Func : qml_engine_session_info
//session row for a principal allowed to read it
//  in: e — engine; who — principal; id — session; out (out) — row
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API qml_status_t qml_engine_session_info(qml_engine_t * e, const qml_principal_t * who,
                                             const qml_identity_t * id, qml_session_meta_t * out);

//------------------------------------------------------------
//Func : qml_engine_authorize
//view / operate access of a principal to a session (read, export, restore, delete, control): USER
//its own (an agent principal: that agent's), TENANT its tenant, SERVICE / ROOT any
//  in: who — principal; id — session
// out: QML_OK, QML_ERR_DENIED
//------------------------------------------------------------
QML_API qml_status_t qml_engine_authorize(const qml_principal_t * who, const qml_identity_t * id);

//------------------------------------------------------------
//Func : qml_engine_authorize_use
//continuing a session (a new turn: GENERATE): the session's own user (an agent principal: that agent's)
//whatever the role, or SERVICE (a gateway / router acting for users). Admins (TENANT / ROOT) may view
//other users' sessions but not add turns to them (session.use).
//  in: who — principal; id — session
// out: QML_OK, QML_ERR_DENIED
//------------------------------------------------------------
QML_API qml_status_t qml_engine_authorize_use(const qml_principal_t * who, const qml_identity_t * id);

//------------------------------------------------------------
//Func : qml_engine_tenant_policy_put
//stores a tenant's policy; the engine reads it again on the tenant's next request (scheduler weight,
//slots, rate, sharing, encryption, retrieval)
//  in: e — engine; who — ROOT, or TENANT of that tenant; p — policy (p->tenant_id names the tenant)
// out: QML_OK, QML_ERR_DENIED, store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_tenant_policy_put(qml_engine_t * e, const qml_principal_t * who, const qml_tenant_policy_t * p);

//------------------------------------------------------------
//Func : qml_engine_encryption
//  in: e — engine
// out: 1 when a KEK is loaded (sessions with the encryption option can be made)
//------------------------------------------------------------
QML_API int qml_engine_encryption(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_set_clock
//replaces the wall clock used by the date policy (tests, replay)
//  in: e — engine; fn — returns unix seconds (NULL = system clock); user — passed to fn
// out: none
//------------------------------------------------------------
QML_API void qml_engine_set_clock(qml_engine_t * e, int64_t (*fn)(void * user), void * user);

//------------------------------------------------------------
//Func : qml_engine_max_ctx
// out: the per-session context limit (max_ctx)
//------------------------------------------------------------
QML_API uint32_t qml_engine_max_ctx(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_model
// out: the loaded model as its base struct (owned by the engine)
//------------------------------------------------------------
QML_API const qml_model_base_t * qml_engine_model(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_gen_think
// out: 1 when the chat template's generation prompt opens a reasoning block (the answer starts inside
//      "<think>" without writing it: GLM-4.7), else 0
//------------------------------------------------------------
QML_API int qml_engine_gen_think(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_think_off
// out: the prefill (qml_request_t.prefill) that turns a reasoning template's thinking off: the rest of the empty
//      block "<think>\n\n</think>\n\n" after the generation prompt ("" without a tokenizer); the caller decides
//      whether the template reasons at all
//------------------------------------------------------------
QML_API const char * qml_engine_think_off(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_template_tools
// out: 1 when the model's chat template has a tool format the tokenizer writes (qml_template_tools)
//------------------------------------------------------------
QML_API int qml_engine_template_tools(const qml_engine_t * e);

struct qml_chat_spec;
//------------------------------------------------------------
//Func : qml_engine_chat
//  in: e — engine
// out: the chat format spec of its tokenizer (model/tokenizer/qml_chat_spec.h), NULL without one
//------------------------------------------------------------
QML_API const struct qml_chat_spec * qml_engine_chat(const qml_engine_t * e);

struct qml_call_syntax;
//------------------------------------------------------------
//Func : qml_engine_call_syntax
//  in: e — engine
// out: the tool call syntax found from the model's chat template (model/tokenizer/qml_call_syntax.h), NULL without
//      a tokenizer
//------------------------------------------------------------
QML_API const struct qml_call_syntax * qml_engine_call_syntax(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_think_vars
// out: 1 when the chat template reads enable_thinking (qml_template_think_vars)
//------------------------------------------------------------
QML_API int qml_engine_think_vars(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_think_open
//  in: e; think — 0 false, 1 true, -1 the template's default
// out: 1 when the answer starts inside a think block under that setting
//------------------------------------------------------------
QML_API int qml_engine_think_open(const qml_engine_t * e, int think);

//------------------------------------------------------------
//Func : qml_engine_gen_image
//one picture from a text description on the model's own generation layers (qml_engine_params_t.image_gen, gen): the
//model's generation prompt and the empty prompt in two KV slots taken for the call on the engine thread (other requests wait
//while it runs, about 4 s at 1024 x 1024 on H200), the slots freed after
//  in: e; prompt — UTF-8 description; width, height — pixels (multiples of 32, 256 .. 2048); seed — noise seed; rgb (out) —
//      height x width x 3 bytes, malloc'd (free())
// out: QML_OK, QML_ERR_UNSUPPORTED (image_gen off), QML_ERR_INVALID_ARG, QML_ERR_BUSY (no two slots free of running
//      requests), QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_engine_gen_image(qml_engine_t * e, const char * prompt, uint32_t width, uint32_t height, uint64_t seed, uint8_t ** rgb);

//------------------------------------------------------------
//Func : qml_engine_embed
//embedding vectors from the engine's embedding model (the RIG model, embed_model), for the
//OpenAI /v1/embeddings endpoint; concurrent calls are batched by the embedder
//  in: e — engine; texts, lens, n — inputs; out (out) — n x dim floats (L2-normalized)
//  in: n_tokens (out, NULL allowed) — tokens of all inputs
// out: QML_OK, QML_ERR_UNSUPPORTED (no embedding model), QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_engine_embed(qml_engine_t * e, const char * const * texts, const size_t * lens, size_t n, float * out,
                                      uint64_t * n_tokens);

//------------------------------------------------------------
//Func : qml_engine_recall
//RIG of the user's other sessions for a query (RIG selection: embedding and BM25
//ranks fused): what a chat refers to when RIG is per chat (rig_scope 1). Rows of id's own
//session are left out; sessions with the encryption option are not in RIG
//  in: e — engine; id — the asking session (tenant, user, agent: the RIG scope; hash: left out)
//  in: query — text; top_k — rows at most (0 = the engine's rig_top_k, at most 20)
//  in: out (out) — malloc'd lines "- [chat ID turn N] date user: ... / assistant: ...", oldest first ("" = none): the
//      session's id and the stored turn number of the question (qml_message_t.turn); out_n (out) — rows
// out: QML_OK, QML_ERR_UNSUPPORTED (no embedding model, or retrieval off for the tenant), QML_ERR_INVALID_ARG, store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_recall(qml_engine_t * e, const qml_identity_t * id, const char * query, uint32_t top_k, char ** out,
                                       int * out_n);

//------------------------------------------------------------
//Func : qml_engine_rig_per_chat
//  in: e — engine
// out: 1 when RIG is per chat (rig_scope 1) and there is an embedding model
//------------------------------------------------------------
QML_API int qml_engine_rig_per_chat(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_tools_in_user
//  in: e — engine
// out: 1 when the model's template puts the tool list into the first user message with an instruction to answer by
//      a call (Llama 3.x): such a model calls an offered tool for nearly any prompt
//------------------------------------------------------------
QML_API int qml_engine_tools_in_user(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_embed_dim
//  in: e — engine
// out: vector size of the embedding model, 0 = none
//------------------------------------------------------------
QML_API uint32_t qml_engine_embed_dim(const qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_telemetry
// out: the engine's telemetry tables (owned by the engine)
//------------------------------------------------------------
QML_API struct qml_telemetry * qml_engine_telemetry(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_bus
// out: the engine's topic registry (engine/bus/qml_topic.h; owned by the engine)
//------------------------------------------------------------
QML_API struct qml_bus * qml_engine_bus(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_store
// out: the engine's store (owned by the engine)
//------------------------------------------------------------
QML_API qml_store_t * qml_engine_store(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_knowledge
//reference data (rig/qml_knowledge.h): knowledge.db next to the store's SQLite file
//  in: e — engine
// out: module (owned by the engine), NULL when it could not be opened
//------------------------------------------------------------
QML_API struct qml_knowledge * qml_engine_knowledge(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_tool_gate
//tool gateway (engine/tools/qml_tool_gate.h): capability-token key tool_cap.key next to the store
//  in: e — engine
// out: gateway (owned by the engine), NULL when its key could not be read or created
//------------------------------------------------------------
QML_API struct qml_tool_gate * qml_engine_tool_gate(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_attachments
//files attached to chats (engine/attach/qml_attach.h): attachments.db and attachments/ next to the store
//  in: e — engine
// out: store (owned by the engine), NULL when it could not be opened
//------------------------------------------------------------
QML_API struct qml_attach * qml_engine_attachments(qml_engine_t * e);

//------------------------------------------------------------
//Func : qml_engine_shared_sessions
//shared sessions (engine/shared/qml_shared_session.h): shared_sessions.db next to the store
//  in: e — engine
// out: shared session store (owned by the engine), NULL when it could not be opened
//------------------------------------------------------------
QML_API struct qml_ss_store * qml_engine_shared_sessions(qml_engine_t * e);

//------------------------------------------------------------
//Type : qml_engine_load_t — the engine's load now (GET /v1/qml/load)
//------------------------------------------------------------
typedef struct
{
    int64_t  t_us;               // unix microseconds of the reading
    uint8_t  draining;           // 1 = shutting down: no new requests are accepted
    uint8_t  reserved[3];
    uint32_t slots_total;
    uint32_t slots_busy;         // running requests (background included)
    uint32_t queued;             // waiting requests (background included)
    uint32_t background_queued;
    uint32_t background_running;
    uint32_t background_max;     // background requests that may run at once
    uint32_t ctx;                // context length of one slot
    uint32_t kv_chunks_total;    // KV pool chunks
    uint32_t kv_chunks_free;
    uint64_t gpu_mem_total;      // device memory (0 on the CPU backend)
    uint64_t gpu_mem_used;
} qml_engine_load_t;

//------------------------------------------------------------
//Func : qml_engine_load
//in-memory counters only (scheduler, KV pool, device memory): cheap enough to call every second
//  in: e — engine; out (out)
// out: none
//------------------------------------------------------------
QML_API void qml_engine_load(qml_engine_t * e, qml_engine_load_t * out);

//------------------------------------------------------------
//Type : qml_message_t — one message of a session read by pages (not packed: holds a pointer)
//------------------------------------------------------------
typedef struct
{
    char         id[32];    // message id and cursor: "t<turn>.<k>" (k-th message of the stored turn); "at" / "lt" in a
                            // session whose archive and log number their turns apart (imported)
    const char * text;      // as qml_turn_text_t (valid during the callback)
    int64_t      turn;      // stored turn number (int64)
    uint8_t      role;      // qml_turn_role_t
    uint8_t      archived;  // 1 = moved out of the live window by TAWT
    uint8_t      reserved[6];
} qml_message_t;

//------------------------------------------------------------
//Type : qml_message_page_t — where a page sits (qml_engine_messages)
//------------------------------------------------------------
typedef struct
{
    char    older[32];      // before= cursor of the page before this one ("" = none)
    char    newer[32];      // after= cursor of the page after this one ("" = none)
    int64_t last_turn;      // the highest stored turn number (forgotten turns counted: not a message count; int64 since
                            //
} qml_message_page_t;

//------------------------------------------------------------
//Func : qml_engine_messages
//one page of a session's messages in conversation order (the order and text of qml_engine_export_turns), read by
//turn ranges: the cost follows the page, not the session. Message ids stay the same across new turns, TAWT and restarts
//  in: e; who — principal (authorized for id); id — session
//  in: before, after — a message id: the page older / newer than it (NULL or "" both: the latest page)
//  in: limit — messages, 1..10000; fn, user — called per message, oldest first; out (out) — cursors
// out: QML_OK (no rows: an empty page), QML_ERR_DENIED, QML_ERR_INVALID_ARG (both cursors, a bad id), store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_messages(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                         const char * before, const char * after, uint32_t limit,
                                         void (*fn)(void * user, const qml_message_t * m), void * user, qml_message_page_t * out);

//------------------------------------------------------------
//Func : qml_engine_message_get
//one message by its id (only its turn's rows are read)
//  in: e; who; id; mid — message id; fn, user — called once
// out: QML_OK, QML_ERR_DENIED, QML_ERR_INVALID_ARG (a bad id), QML_ERR_NOT_FOUND, store errors
//------------------------------------------------------------
QML_API qml_status_t qml_engine_message_get(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id, const char * mid,
                                            void (*fn)(void * user, const qml_message_t * m), void * user);

//------------------------------------------------------------
//Func : qml_engine_forget_messages
//qml_engine_forget_turns with message ids (qml_engine_messages) in place of export list indices: the stored turn of
//each message is forgotten (the exchange, as there)
//  in: e; who; id; mids, n — message ids; out_from_pos (out, may be NULL)
// out: as qml_engine_forget_turns (QML_ERR_INVALID_ARG also for a bad id)
//------------------------------------------------------------
QML_API qml_status_t qml_engine_forget_messages(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                                const char * const * mids, size_t n, int32_t * out_from_pos);

QML_EXTERN_C_END

#endif // QML_ENGINE_H
