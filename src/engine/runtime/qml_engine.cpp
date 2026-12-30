// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/runtime/qml_engine.cpp — the engine (M7): public API of
// include/qml/qml_engine.h over exec, span-layout KV pool, store, materializer,
// persister, tokenizer, scheduler and telemetry.
//
// Threads
//   callers   : qml_engine_submit_async — authorize, allocate a session
//               number for a new session, admit into the scheduler (QUOTA
//               when a cap is hit), wake the engine thread
//   engine    : one thread; each loop
//                 1. starts requests the scheduler releases (slot, restore,
//                    new turn rows appended durably to the token log)
//                 2. builds one forward batch: decode steps first, then
//                    prefill chunks, up to n_batch tokens (continuous batching)
//                 3. samples, streams pieces (on_token), closes turns
//                 4. finishes requests: generated rows to the log, KV capture
//                    to the persister, on_done, scheduler done
//               and renews the store leases of resident sessions
//   persister : writes captured segments (persist/)
//
// Slots: slot i = span i. A session stays resident in its slot after its
// request (idle cache) and holds its store lock while resident; a new
// session takes a free slot or evicts the least recently used idle one
// (its KV is already captured, so eviction is unlock + release).
//
// Turn closing: every generated token is forwarded in the next step so the
// KV always equals the token log. A turn always ends with the template's
// end-of-turn token (sampled, or appended when n_predict / max_ctx / cancel
// stops it) plus the template's suffix after it (ChatML "\n").

#include "device/qml_device.h"
#include "qml/qml_engine.h"
#include "common/qml_text.h"
#include "common/qml_env.h"
#include "security/qml_secret.h"
#include "tensor/qml_gpu.h"
#include "qml/qml_control.h"
#include "qml/qml_qsf.h"
#include "qml/qml_model_desc.h"
#include "qml/qml_tenant.h"
#include "qml/qml_telemetry.h"
#include "engine/runtime/qml_cost.h"
#include "engine/runtime/qml_draft_lookup.h"
#include "model/backend/qml_backend.h"
#include "engine/exec/qml_exec.h"
#include "rig/qml_embed.h"
#include "rig/qml_retrieval.h"
#include "rig/qml_rig_recall.h"
#include "rig/qml_window.h"
#include "rig/qml_knowledge.h"
#include "engine/tools/qml_tool_gate.h"
#include "engine/attach/qml_attach.h"
#include "engine/shared/qml_shared_session.h"
#include "security/qml_keyring.h"
#include "engine/kvsched/qml_kv_pool.h"
#include "engine/kvsched/qml_kv_tier.h"
#include "engine/materializer/qml_materializer.h"
#include "engine/materializer/qml_validate.h"
#include "engine/sampling/qml_sampler.h"
#include "engine/sampling/qml_grammar.h"
#include "engine/sched/qml_sched.h"
#include "rig/qml_decide.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "model/vision/qml_vision.h"
#include "model/vision/qml_media_spec.h"
#include "model/tokenizer/qml_chat_spec.h"
#include "model/qml_arch.h"
#include "model/gguf/qml_gguf_model.h"
#include "model/hf/qml_st_model.h"
#include "gen/qml_gen.h"
#include "common/qml_unicode.h"
#include "common/qml_han_simplified.inc"
#include "common/qml_script_other.inc"
#include "engine/persist/qml_persist.h"
#include "engine/bus/qml_topic.h"
#include "common/qml_common.h"

#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <cmath>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace
{
const uint32_t k_max_turn_rows = 1u << 20;   // rows of one new turn (user text tokens + template)
const int      ST_COUNT_MAX = 40;            // engine counters (qml_engine_stats_t fields, st_id_t)

//------------------------------------------------------------
//Type : phase_t — request state on the engine thread
//------------------------------------------------------------
enum phase_t
{
    PH_QUEUED = 0,
    PH_RUN    = 1,   // forwarding pending tokens (prefill, then one token per step)
    PH_DONE   = 2,
};

//------------------------------------------------------------
//Type : req_t — one request inside the engine
//------------------------------------------------------------
//------------------------------------------------------------
//Type : conv_claims_t — sessions a prefix-caching hit is continuing (a second request with the
//same messages must not continue the same session: it gets a new one)
//------------------------------------------------------------
struct conv_claims_t
{
    std::mutex                   mu;
    std::unordered_set<uint64_t> owners;
};

//------------------------------------------------------------
//Type : msg_t — a message kept by the engine (history / turns of a request)
//------------------------------------------------------------
struct msg_t
{
    uint8_t                                          role = 0;
    std::string                                      text, name;
    std::vector<std::pair<std::string, std::string>> calls;   // name, arguments
    std::string                                      reasoning;   // assistant: reasoning_content sent back
};

//------------------------------------------------------------
//Func : msg_of
//  in: m — caller's message
// out: copy
//------------------------------------------------------------
msg_t msg_of(const qml_chat_msg_t & m)
{
    msg_t r;
    r.role = m.role;
    r.text = m.text ? m.text : "";
    r.name = m.name ? m.name : "";
    for (uint32_t i = 0; i < m.n_calls; i++)
        r.calls.emplace_back(m.calls[i].name ? m.calls[i].name : "", m.calls[i].arguments ? m.calls[i].arguments : "{}");
    r.reasoning = m.reasoning ? m.reasoning : "";
    return r;
}

//------------------------------------------------------------
//Type : img_key_t / img_ref_t — one image among a session's rows: the k-th image block (QML_TOK_IMAGE rows) of a turn, its
//attachment and merged grid (qml_vision_image_rows); an image of tiles (idefics3) is a block per tile: its grid nx x 1 and
//its first row among the encoder's rows of the image (off); a video's frames (Qwen3-VL) are a block per frame pair: the
//pair's grid and its first row among the encoder's rows of the frames (off)
//------------------------------------------------------------
typedef std::pair<int64_t, uint32_t> img_key_t;
struct img_ref_t
{
    std::string att;
    uint32_t    nx = 0, ny = 0, off = 0;
};

//------------------------------------------------------------
//Type : img_grid_t — an attachment's image as the encoder takes it (img_grid_of)
//------------------------------------------------------------
struct img_grid_t
{
    uint32_t            nx = 0, ny = 0, gx = 0, gy = 0;   // merged grid (a video's frames: one frame pair's), tile grid
    std::vector<double> at;                               // a video's frames: each frame pair's time in seconds; else empty
};

struct req_t
{
    qml_request_t                r {};           // zero: internal requests (repair commit, prewarm, kv-import) set no field of it
    uint32_t                     max_ctx = 0;    // context cap of this request: engine max_ctx, lowered by the tenant's policy
    std::string                  user_text;
    std::string                  recall_query;   // qml_request_t recall_query ("" = the user's text)
    uint8_t                      rig_mode = 0;   // qml_request_t rig_mode / rig_match (the session's RIG policy)
    std::vector<std::string>     rig_match;      //   lower-case lines
    int64_t                      wall_submit_us = 0;     // when the request came in (wall_us): the stamp of its RIG row
    bool                         recall_range = false;   // qml_request_t recall_range / recall_from_ms / recall_to_ms (us here)
    int64_t                      recall_from_us = 0, recall_to_us = 0;
    uint32_t                     recall_budget = 0;
    std::string                  system_text;
    bool                         has_system = false;
    std::vector<int32_t>         raw;            // pre-tokenized user content
    std::vector<std::string>     stops;          // stop strings
    std::string                  held;           // answer text not streamed yet (may start a stop string)
    std::vector<float>           lp_logits;      // copy of the raw logits for on_logprob
    qml_grammar_t *              grammar = nullptr;   // constrained decoding (owned)
    qml_grammar_state_t *        gstate = nullptr;
    std::string                  trigger;        // grammar after this text ("" = from the start)
    uint32_t                     grammar_ms = 0; // grammar processing time budget (0 = none)
    std::string                  prefill;        // rows after the assistant header (qml_request_t.prefill)
    bool                         prefill_think = false;   // prefill is the template's text for enable_thinking (not the caller's)
    int                          think = -1;     // enable_thinking of the turns: 0 / 1, -1 = template default
    int                          effort = 0;     // reasoning_effort: 0 template default, 1 low, 2 medium, 3 high
    std::string                  trig_buf;       // recent answer text while waiting for the trigger
    uint64_t                     req_id = 0;
    qml_identity_t               id {};
    int64_t                      t_submit_us = 0, t_start_us = 0, t_prefill0_us = 0, t_decode0_us = 0;
    int64_t                      tr[12] = {};    // QML_REQ_TRACE: stage times of this request (us), TR_* below
    int64_t                      pf_fwd0 = 0, pf_fwd1 = 0, pf_fwd_us = 0;   // QML_REQ_TRACE: first forward start, last forward end
    int64_t                      pf_enter = 0;   //   the step() entry of the first step carrying this prefill
    uint32_t                     pf_steps = 0;   //   and forward time (us) of the steps carrying this prefill, their count
    int64_t                      xs_pf[5] = {};  // QML_REQ_TRACE: the executor's build, alloc, inputs, compute, logits (us) from the
                                                 // prefill's start to the first token (every forward of the engine in between)
    int                          slot = -1;
    int                          phase = PH_QUEUED;
    std::vector<int32_t>         pending;        // tokens to forward (positions slot n_kv ...)
    size_t                       n_fed = 0;      // of pending, forwarded
    std::vector<float>           embd;           // qml_request_t.embd_rows (VLA image rows): prompt rows embd_row0 ..
    uint32_t                     embd_row0 = 0, embd_n = 0;
    bool                         full_attn = false;        // qml_request_t.full_attention (OpenVLA-OFT): the prompt in one pass
    float *                      hid_out = nullptr;        // qml_request_t.hidden_out: prompt rows hid_row0 .. + hid_n
    uint32_t                     hid_row0 = 0, hid_n = 0;
    std::vector<float>           zeros;          // qml_request_t.zero_n_rows all-zero input rows from zero_row0
    uint32_t                     zero_row0 = 0, zero_n = 0;
    std::vector<qml_token_rec_t> gen_rows;       // generated (+ closing) rows, logged at the end
    bool                         closing = false;
    bool                         prefilled = false;
    bool                         refill = false;     // rows of a running answer are computed again as a prompt (answer_room)
    bool                         room_seen = false;  // answer_room_step looked at this answer: again at the end of the context
    bool                         ahead = false;      // the slot's ahead_rows are this turn's answer_tail (answer_ahead_take)
    uint32_t                     room_from = 0;      // tokens the context left the answer when it started, or after room was made; 0 not looked at
    bool                         room_end = false;   // no room left to make: the answer ends at the context
    uint32_t                     n_predict = 0;
    int64_t                      turn = 0;
    qml_sampler_t *              smp = nullptr;
    qml_detok_t                  dt {};
    std::atomic<int>             paused { 0 };
    std::atomic<int>             cancel { 0 };
    qml_result_t                 res{};
    qml_tm_session_t *           tms = nullptr;
    int64_t                      t_end_us = 0;   // generation ended (before the commit)
    qml_status_t                 commit_st = QML_OK;
    bool                         replied = false; // on_reply called from the commit (reply_early)
    bool                         internal = false; // engine job (capture after a TAWT repair), no client
    int64_t                      gpu_us = 0;     // cost: the request's share of the forward passes it was in (step)
    int32_t                      mtp_draft = -1; // MTP: the token the MTP layer proposed for the next step (-1: none)
    uint32_t                     mtp_n = 0, mtp_ok = 0;   // MTP: proposals compared with the drawn token, those equal
    std::vector<int32_t>         mtp_drafts;     // MTP with --mtp-tokens above 1: the N tokens proposed for the next step (empty: none)
    draft_lookup_t               lookup;         // --draft-lookup: the conversation's tokens and where they stood (made at the first decode step)
    bool                         cost_done = false; // cost: the request is in its session's record (cost_add)
    qml_identity_t               cost_id {};     // cost: a forked answer's request (its session takes the answer's usage)
    uint32_t                     own_rows = 0;   // rows its prefill computes in all its passes (qml_batch_seq_t.own_rows); a first turn that
                                                 // may share a prefix: the prefix's, the same for the request that writes it and its readers
    uint32_t                     pfx_stop = 0;   // the prefill stops once at this position (recurrent layers: to keep the states; a shared prefix being written)
    uint32_t                     turn_stop = 0;  // and once here: where this turn's question starts (turn_states_plan)
    bool                         ephemeral = false; // qml_request_t.ephemeral: no session in the store
    bool                         raw_session = false; // qml_request_t.raw_session: raw tokens appended to a session
    // OpenAI n: a forked answer (sibling) of a request, or the forks a request still has to make
    bool                         sibling = false;
    uint32_t                     choice = 0;        // answer index of a sibling
    void *                       c_user = nullptr;  // the request's user pointer (sibling callbacks)
    uint32_t                     n_fork = 0;        // siblings to fork at the first token
    std::string                  grammar_text;      // grammar of the request (siblings parse their own)
    // the new turn's rows are written by the commit topic (same session key, so before the
    // end-of-turn commit) while the engine thread goes on to the GPU work
    std::vector<qml_token_rec_t> start_rows;
    int32_t                      start_keep = -1;     // rows the log goes back to before start_rows (answer_align); -1: as it is
    bool                         start_flush = false; // captures reach past that place: they are written before it (recall_first)
    uint32_t                     n_moved = 0;         // rows of the last exchange among the turn's rows (recall_first)
    bool                         start_async = false;
    std::atomic<bool>            start_done { false };  // the shard wrote them (answer_room writes the log after it)
    qml_status_t                 start_st = QML_OK; // written and read on the session's commit shard
    qml_status_t                 final_st = QML_OK; // how generation ended (cancel / error) when it waits for start_rows
    std::string                  err;            // the error detail of a failed forward pass (set again on the thread of on_done)
    int32_t                      date_fixed = 0, date_last = 0; // date state written by COMMIT_DATE
    // store part of a restore, done on qml/turn/prepare (off the engine thread) for a session
    // that is not resident: lock, session row, token log
    bool                         prepared = false;
    bool                         pre_locked = false; // lock taken there and not yet bound to a slot
    qml_status_t                 pre_st = QML_OK;
    int64_t                      pre_epoch = 0;
    qml_session_meta_t           pre_meta {};
    std::vector<qml_token_rec_t> pre_rows;
    // RIG: the selection runs on qml/turn/prepare, the block goes in front of the new turn
    bool                         pre_resident = false; // prepared while the session held a slot (no lock work)
    // --kv-wait-ms: the session's rows when the request was last seen with a slot (its need once that slot is gone), the
    // new turn's tokens counted once the byte bound said the pool is short (-1: not counted), when the wait began
    uint32_t                     seen_rows = 0;
    int32_t                      turn_tokens = -1;
    int64_t                      t_short_us = 0;
    int64_t                      live_min_turn = INT64_MAX; // this session's turns from here on are in its context
    std::vector<int64_t>         skip_mem;              // rows injected into this session before
    std::vector<std::string>     skip_text;             // text keys of recalled turns still in the context: not put in again
    std::string                  memory_block;
    std::vector<int64_t>         memory_ids;
    std::vector<std::pair<std::string, std::string>> memory_turns;   // RIG, turn mode: archived turns (user, assistant), oldest first
    bool                         rig_english = false;   // the records block and its reply in English (no Hangul in the question)
    std::string                  knowledge;      // qml_request_t.knowledge ("tenant/coll_id" lines)
    std::string                  kn_block;       // the reference data selected for this turn (prepare); in the slot for this
                                                 // turn only, as the agents peers' records (peer_from / peer_len)
    std::string                  shared_session_id, shared_kind;  // qml_request_t.shared_session_id / shared_kind
    std::string                  shared_block;     // the shared records for this turn (prepare)
    std::vector<qml_ss_record_t> shared_recs;
    bool                         shared_put = false; // the records are in this turn's rows (ledger at commit)
    int                          ss_kind = -1;   // qml_ss_kind_t of the shared session (prepare)
    std::string                  ss_tag;         // its record tag: the answer's last "TAG: ..." line becomes this agent's record
    // agents shared sessions (persistent-session reference): the turns carrying the peers' records are
    // in the slot for this turn only: never in the token log, taken out of the KV before the turn is stored
    uint32_t                     peer_from = 0, peer_len = 0;  // in the new turn's rows
    int32_t                      peer_pos = -1;  // position of the first of them in the slot
    std::string                  answer;                // generated text (RIG index, prefix-caching hash)
    bool                         rig_allowed = true;    // tenant policy retrieval_enabled: no selection, no index
    bool                         encrypted = false;     // the session has the encryption option: no RIG index rows
    // shared system prefix (tenant share_scope): read at the first turn, or written after it
    uint8_t                      share_scope = 0;
    uint32_t                     share_n = 0;           // prefix tokens to write as the shared prefix (0 = none)
    qml_identity_t               share_id {};           // identity of the shared prefix
    // --conv-branch: a new session continues another one's conversation up to branch_pos (its stored KV is read)
    qml_identity_t               branch_src {};
    uint32_t                     branch_pos = 0;
    // prefix caching for standard clients
    bool                         conv = false;
    bool                         conv_answer_only = false;   // the hash after the turn: conv_key + the answer
    uint64_t                     conv_key = 0;
    std::vector<msg_t>           history;        // earlier messages, turns of a new session
    std::vector<msg_t>           conv_hist;      // the same for a session prefix caching found (template alignment)
    int                          realign_from = -1;   // conv_hist index re-rendered after a rewind (conv_align)
    std::vector<qml_token_rec_t> answer_tail;         // the last answer's rows again from where answer_align rewound
    int32_t                      answer_from = -1;    // rows the stored log keeps of that rewind while it waits for the
                                                      //   start rows (answer_rewind); -1 none
    std::vector<msg_t>           turns;          // tool results (and calls) after the session's last answer
    std::vector<std::string>     images;         // qml_request_t.images: attachment ids ("\x1e" k "\x1f" in the texts became
                                                 //   "\x1e" id "\x1f" at submit)
    std::vector<std::pair<img_key_t, img_ref_t>> new_images;   // images of the rows built for this request (to the slot)
    std::vector<std::shared_ptr<std::vector<float>>> img_held;  // encoder rows of the new turn's images, made on
                                                 //   qml/turn/prepare and kept until the request ends (img_encode finds them)
    std::vector<std::pair<int64_t, std::pair<img_key_t, img_ref_t>>> img_puts;   // and their first rows: to the image table
                                                 //   with the turn's rows (img_store)
    std::string                  tools;          // OpenAI tools array of a new session
    conv_claims_t *              claims = nullptr;      // set with conv_owner: released when the request goes
    uint64_t                     conv_owner = 0;

    //------------------------------------------------------------
    //Func : req_t::~req_t
    //releases the claim of a prefix-caching hit (after the turn's commit set the new hash), the grammar
    //------------------------------------------------------------
    ~req_t()
    {
        qml_grammar_state_free(gstate);
        qml_grammar_destroy(grammar);
        if (claims && conv_owner)
        {
            std::lock_guard<std::mutex> g(claims->mu);
            claims->owners.erase(conv_owner);
        }
    }
};

//------------------------------------------------------------
//Type : commit_msg_t — qml/turn/commit message
//------------------------------------------------------------
struct cost_rec_t;
struct commit_msg_t
{
    req_t *      q;
    uint32_t     kind;                              // COMMIT_START_ROWS, COMMIT_TURN, COMMIT_TURN_REST, COMMIT_DATE or COMMIT_COST
    uint32_t     reserved;
    cost_rec_t * cost;                              // COMMIT_COST: the record to add (q null; freed by the commit thread)
};
const uint32_t COMMIT_START_ROWS = 1;               // durable append of the new turn's rows
const uint32_t COMMIT_TURN       = 0;               // end of turn: generated rows + reply, then COMMIT_TURN_REST
const uint32_t COMMIT_TURN_REST  = 3;               // after the reply: RIG index + capture, then qml/turn/done
const uint32_t COMMIT_DATE       = 2;               // date state of the session (first turn of a day)
const uint32_t COMMIT_COST       = 4;               // a request ended on the engine thread: its cost record (cost_write)

//------------------------------------------------------------
//Type : slot_t — one span and the session resident in it
//------------------------------------------------------------
//------------------------------------------------------------
//Type : ctl_job_t — a control command run on the engine thread (qml_control.h)
//------------------------------------------------------------
struct ctl_job_t
{
    qml_control_cmd_t              cmd;
    std::function<qml_status_t()>  fn;              // set: run this instead of the slot command
    qml_status_t                   result = QML_OK;
    bool                           done = false;
    bool                           detached = false; // nobody waits: ctl_run_jobs deletes it after running (vis_drop)
};

struct slot_t
{
    uint64_t                     owner = 0;      // 0 = free
    qml_identity_t               id {};
    int64_t                      epoch = 0;
    std::vector<qml_token_rec_t> rows;           // token log mirror (== KV after a request)
    uint32_t                     n_kv = 0;       // rows forwarded into the span
    uint32_t                     tail_rows = 0;  // rows past n_kv a restore left to the request's prefill (start_request)
    int64_t                      last_turn = 0;
    qml_chat_date_t              date;
    int64_t                      last_use_us = 0;
    int64_t                      renew_ms = 0;
    req_t *                      active = nullptr;
    // TAWT repair: rows [repair_from, n_kv) still hold the kept-tail KV of a cut (computed while the
    // archived middle was there); they are recomputed in place from repair_from up so the KV converges
    // to what a REBUILD from the token log gives. No capture while repair is pending.
    bool                         repair = false;
    uint32_t                     repair_from = 0;
    uint64_t                     tools_seen = 0; // hash of the tool list last found in the system part (tools_align)
    bool                         kv_think_off = false;   // its KV rows were computed with thinking off (think_align; models
                                                         // whose steering differs by mode): never captured, never shared
    uint32_t                     cap_end = 0;    // end position of the last KV capture queued for this slot (capture_slot)
    bool                         vocab_set = false;   // the session row holds this engine's tokenizer fingerprint
    // TAWT archive first (archive_first_step): the last request's context cap and n_predict, the rows before its turn
    // (0 cap = nothing to check), and rows archived that way since, reported with the next request
    uint32_t                     arch_cap = 0;
    int32_t                      arch_np = 0;
    uint32_t                     arch_n0 = 0;
    uint32_t                     arch_archived = 0;
    // the last answer without its reasoning, computed while the session is idle (answer_ahead_step): the rows from ahead_from
    // on as the next turn writes them, ahead_done of them computed; ahead = still to look at, or being computed
    bool                         ahead = false;
    uint32_t                     ahead_from = 0, ahead_done = 0;
    std::vector<qml_token_rec_t> ahead_rows;
    // recurrent layers: host copy of the states at the system prefix end (a TAWT repair and the shared
    // prefix start there); st_pfx_pos 0 = none, st_pfx_hash = tokens [0, st_pfx_pos) they belong to
    std::vector<uint8_t>         st_pfx;
    uint32_t                     st_pfx_pos = 0;
    uint64_t                     st_pfx_hash = 0;
    void *                       st_pfx_pinned = nullptr;  // st_pfx's buffer registered as pinned (keep_pfx_states), or NULL
    // recurrent layers with RIG: the same at or before the first row of the last exchange, where the next turn's recalled
    // exchanges go in (recall_first); turn_states_plan keeps it
    std::vector<uint8_t>         st_turn;
    uint32_t                     st_turn_pos = 0;
    uint64_t                     st_turn_hash = 0;
    void *                       st_turn_pinned = nullptr;
    std::vector<int64_t>         injected;       // RIG rows injected into this session while resident
    std::vector<int64_t>         injected_turn;  // the turn each of them went in with (same order)
    std::vector<std::pair<int64_t, std::string>> recalled;   // RIG turn mode: (turn, text key) of the recalled turns in the slot
    bool                         ephemeral = false; // an ephemeral request runs here: no store lock, freed at its end
    std::map<img_key_t, img_ref_t> images;       // the images of the session's rows (QML_TOK_IMAGE blocks): (turn, k-th of the turn)
};

//------------------------------------------------------------
//Func : now_us
// out: monotonic microseconds
//------------------------------------------------------------
int64_t now_us()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//------------------------------------------------------------
//Func : sys_clock
//  in: user — unused
// out: unix seconds
//------------------------------------------------------------
int64_t sys_clock(void *)
{
    return time(nullptr);
}

} // namespace

//------------------------------------------------------------
//Type : qml_engine — engine state
//------------------------------------------------------------
//------------------------------------------------------------
//Type : rate_tab_t — measured cost per token (ns) by length: one moving average per power of two from 64 tokens
//(64-127, 128-255, ...; the last holds every longer length). A short restore pays the fixed cost of a store read
//over few tokens, a long prefill pays attention over a long context, so each length keeps its own figure.
//Written by the engine thread, read by the commit thread
//------------------------------------------------------------
const int k_rate_b0 = 6;             // first length: 2^6 = 64 tokens
const uint32_t k_lookup_tokens = 15;  // --draft-lookup: proposals of a step at most (with the token 16 rows, what the several-row matvec takes)
const uint32_t k_kv_pad = 256;       // the executor's attended length multiple: a slot maps up to n_kv rounded up to it
const int k_rate_nb = 12;            // 64 .. 131,072+
struct rate_tab_t
{
    std::atomic<uint32_t> ns[k_rate_nb];

    rate_tab_t()
    {
        for (std::atomic<uint32_t> & x : ns)
            x.store(0);
    }
};

//------------------------------------------------------------
//Func : rate_bucket
//  in: n — tokens (>= 1)
// out: index in rate_tab_t
//------------------------------------------------------------
static int rate_bucket(uint32_t n)
{
    const int b = 31 - __builtin_clz(n | 1);
    return std::min(std::max(b, k_rate_b0), k_rate_b0 + k_rate_nb - 1) - k_rate_b0;
}

//------------------------------------------------------------
//Func : rate_add
//one measurement into the moving average of its length (weight 1/4); fewer than 64 tokens are not measured
//  in: t — table; n — tokens; us — time they took
// out: none
//------------------------------------------------------------
static void rate_add(rate_tab_t & t, uint32_t n, int64_t us)
{
    if (n < (1u << k_rate_b0) || us <= 0)
        return;
    const double x = std::min(4e9, QML_CAST(double, us) * 1000.0 / n);
    std::atomic<uint32_t> & a = t.ns[rate_bucket(n)];
    const uint32_t old = a.load();
    a.store(QML_CAST(uint32_t, std::max(1.0, old ? 0.75 * old + 0.25 * x : x)));
}

//------------------------------------------------------------
//Func : rate_get
//  in: t — table; n — tokens
// out: ns per token at that length, 0 = not measured
//------------------------------------------------------------
static uint32_t rate_get(const rate_tab_t & t, uint32_t n)
{
    return t.ns[rate_bucket(n)].load();
}

//------------------------------------------------------------
//Func : rate_near
//  in: t — table; n — tokens
// out: ns per token at that length, or at the nearest length measured (the shorter ones first); 0 = none measured
//------------------------------------------------------------
static uint32_t rate_near(const rate_tab_t & t, uint32_t n)
{
    const int b = rate_bucket(n);
    for (int i = b; i >= 0; i--)
        if (const uint32_t x = t.ns[i].load())
            return x;
    for (int i = b + 1; i < k_rate_nb; i++)
        if (const uint32_t x = t.ns[i].load())
            return x;
    return 0;
}

//------------------------------------------------------------
//Type : host_buf_t — the logits on the host; page-locked with a CUDA backend, so the copy from the device of a
//pass of many sequences (64 x 151,936 floats on Qwen3-235B: 39 MB) runs at the bus's rate
//------------------------------------------------------------
struct host_buf_t
{
    float * p = nullptr;
    size_t  n = 0;
    bool    pinned = false;

    //Func : reserve — at least want floats (contents not kept)
    //  in: want; cuda — page-locked
    // out: none
    void reserve(size_t want, bool cuda)
    {
        if (want <= n)
            return;
        release();
        const size_t cap = want + want / 2;
        void * raw = nullptr;                                // cudaHostAlloc writes a void *
        if (cuda && cudaHostAlloc(&raw, cap * sizeof(float), cudaHostAllocDefault) == cudaSuccess)
        {
            p = QML_CAST(float *, raw);
            pinned = true;
        }
        else
        {
            p = QML_PTR_CAST(float *, malloc(cap * sizeof(float)));
            pinned = false;
        }
        n = p ? cap : 0;
    }

    //Func : release
    //  in: none
    // out: none
    void release()
    {
        if (p)
            pinned ? (void) cudaFreeHost(p) : free(p);
        p = nullptr;
        n = 0;
    }

    ~host_buf_t()
    {
        release();
    }
};

//------------------------------------------------------------
//Type : work_pool_t — workers that run one job over an index range together (sampling of a pass)
//------------------------------------------------------------
struct work_pool_t
{
    std::vector<std::thread>          th;
    std::mutex                        mu;
    std::condition_variable           cv, done_cv;
    std::function<void(size_t)>       job;
    std::atomic<size_t>               next { 0 };
    size_t                            end = 0;
    uint64_t                          round = 0;
    int                               left = 0;
    bool                              stop = false;

    //Func : start
    //  in: n — workers
    // out: none
    void start(int n)
    {
        for (int i = 0; i < n; i++)
            th.emplace_back([this] {
                uint64_t seen = 0;
                for (;;)
                {
                    {
                        std::unique_lock<std::mutex> g(mu);
                        cv.wait(g, [&] { return stop || round != seen; });
                        if (stop)
                            return;
                        seen = round;
                    }
                    for (size_t k; (k = next.fetch_add(1)) < end;)
                        job(k);
                    std::lock_guard<std::mutex> g(mu);
                    if (--left == 0)
                        done_cv.notify_one();
                }
            });
    }

    //Func : run — f(k) for every k in [0, n), on the workers and the calling thread; returns when all are done
    //  in: n; f
    // out: none
    void run(size_t n, std::function<void(size_t)> f)
    {
        {
            std::lock_guard<std::mutex> g(mu);
            job = std::move(f);
            next = 0;
            end = n;
            left = QML_CAST(int, th.size());
            round++;
        }
        cv.notify_all();
        for (size_t k; (k = next.fetch_add(1)) < end;)
            job(k);
        std::unique_lock<std::mutex> g(mu);
        done_cv.wait(g, [&] { return left == 0; });
    }

    ~work_pool_t()
    {
        {
            std::lock_guard<std::mutex> g(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread & t : th)
            t.join();
    }
};

struct qml_engine
{
    qml_engine_params_t  p;
    qml_model_base_t *   model = nullptr;
    qml_tokenizer_t *    tok = nullptr;
    uint8_t              vocab_fp[32] = {};  // the tokenizer's fingerprint (a session's token log is read under this one only)
    int64_t              test_nan_at = 0;    // QML_TEST_LOGITS_NAN: the draw that gets a NaN (tests; 0 = off)
    std::atomic<int64_t> n_draws{ 0 };
    std::string          r_open = "<think>", r_close = "</think>";   // reasoning markers (chat spec think rule)
    qml_store_t *        store = nullptr;
    qml_backend_t *      be = nullptr;
    qml_kv_pool_t *      pool = nullptr;
    qml_exec_t *         x = nullptr;
    qml_gen_t *          gen = nullptr;          // image generation on the model's generation layers (p.image_gen)
    qml_materializer_t * mat = nullptr;
    qml_persister_t *    per = nullptr;
    qml_telemetry_t *    tm = nullptr;
    qml_sched_t *        sched = nullptr;
    qml_kv_config_t      run;
    qml_model_desc_t     desc{};             // model description (state contract: capture fingerprint, restore check)
    uint64_t             node_id = 0;
    uint32_t             n_vocab = 0;
    uint32_t             max_ctx = 0;
    int32_t              eog_close = -1;          // end-of-turn token the template writes
    int32_t              eog_return = -1;         // harmony "<|return|>": sampled, kept as eog_close (history form)
    int32_t              eog_cont = -1;           // an end of generation after which tool results go on in the same turn
                                                  // (Gemma 4 "<|tool_response>"): no template suffix after it
    int32_t              eog_swap = -1;           // an end of generation the template writes as eog_close in history:
                                                  // harmony "<|return|>", Llama 3 "<|eom_id|>" (a tool call's end)
    std::vector<int32_t> close_suffix;            // template tokens after it (ChatML "\n")
    const qml_arch_ops_t * arch = nullptr;         // the model architecture's own hooks (model/<name>/, model/except)
    qml_arch_state_t     arch_st{};
    int                  date_enabled = 0;
    int                  date_in_text = 0;   // the template has no date: "Current date: ..." opens the system text

    std::mutex              mu;                   // sched, reqs, stop
    std::condition_variable cv;
    std::unordered_map<uint64_t, req_t *> reqs;   // live requests by id
    std::unordered_map<std::string, int> tenants_known;   // policy loaded into the scheduler
    std::unordered_map<std::string, bool> tenant_rig;     // RIG allowed (tenant policy retrieval_enabled; no policy = yes)
    uint64_t                next_req = 1;
    bool                    stop = false;
    bool                    accepting = true;

    std::vector<slot_t>  slots;
    host_buf_t           logits;
    work_pool_t *        samplers = nullptr;           // sampling of a pass of many sequences
    lookup_times_t       lookup_times;                 // --draft-lookup: a decode step without proposals, by its sequences
    bool                 gpu_sample = false;           // decode steps choose their tokens on the GPU (QML_DEC_GPU_SAMPLE)
    std::thread          th;
    int64_t (*clock_fn)(void *) = sys_clock;
    void *               clock_user = nullptr;
    qml_tm_session_t     tms_dummy;               // writer target when the telemetry table is full
    // room behind tms_dummy for the sequence counter the telemetry writers keep right after a session record
    // (qml_telemetry.cpp sess_ent_t.seq, qml_tm_write_begin / _end). Without it the counter was the engine's next member:
    // every write for a forked answer (OpenAI n > 1) added to the first counter of st, and a mutex placed here was left
    // locked by the first forked answer (the engine stopped answering)
    uint64_t             tms_dummy_seq[2] = {};
    std::mutex           cost_mu;                 // one writer of a cost record at a time (commit shards, engine thread)
    std::atomic<int64_t> st[ST_COUNT_MAX] {};               // qml_engine_stats_t fields, written by the engine thread
    std::atomic<int64_t> t_main_us { 0 };         // engine thread start
    std::atomic<uint32_t> n_repair { 0 };         // slots with a pending TAWT repair
    // topics (engine/bus/qml_topic.h): qml/turn/commit (durable rows + KV capture of ended turns, one worker),
    // qml/turn/done (poll-only: the engine thread finishes them), qml/session/release (deferred unlock)
    qml_bus_t *             bus = nullptr;
    qml_topic_t *           t_commit = nullptr;
    qml_topic_t *           t_done = nullptr;
    qml_topic_t *           t_release = nullptr;
    qml_topic_t *           t_prepare = nullptr;   // qml/turn/prepare: store part of a restore (workers)
    std::vector<std::string> pieces;               // token texts for constrained decoding (built on first use, under mu)
    uint32_t                 n_kana = 0;           // han_ids' first n_kana: the tokens holding kana (block_char_china 2)
    uint32_t                 n_simp = 0;           // han_ids' next n_simp: those holding a simplified-only ideograph (3: with the kana, 4: alone)
    std::vector<int32_t>     han_ids;              // tokens holding a Han ideograph or kana (han_ids_of): never drawn for block_char_china
    std::vector<int32_t>     other_ids;            // tokens holding a letter of another script (other_ids_of): never drawn for
                                                   //   block_char_other (the GPU draw's ban_ids: han_ids then these)
    qml_topic_t *           t_ready = nullptr;     // qml/turn/ready: prepared requests back to the engine thread (poll)
    uint32_t                n_prepare = 0;         // handed to qml/turn/prepare, not yet started (under mu)
    uint32_t                n_ready = 0;           // waiting in qml/turn/ready (under mu)
    std::vector<req_t *>    ready;                 // filled by ready_fn on the engine thread
    qml_embedder_t *        emb = nullptr;         // RIG embedding model (NULL = RIG off)
    qml_backend_t *         emb_be = nullptr;      // its own ggml backend: the encoder runs on the prepare /
                                                   // commit threads while the engine thread computes, and a
                                                   // ggml CUDA backend (stream, memory pool) is single-threaded
    qml_rig_params_t        rig;
    qml_rig_cache_t *       rig_cache = nullptr;   // the scopes' vectors in memory (prepare workers share it)
    qml_decide_t *          decide = nullptr;      // RIG decision selection (p.rig_decide_dir), one pick at a time
    std::string             rig_trigger;           // p.rig_trigger (owned): only turns containing it are searched
    qml_knowledge_t *       kn = nullptr;          // reference data (knowledge.db next to the store)
    qml_tool_gate_t *       tg = nullptr;          // tool gateway (token key tool_cap.key next to the store)
    qml_attach_t *          att = nullptr;         // files attached to chats (attachments.db next to the store)
    qml_vision_t *          vision = nullptr;      // p.vision_path: the encoder of the requests' images
    // --expert-host with a vision file: the encoder is on the device only while images are encoded (vis_users of them), in
    // memory the expert cache lends for that time (qml_exec_expert_lend; vis_hold / vis_drop)
    bool                    vis_lend = false;
    std::mutex              vis_mu;
    int                     vis_users = 0;
    int32_t                 img_start = -1, img_pad = -1, img_end = -1;   // <|vision_start|>, <|image_pad|>, <|vision_end|>
    int32_t                 img_video_pad = -1;    // the place rows of a video's frames (media.video.pad), else img_pad
    qml_media_spec_t        media;                 // what the model takes besides text and how (src/model/media, by the
                                                   // vision file's projector): a video's frames and their layout
    uint32_t                img_deep = 0;          // deepstack parts after an encoder row's n_embd values (Qwen3-VL)
    bool                    img_mrope = false;     // image rows at M-RoPE h / w positions (Qwen); else one position per row
    uint8_t                 img_bidir = 0;         //   and attending each other both ways: 1 on every layer (Gemma 3), 2 on the
                                                   //   sliding-window layers (Gemma 4 without per-layer embeddings), 0 never
    bool                    img_tiles = false;     // an image's tiles apart, text between them (idefics3, img_expand)
    std::mutex              img_mu;                // img_grid, img_rows (engine and request threads)
    std::map<std::string, img_grid_t> img_grid;    // attachment -> its grids and frame pair times
    std::deque<std::pair<std::string, std::shared_ptr<std::vector<float>>>> img_rows;   // encoder rows of the last images
    std::vector<std::pair<std::string, std::weak_ptr<std::vector<float>>>> img_live;    // and of those a request holds (img_held)
    qml_ss_store_t *        shared = nullptr;      // shared sessions (shared_sessions.db next to the store)
    qml_kn_params_t         kn_p;
    std::vector<float>      kn_probes;               // embeddings of unrelated questions (kn_p.probes)
    // --knowledge-query history: per session (identity hash) the last question that selected reference data (with the one
    // before it when it needed that); a few thousand sessions at most, the map is emptied past that
    std::mutex              kn_mu;
    std::unordered_map<uint64_t, std::string> kn_last;
    int64_t                 tm_kv_at = 0;            // last KV gauge refresh (tm_kv_refresh)
    std::vector<qml_tm_tenant_t *> tm_kv_prev;       // tenants with resident sessions at that refresh
    qml_keyring_t *         kr = nullptr;          // KEK for sessions with the encryption option (store uses it)
    qml_kv_l2_t *           l2 = nullptr;          // L2 host tier (persister puts, materializer reads)
    std::unordered_map<std::string, bool> tenant_enc; // tenant policy encrypt_at_rest (under mu)
    std::unordered_map<std::string, uint8_t> tenant_share; // tenant policy share_scope (under mu)
    struct tenant_lim_t
    {
        uint32_t max_ctx = 0;                     // 0 = engine max_ctx
        uint32_t max_tokens = 0;                  // generated tokens per request, 0 = engine n_predict / max_ctx
        uint32_t max_n = 0;                       // answers per request (OpenAI n), 0 = QML_MAX_CHOICES
        uint32_t max_grammar_bytes = 0;           // grammar text of a request, 0 = unlimited
        uint32_t grammar_ms = 0;                  // grammar time per request, 0 = the engine's
        uint32_t max_sessions = 0;                // 0 = unlimited
        uint64_t max_store_bytes = 0;             // 0 = unlimited
        int64_t  usage_at = 0;                    // usage below read then (us), refreshed after k_usage_ttl_us
        uint64_t sessions = 0, bytes = 0;
    };
    std::unordered_map<std::string, tenant_lim_t> tenant_lim; // tenant policy limits and usage (under mu)
    conv_claims_t           conv_claims;
    // --conv-branch: (scope hash, message hash) -> the session and the token position where that turn ended; the oldest
    // dropped past k_branch_max (memory only: a restart forgets them, the requests then compute as before)
    struct branch_t
    {
        qml_identity_t id {};
        uint32_t       pos = 0;
    };
    std::mutex              br_mu;
    std::map<std::pair<uint64_t, uint64_t>, branch_t> branches;
    std::deque<std::pair<uint64_t, uint64_t>> branch_order;
    // control plane: the control thread claims commands, slot commands run on the engine thread
    std::thread             ctl_th;
    std::atomic<bool>       ctl_stop { false };
    std::vector<ctl_job_t *> ctl_jobs;             // waiting for the engine thread (under mu)
    std::condition_variable ctl_cv;               // a job finished (under mu)
    uint32_t                n_commit = 0;         // published to qml/turn/commit, not yet finished (under mu)
    uint32_t                n_done = 0;           // waiting in qml/turn/done (under mu)
    // deferred unlocks of evicted sessions: the persister writes their captures first (under mu);
    // a session that comes back before its unlock ran cancels it (restore_slot)
    std::unordered_map<uint64_t, std::pair<qml_identity_t, int64_t>> unlocks;
    // sessions release_fn is unlocking outside mu (the store write takes milliseconds; the engine thread's
    // evictions would wait on mu for it); a session coming back waits for unlock_cv, then locks again
    std::unordered_set<uint64_t> unlocking;
    std::condition_variable      unlock_cv;
    // restore choice (restore_cost) and captures left out (restore_min_ms): measured costs per token of a restore from
    // stored KV (by tokens restored) and of a prefill (by the context length it ends at)
    rate_tab_t                   rate_kv, rate_pf;
    uint32_t                     by_prefill_run[k_rate_nb] = {};   // restores chosen by prefill in a row per length
};

//------------------------------------------------------------
//Func : img_resolve
//a client text's image places "\x1e" k "\x1f" (k: index into the request's images) written as "\x1e" id "\x1f" (the
//attachment itself, so prefix caching and the template alignment tell images apart); a place of no listed image and any
//other "\x1e" are dropped (a client cannot name an image it did not send)
//  in: text; ids — the request's attachment ids
// out: text
//------------------------------------------------------------
static std::string img_resolve(const std::string & text, const std::vector<std::string> & ids)
{
    if (text.find('\x1e') == std::string::npos)
        return text;
    std::string o;
    for (size_t i = 0; i < text.size(); i++)
    {
        if (text[i] != '\x1e')
        {
            o += text[i];
            continue;
        }
        const size_t z = text.find('\x1f', i + 1);
        bool num = z != std::string::npos && z > i + 1 && z - i - 1 <= 6;
        size_t k = 0;
        for (size_t j = i + 1; num && j < z; j++)
            num = isdigit(QML_CAST(unsigned char, text[j])) != 0, k = k * 10 + QML_CAST(size_t, text[j] - '0');
        if (num && k < ids.size())
            o += "\x1e" + ids[k] + "\x1f";
        if (num)
            i = z;
    }
    return o;
}

//------------------------------------------------------------
//Func : text_before
//  in: rows; at — a row index
// out: 1 when the row before at is text (not a special token), 0 when it is one or there is none (qml_tokenizer_text_scope)
//------------------------------------------------------------
static int text_before(const std::vector<qml_token_rec_t> & rows, size_t at)
{
    return at && at <= rows.size() && !(rows[at - 1].flags & QML_TOK_CONTROL) ? 1 : 0;
}

//------------------------------------------------------------
//Func : use_template
//the chat template file in place of the model's own (qml_engine_params_t.chat_template_path), before the tokenizer reads it
//  in: m — model (GGUF or safetensors); path
// out: QML_OK, QML_ERR_IO (unreadable), QML_ERR_INVALID_ARG (empty)
//------------------------------------------------------------
static qml_status_t use_template(qml_model_base_t * m, const char * path)
{
    FILE * f = fopen(path, "rb");
    if (!f)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_IO), "chat template file %s: %s", path, strerror(errno));
    std::string t;
    char buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;)
        t.append(buf, n);
    fclose(f);
    if (t.find_first_not_of(" \t\r\n") == std::string::npos)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "chat template file %s: empty", path);
    if (qml_gguf_model_t * g = qml_gguf_cast(m))
    {
        free(g->chat_template);
        g->chat_template = strdup(t.c_str());
    }
    else if (qml_st_model_t * h = qml_st_cast(m))
    {
        free(h->chat_template);
        h->chat_template = strdup(t.c_str());
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : img_text
//a resolved text in pieces around its images: the text before the first image (rendered by the template), the
//attachment ids in order, and the text after each image (tokenized apart, img_expand)
//  in: text; ids (out); after (out) — one piece per image
// out: the text before the first image (the whole text without images)
//------------------------------------------------------------
static std::string img_text(const std::string & text, std::vector<std::string> & ids, std::vector<std::string> & after)
{
    ids.clear(), after.clear();
    if (text.find('\x1e') == std::string::npos)
        return text;
    std::string o, * cur = &o;
    for (size_t i = 0; i < text.size(); i++)
    {
        const size_t z = text[i] == '\x1e' ? text.find('\x1f', i + 1) : std::string::npos;
        if (z == std::string::npos)
        {
            if (text[i] != '\x1e')
                *cur += text[i];
            continue;
        }
        ids.push_back(text.substr(i + 1, z - i - 1));
        after.emplace_back();
        cur = &after.back();
        i = z;
    }
    return o;
}

//------------------------------------------------------------
//Func : img_who
//  in: id — session
// out: the principal a session's images are read as: its user (the attachments are the user's)
//------------------------------------------------------------
static qml_principal_t img_who(const qml_identity_t & id)
{
    qml_principal_t w;
    memset(&w, 0, sizeof w);
    w.role = QML_PRINCIPAL_USER;
    snprintf(w.tenant_id, sizeof w.tenant_id, "%s", id.tenant_id);
    snprintf(w.user_id, sizeof w.user_id, "%s", id.user_id);
    return w;
}

//------------------------------------------------------------
//Func : img_grid_of
//the merged grid of an attachment's image, its tile grid and, of a video's frames, the frame pairs' times (read once, then
//kept)
//  in: e; id — session (its user reads the attachment); att; nx, ny (out) — a video's frames: one frame pair's grid;
//      gx, gy (out, may be NULL) — qml_vision_image_tiles; at (out, may be NULL) — qml_vision_image_frames' time of each
//      frame pair, empty for an image
// out: QML_OK, QML_ERR_NOT_FOUND (not the user's), QML_ERR_FORMAT (not an image), QML_ERR_UNSUPPORTED (no vision file)
//------------------------------------------------------------
static qml_status_t img_grid_of(qml_engine * e, const qml_identity_t & id, const std::string & att, uint32_t * nx, uint32_t * ny, uint32_t * gx = nullptr,
                         uint32_t * gy = nullptr, std::vector<double> * at = nullptr)
{
    if (!e->vision || !e->att)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "images need a vision file (qml_serve --vision)");
    {
        std::lock_guard<std::mutex> g(e->img_mu);
        const auto it = e->img_grid.find(att);
        if (it != e->img_grid.end())
        {
            *nx = it->second.nx, *ny = it->second.ny;
            if (gx)
                *gx = it->second.gx, *gy = it->second.gy;
            if (at)
                *at = it->second.at;
            return QML_OK;
        }
    }
    const qml_principal_t who = img_who(id);
    qml_attach_meta_t m;
    std::string data;
    qml_status_t r = qml_attach_get(e->att, &who, att, &m, &data);
    if (r != QML_OK)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_NOT_FOUND), "image %s: not an attachment of the session's user", att.c_str());
    uint32_t tx = 0, ty = 0, pairs = 0;
    std::vector<double> times;
    r = qml_vision_image_rows(e->vision, QML_PTR_CAST(const uint8_t *, data.data()), data.size(), nx, ny);
    if (r == QML_OK)
        r = qml_vision_image_tiles(e->vision, QML_PTR_CAST(const uint8_t *, data.data()), data.size(), &tx, &ty);
    if (r == QML_OK)
        r = qml_vision_image_frames(e->vision, QML_PTR_CAST(const uint8_t *, data.data()), data.size(), 0, nullptr, &pairs);
    times.resize(pairs);
    if (r == QML_OK && pairs)
        r = qml_vision_image_frames(e->vision, QML_PTR_CAST(const uint8_t *, data.data()), data.size(), pairs, times.data(), &pairs);
    if (r != QML_OK)
        return r;
    if (!e->img_mrope)                                         // a position per row (Gemma 3): the rows as one line
        *nx *= *ny, *ny = 1;
    if (gx)
        *gx = tx, *gy = ty;
    if (at)
        *at = times;
    std::lock_guard<std::mutex> g(e->img_mu);
    img_grid_t & to = e->img_grid[att];
    to.nx = *nx, to.ny = *ny, to.gx = tx, to.gy = ty, to.at = times;
    return QML_OK;
}

namespace
{
qml_status_t run_on_engine(qml_engine * e, std::function<qml_status_t()> fn);
}

//------------------------------------------------------------
//Func : vis_apply
//the expert cache's lent part as the encoder's users want it: lent while there are any, taken back when none; on the engine
//thread (between passes), from another thread through it (wait: false — the job left to the engine thread, not waited for)
//  in: e; wait
// out: QML_OK, qml_exec_expert_lend's statuses
//------------------------------------------------------------
static qml_status_t vis_apply(qml_engine * e, bool wait = true)
{
    auto fn = [e]() -> qml_status_t {
        int users = 0;
        {
            std::lock_guard<std::mutex> g(e->vis_mu);
            users = e->vis_users;
        }
        const qml_status_t r = qml_exec_expert_lend(e->x, users > 0);
        if (r != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "vision: expert cache %s: %s", users > 0 ? "lend" : "taking back", qml_last_error_detail());
        return r;
    };
    if (std::this_thread::get_id() == e->th.get_id())
        return fn();
    if (wait)
        return run_on_engine(e, fn);
    ctl_job_t * j = new ctl_job_t;
    memset(&j->cmd, 0, sizeof j->cmd);
    j->fn = fn, j->detached = true;
    std::lock_guard<std::mutex> g(e->mu);
    e->ctl_jobs.push_back(j);
    e->cv.notify_all();
    return QML_OK;
}

//------------------------------------------------------------
//Func : vis_hold
//an encoder user more: with vis_lend the expert cache lends its part first (the encoder loads into it on its next encode)
//  in: e
// out: QML_OK, vis_apply's statuses (then vis_drop all the same)
//------------------------------------------------------------
static qml_status_t vis_hold(qml_engine * e)
{
    if (!e->vis_lend)
        return QML_OK;
    {
        std::lock_guard<std::mutex> g(e->vis_mu);
        e->vis_users++;
    }
    return vis_apply(e);
}

//------------------------------------------------------------
//Func : vis_drop
//an encoder user less: with vis_lend the last one frees the encoder's device memory and the expert cache takes it back
//(on the engine thread, not waited for: the request goes on to its prefill)
//  in: e
// out: none
//------------------------------------------------------------
static void vis_drop(qml_engine * e)
{
    if (!e->vis_lend)
        return;
    {
        std::lock_guard<std::mutex> g(e->vis_mu);
        if (--e->vis_users > 0)
            return;
        qml_vision_unload(e->vision);
    }
    vis_apply(e, false);
}

//------------------------------------------------------------
//Func : img_encode
//the encoder rows of an attachment's image (the last ones kept — always k_keep of them, more while they stay inside
//image_cache_mb: a prompt cut into passes, the next turn's rebuild, the same attachment in another conversation of its
//owner; and those a waiting or running request holds: made on qml/turn/prepare, so the engine thread does not encode)
//  in: e; id — session; att; out (out) — [nx * ny][(1 + deepstack parts) n_embd] fp32 (a video's frames: so many per
//      frame pair, one pair after the other)
// out: QML_OK, img_grid_of's statuses, the encoder's
//------------------------------------------------------------
static qml_status_t img_encode(qml_engine * e, const qml_identity_t & id, const std::string & att, std::shared_ptr<std::vector<float>> & out)
{
    const size_t k_keep = 8, k_keep_bytes = QML_CAST(size_t, e->p.image_cache_mb ? e->p.image_cache_mb : 4096) << 20;
    {
        std::lock_guard<std::mutex> g(e->img_mu);
        for (const auto & c : e->img_rows)
            if (c.first == att)
            {
                out = c.second;
                return QML_OK;
            }
        for (const auto & c : e->img_live)
            if (c.first == att && (out = c.second.lock()))
                return QML_OK;
    }
    uint32_t nx = 0, ny = 0;
    std::vector<double> at;
    qml_status_t r = img_grid_of(e, id, att, &nx, &ny, nullptr, nullptr, &at);
    if (r != QML_OK)
        return r;
    const qml_principal_t who = img_who(id);
    qml_attach_meta_t m;
    std::string data;
    if ((r = qml_attach_get(e->att, &who, att, &m, &data)) != QML_OK)
        return r;
    auto v = std::make_shared<std::vector<float>>(QML_CAST(size_t, nx) * ny * std::max<size_t>(at.size(), 1) * e->model->hparams.n_embd * (1 + e->img_deep));
    r = vis_hold(e);
    if (r == QML_OK)
        r = qml_vision_encode(e->vision, QML_PTR_CAST(const uint8_t *, data.data()), data.size(), v->data());
    vis_drop(e);
    if (r != QML_OK)
        return r;
    std::lock_guard<std::mutex> g(e->img_mu);
    e->img_rows.emplace_back(att, v);
    size_t held = 0;
    for (const auto & c : e->img_rows)
        held += c.second->size() * sizeof(float);
    while (e->img_rows.size() > k_keep && held > k_keep_bytes)
    {
        held -= e->img_rows.front().second->size() * sizeof(float);
        e->img_rows.pop_front();
    }
    e->img_live.erase(std::remove_if(e->img_live.begin(), e->img_live.end(), [](const auto & c) { return c.second.expired(); }), e->img_live.end());
    e->img_live.emplace_back(att, v);
    out = v;
    return QML_OK;
}

//------------------------------------------------------------
//Func : img_expand
//the images of a user turn the template rendered with the text before its first image (rows [from, end)): before the
//turn's end-of-turn row, each image as its rows (<|vision_start|> / <start_of_image>, one place row per encoder row
//(QML_TOK_IMAGE), <|vision_end|> / <end_of_image>) followed by the text after it, tokenized apart as llama.cpp's mtmd does;
//an image of tiles (idefics3, llama.cpp mtmd MTMD_SLICE_TMPL_IDEFICS3) as each tile's <fake_token_around_image><row_y_col_x>
//and rows, a newline after each tile row but the last, then <fake_token_around_image><global-img> after a blank line, the whole
//image's rows and <fake_token_around_image>; a video's frames as the model's media spec lays them out (e->media.video:
//Qwen3-VL as the HF processor, <|vision_start|>, each frame pair's "<t seconds>" and block of <|video_pad|> rows between
//the marks, then <|vision_end|>; Gemma 4 each frame's "MM:SS " and block of <|video|> rows between the image marks, a
//space between frames); the rows after move down. The image blocks go to imgs as (turn, k-th block of the turn)
//  in: e; id — session (its user reads the attachments); rows (in/out); from; ids — the turn's attachments in order;
//      after — the text after each; pos (in/out) — next position; imgs (out, appended; NULL = not kept)
// out: QML_OK, a tokenizer status, img_grid_of's statuses
//------------------------------------------------------------
static qml_status_t img_expand(qml_engine * e, const qml_identity_t & id, std::vector<qml_token_rec_t> & rows, size_t from, const std::vector<std::string> & ids,
                        const std::vector<std::string> & after, int32_t & pos, std::vector<std::pair<img_key_t, img_ref_t>> * imgs)
{
    if (ids.empty())
        return QML_OK;
    size_t cut = from;                                         // the end-of-turn row of the user turn
    while (cut < rows.size() && !(rows[cut].flags & QML_TOK_EOG))
        cut++;
    if (cut == rows.size())
    {
        // a tail without an end-of-turn token (Vicuna "\n"): the images go before it
        int32_t tl[16];
        const int32_t nt = qml_template_user_tail(e->tok, tl, 16);
        bool ends = nt > 0 && QML_CAST(size_t, nt) <= rows.size() - from;
        for (int32_t k = 0; ends && k < nt; k++)
            ends = rows[rows.size() - QML_CAST(size_t, nt) + QML_CAST(size_t, k)].token_id == tl[k];
        if (ends)
            cut = rows.size() - QML_CAST(size_t, nt);
    }
    std::vector<qml_token_rec_t> out(rows.begin(), rows.begin() + QML_CAST(ptrdiff_t, cut));
    qml_token_rec_t x;
    memset(&x, 0, sizeof x);
    x.role = QML_TURN_USER, x.turn_no = from < rows.size() ? rows[from].turn_no : 0;
    int32_t p = from < rows.size() ? rows[from].pos + QML_CAST(int32_t, cut - from) : pos;
    std::vector<int32_t> ids_text;
    // engine text (special tokens parsed) as control rows
    auto put_text = [&](const std::string & t) -> qml_status_t {
        ids_text.resize(t.size() + 16);
        const int32_t n = qml_tokenize(e->tok, t.data(), t.size(), QML_SRC_ENGINE, 0, ids_text.data(), QML_CAST(int32_t, ids_text.size()));
        if (n < 0)
            return QML_CAST(qml_status_t, n);
        if (n > QML_CAST(int32_t, ids_text.size()))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "image marks: %d tokens", n);
        x.flags = QML_TOK_CONTROL;
        for (int32_t j = 0; j < n; j++)
        {
            x.token_id = ids_text[QML_CAST(size_t, j)], x.pos = p++;
            out.push_back(x);
        }
        return QML_OK;
    };
    uint32_t kb = 0;                                           // image blocks of the turn
    // one block between its marks: the place rows of nx x ny encoder rows from row off of the attachment's
    auto put_block = [&](const std::string & att, uint32_t nx, uint32_t ny, uint32_t off, int32_t pad) {
        x.flags = QML_TOK_CONTROL, x.token_id = e->img_start, x.pos = p;
        if (e->img_start >= 0)                                 // pixtral: no start mark
            out.push_back(x), p++;
        x.flags = QML_TOK_CONTROL | QML_TOK_IMAGE;
        for (uint32_t j = 0; j < nx * ny; j++)
        {
            x.token_id = pad, x.pos = p++;
            out.push_back(x);
        }
        x.flags = QML_TOK_CONTROL, x.token_id = e->img_end, x.pos = p;
        if (e->img_end >= 0)
            out.push_back(x), p++;
        img_ref_t ref;
        ref.att = att, ref.nx = nx, ref.ny = ny, ref.off = off;
        if (imgs)
            imgs->push_back({ img_key_t(x.turn_no, kb), ref });
        kb++;
    };
    for (size_t k = 0; k < ids.size(); k++)
    {
        uint32_t nx = 0, ny = 0, gx = 0, gy = 0;
        std::vector<double> at;
        qml_status_t st = img_grid_of(e, id, ids[k], &nx, &ny, &gx, &gy, &at);
        if (st != QML_OK)
            return st;
        if (e->img_tiles && gx)
        {
            // idefics3: a block per tile, then the whole image's
            const uint32_t per = nx * ny / (gx * gy + 1);
            for (uint32_t t = 0; t <= gx * gy && st == QML_OK; t++)
            {
                char head[96];
                if (t < gx * gy)
                    snprintf(head, sizeof head, "<fake_token_around_image><row_%u_col_%u>", t / gx + 1, t % gx + 1);
                else
                    snprintf(head, sizeof head, "\n\n<fake_token_around_image><global-img>");
                if ((st = put_text(head)) != QML_OK)
                    break;
                x.flags = QML_TOK_CONTROL | QML_TOK_IMAGE;
                for (uint32_t j = 0; j < per; j++)
                {
                    x.token_id = e->img_pad, x.pos = p++;
                    out.push_back(x);
                }
                img_ref_t ref;
                ref.att = ids[k], ref.nx = per, ref.ny = 1, ref.off = t * per;
                if (imgs)
                    imgs->push_back({ img_key_t(x.turn_no, kb), ref });
                kb++;
                if (t == gx * gy)
                    st = put_text("<fake_token_around_image>");
                else if (t % gx == gx - 1 && t / gx + 1 < gy)
                    st = put_text("\n");
            }
            if (st != QML_OK)
                return st;
        }
        else if (!at.empty())
        {
            // a video's frames, as the model's media spec lays them out: a block per frame (frame pair) after its text
            // (its time: Qwen3-VL "<1.5 seconds>", Gemma 4 "00:01 "), the spec's text between two frames, the whole
            // between the marks once more when the spec says so (Qwen3-VL)
            const qml_media_video_t & mv = e->media.video;
            if (mv.wrap)
            {
                x.flags = QML_TOK_CONTROL, x.token_id = e->img_start, x.pos = p++;
                out.push_back(x);
            }
            for (size_t t = 0; t < at.size(); t++)
            {
                const std::string head = (t ? mv.join : std::string()) + qml_media_frame_text(mv.frame_text, at[t]);
                if (!head.empty() && (st = put_text(head)) != QML_OK)
                    return st;
                put_block(ids[k], nx, ny, QML_CAST(uint32_t, t) * nx * ny, e->img_video_pad);
            }
            if (mv.wrap)
            {
                x.flags = QML_TOK_CONTROL, x.token_id = e->img_end, x.pos = p++;
                out.push_back(x);
            }
        }
        else
            put_block(ids[k], nx, ny, 0, e->img_pad);
        // the text after the image: untrusted text (special-token strings stay text), no BOS
        const std::string & t = after[k];
        ids_text.resize(t.size() + 16);
        int32_t n = t.empty() ? 0 : qml_tokenize(e->tok, t.data(), t.size(), QML_SRC_USER, 0, ids_text.data(), QML_CAST(int32_t, ids_text.size()));
        if (n > QML_CAST(int32_t, ids_text.size()))
        {
            ids_text.resize(QML_CAST(size_t, n));
            n = qml_tokenize(e->tok, t.data(), t.size(), QML_SRC_USER, 0, ids_text.data(), n);
        }
        if (n < 0)
            return QML_CAST(qml_status_t, n);
        x.flags = 0;
        for (int32_t j = 0; j < n; j++)
        {
            x.token_id = ids_text[QML_CAST(size_t, j)], x.pos = p++;
            out.push_back(x);
        }
    }
    for (size_t i = cut; i < rows.size(); i++)
    {
        qml_token_rec_t r = rows[i];
        r.pos = p++;
        out.push_back(r);
    }
    pos = p;
    rows.swap(out);
    return QML_OK;
}

//------------------------------------------------------------
//Type : img_block_t — one image block among a slot's rows
//------------------------------------------------------------
struct img_block_t
{
    uint32_t          row0, n;
    const img_ref_t * ref;    // NULL: the slot does not know the image (counted as no image)
};

//------------------------------------------------------------
//Func : img_blocks
//the image blocks of a slot's rows [0, end) in order
//  in: s; end
// out: blocks
//------------------------------------------------------------
static std::vector<img_block_t> img_blocks(const slot_t & s, size_t end)
{
    std::vector<img_block_t> b;
    if (s.images.empty())
        return b;
    end = std::min(end, s.rows.size());
    int64_t turn = -1;
    uint32_t k = 0;
    for (size_t i = 0; i < end; i++)
    {
        if (!(s.rows[i].flags & QML_TOK_IMAGE))
            continue;
        size_t j = i;
        while (j < s.rows.size() && (s.rows[j].flags & QML_TOK_IMAGE))
            j++;
        if (s.rows[i].turn_no != turn)
            turn = s.rows[i].turn_no, k = 0;
        // images without marks between them (LLaVA-1.5) are one run of rows: each block takes its image's rows
        for (size_t a = i; a < j;)
        {
            const auto it = s.images.find(img_key_t(turn, k++));
            const size_t want = it == s.images.end() ? 0 : QML_CAST(size_t, it->second.nx) * it->second.ny;
            const size_t len = want && want <= j - a ? want : j - a;
            b.push_back({ QML_CAST(uint32_t, a), QML_CAST(uint32_t, len), it == s.images.end() ? nullptr : &it->second });
            a += len;
        }
        i = j - 1;
    }
    return b;
}

//------------------------------------------------------------
//Func : img_delta
//RoPE position minus KV row at a row of a slot: each image before it advances the positions by max(nx, ny), not by
//its rows (interleaved M-RoPE: Qwen3.5 / Qwen3-VL as HF and llama.cpp)
//  in: s; row
// out: delta (<= 0)
//------------------------------------------------------------
static int32_t img_delta(const slot_t & s, uint32_t row)
{
    int32_t d = 0;
    for (const img_block_t & b : img_blocks(s, row))
        if (b.ref && b.row0 + b.n <= row)
            d += QML_CAST(int32_t, std::max(b.ref->nx, b.ref->ny)) - QML_CAST(int32_t, b.n);
    return d;
}

//------------------------------------------------------------
//Func : img_cut
//a prefill pass [pos0, pos0 + n) of a slot's rows that would end inside an image block ends at its start instead, or
//(a block from the pass's start) at its end: a block's rows go in one pass (their h / w positions start at its first row)
//  in: s; pos0; n
// out: rows of the pass
//------------------------------------------------------------
static uint32_t img_cut(const slot_t & s, uint32_t pos0, uint32_t n)
{
    for (const img_block_t & b : img_blocks(s, s.rows.size()))
        if (b.row0 < pos0 + n && b.row0 + b.n > pos0 + n)
            return b.row0 > pos0 ? b.row0 - pos0 : b.row0 + b.n - pos0;
    return n;
}

//------------------------------------------------------------
//Func : img_pass
//the input rows and h / w positions of the image blocks in a pass over a slot's rows [pos0, pos0 + n) (img_cut keeps
//blocks whole)
//  in: e; s — slot; pos0, n; tok_offset — the pass row of pos0; brows (out, appended); hw, keep (out) — the positions and
//      encoder rows brows points at (alive until the forward has run)
// out: QML_OK, QML_ERR_INVALID_ARG (a block cut or unknown), img_encode's statuses
//------------------------------------------------------------
static qml_status_t img_pass(qml_engine * e, const slot_t & s, uint32_t pos0, uint32_t n, uint32_t tok_offset, std::vector<qml_batch_rows_t> & brows,
                      std::deque<std::vector<int32_t>> & hw, std::vector<std::shared_ptr<std::vector<float>>> & keep)
{
    std::vector<qml_batch_rows_t> add;
    for (const img_block_t & b : img_blocks(s, s.rows.size()))
    {
        if (b.row0 + b.n <= pos0 || b.row0 >= pos0 + n)
            continue;
        if (b.row0 < pos0 || b.row0 + b.n > pos0 + n || !b.ref || b.ref->nx * b.ref->ny != b.n)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "image rows %u + %u: not whole in the pass %u + %u, or unknown", b.row0,
                                 b.n, pos0, n);
        std::shared_ptr<std::vector<float>> v;
        const qml_status_t r = img_encode(e, s.id, b.ref->att, v);
        if (r != QML_OK)
            return r;
        const int32_t t = QML_CAST(int32_t, b.row0) + img_delta(s, b.row0);
        std::vector<int32_t> p(QML_CAST(size_t, b.n) * 2);
        for (uint32_t i = 0; i < b.n; i++)
            p[2 * i] = t + QML_CAST(int32_t, i / b.ref->nx), p[2 * i + 1] = t + QML_CAST(int32_t, i % b.ref->nx);
        hw.push_back(std::move(p));
        keep.push_back(v);
        add.push_back({ tok_offset + (b.row0 - pos0), b.n, v->data() + QML_CAST(size_t, b.ref->off) * e->model->hparams.n_embd * (1 + e->img_deep),
                        e->img_mrope ? hw.back().data() : nullptr, e->img_deep,
                        e->img_bidir });
    }
    brows.insert(brows.end(), add.begin(), add.end());
    return QML_OK;
}

//------------------------------------------------------------
//Func : img_load
//a restored session's images from its image table (qml_image): the k-th row of a turn is the turn's k-th image block
//  in: e; s — slot (rows read)
// out: QML_OK, QML_ERR_UNSUPPORTED (image rows on an engine without a vision file), the store's status
//------------------------------------------------------------
static qml_status_t img_load(qml_engine * e, slot_t & s)
{
    s.images.clear();
    bool any = false;
    for (const qml_token_rec_t & r : s.rows)
        any = any || (r.flags & QML_TOK_IMAGE);
    if (!any)
        return QML_OK;
    if (!e->vision)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "session %s holds images: this engine has no vision file (qml_serve --vision)",
                             s.id.session_id);
    const int k_max = 4096;
    std::vector<int64_t> turn(k_max), row0(k_max);
    std::vector<uint32_t> nr(k_max), nx(k_max), ny(k_max);
    std::vector<char *> att(k_max, nullptr);
    int n = 0;
    const qml_status_t r = e->store->ops->images(e->store, s.id.hash, k_max, turn.data(), row0.data(), nr.data(), nx.data(), ny.data(), att.data(), &n);
    uint32_t k = 0;
    img_ref_t prev;
    for (int i = 0; i < n; i++)
    {
        const bool same = i && turn[QML_CAST(size_t, i)] == turn[QML_CAST(size_t, i) - 1];
        k = same ? k + 1 : 0;
        img_ref_t ref;
        ref.att = att[QML_CAST(size_t, i)], ref.nx = nx[QML_CAST(size_t, i)], ref.ny = ny[QML_CAST(size_t, i)];
        // a tile of an image of tiles, a frame pair of a video's frames: after the previous block of the same attachment, while
        // the attachment's rows last (the same image attached again starts over)
        uint32_t ax = 0, ay = 0;
        std::vector<double> at;
        if (same && prev.att == ref.att && img_grid_of(e, s.id, ref.att, &ax, &ay, nullptr, nullptr, &at) == QML_OK &&
            (e->img_tiles || !at.empty()) &&
            QML_CAST(size_t, prev.off) + prev.nx * prev.ny + ref.nx * ref.ny <= QML_CAST(size_t, ax) * ay * std::max<size_t>(at.size(), 1))
            ref.off = prev.off + prev.nx * prev.ny;
        s.images[img_key_t(turn[QML_CAST(size_t, i)], k)] = ref;
        prev = ref;
        free(att[QML_CAST(size_t, i)]);
    }
    return r;
}

//------------------------------------------------------------
//Func : img_store
//the images of a turn's rows to the session's image table (qml_image), after the rows went to the token log
//  in: e; id, epoch — session; q — request (img_puts)
// out: QML_OK or the store's status
//------------------------------------------------------------
static qml_status_t img_store(qml_engine * e, const qml_identity_t & id, int64_t epoch, const req_t * q)
{
    for (const auto & p : q->img_puts)
    {
        const img_ref_t & r = p.second.second;
        const qml_status_t st = e->store->ops->image_put(e->store, &id, epoch, p.second.first.first, p.first, r.nx * r.ny, r.nx, r.ny, r.att.c_str());
        if (st != QML_OK)
            return st;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : unlock_wait
//waits until release_fn finished unlocking a session (so a new lock does not race the unlock)
//  in: e — engine; g — lock on e->mu; hash — session
// out: none
//------------------------------------------------------------
static void unlock_wait(qml_engine * e, std::unique_lock<std::mutex> & g, uint64_t hash)
{
    e->unlock_cv.wait(g, [&] { return !e->unlocking.count(hash); });
}

std::string kn_prev_question(qml_engine * e, const qml_identity_t * id, const std::function<bool(const std::string &)> & selects);

namespace
{

//------------------------------------------------------------
//Func : wall_us
//the system clock in microseconds. A RIG row (qml_memory created_us) is stamped with it when its request comes in, so the
//exchanges of one second keep their order and a caller's millisecond range around its requests holds them (time range
//recall; the whole second of indexing before). A clock set by qml_engine_set_clock (tests) is used in whole
//seconds as before
//  in: e — engine
// out: unix microseconds
//------------------------------------------------------------
int64_t wall_us(const qml_engine * e)
{
    if (e->clock_fn != sys_clock)
        return e->clock_fn(e->clock_user) * 1000000;
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}
//------------------------------------------------------------
//Type : st_id_t — index of a qml_engine_stats_t field in qml_engine::st
//------------------------------------------------------------
enum st_id_t
{
    ST_STEPS, ST_STEP_TOKENS, ST_REQUESTS, ST_LOOP, ST_WAIT, ST_FORWARD, ST_FWD_BUILD, ST_FWD_ALLOC, ST_FWD_INPUTS,
    ST_FWD_COMPUTE, ST_FWD_LOGITS, ST_SAMPLE, ST_EMIT, ST_START, ST_START_RESTORE, ST_START_LOG, ST_FINISH,
    ST_FINISH_LOG, ST_FINISH_CAPTURE, ST_START_SLOT, ST_START_ROWS, ST_REPAIR, ST_REPAIR_TOKENS, ST_START_LOG_ASYNC, ST_PREPARE, ST_RIG_SELECT, ST_RIG_INDEX, ST_RIG_INJECTED, ST_RIG_INDEXED, ST_PREFIX_SHARED, ST_PREFIX_STORED, ST_PREFIX_MAPPED, ST_STATE_RESET, ST_RESTORE_BY_PREFILL, ST_CAPTURE_SKIPPED, ST_ANSWER_ALIGN, ST_LOGITS_BAD, ST_COUNT
};
static_assert(ST_COUNT <= ST_COUNT_MAX, "engine counters: raise ST_COUNT_MAX");

//------------------------------------------------------------
//Func : stat
//adds to one engine counter (engine thread)
//  in: e — engine; id — field; v — amount
// out: none
//------------------------------------------------------------
inline void stat(qml_engine * e, st_id_t id, int64_t v)
{
    e->st[id].fetch_add(v, std::memory_order_relaxed);
}

//------------------------------------------------------------
//Func : set_repair
//sets a slot's TAWT repair flag and keeps the pending count
//  in: e — engine; s — slot; on — pending; from — first row to recompute (when on)
// out: none
//------------------------------------------------------------
void set_repair(qml_engine * e, slot_t & s, bool on, uint32_t from = 0)
{
    if (on && !s.repair)
        e->n_repair.fetch_add(1);
    else if (!on && s.repair)
        e->n_repair.fetch_sub(1);
    s.repair = on;
    if (on)
        s.repair_from = from;
}

//------------------------------------------------------------
//Func : prefix_rows
//  in: rows — the session's rows
// out: leading system-prefix rows
//------------------------------------------------------------
uint32_t prefix_rows(const std::vector<qml_token_rec_t> & rows)
{
    uint32_t n = 0;
    while (n < rows.size() && (rows[n].flags & QML_TOK_SYSTEM_PFX))
        n++;
    return n;
}

//------------------------------------------------------------
//Func : rows_hash
//  in: rows; n — leading rows
// out: FNV-1a of their token ids
//------------------------------------------------------------
uint64_t rows_hash(const std::vector<qml_token_rec_t> & rows, uint32_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < n && i < rows.size(); i++)
    {
        h ^= QML_CAST(uint32_t, rows[i].token_id);
        h *= 1099511628211ull;
    }
    return h;
}

//------------------------------------------------------------
//Func : pfx_states_ok
//  in: s — slot; P — system prefix rows
// out: true when the slot keeps the states at P for its current prefix tokens
//------------------------------------------------------------
bool pfx_states_ok(const slot_t & s, uint32_t P)
{
    return P && s.st_pfx_pos == P && !s.st_pfx.empty() && s.st_pfx_hash == rows_hash(s.rows, P);
}

//------------------------------------------------------------
//Func : slot_reset
//a slot back to empty, the host buffers of its kept states kept (st_pfx_pos 0: nothing in it is used until the next save
//writes it). Allocating it again per session cost Qwen3.5-35B-A3B about 27 ms per new session (63 MB of new pages before
//the copy)
//  in: s — slot
// out: none
//------------------------------------------------------------
void slot_reset(slot_t & s)
{
    std::vector<uint8_t> pfx = std::move(s.st_pfx), turn = std::move(s.st_turn);
    void * pinned = s.st_pfx_pinned, * turn_pinned = s.st_turn_pinned;
    s = slot_t();
    s.st_pfx = std::move(pfx);
    s.st_pfx_pinned = pinned;
    s.st_turn = std::move(turn);
    s.st_turn_pinned = turn_pinned;
}

//------------------------------------------------------------
//Func : states_out
//the slot's states, standing at a position for its owner, into a host buffer
//  in: e — engine; s — slot; si — slot index; pos — where they must stand
//  in: buf, pinned (in/out) — the buffer (sized here) and its registration
// out: true when copied; false: the buffer is cleared
//------------------------------------------------------------
bool states_out(qml_engine * e, slot_t & s, int si, uint32_t pos, std::vector<uint8_t> & buf, void *& pinned)
{
    const uint64_t sb = qml_exec_state_bytes(e->x);
    int32_t at = -1;
    uint64_t owner = 0;
    buf.resize(sb);
    // the buffer pinned once (kept across sessions: slot_reset): the copies from the device run at the bus's speed (pageable,
    // 63 MB of Qwen3.5-35B-A3B states took about 11 ms on RTX 4090's PCIe 3.0)
    if (sb && e->be->kind == QML_BACKEND_CUDA && pinned != buf.data())
    {
        if (pinned)
            cudaHostUnregister(pinned);
        pinned = cudaHostRegister(buf.data(), sb, cudaHostRegisterDefault) == cudaSuccess ? buf.data() : nullptr;
        cudaGetLastError();
    }
    if (sb && qml_exec_state_save(e->x, QML_CAST(uint32_t, si), buf.data(), sb, &at, &owner) == QML_OK && at == QML_CAST(int32_t, pos) &&
        owner == s.owner)
        return true;
    buf.clear();
    return false;
}

//------------------------------------------------------------
//Func : keep_pfx_states
//the slot's states stand at the system prefix end for its owner: keep a host copy
//  in: e — engine; s — slot; si — slot index; P — prefix rows
// out: true when kept
//------------------------------------------------------------
bool keep_pfx_states(qml_engine * e, slot_t & s, int si, uint32_t P)
{
    const bool ok = states_out(e, s, si, P, s.st_pfx, s.st_pfx_pinned);
    s.st_pfx_pos = ok ? P : 0;
    s.st_pfx_hash = ok ? rows_hash(s.rows, P) : 0;
    return ok;
}

//------------------------------------------------------------
//Func : states_fixed
//  in: e — engine
// out: true when the model's states stand only where the last pass left them (recurrent layers; the DeepSeek-V4.1 executor,
//      whose one place to go back to is the last prompt's end): not a sliding-window ring alone, which goes back
//------------------------------------------------------------
bool states_fixed(const qml_engine * e)
{
    return qml_exec_state_bytes(e->x) && !(e->model->hparams.n_swa && e->model->hparams.swa_ring);
}

//------------------------------------------------------------
//Func : turn_states_ok
//  in: s — slot; to — position wanted
// out: true when the slot keeps states past its system prefix, at or before `to`, for its current rows
//------------------------------------------------------------
bool turn_states_ok(const slot_t & s, uint32_t to)
{
    return s.st_turn_pos > prefix_rows(s.rows) && s.st_turn_pos <= to && s.st_turn_pos <= s.rows.size() && !s.st_turn.empty() && s.images.empty() &&
           s.st_turn_hash == rows_hash(s.rows, s.st_turn_pos);
}

//------------------------------------------------------------
//Func : keep_turn_states
//the slot's states stand at pos, at or before its last exchange's first row: keep a host copy
//  in: e — engine; s — slot; si — slot index; pos
// out: none
//------------------------------------------------------------
void keep_turn_states(qml_engine * e, slot_t & s, int si, uint32_t pos)
{
    const bool ok = states_out(e, s, si, pos, s.st_turn, s.st_turn_pinned);
    s.st_turn_pos = ok ? pos : 0;
    s.st_turn_hash = ok ? rows_hash(s.rows, pos) : 0;
}

//------------------------------------------------------------
//Func : turn_states_load
//the slot goes back to its kept turn states (the KV rows before them are still in place)
//  in: e — engine; s — slot; si — slot index; to — position wanted, at most its KV rows
// out: true when it stands there now (s.n_kv set), false when nothing changed
//------------------------------------------------------------
bool turn_states_load(qml_engine * e, slot_t & s, uint32_t si, uint32_t to)
{
    if (!turn_states_ok(s, std::min(to, s.n_kv)) ||
        qml_exec_state_load(e->x, si, s.st_turn.data(), s.st_turn.size(), QML_CAST(int32_t, s.st_turn_pos), s.owner) != QML_OK)
        return false;
    s.n_kv = s.st_turn_pos;
    return true;
}

const int64_t k_usage_ttl_us = 10000000;    // a tenant's stored sessions / bytes are read again after this
// QML_REQ_TRACE (env, any value): one log line per finished request with its stage times (req_t.tr)
enum { TR_PREP_AT, TR_PREP, TR_RIG, TR_KN, TR_SLOT, TR_RESTORE, TR_ROWS, TR_LOG, TR_FIN_LOG, TR_FIN_CAP, TR_FIN_RIG, TR_FIN_EMB, TR_N };
const uint32_t k_recall_range_budget = 4096;   // qml_request_t recall_range: its token budget when the request gives none
const int     k_rig_reinject_turns = 8;     // a RIG row injected this many turns back may be injected again (two
// recalled turns (RIG turn mode): the text key of a turn's rows and the
// recalled turns among stored rows (defined with the RIG selection below)
std::string rows_key(const qml_engine * e, const qml_token_rec_t * rows, size_t n);
void recalled_of(const qml_engine * e, const std::vector<qml_token_rec_t> & rows, std::vector<std::pair<int64_t, std::string>> & out);
                                            // exchanges: records turn, reply, question, answer each)

//------------------------------------------------------------
//Func : ctx_cap
//  in: e — engine; q — request
// out: the request's context cap (the tenant's max_ctx when lower; internal requests: the engine's)
//------------------------------------------------------------
uint32_t ctx_cap(const qml_engine * e, const req_t * q)
{
    return q->max_ctx ? q->max_ctx : e->max_ctx;
}

//------------------------------------------------------------
//Func : window_of
//  in: e — engine; q — request
// out: the TAWT window of the request in tokens (0 = off): the engine's, or 3/4 of a tenant cap below the engine's context
//------------------------------------------------------------
uint32_t window_of(const qml_engine * e, const req_t * q)
{
    const uint32_t cap = ctx_cap(e, q);
    return cap < e->max_ctx ? std::min(e->p.restore_window, cap - cap / 4) : std::min(e->p.restore_window, e->max_ctx);
}

//------------------------------------------------------------
//Func : reserve_of
//  in: e — engine; np — the request's answer limit (req_np); W — its window (window_of)
// out: tokens kept free for the answer and the end of the turn when the window or the KV pool is checked
//------------------------------------------------------------
uint32_t reserve_of(const qml_engine * e, int32_t np, uint32_t W)
{
    return std::min<uint32_t>(QML_CAST(uint32_t, std::max(np, 1)), W / 4) + 2 + QML_CAST(uint32_t, e->close_suffix.size());
}

const uint32_t k_room_min = 256;      // answer_room: less room than this is not worth computing the rows again

//------------------------------------------------------------
//Func : last_reserve_of
//the tokens kept free for the answer beside the last exchange (qml_window_plan). An answer that reaches the end of the context
//goes on (answer_room, which archives that exchange when nothing else is left), so a little room is enough to keep what the
//question most likely asks about. With the whole reserve, a quarter of the window, an answer that filled 9 tenths of the window was
//archived by the next question (Qwen4-35B-A3B, 4,608 tokens: 4,210 rows and a question of 57)
//  in: q — request; reserve — reserve_of
// out: tokens; the whole reserve for a request whose answer ends at the context
//------------------------------------------------------------
uint32_t last_reserve_of(const req_t * q, uint32_t reserve)
{
    return q->raw_session || q->sibling || q->peer_len || q->r.n_choices > 1 ? reserve : std::min(reserve, k_room_min / 2);
}

//------------------------------------------------------------
//Func : logits_finite
//a draw's logits hold no NaN and no +inf (-inf is a mask: grammar, ignore_eos); a forward that produced them (a kernel
//fault, an overflow) is not sampled: the request fails and its slot's KV is dropped, so the session restores from its
//token log (step 11)
//  in: v — logits; n — n_vocab
// out: true when every value is finite or -inf
//------------------------------------------------------------
bool logits_finite(const float * v, uint32_t n)
{
    bool bad = false;
    for (uint32_t i = 0; i < n; i++)
        bad |= !(v[i] < INFINITY);                             // NaN and +inf compare false
    return !bad;
}

//------------------------------------------------------------
//Func : mask_eog
//ignore_eos: the end-of-generation ids out of the draw
//  in: e — engine; lg (in/out) — logits
// out: none
//------------------------------------------------------------
void mask_eog(const qml_engine * e, float * lg)
{
    const qml_vocab_info_t & v = e->model->vocab;
    for (uint32_t i = 0; i < v.n_eog; i++)
        if (v.eog_ids[i] >= 0 && QML_CAST(uint32_t, v.eog_ids[i]) < e->n_vocab)
            lg[v.eog_ids[i]] = -INFINITY;
    if (e->eog_return < 0 && e->eog_close >= 0)
        lg[e->eog_close] = -INFINITY;
}

//------------------------------------------------------------
//Func : mask_han
//block_char_china: the tokens holding a Han ideograph or kana out of the draw (1), those holding kana (2), kana or a
//simplified-only ideograph (3), a simplified-only ideograph (4)
//  in: e — engine; lg (in/out) — logits; mode — qml_sampling_params_t.block_char_china
// out: none
//------------------------------------------------------------
void mask_han(const qml_engine * e, float * lg, uint8_t mode)
{
    const size_t k = e->n_kana, ks = k + e->n_simp;
    const size_t a = mode == 4 ? k : 0, b = mode == 1 ? e->han_ids.size() : mode == 2 ? k : mode == 3 || mode == 4 ? ks : 0;
    for (size_t i = a; i < b; i++)
        lg[e->han_ids[i]] = -INFINITY;
}

//------------------------------------------------------------
//Func : mask_other
//block_char_other: the tokens holding a letter of another script (other_ids) out of the draw
//  in: e — engine; lg (in/out) — logits
// out: none
//------------------------------------------------------------
void mask_other(const qml_engine * e, float * lg)
{
    for (const int32_t id : e->other_ids)
        lg[id] = -INFINITY;
}

//------------------------------------------------------------
//Func : is_han_simplified
//  in: c — a code point
// out: true for a simplified-only Han ideograph (k_han_simplified: in GB 2312, in none of the Japanese, Korean and Big5 sets)
//------------------------------------------------------------
bool is_han_simplified(uint32_t c)
{
    return c >= 0x4E00 && c <= 0x9FFF && std::binary_search(std::begin(k_han_simplified), std::end(k_han_simplified), QML_CAST(uint16_t, c));
}

//------------------------------------------------------------
//Func : is_han
//  in: c — a code point
// out: true for a Han ideograph (CJK Unified Ideographs and extension A, compatibility ideographs, the supplementary
//      ideographic planes)
//------------------------------------------------------------
bool is_han(uint32_t c)
{
    return (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x323AF);
}

//------------------------------------------------------------
//Func : is_kana
//  in: c — a code point
// out: true for kana (Hiragana, Katakana and its phonetic extensions, halfwidth Katakana, the kana supplements) except the
//      Katakana middle dots U+30FB / U+FF65 (Korean text uses them as punctuation)
//------------------------------------------------------------
bool is_kana(uint32_t c)
{
    return ((c >= 0x3041 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F) || (c >= 0x1AFF0 && c <= 0x1B16F)) && c != 0x30FB;
}

//------------------------------------------------------------
//Func : han_ids_of
//the tokens whose text holds a Han ideograph or kana (is_kana; a Korean answer said "컴파일러への 힌트"
//with the ideographs kept out, RTX 4090 Qwen4-35B-A3B), or ends in the first bytes of one (a byte-level vocabulary spells
//rare ideographs in pieces: UTF-8 lead byte E3 with a second byte 81 - 83, 87 or 90 - BF, E4 - E9, EF A4 - AB, F0 9B or
//A0 - B2)
//  in: e — engine (tok, n_vocab); n_kana (out) — the ids holding kana (or its first bytes) come first, so many; n_simp (out)
//      — then the ids holding a simplified-only ideograph (is_han_simplified; Hanja asked, a Korean answer
//      wrote "读音", "含义"), so many
// out: the ids: those holding kana in order, those holding a simplified-only ideograph in order, then the others in order
//------------------------------------------------------------
std::vector<int32_t> han_ids_of(const qml_engine * e, uint32_t * n_kana, uint32_t * n_simp)
{
    std::vector<int32_t> ids, simp, han;
    char buf[512];
    for (uint32_t i = 0; i < e->n_vocab; i++)
    {
        const int32_t k = qml_token_piece(e->tok, QML_CAST(int32_t, i), 0, buf, sizeof buf);   // control tokens: ""
        const uint8_t * b = QML_PTR_CAST(const uint8_t *, buf);
        bool hz = false, kana = false, sc = false;
        for (int32_t j = 0; j < k && !kana;)
        {
            const uint8_t c = b[j];
            const int32_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
            if (n == 1)
            {
                j++;
                continue;
            }
            if (j + n > k)
            {
                // a sequence cut at the token's end: its lead bytes say whether it starts an ideograph
                const uint8_t c1 = j + 1 < k ? b[j + 1] : 0;
                // (a lone E3 may start either: with the kana)
                kana = kana || (c == 0xE3 && (j + 1 >= k || (c1 >= 0x81 && c1 <= 0x83) || c1 == 0x87)) || (c == 0xF0 && c1 == 0x9B);
                hz = hz || (c == 0xE3 && c1 >= 0x90) || (c >= 0xE4 && c <= 0xE9) || (c == 0xEF && (j + 1 >= k || (c1 >= 0xA4 && c1 <= 0xAB))) ||
                     (c == 0xF0 && (j + 1 >= k || (c1 >= 0xA0 && c1 <= 0xB2)));
                break;
            }
            uint32_t cp = c & (n == 2 ? 0x1F : n == 3 ? 0x0F : 0x07);
            for (int32_t q = 1; q < n; q++)
                cp = (cp << 6) | (b[j + q] & 0x3F);
            hz = hz || is_han(cp), kana = kana || is_kana(cp), sc = sc || is_han_simplified(cp);
            j += n;
        }
        if (kana)
            ids.push_back(QML_CAST(int32_t, i));
        else if (sc)
            simp.push_back(QML_CAST(int32_t, i));
        else if (hz)
            han.push_back(QML_CAST(int32_t, i));
    }
    *n_kana = QML_CAST(uint32_t, ids.size()), *n_simp = QML_CAST(uint32_t, simp.size());
    ids.insert(ids.end(), simp.begin(), simp.end());
    ids.insert(ids.end(), han.begin(), han.end());
    return ids;
}

//------------------------------------------------------------
//Func : other_ids_of
//the tokens whose text holds a letter of a script other than Hangul, Latin, Greek and the Han / kana of han_ids_of
//(is_other_script; a Korean answer wrote "секрет" and "تشکیل", RTX 4070 Laptop Qwen4-35B-A3B), or ends in
//the first bytes of one (a byte-level vocabulary spells rare letters in pieces): UTF-8 lead byte D0 - DF (U+0400-07FF), E0
//(U+0800-0FFF), E1 with a second byte 80 - 83, 88 - AA or AC - B3, E2 B0 or B2 - B7, EA 80 - 9B, A0 - A4, A6 - AB or AE - AF,
//EF AD - B7 or BA, F0 90 - 9A or 9E. A lone E1 does not count (it starts Hangul Jamo and Vietnamese too), nor a lone E2, EA,
//EF or F0 (punctuation, Hangul syllables, fullwidth forms, emoji)
//  in: e — engine (tok, n_vocab)
// out: the ids in order
//------------------------------------------------------------
std::vector<int32_t> other_ids_of(const qml_engine * e)
{
    std::vector<int32_t> ids;
    char buf[512];
    for (uint32_t i = 0; i < e->n_vocab; i++)
    {
        const int32_t k = qml_token_piece(e->tok, QML_CAST(int32_t, i), 0, buf, sizeof buf);   // control tokens: ""
        const uint8_t * b = QML_PTR_CAST(const uint8_t *, buf);
        bool oth = false;
        for (int32_t j = 0; j < k && !oth;)
        {
            const uint8_t c = b[j];
            const int32_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
            if (n == 1)
            {
                j++;
                continue;
            }
            if (j + n > k)
            {
                // a sequence cut at the token's end: its lead bytes say whether it starts such a letter
                const bool one = j + 1 >= k;
                const uint8_t c1 = one ? 0 : b[j + 1];
                oth = (c >= 0xD0 && c <= 0xDF) || c == 0xE0 ||
                      (c == 0xE1 && !one && (c1 <= 0x83 || (c1 >= 0x88 && c1 <= 0xAA) || (c1 >= 0xAC && c1 <= 0xB3))) ||
                      (c == 0xE2 && !one && (c1 == 0xB0 || (c1 >= 0xB2 && c1 <= 0xB7))) ||
                      (c == 0xEA && !one && (c1 <= 0x9B || (c1 >= 0xA0 && c1 <= 0xA4) || (c1 >= 0xA6 && c1 <= 0xAB) || c1 == 0xAE || c1 == 0xAF)) ||
                      (c == 0xEF && !one && ((c1 >= 0xAD && c1 <= 0xB7) || c1 == 0xBA)) ||
                      (c == 0xF0 && !one && ((c1 >= 0x90 && c1 <= 0x9A) || c1 == 0x9E));
                break;
            }
            uint32_t cp = c & (n == 2 ? 0x1F : n == 3 ? 0x0F : 0x07);
            for (int32_t q = 1; q < n; q++)
                cp = (cp << 6) | (b[j + q] & 0x3F);
            oth = is_other_script(cp);
            j += n;
        }
        if (oth)
            ids.push_back(QML_CAST(int32_t, i));
    }
    return ids;
}

//------------------------------------------------------------
//Func : is_eog
//  in: e — engine; t — token
// out: true for an end-of-generation id of the vocabulary
//------------------------------------------------------------
bool is_eog(const qml_engine * e, int32_t t)
{
    const qml_vocab_info_t & v = e->model->vocab;
    for (uint32_t i = 0; i < v.n_eog; i++)
        if (v.eog_ids[i] == t)
            return true;
    // the template's end of turn ends generation too, except harmony's "<|end|>": it closes the
    // analysis message the model writes before the final one
    return e->eog_return < 0 && t == e->eog_close;
}

//------------------------------------------------------------
//Func : tm_tenant
//  in: e — engine; id — session
// out: tenant aggregate (NULL when the table is full)
//------------------------------------------------------------
qml_tm_tenant_t * tm_tenant(qml_engine * e, const qml_identity_t & id)
{
    return qml_tm_tenant(e->tm, id.tenant_id);
}

//------------------------------------------------------------
//Func : add64
//relaxed atomic add on a 64-bit telemetry counter
//  in: f — counter; v — amount (negative allowed)
// out: none
//------------------------------------------------------------
inline void add64(uint64_t * f, int64_t v)
{
    __atomic_fetch_add(f, QML_CAST(uint64_t, v), __ATOMIC_RELAXED);
}

//------------------------------------------------------------
//Func : add32
//relaxed atomic add on a 32-bit telemetry counter
//  in: f — counter; v — amount (negative allowed)
// out: none
//------------------------------------------------------------
inline void add32(uint32_t * f, int32_t v)
{
    __atomic_fetch_add(f, QML_CAST(uint32_t, v), __ATOMIC_RELAXED);
}

//------------------------------------------------------------
//Func : build_qtf
//QTF image and view of a slot's rows
//  in: e — engine; s — slot; buf (out) — image; v (out) — view into buf
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t build_qtf(const qml_engine * e, const slot_t & s, std::vector<uint8_t> & buf, qml_qtf_view_t & v)
{
    qml_qtf_header_t h;
    memset(&h, 0, sizeof h);
    h.owner_hash = s.owner;
    (void) e;
    const uint32_t n = QML_CAST(uint32_t, s.rows.size());
    buf.assign(qml_qtf_bytes(n), 0);
    qml_status_t r = qml_qtf_build(&h, s.rows.data(), n, buf.data(), buf.size());
    return r == QML_OK ? qml_qtf_view(buf.data(), buf.size(), &v) : r;
}

//------------------------------------------------------------
//Func : slot_evict
//drops the session resident in a slot (its KV is already captured)
//  in: e — engine; s — slot (no active request); unlock — release the store lock
// out: none
//------------------------------------------------------------
void slot_evict(qml_engine * e, slot_t & s, bool unlock)
{
    if (!s.owner)
        return;
    const uint32_t i = QML_CAST(uint32_t, &s - e->slots.data());
    // the KV is no longer needed (captures already copied it to the host); the store lock is
    // released after the persister wrote those captures — by the commit thread, so the batching
    // loop does not wait for the disk
    if (unlock && e->t_release)
    {
        {
            std::lock_guard<std::mutex> g(e->mu);
            e->unlocks[s.owner] = { s.id, s.epoch };
        }
        const uint64_t owner = s.owner;
        qml_topic_publish(e->t_release, owner, &owner, sizeof owner, -1);
    }
    else if (unlock)
    {
        qml_persist_flush(e->per, s.owner);
        e->store->ops->session_unlock(e->store, &s.id, s.epoch);
    }
    qml_exec_step_wait(e->x);                         // a decode step queued ahead may still write the slot
    qml_kv_pool_release(e->pool, i);
    qml_tm_event(e->tm, QML_TM_EV_EVICT, &s.id, QML_CAST(int64_t, s.n_kv) * QML_CAST(int64_t, e->run.geom.bytes_per_token), 1);
    set_repair(e, s, false);                                  // the KV is gone: a restore rebuilds from the log
    slot_reset(s);
}

//------------------------------------------------------------
//Func : pick_slot
//slot for a session: its resident slot, a free one, or the LRU idle one (evicted)
//  in: e — engine; owner — session hash; resident (out) — the session was resident
// out: slot index, -1 when every slot runs a request or is in TAWT repair
//------------------------------------------------------------
int pick_slot(qml_engine * e, uint64_t owner, bool * resident)
{
    *resident = false;
    int free_i = -1, lru = -1;
    for (size_t i = 0; i < e->slots.size(); i++)
    {
        slot_t & s = e->slots[i];
        if (s.owner == owner)
        {
            *resident = true;
            return QML_CAST(int, i);
        }
        if (!s.owner && free_i < 0)
            free_i = QML_CAST(int, i);
        // a slot in TAWT repair is not evicted: its stored KV is STALE until the repaired KV is captured (TAWT archive first:
        // evicted, the session restored by REBUILD after a restart under load)
        if (s.owner && !s.active && !s.repair && (lru < 0 || s.last_use_us < e->slots[QML_CAST(size_t, lru)].last_use_us))
            lru = QML_CAST(int, i);
    }
    if (free_i >= 0)
        return free_i;
    if (lru >= 0)
        slot_evict(e, e->slots[QML_CAST(size_t, lru)], true);
    return lru;
}

//------------------------------------------------------------
//Func : append_rows
//turn rows -> token log (durable token log) and the slot mirror
//  in: e — engine; s — slot; rows, n — rows
// out: QML_OK, QML_ERR_BUSY (fenced: another process took the session)
//------------------------------------------------------------
qml_status_t append_rows(qml_engine * e, slot_t & s, const qml_token_rec_t * rows, size_t n)
{
    if (!n)
        return QML_OK;
    qml_status_t r = e->store->ops->log_append(e->store, &s.id, s.epoch, rows, n);
    if (r == QML_OK)
        s.rows.insert(s.rows.end(), rows, rows + n);
    return r;
}

uint64_t kv_room(qml_engine * e, uint32_t i, uint64_t want);
int32_t req_np(const qml_engine * e, const qml_request_t & r);

bool think_off_of(const qml_engine * e, const req_t * q);

//------------------------------------------------------------
//Func : restore_slot
//binds a slot to a session, locks it in the store and materializes its KV
//  in: e — engine; s — slot (free); q — request; leave_tail — rows past the stored KV left to the request's prefill
//      (one pass over the context less; s.tail_rows says how many)
// out: QML_OK, QML_ERR_BUSY (locked by another process), store / materializer errors
//------------------------------------------------------------
qml_status_t restore_slot(qml_engine * e, slot_t & s, req_t * q, bool leave_tail)
{
    const uint32_t i = QML_CAST(uint32_t, &s - e->slots.data());
    int64_t epoch = 0;
    qml_status_t r;
    const bool use_pre = q->prepared && !q->pre_resident;  // prepared while resident: no lock was taken there
    if (use_pre)
    {
        // qml/turn/prepare took the lock and read the row and the log
        r = q->pre_st;
        epoch = q->pre_epoch;
        if (r != QML_OK)
        {
            if (q->pre_locked)
                e->store->ops->session_unlock(e->store, &q->id, epoch);
            q->pre_locked = false;
            return r;
        }
        q->pre_locked = false;                                 // the slot owns the lock from here
    }
    else
    {
        {
            std::unique_lock<std::mutex> g(e->mu);
            e->unlocks.erase(q->id.hash);                      // back before its deferred unlock: keep the lock
            unlock_wait(e, g, q->id.hash);
        }
        qml_persist_flush(e->per, q->id.hash);                 // pending captures first (see prepare_fn)
        r = e->store->ops->session_lock(e->store, &q->id, e->node_id, getpid(), &epoch);
        if (r != QML_OK)
            return r;
    }
    s.owner = q->id.hash;
    s.id = q->id;
    s.epoch = epoch;
    s.renew_ms = now_us() / 1000;
    r = qml_kv_pool_bind(e->pool, i, q->id.hash);
    if (r != QML_OK)
    {
        e->store->ops->session_unlock(e->store, &q->id, epoch);
        slot_reset(s);
        return r;
    }
    qml_session_meta_t meta;
    if (use_pre)
    {
        meta = q->pre_meta;
        s.rows.swap(q->pre_rows);
        recalled_of(e, s.rows, s.recalled);
    }
    else
    {
        r = e->store->ops->session_get(e->store, &q->id, &meta);
        if (r != QML_OK)
            return r;
        qml_token_rec_t * recs = nullptr;
        size_t nr = 0;
        r = e->store->ops->log_read(e->store, &q->id, &recs, &nr);
        if (r != QML_OK)
            return r;
        s.rows.assign(recs, recs + nr);
        free(recs);
        recalled_of(e, s.rows, s.recalled);
    }
    const size_t n = s.rows.size();
    for (const auto & row : s.rows)
        s.last_turn = std::max(s.last_turn, row.turn_no);
    if ((r = img_load(e, s)) != QML_OK)                         // the images of its rows (qml_image)
        return r;
    qml_chat_date_init(&s.date, 0, e->p.tz_offset_min, e->date_enabled);
    s.date.fixed_day = meta.chat_fixed_day;
    s.date.last_day = meta.chat_last_day;
    // the token log holds token ids of the tokenizer that wrote it: under another one they would be other text.
    // A row without a fingerprint (a new session, an older schema) gets this
    // engine's at the end of the turn
    static const uint8_t k_zero[32] = {};
    const bool vocab_known = memcmp(meta.vocab_fp, k_zero, 32) != 0;
    if (vocab_known && memcmp(meta.vocab_fp, e->vocab_fp, 32) != 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_MISMATCH), "session %s was written under another tokenizer "
                             "(its token log is not read under this model's vocabulary)", q->id.session_id);
    s.vocab_set = vocab_known;
    if (!n)
        return QML_OK;                                         // new session: nothing to restore (path stays 0xFF)
    if (n + 1 > e->max_ctx && leave_tail && window_of(e, q))
    {
        // a log that fills max_ctx (an answer that ran to the end of the window): no KV is restored, the request's
        // tawt_cut cuts the log (tawt_cut_log) and its prefill computes the kept rows. Before, every later request of
        // such a session failed with "session of N tokens > max_ctx" (400)
        s.n_kv = 0;
        s.tail_rows = QML_CAST(uint32_t, n);
        s.kv_think_off = think_off_of(e, q);
        return QML_OK;
    }
    if (n + 1 > e->max_ctx)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_TOO_LARGE), "session of %zu tokens > max_ctx %u", n,
                             e->max_ctx);
    kv_room(e, i, n + k_kv_pad);                               // idle sessions make way for a long one
    if (think_off_of(e, q))
    {
        // stored KV is thinking-on KV (think_align): the request's prefill computes the session with thinking off
        s.n_kv = 0;
        s.tail_rows = QML_CAST(uint32_t, n);
        s.kv_think_off = true;
        return QML_OK;
    }
    std::vector<uint8_t> qb;
    qml_qtf_view_t v;
    if ((r = build_qtf(e, s, qb, v)) != QML_OK)
        return r;
    qml_iskv_chain_t ch;
    memset(&ch, 0, sizeof ch);
    e->store->ops->seg_chain(e->store, q->id.hash, &ch);
    qml_mat_plan_t plan, eff;
    qml_materialize_plan(e->mat, &q->id, meta.version, &ch, &v, &plan);
    if (e->p.restore_cost && plan.path != QML_RESTORE_REBUILD && plan.n_from_kv >= (1u << k_rate_b0))
    {
        // the tokens the plan reads from stored KV, at the measured restore cost, against computing them at the
        // prefill cost of the whole length (the rest is computed either way). Every 16th choice of prefill in a row
        // for a length reads the KV anyway, so the restore figure follows changes (page cache, disk, codec)
        const int b = rate_bucket(plan.n_from_kv);
        const uint32_t kv = rate_get(e->rate_kv, plan.n_from_kv), pf = rate_get(e->rate_pf, QML_CAST(uint32_t, n));
        if (kv && pf && QML_CAST(double, plan.n_from_kv) * kv > QML_CAST(double, plan.n_from_kv) * pf * 1.1 && ++e->by_prefill_run[b] % 16)
        {
            memset(&plan, 0, sizeof plan);
            plan.path = QML_RESTORE_REBUILD;
            stat(e, ST_RESTORE_BY_PREFILL, 1);
        }
        else
            e->by_prefill_run[b] = 0;
    }
    const int64_t t0 = now_us();
    plan.leave_tail = leave_tail ? 1 : 0;
    r = qml_materialize_run(e->mat, &q->id, &plan, &ch, &v, i);
    if (r == QML_ERR_MISMATCH || QML_IS(r, QML_E_MISMATCH))
    {
        qml_mat_plan_t rb;
        memset(&rb, 0, sizeof rb);
        rb.path = QML_RESTORE_REBUILD;
        r = qml_materialize_run(e->mat, &q->id, &rb, &ch, &v, i);
    }
    free(ch.segs);
    if (r != QML_OK)
        return r;
    qml_materialize_last(e->mat, &eff);
    if (eff.n_from_kv)
        rate_add(e->rate_kv, eff.n_from_kv, eff.us_kv);
    if (eff.n_prefill >= (1u << k_rate_b0))
        rate_add(e->rate_pf, QML_CAST(uint32_t, n), QML_CAST(int64_t, QML_CAST(double, eff.us_prefill) * QML_CAST(double, n) / eff.n_prefill));
    s.n_kv = eff.leave_tail ? eff.n_from_kv : QML_CAST(uint32_t, n);
    s.kv_think_off = false;                                    // stored KV and the materializer's rebuild: thinking on
    // the materializer computes rows from token ids alone: image rows it computed are wrong (no encoder rows, no h / w
    // positions), so the request's prefill computes the session from the start (img_pass)
    for (const img_block_t & b : img_blocks(s, n))
        if (eff.n_prefill && b.row0 + b.n > eff.n_from_kv)
        {
            s.n_kv = 0;
            break;
        }
    s.tail_rows = QML_CAST(uint32_t, n) - s.n_kv;
    q->res.t_restore_us = now_us() - t0;
    q->res.n_restored = eff.n_from_kv;
    q->res.n_prefill += eff.n_prefill;
    q->res.restore_path = eff.path;
    qml_tm_event(e->tm, QML_TM_EV_RESTORE_DONE, &q->id, eff.n_from_kv, eff.path);
    return QML_OK;
}

void         slot_back(qml_engine * e, slot_t & s, uint32_t to);
qml_status_t answer_rewind(qml_engine * e, req_t * q);

//------------------------------------------------------------
//Func : history_cut
//TAWT for a new session that starts from a client's message list (prefix caching found no session: Open WebUI sends
//the whole conversation on every request): when the list does not fit the window, its oldest turns go to the archive
//as a running session's would (searchable, RIG), and the session holds the system part, the most recent turns
//(at most tawt_keep / half the window) and the new turn. Before, such a request failed with "context full" (400)
//although the same conversation held as a session would have kept going. No KV exists yet, so nothing moves on the
//device: the rows are logged, the log is trimmed, and the kept rows are computed by this turn.
//Also for a session whose last messages are written again (conv_align): they are rows of the turn, which tawt_cut does not cut. When
//they do not fit even without the rest of the session, that rest goes with them. Before, a question of 20 tokens after an answer that
//had filled the context failed with "context full" (Orin, 3,584 tokens: 115 rows + the answer). Turns recalled for the question stay
//  in: e; s — slot (new session: no rows; else its KV goes back to the system part); q — request; rows (in/out) — the turn's rows
// out: QML_OK (cut done or nothing to cut; a last message that alone does not fit is left to the context check),
//      store errors
//------------------------------------------------------------
qml_status_t history_cut(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & rows)
{
    const uint32_t W = window_of(e, q);
    const uint32_t reserve = reserve_of(e, req_np(e, q->r), W);
    size_t n = rows.size();
    const size_t n0 = s.rows.size();                           // a session's rows before the turn's
    if (!W || (!n0 && n + reserve <= W))
        return QML_OK;
    uint32_t P = n0 ? prefix_rows(s.rows) : 0;
    while (!n0 && P < n && (rows[P].flags & QML_TOK_SYSTEM_PFX))
        P++;
    if (n0 && (q->realign_from < 0 || q->peer_len || P + n + last_reserve_of(q, reserve) <= W))
        return QML_OK;                                         // tawt_cut makes the room
    const size_t lo = n0 ? 0 : P;                              // the first row of the turn's that may go
    // the last message (the question, or the tool results) starts at the last turn start that is not the answer's
    size_t cur = n;
    for (size_t i = n; i-- > lo;)
        if ((rows[i].flags & QML_TOK_TURN_START) && rows[i].role != QML_TURN_ASSISTANT)
        {
            cur = i;
            break;
        }
    if (cur == n || cur <= lo || (q->peer_len && q->peer_from < cur))
        return QML_OK;
    int64_t left = QML_CAST(int64_t, W) - P - QML_CAST(int64_t, n - cur) - reserve;
    if (left < 0)
        return QML_OK;                                         // the last message alone does not fit: context check
    // the turns recalled for this question stay in front of what is kept, when they fit
    std::vector<qml_token_rec_t> rec;
    if (n0)
    {
        for (size_t i = lo; i < cur; i++)
            if (rows[i].flags & QML_TOK_RECALLED)
                rec.push_back(rows[i]);
        if (QML_CAST(int64_t, rec.size()) > left)
        {
            q->res.n_injected -= std::min(q->res.n_injected, QML_CAST(uint32_t, rec.size()));
            rec.clear();
            s.injected.clear(), s.injected_turn.clear(), s.recalled.clear();   // not in the context: they may be recalled again
        }
        rows.erase(std::remove_if(rows.begin(), rows.begin() + QML_CAST(std::ptrdiff_t, cur), [](const qml_token_rec_t & x) { return (x.flags & QML_TOK_RECALLED) != 0; }),
                   rows.begin() + QML_CAST(std::ptrdiff_t, cur));
        cur -= n - rows.size();
        n = rows.size();
        left -= QML_CAST(int64_t, rec.size());
        for (size_t i = 0; i < n; i++)
            rows[i].pos = QML_CAST(int32_t, n0 + i);
    }
    const uint32_t keep = std::min<uint32_t>(e->p.tawt_keep ? e->p.tawt_keep : W / 2, QML_CAST(uint32_t, left));
    size_t c = cur;                                            // the kept history starts at a turn start
    for (size_t i = std::max<size_t>(n0 ? 0 : P + 1, cur > keep ? cur - keep : 0); i < cur; i++)
        if (rows[i].flags & QML_TOK_TURN_START)
        {
            c = i;
            break;
        }
    std::string raw, text;
    char piece[512];
    for (size_t i = P; i < n0 + c; i++)
    {
        const qml_token_rec_t & x = i < n0 ? s.rows[i] : rows[i - n0];
        if (x.flags & QML_TOK_RECALLED)
            continue;                                          // a recalled copy: its source is in the archive already
        int32_t k = qml_token_piece(e->tok, x.token_id, 0, piece, sizeof piece);
        if (k > 0)
            raw.append(piece, QML_CAST(size_t, k));
    }
    qml_utf8_sanitize(QML_PTR_CAST(const uint8_t *, raw.data()), raw.size(), text);
    qml_status_t r = QML_OK;
    if (n0)
    {
        // as tawt_cut: captures planned on the old rows and a rewind left for the commit shard go first
        qml_persist_flush(e->per, s.owner);
        r = answer_rewind(e, q);
        qml_kv_l2_drop(e->l2, s.owner);
        slot_back(e, s, P);
    }
    if (r == QML_OK)
        r = append_rows(e, s, rows.data(), c);
    if (r == QML_OK)
        r = e->store->ops->log_trim_to_archive(e->store, &s.id, s.epoch, QML_CAST(int32_t, n0 + c), text.c_str());
    if (r != QML_OK)
    {
        qml_log(QML_LOG_WARN, "engine", "TAWT archive of the history of %s failed: %s", s.id.session_id, qml_last_error_detail());
        return r;
    }
    const uint32_t M = QML_CAST(uint32_t, n0 + c - P);
    s.rows.resize(P);
    rows.erase(rows.begin(), rows.begin() + QML_CAST(std::ptrdiff_t, c));
    for (qml_token_rec_t & x : rows)
        x.pos -= QML_CAST(int32_t, M);
    if (n0)
    {
        rows.insert(rows.begin(), rec.begin(), rec.end());
        for (size_t i = 0; i < rows.size(); i++)
            rows[i].pos = QML_CAST(int32_t, P + i);
        s.tail_rows = P - s.n_kv;
        q->n_moved = 0;
    }
    if (q->peer_len)
        q->peer_from -= QML_CAST(uint32_t, c);
    q->res.n_archived += M;
    qml_tm_event(e->tm, QML_TM_EV_TAWT, &s.id, M, QML_CAST(int64_t, rows.size()));
    qml_log(QML_LOG_INFO, "engine", "TAWT: %s session %s from %zu rows of history: %u archived, %zu kept with the last message",
            n0 ? "aligned" : "new", s.id.session_id, n0 + n, M, rows.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : req_np
//tokens a request may generate: its n_predict, else the engine's n_predict_default, else (0) until the end of the turn
//or the context (llama.cpp n_predict -1, vLLM: the context left)
//  in: e; r — the request's parameters
// out: token count (INT32_MAX = up to the context)
//------------------------------------------------------------
int32_t req_np(const qml_engine * e, const qml_request_t & r)
{
    return r.sampling.n_predict > 0 ? r.sampling.n_predict : e->p.n_predict_default ? QML_CAST(int32_t, e->p.n_predict_default) : INT32_MAX;
}

uint32_t answer_drop(qml_engine * e, const slot_t & s);
void     answer_ahead_take(qml_engine * e, req_t * q, slot_t & s, bool keep);

//------------------------------------------------------------
//Func : recalled_from
//  in: rows; from — first row looked at
// out: lowest turn number of the recalled turns from there on (their numbers grow with their place), INT64_MAX without one
//------------------------------------------------------------
int64_t recalled_from(const std::vector<qml_token_rec_t> & rows, size_t from)
{
    int64_t m = INT64_MAX;
    for (size_t i = from; i < rows.size(); i++)
        if ((rows[i].flags & QML_TOK_RECALLED) && rows[i].turn_no < m)
            m = rows[i].turn_no;
    return m;
}
bool     answer_ahead_drop(qml_engine * e, slot_t & s);

#include "engine/runtime/qml_engine_window.inc"

//------------------------------------------------------------
//Func : turn_closed
//  in: e — engine; rows — token log
// out: true when the log ends with the template's end of turn (EOG + suffix)
//------------------------------------------------------------
bool turn_closed(const qml_engine * e, const std::vector<qml_token_rec_t> & rows)
{
    const size_t n = rows.size(), k = e->close_suffix.size();
    if (n && e->eog_cont >= 0 && rows[n - 1].token_id == e->eog_cont && (rows[n - 1].flags & QML_TOK_EOG))
        return true;                                           // tool calls: the results go on in this turn
    if (n < k + 1 || !(rows[n - 1 - k].flags & QML_TOK_EOG))
        return false;
    for (size_t j = 0; j < k; j++)
        if (rows[n - k + j].token_id != e->close_suffix[j])
            return false;
    return true;
}

//------------------------------------------------------------
//Func : jinja_trim_text
//  in: t — text
// out: t without ASCII white space at both ends (Jinja "trim" of the Llama 3 template)
//------------------------------------------------------------
std::string jinja_trim_text(const std::string & t)
{
    const size_t a = t.find_first_not_of(" \t\r\n\f\v");
    if (a == std::string::npos)
        return std::string();
    return t.substr(a, t.find_last_not_of(" \t\r\n\f\v") - a + 1);
}

//------------------------------------------------------------
//Func : msg_split
//an assistant message whose content carries its reasoning ("<think>…</think>answer", as clients send an answer
//back): reasoning and content apart, as the template takes them (Qwen3: content.split('</think>')), so the template
//decides what history keeps (it drops the reasoning of answers before the last question). Before, the text went in
//whole and every earlier answer kept its block
//  in: e; m (in/out)
// out: none
//------------------------------------------------------------
void msg_split(const qml_engine * e, msg_t & m)
{
    if (m.role != QML_TURN_ASSISTANT || !m.reasoning.empty() || e->r_close.empty() || m.text.find(e->r_close) == std::string::npos)
        return;
    std::string content, reasoning;
    qml_chat_answer_split(m.text.data(), m.text.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
    m.text = content;
    m.reasoning = reasoning;
}

//------------------------------------------------------------
//Func : file_inline
//--file-inline-tokens: a user message with attachment markers ("[attachment FILE-n: name, type, size; ...]", as the server
//writes them) gets each file's kept text after its marker line when the text is at most file_inline_tokens tokens and the
//caller may read the file; the same for the new turn and for the messages a client sends again (conv_align renders them
//alike). An image's OCR text is kept when the model first reads it (qml__read_attachment): from then on its message holds
//the text, so a client that sends the whole conversation (without the tool exchange) keeps it in the session's KV. RIG
//indexes q->user_text, the client's text with the markers only
//  in: e; q — request (its caller); text — the message
// out: the text with the files' texts
//------------------------------------------------------------
//------------------------------------------------------------
//Func : kept_text_fits
//--file-inline-tokens: an attachment's kept text when the caller may read it and it is at most file_inline_tokens tokens
//  in: e; q — request (its caller); id — attachment id; meta (out); body (out)
// out: true when body holds the text
//------------------------------------------------------------
bool kept_text_fits(qml_engine * e, const req_t * q, const std::string & id, qml_attach_meta_t * meta, std::string * body)
{
    if (!e->p.file_inline_tokens || !e->att || qml_attach_get(e->att, &q->r.who, id, meta, nullptr) != QML_OK ||
        qml_attach_text_get(e->att, id, body) != QML_OK || body->empty())
        return false;
    // tokens of the text, counted as the turn will hold them (one more than the limit is enough to say no)
    std::vector<int32_t> ids(std::min<size_t>(body->size(), QML_CAST(size_t, e->p.file_inline_tokens) + 1));
    const int32_t n = qml_tokenize(e->tok, body->data(), body->size(), QML_SRC_USER, 0, ids.data(), QML_CAST(int32_t, ids.size()));
    return n >= 0 && QML_CAST(uint32_t, n) <= e->p.file_inline_tokens;
}

//------------------------------------------------------------
//Func : files_not_indexed
//--file-inline-tokens: the chosen files (q->knowledge keys "tenant/f-...") whose reference index is not ready yet (a
//question right after the upload) go in whole for this turn when their kept text fits, as records of their own; a ready
//index (or none: encrypted) selects pieces as before
//  in: e; q — request; n (out) — files put in
// out: the block's lines ("- [name] text")
//------------------------------------------------------------
std::string files_not_indexed(qml_engine * e, const req_t * q, int * n)
{
    *n = 0;
    std::string out;
    size_t at = 0;
    while (e->p.file_inline_tokens && at < q->knowledge.size())
    {
        size_t eol = q->knowledge.find('\n', at);
        eol = eol == std::string::npos ? q->knowledge.size() : eol;
        const std::string key = q->knowledge.substr(at, eol - at);
        at = eol + 1;
        const size_t f = key.find("/f-");
        if (f == std::string::npos)
            continue;
        qml_attach_meta_t meta;
        std::string body;
        const std::string id = "att_" + key.substr(f + 3);
        if (!kept_text_fits(e, q, id, &meta, &body) || meta.index_state == "ready" || meta.index_state == "encrypted")
            continue;
        out += "- [" + meta.name + "] " + body + (body.back() == '\n' ? "" : "\n");
        (*n)++;
    }
    return out;
}

std::string file_inline(qml_engine * e, const req_t * q, const std::string & text)
{
    if (!e->p.file_inline_tokens || !e->att || !q || text.find("[attachment ") == std::string::npos)
        return text;
    std::string out;
    size_t at = 0;
    for (size_t m = text.find("[attachment "); m != std::string::npos; m = text.find("[attachment ", m + 1))
    {
        const size_t colon = text.find(':', m), close = text.find(']', m);
        if (colon == std::string::npos || close == std::string::npos || colon > close)
            continue;
        std::string id, body;
        qml_attach_meta_t meta;
        if (qml_attach_resolve(e->att, &q->r.who, text.substr(m + 12, colon - m - 12), &id) != QML_OK || !kept_text_fits(e, q, id, &meta, &body))
            continue;
        size_t eol = text.find('\n', close);
        eol = eol == std::string::npos ? text.size() : eol;
        out += text.substr(at, eol - at) + "\n" + body + (body.back() == '\n' ? "" : "\n");
        at = eol < text.size() ? eol + 1 : eol;
        m = at ? at - 1 : 0;
    }
    return out + text.substr(at);
}

//------------------------------------------------------------
//Func : msg_rows
//rows of client messages as the template renders them: user / assistant turns, assistant turns
//with tool calls, consecutive tool results as one tool turn (client text is untrusted; tool results
//carry the TOOL source)
//  in: e — engine; msgs — messages; turn (in/out), pos (in/out); open_hdr (in/out) — Gemma open header
//  in: tools_user (in/out) — Llama 3 tool list for the first user message (cleared when used)
//  in: out (in/out) — rows appended; q — request whose session reads the images of user turns (img_expand); imgs (out,
//      appended; NULL = not kept) — those images
// out: QML_OK or a tokenizer status, img_expand's
//------------------------------------------------------------
qml_status_t msg_rows(qml_engine * e, const std::vector<msg_t> & msgs, int64_t & turn, int32_t & pos, uint32_t & open_hdr,
                      std::string & tools_user, std::vector<qml_token_rec_t> & out, const req_t * q,
                      std::vector<std::pair<img_key_t, img_ref_t>> * imgs)
{
    for (size_t k = 0; k < msgs.size(); k++)
    {
        const msg_t & h = msgs[k];
        size_t bytes = 4096 + h.text.size() * 2 + tools_user.size() * 2;
        for (const auto & c : h.calls)
            bytes += (c.first.size() + c.second.size()) * 2 + 64;
        size_t k_end = k + 1;
        if (h.role == QML_TURN_TOOL)
            while (k_end < msgs.size() && msgs[k_end].role == QML_TURN_TOOL)
                bytes += msgs[k_end++].text.size() * 2 + 64;
        std::vector<qml_token_rec_t> hb(std::min<size_t>(k_max_turn_rows, bytes));
        turn++;
        int32_t n;
        if (h.role == QML_TURN_TOOL)
        {
            // pictures of the results (qml_serve --tool-images: "\x1e" id "\x1f" in a result): taken out of the text and
            // put after the results as images, as a user turn's images are
            std::vector<std::string> texts, ids, after;
            for (size_t j = k; j < k_end; j++)
            {
                std::vector<std::string> i1, a1;
                texts.push_back(e->vision ? img_text(msgs[j].text, i1, a1) : msgs[j].text);
                ids.insert(ids.end(), i1.begin(), i1.end());
                after.insert(after.end(), a1.begin(), a1.end());
            }
            std::vector<qml_tool_call_t> res;
            for (size_t j = k; j < k_end; j++)
                res.push_back({ msgs[j].name.c_str(), texts[j - k].c_str() });
            n = qml_context_tool_turn(e->tok, QML_SRC_TOOL, res.data(), QML_CAST(uint32_t, res.size()), turn, pos, hb.data(),
                                      QML_CAST(int32_t, hb.size()), nullptr);
            if (n >= 0 && !ids.empty())
            {
                // the pictures go inside the results, before the turn's closing marks (Gemma 4 "<tool_response|>"): after
                // them the model's own turn has begun and it ended its answer at once
                hb.resize(QML_CAST(size_t, n));
                size_t cut = hb.size();                        // the last run of marks (text such as a newline may follow it)
                while (cut > 0 && !(hb[cut - 1].flags & QML_TOK_CONTROL))
                    cut--;
                while (cut > 0 && (hb[cut - 1].flags & QML_TOK_CONTROL))
                    cut--;
                if (cut == 0)
                    cut = hb.size();
                std::vector<qml_token_rec_t> tail(hb.begin() + QML_CAST(ptrdiff_t, cut), hb.end());
                hb.resize(cut);
                int32_t p = pos + QML_CAST(int32_t, cut);
                const qml_status_t ir = img_expand(e, q->id, hb, 0, ids, after, p, imgs);
                if (ir != QML_OK)
                    return ir;
                const int32_t shift = QML_CAST(int32_t, hb.size()) - QML_CAST(int32_t, cut);
                for (qml_token_rec_t & t : tail)
                    t.pos += shift;
                hb.insert(hb.end(), tail.begin(), tail.end());
                n = QML_CAST(int32_t, hb.size());
            }
            k = k_end - 1;
        }
        else if (h.role == QML_TURN_ASSISTANT && (!h.calls.empty() || !h.reasoning.empty()))
        {
            std::vector<qml_tool_call_t> calls;
            for (const auto & c : h.calls)
                calls.push_back({ c.first.c_str(), c.second.c_str() });
            bytes += h.reasoning.size() * 2;
            hb.resize(std::min<size_t>(k_max_turn_rows, bytes));
            n = qml_context_assistant_turn(e->tok, QML_SRC_USER, h.text.c_str(), h.reasoning.c_str(), calls.data(), QML_CAST(uint32_t, calls.size()), turn, pos,
                                           hb.data(), QML_CAST(int32_t, hb.size()), nullptr);
        }
        else
        {
            const uint32_t fl = h.role == QML_TURN_USER ? open_hdr : 0;
            open_hdr = 0;
            std::string text = h.text;
            if (h.role == QML_TURN_USER && !tools_user.empty())
            {
                text = tools_user + jinja_trim_text(text);         // Llama 3: the tool list opens the first user message
                tools_user.clear();
            }
            std::vector<std::string> ids, after;
            if (h.role == QML_TURN_USER)
            {
                text = file_inline(e, q, text);
                hb.resize(std::min<size_t>(k_max_turn_rows, std::max(hb.size(), 4096 + text.size() * 2)));
            }
            if (e->vision && h.role == QML_TURN_USER)
                text = img_text(text, ids, after);
            n = qml_context_new_turn_ex(e->tok, QML_CAST(qml_turn_role_t, h.role), QML_SRC_USER, text.c_str(), turn, pos, fl, hb.data(),
                                        QML_CAST(int32_t, hb.size()), nullptr);
            if (n >= 0 && !ids.empty())
            {
                // image places: the image rows (img_expand)
                hb.resize(QML_CAST(size_t, n));
                int32_t p = pos + n;
                const qml_status_t ir = img_expand(e, q->id, hb, 0, ids, after, p, imgs);
                if (ir != QML_OK)
                    return ir;
                n = QML_CAST(int32_t, hb.size());
            }
        }
        if (n < 0)
            return QML_CAST(qml_status_t, n);
        out.insert(out.end(), hb.begin(), hb.begin() + n);
        pos += n;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : turn_rows
//rows a request appends before generation: (a turn cut by a crash) its
//closing rows, (new session) BOS + system turn, (day changed) "Today Date"
//notice, the user turn, the assistant header
//  in: e — engine; s — slot; q — request; out (out) — rows
// out: QML_OK, QML_ERR_SHORT_BUFFER (turn too long), QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t turn_rows_build(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & out);

//------------------------------------------------------------
//Func : conv_align
//a session prefix caching found, against the template's render of the messages the client sent (llama.cpp / vLLM
//render the whole list on every request): an earlier answer the template writes otherwise than it was generated
//(reasoning dropped, content trimmed, text tokenized again) rewinds the session to the start of that answer's turn
//(log, segments, slot), and the messages from there are rendered again before the new turn (turn_rows_build).
//Sessions with turns the client did not send (memory records, a date line) or a pending repair are left as they are.
//  in: e; s — slot (resident, KV complete); q — request (conv_hist)
// out: QML_OK, a store status (q->realign_from set when rewound)
//------------------------------------------------------------
qml_status_t conv_align(qml_engine * e, slot_t & s, req_t * q)
{
    q->realign_from = -1;
    const size_t n = s.rows.size();
    if (q->conv_hist.empty() || !n || !s.injected.empty() || s.repair)
        return QML_OK;
    uint32_t P = 0;
    while (P < n && (s.rows[P].flags & QML_TOK_SYSTEM_PFX))
        P++;
    // the messages as a new session would hold them after its system part (same open header, Llama 3 tool list),
    // with the row where each message (consecutive tool results: one) starts
    std::vector<qml_token_rec_t> want;
    std::vector<std::pair<size_t, size_t>> starts;              // (row in want, message index)
    {
        const int prev_think = qml_tokenizer_think_scope(q->think);
        qml_tokenizer_text_scope(text_before(s.rows, P));
        int64_t turn = 0;
        int32_t pos = QML_CAST(int32_t, P);
        // Gemma: the first user turn continues a system turn (not a lone BOS)
        const uint32_t n_bos = n && s.rows[0].token_id == e->model->vocab.bos_id && (s.rows[0].flags & QML_TOK_SYSTEM_PFX) ? 1 : 0;
        uint32_t open_hdr = P > n_bos && qml_template_system_open(e->tok) ? QML_TURN_F_OPEN_HEADER : 0;
        std::string tools_user;
        qml_status_t r = q->tools.empty() ? QML_OK : qml_chat_tools_user_prefix(e->tok, q->tools.c_str(), tools_user);
        for (size_t k = 0; r == QML_OK && k < q->conv_hist.size();)
        {
            size_t k_end = k + 1;
            if (q->conv_hist[k].role == QML_TURN_TOOL)
                while (k_end < q->conv_hist.size() && q->conv_hist[k_end].role == QML_TURN_TOOL)
                    k_end++;
            starts.emplace_back(want.size(), k);
            std::vector<msg_t> one(q->conv_hist.begin() + QML_CAST(std::ptrdiff_t, k), q->conv_hist.begin() + QML_CAST(std::ptrdiff_t, k_end));
            r = msg_rows(e, one, turn, pos, open_hdr, tools_user, want, q, nullptr);
            k = k_end;
        }
        qml_tokenizer_think_scope(prev_think);
        if (r != QML_OK)
            return QML_OK;                                      // the template refuses the list: left as it is
    }
    // a TAWT-archived front: the session holds the last messages, one turn start each; the ones before them are not
    // compared. Before, the session was rewound to its system part and every message rendered and archived again on
    // each later turn (Gemma 3 at ctx 2048 then answered 400)
    size_t kept = 0, j = 0;
    for (size_t i = P; i < n; i++)
        kept += (s.rows[i].flags & QML_TOK_TURN_START) != 0;
    if (kept && kept < starts.size())
    {
        j = starts.size() - kept;
        if (!(s.rows[P].flags & QML_TOK_TURN_START) || s.rows[P].role != q->conv_hist[starts[j].second].role)
            return QML_OK;                                      // the kept rows start on no message: left as they are
    }
    const size_t w0 = starts.empty() ? 0 : starts[j].first;
    size_t m = 0;
    while (w0 + m < want.size() && P + m < n && want[w0 + m].token_id == s.rows[P + m].token_id)
        m++;
    if (w0 + m == want.size() && P + m == n)
        return QML_OK;                                          // the session holds the template's render
    // back to the last message start at or before the first difference that ends a closed turn (or the system part)
    size_t si = starts.size();
    while (si > j && starts[si - 1].first > w0 + m)
        si--;
    while (si > j && starts[si - 1].first > w0 &&
           !turn_closed(e, std::vector<qml_token_rec_t>(s.rows.begin(), s.rows.begin() + QML_CAST(std::ptrdiff_t, P + starts[si - 1].first - w0))))
        si--;
    if (si <= j)
        return QML_OK;
    const uint32_t R = QML_CAST(uint32_t, P + starts[si - 1].first - w0);
    const size_t from_msg = starts[si - 1].second;
    // captures planned on the old rows first, when one reaches past R (it would come back READY after the rewind made its
    // range STALE); one that ends before R is left to the persister: the first follow-up of a long chat waited ~1 s here
    // on the write of its 1.2 GB first capture (capture_slot stores up to the last answer's start, which conv_align keeps)
    if (s.cap_end > R)
        qml_persist_flush(e->per, s.owner);
    qml_status_t r = e->store->ops->log_rewind(e->store, &s.id, s.epoch, QML_CAST(int32_t, R));
    if (r != QML_OK)
        return r;
    qml_kv_l2_drop(e->l2, s.owner);
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
    if (!qml_exec_state_bytes(e->x) ||
        qml_exec_state_rewind(e->x, slot, QML_CAST(int32_t, std::min<uint32_t>(s.n_kv, R)), s.owner) == QML_OK)
        s.n_kv = std::min<uint32_t>(s.n_kv, R);                // rows from R are overwritten in place (a ring keeps its window)
    else if (turn_states_load(e, s, slot, R))
        ;                                                       // recurrent states kept before the last exchange
    else if (P && R >= P && pfx_states_ok(s, P) &&
             qml_exec_state_load(e->x, slot, s.st_pfx.data(), s.st_pfx.size(), QML_CAST(int32_t, P), s.owner) == QML_OK)
        s.n_kv = P;                                             // recurrent states cannot go back: from the prefix end
    else
    {
        s.n_kv = 0;
        stat(e, ST_STATE_RESET, 1);
    }
    qml_kv_pool_set_used(e->pool, slot, s.n_kv);
    const int64_t t_keep = s.rows[std::min<size_t>(R, n - 1)].turn_no;
    s.rows.resize(R);
    s.last_turn = R > P || !j ? (R ? s.rows[R - 1].turn_no : 0) : t_keep - 1;   // an archived front keeps its turn numbers
    q->realign_from = QML_CAST(int, from_msg);
    q->res.n_realigned = QML_CAST(uint32_t, n - R);
    return QML_OK;
}

std::string date_text(const qml_engine * e, int32_t day, const std::string & sys);

//------------------------------------------------------------
//Func : sys_text_of
//the system text a new session's system turn carries: the client's or the operator's, opened by the date line when
//the engine writes it (date_in_text: the template has none)
//  in: e; s — slot (date state set); q — request
// out: text
//------------------------------------------------------------
std::string sys_text_of(qml_engine * e, const slot_t & s, const req_t * q)
{
    const std::string sys = q->has_system ? q->system_text : std::string(e->p.system_prompt);
    return e->date_in_text ? date_text(e, s.date.fixed_day, sys) : sys;
}

//------------------------------------------------------------
//Func : date_text
//a system text opened by the date line "Current date: YYYY-MM-DD (Weekday)" (templates without one of their own)
//  in: e; day — days since 1970-01-01 (0 or less: today; a session made before the date line has none); sys
// out: text
//------------------------------------------------------------
std::string date_text(const qml_engine * e, int32_t day, const std::string & sys)
{
    static const char * const wd[] = { "Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday" };
    if (day <= 0)
        day = qml_chat_day(time(nullptr), e->p.tz_offset_min);
    // civil date of a day number (days since 1970-01-01)
    int64_t z = QML_CAST(int64_t, day) + 719468, era = (z >= 0 ? z : z - 146096) / 146097;
    const int64_t doe = z - era * 146097, yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153;
    const int64_t d = doy - (153 * mp + 2) / 5 + 1, m = mp < 10 ? mp + 3 : mp - 9, y = yoe + era * 400 + (m <= 2);
    char line[64];
    snprintf(line, sizeof line, "Current date: %04lld-%02lld-%02lld (%s)", QML_CAST(long long, y), QML_CAST(long long, m), QML_CAST(long long, d),
             wd[((day % 7) + 7) % 7]);
    return sys.empty() ? std::string(line) : std::string(line) + "\n\n" + sys;
}

//------------------------------------------------------------
//Func : tool_names
//  in: tools — OpenAI tools array (JSON text)
// out: the functions' names (the first "name" inside each "function" object)
//------------------------------------------------------------
std::vector<std::string> tool_names(const std::string & tools)
{
    std::vector<std::string> out;
    for (size_t p = tools.find("\"function\""); p != std::string::npos; p = tools.find("\"function\"", p + 10))
    {
        size_t b = p + 10;
        while (b < tools.size() && (tools[b] == ' ' || tools[b] == ':' || tools[b] == '\n' || tools[b] == '\t'))
            b++;
        if (b >= tools.size() || tools[b] != '{')
            continue;                                          // "type":"function"
        size_t n = tools.find("\"name\"", b);
        if (n == std::string::npos)
            break;
        n = tools.find('"', tools.find(':', n + 6));
        const size_t e = n == std::string::npos ? n : tools.find('"', n + 1);
        if (e == std::string::npos)
            break;
        out.push_back(tools.substr(n + 1, e - n - 1));
    }
    return out;
}

//------------------------------------------------------------
//Func : sys_render_text
//the text of a system turn as the template renders it (rows after BOS, pieces joined)
//  in: e; s — slot (date state); text — system text; tools — OpenAI tools array or NULL; n_bos — rows before it
// out: rendered text ("" when the template refuses)
//------------------------------------------------------------
std::string sys_render_text(qml_engine * e, slot_t & s, const std::string & text, const char * tools, uint32_t n_bos)
{
    std::vector<qml_token_rec_t> buf(std::min<size_t>(k_max_turn_rows, 4096 + (text.size() + (tools ? strlen(tools) : 0)) * 2));
    qml_tokenizer_text_scope(0);
    const int32_t n = qml_context_system_turn_tools(e->tok, QML_SRC_USER, text.c_str(), tools, e->date_enabled ? &s.date : nullptr, 0,
                                                    QML_CAST(int32_t, n_bos), buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
    std::string out;
    char piece[512];
    for (int32_t i = 0; i < n; i++)
    {
        const int32_t k = qml_token_piece(e->tok, buf[QML_CAST(size_t, i)].token_id, 0, piece, sizeof piece);
        if (k > 0)
            out.append(piece, QML_CAST(size_t, k));
    }
    return out;
}

//------------------------------------------------------------
//Func : sys_kept_text
//the system text a running session started with, read back from its system part: a request that sends no system message
//(a client sending only the new message with session_id) must not lose it when the system part is written again. The
//template is rendered with a mark in place of the text, once with the request's tools and once without tools; the part
//of the session's render between the text's start and the tool list's start (or the turn's end) is the text
//  in: e; s — slot; old — the session's system part rendered (rows after BOS); tools — the request's tools; n_bos
// out: true and *text, or false (the template puts the text after the tools or renders it otherwise: not found)
//------------------------------------------------------------
bool sys_kept_text(qml_engine * e, slot_t & s, const std::string & old, const std::string & tools, uint32_t n_bos, std::string * text)
{
    static const std::string mark = "QMLSYSTEXTMARK7Q";
    static const char * const probe_tools = "[{\"type\":\"function\",\"function\":{\"name\":\"qmlprobetoolz\",\"description\":\"z\","
                                            "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";
    const std::string m = e->date_in_text ? date_text(e, s.date.fixed_day, mark) : mark;
    const std::string with = sys_render_text(e, s, m, tools.c_str(), n_bos);
    const std::string probe = sys_render_text(e, s, m, probe_tools, n_bos);
    const std::string bare = sys_render_text(e, s, m, nullptr, n_bos);
    const size_t iw = with.find(mark), ip = probe.find(mark), ib = bare.find(mark);
    if (iw == std::string::npos || ip == std::string::npos || ib == std::string::npos)
        return false;
    // the tool list's opening: what the renders with two different tool lists share after the text
    const std::string bw = with.substr(iw + mark.size()), bp = probe.substr(ip + mark.size());
    size_t c = 0;
    while (c < bw.size() && c < bp.size() && bw[c] == bp[c])
        c++;
    const std::string head = bw.substr(0, c), tail = bare.substr(ib + mark.size());
    // a session started with tools: text between the opening and the tool list
    if (iw == ip && old.compare(0, iw, with, 0, iw) == 0 && !head.empty())
    {
        const size_t at = old.find(head, iw);
        if (at != std::string::npos)
        {
            *text = old.substr(iw, at - iw);
            return true;
        }
    }
    // a session started without tools
    if (old.compare(0, ib, bare, 0, ib) == 0 && old.size() >= ib + tail.size() && old.compare(old.size() - tail.size(), tail.size(), tail) == 0)
    {
        *text = old.substr(ib, old.size() - tail.size() - ib);
        return true;
    }
    return false;
}

//------------------------------------------------------------
//Func : tools_align
//a running session whose system part lacks a tool the request offers (the server adds qml__read_attachment when a
//message carries a file, a client adds a tool later): the system part is written again with the request's tools,
//as llama.cpp / vLLM render the whole list on every request, and the session's KV is computed again from the start.
//Otherwise the model sees a tool named in the chat but not in its tool list and answers that it cannot use it
//(4090 web UI: a PDF in a running chat, "the attachment cannot be read"). Templates that put the list into the first
//user message (Llama 3) and sessions with RIG records kept in the system text are left as they are. A request without
//a system message keeps the session's own system text (sys_kept_text); when it cannot be read back the session is left
//as it is (before, the operator's system text replaced it: a session_id client's 8,609-row system part became 344 rows)
//  in: e; s — slot (resident, KV complete); q — request
// out: QML_OK, a store status
//------------------------------------------------------------
qml_status_t tools_align(qml_engine * e, slot_t & s, req_t * q)
{
    if (q->tools.empty() || s.rows.empty() || s.repair || s.n_kv + s.tail_rows != s.rows.size())
        return QML_OK;
    const uint64_t h = std::hash<std::string>()(q->tools);
    if (h == s.tools_seen)
        return QML_OK;
    std::string tools_user;
    if (qml_chat_tools_user_prefix(e->tok, q->tools.c_str(), tools_user) != QML_OK || !tools_user.empty())
        return QML_OK;
    const uint32_t P = prefix_rows(s.rows);
    std::string sys_text;
    char piece[512];
    for (uint32_t i = 0; i < P; i++)
    {
        const int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 0, piece, sizeof piece);
        if (k > 0)
            sys_text.append(piece, QML_CAST(size_t, k));
    }
    bool missing = false;
    for (const std::string & n : tool_names(q->tools))
        if (sys_text.find(n) == std::string::npos)
            missing = true;
    if (!missing)
    {
        s.tools_seen = h;
        return QML_OK;
    }
    if (e->p.rig_keep_blocks && !s.injected.empty())
        return QML_OK;                                          // records in the system text would be lost
    // the system part as a new session would write it now, then the session's turns after it
    const uint32_t n_bos = s.rows[0].token_id == e->model->vocab.bos_id && (s.rows[0].flags & QML_TOK_SYSTEM_PFX) ? 1 : 0;
    std::string sys_dated;
    qml_tok_source_t src = q->has_system ? QML_SRC_USER : QML_SRC_OPERATOR;
    if (q->has_system)
        sys_dated = sys_text_of(e, s, q);
    else
    {
        // no system message in the request: the session's own text
        std::string old;
        for (uint32_t i = n_bos; i < P; i++)
        {
            const int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 0, piece, sizeof piece);
            if (k > 0)
                old.append(piece, QML_CAST(size_t, k));
        }
        std::string kept;
        if (!sys_kept_text(e, s, old, q->tools, n_bos, &kept))
        {
            qml_log(QML_LOG_WARN, "engine", "session %s: tools added since its start, its system text not read back: system part kept",
                    s.id.session_id);
            s.tools_seen = h;
            return QML_OK;
        }
        if (kept != e->p.system_prompt)
            src = QML_SRC_USER;
        sys_dated = e->date_in_text ? date_text(e, s.date.fixed_day, kept) : kept;
    }
    const char * sys = sys_dated.c_str();
    std::vector<qml_token_rec_t> buf(std::min<size_t>(k_max_turn_rows, 4096 + (strlen(sys) + q->tools.size()) * 2));
    qml_tokenizer_text_scope(0);                                // after BOS, or the start
    const int32_t n = qml_context_system_turn_tools(e->tok, src, sys, q->tools.c_str(),
                                                    e->date_enabled ? &s.date : nullptr, 0, QML_CAST(int32_t, n_bos), buf.data(),
                                                    QML_CAST(int32_t, buf.size()), nullptr);
    if (n <= 0)
        return QML_OK;
    std::vector<qml_token_rec_t> rows(s.rows.begin(), s.rows.begin() + n_bos);
    for (int32_t k = 0; k < n; k++)
    {
        buf[QML_CAST(size_t, k)].flags |= QML_TOK_SYSTEM_PFX;
        rows.push_back(buf[QML_CAST(size_t, k)]);
    }
    const int32_t delta = QML_CAST(int32_t, n_bos + QML_CAST(uint32_t, n)) - QML_CAST(int32_t, P);
    for (size_t i = P; i < s.rows.size(); i++)
    {
        qml_token_rec_t r = s.rows[i];
        r.pos += delta;
        rows.push_back(r);
    }
    qml_persist_flush(e->per, s.owner);                         // captures planned on the old rows first
    qml_status_t r = e->store->ops->log_rewind(e->store, &s.id, s.epoch, 0);
    if (r != QML_OK)
        return r;
    qml_kv_l2_drop(e->l2, s.owner);
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
    if (qml_exec_state_bytes(e->x))
        qml_exec_state_rewind(e->x, slot, 0, s.owner);
    s.n_kv = 0;
    qml_kv_pool_set_used(e->pool, slot, 0);
    stat(e, ST_STATE_RESET, 1);
    const size_t before = s.rows.size();
    s.rows.clear();
    if ((r = append_rows(e, s, rows.data(), rows.size())) != QML_OK)
        return r;
    s.tools_seen = h;
    q->res.n_realigned = QML_CAST(uint32_t, before);
    qml_log(QML_LOG_INFO, "engine", "session %s: tools added since its start, system part written again (%u -> %u rows), KV recomputed",
            s.id.session_id, P, n_bos + QML_CAST(uint32_t, n));
    return QML_OK;
}

//------------------------------------------------------------
//Func : steer_modes
//  in: e
// out: true when the model's steering differs between thinking on and off (Raon-1 mini: steer_alpha / steer_alpha_off),
//      so KV computed in one mode is not the other mode's
//------------------------------------------------------------
bool steer_modes(const qml_engine * e)
{
    const qml_hparams_t & h = e->model->hparams;
    return h.steer_alpha > 0.0f && QML_FLOAT_NOT_EQ(h.steer_alpha, h.steer_alpha_off);
}

//------------------------------------------------------------
//Func : think_off_of
//  in: e; q — request
// out: true when the request's rows are computed with the thinking-off steering (enable_thinking false on such a model)
//------------------------------------------------------------
bool think_off_of(const qml_engine * e, const req_t * q)
{
    return q->think == 0 && steer_modes(e);
}

//------------------------------------------------------------
//Func : think_align
//a session whose KV was computed under the other thinking mode than the request's (models whose steering differs by mode,
//steer_modes): the KV is computed again from the start with the request's mode, as the original code computes every
//request from its whole prompt. The token log stays; only KV in thinking-on mode is ever stored (capture_slot), so a
//restore gives thinking-on KV and a thinking-off request computes the session instead (restore_slot)
//  in: e; s — slot (resident, KV complete); q — request
// out: none
//------------------------------------------------------------
void think_align(qml_engine * e, slot_t & s, req_t * q)
{
    if (!steer_modes(e))
        return;
    const bool off = think_off_of(e, q);
    if (off != s.kv_think_off && s.n_kv && !s.repair && s.n_kv + s.tail_rows == s.rows.size())
    {
        const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
        qml_persist_flush(e->per, s.owner);                     // captures planned on the old KV first
        if (qml_exec_state_bytes(e->x))
            qml_exec_state_rewind(e->x, slot, 0, s.owner);
        s.st_turn_pos = 0;                                      // states of the other mode
        s.n_kv = 0;
        s.tail_rows = QML_CAST(uint32_t, s.rows.size());
        qml_kv_pool_set_used(e->pool, slot, 0);
        stat(e, ST_STATE_RESET, 1);
        qml_log(QML_LOG_INFO, "engine", "session %s: thinking %s, KV of %zu rows computed again", s.id.session_id, off ? "off" : "on",
                s.rows.size());
    }
    if (!s.n_kv)
        s.kv_think_off = off;
}

//------------------------------------------------------------
//Func : effort_align
//a running gpt-oss session asked with another reasoning effort than its system message says: the level word of the
//"Reasoning:" line is replaced in the session's rows and the KV computed again from the start, as llama.cpp / vLLM
//render the whole list with the request's effort (a request without one keeps the session's level). Only the level's
//tokens change: the rest of the system part (the user's system text among it) is not tokenized again
//  in: e; s — slot (resident, KV complete); q — request
// out: QML_OK, a store status
//------------------------------------------------------------
qml_status_t effort_align(qml_engine * e, slot_t & s, req_t * q)
{
    const qml_chat_spec_t * cs = qml_tokenizer_chat(e->tok);
    if (!q->effort || !cs || cs->system_text != "harmony" || s.rows.empty() || s.repair || s.n_kv + s.tail_rows != s.rows.size())
        return QML_OK;
    auto ids_of = [&](const char * text) {
        std::vector<int32_t> v(16);
        const int32_t n = qml_tokenize(e->tok, text, strlen(text), QML_SRC_ENGINE, 0, v.data(), QML_CAST(int32_t, v.size()));
        v.resize(n > 0 && n <= 16 ? QML_CAST(size_t, n) : 0);
        return v;
    };
    static const char * const k_word[4] = { "", " low", " medium", " high" };
    const std::vector<int32_t> key = ids_of("Reasoning:");
    const uint32_t P = prefix_rows(s.rows);
    size_t at = SIZE_MAX, old_len = 0;
    int cur = 0;
    for (size_t i = 0; !key.empty() && at == SIZE_MAX && i + key.size() < P; i++)
    {
        size_t k = 0;
        while (k < key.size() && s.rows[i + k].token_id == key[k])
            k++;
        if (k < key.size())
            continue;
        for (int lv = 1; lv <= 3 && at == SIZE_MAX; lv++)
        {
            const std::vector<int32_t> w = ids_of(k_word[lv]);
            size_t m = 0;
            while (!w.empty() && m < w.size() && i + key.size() + m < P && s.rows[i + key.size() + m].token_id == w[m])
                m++;
            if (!w.empty() && m == w.size())
            {
                at = i + key.size();
                old_len = w.size();
                cur = lv;
            }
        }
    }
    if (at == SIZE_MAX || cur == q->effort)
        return QML_OK;
    const std::vector<int32_t> nw = ids_of(k_word[q->effort]);
    if (nw.empty())
        return QML_OK;
    std::vector<qml_token_rec_t> rows(s.rows.begin(), s.rows.begin() + QML_CAST(std::ptrdiff_t, at));
    for (int32_t id : nw)
    {
        qml_token_rec_t r = s.rows[at];
        r.token_id = id;
        r.pos = QML_CAST(int32_t, rows.size());
        rows.push_back(r);
    }
    const int32_t delta = QML_CAST(int32_t, nw.size()) - QML_CAST(int32_t, old_len);
    for (size_t i = at + old_len; i < s.rows.size(); i++)
    {
        qml_token_rec_t r = s.rows[i];
        r.pos += delta;
        rows.push_back(r);
    }
    qml_persist_flush(e->per, s.owner);                         // captures planned on the old rows first
    qml_status_t r = e->store->ops->log_rewind(e->store, &s.id, s.epoch, 0);
    if (r != QML_OK)
        return r;
    qml_kv_l2_drop(e->l2, s.owner);
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
    if (qml_exec_state_bytes(e->x))
        qml_exec_state_rewind(e->x, slot, 0, s.owner);
    s.n_kv = 0;
    qml_kv_pool_set_used(e->pool, slot, 0);
    stat(e, ST_STATE_RESET, 1);
    const size_t before = s.rows.size();
    s.rows.clear();
    if ((r = append_rows(e, s, rows.data(), rows.size())) != QML_OK)
        return r;
    q->res.n_realigned += QML_CAST(uint32_t, before);
    qml_log(QML_LOG_INFO, "engine", "session %s: reasoning effort%s ->%s, KV recomputed (%zu rows)", s.id.session_id, k_word[cur],
            k_word[q->effort], before);
    return QML_OK;
}

//------------------------------------------------------------
//Func : answer_form
//where a session's last answer differs from the template's history form of it (once a question follows). Reasoning
//templates drop an answer's reasoning there (Qwen3, Qwen3.5, DeepSeek R1: content after "</think>"); the session holds
//the answer as generated, with its reasoning or the empty block of enable_thinking false. The answer is rendered again
//(qml_context_assistant_turn: the template decides). An answer without the reasoning marker costs one scan of its rows.
//Sessions with a repair pending: none (models with recurrent states: answer_align keeps the answer when its state
//cannot go back; a sliding-window ring goes back within its margin)
//  in: e; s — slot; tail (out, may be NULL) — the history form's rows from the first difference on
// out: the first row that differs, s.rows.size() when none
//------------------------------------------------------------
size_t answer_form(qml_engine * e, const slot_t & s, std::vector<qml_token_rec_t> * tail)
{
    const size_t n = s.rows.size();
    if (tail)
        tail->clear();
    // recurrent layers (states that cannot go back) as before; a sliding-window ring alone can go back (gpt-oss, Gemma)
    // (an executor that keeps the state where the answer started goes back there: qml_exec_state_back)
    const bool recurrent = qml_exec_state_bytes(e->x) && !(e->model->hparams.n_swa && e->model->hparams.swa_ring) && !qml_exec_state_back(e->x);
    if (!n || s.repair || e->r_close.empty() || recurrent || !turn_closed(e, s.rows) ||
        s.rows[n - 1].role != QML_TURN_ASSISTANT || (s.rows[n - 1].flags & QML_TOK_SYSTEM_PFX))
        return n;
    const int64_t T = s.rows[n - 1].turn_no;
    size_t a = n;
    while (a > 0 && s.rows[a - 1].turn_no == T && s.rows[a - 1].role == QML_TURN_ASSISTANT && !(s.rows[a - 1].flags & QML_TOK_SYSTEM_PFX))
        a--;
    if (a == n)
        return n;
    // the header: the rows an empty answer starts with, as stored
    std::vector<qml_token_rec_t> hb(4096);
    qml_tokenizer_text_scope(text_before(s.rows, a));
    int32_t c = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_USER, "", T, QML_CAST(int32_t, a), hb.data(), QML_CAST(int32_t, hb.size()), nullptr);
    if (c <= 0)
        return n;
    size_t h = 0;
    while (h < QML_CAST(size_t, c) && a + h < n && hb[h].token_id == s.rows[a + h].token_id && !(hb[h].flags & QML_TOK_EOG))
        h++;
    // the answer's text (control tokens as text: "<think>" may be one), up to its end of turn
    std::string text;
    char piece[512];
    for (size_t i = a + h; i < n && !(s.rows[i].flags & QML_TOK_EOG); i++)
    {
        const int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 1, piece, sizeof piece);
        if (k > 0)
            text.append(piece, QML_CAST(size_t, k));
    }
    // reasoning in the answer: the think rule's end marker, or a harmony analysis / commentary message (the gpt-oss
    // template keeps only the final message of an answer before the last question, as llama.cpp, vLLM and SGLang render)
    const bool harmony = text.find("<|channel|>") != std::string::npos;
    if (!harmony && text.find(e->r_close) == std::string::npos)
        return n;
    if (harmony)
    {
        // the answer from its first row (the header part holds the first message's channel marker)
        std::string whole;
        for (size_t i = a; i < n && !(s.rows[i].flags & QML_TOK_EOG); i++)
        {
            const int32_t k = qml_token_piece(e->tok, s.rows[i].token_id, 1, piece, sizeof piece);
            if (k > 0)
                whole.append(piece, QML_CAST(size_t, k));
        }
        if (whole.find("<|channel|>analysis") == std::string::npos && whole.find("<|channel|>commentary") == std::string::npos)
            return n;
    }
    std::string content, reasoning;
    qml_chat_answer_split(text.data(), text.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
    std::vector<qml_token_rec_t> want(std::min<size_t>(k_max_turn_rows, 4096 + (content.size() + reasoning.size()) * 2));
    c = qml_context_assistant_turn(e->tok, QML_SRC_ENGINE, content.c_str(), reasoning.c_str(), nullptr, 0, T, QML_CAST(int32_t, a), want.data(),
                                   QML_CAST(int32_t, want.size()), nullptr);
    if (c <= 0)
        return n;                                               // the template refuses it: left as it is
    want.resize(QML_CAST(size_t, c));
    size_t m = 0;
    while (m < want.size() && a + m < n && want[m].token_id == s.rows[a + m].token_id)
        m++;
    if (m == want.size() && a + m == n)
        return n;
    if (tail)
        tail->assign(want.begin() + QML_CAST(std::ptrdiff_t, m), want.end());
    return a + m;
}

//------------------------------------------------------------
//Func : answer_drop
//  in: e; s — slot
// out: rows the next turn takes off the last answer (its reasoning: answer_form, answer_align), 0 when none
//------------------------------------------------------------
uint32_t answer_drop(qml_engine * e, const slot_t & s)
{
    std::vector<qml_token_rec_t> tail;
    const size_t n = s.rows.size(), m = answer_form(e, s, &tail) + tail.size();
    return m < n ? QML_CAST(uint32_t, n - m) : 0;
}

//------------------------------------------------------------
//Func : answer_align
//session mode (the client sends the new message only): the last answer in the template's history form before the next
//turn (answer_form). llama.cpp / vLLM render the list again and see it so; the session saw every earlier answer with
//its block (the memory test, Qwen3-30B, 1,000 turns: facts in the context 0 / 57 answered, llama.cpp 36 / 57). The
//session goes back to the first row that differs and the rest of the answer goes in front of the new turn
//(answer_tail), computed with it. The answer's capture stopped at that row (capture_slot), so no stored segment is
//undone. With a commit shard the log's rewind is not written here: it is a durable store write, and on the engine
//thread it held every request behind this one (32 conversations of 13.8K tokens arriving together: 51 ms of the 1.2 s
//to the last first token). It waits in req_t.answer_from and goes to the shard in front of the turn's rows
//(COMMIT_START_ROWS, req_t.start_keep), or is written by answer_rewind where the start writes the store or ends
//before that. A store error of the rewind on the shard ends the turn as a failed write of its rows does (start_st)
//  in: e; s — slot (resident, KV complete); q — request
// out: QML_OK, a store status
//------------------------------------------------------------
qml_status_t answer_align(qml_engine * e, slot_t & s, req_t * q)
{
    q->answer_tail.clear();
    const size_t n = s.rows.size();
    const size_t R = answer_form(e, s, &q->answer_tail);
    if (R >= n)
        return QML_OK;
    const int64_t T = s.rows[n - 1].turn_no;
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
    // computed while the session was idle (answer_ahead_step): the slot stands there already
    q->ahead = s.ahead_done && s.ahead_from == R && s.n_kv == R && s.ahead_rows.size() == q->answer_tail.size();
    for (size_t k = 0; q->ahead && k < s.ahead_done; k++)
        q->ahead = s.ahead_rows[k].token_id == q->answer_tail[k].token_id;
    // states that cannot go back (recurrent layers): the answer stays as generated; a sliding-window ring goes back
    // within its margin (gpt-oss), as conv_align does
    if (!q->ahead && qml_exec_state_bytes(e->x) &&
        qml_exec_state_rewind(e->x, slot, QML_CAST(int32_t, std::min<uint32_t>(s.n_kv, QML_CAST(uint32_t, R))), s.owner) != QML_OK)
    {
        q->answer_tail.clear();
        return QML_OK;
    }
    // captures planned on the old rows first, only when one reaches past R (as conv_align): the answer's capture stops
    // at R (capture_slot), and waiting for it anyway held every ~35th question of a long chat for the write of the
    // session's checkpoint (the memory test on the real path, Qwen3-30B: 0.7 s growing to 3.7 s)
    if (s.cap_end > R)
        qml_persist_flush(e->per, s.owner);
    if (e->t_commit && !e->p.sync_start)
        q->answer_from = QML_CAST(int32_t, R);                          // with the start rows, on the commit shard
    else
    {
        qml_status_t r = e->store->ops->log_rewind(e->store, &s.id, s.epoch, QML_CAST(int32_t, R));
        if (r != QML_OK)
        {
            q->answer_tail.clear();
            return r;
        }
    }
    s.n_kv = std::min<uint32_t>(s.n_kv, QML_CAST(uint32_t, R));
    qml_kv_pool_set_used(e->pool, slot, s.n_kv);
    s.rows.resize(R);
    if (s.tail_rows)
        s.tail_rows = QML_CAST(uint32_t, R) - s.n_kv;      // rows a restore left to this request: those still in the log
    s.last_turn = T;
    q->res.n_realigned += QML_CAST(uint32_t, n - R);
    stat(e, ST_ANSWER_ALIGN, 1);
    return QML_OK;
}

//------------------------------------------------------------
//Func : turn_rows
//the rows of a request's new turns (turn_rows_build). A template whose next turn opens with the token the model
//ended its answer on (GLM: "<|user|>", "<|observation|>" end generation and open the next turn) writes it once:
//the turn's first row is dropped when it repeats the session's last row, an end of generation, as the template
//render (and llama.cpp's prompt) has it
//  in: e; s — slot; q — request; out (out) — rows appended
// out: status of turn_rows_build
//------------------------------------------------------------
qml_status_t turn_rows(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & out)
{
    const size_t before = out.size();
    if (!q->ephemeral && !q->raw_session)
    {
        qml_status_t a = tools_align(e, s, q);
        if (a == QML_OK)
            a = effort_align(e, s, q);
        if (a != QML_OK)
            return a;
    }
    think_align(e, s, q);                                      // every request: its rows take the slot's mode
    if (!q->ephemeral && !q->raw_session && q->conv_owner)
    {
        const qml_status_t a = conv_align(e, s, q);
        if (a != QML_OK)
            return a;
    }
    else if (!q->ephemeral && !q->raw_session)
    {
        const qml_status_t a = answer_align(e, s, q);
        if (a != QML_OK)
            return a;
    }
    const qml_status_t r = turn_rows_build(e, s, q, out);
    if (r != QML_OK || q->ephemeral || q->raw_session || out.size() <= before || s.rows.empty())
        return r;
    const qml_token_rec_t & last = s.rows.back();
    if (!(last.flags & QML_TOK_EOG) || out[before].token_id != last.token_id)
        return r;
    out.erase(out.begin() + QML_CAST(std::ptrdiff_t, before));
    for (size_t k = before; k < out.size(); k++)
        out[k].pos--;
    if (q->peer_len && q->peer_from > 0)
        q->peer_from--;
    return r;
}

const uint32_t k_turn_rows = 512;  // rows after which states are kept again for the next turn (turn_states_plan; as capture_min_delta)
const double k_recall_ns = 2e9;    // measured prefill cost up to which rows are computed again for the place of recalled turns, and a repair is one pass

//------------------------------------------------------------
//Func : row_asks
//  in: r — row
// out: true at the first row of a user turn of the conversation (not a recalled copy, not the system part)
//------------------------------------------------------------
bool row_asks(const qml_token_rec_t & r)
{
    return (r.flags & QML_TOK_TURN_START) && r.role == QML_TURN_USER && !(r.flags & (QML_TOK_RECALLED | QML_TOK_SYSTEM_PFX));
}

//------------------------------------------------------------
//Func : turn_states_plan
//recurrent layers with RIG: states kept at (or a little before) the first row of this turn's question, so the next turn's
//recalled exchanges, which go in front of this exchange (recall_first), need only the rows from there. Without them every
//such turn computed the whole context again (H200 Qwen4-35B-A3B, 13K to 19K tokens: 0.8 s a question instead of 0.07 s)
//and wrote it to the store again. Kept once the question is k_turn_rows or more rows past the last kept ones: where the
//slot stands now when that is close to the question, else the turn's prefill stops there once. Only for a session
//something can be recalled into: rows of it are in the archive, or RIG searches beyond the chat
//  in: e — engine; s — slot, its rows with this turn's; si — slot index; q — request
// out: none (states kept, or q->turn_stop set)
//------------------------------------------------------------
void turn_states_plan(qml_engine * e, slot_t & s, int si, req_t * q)
{
    if (!states_fixed(e) || !e->emb || e->p.rig_keep_blocks || q->ephemeral || q->raw_session || s.repair || !s.images.empty())
        return;
    const uint32_t P = prefix_rows(s.rows);
    uint32_t x = QML_CAST(uint32_t, s.rows.size());
    while (x > P && !row_asks(s.rows[x - 1]))
        x--;
    if (x <= P + 1 || s.n_kv >= x)
        return;                                                // the first exchange, or no question to compute
    x--;
    const bool archived = s.rows[P].turn_no > 1;
    if (!archived && e->rig.session_only && !e->rig.live_fact)
        return;
    if (x - std::max(turn_states_ok(s, x) ? s.st_turn_pos : 0, P) < k_turn_rows)
        return;                                                // few rows since the last ones: a copy a turn (63 MB, 7 ms) is not worth it
    if (x - s.n_kv >= k_turn_rows)
        q->turn_stop = x;
    else if (s.n_kv > P)
        keep_turn_states(e, s, si, s.n_kv);
}

//------------------------------------------------------------
//Func : recall_first
//the exchanges recalled for this turn (RIG) go in front of the last exchange, where they were said, instead of between it and the question:
//there the model took a recalled one for the last answer ("the last number you wrote?" after 1 to 850: "400", a number of the recalled
//turn; gpt-oss-20b, Cascade-3, Qwen4). Without marks or text. The rows of the last exchange are computed again after them; most models drop
//that answer's reasoning here and compute it again anyway. When that takes longer than k_recall_ns and is more than the turn computes
//anyway (the rest of a repair, its own rows, all of them after a cut), or when the exchange holds images, they stay in front of the question
//  in: e; s — slot; q — request; rows (in/out) — the turn's rows, those of the last exchange with them when it moved (req_t.n_moved)
// out: QML_OK, a store status
//------------------------------------------------------------
qml_status_t recall_first(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & rows)
{
    size_t a = 0, b = 0;
    while (a < rows.size() && !(rows[a].flags & QML_TOK_RECALLED))
        a++;
    for (b = a; b < rows.size() && (rows[b].flags & QML_TOK_RECALLED);)
        b++;
    if (a == b || q->ephemeral)
        return QML_OK;
    const size_t n = s.rows.size();
    size_t x = n + a;
    while (x > 0 && !row_asks(x > n ? rows[x - 1 - n] : s.rows[x - 1]))
        x--;
    if (!x)
        return QML_OK;                                          // no exchange before the question
    x--;
    if (x < n)
    {
        const uint32_t P = prefix_rows(s.rows), kv = s.repair ? s.repair_from : s.n_kv + (q->ahead ? s.ahead_done : 0);
        const bool states = qml_exec_state_bytes(e->x) != 0;
        // states that do not go back to x: from where some were kept before it, or from the system part
        const size_t from = !states || (e->model->hparams.n_swa && e->model->hparams.swa_ring) ? x
                            : turn_states_ok(s, QML_CAST(uint32_t, std::min<size_t>(x, kv)))   ? s.st_turn_pos
                                                                                               : P;
        // rows whose KV would be computed again (none when it ends at or before x). Before the first measured prefill of a server many of
        // them count as too long: DeepSeek-V4.1 on one B200 computed a restored session of 19,806 rows again, 19 s for its first question
        const uint32_t again = kv > x ? QML_CAST(uint32_t, kv - std::min<size_t>(from, kv)) : 0, rate = again ? rate_near(e->rate_pf, again) : 0;
        const bool slow = rate ? QML_CAST(double, again) * rate > k_recall_ns : again >= k_turn_rows;
        bool image = false;
        for (size_t i = x; i < n; i++)
            image |= (s.rows[i].flags & QML_TOK_IMAGE) != 0;
        // what the turn computes anyway: the rows without KV, its own, and everything kept when tawt_cut is about to cut the session and
        // repair the rest
        const uint32_t W = window_of(e, q);
        const bool cut = e->p.tawt_repair_first && W && n + rows.size() + reserve_of(e, req_np(e, q->r), W) > W;
        const size_t anyway = n - std::min<size_t>(kv, n) + rows.size();
        if (x < P || image || (slow && !cut && again > anyway))
            return QML_OK;
        if (s.ahead_done)
        {
            answer_ahead_take(e, q, s, false);
            q->ahead = false;
        }
        // captures planned on the old rows are written before the log goes back, as in answer_align, but the commit shard waits for
        // them: here every such turn would (H200 Qwen3-30B-A3B: 214 ms of a first token of 366 ms)
        q->start_flush = s.cap_end > x;
        if (e->t_commit && !e->p.sync_start)
            q->answer_from = QML_CAST(int32_t, x);              // before answer_align's place, if that waits
        else
        {
            if (q->start_flush)
                qml_persist_flush(e->per, s.owner);
            q->start_flush = false;
            const qml_status_t r = e->store->ops->log_rewind(e->store, &s.id, s.epoch, QML_CAST(int32_t, x));
            if (r != QML_OK)
                return r;
        }
        qml_kv_l2_drop(e->l2, s.owner);
        if (s.repair)
        {
            // the kept tail of a cut waits to be computed again: this turn's passes do it, from where the repair stands
            s.n_kv = s.repair_from;
            set_repair(e, s, false);
            qml_kv_pool_set_used(e->pool, QML_CAST(uint32_t, &s - e->slots.data()), s.n_kv);
        }
        if (s.n_kv > x)
            slot_back(e, s, QML_CAST(uint32_t, x));
        rows.insert(rows.begin(), s.rows.begin() + QML_CAST(std::ptrdiff_t, x), s.rows.end());
        a += n - x, b += n - x;
        if (q->peer_len)
            q->peer_from += QML_CAST(uint32_t, n - x);
        s.rows.resize(x);
        s.tail_rows = QML_CAST(uint32_t, x) - s.n_kv;
        q->res.n_realigned += QML_CAST(uint32_t, n - x);
        q->n_moved = QML_CAST(uint32_t, n - x);
        x = 0;
    }
    else
        x -= n;
    std::rotate(rows.begin() + QML_CAST(std::ptrdiff_t, x), rows.begin() + QML_CAST(std::ptrdiff_t, a), rows.begin() + QML_CAST(std::ptrdiff_t, b));
    for (size_t i = 0; i < rows.size(); i++)
        rows[i].pos = QML_CAST(int32_t, s.rows.size() + i);
    return QML_OK;
}

//------------------------------------------------------------
//Func : recall_room
//the rows recalled exchanges (RIG) may take in this turn: the window less what the turn cannot do without, i.e. the
//system part, the last exchange (as long as it fits), the messages written again (conv_align: tawt_cut does not cut the turn's own
//rows), the question and the room its answer starts with. Before, an exchange recalled beside an answer of 3,300 rows made the question
//after it fail with "context full" (Qwen3-30B-A3B, 4,096 tokens, a client that sends the whole conversation), or sent that answer to the archive
//  in: e; s — slot; q — request; out — the turn's rows so far
// out: rows, 0 or less: none
//------------------------------------------------------------
int64_t recall_room(const qml_engine * e, const slot_t & s, const req_t * q, const std::vector<qml_token_rec_t> & out)
{
    const uint32_t cap = ctx_cap(e, q), W = window_of(e, q) ? std::min(window_of(e, q), cap) : cap;
    const size_t n = s.rows.size(), all = n + out.size();
    auto at = [&](size_t i) -> const qml_token_rec_t & { return i < n ? s.rows[i] : out[i - n]; };
    size_t P = 0, x = all;
    while (P < all && (at(P).flags & QML_TOK_SYSTEM_PFX))
        P++;
    for (size_t i = all; i-- > P && x == all;)
        if ((at(i).flags & QML_TOK_TURN_START) && at(i).role == QML_TURN_USER && !(at(i).flags & QML_TOK_RECALLED))
            x = i;
    // the question's turn and the answer's head as the template writes them, the other blocks of the turn, and the answer's first room (as
    // tawt_cut plans it)
    std::string text = q->user_text + q->kn_block + q->shared_block + q->prefill;
    for (const msg_t & m : q->turns)
        text += m.text;
    std::vector<qml_token_rec_t> h(std::min<size_t>(k_max_turn_rows, 4096 + text.size() * 2));
    const int32_t nu = qml_context_new_turn(e->tok, QML_TURN_USER, QML_SRC_USER, text.c_str(), 1, 0, h.data(), QML_CAST(int32_t, h.size()), nullptr);
    const int32_t na = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, nullptr, 1, 0, h.data(), QML_CAST(int32_t, h.size()), nullptr);
    const int64_t left = QML_CAST(int64_t, W) - std::max(nu, 0) - std::max(na, 0) - 8 - last_reserve_of(q, reserve_of(e, req_np(e, q->r), W));
    const int64_t fixed = QML_CAST(int64_t, n ? std::min(P, n) + out.size() : P), last = QML_CAST(int64_t, P + (all - x));
    return left - (last <= left ? std::max(last, fixed) : fixed);
}

//------------------------------------------------------------
//Func : turn_rows_build
//  in: e; s — slot; q — request; out (out)
// out: QML_OK, a tokenizer or context status
//------------------------------------------------------------
qml_status_t turn_rows_build(qml_engine * e, slot_t & s, req_t * q, std::vector<qml_token_rec_t> & out)
{
    if (q->ephemeral || q->raw_session)
    {
        // raw prompt: the ids as they are, no template (a raw session: the next turn number of the session)
        const int64_t tn = q->raw_session ? s.last_turn + 1 : 1;
        for (size_t k = 0; k < q->raw.size(); k++)
        {
            qml_token_rec_t row;
            memset(&row, 0, sizeof row);
            row.pos = QML_CAST(int32_t, s.rows.size() + k);
            row.token_id = q->raw[k];
            row.turn_no = tn;
            row.role = QML_TURN_USER;
            out.push_back(row);
        }
        q->turn = tn;
        return QML_OK;
    }
    std::vector<qml_token_rec_t> buf;
    int32_t pos = QML_CAST(int32_t, s.rows.size());
    int64_t turn = s.last_turn;
    uint32_t open_hdr = 0;                                     // QML_TURN_F_OPEN_HEADER for the next user turn
    qml_tokenizer_text_scope(text_before(s.rows, s.rows.size()));   // what the turns built here follow
    const int64_t now_s = e->clock_fn(e->clock_user);
    bool date_changed = false;
    auto put = [&](int32_t n) -> qml_status_t {
        if (n < 0)
            return QML_CAST(qml_status_t, n);
        out.insert(out.end(), buf.begin(), buf.begin() + n);
        pos += n;
        return QML_OK;
    };
    buf.resize(std::min<size_t>(k_max_turn_rows, 4096 + q->user_text.size() * 2 + q->raw.size() + q->system_text.size() * 2));
    const int32_t cap = QML_CAST(int32_t, buf.size());
    // the request's enable_thinking for every turn built here (the template's pieces of that setting)
    struct think_guard_t
    {
        int prev;
        explicit think_guard_t(int v) : prev(qml_tokenizer_think_scope(v)) {}
        ~think_guard_t() { qml_tokenizer_think_scope(prev); }
    } think_guard(q->think);
    // and its reasoning effort for a system turn built here (harmony "Reasoning:" line)
    struct effort_guard_t
    {
        int prev;
        explicit effort_guard_t(int v) : prev(qml_tokenizer_effort_scope(v)) {}
        ~effort_guard_t() { qml_tokenizer_effort_scope(prev); }
    } effort_guard(q->effort);
    // the request's prefill after the assistant header: rows of the answer turn
    auto put_prefill = [&](int64_t tn) -> qml_status_t {
        if (q->prefill.empty())
            return QML_OK;
        std::vector<int32_t> ids(q->prefill.size() + 8);
        const int32_t n = qml_tokenize(e->tok, q->prefill.data(), q->prefill.size(), QML_SRC_ENGINE, 0, ids.data(), QML_CAST(int32_t, ids.size()));
        if (n < 0)
            return QML_CAST(qml_status_t, n);
        for (int32_t k = 0; k < n; k++)
        {
            qml_token_rec_t row;
            memset(&row, 0, sizeof row);
            row.pos = pos++;
            row.token_id = ids[QML_CAST(size_t, k)];
            row.turn_no = tn;
            row.role = QML_TURN_ASSISTANT;
            const qml_tok_attr_t a = qml_token_attr(e->tok, row.token_id);
            if (a == QML_TOKATTR_CONTROL || a == QML_TOKATTR_USER_DEFINED)
                row.flags |= QML_TOK_CONTROL;
            out.push_back(row);
        }
        return QML_OK;
    };
    std::string tools_user;                                     // Llama 3: tool list of the first user turn (new session)
    qml_status_t r;
    // answer_align rewound into the last answer: the rest of it as the template writes it in history
    for (const qml_token_rec_t & t : q->answer_tail)
    {
        qml_token_rec_t row = t;
        row.pos = pos++;
        out.push_back(row);
    }
    if (q->answer_tail.empty() && !s.rows.empty() && !turn_closed(e, s.rows) && !(s.rows.back().flags & QML_TOK_SYSTEM_PFX))
    {
        // the process stopped after the turn's rows were logged and before its answer was
        // (rows of a running turn are logged at its end): the turn is closed empty
        std::vector<int32_t> close;
        if (e->eog_close >= 0)
            close.push_back(e->eog_close);
        close.insert(close.end(), e->close_suffix.begin(), e->close_suffix.end());
        for (size_t k = 0; k < close.size(); k++)
        {
            qml_token_rec_t c;
            memset(&c, 0, sizeof c);
            c.pos = pos++;
            c.token_id = close[k];
            c.turn_no = turn;
            c.role = QML_TURN_ASSISTANT;
            c.flags = k == 0 && e->eog_close >= 0 ? (QML_TOK_EOG | QML_TOK_CONTROL) : 0;
            out.push_back(c);
        }
    }
    if (q->realign_from >= 0 && !s.rows.empty())
    {
        // conv_align rewound the session: the messages from there as the template writes them in history
        std::vector<msg_t> again(q->conv_hist.begin() + q->realign_from, q->conv_hist.end());
        const bool first = !q->realign_from;
        const size_t sys_rows = s.rows.size() - (s.rows[0].token_id == e->model->vocab.bos_id ? 1 : 0);
        uint32_t hdr = first && qml_template_system_open(e->tok) && (s.rows.back().flags & QML_TOK_SYSTEM_PFX) && sys_rows ? QML_TURN_F_OPEN_HEADER : 0;
        std::string tl;
        if (first && !q->tools.empty() && (r = qml_chat_tools_user_prefix(e->tok, q->tools.c_str(), tl)) != QML_OK)
            return r;
        if ((r = msg_rows(e, again, turn, pos, hdr, tl, out, q, &q->new_images)) != QML_OK)
            return r;
    }
    if (s.rows.empty())
    {
        if (e->model->vocab.add_bos && e->model->vocab.bos_id >= 0)
        {
            qml_token_rec_t b;
            memset(&b, 0, sizeof b);
            b.token_id = e->model->vocab.bos_id;
            b.role = QML_TURN_SYSTEM;
            b.flags = QML_TOK_SYSTEM_PFX | QML_TOK_CONTROL;
            out.push_back(b);
            pos = 1;
        }
        qml_chat_date_init(&s.date, now_s, e->p.tz_offset_min, e->date_enabled);
        date_changed = e->date_enabled != 0;
        const std::string sys_dated = sys_text_of(e, s, q);
        const char * sys = sys_dated.c_str();
        qml_tok_source_t src = q->has_system ? QML_SRC_USER : QML_SRC_OPERATOR;
        std::string with_memory;
        if (!q->memory_block.empty() && e->p.rig_keep_blocks)
        {
            // RIG, new session: the records go into the system text (memory recall test: 91 of 112);
            // they carry what users wrote, so the whole turn is tokenized as untrusted text
            with_memory = std::string(sys) + (*sys ? "\n\n" : "") + q->memory_block;
            sys = with_memory.c_str();
            src = QML_SRC_RETRIEVAL;
            buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + with_memory.size() * 2));
            s.injected.insert(s.injected.end(), q->memory_ids.begin(), q->memory_ids.end());
            s.injected_turn.insert(s.injected_turn.end(), q->memory_ids.size(), QML_CAST(int64_t, 0));
            stat(e, ST_RIG_INJECTED, QML_CAST(int64_t, q->memory_ids.size()));
        }
        if (!q->tools.empty())
        {
            buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + q->tools.size() * 2));
            if ((r = qml_chat_tools_user_prefix(e->tok, q->tools.c_str(), tools_user)) != QML_OK)
                return r;                                      // Llama 3: the list goes into the first user turn
        }
        if (*sys || e->date_enabled || qml_template_system_open(e->tok) || qml_template_system_always(e->tok) || !q->tools.empty())
        {
            int32_t n = qml_context_system_turn_tools(e->tok, src, sys, q->tools.empty() ? nullptr : q->tools.c_str(),
                                                      e->date_enabled ? &s.date : nullptr, 0, pos, buf.data(),
                                                      QML_CAST(int32_t, buf.size()), nullptr);
            if ((r = put(n)) != QML_OK)
                return r;
            if (n > 0 && qml_template_system_open(e->tok))
                open_hdr = QML_TURN_F_OPEN_HEADER;             // Gemma: the first user turn continues it
            if (!with_memory.empty())
                q->res.n_injected = QML_CAST(uint32_t, n);               // the system turn that carries the records
            for (size_t k = out.size() - QML_CAST(size_t, n); k < out.size(); k++)
                out[k].flags |= QML_TOK_SYSTEM_PFX;
        }
        // a standard client's earlier messages that no session holds: turns of this new one
        // (what llama.cpp / vLLM compute from the message list; client text is untrusted)
        if ((r = msg_rows(e, q->history, turn, pos, open_hdr, tools_user, out, q, &q->new_images)) != QML_OK)
            return r;
    }
    else if (e->date_enabled && s.date.fixed_day)
    {
        const int32_t before = s.date.last_day;
        int32_t n = qml_context_date_turn(e->tok, &s.date, now_s, turn + 1, pos, buf.data(), cap, nullptr);
        if ((r = put(n)) != QML_OK)
            return r;
        if (n > 0)
            turn++;
        date_changed = s.date.last_day != before;
    }
    if (!q->memory_block.empty() && !s.rows.empty() && e->p.rig_keep_blocks)
    {
        // RIG, running session: a user turn with the records and a short reply right before the
        // question (memory recall test: 85 of 112; a system turn there: 50)
        buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + q->memory_block.size() * 2));
        turn++;
        int32_t n = qml_context_new_turn(e->tok, QML_TURN_USER, QML_SRC_RETRIEVAL, q->memory_block.c_str(), turn, pos,
                                         buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if ((r = put(n)) != QML_OK)
            return r;
        q->res.n_injected = QML_CAST(uint32_t, n);
        turn++;
        n = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, qml_text("records.ack", q->rig_english ? QML_LANG_EN : QML_LANG_KO),
                                 turn, pos, buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if ((r = put(n)) != QML_OK)
            return r;
        q->res.n_injected += QML_CAST(uint32_t, n);
        s.injected.insert(s.injected.end(), q->memory_ids.begin(), q->memory_ids.end());
        s.injected_turn.insert(s.injected_turn.end(), q->memory_ids.size(), turn - 1);
        stat(e, ST_RIG_INJECTED, QML_CAST(int64_t, q->memory_ids.size()));
    }
    // reference data and RIG (unless kept as turns): one user turn with the records and a short reply
    // right before the question, for this turn only: marked transient, never in the token log, taken out of the KV before
    // the turn is stored (evict_peer, as the agents peers' records); the question and the answer keep the KV computed
    // with them. Selected again for every question, so blocks never pile up in the conversation
    const std::string tblock = q->kn_block + (!q->memory_block.empty() && !e->p.rig_keep_blocks
                                              ? (q->kn_block.empty() ? "" : "\n\n") + q->memory_block : std::string());
    if ((!tblock.empty() || !q->memory_turns.empty()) && q->raw.empty())
    {
        // RIG, turn mode: the archived exchanges as they were said, kept in the conversation (token log and KV) as
        // recalled copies flagged QML_TOK_RECALLED: not put in again while in the context, never indexed, exported or
        // counted as turns again; TAWT archives them with the history when the window fills (they are stored already:
        // their rows only leave the slot). The reference data block after them is for this turn only (transient)
        const size_t mem_from = out.size();
        size_t k_id = 0, n_in = 0;
        int64_t room = q->memory_turns.empty() ? 0 : recall_room(e, s, q, out);
        for (const auto & mt : q->memory_turns)
        {
            buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + (mt.first.size() + mt.second.size()) * 2 + 64));
            const size_t at = out.size();
            const int64_t turn0 = turn;
            const int32_t pos0 = pos;
            turn++;
            int32_t n = qml_context_new_turn(e->tok, QML_TURN_USER, QML_SRC_RETRIEVAL, mt.first.c_str(), turn, pos, buf.data(),
                                             QML_CAST(int32_t, buf.size()), nullptr);
            if ((r = put(n)) != QML_OK)
                return r;
            const std::string key = rows_key(e, out.data() + at, out.size() - at);
            turn++;
            n = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_RETRIEVAL, mt.second.c_str(), turn, pos, buf.data(),
                                     QML_CAST(int32_t, buf.size()), nullptr);
            if ((r = put(n)) != QML_OK)
                return r;
            if (QML_CAST(int64_t, out.size() - at) > room)
            {
                // it does not fit beside the last exchange: left in the archive
                out.resize(at);
                turn = turn0, pos = pos0;
                k_id++;
                continue;
            }
            room -= QML_CAST(int64_t, out.size() - at);
            n_in++;
            s.recalled.emplace_back(turn - 1, key);
            if (k_id < q->memory_ids.size())
            {
                s.injected.push_back(q->memory_ids[k_id++]);
                s.injected_turn.push_back(turn - 1);
            }
        }
        for (size_t k = mem_from; k < out.size(); k++)
            out[k].flags |= QML_TOK_RECALLED;
        const size_t kn_from = out.size();
        int32_t added = 0;
        if (!tblock.empty())
        {
            buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + tblock.size() * 2));
            turn++;
            int32_t n = qml_context_new_turn(e->tok, QML_TURN_USER, QML_SRC_RETRIEVAL, tblock.c_str(), turn, pos, buf.data(),
                                             QML_CAST(int32_t, buf.size()), nullptr);
            if ((r = put(n)) != QML_OK)
                return r;
            turn++;
            n = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, qml_text("records.ack", q->rig_english ? QML_LANG_EN : QML_LANG_KO),
                                     turn, pos, buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
            if ((r = put(n)) != QML_OK)
                return r;
            added += 2;
        }
        turn -= added;                                         // not kept: the question takes the next number
        if (added)
        {
            q->peer_from = QML_CAST(uint32_t, kn_from);
            q->peer_len = QML_CAST(uint32_t, out.size() - kn_from);
            for (size_t k = kn_from; k < out.size(); k++)
                out[k].flags |= QML_TOK_TRANSIENT;
        }
        q->res.n_injected = QML_CAST(uint32_t, out.size() - mem_from);
        if (n_in)
            stat(e, ST_RIG_INJECTED, QML_CAST(int64_t, n_in));
    }
    if (!q->shared_block.empty() && q->raw.empty())
    {
        // shared records: what other participants posted, as a user turn of untrusted peer
        // text and a short reply right before the question. Kept in the session like every turn, so a
        // restored session has the same rows and KV as a resident one; the ledger keeps each record to once.
        std::string text = qml_text("shared.header", QML_LANG_EN);
        const size_t at = text.find("{id}");
        if (at != std::string::npos)
            text.replace(at, 4, q->shared_session_id);
        text += q->shared_block;
        buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + text.size() * 2));
        const size_t peer_from = out.size();
        turn++;
        int32_t n = qml_context_new_turn(e->tok, QML_TURN_USER, QML_SRC_PEER_MODEL, text.c_str(), turn, pos, buf.data(),
                                         QML_CAST(int32_t, buf.size()), nullptr);
        if ((r = put(n)) != QML_OK)
            return r;
        turn++;
        n = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE,
                                 qml_text("records.ack", qml_rig_english(q->user_text.c_str()) ? QML_LANG_EN : QML_LANG_KO), turn, pos,
                                 buf.data(), QML_CAST(int32_t, buf.size()), nullptr);   // the question's language (a block of RIG too)
        if ((r = put(n)) != QML_OK)
            return r;
        q->res.n_shared = QML_CAST(uint32_t, q->shared_recs.size());
        q->shared_put = true;
        if (q->ss_kind == QML_SS_AGENTS && (!q->peer_len || q->peer_from + q->peer_len == peer_from))
        {
            // turn numbers: the two turns are not kept, the question takes the next number after the history; right
            // after the reference data's transient turns they make one span with them
            if (!q->peer_len)
                q->peer_from = QML_CAST(uint32_t, peer_from);
            q->peer_len = QML_CAST(uint32_t, out.size() - q->peer_from);
            turn -= 2;
            for (size_t k = peer_from; k < out.size(); k++)
                out[k].flags |= QML_TOK_TRANSIENT;
        }
    }
    if ((r = msg_rows(e, q->turns, turn, pos, open_hdr, tools_user, out, q, &q->new_images)) != QML_OK)
        return r;                                              // tool results after the last answer
    if (q->user_text.empty() && q->raw.empty())
    {
        // no user turn: the answer follows the tool results (a model's own template already wrote what comes
        // before it with the results, its enable_thinking text too: that prefill is not written again; before, Qwen3.5's
        // answer after a tool result opened with two empty think blocks and called the same tool again)
        const bool opens = qml_template_tool_opens_answer(e->tok) != 0;
        int32_t n = opens ? 0
                          : qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, nullptr, turn, pos, buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if ((r = put(n)) != QML_OK || (!(opens && q->prefill_think) && (r = put_prefill(turn)) != QML_OK))
            return r;
        q->turn = turn;
        return QML_OK;
    }
    turn++;
    std::string user_text = q->user_text;                       // q->user_text stays the client's text (hash, RIG)
    if (!tools_user.empty() && q->raw.empty())
    {
        user_text = tools_user + jinja_trim_text(user_text);    // Llama 3: the tool list opens the first user message
        tools_user.clear();
        buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + user_text.size() * 2));
    }
    if (!q->raw.empty())
    {
        // pre-tokenized content (trusted callers): wrapped by the template around a placeholder-free turn
        int32_t n = qml_context_new_turn(e->tok, QML_TURN_USER, QML_SRC_ENGINE, "", turn, pos, buf.data(), cap, nullptr);
        if (n < 0)
            return QML_CAST(qml_status_t, n);
        // template head + content + template tail: split the empty turn at its end-of-turn row
        int32_t cut = n;
        for (int32_t k = 0; k < n; k++)
            if (buf[QML_CAST(size_t, k)].flags & QML_TOK_EOG)
            {
                cut = k;
                break;
            }
        std::vector<qml_token_rec_t> tail(buf.begin() + cut, buf.begin() + n);
        out.insert(out.end(), buf.begin(), buf.begin() + cut);
        pos += cut;
        for (int32_t t : q->raw)
        {
            qml_token_rec_t row;
            memset(&row, 0, sizeof row);
            row.pos = pos++;
            row.token_id = t;
            row.turn_no = turn;
            row.role = QML_TURN_USER;
            out.push_back(row);
        }
        for (auto & row : tail)
        {
            row.pos = pos++;
            out.push_back(row);
        }
    }
    else
    {
        std::vector<std::string> ids, after;
        // a template that writes the system text into the last user message (Mistral v3 / Pixtral): this request's
        // system text there; the earlier user turns hold none (conv_align renders them again without it)
        const char * sys_sep = qml_template_system_last(e->tok);
        const std::string sys_now = sys_sep ? sys_text_of(e, s, q) : std::string();
        if (!sys_now.empty())
        {
            user_text = sys_now + sys_sep + user_text;
            buf.resize(std::min<size_t>(k_max_turn_rows, buf.size() + sys_now.size() * 2));
        }
        user_text = file_inline(e, q, user_text);
        buf.resize(std::min<size_t>(k_max_turn_rows, std::max(buf.size(), 4096 + user_text.size() * 2)));
        if (e->vision)
            user_text = img_text(user_text, ids, after);
        int32_t n = qml_context_new_turn_ex(e->tok, QML_TURN_USER, QML_SRC_USER, user_text.c_str(), turn, pos, open_hdr,
                                            buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if (n >= 0 && !ids.empty())
        {
            // image places: the image rows (img_expand)
            std::vector<qml_token_rec_t> t(buf.begin(), buf.begin() + n);
            int32_t p = pos + n;
            if ((r = img_expand(e, q->id, t, 0, ids, after, p, &q->new_images)) != QML_OK)
                return r;
            out.insert(out.end(), t.begin(), t.end());
            pos = p;
            n = 0;
        }
        if ((r = put(n)) != QML_OK)
            return r;
    }
    int32_t n = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, nullptr, turn, pos, buf.data(), cap, nullptr);
    if ((r = put(n)) != QML_OK || (r = put_prefill(turn)) != QML_OK)
        return r;
    q->turn = turn;
    if (date_changed)
    {
        if (e->t_commit && !e->p.sync_start)
        {
            // same session shard as the turn rows and the end-of-turn commit (ordered, off this thread)
            q->date_fixed = s.date.fixed_day;
            q->date_last = s.date.last_day;
            const commit_msg_t m = { q, COMMIT_DATE, 0, nullptr };
            qml_topic_publish(e->t_commit, q->id.hash, &m, sizeof m, -1);
            q->start_async = true;
        }
        else
            e->store->ops->session_set_date(e->store, &s.id, s.epoch, s.date.fixed_day, s.date.last_day);
    }
    return QML_OK;
}

void share_prefix_read(qml_engine * e, slot_t & s, int si, req_t * q);
void branch_read(qml_engine * e, slot_t & s, int si, req_t * q);
void share_prefix_write(qml_engine * e, slot_t & s, req_t * q);

//------------------------------------------------------------
//Func : capture_range
//one segment of a resident session up to a row (CHECKPOINT / DELTA by the capture policy), queued to the persister
//  in: e — engine; s — slot (KV complete); slot — its index; v — its rows; end — first row not stored
//  in: min_delta — fewer new tokens: no segment; checkpoint — one CHECKPOINT of everything up to end
// out: true when a segment was queued
//------------------------------------------------------------
bool capture_range(qml_engine * e, slot_t & s, uint32_t slot, const qml_qtf_view_t & v, uint32_t end, uint32_t min_delta,
                   bool checkpoint)
{
    uint32_t q_end = 0, q_cp = 0;
    const uint32_t n_q = checkpoint ? 0 : qml_persist_queued(e->per, s.owner, &q_end, &q_cp);
    const uint32_t n = QML_CAST(uint32_t, s.rows.size());
    qml_iskv_chain_t ch;                                       // read after the queue: a write that lands in between counts twice at most
    memset(&ch, 0, sizeof ch);
    if (e->store->ops->seg_chain(e->store, s.owner, &ch) != QML_OK)
        return false;
    bool queued = false;
    qml_iskv_policy_t pol = { min_delta, e->p.max_chain, 1, 0 };
    qml_iskv_segment_t seg;
    memset(&seg, 0, sizeof seg);
    seg.key.owner_hash = s.owner;
    qml_status_t plan;
    if (checkpoint)
    {
        seg.kind = QML_SEG_CHECKPOINT;
        seg.pos0 = 0;
        seg.n_tokens = end;
        plan = ch.n_segs == 1 && ch.segs[0].kind == QML_SEG_CHECKPOINT && ch.segs[0].n_tokens >= seg.n_tokens
                   ? QML_EMPTY                     // already one checkpoint of everything
                   : QML_OK;
    }
    else if (n_q)
    {
        // the chain as it is once the queued captures are written (one counted twice only brings the compacting
        // CHECKPOINT one turn earlier)
        qml_iskv_chain_t eff = ch;
        eff.n_tokens = std::max(ch.n_tokens, q_end);
        eff.n_segs = q_cp ? q_cp : ch.n_segs + n_q;
        std::vector<qml_iskv_segment_t> tail(eff.n_segs);
        memset(tail.data(), 0, tail.size() * sizeof tail[0]);
        if (!tail.empty())                        // n_q or q_cp is at least 1 here
        {
            tail.back().key.owner_hash = s.owner;
            tail.back().key.seg_id = QML_SEG_ID_QUEUED;
        }
        eff.segs = tail.data();
        plan = qml_iskv_plan_capture(&eff, n, end, &pol, &seg);
    }
    else
        plan = qml_iskv_plan_capture(&ch, n, end, &pol, &seg);
    if (plan == QML_OK)
    {
        qml_session_meta_t meta;
        e->store->ops->session_get(e->store, &s.id, &meta);
        seg.session_version = meta.version + 1;
        qml_qtf_digest(&v, QML_CAST(uint32_t, seg.pos0), seg.n_tokens, seg.qtf_digest);
        void * buf = nullptr;
        uint64_t bytes = 0;
        // a segment that ends where the slot keeps states before its last exchange takes those (capture_slot)
        const uint32_t seg_end = QML_CAST(uint32_t, seg.pos0) + seg.n_tokens;
        const bool kept = seg_end < n && seg_end == s.st_turn_pos && states_fixed(e) && turn_states_ok(s, seg_end);
        if (qml_materialize_capture_states(e->mat, &s.id, slot, seg.pos0, seg.n_tokens, &v, kept ? s.st_turn.data() : nullptr, &buf, &bytes) == QML_OK)
        {
            if (qml_persist_capture(e->per, &seg, s.epoch, buf, bytes) == QML_OK)
            {
                qml_tm_event(e->tm, QML_TM_EV_CAPTURE, &s.id, QML_CAST(int64_t, bytes), seg.kind);
                s.cap_end = (QML_CAST(uint32_t, seg.pos0) + seg.n_tokens);
                queued = true;
            }
            else
                free(buf);       // queue over its RAM bound: the token log still holds the turn
        }
    }
    free(ch.segs);
    return queued;
}

//------------------------------------------------------------
//Func : capture_slot
//captures the range of a resident session not covered by its stored chain and its queued captures (CHECKPOINT / DELTA).
//A turn's capture is planned after the ones still being written (the persister fills in the parent): waiting for them
//held the next turn up to 1-3 s behind a checkpoint write, and skipping the capture instead lost the last answer's KV
//on a restart under load
//  in: e — engine; s — slot (KV complete); slot — its index; min_delta — fewer new tokens: no capture
//  in: checkpoint — true: one CHECKPOINT of everything up to the last turn end (COMPACT), also when
//      the chain already covers it
// out: true when a capture was queued
//------------------------------------------------------------
bool capture_slot(qml_engine * e, slot_t & s, uint32_t slot, uint32_t min_delta, bool checkpoint = false, bool conv = false)
{
    if (s.kv_think_off)
        return false;                                          // stored KV is thinking-on KV only (think_align)
    uint32_t q_end = 0, q_cp = 0;
    const uint32_t n_q = checkpoint ? 0 : qml_persist_queued(e->per, s.owner, &q_end, &q_cp);
    if (!n_q)
        qml_persist_flush(e->per, s.owner);     // a CHECKPOINT of everything follows every write (eviction, COMPACT)
    std::vector<uint8_t> qb;
    qml_qtf_view_t v;
    const uint32_t n = QML_CAST(uint32_t, s.rows.size());
    qml_iskv_chain_t ch;
    memset(&ch, 0, sizeof ch);
    bool queued = false;
    if (n && build_qtf(e, s, qb, v) == QML_OK && e->store->ops->seg_chain(e->store, s.owner, &ch) == QML_OK)
    {
        // a last answer the next turn writes again in its history form (answer_align): stored up to where it changes,
        // so going back there undoes no segment (before: each turn's capture after it was a CHECKPOINT of everything)
        uint32_t cut = QML_CAST(uint32_t, answer_form(e, s, nullptr));
        // a client that sends the whole conversation again (prefix caching, conv_align) sends the last answer as its own
        // text: a reasoning template renders it without the empty "<think>" block the session holds, and conv_align goes
        // back to the answer's first row. Stored past that row, the turn's segment went STALE and the next capture was a
        // CHECKPOINT of everything (H200 Qwen3-30B-A3B, 12K-token chat: 340 ms per turn, 1.2 GB written each turn, the
        // next turn waiting ~0.5-1 s on the flush). So the last answer is not stored: a restore computes its few rows
        if (conv && !checkpoint && n && s.rows[n - 1].role == QML_TURN_ASSISTANT && !(s.rows[n - 1].flags & QML_TOK_SYSTEM_PFX))
        {
            const int64_t T = s.rows[n - 1].turn_no;
            uint32_t a = n;
            while (a > 0 && s.rows[a - 1].turn_no == T && s.rows[a - 1].role == QML_TURN_ASSISTANT && !(s.rows[a - 1].flags & QML_TOK_SYSTEM_PFX))
                a--;
            if (a > 0 && a < cut)
                cut = a;
        }
        const int64_t te = cut < n ? QML_CAST(int64_t, cut) : qml_qtf_turn_end(&v, n - 1);
        const uint32_t end = te > 0 ? QML_CAST(uint32_t, te) : n;
        // where the last exchange starts, with RIG in turn mode: the next turn's recalled exchanges go in front of it
        // (recall_first) and every segment that reaches past that row goes STALE. In one segment with the conversation
        // before it, each such turn wrote the whole session again (H200 Qwen3-30B-A3B, 28K tokens: 2.8 GB, the next answer
        // 5 s behind it). So a segment ends there, and the last exchange is one of its own when it is long enough
        uint32_t x = 0;
        if (!checkpoint && e->emb && !e->p.rig_keep_blocks)
        {
            x = end;
            while (x > 0 && !row_asks(s.rows[x - 1]))
                x--;
            x = x ? x - 1 : 0;
            // states that do not stand there (recurrent layers): up to the kept ones when a turn starts there, else one
            // segment as before
            if (x && qml_exec_state_bytes(e->x) && !qml_exec_state_can(e->x, slot, QML_CAST(int32_t, x), s.owner))
                x = states_fixed(e) && turn_states_ok(s, x) && (s.rows[s.st_turn_pos].flags & QML_TOK_TURN_START) ? s.st_turn_pos : 0;
        }
        if (x && x > std::max(ch.n_tokens, q_end))
        {
            const bool last = end - x >= min_delta;            // the last exchange follows: no gap before it
            queued = capture_range(e, s, slot, v, x, last ? 1 : min_delta, false);
            if (last && queued)
                capture_range(e, s, slot, v, end, min_delta, false);
        }
        else
            queued = capture_range(e, s, slot, v, end, min_delta, checkpoint);
    }
    free(ch.segs);
    return queued;
}

//------------------------------------------------------------
//Func : reply_early
//the request's on_reply as soon as the turn's rows are in the log (commit thread): the KV capture and the RIG index that
//follow take about a second after a 32K prompt (B200: capture 0.55 s, index 0.45 s) and the client waited for them.
//on_done still comes at the end (callers rely on it meaning the commit is done); the slot stays active until then, so the
//session's next request waits for its turn in order. A request with several answers, an internal one, or one whose
//grammar time ran out gets no early reply
//  in: e — engine; q — request; s — its slot
// out: none
//------------------------------------------------------------
void reply_early(qml_engine * e, req_t * q, const slot_t & s)
{
    (void) e;
    if (q->replied || q->internal || q->sibling || q->r.n_choices > 1 || !q->r.on_reply || q->res.finish == QML_FINISH_GRAMMAR_TIME ||
        q->res.finish == QML_FINISH_CANCELLED || q->cancel.load() ||
        q->final_st != QML_OK || q->start_st != QML_OK)
        return;
    if (q->phase == PH_RUN)
        q->res.t_decode_us = q->t_decode0_us ? (q->t_end_us ? q->t_end_us : now_us()) - q->t_decode0_us : 0;
    q->res.status = QML_OK;
    if (!q->ephemeral)
        q->res.n_context = QML_CAST(uint32_t, s.rows.size());
    q->replied = true;
    // a prefix-caching hit gives its session back now: the turn is logged and hashed, so the client's next request (sent
    // on this reply) continues the session and waits for the slot as a named session's does. Held until on_done, the
    // claim sent that request to a new session computed again from the start, so the reply had to wait for the KV capture
    if (q->claims && q->conv_owner)
    {
        std::lock_guard<std::mutex> g(q->claims->mu);
        q->claims->owners.erase(q->conv_owner);
        q->conv_owner = 0;
    }
    q->r.on_reply(q->r.user, &q->res);
}

//------------------------------------------------------------
//Func : commit_turn
//durable generated rows, the prefix-caching hash, a shared session's record, then the reply (reply_early). commit_rest
//follows (commit thread; the slot stays active until both are done, so no other request touches it meanwhile)
//  in: e — engine; q — request whose turn ended normally
// out: QML_OK, QML_ERR_BUSY (fenced)
//------------------------------------------------------------
qml_status_t commit_turn(qml_engine * e, req_t * q)
{
    const int64_t t_fin0 = now_us();
    slot_t * s = &e->slots[QML_CAST(size_t, q->slot)];
    qml_status_t st;
    {
        st = append_rows(e, *s, q->gen_rows.data(), q->gen_rows.size());
        const int64_t t_log = now_us();
        stat(e, ST_FINISH_LOG, t_log - t_fin0);
        q->tr[TR_FIN_LOG] = t_log - t_fin0;
    }
    if (st == QML_OK && q->conv)
    {
        // prefix caching: the session now holds the client's messages + this turn + the answer
        // the client sends the answer back as its content, without the reasoning (a server with tools
        // gives the text its parsed calls stand for)
        std::string content, reasoning;
        if (q->r.answer_key)
        {
            std::vector<char> b(q->answer.size() * 2 + 4096);
            content.assign(b.data(), q->r.answer_key(q->r.user, q->answer.data(), q->answer.size(), b.data(), b.size()));
        }
        else
            qml_chat_answer_split(q->answer.data(), q->answer.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
        uint64_t k = q->conv_key;
        if (!q->conv_answer_only)
        {
            for (const msg_t & m : q->turns)
                k = qml_conv_hash(k, m.role, m.text.data(), m.text.size());
            if (!q->user_text.empty())
                k = qml_conv_hash(k, QML_TURN_USER, q->user_text.data(), q->user_text.size());
        }
        k = qml_conv_hash(k, QML_TURN_ASSISTANT, content.data(), content.size());
        if (e->store->ops->conv_put(e->store, &s->id, s->epoch, k) != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "prefix-caching hash of turn %lld: %s", QML_CAST(long long, q->turn), qml_last_error_detail());
        if (e->p.conv_branch && !q->encrypted)
        {
            const size_t k_branch_max = 65536;
            const std::pair<uint64_t, uint64_t> key(qml_identity_scope_hash(&s->id), k);
            std::lock_guard<std::mutex> g(e->br_mu);
            auto it = e->branches.find(key);
            if (it == e->branches.end())
                e->branch_order.push_back(key);
            e->branches[key] = { s->id, QML_CAST(uint32_t, s->rows.size()) };
            while (e->branch_order.size() > k_branch_max)
            {
                e->branches.erase(e->branch_order.front());
                e->branch_order.pop_front();
            }
        }
    }
    // the reply goes out now (its turn is logged and findable by prefix); the RIG index and the KV capture after it are the
    // engine's own (the client waited 0.55 s for the capture after a 32K prompt, 14 ms for the index on every turn). The
    // session's next request starts after this commit, so its memory search finds this turn
    if (st == QML_OK && e->shared && q->ss_kind == QML_SS_AGENTS && !q->ss_tag.empty())
    {
        // persistent-session reference: an answer with the tagged line is this agent's newest record; the
        // record points to this turn (the line stays in this session only and is read from it when referred to). Before
        // the reply: the client reads the shared session's records as soon as it has the answer
        std::string content, reasoning;
        qml_chat_answer_split(q->answer.data(), q->answer.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
        if (!qml_ss_record_text(content, q->ss_tag).empty())
        {
            char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
            qml_identity_format(&q->id, key, sizeof key);
            qml_ss_record_t rec;
            if (qml_ss_post_ref(e->shared, &q->r.who, q->shared_session_id, q->shared_kind, key, q->turn, &rec) != QML_OK)
                qml_log(QML_LOG_WARN, "engine", "shared session %s record: %s", q->shared_session_id.c_str(), qml_last_error_detail());
        }
    }
    // the session's rows after this turn, for the cost record (cost_add follows on this thread); a request that is not
    // replied early (tools of the server, n > 1) had none here, so its record counted the new tokens only
    if (!s->ephemeral)
        q->res.n_context = QML_CAST(uint32_t, s->rows.size());
    if (st == QML_OK && !s->ephemeral)
        reply_early(e, q, *s);
    return st;
}

//------------------------------------------------------------
//Func : commit_rest
//the part of a turn's commit after the reply: the session's tokenizer fingerprint, the RIG index and the KV capture of the
//new range (commit thread). On the commit topic it is a message of its own behind the ones already waiting on the shard:
//requests that ended in the same decode step got their replies one KV capture apart (H200, 32 concurrent: 15.0 ms after
//the end against 4.4 ms for the first of a step), so their next requests came in different steps
//  in: e — engine; q — request; st — commit_turn's result
// out: st
//------------------------------------------------------------
qml_status_t commit_rest(qml_engine * e, req_t * q, qml_status_t st)
{
    slot_t * s = &e->slots[QML_CAST(size_t, q->slot)];
    if (st == QML_OK && !s->ephemeral && !s->vocab_set)
    {
        // the session row takes this engine's tokenizer fingerprint (once per session load)
        s->vocab_set = e->store->ops->session_set_vocab(e->store, &s->id, s->epoch, e->vocab_fp) == QML_OK;
        if (!s->vocab_set)
            qml_log(QML_LOG_WARN, "engine", "session %s: tokenizer fingerprint not recorded: %s", s->id.session_id, qml_last_error_detail());
    }
    // a turn answered with memory records in front joins memory with the user's text only: its answer came from memory
    // (a wrong one went in again as the best record for the same question: one answer "CF3GXS" came back first the next
    // time). The user's text always joins: with RIG on, most turns of a real conversation get records in front, and
    // leaving them out left a 2,000-turn session with 69 searchable rows
    if (st == QML_OK && e->emb && q->rig_allowed && !q->encrypted && !q->internal && !q->r.rig_skip && q->raw.empty() &&
        !q->user_text.empty())
    {
        // RIG: the finished turn joins the user's memory (embedding + lexical form), fenced like
        // every write of the session; not for sessions with the encryption option (the index keeps
        // text, vector and lexical form in the clear)
        const int64_t t_ix = now_us();
        std::string content, reasoning;
        qml_chat_answer_split(q->answer.data(), q->answer.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());   // reasoning is not memory
        const std::string text = q->memory_ids.empty() ? "user: " + q->user_text + "\nassistant: " + content
                                                       : "user: " + q->user_text;
        // the search limited to the own chat, turn mode: no row in the session's context is ranked by its vector, so the
        // row goes in without one and qml_rig_select makes the vectors of its candidates (the turns TAWT archived) in one
        // embedding call; a conversation that never leaves its context needs none (H200, 192 users: one encoder run per
        // finished turn, 11% of the GPU kernel time, 17.03 against 18.58 requests/s without an embedding model)
        const bool vec_now = !e->rig.session_only || e->p.rig_keep_blocks || !e->store->ops->rig_vec_put;
        std::vector<float> v(vec_now ? qml_embedder_dim(e->emb) : 0);
        char * lex = qml_rig_lex(text.c_str(), 0);
        const int64_t created = q->wall_submit_us ? q->wall_submit_us : wall_us(e);
        const qml_status_t emb_st = vec_now ? qml_embed_text(e->emb, text.data(), text.size(), v.data()) : QML_OK;
        q->tr[TR_FIN_EMB] = now_us() - t_ix;
        if (emb_st == QML_OK &&
            e->store->ops->rig_put(e->store, &s->id, s->epoch, q->turn, created, text.c_str(), lex ? lex : "",
                                   vec_now ? v.data() : nullptr, QML_CAST(uint32_t, v.size())) == QML_OK)
        {
            stat(e, ST_RIG_INDEXED, 1);
            // segment starts of the turn's counters (--rig-segments only: other runs write nothing new)
            if (e->rig.segments && qml_rig_segment_put(e->store, &s->id, s->epoch, q->turn, created, q->user_text.c_str()) != QML_OK)
                qml_log(QML_LOG_WARN, "engine", "segments of turn %lld: %s", QML_CAST(long long, q->turn), qml_last_error_detail());
        }
        else
            qml_log(QML_LOG_WARN, "engine", "RIG index of turn %lld: %s", QML_CAST(long long, q->turn), qml_last_error_detail());
        free(lex);
        stat(e, ST_RIG_INDEX, now_us() - t_ix);
        q->tr[TR_FIN_RIG] = now_us() - t_ix;
    }
    {
        const int64_t t_cap = now_us();
        // restore_min_ms: a session the measured prefill computes again within that long keeps no KV in the store
        const uint32_t pf = e->p.restore_min_ms ? rate_get(e->rate_pf, QML_CAST(uint32_t, s->rows.size())) : 0;
        const bool cheap = pf && QML_CAST(double, s->rows.size()) * pf < e->p.restore_min_ms * 1e6;
        if (st == QML_OK && s->n_kv == s->rows.size() && !s->repair)
        {
            if (cheap)
                stat(e, ST_CAPTURE_SKIPPED, 1);
            else if (q->r.conv && qml_persist_pending(e->per, s->owner))
                stat(e, ST_CAPTURE_SKIPPED, 1);                // an earlier capture is still being written: the reply does not
                                                                // wait for it (the first follow-up of a 12K-token chat waited
                                                                // 0.7 s); the next turn's capture takes this range too
            else
                // a repair's commit (TAWT archive first, internal) stores every repaired row: its cut made the stored chain
                // stale past the cut, and with the turn's minimum (capture_min_delta) a short repaired tail was left to the
                // next turn; a restart before that turn restored only the prefix
                capture_slot(e, *s, QML_CAST(uint32_t, q->slot), q->internal ? 1 : e->p.capture_min_delta, false, q->r.conv != 0);
            if (q->share_n && s->rows.size() >= q->share_n && !s->kv_think_off)
                share_prefix_write(e, *s, q);
        }
        stat(e, ST_FINISH_CAPTURE, now_us() - t_cap);
        q->tr[TR_FIN_CAP] = now_us() - t_cap;
        s->last_turn = std::max(s->last_turn, q->turn);
    }
    return st;
}

//------------------------------------------------------------
//Type : cost_rec_t — what a finished request adds to its session's cost record (cost_rec_of, cost_write)
//------------------------------------------------------------
struct cost_rec_t
{
    qml_identity_t id;
    int64_t        gpu_us = 0;
    uint32_t       n_prompt = 0, n_generated = 0, n_context = 0, n_closed = 0, n_prefill = 0;
    bool           sibling = false;
};

//------------------------------------------------------------
//Func : cost_rec_of
//  in: e — engine; q — request (generation ended); r (out)
// out: true when the request is recorded (a store with tenant documents, a tenant, something computed or generated) and
//      not yet; the request is marked recorded
//------------------------------------------------------------
bool cost_rec_of(const qml_engine * e, req_t * q, cost_rec_t * r)
{
    if (q->cost_done)
        return false;
    q->cost_done = true;
    const qml_store_t * st = e->store;
    const qml_identity_t & id = q->sibling ? q->cost_id : q->id;   // a forked answer (OpenAI n > 1) counts for its request's session
    if (!st || !st->ops->tenant_doc_get || !st->ops->tenant_doc_put || !id.tenant_id[0] || (q->gpu_us <= 0 && !q->res.n_generated))
        return false;
    r->id = id, r->gpu_us = q->gpu_us, r->sibling = q->sibling;
    r->n_prompt = q->res.n_prompt, r->n_generated = q->res.n_generated, r->n_context = q->res.n_context, r->n_closed = q->res.n_closed;
    r->n_prefill = q->res.n_prefill;
    return true;
}

//------------------------------------------------------------
//Func : cost_write
//a record joins its session's cost record (qml_cost.h): the tenant document read, added to and written under cost_mu
//  in: e — engine; r — record (cost_rec_of)
// out: none
//------------------------------------------------------------
void cost_write(qml_engine * e, const cost_rec_t & r)
{
    qml_store_t * st = e->store;
    const std::string kind = qml_cost_kind(r.id);
    std::lock_guard<std::mutex> g(e->cost_mu);
    char * doc = nullptr;
    qml_cost_t c;
    if (st->ops->tenant_doc_get(st, r.id.tenant_id, kind.c_str(), &doc) == QML_OK)
        qml_cost_parse(doc, &c);
    free(doc);
    // a forked answer shares its request's prompt: only what it generated and its GPU time are added
    c.tokens_in += r.sibling ? 0 : r.n_prompt, c.tokens_out += r.n_generated, c.gpu_us += QML_CAST(uint64_t, std::max<int64_t>(r.gpu_us, 0));
    if (!r.sibling)
    {
        // the basis of the server's usage: the context before the answer, of it what was not computed
        const uint32_t seen = r.n_context > r.n_generated + r.n_closed ? r.n_context - r.n_generated - r.n_closed : r.n_prompt;
        c.prompt_tokens += seen, c.cached_tokens += seen > r.n_prefill ? seen - r.n_prefill : 0;
    }
    if (st->ops->tenant_doc_put(st, r.id.tenant_id, kind.c_str(), qml_cost_text(c).c_str()) != QML_OK)
        qml_log(QML_LOG_WARN, "engine", "cost record %s not written: %s", kind.c_str(), qml_last_error_detail());
}

//------------------------------------------------------------
//Func : cost_add
//a finished request joins its session's cost record (cost_rec_of, cost_write). Called once per request: on the commit thread
//for a request with a turn to commit; from finish_end (engine thread) the record goes to the commit thread as COMMIT_COST
//(the store's read and write took about 1.1 ms a request there: B200 Qwen4, 64 prompts of one output token, about 20 ms
//without a kernel between two prefill passes)
//  in: e — engine; q — request (generation ended); later — hand the write to the commit thread when there is one
// out: none
//------------------------------------------------------------
void cost_add(qml_engine * e, req_t * q, bool later = false)
{
    cost_rec_t r;
    if (!cost_rec_of(e, q, &r))
        return;
    if (later && e->t_commit)
    {
        {
            std::lock_guard<std::mutex> g(e->mu);
            e->n_commit++;
        }
        const commit_msg_t m = { nullptr, COMMIT_COST, 0, new cost_rec_t(r) };
        qml_topic_publish(e->t_commit, r.id.hash, &m, sizeof m, -1);
        return;
    }
    cost_write(e, r);
}

//------------------------------------------------------------
//Func : finish_end
//engine-thread part of a request's end: slot, telemetry, on_done, scheduler
//  in: e — engine; q — request (removed and freed); st — final status
// out: none
//------------------------------------------------------------
void finish_end(qml_engine * e, req_t * q, qml_status_t st)
{
    if (q->internal)
    {
        // capture after a repair: release the slot, nothing to report
        slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
        s.active = nullptr;
        if (st != QML_OK)
            slot_evict(e, s, !QML_IS(st, QML_E_BUSY));
        delete q;
        return;
    }
    const int64_t t_end = q->t_end_us ? q->t_end_us : now_us();
    const int64_t t_fin0 = now_us();
    static const bool k_trace = qml_env_flag(QML_ENV_REQ_TRACE, 0) != 0;
    if (k_trace && q->t_submit_us)
    {
        auto ms = [](int64_t us) { return QML_CAST(double, us) / 1000.0; };
        const int64_t first = q->t_decode0_us ? q->t_decode0_us : t_end;
        qml_log(QML_LOG_INFO, "trace",
                "req %llu %s: submit>prepare %.1f, prepare %.1f (rig %.1f), prepare>start %.1f, start: slot %.1f restore %.1f rows %.1f "
                "log %.1f, start>prefill %.1f, prefill>first %.1f (%u tokens; build %.1f alloc %.1f inputs %.1f compute %.1f logits %.1f; "
                "steps %u forward %.1f, to first step %.1f, to first forward %.1f, last forward to token %.1f), "
                "decode %.1f (%u), end>finish %.1f (log %.1f capture %.1f index %.1f, embedding %.1f) ms",
                QML_CAST(unsigned long long, q->req_id), q->id.session_id,
                q->tr[TR_PREP_AT] ? ms(q->tr[TR_PREP_AT] - q->t_submit_us) : -1.0, ms(q->tr[TR_PREP]), ms(q->tr[TR_RIG]),
                q->tr[TR_PREP_AT] && q->t_start_us ? ms(q->t_start_us - q->tr[TR_PREP_AT] - q->tr[TR_PREP] - q->tr[TR_RIG]) : -1.0,
                ms(q->tr[TR_SLOT]), ms(q->tr[TR_RESTORE]), ms(q->tr[TR_ROWS]), ms(q->tr[TR_LOG]),
                q->t_start_us && q->t_prefill0_us ? ms(q->t_prefill0_us - q->t_start_us) : -1.0,
                q->t_prefill0_us ? ms(first - q->t_prefill0_us) : -1.0, q->res.n_prefill, ms(q->xs_pf[0]), ms(q->xs_pf[1]), ms(q->xs_pf[2]),
                ms(q->xs_pf[3]), ms(q->xs_pf[4]), q->pf_steps, ms(q->pf_fwd_us), q->pf_enter ? ms(q->pf_enter - q->t_prefill0_us) : -1.0,
                q->pf_fwd0 ? ms(q->pf_fwd0 - q->t_prefill0_us) : -1.0,
                q->pf_fwd1 && q->t_decode0_us ? ms(q->t_decode0_us - q->pf_fwd1) : -1.0, q->t_decode0_us ? ms(t_end - q->t_decode0_us) : -1.0,
                q->res.n_generated, ms(t_fin0 - t_end), ms(q->tr[TR_FIN_LOG]), ms(q->tr[TR_FIN_CAP]), ms(q->tr[TR_FIN_RIG]), ms(q->tr[TR_FIN_EMB]));
    }
    const bool started = q->phase != PH_QUEUED && !q->sibling;   // released by the scheduler (siblings never were in it)
    slot_t * s = q->slot >= 0 ? &e->slots[QML_CAST(size_t, q->slot)] : nullptr;
    if (s)
    {
        s->active = nullptr;
        s->last_use_us = t_end;
        // a request without a session keeps its generated rows apart (gen_rows, never appended): the rows after the turn
        // count them, as a session's do (the server's usage takes n_context - n_generated - n_closed as the input tokens;
        // without them /v1/completions reported prompt_tokens n_generated short)
        if (s->ephemeral)
            q->res.n_context = QML_CAST(uint32_t, s->rows.size() + q->gen_rows.size());
        if (s->ephemeral)
            slot_evict(e, *s, false);                          // no session: the slot is free again
        else if (st != QML_OK && st != QML_ERR_CANCELLED)
            slot_evict(e, *s, !QML_IS(st, QML_E_BUSY));      // KV state unknown: drop it
    }
    if (q->phase == PH_RUN)
        q->res.t_decode_us = q->t_decode0_us ? t_end - q->t_decode0_us : 0;
    if (q->gstate)
        qml_log(QML_LOG_DEBUG, "engine", "grammar time %.1f ms of %u (%u tokens)", QML_CAST(double, qml_grammar_used_ns(q->gstate)) / 1e6, q->grammar_ms,
                q->res.n_generated);
    if (st == QML_OK && q->res.finish == QML_FINISH_GRAMMAR_TIME)
        st = QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG);   // the turn is closed and kept; the request fails
    q->res.status = st;
    if (st != QML_OK && q->res.finish == QML_FINISH_NONE)
        q->res.finish = st == QML_ERR_CANCELLED ? QML_FINISH_CANCELLED : QML_FINISH_ERROR;
    if (!q->ephemeral)
        q->res.n_context = s ? QML_CAST(uint32_t, s->rows.size()) : 0;
    cost_add(e, q, true);                                    // a request that did not go through the commit thread
    // telemetry (this thread is the session's only writer)
    qml_tm_session_t * ts = q->tms ? q->tms : &e->tms_dummy;
    qml_tm_write_begin(e->tm, ts);
    ts->phase = st == QML_OK || st == QML_ERR_CANCELLED ? QML_TM_IDLE : QML_TM_FAILED;
    ts->n_generated = q->res.n_generated;
    ts->t_last_active_us = t_end;
    ts->tokens_out += q->res.n_generated;
    ts->tokenlog_tokens = q->res.n_context;
    ts->kv_tokens_l1 = s && s->owner ? s->n_kv : 0;
    ts->kv_bytes_l1 = QML_CAST(uint64_t, ts->kv_tokens_l1) * e->run.geom.bytes_per_token;
    ts->decode_tps = q->res.t_decode_us > 0 ? QML_CAST(float, q->res.n_generated * 1e6 / QML_CAST(double, q->res.t_decode_us)) : 0.0f;
    qml_tm_write_end(e->tm, ts);
    if (qml_tm_tenant_t * t = tm_tenant(e, q->id))
    {
        add64(&t->tokens_out, q->res.n_generated);
        if (started)
            add32(&t->in_flight, -1);
    }
    qml_tm_engine_t * te = qml_tm_engine(e->tm);
    add64(&te->tokens_out, q->res.n_generated);
    if (st != QML_OK && st != QML_ERR_CANCELLED)
    {
        add64(&te->errors, 1);
        qml_tm_event(e->tm, QML_TM_EV_ERROR, &q->id, 0, st);
    }
    // a request that did not end normally leaves one line with its cause (the client sees the same detail; without it
    // a cut answer in a chat could not be told from a stop, a client that left or an engine error afterwards)
    if (st != QML_OK)
    {
        const std::string why = st == QML_ERR_CANCELLED ? std::string("cancelled") : !q->err.empty() ? q->err : std::string(qml_last_error_detail());
        qml_log(st == QML_ERR_CANCELLED ? QML_LOG_INFO : QML_LOG_WARN, "engine",
                "request %llu of %s/%s session %s ended: %s (%s); prompt %u, prefilled %u, generated %u, context %u",
                QML_CAST(unsigned long long, q->req_id), q->id.tenant_id, q->id.user_id, q->id.session_id, qml_status_str(st), why.c_str(),
                q->res.n_prompt, q->res.n_prefill, q->res.n_generated, q->res.n_context);
    }
    qml_tm_event(e->tm, QML_TM_EV_REQ_DONE, &q->id, q->res.n_generated, st);
    qml_sampler_destroy(q->smp);
    q->smp = nullptr;
    q->phase = PH_DONE;
    if (!q->err.empty() && st != QML_OK)
        qml_error_set(st, "%s", q->err.c_str());               // on_done reads the detail on this thread
    if (q->r.on_done)
        q->r.on_done(q->r.user, &q->res);
    if (!q->sibling)
    {
        std::lock_guard<std::mutex> g(e->mu);
        if (started)
            qml_sched_done(e->sched, q, q->res.n_generated);
        e->reqs.erase(q->req_id);
        uint32_t queued = 0, active = 0;
        qml_sched_counts(e->sched, &queued, &active);
        __atomic_store_n(&te->queue_depth, queued, __ATOMIC_RELAXED);
        __atomic_store_n(&te->slots_busy, active, __ATOMIC_RELAXED);
        qml_sched_counts_background(e->sched, &queued, &active);
        __atomic_store_n(&te->background_queued, queued, __ATOMIC_RELAXED);
        __atomic_store_n(&te->background_active, active, __ATOMIC_RELAXED);
    }
    if (started)
        stat(e, ST_FINISH, now_us() - t_fin0);
    delete q;
}

//------------------------------------------------------------
//Func : ss_resolve
//qml_ss_resolve_fn: the tagged line of an agent's turn, from that agent's token log (the only copy)
//  in: user — engine; tenant; session_key; turn; tag; text (out)
// out: true when the turn is in the log and carries the line
//------------------------------------------------------------
bool ss_resolve(void * user, const std::string & tenant, const std::string & session_key, int64_t turn, const std::string & tag,
                std::string * text)
{
    qml_engine * e = QML_PTR_CAST(qml_engine *, user);
    qml_identity_t id;
    if (qml_identity_parse(&id, session_key.c_str(), tenant.c_str()) != QML_OK || tenant != id.tenant_id)
        return false;
    qml_token_rec_t * recs = nullptr;
    size_t n = 0;
    if (e->store->ops->log_read(e->store, &id, &recs, &n) != QML_OK)
        return false;
    std::string t;
    char piece[512];
    for (size_t i = 0; i < n; i++)
        if (QML_CAST(int64_t, recs[i].turn_no) == turn && recs[i].role == QML_TURN_ASSISTANT && !(recs[i].flags & QML_TOK_CONTROL))
        {
            const int32_t k = qml_token_piece(e->tok, recs[i].token_id, 0, piece, sizeof piece);
            if (k > 0)
                t.append(piece, QML_CAST(size_t, k));
        }
    free(recs);
    std::string content, reasoning;
    qml_chat_answer_split(t.data(), t.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
    *text = qml_ss_record_text(content, tag);                  // the turn's header text (role name) may precede it
    return !text->empty();
}

//------------------------------------------------------------
//Func : evict_peer
//agents shared session, end of the turn (before anything of it is stored): the peer turns leave the slot as
//the persistent-session reference's eviction does: their KV rows are removed, the rows after them (question, answer) move down
//and their K is rotated back by the span, so the slot holds the same row array the token log has (without the
//peer records). The question and the answer keep the KV they were computed with (the records in front), as
//TAWT keeps a cut tail. When the peer turns were the session's first rows, nothing is moved to position 0: the slot's
//KV is computed again from the rows on the next request.
//  in: e — engine; s — the request's slot; q — request (peer_pos, peer_len)
// out: none (a failed move leaves the slot to a rebuild from the token log)
//------------------------------------------------------------
void evict_peer(qml_engine * e, slot_t & s, req_t * q)
{
    const uint32_t a = QML_CAST(uint32_t, q->peer_pos), L = q->peer_len;
    q->peer_len = 0;
    if (q->peer_pos < 0 || a + L > s.rows.size())
        return;
    const uint32_t slot = QML_CAST(uint32_t, &s - e->slots.data());
    if (a == 0)
    {
        // the peer turns opened the session (no system turn): the row that would move to position 0 was computed after
        // them, and the model's first position is its attention sink (StreamingLLM), so moved KV there breaks the next
        // answers (Qwen3-30B without a system prompt: "not not not ..."). The rows stay; their KV is computed again on
        // the next request (the turn's question and answer)
        s.n_kv = 0;
    }
    else if (s.n_kv >= a + L)
    {
        const uint32_t T = s.n_kv - (a + L);
        qml_status_t r = T ? qml_kv_pool_move_rows(e->pool, slot, a + L, a, T, nullptr) : QML_OK;
        if (r == QML_OK && qml_exec_state_bytes(e->x))
            r = qml_exec_state_cut(e->x, slot, a, L, s.owner);
        if (r == QML_OK && T)
            r = qml_exec_shift_k(e->x, slot, a, T, -QML_CAST(int32_t, L));
        s.n_kv = r == QML_OK ? s.n_kv - L : 0;
        if (r != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "peer records out of slot %u: %s (rebuilt from the token log)", slot, qml_last_error_detail());
    }
    else
        s.n_kv = std::min<uint32_t>(s.n_kv, a);                 // the span was not computed (failed prefill)
    s.rows.erase(s.rows.begin() + a, s.rows.begin() + a + L);
    for (size_t i = a; i < s.rows.size(); i++)
        s.rows[i].pos -= QML_CAST(int32_t, L);
    for (qml_token_rec_t & g : q->gen_rows)
        g.pos -= QML_CAST(int32_t, L);
}

//------------------------------------------------------------
//Func : finish
//ends a request: a normally ended turn goes to the commit thread (rows,
//capture) and comes back to finish_end; anything else ends here
//  in: e — engine; q — request; st — final status
// out: none
//------------------------------------------------------------
void finish(qml_engine * e, req_t * q, qml_status_t st)
{
    q->t_end_us = now_us();
    if (q->mtp_n)
        qml_log(QML_LOG_INFO, "engine", "MTP: %u proposals compared with the drawn tokens, %u equal (%.1f%%)", q->mtp_n, q->mtp_ok,
                100.0 * q->mtp_ok / q->mtp_n);
    if (q->ephemeral)
        return finish_end(e, q, st);                          // nothing to store
    if (q->peer_len && q->slot >= 0)
        evict_peer(e, e->slots[QML_CAST(size_t, q->slot)], q);
    if (q->slot >= 0 && e->t_commit && (st == QML_OK || q->start_async))
    {
        // a pending start-rows write decides the result too: every ending waits for it on the
        // session's commit shard
        q->final_st = st;
        {
            std::lock_guard<std::mutex> g(e->mu);
            e->n_commit++;
        }
        const commit_msg_t m = { q, COMMIT_TURN, 0, nullptr };
        qml_topic_publish(e->t_commit, q->id.hash, &m, sizeof m, -1);
        return;
    }
    if (q->slot >= 0 && st == QML_OK)
        st = commit_rest(e, q, commit_turn(e, q));
    finish_end(e, q, st);
}

//------------------------------------------------------------
//Func : commit_done
//a committed request handed back on qml/turn/done for the engine thread (finish_end)
//  in: e — engine; q — request (commit_st set)
// out: none
//------------------------------------------------------------
void commit_done(qml_engine * e, req_t * q)
{
    qml_topic_publish(e->t_done, q->id.hash, &q, sizeof q, -1);
    {
        std::lock_guard<std::mutex> g(e->mu);
        e->n_done++;
    }
    e->cv.notify_one();
}

//------------------------------------------------------------
//Func : commit_fn
//qml/turn/commit subscriber: the session's date, the start rows, commit_turn with commit_rest as the shard's next message
//of the request, then the request back on qml/turn/done (commit_done)
//  in: user — engine; m — message (commit_msg_t)
// out: none
//------------------------------------------------------------
void commit_fn(void * user, const qml_msg_t * m)
{
    qml_engine * e = QML_PTR_CAST(qml_engine *, user);
    commit_msg_t cm;
    memcpy(&cm, m->data, sizeof cm);
    if (cm.kind == COMMIT_COST)
    {
        cost_write(e, *cm.cost);
        delete cm.cost;
        {
            std::lock_guard<std::mutex> g(e->mu);
            e->n_commit--;
        }
        e->cv.notify_one();
        return;
    }
    req_t * q = cm.q;
    if (cm.kind == COMMIT_DATE)
    {
        const slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
        const qml_status_t r = e->store->ops->session_set_date(e->store, &s.id, s.epoch, q->date_fixed, q->date_last);
        if (r != QML_OK && q->start_st == QML_OK)
            q->start_st = r;
        return;
    }
    if (cm.kind == COMMIT_START_ROWS)
    {
        const slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
        const int64_t t0 = now_us();
        // the last answer's stored tail leaves first (answer_align)
        if (q->start_flush)
        {
            qml_persist_flush(e->per, s.owner);
            qml_kv_l2_drop(e->l2, s.owner);                    // what those captures left there
        }
        qml_status_t r = q->start_keep >= 0 ? e->store->ops->log_rewind(e->store, &s.id, s.epoch, q->start_keep) : QML_OK;
        if (r == QML_OK)
            r = e->store->ops->log_append(e->store, &s.id, s.epoch, q->start_rows.data(), q->start_rows.size());
        if (r == QML_OK)
            r = img_store(e, s.id, s.epoch, q);                // the images of the rows (qml_image)
        if (r != QML_OK && q->start_st == QML_OK)
            q->start_st = r;
        stat(e, ST_START_LOG_ASYNC, now_us() - t0);
        q->start_done.store(true);
        return;                                   // the end-of-turn message follows on this shard
    }
    if (cm.kind == COMMIT_TURN_REST)
    {
        q->commit_st = commit_rest(e, q, q->commit_st);
        cost_add(e, q);
        commit_done(e, q);
        return;
    }
    if (q->shared_put && q->start_st == QML_OK && e->shared)
    {
        // the turn's rows (with the shared records) are in the log: the session has them
        char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
        qml_identity_format(&q->id, key, sizeof key);
        if (qml_ss_ledger_commit(e->shared, &q->r.who, q->shared_session_id, key, q->shared_recs) != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "shared session %s ledger: %s", q->shared_session_id.c_str(), qml_last_error_detail());
    }
    if (q->start_st != QML_OK)
        q->commit_st = q->start_st;               // the turn's rows are not in the log: the slot is dropped
    else if (q->final_st != QML_OK)
        q->commit_st = q->final_st;               // cancelled / failed: no generated rows (as before)
    else
    {
        q->commit_st = commit_turn(e, q);
        const commit_msg_t r = { q, COMMIT_TURN_REST, 0, nullptr };
        qml_topic_publish(e->t_commit, q->id.hash, &r, sizeof r, -1);
        return;
    }
    cost_add(e, q);
    commit_done(e, q);
}

int64_t live_min_turn(const std::vector<qml_token_rec_t> & rows);
int64_t live_after_cut(qml_engine * e, const req_t * q, const std::vector<qml_token_rec_t> & rows, const slot_t * s = nullptr, int64_t * copy = nullptr);

//------------------------------------------------------------
//Func : rows_key
//the text of a turn's rows (control tokens left out), its first 256 bytes: the key a recalled turn is known by in the
//slot (s.recalled), computed the same way from new rows and from rows read back from the token log
//  in: e; rows, n
// out: key
//------------------------------------------------------------
std::string rows_key(const qml_engine * e, const qml_token_rec_t * rows, size_t n)
{
    std::string raw;
    char piece[512];
    for (size_t i = 0; i < n && raw.size() < 320; i++)
    {
        if (rows[i].flags & QML_TOK_CONTROL)
            continue;
        const int32_t k = qml_token_piece(e->tok, rows[i].token_id, 0, piece, sizeof piece);
        if (k > 0)
            raw.append(piece, QML_CAST(size_t, k));
    }
    return qml_utf8_cut(raw, 256);
}

#include "engine/runtime/qml_engine_rig.inc"

//------------------------------------------------------------
//Func : prepare_fn
//qml/turn/prepare subscriber: the store part of a restore for a session that is not
//resident (lock, session row, token log), off the engine thread; requests of different
//sessions run on the shards in parallel and their lock writes share a commit (group commit).
//The new turn's images get their encoder rows here (decode, resize and the vision encoder would
//stop every running request on the engine thread); a failure is left to the pass that needs the rows
//  in: user — engine; m — message (req_t pointer)
// out: none
//------------------------------------------------------------
void prepare_fn(void * user, const qml_msg_t * m)
{
    qml_engine * e = QML_PTR_CAST(qml_engine *, user);
    req_t * q;
    memcpy(&q, m->data, sizeof q);
    const int64_t t0 = now_us();
    q->tr[TR_PREP_AT] = t0;
    for (const std::string & id : q->images)
    {
        const std::string at = "\x1e" + id + "\x1f";
        bool now = q->user_text.find(at) != std::string::npos;
        for (const msg_t & t : q->turns)
            now = now || t.text.find(at) != std::string::npos;
        std::shared_ptr<std::vector<float>> v;
        if (now && img_encode(e, q->id, id, v) == QML_OK)
            q->img_held.push_back(v);
    }
    if (!q->pre_resident)
    {
        {
            std::unique_lock<std::mutex> g(e->mu);
            e->unlocks.erase(q->id.hash);                      // back before its deferred unlock: keep the lock
            unlock_wait(e, g, q->id.hash);
        }
        // captures of the session still in the persister queue are written first: they carry the
        // current lock epoch (a new lock would fence them out) and the restore below wants them
        // in its chain (otherwise it rebuilds by prefill)
        qml_persist_flush(e->per, q->id.hash);
        q->pre_st = e->store->ops->session_lock(e->store, &q->id, e->node_id, getpid(), &q->pre_epoch);
    }
    if (q->pre_st == QML_OK && !q->pre_resident)
    {
        q->pre_locked = true;
        q->pre_st = e->store->ops->session_get(e->store, &q->id, &q->pre_meta);
        if (q->pre_st == QML_OK)
        {
            qml_token_rec_t * recs = nullptr;
            size_t n = 0;
            q->pre_st = e->store->ops->log_read(e->store, &q->id, &recs, &n);
            if (q->pre_st == QML_OK)
            {
                q->pre_rows.assign(recs, recs + n);
                std::vector<std::pair<int64_t, std::string>> rc;     // recalled turns the log holds: not put in again
                recalled_of(e, q->pre_rows, rc);
                int64_t copy = 0;
                live_after_cut(e, q, q->pre_rows, nullptr, &copy);   // copies this turn's TAWT cut archives may come again
                q->skip_text.clear();
                for (const auto & x : rc)
                    if (x.first >= copy)
                        q->skip_text.push_back(x.second);
            }
            free(recs);
        }
    }
    stat(e, ST_PREPARE, now_us() - t0);
    q->tr[TR_PREP] = now_us() - t0;
    // RIG (rig/qml_rig_recall): the user's earlier turns for this question, and the exchanges of the caller's
    // time range (turn mode only: a records block would carry them as text with marks)
    {
        const bool ok = q->pre_st == QML_OK && !q->internal && q->raw.empty() && !q->user_text.empty();
        qml_rig_recall_in_t ri;
        memset(&ri, 0, sizeof ri);
        ri.store = e->store, ri.emb = e->emb, ri.cache = e->rig_cache, ri.decide = e->decide;
        ri.tok = e->tok, ri.id = &q->id, ri.params = e->rig;
        ri.decide_k = e->p.rig_decide_k, ri.decide_min = e->p.rig_decide_min;
        ri.search = ok && e->emb && q->rig_allowed && !q->r.rig_off && rig_wanted(e, q) ? 1 : 0;
        ri.range = ok && q->recall_range && !e->p.rig_keep_blocks ? 1 : 0;
        ri.from_us = q->recall_from_us, ri.to_us = q->recall_to_us, ri.range_budget = q->recall_budget;
        ri.keep_blocks = e->p.rig_keep_blocks != 0 ? 1 : 0;
        ri.question = q->recall_query.empty() ? q->user_text.c_str() : q->recall_query.c_str();
        ri.user_text = q->user_text.c_str();
        std::vector<const char *> skip_text;
        for (const auto & x : q->skip_text)
            skip_text.push_back(x.c_str());
        ri.skip_mem = q->skip_mem.data(), ri.n_skip_mem = QML_CAST(uint32_t, q->skip_mem.size());
        ri.skip_text = skip_text.data(), ri.n_skip_text = QML_CAST(uint32_t, skip_text.size());
        ri.window = e->p.restore_window ? std::min(e->p.restore_window, e->max_ctx) : e->max_ctx;   // 0 = TAWT off: the context
        ri.budget = e->p.rig_budget;
        ri.long_turn = QML_CAST(uint8_t, std::min<uint32_t>(e->p.rig_long_turn, 2));
        const int64_t t1 = now_us();
        if (ri.search || ri.range)
            ri.live = q->pre_resident ? q->live_min_turn : live_after_cut(e, q, q->pre_rows);
        qml_rig_recall_out_t ro;
        memset(&ro, 0, sizeof ro);
        if ((ri.search || ri.range) && qml_rig_recall(&ri, &ro) == QML_OK && ro.ran)
        {
            q->rig_english = ro.english != 0;
            if (ro.block)
                q->memory_block = ro.block;
            q->memory_ids.insert(q->memory_ids.end(), ro.ids, ro.ids + ro.n_ids);
            for (uint32_t k = 0; k < ro.n_turns; k++)
                q->memory_turns.emplace_back(ro.turns[k].user, ro.turns[k].assistant);
            q->res.n_recall_turns += ro.n_range_turns;
            stat(e, ST_RIG_SELECT, now_us() - t1);
            q->tr[TR_RIG] = now_us() - t1;
            static const bool k_rig_trace = qml_env_flag(QML_ENV_RIG_TRACE, 0) != 0;
            if (k_rig_trace)
                fprintf(stderr, "[rig] stage: before select %.2f ms, select %.2f ms, after %.2f ms\n", QML_CAST(double, ro.before_us) / 1000.0,
                        QML_CAST(double, ro.select_us) / 1000.0, QML_CAST(double, ro.after_us) / 1000.0);
        }
        qml_rig_recall_release(&ro);
    }
    if (e->kn && !q->knowledge.empty() && q->pre_st == QML_OK && !q->internal && q->raw.empty() && !q->user_text.empty())
    {
        // reference data the chat chose: in front of RIG, same retrieval turn
        auto select = [&](const std::string & text, int * n) -> std::string {
            std::vector<float> qv(e->emb ? qml_embedder_dim(e->emb) : 0);
            const bool have_v = !qv.empty() && qml_embed_text(e->emb, text.c_str(), text.size(), qv.data()) == QML_OK;
            char * block = nullptr;
            *n = 0;
            std::string out;
            if (qml_kn_select(e->kn, &q->r.who, q->knowledge.c_str(), text.c_str(), have_v ? qv.data() : nullptr, have_v ? QML_CAST(uint32_t, qv.size()) : 0,
                              &e->kn_p, &block, n) == QML_OK && block && *n > 0)
                out = block;
            free(block);
            return out;
        };
        int n = 0;
        std::string block = select(q->user_text, &n), found_by = q->user_text;
        if (e->p.knowledge_query && !q->ephemeral)
        {
            // --knowledge-query history: a follow-up that selects nothing by itself ("그 조의 담당 부서는?") is tried with the
            // session's last question that selected records; the question that found them is kept for the next turn
            std::string prev;
            bool known = false;
            {
                std::lock_guard<std::mutex> g(e->kn_mu);
                auto it = e->kn_last.find(q->id.hash);
                if (it != e->kn_last.end())
                    prev = it->second, known = true;
            }
            if (!n && !known)
            {
                // not kept in memory (the engine restarted, the map was emptied): the session's latest user message
                // that selects records by itself, read from the store once; none found is kept as "" too
                int m_in = 0;
                prev = kn_prev_question(e, &q->id, [&](const std::string & t) { return !select(t, &m_in).empty(); });
                std::lock_guard<std::mutex> g(e->kn_mu);
                if (e->kn_last.size() >= 4096)
                    e->kn_last.clear();
                e->kn_last.emplace(q->id.hash, prev);
            }
            if (!n && !prev.empty())
            {
                const std::string last = prev.substr(prev.rfind('\n') == std::string::npos ? 0 : prev.rfind('\n') + 1);
                found_by = last + "\n" + q->user_text;
                block = select(found_by, &n);
            }
            if (n)
            {
                std::lock_guard<std::mutex> g(e->kn_mu);
                if (e->kn_last.size() >= 4096)
                    e->kn_last.clear();
                e->kn_last[q->id.hash] = found_by;
            }
        }
        int n_files = 0;
        const std::string files = files_not_indexed(e, q, &n_files);
        if (n_files)
        {
            block = (n ? block : std::string(qml_text("knowledge.header", QML_LANG_KO))) + files;
            n += n_files;
        }
        if (n > 0)
        {
            // for this turn only (turn_rows_build): selected again for every question, never kept in the conversation
            q->kn_block = block;
            q->res.n_knowledge = QML_CAST(uint32_t, n);
        }
    }
    if (e->shared && !q->shared_session_id.empty() && q->pre_st == QML_OK && !q->internal && !q->ephemeral)
    {
        // shared records this session has not received yet (the ledger is keyed by the session)
        char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
        qml_identity_format(&q->id, key, sizeof key);
        qml_ss_info_t info;
        const qml_status_t rr = qml_ss_select(e->shared, &q->r.who, q->shared_session_id, key, q->shared_kind, &q->shared_recs, &q->shared_block,
                                              &info);
        if (rr == QML_OK)
        {
            q->ss_kind = info.kind;
            q->ss_tag = info.tag;
        }
        if (rr != QML_OK)
        {
            qml_log(QML_LOG_WARN, "engine", "shared session %s: %s", q->shared_session_id.c_str(), qml_last_error_detail());
            q->shared_recs.clear();
            q->shared_block.clear();
        }
    }
    q->prepared = true;
    qml_topic_publish(e->t_ready, q->id.hash, &q, sizeof q, -1);
    {
        std::lock_guard<std::mutex> g(e->mu);
        e->n_ready++;
    }
    e->cv.notify_one();
}

//------------------------------------------------------------
//Func : ready_fn
//qml/turn/ready subscriber (polled by the engine thread): the request starts next round
//  in: user — engine; m — message (req_t pointer)
// out: none
//------------------------------------------------------------
void ready_fn(void * user, const qml_msg_t * m)
{
    qml_engine * e = QML_PTR_CAST(qml_engine *, user);
    req_t * q;
    memcpy(&q, m->data, sizeof q);
    {
        std::lock_guard<std::mutex> g(e->mu);
        e->n_ready--;
        e->n_prepare--;
    }
    e->ready.push_back(q);
}

//------------------------------------------------------------
//Func : resident_slot_index
//  in: e — engine; owner — session hash
// out: slot holding the session, -1 when none (engine thread)
//------------------------------------------------------------
int resident_slot_index(const qml_engine * e, uint64_t owner)
{
    for (size_t i = 0; i < e->slots.size(); i++)
        if (e->slots[i].owner == owner)
            return QML_CAST(int, i);
    return -1;
}

//------------------------------------------------------------
//Func : live_min_turn
//first user turn still in a session's context (TAWT moves older ones to the archive)
//  in: rows — the session's token log
// out: turn number, INT64_MAX when the log has no user turn
//------------------------------------------------------------
int64_t live_min_turn(const std::vector<qml_token_rec_t> & rows)
{
    int64_t m = INT64_MAX;
    for (const qml_token_rec_t & r : rows)
        if (r.role == QML_TURN_USER && r.turn_no < m)
            m = r.turn_no;
    return m;
}

//------------------------------------------------------------
//Func : live_after_cut
//first user turn that is still in the session's context when this turn runs: the TAWT cut of the turn itself (tawt_cut's
//plan, qml_window_plan, with the new turn's text as its rows) is counted already. RIG searches before the turn's cut, so a
//turn the cut archives was left out as "in the context" and was then gone from the context too: on a model whose recurrent
//layers keep TAWT archive first from cutting ahead (Qwen4), a question asked in the turn that crosses the window found
//none of its archived rows (4090: injected 0 for "my cat's name" asked as the window filled; one turn later
//the same row is found, cosine 0.728)
//  in: e; q — the request (its window, answer limit, new text); rows — the session's rows before the turn; s — its slot when resident (engine
//      thread): the reasoning the turn takes off the last answer does not count (answer_drop)
// out: turn number (live_min_turn of the rows the cut keeps), INT64_MAX when none is left
//------------------------------------------------------------
int64_t live_after_cut(qml_engine * e, const req_t * q, const std::vector<qml_token_rec_t> & rows, const slot_t * s, int64_t * copy)
{
    const int64_t live = live_min_turn(rows);
    if (copy)
        *copy = recalled_from(rows, 0);
    const uint32_t W = window_of(e, q);
    if (!W || rows.empty() || !e->tok)
        return live;
    // the new turn's rows: its text (and the other messages of the request) as tokens, the template's headers aside
    int64_t n_new = 0;
    auto count = [&](const std::string & t) {
        const int32_t k = t.empty() ? 0 : qml_tokenize(e->tok, t.data(), t.size(), QML_SRC_USER, 0, nullptr, 0);
        n_new += std::max<int32_t>(k, 0);
    };
    count(q->user_text);
    for (const msg_t & t : q->turns)
        count(t.text);
    const uint32_t reserve = reserve_of(e, req_np(e, q->r), W);
    const uint64_t n = rows.size();
    if (n + QML_CAST(uint64_t, n_new) + reserve <= W)
        return live;                                           // no cut by the window this turn
    const uint32_t drop = s ? answer_drop(e, *s) : 0;
    if (n + QML_CAST(uint64_t, n_new) + reserve <= QML_CAST(uint64_t, W) + drop)
        return live;
    uint32_t P = 0, c = 0;
    if (!qml_window_plan(rows.data(), QML_CAST(uint32_t, n), W + drop, QML_CAST(uint32_t, std::min<int64_t>(n_new, W)), reserve,
                         last_reserve_of(q, reserve), (e->p.tawt_keep ? e->p.tawt_keep : W / 2) + drop, &P, &c))
        return live;
    int64_t m = INT64_MAX;
    for (size_t i = c; i < rows.size(); i++)
        if (rows[i].role == QML_TURN_USER && rows[i].turn_no < m)
            m = rows[i].turn_no;
    if (copy)
        *copy = recalled_from(rows, c);
    return m;
}

//------------------------------------------------------------
//Func : done_fn
//qml/turn/done subscriber (polled on the engine thread): the engine part of the end
//  in: user — engine; m — message (req_t pointer)
// out: none
//------------------------------------------------------------
void done_fn(void * user, const qml_msg_t * m)
{
    qml_engine * e = QML_PTR_CAST(qml_engine *, user);
    req_t * q;
    memcpy(&q, m->data, sizeof q);
    {
        std::lock_guard<std::mutex> g(e->mu);
        e->n_done--;
        e->n_commit--;
    }
    finish_end(e, q, q->commit_st);
}

//------------------------------------------------------------
//Func : release_fn
//qml/session/release subscriber: an evicted session's captures are written,
//then its store lock is released unless it came back meanwhile
//  in: user — engine; m — message (owner hash)
// out: none
//------------------------------------------------------------
void release_fn(void * user, const qml_msg_t * m)
{
    qml_engine * e = QML_PTR_CAST(qml_engine *, user);
    uint64_t owner;
    memcpy(&owner, m->data, sizeof owner);
    qml_persist_flush(e->per, owner);
    std::unique_lock<std::mutex> g(e->mu);
    auto it = e->unlocks.find(owner);
    if (it == e->unlocks.end())
        return;
    const std::pair<qml_identity_t, int64_t> u = it->second;
    e->unlocks.erase(it);
    e->unlocking.insert(owner);
    g.unlock();
    e->store->ops->session_unlock(e->store, &u.first, u.second);
    g.lock();
    e->unlocking.erase(owner);
    e->unlock_cv.notify_all();
}

void repair_pass(qml_engine * e, int i, uint32_t chunk);

//------------------------------------------------------------
//Func : grammar_on
//starts constrained decoding of a request (token texts built on first use)
//  in: e — engine; q — request with a grammar
// out: none
//------------------------------------------------------------
void grammar_on(qml_engine * e, req_t * q)
{
    {
        std::lock_guard<std::mutex> g(e->mu);
        if (e->pieces.empty())
        {
            e->pieces.resize(e->n_vocab);
            char buf[512];
            for (uint32_t i = 0; i < e->n_vocab; i++)
            {
                const int32_t k = qml_token_piece(e->tok, QML_CAST(int32_t, i), 0, buf, sizeof buf);   // control tokens: ""
                if (k > 0)
                    e->pieces[i].assign(buf, QML_CAST(size_t, k));
                else if (!k)
                {
                    // a control token: marked, read only by a grammar that names it
                    const int32_t m = qml_token_piece(e->tok, QML_CAST(int32_t, i), 1, buf, sizeof buf);
                    if (m > 0)
                        e->pieces[i].assign(1, QML_GRAMMAR_TOKEN).append(buf, QML_CAST(size_t, m));
                }
            }
        }
    }
    qml_grammar_state_new(q->grammar, &q->gstate);
    if (q->grammar_ms)
        qml_grammar_set_budget(q->gstate, QML_CAST(uint64_t, q->grammar_ms) * 1000000ull);
    std::vector<int32_t> eog;
    const qml_vocab_info_t & v = e->model->vocab;
    for (uint32_t i = 0; i < v.n_eog; i++)
        eog.push_back(QML_CAST(int32_t, v.eog_ids[i]));            // a copy: the packed member is not aligned for a reference
    if (e->eog_close >= 0 && e->eog_return < 0 && std::find(eog.begin(), eog.end(), e->eog_close) == eog.end())
        eog.push_back(e->eog_close);                           // (harmony: "<|end|>" is no end of generation)
    qml_sampler_set_grammar(q->smp, q->gstate, &e->pieces, eog.data(), QML_CAST(uint32_t, eog.size()));
}

//------------------------------------------------------------
//Func : prompt_dump
//diagnosis (QML_PROMPT_DUMP = a directory): the slot's rows as the model reads them for this request, the token log
//and the new rows (injected records marked QML_TOK_TRANSIENT, the system prefix QML_TOK_SYSTEM_PFX), written to
//<dir>/<sequence>-<session>.json so another engine can be given the same token ids (triage)
//  in: e; s — slot after the new rows went in; q — request; n_hist — rows before them
// out: none
//------------------------------------------------------------
void prompt_dump(const qml_engine * e, const slot_t & s, const req_t * q, size_t n_hist)
{
    const char * dir = qml_env_get(QML_ENV_PROMPT_DUMP);
    if (!dir || !*dir)
        return;
    (void) e;
    static std::atomic<uint64_t> seq{ 0 };
    auto clean = [](std::string v) {                           // file name and JSON safe
        for (char & c : v)
            if (!isalnum(QML_CAST(unsigned char, c)) && c != '-' && c != '_')
                c = '_';
        return v;
    };
    const std::string sid = clean(q->id.session_id), tenant = clean(q->id.tenant_id), user = clean(q->id.user_id);
    char path[1024];
    snprintf(path, sizeof path, "%s/%06llu-%s.json", dir, QML_CAST(unsigned long long, seq.fetch_add(1)), sid.c_str());
    FILE * f = fopen(path, "w");
    if (!f)
    {
        qml_log(QML_LOG_WARN, "engine", "prompt dump %s: cannot write", path);
        return;
    }
    fprintf(f, "{\"tenant\":\"%s\",\"user\":\"%s\",\"session\":\"%s\",\"turn\":%lld,\"n_hist\":%zu,\"rows\":[", tenant.c_str(),
            user.c_str(), sid.c_str(), QML_CAST(long long, q->turn), n_hist);
    for (size_t k = 0; k < s.rows.size(); k++)
        fprintf(f, "%s[%d,%u,%u]", k ? "," : "", s.rows[k].token_id, QML_CAST(unsigned, s.rows[k].flags), QML_CAST(unsigned, s.rows[k].role));
    fprintf(f, "]}\n");
    fclose(f);
}

//------------------------------------------------------------
//Func : kv_short
//--kv-wait-ms: whether the KV pool cannot hold a request now beside the running ones. Its need is what tawt_cut asks
//(session rows + new turn + answer reserve + k_kv_pad, at most the window); the pool gives the free chunks, the
//session's own and those of idle sessions (kv_room evicts them at the start), less what running requests still take
//(as kv_room counts them). Nothing is evicted here. The new turn is its text in bytes (a token is a byte or more);
//when that says short, the user text is tokenized once. Image rows are not counted.
//  in: e — engine; q — request not started yet (seen_rows, turn_tokens)
// out: true: short and another request runs (the start waits); false: it fits, or nothing runs (tawt_cut decides)
//------------------------------------------------------------
bool kv_short(qml_engine * e, req_t * q)
{
    qml_kv_pool_stats_t ps;
    qml_kv_pool_stats(e->pool, &ps);
    int64_t room = QML_CAST(int64_t, ps.chunks_free) * QML_CAST(int64_t, chunk_tokens_of(ps));
    bool running = false, own = false;
    for (size_t k = 0; k < e->slots.size(); k++)
    {
        const slot_t & t = e->slots[k];
        if (!t.owner)
            continue;
        qml_kv_slot_info_t si;
        qml_kv_pool_slot_info(e->pool, QML_CAST(uint32_t, k), &si);
        if (t.owner == q->id.hash)
        {
            own = true;
            q->seen_rows = QML_CAST(uint32_t, t.rows.size());
            room += si.mapped_tokens;
        }
        else if (t.active)
        {
            running = true;
            room -= kv_rest_of(e, t, ps, si);
        }
        else if (!t.repair)
            room += si.mapped_tokens;                           // idle: kv_room evicts it
    }
    if (!running)
        return false;
    const uint64_t n = !own && q->prepared && !q->pre_resident ? q->pre_rows.size() : q->seen_rows;
    const uint32_t W = window_of(e, q);
    // the turn without the user text, in bytes
    uint64_t other = q->raw.size() + q->system_text.size() + q->memory_block.size() + q->kn_block.size() + q->shared_block.size() +
                     q->prefill.size() + 64;
    for (const auto & mt : q->memory_turns)
        other += mt.first.size() + mt.second.size() + 16;
    const uint64_t fixed = n + other + reserve_of(e, req_np(e, q->r), W);
    auto fits = [&](uint64_t user) {
        const uint64_t all = fixed + user;
        // past the window tawt_cut archives; as the executor maps the rows (kv_rest_of)
        return room >= QML_CAST(int64_t, ((W ? std::min<uint64_t>(all, W) : all) + 3 + k_kv_pad - 1) / k_kv_pad * k_kv_pad);
    };
    if (q->turn_tokens >= 0)
        return !fits(QML_CAST(uint64_t, q->turn_tokens));
    if (fits(q->user_text.size()))
        return false;
    std::vector<int32_t> ids(q->user_text.size() + 16);
    const int32_t k = q->user_text.empty() ? 0 : qml_tokenize(e->tok, q->user_text.data(), q->user_text.size(), QML_SRC_USER, 0, ids.data(),
                                                              QML_CAST(int32_t, ids.size()));
    q->turn_tokens = k >= 0 ? k : QML_CAST(int32_t, q->user_text.size());
    return !fits(QML_CAST(uint64_t, q->turn_tokens));
}

//------------------------------------------------------------
//Func : start
//runs the first part of a request the scheduler released: slot, restore,
//new turn rows, sampler
//  in: e — engine; q — request
// out: 1 the request runs; 0 it was finished (and freed) here; 2 deferred (its session is busy
//      with an engine job, or --kv-wait-ms: the KV pool is short; nothing changed, try again)
//------------------------------------------------------------
int start(qml_engine * e, req_t * q)
{
    auto fail = [&](qml_status_t r) {
        if (q->pre_locked)
        {
            e->store->ops->session_unlock(e->store, &q->id, q->pre_epoch);   // prepared, never bound
            q->pre_locked = false;
        }
        // the slot's rows went back in answer_align: the log follows before the request ends (a store error of it
        // is the request's status, as when answer_align wrote it)
        const qml_status_t a = answer_rewind(e, q);
        if (a != QML_OK)
            r = a;
        finish(e, q, r);
        return 0;
    };
    for (const slot_t & s : e->slots)
        if (s.owner == q->id.hash && s.active && s.active->internal)
            return 2;                                   // the session's post-repair capture runs: try again later
    {
        // no free or idle slot but some in TAWT repair (pick_slot does not evict them) or held by its post-repair capture (an
        // engine job): try again once one is free. Without the second, a one-slot server answered 503 "no slot" to the next
        // session after a TAWT archive (H200, 32K prompts one after the other)
        bool own = false, other = false, soon = false;
        for (const slot_t & t : e->slots)
        {
            own |= t.owner == q->id.hash;
            other |= !t.owner || (!t.active && !t.repair);
            soon |= t.owner && ((!t.active && t.repair) || (t.active && t.active->internal));
        }
        if (!own && !other && soon)
            return 2;
    }
    // --kv-wait-ms: the pool cannot hold it beside the running requests: try again until they end or the time is up
    bool kv_late = false;
    if (e->p.kv_wait_ms && !q->internal && kv_short(e, q))
    {
        if (!q->t_short_us)
            q->t_short_us = now_us();
        if (!q->cancel.load() && now_us() - q->t_short_us < QML_CAST(int64_t, e->p.kv_wait_ms) * 1000)
            return 2;
        kv_late = !q->cancel.load();
    }
    q->t_start_us = now_us();
    q->res.t_queue_us = q->t_start_us - q->t_submit_us;
    qml_tm_session_t * ts = qml_tm_session_acquire(e->tm, &q->id);
    q->tms = ts ? ts : &e->tms_dummy;
    if (qml_tm_tenant_t * t = tm_tenant(e, q->id))
    {
        add32(&t->queued, -1);
        add32(&t->in_flight, 1);
        qml_tm_hist_add(&t->queue_wait, q->res.t_queue_us);
    }
    q->phase = PH_RUN;
    qml_tm_event(e->tm, QML_TM_EV_REQ_START, &q->id, QML_CAST(int64_t, q->req_id), 0);
    if (q->cancel.load())
    {
        q->phase = PH_RUN;
        return fail(QML_ERR_CANCELLED);
    }
    if (kv_late)
        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_STATE), "kv pool: waited %u ms (--kv-wait-ms), the running requests "
                                  "leave no room for the session", e->p.kv_wait_ms));
    bool resident = false;
    const int64_t t_sl = now_us();
    int si = pick_slot(e, q->id.hash, &resident);
    stat(e, ST_START_SLOT, now_us() - t_sl); q->tr[TR_SLOT] = now_us() - t_sl;
    if (si < 0)
        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_STATE), "no slot"));
    slot_t & s = e->slots[QML_CAST(size_t, si)];
    q->slot = si;
    s.active = q;
    q->res.resident = resident ? 1 : 0;
    if (resident && q->pre_locked)
        q->pre_locked = false;                                 // same owner: the slot holds that lock already
    q->res.restore_path = 0xFF;
    qml_tm_write_begin(e->tm, q->tms);
    q->tms->phase = resident ? QML_TM_PREFILL : QML_TM_RESTORING;
    q->tms->req_id = q->req_id;
    q->tms->t_req_start_us = q->t_submit_us;
    q->tms->queue_wait_us = q->res.t_queue_us;
    q->tms->n_requests++;
    qml_tm_write_end(e->tm, q->tms);
    qml_status_t r = QML_OK;
    stat(e, ST_REQUESTS, 1);
    const int64_t t_rs = now_us();
    if (!resident && q->ephemeral)
    {
        // no store: the slot is bound to the request's identity, empty
        r = qml_kv_pool_bind(e->pool, QML_CAST(uint32_t, si), q->id.hash);
        if (r != QML_OK)
        {
            q->slot = -2;
            return fail(r);
        }
        s.owner = q->id.hash;
        s.id = q->id;
        s.ephemeral = true;
        s.renew_ms = now_us() / 1000;
    }
    else if (!resident)
    {
        r = restore_slot(e, s, q, true);                        // the log's tail goes with the request's rows
        if (r != QML_OK)
        {
            if (s.owner != q->id.hash)
                q->slot = -2;                  // never bound: nothing to evict (scheduler still releases it)
            return fail(r);
        }
    }
    const size_t n_hist = s.rows.size();                       // 0 = new session
    stat(e, ST_START_RESTORE, now_us() - t_rs); q->tr[TR_RESTORE] = now_us() - t_rs;
    std::vector<qml_token_rec_t> rows;
    const int64_t t_tr = now_us();
    r = turn_rows(e, s, q, rows);
    if (r == QML_OK)
        r = recall_first(e, s, q, rows);
    stat(e, ST_START_ROWS, now_us() - t_tr); q->tr[TR_ROWS] = now_us() - t_tr;
    if (r != QML_OK)
        return fail(r);
    if (!q->ahead)
        answer_ahead_take(e, q, s, false);                     // a turn that writes other rows than were computed ahead
    if (!q->ephemeral && (!n_hist || q->realign_from >= 0) && (r = history_cut(e, s, q, rows)) != QML_OK)
        return fail(r);
    if (q->ahead)
    {
        // a cut moves the rows: what was computed ahead is given up before it
        const uint32_t W = window_of(e, q);
        const uint64_t need = s.rows.size() + rows.size() + reserve_of(e, req_np(e, q->r), W);
        if (W && (need > W || kv_room(e, QML_CAST(uint32_t, si), need + k_kv_pad) < need + k_kv_pad))
            answer_ahead_take(e, q, s, false);
    }
    if (!q->ephemeral && (r = tawt_cut(e, s, q, rows)) != QML_OK)
        return fail(r);
    q->res.n_archived += s.arch_archived;                      // archived after the last turn (archive_first_step)
    s.arch_archived = 0;
    s.arch_cap = q->ephemeral ? 0 : ctx_cap(e, q);
    s.arch_np = req_np(e, q->r);
    s.arch_n0 = QML_CAST(uint32_t, s.rows.size()) + q->n_moved;     // the turn's own rows start after them
    // the answer of this turn sees the repaired tail: in prefill-sized passes (the engine's kernels; in passes of n_batch
    // a 20K-row tail took 3.2 s on B200 and held every session, the memory test on the real path at the first window cut)
    if (e->p.tawt_repair_first && s.repair)
        while (s.repair)
            repair_pass(e, si, std::max(e->p.n_batch, e->p.n_batch_prefill));
    const uint32_t ctx_after = QML_CAST(uint32_t, s.rows.size() + rows.size());
    if (ctx_after + 2 + e->close_suffix.size() > ctx_cap(e, q))
        return fail(qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_TOO_LARGE), "context full: %u + turn > %u",
                                          QML_CAST(uint32_t, s.rows.size()), ctx_cap(e, q)));
    const int64_t t_lg = now_us();
    // agents shared session: the peer turns stay out of the token log; the rows after them are logged at the
    // positions they take once the peer turns leave the slot (end of the turn, evict_peer)
    std::vector<qml_token_rec_t> logged;
    if (q->peer_len)
    {
        q->peer_pos = rows[q->peer_from].pos;
        logged.assign(rows.begin(), rows.begin() + q->peer_from);
        for (size_t k = q->peer_from + q->peer_len; k < rows.size(); k++)
        {
            logged.push_back(rows[k]);
            logged.back().pos -= QML_CAST(int32_t, q->peer_len);
        }
    }
    const std::vector<qml_token_rec_t> & to_log = q->peer_len ? logged : rows;
    {
        // the images of the new rows with their first rows counted from their turn's first row (the table's row0): a block
        // is the k-th of its turn (history_cut may have taken earlier turns out of the rows)
        int64_t turn = -1;
        int32_t turn_pos = 0;
        uint32_t k = 0;
        for (size_t i = 0; i < rows.size() && !q->new_images.empty(); i++)
        {
            if (rows[i].turn_no != turn)
                turn = rows[i].turn_no, turn_pos = rows[i].pos, k = 0;
            if ((rows[i].flags & QML_TOK_IMAGE) && (i == 0 || !(rows[i - 1].flags & QML_TOK_IMAGE)))
            {
                // a run of image rows: one block per image (images without marks between them follow each other)
                size_t j = i;
                while (j < rows.size() && (rows[j].flags & QML_TOK_IMAGE))
                    j++;
                for (size_t a = i; a < j;)
                {
                    const img_key_t key(turn, k++);
                    size_t len = j - a;
                    for (const auto & im : q->new_images)
                        if (im.first == key)
                        {
                            q->img_puts.push_back({ rows[a].pos - turn_pos, im });
                            if (im.second.nx && im.second.ny && QML_CAST(size_t, im.second.nx) * im.second.ny <= j - a)
                                len = QML_CAST(size_t, im.second.nx) * im.second.ny;
                        }
                    a += len;
                }
                i = j - 1;
            }
        }
    }
    if (q->ephemeral)
        s.rows.insert(s.rows.end(), rows.begin(), rows.end());   // nothing goes to the store
    else if (e->t_commit && !e->p.sync_start && !rows.empty())
    {
        // the rows go to the session's commit shard (durable before the end-of-turn commit,
        // which waits for it); the GPU work starts now
        s.rows.insert(s.rows.end(), rows.begin(), rows.end());
        q->start_rows = to_log;
        q->start_keep = q->answer_from;                        // answer_align's rewind: the shard writes it first
        q->answer_from = -1;
        q->start_async = true;
        const commit_msg_t m = { q, COMMIT_START_ROWS, 0, nullptr };
        qml_topic_publish(e->t_commit, q->id.hash, &m, sizeof m, -1);
    }
    else if ((r = answer_rewind(e, q)) == QML_OK &&
             (to_log.empty() || (r = e->store->ops->log_append(e->store, &s.id, s.epoch, to_log.data(), to_log.size())) == QML_OK) &&
             (r = img_store(e, s.id, s.epoch, q)) == QML_OK)
        s.rows.insert(s.rows.end(), rows.begin(), rows.end());
    stat(e, ST_START_LOG, now_us() - t_lg); q->tr[TR_LOG] = now_us() - t_lg;
    if (r != QML_OK)
        return fail(r);
    for (const auto & im : q->new_images)                       // the images of the rows (img_expand)
        s.images[im.first] = im.second;
    q->new_images.clear();
    q->res.n_prompt = QML_CAST(uint32_t, rows.size());
    answer_ahead_take(e, q, s, true);
    s.ahead = !q->ephemeral && !q->raw_session && !q->conv && !q->peer_len;   // conv: the client's messages decide (conv_align)
    prompt_dump(e, s, q, n_hist);
    // system prefix KV shared between sessions (recurrent layers: with the states at the prefix end)
    // (stored KV is thinking-on KV: a thinking-off request of a model with mode steering computes its rows, think_align)
    if (!n_hist && q->share_scope != QML_SHARE_NONE && !q->encrypted && !q->internal && !s.kv_think_off)
        share_prefix_read(e, s, si, q);
    if (!n_hist && !s.n_kv && q->branch_pos && !q->encrypted && !q->internal && !s.kv_think_off)
        branch_read(e, s, si, q);
    // recurrent layers continue only from states that stand at the slot's KV end for this session;
    // otherwise everything is computed from position 0 (as a REBUILD)
    if (s.n_kv && qml_exec_state_bytes(e->x) && qml_exec_state_at(e->x, QML_CAST(uint32_t, si), s.owner) != QML_CAST(int32_t, s.n_kv))
    {
        stat(e, ST_STATE_RESET, 1);
        q->res.n_restored = 0;
        s.n_kv = 0;
    }
    // recurrent layers: keep the states at the system prefix end (TAWT repair, shared prefix)
    // (--expert-host: only for a shared prefix. The stop is one more forward, and with the experts in host memory every
    // forward reads the layers' uncached experts over PCIe whatever its rows: Qwen4-35B-A3B on an 8 GB GPU, a date-line
    // prefix of about 20 rows: 2 forwards for every first turn, 388 / 3,628-token prompts 2.4 / 7.0 s against 1.95 / 4.5-5.3 s
    // in one forward. Without the states a rewind or a TAWT repair starts from row 0 (conv_align's last branch):
    // the prefix rows again, in the forward it runs anyway)
    if (qml_exec_state_bytes(e->x) && !q->ephemeral && ((e->p.restore_window && !e->p.expert_host) || q->share_n))
    {
        const uint32_t P = prefix_rows(s.rows);
        if (P && P < s.rows.size() && !pfx_states_ok(s, P))
        {
            if (s.n_kv < P)
                q->pfx_stop = P;                                // the prefill stops there once (step)
            else if (s.n_kv == P)
                keep_pfx_states(e, s, si, P);
        }
    }
    turn_states_plan(e, s, si, q);
    for (size_t k = s.n_kv; k < s.rows.size(); k++)
        q->pending.push_back(s.rows[k].token_id);
    if (!q->own_rows)
        q->own_rows = QML_CAST(uint32_t, q->pending.size());
    s.tail_rows = 0;                                            // the restore's tail is in this request's prefill now
    const uint32_t recomputed = q->res.n_prefill;               // history prefilled by the restore
    q->res.n_prefill += QML_CAST(uint32_t, q->pending.size());
    const uint32_t left = ctx_cap(e, q) - ctx_after - 1 - QML_CAST(uint32_t, e->close_suffix.size());
    const int32_t np = req_np(e, q->r);
    q->n_predict = std::min<uint32_t>(QML_CAST(uint32_t, std::max(np, 1)), left);
    r = qml_sampler_create(&q->r.sampling, e->n_vocab, &q->smp);
    if (r != QML_OK)
        return fail(r);
    const size_t from = s.rows.size() > QML_SAMPLER_PENALTY_LAST ? s.rows.size() - QML_SAMPLER_PENALTY_LAST : 0;
    for (size_t k = from; k < s.rows.size(); k++)
        qml_sampler_accept(q->smp, s.rows[k].token_id);
    if (q->grammar && q->trigger.empty())
        grammar_on(e, q);
    qml_detok_init(&q->dt, q->r.render_control ? 1 : 0);
    q->t_prefill0_us = now_us();
    {
        qml_exec_stats_t xs;
        qml_exec_stats(e->x, &xs);
        q->xs_pf[0] = xs.us_build, q->xs_pf[1] = xs.us_alloc, q->xs_pf[2] = xs.us_inputs, q->xs_pf[3] = xs.us_compute, q->xs_pf[4] = xs.us_logits;
    }
    const int64_t reused = resident ? s.n_kv : q->res.n_restored;
    qml_tm_write_begin(e->tm, q->tms);
    q->tms->phase = QML_TM_PREFILL;
    q->tms->restore_us = q->res.t_restore_us;
    q->tms->n_prompt = q->res.n_prompt;
    q->tms->n_prefilled = 0;
    q->tms->n_generated = 0;
    q->tms->n_predict = q->n_predict;
    q->tms->tokens_in += q->res.n_prompt;
    q->tms->tokens_reused += QML_CAST(uint64_t, reused);
    q->tms->tokens_recomputed += recomputed;
    if (resident)
        q->tms->hit_resident++;
    else if (n_hist && q->res.restore_path == QML_RESTORE_USE)
        q->tms->hit_l3++;
    else if (n_hist && q->res.restore_path == QML_RESTORE_PREFIX)
        q->tms->hit_prefix++;
    else if (n_hist)
        q->tms->rebuild++;
    qml_tm_write_end(e->tm, q->tms);
    if (qml_tm_tenant_t * t = tm_tenant(e, q->id))
    {
        add64(&t->tokens_in, q->res.n_prompt);
        add64(&t->tokens_reused, reused);
        add64(&t->tokens_recomputed, recomputed);
        if (!resident)
            qml_tm_hist_add(&t->restore, q->res.t_restore_us);
    }
    return 1;
}

//------------------------------------------------------------
//Func : prefix_identity
//identity of the shared KV of a prefix: one per (scope, model, prefix tokens, contents of the prefix's images)
//  in: e — engine; scope — qml_share_scope_t; tenant — requesting tenant; rows, n — prefix rows; img — hash of the images
//      in the rows (share_rows; 0: none, the identity of a prefix of text alone); out (out)
// out: none
//------------------------------------------------------------
void prefix_identity(const qml_engine * e, uint8_t scope, const char * tenant, const qml_token_rec_t * rows, uint32_t n,
                     uint64_t img, qml_identity_t * out)
{
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void * p, size_t k) {
        for (size_t i = 0; i < k; i++)
        {
            h ^= (QML_PTR_CAST(const uint8_t *, p))[i];
            h *= 1099511628211ull;
        }
    };
    mix(e->model->fingerprint, sizeof e->model->fingerprint);
    mix(&e->run.geom, sizeof e->run.geom);
    for (uint32_t i = 0; i < n; i++)
        mix(&rows[i].token_id, sizeof rows[i].token_id);
    if (img)
        mix(&img, sizeof img);
    char sid[24];
    snprintf(sid, sizeof sid, "%016llx", QML_CAST(unsigned long long, h));
    qml_identity_set(out, scope == QML_SHARE_GLOBAL ? "_global" : tenant, "_prefix", "", sid);
}

//------------------------------------------------------------
//Func : adopt_states
//recurrent layers: the states at P came with the shared prefix for the prefix's identity; they
//become the session's (and its kept copy at the prefix end)
//  in: e — engine; s — slot; si — slot index; q — request (share_id); P — prefix rows
// out: true when usable (always without recurrent layers)
//------------------------------------------------------------
bool adopt_states(qml_engine * e, slot_t & s, int si, req_t * q, uint32_t P)
{
    const uint64_t sb = qml_exec_state_bytes(e->x);
    if (!sb)
        return true;
    int32_t pos = -1;
    uint64_t owner = 0;
    s.st_pfx.resize(sb);
    const bool ok = qml_exec_state_save(e->x, QML_CAST(uint32_t, si), s.st_pfx.data(), sb, &pos, &owner) == QML_OK && pos == QML_CAST(int32_t, P) &&
                    owner == q->share_id.hash && qml_exec_state_load(e->x, QML_CAST(uint32_t, si), s.st_pfx.data(), sb, QML_CAST(int32_t, P), s.owner) == QML_OK;
    s.st_pfx_pos = ok ? P : 0;
    s.st_pfx_hash = rows_hash(s.rows, P);
    if (!ok)
        s.st_pfx.clear();
    return ok;
}

//------------------------------------------------------------
//Func : prefix_map_ok
//shared prefixes held and mapped in GPU memory (QML_PREFIX_MAP, default on): models whose state is all in the KV pool
//(no recurrent states, no sliding-window ring)
//  in: e — engine
// out: true when the prefix KV can be mapped
//------------------------------------------------------------
bool prefix_map_ok(const qml_engine * e)
{
    static const bool on = qml_env_int(QML_ENV_PREFIX_MAP, 1) != 0;
    return on && qml_exec_state_bytes(e->x) == 0 && !e->model->hparams.n_swa;
}

//------------------------------------------------------------
//Func : share_rows
//the rows of a first turn that sessions may share: the system prefix; with images (video frames) in the turn, on models whose
//state is all in the KV pool (prefix_map_ok), the rows through the turn's last image block and its end mark, so that the same
//image or video at the start of another session is not computed again. Image rows carry one token id for every image: the
//contents enter the identity as the attachments' SHA-256 with each block's first row, grid and offset
//  in: e — engine; s — slot (rows, images); img (out) — hash of the images in the rows (0: none)
// out: rows (prefix_rows when an image is unknown or its attachment cannot be read)
//------------------------------------------------------------
uint32_t share_rows(qml_engine * e, const slot_t & s, uint64_t * img)
{
    *img = 0;
    const uint32_t P0 = prefix_rows(s.rows);
    if (s.images.empty() || !e->att || !prefix_map_ok(e))
        return P0;
    const std::vector<img_block_t> b = img_blocks(s, s.rows.size());
    if (b.empty())
        return P0;
    uint32_t end = b.back().row0 + b.back().n;
    if (end < s.rows.size() && s.rows[end].token_id == e->img_end)
        end++;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void * p, size_t k) {
        for (size_t i = 0; i < k; i++)
        {
            h ^= (QML_PTR_CAST(const uint8_t *, p))[i];
            h *= 1099511628211ull;
        }
    };
    const qml_principal_t who = img_who(s.id);
    std::string att;
    for (const img_block_t & x : b)
    {
        if (!x.ref)
            return P0;
        if (x.ref->att != att)
        {
            qml_attach_meta_t m;
            if (qml_attach_get(e->att, &who, x.ref->att, &m, nullptr) != QML_OK || m.sha256.empty())
                return P0;
            att = x.ref->att;
            mix(m.sha256.data(), m.sha256.size());
        }
        mix(&x.row0, sizeof x.row0);
        mix(&x.ref->nx, sizeof x.ref->nx);
        mix(&x.ref->ny, sizeof x.ref->ny);
        mix(&x.ref->off, sizeof x.ref->off);
    }
    *img = h ? h : 1;
    return end;
}

//------------------------------------------------------------
//Func : share_prefix_read
//first turn of a session that may share: the KV of its shared rows (share_rows: the system prefix, with images the rows
//through the last image block) comes from the shared prefix segment when one exists (else the request writes it after the
//turn; its prefill stops once at the prefix end, as the prefill of every session that reads the prefix starts there: the
//answers do not depend on who computed the prefix)
//  in: e — engine; s — slot (rows: system + first turn, no KV); si — slot index; q — request
// out: none (s.n_kv = prefix tokens on success)
//------------------------------------------------------------
void share_prefix_read(qml_engine * e, slot_t & s, int si, req_t * q)
{
    uint64_t img = 0;
    const uint32_t P = share_rows(e, s, &img);
    if (P < (e->p.share_min_tokens ? e->p.share_min_tokens : 1024u) || P >= s.rows.size())
        return;
    q->own_rows = P;
    prefix_identity(e, q->share_scope, q->id.tenant_id, s.rows.data(), P, img, &q->share_id);
    // held in GPU memory: the prefix's blocks mapped into the slot read-only (no copy)
    uint32_t mapped = 0;
    const int64_t tm = now_us();
    if (prefix_map_ok(e) && qml_kv_pool_prefix_map(e->pool, q->share_id.hash, QML_CAST(uint32_t, si), &mapped) == QML_OK)
    {
        if (mapped == P)
        {
            s.n_kv = P;
            q->res.n_restored += P;
            q->res.t_restore_us += now_us() - tm;
            stat(e, ST_PREFIX_SHARED, 1);
            stat(e, ST_PREFIX_MAPPED, 1);
            return;
        }
        qml_exec_step_wait(e->x);
        qml_kv_pool_release(e->pool, QML_CAST(uint32_t, si));              // another length (not expected): back to the copy
        qml_kv_pool_bind(e->pool, QML_CAST(uint32_t, si), q->id.hash);
    }
    qml_iskv_chain_t ch;
    memset(&ch, 0, sizeof ch);
    e->store->ops->seg_chain(e->store, q->share_id.hash, &ch);
    if (ch.n_segs == 1 && ch.segs[0].kind == QML_SEG_CHECKPOINT && ch.segs[0].pos0 == 0 && ch.segs[0].n_tokens == P)
    {
        slot_t view;
        view.rows.assign(s.rows.begin(), s.rows.begin() + P);
        std::vector<uint8_t> qb;
        qml_qtf_view_t v;
        qml_mat_plan_t plan;
        const int64_t t0 = now_us();
        if (build_qtf(e, view, qb, v) == QML_OK &&
            qml_materialize_plan(e->mat, &q->share_id, INT64_MAX, &ch, &v, &plan) == QML_OK && plan.path == QML_RESTORE_USE &&
            qml_materialize_run(e->mat, &q->share_id, &plan, &ch, &v, QML_CAST(uint32_t, si)) == QML_OK && adopt_states(e, s, si, q, P))
        {
            s.n_kv = P;
            q->res.n_restored += P;
            q->res.t_restore_us += now_us() - t0;
            stat(e, ST_PREFIX_SHARED, 1);
        }
    }
    else
        q->share_n = P, q->pfx_stop = P;                       // nobody wrote it yet: this request does (one pass to P)
    free(ch.segs);
}

//------------------------------------------------------------
//Func : branch_read
//--conv-branch: a new session whose earlier messages are the conversation another session held at the end of a turn
//(q->branch_src, q->branch_pos) reads that session's stored KV up to the point; the stored segments are checked against
//this session's rows as at any restore (a different row ends the reading there), the rest is the request's own prefill.
//Not for sessions with images, recurrent layers or an encrypted source
//  in: e — engine; s — slot (rows: the new session's, no KV); si — slot index; q — request
// out: none (s.n_kv = rows read on success)
//------------------------------------------------------------
void branch_read(qml_engine * e, slot_t & s, int si, req_t * q)
{
    const uint32_t P = std::min<uint32_t>(q->branch_pos, s.rows.empty() ? 0u : QML_CAST(uint32_t, s.rows.size() - 1));
    if (P < 64 || qml_exec_state_bytes(e->x) || !img_blocks(s, P).empty())
        return;
    uint8_t dek[32];
    int enc = 0;
    const bool known = e->store->ops->session_dek(e->store, q->branch_src.hash, dek, &enc) == QML_OK;
    qml_secret_cleanse(dek, sizeof dek);
    if (!known || enc)
        return;
    slot_t view;
    view.rows.assign(s.rows.begin(), s.rows.begin() + P);
    std::vector<uint8_t> qb;
    qml_qtf_view_t v;
    qml_iskv_chain_t ch;
    memset(&ch, 0, sizeof ch);
    e->store->ops->seg_chain(e->store, q->branch_src.hash, &ch);
    qml_mat_plan_t plan;
    const int64_t t0 = now_us();
    if (build_qtf(e, view, qb, v) == QML_OK && qml_materialize_plan(e->mat, &q->branch_src, INT64_MAX, &ch, &v, &plan) == QML_OK &&
        plan.path != QML_RESTORE_REBUILD && plan.n_from_kv)
    {
        plan.leave_tail = 1;
        qml_mat_plan_t eff;
        memset(&eff, 0, sizeof eff);
        if (qml_materialize_run(e->mat, &q->branch_src, &plan, &ch, &v, QML_CAST(uint32_t, si)) == QML_OK)
        {
            qml_materialize_last(e->mat, &eff);
            s.n_kv = eff.leave_tail ? eff.n_from_kv : P;
            q->res.n_restored += s.n_kv;
            q->res.t_restore_us += now_us() - t0;
            qml_log(QML_LOG_INFO, "engine", "conv branch: %u of %u rows read from session %s", s.n_kv, P, q->branch_src.session_id);
        }
    }
    free(ch.segs);
}

//------------------------------------------------------------
//Func : share_prefix_write
//after the first turn: the system prefix KV of the slot becomes the shared prefix (commit thread)
//  in: e — engine; s — slot; q — request (share_n, share_id set)
// out: none (best effort: a busy or failed write leaves sharing for a later session)
//------------------------------------------------------------
void share_prefix_write(qml_engine * e, slot_t & s, req_t * q)
{
    const uint32_t P = q->share_n;
    int64_t epoch = 0;
    if (e->store->ops->session_ensure(e->store, &q->share_id) != QML_OK ||
        e->store->ops->session_lock(e->store, &q->share_id, e->node_id, getpid(), &epoch) != QML_OK)
        return;
    qml_iskv_chain_t ch;
    memset(&ch, 0, sizeof ch);
    e->store->ops->seg_chain(e->store, q->share_id.hash, &ch);
    const bool have = ch.n_segs > 0;                          // another process wrote it meanwhile
    free(ch.segs);
    slot_t view;
    view.rows.assign(s.rows.begin(), s.rows.begin() + P);
    std::vector<uint8_t> qb;
    qml_qtf_view_t v;
    void * buf = nullptr;
    uint64_t bytes = 0;
    const bool rec = qml_exec_state_bytes(e->x) != 0;           // recurrent layers: the states kept at P go with it
    if (!have && (!rec || pfx_states_ok(s, P)) && build_qtf(e, view, qb, v) == QML_OK)
    {
        qml_iskv_segment_t seg;
        memset(&seg, 0, sizeof seg);
        seg.key.owner_hash = q->share_id.hash;
        seg.kind = QML_SEG_CHECKPOINT;
        seg.pos0 = 0;
        seg.n_tokens = P;
        seg.session_version = 1;
        qml_qtf_digest(&v, 0, P, seg.qtf_digest);
        if (qml_materialize_capture_states(e->mat, &q->share_id, QML_CAST(uint32_t, q->slot), 0, P, &v, rec ? s.st_pfx.data() : nullptr, &buf,
                                           &bytes) == QML_OK)
        {
            if (qml_persist_capture(e->per, &seg, epoch, buf, bytes) == QML_OK)
            {
                qml_persist_flush(e->per, q->share_id.hash);
                stat(e, ST_PREFIX_STORED, 1);
                if (prefix_map_ok(e))                              // kept in GPU memory for the next sessions to map
                    qml_kv_pool_prefix_hold(e->pool, q->share_id.hash, QML_CAST(uint32_t, q->slot), P);
            }
            else
                free(buf);
        }
    }
    e->store->ops->session_unlock(e->store, &q->share_id, epoch);
}

//------------------------------------------------------------
//Func : emit_text
//streams answer text to the client and keeps it for the RIG index / prefix-caching hash
//  in: e — engine; q — request; tok — token that produced it; text, n — UTF-8 text (n may be 0)
// out: on_token result (0 continue, > 0 pause, < 0 stop)
//------------------------------------------------------------
int emit_text(qml_engine * e, req_t * q, int32_t tok, const char * text, size_t n)
{
    if (!n)
        return 0;
    if ((e->emb && q->rig_allowed) || q->conv || !q->shared_session_id.empty())
        q->answer.append(text, n);                             // RIG index, prefix-caching hash, shared record at the turn's end
    if (!q->r.on_token)
        return 0;
    std::string t(text, n);                                    // NUL-terminated copy for the callback
    return q->r.on_token(q->r.user, tok, t.c_str(), n);
}

//------------------------------------------------------------
//Func : close_turn
//queues the end-of-turn token (unless just sampled) and the template suffix
//  in: e — engine; q — request; s — slot; sampled_eog — the last sampled token was EOG
// out: none
//------------------------------------------------------------
void close_turn(qml_engine * e, req_t * q, const slot_t & s, bool sampled_eog)
{
    if (!q->held.empty() && q->res.finish != QML_FINISH_STOP)
        emit_text(e, q, -1, q->held.data(), q->held.size());  // no stop string came: the held text is answer
    q->held.clear();
    auto row = [&](int32_t t, uint8_t flags) {
        qml_token_rec_t r;
        memset(&r, 0, sizeof r);
        r.pos = QML_CAST(int32_t, s.rows.size() + q->gen_rows.size());
        r.token_id = t;
        r.turn_no = q->turn;
        r.role = QML_TURN_ASSISTANT;
        r.flags = flags;
        q->gen_rows.push_back(r);
        q->pending.push_back(t);
    };
    const size_t rows0 = q->gen_rows.size();
    if (!sampled_eog && e->eog_close >= 0 && !q->ephemeral && !q->raw_session)
        row(e->eog_close, QML_TOK_EOG | QML_TOK_CONTROL);
    const bool cont = sampled_eog && e->eog_cont >= 0 && !q->gen_rows.empty() && q->gen_rows.back().token_id == e->eog_cont;
    if (!q->ephemeral && !q->raw_session && !cont)
        for (int32_t t : e->close_suffix)
            row(t, 0);                                        // a raw completion just stops; tool results go on after cont
    q->res.n_closed = QML_CAST(uint32_t, q->gen_rows.size() - rows0);   // after the answer: not input the answer saw (usage)
    q->closing = true;
}

//------------------------------------------------------------
//Func : on_sampled
//handles one sampled token: stream it, decide continue / close
//  in: e — engine; q — request; s — slot; tok — token
// out: none
//------------------------------------------------------------
void on_sampled(qml_engine * e, req_t * q, slot_t & s, int32_t tok)
{
    const int64_t t = now_us();
    if (!q->prefilled)
    {
        q->prefilled = true;
        q->res.t_prefill_us = t - q->t_prefill0_us;
        q->res.t_ttft_us = t - q->t_submit_us;
        q->t_decode0_us = t;
        {
            qml_exec_stats_t xs;
            qml_exec_stats(e->x, &xs);
            q->xs_pf[0] = xs.us_build - q->xs_pf[0], q->xs_pf[1] = xs.us_alloc - q->xs_pf[1], q->xs_pf[2] = xs.us_inputs - q->xs_pf[2];
            q->xs_pf[3] = xs.us_compute - q->xs_pf[3], q->xs_pf[4] = xs.us_logits - q->xs_pf[4];
        }
        qml_tm_write_begin(e->tm, q->tms);
        q->tms->phase = QML_TM_DECODE;
        q->tms->ttft_us = q->res.t_ttft_us;
        q->tms->n_prefilled = q->res.n_prompt;
        q->tms->prefill_tps = q->res.t_prefill_us > 0 ? QML_CAST(float, QML_CAST(double, q->pending.size()) * 1e6 / QML_CAST(double, q->res.t_prefill_us)) : 0.0f;
        qml_tm_write_end(e->tm, q->tms);
        if (qml_tm_tenant_t * tt = tm_tenant(e, q->id))
            qml_tm_hist_add(&tt->ttft, q->res.t_ttft_us);
        qml_tm_event(e->tm, QML_TM_EV_FIRST_TOKEN, &q->id, q->res.t_ttft_us, 0);
    }
    q->pending.clear();
    q->n_fed = 0;
    qml_sampler_accept(q->smp, tok);
    q->res.n_generated++;
    qml_tm_write_begin(e->tm, q->tms);
    q->tms->n_generated = q->res.n_generated;                  // live progress
    qml_tm_write_end(e->tm, q->tms);
    // a token the architecture ends a chat turn with besides the vocabulary's (model: gpt-oss, the "<|end|>" that closes
    // a final-channel message); raw completions keep the vocabulary's own
    const bool eog = is_eog(e, tok) || (e->arch->chat_turn_end && !q->r.sampling.ignore_eos && q->raw.empty() && !q->raw_session &&
                                        e->arch->chat_turn_end(&e->arch_st, q->gen_rows.data(), q->gen_rows.size(), tok));
    // the end of generation as the template writes it in history (harmony: "<|return|>" -> "<|end|>";
    // Llama 3: a tool call's "<|eom_id|>" -> "<|eot_id|>", as llama.cpp's prompt renders the call again),
    // before it reaches the KV: nothing to recompute when the session goes on
    const int32_t kept = eog && tok == e->eog_swap && e->eog_close >= 0 && !q->raw_session ? e->eog_close : tok;
    qml_token_rec_t r;
    memset(&r, 0, sizeof r);
    r.pos = QML_CAST(int32_t, s.rows.size() + q->gen_rows.size());
    r.token_id = kept;
    r.turn_no = q->turn;
    r.role = QML_TURN_ASSISTANT;
    r.flags = eog ? (QML_TOK_EOG | QML_TOK_CONTROL) : 0;
    // a template whose assistant turn has no header (Mistral / Pixtral: the answer follows "[/INST]"): the answer's first
    // row starts the turn (conv_align counts the turns a session holds by it)
    if (q->gen_rows.empty() && (s.rows.empty() || s.rows.back().role != QML_TURN_ASSISTANT || s.rows.back().turn_no != q->turn))
        r.flags |= QML_TOK_TURN_START;
    q->gen_rows.push_back(r);
    q->pending.push_back(kept);
    if (eog)
    {
        // the grammar ran out of time: the sampler ended the turn; the request fails (finish sets the status)
        q->res.finish = q->gstate && qml_grammar_over_budget(q->gstate) ? QML_FINISH_GRAMMAR_TIME : QML_FINISH_EOG;
        return close_turn(e, q, s, true);
    }
    if (q->cancel.load())
    {
        q->res.finish = QML_FINISH_CANCELLED;              // stopped during prefill: the turn is closed unseen
        return close_turn(e, q, s, false);
    }
    char piece[512];
    const int64_t t_em = now_us();
    int32_t n = qml_detok_push(e->tok, &q->dt, tok, piece, sizeof piece);
    if (q->grammar && !q->gstate && n > 0)
    {
        // lazy grammar: on from the token after the trigger text
        q->trig_buf.append(piece, QML_CAST(size_t, n));
        if (q->trig_buf.find(q->trigger) != std::string::npos)
            grammar_on(e, q);
        else if (q->trig_buf.size() > 4 * q->trigger.size() + 64)
            q->trig_buf.erase(0, q->trig_buf.size() - q->trigger.size());
    }
    int cb = 0;
    if (n > 0 && q->stops.empty())
        cb = emit_text(e, q, tok, piece, QML_CAST(size_t, n));
    else if (n > 0)
    {
        // stop strings: the earliest match ends the turn; otherwise the longest tail that is the
        // start of a stop string waits for the next tokens
        q->held.append(piece, QML_CAST(size_t, n));
        size_t hit = std::string::npos;
        for (const std::string & st : q->stops)
            hit = std::min(hit, q->held.find(st));
        if (hit != std::string::npos)
        {
            cb = emit_text(e, q, tok, q->held.data(), hit);
            q->held.clear();
            stat(e, ST_EMIT, now_us() - t_em);
            q->res.finish = QML_FINISH_STOP;
            return close_turn(e, q, s, false);
        }
        size_t keep = 0;
        for (const std::string & st : q->stops)
            for (size_t k = std::min(st.size() - 1, q->held.size()); k > keep; k--)
                if (q->held.compare(q->held.size() - k, k, st, 0, k) == 0)
                {
                    keep = k;
                    break;
                }
        cb = emit_text(e, q, tok, q->held.data(), q->held.size() - keep);
        q->held.erase(0, q->held.size() - keep);
    }
    stat(e, ST_EMIT, now_us() - t_em);
    if (cb > 0)
        q->paused.store(1);
    if (cb < 0 || q->cancel.load())
    {
        q->res.finish = QML_FINISH_CANCELLED;
        return close_turn(e, q, s, false);
    }
    if (q->res.n_generated >= q->n_predict)
    {
        const bool ctx = s.rows.size() + q->gen_rows.size() + 2 + e->close_suffix.size() > ctx_cap(e, q);
        q->res.finish = ctx ? QML_FINISH_CONTEXT : QML_FINISH_LENGTH;
        return close_turn(e, q, s, false);
    }
}

//------------------------------------------------------------
//Func : sib_token
//on_token of a forked answer: the request's on_choice_token with the answer index
//  in: user — the sibling; token_id, piece, len
// out: callback result
//------------------------------------------------------------
int sib_token(void * user, int32_t token_id, const char * piece, size_t len)
{
    const req_t * c = QML_PTR_CAST(const req_t *, user);
    return c->r.on_choice_token ? c->r.on_choice_token(c->c_user, c->choice, token_id, piece, len) : 0;
}

//------------------------------------------------------------
//Func : sib_done
//on_done of a forked answer
//  in: user — the sibling; res — its result
// out: none
//------------------------------------------------------------
void sib_done(void * user, const qml_result_t * res)
{
    const req_t * c = QML_PTR_CAST(const req_t *, user);
    c->r.on_choice_done(c->c_user, c->choice, res);
}

//------------------------------------------------------------
//Func : fork_choices
//OpenAI n: the other answers of a request start from its prompt KV (copied into free slots) and
//draw their first token from the same logits with their own seeds; they decode on their own and
//store nothing. A sibling with no slot ends at once with QML_ERR_BUSY.
//  in: e — engine; q — request at its first token; s — its slot; lg — raw logits of that step
//  in: running (in/out) — the siblings join the batching loop
// out: none
//------------------------------------------------------------
void fork_choices(qml_engine * e, req_t * q, slot_t & s, const std::vector<float> & lg, std::vector<req_t *> & running)
{
    const uint32_t n = q->n_fork;
    q->n_fork = 0;
    for (uint32_t i = 1; i <= n; i++)
    {
        req_t * c = new req_t;
        c->r = q->r;
        c->r.user = c;
        c->r.on_token = sib_token;
        c->r.on_done = sib_done;
        c->r.on_logprob = nullptr;
        c->r.answer_key = nullptr;
        c->c_user = q->r.user;
        c->choice = i;
        c->sibling = c->ephemeral = true;
        c->cost_id = q->id;
        c->rig_allowed = false;
        c->stops = q->stops;
        c->trigger = q->trigger;
        c->grammar_ms = q->grammar_ms;
        c->user_text = q->user_text;
        c->id = q->id;
        snprintf(c->id.session_id, sizeof c->id.session_id, "_choice_%llu_%u", QML_CAST(unsigned long long, q->req_id), i);
        c->id.hash = qml_identity_hash(&c->id);
        memset(&c->res, 0, sizeof c->res);
        c->res.id = q->id;
        c->res.req_id = c->req_id = q->req_id;
        c->res.n_prompt = q->res.n_prompt;
        c->t_submit_us = q->t_submit_us;
        c->t_start_us = q->t_start_us;
        c->t_prefill0_us = q->t_prefill0_us;
        c->phase = PH_RUN;
        c->tms = &e->tms_dummy;
        c->n_predict = q->n_predict;
        c->turn = q->turn;
        bool resident = false;
        const int si = pick_slot(e, c->id.hash, &resident);
        qml_status_t st = si < 0 ? qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_BUSY), "n: no free slot for answer %u", i) : QML_OK;
        if (st == QML_OK)
            st = qml_kv_pool_bind(e->pool, QML_CAST(uint32_t, si), c->id.hash);
        if (st == QML_OK)
        {
            slot_t & s2 = e->slots[QML_CAST(size_t, si)];
            s2.owner = c->id.hash;
            s2.id = c->id;
            s2.ephemeral = true;
            s2.active = c;
            c->slot = si;
            if ((st = qml_kv_pool_copy_slot(e->pool, QML_CAST(uint32_t, q->slot), QML_CAST(uint32_t, si), s.n_kv)) == QML_OK &&
                (st = qml_exec_state_copy(e->x, QML_CAST(uint32_t, q->slot), QML_CAST(uint32_t, si), c->id.hash)) == QML_OK)
            {
                s2.rows = s.rows;
                s2.n_kv = s.n_kv;
            }
        }
        qml_sampling_params_t sp = q->r.sampling;
        sp.seed = q->r.sampling.seed + 0x9E3779B97F4A7C15ull * i;
        c->r.sampling.seed = sp.seed;                            // the GPU draw reads the request's seed: without it every
                                                                 // answer after the first token was the same
        if (st == QML_OK)
            st = qml_sampler_create(&sp, e->n_vocab, &c->smp);
        if (st == QML_OK && !q->grammar_text.empty())
            st = qml_grammar_parse(q->grammar_text.c_str(), "root", &c->grammar, nullptr);
        if (st != QML_OK)
        {
            c->res.finish = QML_FINISH_ERROR;
            finish_end(e, c, st);                                // frees its slot (ephemeral) and reports
            continue;
        }
        slot_t & s2 = e->slots[QML_CAST(size_t, si)];
        const size_t from = s2.rows.size() > QML_SAMPLER_PENALTY_LAST ? s2.rows.size() - QML_SAMPLER_PENALTY_LAST : 0;
        for (size_t k = from; k < s2.rows.size(); k++)
            qml_sampler_accept(c->smp, s2.rows[k].token_id);
        qml_detok_init(&c->dt, c->r.render_control ? 1 : 0);
        if (c->grammar && c->trigger.empty())
            grammar_on(e, c);
        std::vector<float> l2 = lg;
        if (c->r.sampling.ignore_eos)
            mask_eog(e, l2.data());
        if (c->r.sampling.block_char_china)
            mask_han(e, l2.data(), c->r.sampling.block_char_china);
        if (c->r.sampling.block_char_other)
            mask_other(e, l2.data());
        const int32_t tok = qml_sampler_sample(c->smp, l2.data());
        running.push_back(c);
        on_sampled(e, c, s2, tok);
    }
}

//------------------------------------------------------------
//Func : logprob_cb
//log-softmax of the raw logits: the sampled token and the most likely alternatives to on_logprob
//  in: e — engine; q — request (lp_logits filled); tok — sampled token
// out: none
//------------------------------------------------------------
void logprob_cb(qml_engine * e, req_t * q, int32_t tok)
{
    const std::vector<float> & l = q->lp_logits;
    const uint32_t nv = e->n_vocab;
    float mx = -INFINITY;
    for (uint32_t i = 0; i < nv; i++)
        mx = std::max(mx, l[i]);
    double sum = 0.0;
    for (uint32_t i = 0; i < nv; i++)
        sum += exp(QML_CAST(double, l[i] - mx));
    const float lse = mx + QML_CAST(float, log(sum));
    const uint32_t n_top = std::min<uint32_t>(q->r.top_logprobs, QML_MAX_TOP_LOGPROBS);
    int32_t ids[QML_MAX_TOP_LOGPROBS];
    float lps[QML_MAX_TOP_LOGPROBS];
    uint32_t n = 0;
    for (uint32_t i = 0; i < nv && n_top; i++)
    {
        // insertion into the small sorted list (largest first, lower id first on ties)
        if (n == n_top && l[i] <= l[QML_CAST(size_t, ids[n - 1])])
            continue;
        uint32_t j = n < n_top ? n++ : n - 1;
        while (j > 0 && l[QML_CAST(size_t, ids[j - 1])] < l[i])
        {
            ids[j] = ids[j - 1];
            j--;
        }
        ids[j] = QML_CAST(int32_t, i);
    }
    for (uint32_t i = 0; i < n; i++)
        lps[i] = l[QML_CAST(size_t, ids[i])] - lse;
    q->r.on_logprob(q->r.user, tok, l[QML_CAST(size_t, tok)] - lse, ids, lps, n);
}

// prefill cut grid (positions): the chunk size of the qml chunked kernels (tensor, qml_tensor_gdn_aligned)
constexpr uint32_t k_prefill_align = 64;

#include "engine/runtime/qml_engine_answer.inc"

//------------------------------------------------------------
//Func : gpu_draw_allowed
//a request whose decode steps may choose their tokens on the GPU: it draws by temperature / top-k / top-p / min-p alone
//(no logprobs, grammar, penalty or forks). ignore_eos: when the ids mask_eog takes out are the vocabulary's eog_ids alone,
//every one a token id (the GPU draw leaves out exactly those: qml_tensor_sample_t.ignore_eog)
//  in: e — engine; q — request
// out: true / false
//------------------------------------------------------------
bool gpu_draw_allowed(const qml_engine * e, const req_t * q)
{
    const qml_sampling_params_t & sp = q->r.sampling;
    bool eog_ok = true;
    if (sp.ignore_eos)
    {
        const qml_vocab_info_t & v = e->model->vocab;
        bool close_in = !(e->eog_return < 0 && e->eog_close >= 0);
        for (uint32_t i = 0; i < v.n_eog; i++)
        {
            eog_ok = eog_ok && v.eog_ids[i] >= 0 && QML_CAST(uint32_t, v.eog_ids[i]) < e->n_vocab;
            close_in = close_in || v.eog_ids[i] == e->eog_close;
        }
        eog_ok = eog_ok && close_in && v.n_eog > 0;
    }
    return !q->r.on_logprob && !q->grammar && !q->gstate && !(q->n_fork && !q->prefilled) &&
           (QML_FLOAT_EQ(sp.repeat_penalty, 1.0f) || sp.repeat_penalty <= 0.0f) && QML_FLOAT_EQ(sp.frequency_penalty, 0.0f) && QML_FLOAT_EQ(sp.presence_penalty, 0.0f) && eog_ok;
}

//------------------------------------------------------------
//Func : lookup_drafts
//--draft-lookup: the proposals of a request's next decode step, from its conversation's tokens (the slot's token log, then
//the answer so far; read again when the log changed under the answer)
//  in: e; q; s — its slot; last — the token the step feeds; out (out) — [n] proposals, -1 past them; n
// out: none
//------------------------------------------------------------
void lookup_drafts(const qml_engine * e, req_t * q, const slot_t & s, int32_t last, int32_t * out, uint32_t n)
{
    draft_lookup_t & l = q->lookup;
    if (l.at.empty() || l.n_log != s.rows.size() || l.n_gen > q->gen_rows.size())
    {
        l.clear(s.rows.size());
        for (const qml_token_rec_t & r : s.rows)
            l.add(r.token_id);
        l.n_log = s.rows.size();
    }
    for (; l.n_gen < q->gen_rows.size(); l.n_gen++)
        l.add(q->gen_rows[l.n_gen].token_id);
    std::fill(out, out + n, -1);
    if (!l.tok.empty() && l.tok.back() == last)
        l.find(out, n, [e](int32_t t) { return t < 0 || QML_CAST(uint32_t, t) >= e->n_vocab || is_eog(e, t); });
}

//------------------------------------------------------------
//Func : step
//one continuous-batching forward pass over the running requests
//  in: e — engine; running — requests on the engine thread
// out: true when a pass ran
//------------------------------------------------------------
bool step(qml_engine * e, std::vector<req_t *> & running)
{
    const int64_t t_enter = now_us();
    std::vector<int32_t> toks;
    std::vector<qml_batch_seq_t> seqs;
    std::vector<qml_batch_rows_t> brows;                       // input rows of the pass (VLA image rows)
    std::vector<qml_batch_rows_t> bhid;                        // hidden rows copied out of the pass (OpenVLA-OFT)
    std::deque<std::vector<int32_t>> img_hw;                   // h / w positions and encoder rows of the pass's images (img_pass)
    std::vector<std::shared_ptr<std::vector<float>>> img_keep;
    std::vector<std::pair<req_t *, qml_status_t>> img_failed;
    std::vector<req_t *> in_batch;
    // budget: n_batch when a request decodes in this pass, n_batch_prefill (larger) when the pass is prefill only
    bool decoding = false;
    for (const req_t * q : running)
        decoding = decoding || (q->prefilled && !q->refill && q->pending.size() > q->n_fed && !(q->paused.load() && !q->closing && !q->cancel.load()));
    const uint32_t full = decoding ? e->p.n_batch : std::max(e->p.n_batch, e->p.n_batch_prefill);
    uint32_t budget = full;
    // tokens chosen on the GPU by every decoding request: a turn's closing rows go one a step as rows of the decode step
    // (always the decode kernels, whatever the other requests do; no pass of their own)
    bool gpu_close = e->gpu_sample && !e->test_nan_at;
    for (const req_t * q : running)
        gpu_close = gpu_close && (!q->prefilled || q->closing || gpu_draw_allowed(e, q));
    // decode steps first (one token each), then prefill chunks
    for (int pass = 0; pass < 2 && budget; pass++)
        for (req_t * q : running)
        {
            const size_t left = q->pending.size() - q->n_fed;
            if (!left || !budget || (q->paused.load() && !q->closing && !q->cancel.load()))
                continue;
            const bool is_decode = q->prefilled && !q->refill;
            if ((pass == 0) != is_decode)
                continue;
            if (q->cancel.load() && !q->closing && q->prefilled)
            {
                q->res.finish = QML_FINISH_CANCELLED;
                close_turn(e, q, e->slots[QML_CAST(size_t, q->slot)], false);
            }
            slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
            uint32_t n = QML_CAST(uint32_t, std::min<size_t>(q->pending.size() - q->n_fed, budget));
            // a sliding-window ring holds the window and one pass of a sequence: a prefill takes at most ring - window of its
            // tokens a pass (as many as the pass when the ring is sized for it; the model-open ring when memory is short:
            // the pass then holds several sequences instead of one sequence in pieces of its own)
            const qml_hparams_t & rh = e->model->hparams;
            if (!is_decode && rh.swa_ring && rh.swa_ring > rh.n_swa)
                n = std::min(n, rh.swa_ring - rh.n_swa);
            const bool cut_by_budget = n < left;
            if (is_decode && q->closing && gpu_close)
                n = 1;
            if (!is_decode && q->full_attn && cut_by_budget)
                continue;                                       // a full-attention prompt (OpenVLA-OFT) runs whole: a later pass
            // stop at the prefix end once: recurrent states are saved there, and a shared prefix is cut where its readers
            // start; then where the question starts, when states are kept there (turn_states_plan)
            const uint32_t stop = q->pfx_stop > s.n_kv ? q->pfx_stop : q->turn_stop;
            if (!is_decode && stop > s.n_kv)
                n = std::min<uint32_t>(n, stop - s.n_kv);
            // a prefill cut by the budget ends on a multiple of k_prefill_align positions: where a session's prompt is cut
            // then depends on its own positions, not on how many other sessions decode in this pass, so chunked kernels
            // aligned to the same grid (qml_tensor_gdn_aligned) give the same bits under any load. Too little budget left to
            // reach the next boundary: the session waits for the next pass (unless nothing else is in this one).
            if (!is_decode && cut_by_budget && !(stop > s.n_kv && s.n_kv + n == stop))
            {
                const uint32_t end = s.n_kv + n, aligned = end - end % k_prefill_align;
                if (aligned > s.n_kv)
                    n = aligned - s.n_kv;
                else if (budget < full)
                    continue;
            }
            if (!is_decode && !s.images.empty())
                n = img_cut(s, s.n_kv, n);                      // an image's rows in one pass
            qml_batch_seq_t sq;
            memset(&sq, 0, sizeof sq);
            sq.owner_hash = s.owner;
            sq.slot = q->slot;
            sq.pos0 = QML_CAST(int32_t, s.n_kv);
            sq.tok_offset = QML_CAST(uint32_t, toks.size());
            sq.n_tokens = n;
            sq.pos_delta = s.images.empty() ? 0 : img_delta(s, s.n_kv);   // images advance the positions less than their rows
            sq.think_off = s.kv_think_off ? 1 : 0;             // the mode of the slot's KV (think_align): thinking-off steering
            if (!is_decode && !s.images.empty())
            {
                const qml_status_t ir = img_pass(e, s, s.n_kv, n, sq.tok_offset, brows, img_hw, img_keep);
                if (ir != QML_OK)
                {
                    qml_log(QML_LOG_WARN, "engine", "slot %d: image rows of the pass: %s", q->slot, qml_last_error_detail());
                    img_failed.emplace_back(q, ir);              // the request fails (below), nothing of it in the pass
                    continue;
                }
            }
            sq.is_prefill = is_decode ? 0 : 1;
            sq.own_rows = is_decode ? 0 : q->own_rows;
            sq.want_logits = (q->n_fed + n == q->pending.size() && !q->closing) ? 1 : 0;
            sq.answer_back = !q->ephemeral && sq.is_prefill && sq.want_logits ? 1 : 0;
            if (!is_decode && q->embd_n)
            {
                // input rows (VLA image rows): the part of them this chunk holds (an ephemeral prompt's KV rows are its positions)
                const uint32_t a = std::max<uint32_t>(QML_CAST(uint32_t, sq.pos0), q->embd_row0), z = std::min<uint32_t>(QML_CAST(uint32_t, sq.pos0) + n, q->embd_row0 + q->embd_n);
                if (a < z)
                    brows.push_back({ sq.tok_offset + (a - QML_CAST(uint32_t, sq.pos0)), z - a,
                                      q->embd.data() + QML_CAST(size_t, a - q->embd_row0) * e->model->hparams.n_embd, nullptr, 0, 0 });
            }
            if (!is_decode && q->zero_n)
            {
                const uint32_t a = std::max<uint32_t>(QML_CAST(uint32_t, sq.pos0), q->zero_row0), z = std::min<uint32_t>(QML_CAST(uint32_t, sq.pos0) + n, q->zero_row0 + q->zero_n);
                if (a < z)
                    brows.push_back({ sq.tok_offset + (a - QML_CAST(uint32_t, sq.pos0)), z - a, q->zeros.data(), nullptr, 0, 0 });
            }
            if (!is_decode && q->full_attn)
                sq.full_attn = 1;
            if (!is_decode && q->hid_n)
            {
                const uint32_t a = std::max<uint32_t>(QML_CAST(uint32_t, sq.pos0), q->hid_row0), z = std::min<uint32_t>(QML_CAST(uint32_t, sq.pos0) + n, q->hid_row0 + q->hid_n);
                if (a < z)
                    bhid.push_back({ sq.tok_offset + (a - QML_CAST(uint32_t, sq.pos0)), z - a, q->hid_out + QML_CAST(size_t, a - q->hid_row0) * e->model->hparams.n_embd, nullptr, 0, 0 });
            }
            toks.insert(toks.end(), q->pending.begin() + QML_CAST(ptrdiff_t, q->n_fed), q->pending.begin() + QML_CAST(ptrdiff_t, q->n_fed + n));
            seqs.push_back(sq);
            in_batch.push_back(q);
            budget -= n;
        }
    for (const auto & f : img_failed)
    {
        running.erase(std::find(running.begin(), running.end(), f.first));
        finish(e, f.first, f.second);
    }
    if (seqs.empty())
        return !img_failed.empty();
    uint32_t n_out = 0;
    for (const auto & sq : seqs)
        n_out += sq.want_logits ? 1 : 0;
    e->logits.reserve(QML_CAST(size_t, std::max<uint32_t>(n_out, 1)) * e->n_vocab, e->be->kind == QML_BACKEND_CUDA);
    qml_batch_t b = { toks.data(), seqs.data(), QML_CAST(uint32_t, toks.size()), QML_CAST(uint32_t, seqs.size()), brows.data(), QML_CAST(uint32_t, brows.size()), bhid.data(),
                      QML_CAST(uint32_t, bhid.size()), nullptr, nullptr };
    // tokens chosen on the GPU (QML_DEC_GPU_SAMPLE): a decode step whose every request draws by temperature / top-k / top-p /
    // min-p alone (no logprobs, grammar, penalty, forks or the NaN test)
    std::vector<const qml_sampling_params_t *> gsp;
    std::vector<int32_t> gtok, gdr, gdi, gac;                // MTP (--mtp-tokens): proposals, drafts checked, draft rows' ids
    if (e->gpu_sample && !e->test_nan_at)
    {
        // every decode step of the pass must allow it; prefill chunks beside them run apart and draw on the host (exec)
        bool ok = true, any = false;
        for (size_t k = 0; k < seqs.size() && ok; k++)
        {
            const req_t * q = in_batch[k];
            const qml_sampling_params_t & sp = q->r.sampling;
            const bool dec = seqs[k].n_tokens == 1 && !seqs[k].is_prefill && seqs[k].want_logits == 1;
            // a closing row fed alone (gpu_close): a row of the decode step, its id not used
            const bool close = seqs[k].n_tokens == 1 && !seqs[k].is_prefill && !seqs[k].want_logits && q->closing && gpu_close;
            if (dec)
                ok = gpu_draw_allowed(e, q);
            else if (!close && seqs[k].n_tokens == 1 && !seqs[k].is_prefill)
                ok = false;                                    // a single row of the decode rows that draws nothing and is no
                                                               // closing row has no sampling for the GPU draw: the host draws
                                                               // (it crashed qml_exec_forward, tool round with images)
            // the first token of an answer, temperature 0: drawn at the end of the prefill pass (a pass of 17 prompts of 483
            // tokens: 16.9 MB of logits and the host draws took 2.4 ms before the next step, B200 Qwen4). A sampled first token
            // stays with the request's own sampler: its random numbers are another sequence than the GPU draw's
            const bool first = seqs[k].is_prefill && seqs[k].want_logits == 1 && !(sp.temperature > 0.0f) && gpu_draw_allowed(e, q);
            any = any || dec || close || first;
            gsp.push_back(dec || close || first ? &sp : nullptr);
        }
        if (ok && any)
        {
            gtok.assign(seqs.size(), -2);
            b.sampling = gsp.data(), b.tokens_out = gtok.data();
            if (e->p.mtp_tokens)
            {
                const size_t nd = e->p.mtp_tokens;   // proposals a sequence (1: the MTP layer's one; DeepSeek-V4.1 DSpark: 5)
                gdr.assign(seqs.size() * nd, -1), b.drafts_out = gdr.data();
                b.n_drafts = e->p.mtp_tokens;
                // the drafts: when every row of the step is a decode row with logits; a request without a usable proposal (none
                // yet, or an end-of-generation id) checks its own token (kept only when drawn again: a right continuation)
                bool all = true;
                for (size_t k = 0; k < seqs.size() && all; k++)
                    all = seqs[k].n_tokens == 1 && !seqs[k].is_prefill && seqs[k].want_logits == 1;
                // --draft-lookup: the tokens that followed the last ones where they stood before
                size_t look = 0;                               // proposals of the conversation's each request has
                if (all && e->p.draft_lookup)
                {
                    const size_t nl = k_lookup_tokens;
                    std::vector<int32_t> lk(seqs.size() * nl);
                    // every request of the step waits for all its rows: proposals only when each request has some, the same
                    // number for each (none pays for another's), and when the time of the step without them is known
                    look = e->lookup_times.of(seqs.size()) > 0.0 ? nl : 0;
                    for (size_t k = 0; k < seqs.size(); k++)
                    {
                        int32_t * o = lk.data() + k * nl;
                        lookup_drafts(e, in_batch[k], e->slots[QML_CAST(size_t, seqs[k].slot)], toks[seqs[k].tok_offset], o, k_lookup_tokens);
                        // with an MTP layer (nd 1): a copy it agrees with, longer than its own one proposal
                        const int32_t own = nd == 1 ? in_batch[k]->mtp_draft : -1;
                        const size_t n = own >= 0 && o[0] != own ? 0 : QML_CAST(size_t, std::find(o, o + nl, -1) - o);
                        look = std::min(look, nd == 1 && n < 2 ? 0 : n);
                    }
                    if (nd == 1)
                    {
                        // the requests share the step's rows evenly; ignore_eos and few rows a request: the MTP layer's check
                        look = std::min(look, (k_lookup_tokens + 1) / seqs.size() - ((k_lookup_tokens + 1) >= seqs.size() ? 1 : 0));
                        if (look < 2 || std::any_of(gsp.begin(), gsp.end(), [](const qml_sampling_params_t * p) { return !p || p->ignore_eos; }))
                            look = 0;
                    }
                    if (look || nd > 1)
                    {
                        gdi.assign(seqs.size() * nl, -1), gac.assign(seqs.size() * nl, -1), gdr.assign(seqs.size() * nl, -1);
                        for (size_t k = 0; k < seqs.size(); k++)
                            std::copy_n(lk.data() + k * nl, look, gdi.data() + k * nl);
                        b.n_drafts = k_lookup_tokens, b.drafts_out = gdr.data();
                        b.drafts_in = gdi.data(), b.accepted_out = gac.data();
                    }
                }
                if (all && gdi.empty())
                {
                    gdi.resize(seqs.size() * nd), gac.assign(seqs.size() * nd, -1);
                    for (size_t k = 0; k < seqs.size(); k++)
                    {
                        const req_t * q = in_batch[k];
                        if (nd > 1)                    // N proposals: those of the step before, or none (-1: the step drafts anew)
                            for (size_t j = 0; j < nd; j++)
                                gdi[k * nd + j] = q->mtp_drafts.size() == nd ? q->mtp_drafts[j] : -1;
                        else
                            gdi[k] = q->mtp_draft >= 0 && !is_eog(e, q->mtp_draft) ? q->mtp_draft : toks[seqs[k].tok_offset];
                    }
                    b.drafts_in = gdi.data(), b.accepted_out = gac.data();
                }
            }
        }
    }
    // the slots of the prompts that wait for the next pass get their device memory while the GPU works on this one (a new
    // slot's cuMemSetAccess takes about 95 us: 1.6 ms before a pass of 17 new sequences, B200)
    struct early_t
    {
        qml_engine *                               e;
        std::vector<std::pair<uint32_t, uint32_t>> want;       // slot, tokens
    } early{ e, {} };
    size_t ahead_n = 0;
    for (const req_t * q : running)
        if (ahead_n < full && !q->prefilled && !q->cancel.load() && !q->paused.load())
        {
            const size_t at = QML_CAST(size_t, std::find(in_batch.begin(), in_batch.end(), q) - in_batch.begin());
            const size_t fed = q->n_fed + (at < in_batch.size() ? seqs[at].n_tokens : 0u), n = std::min<size_t>(q->pending.size() - fed, full);
            if (n)
                early.want.emplace_back(QML_CAST(uint32_t, q->slot), QML_CAST(uint32_t, e->slots[QML_CAST(size_t, q->slot)].n_kv + (fed - q->n_fed) + n)), ahead_n += n;
        }
    if (!early.want.empty())
        b.while_busy_arg = &early, b.while_busy = [](void * arg) {
            early_t * a = QML_CAST(early_t *, arg);
            for (const auto & w : a->want)
                if (qml_kv_pool_reserve_early(a->e->pool, w.first, w.second) != QML_OK)
                    break;                                     // the pass itself reserves them, and reports what is wrong
            a->want.clear();
        };
    const int64_t t0 = now_us();
    qml_status_t r = qml_exec_forward(e->x, &b, e->logits.p);
    // per sequence: an id chosen on the GPU (or -1 / -3), or -2: its logits in e->logits (host draw)
    // (gtok starts as -2 everywhere: a pass exec ran without the GPU draw leaves it so)
    auto on_gpu = [&](size_t k) { return b.tokens_out && gtok[k] != -2; };
    auto any_gpu = [&]() { return b.tokens_out && std::any_of(gtok.begin(), gtok.end(), [](int32_t t) { return t != -2; }); };
    const bool gpu_drawn = any_gpu();
    const int64_t dt = now_us() - t0;
    if (e->p.draft_lookup && r == QML_OK && gpu_drawn && !gac.empty())
    {
        // the requests' accounts (qml_draft_lookup.h): a decode step of them alone, with the conversation's proposals or without
        const size_t nd = b.n_drafts;
        const bool with = e->p.mtp_tokens == 1 ? nd > 1 : std::any_of(gdr.begin(), gdr.end(), [](int32_t t) { return t >= 0; });
        if (!with)
            e->lookup_times.add(seqs.size(), QML_CAST(double, dt));
        const double one = e->lookup_times.of(seqs.size());
        for (size_t k = 0; k < seqs.size(); k++)
        {
            draft_lookup_t & l = in_batch[k]->lookup;
            l.decode_us += one > 0.0 ? one : QML_CAST(double, dt);
            const int64_t got = 1 + std::count_if(gac.begin() + QML_CAST(long, k * nd), gac.begin() + QML_CAST(long, (k + 1) * nd), [](int32_t t) { return t >= 0; });
            if (with)
                l.saved_us += one * QML_CAST(double, got) / l.per() - QML_CAST(double, dt);
            else
                l.n_other++, l.tok_other += QML_CAST(uint64_t, got);
        }
    }
    {
        // prefill cost: passes that are mostly prefill, by the longest context a prefill in them ends at
        uint32_t n_pf = 0, end = 0;
        for (const qml_batch_seq_t & sq : seqs)
            if (sq.is_prefill)
            {
                n_pf += sq.n_tokens;
                end = std::max(end, QML_CAST(uint32_t, sq.pos0) + sq.n_tokens);
            }
        if (r == QML_OK && n_pf >= (1u << k_rate_b0) && n_pf * 4 >= toks.size() * 3)
            rate_add(e->rate_pf, end, QML_CAST(int64_t, QML_CAST(double, dt) * end / QML_CAST(double, toks.size())));
    }
    for (req_t * q : in_batch)
        if (!q->prefilled)
        {
            if (!q->pf_fwd0)
                q->pf_fwd0 = t0, q->pf_enter = t_enter;
            q->pf_fwd1 = t0 + dt, q->pf_fwd_us += dt, q->pf_steps++;
        }
    // cost: the pass's time among its requests by their tokens in it (qml_cost.h)
    if (!toks.empty())
        for (size_t k = 0; k < in_batch.size(); ++k)
            in_batch[k]->gpu_us += QML_CAST(int64_t, QML_CAST(double, dt) * seqs[k].n_tokens / QML_CAST(double, toks.size()));
    stat(e, ST_STEPS, 1);
    stat(e, ST_STEP_TOKENS, QML_CAST(int64_t, toks.size()));
    stat(e, ST_FORWARD, dt);
    qml_tm_engine_t * te = qml_tm_engine(e->tm);
    add64(&te->decode_steps, 1);
    {
        // the pass's tokens by what its requests were doing: a part of a prompt, or generating
        int64_t n_dec = 0, n_pre = 0;
        for (size_t k = 0; k < in_batch.size(); ++k)
            (seqs[k].is_prefill ? n_pre : n_dec) += QML_CAST(int64_t, seqs[k].n_tokens);
        add64(&te->tokens_decoded, n_dec);
        add64(&te->tokens_prefilled, n_pre);
    }
    qml_tm_hist_add(&te->step, dt);
    float ew;
    __atomic_load(&te->step_ms_ewma, &ew, __ATOMIC_RELAXED);
    ew = QML_FLOAT_NOT_EQ(ew, 0.0f) ? ew * 0.9f + QML_CAST(float, dt) * 1e-4f : QML_CAST(float, dt) * 1e-3f;
    __atomic_store(&te->step_ms_ewma, &ew, __ATOMIC_RELAXED);
    if (r != QML_OK)
    {
        const std::string err = qml_last_error_detail();
        for (req_t * q : in_batch)
        {
            running.erase(std::find(running.begin(), running.end(), q));
            q->err = err;
            finish(e, q, r);
        }
        return true;
    }
    // the rows of every sequence counted; logits kept where the sampler would change them (logprobs, forks)
    struct draw_t
    {
        size_t             k;
        float *            lg;
        std::vector<float> fork_lg;
        int32_t            tok;
        bool               bad = false;   // NaN or +inf in the logits: not sampled (logits_finite)
    };
    std::vector<draw_t> dv;
    uint32_t oi = 0;
    for (size_t k = 0; k < seqs.size(); k++)
    {
        req_t * q = in_batch[k];
        slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
        if (gpu_drawn && on_gpu(k) && gtok[k] == -3)
            continue;                                          // deferred by the step overlap: sent again next step
        s.n_kv += seqs[k].n_tokens;
        q->n_fed += seqs[k].n_tokens;
        if (q->pfx_stop && s.n_kv == q->pfx_stop)
        {
            if (qml_exec_state_bytes(e->x))
                keep_pfx_states(e, s, q->slot, q->pfx_stop);       // the states stand at the system prefix end now
            q->pfx_stop = 0;
        }
        if (q->turn_stop && s.n_kv >= q->turn_stop)
        {
            if (s.n_kv == q->turn_stop)
                keep_turn_states(e, s, q->slot, q->turn_stop);
            q->turn_stop = 0;
        }
        if (!seqs[k].want_logits)
            continue;
        draw_t d;
        d.k = k;
        if (gpu_drawn && on_gpu(k))
        {
            // chosen on the GPU: the id (-1: NaN or +inf in the logits)
            d.lg = nullptr, d.tok = gtok[k], d.bad = gtok[k] < 0;
            dv.push_back(std::move(d));
            continue;
        }
        d.lg = e->logits.p + QML_CAST(size_t, oi++) * e->n_vocab;
        d.tok = -1;
        if (q->r.on_logprob)
            q->lp_logits.assign(d.lg, d.lg + e->n_vocab);      // the sampler changes logits in place (penalties)
        if (q->n_fork && !q->prefilled)
            d.fork_lg.assign(d.lg, d.lg + e->n_vocab);         // OpenAI n: the other answers start from these
        dv.push_back(std::move(d));
    }
    // the draws: each request's own sampler, on the workers when the pass has many sequences
    const int64_t ts = now_us();
    auto draw = [&](size_t i) {
        req_t * q = in_batch[dv[i].k];
        if (e->test_nan_at && e->n_draws.fetch_add(1) + 1 == e->test_nan_at)
            dv[i].lg[0] = NAN;
        if ((dv[i].bad = !logits_finite(dv[i].lg, e->n_vocab)))
            return;
        if (q->r.sampling.ignore_eos)
            mask_eog(e, dv[i].lg);
        if (q->r.sampling.block_char_china)
            mask_han(e, dv[i].lg, q->r.sampling.block_char_china);
        if (q->r.sampling.block_char_other)
            mask_other(e, dv[i].lg);
        dv[i].tok = qml_sampler_sample(q->smp, dv[i].lg);
    };
    // host draws: the rows with logits (all of them unless tokens came from the GPU)
    std::vector<size_t> hd;
    for (size_t i = 0; i < dv.size(); i++)
        if (dv[i].lg)
            hd.push_back(i);
    if (e->samplers && hd.size() >= 8)
        e->samplers->run(hd.size(), [&](size_t i) { draw(hd[i]); });
    else
        for (size_t i : hd)
            draw(i);
    stat(e, ST_SAMPLE, now_us() - ts);
    // in batch order: logprobs, forks, the tokens into the turns; finished turns of sequences without logits
    size_t di = 0;
    for (size_t k = 0; k < seqs.size(); k++)
    {
        req_t * q = in_batch[k];
        slot_t & s = e->slots[QML_CAST(size_t, q->slot)];
        if (gpu_drawn && on_gpu(k) && gtok[k] == -3)
            continue;                                          // deferred: no row, no token this step
        if (seqs[k].want_logits)
        {
            draw_t & d = dv[di++];
            q->refill = false;                                 // the answer goes on with this token
            if (d.bad)
            {
                qml_log(QML_LOG_WARN, "engine", "non-finite logits (NaN or +inf) for session %s at row %zu: the request fails and "
                        "the session's KV is dropped (the next turn restores from its token log)", q->id.session_id, s.rows.size());
                stat(e, ST_LOGITS_BAD, 1);
                running.erase(std::find(running.begin(), running.end(), q));
                qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_STATE), "non-finite logits");
                finish(e, q, QML_ERR_MAKE(QML_MOD_SCHED, QML_E_STATE));
                continue;
            }
            if (q->r.on_logprob && !is_eog(e, d.tok))
                logprob_cb(e, q, d.tok);                       // the end of the turn is no answer token (OpenAI)
            if (!d.fork_lg.empty())
                fork_choices(e, q, s, d.fork_lg, running);
            const size_t nd = !gdr.empty() && b.n_drafts > 1 ? b.n_drafts : 1;
            bool ended = false;
            if (nd > 1)
            {
                // N proposals (DeepSeek-V4.1 DSpark): the drafts kept are the leading ones whose rows the step accepted (accepted_out
                // [k][j]: the id drawn after draft j); each kept row is in the executor's state, the id drawn after it the next
                // token. A turn that closes at a kept token stops there (the executor takes back the rows after it at the next pass)
                const bool chk = !gac.empty() && gpu_drawn && on_gpu(k);
                if (e->p.draft_lookup)                 // the proposals this step checked (the executor gives them back)
                {
                    // (with an MTP layer it gives that layer's proposal for the next step)
                    const std::vector<int32_t> & ck = e->p.mtp_tokens == 1 ? gdi : gdr;
                    q->mtp_drafts.assign(ck.begin() + QML_CAST(long, k * nd), ck.begin() + QML_CAST(long, (k + 1) * nd));
                    if (e->p.mtp_tokens == 1)
                        q->mtp_draft = gdr[k * nd];
                    uint32_t nc = 0, na = 0;
                    for (size_t j = 0; chk && j < nd; j++)
                        nc += q->mtp_drafts[j] >= 0 ? 1u : 0u, na += gac[k * nd + j] >= 0 ? 1u : 0u;
                    q->lookup.result(nc, na, QML_CAST(uint32_t, nd));
                }
                if (chk && q->mtp_drafts.size() == nd)
                {
                    // (--draft-model with several requests: fewer than nd proposals, the rest -1)
                    q->res.n_draft += QML_CAST(uint32_t, std::count_if(q->mtp_drafts.begin(), q->mtp_drafts.end(), [](int32_t t) { return t >= 0; }));
                    for (size_t j = 0; j < nd && gac[k * nd + j] >= 0; j++)
                        q->res.n_accepted++;
                }
                q->mtp_drafts.assign(gdr.begin() + QML_CAST(long, k * nd), gdr.begin() + QML_CAST(long, (k + 1) * nd));
                if (q->mtp_drafts[0] < 0 || e->p.draft_lookup)
                    q->mtp_drafts.clear();
                on_sampled(e, q, s, d.tok);
                for (size_t j = 0; chk && j < nd && gac[k * nd + j] >= 0; j++)
                {
                    s.n_kv += 1;                       // draft j's row kept: the token drawn before it is fed
                    q->n_fed = 1;
                    if (!e->p.draft_lookup)
                        q->mtp_n++, q->mtp_ok++;
                    if (q->closing)
                    {
                        // recurrent states of rows past this one: back to its row
                        if (qml_exec_state_bytes(e->x) && qml_exec_state_at(e->x, QML_CAST(uint32_t, q->slot), s.owner) > QML_CAST(int32_t, s.n_kv))
                            qml_exec_state_rewind(e->x, QML_CAST(uint32_t, q->slot), QML_CAST(int32_t, s.n_kv), s.owner);
                        if (q->n_fed == q->pending.size())
                        {
                            running.erase(std::find(running.begin(), running.end(), q));   // nothing left to feed
                            finish(e, q, QML_OK);
                            ended = true;
                        }
                        break;
                    }
                    on_sampled(e, q, s, gac[k * nd + j]);
                }
                if (q->closing)
                    q->mtp_drafts.clear();             // the rows after the closing token are taken back
            }
            else
            {
                const int32_t acc = gac.empty() ? -1 : gac[k];
                if (!gac.empty() && gpu_drawn && on_gpu(k) && gdi[k] == q->mtp_draft && q->mtp_draft >= 0)
                    q->res.n_draft++, q->res.n_accepted += acc >= 0 ? 1u : 0u;   // a proposal of the MTP layer checked (usage)
                if (!gdr.empty())
                {
                    // MTP: the proposal of the step before against this token; this step's proposal for the next
                    if (q->mtp_draft >= 0)
                        q->mtp_n++, q->mtp_ok += d.tok == q->mtp_draft ? 1u : 0u;
                    q->mtp_draft = gdr[k];
                }
                on_sampled(e, q, s, d.tok);
                if (acc >= 0 && gpu_drawn && on_gpu(k))
                {
                    // MTP: the draft held (it is this token): its row is in the KV and the states, the id drawn after it is the next
                    // token (unless the turn closed at this one: then its closing rows follow the kept row)
                    s.n_kv += 1;
                    q->n_fed = 1;
                    if (!q->closing)
                        on_sampled(e, q, s, acc);
                    else if (q->n_fed == q->pending.size())
                    {
                        running.erase(std::find(running.begin(), running.end(), q));   // nothing left to feed: the turn ends here
                        finish(e, q, QML_OK);
                        ended = true;
                    }
                }
            }
            if (!ended && q->closing && q->ephemeral)
            {
                // a request without a session has no closing rows and its slot's KV is dropped at its end: the last token is
                // not fed first (B200 Qwen4, 64 prompts of 486 tokens and 1 output token: each reply waited a whole pass for it)
                running.erase(std::find(running.begin(), running.end(), q));
                finish(e, q, QML_OK);
            }
        }
        else if (q->closing && q->n_fed == q->pending.size())
        {
            running.erase(std::find(running.begin(), running.end(), q));
            finish(e, q, QML_OK);
        }
    }
    return true;
}

//------------------------------------------------------------
//Func : tm_kv_refresh
//KV gauges from the pool and the slots, at most every 500 ms: the engine's pages total / free and, per tenant, the
//device bytes its resident sessions hold (qml_kv_bytes_l1) and how many there are (ephemeral requests not counted);
//a tenant left without resident sessions goes back to 0
//  in: e — engine
// out: none
//------------------------------------------------------------
void tm_kv_refresh(qml_engine * e)
{
    const int64_t now = now_us();
    if (now - e->tm_kv_at < 500000)
        return;
    e->tm_kv_at = now;
    qml_kv_pool_stats_t ps;
    qml_kv_pool_stats(e->pool, &ps);
    qml_tm_engine_t * te = qml_tm_engine(e->tm);
    __atomic_store_n(&te->kv_pages_total, QML_CAST(uint64_t, ps.chunks_total), __ATOMIC_RELAXED);
    __atomic_store_n(&te->kv_pages_free, QML_CAST(uint64_t, ps.chunks_free), __ATOMIC_RELAXED);
    std::map<qml_tm_tenant_t *, std::pair<uint64_t, uint32_t>> cur;
    for (size_t k = 0; k < e->slots.size(); k++)
    {
        const slot_t & s = e->slots[k];
        qml_tm_tenant_t * t = s.owner ? tm_tenant(e, s.id) : nullptr;
        if (!t)
            continue;
        qml_kv_slot_info_t si;
        qml_kv_pool_slot_info(e->pool, QML_CAST(uint32_t, k), &si);
        auto & c = cur[t];
        c.first += QML_CAST(uint64_t, si.n_chunks) * ps.chunk_bytes;
        c.second += s.ephemeral ? 0 : 1;
    }
    for (qml_tm_tenant_t * t : e->tm_kv_prev)
        if (!cur.count(t))
        {
            __atomic_store_n(&t->kv_bytes_l1, QML_CAST(uint64_t, 0), __ATOMIC_RELAXED);
            __atomic_store_n(&t->sessions_resident, 0u, __ATOMIC_RELAXED);
        }
    e->tm_kv_prev.clear();
    for (const auto & c : cur)
    {
        __atomic_store_n(&c.first->kv_bytes_l1, c.second.first, __ATOMIC_RELAXED);
        __atomic_store_n(&c.first->sessions_resident, c.second.second, __ATOMIC_RELAXED);
        e->tm_kv_prev.push_back(c.first);
    }
}

//------------------------------------------------------------
//Func : renew_leases
//keeps the store locks of resident sessions; a fenced one is dropped
//  in: e — engine
// out: none
//------------------------------------------------------------
void renew_leases(qml_engine * e)
{
    const int64_t now = now_us() / 1000;
    const int64_t every = std::max<int64_t>(1000, e->store->params.lease_ms / 3);
    for (slot_t & s : e->slots)
        if (s.owner && !s.ephemeral && now - s.renew_ms >= every)
        {
            s.renew_ms = now;
            if (e->store->ops->session_renew(e->store, &s.id, s.epoch) != QML_OK && !s.active)
                slot_evict(e, s, false);
        }
}

#include "engine/runtime/qml_engine_repair.inc"

//------------------------------------------------------------
//Func : ctl_slot_cmd
//one control command on the engine thread
//  in: e — engine; c — command
// out: QML_OK, QML_ERR_BUSY (a request of the session runs), store / restore errors
//------------------------------------------------------------
qml_status_t ctl_slot_cmd(qml_engine * e, const qml_control_cmd_t & c)
{
    qml_identity_t id = c.target;
    id.hash = qml_identity_hash(&id);
    const int i = resident_slot_index(e, id.hash);
    slot_t * s = i >= 0 ? &e->slots[QML_CAST(size_t, i)] : nullptr;
    if (s && s->active)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_BUSY), "session %s has a running request", id.session_id);
    if (s && answer_ahead_drop(e, *s))
        s = nullptr;
    switch (c.cmd_type)
    {
    case QML_CMD_PURGE_CACHE:
        if (s)
            slot_evict(e, *s, true);                    // its captures are written before the unlock
        return QML_OK;
    case QML_CMD_BACKUP_NOW:
        if (s && s->n_kv == s->rows.size() && !s->repair)
        {
            capture_slot(e, *s, QML_CAST(uint32_t, i), 1);       // every token not yet in a segment
            qml_persist_flush(e->per, s->owner);
        }
        return QML_OK;
    case QML_CMD_DELETE:
    {
        kn_forget(e, id.hash);
        int64_t epoch = 0;
        if (s)
        {
            qml_persist_flush(e->per, s->owner);
            epoch = s->epoch;
            slot_evict(e, *s, false);                   // the lock stays ours for the delete
        }
        else
        {
            bool deferred = false;
            {
                std::unique_lock<std::mutex> g(e->mu);
                unlock_wait(e, g, id.hash);
                auto it = e->unlocks.find(id.hash);   // evicted, unlock not yet run: still ours
                if (it != e->unlocks.end())
                {
                    epoch = it->second.second;
                    e->unlocks.erase(it);
                    deferred = true;
                }
            }
            if (deferred)
                qml_persist_flush(e->per, id.hash);
            else
            {
                qml_status_t r = e->store->ops->session_lock(e->store, &id, e->node_id, getpid(), &epoch);
                if (r != QML_OK)
                    return r;
            }
        }
        qml_kv_l2_drop(e->l2, id.hash);
        const qml_status_t dr = e->store->ops->session_del(e->store, &id, epoch);
        if (dr == QML_OK && e->shared)
        {
            char key[QML_TENANT_ID_MAX + QML_USER_ID_MAX + QML_AGENT_ID_MAX + QML_SESSION_ID_MAX + 8];
            qml_identity_format(&id, key, sizeof key);
            qml_ss_forget_session(e->shared, id.tenant_id, key);   // its shared session ledgers
        }
        return dr;
    }
    case QML_CMD_COMPACT:
    {
        // the session's chain becomes one CHECKPOINT (the older segments go STALE, sweep frees them)
        if (!s)
        {
            qml_control_cmd_t w = c;
            w.cmd_type = QML_CMD_PREWARM;
            qml_status_t r = ctl_slot_cmd(e, w);
            if (r != QML_OK)
                return r;
            const int k = resident_slot_index(e, id.hash);
            if (k < 0)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_STATE), "compact: session not resident after prewarm");
            s = &e->slots[QML_CAST(size_t, k)];
        }
        if (s->n_kv != s->rows.size() || s->repair)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_BUSY), "compact: KV of %s not complete", id.session_id);
        capture_slot(e, *s, QML_CAST(uint32_t, s - e->slots.data()), 1, true);
        return qml_persist_flush(e->per, s->owner);    // the first write error of the session, if any
    }
    case QML_CMD_PREWARM:
    {
        if (s)
            return QML_OK;
        bool resident = false;
        const int k = pick_slot(e, id.hash, &resident);
        if (k < 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_BUSY), "no idle slot for a prewarm");
        req_t * q = new (std::nothrow) req_t;
        if (!q)
            return QML_ERR_NO_MEMORY;
        q->id = id;
        q->internal = true;
        memset(&q->res, 0, sizeof q->res);
        slot_t & t = e->slots[QML_CAST(size_t, k)];
        qml_status_t r = restore_slot(e, t, q, false);
        if (r != QML_OK)
            slot_evict(e, t, t.owner != 0);
        else
            t.last_use_us = now_us();
        delete q;
        return r;
    }
    default:
        return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_UNSUPPORTED), "command %u is not a slot command", c.cmd_type);
    }
}

//------------------------------------------------------------
//Func : ctl_run_jobs
//runs the control commands waiting for the engine thread
//  in: e — engine
// out: none
//------------------------------------------------------------
void ctl_run_jobs(qml_engine * e)
{
    std::vector<ctl_job_t *> jobs;
    {
        std::lock_guard<std::mutex> g(e->mu);
        jobs.swap(e->ctl_jobs);
    }
    for (ctl_job_t * j : jobs)
    {
        const qml_status_t r = j->fn ? j->fn() : ctl_slot_cmd(e, j->cmd);
        if (j->detached)
        {
            delete j;
            continue;
        }
        std::lock_guard<std::mutex> g(e->mu);
        j->result = r;
        j->done = true;
    }
    if (!jobs.empty())
        e->ctl_cv.notify_all();
}

//------------------------------------------------------------
//Func : ctl_on_engine
//runs a slot command on the engine thread and waits for it (control thread)
//  in: e — engine; c — command; type — the slot command to run
// out: its result, QML_ERR_STATE when the engine stops first
//------------------------------------------------------------
qml_status_t ctl_on_engine(qml_engine * e, const qml_control_cmd_t & c, uint8_t type)
{
    ctl_job_t j;
    j.cmd = c;
    j.cmd.cmd_type = type;
    std::unique_lock<std::mutex> g(e->mu);
    e->ctl_jobs.push_back(&j);
    e->cv.notify_all();
    while (!j.done && !e->ctl_stop.load() && !e->stop)
        e->ctl_cv.wait_for(g, std::chrono::milliseconds(100));
    if (!j.done)
    {
        e->ctl_jobs.erase(std::remove(e->ctl_jobs.begin(), e->ctl_jobs.end(), &j), e->ctl_jobs.end());
        return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_STATE), "engine stopping");
    }
    return j.result;
}

//------------------------------------------------------------
//Func : run_on_engine
//runs fn on the engine thread (between batching rounds, like a slot command) and waits for it
//  in: e — engine; fn — work
// out: its result, QML_ERR_STATE when the engine stops first
//------------------------------------------------------------
qml_status_t run_on_engine(qml_engine * e, std::function<qml_status_t()> fn)
{
    ctl_job_t j;
    memset(&j.cmd, 0, sizeof j.cmd);
    j.fn = std::move(fn);
    std::unique_lock<std::mutex> g(e->mu);
    e->ctl_jobs.push_back(&j);
    e->cv.notify_all();
    while (!j.done && !e->ctl_stop.load() && !e->stop)
        e->ctl_cv.wait_for(g, std::chrono::milliseconds(100));
    if (!j.done)
    {
        e->ctl_jobs.erase(std::remove(e->ctl_jobs.begin(), e->ctl_jobs.end(), &j), e->ctl_jobs.end());
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_STATE), "engine stopping");
    }
    return j.result;
}

//------------------------------------------------------------
//Func : qsf_path
//QSF file of a session in the store's qsf/ directory (created)
//  in: e — engine; id — session (hash set)
// out: path
//------------------------------------------------------------
std::string qsf_path(const qml_engine * e, const qml_identity_t & id)
{
    std::string dir = e->p.store.sqlite.path;
    const size_t slash = dir.rfind('/');
    dir = (slash == std::string::npos ? std::string(".") : dir.substr(0, slash)) + "/qsf";
    mkdir(dir.c_str(), 0700);
    char name[32];
    snprintf(name, sizeof name, "/%016llx.qsf", QML_CAST(unsigned long long, id.hash));
    return dir + name;
}

//------------------------------------------------------------
//Func : ctl_run
//one claimed command (control thread); slot work goes to the engine thread
//  in: e — engine; c — command
// out: result
//------------------------------------------------------------
qml_status_t ctl_run(qml_engine * e, const qml_control_cmd_t & c)
{
    qml_identity_t target = c.target, dest = c.dest;
    target.hash = qml_identity_hash(&target);
    if (dest.tenant_id[0])
        dest.hash = qml_identity_hash(&dest);
    qml_tokenizer_info_t ti;
    qml_tokenizer_info(e->tok, &ti);
    qml_status_t r;
    switch (c.cmd_type)
    {
    case QML_CMD_SWEEP_BLOBS:
        e->store->ops->sweep(e->store);
        return QML_OK;
    case QML_CMD_PREWARM:
    case QML_CMD_COMPACT:
    case QML_CMD_PURGE_CACHE:
    case QML_CMD_BACKUP_NOW:
    case QML_CMD_DELETE:
        return ctl_on_engine(e, c, c.cmd_type);
    case QML_CMD_MIGRATE:
        // persist everything, then release: another process (or node) takes the session from the store
        r = ctl_on_engine(e, c, QML_CMD_BACKUP_NOW);
        return r == QML_OK ? ctl_on_engine(e, c, QML_CMD_PURGE_CACHE) : r;
    case QML_CMD_EXPORT_QSF:
        // snapshot: <store>/qsf/<owner>.qsf with the KV
        r = ctl_on_engine(e, c, QML_CMD_BACKUP_NOW);
        return r == QML_OK ? qml_qsf_write(e->store, &target, 1, e->model->fingerprint, ti.fingerprint, qsf_path(e, target).c_str()) : r;
    case QML_CMD_IMPORT_QSF:
        // the snapshot of target into dest (no dest: target's own identity)
        return qml_qsf_read(e->store, qsf_path(e, target).c_str(), dest.tenant_id[0] ? &dest : &target, e->model->fingerprint,
                            ti.fingerprint, e->n_vocab, nullptr);
    case QML_CMD_RESTORE:
    {
        // point-in-time: the session goes back to its snapshot
        const std::string path = qsf_path(e, target);
        if (access(path.c_str(), R_OK) != 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_NOT_FOUND), "no snapshot of %s", target.session_id);
        r = ctl_on_engine(e, c, QML_CMD_DELETE);
        if (r != QML_OK && !QML_IS(r, QML_E_NOT_FOUND))
            return r;
        return qml_qsf_read(e->store, path.c_str(), &target, e->model->fingerprint, ti.fingerprint, e->n_vocab, nullptr);
    }
    case QML_CMD_COPY_SESSION:
    {
        if (!dest.tenant_id[0])
            return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_INVALID_ARG), "copy_session needs a destination");
        r = ctl_on_engine(e, c, QML_CMD_BACKUP_NOW);
        const std::string tmp = qsf_path(e, target) + ".copy";
        if (r == QML_OK)
            r = qml_qsf_write(e->store, &target, 1, e->model->fingerprint, ti.fingerprint, tmp.c_str());
        if (r == QML_OK)
            r = qml_qsf_read(e->store, tmp.c_str(), &dest, e->model->fingerprint, ti.fingerprint, e->n_vocab, nullptr);
        unlink(tmp.c_str());
        return r;
    }
    default:
        return qml_error_set(QML_ERR_MAKE(QML_MOD_CONTROL, QML_E_UNSUPPORTED), "control command %u", c.cmd_type);
    }
}

//------------------------------------------------------------
//Func : ctl_main
//control thread: claims the commands for this node / process and runs them
//  in: e — engine
// out: none
//------------------------------------------------------------
void ctl_main(qml_engine * e)
{
    const int32_t pid = getpid();
    int64_t last_sweep = now_us(), last_usage = 0;
    while (!e->ctl_stop.load())
    {
        e->store->ops->wait_control(e->store, 200);
        // each tenant's stored sessions and READY segment bytes (qml_kv_bytes_l3) every 30 s
        if (e->store->ops->tenant_usage && now_us() - last_usage >= 30000000)
        {
            last_usage = now_us();
            for (uint32_t i = 0; qml_tm_tenant_t * t = qml_tm_tenant_at(e->tm, i); i++)
            {
                uint64_t ns = 0, nb = 0;
                if (e->store->ops->tenant_usage(e->store, t->tenant_id, &ns, &nb) != QML_OK)
                    continue;
                __atomic_store_n(&t->kv_bytes_l3, nb, __ATOMIC_RELAXED);
                __atomic_store_n(&t->store_bytes, nb, __ATOMIC_RELAXED);
                __atomic_store_n(&t->sessions_total, QML_CAST(uint32_t, ns), __ATOMIC_RELAXED);
            }
        }
        // the periodic sweep: segments a CHECKPOINT or a TAWT cut superseded, and the session files' free space
        // (without it they stay until a SWEEP_BLOBS command)
        if (e->p.sweep_ms && now_us() - last_sweep >= QML_CAST(int64_t, e->p.sweep_ms) * 1000)
        {
            const int64_t n = e->store->ops->sweep(e->store);
            last_sweep = now_us();
            if (n > 0)
                qml_log(QML_LOG_DEBUG, "engine", "sweep: %lld segments / payloads freed", QML_CAST(long long, n));
        }
        qml_control_cmd_t c;
        while (!e->ctl_stop.load() && e->store->ops->control_claim(e->store, pid, &c) == QML_OK)
            e->store->ops->control_finish(e->store, c.cmd_id, ctl_run(e, c));
    }
}

//------------------------------------------------------------
//Func : engine_main
//engine thread: start requests, step, finish, renew leases
//  in: e — engine
// out: none
//------------------------------------------------------------
void engine_main(qml_engine * e)
{
    e->t_main_us.store(now_us());
    std::vector<req_t *> running, deferred;
    if (e->be->kind == QML_BACKEND_CUDA)
        cudaSetDevice(e->be->device_index);
    for (;;)
    {
        std::vector<req_t *> starting;
        bool have_done = false, have_ready = false;
        bool stopping;
        {
            std::unique_lock<std::mutex> g(e->mu);
            for (;;)
            {
                have_done = e->n_done > 0;
                have_ready = e->n_ready > 0;
                const size_t n_start0 = starting.size();
                while (void * it = qml_sched_next(e->sched))
                    starting.push_back(QML_PTR_CAST(req_t *, it));
                if (starting.size() != n_start0)
                {
                    uint32_t nq = 0, na = 0;
                    qml_tm_engine_t * te = qml_tm_engine(e->tm);
                    qml_sched_counts(e->sched, &nq, &na);
                    __atomic_store_n(&te->queue_depth, nq, __ATOMIC_RELAXED);
                    __atomic_store_n(&te->slots_busy, na, __ATOMIC_RELAXED);
                    qml_sched_counts_background(e->sched, &nq, &na);
                    __atomic_store_n(&te->background_queued, nq, __ATOMIC_RELAXED);
                    __atomic_store_n(&te->background_active, na, __ATOMIC_RELAXED);
                }
                stopping = e->stop;
                bool runnable = !deferred.empty() || (!repair_waits(e, running) && repair_slot(e, running) >= 0) || (!stopping && answer_ahead_slot(e, running) >= 0);
                for (req_t * q : running)
                    if (q->pending.size() > q->n_fed && (!q->paused.load() || q->closing || q->cancel.load()))
                        runnable = true;
                if (!starting.empty() || have_done || have_ready || runnable || !e->ctl_jobs.empty() ||
                    (stopping && running.empty() && deferred.empty() && !e->n_commit && !e->n_prepare))
                    break;
                const int64_t tw = now_us();
                e->cv.wait_for(g, std::chrono::milliseconds(500));
                stat(e, ST_WAIT, now_us() - tw);
                g.unlock();
                renew_leases(e);
                tm_kv_refresh(e);
                g.lock();
            }
        }
        if (have_done)
            qml_topic_poll(e->t_done, 0);         // finish_end of committed turns: slots free for the next round
        if (have_ready)
        {
            qml_topic_poll(e->t_ready, 0);        // prepared requests (store part done off this thread)
            starting.insert(starting.end(), e->ready.begin(), e->ready.end());
            e->ready.clear();
        }
        ctl_run_jobs(e);                          // control commands on slots (after finished turns freed theirs)
        if (stopping)
            for (req_t * q : running)
                q->cancel.store(1);
        const int64_t t_st = now_us();
        starting.insert(starting.begin(), deferred.begin(), deferred.end());
        deferred.clear();
        for (req_t * q : starting)
        {
            // retrieval (RIG or reference data) and shared records run on the prepare workers
            const bool rig = (((e->emb && q->rig_allowed && !q->r.rig_off) || (e->kn && !q->knowledge.empty())) && !q->internal &&
                              q->raw.empty() && !q->user_text.empty()) ||
                             (e->shared && !q->shared_session_id.empty() && !q->internal);
            const int rs_slot = resident_slot_index(e, q->id.hash);
            if (rs_slot >= 0)
                q->seen_rows = QML_CAST(uint32_t, e->slots[QML_CAST(size_t, rs_slot)].rows.size());
            if (e->t_prepare && !e->p.sync_start && !q->prepared && !q->ephemeral && (rs_slot < 0 || rig || !q->images.empty()))
            {
                // not resident: lock + session row + token log on qml/turn/prepare; RIG selects there too
                // and a request's images are encoded there (resident sessions only for those); the GPU loop goes on
                q->pre_resident = rs_slot >= 0;
                if (rs_slot >= 0)
                {
                    const slot_t & s = e->slots[QML_CAST(size_t, rs_slot)];
                    int64_t copy = 0;
                    q->live_min_turn = live_after_cut(e, q, s.rows, &s, &copy);
                    if (e->p.rig_keep_blocks)
                        copy = q->live_min_turn;
                    // rows injected in the last turns are left out of the next block; older ones may come again
                    // (the model hardly uses a block several turns back). A copy this turn's TAWT cut archives
                    // is not in the context any more (live_after_cut): its row may come again
                    const int64_t now_turn = s.rows.empty() ? 0 : s.rows.back().turn_no;
                    q->skip_mem.clear();
                    for (size_t k = 0; k < s.injected.size(); k++)
                        if ((!e->p.rig_keep_blocks || k >= s.injected_turn.size() || now_turn < s.injected_turn[k] + k_rig_reinject_turns) &&
                            (k >= s.injected_turn.size() || !s.injected_turn[k] || s.injected_turn[k] >= copy))   // 0: the system turn
                            q->skip_mem.push_back(s.injected[k]);     // turn mode: every recalled turn still in the slot
                    q->skip_text.clear();
                    for (const auto & rc : s.recalled)
                        if (rc.first >= copy)
                            q->skip_text.push_back(rc.second);
                }
                {
                    std::lock_guard<std::mutex> g(e->mu);
                    e->n_prepare++;
                }
                qml_topic_publish(e->t_prepare, q->id.hash, &q, sizeof q, -1);
                continue;
            }
            const int rs = start(e, q);
            if (rs == 1)
            {
                running.push_back(q);
                if (stopping)
                    q->cancel.store(1);
            }
            else if (rs == 2)
                deferred.push_back(q);
        }
        if (!starting.empty())
            stat(e, ST_START, now_us() - t_st);
        answer_room_step(e, running);
        step(e, running);
        // repairs also run while stopping: an archived session's stored KV is STALE until its repaired KV is captured
        if (!repair_step(e, running) && !stopping && !archive_first_step(e, running))
            answer_ahead_step(e, running);
        if (stopping && running.empty() && deferred.empty() && repair_slot(e, running) < 0)
        {
            std::lock_guard<std::mutex> g(e->mu);
            if (!e->n_commit && !e->n_prepare && !qml_sched_next(e->sched))
                break;
        }
        renew_leases(e);
        tm_kv_refresh(e);
    }
}

//------------------------------------------------------------
//Func : template_close
//end-of-turn token and template suffix, from an assistant turn the tokenizer formats
//  in: e — engine (tok set)
// out: none (eog_close / close_suffix filled)
//------------------------------------------------------------
void template_close(qml_engine * e)
{
    std::vector<qml_token_rec_t> rows(256);
    int32_t n = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, "x", 1, 0, rows.data(), 256, nullptr);
    for (int32_t k = 0; k < n; k++)
        if (rows[QML_CAST(size_t, k)].flags & QML_TOK_EOG)
        {
            e->eog_close = rows[QML_CAST(size_t, k)].token_id;
            for (int32_t j = k + 1; j < n; j++)
                e->close_suffix.push_back(rows[QML_CAST(size_t, j)].token_id);
            if (qml_template_kind(e->tok) == QML_TMPL_HARMONY)
            {
                int32_t id = -1;
                if (qml_tokenize(e->tok, "<|return|>", 10, QML_SRC_ENGINE, 0, &id, 1) == 1 && id != e->eog_close)
                    e->eog_return = e->eog_swap = id;
            }
            if (qml_template_kind(e->tok) == QML_TMPL_LLAMA3)
            {
                const int32_t id = qml_token_find(e->tok, "<|eom_id|>");
                if (id >= 0 && id != e->eog_close)
                    e->eog_swap = id;
            }
            const int32_t cont = qml_template_tool_cont(e->tok);
            if (cont >= 0 && cont != e->eog_close && is_eog(e, cont))
                e->eog_cont = cont;
            return;
        }
    e->eog_close = e->model->vocab.eos_id;
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_params_default
//  in: p (out) — parameters; model_path — GGUF file; store_dir — LOCAL store directory
// out: none
//------------------------------------------------------------
void qml_engine_params_default(qml_engine_params_t * p, const char * model_path, const char * store_dir)
{
    memset(p, 0, sizeof *p);
    qml_store_params_default(&p->store, store_dir ? store_dir : ".");
    p->max_ctx = 0;                            // the model's trained length
    p->n_slots = 4;
    p->n_batch = 0;                            // by the device: 8192 with 80 GiB or more, else 512 (engine create)
    p->n_batch_prefill = 0;                    // by the device: 8192 with 80 GiB or more, else 2048 (engine create)
    p->capture_min_delta = 512;
    p->max_chain = 8;
    p->max_queued_tenant = 64;
    p->max_queued_session = 8;
    p->max_tm_sessions = 4096;
    p->n_predict_default = 0;                  // until the end of the turn or the context
    p->restore_window = UINT32_MAX;            // TAWT at the context and when the KV pool runs short
    p->kv_codec = QML_KV_CODEC_RAW;            // stored KV as computed (INT8_ABSMAX: storage option, about half the bytes)
    p->restore_cost = 1;
    p->restore_min_ms = 150;
    p->rig_scope = 1;                          // RIG per chat
    p->rig_live_fact = 1;                      // the fact asked about, still in the context, goes in front of the question
    p->date_line = 1;
    p->knowledge_query = 1;                    // a follow-up that selects nothing tries the session's last question too
    p->file_inline_tokens = 4096;              // a short attached document goes into its message (kept in the KV, not in RIG)
    p->batch_invariant = 1;                    // every sum in one fixed order (0: faster kernels, sums in any order)
    p->grammar_ms = 5000;                      // an attacking grammar costs 1 to 2 ms per character
    p->sweep_ms = 300000;                      // superseded segments and free file space back every 5 minutes
    p->tawt_repair_chunk = 64;
    p->tawt_repair_first = 1;                  // a cut turn answers from a repaired tail
    p->tawt_archive_first = 1;                 // a session about to cross the window is archived before its next turn
    p->kv_dtype_k = QML_DTYPE_F16;
    p->kv_dtype_v = QML_DTYPE_F16;
    p->backend = QML_BACKEND_CUDA;
    p->n_gpu = 1;
    snprintf(p->model_path, sizeof p->model_path, "%s", model_path ? model_path : "");
    snprintf(p->default_tenant, sizeof p->default_tenant, "default");
}

namespace
{

//------------------------------------------------------------
//Func : ring_bytes_of
//GPU memory of one slot's sliding-window ring (exec: per ring layer that writes its KV, K and V of swa_ring entries,
//F16): the executor allocates it for every slot when it is created
//  in: h — hparams (swa_ring set)
// out: bytes of one slot; 0 without a ring
//------------------------------------------------------------
uint64_t ring_bytes_of(const qml_hparams_t & h)
{
    if (!h.n_swa || !h.swa_pattern || !h.swa_ring)
        return 0;
    uint64_t per = 0;
    for (uint32_t l = 0; l < h.n_layer; l++)
        if ((l % h.swa_pattern) < h.swa_pattern - 1 && qml_hparams_layer_kv_src(&h, l) == l)
            per += 2ull * (h.head_dim_k_swa ? h.head_dim_k_swa : h.head_dim_k) * (h.n_head_kv_swa ? h.n_head_kv_swa : h.n_head_kv) * 2;
    return per * h.swa_ring;
}

//------------------------------------------------------------
//Func : ring_fit
//raises swa_ring to the next multiple of 256 entries that fills whole chunks of the ring pool (exec create takes a slot as
//swa_ring entries): an entry of Gemma 3 4B has 118,784 bytes and a chunk 512 entries, so its ring of 9,472 entries was refused.
//The pool tells its own entry pitch and span: one without memory is made for each size. A size that fits stays as it is
//  in/out: h — hparams
//  in: device — CUDA device of the ring
// out: none
//------------------------------------------------------------
void ring_fit(qml_hparams_t * h, int device)
{
    const uint64_t bytes = ring_bytes_of(*h);
    if (!bytes)
        return;
    qml_qkvf_geometry_t g;
    memset(&g, 0, sizeof g);
    g.bytes_per_token = bytes / h->swa_ring;
    for (uint32_t r = (h->swa_ring + 255) / 256 * 256, t = 0; t < 64; t++, r += 256)
    {
        qml_kv_pool_params_t pp;
        memset(&pp, 0, sizeof pp);
        pp.n_slots = 1, pp.max_tokens = r, pp.budget_bytes = 0, pp.device = QML_CAST(int32_t, device), pp.chunk_mode = QML_KV_CHUNK_TOKEN_ALIGNED;
        qml_kv_pool_t * probe = nullptr;
        qml_kv_pool_stats_t s{};
        if (qml_kv_pool_create(&g, &pp, &probe) != QML_OK)
            return;                                             // exec create names the reason
        qml_kv_pool_stats(probe, &s);
        qml_kv_pool_destroy(probe);
        if (s.token_stride && s.span_bytes == QML_CAST(uint64_t, r) * s.token_stride)
        {
            h->swa_ring = r;
            return;
        }
    }
}

//------------------------------------------------------------
//Func : expert_role
//  in: r — a tensor role
// out: true for the expert tensors of a MoE layer (gate, up, down, gate | up), the ones --expert-host keeps in host memory
//------------------------------------------------------------
bool expert_role(int r)
{
    return r == QML_ROLE_FFN_GATE_EXPS || r == QML_ROLE_FFN_UP_EXPS || r == QML_ROLE_FFN_DOWN_EXPS || r == QML_ROLE_FFN_GATE_UP_EXPS;
}

//------------------------------------------------------------
//Func : ple_bytes_of
//bytes of the tables of a per-layer embedding of kind ngram (QML_ROLE_PLE_TABLE): the part of the weights that
//qml_engine_params_t.ple_host keeps in host memory
//  in: m — model
// out: bytes (0: a model without such tables)
//------------------------------------------------------------
uint64_t ple_bytes_of(const qml_model_base_t * m)
{
    uint64_t b = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++)
        if (m->tensors[i].role == QML_ROLE_PLE_TABLE)
            b += m->tensors[i].n_bytes;
    return b;
}

//------------------------------------------------------------
//Func : expert_bytes_of
//bytes of the MoE layers' expert tensors (gate / up / down, gate | up): the part of the weights that
//qml_engine_params_t.expert_host keeps in host memory
//  in: m — model
// out: bytes (0: a model without experts)
//------------------------------------------------------------
uint64_t expert_bytes_of(const qml_model_base_t * m)
{
    uint64_t b = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++)
        if (expert_role(m->tensors[i].role))
            b += m->tensors[i].n_bytes;
    return b;
}

//------------------------------------------------------------
//Func : share_bytes_of
//qml_serve --gpus: an upper bound of the weight bytes one GPU holds when the layers are split over n_gpus (exec split_layers
//gives each GPU about the same bytes of its layers, cutting between layers): the layers' bytes / n_gpus, one layer more (the
//cut lands within a layer of the even share), and every model-level tensor (the token table on GPU 0, the output layer on
//the last: either may be the GPU). A cut lies within half a layer of the even share, so with two GPUs (one cut) a layer that
//is large by its n-gram table (Qwen4: 22 GB in one layer) counts by half
//  in: m — model; n_gpus; expert_host — the experts stay in host memory (not counted); ple_host — the n-gram tables too
// out: bytes
//------------------------------------------------------------
uint64_t share_bytes_of(const qml_model_base_t * m, uint32_t n_gpus, bool expert_host, bool ple_host)
{
    const uint32_t nl = m->hparams.n_layer;
    std::vector<uint64_t> lb(nl, 0);
    std::vector<uint64_t> tb(nl, 0);                      // of them the n-gram table's
    uint64_t model = 0, layers = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++)
    {
        const qml_tensor_desc_t & d = m->tensors[i];
        if ((expert_host && expert_role(d.role)) || (ple_host && d.role == QML_ROLE_PLE_TABLE))
            continue;
        const uint64_t b = (d.n_bytes + 255) / 256 * 256;
        if (d.layer >= 0 && QML_CAST(uint32_t, d.layer) < nl)
            lb[QML_CAST(size_t, d.layer)] += b, layers += b, tb[QML_CAST(size_t, d.layer)] += d.role == QML_ROLE_PLE_TABLE ? b : 0;
        else
            model += b;
    }
    uint64_t more = 0;
    for (uint32_t l = 0; l < nl; l++)
        more = std::max(more, n_gpus == 2 ? std::max(lb[l] - tb[l], (lb[l] + 1) / 2) : lb[l]);
    return layers / std::max<uint32_t>(n_gpus, 1) + more + model;
}

}   // namespace

//------------------------------------------------------------
//Func : qml_engine_create
//  in: p — parameters; out (out) — engine
// out: QML_OK or an error code
//------------------------------------------------------------
qml_status_t qml_engine_create(const qml_engine_params_t * p, qml_engine_t ** out)
{
    *out = nullptr;
    if (!p || !p->n_slots)
        return QML_ERR_INVALID_ARG;
    if (p->n_gpus > 1)
    {
        // --gpus: the layers split over CUDA devices 0 .. n_gpus - 1 (the executor refuses the models and options the split
        // does not take)
        int nd = 0;
        if (QML_CAST(qml_backend_kind_t, p->backend) != QML_BACKEND_CUDA || cudaGetDeviceCount(&nd) != cudaSuccess || nd < QML_CAST(int, p->n_gpus))
        {
            cudaGetLastError();
            return qml_error_set(QML_ERR_UNSUPPORTED, "--gpus %u: the CUDA backend and as many CUDA devices (%d seen)", p->n_gpus, nd);
        }
        // the int8 store codec encodes and decodes a token's whole row on one GPU (qml_kv_pool_dev_rows: refused with mirrors)
        if (p->kv_codec == QML_KV_CODEC_INT8_ABSMAX)
            return qml_error_set(QML_ERR_UNSUPPORTED, "--gpus %u: not with the INT8_ABSMAX KV store codec", p->n_gpus);
    }
    if (QML_CAST(qml_backend_kind_t, p->backend) == QML_BACKEND_CUDA)
    {
        // one GPU generation a build (QML_SM, src/device): every GPU the engine uses must be of it
        const uint32_t ng = std::max<uint32_t>(p->n_gpus, 1u);
        for (uint32_t g = 0; g < ng; g++)
            if (!qml_device_ops(QML_CAST(int, g)))
            {
                int major = 0, minor = 0;
                const cudaError_t ce = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, QML_CAST(int, g));
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, QML_CAST(int, g));
                cudaGetLastError();
                if (ce != cudaSuccess)                         // no GPU to ask (driver, container device rights)
                    return qml_error_set(QML_ERR_UNSUPPORTED, "GPU %u: %s", g, cudaGetErrorString(ce));
                return qml_error_set(QML_ERR_UNSUPPORTED, "GPU %u is sm_%d%d; this build is for QML_SM %s (configure again with -DQML_SM=%d%d)", g,
                                     major, minor, QML_SM_STR, major, minor);
            }
    }
    qml_engine * e = new (std::nothrow) qml_engine;
    if (!e)
        return QML_ERR_NO_MEMORY;
    e->p = *p;
    if (p->draft_lookup && !p->mtp_tokens)
        e->p.mtp_tokens = k_lookup_tokens;              // proposals of a step at most (step)
    memset(&e->tms_dummy, 0, sizeof e->tms_dummy);
    if (qml_bus_create(&e->bus) != QML_OK)
    {
        delete e;
        return QML_ERR_NO_MEMORY;
    }
    e->p.model.mtp = p->mtp_tokens && !(p->draft_model && *p->draft_model) ? 1 : 0;   // a drafter in its own file: not the model's MTP layer
    qml_status_t r = qml_model_open(p->model_path, &e->p.model, &e->model);
    if (r == QML_OK && p->chat_template_path && *p->chat_template_path)
        r = use_template(e->model, p->chat_template_path);
    if (r == QML_OK)
        r = qml_tokenizer_create(e->model, &e->tok);
    if (r == QML_OK)
    {
        qml_tokenizer_info_t vti;
        qml_tokenizer_info(e->tok, &vti);
        memcpy(e->vocab_fp, vti.fingerprint, sizeof e->vocab_fp);
        e->test_nan_at = qml_env_int(QML_ENV_TEST_LOGITS_NAN, 0);
    }
    if (r == QML_OK)
    {
        // the think markers of the model's reasoning rule (chat spec): how answers are split for memory and hashes
        const qml_chat_reasoning_t * rr = qml_chat_reasoning_of(qml_tokenizer_chat(e->tok), e->model->ops->chat_template ? e->model->ops->chat_template(e->model) : nullptr);
        if (rr && rr->style == "think")
        {
            e->r_open = rr->open;
            e->r_close = rr->close;
        }
    }
    if (r == QML_OK)
        r = qml_store_open(&p->store, &e->store);
    if (r == QML_OK && (p->kek_path[0] || p->kek_pkcs11_module[0]))
    {
        if (p->kek_pkcs11_module[0])
        {
            const qml_kek_pkcs11_t kc = { p->kek_pkcs11_module, p->kek_pkcs11_token, p->kek_pkcs11_pin_path, p->kek_pkcs11_key,
                                          p->kek_wrapped_path };
            r = qml_keyring_open_pkcs11(&kc, &e->kr);
        }
        else
            r = qml_keyring_open_file(p->kek_path, &e->kr);
        if (r == QML_OK)
            qml_store_set_keyring(e->store, e->kr);
        if (r == QML_OK)
        {
            // state anchor: rollback of the store found by comparing it with the last recorded states
            std::string ap = p->anchor_path;
            if (ap.empty())
            {
                const std::string db = p->store.sqlite.path;
                const size_t slash = db.rfind('/');
                ap = (slash == std::string::npos ? std::string(".") : db.substr(0, slash)) + "/state.anchor";
            }
            r = qml_store_set_anchor(e->store, ap.c_str());
        }
    }
    if (r == QML_OK)
    {
        // reference data next to the store's SQLite file (best effort: a failure leaves it off)
        std::string kp = p->store.sqlite.path;
        const size_t slash = kp.rfind('/');
        kp = (slash == std::string::npos ? std::string(".") : kp.substr(0, slash)) + "/knowledge.db";
        if (qml_kn_open(kp.c_str(), &e->kn) != QML_OK)
            e->kn = nullptr;
        qml_kn_params_default(&e->kn_p);
        // tool gateway: its capability-token key is kept next to the store, so call ids stay valid
        // across restarts (best effort: a failure leaves tool policies unenforceable, reported per request)
        const std::string tk = kp.substr(0, kp.size() - strlen("knowledge.db")) + "tool_cap.key";
        if (qml_tool_gate_create(tk.c_str(), 0, &e->tg) != QML_OK)
        {
            qml_log(QML_LOG_WARN, "engine", "tool gateway off: %s", qml_last_error_detail());
            e->tg = nullptr;
        }
        const std::string sd = kp.substr(0, kp.size() - strlen("/knowledge.db"));
        if (qml_attach_open(sd.c_str(), &e->att) != QML_OK)
        {
            qml_log(QML_LOG_WARN, "engine", "attachments off: %s", qml_last_error_detail());
            e->att = nullptr;
        }
        else
            // files of tenants whose policy encrypts at rest: under the session keyring
            qml_attach_set_crypto(e->att, e->kr, [](void * user, const char * tenant) -> int {
                qml_engine * en = QML_PTR_CAST(qml_engine *, user);
                qml_tenant_policy_t pol;
                return en->store->ops->tenant_get(en->store, tenant, &pol) == QML_OK && pol.encrypt_at_rest ? 1 : 0;
            }, e);
        if (qml_ss_open(sd.c_str(), &e->shared) != QML_OK)
        {
            qml_log(QML_LOG_WARN, "engine", "shared sessions off: %s", qml_last_error_detail());
            e->shared = nullptr;
        }
        else
            qml_ss_set_resolver(e->shared, ss_resolve, e);
    }
    if (r == QML_OK)
        r = qml_backend_create(QML_CAST(qml_backend_kind_t, p->backend), 0, &e->be);
    if (r == QML_OK && p->n_gpus > 1)
    {
        // --gpus: each GPU's context, and peer access between every two GPUs where they allow it (the hidden rows handed on at a
        // boundary, the expert cache of no GPU read by another); without it the hand-over goes through the host (slower)
        for (uint32_t a = 0; a < p->n_gpus && r == QML_OK; a++)
        {
            if (cudaSetDevice(QML_CAST(int, a)) != cudaSuccess || cudaFree(nullptr) != cudaSuccess)
            {
                r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_IO), "--gpus: CUDA device %u: %s", a, cudaGetErrorString(cudaGetLastError()));
                break;
            }
            for (uint32_t b = 0; b < p->n_gpus; b++)
            {
                int can = 0;
                if (b == a)
                    continue;
                if (cudaDeviceCanAccessPeer(&can, QML_CAST(int, a), QML_CAST(int, b)) == cudaSuccess && can)
                    cudaDeviceEnablePeerAccess(QML_CAST(int, b), 0);
                else
                    qml_log(QML_LOG_WARN, "engine", "--gpus: GPU %u has no peer access to GPU %u: the hidden rows go through the host", a, b);
                cudaGetLastError();                         // already enabled (an earlier engine) is no failure
            }
        }
        cudaSetDevice(0);
        if (r == QML_OK)
            qml_log(QML_LOG_INFO, "engine", "--gpus %u: the layers split over CUDA devices 0 .. %u", p->n_gpus, p->n_gpus - 1);
    }
    if (r == QML_OK && p->embed_model[0])
    {
        // before the KV budget: the encoder's weights come out of the same device memory
        if (qml_backend_create(QML_CAST(qml_backend_kind_t, p->backend), 0, &e->emb_be) != QML_OK ||
            qml_embedder_create(p->embed_model, e->emb_be, &e->emb) != QML_OK)
        {
            qml_log(QML_LOG_WARN, "engine", "RIG off: embedding model %s: %s", p->embed_model, qml_last_error_detail());
            e->emb = nullptr;
        }
        else
        {
            // the first graph of the encoder sets up its device memory (about 160 ms): not on a request
            std::vector<float> warm(qml_embedder_dim(e->emb));
            qml_embed_text(e->emb, "warm up", 7, warm.data());
            // concurrent questions (prepare workers) share packed forwards: 12 at once 43 -> 13 ms
            // each on the 4090
            qml_embedder_set_batch(e->emb, 1000, 16);
            // questions no reference collection covers: each collection's relevance threshold is measured with them
            // (qml_kn_params_t probes)
            std::vector<const char *> probes;                     // src/model/text "relevance.probes"
            for (size_t k = 0; k < qml_text_list_n("relevance.probes"); k++)
                probes.push_back(qml_text_list_at("relevance.probes", k));
            const uint32_t D = qml_embedder_dim(e->emb);
            e->kn_probes.assign(QML_CAST(size_t, D) * probes.size(), 0.0f);
            uint32_t np = 0;
            for (const char * t : probes)
                if (qml_embed_text(e->emb, t, strlen(t), e->kn_probes.data() + QML_CAST(size_t, np) * D) == QML_OK)
                    np++;
            e->kn_probes.resize(QML_CAST(size_t, np) * D);
            e->kn_p.probes   = np >= 4 ? e->kn_probes.data() : nullptr;
            e->kn_p.n_probes = np >= 4 ? np : 0;
            // collection names are embedded by the knowledge module through this (questions about a collection as a whole)
            e->kn_p.embed = [](void * ctx, const char * text, float * dst_out, uint32_t dim) -> int {
                qml_embedder_t * em = QML_PTR_CAST(qml_embedder_t *, ctx);
                return dim == qml_embedder_dim(em) && qml_embed_text(em, text, strlen(text), dst_out) == QML_OK ? 0 : -1;
            };
            e->kn_p.embed_ctx = e->emb;
        }
        qml_rig_params_default(&e->rig);
        if (e->emb)
            e->rig_cache = qml_rig_cache_create(QML_CAST(uint64_t, p->rig_cache_mb) << 20);
        e->rig.top_k = p->rig_top_k ? p->rig_top_k : 3;
        e->rig_trigger = p->rig_trigger ? p->rig_trigger : "";
        e->p.rig_trigger = nullptr;                                     // the copy above is the one used
        e->rig.tz_offset_min = p->tz_offset_min;
        e->rig.session_only = p->rig_scope == 1;
        e->rig.no_filter = p->rig_no_filter ? 1 : 0;
        e->rig.keep_same_text = p->rig_keep_same_text ? 1 : 0;
        e->rig.lexical_only = p->rig_lexical ? 1 : 0;
        // segments (qml_serve --rig-segments on): turn mode only, at most 64 rows of a segment (the budget cuts them)
        e->rig.segments = p->rig_segments && !p->rig_keep_blocks ? 64 : 0;
        // entity lookup (qml_serve --rig-entities on): turn mode only, the newest 4 rows with the question's entities, as
        // the qml-router entity index
        e->rig.entities = p->rig_entities && !p->rig_keep_blocks ? 4 : 0;
        // the fact asked about in the context (qml_serve --rig-live-fact on): turn mode only
        e->rig.live_fact = p->rig_live_fact && !p->rig_keep_blocks ? 1 : 0;
        if (p->rig_decide_dir && *p->rig_decide_dir)
        {
            if (qml_decide_open(p->rig_decide_dir, 8192, &e->decide) == QML_OK)
                qml_log(QML_LOG_INFO, "engine", "RIG decision selection on: %s (top %u, min %.2f)", p->rig_decide_dir,
                        p->rig_decide_k ? std::min<uint32_t>(p->rig_decide_k, 10) : 10, QML_CAST(double, p->rig_decide_min > 0.f ? p->rig_decide_min : 0.5f));
            else
                qml_log(QML_LOG_ERROR, "engine", "RIG decision selection off: %s did not open (%s)", p->rig_decide_dir, qml_last_error_detail());
        }
        e->rig.probes = p->rig_no_filter ? nullptr : e->kn_p.probes; // conversation memory: the same unrelated questions
        e->rig.n_probes = p->rig_no_filter ? 0 : e->kn_p.n_probes;
    }
    if (r == QML_OK && (p->kv_dtype_k == QML_DTYPE_I8 || p->kv_dtype_v == QML_DTYPE_I8) && p->kv_codec == QML_KV_CODEC_INT8_ABSMAX)
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "KV dtype int8 with the INT8_ABSMAX store codec (the rows are stored as the pool holds them: RAW)");
    if (r == QML_OK)
        r = qml_kv_config_make(e->model, QML_CAST(qml_dtype_t, p->kv_dtype_k), QML_CAST(qml_dtype_t, p->kv_dtype_v),
                               p->kv_codec == QML_KV_CODEC_INT8_ABSMAX ? QML_KV_CODEC_INT8_ABSMAX : QML_KV_CODEC_RAW, &e->run);
    if (r != QML_OK)
    {
        qml_engine_destroy(e);
        return r;
    }
    qml_device_info_t di;
    const bool big = e->be->kind == QML_BACKEND_CUDA && e->be->ops && e->be->ops->device_info && e->be->ops->device_info(e->be, &di) == QML_OK &&
                     di.mem_total >= (80ull << 30);
    if (!e->p.n_batch)
    {
        // passes while sessions decode by the device: large GPUs take 8192 tokens (as their prefill-only passes: the pass
        // buffers and a sliding-window ring are sized by the larger of the two already), so prompts that arrive together go in
        // one pass beside the decode rows. With 512 each ~480-token prompt took a pass of its own between decode steps (H200
        // Qwen3-30B-A3B BF16, 32 / 64 concurrent ~480-token prompts, 256-token answers: 2,704 / 3,610 -> 3,854 / 5,608 tok/s,
        // vLLM 0.35 3,288 / 5,233; first token at 64 0.735 -> 0.236 s); smaller ones keep 512.
        // A prefill-only pass size the caller set bounds it (at least 512): a sliding-window ring is sized by the larger of the two,
        // and a smaller one was set for that (the Gemma 4 service's --prefill-batch 1280)
        e->p.n_batch = !big ? 512u : e->p.n_batch_prefill ? std::max<uint32_t>(512u, e->p.n_batch_prefill) : 8192u;
        qml_log(QML_LOG_INFO, "engine", "passes while sessions decode up to %u tokens (%s)", e->p.n_batch, big ? "GPU of 80 GiB or more" : "default");
    }
    if (!e->p.n_batch_prefill)
    {
        // prefill-only passes by the device: large GPUs take passes of 8192 (32K TTFT on B200: Qwen3-30B-A3B 1.33 -> 0.92 s,
        // Llama-3.1-8B 0.93 -> 0.82 s against 2048); smaller ones keep 2048 (the work buffers of a pass grow with it)
        // --expert-host: a pass reads every expert the cache lacks over PCIe once, so longer passes read less (RTX 4090 Qwen3.5-35B-A3B
        // Q8_0, a 4,210-token prompt: 2048 6.79 s, 4096 5.09 s until the reply; decode 11.24 -> 11.65 ms/token, the cache smaller)
        e->p.n_batch_prefill = big ? 8192 : p->expert_host ? 4096 : 2048;
        qml_log(QML_LOG_INFO, "engine", "prefill-only passes up to %u tokens (%s)", e->p.n_batch_prefill,
                big ? "GPU of 80 GiB or more" : p->expert_host ? "--expert-host" : "default");
    }
    // a sliding-window ring (gpt-oss, Gemma) holds the window and a whole pass: rows for passes of n_batch_prefill (32K TTFT
    // gpt-oss-20b on B200: 3.0 -> 2.2 s against passes of 512), plus 256 for the window start taken down to a multiple of
    // 256 (exec ring_prepare). The stored state is the window alone, so the ring size changes nothing stored.
    // QML_SWA_RING_MARGIN (diagnosis) keeps its own size
    qml_hparams_t & hp = e->model->hparams;
    if (hp.swa_ring && !qml_env_get(QML_ENV_SWA_RING_MARGIN) && std::max(e->p.n_batch, e->p.n_batch_prefill) > 512)
        hp.swa_ring = (hp.n_swa + std::max(e->p.n_batch, e->p.n_batch_prefill) + 256 + 255) / 256 * 256;
    const bool one_gpu = e->be->kind == QML_BACKEND_CUDA && p->n_gpus <= 1;   // --gpus: exec fits each GPU's entry width instead
    if (one_gpu)
        ring_fit(&hp, QML_CAST(int, e->be->device_index));
    e->n_vocab = e->model->hparams.n_vocab;
    // 0 = the model's trained length (32768 when the model does not say)
    const uint32_t trained = e->model->hparams.n_ctx_train;
    e->max_ctx = p->max_ctx ? std::min<uint32_t>(p->max_ctx, trained ? trained : p->max_ctx) : (trained ? trained : 32768);
    e->node_id = p->node_id ? p->node_id : p->store.node_id;
    uint64_t budget = p->kv_budget_bytes;
    uint64_t ring_budget = 0;                                      // exec ring_bytes: 0 = every slot's whole ring
    double gib_free = -1.0, gib_pass = 0.0, gib_ring = 0.0;       // what the budget came from, for the message below
    uint64_t budget_low = 0;                                      // the budget with a quarter of the reserve (a pool without a chunk)
    if (!budget)
    {
        // free device memory (CPU backend: available host memory), less the weights and a reserve
        qml_device_info_t di;
        uint64_t fr = e->be->ops->device_info(e->be, &di) == QML_OK ? di.mem_free : 0;
        // weights, a reserve for the buffers the runner makes with them, and its buffers of the longest prefill pass
        // (--expert-host: the runner takes the pass buffers before the expert cache and the cache takes what is left, so the
        // pool does not leave room for them: with it the pool of a large --prefill-batch held less than one context. Qwen3-30B-A3B
        // on 8 GB, ctx 8192, passes of 8,192 rows: 7 chunks = 4,480 tokens, and a 5,455-token request ended "kv pool
        // exhausted")
        const uint64_t pass = e->be->kind == QML_BACKEND_CUDA && !p->expert_host ? qml_exec_pass_bytes(e->model, qml_exec_pass_rows(e->model, p->n_gpus, std::max(e->p.n_batch, e->p.n_batch_prefill)), false) : 0;
        // the sliding-window ring of every slot: the executor takes it after the pool (exec create), so the pool must
        // leave it (Gemma 4, 16 slots, ring 2,560: 32 GiB the pool did not know of; the first long pass then found no
        // memory for its buffers)
        uint64_t ring = ring_bytes_of(e->model->hparams) * p->n_slots;
        // converted weights the runner keeps (weight_cache_mb): made on the first passes, after the pool
        const uint64_t wcache = e->be->kind == QML_BACKEND_CUDA ? QML_CAST(uint64_t, p->weight_cache_mb) << 20 : 0;
        // the weights on the device: the n-gram tables of --ple-host stay in host memory
        // (--expert-host hybrid: the tables are in host memory, pinned or read from the file)
        const uint64_t wdev = e->model->n_bytes - (p->ple_host || p->expert_host == 3 ? ple_bytes_of(e->model) : 0) - (p->expert_host ? expert_bytes_of(e->model) : 0);
        if (p->n_gpus > 1 && e->be->kind == QML_BACKEND_CUDA)
        {
            // --gpus: each GPU holds its share of the weights (share_bytes_of, an upper bound) and the same pass buffers, ring and
            // KV budget (the pool's and the ring pool's mirrors take the same memory on every GPU): the budget comes from the GPU
            // with the least memory past its share, taken as device 0 with that much free past all the weights (the formula below)
            const uint64_t share = share_bytes_of(e->model, p->n_gpus, p->expert_host != 0, p->ple_host || p->expert_host == 3);
            uint64_t least = UINT64_MAX;
            for (uint32_t g = 0; g < p->n_gpus; g++)
            {
                size_t f = 0, t = 0;
                if (g && (cudaSetDevice(QML_CAST(int, g)) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess))
                    cudaGetLastError(), f = 0;
                const uint64_t fg = g ? QML_CAST(uint64_t, f) : fr;
                least = std::min<uint64_t>(least, fg > share ? fg - share : 0);
            }
            cudaSetDevice(0);
            qml_log(QML_LOG_INFO, "engine", "--gpus %u: at most %.2f GiB of weights a GPU, %.2f GiB free past it on the GPU with the least",
                    p->n_gpus, QML_CAST(double, share) / 1073741824.0, QML_CAST(double, least) / 1073741824.0);
            fr = least + wdev;
        }
        // the ring's memory is mapped as a slot's positions reach it (exec ring_back). When every slot's whole ring would take
        // more than its share of the memory left (the share of the ring rows in the bytes of one token, so the ring and the KV
        // pool hold as many tokens), the ring and the pool split that memory by that share and the ring is the model-open
        // size (window + 512): a sequence's pass then holds up to 512 of its tokens, a pass several sequences (Gemma 4 31B on
        // H200, 64 slots and passes of 8,192: 462.5 GiB of rings before, which no GPU holds)
        const uint64_t base_need = wdev + (1ull << 30) + pass + wcache;
        qml_hparams_t & rh = e->model->hparams;
        if (ring && fr > base_need)
        {
            const double per_r = QML_CAST(double, ring_bytes_of(rh)) / rh.swa_ring, per_kv = QML_CAST(double, e->run.geom.bytes_per_token);
            const uint64_t share = QML_CAST(uint64_t, QML_CAST(double, fr - base_need) * per_r / (per_r + per_kv));
            if (ring > share)
            {
                const uint32_t r0 = (rh.n_swa + 512 + 255) / 256 * 256;
                rh.swa_ring = std::min(rh.swa_ring, r0);
                if (one_gpu)
                    ring_fit(&rh, QML_CAST(int, e->be->device_index));
                ring = std::min(ring_bytes_of(rh) * p->n_slots, share);
                ring_budget = ring;
                qml_log(QML_LOG_INFO, "engine", "sliding-window ring: %u entries a slot, %.2f GiB for the rings of all slots (mapped as "
                        "positions reach them)", rh.swa_ring, QML_CAST(double, ring) / 1073741824.0);
            }
        }
        const uint64_t need = base_need + ring;
        if (wcache)
            qml_log(QML_LOG_INFO, "engine", "KV budget: %.2f GiB left out for the weight cache (--weight-cache-mb)", QML_CAST(double, wcache) / 1073741824.0);
        budget = fr > need ? QML_CAST(uint64_t, QML_CAST(double, fr - need) * 0.85) : 0;
        qml_log(QML_LOG_INFO, "engine", "KV budget: %.2f GiB free, %.2f GiB weights, %.2f GiB prefill pass buffers, %.2f GiB sliding-window ring",
                QML_CAST(double, fr) / 1073741824.0, QML_CAST(double, wdev) / 1073741824.0, QML_CAST(double, pass) / 1073741824.0, QML_CAST(double, ring) / 1073741824.0);
        const uint64_t need_low = need - (768ull << 20), slots_kv = QML_CAST(uint64_t, p->n_slots) * (e->max_ctx + 256) * e->run.geom.bytes_per_token;
        budget_low = fr > need_low ? std::min<uint64_t>(QML_CAST(uint64_t, QML_CAST(double, fr - need_low) * 0.85), slots_kv + (128ull << 20)) : 0;
        budget = std::min<uint64_t>(budget, slots_kv);
        gib_free = QML_CAST(double, fr) / 1073741824.0, gib_pass = QML_CAST(double, pass) / 1073741824.0, gib_ring = QML_CAST(double, ring) / 1073741824.0;
    }
    qml_kv_pool_params_t pp;
    memset(&pp, 0, sizeof pp);
    pp.max_tokens = e->max_ctx + 256;                             // FA reads up to the 256-token pad
    pp.n_slots = p->n_slots;
    pp.budget_bytes = budget;
    pp.device = e->be->kind == QML_BACKEND_CPU ? -1 : QML_CAST(int32_t, e->be->device_index);   // CPU: host memory
    // the DeepSeek-V4.1 executor (--expert-store) keeps its own KV: the pool only books the slots' rows, in host memory, so
    // the device is as free for its weights and expert slots as in the separate program (a device pool took 40 expert slots)
    if (p->expert_store && *p->expert_store)
        pp.device = -1;
    pp.chunk_mode = QML_KV_CHUNK_TOKEN_ALIGNED;
    pp.chunk_min_mib = 56;
    // pp.block_chunks stays 0: 256-row chunks made a 20K-turn import 19.4 s instead of about 16 s (B200, twice); shared
    // prefixes map whole 56 MiB chunks and copy the rest
    r = qml_kv_pool_create(&e->run.geom, &pp, &e->pool);
    if (r == QML_OK)
    {
        // a pool without a chunk holds no request: every request would end with "kv pool exhausted" (seen with
        // 17 GiB free beside another engine), so the start says what is missing
        qml_kv_pool_stats_t ps;
        qml_kv_pool_stats(e->pool, &ps);
        if (!ps.chunks_total && budget_low > budget)
        {
            // weights that nearly fill the device (RTX 3080, a 30B model in 2 bits): the pool from three quarters of the reserve
            qml_kv_pool_destroy(e->pool), e->pool = nullptr;
            pp.budget_bytes = budget_low;
            if ((r = qml_kv_pool_create(&e->run.geom, &pp, &e->pool)) == QML_OK)
            {
                qml_kv_pool_stats(e->pool, &ps);
                if (ps.chunks_total)
                    qml_log(QML_LOG_WARN, "engine", "little device memory is left past the weights: 256 MiB kept free instead of 1 GiB");
            }
        }
        if (r != QML_OK)
            ;
        else if (!ps.chunks_total && gib_free >= 0.0)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_NO_MEMORY), "no device memory is left for the KV pool: %.2f GiB free, %.2f GiB "
                              "weights, %.2f GiB prefill pass buffers, %.2f GiB sliding-window ring, 1 GiB reserve (free device memory, or "
                              "fewer slots / a smaller batch)", gib_free, QML_CAST(double, e->model->n_bytes) / 1073741824.0, gib_pass, gib_ring);
        else if (!ps.chunks_total)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_NO_MEMORY), "the KV budget of %llu bytes holds no chunk of the KV pool",
                              QML_CAST(unsigned long long, budget));
        // a pool that holds less than one context: a request of that length ends "kv pool exhausted" (the start says so)
        else if (QML_CAST(uint64_t, ps.chunks_total) * ps.chunk_bytes / e->run.geom.bytes_per_token < e->max_ctx)
            qml_log(QML_LOG_WARN, "engine", "the KV pool holds %llu tokens, less than one context of %u: a longer request will end with "
                    "\"kv pool exhausted\" (free device memory, or a smaller --ctx / --batch / --prefill-batch)",
                    QML_CAST(unsigned long long, QML_CAST(uint64_t, ps.chunks_total) * ps.chunk_bytes / e->run.geom.bytes_per_token), e->max_ctx);
    }
    if (r == QML_OK && p->mtp_tokens && !e->model->hparams.mtp_layers && !(p->expert_store && *p->expert_store) && !(p->draft_model && *p->draft_model))   // DeepSeek-V4.1: its executor checks
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "--mtp-tokens %u: the model has no MTP layer", p->mtp_tokens);
    if (r == QML_OK)
    {
        // block_char_china: the tokens holding a Han ideograph, out of the draw of a request that asks (host and GPU draws)
        e->han_ids = han_ids_of(e, &e->n_kana, &e->n_simp);
        qml_log(QML_LOG_INFO, "engine", "block_char_china: %zu tokens hold a Han ideograph or kana (%u kana, %u simplified-only)", e->han_ids.size(), e->n_kana,
                e->n_simp);
        // block_char_other: the tokens holding a letter of another script; the GPU draw's ban_ids are han_ids then these
        e->other_ids = other_ids_of(e);
        qml_log(QML_LOG_INFO, "engine", "block_char_other: %zu tokens hold a letter of another script (Cyrillic, Arabic, Hebrew, the Indic scripts, Thai, ...)",
                e->other_ids.size());
        // --expert-host: the device memory the runner leaves free beside the expert cache, for what it takes on the first long
        // passes: the buffers of the longest prefill pass (with the cache the expert block takes passes from 33 rows;
        // qml_exec_pass_bytes counts it from 4,096), the weight cache and 1 GiB (cuDNN plans, attention partials, graphs). The cache
        // takes the rest, measured after the runner's own buffers and the sessions' states
        uint64_t xkeep = 0, xlend = 0;
        if (p->expert_host && e->be->kind == QML_BACKEND_CUDA)
        {
            const uint32_t rows = std::max(e->p.n_batch, e->p.n_batch_prefill);
            // and the block's stage of one expert tensor (the uncached experts' rows of a matrix kind copied to the device)
            uint64_t stage = 0;
            for (uint32_t i = 0; i < e->model->n_tensors; i++)
                if (expert_role(e->model->tensors[i].role))
                    stage = std::max<uint64_t>(stage, e->model->tensors[i].n_bytes);
            // (the last term: 1 GiB, the attention partials of long passes (at most 640 MiB) and 640 MiB more: on RTX 4090
            // Qwen3.5-35B-A3B Q8_0 the memory past the pass buffers grew by 2.08 GiB over passes of 75 to 4,035 rows; with
            // 1 GiB a pass of 2,567 rows after ones of 1,235 and 2,423 ran out of memory. Less 640 MiB since the
            // dense matmul plans share one workspace: the growth after the cache 2.35 -> 1.69 GiB over the same passes, with
            // its delta net workspace 480 MiB, attention partials 480 MiB, grouped expert workspace 291 MiB, KV storage
            // buffers 160 MiB)
            // The runner allocates the pass buffers of `rows` rows and the block's stage first (qml_exec_create's
            // expert_keep_rows), so only what grows past them is kept: an estimate of those buffers (qml_exec_pass_bytes) that falls
            // short squeezed the rest (Qwen4-35B-A3B GGUF: its multi-stream and n-gram buffers held 0.88 GiB more than
            // estimated, and a pass of 1,201 rows ran out of memory). The pass workspaces (attention partials, delta
            // net, grouped experts) are grown first too (pf_ws_grow): 1 GiB is for the rest (dense matmul plans and rows, KV
            // storage buffers, router plans): Qwen4-35B-A3B Q8_0 grew by 565 MiB over passes of 75 to 4,035 rows after the cache
            (void)stage;
            xkeep = (QML_CAST(uint64_t, p->weight_cache_mb) << 20) + (QML_CAST(uint64_t, 1024) << 20);
            // the drafter is opened after the runner too: its weights as its file holds them, the layer inputs of a pass and 64 MiB
            // of context rows and buffers (without it a pass of 87 rows ran out of memory on an RTX 3080)
            struct stat ds;
            if (p->draft_model && *p->draft_model && stat(p->draft_model, &ds) == 0)
                xkeep += QML_CAST(uint64_t, ds.st_size) + QML_CAST(uint64_t, rows) * 8 * e->model->hparams.n_embd * 4 + (QML_CAST(uint64_t, 64) << 20);
            // the vision encoder is made after the runner (its weights, as the file holds them, and its plans and image rows):
            // without room left for it the open failed after the cache took the memory (Qwen4-35B-A3B Q8_0 with its mmproj,
            // RTX 4090). That room is the cache's too: its last slots of so many bytes are lent to the encoder
            // while it encodes (vis_hold) and the encoder is on the device only then
            struct stat vs;
            if (p->vision_path && *p->vision_path && stat(p->vision_path, &vs) == 0)
                xlend = QML_CAST(uint64_t, vs.st_size) + (QML_CAST(uint64_t, 768) << 20);
            qml_log(QML_LOG_INFO, "engine", "--expert-host: %.2f GiB kept free past the buffers of prefill passes of %u rows; the expert cache takes the rest",
                    QML_CAST(double, xkeep) / 1073741824.0, rows);
        }
        std::vector<int32_t> ban = e->han_ids;
        ban.insert(ban.end(), e->other_ids.begin(), e->other_ids.end());
        r = qml_exec_create(e->model, e->be, e->pool, &e->x, p->batch_invariant, p->graph_cache, p->weight_cache_mb, p->kv_dtype_k, e->p.mtp_tokens,
                            ban.empty() ? nullptr : ban.data(), QML_CAST(uint32_t, ban.size()), p->ple_host, p->expert_host, xkeep,
                            xkeep ? std::max(e->p.n_batch, e->p.n_batch_prefill) : 0u, xlend, e->n_kana, ring_budget, e->n_simp,
                            QML_CAST(uint32_t, e->other_ids.size()), p->expert_store && *p->expert_store ? p->expert_store_cpu : p->expert_cpu,
                            p->expert_store, p->engram_path, p->n_gpus,
                            p->expert_peer, p->draft_lookup ? k_lookup_tokens : 0u);
    }
    if (r == QML_OK && p->draft_lookup && (p->mtp_tokens > 1 || (p->draft_model && *p->draft_model) || !p->batch_invariant || p->n_gpus > 1 ||
                                           (p->expert_store && *p->expert_store)))
        r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "--draft-lookup: one GPU, "
                          "--batch-invariant on, --mtp-tokens 0 or 1, no --draft-model or --expert-store");
    if (r == QML_OK && p->draft_model && *p->draft_model)
        r = qml_exec_set_draft(e->x, p->draft_model, p->mtp_tokens, std::max(e->p.n_batch, e->p.n_batch_prefill));
    if (r == QML_OK && p->image_gen)
        r = qml_gen_create(p->model_path, QML_CAST(int, e->be->device_index), &e->gen);   // its reason in the error detail
    if (r == QML_OK && p->vision_path && *p->vision_path)
    {
        // the vision file: an interleaved M-RoPE model with a vision file of any image size (Qwen3.5 / Qwen3-VL: image rows at
        // h / w positions) or a model with a fixed-size one (Gemma 3: a position per row, the image's rows attending each other
        // both ways), its width and the template's image tokens
        const qml_hparams_t & h = e->model->hparams;
        qml_vision_info_t vi;
        int32_t t[3] = { -1, -1, -1 };
        e->img_mrope = h.rope_sections[0] || h.rope_sections[1] || h.rope_sections[2];
        const char * k_qwen[3] = { "<|vision_start|>", "<|image_pad|>", "<|vision_end|>" };
        const char * k_gemma[3] = { "<start_of_image>", "<image_soft_token>", "<end_of_image>" };
        const char * k_gemma4[3] = { "<|image>", "<|image|>", "<image|>" };   // llama.cpp mtmd: <|image> ... <image|>
        const char * k_pixtral[3] = { "", "[IMG]", "[IMG_END]" };           // llama.cpp mtmd: rows (with [IMG_BREAK] rows), [IMG_END]
        const char * k_internvl[3] = { "<img>", "<IMG_CONTEXT>", "</img>" };   // llama.cpp mtmd: <img> tiles' rows, the whole image's </img>
        const char * k_none[3] = { "", "", "" };                            // LLaVA-1.5: the rows alone
        int32_t probe = -1;
        const bool g4 = !e->img_mrope && qml_tokenize(e->tok, k_gemma4[0], strlen(k_gemma4[0]), QML_SRC_ENGINE, 0, &probe, 1) == 1 &&
                        qml_token_attr(e->tok, probe) == QML_TOKATTR_CONTROL;
        memset(&vi, 0, sizeof vi);
        // the expert cache lends its part for the encoder's first load (its sizes; the device memory freed below)
        e->vis_lend = e->x && qml_exec_expert_lend(e->x, 1) == QML_OK;
        if ((r = qml_vision_create(p->vision_path, e->be, &e->vision)) == QML_OK)
            qml_vision_get_info(e->vision, &vi);
        if (e->vis_lend)
        {
            if (e->vision)
                qml_vision_unload(e->vision);
            const qml_status_t rb = qml_exec_expert_lend(e->x, 0);
            r = r == QML_OK ? rb : r;
        }
        const std::string pj = vi.projector ? vi.projector : "";
        const bool pix = pj == "pixtral", ivl = pj == "internvl", mlp = pj == "mlp", idf = pj == "idefics3";
        const char * k_idefics3[3] = { "", "<image>", "" };                 // llama.cpp mtmd: tiles and their marks (img_expand)
        const char * const * k_tok = e->img_mrope ? k_qwen : g4 ? k_gemma4 : pix ? k_pixtral : ivl ? k_internvl : mlp ? k_none
                                     : idf ? k_idefics3 : k_gemma;
        e->img_tiles = idf;
        if (r == QML_OK && vi.n_embd != h.n_embd)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_FORMAT), "vision file: rows of %u values, the model's are %u", vi.n_embd, h.n_embd);
        else if (r == QML_OK && e->img_mrope && vi.image_size != 0)
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "vision file: a fixed-size vision file for an M-RoPE model");
        for (int i = 0; i < 3 && r == QML_OK; i++)
            if (*k_tok[i] && qml_tokenize(e->tok, k_tok[i], strlen(k_tok[i]), QML_SRC_ENGINE, 0, &t[i], 1) != 1)
            {
                if (i == 1 && !e->img_mrope)                    // Gemma 3's GGUF vocabulary has no image token: the rows' tokens
                    continue;                                   //   only hold the places (<start_of_image> below)
                r = qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_FORMAT), "vision file: the vocabulary has no %s", k_tok[i]);
            }
        if (t[1] < 0)
            t[1] = t[0] >= 0 ? t[0] : 0;                       // LLaVA-1.5: no image token (the rows hold their places)
        // both ways: Gemma 3 on every layer; Gemma 4 on its sliding-window layers, except the models with per-layer embeddings
        // (E2B / E4B, causal: llama.cpp mtmd_decode_use_non_causal; HF use_bidirectional_attention "vision" on the others)
        e->img_bidir = r != QML_OK || e->img_mrope || pix || ivl || mlp || idf ? 0 : !g4 ? 1 : h.n_embd_per_layer ? 0 : 2;
        e->img_start = t[0], e->img_pad = t[1], e->img_end = t[2];
        // the model's media spec: whether a video's frames go in, how many rows a frame gets, the frames' place token
        // (a spec without a video, or a place token the vocabulary lacks: no video; the frames' attachment is then one image)
        qml_media_spec_find(vi.projector, &e->media);
        const std::string & vp = e->media.video.pad;
        if (!e->media.video.on || vp.empty() || qml_tokenize(e->tok, vp.c_str(), vp.size(), QML_SRC_ENGINE, 0, &e->img_video_pad, 1) != 1)
        {
            e->img_video_pad = e->img_pad;
            if (e->media.video.on && !vp.empty())
                qml_log(QML_LOG_WARN, "engine", "media spec %s: the vocabulary has no %s: no video", e->media.name.c_str(), vp.c_str());
            e->media.video.on = e->media.video.on && vp.empty();
        }
        if (r == QML_OK && e->media.video.on && e->media.video.rows_max)
            qml_vision_set_video(e->vision, e->media.video.rows_max);
        e->img_deep = r == QML_OK ? vi.n_deepstack : 0;
        if (r == QML_OK)
            qml_log(QML_LOG_INFO, "engine", "vision file %s: images on (rows of %u values)", p->vision_path, vi.n_embd);
    }
    if (r == QML_OK && e->be->kind == QML_BACKEND_CUDA)
        e->gpu_sample = qml_env_int(QML_ENV_DEC_GPU_SAMPLE, qml_gpu_tune(QML_CAST(int, e->be->device_index))->dec_gpu_sample) != 0;
    if (r == QML_OK && p->n_slots >= 8)
    {
        // sampling of passes of many sequences: up to 8 workers besides the engine thread
        e->samplers = new work_pool_t;
        e->samplers->start(QML_CAST(int, std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency() / 4))));
    }
    if (r == QML_OK)
        r = qml_materializer_create(e->store, e->be, e->x, &e->run, &e->mat);
    if (r == QML_OK)
        qml_materializer_set_prefill_chunk(e->mat, std::max(e->p.n_batch, e->p.n_batch_prefill));   // a rebuilt session in prompt-sized passes
    if (r == QML_OK)
    {
        // the model description: what stored state means. Its span bytes and state bytes must be the executor's (the
        // description is the contract the captures carry); otherwise captures go without it and a log says why
        if (p->expert_store && *p->expert_store)       // DeepSeek-V4.1 executor: its states are its own, never stored
            qml_log(QML_LOG_INFO, "engine", "model description: none (the DeepSeek-V4.1 executor keeps its own KV; captures without it)");
        else if (qml_model_desc_build(e->model, QML_CAST(qml_dtype_t, p->kv_dtype_k), QML_CAST(qml_dtype_t, p->kv_dtype_v), QML_KROT_POST, &e->desc) != QML_OK)
            qml_log(QML_LOG_WARN, "engine", "model description: %s; captures without it", qml_last_error_detail());
        else if (e->desc.kv_bytes_per_token != e->run.geom.bytes_per_token || e->desc.state_bytes != qml_exec_state_bytes(e->x))
            qml_log(QML_LOG_ERROR, "engine", "model description: %llu B/token, %llu B state against the executor's %llu / %llu; captures without it",
                    QML_CAST(unsigned long long, e->desc.kv_bytes_per_token), QML_CAST(unsigned long long, e->desc.state_bytes),
                    QML_CAST(unsigned long long, e->run.geom.bytes_per_token), QML_CAST(unsigned long long, qml_exec_state_bytes(e->x)));
        else
        {
            uint32_t n_attn = 0, n_win = 0, n_gdn = 0;
            for (uint32_t l = 0; l < e->desc.n_layer; l++)
                n_gdn += e->desc.layers[l].mixer == QML_MIX_GDN;
            for (uint32_t k = 0; k < e->desc.n_kv; k++)
                (e->desc.kv[k].window ? n_win : n_attn)++;
            qml_materializer_set_desc(e->mat, e->desc.fp);
            qml_log(QML_LOG_INFO, "engine", "model description %02x%02x%02x%02x: %u layers (KV full %u, window %u, gated delta net %u), "
                    "%llu B/token, %.2f MiB state per session", e->desc.fp[0], e->desc.fp[1], e->desc.fp[2], e->desc.fp[3], e->desc.n_layer,
                    n_attn, n_win, n_gdn, QML_CAST(unsigned long long, e->desc.kv_bytes_per_token), QML_CAST(double, e->desc.state_bytes) / 1048576.0);
        }
    }
    if (r == QML_OK)
        r = qml_persist_create(e->store, e->bus, 0, &e->per);
    if (r == QML_OK && p->l2_mb)
    {
        r = qml_kv_l2_create(QML_CAST(uint64_t, p->l2_mb) << 20, &e->l2);
        if (r == QML_OK)
        {
            qml_persist_set_l2(e->per, e->l2);
            qml_materializer_set_l2(e->mat, e->l2);
        }
    }
    if (r == QML_OK)
        r = qml_telemetry_create(std::max<uint32_t>(16, p->max_tm_sessions), 4096, &e->tm);
    qml_sched_params_t sp = { p->n_slots, p->max_queued_tenant, p->max_queued_session, p->max_background };
    if (r == QML_OK)
        r = qml_sched_create(&sp, &e->sched);
    if (r != QML_OK)
    {
        qml_engine_destroy(e);
        return r;
    }
    e->slots.resize(p->n_slots);
    // recurrent layers with TAWT: each slot's prefix states' host buffer made (and its pages touched) once here, not at a
    // session's first prefix (slot_reset keeps it)
    if (const uint64_t sb = p->restore_window ? qml_exec_state_bytes(e->x) : 0)
        for (slot_t & s : e->slots)
            s.st_pfx.resize(sb);
    e->date_enabled = qml_chat_template_has_date(e->model->ops->chat_template ? e->model->ops->chat_template(e->model) : nullptr);
    e->date_in_text = !e->date_enabled && p->date_line;          // the engine writes the date into the system text
    if (e->date_in_text)
        e->date_enabled = 1;                                     // date state kept, a later day adds a date turn
    e->arch = qml_arch_ops(e->model->arch);   // the architecture's own hooks (model/qml_arch.h)
    if (e->arch->init)
        e->arch->init(e->tok, &e->arch_st);
    template_close(e);
    qml_tm_engine_t * te = qml_tm_engine(e->tm);
    te->slots_total = p->n_slots;
    qml_kv_pool_stats_t ps;
    qml_kv_pool_stats(e->pool, &ps);
    te->kv_pages_total = ps.chunks_total;
    te->kv_pages_free = ps.chunks_free;
    memcpy(te->model_fp, e->run.model_fp, sizeof te->model_fp);
    {
        qml_topic_params_t tp;
        memset(&tp, 0, sizeof tp);
        // the engine thread publishes commits and polls done while the commit handler publishes into
        // done: the rings must hold every message in flight (two commit messages and one done
        // message per slot), or the two could wait on each other
        uint32_t cap = 1024;
        while (cap < 4 * p->n_slots)
            cap <<= 1;
        tp.capacity = cap;
        tp.slot_bytes = sizeof(commit_msg_t);
        tp.n_shards = QML_CAST(uint16_t, std::min<uint32_t>(4, p->n_slots));   // sessions commit in parallel (group commit)
        snprintf(tp.name, sizeof tp.name, "qml/turn/commit");
        r = qml_bus_topic(e->bus, &tp, commit_fn, e, &e->t_commit);
        tp.n_shards = 1;
        if (r == QML_OK)
        {
            snprintf(tp.name, sizeof tp.name, "qml/session/release");
            r = qml_bus_topic(e->bus, &tp, release_fn, e, &e->t_release);
        }
        if (r == QML_OK)
        {
            tp.n_shards = QML_CAST(uint16_t, std::min<uint32_t>(4, p->n_slots));
            snprintf(tp.name, sizeof tp.name, "qml/turn/prepare");
            r = qml_bus_topic(e->bus, &tp, prepare_fn, e, &e->t_prepare);
            tp.n_shards = 1;
        }
        if (r == QML_OK)
        {
            tp.poll_only = 1;
            snprintf(tp.name, sizeof tp.name, "qml/turn/done");
            r = qml_bus_topic(e->bus, &tp, done_fn, e, &e->t_done);
        }
        if (r == QML_OK)
        {
            snprintf(tp.name, sizeof tp.name, "qml/turn/ready");
            r = qml_bus_topic(e->bus, &tp, ready_fn, e, &e->t_ready);
        }
        if (r != QML_OK)
        {
            qml_engine_destroy(e);
            return r;
        }
    }
    e->th = std::thread(engine_main, e);
    *out = e;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_destroy
//  in: e — engine (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_engine_destroy(qml_engine_t * e)
{
    if (!e)
        return;
    qml_control_stop(e);
    if (e->th.joinable())
    {
        std::vector<req_t *> waiting;
        {
            std::lock_guard<std::mutex> g(e->mu);
            e->accepting = false;
            for (auto & kv : e->reqs)
                if (kv.second->phase == PH_QUEUED && qml_sched_cancel(e->sched, kv.second) == QML_OK)
                    waiting.push_back(kv.second);
        }
        for (req_t * q : waiting)
        {
            if (qml_tm_tenant_t * t = tm_tenant(e, q->id))
                add32(&t->queued, -1);
            finish(e, q, QML_ERR_CANCELLED);
        }
        {
            std::lock_guard<std::mutex> g(e->mu);
            e->stop = true;
        }
        e->cv.notify_all();
        e->th.join();
    }
    for (ctl_job_t * j : e->ctl_jobs)                         // jobs nobody waits for (vis_drop) the thread did not run
        if (j->detached)
            delete j;
    // the engine thread left with no commit in flight; drain the release topic (its handler
    // flushes the persister), then the persister's topics, then the bus
    if (e->bus)
    {
        qml_bus_remove(e->bus, e->t_prepare);
        qml_bus_remove(e->bus, e->t_commit);
        qml_bus_remove(e->bus, e->t_release);
        e->t_commit = e->t_release = e->t_prepare = nullptr;
        if (e->t_done)
            qml_topic_poll(e->t_done, 0);
    }
    if (e->per)
        qml_persist_flush(e->per, 0);
    if (e->store)
        for (slot_t & s : e->slots)
            if (s.owner)
                e->store->ops->session_unlock(e->store, &s.id, s.epoch);
    qml_persist_destroy(e->per);
    qml_materializer_destroy(e->mat);
    qml_model_desc_free(&e->desc);
    qml_kv_l2_destroy(e->l2);                          // after the persister: its drain still puts here
    delete e->samplers;
    qml_gen_destroy(e->gen);
    qml_exec_destroy(e->x);
    qml_kv_pool_destroy(e->pool);
    qml_rig_cache_destroy(e->rig_cache);
    qml_decide_close(e->decide);
    qml_kn_close(e->kn);
    qml_tool_gate_destroy(e->tg);
    qml_attach_close(e->att);
    qml_ss_close(e->shared);
    qml_embedder_destroy(e->emb);
    qml_backend_destroy(e->emb_be);
    qml_vision_destroy(e->vision);
    qml_backend_destroy(e->be);
    qml_store_close(e->store);
    qml_keyring_close(e->kr);                          // after the store: it held the pointer
    qml_sched_destroy(e->sched);
    qml_telemetry_destroy(e->tm);
    qml_bus_destroy(e->bus);
    qml_tokenizer_destroy(e->tok);
    qml_model_close(e->model);
    delete e;
}

//------------------------------------------------------------
//Func : qml_engine_authorize
//  in: who — principal; id — session
// out: QML_OK, QML_ERR_DENIED
//------------------------------------------------------------
qml_status_t qml_engine_authorize(const qml_principal_t * who, const qml_identity_t * id)
{
    // a refusal sets its own detail: callers answer with the thread's last error detail, which would otherwise be an
    // earlier request's (seen a t2 admin's read answered "a new turn in t1::u1 ...")
    if (!who || !id)
        return qml_error_set(QML_ERR_DENIED, "no principal or session");
    switch (who->role)
    {
    case QML_PRINCIPAL_SERVICE:
    case QML_PRINCIPAL_ROOT:
        return QML_OK;
    case QML_PRINCIPAL_TENANT:
        return strncmp(who->tenant_id, id->tenant_id, QML_TENANT_ID_MAX) ? qml_error_set(QML_ERR_DENIED, "a session of another tenant")
                                                                        : QML_OK;
    case QML_PRINCIPAL_USER:
        if (strncmp(who->tenant_id, id->tenant_id, QML_TENANT_ID_MAX) || strncmp(who->user_id, id->user_id, QML_USER_ID_MAX))
            return qml_error_set(QML_ERR_DENIED, "a session of another user");
        if (who->agent_id[0] && strncmp(who->agent_id, id->agent_id, QML_AGENT_ID_MAX))
            return qml_error_set(QML_ERR_DENIED, "a session of another agent");
        return QML_OK;
    default:
        return qml_error_set(QML_ERR_DENIED, "unknown role");
    }
}

//------------------------------------------------------------
//Func : qml_engine_authorize_use
//  in: who; id
// out: QML_OK, QML_ERR_DENIED
//------------------------------------------------------------
qml_status_t qml_engine_authorize_use(const qml_principal_t * who, const qml_identity_t * id)
{
    if (!who || !id)
        return qml_error_set(QML_ERR_DENIED, "no principal or session");
    if (who->role == QML_PRINCIPAL_SERVICE)
        return QML_OK;
    if (strncmp(who->tenant_id, id->tenant_id, QML_TENANT_ID_MAX) || strncmp(who->user_id, id->user_id, QML_USER_ID_MAX))
        return qml_error_set(QML_ERR_DENIED, "a session of another user");
    if (who->agent_id[0] && strncmp(who->agent_id, id->agent_id, QML_AGENT_ID_MAX))
        return qml_error_set(QML_ERR_DENIED, "a session of another agent");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_conv_hash
//FNV-1a over the role and the text without surrounding white space
//  in: h — chain (0 = start); role; text, len
// out: chain value (never 0)
//------------------------------------------------------------
uint64_t qml_conv_hash(uint64_t h, uint8_t role, const char * text, size_t len)
{
    if (!h)
        h = 1469598103934665603ull;
    size_t a = 0, b = text ? len : 0;
    while (a < b && isspace(QML_CAST(unsigned char, text[a])))
        a++;
    while (b > a && isspace(QML_CAST(unsigned char, text[b - 1])))
        b--;
    auto mix = [&](uint8_t c) {
        h ^= c;
        h *= 1099511628211ull;
    };
    mix(0xFE);
    mix(role);
    for (size_t k = a; k < b; k++)
        mix(QML_CAST(uint8_t, text[k]));
    mix(0xFF);
    return h ? h : 1;
}

//------------------------------------------------------------
//Func : qml_engine_submit_async
//  in: e — engine; req — request; out_req_id (out) — request id (NULL allowed)
//  in: out_session (out) — session identity (NULL allowed)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_QUOTA, QML_ERR_INVALID_ARG, QML_ERR_NOT_FOUND (unknown session),
//      QML_ERR_STATE
//------------------------------------------------------------
qml_status_t qml_engine_submit_async(qml_engine_t * e, const qml_request_t * req, uint64_t * out_req_id,
                                     qml_identity_t * out_session)
{
    if (!req || (!req->user_text && !req->n_new_tokens && !req->n_turns))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "request without a user turn");
    for (size_t k = 0; k < req->n_turns; k++)
        if (!req->turns[k].text ||
            (req->turns[k].role != QML_TURN_TOOL && req->turns[k].role != QML_TURN_ASSISTANT && req->turns[k].role != QML_TURN_USER))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "turns: tool results, assistant calls, user messages only");
    if (req->n_choices > QML_MAX_CHOICES || (req->n_choices > 1 && !req->on_choice_done))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "n_choices %u (<= %d, needs on_choice_done)",
                             req->n_choices, QML_MAX_CHOICES);
    if (req->n_stop > QML_MAX_STOP || (req->n_stop && !req->stop) || req->top_logprobs > QML_MAX_TOP_LOGPROBS)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "%u stop strings (<= %d), top_logprobs %u (<= %d)",
                             req->n_stop, QML_MAX_STOP, req->top_logprobs, QML_MAX_TOP_LOGPROBS);
    for (uint32_t i = 0; i < req->n_stop; i++)
        if (!req->stop[i] || !*req->stop[i])
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "stop string %u empty", i);
    if (req->n_new_tokens && !req->ephemeral && req->who.role != QML_PRINCIPAL_SERVICE && req->who.role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_DENIED), "pre-tokenized turns need a SERVICE / ROOT principal");
    // a new turn: the session's own user (or a service); admins may view other users' sessions, not add turns
    if (!req->ephemeral && qml_engine_authorize_use(&req->who, &req->id) != QML_OK)   // ephemeral: the requester's own identity
    {
        qml_tm_event(e->tm, QML_TM_EV_REJECT, &req->id, 0, QML_ERR_DENIED);
        return qml_error_set(QML_ERR_DENIED, "a new turn in %s::%s: only that user (admins may view, not continue)",
                             req->id.tenant_id, req->id.user_id);
    }
    req_t * q = new (std::nothrow) req_t;
    if (!q)
        return QML_ERR_NO_MEMORY;
    q->r = *req;
    q->wall_submit_us = wall_us(e);
    q->id = req->id;
    if (req->user_text)
        q->user_text = req->user_text;
    q->recall_query = req->recall_query ? req->recall_query : "";
    q->rig_mode = req->rig_mode <= 3 ? req->rig_mode : 0;
    for (const char * m = req->rig_match; q->rig_mode == 2 && m && *m;)
    {
        const char * e2 = strchr(m, '\n');
        std::string line(m, e2 ? QML_CAST(size_t, e2 - m) : strlen(m));
        for (char & c : line)
            c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
        if (!line.empty())
            q->rig_match.push_back(line);
        m = e2 ? e2 + 1 : m + strlen(m);
    }
    if (req->recall_range && req->recall_from_ms >= 0 && req->recall_from_ms < req->recall_to_ms && req->recall_to_ms < INT64_MAX / 1000)
    {
        q->recall_range = true;                              // [from, to): one shift's end is the next one's start
        q->recall_from_us = req->recall_from_ms * 1000;
        q->recall_to_us = req->recall_to_ms * 1000 - 1;
        q->recall_budget = req->recall_budget ? req->recall_budget : k_recall_range_budget;
    }
    if (req->system_text)
    {
        q->system_text = req->system_text;
        q->has_system = true;
    }
    if (req->n_new_tokens)
        q->raw.assign(req->new_tokens, req->new_tokens + req->n_new_tokens);
    q->raw_session = req->raw_session && !req->ephemeral && req->id.session_id[0];
    if (req->embd_rows)
    {
        // input rows (VLA image rows): only over the prompt ids of an ephemeral request
        if (!req->ephemeral || !req->n_new_tokens || !req->embd_n_rows || QML_CAST(uint64_t, req->embd_row0) + req->embd_n_rows > req->n_new_tokens)
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "input rows %u + %u over a prompt of %zu ids (ephemeral only)",
                                 req->embd_row0, req->embd_n_rows, req->n_new_tokens);
        }
        q->embd.assign(req->embd_rows, req->embd_rows + QML_CAST(size_t, req->embd_n_rows) * e->model->hparams.n_embd);
        q->embd_row0 = req->embd_row0, q->embd_n = req->embd_n_rows;
    }
    if (req->zero_n_rows)
    {
        if (!req->ephemeral || QML_CAST(uint64_t, req->zero_row0) + req->zero_n_rows > req->n_new_tokens)
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "zero rows %u + %u over a prompt of %zu ids (ephemeral only)", req->zero_row0,
                                 req->zero_n_rows, req->n_new_tokens);
        }
        q->zeros.assign(QML_CAST(size_t, req->zero_n_rows) * e->model->hparams.n_embd, 0.0f);
        q->zero_row0 = req->zero_row0, q->zero_n = req->zero_n_rows;
    }
    if (req->full_attention || req->hidden_out)
    {
        // OpenVLA-OFT: over the prompt ids of an ephemeral request; a full-attention prompt fits one pass
        const uint32_t whole = std::max(e->p.n_batch, e->p.n_batch_prefill);
        if (!req->ephemeral || !req->n_new_tokens || (req->hidden_out && (!req->hidden_n_rows || QML_CAST(uint64_t, req->hidden_row0) + req->hidden_n_rows > req->n_new_tokens)) ||
            (req->full_attention && req->n_new_tokens > whole))
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "full attention / hidden rows %u + %u over a prompt of %zu ids (ephemeral only, "
                                 "full attention up to %u ids)", req->hidden_row0, req->hidden_n_rows, req->n_new_tokens, whole);
        }
        q->full_attn = req->full_attention != 0;
        q->hid_out = req->hidden_out, q->hid_row0 = req->hidden_out ? req->hidden_row0 : 0, q->hid_n = req->hidden_out ? req->hidden_n_rows : 0;
    }
    q->r.embd_rows = nullptr;                                // the caller's rows are not kept
    for (uint32_t i = 0; i < req->n_stop; i++)
        q->stops.emplace_back(req->stop[i]);
    for (size_t k = 0; k < req->n_turns; k++)
    {
        q->turns.push_back(msg_of(req->turns[k]));
        msg_split(e, q->turns.back());
    }
    if (req->tools && *req->tools)
        q->tools = req->tools;
    if (req->knowledge && *req->knowledge)
        q->knowledge = req->knowledge;
    q->r.knowledge = nullptr;                                // the caller's text is not kept
    if (req->shared_session_id && *req->shared_session_id)
        q->shared_session_id = req->shared_session_id;
    if (req->shared_kind && *req->shared_kind)
        q->shared_kind = req->shared_kind;
    q->r.shared_session_id = nullptr;
    q->r.shared_kind = nullptr;
    q->r.turns = nullptr;                                    // the caller's arrays are not kept
    q->r.n_turns = 0;
    q->r.tools = nullptr;
    if (req->grammar && *req->grammar)
    {
        std::string err;
        const qml_status_t gr = qml_grammar_parse(req->grammar, "root", &q->grammar, &err);
        if (gr != QML_OK)
        {
            delete q;
            return gr;                                         // the error text names the place
        }
        q->trigger = req->grammar_trigger ? req->grammar_trigger : "";
        q->grammar_text = req->grammar;
    }
    q->n_fork = req->n_choices > 1 ? req->n_choices - 1 : 0;
    q->prefill = req->prefill ? req->prefill : "";
    q->r.prefill = nullptr;
    q->think = req->think == 1 ? 0 : req->think == 2 ? 1 : -1;
    q->effort = req->reasoning_effort <= 3 ? req->reasoning_effort : 0;
    if (q->think >= 0 && !req->prefill && qml_template_think_vars(e->tok))
    {
        q->prefill = qml_template_think_prefill(e->tok, q->think);     // what the template writes after its prompt
        q->prefill_think = !q->prefill.empty();
    }
    q->r.grammar = q->r.grammar_trigger = nullptr;             // the caller's texts are not kept
    q->r.stop = nullptr;                                     // the caller's array is not kept
    q->r.n_stop = 0;
    for (int32_t t : q->raw)
        if (t < 0 || QML_CAST(uint32_t, t) >= e->n_vocab)
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "token %d outside the vocabulary", t);
        }
    memset(&q->res, 0, sizeof q->res);
    if (req->ephemeral)
    {
        // no session: a raw prompt in a slot of its own identity (the requester's tenant / user)
        q->ephemeral = true;
        q->rig_allowed = false;
        if (q->raw.empty())
        {
            std::vector<int32_t> ids(q->user_text.size() + 8);
            const int add_bos = e->model->vocab.add_bos && e->model->vocab.bos_id >= 0;
            int32_t n = qml_tokenize(e->tok, q->user_text.data(), q->user_text.size(), QML_SRC_OPERATOR, add_bos, ids.data(),
                                     QML_CAST(int32_t, ids.size()));
            if (n > QML_CAST(int32_t, ids.size()))
            {
                ids.resize(QML_CAST(size_t, n));
                n = qml_tokenize(e->tok, q->user_text.data(), q->user_text.size(), QML_SRC_OPERATOR, add_bos, ids.data(), n);
            }
            if (n < 0)
            {
                delete q;
                return QML_CAST(qml_status_t, n);
            }
            q->raw.assign(ids.begin(), ids.begin() + n);
        }
        if (q->raw.empty())
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "empty prompt");
        }
        char sid[QML_SESSION_ID_MAX];
        {
            std::lock_guard<std::mutex> g(e->mu);
            snprintf(sid, sizeof sid, "_ephemeral_%llu", QML_CAST(unsigned long long, e->next_req));
        }
        qml_identity_set(&q->id, req->who.tenant_id, req->who.user_id, req->who.agent_id, sid);
        q->res.id = q->id;
    }
    else if (req->conv && req->conv_answer_only && q->id.session_id[0])
    {
        // a server tool loop's follow-up: the session is named; its hash after the turn is set
        q->conv = true;
        q->conv_answer_only = true;
        q->conv_key = req->conv_key;
    }
    else if (req->conv && !q->id.session_id[0])
    {
        // prefix caching: a session that holds exactly the messages before this turn continues
        q->conv = true;
        q->conv_key = req->conv_key;
        char sid[QML_SESSION_ID_MAX];
        bool found = false;
        if (req->conv_key && e->store->ops->conv_find(e->store, qml_identity_scope_hash(&q->id), req->conv_key, sid) == QML_OK)
        {
            found = true;
            qml_identity_t c = q->id;
            snprintf(c.session_id, sizeof c.session_id, "%s", sid);
            c.hash = qml_identity_hash(&c);
            std::lock_guard<std::mutex> g(e->conv_claims.mu);
            if (e->conv_claims.owners.insert(c.hash).second)
            {
                q->id = c;
                q->claims = &e->conv_claims;
                q->conv_owner = c.hash;
            }
        }
        if (!found && req->conv_key && e->p.conv_branch)
        {
            // --conv-branch: no session holds these messages now, but one held them at the end of a turn and went on
            std::lock_guard<std::mutex> g(e->br_mu);
            auto it = e->branches.find(std::make_pair(qml_identity_scope_hash(&q->id), req->conv_key));
            if (it != e->branches.end())
            {
                q->branch_src = it->second.id;
                q->branch_pos = it->second.pos;
            }
        }
        for (size_t k = 0; k < req->n_history; k++)
        {
            const qml_chat_msg_t & m = req->history[k];
            if (!m.text || (m.role != QML_TURN_USER && m.role != QML_TURN_ASSISTANT && m.role != QML_TURN_TOOL))
            {
                delete q;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "history: user / assistant / tool text only");
            }
            // a found session: kept to check its rows against the template's render of these messages (conv_align)
            std::vector<msg_t> & to = q->conv_owner ? q->conv_hist : q->history;
            to.push_back(msg_of(m));
            msg_split(e, to.back());
        }
    }
    if (req->n_images || e->vision)
    {
        // images (needs the vision file; not in raw or ephemeral prompts): the attachments the session's user may read,
        // their places in the texts written with the attachment ids (img_resolve)
        if (req->n_images && (!e->vision || q->ephemeral || q->raw_session || !q->raw.empty() || !req->images))
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_INVALID_ARG), "%u images: %s", req->n_images,
                                 e->vision ? "chat turns only (not raw or ephemeral prompts)" : "this engine has no vision file (qml_serve --vision)");
        }
        for (uint32_t i = 0; i < req->n_images; i++)
        {
            uint32_t nx = 0, ny = 0;
            const qml_status_t ir = req->images[i] ? img_grid_of(e, q->id, req->images[i], &nx, &ny) : QML_ERR_INVALID_ARG;
            if (ir != QML_OK)
            {
                delete q;
                return ir;
            }
            q->images.emplace_back(req->images[i]);
        }
        q->user_text = img_resolve(q->user_text, q->images);
        for (std::vector<msg_t> * v : { &q->history, &q->conv_hist, &q->turns })
            for (msg_t & m : *v)
                m.text = img_resolve(m.text, q->images);
    }
    q->r.images = nullptr;                                   // the caller's list is not kept
    q->r.n_images = 0;
    qml_engine::tenant_lim_t gen;                            // the tenant's generation caps (below)
    // first request of a tenant: its stored policy (weight, slots, rate) goes to the scheduler
    bool known;
    {
        std::lock_guard<std::mutex> g(e->mu);
        known = e->tenants_known.count(q->id.tenant_id) != 0;
    }
    if (!known)
    {
        qml_tenant_policy_t pol;
        const bool have = e->store->ops->tenant_get(e->store, q->id.tenant_id, &pol) == QML_OK;
        std::lock_guard<std::mutex> g(e->mu);
        if (have)
        {
            qml_sched_tenant_t t = { pol.weight ? pol.weight : 1u, pol.max_resident_slots, 0, pol.max_rps };
            qml_sched_set_tenant(e->sched, q->id.tenant_id, &t);
        }
        e->tenants_known[q->id.tenant_id] = 1;
        e->tenant_rig[q->id.tenant_id] = !have || pol.retrieval_enabled;
        e->tenant_enc[q->id.tenant_id] = have && pol.encrypt_at_rest;
        e->tenant_share[q->id.tenant_id] = have ? pol.share_scope : e->p.share_scope;
        auto & lim = e->tenant_lim[q->id.tenant_id];
        lim = qml_engine::tenant_lim_t();
        if (have)
        {
            lim.max_ctx = pol.max_ctx;
            lim.max_tokens = pol.max_tokens;
            lim.max_n = pol.max_n;
            lim.max_grammar_bytes = pol.max_grammar_bytes;
            lim.grammar_ms = pol.grammar_ms;
            lim.max_sessions = pol.max_sessions;
            lim.max_store_bytes = pol.max_store_bytes;
        }
    }
    {
        std::lock_guard<std::mutex> g(e->mu);
        auto it = e->tenant_rig.find(q->id.tenant_id);
        q->rig_allowed = it == e->tenant_rig.end() || it->second;
        auto ie = e->tenant_enc.find(q->id.tenant_id);
        q->encrypted = ie != e->tenant_enc.end() && ie->second;
        auto is = e->tenant_share.find(q->id.tenant_id);
        q->share_scope = is != e->tenant_share.end() ? is->second : e->p.share_scope;
        auto il = e->tenant_lim.find(q->id.tenant_id);
        q->max_ctx = il != e->tenant_lim.end() && il->second.max_ctx ? std::min(e->max_ctx, il->second.max_ctx) : e->max_ctx;
        if (il != e->tenant_lim.end())
            gen = il->second;
    }
    // tenant generation caps: more answers or a larger grammar than the policy allows are refused, the answer length
    // is lowered to the cap, the grammar time is the lower of the engine's and the tenant's
    if ((gen.max_n && req->n_choices > gen.max_n) || (gen.max_grammar_bytes && q->grammar_text.size() > gen.max_grammar_bytes))
    {
        const uint32_t n = req->n_choices, gb = QML_CAST(uint32_t, q->grammar_text.size());
        delete q;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_INVALID_ARG), "tenant %s: n %u (limit %u), grammar %u bytes (limit %u)",
                             req->id.tenant_id, n, gen.max_n, gb, gen.max_grammar_bytes);
    }
    if (gen.max_tokens && (q->r.sampling.n_predict <= 0 || QML_CAST(uint32_t, q->r.sampling.n_predict) > gen.max_tokens))
        q->r.sampling.n_predict = QML_CAST(int32_t, std::min<uint32_t>(gen.max_tokens, INT32_MAX));
    q->grammar_ms = gen.grammar_ms && (!e->p.grammar_ms || gen.grammar_ms < e->p.grammar_ms) ? gen.grammar_ms : e->p.grammar_ms;
    // tenant limits: stored sessions (a new session) and stored bytes (any turn adds some)
    if (!q->ephemeral)
    {
        qml_engine::tenant_lim_t lim;
        {
            std::lock_guard<std::mutex> g(e->mu);
            auto il = e->tenant_lim.find(q->id.tenant_id);
            if (il != e->tenant_lim.end())
                lim = il->second;
        }
        if (lim.max_sessions || lim.max_store_bytes)
        {
            const int64_t now = now_us();
            if (now - lim.usage_at > k_usage_ttl_us && e->store->ops->tenant_usage &&
                e->store->ops->tenant_usage(e->store, q->id.tenant_id, &lim.sessions, &lim.bytes) == QML_OK)
            {
                std::lock_guard<std::mutex> g(e->mu);
                auto & l = e->tenant_lim[q->id.tenant_id];
                l.sessions = lim.sessions;
                l.bytes = lim.bytes;
                l.usage_at = now;
            }
            const bool new_session = !q->id.session_id[0];
            if (new_session && lim.max_sessions && lim.sessions >= lim.max_sessions)
            {
                delete q;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_QUOTA), "tenant %s: %llu stored sessions, limit %u", req->id.tenant_id,
                                     QML_CAST(unsigned long long, lim.sessions), lim.max_sessions);
            }
            if (lim.max_store_bytes && lim.bytes >= lim.max_store_bytes)
            {
                delete q;
                return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_QUOTA), "tenant %s: %llu stored bytes, limit %llu", req->id.tenant_id,
                                     QML_CAST(unsigned long long, lim.bytes), QML_CAST(unsigned long long, lim.max_store_bytes));
            }
            if (new_session)
            {
                std::lock_guard<std::mutex> g(e->mu);
                e->tenant_lim[q->id.tenant_id].sessions++;     // counted until the next read
            }
        }
    }
    // a new session: the store issues the next number of the user (never reused)
    if (q->ephemeral)
    {
        q->share_scope = QML_SHARE_NONE;
        q->rig_allowed = false;
        q->encrypted = false;                                  // nothing is stored
    }
    else if (!q->id.session_id[0])
    {
        q->encrypted = q->encrypted || req->encrypt;
        if (q->encrypted && !e->kr)
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED),
                                 "encryption option: the engine has no KEK (--kek-file or --kek-pkcs11-module)");
        }
        const qml_identity_t owner = q->id;                    // inputs must not alias the output
        qml_status_t r = e->store->ops->session_alloc(e->store, owner.tenant_id, owner.user_id, owner.agent_id, &q->id);
        if (r == QML_OK && q->encrypted)
            r = e->store->ops->session_encrypt(e->store, &q->id);   // DEK before the first segment
        if (r != QML_OK)
        {
            delete q;
            return r;
        }
    }
    else
    {
        // a client-supplied session must have been issued by the store; its option was fixed at creation. A raw session
        // (router store bridge) is created under the id it is asked by
        q->id.hash = qml_identity_hash(&q->id);
        qml_session_meta_t meta;
        qml_status_t r = e->store->ops->session_get(e->store, &q->id, &meta);
        if (q->raw_session && QML_IS(r, QML_E_NOT_FOUND) && (r = e->store->ops->session_ensure(e->store, &q->id)) == QML_OK)
            r = e->store->ops->session_get(e->store, &q->id, &meta);
        if (r != QML_OK)
        {
            delete q;
            return r;
        }
        q->encrypted = meta.encrypted != 0;
        if (q->encrypted && !e->kr)
        {
            delete q;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED),
                                 "session %s has the encryption option: the engine has no KEK", req->id.session_id);
        }
    }
    q->res.id = q->id;
    q->t_submit_us = now_us();
    uint64_t cost = q->raw.size() + q->user_text.size() / 3 + 16;          // prompt estimate charged at start
    for (const auto & h : q->history)
        cost += h.text.size() / 3 + 8;
    qml_tm_tenant_t * tt = tm_tenant(e, q->id);
    {
        std::lock_guard<std::mutex> g(e->mu);
        if (!e->accepting)
        {
            delete q;
            return QML_ERR_STATE;
        }
        qml_status_t r = qml_sched_admit_ex(e->sched, q->id.tenant_id, q->id.hash, q, cost, q->t_submit_us, q->r.priority == 1);
        if (r != QML_OK)
        {
            if (tt)
                add64(&tt->rejected, 1);
            qml_tm_event(e->tm, QML_TM_EV_REJECT, &q->id, 0, r);
            delete q;
            return r;
        }
        q->req_id = q->res.req_id = e->next_req++;
        e->reqs[q->req_id] = q;
        if (out_req_id)
            *out_req_id = q->req_id;
        if (out_session)
            *out_session = q->id;
        uint32_t queued = 0;
        qml_sched_counts(e->sched, &queued, nullptr);
        __atomic_store_n(&qml_tm_engine(e->tm)->queue_depth, queued, __ATOMIC_RELAXED);
        qml_sched_counts_background(e->sched, &queued, nullptr);
        __atomic_store_n(&qml_tm_engine(e->tm)->background_queued, queued, __ATOMIC_RELAXED);
    }
    if (tt)
    {
        add64(&tt->requests, 1);
        add32(&tt->queued, 1);
    }
    e->cv.notify_one();
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Type : sync_t — completion of a blocking submit
//------------------------------------------------------------
struct sync_t
{
    std::mutex              mu;
    std::condition_variable cv;
    bool                    done = false;
    qml_result_t            res;
};

//------------------------------------------------------------
//Func : sync_done
//on_done of qml_engine_submit
//  in: user — sync_t; res — result
// out: none
//------------------------------------------------------------
void sync_done(void * user, const qml_result_t * res)
{
    sync_t * w = QML_PTR_CAST(sync_t *, user);
    std::lock_guard<std::mutex> g(w->mu);
    w->res = *res;
    w->done = true;
    w->cv.notify_all();
}

//------------------------------------------------------------
//Type : sync_req_t — user payload forwarding on_token to the caller's callback
//------------------------------------------------------------
struct sync_req_t
{
    sync_t                w;
    const qml_request_t * orig;
};

//------------------------------------------------------------
//Func : sync_token
//  in: user — sync_req_t; token_id, piece, len — forwarded
// out: the caller's on_token result (0 when none)
//------------------------------------------------------------
int sync_token(void * user, int32_t token_id, const char * piece, size_t len)
{
    sync_req_t * s = QML_PTR_CAST(sync_req_t *, user);
    return s->orig->on_token ? s->orig->on_token(s->orig->user, token_id, piece, len) : 0;
}

//------------------------------------------------------------
//Func : sync_req_done
//  in: user — sync_req_t; res — result
// out: none
//------------------------------------------------------------
void sync_req_done(void * user, const qml_result_t * res)
{
    sync_done(&(QML_PTR_CAST(sync_req_t *, user))->w, res);
}

//------------------------------------------------------------
//Func : sync_logprob
//  in: user — sync_req_t; the rest forwarded to the caller's on_logprob
// out: none
//------------------------------------------------------------
void sync_logprob(void * user, int32_t token, float logprob, const int32_t * top_ids, const float * top_lp, uint32_t n_top)
{
    const sync_req_t * s = QML_PTR_CAST(const sync_req_t *, user);
    s->orig->on_logprob(s->orig->user, token, logprob, top_ids, top_lp, n_top);
}

//------------------------------------------------------------
//Func : sync_answer_key
//  in: user — sync_req_t; the rest forwarded to the caller's answer_key
// out: its result
//------------------------------------------------------------
size_t sync_answer_key(void * user, const char * answer, size_t n, char * out, size_t cap)
{
    const sync_req_t * s = QML_PTR_CAST(const sync_req_t *, user);
    return s->orig->answer_key(s->orig->user, answer, n, out, cap);
}

//------------------------------------------------------------
//Func : sync_choice_token
//  in: user — sync_req_t; the rest forwarded to the caller's on_choice_token
// out: its result
//------------------------------------------------------------
int sync_choice_token(void * user, uint32_t choice, int32_t token_id, const char * piece, size_t len)
{
    const sync_req_t * s = QML_PTR_CAST(const sync_req_t *, user);
    return s->orig->on_choice_token(s->orig->user, choice, token_id, piece, len);
}

//------------------------------------------------------------
//Func : sync_choice_done
//  in: user — sync_req_t; the rest forwarded to the caller's on_choice_done
// out: none
//------------------------------------------------------------
void sync_choice_done(void * user, uint32_t choice, const qml_result_t * res)
{
    const sync_req_t * s = QML_PTR_CAST(const sync_req_t *, user);
    s->orig->on_choice_done(s->orig->user, choice, res);
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_submit
//  in: e — engine; req — request; res (out) — result
// out: QML_OK or the admission error; res->status carries later errors
//------------------------------------------------------------
qml_status_t qml_engine_submit(qml_engine_t * e, const qml_request_t * req, qml_result_t * res)
{
    sync_req_t s;
    s.orig = req;
    qml_request_t r = *req;
    // every callback gets the caller's user pointer back (r.user is the waiter here)
    r.on_token = sync_token;
    r.on_done = sync_req_done;
    r.on_logprob = req->on_logprob ? sync_logprob : nullptr;
    r.answer_key = req->answer_key ? sync_answer_key : nullptr;
    r.on_choice_token = req->on_choice_token ? sync_choice_token : nullptr;
    r.on_choice_done = req->on_choice_done ? sync_choice_done : nullptr;
    r.user = &s;
    qml_status_t st = qml_engine_submit_async(e, &r, nullptr, nullptr);
    if (st != QML_OK)
        return st;
    std::unique_lock<std::mutex> g(s.w.mu);
    s.w.cv.wait(g, [&] { return s.w.done; });
    if (res)
        *res = s.w.res;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_resume
//  in: e — engine; req_id — request
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_engine_resume(qml_engine_t * e, uint64_t req_id)
{
    {
        std::lock_guard<std::mutex> g(e->mu);
        auto it = e->reqs.find(req_id);
        if (it == e->reqs.end())
            return QML_ERR_NOT_FOUND;
        it->second->paused.store(0);
    }
    e->cv.notify_one();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_cancel
//  in: e — engine; req_id — request
// out: QML_OK, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_engine_cancel(qml_engine_t * e, uint64_t req_id)
{
    req_t * waiting = nullptr;
    {
        std::lock_guard<std::mutex> g(e->mu);
        auto it = e->reqs.find(req_id);
        if (it == e->reqs.end())
            return QML_ERR_NOT_FOUND;
        req_t * q = it->second;
        q->cancel.store(1);
        if (q->phase == PH_QUEUED && qml_sched_cancel(e->sched, q) == QML_OK)
            waiting = q;
    }
    if (waiting)
    {
        if (qml_tm_tenant_t * t = tm_tenant(e, waiting->id))
            add32(&t->queued, -1);
        finish(e, waiting, QML_ERR_CANCELLED);       // never started: on_done from this thread
    }
    else
        e->cv.notify_one();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_session_info
//  in: e — engine; who — principal; id — session; out (out) — row
// out: QML_OK, QML_ERR_DENIED, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_engine_session_info(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id,
                                     qml_session_meta_t * out)
{
    if (qml_engine_authorize(who, id) != QML_OK)
        return QML_ERR_DENIED;
    qml_identity_t k = *id;
    k.hash = qml_identity_hash(&k);
    return e->store->ops->session_get(e->store, &k, out);
}

//------------------------------------------------------------
//Func : qml_engine_set_restore_rates
//seeds the measured costs per token of every length
//  in: e — engine; restore_ns_token, prefill_ns_token — 0 = leave that one
// out: none
//------------------------------------------------------------
void qml_engine_set_restore_rates(qml_engine_t * e, uint32_t restore_ns_token, uint32_t prefill_ns_token)
{
    if (!e)
        return;
    for (int b = 0; b < k_rate_nb; b++)
    {
        if (restore_ns_token)
            e->rate_kv.ns[b].store(restore_ns_token);
        if (prefill_ns_token)
            e->rate_pf.ns[b].store(prefill_ns_token);
    }
}

//------------------------------------------------------------
//Func : qml_engine_stats
//  in: e — engine; out (out) — cumulative engine-thread times; the us_fwd_* split is
//      read from the executor without a lock (exact only while the engine is idle)
// out: none
//------------------------------------------------------------
void qml_engine_stats(const qml_engine_t * e, qml_engine_stats_t * out)
{
    int64_t v[ST_COUNT_MAX];
    for (int i = 0; i < ST_COUNT; i++)
        v[i] = e->st[i].load(std::memory_order_relaxed);
    memset(out, 0, sizeof *out);
    out->n_steps = QML_CAST(uint64_t, v[ST_STEPS]);
    out->n_step_tokens = QML_CAST(uint64_t, v[ST_STEP_TOKENS]);
    out->n_requests = QML_CAST(uint64_t, v[ST_REQUESTS]);
    out->us_wait = v[ST_WAIT];
    const int64_t t0 = e->t_main_us.load();
    out->us_loop = t0 ? now_us() - t0 - v[ST_WAIT] : 0;
    out->us_forward = v[ST_FORWARD];
    qml_exec_stats_t xs;
    qml_exec_stats(e->x, &xs);
    out->us_fwd_build = xs.us_build;
    out->us_fwd_alloc = xs.us_alloc;
    out->us_fwd_inputs = xs.us_inputs;
    out->us_fwd_compute = xs.us_compute;
    out->us_fwd_logits = xs.us_logits;
    out->us_sample = v[ST_SAMPLE];
    out->us_emit = v[ST_EMIT];
    out->us_start = v[ST_START];
    out->us_start_slot = v[ST_START_SLOT];
    out->us_start_restore = v[ST_START_RESTORE];
    out->us_start_rows = v[ST_START_ROWS];
    out->us_start_log = v[ST_START_LOG];
    out->us_finish = v[ST_FINISH];
    out->us_finish_log = v[ST_FINISH_LOG];
    out->us_finish_capture = v[ST_FINISH_CAPTURE];
    out->us_repair = v[ST_REPAIR];
    out->n_repair_tokens = QML_CAST(uint64_t, v[ST_REPAIR_TOKENS]);
    out->n_repair_pending = e->n_repair.load();
    out->us_start_log_async = v[ST_START_LOG_ASYNC];
    out->us_prepare = v[ST_PREPARE];
    out->us_rig_select = v[ST_RIG_SELECT];
    out->us_rig_index = v[ST_RIG_INDEX];
    out->n_rig_injected = QML_CAST(uint64_t, v[ST_RIG_INJECTED]);
    out->n_rig_indexed = QML_CAST(uint64_t, v[ST_RIG_INDEXED]);
    qml_kv_l2_stats_t l2;
    qml_kv_l2_stats(e->l2, &l2);
    out->n_prefix_shared = QML_CAST(uint64_t, v[ST_PREFIX_SHARED]);
    out->n_prefix_stored = QML_CAST(uint64_t, v[ST_PREFIX_STORED]);
    out->n_prefix_mapped = QML_CAST(uint64_t, v[ST_PREFIX_MAPPED]);
    out->n_state_reset = QML_CAST(uint64_t, v[ST_STATE_RESET]);
    out->n_restore_by_prefill = QML_CAST(uint64_t, v[ST_RESTORE_BY_PREFILL]);
    out->n_capture_skipped = QML_CAST(uint64_t, v[ST_CAPTURE_SKIPPED]);
    out->n_answer_aligned = QML_CAST(uint64_t, v[ST_ANSWER_ALIGN]);
    out->n_logits_bad = QML_CAST(uint64_t, v[ST_LOGITS_BAD]);
    out->restore_ns_token = rate_get(e->rate_kv, 1024);
    out->prefill_ns_token = rate_get(e->rate_pf, 1024);
    out->n_l2_hits = l2.hits;
    out->n_l2_misses = l2.misses;
    out->l2_bytes = l2.bytes;
    out->store_commits = e->store ? e->store->meta_commits : 0;
    out->store_writes = e->store ? e->store->meta_writes : 0;
}

//------------------------------------------------------------
//Func : qml_engine_set_clock
//  in: e — engine; fn — unix seconds source (NULL = system clock); user — passed to fn
// out: none
//------------------------------------------------------------
void qml_engine_set_clock(qml_engine_t * e, int64_t (*fn)(void * user), void * user)
{
    std::lock_guard<std::mutex> g(e->mu);
    e->clock_fn = fn ? fn : sys_clock;
    e->clock_user = user;
}

namespace
{
// SenseNova U1.5's text-to-image prompts (SGLang t2i_generate without thinking: its generation system message; the empty
// prompt of guidance without a system part)
const char k_gen_system[] =
    "You are an image generation and editing assistant that accurately understands and executes user intent.\n\nYou support two modes:\n\n"
    "1. Think Mode:\nIf the task requires reasoning, you MUST start with a <think></think> block. Put all reasoning inside the block using "
    "plain text. DO NOT include any image tags. Keep it reasonable and directly useful for producing the final image.\n\n2. Non-Think Mode:\n"
    "If no reasoning is needed, directly produce the final image.\n\nTask Types:\n\nA. Text-to-Image Generation:\n"
    "- Generate a high-quality image based on the user's description.\n- Ensure visual clarity, semantic consistency, and completeness.\n"
    "- DO NOT introduce elements that contradict or override the user's intent.\n\nB. Image Editing:\n"
    "- Use the provided image(s) as input or reference for modification or transformation.\n"
    "- The result can be an edited image or a new image based on the reference(s).\n- Preserve all unspecified attributes unless explicitly "
    "changed.\n\nGeneral Rules:\n- For any visible text in the image, follow the language specified for the rendered text in the user's "
    "description, not the language of the prompt. If no language is specified, use the user's input language.";
const uint64_t k_gen_owner[2] = { 0x67656e2d636f6e64ull, 0x67656e2d756e636full };   // the call's slots ("gen-cond", "gen-uncond")

//------------------------------------------------------------
//Func : gen_tokens
//  in: e; text; out (out)
// out: true when tokenized (control tokens read as such)
//------------------------------------------------------------
bool gen_tokens(qml_engine * e, const std::string & text, std::vector<int32_t> & out)
{
    out.assign(text.size() + 16, 0);
    const int32_t n = qml_tokenize(e->tok, text.data(), text.size(), QML_SRC_ENGINE, 0, out.data(), QML_CAST(int32_t, out.size()));
    if (n <= 0)
        return false;
    out.resize(QML_CAST(size_t, n));
    return true;
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_gen_image
//  in: e; prompt; width, height; seed; rgb (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_engine_gen_image(qml_engine_t * e, const char * prompt, uint32_t width, uint32_t height, uint64_t seed, uint8_t ** rgb)
{
    if (rgb)
        *rgb = nullptr;
    if (!e || !e->gen)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_UNSUPPORTED), "image generation is off (qml_serve --image-gen on)");
    if (!prompt || !*prompt || !rgb || width % 32 || height % 32 || width < 256 || height < 256 || width > 2048 || height > 2048)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "image generation: a description, width and height multiples of "
                             "32 from 256 to 2048");
    std::vector<int32_t> cond, uncond;
    if (!gen_tokens(e, std::string("<|im_start|>system\n") + k_gen_system + "<|im_end|>\n<|im_start|>user\n" + prompt +
                           "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<img>", cond) ||
        !gen_tokens(e, "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<img>", uncond))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "image generation: the prompt could not be tokenized");
    const uint32_t L = (width / 32) * (height / 32);
    std::vector<uint8_t> out(QML_CAST(size_t, width) * height * 3);
    const qml_status_t r = run_on_engine(e, [&]() -> qml_status_t {
        // two slots for the call: free ones, or idle sessions evicted (their KV was captured); held as active while it runs
        req_t guard;
        int si[2] = { -1, -1 };
        qml_status_t st = QML_OK;
        for (int b = 0; b < 2 && st == QML_OK; b++)
        {
            bool resident = false;
            si[b] = pick_slot(e, k_gen_owner[b], &resident);
            if (si[b] < 0)
                st = qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_BUSY), "image generation: no two slots free of running requests");
            else
            {
                slot_t & t = e->slots[QML_CAST(size_t, si[b])];
                t.owner = k_gen_owner[b], t.active = &guard;
                st = qml_kv_pool_bind(e->pool, QML_CAST(uint32_t, si[b]), k_gen_owner[b]);
            }
        }
        const uint32_t n_rows[2] = { QML_CAST(uint32_t, cond.size()) + L, QML_CAST(uint32_t, uncond.size()) + L };
        for (int b = 0; b < 2 && st == QML_OK; b++)
        {
            kv_room(e, QML_CAST(uint32_t, si[b]), QML_CAST(uint64_t, n_rows[b]) + k_kv_pad);
            st = qml_kv_pool_reserve(e->pool, QML_CAST(uint32_t, si[b]), n_rows[b]);
        }
        if (st == QML_OK)
        {
            qml_gen_params_t gp{};
            gp.width = width, gp.height = height, gp.seed = seed;
            const uint32_t slots[2] = { QML_CAST(uint32_t, si[0]), QML_CAST(uint32_t, si[1]) };
            st = qml_gen_image(e->gen, e->x, cond.data(), QML_CAST(uint32_t, cond.size()), uncond.data(), QML_CAST(uint32_t, uncond.size()), slots, &gp, out.data(), nullptr);
        }
        for (int b = 0; b < 2; b++)
            if (si[b] >= 0)
            {
                slot_t & t = e->slots[QML_CAST(size_t, si[b])];
                qml_exec_step_wait(e->x);
                qml_kv_pool_release(e->pool, QML_CAST(uint32_t, si[b]));
                slot_reset(t);
            }
        return st;
    });
    if (r != QML_OK)
        return r;
    *rgb = QML_PTR_CAST(uint8_t *, malloc(out.size()));
    if (!*rgb)
        return QML_ERR_NO_MEMORY;
    memcpy(*rgb, out.data(), out.size());
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_embed
//  in: e; texts, lens, n; out (out); n_tokens (out, NULL allowed)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_engine_embed(qml_engine_t * e, const char * const * texts, const size_t * lens, size_t n, float * out,
                              uint64_t * n_tokens)
{
    if (!e->emb)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "no embedding model (embed_model)");
    if (!n || !texts || !lens)
        return QML_ERR_INVALID_ARG;
    if (n_tokens)
    {
        uint64_t t = 0;
        for (size_t i = 0; i < n; i++)
        {
            const int32_t k = qml_embedder_tokenize(e->emb, texts[i], lens[i], nullptr, 0);
            t += k > 0 ? QML_CAST(uint64_t, k) : 0;
        }
        *n_tokens = t;
    }
    return n == 1 ? qml_embed_text(e->emb, texts[0], lens[0], out) : qml_embed_texts(e->emb, texts, lens, n, out);
}

//------------------------------------------------------------
//Func : qml_engine_recall
//  in: e; id; query; top_k; out (out); out_n (out)
// out: QML_OK, QML_ERR_UNSUPPORTED, QML_ERR_INVALID_ARG, store errors
//------------------------------------------------------------
qml_status_t qml_engine_recall(qml_engine_t * e, const qml_identity_t * id, const char * query, uint32_t top_k, char ** out, int * out_n)
{
    *out = nullptr;
    *out_n = 0;
    if (!e->emb)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "no embedding model (embed_model)");
    if (!id || !query || !*query)
        return QML_ERR_INVALID_ARG;
    {
        std::lock_guard<std::mutex> g(e->mu);
        auto it = e->tenant_rig.find(id->tenant_id);
        if (it != e->tenant_rig.end() && !it->second)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_UNSUPPORTED), "RIG is off for the tenant");
    }
    qml_rig_params_t p = e->rig;
    p.session_only = 0;
    p.live_cut = 0;                                            // the tool: every row of other sessions, ranked alone
    p.english = QML_CAST(uint8_t, qml_rig_english(query));
    p.top_k = top_k ? std::min<uint32_t>(top_k, 20) : p.top_k;
    p.question = query;
    // the model asked for these rows: all top_k of them fit, best first. The limits of the injected block (3000 characters in
    // all, 300 of an answer) left 5-6 of 10 rows, without the best one first, and the model searched again and again
    p.ranked = 1;
    p.answer_chars = std::max<uint32_t>(p.answer_chars, 700);
    p.max_chars = std::max<uint32_t>(p.max_chars, p.top_k * 1000);
    std::vector<qml_rig_hit_t> hits(p.top_k);
    int n = 0;
    // live_min_turn 0: every row of the asking session is left out (it has them in its context)
    qml_status_t r = qml_rig_select(e->store, e->emb, e->rig_cache, id, query, 0, nullptr, 0, &p, hits.data(), &n);
    if (r != QML_OK)
        return r;
    // where each row was said: its session and turn, for reading the turns around it
    std::vector<std::string> at(QML_CAST(size_t, n));
    std::vector<const char *> places;
    for (int i = 0; i < n; i++)
    {
        qml_identity_t k = *id;
        qml_session_meta_t m;
        k.hash = hits[QML_CAST(size_t, i)].owner_hash;
        if (e->store->ops->session_get(e->store, &k, &m) == QML_OK)
            at[QML_CAST(size_t, i)] = "[chat " + std::string(m.id.session_id) + " turn " +
                                      std::to_string(hits[QML_CAST(size_t, i)].turn_no) + "] ";
        places.push_back(at[QML_CAST(size_t, i)].c_str());
    }
    p.places = places.data();
    char * block = nullptr;
    if (n > 0 && (r = qml_rig_block(e->store, hits.data(), &n, &p, &block)) != QML_OK)
        return r;
    std::string b = block ? block : "";
    free(block);
    for (const std::string & head : { std::string(qml_rig_block_header()), std::string(qml_rig_block_header_en()) })
        if (b.compare(0, head.size(), head) == 0)
            b.erase(0, head.size());
    *out = strdup(b.c_str());
    if (!*out)
        return QML_ERR_NO_MEMORY;
    *out_n = b.empty() ? 0 : n;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_tools_in_user
//  in: e
// out: 1 when the template writes the tool list into the first user message (Llama 3.x)
//------------------------------------------------------------
int qml_engine_tools_in_user(const qml_engine_t * e)
{
    std::string u;
    return e && e->tok &&
           qml_chat_tools_user_prefix(e->tok, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]", u) == QML_OK &&
           !u.empty() ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_engine_rig_per_chat
//  in: e
// out: 1 = RIG per chat with an embedding model
//------------------------------------------------------------
int qml_engine_rig_per_chat(const qml_engine_t * e)
{
    return e->emb && e->rig.session_only ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_engine_embed_dim
//  in: e
// out: vector size, 0 = no embedding model
//------------------------------------------------------------
uint32_t qml_engine_embed_dim(const qml_engine_t * e)
{
    return e->emb ? qml_embedder_dim(e->emb) : 0;
}

//------------------------------------------------------------
//Func : qml_engine_max_ctx
//  in: e
// out: max_ctx
//------------------------------------------------------------
uint32_t qml_engine_max_ctx(const qml_engine_t * e)
{
    return e->max_ctx;
}

//------------------------------------------------------------
//Func : qml_engine_model
//  in: e — engine
// out: the loaded model
//------------------------------------------------------------
const qml_model_base_t * qml_engine_model(const qml_engine_t * e)
{
    return e ? e->model : nullptr;
}

//------------------------------------------------------------
//Func : qml_engine_gen_think
//  in: e — engine
// out: qml_template_gen_think of its tokenizer
//------------------------------------------------------------
int qml_engine_gen_think(const qml_engine_t * e)
{
    return e->tok ? qml_template_gen_think(e->tok) : 0;
}

//------------------------------------------------------------
//Func : qml_engine_think_off
//  in: e — engine
// out: qml_template_think_off of its tokenizer ("" without one)
//------------------------------------------------------------
const char * qml_engine_think_off(const qml_engine_t * e)
{
    return e->tok ? qml_template_think_off(e->tok) : "";
}

//------------------------------------------------------------
//Func : qml_engine_template_tools
//  in: e — engine
// out: qml_template_tools of its tokenizer (0 without one)
//------------------------------------------------------------
int qml_engine_template_tools(const qml_engine_t * e)
{
    return e->tok ? qml_template_tools(e->tok) : 0;
}

//------------------------------------------------------------
//Func : qml_engine_chat
//  in: e — engine
// out: chat format spec of its tokenizer, NULL without one
//------------------------------------------------------------
const qml_chat_spec * qml_engine_chat(const qml_engine_t * e)
{
    return e->tok ? qml_tokenizer_chat(e->tok) : nullptr;
}

//------------------------------------------------------------
//Func : qml_engine_call_syntax
//  in: e — engine
// out: the tool call syntax of its tokenizer, NULL without one
//------------------------------------------------------------
const qml_call_syntax * qml_engine_call_syntax(const qml_engine_t * e)
{
    return e->tok ? qml_tokenizer_call_syntax(e->tok) : nullptr;
}

//------------------------------------------------------------
//Func : qml_engine_think_vars
//  in: e — engine
// out: qml_template_think_vars of its tokenizer
//------------------------------------------------------------
int qml_engine_think_vars(const qml_engine_t * e)
{
    return e->tok ? qml_template_think_vars(e->tok) : 0;
}

//------------------------------------------------------------
//Func : qml_engine_think_open
//  in: e — engine; think
// out: qml_template_think_open of its tokenizer
//------------------------------------------------------------
int qml_engine_think_open(const qml_engine_t * e, int think)
{
    return e->tok ? qml_template_think_open(e->tok, think) : 0;
}

//------------------------------------------------------------
//Func : qml_engine_telemetry
//  in: e — engine
// out: telemetry tables
//------------------------------------------------------------
qml_telemetry_t * qml_engine_telemetry(qml_engine_t * e)
{
    return e->tm;
}

//------------------------------------------------------------
//Func : qml_engine_bus
//  in: e — engine
// out: its topic registry (owned by the engine)
//------------------------------------------------------------
qml_bus_t * qml_engine_bus(qml_engine_t * e)
{
    return e->bus;
}

//------------------------------------------------------------
//Func : qml_engine_store
//  in: e — engine
// out: store
//------------------------------------------------------------
qml_store_t * qml_engine_store(qml_engine_t * e)
{
    return e->store;
}

//------------------------------------------------------------
//Func : qml_engine_tenant_policy_put
//  in: e; who; p
// out: QML_OK, QML_ERR_DENIED, store errors
//------------------------------------------------------------
qml_status_t qml_engine_tenant_policy_put(qml_engine_t * e, const qml_principal_t * who, const qml_tenant_policy_t * p)
{
    if (!(who->role == QML_PRINCIPAL_ROOT || (who->role == QML_PRINCIPAL_TENANT && !strcmp(who->tenant_id, p->tenant_id))))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TENANT, QML_E_DENIED), "tenant policy of %s: tenant admin or root", p->tenant_id);
    const qml_status_t r = e->store->ops->tenant_put(e->store, p);
    if (r == QML_OK)
    {
        std::lock_guard<std::mutex> g(e->mu);
        e->tenants_known.erase(p->tenant_id);              // read again on the tenant's next request
    }
    return r;
}

//------------------------------------------------------------
//Func : qml_engine_encryption
//  in: e
// out: 1 when a KEK is loaded
//------------------------------------------------------------
int qml_engine_encryption(const qml_engine_t * e)
{
    return e->kr ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_engine_knowledge
//  in: e — engine
// out: reference data module, NULL when off
//------------------------------------------------------------
qml_knowledge_t * qml_engine_knowledge(qml_engine_t * e)
{
    return e->kn;
}

//------------------------------------------------------------
//Func : qml_engine_tool_gate
//  in: e — engine
// out: tool gateway, NULL when off
//------------------------------------------------------------
qml_tool_gate_t * qml_engine_tool_gate(qml_engine_t * e)
{
    return e->tg;
}

//------------------------------------------------------------
//Func : qml_engine_attachments
//  in: e — engine
// out: attachment store, NULL when off
//------------------------------------------------------------
qml_attach_t * qml_engine_attachments(qml_engine_t * e)
{
    return e->att;
}

//------------------------------------------------------------
//Func : qml_engine_shared_sessions
//  in: e — engine
// out: shared session store, NULL when off
//------------------------------------------------------------
qml_ss_store_t * qml_engine_shared_sessions(qml_engine_t * e)
{
    return e->shared;
}

//------------------------------------------------------------
//Func : qml_engine_load
//  in: e — engine; out (out)
// out: none
//------------------------------------------------------------
void qml_engine_load(qml_engine_t * e, qml_engine_load_t * out)
{
    memset(out, 0, sizeof *out);
    out->t_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    out->slots_total = e->p.n_slots;
    out->background_max = e->p.max_background ? e->p.max_background : std::max<uint32_t>(1, e->p.n_slots / 4);
    out->ctx = qml_engine_max_ctx(e);
    {
        std::lock_guard<std::mutex> g(e->mu);
        out->draining = e->accepting ? 0 : 1;
        qml_sched_counts(e->sched, &out->queued, &out->slots_busy);
        qml_sched_counts_background(e->sched, &out->background_queued, &out->background_running);
    }
    qml_kv_pool_stats_t ps;
    qml_kv_pool_stats(e->pool, &ps);
    out->kv_chunks_total = ps.chunks_total;
    out->kv_chunks_free = ps.chunks_free;
    if (e->be && e->be->kind == QML_BACKEND_CUDA && e->be->ops && e->be->ops->device_info)
    {
        qml_device_info_t di;
        if (e->be->ops->device_info(e->be, &di) == QML_OK)
        {
            out->gpu_mem_total = di.mem_total;
            out->gpu_mem_used = di.mem_total - di.mem_free;
        }
    }
}

//------------------------------------------------------------
//Func : qml_control_start
//  in: engine — engine
// out: QML_OK
//------------------------------------------------------------
qml_status_t qml_control_start(struct qml_engine * e)
{
    if (e->ctl_th.joinable())
        return QML_OK;
    e->ctl_stop.store(false);
    e->ctl_th = std::thread(ctl_main, e);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_control_stop
//  in: engine — engine
// out: none
//------------------------------------------------------------
void qml_control_stop(struct qml_engine * e)
{
    if (!e || !e->ctl_th.joinable())
        return;
    e->ctl_stop.store(true);
    e->ctl_cv.notify_all();
    e->ctl_th.join();
}

//------------------------------------------------------------
//Func : qml_control_submit
//  in: store; cmd; out_id (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_control_submit(struct qml_store * store, qml_control_cmd_t * cmd, int64_t * out_id)
{
    if (cmd->target.tenant_id[0])
        cmd->target.hash = qml_identity_hash(&cmd->target);
    qml_status_t r = store->ops->control_post(store, cmd);
    if (r == QML_OK && out_id)
        *out_id = cmd->cmd_id;
    return r;
}

//------------------------------------------------------------
//Func : qml_control_wait
//  in: store; cmd_id; timeout_ms; out (out)
// out: QML_OK, QML_TIMEOUT, QML_ERR_NOT_FOUND
//------------------------------------------------------------
qml_status_t qml_control_wait(struct qml_store * store, int64_t cmd_id, int32_t timeout_ms, qml_control_cmd_t * out)
{
    const int64_t until = now_us() + QML_CAST(int64_t, timeout_ms) * 1000;
    for (;;)
    {
        qml_status_t r = store->ops->control_get(store, cmd_id, out);
        if (r != QML_OK)
            return r;
        if (out->status == QML_CMD_DONE || out->status == QML_CMD_FAILED)
            return QML_OK;
        if (now_us() >= until)
            return QML_TIMEOUT;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

namespace
{
//------------------------------------------------------------
//Type : split_ctx_t — export callback and archived flag for qml_chat_split_turns
//------------------------------------------------------------
struct split_ctx_t
{
    void   (*fn)(void * user, const qml_turn_text_t * t);
    void *   user;
    uint8_t  archived;
};

//------------------------------------------------------------
//Func : split_cb
//  in: user — split_ctx_t; role; s, n — content
// out: none
//------------------------------------------------------------
void split_cb(void * user, uint8_t role, const char * s, size_t n)
{
    const split_ctx_t * c = QML_PTR_CAST(const split_ctx_t *, user);
    const std::string text(s, n);
    qml_turn_text_t t = { role, c->archived, text.c_str() };
    c->fn(c->user, &t);
}

//------------------------------------------------------------
//Func : turn_images
//  in: e; owner — session hash; turn — stored turn
// out: the attachment ids of the turn's image blocks, in order (store images: the k-th image of a turn is its k-th row)
//------------------------------------------------------------
std::vector<std::string> turn_images(const qml_engine * e, uint64_t owner, int64_t turn)
{
    std::vector<std::string> out;
    if (!e->store->ops->images)
        return out;
    const int k_max = 4096;
    std::vector<int64_t> t(k_max), row0(k_max);
    std::vector<uint32_t> nr(k_max), nx(k_max), ny(k_max);
    std::vector<char *> att(k_max, nullptr);
    int n = 0;
    e->store->ops->images(e->store, owner, k_max, t.data(), row0.data(), nr.data(), nx.data(), ny.data(), att.data(), &n);
    for (int i = 0; i < n; i++)
    {
        if (t[QML_CAST(size_t, i)] == turn && att[QML_CAST(size_t, i)])
            out.emplace_back(att[QML_CAST(size_t, i)]);
        free(att[QML_CAST(size_t, i)]);
    }
    return out;
}

//------------------------------------------------------------
//Func : each_turn
//rows rendered with their template markers, split into turns
//  in: e; rows; archived; fn, user
// out: none
//------------------------------------------------------------
void each_turn(const qml_engine * e, const std::vector<qml_token_rec_t> & rows, uint8_t archived,
               void (*fn)(void * user, const qml_turn_text_t * t), void * user, uint64_t owner = 0)
{
    std::string text, last_att;
    std::vector<std::string> atts;                             // the turn's images in order (read at its first image block)
    bool read_atts = false;
    uint32_t kb = 0;
    char piece[512];
    for (size_t i = 0; i < rows.size(); i++)
    {
        const auto & r = rows[i];
        // an image's rows are no text: the place rows of its block (QML_TOK_IMAGE) and the markers around the block
        // (<|vision_start|> / <|vision_end|>, <|image> / <image|>) stay out of the turn's text (a page showed
        // "<|image|>" a thousand times for a picture). With the session known (owner), the block's place holds
        // "\x1e" attachment id "\x1f" (as qml_request_t.images in a request's texts): the server gives it as a file part
        // of the message. The blocks of one attachment in a row (tiles, a video's frame pairs) are one mark
        if (r.flags & QML_TOK_IMAGE)
        {
            if (owner && (i == 0 || !(rows[i - 1].flags & QML_TOK_IMAGE)))
            {
                if (!read_atts)
                    atts = turn_images(e, owner, r.turn_no), read_atts = true;
                const std::string att = kb < atts.size() ? atts[kb] : std::string();
                kb++;
                if (!att.empty() && att != last_att)
                    text += "\x1e" + att + "\x1f";
                last_att = att;
            }
            continue;
        }
        if (e->img_start >= 0 && r.token_id == e->img_start && i + 1 < rows.size() && (rows[i + 1].flags & QML_TOK_IMAGE))
            continue;
        if (e->img_end >= 0 && r.token_id == e->img_end && i > 0 && (rows[i - 1].flags & QML_TOK_IMAGE))
            continue;
        const int32_t k = qml_token_piece(e->tok, r.token_id, 1, piece, sizeof piece);
        if (k > 0)
            text.append(piece, QML_CAST(size_t, k));
    }
    split_ctx_t c = { fn, user, archived };
    // formats outside the built-in list split by the chat format's own role heads (a new model needs no code)
    qml_turn_marks_t marks;
    const bool has_marks = qml_tokenizer_turn_marks(e->tok, &marks);
    qml_chat_split_turns_marks(text.c_str(), has_marks ? &marks : nullptr, split_cb, &c);
}

//------------------------------------------------------------
//Func : each_stored_turn
//each stored turn's rows (one turn number) split alone, in order: the list entries map to stored turns (the whole
//text can split otherwise, e.g. a Gemma system part left open before an answer whose question TAWT archived)
//  in: e; rows; archived; fn, user
// out: none
//------------------------------------------------------------
void each_stored_turn(const qml_engine * e, const std::vector<qml_token_rec_t> & rows, uint8_t archived,
                      void (*fn)(void * user, const qml_turn_text_t * t), void * user, uint64_t owner = 0)
{
    for (size_t i = 0; i < rows.size();)
    {
        size_t j = i + 1;
        while (j < rows.size() && rows[j].turn_no == rows[i].turn_no)
            j++;
        if (!(rows[i].flags & QML_TOK_RECALLED))                // a recalled copy is not a turn of the conversation
            each_turn(e, std::vector<qml_token_rec_t>(rows.begin() + QML_CAST(std::ptrdiff_t, i), rows.begin() + QML_CAST(std::ptrdiff_t, j)), archived,
                      fn, user, owner);
        i = j;
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_export_turns
//  in: e; who; id; fn, user
// out: QML_OK, QML_ERR_DENIED, store errors
//------------------------------------------------------------
qml_status_t qml_engine_export_turns(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in,
                                     void (*fn)(void * user, const qml_turn_text_t * t), void * user)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    qml_token_rec_t * recs = nullptr;
    size_t n = 0;
    qml_status_t r = e->store->ops->archive_read(e->store, &id, &recs, &n);
    if (r != QML_OK)
        return r;
    std::vector<qml_token_rec_t> arch(recs, recs + n);
    free(recs);
    if ((r = e->store->ops->log_read(e->store, &id, &recs, &n)) != QML_OK)
        return r;
    std::vector<qml_token_rec_t> live(recs, recs + n);
    free(recs);
    each_stored_turn(e, arch, 1, fn, user);
    each_stored_turn(e, live, 0, fn, user);
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : count_turn
//  in: user — size_t counter; t — unused
// out: none
//------------------------------------------------------------
void count_turn(void * user, const qml_turn_text_t * t)
{
    (void) t;
    (*QML_PTR_CAST(size_t *, user))++;
}

//------------------------------------------------------------
//Func : turns_of_list
//the stored turn of every entry of qml_engine_export_turns' list (each_stored_turn: archive first)
//  in: e; arch, live — rows; out (out) — turn number per list entry
// out: none
//------------------------------------------------------------
void turns_of_list(const qml_engine * e, const std::vector<qml_token_rec_t> & arch, const std::vector<qml_token_rec_t> & live,
                   std::vector<int64_t> & out)
{
    out.clear();
    for (const auto * v : { &arch, &live })
        for (size_t i = 0; i < v->size();)
        {
            size_t j = i + 1;
            while (j < v->size() && (*v)[j].turn_no == (*v)[i].turn_no)
                j++;
            size_t k = 0;
            if (!((*v)[i].flags & QML_TOK_RECALLED))
                each_turn(e, std::vector<qml_token_rec_t>(v->begin() + QML_CAST(std::ptrdiff_t, i), v->begin() + QML_CAST(std::ptrdiff_t, j)), 0,
                          count_turn, &k);
            out.insert(out.end(), k, (*v)[i].turn_no);
            i = j;
        }
}

//------------------------------------------------------------
//Type : piece_list_t — the turns one stored turn's rows split into (role, text)
//------------------------------------------------------------
struct piece_list_t
{
    std::vector<std::pair<uint8_t, std::string>> v;
};

//------------------------------------------------------------
//Func : piece_cb
//  in: user — piece_list_t; t — one turn
// out: none
//------------------------------------------------------------
void piece_cb(void * user, const qml_turn_text_t * t)
{
    (QML_PTR_CAST(piece_list_t *, user))->v.emplace_back(t->role, t->text);
}

//------------------------------------------------------------
//Func : utf8_head
//  in: t — text; max — bytes
// out: t without leading white space, cut to at most max bytes at a character boundary
//------------------------------------------------------------
std::string utf8_head(const std::string & t, size_t max)
{
    size_t a = 0;
    while (a < t.size() && isspace(QML_CAST(unsigned char, t[a])))
        a++;
    size_t b = std::min(t.size(), a + max);
    while (b > a && b < t.size() && (QML_CAST(unsigned char, t[b]) & 0xC0) == 0x80)
        b--;
    return t.substr(a, b - a);
}

//------------------------------------------------------------
//Func : forget_copies
//records blocks (RIG) injected into the session that carry a forgotten exchange: their turn and the engine's reply
//after it are forgotten too (the block was copied from the forgotten exchange's memory row). A block line is
//"- [date] user: <question> / assistant: <answer>"; a block copies an exchange when one of its lines holds the head of
//the question and, when the exchange has an answer, the head of one of its answers. A forgotten block is a copy, not
//a source: it takes only its own reply along, never the other blocks (they all start with the same header)
//  in: e; arch, live — rows; turns (in/out) — forgotten turns, the blocks' turns added
// out: none
//------------------------------------------------------------
void forget_copies(const qml_engine * e, const std::vector<qml_token_rec_t> & arch, const std::vector<qml_token_rec_t> & live,
                   std::vector<int64_t> & turns)
{
    struct group_t
    {
        int64_t      turn;
        piece_list_t p;
        bool         block = false;                           // a records block (user turn starting with a block header)
        bool         recalled = false;                        // a recalled copy of an archived turn (turn mode)
    };
    const std::string heads[] = { utf8_head(qml_rig_block_header(), 24), utf8_head(qml_rig_block_header_en(), 24),
                                  utf8_head(qml_rig_block_header_in_context(0), 24), utf8_head(qml_rig_block_header_in_context(1), 24) };
    std::vector<group_t> g;
    for (const auto * v : { &arch, &live })
        for (size_t i = 0; i < v->size();)
        {
            size_t j = i + 1;
            while (j < v->size() && (*v)[j].turn_no == (*v)[i].turn_no)
                j++;
            group_t x;
            x.turn = (*v)[i].turn_no;
            x.recalled = ((*v)[i].flags & QML_TOK_RECALLED) != 0;
            each_turn(e, std::vector<qml_token_rec_t>(v->begin() + QML_CAST(std::ptrdiff_t, i), v->begin() + QML_CAST(std::ptrdiff_t, j)), 0, piece_cb,
                      &x.p);
            for (const auto & pc : x.p.v)
                for (const std::string & h : heads)
                    x.block = x.block || (pc.first == QML_TURN_USER && utf8_head(pc.second, h.size()) == h);
            g.push_back(std::move(x));
            i = j;
        }
    auto forgotten = [&](int64_t t) { return std::find(turns.begin(), turns.end(), t) != turns.end(); };
    auto reply_of = [&](size_t i) {                           // the engine's short reply after block i
        if (i + 1 < g.size() && !g[i + 1].block && !g[i + 1].p.v.empty() && g[i + 1].p.v[0].first == QML_TURN_ASSISTANT &&
            !forgotten(g[i + 1].turn))
            turns.push_back(g[i + 1].turn);
    };
    // the forgotten exchanges as a block would show them: the question's head and the heads of the answers
    // (reasoning left out, as the memory row holds the answer)
    struct needle_t
    {
        std::string              user;
        std::vector<std::string> answers;
    };
    // the recalled copies a forgotten question was answered with (RIG turn mode puts them right before it): they came in for
    // that turn and go with it (a memory test: kept, they piled up question after question, 5,697 -> 6,568 tokens
    // of context and a longer prefill on every restore)
    for (size_t i = 0; i < g.size(); i++)
        if (forgotten(g[i].turn) && !g[i].recalled && !g[i].block)
            for (size_t j = i; j > 0 && g[j - 1].recalled && !forgotten(g[j - 1].turn); j--)
                turns.push_back(g[j - 1].turn);
    std::vector<needle_t> needles;
    const size_t n_forgot = turns.size();
    for (size_t i = 0; i < g.size(); i++)
    {
        if (!forgotten(g[i].turn))
            continue;
        if (g[i].block || g[i].recalled)
        {
            if (std::find(turns.begin(), turns.begin() + QML_CAST(std::ptrdiff_t, n_forgot), g[i].turn) != turns.begin() + QML_CAST(std::ptrdiff_t, n_forgot))
                reply_of(i);
            continue;
        }
        needle_t nd;
        for (const auto & pc : g[i].p.v)
            if (pc.first == QML_TURN_USER && nd.user.empty())
                nd.user = utf8_head(pc.second, 64);
            else if (pc.first == QML_TURN_ASSISTANT)
            {
                std::string content, reasoning;
                qml_chat_answer_split(pc.second.data(), pc.second.size(), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
                std::string h = utf8_head(content, 32);
                while (!h.empty() && isspace(QML_CAST(unsigned char, h.back())))
                    h.pop_back();
                if (h.size() >= 4)
                    nd.answers.push_back(h);
            }
        while (!nd.user.empty() && isspace(QML_CAST(unsigned char, nd.user.back())))
            nd.user.pop_back();
        if (nd.user.size() >= 4)
            needles.push_back(std::move(nd));
    }
    if (needles.empty())
        return;
    for (size_t i = 0; i < g.size(); i++)
    {
        if (!(g[i].block || g[i].recalled) || forgotten(g[i].turn))
            continue;
        bool copy = false;
        for (const auto & pc : g[i].p.v)
        {
            if (pc.first != QML_TURN_USER)
                continue;
            if (g[i].recalled)
            {
                // a recalled user turn is the forgotten question itself; its reply (the next recalled group) goes with it
                for (const auto & nd : needles)
                    copy = copy || utf8_head(pc.second, nd.user.size()) == nd.user;
                continue;
            }
            for (const auto & nd : needles)
                for (size_t at = pc.second.find(" user: " + nd.user); !copy && at != std::string::npos;
                     at = pc.second.find(" user: " + nd.user, at + 1))
                {
                    const size_t end = pc.second.find('\n', at);
                    const std::string line = pc.second.substr(at, end == std::string::npos ? std::string::npos : end - at);
                    copy = nd.answers.empty();
                    for (const auto & a : nd.answers)
                        copy = copy || line.find(" / assistant: " + a) != std::string::npos;
                }
        }
        if (!copy)
            continue;
        turns.push_back(g[i].turn);
        reply_of(i);
    }
}

//------------------------------------------------------------
//Func : forget_text_cb
//qml_forget_text_fn: archive search text of a turn, as a TAWT cut writes it (control tokens left out, valid UTF-8)
//  in: user — engine; rows, n; out (out) — malloc'd text
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t forget_text_cb(void * user, const qml_token_rec_t * rows, size_t n, char ** out)
{
    const qml_engine * e = QML_PTR_CAST(const qml_engine *, user);
    std::string raw, text;
    char piece[512];
    for (size_t i = 0; i < n; i++)
    {
        const int32_t k = qml_token_piece(e->tok, rows[i].token_id, 0, piece, sizeof piece);
        if (k > 0)
            raw.append(piece, QML_CAST(size_t, k));
    }
    qml_utf8_sanitize(QML_PTR_CAST(const uint8_t *, raw.data()), raw.size(), text);
    *out = strdup(text.c_str());
    return *out ? QML_OK : QML_ERR_NO_MEMORY;
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_kv_import
//  in: e; who; dst_in, src_in; turn_first, turn_last; tokens_mode; out (out)
// out: status (see qml_engine.h)
//------------------------------------------------------------
qml_status_t qml_engine_kv_import(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dst_in,
                                  const qml_identity_t * src_in, int64_t turn_first, int64_t turn_last, int tokens_mode,
                                  qml_kv_import_t * out)
{
    memset(out, 0, sizeof *out);
    qml_identity_t dst = *dst_in, src = *src_in;
    dst.hash = qml_identity_hash(&dst);
    src.hash = qml_identity_hash(&src);
    if (qml_engine_authorize(who, &dst) != QML_OK || qml_engine_authorize(who, &src) != QML_OK)
        return QML_ERR_DENIED;
    if (dst.hash == src.hash)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "kv-import: the same session");
    if (!tokens_mode)
    {
        // rows move between slots by copy and a K rotation: no recurrent states, no ring, K in F16 (qml_exec_shift_k)
        if (qml_exec_state_bytes(e->x))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_UNSUPPORTED),
                                 "kv-import: the model has recurrent layers (their state is not per row); use mode tokens");
        if (e->model->hparams.n_swa && e->model->hparams.swa_ring)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_UNSUPPORTED),
                                 "kv-import: sliding-window layers keep a ring; use mode tokens");
        if (e->p.kv_dtype_k != QML_DTYPE_F16)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_UNSUPPORTED), "kv-import: K is not F16; use mode tokens");
    }
    const int64_t t0 = now_us();
    return run_on_engine(e, [&]() -> qml_status_t {
        // both sessions resident; the one loaded first is held while the other is placed (no eviction of it)
        req_t guard;
        auto load = [&](const qml_identity_t & id, int * out_i) -> qml_status_t {
            int i = resident_slot_index(e, id.hash);
            if (i >= 0 && answer_ahead_drop(e, e->slots[QML_CAST(size_t, i)]))
                i = -1;
            if (i >= 0)
            {
                if (e->slots[QML_CAST(size_t, i)].active)
                    return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_BUSY), "session %s has a running request", id.session_id);
                *out_i = i;
                return QML_OK;
            }
            bool resident = false;
            i = pick_slot(e, id.hash, &resident);
            if (i < 0)
                return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_BUSY), "kv-import: no idle slot");
            req_t * q = new (std::nothrow) req_t;
            if (!q)
                return QML_ERR_NO_MEMORY;
            q->id = id;
            q->internal = true;
            memset(&q->res, 0, sizeof q->res);
            slot_t & t = e->slots[QML_CAST(size_t, i)];
            const qml_status_t r = restore_slot(e, t, q, false);
            delete q;
            if (r != QML_OK)
            {
                slot_evict(e, t, t.owner != 0);
                return r;
            }
            t.last_use_us = now_us();
            *out_i = i;
            return QML_OK;
        };
        int si = -1, di = -1;
        qml_status_t r = load(src, &si);
        if (r != QML_OK)
            return r;
        e->slots[QML_CAST(size_t, si)].active = &guard;
        r = load(dst, &di);
        e->slots[QML_CAST(size_t, si)].active = nullptr;
        if (r != QML_OK)
            return r;
        slot_t & S = e->slots[QML_CAST(size_t, si)];
        slot_t & D = e->slots[QML_CAST(size_t, di)];
        if (S.repair || D.repair || S.n_kv != S.rows.size() || D.n_kv != D.rows.size())
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_BUSY), "kv-import: a session's KV is being repaired");
        // the source rows: after its system part, the chosen turns, from a turn start
        const uint32_t P = prefix_rows(S.rows);
        uint32_t r0 = QML_CAST(uint32_t, S.rows.size()), r1 = r0;
        for (uint32_t k = P; k < S.rows.size(); k++)
        {
            const int64_t tn = S.rows[k].turn_no;
            const bool in = (turn_first < 0 || tn >= turn_first) && (turn_last < 0 || tn <= turn_last);
            if (in && r0 == S.rows.size())
                r0 = k;
            if (in)
                r1 = k + 1;
        }
        while (r0 < r1 && !(S.rows[r0].flags & QML_TOK_TURN_START))
            r0++;
        if (r0 >= r1)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "kv-import: no rows of the source in turns %lld..%lld",
                                 QML_CAST(long long, turn_first), QML_CAST(long long, turn_last));
        const uint32_t L = r1 - r0, n = QML_CAST(uint32_t, D.rows.size());
        if (n + L + 2 + e->close_suffix.size() > e->max_ctx)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SCHED, QML_E_TOO_LARGE), "kv-import: %u + %u rows > max_ctx %u", n, L, e->max_ctx);
        // the rows as the target holds them: its next turn numbers, positions after its last row
        std::vector<qml_token_rec_t> rows(S.rows.begin() + r0, S.rows.begin() + r1);
        const int64_t base = S.rows[r0].turn_no;
        for (uint32_t k = 0; k < L; k++)
        {
            rows[k].pos = QML_CAST(int32_t, n + k);
            rows[k].turn_no = D.last_turn + 1 + (rows[k].turn_no - base);
            if (!tokens_mode)
                rows[k].flags |= QML_TOK_KV_IMPORTED;
        }
        const uint32_t dslot = QML_CAST(uint32_t, di), sslot = QML_CAST(uint32_t, si);
        if (!tokens_mode)
        {
            S.active = &guard;                                   // not evicted for room
            kv_room(e, dslot, QML_CAST(uint64_t, n) + L + k_kv_pad);
            S.active = nullptr;
            r = qml_kv_pool_reserve(e->pool, dslot, n + L);
            if (r != QML_OK)
                return r;
            qml_kv_pool_stats_t ps;
            qml_kv_pool_stats(e->pool, &ps);
            std::vector<uint8_t> buf(QML_CAST(size_t, L) * ps.token_stride);
            r = qml_kv_pool_copy_out(e->pool, sslot, r0, L, buf.data(), nullptr);
            if (r == QML_OK)
                r = qml_kv_pool_copy_in(e->pool, dslot, n, L, buf.data(), nullptr);
            if (r == QML_OK && QML_CAST(int32_t, n) != QML_CAST(int32_t, r0))
                r = qml_exec_shift_k(e->x, dslot, n, L, QML_CAST(int32_t, n) - QML_CAST(int32_t, r0));
            if (r != QML_OK)
                return r;
        }
        r = append_rows(e, D, rows.data(), rows.size());
        if (r != QML_OK)
            return r;
        D.last_turn = rows.back().turn_no;
        if (!tokens_mode)
        {
            D.n_kv = n + L;
            qml_kv_pool_set_used(e->pool, dslot, D.n_kv);
            capture_slot(e, D, dslot, 1, true);                  // a restore gives the imported KV back
            r = qml_persist_flush(e->per, D.owner);
            if (r != QML_OK)
                return r;
        }
        D.last_use_us = now_us();
        out->rows = L;
        out->at = QML_CAST(int32_t, n);
        out->turn_first = base;
        out->turn_last = S.rows[r1 - 1].turn_no;
        out->ms = QML_CAST(double, now_us() - t0) / 1000.0;
        qml_log(QML_LOG_INFO, "engine", "kv-import: %u rows of %s (turns %lld..%lld) to %s at %u, %s, %.1f ms", L, src.session_id,
                QML_CAST(long long, out->turn_first), QML_CAST(long long, out->turn_last), dst.session_id, n, tokens_mode ? "tokens" : "KV", out->ms);
        return QML_OK;
    });
}

//------------------------------------------------------------
//Func : qml_engine_session_tokens
//  in: e; who; id_in; out (out), n (out)
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t qml_engine_session_tokens(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in, int32_t ** out,
                                       size_t * n)
{
    *out = nullptr;
    *n = 0;
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    std::vector<int32_t> ids;
    const qml_status_t r = run_on_engine(e, [&]() -> qml_status_t {
        const int i = resident_slot_index(e, id.hash);
        if (i >= 0)
        {
            for (const qml_token_rec_t & x : e->slots[QML_CAST(size_t, i)].rows)
                ids.push_back(x.token_id);
            return QML_OK;
        }
        qml_session_meta_t meta;
        qml_status_t k = e->store->ops->session_get(e->store, &id, &meta);
        if (k != QML_OK)
            return k;
        qml_token_rec_t * recs = nullptr;
        size_t nr = 0;
        if ((k = e->store->ops->log_read(e->store, &id, &recs, &nr)) == QML_OK)
            for (size_t j = 0; j < nr; j++)
                ids.push_back(recs[j].token_id);
        free(recs);
        return k;
    });
    if (r != QML_OK)
        return r;
    *out = QML_PTR_CAST(int32_t *, malloc(sizeof(int32_t) * std::max<size_t>(ids.size(), 1)));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    if (!ids.empty())
        memcpy(*out, ids.data(), sizeof(int32_t) * ids.size());
    *n = ids.size();
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : wait_commit
//waits while the session's request that has replied still commits (log, KV capture, the index after the reply): its slot
//stays active until then (reply_early), and a session edit sent right after the reply (forget, truncate) was refused as
//BUSY. PostgreSQL commits take longer: a forget right after the reply got 409
//  in: e; hash — session; limit_ms
// out: none (a request still generating, or the limit, is left to the caller's BUSY)
//------------------------------------------------------------
void wait_commit(qml_engine * e, uint64_t hash, int limit_ms)
{
    for (int t = 0; t < limit_ms; t += 5)
    {
        bool committing = false;
        const qml_status_t r = run_on_engine(e, [&]() -> qml_status_t {
            const int i = resident_slot_index(e, hash);
            const slot_t * s = i >= 0 ? &e->slots[QML_CAST(size_t, i)] : nullptr;
            committing = s && s->active && s->active->replied;
            return QML_OK;
        });
        if (r != QML_OK || !committing)
            return;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_session_truncate
//  in: e; who; id_in; n_keep
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t qml_engine_session_truncate(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in, uint32_t n_keep)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    kn_forget(e, id.hash);
    wait_commit(e, id.hash, 30000);
    return run_on_engine(e, [&]() -> qml_status_t {
        const int i = resident_slot_index(e, id.hash);
        slot_t * s = i >= 0 ? &e->slots[QML_CAST(size_t, i)] : nullptr;
        if (s && s->active)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_BUSY), "session %s has a running request", id.session_id);
        if (s && n_keep >= s->rows.size())
            return QML_OK;
        // the store lock: the resident slot's (it leaves the slot, its KV captured), an unlock not yet run, or taken now
        int64_t epoch = 0;
        if (s)
        {
            qml_persist_flush(e->per, s->owner);
            epoch = s->epoch;
            slot_evict(e, *s, false);
        }
        else
        {
            bool deferred = false;
            {
                std::unique_lock<std::mutex> g(e->mu);
                unlock_wait(e, g, id.hash);
                auto it = e->unlocks.find(id.hash);
                if (it != e->unlocks.end())
                {
                    epoch = it->second.second;
                    e->unlocks.erase(it);
                    deferred = true;
                }
            }
            if (deferred)
                qml_persist_flush(e->per, id.hash);
            else
            {
                qml_status_t k = e->store->ops->session_lock(e->store, &id, e->node_id, getpid(), &epoch);
                if (k != QML_OK)
                    return k;
            }
        }
        qml_session_meta_t meta;
        qml_status_t k = e->store->ops->session_get(e->store, &id, &meta);
        // KV segments from n_keep on go STALE (as forget does): the next request restores the ones before it and
        // computes the rest; left as they were they no longer matched the log and the whole session was computed
        // again (8,049 tokens after the log differed near its end)
        if (k == QML_OK && QML_CAST(uint64_t, n_keep) < QML_CAST(uint64_t, meta.n_tokens))
            k = e->store->ops->seg_mark_stale(e->store, id.hash, epoch, QML_CAST(int32_t, n_keep));
        if (k == QML_OK && QML_CAST(uint64_t, n_keep) < QML_CAST(uint64_t, meta.n_tokens))
            k = e->store->ops->log_rewind(e->store, &id, epoch, QML_CAST(int32_t, n_keep));
        qml_kv_l2_drop(e->l2, id.hash);
        e->store->ops->session_unlock(e->store, &id, epoch);
        return k;
    });
}

namespace
{
//------------------------------------------------------------
//Func : forget_run
//qml_engine_forget_turns and qml_engine_forget_messages: the turns given as indices of the export list or as stored
//turn numbers
//  in: e; who; id_in; idx, n — export list indices (tn NULL) or tn — stored turn numbers (n of them)
//  in: out_from_pos (out, may be NULL)
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t forget_run(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in, const uint32_t * idx,
                        const int64_t * tn, size_t n, int32_t * out_from_pos)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    if (!n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "forget: no turns");
    kn_forget(e, id.hash);
    wait_commit(e, id.hash, 30000);
    int32_t from = -1;
    qml_status_t r = run_on_engine(e, [&]() -> qml_status_t {
        const int i = resident_slot_index(e, id.hash);
        slot_t * s = i >= 0 ? &e->slots[QML_CAST(size_t, i)] : nullptr;
        if (s && s->active)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_BUSY), "session %s has a running request", id.session_id);
        // the store lock: the resident slot's (its KV goes, the lock stays ours), an unlock not yet run, or taken now
        int64_t epoch = 0;
        if (s)
        {
            qml_persist_flush(e->per, s->owner);              // captures planned on the old rows first
            epoch = s->epoch;
            slot_evict(e, *s, false);
        }
        else
        {
            bool deferred = false;
            {
                std::unique_lock<std::mutex> g(e->mu);
                unlock_wait(e, g, id.hash);
                auto it = e->unlocks.find(id.hash);
                if (it != e->unlocks.end())
                {
                    epoch = it->second.second;
                    e->unlocks.erase(it);
                    deferred = true;
                }
            }
            if (deferred)
                qml_persist_flush(e->per, id.hash);
            else
            {
                qml_status_t k = e->store->ops->session_lock(e->store, &id, e->node_id, getpid(), &epoch);
                if (k != QML_OK)
                    return k;
            }
        }
        qml_token_rec_t * recs = nullptr;
        size_t nr = 0;
        std::vector<qml_token_rec_t> arch, live;
        qml_status_t k = e->store->ops->archive_read(e->store, &id, &recs, &nr);
        if (k == QML_OK)
            arch.assign(recs, recs + nr);
        free(recs);
        recs = nullptr;
        if (k == QML_OK && (k = e->store->ops->log_read(e->store, &id, &recs, &nr)) == QML_OK)
            live.assign(recs, recs + nr);
        free(recs);
        std::vector<int64_t> of, turns;
        if (k == QML_OK && tn)
            for (size_t j = 0; j < n; j++)
                if (std::find(turns.begin(), turns.end(), tn[j]) == turns.end())
                    turns.push_back(tn[j]);
        if (k == QML_OK && !tn)
            turns_of_list(e, arch, live, of);
        for (size_t j = 0; k == QML_OK && !tn && j < n; j++)
        {
            if (idx[j] >= of.size())
                k = qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "forget: turn %u of %zu", idx[j], of.size());
            else if (std::find(turns.begin(), turns.end(), of[idx[j]]) == turns.end())
                turns.push_back(of[idx[j]]);
        }
        if (k == QML_OK)
            forget_copies(e, arch, live, turns);
        if (k == QML_OK)
            k = e->store->ops->log_forget(e->store, &id, epoch, turns.data(), turns.size(), forget_text_cb, e, &from);
        qml_kv_l2_drop(e->l2, id.hash);
        e->store->ops->session_unlock(e->store, &id, epoch);
        qml_audit_rec_t a;
        memset(&a, 0, sizeof a);
        a.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        a.owner_hash = id.hash;
        const std::string actor = std::string(who->tenant_id) + "::" + who->user_id;
        a.actor_hash = qml_fnv1a64(0, actor.data(), actor.size());
        a.event = QML_AUDIT_FORGET;
        a.result = k == QML_OK ? 0 : 1;
        e->store->ops->audit_append(e->store, &a);
        return k;
    });
    if (r == QML_OK && out_from_pos)
        *out_from_pos = from;
    return r;
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_forget_turns
//  in: e; who; id_in; idx, n; out_from_pos (out, may be NULL)
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t qml_engine_forget_turns(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in,
                                     const uint32_t * idx, size_t n, int32_t * out_from_pos)
{
    return forget_run(e, who, id_in, idx, nullptr, n, out_from_pos);
}

namespace
{
//------------------------------------------------------------
//Type : msg_key_t — a message's place: part (0 archive, 1 token log), stored turn, k-th message of the turn
//------------------------------------------------------------
struct msg_key_t
{
    int     part;
    int64_t turn;
    int32_t k;

    //Func : operator< — conversation order: the archive, then the log (as qml_engine_export_turns)
    bool operator<(const msg_key_t & o) const
    {
        return part != o.part ? part < o.part : turn != o.turn ? turn < o.turn : k < o.k;
    }
};

//------------------------------------------------------------
//Type : page_msg_t — one message read for a page
//------------------------------------------------------------
struct page_msg_t
{
    msg_key_t   key;
    uint8_t     role;
    std::string text;
};

//------------------------------------------------------------
//Type : conv_span_t — the turn numbers a session's archive and log hold; index = part (0 archive,
//1 log; the store's kind is the other way round: 0 log, 1 archive)
//------------------------------------------------------------
struct conv_span_t
{
    bool    has[2];      // [0] archive, [1] log
    int64_t first[2];
    int64_t last[2];
    bool    split;       // the archive's last turn continues in the log (TAWT cut inside it): its k counts on
    bool    prefixed;    // archive and log number their turns apart (sessions imported): ids "at" / "lt"
};

//------------------------------------------------------------
//Func : conv_span_of
//  in: e; id; sp (out)
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t conv_span_of(qml_engine * e, const qml_identity_t * id, conv_span_t * sp)
{
    memset(sp, 0, sizeof *sp);
    for (int part = 0; part < 2; part++)
    {
        const qml_status_t r = e->store->ops->turn_span(e->store, id, part ? 0 : 1, &sp->first[part], &sp->last[part]);
        if (r == QML_OK)
            sp->has[part] = true;
        else if (!QML_IS(r, QML_E_NOT_FOUND))
            return r;
    }
    if (sp->has[0] && sp->has[1])
    {
        // the log's first turn past the system prefix (turn 0): below the archive's last one, two counts (prefixed);
        // the archive's last one itself, a turn TAWT cut inside (split)
        int64_t t = 0;
        const qml_status_t r = e->store->ops->turn_near(e->store, id, 0, 0, 1, &t);
        if (r == QML_OK)
        {
            sp->prefixed = t < sp->last[0];
            sp->split = t == sp->last[0] && t > 0;
        }
        else if (!QML_IS(r, QML_E_NOT_FOUND))
            return r;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : msg_id
//  in: sp; key
// out: "t<turn>.<k>" ("at" / "lt" for a session whose archive and log number their turns apart)
//------------------------------------------------------------
std::string msg_id(const conv_span_t & sp, const msg_key_t & key)
{
    char b[48];
    snprintf(b, sizeof b, "%st%lld.%d", sp.prefixed ? (key.part ? "l" : "a") : "", QML_CAST(long long, key.turn), key.k);
    return b;
}

//------------------------------------------------------------
//Func : turn_pieces
//the messages of one part's turns [lo, hi], in order, with their keys (k counted per turn; the log part of a split
//turn counts on after the archive's messages of that turn)
//  in: e; id; sp; part; lo, hi; out (in/out) — appended
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t turn_pieces(qml_engine * e, const qml_identity_t * id, const conv_span_t & sp, int part, int64_t lo, int64_t hi,
                         std::vector<page_msg_t> & out)
{
    if (!sp.has[part] || lo > hi)
        return QML_OK;
    qml_token_rec_t * recs = nullptr;
    size_t n = 0;
    qml_status_t r = e->store->ops->turn_rows(e->store, id, part ? 0 : 1, lo, hi, &recs, &n);
    if (r != QML_OK)
        return r;
    const std::vector<qml_token_rec_t> rows(recs, recs + n);
    free(recs);
    for (size_t i = 0; i < rows.size();)
    {
        size_t j = i + 1;
        while (j < rows.size() && rows[j].turn_no == rows[i].turn_no)
            j++;
        const int64_t t = rows[i].turn_no;
        if (rows[i].flags & QML_TOK_RECALLED)                  // a recalled copy is not a message of the conversation (each_stored_turn)
        {
            i = j;
            continue;
        }
        int32_t k0 = 0;
        if (part == 1 && sp.split && t == sp.last[0])
        {
            std::vector<page_msg_t> a;
            if ((r = turn_pieces(e, id, sp, 0, t, t, a)) != QML_OK)
                return r;
            k0 = QML_CAST(int32_t, a.size());
        }
        piece_list_t pl;
        each_turn(e, std::vector<qml_token_rec_t>(rows.begin() + QML_CAST(std::ptrdiff_t, i), rows.begin() + QML_CAST(std::ptrdiff_t, j)),
                  QML_CAST(uint8_t, !part), piece_cb, &pl, id->hash);    // message pages: images as marks (the server's file parts)
        for (size_t k = 0; k < pl.v.size(); k++)
            out.push_back({ { part, t, k0 + QML_CAST(int32_t, k) }, pl.v[k].first, std::move(pl.v[k].second) });
        i = j;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : parse_msg_id
//  in: e; id; sp; s — message id or cursor; key (out)
// out: QML_OK, QML_ERR_INVALID_ARG (not an id of this session's form), store errors
//------------------------------------------------------------
qml_status_t parse_msg_id(qml_engine * e, const qml_identity_t * id, const conv_span_t & sp, const char * s, msg_key_t * key)
{
    int part = -1;
    if (*s == 'a' || *s == 'l')
        part = *s++ == 'l';
    long long t = -1, k = -1;
    char * end = nullptr;
    if (*s == 't' && s[1] >= '0' && s[1] <= '9')
    {
        errno = 0;
        t = strtoll(s + 1, &end, 10);
        if (errno)
            t = -1;
        if (end && *end == '.')
            k = strtoll(end + 1, &end, 10);
    }
    // t below INT64_MAX: the latest page starts past the end at INT64_MAX, a walk asks for t + 1
    if (t < 0 || t >= INT64_MAX || k < 0 || k > 1000000 || !end || *end || (part >= 0) != sp.prefixed)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "bad message id \"%.40s\"", s);
    if (part < 0)
    {
        // one count: the archive holds turns up to its last one (a split turn's first messages), the log the rest
        part = !(sp.has[0] && (t < sp.last[0] || (t == sp.last[0] && t > 0)));
        if (part == 0 && t == sp.last[0] && sp.split)
        {
            std::vector<page_msg_t> a;
            const qml_status_t r = turn_pieces(e, id, sp, 0, t, t, a);
            if (r != QML_OK)
                return r;
            part = k >= QML_CAST(long, a.size());
        }
    }
    *key = { part, QML_CAST(int64_t, t), QML_CAST(int32_t, k) };
    return QML_OK;
}

//------------------------------------------------------------
//Func : page_walk
//messages strictly before (back) or after a key, nearest first, until want of them: from the nearest stored turn on
//(gaps of forgotten turns passed in one lookup), as many turns as messages are still missing in one range read
//  in: e; id; sp; from — the key; back; want; out (out) — nearest first
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t page_walk(qml_engine * e, const qml_identity_t * id, const conv_span_t & sp, const msg_key_t & from, bool back,
                       size_t want, std::vector<page_msg_t> & out)
{
    out.clear();
    for (int part = from.part; back ? part >= 0 : part <= 1; part += back ? -1 : 1)
    {
        if (!sp.has[part])
            continue;
        int64_t at;
        if (part == from.part)
            at = back ? std::min(from.turn, sp.last[part] + 1) : std::max(from.turn, sp.first[part] - 1);
        else
            at = back ? sp.last[part] + 1 : sp.first[part] - 1;
        if (part == from.part && from.turn >= sp.first[part] && from.turn <= sp.last[part])
        {
            // the key's own turn: the messages on the walk's side of it
            std::vector<page_msg_t> v;
            qml_status_t r = turn_pieces(e, id, sp, part, from.turn, from.turn, v);
            if (r != QML_OK)
                return r;
            if (back)
            {
                for (size_t i = v.size(); i-- > 0;)
                    if (v[i].key < from)
                        out.push_back(std::move(v[i]));
            }
            else
                for (auto & m : v)
                    if (from < m.key)
                        out.push_back(std::move(m));
        }
        while (out.size() < want)
        {
            int64_t t = 0;
            qml_status_t r = e->store->ops->turn_near(e->store, id, part ? 0 : 1, at, back ? -1 : 1, &t);
            if (QML_IS(r, QML_E_NOT_FOUND))
                break;
            if (r != QML_OK)
                return r;
            const int64_t need = QML_CAST(int64_t, std::min<size_t>(want - out.size(), 65536));
            const int64_t lo = back ? std::max(sp.first[part], t - need + 1) : t;
            const int64_t hi = back ? t : std::min(sp.last[part], t + need - 1);
            std::vector<page_msg_t> v;
            if ((r = turn_pieces(e, id, sp, part, lo, hi, v)) != QML_OK)
                return r;
            if (back)
                for (size_t i = v.size(); i-- > 0;)
                    out.push_back(std::move(v[i]));
            else
                for (auto & m : v)
                    out.push_back(std::move(m));
            at = back ? lo : hi;
        }
        if (out.size() >= want)
            break;
    }
    if (out.size() > want)
        out.resize(want);
    return QML_OK;
}

} // namespace

//------------------------------------------------------------
//Func : kn_prev_question
//--knowledge-query history after the engine lost its memory of the session's last question (restart): the latest
//of the session's last user messages that selects reference data by itself
//  in: e; id; selects — true when a text selects records
// out: that message's text, "" when none (no turns, store errors)
//------------------------------------------------------------
std::string kn_prev_question(qml_engine * e, const qml_identity_t * id, const std::function<bool(const std::string &)> & selects)
{
    // the messages of the last few exchanges; older questions are not followed up by "그럼 …"
    static const size_t k_msgs = 16;
    conv_span_t sp;
    if (conv_span_of(e, id, &sp) != QML_OK || (!sp.has[0] && !sp.has[1]))
        return "";
    std::vector<page_msg_t> v;
    if (page_walk(e, id, sp, { 1, INT64_MAX, 0 }, true, k_msgs, v) != QML_OK)
        return "";
    for (const page_msg_t & m : v)
        if (m.role == QML_TURN_USER && !m.text.empty() && selects(m.text))
            return m.text;
    return "";
}

namespace
{
//------------------------------------------------------------
//Func : put_message
//  in: sp; m; fn, user
// out: none
//------------------------------------------------------------
void put_message(const conv_span_t & sp, const page_msg_t & m, void (*fn)(void * user, const qml_message_t * m), void * user)
{
    qml_message_t x;
    memset(&x, 0, sizeof x);
    snprintf(x.id, sizeof x.id, "%s", msg_id(sp, m.key).c_str());
    x.text = m.text.c_str();
    x.turn = m.key.turn;
    x.role = m.role;
    x.archived = QML_CAST(uint8_t, !m.key.part);
    fn(user, &x);
}
} // namespace

//------------------------------------------------------------
//Func : qml_engine_messages
//  in: e; who; id_in; before, after; limit; fn, user; out (out)
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t qml_engine_messages(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in, const char * before,
                                 const char * after, uint32_t limit, void (*fn)(void * user, const qml_message_t * m), void * user,
                                 qml_message_page_t * out)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    memset(out, 0, sizeof *out);
    const bool has_b = before && *before, has_a = after && *after;
    if ((has_b && has_a) || !limit || limit > 10000)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "messages: before or after, limit 1..10000");
    conv_span_t sp;
    qml_status_t r = conv_span_of(e, &id, &sp);
    if (r != QML_OK)
        return r;
    out->last_turn = std::max<int64_t>(sp.has[0] ? sp.last[0] : 0, sp.has[1] ? sp.last[1] : 0);
    if (!sp.has[0] && !sp.has[1])
        return QML_OK;
    msg_key_t from = { 1, INT64_MAX, 0 };                      // past the end: the latest page
    if (has_b || has_a)
        if ((r = parse_msg_id(e, &id, sp, has_b ? before : after, &from)) != QML_OK)
            return r;
    std::vector<page_msg_t> v;
    if ((r = page_walk(e, &id, sp, from, !has_a, QML_CAST(size_t, limit) + 1, v)) != QML_OK)
        return r;
    const bool more = v.size() > limit;
    if (more)
        v.resize(limit);
    if (!has_a)
        std::reverse(v.begin(), v.end());
    if (!v.empty())
    {
        if (has_a ? true : more)
            snprintf(out->older, sizeof out->older, "%s", msg_id(sp, v.front().key).c_str());
        if (has_a ? more : has_b)
            snprintf(out->newer, sizeof out->newer, "%s", msg_id(sp, v.back().key).c_str());
    }
    for (const auto & m : v)
        put_message(sp, m, fn, user);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_message_get
//  in: e; who; id_in; mid; fn, user
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t qml_engine_message_get(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in, const char * mid,
                                    void (*fn)(void * user, const qml_message_t * m), void * user)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    conv_span_t sp;
    msg_key_t key;
    qml_status_t r = conv_span_of(e, &id, &sp);
    if (r == QML_OK)
        r = parse_msg_id(e, &id, sp, mid, &key);
    std::vector<page_msg_t> v;
    if (r == QML_OK)
        r = turn_pieces(e, &id, sp, key.part, key.turn, key.turn, v);
    if (r != QML_OK)
        return r;
    for (const auto & m : v)
        if (m.key.k == key.k)
        {
            put_message(sp, m, fn, user);
            return QML_OK;
        }
    return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_NOT_FOUND), "message %.40s: none", mid);
}

//------------------------------------------------------------
//Func : qml_engine_forget_messages
//  in: e; who; id_in; mids, n; out_from_pos (out, may be NULL)
// out: see qml_engine.h
//------------------------------------------------------------
qml_status_t qml_engine_forget_messages(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in,
                                        const char * const * mids, size_t n, int32_t * out_from_pos)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    if (!n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_SESSION, QML_E_INVALID_ARG), "forget: no messages");
    conv_span_t sp;
    qml_status_t r = conv_span_of(e, &id, &sp);
    if (r != QML_OK)
        return r;
    std::vector<int64_t> tn;
    for (size_t i = 0; i < n; i++)
    {
        msg_key_t key;
        if ((r = parse_msg_id(e, &id, sp, mids[i], &key)) != QML_OK)
            return r;
        tn.push_back(key.turn);
    }
    return forget_run(e, who, id_in, nullptr, tn.data(), tn.size(), out_from_pos);
}

//------------------------------------------------------------
//Func : conv_rows
//token rows of turns given as text, as a conversation builds them: BOS, the system turn (the first turn when it is a
//system one, else the operator's system prompt; date of today), then every turn closed; archived turns apart (their own
//positions), turn numbers one count in conversation order as a running session's TAWT keeps them: the live turns come
//after the archived ones, so a session's memory search does not take its archived turns for live ones
//  in: e; turns, n; live (out), arch (out) — rows; date_out (out) — the date policy used; k0_out (out, may be NULL) —
//  in: 1 when the first turn was the system text; end_out (out, may be NULL) — {next live position, last live turn}
// out: QML_OK, tokenizer errors
//------------------------------------------------------------
static qml_status_t conv_rows(qml_engine * e, const qml_turn_text_t * turns, size_t n, std::vector<qml_token_rec_t> & live,
                       std::vector<qml_token_rec_t> & arch, qml_chat_date_t * date_out, size_t * k0_out, int64_t * end_out)
{
    // rows as turn_rows builds them: BOS, system turn (date of today), then every turn closed
    live.clear();
    arch.clear();
    std::vector<qml_token_rec_t> buf;
    int32_t pos = 0, apos = 0;
    int64_t turn = 0, last_live = 0;                           // one count for archived and live turns (as TAWT keeps them)
    qml_chat_date_t & date = *date_out;
    qml_chat_date_init(&date, e->clock_fn(e->clock_user), e->p.tz_offset_min, e->date_enabled);
    if (e->model->vocab.add_bos && e->model->vocab.bos_id >= 0)
    {
        qml_token_rec_t b;
        memset(&b, 0, sizeof b);
        b.token_id = e->model->vocab.bos_id;
        b.role = QML_TURN_SYSTEM;
        b.flags = QML_TOK_SYSTEM_PFX | QML_TOK_CONTROL;
        live.push_back(b);
        pos = 1;
    }
    size_t k0 = 0;
    const bool has_sys = n && turns[0].role == QML_TURN_SYSTEM && !turns[0].archived;
    // the date line in the text where the template has none, as a chat's new session gets it (sys_text_of)
    const std::string sys_s = e->date_in_text ? date_text(e, date.fixed_day, has_sys ? turns[0].text : e->p.system_prompt)
                                              : std::string(has_sys ? turns[0].text : e->p.system_prompt);
    const char * sys = sys_s.c_str();
    if (has_sys)
        k0 = 1;
    auto fit = [&](const char * text) { buf.resize(4096 + strlen(text) * 2); };
    uint32_t open_hdr = 0;
    qml_tokenizer_text_scope(0);                                // after BOS, or the start
    const char * sys_sep = qml_template_system_last(e->tok);    // Mistral v3 / Pixtral: the system text in the last user turn
    if (*sys || e->date_enabled || qml_template_system_open(e->tok) || qml_template_system_always(e->tok))
    {
        fit(sys);
        int32_t c = qml_context_system_turn(e->tok, has_sys ? QML_SRC_USER : QML_SRC_OPERATOR, sys, e->date_enabled ? &date : nullptr,
                                            0, pos, buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if (c < 0)
            return QML_CAST(qml_status_t, c);
        if (c > 0 && qml_template_system_open(e->tok))
            open_hdr = QML_TURN_F_OPEN_HEADER;
        for (int32_t i = 0; i < c; i++)
        {
            buf[QML_CAST(size_t, i)].flags |= QML_TOK_SYSTEM_PFX;
            live.push_back(buf[QML_CAST(size_t, i)]);
        }
        pos += c;
    }
    for (size_t k = 0; k < n; k++)
    {
        if (k < k0)
            continue;
        const bool a = turns[k].archived != 0;
        fit(turns[k].text);
        const int64_t tn = ++turn;
        if (!a)
            last_live = tn;
        const uint32_t fl = !a && turns[k].role == QML_TURN_USER ? open_hdr : 0;
        if (!a)
            open_hdr = 0;
        int32_t c;
        if (turns[k].role == QML_TURN_ASSISTANT && !e->r_close.empty() && strstr(turns[k].text, e->r_close.c_str()))
        {
            // an answer with its reasoning in the text (an export of a reasoning model's session): the template's
            // history form (msg_split)
            std::string content, reasoning;
            qml_chat_answer_split(turns[k].text, strlen(turns[k].text), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
            c = qml_context_assistant_turn(e->tok, QML_SRC_USER, content.c_str(), reasoning.c_str(), nullptr, 0, tn, a ? apos : pos,
                                           buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        }
        else if (sys_sep && *sys && !a && k + 1 == n && turns[k].role == QML_TURN_USER)
        {
            const std::string text = std::string(sys) + sys_sep + turns[k].text;
            fit(text.c_str());
            c = qml_context_new_turn_ex(e->tok, QML_TURN_USER, QML_SRC_USER, text.c_str(), tn, pos, fl, buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        }
        else
            c = qml_context_new_turn_ex(e->tok, QML_CAST(qml_turn_role_t, turns[k].role), QML_SRC_USER, turns[k].text, tn, a ? apos : pos, fl,
                                        buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if (c < 0)
            return QML_CAST(qml_status_t, c);
        for (int32_t i = 0; i < c; i++)
            (a ? arch : live).push_back(buf[QML_CAST(size_t, i)]);
        (a ? apos : pos) += c;
    }
    if (k0_out)
        *k0_out = k0;
    if (end_out)
    {
        end_out[0] = pos;
        end_out[1] = last_live;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_import_turns
//  in: e; who; dest; turns, n; out_id (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_STATE, QML_ERR_INVALID_ARG, store errors
//------------------------------------------------------------
qml_status_t qml_engine_import_turns(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                                     const qml_turn_text_t * turns, size_t n, qml_identity_t * out_id)
{
    return qml_engine_import_turns_ex(e, who, dest, turns, n, 0, out_id, nullptr);
}

//------------------------------------------------------------
//Func : qml_engine_import_turns_ex
//  in: e; who; dest; turns, n; flags; out_id (out); out_indexed (out)
// out: QML_OK, QML_ERR_DENIED, QML_ERR_STATE, QML_ERR_INVALID_ARG, store errors
//------------------------------------------------------------
qml_status_t qml_engine_import_turns_ex(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * dest,
                                        const qml_turn_text_t * turns, size_t n, uint32_t flags, qml_identity_t * out_id,
                                        size_t * out_indexed)
{
    if (out_indexed)
        *out_indexed = 0;
    qml_identity_t id = *dest;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    for (size_t k = 0; k < n; k++)
        if (!turns[k].text || turns[k].role < QML_TURN_SYSTEM || turns[k].role > QML_TURN_TOOL)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_INVALID_ARG), "turn %zu: role / text", k);
    qml_status_t r;
    if (!id.session_id[0])
        r = e->store->ops->session_alloc(e->store, dest->tenant_id, dest->user_id, dest->agent_id, &id);
    else
    {
        qml_session_meta_t cur;
        if (e->store->ops->session_get(e->store, &id, &cur) == QML_OK && cur.n_tokens > 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_STATE), "import: session %s already holds tokens", id.session_id);
        r = e->store->ops->session_ensure(e->store, &id);
    }
    if (r != QML_OK)
        return r;
    qml_tenant_policy_t pol;
    if (e->store->ops->tenant_get(e->store, id.tenant_id, &pol) == QML_OK && pol.encrypt_at_rest)
    {
        if (!e->kr)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_UNSUPPORTED), "import: tenant encrypts, no KEK");
        qml_session_meta_t m;
        if (e->store->ops->session_get(e->store, &id, &m) == QML_OK && !m.encrypted &&
            (r = e->store->ops->session_encrypt(e->store, &id)) != QML_OK)
            return r;
    }
    std::vector<qml_token_rec_t> live, arch;
    qml_chat_date_t date;
    size_t k0 = 0;
    if ((r = conv_rows(e, turns, n, live, arch, &date, &k0, nullptr)) != QML_OK)
        return r;
    // TAWT at import: live turns that do not fit the window go to the archive, oldest first, as a running session (or
    // history_cut for a client's long message list) would move them; before, such a session failed its first request
    // (400 "session of N tokens > max_ctx")
    std::vector<qml_turn_text_t> cut;
    {
        uint32_t cap = e->max_ctx;
        qml_tenant_policy_t tp;
        if (e->store->ops->tenant_get(e->store, id.tenant_id, &tp) == QML_OK && tp.max_ctx)
            cap = std::min(cap, tp.max_ctx);
        const uint32_t W = cap < e->max_ctx ? std::min(e->p.restore_window, cap - cap / 4) : std::min(e->p.restore_window, e->max_ctx);
        const uint32_t np = e->p.n_predict_default ? e->p.n_predict_default : W / 4;
        const uint32_t reserve = std::min(np, W / 4) + 2 + QML_CAST(uint32_t, e->close_suffix.size());
        uint32_t P = 0;
        while (P < live.size() && (live[P].flags & QML_TOK_SYSTEM_PFX))
            P++;
        if (W && live.size() + reserve > W && W > P + reserve)
        {
            const size_t keep = std::min<size_t>(e->p.tawt_keep ? e->p.tawt_keep : W / 2, W - P - reserve);
            // the first turn start whose turns from there on fit in keep; the last turn stays live whatever its size
            size_t c = live.size();
            for (size_t i = live.size(); i-- > P;)
                if (live[i].flags & QML_TOK_TURN_START)
                {
                    if (live.size() - i > keep && c != live.size())
                        break;
                    c = i;
                }
            const int64_t first_live = c < live.size() ? live[c].turn_no : 0;
            if (first_live > 1)
            {
                cut.assign(turns, turns + n);
                for (size_t k = k0; k < n; k++)
                    if (QML_CAST(int64_t, k - k0 + 1) < first_live)
                        cut[k].archived = 1;
                if ((r = conv_rows(e, cut.data(), n, live, arch, &date, &k0, nullptr)) != QML_OK)
                    return r;
                turns = cut.data();
                qml_log(QML_LOG_INFO, "engine", "import: turns before %lld archived, %zu rows live (window %u)", QML_CAST(long long, first_live),
                        live.size(), W);
            }
        }
    }
    int64_t epoch = 0;
    if ((r = e->store->ops->session_lock(e->store, &id, e->node_id, getpid(), &epoch)) != QML_OK)
        return r;
    r = e->store->ops->log_append(e->store, &id, epoch, live.data(), live.size());
    if (r == QML_OK && !arch.empty())
        r = e->store->ops->archive_append(e->store, &id, epoch, arch.data(), arch.size());
    if (r == QML_OK && e->date_enabled)
        r = e->store->ops->session_set_date(e->store, &id, epoch, date.fixed_day, date.last_day);
    qml_session_meta_t meta;
    const bool rig_on = (flags & QML_IMPORT_RIG) && e->emb && (e->store->ops->tenant_get(e->store, id.tenant_id, &pol) != QML_OK || pol.retrieval_enabled) &&
                        e->store->ops->session_get(e->store, &id, &meta) == QML_OK && !meta.encrypted;
    if (r == QML_OK && rig_on)
    {
        // RIG: each question with the answer after it, as commit_turn indexes a finished turn; the turn number is
        // the stored one (conv_rows: one count in conversation order), the times one microsecond apart in that order
        struct pair_t
        {
            int64_t     turn;
            std::string text;
            const char * user;
        };
        std::vector<pair_t> pairs;
        for (size_t k = k0; k < n; k++)
        {
            const int64_t tn = QML_CAST(int64_t, k - k0 + 1);
            if (turns[k].role != QML_TURN_USER || k + 1 >= n || turns[k + 1].role != QML_TURN_ASSISTANT)
                continue;
            std::string content, reasoning;
            qml_chat_answer_split(turns[k + 1].text, strlen(turns[k + 1].text), content, reasoning, e->r_open.c_str(), e->r_close.c_str());
            pairs.push_back({ tn, std::string("user: ") + turns[k].text + "\nassistant: " + content, turns[k].text });
        }
        const int64_t t0 = e->clock_fn(e->clock_user) * 1000000 - QML_CAST(int64_t, pairs.size());
        const size_t dim = qml_embedder_dim(e->emb);
        std::vector<float> v(dim * 32);
        size_t done = 0;
        for (size_t a = 0; a < pairs.size(); a += 32)
        {
            // 32 texts per embedding call (a long conversation: thousands of turns)
            const size_t m = std::min<size_t>(32, pairs.size() - a);
            std::vector<const char *> tp(m);
            std::vector<size_t> tl(m);
            for (size_t i = 0; i < m; i++)
            {
                tp[i] = pairs[a + i].text.data();
                tl[i] = pairs[a + i].text.size();
            }
            if ((m == 1 ? qml_embed_text(e->emb, tp[0], tl[0], v.data()) : qml_embed_texts(e->emb, tp.data(), tl.data(), m, v.data())) != QML_OK)
                continue;
            for (size_t i = 0; i < m; i++)
            {
                char * lex = qml_rig_lex(pairs[a + i].text.c_str(), 0);
                if (e->store->ops->rig_put(e->store, &id, epoch, pairs[a + i].turn, t0 + QML_CAST(int64_t, a + i), pairs[a + i].text.c_str(),
                                           lex ? lex : "", v.data() + dim * i, QML_CAST(uint32_t, dim)) == QML_OK)
                {
                    done++;
                    if (e->rig.segments)
                        qml_rig_segment_put(e->store, &id, epoch, pairs[a + i].turn, t0 + QML_CAST(int64_t, a + i), pairs[a + i].user);
                }
                free(lex);
            }
        }
        stat(e, ST_RIG_INDEXED, QML_CAST(int64_t, done));
        if (out_indexed)
            *out_indexed = done;
    }
    e->store->ops->session_unlock(e->store, &id, epoch);
    if (r == QML_OK && out_id)
        *out_id = id;
    return r;
}

//------------------------------------------------------------
//Func : qml_engine_tokenize
//  in: e; text, len; add_special; out (out); n (out)
// out: QML_OK, QML_ERR_NO_MEMORY, tokenizer errors
//------------------------------------------------------------
qml_status_t qml_engine_tokenize(qml_engine_t * e, const char * text, size_t len, int add_special, int32_t ** out, size_t * n)
{
    *out = nullptr;
    *n = 0;
    // special tokens written as text are read as those tokens (llama.cpp /tokenize, parse_special); nothing of this
    // reaches the model
    const int add_bos = add_special && e->model->vocab.add_bos && e->model->vocab.bos_id >= 0;
    const int32_t k = qml_tokenize(e->tok, text ? text : "", len, QML_SRC_OPERATOR, add_bos, nullptr, 0);
    if (k < 0)
        return QML_CAST(qml_status_t, k);
    int32_t * v = QML_PTR_CAST(int32_t *, malloc(sizeof(int32_t) * QML_CAST(size_t, std::max(k, 1))));
    if (!v)
        return QML_ERR_NO_MEMORY;
    const int32_t m = qml_tokenize(e->tok, text ? text : "", len, QML_SRC_OPERATOR, add_bos, v, k);
    if (m < 0)
    {
        free(v);
        return QML_CAST(qml_status_t, m);
    }
    *out = v;
    *n = QML_CAST(size_t, m);
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_apply_template
//  in: e; turns, n; add_gen; out (out); n_out (out)
// out: QML_OK, QML_ERR_INVALID_ARG, QML_ERR_NO_MEMORY, tokenizer errors
//------------------------------------------------------------
qml_status_t qml_engine_apply_template(qml_engine_t * e, const qml_turn_text_t * turns, size_t n, int add_gen, int32_t ** out, size_t * n_out)
{
    *out = nullptr;
    *n_out = 0;
    for (size_t k = 0; k < n; k++)
        if (!turns[k].text || turns[k].role < QML_TURN_SYSTEM || turns[k].role > QML_TURN_TOOL || turns[k].archived)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_INVALID_ARG), "apply-template: turn %zu: role / text", k);
    std::vector<qml_token_rec_t> live, arch;
    qml_chat_date_t date;
    int64_t end[2] = { 0, 0 };
    qml_status_t r = conv_rows(e, turns, n, live, arch, &date, nullptr, end);
    if (r != QML_OK)
        return r;
    if (add_gen)
    {
        // the generation prompt, as a request's new assistant turn opens
        std::vector<qml_token_rec_t> buf(4096);
        const int32_t c = qml_context_new_turn(e->tok, QML_TURN_ASSISTANT, QML_SRC_ENGINE, nullptr, end[1] + 1, QML_CAST(int32_t, end[0]),
                                               buf.data(), QML_CAST(int32_t, buf.size()), nullptr);
        if (c < 0)
            return QML_CAST(qml_status_t, c);
        live.insert(live.end(), buf.begin(), buf.begin() + c);
    }
    int32_t * v = QML_PTR_CAST(int32_t *, malloc(sizeof(int32_t) * std::max<size_t>(live.size(), 1)));
    if (!v)
        return QML_ERR_NO_MEMORY;
    for (size_t i = 0; i < live.size(); i++)
        v[i] = live[i].token_id;
    *out = v;
    *n_out = live.size();
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_engine_export_qsf
//  in: e; who; id; with_kv; path
// out: QML_OK, QML_ERR_DENIED, store / I/O errors
//------------------------------------------------------------
qml_status_t qml_engine_export_qsf(qml_engine_t * e, const qml_principal_t * who, const qml_identity_t * id_in, int with_kv,
                                   const char * path)
{
    qml_identity_t id = *id_in;
    id.hash = qml_identity_hash(&id);
    if (qml_engine_authorize(who, &id) != QML_OK)
        return QML_ERR_DENIED;
    qml_tokenizer_info_t ti;
    qml_tokenizer_info(e->tok, &ti);
    qml_persist_flush(e->per, id.hash);                         // captures still queued are in the file
    return qml_qsf_write(e->store, &id, with_kv, e->model->fingerprint, ti.fingerprint, path);
}

//------------------------------------------------------------
//Func : qml_engine_import_qsf
//  in: e; who; path; dest; out_id (out)
// out: QML_OK, QML_ERR_DENIED, qml_qsf_read errors
//------------------------------------------------------------
qml_status_t qml_engine_import_qsf(qml_engine_t * e, const qml_principal_t * who, const char * path, const qml_identity_t * dest,
                                   qml_identity_t * out_id)
{
    if (dest)
    {
        qml_identity_t d = *dest;
        d.hash = qml_identity_hash(&d);
        if (qml_engine_authorize(who, &d) != QML_OK)
            return QML_ERR_DENIED;
    }
    else if (who->role != QML_PRINCIPAL_SERVICE && who->role != QML_PRINCIPAL_ROOT)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_INTEROP, QML_E_DENIED), "import under the file's own identity: service / root only");
    qml_tokenizer_info_t ti;
    qml_tokenizer_info(e->tok, &ti);
    return qml_qsf_read(e->store, path, dest, e->model->fingerprint, ti.fingerprint, e->n_vocab, out_id);
}

//------------------------------------------------------------
//Func : qml_engine_token_text
//  in: e; tokens, n; render_control; out (out)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
qml_status_t qml_engine_token_text(qml_engine_t * e, const int32_t * tokens, size_t n, int render_control, char ** out)
{
    std::string t;
    char piece[512];
    for (size_t i = 0; i < n; i++)
    {
        const int32_t k = qml_token_piece(e->tok, tokens[i], render_control, piece, sizeof piece);
        if (k > 0)
            t.append(piece, QML_CAST(size_t, k));
    }
    *out = QML_PTR_CAST(char *, malloc(t.size() + 1));
    if (!*out)
        return QML_ERR_NO_MEMORY;
    memcpy(*out, t.c_str(), t.size() + 1);
    return QML_OK;
}
