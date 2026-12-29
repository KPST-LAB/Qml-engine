// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/exec/qml_exec.h
//
// ⑤ Attention / Execution Engine — prefill, decode, attention on the runner (runner).
// Weights from either loader go into one device arena; the layers are found by
// (role, layer) via qml_model_find, never by native name, so one runner serves
// GGUF and safetensors. K/V rows live in the span-layout pool (token stride =
// bytes_per_token, slot stride = span; identity blocks of 256 rows).

#ifndef QML_EXEC_H
#define QML_EXEC_H

#include "engine/kvsched/qml_kv_pool.h"
#include "model/backend/qml_backend.h"

QML_EXTERN_C_BEGIN

typedef struct qml_exec qml_exec_t; // opaque

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_batch_seq_t
//one sequence's part of a forward batch
//------------------------------------------------------------
typedef struct
{
    uint64_t owner_hash;   // session identity hash
    int32_t  slot;         // slot index (engine/sched)
    int32_t  pos0;         // position of the first token in this batch
    uint32_t tok_offset;   // offset into qml_batch_t.tokens
    uint32_t n_tokens;
    uint8_t  is_prefill;   // 1 = prefill chunk, 0 = decode step
    uint8_t  want_logits;  // 0 = none, 1 = last token's logits, 2 = every token's logits (scoring, perplexity)
    uint8_t  full_attn;    // 1 = each token of this prefill chunk attends all of its rows (bidirectional, OpenVLA-OFT;
                           //     the runner's prefill path only)
    uint8_t  gen;          // 1 = on the generation layers (a denoise pass of image generation, SenseNova U1; every sequence of the
                           //     batch alike; the runner's prefill path only), 0 = the language model (was reserved)
    int32_t  pos_delta;    // RoPE position = KV row + pos_delta (0 = row; TAWT keeps positions of moved rows)
    uint8_t  think_off;    // 1 = a request with thinking off (enable_thinking false): the model's thinking-off steering factor
                           //     (Raon-1 mini; the runner's paths only)
    uint8_t  answer_back;  // 1 = a session's prompt: the answer it opens may be written again in its history
                           //     form before the next turn (answer_align), so an executor whose states cannot go back keeps the
                           //     one where the answer starts (DeepSeek-V4.1); 0 = a request whose slot ends with it (ephemeral)
    uint32_t own_rows;     // prefill: rows its request computes in all its passes together (0 = n_tokens), as qml_runner_pass_seq_t
} qml_batch_seq_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_batch_t (not packed: pointers into scheduler-owned arrays)
//------------------------------------------------------------
typedef struct
{
    const int32_t *            tokens;
    const qml_batch_seq_t *    seqs;      // slot = span index; checked with qml_kv_pool_check
    uint32_t                   n_tokens;
    uint32_t                   n_seqs;
    // input rows replacing token rows of prefill chunks (VLA image rows): row = index into tokens; such a
    // pass runs only on the runner's prefill path. NULL / 0 = none
    const struct qml_batch_rows * rows;
    uint32_t                   n_rows;
    // rows of tokens whose final-norm hidden state is copied out (OpenVLA-OFT's action head; the runner's prefill path
    // only): data = host [n][n_embd] fp32 written by the pass. NULL / 0 = none
    const struct qml_batch_rows * hidden;
    uint32_t                   n_hidden;
    // the next token of every sequence chosen on the GPU (qml_runner_step_tokens): sampling[s]
    // the sequence's parameters (temperature, top-k, top-p, min-p, seed), tokens_out [n_seqs] the ids (-1: NaN / +inf logits,
    // -3: deferred to the next step, nothing of the sequence ran: qml_runner_step_tokens). sampling[s] of a one-token decode
    // row without logits (a turn's closing row) puts the row on the decode step as well; only -3 of its id means something.
    // A pass that is not a decode step on the runner writes the logits instead and sets tokens_out[0] = -2. NULL = logits.
    // sampling[s] of a prefill chunk with want_logits 1: its token is drawn on the GPU at the end of the pass (tokens_out[s]
    // its id, no logits of it written); NULL there: its logits, tokens_out[s] -2
    const qml_sampling_params_t * const * sampling;
    int32_t *                  tokens_out;
    // MTP (qml_exec_create's mtp_tokens): each sequence's proposed next token after tokens_out's (the MTP layer's largest logit;
    // -1 when the step drew on the host or the executor runs no MTP layer). NULL = not wanted
    int32_t *                  drafts_out;
    // MTP check: drafts_in[s] the token the step checks after sequence s's token (its row pos0 + 1; every sequence of a decode
    // step with sampling has one, or drafts_in is NULL); accepted_out[s] the id drawn at that row when the draft equals the id
    // drawn at pos0 (two tokens: the draft's row is kept), else -1 (its row is dropped)
    const int32_t *            drafts_in;
    int32_t *                  accepted_out;
    // proposals a sequence in drafts_out / drafts_in / accepted_out: 0 / 1 = one, as above;
    // N > 1 (DeepSeek-V4.1 DSpark, --mtp-tokens 5): drafts_out [n_seqs][N] the next step's proposals (-1: none), drafts_in
    // [n_seqs][N] the proposals the step checks after the sequence's token (-1: none; the step proposes anew), accepted_out
    // [n_seqs][N] the id drawn after proposal j while proposals 0 .. j equal the ids drawn before them, else -1
    // --draft-lookup (N > 1 on an executor without a drafter or MTP layers): drafts_in from the caller; drafts_out gives back
    // the proposals the step checked (fewer when the step's rows do not suffice; -1: none), nothing is proposed. With
    // mtp_tokens 1: drafts_out[s N] the MTP layer's proposal after the last row kept (for a pass of n_drafts 1), the rest -1
    uint32_t                   n_drafts;
    // called on the calling thread while the GPU works on a prefill pass of the batch, before the wait for its results: host
    // work of the caller that would otherwise run with the GPU idle. May be called more than once (a batch run in parts) or not at all.
    // It must not call the executor. NULL = none
    void                    (* while_busy)(void * arg);
    void *                     while_busy_arg;
} qml_batch_t;

//------------------------------------------------------------
//Type : qml_batch_rows_t — rows [row, row + n) of qml_batch_t.tokens get these input rows instead of token embeddings
//------------------------------------------------------------
typedef struct qml_batch_rows
{
    uint32_t      row;
    uint32_t      n;
    const float * data;                   // host [n][n_embd] fp32 (qml_batch_t.hidden: written, the caller's buffer)
    const int32_t * pos_hw;               // host [n][2]: h and w positions of interleaved M-RoPE models (Qwen3.5 image rows), or
                                          //   NULL. The rows turn at t = the RoPE position of their first row (KV row +
                                          //   pos_delta); the sequence's later tokens of the pass continue at one past the
                                          //   largest of the rows' positions. Input rows only (not qml_batch_t.hidden)
    uint32_t      n_deepstack;            // deepstack parts (Qwen3-VL): each row of data is (1 + n_deepstack)
                                          //   n_embd values, part 1 + k added to the output of the model's layer k; 0 = none.
                                          //   Input rows only
    uint8_t       bidir;                  // 1: these rows attend each other both ways (Gemma 3 image rows);
                                          //   0: causal. Input rows only
} qml_batch_rows_t;

//------------------------------------------------------------
//Func : qml_exec_create
//opens the model on the runner over the span-layout pool
//  in: m — opened model
//  in: be — backend
//  in: pool — span-layout KV pool
//  in: out (out) — executor
//  in: batch_invariant — 1: every sum in one fixed order; 0: faster kernels whose sums run in any order
//      (qml_engine_params_t.batch_invariant)
//  in: graph_cache — decode step graphs kept (qml_engine_params_t.graph_cache, 0 -> 64)
//  in: weight_cache_mb — GPU memory for converted weights of the prefill matmuls (qml_engine_params_t.weight_cache_mb, 0 = off)
//  in: kv_dtype — qml_dtype_t of the pool's K and V rows (qml_engine_params_t.kv_dtype_k / kv_dtype_v; 0: QML_DTYPE_F16)
//  in: mtp_tokens — tokens the model's own MTP layer proposes per decode step (qml_engine_params_t.mtp_tokens, 0 = off)
//  in: ban_ids, n_ban — ids a sequence with qml_sampling_params_t.block_char_china draws without on the GPU (copied; NULL / 0: none)
//  in: ple_host — 1: the n-gram tables (QML_ROLE_PLE_TABLE) in pinned host memory the GPU reads (qml_engine_params_t.ple_host); 2: in the model file's mapping, their rows gathered by the host
//  in: expert_host — 1: the experts (gate / up / down, gate | up tensors) in pinned host memory the GPU reads, a device cache of the experts
//      used last in the memory left (qml_engine_params_t.expert_host); 2: and the prefill buffers in that cache's memory (lend)
//  in: expert_keep_bytes — with expert_host: device memory left free beside that cache (the runner's later prefill buffers;
//      with expert_keep_rows past the pass buffers it allocates first); the cache takes the rest
//  in: expert_keep_rows — with expert_host: rows of the longest prefill pass; the runner allocates its pass buffers for them
//      before the cache (they never grow later: growing pass by pass beside a full cache ran out of memory)
//  in: expert_lend_bytes — with expert_host: at least this much of that cache can be lent (qml_exec_expert_lend; 0: none)
//  in: n_ban_first — ban_ids[0 .. n_ban_first - 1]: the ids of block_char_china 2 (the kana; the rest are Han ideographs)
//  in: ring_bytes — memory of the sliding-window ring of every slot (hparams.swa_ring entries a slot, mapped as positions
//      reach them); 0: every slot's whole ring
//  in: n_ban_simplified — ban_ids[n_ban_first .. n_ban_first + n_ban_simplified - 1]: the simplified-only Han ideographs
//      (block_char_china 3 with the kana, 4 alone)
//  in: n_ban_other — ban_ids[n_ban - n_ban_other .. n_ban - 1]: the ids of the other letter scripts (block_char_other); the
//      ranges of block_char_china in the first n_ban - n_ban_other
//  in: expert_cpu — with expert_host: CPU threads that compute the experts the device cache lacks (qml_engine_params_t.expert_cpu;
//      0: none); with expert_store: the DeepSeek-V4.1 executor's CPU expert workers
//  in: expert_store, engram_path — DeepSeek-V4.1: its LMDB expert store and engram hash table (qml_engine_params_t); the model
//      then runs on its own executor (engine/deepseek41) and the pool keeps only the rows' bookkeeping
//  in: n_gpus — qml_engine_params_t.n_gpus: above 1 the layers split over GPUs 0 .. n_gpus - 1 (a runner a GPU, the weights of
//      each GPU's layers in its own arena, the pool's and the ring pool's mirrors on the GPUs past 0); 0 or 1: one GPU
//  in: expert_peer — qml_engine_params_t.expert_peer: with expert_host and n_gpus above 1, GPU g + 1 (mod n_gpus) copies half of
//      GPU g's expert cache copies over its own PCIe (qml_runner_model_t.expert_peer)
//  in: n_lookup — qml_engine_params_t.draft_lookup: proposals of the caller's a sequence may have checked in a decode step
//      (n_drafts of a pass above 1), beside the MTP layer's one with mtp_tokens 1; 0: none
// out: QML_OK, QML_ERR_UNSUPPORTED (architecture, a backend other than CUDA, or a model the runner does not take)
//------------------------------------------------------------
qml_status_t qml_exec_create(const qml_model_base_t * m, qml_backend_t * be,
                             qml_kv_pool_t * pool, qml_exec_t ** out, int batch_invariant = 1, uint32_t graph_cache = 0,
                             uint32_t weight_cache_mb = 0, uint32_t kv_dtype = 0, uint32_t mtp_tokens = 0,
                             const int32_t * ban_ids = nullptr, uint32_t n_ban = 0, int ple_host = 0, int expert_host = 0,
                             uint64_t expert_keep_bytes = 0, uint32_t expert_keep_rows = 0, uint64_t expert_lend_bytes = 0,
                             uint32_t n_ban_first = 0, uint64_t ring_bytes = 0, uint32_t n_ban_simplified = 0,
                             uint32_t n_ban_other = 0, uint32_t expert_cpu = 0, const char * expert_store = nullptr,
                             const char * engram_path = nullptr, uint32_t n_gpus = 1, uint32_t expert_peer = 0, uint32_t n_lookup = 0);
//------------------------------------------------------------
//Func : qml_exec_destroy
//frees the runner, the weights and the state buffers
//  in: x — executor (NULL is a no-op)
// out: none
//------------------------------------------------------------
void         qml_exec_destroy(qml_exec_t * x);

//------------------------------------------------------------
//Func : qml_exec_expert_lend
//the expert cache's lendable part (qml_exec_create's expert_lend_bytes) lent (its device memory freed) or taken back; on the
//thread that runs the passes, between them (qml_runner_expert_lend)
//  in: x; lend — 1 lend, 0 take back
// out: QML_OK, QML_ERR_UNSUPPORTED (nothing to lend), QML_ERR_NO_MEMORY (taking back failed)
//------------------------------------------------------------
qml_status_t qml_exec_expert_lend(qml_exec_t * x, int lend);

//------------------------------------------------------------
//Func : qml_exec_set_draft
//qml_serve --draft-model (with --mtp-tokens N): a DFlash-2 drafter beside the model (engine/dflash2). From then on every
//prefill pass hands the drafter its rows' layer inputs, and a decode row of a sequence with N proposal slots
//(qml_batch_t.n_drafts, drafts_in / accepted_out / drafts_out as DeepSeek-V4.1 DSpark's) runs as one pass over the token and
//the proposals of the step before, keeps the leading proposals the model draws again and asks the drafter for the next N (the
//pass's greedy ids: where two logits nearly tie, the pick can differ from the decode step's); with batch_invariant 1 as rows of
//one decode step (the decode step's ids, with any temperature / top-k / top-p / min-p and block_char_*), and then up to 4
//sequences at once, which share 16 rows; with 0 a greedy sequence without block_char_* only
//  in: x; path — the drafter's GGUF; n_drafts — N (1 .. the drafter's block - 1); max_rows — rows of the longest pass (2,048 at
//      least): the layer inputs kept on the device
// out: QML_OK, QML_ERR_UNSUPPORTED (the drafter or the model does not fit: the reason in the error)
//------------------------------------------------------------
qml_status_t qml_exec_set_draft(qml_exec_t * x, const char * path, uint32_t n_drafts, uint32_t max_rows);

//------------------------------------------------------------
//Func : qml_exec_forward
//runs one forward pass on the runner: a decode step of several sequences or a prefill pass
//  in: x — executor
//  in: batch — tokens and sequences (distinct slots; tok_offset ranges consecutive from seqs[0].tok_offset)
//  in: logits (out) — per sequence in batch order: n_vocab floats with want_logits = 1,
//      n_vocab x n_tokens with want_logits = 2
// out: QML_OK or an error code
//------------------------------------------------------------
qml_status_t qml_exec_forward(qml_exec_t * x, const qml_batch_t * batch, float * logits);

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_exec_stats_t — cumulative time inside qml_exec_forward
//------------------------------------------------------------
typedef struct
{
    uint64_t n_forward;
    int64_t  us_build;     // 0 (the graph executor's construction time; kept for the layout)
    int64_t  us_alloc;     // 0 (likewise)
    int64_t  us_inputs;    // 0 (likewise)
    int64_t  us_compute;   // the runner's step or pass (device work + launch)
    int64_t  us_logits;    // 0 (likewise: logits come with the step)
    uint64_t n_reused;     // 0 (likewise)
} qml_exec_stats_t;

QML_PACK_END

//------------------------------------------------------------
//Func : qml_exec_shift_k
//rotates the stored K rows [row0, row0 + n) of a slot by delta positions in
//every layer (RoPE rotations compose: rope(p) then rope(delta) = rope(p + delta),
//up to F16 rounding); V rows are position free. Used when rows move to other
//positions without recomputing them (TAWT, llama.cpp "context shift").
//  in: x — executor; slot — span; row0, n — rows; delta — positions to add (negative allowed)
// out: QML_OK, QML_ERR_INVALID_ARG (rows outside the slot), QML_ERR_UNSUPPORTED (KV not F16), QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_exec_shift_k(qml_exec_t * x, uint32_t slot, uint32_t row0, uint32_t n, int32_t delta);

//------------------------------------------------------------
//Func : qml_exec_pass_rows
//rows one runner call takes of a prefill pass of rows rows: Mistral 5 on two GPUs runs longer passes in parts (stage_pass), and
//the runners' pass buffers are of a part's rows
//  in: m — model; n_gpus; rows — rows of a pass
// out: rows of the largest part
//------------------------------------------------------------
uint32_t qml_exec_pass_rows(const qml_model_base_t * m, uint32_t n_gpus, uint32_t rows);

//------------------------------------------------------------
//Func : qml_exec_pass_bytes
//GPU memory the runner takes for a prefill pass of rows rows (an upper bound, from the model's sizes): the pass buffers of
//pf_grow, the largest layer weight converted to bf16 by qml_tensor_dense_matmul (weights other than BF16), the expert block's
//buffers of qml_tensor_moe_ffn from 4,096 rows, or with block at any length (the used experts' padded rows: in all less than twice the rows and 8 per expert, the experts converted to bf16
//unless they are BF16), and 256 MiB for the attention workspace, the cuDNN plans, the GEMM plans and the input rows of the
//dense matmuls. The runner takes them on the first long pass, after the KV pool, so the KV budget leaves them out
//(an 8,192-row pass failed when the pool had taken what was left)
//  in: m — model; rows — largest prefill pass; block — the expert block's buffers whatever the rows (--expert-host)
// out: bytes
//------------------------------------------------------------
uint64_t qml_exec_pass_bytes(const qml_model_base_t * m, uint32_t rows, bool block);

//------------------------------------------------------------
//Func : qml_exec_step_wait
//waits for a decode step the runner queued ahead (QML_DEC_OVERLAP); the caller frees or moves slot KV next
//  in: x — executor
// out: none
//------------------------------------------------------------
void qml_exec_step_wait(qml_exec_t * x);

//------------------------------------------------------------
//Func : qml_exec_stats
//  in: x — executor; out (out) — cumulative times
// out: none
//------------------------------------------------------------
void qml_exec_stats(const qml_exec_t * x, qml_exec_stats_t * out);

//------------------------------------------------------------
//Func : qml_exec_pool
//  in: x — executor
// out: the span-layout pool the executor reads and writes
//------------------------------------------------------------
qml_kv_pool_t * qml_exec_pool(qml_exec_t * x);

//------------------------------------------------------------
//Func : qml_exec_state_bytes
//recurrent layers keep a fixed-size state per slot instead of KV rows: the state after the slot's
//last pass, standing at one position for one owner (a pass from position 0 starts from zero); a sliding-window
//ring adds the window rows before that position
//  in: x — executor
// out: bytes of one slot's recurrent states (0: the model has no recurrent layer)
//------------------------------------------------------------
uint64_t qml_exec_state_bytes(const qml_exec_t * x);

//------------------------------------------------------------
//Func : qml_exec_state_save
//  in: x — executor; slot
//  in: dst (out), bytes — qml_exec_state_bytes; pos, owner (out) — where the states stand
// out: QML_OK, QML_ERR_INVALID_ARG (slot, size, no recurrent layer, states unknown)
//------------------------------------------------------------
qml_status_t qml_exec_state_save(qml_exec_t * x, uint32_t slot, void * dst, uint64_t bytes, int32_t * pos, uint64_t * owner);

//------------------------------------------------------------
//Func : qml_exec_state_save_at
//the states as they stood at an earlier position: a sliding-window ring (no recurrent layer) while it still holds the
//window rows before pos; recurrent states only at their own position. A capture that ends before the slot's last row (the
//last answer left out: answer_form) stores the window of its own end, and the segment restores without a recompute
//  in: x — executor; slot; pos — the position; owner — the states' owner; dst (out), bytes — qml_exec_state_bytes
// out: QML_OK, QML_ERR_INVALID_ARG (not at that position: the caller stores the rows without states)
//------------------------------------------------------------
qml_status_t qml_exec_state_save_at(qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner, void * dst, uint64_t bytes);

//------------------------------------------------------------
//Func : qml_exec_state_can
//  in: x — executor; slot; pos; owner
// out: 1 when qml_exec_state_save_at can save the states at pos, 0 otherwise
//------------------------------------------------------------
int qml_exec_state_can(const qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner);

//------------------------------------------------------------
//Func : qml_exec_state_load
//  in: x — executor; slot; src, bytes — as saved; pos, owner — where they stand
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_exec_state_load(qml_exec_t * x, uint32_t slot, const void * src, uint64_t bytes, int32_t pos, uint64_t owner);

//------------------------------------------------------------
//Func : qml_exec_state_copy
//one slot's states into another (n > 1 choices fork with the KV rows)
//  in: x — executor; src, dst — slots; owner — owner of the copy
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_exec_state_copy(qml_exec_t * x, uint32_t src, uint32_t dst, uint64_t owner);

//------------------------------------------------------------
//Func : qml_exec_state_back
//  in: x — executor
// out: 1 when it keeps a state where a slot's answer started (DeepSeek-V4.1: its last prompt's end but one row), so a slot
//      with states can go back there with qml_exec_state_rewind (answer_align); 0 otherwise
//------------------------------------------------------------
int qml_exec_state_back(const qml_exec_t * x);

//------------------------------------------------------------
//Func : qml_exec_state_rebase
//the slot's states stand at another position (TAWT: the rows below moved down; the states have no
//positions and keep what they folded in)
//  in: x — executor; slot; pos — new position; owner — must be the states' owner
// out: QML_OK (also without recurrent layers), QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_exec_state_rebase(qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner);

//------------------------------------------------------------
//Func : qml_exec_state_cut
//rows [a, a + L) of the slot were removed and the rows after them moved down by L (TAWT archive, peer records):
//recurrent states stand L lower and keep what they folded in; a sliding-window ring drops those rows and renames
//the later ones (call before qml_exec_shift_k rotates the moved rows)
//  in: x — executor; slot; a, L — removed rows; owner — must be the states' owner
// out: QML_OK (also without states), QML_ERR_INVALID_ARG (also when a row of the window after the cut was overwritten
//      in the ring by the removed span: nothing changed, the caller computes the KV again)
//------------------------------------------------------------
qml_status_t qml_exec_state_cut(qml_exec_t * x, uint32_t slot, uint32_t a, uint32_t L, uint64_t owner);

//------------------------------------------------------------
//Func : qml_exec_state_rewind
//the slot continues from an earlier position without recomputing: recurrent states only at their own position;
//a sliding-window ring when it still holds the window rows before pos
//  in: x — executor; slot; pos — position; owner — the states' owner
// out: QML_OK (also without states), QML_ERR_INVALID_ARG (cannot: the caller recomputes)
//------------------------------------------------------------
qml_status_t qml_exec_state_rewind(qml_exec_t * x, uint32_t slot, int32_t pos, uint64_t owner);

//------------------------------------------------------------
//Func : qml_exec_state_at
//  in: x — executor; slot; owner — session
// out: position the slot's states stand at for that owner, -1 when they are another's or unknown
//      (0 for a model without recurrent layers: nothing to continue)
//------------------------------------------------------------
int32_t qml_exec_state_at(const qml_exec_t * x, uint32_t slot, uint64_t owner);

QML_EXTERN_C_END

#endif // QML_EXEC_H
