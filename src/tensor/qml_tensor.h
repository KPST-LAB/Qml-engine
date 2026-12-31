// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// tensor/qml_tensor.h — tensor library (libqml_tensor): CUDA kernels for model layers in the qml tensor format
//
// The kernels serve the QML principles of the engine, not only speed:
//   identity / isolation — every pass names its sequences (one session's tokens each) and the state slot each one
//       owns; a kernel reads and writes only the token rows and the slot of its own sequence. The host checks the
//       descriptors before any launch (ranges inside the pass, no overlap, slot in range, one sequence per slot) and
//       passes the checked values to the kernels by value, so a caller cannot hand the GPU an unchecked table. No call
//       copies through the host or waits on it, so a pass can be captured in a CUDA graph.
//   persistence / continuity — a recurrent layer's state is session state, stored with the session's segments. It
//       keeps the layout the engine already persists (per slot and head, S[i][col] at col * Sk + i, the same as the
//       ggml path), so a stored session restores under either path. The state is read from state_in and written to
//       state_out: with two buffers a pass that fails leaves the committed state as it was. A pass split at any
//       token gives the same result as one pass (within rounding), and the windows a long pass is cut into do not
//       change a single bit.
//   security — workspace contents never reach a result (every byte read is written first in the same pass); token
//       rows outside the pass's sequences are never written; the same input gives the same bits (no atomics, fixed
//       reduction order), so results can be checked again.
//
// Layouts (fp32, row major, token outermost):
//   q, k   [n_all][Hk][Sk] at token stride q_ts / k_ts floats (views into one projection row are fine)
//   v      [n_all][Hv][Sv] at token stride v_ts
//   g      [n_all][Hv]     log decay (<= 0), beta [n_all][Hv] in (0, 1)
//   out    [n_all][Hv][Sv]
//   state  [n_slots][Hv][Sv][Sk] — element S[i][col] (key dim i, value dim col) at ((slot * Hv + h) * Sv + col) * Sk + i

#pragma once

#include "qml/qml_platform.h"

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

//------------------------------------------------------------
//Type : qml_tensor_status_t — result of a native kernel call
//------------------------------------------------------------
typedef enum
{
    QML_TENSOR_OK = 0,
    QML_TENSOR_E_ARG = 1,      // a descriptor or dimension was refused before any launch; nothing was written
    QML_TENSOR_E_SPACE = 2,    // the workspace is too small
    QML_TENSOR_E_CUDA = 3      // a CUDA call failed
} qml_tensor_status_t;

//------------------------------------------------------------
//Type : qml_tensor_seq_t — one sequence of a pass: one session's token rows and the state slot it owns
//------------------------------------------------------------
typedef struct
{
    uint32_t tok_offset;   // first token row in the pass
    uint32_t n_tokens;     // rows, > 0
    uint32_t slot;         // state slot, < n_slots, one sequence per slot in a pass
} qml_tensor_seq_t;

//------------------------------------------------------------
//Type : qml_tensor_gdn_t — one gated delta net (linear attention) layer call
//------------------------------------------------------------
typedef struct
{
    uint32_t      Hk, Hv;       // key heads, value heads (Hv a multiple of Hk)
    uint32_t      Sk, Sv;       // head dims (64 or 128; Sk = Sv but for Mistral 5: keys 128, values 64; the chunked kernel needs
                                //   Sk 128)
    uint32_t      head_map;     // key head of value head h: 0 = h % Hk (Qwen3.5), 1 = h / (Hv / Hk) (Qwen3-Next)
    uint32_t      n_slots;      // slots in the state pools
    uint32_t      n_all;        // token rows in the pass
    const float * q;  uint64_t q_ts;
    const float * k;  uint64_t k_ts;
    const float * v;  uint64_t v_ts;
    const float * g;
    const float * beta;
    const float * state_in;     // slot pool read at the start of each sequence
    float *       state_out;    // slot pool written at the end (may be state_in: in place)
    float *       out;
    const uint32_t * slot_dev;  // device: the slot of sequence s at slot_dev[s * slot_dev_stride] in place of the table's
    uint32_t      slot_dev_stride;   //   (qml_tensor_gdn_recurrent only: a captured decode step), or NULL
    uint32_t      g_ch;         // 1: g is a log decay per key channel [n_all][Hv][Sk] (Raon-1 RDA: the state's key rows decay
                                //   apart); qml_tensor_gdn_chunked refuses it, qml_tensor_gdn_aligned runs its whole 64-token
                                //   chunks through a chunk kernel of its own (Sk = Sv = 128) and the rest token by token
    const float * v_scale;      // [n_all][Hv]: v times this before the delta rule (write gate / erase gate), or NULL
    // qml_tensor_gdn_recurrent, one-token sequences (an MTP check): tok_next > 0 = each sequence's second token at row
    // tok_offset + tok_next, run after its first; the state after the first to state_mid (same layout), after the second to
    // state_out
    float *       state_mid;
    uint32_t      tok_next;
    int           state_type;   // QML_TENSOR_T_BF16: state_in / state_out / state_mid hold bf16 values at the same indices (2 bytes
                                //   a value; read as they are, written rounded to nearest even); otherwise fp32
    uint32_t      any_order;    // 1 (as qml_attention_t.any_order): a kernel may take a faster form whose bits depend on where
                                //   a pass was cut (the device's chunk kernel takes the tokens past the last 64-token
                                //   boundary as a masked chunk; qml_tensor_gdn_recurrent takes one-token sequences of a
                                //   bf16 pool with a lane's rows of a column as one load, the sums in that order); 0: those
                                //   tokens one at a time, the recurrence's sums in the fp32 pool's order
    const uint32_t * slot_out_dev;   // with slot_dev (qml_tensor_gdn_recurrent): device, the slot whose state_out rows sequence s
                                     //   writes at slot_out_dev[s * slot_dev_stride] (state_mid at slot_mid_dev's), or NULL: slot_dev's
    const uint32_t * slot_mid_dev;   // with slot_dev and tok_next: device, the slot whose state_mid rows sequence s writes at
                                     //   slot_mid_dev[s * slot_dev_stride], or NULL: slot_dev's (the rows read)
    // QML_TENSOR_T_F32 (0), or QML_TENSOR_T_BF16: q, k and v hold bf16 values (strides in values; qml_tensor_gdn_recurrent and
    // the device kinds that say so; the other tensor library calls refuse it)
    int           in_type;
    // 1 (with any_order and bf16 inputs, the sm100 device kind): the kernel does not depend on the pass (one persistent kernel at any
    // number of sequences, the tokens before the first boundary always token by token in the fp32 pool's order): a sequence's
    // bits depend on its own tokens and where it was cut (batch_invariant 1: always a multiple of 64 or its end)
    uint32_t      fixed_order;
    // 1 (with slot_dev and slot_out_dev, a decode step's rows of one sequence: a drafter's check): the device tables have one
    // entry per token row of the call; a sequence reads at its first row's slot_dev and the state after each token goes to that
    // token's slot_out_dev (every one another row of the pool than the row read)
    uint32_t      chain;
} qml_tensor_gdn_t;

//------------------------------------------------------------
//Type : qml_tensor_conv_t — causal depthwise conv1d of a recurrent layer with its per-slot input history
//------------------------------------------------------------
typedef struct
{
    uint32_t      ch;           // channels
    uint32_t      K;            // kernel width, 2..8; the slot keeps the last K - 1 inputs (times dilation)
    uint32_t      n_slots;
    uint32_t      n_all;
    uint32_t      silu;         // 1 = SiLU after the conv
    const float * x;  uint64_t x_ts;     // [n_all][ch] at token stride x_ts
    const float * w;                     // [ch][K]
    const float * state_in;              // [n_slots][ch][K - 1]
    float *       state_out;             // the same layout (may be state_in)
    float *       out; uint64_t out_ts;  // [n_all][ch] at token stride out_ts
    const uint32_t * slot_dev;           // device: the slot of sequence s at slot_dev[s * slot_dev_stride], read in place of the
    uint32_t      slot_dev_stride;       //   table's slots (a captured decode step: the table is fixed, the slots are not), or NULL
    uint32_t      dilation;              // taps dilation rows apart (0 = 1); the slot keeps the last (K - 1) x dilation inputs
                                         // ([n_slots][ch][(K - 1) dilation]), at most 16
    float *       state_mid;             // one-token sequences (an MTP check): tok_next > 0 = each sequence's second token at row
    uint32_t      tok_next;              //   tok_offset + tok_next after its first; the history after the first to state_mid
    // ch's first 2 l2_heads heads of 128 channels (a gated delta net's Q | K): each head's outputs also L2-normed (as
    // qml_tensor_l2norm, the same bits, eps l2_eps) into l2_q [n_all][l2_heads][128] and l2_k (0 = none); any sequences.
    // Those channels of out are then not kept (passes of more than 64 rows leave them unwritten)
    uint32_t      l2_heads;
    float         l2_eps;
    float *       l2_q, * l2_k;
    const uint32_t * slot_out_dev;       // with slot_dev: device, the slot whose state_out rows sequence s writes at
                                         //   slot_out_dev[s * slot_dev_stride] (state_mid at slot_mid_dev's), or NULL: slot_dev's
    const uint32_t * slot_mid_dev;       // with slot_dev and tok_next: device, the slot whose state_mid rows sequence s writes at
                                         //   slot_mid_dev[s * slot_dev_stride], or NULL: slot_dev's (the rows read)
    // QML_TENSOR_T_F32 (0), or QML_TENSOR_T_BF16: out, l2_q and l2_k hold bf16 values (strides in values; passes whose every
    // group of sequences has more than 64 rows and a sequence of more than one token, K 4, dilation 1 or 3, l2_heads, 16-byte
    // aligned rows; else QML_TENSOR_E_ARG before any launch)
    int           out_type;
    uint32_t      chain;                 // as qml_tensor_gdn_t.chain: the history after each token at its row's slot_out_dev
} qml_tensor_conv_t;

//------------------------------------------------------------
//Type : qml_tensor_ssm_t — one Mamba2 selective state space call (Nemotron-H, tensor/qml_tensor_ssm.cu)
//------------------------------------------------------------
typedef struct
{
    uint32_t      H, P;         // heads, channels per head (64)
    uint32_t      N, G;         // state channels per group (128), groups (H a multiple of G; head h reads group h / (H / G))
    uint32_t      n_slots;      // slots in the state pool
    uint32_t      n_all;        // token rows in the pass
    const float * xbc; uint64_t xbc_ts;   // the conv's output before its bias and SiLU: [n_all][H P | G N (B) | G N (C)]
    const float * conv_b;                 // the conv's bias [H P + 2 G N], or NULL
    const float * dt; uint64_t dt_ts;     // [n_all] rows of H values dt_ts apart (before dt_bias and softplus)
    const float * dt_bias, * A, * D;      // [H] each (A = -exp(A_log))
    const float * state_in;               // fp32 [n_slots][H][P][N], read at the start of each sequence
    float *       state_out;              // the same layout, written at the end (may be state_in)
    float *       out; uint64_t out_ts;   // [n_all][H P]: y = S C + D x (before the gated norm)
    const uint32_t * slot_dev;            // device: the slot of sequence s at slot_dev[s * slot_dev_stride] (a captured step), or NULL
    const uint32_t * slot_out_dev;        // with slot_dev: the slot written at slot_out_dev[s * slot_dev_stride], or NULL: slot_dev's
    uint32_t      slot_dev_stride;
} qml_tensor_ssm_t;

//------------------------------------------------------------
//Type : qml_tensor_seq_pos_t — a sequence of a pass with the KV position of its first token
//------------------------------------------------------------
typedef struct
{
    uint32_t tok_offset;   // first token row in the pass
    uint32_t n_tokens;     // rows, > 0
    uint32_t slot;         // KV slot, < n_slots, one sequence per slot in a pass
    uint32_t pos0;         // position (KV row in the slot) of the first token
} qml_tensor_seq_pos_t;

//------------------------------------------------------------
//Type : qml_tensor_qkv_t — QKV post-processing of one attention layer
//------------------------------------------------------------
typedef struct
{
    uint32_t      HQ, HKV, D;        // query heads, KV heads, head dim (64, 128, 256 or 512)
    uint32_t      n_rot;             // rotated dims (even, <= D; NEOX pairs i, i + n_rot / 2)
    uint32_t      q_gate;            // 1: Q rows are [HQ][2][D] (query, output gate); the gate stays where it is
    uint32_t      v_norm;            // 1: RMS norm of V without weight
    uint32_t      n_all;             // token rows in the pass
    uint32_t      n_slots;
    float         eps, rope_base, rope_freq_scale, attn_scale;
    const float * q;  uint64_t q_ts; // [n_all][HQ][D or 2 D]
    const float * k;  uint64_t k_ts; // [n_all][HKV][D]
    const float * v;  uint64_t v_ts; // [n_all][HKV][D]
    const float * q_norm;            // [D] or NULL (no norm)
    const float * k_norm;            // [D] or NULL
    void *        q_out;             // f16 [n_all][HQ][D]
    void *        pool;              // KV pool base (f16 rows); slot s, position t, this layer's K at
    uint64_t      pool_bytes;        //   pool + s * span + t * bpt + k_off, V at ... + v_off
    uint64_t      span, bpt, k_off, v_off;
} qml_tensor_qkv_t;

//------------------------------------------------------------
//Func : qml_tensor_qkv_post
//Q / K head RMS norm, partial RoPE, attn_scale on Q; Q written as f16, K and V written as f16 into the KV pool rows of
//each sequence's own slot and positions; one read of the projection rows, one write of the results
//  in: p — call; seqs, n_seqs — sequences with their first positions; st — stream
// out: status (QML_TENSOR_E_ARG: refused before any launch, nothing written)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_qkv_post(const qml_tensor_qkv_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_qkv_gemm_t — the QKV projection on tensor cores with the post-processing in its epilogue
//------------------------------------------------------------
typedef struct
{
    qml_tensor_qkv_t  post;              // norms, RoPE, outputs, pool as in qml_tensor_qkv_post (post.q / k / v unused)
    const void *  x;                 // bf16 [n_all][K] normed hidden rows, row stride x_ts elements (multiple of 8)
    uint64_t      x_ts;
    uint32_t      K;                 // hidden size, multiple of 32
    const void *  wq;                // bf16 [HQ * D (* 2 with q_gate)][K], rows of one head together (query D, then gate D)
    const void *  wk;                // bf16 [HKV * D][K]
    const void *  wv;                // bf16 [HKV * D][K]
    void *        g_out;             // f16 [n_all][HQ][D]: the output gate (q_gate models), NULL otherwise
} qml_tensor_qkv_gemm_t;

//------------------------------------------------------------
//Func : qml_tensor_qkv_gemm
//Q / K / V projections (bf16 x bf16 -> fp32 on tensor cores, one fixed K order, no split: a row's bits do not depend
//on the other rows of the pass) and, in the same kernel, the post-processing of qml_tensor_qkv_post; the projection rows
//are never written to memory. At most 128 sequences per call.
//  in: p — call; seqs, n_seqs — sequences with their first positions; st — stream
// out: status (QML_TENSOR_E_ARG: refused before any launch, nothing written)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_qkv_gemm(const qml_tensor_qkv_gemm_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_gemm_plan_t — batch-invariant GEMM plan for one weight shape (tensor/qml_tensor_gemm.cpp)
//------------------------------------------------------------
typedef struct qml_tensor_gemm_plan qml_tensor_gemm_plan_t;

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create
//one cuBLASLt algorithm fixed for a weight shape (split-K 1, valid for every pass size up to max_m): a row's result does
//not depend on the other rows of the pass
//  in: n, k — weight rows, hidden size; max_m — largest pass; ws_bytes — workspace (0: 32 MiB); out (out) — plan
// out: status (QML_TENSOR_E_ARG: no algorithm for the shape; QML_TENSOR_E_SPACE: the workspace did not fit in GPU memory,
//      the CUDA error cleared)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gemm_plan_create(uint32_t n, uint32_t k, uint32_t max_m, size_t ws_bytes, qml_tensor_gemm_plan_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_gemm_run
//out[m][n] (fp32) = x[m][k] (bf16) w[n][k]^T (bf16) with the plan's algorithm
//  in: p; x, ldx; w; out, ldc; m (1 .. max_m); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gemm_run(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, const void * w, float * out, uint64_t ldc,
                                uint32_t m, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gemm_run_add
//out[m][n] (fp32) += x[m][k] (bf16) w[n][k]^T (bf16) with the plan's algorithm: the product added to what out holds (a
//residual), in place of qml_tensor_gemm_run into a buffer and an add kernel
//  in: as qml_tensor_gemm_run
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gemm_run_add(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, const void * w, float * out, uint64_t ldc,
                                    uint32_t m, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_batched
//a fixed algorithm for a batch of matrices of one shape per call (weights n x k apart): each row of each matrix still
//depends only on that row
//  in: n, k; max_m — largest rows per matrix; batch — matrices per call; ws_bytes (0: 32 MiB); out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_batched(uint32_t n, uint32_t k, uint32_t max_m, uint32_t batch, size_t ws_bytes, qml_tensor_gemm_plan_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_gemm_run_batched
//out[b][m][n] (fp32) = x[b][m][k] (bf16) w[b][n][k]^T (bf16) for batch matrices (at most the plan's)
//  in: p; x, ldx, sx — activations, row stride, matrix stride (elements); w, sw — weights, matrix stride; out, ldc, sc;
//      m (1 .. max_m); batch; st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_run_batched(const qml_tensor_gemm_plan_t * p, const void * x, uint64_t ldx, uint64_t sx, const void * w, uint64_t sw,
                                        float * out, uint64_t ldc, uint64_t sc, uint32_t m, uint32_t batch, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_ptrs
//a fixed algorithm for a batch of matrices of one shape given by arrays of their addresses (no stride between them):
//each row of each matrix still depends only on that row
//  in: n, k; max_m — largest rows per matrix; batch — matrices per call, or 0: a plan of one matrix given directly, for
//      qml_tensor_gemm_run (out then holds values of out_type, ldc counts them); ws_bytes (0: 32 MiB); out_type —
//      QML_TENSOR_T_F32, or QML_TENSOR_T_BF16: each fp32 sum rounded to bf16 by the GEMM (QML_TENSOR_E_ARG for another type);
//      out (out)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gemm_plan_create_ptrs(uint32_t n, uint32_t k, uint32_t max_m, uint32_t batch, size_t ws_bytes, int out_type,
                                                     qml_tensor_gemm_plan_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_ws
//qml_tensor_gemm_plan_create_ptrs of one matrix (batch 0) on the caller's workspace: plans that run one after another on a
//stream share one workspace instead of each holding its own (the caller keeps ws until the plans are destroyed)
//  in: n, k; max_m; out_type — QML_TENSOR_T_F32 or QML_TENSOR_T_BF16; ws, ws_bytes — the workspace; out (out)
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_plan_create_ws(uint32_t n, uint32_t k, uint32_t max_m, int out_type, void * ws, size_t ws_bytes,
                                                   qml_tensor_gemm_plan_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_gemm_run_ptrs
//out[b] (the plan's out_type, [m][n]) = x[b] (bf16, [m][k]) w[b]^T (bf16, [n][k]); x, w and out are device arrays of batch
//addresses
//  in: p — plan of qml_tensor_gemm_plan_create_ptrs; x, ldx; w; out, ldc; m (1 .. max_m); batch (1 .. the plan's); st
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gemm_run_ptrs(const qml_tensor_gemm_plan_t * p, const void * const * x, uint64_t ldx, const void * const * w,
                                     void * const * out, uint64_t ldc, uint32_t m, uint32_t batch, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_destroy
//  in: p — plan or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_gemm_plan_destroy(qml_tensor_gemm_plan_t * p);

//------------------------------------------------------------
//Func : qml_tensor_gdn_ws_bytes
//  in: Hv — value heads; window_chunks — 64-token chunks processed per window (>= 1)
// out: workspace bytes of the chunked kernel for that window; a longer pass runs in several windows
//------------------------------------------------------------
QML_API size_t qml_tensor_gdn_ws_bytes(uint32_t Hv, uint32_t window_chunks);

//------------------------------------------------------------
//Func : qml_tensor_gdn_check
//  in: p — layer call; seqs, n_seqs — sequences; chunked — 1 for the chunked kernel's dimension limits
// out: QML_TENSOR_OK or QML_TENSOR_E_ARG
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_check(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, int chunked);

//------------------------------------------------------------
//Func : qml_tensor_gdn_recurrent
//token by token (decode, short passes, reference on the GPU)
//  in: p — layer call; seqs, n_seqs — sequences; st — stream
// out: status; p->out rows of the sequences and their state_out slots written
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gdn_recurrent(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gdn_chunked
//64-token chunks (prefill): per chunk the in-chunk part in parallel, then one scan per sequence over its chunks
//  in: p — layer call (Sk 128); seqs, n_seqs — sequences; ws, ws_bytes — device workspace
//      (qml_tensor_gdn_ws_bytes, any window size >= 1 chunk); st — stream
// out: status; p->out rows of the sequences and their state_out slots written
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_gdn_chunked(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, void * ws,
                                   size_t ws_bytes, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gdn
//each sequence on the faster kernel for its length (recurrent below QML_TENSOR_GDN_CHUNK_MIN tokens, chunked above)
//  in: p — layer call; seqs, n_seqs — sequences; ws, ws_bytes — chunked workspace; st — stream
// out: status; p->out rows of the sequences and their state_out slots written
//------------------------------------------------------------
#define QML_TENSOR_GDN_CHUNK_MIN 192
qml_tensor_status_t qml_tensor_gdn(const qml_tensor_gdn_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes,
                           cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gdn_aligned
//the engine's gated delta net call: 64-token chunks at absolute positions (whole chunks chunked, the parts before the
//first and after the last boundary token by token). Passes cut at multiples of 64 give the same bits as one pass.
//  in: p — layer call; seqs, n_seqs — sequences with the position of their first token; ws, ws_bytes — chunked
//      workspace; st — stream
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gdn_aligned(const qml_tensor_gdn_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes,
                                   cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_conv
//  in: p — conv call; seqs, n_seqs — sequences; st — stream
// out: status; p->out rows of the sequences and their state_out slots written
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_conv(const qml_tensor_conv_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_ssm_scan
//the Mamba2 recurrence token by token of each sequence (the same sums for one token or many: a decode step and a prefill pass
//give the same bits)
//  in: p — call; seqs, n_seqs — sequences; st — stream
// out: status (QML_TENSOR_E_ARG: P 64 and N 128 only); p->out rows of the sequences and their state_out slots written
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_ssm_scan(const qml_tensor_ssm_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_ssm_norm
//the Mamba2 output norm: per row and group of GS channels, out = RMSNorm(y SiLU(z)) w (the norm after the gate)
//  in: y, y_ts — [rows][G GS] fp32; z, z_ts — the gate rows; rows; G; GS; w — [G GS] fp32; eps; out, out_ts; out_type —
//      QML_TENSOR_T_F32 or QML_TENSOR_T_BF16; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_ssm_norm(const float * y, uint64_t y_ts, const float * z, uint64_t z_ts, uint32_t rows, uint32_t G, uint32_t GS,
                                    const float * w, float eps, void * out, uint64_t out_ts, int out_type, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_l2norm
//x / max(|x|, eps) per head row (the q / k normalization of a gated delta net)
//  in: x — [n][heads][d] at token stride x_ts; n, heads, d (<= 1024); eps; st — stream
//  in: out (out) — [n][heads][d] contiguous (aliases x only when x_ts = heads * d)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_l2norm(const float * x, uint64_t x_ts, uint32_t n, uint32_t heads, uint32_t d, float eps, float * out,
                              cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_norm_blend
//per row (Amazon Ergo after the attention output and the FFN: the residual blend): x = rmsnorm(x) * xw, then h = h * c + x
//per value, each product and sum rounded (the same bits as qml_tensor_rmsnorm of x in place, then qml_tensor_eltwise multiply
//h by c and add x); with out2 also out2 = rmsnorm(h) * w2 of the new h (as qml_tensor_rmsnorm of h into out2); with a, first
//a = rmsnorm(a) * aw in place and x = x + a (as qml_tensor_rmsnorm of a and qml_tensor_eltwise add); one launch instead of up
//to six
//  in: x (in/out), x_rs; xw — [d] or NULL; h (in/out), h_rs; c — [d]; rows; d (<= 8,192); eps; w2 — [d] or NULL; out2 (out, or
//      NULL), out2_rs; a (in/out, or NULL), a_rs, aw — [d] or NULL; st — stream
// out: status (QML_TENSOR_E_ARG before any launch)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_norm_blend(float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * c,
                                                  uint32_t rows, uint32_t d, float eps, const float * w2, float * out2, uint64_t out2_rs,
                                                  float * a, uint64_t a_rs, const float * aw, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_post_add_rmsnorm
//per row (Gemma 3 / 4 after the attention output or the FFN): h = (h + rmsnorm(x) * xw) * scale, then out = rmsnorm(h) * w;
//rows of a multiple of 4 values on 16-byte boundaries as float4 with the sums in another order; otherwise each step the
//operations and order of qml_tensor_rmsnorm, the element-wise add and multiply (the same bits as those calls)
//  in: x — rows of d (<= 8192) at row stride x_rs (not changed); xw — [d] post-norm weights; h (in/out) — rows at row stride
//      h_rs; scale — one value multiplied into h, or NULL; rows; d; w — [d] or NULL; eps; out — NULL (h only), or rows at
//      row stride out_rs in values of out_type (QML_TENSOR_T_F32 or QML_TENSOR_T_BF16; not x or h); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_post_add_rmsnorm(const float * x, uint64_t x_rs, const float * xw, float * h, uint64_t h_rs, const float * scale,
                                        uint32_t rows, uint32_t d, const float * w, float eps, void * out, uint64_t out_rs, int out_type,
                                        cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_rmsnorm
//x * rsqrt(mean(x^2) + eps) * w per row
//  in: x — rows of d (<= 8192) at row stride x_rs; rows; w — [d] or NULL; eps; out (out) — at row stride out_rs (values of
//      out_type); out_type — QML_TENSOR_T_F32, or QML_TENSOR_T_BF16: each fp32 result rounded to bf16 (out is not x); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_rmsnorm(const float * x, uint64_t x_rs, uint32_t rows, uint32_t d, const float * w, float eps,
                               void * out, uint64_t out_rs, int out_type, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gated_rmsnorm
//rmsnorm(o) * w * gate(z) per head row (the output of a gated delta net)
//  in: o, z — [rows][d] contiguous; rows; d (<= 1024); w — [d]; eps; gate — 0 silu(z), 1 sigmoid(z) (Raon-1 RDA)
//  in: out (out) — [rows][d] fp32, or bf16 with out_type QML_TENSOR_T_BF16 (each fp32 result rounded); out_type — QML_TENSOR_T_F32
//      or QML_TENSOR_T_BF16; st — stream
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gated_rmsnorm(const float * o, const float * z, uint32_t rows, uint32_t d, const float * w, float eps,
                                     int gate, void * out, int out_type, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_idx_t — where a sparse attention layer's indexer keys are (tensor/qml_tensor_idx.cu; one key a token)
//------------------------------------------------------------
typedef struct
{
    void *           pool;             // KV pool: the key of row r of slot s at pool + s span + r bpt + idx_off (16-byte aligned):
    uint64_t         span, bpt;        //   dim e4m3 values, their scale f32, zeros to 144 bytes
    uint64_t         idx_off;
    const uint32_t * blk;              // identity blocks as qml_attention_t, or NULL
    uint32_t         blk_per_slot;
    uint32_t         heads, dim;       // query heads (8), values of a head and of a key (128)
} qml_tensor_idx_t;

//------------------------------------------------------------
//Func : qml_tensor_idx_put
//each row's key into its token row: layer norm (k - mean) rsqrt(var + eps) w + b rounded to bf16, then e4m3 values over one scale
//(the largest magnitude / 448 up to a power of two; all-zero keys: scale 0)
//  in: p; k — [rows][k_rs] fp32 (128 values); rows; w, b — [128]; eps; tok — device [rows][3]: slot, KV row, not read
//      (qml_tensor_rope_kv_t.tok); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_idx_put(const qml_tensor_idx_t * p, const float * k, uint32_t k_rs, uint32_t rows, const float * w, const float * b,
                                               float eps, const int32_t * tok, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_idx_score
//each query row's score of the keys 0 .. its own row: s_k(j) sum_h w[h] s_q(h) / 32 relu(q_h . k_j), q rounded to e4m3 as the keys
//  in: p; q — [rows][q_rs] fp32 (8 heads of 128); w — [rows][w_rs] fp32 (8 weights); rows; dev — device [rows][2]: slot, last KV row
//      (as qml_attention_run_dev, below max_rows); max_rows — KV rows the launch covers; scores (out) — [rows][s_rs], s_rs at least
//      max_rows (entries past a row's last KV row are not written); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_idx_score(const qml_tensor_idx_t * p, const float * q, uint32_t q_rs, const float * w, uint32_t w_rs, uint32_t rows,
                                                 const uint32_t * dev, uint32_t max_rows, float * scores, uint32_t s_rs, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_idx_topk
//each query row's k highest scores as ascending KV rows (of equal scores the lower rows; all rows when at most k)
//  in: scores — [rows][s_rs] (qml_tensor_idx_score); rows; dev — device [rows][2]: slot, last KV row; k; sel (out) — device
//      [rows][k] (qml_attention_t.sel); dev_sel (out) — device [rows][2]: slot, selected rows - 1 (the attention's dev with sel); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_idx_topk(const float * scores, uint32_t s_rs, uint32_t rows, const uint32_t * dev, uint32_t k, uint32_t * sel,
                                                uint32_t * dev_sel, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_wide_read
//Mistral 5's wide residual read: out[r] = sum_i f[i] s[r][i] over n streams of E values, and / or that RMS-normed by w
//  in: s — [rows][n][E]; n (1 .. 8); E (<= 12288); rows; f — [n] device (NULL with n 1: the factor 1, a plain RMS norm); w — [E]
//      (NULL without normed); eps; out, normed (out; either may be NULL)
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_wide_read(const float * s, uint32_t n, uint32_t E, uint32_t rows, const float * f, const float * w, float eps,
                                                 float * out, float * normed, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_wide_write
//Mistral 5's wide residual write: s[r][i] = s[r][i] retain[i] + write[i] (u[r] + u2_scale u2[r]); with h every stream set to h[r]
//(the embedding at the first block)
//  in: s — [rows][n][E] (in / out); n; E; rows; retain, write — [n] device; u — [rows][E]; u2 — [rows][E] or NULL; u2_scale; h —
//      [rows][E] or NULL; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_wide_write(float * s, uint32_t n, uint32_t E, uint32_t rows, const float * retain, const float * write,
                                                  const float * u, const float * u2, float u2_scale, const float * h, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gdp_expand
//Mistral 5's gated delta product as gated delta net rows (qml_tensor_gdn_recurrent): token t's j-th of `steps` keys, values
//and betas at row t steps + j; q on the last step only, the decay on the first only (g = max(a_neg softplus(alpha + dt), floor),
//beta = sigmoid(beta_in))
//  in: qk — the L2-normed heads q [Hk][Sk] | k [Hk][steps][Sk] of a token in two halves, [2][S][Hk (1 + steps) / 2][Sk] (as
//      qml_tensor_conv writes them, l2_heads Hk (1 + steps) / 2: l2_q, then l2_k); v — [S][Hv][steps][Sv] at stride v_ts;
//      S; Hk (= Hv; Hk (1 + steps) even), Sk, Hv, Sv, steps; alpha — [S][Hv] at a_ts; beta_in — [S][Hv][steps] at b_ts; a_neg (-exp(A_log)), dt —
//      [Hv]; floor; q3, k3 — [S steps][Hk][Sk], v3 — [S steps][Hv][Sv], g3, b3 — [S steps][Hv] (out); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gdp_expand(const float * qk, const float * v, uint64_t v_ts, uint32_t S, uint32_t Hk, uint32_t Sk, uint32_t Hv, uint32_t Sv,
                                                  uint32_t steps, const float * alpha, uint64_t a_ts, const float * beta_in, uint64_t b_ts,
                                                  const float * a_neg, const float * dt, float floor, float * q3, float * k3, float * v3, float * g3,
                                                  float * b3, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gdp_gather
//the gated delta product's output per token: the last step's row of each value head times silu(z), then RMS-normed over its
//Sv values and times w (a weight per channel, [Hv Sv]): the gate before the norm
//  in: o3 — [S steps][Hv][Sv]; S; steps; Hv; Sv (<= 1024); z — [S][Hv Sv] at z_ts; w; eps; out — [S][Hv Sv] (out); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gdp_gather(const float * o3, uint32_t S, uint32_t steps, uint32_t Hv, uint32_t Sv, const float * z, uint64_t z_ts,
                                                  const float * w, float eps, float * out, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_relu2_clamp
//x = relu(c tanh(x / c))^2 in place (Mistral 5's clamped squared ReLU)
//  in: x; n; c (> 0); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_relu2_clamp(float * x, uint64_t n, float c, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gdn_gates
//the decay and write gates of a gated delta net layer per (token, value head): g = softplus(alpha + dt_bias) * a (a =
//-exp(A_log) as stored), beta = sigmoid(beta_in); as llama.cpp qwen35 builds them
//  in: alpha, beta_in — [rows][Hv] at row stride ts; dt_bias, a — [Hv]; rows; Hv; g, beta (out) — [rows][Hv]; st
//  in: Sk — 0: the form above. > 0, a decay per key channel (Raon-1 RDA): alpha is [rows][Hv Sk] contiguous, dt_bias [Hv Sk],
//      g (out) [rows][Hv Sk] = floor x sigmoid(-a[h] x (alpha + dt_bias)); write_in — [rows][Hv] at row stride ts;
//      v_scale (out) — [rows][Hv] = sigmoid(beta_in + write_in) / sigmoid(beta_in) (write gate over erase gate)
//  in: floor — the log decay's lower bound (negative); write_in, v_scale — with Sk > 0 only (NULL otherwise)
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gdn_gates(const float * alpha, const float * beta_in, uint64_t ts, const float * dt_bias, const float * a,
                                 uint32_t rows, uint32_t Hv, uint32_t Sk, float floor, const float * write_in, float * g, float * beta,
                                 float * v_scale, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_mhc_t — one site of a multi-stream residual (Raon-mHC): the branch input selected from n streams, the
//branch output written back and the streams mixed
//With z = (w . flat streams) x rsqrt(mean(flat^2) + eps), in the order pre [n], post [n], res [(n - 1)^2]:
//  h_pre = sigmoid(s_pre z_pre + b_pre), h_post = post_factor x sigmoid(s_post z_post + b_post),
//  E = Q T Q^T (T the (n - 1) x (n - 1) matrix s_res z_res + b_res, Q the n x (n - 1) Helmert basis),
//  B = (I + 1 1^T / n) / 2, rho = max(0, max(-E / B)), H = (1 - gamma) I + gamma (B + E / (1 + rho)), gamma = sigmoid(mix)
//route: h = sum_i h_pre[i] x_i, a = h (a copy the mix reads), coef = h_pre | h_post | H per row
//mix:   x_i = sum_j H[i][j] x_j + h_post[i] (h - a): h holds the branch input plus what the branch added to it
//Without weights (w NULL): route writes the mean of the streams, mix adds (h - a) to every stream
//------------------------------------------------------------
typedef struct
{
    uint32_t      n;            // streams (2 .. 8)
    uint32_t      E;            // values per stream
    uint32_t      rows;
    float *       x;            // streams [rows][n][E] (mix: in / out)
    int           w_type;       // QML_TENSOR_T_F32 or QML_TENSOR_T_BF16 of w_pre / w_post / w_res
    const void *  w_pre;        // [n][n E], or NULL: no selector (mean / plain add)
    const void *  w_post;       // [n][n E]
    const void *  w_res;        // [(n - 1)^2][n E]
    const float * b_pre;        // [n]
    const float * b_post;       // [n]
    const float * b_res;        // [(n - 1)^2]
    const float * s_pre;        // [1] each: the pre, post and res scales, the mix value
    const float * s_post;
    const float * s_res;
    const float * mix;
    float         post_factor;
    float         eps;
    float *       coef;         // [rows][2 n + n n] (route: out; mix: in)
    float *       h;            // [rows][E] at row stride h_rs (route: out; mix: in)
    uint64_t      h_rs;
    float *       a;            // [rows][E] contiguous (route: out; mix: in)
    // kind QML_TENSOR_MHC_GATED (Qwen4 hyper-connections; w_pre and the selector fields unused): with n_i = x_i x rsqrt(mean(x_i^2)
    // + eps) x norm_w_i per stream, z = silu((W_down n) / n_streams), g = sigmoid(W_up z):
    //   route: h = mean_i(g_i n_i), a = h, coef[row][i] = 2 sigmoid((W_inj n)_i / n_streams) (W_inj NULL: h alone, the final read;
    //          a NULL: not written; h NULL: h_bf alone, the sm100 device kind's read only)
    //   mix:   x_i += coef[row][i] (h - a) (a NULL, bf16 streams: the branch outputs alone, add_a + add_b; h not read)
    uint32_t      kind;         // 0: the Raon-mHC selector above, or QML_TENSOR_MHC_GATED
    uint32_t      rank;         // W_down rows (W_up columns)
    const float * norm_w;       // [n E] per stream
    const void *  w_down;       // BF16 [rank][n E]
    const void *  w_up;         // BF16 [n E][rank]
    const void *  w_inj;        // BF16 [n][n E], or NULL. Right after w_down's rows and followed by zero rows up to a multiple of 16 rows of
                                //   the two: the sm100 device kind's read takes both in one GEMM
    float *       ws;           // [rows][2 n E + rank + 4 ceil(n / 4)] (16-byte aligned)
    // gated mix only: the branch output h plus add_a, then plus add_b (each [rows][E] contiguous, or NULL; each add rounded in
    // that order, as adds to h before the mix)
    const float * add_a;
    const float * add_b;
    // gated route: h rounded to bf16 as well, [rows][E] contiguous (16-byte aligned; NULL: not written). Written by the kernels
    // that write h (up to 64 rows, or more rows through dense), else converted after them
    void *        h_bf;
    // gated route of more than 64 rows only: the products with W_down, W_inj and W_up as GEMMs through this weight-matmul
    // object (qml_tensor_dense_matmul, bf16 rows as they are; rows in pieces of its largest pass at most 4,096; NULL: the
    // kernels whose bits are the decode step's). The normed streams are rounded to bf16 once and the gates' terms use them
    struct qml_tensor_dense * dense;
    // the streams' type: QML_TENSOR_T_F32 (0), or QML_TENSOR_T_BF16: x holds bf16 values (gated kind: a route of up to 64 rows
    // or through dense, and the mix; kind 0 without weights: the mix), each result rounded when stored
    int           x_type;
    // gated route of up to 64 rows with fp32 streams: the mix of the site before applied by the route's first kernel (the
    // streams are read once, not mixed in place and read again): x_i + mix_coef[row][i] (mix_h - mix_a) is what the route
    // reads, written to x_out [rows][n][E] (x is not changed; the caller's streams are x_out afterwards). mix_coef — the
    // coefficients of the site before, [rows][2 n + n n] (may be coef: the route writes its own after reading them);
    // mix_h, mix_h_rs, mix_a — its branch output and input (may be h and a). All 16-byte aligned, E a multiple of 4; NULL: no mix
    const float * mix_coef;
    const float * mix_h;
    uint64_t      mix_h_rs;
    const float * mix_a;
    float *       x_out;
    // gated kind: w_type QML_TENSOR_T_Q8_0R says w_down, w_inj and w_up are Q8_0R rows (any other value:
    // BF16 as above). A route of up to 64 rows reads them as they are; one of more rows first writes their bf16 values to
    // w_bf ([(2 rank + n) n E] bf16, 16-byte aligned: W_down, W_inj, W_up) and reads those (the same bits as bf16 weights)
    void *        w_bf;
    // gated kind, routes of up to 8 rows: warps a block of g_dot_k (the device's qml_device_ops_t.mhc_dot_warps), 0: as many as
    // hold the outputs in the fewest blocks. The same products per warp, the same bits
    uint32_t      dot_warps;
    // gated route on the sm100 device kind: 1 = every sum in one order at any row count and any place of the row (batch_invariant 1);
    // rows from 1 up, fp32 or bf16 streams, dense an object of one plan (qml_tensor_dense_one_plan). The tensor library does not read it
    uint32_t      fixed_order;
} qml_tensor_mhc_t;

#define QML_TENSOR_MHC_GATED 1u

//------------------------------------------------------------
//Type : qml_tensor_ple_t — a per-layer embedding's steps of kind QML_TENSOR_PLE_NGRAM (Qwen4: hashed n-gram tables)
//lookup: for each row (token t of a sequence), order o = 2 .. ngram and table j = (o - 2) heads + h: z = XOR over p = 0 .. o - 1 of
//  (id(t - p) x mult[p]) (int64, wrapping), where id(t - p) is the end-of-text id when an end-of-text id lies in t - p .. t - 1 or
//  t - p is before the sequence's history; the table row (z mod sizes[j]) + offs[j] (mod with the sign of the divisor) gives
//  out's head_dim values at column j head_dim. The history is the slot's last ngram - 1 ids (hist; end-of-text ids after a
//  reset), updated to the sequence's last ids
//gate: per row and stream i, c = sum_e key_i[e] query_i[e] / sqrt(E), c = sign(c) sqrt(max(|c|, 1e-6)),
//  u_i[e] = sigmoid(c) value[e]
//------------------------------------------------------------
typedef struct
{
    uint32_t         kind;         // QML_TENSOR_PLE_NGRAM
    // lookup
    uint32_t         n_all;        // rows of the pass
    uint32_t         ngram;        // 2 .. 8
    uint32_t         heads;        // tables per order
    uint32_t         head_dim;     // values per table row
    const int32_t *  ids;          // [n_all] token ids (device)
    int32_t          eos;          // the end-of-text id
    int32_t *        hist;         // [n_slots][ngram - 1] (device; read at the start of each sequence, written at its end)
    uint32_t         n_slots;
    const uint32_t * slot_dev;     // device: the slot of sequence s at slot_dev[s * slot_dev_stride] in place of the table's (a
    uint32_t         slot_dev_stride;   //   captured decode step), or NULL
    const int64_t *  mult;         // [ngram] odd multipliers (device)
    const int64_t *  sizes;        // [(ngram - 1) heads] table sizes (device)
    const int64_t *  offs;         // [(ngram - 1) heads] first rows (device)
    const void *     table;        // [rows of all tables][head_dim]
    int              table_type;   // QML_TENSOR_T_BF16 or QML_TENSOR_T_F32 (QML_TENSOR_T_Q8_0 GGUF qwen4exp; QML_TENSOR_T_F16
                                   //   ModelOpt FP8 tables times their scale)
    uint64_t         table_nb1;    // bytes per table row
    float *          out;          // [n_all][(ngram - 1) heads head_dim]
    // gate
    uint32_t         rows;
    uint32_t         n;            // residual streams
    uint32_t         E;            // values per stream
    const float *    key;          // [rows][n E]
    const float *    query;        // [rows][n E]
    const float *    value;        // [rows][E]
    float *          u;            // [rows][n E]
    // lookup, with slot_dev: device, the slot whose hist row sequence s writes at slot_out_dev[s * slot_dev_stride], or NULL:
    // slot_dev's
    const uint32_t * slot_out_dev;
    // lookup: the tables in host memory the GPU does not read (a file mapping): the rows' table rows
    // gathered by the host into a staging buffer (qml_tensor_ple_host_t; table unused), or NULL
    struct qml_tensor_ple_host * host;
    uint32_t         chain;        // lookup: as qml_tensor_gdn_t.chain, the id history after each token at its row's slot_out_dev
} qml_tensor_ple_t;

//------------------------------------------------------------
//Type : qml_tensor_ple_host_t — host gathering of qml_tensor_ple_lookup (qml_tensor_ple_t.host): the lookup writes each
//row's table row index into ids, a host function of the stream copies those table rows from table into rows, a kernel
//turns them into the output; the caller keeps it (and its pinned mapped buffers) as long as a captured graph uses it
//------------------------------------------------------------
typedef struct qml_tensor_ple_host
{
    const uint8_t *  table;        // host address of the tables (pageable), table_nb1 bytes a row (qml_tensor_ple_t's)
    uint64_t         table_nb1;
    int64_t *        ids;          // pinned mapped [1 + max_rows]: ids[0] the count, then the rows' table row indices
    int64_t *        ids_dev;      // its device address
    uint8_t *        rows;         // pinned mapped [max_rows][table_nb1]: the gathered rows
    uint8_t *        rows_dev;     // its device address
    uint64_t         max_rows;     // (pass rows) x (ngram - 1) heads at most
    // qml_tensor_ple_host_start: a host thread answers the gathering instead of a host function of the
    // stream (RTX 4090 Qwen4 Q8_0 decode 9.84 -> 9.74 ms/token). The lookup raises flags[0], the thread copies the rows and
    // sets flags[1] to it, a one-block kernel waits for that and copies the rows to rows_buf. All NULL: the host function
    uint32_t *       flags;        // pinned mapped [2]: the request and the answer (sequence numbers)
    uint32_t *       flags_dev;    // its device address
    uint32_t *       seq_dev;      // device: the last request's sequence number
    uint8_t *        rows_buf;     // device [max_rows][table_nb1]: the rows the waiting kernel copies
    void *           thread;       // the thread (internal)
    // (qml_serve --expert-host hybrid; fd 0 = none = as before) fd > 0: an open descriptor of the model
    // file behind table, the table's first row at byte file_off of it; the gathering then keeps no pages: each row from a row
    // cache of cache_rows rows (4-way sets, the row used least recently leaves; 0 = none), else from table as without it (the
    // pages of the missing rows asked for at once, then copied) and those pages let go (MADV_DONTNEED). The gatherings of
    // one fd share one cache (made at the first gathering, kept to the end of the process). Same rows as from table
    int              fd;
    uint64_t         file_off;
    uint64_t         cache_rows;
} qml_tensor_ple_host_t;

//------------------------------------------------------------
//Func : qml_tensor_ple_host_start
//a host thread for h's gathering and its buffers (h's ids, rows, table_nb1 and max_rows set; once; stop before freeing h)
//  in: h (in/out)
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_ple_host_start(qml_tensor_ple_host_t * h);

//------------------------------------------------------------
//Func : qml_tensor_ple_host_stop
//ends h's thread and frees what qml_tensor_ple_host_start made (no stream may still wait for it)
//  in: h (in/out)
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_ple_host_stop(qml_tensor_ple_host_t * h);

#define QML_TENSOR_PLE_NGRAM 1u

//------------------------------------------------------------
//Func : qml_tensor_ple_lookup
//  in: p (lookup fields); seqs, n_seqs — the pass's sequences (one per slot); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_ple_lookup(const qml_tensor_ple_t * p, const qml_tensor_seq_t * seqs, uint32_t n_seqs, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_ple_gate
//  in: p (gate fields); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_ple_gate(const qml_tensor_ple_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_mhc_route
//  in: p — the site (x read; coef, h, a written); st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_mhc_route(const qml_tensor_mhc_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_mhc_mix
//  in: p — the site after its branch ran (coef, h, a read; x rewritten); st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_mhc_mix(const qml_tensor_mhc_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : weight block formats converted by qml_tensor_dequant_bf16 (the GGUF / ggml type numbers)
//------------------------------------------------------------
enum
{
    QML_TENSOR_T_F32 = 0,
    QML_TENSOR_T_F16 = 1,
    QML_TENSOR_T_Q4_0 = 2,
    QML_TENSOR_T_Q8_0 = 8,
    QML_TENSOR_T_Q3_K = 11,
    QML_TENSOR_T_Q4_K = 12,
    QML_TENSOR_T_Q5_K = 13,
    QML_TENSOR_T_Q6_K = 14,
    QML_TENSOR_T_BF16 = 30,
    QML_TENSOR_T_MXFP4 = 39,
    QML_TENSOR_T_NVFP4 = 40      // NVFP4 in the engine's order: 32 values in 18 bytes { u8 s0, s1 (E4M3 scales
                                 // of values 0..15 and 16..31); u8 qs[16] (byte j: value j low nibble, j + 16 high, E2M1 codes) };
                                 // value = e2m1 x e4m3 (times the matrix's global scale, qml_tensor_moe_dec_t.exp_gscale). GGUF's
                                 // NVFP4 number with its own block (64 values: 4 scales, then 32 bytes of 16-value halves): the
                                 // same bytes reordered at load (not read yet)
};

//------------------------------------------------------------
//Type : the engine's decode copies of weights: aligned forms of a GGUF type with the same
//decoded groups, read by the int8 decode kernels (qml_tensor_matvec with xq, qml_tensor_matvec3, qml_tensor_moe_decode) only
//------------------------------------------------------------
enum
{
    QML_TENSOR_T_Q3_KR = 200,    // Q3_K: per 32 values 16 bytes of codes + 4 (byte b: value b low nibble, b + 16 high), d f16, two int8 scales
    QML_TENSOR_T_Q8_0R = 201     // Q8_0: a row of K values (K multiple of 256) as the K int8 values, then the K / 32
                                 // f16 scales (K / 32 x 34 bytes a row); value i = int8[i] x d[i / 32]. The gated hyper-connection weights
                                 // on compute capability 8.x (qml_tensor_mhc_t.w_type), read as the bf16 values bf16_rn(q x d); dense
                                 // weights converted at load (qml_tensor_quant_weight): fp32 rows by qml_tensor_matvec / matvec3 on
                                 // compute capability 10 (K 4,096 / 8,192), bf16 by qml_tensor_dequant_bf16
};

//------------------------------------------------------------
//Type : weight formats of checkpoints with no GGUF type, converted by qml_tensor_dequant_bf16 and read by qml_tensor_moe_f16
//------------------------------------------------------------
enum
{
    QML_TENSOR_T_MXFP8 = 210,    // OCP MX FP8, a row of K values (K multiple of 32): the K / 32 E8M0 scales (zero bytes up to a multiple of
                                 // 16), then the K E4M3 (fn) values; value i = e4m3[i] x 2^(scale[i / 32] - 127); rows 16-byte aligned
    QML_TENSOR_T_NVFP4_LR = 212,  // NVFP4 values, an fp32 scale per row, plus a rank-64 bf16 product: qml_tensor_matvec with fp32 rows
                                 // (op STORE; layout: qml_tensor_e8fp4.h)
    QML_TENSOR_T_E8FP4 = 211     // SubFP4: 16-bit E8 lattice codes of 8 values, 2-bit scales per 16, a scale per row, the input rotated by
                                 // signs and a Hadamard transform per 128 (tensor/qml_tensor_e8fp4.h); the whole matrix is one block layout
                                 // (rows are not addressable at nb1): qml_tensor_matvec and qml_tensor_dequant_bf16 of all rows
};

//------------------------------------------------------------
//Type : GGUF block formats read by the int8 decode kernels only (qml_tensor_decode_block; not converted to bf16)
//------------------------------------------------------------
enum
{
    QML_TENSOR_T_IQ2_XXS = 16,   // 256 values in 66 bytes: d f16, per 32 values four 8-bit grid indices (8 magnitudes each), signs and a 4-bit scale
    QML_TENSOR_T_IQ3_XXS = 18,   // 256 values in 98 bytes: d f16, 8-bit grid indices (4 magnitudes each), per 32 values signs and a 4-bit scale
    QML_TENSOR_T_IQ3_S = 21,     // 256 values in 110 bytes: d f16, 9-bit grid indices (4 magnitudes each), a sign bit per value, a 4-bit scale per 32 values
    QML_TENSOR_T_IQ4_XS = 23,    // 256 values in 136 bytes: d f16, 6-bit scales per 32 values, 4-bit indices into 16 non-uniform levels
    QML_TENSOR_T_IQ4_NL = 20     // 32 values in 18 bytes: d f16, 4-bit indices into IQ4_XS's 16 levels (Q4_0's
                                 // layout); qml_tensor_embed_rows only (unsloth Qwen4 UD-Q4_K_XL token_embd)
};

//------------------------------------------------------------
//Func : qml_tensor_decode_block
//  in: type — QML_TENSOR_T_*; bytes, values (out, may be NULL) — block size in bytes and values
// out: 1 when the int8 decode kernels read the type (the quantized GGUF types and the decode copies), 0 otherwise
//------------------------------------------------------------
QML_API int qml_tensor_decode_block(int type, uint32_t * bytes, uint32_t * values);

//------------------------------------------------------------
//Func : qml_tensor_repack_type
//  in: type — QML_TENSOR_T_* of a weight; K — values per row; nb1 (out, may be NULL) — bytes of a copy row
// out: the decode copy's type, -1 when the type has none (or K does not fit it)
//------------------------------------------------------------
int qml_tensor_repack_type(int type, uint32_t K, uint64_t * nb1);

//------------------------------------------------------------
//Func : qml_tensor_repack
//rows of a weight to its decode copy (qml_tensor_repack_type), lossless: the copy decodes to the same groups
//  in: type; src, nb1 — rows nb1 bytes apart; rows; K; dst — rows of qml_tensor_repack_type's nb1 bytes, back to back; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (no copy type), QML_TENSOR_E_CUDA
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_repack(int type, const void * src, uint64_t nb1, uint64_t rows, uint32_t K, void * dst, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_dequant_block
//  in: type — QML_TENSOR_T_*; bytes, values (out, may be NULL) — block size in bytes and values
// out: 1 when the type is converted, 0 otherwise
//------------------------------------------------------------
QML_API int qml_tensor_dequant_block(int type, uint32_t * bytes, uint32_t * values);

//------------------------------------------------------------
//Func : qml_tensor_dequant_experts_block
//  in: type — QML_TENSOR_T_*; bytes, values (out, may be NULL)
// out: 1 when qml_tensor_dequant_bf16_experts / _at take the type: qml_tensor_dequant_block's types and IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS
//------------------------------------------------------------
QML_API int qml_tensor_dequant_experts_block(int type, uint32_t * bytes, uint32_t * values);

//------------------------------------------------------------
//Func : qml_tensor_dequant_bf16
//n_rows rows of k values in a block format to bf16 [n_rows][k] (fp32 in the reference order, then nearest-even bf16)
//  in: type; src, nb1 — rows nb1 bytes apart; n_rows; k (whole blocks); dst; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_dequant_bf16(int type, const void * src, size_t nb1, uint64_t n_rows, uint32_t k, void * dst, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_quant_weight
//n_rows rows of k F32 / F16 / BF16 values to QML_TENSOR_T_Q8_0R rows with the values of GGUF Q8_0 (the converter's: d =
//max |x| / 127 as f16, codes round(x / d) of the fp32 d): the rows a weight image made with QML_IMAGE_DTYPE=q8_0 would hold,
//in the decode copy's order; rows of Q8_0 blocks (such an image's) moved into that order as they are
//  in: type; src, nb1 — rows nb1 bytes apart; n_rows; k (multiple of 32); out_type — QML_TENSOR_T_Q8_0R; dst, dst_nb1 — rows
//      dst_nb1 bytes apart (16-byte aligned, at least k / 32 x 34); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (a type or shape it does not take, nothing launched), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_quant_weight(int type, const void * src, size_t nb1, uint64_t n_rows, uint32_t k, int out_type, void * dst,
                                            size_t dst_nb1, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_dequant_bf16_experts
//chosen experts of an expert tensor to bf16, in a given order: output matrix s = expert order[s] (rows_per rows each)
//  in: type; src, nb1 — expert rows (expert e's first row at row e * rows_per); rows_per; k; order — device [n_order];
//      n_order; dst — bf16 [n_order][rows_per][k]; st; slot, pool — the expert cache of --expert-host
//      (qml_tensor_moe_dec_t.cache_slot and one of its pools): an expert slot[e] >= 0 is read from
//      pool + slot[e] * pool_nb2 (0: rows_per nb1); NULL: none; stage — the other experts' rows on the device at their place
//      in order ([n_order][rows_per][nb1], qml_tensor_moe_ffn copies them there), or NULL: read from src
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dequant_bf16_experts(int type, const void * src, size_t nb1, uint32_t rows_per, uint32_t k, const int32_t * order,
                                            uint32_t n_order, void * dst, cudaStream_t st, const int32_t * slot = nullptr,
                                            const void * pool = nullptr, uint64_t pool_nb2 = 0, const void * stage = nullptr);

//------------------------------------------------------------
//Func : qml_tensor_dequant_bf16_experts_at
//as qml_tensor_dequant_bf16_experts, each expert's rows written at rows dst_row0 .. of a block of dst_rows_per rows (two
//weights of an expert side by side: gate rows 0 .. F, up rows F .. 2F)
//  in: as above; dst_rows_per; dst_row0
// out: status
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_dequant_bf16_experts_at(int type, const void * src, size_t nb1, uint32_t rows_per, uint32_t k, const int32_t * order,
                                               uint32_t n_order, void * dst, uint32_t dst_rows_per, uint32_t dst_row0, cudaStream_t st,
                                               const int32_t * slot = nullptr, const void * pool = nullptr, uint64_t pool_nb2 = 0,
                                               const void * stage = nullptr);

//------------------------------------------------------------
//Type : qml_tensor_dense_call_t — one weight matmul of a pass (ggml mul_mat with a model weight): out[t][:] = W in[t]
//------------------------------------------------------------
typedef struct
{
    int           w_type;     // QML_TENSOR_T_* of the weight
    const void *  w;         // n rows of k values, rows w_nb1 bytes apart
    size_t        w_nb1;
    uint32_t      n, k;      // k a multiple of 8
    const void *  in;        // n_tokens rows of k values of in_type, in_nb1 bytes apart
    size_t        in_nb1;
    uint32_t      n_tokens;
    float *       out;       // n_tokens rows of n values, out_nb1 bytes apart
    size_t        out_nb1;
    int           in_type;     // QML_TENSOR_T_F32 (0): the rows converted to bf16 per call; QML_TENSOR_T_BF16: the rows are the
                             //   GEMM's operand as they are (in_nb1 at least k * 2, a multiple of 16)
    uint32_t      op;        // QML_TENSOR_MV_STORE (0): out = W in; QML_TENSOR_MV_ADD: out += W in (the GEMM adds: no add kernel after it)
    int           out_type;  // QML_TENSOR_T_F32 (0): fp32 results; QML_TENSOR_T_BF16: each fp32 sum rounded to bf16 by the GEMM, out holds
                             //   rows of n bf16 values (out_nb1 at least n * 2, a multiple of 2; QML_TENSOR_MV_STORE only)
    uint32_t      fixed_order; // 1: a device kind's dense kernel sums each output in one order for any n_tokens and any place of the row
                             //   (batch_invariant 1); 0: in any order. The tensor library's GEMM does not read it
} qml_tensor_dense_call_t;

typedef struct qml_tensor_dense qml_tensor_dense_t;

//------------------------------------------------------------
//Func : qml_tensor_dense_create
//weight matmuls of prefill passes: the weight converted to bf16 per call, the rows to bf16, one fixed-algorithm GEMM per
//weight shape and pass rows range (powers of two from 256 up to max_tokens: a row's result depends only on that row and
//the range of the pass's size)
//  in: max_tokens — largest pass; out (out)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_dense_create(uint32_t max_tokens, qml_tensor_dense_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_dense_matmul
//  in: d; c; st
// out: status (QML_TENSOR_E_ARG: type not converted, sizes refused, no algorithm for the shape; QML_TENSOR_E_SPACE: a
//      plan or buffer did not fit in GPU memory, the CUDA error cleared, nothing written)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_dense_matmul(qml_tensor_dense_t * d, const qml_tensor_dense_call_t * c, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_dense_by_rows
//from here the object's plans take the algorithm cuBLASLt picks for each call's number of rows (qml_tensor_gemm_plan_by_rows):
//a row's result then depends on the call's rows (no batch invariance)
//  in: d
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_dense_by_rows(qml_tensor_dense_t * d);

//------------------------------------------------------------
//Func : qml_tensor_dense_one_plan
//from here every call of a weight shape runs on one plan, the one of max_tokens rows (no plan per rows range): a row's result
//depends on that row alone
//  in: d
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_dense_one_plan(qml_tensor_dense_t * d);

//------------------------------------------------------------
//Func : qml_tensor_dense_destroy
//  in: d — or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_dense_destroy(qml_tensor_dense_t * d);

//------------------------------------------------------------
//Type : qml_tensor_moe_call_t — one expert matmul of a pass (ggml mul_mat_id): out[:, j, t] = W[ids[t][j]] in[:, j % in_slots, t]
//------------------------------------------------------------
typedef struct
{
    int             w_type;                 // QML_TENSOR_T_* of the expert weights
    const void *    w;                     // n_expert matrices of n rows x k values, rows w_nb1 bytes apart, matrices w_nb2
    size_t          w_nb1, w_nb2;
    uint32_t        n, k, n_expert;
    const float *   in;                    // input rows of k values: slot j at in_nb1, token t at in_nb2 (bytes)
    size_t          in_nb1, in_nb2;
    uint32_t        in_slots;              // 1: every slot reads the token's one row
    const int32_t * ids;                   // device: expert of slot j of token t at ids + t * ids_nb1 bytes + j
    size_t          ids_nb1;
    uint32_t        k_used, n_tokens;
    float *         out;                   // output rows of n values: slot j at out_nb1, token t at out_nb2 (bytes)
    size_t          out_nb1, out_nb2;
    // weighted sum instead of the slot rows (wsum not NULL): sum[t][:] = sum over j = 0 .. k_used - 1 in that order of
    // wsum[t][j] * (W[ids[t][j]] in) (fp32, as ggml's mul then adds); out is not written
    const float *   wsum;                  // weight of slot j of token t at wsum + j * wsum_nb1 + t * wsum_nb2 bytes (wsum_nb1 = 4;
                                           // copied before anything is written, so sum may share its memory)
    size_t          wsum_nb1, wsum_nb2;
    float *         sum;                   // n values per token, sum_nb1 bytes apart
    size_t          sum_nb1;
} qml_tensor_moe_call_t;

typedef struct qml_tensor_moe qml_tensor_moe_t;

//------------------------------------------------------------
//Type : qml_tensor_moe_products_t — the expert products of qml_tensor_moe_mma_ffn on a device kind's own kernels
//       (qml_tensor_moe_ffn_t.products): act[r][i] = silu(gate_e x) * up_e x, bf16, x the row xb[tok[r]] of gathered row r, e its
//       chunk's expert; then y[r][i] = down_e act[r], fp32. BF16 weights
//------------------------------------------------------------
typedef struct
{
    const void *  gate, * up, * down;                // as qml_tensor_moe_ffn_t
    size_t        gate_nb1, down_nb1;                // row strides (bytes; up's as gate's)
    uint32_t      hidden, width, n_expert;
    uint32_t      np, rows_cap;                      // rows of a chunk (8 or 16); rows act and y hold
    const void *  chunks;                            // {int expert, first row, rows, 0} each, written by the kernel launched before
    int *         meta;                              // [0] chunks in use; [2] and [3] 0 at the start: the two products' own counters
    const void *  xb;                                // [tokens][hidden] bf16
    const int *   tok;                               // [rows_cap]
    void *        act;                               // [rows_cap][width] bf16
    float *       y;                                 // [rows_cap][hidden]
} qml_tensor_moe_products_t;

//------------------------------------------------------------
//Type : qml_tensor_moe_ffn_t — a whole expert block of a pass (moe_ffn with SwiGLU): sum[t] = sum over slots j in order of
//       w[t][j] * down_e(silu(gate_e x_t) * up_e x_t), e = ids[t][j]
//------------------------------------------------------------
typedef struct
{
    int             gate_type, up_type, down_type;   // QML_TENSOR_T_* of the expert weights
    const void *    gate, * up, * down;              // n_expert matrices each, contiguous: gate / up width x hidden, down hidden x width
    size_t          gate_nb1, up_nb1, down_nb1;      // row strides (bytes)
    uint32_t        hidden, width, n_expert;         // hidden and width multiples of 32
    const float *   in;                              // one row of hidden values per token, in_nb2 bytes apart
    size_t          in_nb2;
    const int32_t * ids;                             // device: expert of slot j of token t at ids + t * ids_nb1 bytes + j
    size_t          ids_nb1;
    uint32_t        k_used, n_tokens;
    const float *   wsum;                            // slot weights as qml_tensor_moe_call_t (wsum_nb1 = 4; copied first)
    size_t          wsum_nb1, wsum_nb2;
    float *         sum;                             // hidden values per token, sum_nb1 bytes apart
    size_t          sum_nb1;
    // gpt-oss (qml_tensor_moe_ffn only; NULL / 0 elsewhere): expert biases added to the gate / up / down sums, and its activation
    const float *   gate_b, * up_b;                  // [n_expert][width], or NULL
    const float *   down_b;                          // [n_expert][hidden], or NULL
    uint32_t        act;                             // 0 SwiGLU; 1 gpt-oss: g = min(g, limit), u = clamp(u, +-limit),
    float           act_alpha, act_limit;            //   g / (1 + exp(-alpha g)) * (u + 1); 2 GELU (tanh form, ggml_gelu) of g times u
                                                     //   (Gemma 4); 3 SiTU-GLU (Raon-1 mini, act_beta / act_value_beta); 4 ReLU^2 of u
                                                     //   without a gate (Amazon Ergo, qml_tensor_moe_ffn only)
    int             c_type;                           // qml_tensor_moe_ffn only: QML_TENSOR_T_F32 (0): the GEMM results between its
                                                     //   kernels fp32; QML_TENSOR_T_BF16: bf16 where the block has that form (BF16
                                                     //   weights read in place, SwiGLU, no biases): other bits than fp32
    float           act_beta, act_value_beta;        // act 3: act_beta tanh(g / act_beta) sigmoid(g) times act_value_beta tanh(u / act_value_beta)
    // qml_tensor_moe_mma_ffn only, mix_x set (a gated multi-stream residual's FFN site): sum is not written; with s the token's
    // sum, each value o = (mix_h + s + mix_add) - mix_a (adds rounded in that order) goes into each stream j: mix_x[t][j] +=
    // mix_coef[t][j] o (as qml_tensor_mhc_mix with add_a = s, add_b = mix_add); mix_wait (or NULL) is waited for first
    float *         mix_x;                           // [n_tokens][mix_n][hidden]
    uint32_t        mix_n;
    const float *   mix_coef;                        // [n_tokens][2 mix_n + mix_n mix_n]
    const float *   mix_h;                           // [n_tokens] rows mix_h_rs values apart
    uint64_t        mix_h_rs;
    const float *   mix_a;                           // [n_tokens][hidden]
    const float *   mix_add;                         // [n_tokens][hidden] or NULL
    cudaEvent_t     mix_wait;
    // in's type: QML_TENSOR_T_F32 (0), or QML_TENSOR_T_BF16: in holds bf16 rows of hidden values, in_nb2 = hidden * 2, 16-byte
    // aligned (taken by the H200 device block's flow of bf16 GEMM results, c_type QML_TENSOR_T_BF16, and by qml_tensor_moe_ffn;
    // the other blocks refuse it or are not given it)
    int             in_type;
    // the expert cache of --expert-host (cache_slot NULL = none; qml_tensor_moe_dec_t.cache_slot and its
    // pools): qml_tensor_moe_ffn's expanded path reads an expert the cache holds from its pool instead of gate / up / down
    const int32_t * cache_slot;
    const void *    cache_gate, * cache_up, * cache_down;
    uint64_t        cache_gate_nb2, cache_up_nb2, cache_down_nb2;   // as qml_tensor_moe_dec_t's (0: the expert's own rows)
    // exclusive tiers (0 = none): as qml_tensor_moe_dec_t.cache_ram, gate / up / down are the RAM slots'
    // pools and an expert the cache lacks is read from RAM slot -cache_slot[e] - 2
    uint32_t        cache_ram;
    // Amazon Ergo (qml_tensor_moe_ffn's expanded path only): act 4 = ReLU^2 of the up rows, no gate rows
    // read (gate may be up); exp_out_norm [n_expert][hidden] or NULL: each slot's down output RMS-normed by its expert's own
    // weight (eps norm_eps) before the weighted sum (as qml_tensor_moe_dec_t); chunk_experts > 0: the used experts expanded
    // and multiplied chunk_experts at a time (the converted weights and the stage hold that many: Ergo's 256 bf16 experts are
    // 16 GiB a matrix kind), 0: all at once
    const float *   exp_out_norm;
    float           norm_eps;
    uint32_t        chunk_experts;
    // the expert cache's copies over two PCIe links (0 = none, as qml_runner_model_t.expert_peer): GPU
    // peer_gpu - 1 copies every second uncached expert from host memory over its own PCIe into a small buffer of its own and
    // on over NVLink into this GPU's stage (its own stream, buffer and events, kept by the qml_tensor_moe_t)
    uint32_t        peer_gpu;
    // NVFP4 experts (NULL = none): [3][n_expert] global scales of the gate, up and down matrices (the
    // checkpoint's weight_scale_2): the gate and up sums of an expert times its own before the activation; the down part is
    // applied by the caller through the routing weights (qml_tensor_route_t.exp_scale)
    const float *   exp_gscale;
    // qml_tensor_moe_mma_ffn only: the device kind's kernels for its two products (qml_device_ops_t.moe_products; NULL: the
    // tensor library's). They take passes of few rows an expert with BF16 experts and give the same bits
    qml_tensor_status_t (*products)(const qml_tensor_moe_products_t * p, cudaStream_t st);
} qml_tensor_moe_ffn_t;

typedef struct qml_tensor_moe_small qml_tensor_moe_small_t;

//------------------------------------------------------------
//Type : qml_tensor_moe_f16_t — the expert block of a decode step with F16 / BF16 / MXFP8 expert weights (qml_tensor_moe_f16),
//       after the router (qml_tensor_route): h[s] += sum over slots j in order of w[s][j] * down_e(act(gate_e x[s], up_e x[s]))
//------------------------------------------------------------
typedef struct
{
    uint32_t        E, F, top_k, S;                   // hidden (multiple of 8; MXFP8 32), expert width (multiple of 32), slots, tokens
    int             w_type;                           // QML_TENSOR_T_F16, QML_TENSOR_T_BF16 or QML_TENSOR_T_MXFP8 (gate, up and down)
    const void *    gate; uint64_t gate_nb1, gate_nb2;   // expert e row r at gate + e nb2 + r nb1 (16-byte aligned rows)
    const void *    up;   uint64_t up_nb1, up_nb2;
    const void *    down; uint64_t down_nb1, down_nb2;
    const float *   x;    uint64_t x_rs;              // [S][E] normed rows
    const int32_t * ids;                              // [S][top_k] selected experts (device)
    const float *   weights;                          // [S][top_k]
    float *         act;                              // workspace [S][top_k][F]
    float *         h;    uint64_t h_rs;              // [S][E] residual rows: h += the block
    float           act_beta, act_value_beta;         // 0: SwiGLU (silu(g) u); act_beta > 0: SiTU-GLU (Raon-1 mini), act_beta tanh(g /
                                                      //   act_beta) sigmoid(g) times act_value_beta tanh(u / act_value_beta)
} qml_tensor_moe_f16_t;

//------------------------------------------------------------
//Func : qml_tensor_moe_f16
//only the selected experts' rows read, a warp per row, fp32 sums in an order set by the shapes (a token's bits do not depend
//on the other tokens); nothing allocated (CUDA graph capture) (tensor/qml_tensor_moe_f16.cu)
//  in: p; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (type, sizes or alignment refused), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_f16(const qml_tensor_moe_f16_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_moe_small_create
//the whole expert block of short passes, weight-major (qml_tensor_moe_small.cu): blocks over the used experts' weight tiles,
//each decoded once from its GGUF blocks and multiplied with all of the expert's rows; no read-back to the host
//  in: out (out)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_small_create(qml_tensor_moe_small_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_moe_small_destroy
//  in: m (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_moe_small_destroy(qml_tensor_moe_small_t * m);

//------------------------------------------------------------
//Func : qml_tensor_moe_small_supported
//  in: gate_type, up_type, down_type — QML_TENSOR_T_* of the expert weights
// out: 1 when qml_tensor_moe_small_ffn takes them (gate and up of one type; F16, BF16, Q4_0, Q8_0, Q3_K .. Q6_K)
//------------------------------------------------------------
QML_API int qml_tensor_moe_small_supported(int gate_type, int up_type, int down_type);

//------------------------------------------------------------
//Func : qml_tensor_moe_small_ffn
//sum[t] = sum over slots j in order of w[t][j] * down_e(silu(gate_e x_t) * up_e x_t), e = ids[t][j] (as qml_tensor_moe_ffn);
//queued on st without waiting
//  in: m; f — the block (hidden and width multiples of 64, at most 1024 experts); st
// out: status (QML_TENSOR_E_ARG: types or sizes refused; QML_TENSOR_E_SPACE: its buffers could not grow, the CUDA error
//      cleared, nothing written)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_small_ffn(qml_tensor_moe_small_t * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st);

typedef struct qml_tensor_moe_mma qml_tensor_moe_mma_t;

//------------------------------------------------------------
//Func : qml_tensor_moe_mma_create / qml_tensor_moe_mma_destroy / qml_tensor_moe_mma_supported / qml_tensor_moe_mma_ffn
//the expert block of short passes with BF16 expert weights on mma.sync tensor cores (qml_tensor_moe_mma.cu): entries sorted by
//expert into chunks, weight tiles x the chunk's rows; ffn as qml_tensor_moe_small_ffn (SwiGLU, no expert biases)
//  in: out (out) / m / types, hidden, width (multiples of 64) / m, f, st
// out: status / none / 1 when taken / status (QML_TENSOR_E_ARG: types or sizes refused)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_mma_create(qml_tensor_moe_mma_t ** out);
QML_API void qml_tensor_moe_mma_destroy(qml_tensor_moe_mma_t * m);
QML_API int qml_tensor_moe_mma_supported(int gate_type, int up_type, int down_type, uint32_t hidden, uint32_t width);
QML_API qml_tensor_status_t qml_tensor_moe_mma_ffn(qml_tensor_moe_mma_t * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_moe_create
//expert matmuls of prefill passes: each expert's rows gathered in token order, the expert weights converted to bf16, one
//fixed-algorithm batched GEMM over the experts (a row's result depends only on that row), the rows put back
//  in: max_tokens — largest pass; out (out)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_create(uint32_t max_tokens, qml_tensor_moe_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_moe_matmul
//one call (the expert ids are read back to the host: the call waits for the stream's earlier work)
//  in: m; c; st
// out: status (QML_TENSOR_E_ARG: weight type not converted, sizes refused; QML_TENSOR_E_SPACE: its buffers could not grow,
//      the CUDA error cleared, nothing written)
//------------------------------------------------------------
qml_tensor_status_t qml_tensor_moe_matmul(qml_tensor_moe_t * m, const qml_tensor_moe_call_t * c, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_moe_ffn
//the whole expert block in one call: the rows gathered once, gate | up of the used experts in one GEMM per bucket,
//silu(gate) * up in the same rows, down, the weighted sum (a token's result depends only on that token)
//  in: m; f; st
// out: status (QML_TENSOR_E_SPACE: its buffers could not grow, the CUDA error cleared, nothing written to sum)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_ffn(qml_tensor_moe_t * m, const qml_tensor_moe_ffn_t * f, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_moe_reserve
//qml_tensor_moe_ffn's large buffers grown now for passes of up to tokens rows (later calls of no more rows do not grow
//them: with --expert-host's cache beside them the memory is not there later)
//  in: m; tokens; hidden, width; n_expert, k_used; stage_bytes — the expert cache's stage (the largest matrix kind's
//      experts, 0: none)
// out: QML_TENSOR_OK, QML_TENSOR_E_SPACE (the CUDA error cleared)
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_reserve(qml_tensor_moe_t * m, uint32_t tokens, uint32_t hidden, uint32_t width, uint32_t n_expert,
                                               uint32_t k_used, size_t stage_bytes);

//------------------------------------------------------------
//Func : qml_tensor_moe_destroy
//  in: m — or NULL
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_moe_destroy(qml_tensor_moe_t * m);

//------------------------------------------------------------
// decode steps: weight times a few rows on the GGUF blocks as loaded
//------------------------------------------------------------

#define QML_TENSOR_MV_MAX_S 64

//------------------------------------------------------------
//Type : qml_tensor_rope_kv_t — head norms, RoPE and the f16 writes of one attention layer's Q | K | V rows
//------------------------------------------------------------
typedef struct
{
    const float *   c;                // [T][(hq + 2 hkv) d] fp32: Q | K | V of each token
    uint32_t        T;                // tokens
    uint32_t        hq, hkv, d, n_rot;    // d 64, 128, 256 or 512; n_rot even, <= d; hkv 0: Q only (c rows are
                                          //   hq d long, nothing goes to the pool: a layer reading an earlier layer's KV)
    int             neox;             // 1: pairs (k, k + n_rot / 2); 0: (2 k, 2 k + 1)
    float           theta_scale;      // freq_base ^ (-2 / n_rot)
    float           freq_scale, eps;
    const float *   q_norm, * k_norm; // [d] head RMS norm weights, or NULL
    const float *   freq_factors;     // [n_rot / 2] or NULL
    const int32_t * tok;              // device [T][3]: slot, KV row, RoPE position (checked by the caller)
    void *          qh;               // f16 [T][hq][d]: the attention input
    void *          pool;             // KV pool: K of row p of slot s at pool + s span + p bpt + k_off (bytes), V at + v_off
    uint64_t        span, bpt, k_off, v_off;
    float           mscale;           // YaRN magnitude: cos and sin times this (ggml's attn_factor; 0 or 1 = none)
    uint32_t        ring;             // KV row = the table's row mod ring (sliding-window ring), 0 = the row
    void *          v_pool;           // V rows at v_pool + s span + row bpt + v_off, or NULL: in pool
    const uint32_t * blk;             // identity blocks as qml_attention_t (not with ring): KV row r of slot s at (blk[s blk_per_slot +
    uint32_t        blk_per_slot;     //   r / 256] + r mod 256) bpt; NULL: slot spans
    uint32_t        q_gate;           // 1: each token's Q part is [hq][2][d] (query, output gate; Qwen3.5): c rows are (2 hq + 2 hkv) d
    void *          gate;             //   long, and the gate goes as f16 to gate [T][hq][d] (qml_attention_t.gate)
    const int32_t * pos_hw;           // device [T][2]: h and w positions of interleaved M-RoPE (image rows; the RoPE position is t),
                                      //   or NULL: every pair at the RoPE position
    int32_t         sections[4];      // with pos_hw: the sections of t, h, w (pairs past them take t, as HF)
    uint32_t        v_norm;           // 1: each V head row RMS-normed without a weight (Gemma 4)
    uint32_t        v_is_k;           // 1: no V part (a layer without a V projection): c rows are (hq + hkv) d and V is the K
                                      //   row before its norm and RoPE (not with q_gate)
    uint32_t        mrope;            // with pos_hw: 0 interleaved sections (Qwen3-VL), 1 sections in blocks (Qwen2-VL: pairs below
                                      //   s0 take t, then s1 pairs h, then s2 pairs w, the rest t)
    const float *   q_norm_hw, * k_norm_hw;   // [d / 2] or NULL: with one, the head's two halves are RMS-normed apart, the first with
                                              //   q_norm / k_norm ([d / 2]), the second with this (RoPE THW, SenseNova U1)
    float           theta_scale_hw;   // RoPE THW with pos_hw: the dims past n_rot are two quarters turned by h, then by w (NEOX pairs
                                      //   in each quarter, angle position * theta_scale_hw ^ k), the first n_rot dims by the RoPE
                                      //   position (sections unused); 0: none
    uint32_t        kv_dtype;         // qml_dtype_t of the pool's K and V rows. QML_DTYPE_I8: a row's K part is hkv heads of d uint8
                                      //   codes at k_off; its V part at v_off (= k_off + hkv d) is hkv heads of d codes, then a
                                      //   128-byte block: the K scales (one f16 per KV head, 16 bytes; hkv <= 8), the V scales (16
                                      //   bytes), the rest unused. With d a multiple of 128 and k_off a multiple of 128, every
                                      //   head's codes are one 128-byte line of the row (what the decode attention fetches). Per
                                      //   (row, head): scale = absmax / 127 as f16 (absmax over the head's values as f16), code =
                                      //   round(value / scale) + 128 in 1 .. 255, value read = (code - 128) scale (the values of
                                      //   QKVF's INT8_ABSMAX codec). Not with ring or v_pool. Any other value: f16 rows
} qml_tensor_rope_kv_t;

//------------------------------------------------------------
//Type : qml_tensor_mla_post_t — latent attention's step between its projections and the attention (deepseek2 MLA)
//------------------------------------------------------------
typedef struct
{
    const float *   q;                // Q rows: head h's rope part of token t at q + t q_rs + h q_hs + q_pe (n_rot values)
    uint64_t        q_rs, q_hs;
    uint32_t        q_pe;
    const float *   qa;               // [T][hq][lat] the absorbed Q (each head's nope part through its k_b), row stride qa_rs floats
    uint64_t        qa_rs;
    const float *   kv;               // [T] rows of latent (lat) | rope part (n_rot) at kv + t kv_rs
    uint64_t        kv_rs;
    uint32_t        T, hq, lat, n_rot;    // lat a multiple of 8, n_rot even, at most 256
    const float *   kv_norm;          // [lat] RMS norm weight of the latent
    float           eps;
    int             neox;             // 1: pairs (k, k + n_rot / 2); 0: (2 k, 2 k + 1)
    float           theta_scale, freq_scale;   // freq_base ^ (-2 / n_rot), frequency scale
    const float *   freq_factors;     // [n_rot / 2] or NULL
    float           mscale;           // cos and sin times this (0 or 1 = none)
    const int32_t * tok;              // device [T][3]: slot, KV row, RoPE position (checked by the caller)
    void *          qh;               // f16 [T][hq][lat + n_rot]: absorbed Q | rotated rope part (the attention input)
    void *          pool;             // KV pool: the K row of (slot s, row r) at pool + s span + r bpt + k_off: normed latent | rotated
    uint64_t        span, bpt, k_off; //   rope part, f16
    const uint32_t * blk;             // identity blocks as qml_attention_t: KV row r of slot s at (blk[s blk_per_slot + r / 256] + r mod
    uint32_t        blk_per_slot;     //   256) bpt; NULL: slot spans
} qml_tensor_mla_post_t;

//------------------------------------------------------------
//Func : qml_tensor_mla_post
//per token: RMS norm of the latent (kv_norm), RoPE of K's rope part (one KV head) and of each head's Q rope part (ggml_rope_ext
//without the YaRN ramp, as qml_tensor_rope_kv), the K row latent | rope part as f16 to the pool, each head's absorbed Q | rope part
//as f16 to qh
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_mla_post(const qml_tensor_mla_post_t * p, cudaStream_t st);

//------------------------------------------------------------
//Var : QML_TENSOR_MLA_EXPAND_* — kinds of qml_tensor_mla_expand: latent attention computed with each head's K and V (long
//prefill passes on cuDNN) instead of the latent itself
//------------------------------------------------------------
#define QML_TENSOR_MLA_EXPAND_KV     0   // K = nope part (a) | rope part of the row, V = (b) | zeros: f16 [n][hq][D] each
#define QML_TENSOR_MLA_EXPAND_Q      1   // Q = nope part (a) | rotated rope part of the qh row | zeros: f16 [n][hq][D]

//------------------------------------------------------------
//Type : qml_tensor_mla_expand_t — one qml_tensor_mla_expand call
//------------------------------------------------------------
typedef struct
{
    int           kind;               // QML_TENSOR_MLA_EXPAND_*
    uint32_t      n, hq;              // rows, heads
    uint32_t      lat, nope, n_rot, dv, D;   // latent, Q / K nope part, rope part, V width; D the padded head width of the
                                      //   outputs (nope + n_rot <= D, dv <= D)
    const void *  rows;               // f16 rows rows_rs bytes apart: KV the pool's K rows (latent | rope part), Q the
    uint64_t      rows_rs;            //   attention input of qml_tensor_mla_post ([hq][lat + n_rot] per row: rope part at lat)
    const float * a;                  // KV: K nope part, Q: Q rows; head h of row i at a + i a_rs + h a_hs (nope values)
    uint64_t      a_rs, a_hs;
    const float * b;                  // KV: V, head h of row i at b + i b_rs + h b_hs (dv values)
    uint64_t      b_rs, b_hs;
    void *        out;                // KV: K; Q: Q (f16 [n][hq][D])
    void *        out2;               // KV: V (f16 [n][hq][D])
} qml_tensor_mla_expand_t;

//------------------------------------------------------------
//Func : qml_tensor_mla_expand
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_mla_expand(const qml_tensor_mla_expand_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_head_mv_t — each head's own weight times that head's part of S input rows (MLA k_b / v_b)
//------------------------------------------------------------
typedef struct
{
    int           w_type;             // QML_TENSOR_T_F32, F16, BF16 or Q8_0
    const void *  w;                  // row r of head h at w + h nb2 + r nb1: [H][n_out][K]
    uint64_t      nb1, nb2;
    uint32_t      H, n_out, K;        // heads, rows per head, values per row (a multiple of 32, at most 512)
    uint32_t      S;                  // input rows, at least 1
    const float * x;                  // head h of row s at x + s x_rs + h x_hs (K floats)
    uint64_t      x_rs, x_hs;
    float *       out;                // out[s][h][r] at out + s out_rs + h out_hs + r
    uint64_t      out_rs, out_hs;
} qml_tensor_head_mv_t;

//------------------------------------------------------------
//Func : qml_tensor_head_mv
//out[s][h] = W[h] x[s][h] in fp32 (weight values decoded as stored, no int8 inputs); a warp per weight row walks the S rows
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_head_mv(const qml_tensor_head_mv_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_rope_kv
//per (token, head): RMS norm (Q, K with their weights), RoPE (Q, K), f16 to the attention input (Q) or to the KV pool rows
//of the token's slot and row (K, V; kv_dtype QML_DTYPE_I8: each head's f16 values as codes and a scale)
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_rope_kv(const qml_tensor_rope_kv_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_mv_op_t — what qml_tensor_matvec does with W x
//------------------------------------------------------------
typedef enum
{
    QML_TENSOR_MV_STORE = 0,     // out = W x (+ bias)
    QML_TENSOR_MV_ADD = 1,       // out += W x (+ bias): the residual
    QML_TENSOR_MV_SWIGLU = 2,    // out = silu(W x) * (W2 x): gate and up weights of one FFN
    QML_TENSOR_MV_GEGLU = 3,     // out = gelu(W x) * (W2 x), GELU as QML_TENSOR_EW_F_GELU (tanh form): gate and up of one FFN
    QML_TENSOR_MV_SITUGLU = 4,   // out = situ(W x) * soft_cap(W2 x) (Raon-1 mini SiTU-GLU, act_beta / act_value_beta): gate and up of one FFN
    QML_TENSOR_MV_RELU2 = 5      // out = (W x) * max(W x, 0) (+ bias first; Amazon Ergo's ReLU^2, the same bits as a store and the
                                 // element-wise MUL with QML_TENSOR_EW_F_RELU): one fp32 input row of F16 / BF16 weights where the
                                 // one-row kernel runs (compute capability 10, K 4,096 / 8,192), else refused (QML_TENSOR_E_ARG)
} qml_tensor_mv_op_t;

//------------------------------------------------------------
//Type : qml_tensor_mv_t — one weight times S input rows
//------------------------------------------------------------
typedef struct
{
    int           w_type;             // QML_TENSOR_T_* of W (and W2)
    const void *  w;                  // [n_out] rows of K values, row r at w + r * nb1
    const void *  w2;                 // QML_TENSOR_MV_SWIGLU / GEGLU (gated): the up weight (same shape and type), NULL otherwise
    uint64_t      nb1;
    uint32_t      n_out, K;           // K a multiple of 32 and of the type's block values
    uint32_t      S;                  // input rows, 1 .. QML_TENSOR_MV_MAX_S
    const float * x;  uint64_t x_rs;  // [S][K] fp32, row stride x_rs floats (multiple of 4, x 16-byte aligned)
    const float * bias;               // [n_out] fp32 or NULL (not with the gated ops SWIGLU / GEGLU)
    float *       out; uint64_t out_rs;   // [S][n_out] fp32, row stride out_rs floats
    uint32_t      op;                 // qml_tensor_mv_op_t
    const float * norm_w;             // RMS norm of the input rows first (weight [K]), or NULL: W (x * rsqrt(mean(x^2) + eps) * g)
    float         norm_eps;
    // int8 inputs instead of x (quantized types; no norm_w): qml_tensor_quant_rows output, rows of K codes, K / 32 scales and sums
    const int8_t * xq;                // [S][K], 16-byte aligned
    const float *  xd, * xs;          // [S][K / 32]: group scale, scale times the sum of the group's codes
    // int8 tensor cores (int8 inputs, op STORE or ADD, compute capability 8.0 and up); BF16 weights
    // with fp32 inputs: bf16 tensor cores, inputs rounded to bf16 (1 keeps batch invariance)
    uint32_t       mma_min_s;         // from this many input rows (0: never, dp4a / fp32); BF16 callers pass 0 or 1 (off / on)
    uint32_t       mma_order;         // int8 tensor cores only: 0 the dp4a path's sum order (the same bits); 1 the tensor-core path's own
    int            out_type;             // out's values: QML_TENSOR_T_F32 (0), or QML_TENSOR_T_BF16 (each fp32 result rounded to bf16; out_rs
                                      // in bf16 values; BF16 weights on tensor cores (mma_min_s reached), op STORE / SWIGLU / GEGLU, not matvec3)
    float          act_beta;          // QML_TENSOR_MV_SITUGLU: situ(g) = act_beta tanh(g / act_beta) sigmoid(g)
    float          act_value_beta;    //   soft_cap(u) = act_value_beta tanh(u / act_value_beta)
    uint32_t       any_order;         // 1 (as qml_attention_t.any_order, batch_invariant 0): BF16 tensor-core rows may sum K in another
                                      //   order where that is faster (a storing call of up to 8 input rows split over a cluster);
                                      //   0: the order set by the weight's shape
} qml_tensor_mv_t;

//------------------------------------------------------------
//Type : qml_tensor_quant_t — fp32 rows to int8 codes per 32-value group (as ggml's q8_1)
//------------------------------------------------------------
typedef struct
{
    const float * x;  uint64_t x_rs;  // [S][K] at row stride x_rs
    uint32_t      S, K;               // K a multiple of 32
    const float * norm_w;             // RMS norm first (weight [K]), or NULL
    float         norm_eps;
    int8_t *      q;                  // [S][K]
    float *       d, * s;             // [S][K / 32]: max |x| / 127, d * sum of the codes
} qml_tensor_quant_t;

//------------------------------------------------------------
//Func : qml_tensor_quant_rows
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_quant_rows(const qml_tensor_quant_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_matvec
//out[s] (=, +=) W x[s] (+ bias), or act(W x[s]) * (W2 x[s]) (gated: act SiLU or GELU); one warp per output row, a lane's values and the order of
//the sums fixed by K alone: a row's bits do not depend on the other input rows (batch invariance)
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch, nothing written), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_matvec(const qml_tensor_mv_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_e8fp4_step_t — a product of a decode step's input rows with QML_TENSOR_T_E8FP4 weights and what follows it
//------------------------------------------------------------
typedef struct
{
    const void *  w, * w2;               // weights [n_out][K] of the same input signs (w2 NULL: one)
    uint32_t      n_out, K;
    uint64_t      nb1;
    const float * x;                     // [K], RMS-normed with norm_w when given; NULL: silu(glu_w's results) x glu_w2's, left in
    const float * norm_w;                // their sums by a call without out and h
    const void *  ms_w;  uint32_t ms_K;  // the weight [K][ms_K] whose call wrote x last as its h (it left x's sums of squares), or NULL
    const void *  glu_w, * glu_w2;       // [K][glu_K]
    uint32_t      glu_K;
    float         eps;
    float *       out;                   // [n_out] w's results (with w2: not given, the sums stay for the next call's glu_w)
    float *       h;                     // instead of out: h += the results RMS-normed with post_w
    const float * post_w;
    const void *  q8[2];                 // two Q8_0 weights [q8_rows][K] times the same normed x, results to q8_out
    uint64_t      q8_nb1;
    uint32_t      q8_rows;
    float *       q8_out[2];
    uint32_t      S;                     // input rows (0: 1), the same in all products of a call; row s of x, h, out / q8_out at s x its rs
    uint32_t      x_rs, h_rs, out_rs;
    void *        work;                  // S > 1: [S up to a multiple of 16][work_rs] bytes, 0 before the first call, kept between calls;
    uint32_t      work_rs;               // work_rs: 24 x the largest n_out or K, that a multiple of 128. ms_w then says that the last
} qml_tensor_e8fp4_step_t;               // call with an h left the sums of squares of these x

//------------------------------------------------------------
//Func : qml_tensor_e8fp4_step
//products of a decode step one after another, in as few launches as they fit (a cooperative launch of one block a core)
//  in: p [n]; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (nothing launched), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_e8fp4_step(const qml_tensor_e8fp4_step_t * p, uint32_t n, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_matvec3
//up to three int8-input calls on the same input rows in one launch (an attention layer's Q, K and V, each its own weight
//type), or three BF16 calls on bf16 tensor cores (mma_min_s; the same fp32 rows and norm), or one fp32 input row of F16 / BF16
//weights where qml_tensor_matvec takes each part by its one-row kernel (compute capability 10, K 4,096 / 8,192: one launch over
//the parts' rows): every part's rows the same bits as qml_tensor_matvec of that part alone
//  in: parts — n calls with the same S, K, xq / xd / xs (or x, x_rs, norm_w), op QML_TENSOR_MV_STORE, quantized (or BF16)
//      weights; n — 1 .. 3; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_matvec3(const qml_tensor_mv_t * parts, uint32_t n, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_sample_t — the next token of S logits rows chosen on the GPU
//------------------------------------------------------------
typedef struct
{
    const float *    logits;          // [S][n_vocab] fp32, row stride logits_rs floats
    uint64_t         logits_rs;
    uint32_t         S, n_vocab;
    // per row (device): temperature (<= 0: greedy), top-k (<= 0: off), top-p (>= 1: off), min-p (<= 0: off), seed, position
    const float *    temperature;
    const int32_t *  top_k;
    const float *    top_p;
    const float *    min_p;
    const uint64_t * seed;
    const int32_t *  pos;
    int32_t *        out;             // [S] token ids; -1: the row had a NaN or +inf
    // ignore_eos on the GPU: rows with bit 0 (1) of ignore_eog[row] draw without the ids eog_ids[0 .. n_eog - 1] (their logits
    // are set to -inf in place first). ignore_eog NULL or n_eog 0: none
    const int32_t *  eog_ids;         // [n_eog] (device) end-of-generation ids, each below n_vocab
    uint32_t         n_eog;
    const int32_t *  ignore_eog;      // [S] (device) bit 0: without eog_ids, bit 1: without ban_ids (bits 2 - 5: n_ban_first ..)
    // rows with bit 1 (2) of ignore_eog[row] draw without the ids ban_ids[0 .. n_ban - 1] (set to -inf in place first: the
    // tokens of a script kept out of the answer, qml_sampling_params_t.block_char_china). ban_ids NULL or n_ban 0: none
    const int32_t *  ban_ids;         // [n_ban] (device), each below n_vocab
    uint32_t         n_ban;
    // rows with bit 2 (4) of ignore_eog[row] draw without ban_ids[0 .. n_ban_first - 1] only (the
    // kana of block_char_china 2, the Han ideographs after them allowed)
    uint32_t         n_ban_first;
    // ban_ids[n_ban_first .. n_ban_first + n_ban_simplified - 1]: the simplified-only Han ideographs.
    // Rows with bit 3 (8) draw without ban_ids[0 .. n_ban_first + n_ban_simplified - 1] (kana and simplified-only:
    // block_char_china 3), with bit 4 (16) without ban_ids[n_ban_first .. n_ban_first + n_ban_simplified - 1] only
    // (block_char_china 4)
    uint32_t         n_ban_simplified;
    // ban_ids[n_ban - n_ban_other .. n_ban - 1]: the tokens of the other letter scripts
    // (qml_sampling_params_t.block_char_other). Rows with bit 5 (32) draw without them; bits 1 - 4 then read only the first
    // n_ban - n_ban_other ids (bit 1: all of those)
    uint32_t         n_ban_other;
} qml_tensor_sample_t;

//------------------------------------------------------------
//Func : qml_tensor_sample
//one block per row. Greedy: the largest logit, the lowest id on ties (as the host sampler's argmax). Otherwise the kept set
//(top-k by logit, then top-p by probability over the kept, then min-p; ties at a cut kept) and a Gumbel-max draw over it:
//the largest (logit - max) / temperature - log(-log(u)), u from a hash of (seed, position, token id) in double (the
//distribution of softmax(logit / temperature) over the kept set). Every sum has an order set by n_vocab alone: a row's token
//does not depend on the other rows (batch invariant) and the same seed, position and logits give the same token
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_sample(const qml_tensor_sample_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_mtp_next_t — the table of the next MTP check step made on the device from the ids of the check step
//before it (a step queued before that step's ids reach the host). Each of V sequences has a token row i and a draft row
//V + i; it continues row from[i] of the step before (V_prev sequences, rows a and V_prev + a). The draft held where that
//step's id at row a is draft_prev[i]: then the next token is the id at row V_prev + a and the proposal the one at
//V_prev + a, else the id and the proposal at row a. The table comes filled for a draft that did not hold; where it held,
//the rows' positions are one further and their state rows those of rows_held
//------------------------------------------------------------
typedef struct
{
    uint32_t         V, V_prev;
    const int32_t *  from;            // [V] (device)
    const int32_t *  draft_prev;      // [V] (device) the draft the step before checked for the sequence
    const int32_t *  got;             // [2 V_prev] (device) the ids that step drew (qml_tensor_sample_t.out)
    const int32_t *  prop;            // [2 V_prev] (device) the MTP layer's proposals of that step
    const int32_t *  eog_ids;         // [n_eog] (device): a proposal among them is not checked; the sequence's own token is
    uint32_t         n_eog;           //   the draft instead
    int32_t *        tok;             // [2 V] (device) written: the tokens, then the drafts
    int32_t *        rope;            // [2 V][3] slot, position, RoPE position: the last two one further where held
    uint32_t *       attn;            // [2 V][2] slot, position: the position one further where held
    int32_t *        pos;             // [2 V] the sampling table's positions (qml_tensor_sample_t.pos): one further where held
    uint32_t *       rows;            // [2 V][2] state rows read and written (qml_tensor_gdn_t.slot_dev): rows_held's where held
    const uint32_t * rows_held;       // [V][4] (device) rows 2 i, 2 i + 1, 2 (V + i), 2 (V + i) + 1 of rows where held
} qml_tensor_mtp_next_t;

//------------------------------------------------------------
//Func : qml_tensor_mtp_next
//one thread per sequence; stream-ordered after the step before (its ids and proposals) and before the step it fills
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_mtp_next(const qml_tensor_mtp_next_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_embed_t — embedding rows of token ids
//------------------------------------------------------------
typedef struct
{
    int             table_type;       // QML_TENSOR_T_* of the table
    const void *    table;            // [n_vocab] rows of E values, row r at table + r * nb1
    uint64_t        nb1;
    uint32_t        n_vocab, E;
    uint32_t        n;                // ids
    const int32_t * ids;              // device [n]; an id outside the table gives a zero row
    float           scale;            // multiplied into each value (1; Gemma: sqrt(E))
    float *         out;              // [n][E] fp32
} qml_tensor_embed_t;

//------------------------------------------------------------
//Func : qml_tensor_embed_rows
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_embed_rows(const qml_tensor_embed_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_moe_gating_t — how router logits become expert weights (llama.cpp build_moe_ffn)
//------------------------------------------------------------
typedef enum
{
    QML_TENSOR_MOE_SOFTMAX = 0,            // softmax over all experts, top-k of the probabilities (qwen3moe)
    QML_TENSOR_MOE_SOFTMAX_SELECTED = 1,   // top-k of the logits, softmax over the selected (gpt-oss)
    QML_TENSOR_MOE_SIGMOID = 2,            // sigmoid per expert (deepseek)
    QML_TENSOR_MOE_SIGMOID_LOGIT = 3       // sigmoid per expert, sel_bias added to the logits for the choice (Mistral 5; decode only)
} qml_tensor_moe_gating_t;

struct qml_device_i8_group_s;   // device/qml_device.h

//------------------------------------------------------------
//Type : qml_tensor_cpu_job_t — the job board between the decode kernels and the CPU expert workers (qml_serve
//--expert-host-cpu): in mapped host memory; the GPU writes a job and then bumps seq, the CPU writes the down rows y and then sets
//done = seq. The arrays follow the header at the byte offsets o_*: pair [pairs_max] (pair index | expert << 16), xq
//[rows_max][e_max] int8, xd / xs [rows_max][e_max / 32] fp32, y [pairs_max][e_max] fp32 (row k: the job's k-th pair)
//------------------------------------------------------------
typedef struct qml_tensor_cpu_job_s
{
    volatile uint32_t seq;                             // jobs posted
    volatile uint32_t done;                            // jobs finished (done = seq: idle)
    uint32_t          n;                               // pairs of the last job (0: the call posted none)
    uint32_t          S, top_k, E;                     // its tokens, experts a token, hidden size
    uint32_t          key0;                            // its layer's cache_key0 (the layer's index times n_expert)
    uint32_t          rows_max, pairs_max, e_max;      // capacity
    uint64_t          o_pair, o_xq, o_xd, o_xs, o_y;   // byte offsets of the arrays from the board
} qml_tensor_cpu_job_t;

//------------------------------------------------------------
//Type : qml_tensor_moe_dec_t — the mixture-of-experts block of a decode step
//------------------------------------------------------------
typedef struct
{
    uint32_t      E, F;                // hidden size, expert FFN width
    uint32_t      n_expert, top_k;     // <= 512, <= 32
    uint32_t      S;                   // tokens, 1 .. QML_TENSOR_MV_MAX_S (up to 1024 with logits on the grouped matmuls, or act 4
                                       //    expert-major without logits, cache and norm_w: the bits of QML_TENSOR_MV_MAX_S-token calls)
    uint32_t      gating;              // qml_tensor_moe_gating_t
    uint32_t      norm_topk;           // 1: selected weights divided by their sum (at least 2^-14)
    float         w_scale;             // weights times this (0 or 1: none)
    const float * router;              // [n_expert][E] fp32
    const float * router_b;            // [n_expert] or NULL
    const float * sel_bias;            // [n_expert] added to the scores for the choice only, or NULL
    int           gate_type, up_type, down_type;   // QML_TENSOR_T_* (gate and up the same type)
    const void *  gate; uint64_t gate_nb1, gate_nb2;   // expert e row r at gate + e * nb2 + r * nb1: [n_expert][F][E]
    const void *  up;   uint64_t up_nb1, up_nb2;
    const void *  down; uint64_t down_nb1, down_nb2;   // [n_expert][E][F]
    const float * x;    uint64_t x_rs;                 // [S][E] normed rows (16-byte aligned, x_rs a multiple of 4)
    float *       h;    uint64_t h_rs;                 // [S][E] residual rows: h += the block's output
    void *        ws;   size_t ws_bytes;               // workspace (qml_tensor_moe_decode_ws_bytes; its first 256 bytes zero before
                                                       // the first call, calls leave them zero)
    const float * norm_w;                              // RMS norm of x first (the FFN norm weight [E]), or NULL: x already normed
    float         norm_eps;
    uint32_t      em_min_s;                            // expert-major from this many tokens up (each used expert's rows decoded
                                                       // once for all its tokens; the same bits), 0 = never
    const float * gate_b, * up_b;                      // [n_expert][F] expert biases added to the gate / up sums, or NULL
    const float * down_b;                              // [n_expert][E] added to the down sums, or NULL
    uint32_t      act;                                 // 0 SwiGLU; 1 gpt-oss: g = min(g, limit), u = clamp(u, +-limit),
    float         act_alpha, act_limit;                //   g / (1 + exp(-alpha g)) * (u + 1); 2 GELU (tanh form) of g times u (Gemma 4)
                                                       //   3 SiTU-GLU (Raon-1 mini, act_beta / act_value_beta)
                                                       //   4 ReLU^2 of u, no gate (Amazon Ergo): the gate rows are not read;
                                                       //   with act_limit > 0 ReLU^2 of act_limit tanh(u / act_limit) (Mistral 5)
                                                       //   (gate may be up) and the cache holds no gate rows
    // the expert-major path's matmuls as the device set's grouped int8 matmuls (device qml_device_i8_group_t)
    // where they take the types (SwiGLU, no biases; act 4 without exp_out_norm: up and down both, or refused), or NULL: the
    // decode kernels
    int             (*i8_group_supported)(int w_type, uint32_t n_rows, uint32_t K);
    qml_tensor_status_t (*i8_group_gemm)(const struct qml_device_i8_group_s * g, cudaStream_t st);
    // [S][n_expert] router logits of x computed by the caller (router bias included; norm_w NULL), or NULL: the router kernel
    // computes them. With them, an expert-major call whose three matmuls the grouped int8 kernel takes may have up to 1024
    // tokens (an expert's tokens in groups of 64)
    const float *   logits;
    const float *   exp_scale;                         // [n_expert]: a selected expert's weight times its value (Gemma 4's
                                                       //   ffn_down_exps.scale), or NULL
    uint32_t        n_expert_groups, n_group_used;     // group-limited routing (DeepSeek-V3): experts in n_expert_groups groups
                                                       //   of consecutive experts, each scored by the sum of its two largest
                                                       //   choice scores; only the n_group_used best groups' experts are chosen;
                                                       //   0 / 1: none
    float           act_beta, act_value_beta;          // act 3: act_beta tanh(g / act_beta) sigmoid(g) times act_value_beta tanh(u / act_value_beta)
    // expert cache (qml_serve --expert-host; cache_slot NULL = none): gate / up / down hold every expert
    // in host memory the GPU reads (pinned, mapped); the cache keeps n_cache of them in device pools of the same rows. After
    // the routing, the call's experts the cache lacks are copied into the slots used least recently (LRU on the device; a slot
    // of an expert this call uses is never taken), and the expert kernels read a cached expert from its pool, any other one
    // where gate / up / down hold it (more experts than slots: those read over PCIe). Same values with or without it. The
    // grouped int8 matmuls (i8_group_gemm) are not used with a cache. Row bytes F gate_nb1, F up_nb1, E down_nb1, gate_nb2,
    // up_nb2, down_nb2 and the pools' addresses multiples of 16
    int32_t *       cache_slot;                        // [n_expert] expert -> slot, -1: not cached (all -1 at the start)
    int32_t *       cache_expert;                      // [n_cache] slot -> key (cache_key0 + expert), -1: empty (all -1 at the start)
    uint32_t *      cache_stamp;                       // [n_cache + 1]: the call a slot was used last; [n_cache]: calls so far (0 at the start)
    void *          cache_gate, * cache_up, * cache_down;   // pools: [n_cache][F][gate_nb1], [n_cache][F][up_nb1], [n_cache][E][down_nb1]
    uint32_t        n_cache;                           // slots of the pools
    // slots shared by the layers (0: the cache is the layer's own): this layer's table cache_slot is the
    // part from cache_key0 of one table of every layer sharing cache_expert / cache_stamp / the pools (cache_key0 = the layer's
    // index times n_expert); a slot's key is cache_key0 + expert, and a slot one layer takes leaves the other layer's table
    uint32_t        cache_key0;
    // bytes between two slots of the pools (0: the expert's own F gate_nb1, F up_nb1, E down_nb1): layers
    // whose experts differ in size (mixed quantization) sharing slots sized for the largest; multiples of 16
    uint64_t        cache_gate_nb2, cache_up_nb2, cache_down_nb2;
    // CPU experts (qml_serve --expert-host-cpu; cpu_job NULL = none): with the cache (cache_slot), a call copies
    // at most cpu_swap of the experts the cache lacks into it; the pairs of the other uncached experts are posted to the board
    // (cpu_post_k) and computed by the CPU from the experts in host memory with the call's int8 rows, the integer group sums and
    // the fp32 steps in the expert kernels' order; the expert kernels skip them and the CPU's down rows go into the pairs'
    // outputs (cpu_wait_k) before the weighted sum. Calls of more than cpu_rows_max tokens or cpu_pairs_max pairs, or with E above
    // the board's e_max, run as without it
    qml_tensor_cpu_job_t * cpu_job;                    // the board's device address
    uint32_t        cpu_swap;                          // experts a call copies into the cache at most
    uint32_t        cpu_rows_max, cpu_pairs_max, cpu_e_max;   // the board's capacity
    // each selected expert's output RMS-normed by its own weight before the weighted sum (Amazon Ergo):
    // [n_expert][E] weights (eps norm_eps), or NULL
    const float *   exp_out_norm;
    // qml_serve --expert-peer: with the cache (cache_slot), QML_TENSOR_MOE_PEER_WORDS words in the calling
    // GPU's memory, zero before the first call: the cache's copies go in pieces that this GPU's copy kernel and another GPU's
    // qml_tensor_moe_peer_copy (over its own PCIe, writing here over NVLink) take in turn; NULL = this GPU copies them all
    uint32_t *      peer_board;
    // exclusive tiers (the runner's expert_ram_slots; cache_ram 0 = none): every expert is in exactly one of
    // a pool slot and a host RAM slot. gate / up / down are then the RAM slots' pools ([RAM slots][F][gate_nb1] ...: gate_nb2,
    // up_nb2, down_nb2 equal to the pools' slot bytes) and cache_slot[e] <= -2 says "in RAM slot -cache_slot[e] - 2" (-1 is not
    // used). The cache step takes up to cache_spare[0] of the call's missing experts into spare pool slots while the slots they
    // evict go to spare RAM slots (both PCIe directions in one copy kernel); then the evicted pool slots and the freed RAM slots
    // are the spares. Spare pool slots have the stamp 0xffffffff (never evicted). Not with cpu_job or peer_board
    uint32_t        cache_ram;
    int32_t *       cache_spare;                       // [1 + 2 n]: n, the n spare pool slots, the n spare RAM slots (device)
    // NVFP4 experts (NULL = none): [3][n_expert] global scales of the gate, up and down matrices: the gate
    // and up sums of an expert times its own before the activation; the down part is the caller's exp_scale (the routing
    // weights). Not with cpu_job or the grouped int8 matmuls
    const float *   exp_gscale;
    // the device's SMs when it takes a token-major down by down_pipe_k (qml_device_ops_t.moe_down_pipe), 0: not
    uint32_t        down_pipe_sms;
    // experts kept in the model file (the runner's expert_file; cache_fetch NULL = none): with the cache (cache_slot), not
    // with cache_ram, cpu_job or peer_board. gate / up / down are then host addresses the device does not read. After the
    // cache step the copy list goes to cache_fetch_list (pinned host memory: [0] the count, then expert / slot pairs, room
    // for 1 + 4 n_expert words), cache_fetch(cache_fetch_ctx) runs on the host in stream order, puts each listed expert's
    // gate, up and down rows in a slot of cache_fetch_nb bytes of cache_fetch_stage (pinned host memory; its device address
    // here; the up rows start cache_gate_nb2 bytes into the slot, the down rows cache_gate_nb2 + cache_up_nb2, act 4: 0 and
    // cache_up_nb2; the three slot bytes sum to cache_fetch_nb) and leaves entries of 4 words: that slot, the cache slot, the
    // stage slot that takes the cache slot's former expert (-1: none), 0. The copy reads and writes them there. Every expert the call uses must get a cache slot
    // (n_cache above the most experts it can use: n_expert, or S top_k where that is fewer)
    void            (*cache_fetch)(void *);
    void *          cache_fetch_ctx;
    int32_t *       cache_fetch_list;
    uint8_t *       cache_fetch_stage;
    uint64_t        cache_fetch_nb;
} qml_tensor_moe_dec_t;

#define QML_TENSOR_MOE_PEER_WORDS 16   // qml_tensor_moe_dec_t.peer_board: its words

//------------------------------------------------------------
//Func : qml_tensor_moe_decode_ws_bytes
//  in: p — call (shapes)
// out: workspace bytes
//------------------------------------------------------------
QML_API size_t qml_tensor_moe_decode_ws_bytes(const qml_tensor_moe_dec_t * p);

//------------------------------------------------------------
//Func : qml_tensor_moe_decode
//(optionally the RMS norm of x,) router, gating and top-k per token on the device, then for each selected expert
//silu(gate x) * (up x) and its down row, h += w_0 y_0 + w_1 y_1 + ... in k order; every sum in an order set by the shapes (a token's bits do not depend on
//the other tokens); no host round trip (CUDA graph capture)
//  in: p — call; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_decode(const qml_tensor_moe_dec_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_moe_decode_split
//qml_tensor_moe_decode with the expert cache's copies (cache_slot) on another stream: after the cache step the copies and then
//the copied experts' pairs run on cst while st computes the pairs of the experts the cache held, then st waits for cst and
//computes the sums (the same bits as qml_tensor_moe_decode). Taken on compute capability 10 for token-major calls of two tokens or more with exp_out_norm,
//without cache_ram or cpu_job; any other call runs as qml_tensor_moe_decode on st
//  in: p — call; st — stream; cst — another stream of the same device; ev_fork, ev_join — two events (cudaEventDisableTiming)
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (refused before any launch), QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_decode_split(const qml_tensor_moe_dec_t * p, cudaStream_t st, cudaStream_t cst, cudaEvent_t ev_fork,
                                                     cudaEvent_t ev_join);

//------------------------------------------------------------
//Func : qml_tensor_moe_peer_copy
//qml_serve --expert-peer: on another GPU (the current device; peer access to the calling GPU on), the other half of the
//cache copies of one qml_tensor_moe_decode call with peer_board: waits for that call's cache step, then takes pieces of its
//copy list from host memory over this GPU's PCIe into the calling GPU's pools until none are left. One call of this per
//qml_tensor_moe_decode call with peer_board, in the same order (a stream of this GPU)
//  in: p — the same call (peer_board set); st — a stream of the current device
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_moe_peer_copy(const qml_tensor_moe_dec_t * p, cudaStream_t st);

//------------------------------------------------------------
// prefill passes on the runner (runner qml_runner_prefill, qml_tensor_pass.cu)
//------------------------------------------------------------

//------------------------------------------------------------
//Func : qml_tensor_swiglu_rows
//a dense FFN's activation: silu(g) * u per value (as ggml_swiglu) into out
//  in: g, u — rows of F values ld floats apart (g in/out when out is NULL or g); rows; F; ld; out — NULL: into g; out_rs —
//      row stride of out in values of out_type; out_type — QML_TENSOR_T_F32, or QML_TENSOR_T_BF16: each fp32 result rounded to
//      bf16 (out may be g with out_rs 2 * ld: row t's bf16 values over the first half of g's row t; out is not u); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_swiglu_rows(float * g, const float * u, uint32_t rows, uint32_t F, uint64_t ld, void * out, uint64_t out_rs, int out_type,
                                   cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_bias_rows
//a weight matmul's bias in place: x[t][i] += b[i] per value (as ggml_add of the bias row)
//  in: x (in/out) — rows of N values ld floats apart; b — [N]; rows; N; ld; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_bias_rows(float * x, const float * b, uint32_t rows, uint32_t N, uint64_t ld, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_eltwise_t — one element-wise operation over rows: out[t][i] = a[t][i] op f(b[t * b_rs + i * b_cs]), the
//block options of a model's spec composed from it (an attention output gate, a shared expert's gate, ...); a stride of b
//0 repeats b along that direction (b_rs 0: one row for every row, b_cs 0: one value per row)
//------------------------------------------------------------
enum
{
    QML_TENSOR_EW_ADD = 0,
    QML_TENSOR_EW_MUL = 1
};
enum
{
    QML_TENSOR_EW_F_NONE = 0,
    QML_TENSOR_EW_F_SIGMOID = 1,        // 1 / (1 + exp(-b)), as qml_attention_run's output gate
    QML_TENSOR_EW_F_SILU = 2,           // b / (1 + exp(-b))
    QML_TENSOR_EW_F_GELU = 3,           // 0.5 b (1 + tanh(sqrt(2 / pi) b (1 + 0.044715 b^2))), as ggml_gelu (Gemma 3's FFN gate)
    QML_TENSOR_EW_F_SITU = 4,           // act_beta tanh(b / act_beta) sigmoid(b), and a read as act_value_beta tanh(a / act_value_beta)
                                        //   (Raon-1 mini SiTU-GLU: a the up rows, b the gate rows, op MUL)
    QML_TENSOR_EW_F_RELU = 5            // max(b, 0) (Amazon Ergo ReLU^2: a = b = the up rows, op MUL)
};
typedef struct
{
    uint32_t      rows, N;          // rows of N values
    uint32_t      op, f;            // QML_TENSOR_EW_*, QML_TENSOR_EW_F_*
    const float * a;  uint64_t a_rs;        // rows a_rs floats apart
    const void *  b;  uint64_t b_rs, b_cs;  // value (t, i) at b[t * b_rs + i * b_cs]
    int           b_type;           // QML_TENSOR_T_F32 (0), QML_TENSOR_T_F16 or QML_TENSOR_T_BF16 of b
    float *       out; uint64_t out_rs;     // may be a (in place)
    float         act_beta, act_value_beta; // QML_TENSOR_EW_F_SITU
    int           a_type;           // QML_TENSOR_T_F32 (0) or QML_TENSOR_T_BF16: a holds rows of that type (the pointer cast; a_rs in
                                    //   its values)
    int           out_type;         // QML_TENSOR_T_F32 (0) or QML_TENSOR_T_BF16: each fp32 result rounded to bf16, out holds rows of
                                    //   that type (the pointer cast; out_rs in its values). In place: over a or b of the same type
                                    //   and index, or (bf16) over fp32 rows of a or b at twice their row stride (row t's bf16 values
                                    //   over the first half of that row t)
} qml_tensor_eltwise_t;

//------------------------------------------------------------
//Func : qml_tensor_eltwise
//  in: p — operation; st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_eltwise(const qml_tensor_eltwise_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_zero_regions
//zero bytes over several regions of device memory, 64 regions a kernel launch (a new sequence's recurrent states of every
//layer: one launch in place of a cudaMemsetAsync call per region)
//  in: regions — n device addresses; n_bytes — the bytes of each (below 4 GiB; a region's address and bytes both multiples
//      of 4, or both multiples of 2); n — regions (0: nothing to do); st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (nothing written), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_zero_regions(void * const * regions, const uint64_t * n_bytes, uint32_t n, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_softcap
//x = cap tanh(x / cap) in place, as ggml_scale(ggml_tanh(ggml_scale(x, 1 / cap)), cap) (Gemma's final logit softcap)
//  in: x — rows of n at row stride x_rs (floats); rows; n; cap (> 0); st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_softcap(float * x, uint64_t x_rs, uint32_t rows, uint32_t n, float cap, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_add_rmsnorm
//per row: h += a (a NULL: no add), then out = h * rsqrt(mean(h^2) + eps) * w (out NULL: the add only); sums in a fixed order
//  in: h, h_rs — rows (in/out) and row stride (floats); a, a_rs; rows; d; w — [d] or NULL; eps; out, out_rs — row stride
//      in values of out_type; out_type — QML_TENSOR_T_F32, or QML_TENSOR_T_BF16: each fp32 result rounded to bf16 (out is
//      neither h nor a); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_add_rmsnorm(float * h, uint64_t h_rs, const float * a, uint64_t a_rs, uint32_t rows, uint32_t d, const float * w, float eps,
                                   void * out, uint64_t out_rs, int out_type, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_route_t — the expert router of a pass's rows (softmax gating over all experts, or over the selected, or
//       sigmoid per expert with a selection bias)
//------------------------------------------------------------
typedef struct
{
    const float * x;    uint64_t x_rs;     // [T][E] normed rows, row stride in floats
    uint32_t      T, E;
    const float * router;                  // [n_expert][E] fp32
    uint32_t      n_expert, top_k;         // <= 512, <= 32
    uint32_t      norm_topk;               // 1: the selected weights divided by their sum (at least 2^-14)
    float         w_scale;                 // weights times this (0 or 1: none)
    int32_t *     ids;                     // out: [T][top_k] experts, largest probability first (ties: lower expert)
    float *       weights;                 // out: [T][top_k]
    float *       logits;                  // workspace [T][n_expert]
    uint32_t      logits_ready;            // 1: logits already hold x router^T (a long pass's GEMM): the top-k only
    const float * router_b;                // [n_expert] added to the logits (gpt-oss), or NULL
    uint32_t      gating;                  // qml_tensor_moe_gating_t
    const float * sel_bias;                // [n_expert] added to the scores for the choice only (deepseek2 exp_probs_b), or NULL
    const float * exp_scale;               // [n_expert]: a selected expert's weight times its value (Gemma 4), or NULL
    uint32_t      n_expert_groups, n_group_used;   // group-limited routing as qml_tensor_moe_dec_t; 0 / 1: none
} qml_tensor_route_t;

//------------------------------------------------------------
//Func : qml_tensor_route
//  in: p; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_route(const qml_tensor_route_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_rope_shift_t — K rows of one layer rotated in place by a position change (TAWT cut, evict, import)
//------------------------------------------------------------
typedef struct
{
    void *        k;                  // f16 K of the first row: hkv heads of d values, rows row_stride bytes apart
    uint64_t      row_stride;
    uint32_t      n_rows, hkv, d, n_rot;   // n_rot even, <= d
    int           neox;               // 1: pairs (k, k + n_rot / 2); 0: (2 k, 2 k + 1)
    float         theta_scale, freq_scale;
    const float * freq_factors;       // [n_rot / 2] or NULL
    int32_t       delta;              // the position change
    uint32_t      kv_dtype;           // QML_DTYPE_I8: k is the row's K part as qml_tensor_rope_kv_t.kv_dtype describes it (codes; the K
                                      //   scales 2 hkv d bytes after k, behind the V codes; hkv <= 8, d <= 512): each head's values
                                      //   turned, then its scale and codes made anew (the rotation moves the head's absmax). Any
                                      //   other value: f16
} qml_tensor_rope_shift_t;

//------------------------------------------------------------
//Func : qml_tensor_rope_shift
//each rotated pair of each head of each row turned by the angle of delta positions (qml_tensor_rope_kv's angle: delta *
//theta_scale^k / freq_factor[k] * freq_scale, magnitude 1: the stored K already carries the model's), f16 written back
//(kv_dtype QML_DTYPE_I8: the head's scale and codes written back)
//  in: p; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_rope_shift(const qml_tensor_rope_shift_t * p, cudaStream_t st);

//------------------------------------------------------------
//Type : qml_tensor_kv_f16_t — one layer's K and V rows of codes and scales (qml_tensor_rope_kv_t.kv_dtype QML_DTYPE_I8) as f16 rows
//------------------------------------------------------------
typedef struct
{
    const void *     pool;            // KV pool as qml_tensor_rope_kv_t: the layer's K part of a row at k_off, its V part at v_off
    uint64_t         span, bpt, k_off, v_off;
    const uint32_t * blk;             // identity blocks as qml_attention_t, or NULL: slot spans
    uint32_t         blk_per_slot;
    uint32_t         hkv, d;          // hkv <= 8
    const uint32_t * tab;             // device [n][3]: slot, block of 256 rows in the slot, rows of the block to convert (1 .. 256)
    uint32_t         n;
    void *           out;             // f16 [n][256] rows of K [hkv][d], then V [hkv][d]: block i of tab at row 256 i
} qml_tensor_kv_f16_t;

//------------------------------------------------------------
//Func : qml_tensor_kv_f16
//each named row's K and V values as f16: (code - 128) times the head's scale, the values an f16 pool would hold of them (for
//the kernels that read f16 rows: prefill attention)
//  in: p; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_kv_f16(const qml_tensor_kv_f16_t * p, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_f16
//qml_tensor_gemm_plan_create for f16 activations and weights (qml_tensor_gemm_run takes x and w as f16 with such a plan; out fp32)
//  in: n, k; max_m; ws_bytes (0: 32 MiB); out (out)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gemm_plan_create_f16(uint32_t n, uint32_t k, uint32_t max_m, size_t ws_bytes, qml_tensor_gemm_plan_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_create_f32
//qml_tensor_gemm_plan_create for fp32 activations and weights (fp32 throughout, no TF32: router logits of long passes)
//  in: n, k; max_m; ws_bytes (0: 32 MiB); out (out)
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_gemm_plan_create_f32(uint32_t n, uint32_t k, uint32_t max_m, size_t ws_bytes, qml_tensor_gemm_plan_t ** out);

//------------------------------------------------------------
//Func : qml_tensor_gemm_plan_by_rows
//a plan of one matrix gives up batch invariance: from here its runs take the algorithm cuBLASLt picks for the run's own
//number of rows (kept per number of rows), so a row's bits change with the rows of its pass; an fp32 plan
//(qml_tensor_gemm_plan_create_f32) takes those runs on TF32 (the tensor cores round each fp32 input to a 10-bit mantissa,
//the sums stay fp32). H200, 128 x 2048 fp32 router weights: the plan's one algorithm about 57 us up to 4,096 rows and
//100 us at 5,872, by rows on fp32 21 us at 792 and 85 at 5,872, on TF32 11 and 25
//  in: p — plan (batched plans: no effect)
// out: none
//------------------------------------------------------------
QML_API void qml_tensor_gemm_plan_by_rows(qml_tensor_gemm_plan_t * p);

//------------------------------------------------------------
//Func : qml_tensor_bias_half
//per row: out = act(x + bias) as f16 (tensor/qml_tensor_encoder.cu); act GELU (tanh form, as ggml_gelu), GELU (erf, torch
//nn.GELU) or none
//  in: x — [rows][n] fp32; rows; n; bias — [n] fp32 or NULL; gelu — 0: none, 1: GELU tanh form, 2: GELU erf; out — [rows][n] f16; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_bias_half(const float * x, uint32_t rows, uint32_t n, const float * bias, int gelu, void * out, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_add_layernorm
//per row: h = a + a_bias + b + row, out = (h - mean) / sqrt(var + eps) * w + wb (ggml_norm then scale and shift), also as f16;
//sums in a fixed order (one block per row)
//  in: a — [rows][d] fp32; a_bias, b, row — [d], [rows][d], [d] fp32 or NULL; rows; d (<= 12032); w, wb — [d] fp32; eps;
//      out — [rows][d] fp32 (may be b); out_h — [rows][d] f16 or NULL; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_add_layernorm(const float * a, const float * a_bias, const float * b, const float * row, uint32_t rows, uint32_t d,
                                     const float * w, const float * wb, float eps, float * out, void * out_h, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_res_layernorm
//pre-norm residual of a ViT block (engine/vla), per row: res += ls * (a + a_bias) when a is given, then
//out_h = LayerNorm(res) * w + wb as f16 when w is given; sums in a fixed order (one block per row)
//  in: a — [rows][a_ld] fp32 or NULL; a_bias, ls — [d] fp32 or NULL; res — [rows][d] fp32 (in / out); rows; d; w, wb — [d]
//      fp32 or NULL (no norm); eps; out_h — [rows][d] f16 (with w); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_res_layernorm(const float * a, uint32_t a_ld, const float * a_bias, const float * ls, float * res, uint32_t rows, uint32_t d,
                                     const float * w, const float * wb, float eps, void * out_h, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_bias_relu
//per value v = max(x + bias, 0) (tensor/qml_tensor_encoder.cu): res += v when res is given (a residual MLP block, OpenVLA-OFT's
//action head), else x = v in place
//  in: x — [rows][n] fp32 (in / out); rows; n; bias — [n] fp32 or NULL; res — [rows][n] fp32 (in / out) or NULL; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_bias_relu(float * x, uint32_t rows, uint32_t n, const float * bias, float * res, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_heads_rope
//attention heads of a projection's rows (tensor/qml_tensor_encoder.cu, flow matching VLA): output head h is source head
//h / group (grouped-query K / V widened to the query heads), rotated by RoPE with the halves split when base > 0 (row r at
//position pos0 + r, angle pos / base^(2i / dh) in fp32, as lerobot's SmolVLA apply_rope), written as f16 and / or fp32
//  in: src — fp32 rows of kv_heads * dh values src_ld apart; rows; kv_heads; group — output heads per source head; dh (even);
//      pos0; base — RoPE base, 0 = no rotation; dst — f16 or NULL; dst32 — fp32 or NULL; dst_ld — both, values per row; st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_heads_rope(const float * src, uint32_t src_ld, uint32_t rows, uint32_t kv_heads, uint32_t group, uint32_t dh, int32_t pos0,
                                  float base, void * dst, float * dst32, uint32_t dst_ld, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_tensor_rows_half
//dst[r][i] = f16(src[r][i]) for rows x n values, each side with its own row stride (a block of columns of a wider f16 matrix)
//  in: src, src_ld (floats); rows; n; dst, dst_ld (halfs); st
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_tensor_rows_half(const float * src, uint32_t src_ld, uint32_t rows, uint32_t n, void * dst, uint32_t dst_ld, cudaStream_t st);

#ifdef __cplusplus
}
#endif
