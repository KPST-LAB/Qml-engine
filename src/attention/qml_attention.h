// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// attention/qml_attention.h — attention library (libqml_attention): causal attention over the KV pool in its
// stored layout for decode steps and prefill passes (split / tile kinds of qml_attention_run
// and qml_attention_run_dev; cuDNN SDPA, qml_attention_sdpa.h) and
// the bidirectional attention of encoder passes. Fixed summation orders: a row's bits depend only on its own sequence.

#pragma once

#include "tensor/qml_tensor.h"

// sequences of one launch of qml_attention_run / qml_attention_run_dev and of a device kind's attention (the sequence table
// goes to the kernels by value); a caller with more sequences runs consecutive launches
#define QML_ATTENTION_SEQS_MAX 256

#ifdef __cplusplus
extern "C" {
#endif
//------------------------------------------------------------
//Type : qml_attention_t — causal attention over the KV pool (attention/qml_attention.cu)
//------------------------------------------------------------
typedef struct
{
    uint32_t      HQ, HKV, D;        // query heads, KV heads (HQ / HKV at most 16, 32 with D 576; a row tile holds floor(rows / G) tokens),
                                     //   head dim (64, 128, 256, 512, or 576 with Dv 512)
    uint32_t      n_all, n_slots;
    float         scale;             // softmax scale (1 / sqrt(D) for most models)
    const void *  q;                 // f16 [n_all][HQ][D] (qml_tensor_qkv_post output)
    const void *  gate;              // f16 [n_all][HQ][D] output gate (sigmoid), NULL for none
    const void *  pool;              // KV pool, layout of qml_tensor_qkv_t: K of position t at slot * span + t * bpt + k_off
    uint64_t      pool_bytes, span, bpt, k_off, v_off;
    void *        out;               // bf16 [n_all][HQ][D] (fp32 with out_f32)
    uint32_t      out_f32;           // 1: out is fp32
    int8_t *      out_q;             // qml_attention_run_dev: the output also as int8 codes per 32 values [n_all][HQ][D] (as
    float *       out_d, * out_s;    //   qml_tensor_quant_rows: scales and sums [n_all * HQ * D / 32]), or NULL
    const float * sinks;             // [HQ] sink logits merged last (gpt-oss), or NULL
    uint32_t      window;            // sliding window: position p sees keys p - window < k <= p; 0 = all keys up to p
    uint32_t      ring;              // KV row of key k: k mod ring (sliding-window ring, at least window + the pass's rows); 0 = k
    const void *  v_pool;            // V rows at v_pool + slot * span + row * bpt + v_off (K and V in separate buffers, as the
                                     // executor's ring), or NULL: V in pool
    const uint32_t * blk;            // identity blocks, not with ring: device [n_slots][blk_per_slot]
    uint32_t      blk_per_slot;      //   pool row of the first of each 256 positions; K of position k of slot s at pool + (blk[s
                                     //   blk_per_slot + k / 256] + k mod 256) bpt + k_off (V likewise in v_pool or pool); NULL: slot spans
    uint32_t      split_wide;        // qml_attention_run_dev: 1 = the split-wide definition (sm100_attn's: one maximum and one p per
                                     //   256-key split, one P V chain; the same bits as sm100_attn's rows), no window or ring;
                                     //   0 = the 64-key chunk definition of qml_attention_run
    uint32_t      Dv;                // V head width when V is inside the K row (MLA): V of a key = the first Dv values of its K
                                     //   row (D 576 with Dv 512; v_off and v_pool unused; output [n_all][HQ][Dv]), 0: V of width D at
                                     //   v_off
    uint32_t      any_order;         // 1: sums in any order where a kernel has a faster form (H200 short passes: one pass over the
                                     //   keys with a running maximum, no split records; decode steps: qml_device_ops_t's attn_dev;
                                     //   batch_invariant 0); 0: the definitions above. qml_attention_run_dev does not read it
    uint32_t      kv_dtype;          // qml_dtype_t of the pool's K and V rows. QML_DTYPE_I8: codes and scales as
                                     //   qml_tensor_rope_kv_t.kv_dtype describes them (K part at k_off, V part at v_off): only a device
                                     //   kind's attn_dev where attn_dev_supported takes it; every other entry refuses it. Any other
                                     //   value: f16 rows
    const uint32_t * sel;            // qml_attention_run_dev, D 256 with 16 query heads a KV head: device [n_seqs][n_sel], ascending
    uint32_t      n_sel;             //   KV rows token s attends to (qml_tensor_idx_topk): key i of token s is KV row sel[s n_sel + i] and
                                     //   dev[s][1] its last key; no window or ring; the table 0, 1, 2, .. gives the bits without
                                     //   one. NULL: every row
} qml_attention_t;

//------------------------------------------------------------
//Func : qml_attention_run
//causal attention: each token attends to its slot's keys at positions 0 .. its own; keys split at fixed positions (256),
//32-key tiles upward inside a split, splits merged in order with pinned rounding. A token's output bits do not depend
//on the other tokens or sequences of the pass, on where the prompt was cut, on prefill versus one-token decode, or on
//whether the splits ran in one block or in separate blocks (decode over long contexts, when ws holds the partials)
//  in: p — call; seqs, n_seqs — sequences with the position of their first token (KV for 0 .. pos0 + n - 1 already in
//      the pool); ws, ws_bytes — partials workspace (qml_attention_ws_bytes; may be NULL / 0); st — stream
// out: status
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_run(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs, void * ws, size_t ws_bytes, cudaStream_t st);

//------------------------------------------------------------
//Func : qml_attention_ws_bytes
//  in: p — call (dims); seqs, n_seqs
// out: workspace bytes that let qml_attention_run run the splits in separate blocks
//------------------------------------------------------------
QML_API size_t qml_attention_ws_bytes(const qml_attention_t * p, const qml_tensor_seq_pos_t * seqs, uint32_t n_seqs);

//------------------------------------------------------------
//Func : qml_attention_run_dev
//decode attention of n_seqs one-token sequences (token s is sequence s) with their slot and position read on the device
//from dev[s] = { slot, position }: the launch depends only on n_seqs and max_rows (one CUDA graph for every context
//below max_rows); the same bits as qml_attention_run, for any max_rows above the positions
//  in: p — call (n_all = n_seqs); n_seqs (<= QML_ATTENTION_SEQS_MAX); dev — device [n_seqs][2], checked by the caller (slot < n_slots, one
//      sequence per slot, position < max_rows, KV rows 0 .. position written); max_rows — rows the launch covers (its split
//      blocks), at most the KV rows per slot; ws, ws_bytes
//      (qml_attention_dev_ws_bytes); st — stream
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG, QML_TENSOR_E_SPACE, QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_run_dev(const qml_attention_t * p, uint32_t n_seqs, const uint32_t * dev, uint32_t max_rows, void * ws, size_t ws_bytes,
                                cudaStream_t st);

//------------------------------------------------------------
//Func : qml_attention_dev_ws_bytes
//  in: p — call (dims); n_seqs; max_rows
// out: workspace bytes of qml_attention_run_dev (0: refused shape)
//------------------------------------------------------------
QML_API size_t qml_attention_dev_ws_bytes(const qml_attention_t * p, uint32_t n_seqs, uint32_t max_rows);

//------------------------------------------------------------
//Type : qml_attention_encoder_t — bidirectional attention of an encoder pass (packed sequences, each row sees its own)
//------------------------------------------------------------
typedef struct
{
    const void *    q, * k, * v;      // f16 [T][H * dh] each, rows ld halfs apart
    uint32_t        ld;
    uint32_t        T, H, dh;         // dh 64, 72 (SigLIP so400m) or 80 (Qwen2-VL)
    const int32_t * seg0, * seg1;     // device [T]: the keys of row r are rows seg0[r] .. seg1[r] - 1
    float           scale;
    void *          out;              // f16 [T][H * dh]
} qml_attention_encoder_t;

//------------------------------------------------------------
//Func : qml_attention_encoder
//softmax(q k^T * scale) v per row and head over the row's own sequence; fp32 sums in a fixed order
//  in: p; st
// out: QML_TENSOR_OK, QML_TENSOR_E_ARG (dh not 64, 72 or 80), QML_TENSOR_E_CUDA
//------------------------------------------------------------
QML_API qml_tensor_status_t qml_attention_encoder(const qml_attention_encoder_t * p, cudaStream_t st);

#ifdef __cplusplus
}
#endif
