// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/dflash2/qml_dflash2.h — the DFlash-2 drafter of a target model (qml_serve --draft-model, --mtp-tokens N): a
// non-causal block model (llama.cpp src/models/dflash.cpp, dflash2.cpp; common/speculative.cpp) that reads the target's
// layer inputs of chosen layers as context (injected into its own K / V rows) and proposes the tokens after an anchor
// token in one pass: a block [anchor, mask x (B - 1)], each layer with short convolutions around attention and FFN, the
// target's token table and output layer, then a walk over the top-k candidates of each position with the selector's
// transition scores. Internal to the executor (qml_exec): one GPU, the target's stream.

#ifndef QML_DFLASH2_H
#define QML_DFLASH2_H

#include "qml/qml_engine.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

struct dflash2;

//------------------------------------------------------------
//Type : dflash2_target_t — what the drafter reads of the target (device memory of the target's weights)
//------------------------------------------------------------
struct dflash2_target_t
{
    int           tok_type = 0;       // QML_TENSOR_T_* of the token table
    const void *  tok = nullptr;      // [n_vocab] rows of n_embd values
    size_t        tok_nb1 = 0;
    const float * tok_scale = nullptr; // [n_vocab] each token row times this value (the target's rows were RMS-normed: their
                                       // RMS), or NULL
    int           out_type = 0;       // QML_TENSOR_T_* of the output layer
    const void *  out = nullptr;      // [n_vocab] rows of n_embd values
    size_t        out_nb1 = 0;
    float         out_scale = 1.0f;   // the output rows' factor (logit_scale folded into them): the drafter divides it out
    uint32_t      n_embd = 0, n_vocab = 0, n_layer = 0;
};

//------------------------------------------------------------
//Func : dflash2_open
//reads the drafter (GGUF arch dflash with selector tensors) onto the device, its K / V rows for n_slots slots
//  in: path; t — the target; n_slots; max_rows — rows of the longest injection call; st — stream; err (out)
// out: drafter, or NULL (err says why)
//------------------------------------------------------------
dflash2 * dflash2_open(const char * path, const dflash2_target_t & t, uint32_t n_slots, uint32_t max_rows, cudaStream_t st, std::string & err);

//------------------------------------------------------------
//Func : dflash2_close
//  in: d (may be NULL)
// out: none
//------------------------------------------------------------
void dflash2_close(dflash2 * d);

//------------------------------------------------------------
//Func : dflash2_layers
//the target layers whose inputs the drafter reads, ascending (the context rows' parts in this order)
//  in: d; n (out) — count
// out: the layer ids
//------------------------------------------------------------
const uint32_t * dflash2_layers(const dflash2 * d, uint32_t * n);

//------------------------------------------------------------
//Func : dflash2_block
//  in: d
// out: tokens of a block (the anchor and B - 1 masks): proposals per pass at most B - 1
//------------------------------------------------------------
uint32_t dflash2_block(const dflash2 * d);

//------------------------------------------------------------
//Func : dflash2_reset
//forgets a slot's context rows (a new sequence in the slot)
//  in: d; slot
// out: none
//------------------------------------------------------------
void dflash2_reset(dflash2 * d, uint32_t slot);

//------------------------------------------------------------
//Func : dflash2_inject
//the context of T target rows at positions pos0 .. pos0 + T - 1 of a slot: their layer inputs through the drafter's fc and
//norm, each layer's K (head norm, RoPE) and V into the slot's rows (a window of the last positions)
//  in: d; slot; pos0; T; feat — device [T][n_layers * n_embd] fp32 at row stride feat_rs floats; err (out)
// out: 0, or -1 (err says why)
//------------------------------------------------------------
int dflash2_inject(dflash2 * d, uint32_t slot, int32_t pos0, uint32_t T, const float * feat, size_t feat_rs, std::string & err);

//------------------------------------------------------------
//Func : dflash2_draft
//the tokens after an anchor (at position pos of its slot, the slot's context injected up to pos - 1) for S slots in one pass: n
//of a block's B - 1 each. A slot with a temperature: each proposal drawn from the drafter's candidates with the random numbers
//of the target's draw at that position (qml_tensor_sample: seed, position, token id), so the two agree more often than with
//the drafter's likeliest token; the target's own draw decides either way
//  in: d; S (1 .. 4); slot, anchor, pos — [S]; sampling — [S] the requests' (temperature, top_p, seed read); n (<= B - 1,
//      S n <= B); out (out) — [S] places of n token ids; err (out); conf (out, or NULL) — [S] places of n shares of the
//      chosen candidate in the softmax of its position's candidates
// out: 0, or -1
//------------------------------------------------------------
int dflash2_draft(dflash2 * d, uint32_t S, const uint32_t * slot, const int32_t * anchor, const int32_t * pos, const qml_sampling_params_t * const * sampling, uint32_t n,
                  int32_t * const * out, std::string & err, float * const * conf = nullptr);

//------------------------------------------------------------
//Func : dflash2_argmax
//the target's greedy ids of rows of its final-norm hidden states: the target's output layer, the largest logit per row (the
//first of equal ones)
//  in: d; h — host [rows][n_embd] fp32; rows (<= B); ids (out) — [rows]; err (out)
// out: 0, or -1
//------------------------------------------------------------
int dflash2_argmax(dflash2 * d, const float * h, uint32_t rows, int32_t * ids, std::string & err);

#endif
