// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/deepseek41/qml_deepseek41.h — DeepSeek-V4.1-Flash executor (a separate program taken over as it is): qml_exec runs
// this model through these functions instead of the runner. One model a process, one GPU (sm_90a); the weights in their
// own formats from the dense safetensors folder (qml_serve --model), the routed experts from the LMDB expert store
// (--expert-store), the engram hash table eng.bin (--engram).
#ifndef QML_DEEPSEEK41_H
#define QML_DEEPSEEK41_H

#include <cstdint>
#include <string>

//------------------------------------------------------------
//Type : deepseek41_opts_t — what deepseek41_open needs
//------------------------------------------------------------
struct deepseek41_opts_t
{
    std::string dir;          // the dense safetensors folder
    std::string store;        // the LMDB expert store
    std::string engram;       // eng.bin
    int         slots = 8;    // sequences at once
    int         ctx = 4096;   // positions a sequence holds
    int         tmax = 0;     // rows a pass holds; 0: one GPU 512 (its cache kernel takes 4,096 route ids: tmax x 6), two GPUs 2,048
    int         expert_cpu = 0;   // CPU workers for the experts in RAM (0: off)
    int         gpus = 1;         // 1, or 2: tensor parallel over GPUs 0 and 1 (every expert on the GPUs)
    int         mtp_tokens = 0;   // 0, or 5 (with gpus 2): DSpark drafts of the model's own drafter layers (deepseek41_spec_step)
};

//------------------------------------------------------------
//Type : deepseek41_seq_t — one sequence of a forward batch
//------------------------------------------------------------
struct deepseek41_seq_t
{
    int             slot;
    int             pos0;     // its first new token's position (0 starts the slot again)
    int             n;        // new tokens
    const int32_t * tokens;
    int             keep_start = 0;   // 1: a prompt whose state before its last row is kept (deepseek41_turn_start): its last
                                      //    pass runs that row apart
};

//------------------------------------------------------------
//Func : deepseek41_open
//  in: o; err (out)
// out: 0, or -1 with err
//------------------------------------------------------------
int deepseek41_open(const deepseek41_opts_t & o, std::string & err);

//------------------------------------------------------------
//Func : deepseek41_forward
//  in: seqs, n; logits (out) — n x deepseek41_vocab() floats, the last row of each sequence (one-token rows only with
//      dec_logits); ids (out) — n: each one-token row's argmax on the GPU, -1 for the others; dec_logits; err (out)
// out: 0, or -1 with err
//------------------------------------------------------------
int deepseek41_forward(const deepseek41_seq_t * seqs, int n, float * logits, int32_t * ids, bool dec_logits, std::string & err);

//------------------------------------------------------------
//Func : deepseek41_spec_step
//one DSpark step of one sequence (opened with mtp_tokens 5): its token and the drafts of the step before checked in one
//verification pass of 1 + 5 rows, the drafts kept up to the first one the model does not pick (greedy), the next 5 drafts
//proposed after the last picked id. Without drafts (drafts_in NULL or -1) a decode row and then a draft. On two GPUs the
//step does not wait for its draft: drafts_out holds the drafter's noise id in every place, and the next step of the slot
//given them back takes the drafts on the device (its verification pass enqueued behind the draft); any other call waits
//  in: slot; pos0 — the token's position (the slot holds pos0 tokens; rows a step kept past a closing token are taken back
//      here); tok; drafts_in — [5] or NULL; ids (out) — [6]: ids[0] the id drawn after tok, ids[1 + j] the id drawn after
//      draft j while drafts 0 .. j equal the ids drawn before them, else -1; drafts_out (out) — [5]; err (out)
// out: 0, or -1 with err
//------------------------------------------------------------
int deepseek41_spec_step(int slot, int pos0, int32_t tok, const int32_t * drafts_in, int32_t * ids, int32_t * drafts_out, std::string & err);

//------------------------------------------------------------
//Func : deepseek41_state_bytes
// out: bytes of one slot's state block (0: not open)
//------------------------------------------------------------
size_t deepseek41_state_bytes();

//------------------------------------------------------------
//Func : deepseek41_state_save
//  in: slot; pos — where the slot stands, or deepseek41_turn_start(slot); dst (out), bytes — deepseek41_state_bytes()
// out: pos, or -1
//------------------------------------------------------------
int deepseek41_state_save(int slot, int pos, void * dst, size_t bytes);

//------------------------------------------------------------
//Func : deepseek41_turn_start
//  in: slot
// out: where its last prompt (with keep_start) ended but one row, its state kept there; -1: none
//------------------------------------------------------------
int deepseek41_turn_start(int slot);

//------------------------------------------------------------
//Func : deepseek41_rewind
//  in: slot
// out: the slot taken back to deepseek41_turn_start: that position, or -1
//------------------------------------------------------------
int deepseek41_rewind(int slot);

//------------------------------------------------------------
//Func : deepseek41_state_load
//  in: slot; src, bytes — a block of deepseek41_state_save
// out: the position the slot stands at now, or -1
//------------------------------------------------------------
int deepseek41_state_load(int slot, const void * src, size_t bytes);

//------------------------------------------------------------
//Func : deepseek41_state_copy
//  in: src, dst — slots
// out: 0, or -1
//------------------------------------------------------------
int deepseek41_state_copy(int src, int dst);

//------------------------------------------------------------
//Func : deepseek41_vocab
// out: logits per row
//------------------------------------------------------------
int deepseek41_vocab();

//------------------------------------------------------------
//Func : deepseek41_close
// out: none
//------------------------------------------------------------
void deepseek41_close();

#endif // QML_DEEPSEEK41_H
