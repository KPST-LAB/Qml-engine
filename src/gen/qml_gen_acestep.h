// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_acestep.h — ACE-Step 1.5's music diffusion transformer (AceStepDiTModel: 24 layers of width 2048 over the
// latent's frames in patches of two; self-attention with 16 heads over 8 KV heads, a window of 128 rows on every other layer;
// cross-attention to the condition rows; SwiGLU; scale / shift / gate from the timestep on a table per layer), bf16 as the
// release runs it. Internal to the engine (gen/qml_gen_music).
#ifndef QML_GEN_ACESTEP_H
#define QML_GEN_ACESTEP_H

#include "qml/qml_types.h"

#include <stdint.h>

#include <string>
#include <vector>

struct acestep_model;   // opaque

//------------------------------------------------------------
//Func : acestep_open
//the decoder's weights on one device (about 3 GB bf16)
//  in: dir — the model folder (config.json names AceStepConditionGenerationModel; model.safetensors, silence_latent.pt);
//      text_dir — the text encoder folder (Qwen3-Embedding-0.6B with tokenizer.json), or "": the decoder alone (no
//      acestep_condition); device; max_frames — the most latent frames of a call (25 a second); out (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string acestep_open(const std::string & dir, const std::string & text_dir, int device, uint32_t max_frames, acestep_model ** out);

//------------------------------------------------------------
//Func : acestep_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
QML_API void acestep_close(acestep_model * m);

//------------------------------------------------------------
//Func : acestep_forward
//one decoder call: the velocity of the latent frames
//  in: m; x — [frames][64] (the noisy latent, bf16 values as fp32); ctx — [frames][128] (the context latents: source latent and
//      chunk mask); frames; enc — [n_enc][2048] (the condition rows before the decoder's condition_embedder); n_enc; t, t_r — the
//      call's timestep and timestep_r; out (out) — [frames][64]
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string acestep_forward(acestep_model * m, const float * x, const float * ctx, uint32_t frames, const float * enc, uint32_t n_enc, float t, float t_r,
                                    float * out);

//------------------------------------------------------------
//Func : acestep_condition
//the condition rows of a piece: the official handler's text prompt (instruction, caption, metas with the
//duration) through the text encoder and its projection, the lyric encoder on the lyrics (none: "[Instrumental]"), the timbre
//encoder on the silence latent; the rows in the reference's order [lyric | timbre | text]
//  in: m; caption; lyrics — sung text with section tags ([Verse], [Chorus] ...), empty: an instrumental piece; language — of the
//      singing ("ko", "en" ...; empty: unknown); seconds — the piece's length as the prompt names it; enc (out) — [rows][2048]; text_ids (out, or NULL) — the
//      prompt's token ids; text_hidden (out, or NULL) — the text encoder's rows [n][1024]; repaint — the instruction of the release's
//      repaint task instead of text2music's
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string acestep_condition(acestep_model * m, const std::string & caption, const std::string & lyrics, const std::string & language, uint32_t seconds,
                                      std::vector<float> & enc, std::vector<int32_t> * text_ids, std::vector<float> * text_hidden, bool repaint = false);

//------------------------------------------------------------
//Func : acestep_null / acestep_silence
//  in: m
// out: the null condition row [2048] (every condition row of the unconditional pass); the silence latent [15000][64] (the
//      context of a piece made from text alone); NULL without the condition side
//------------------------------------------------------------
QML_API const float * acestep_null(const acestep_model * m);
QML_API const float * acestep_silence(const acestep_model * m);

#endif // QML_GEN_ACESTEP_H
