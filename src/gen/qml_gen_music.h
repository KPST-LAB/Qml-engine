// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_music.h — a text-to-music model folder on one GPU: ACE-Step 1.5 (the transformer and its condition side
// gen/qml_gen_acestep, the AutoencoderOobleck decoder gen/qml_gen_audio kind oobleck), a piece from a
// caption and, for a song, lyrics as the official handler's text2music without the language-model planner: Euler steps of the flow from noise, the
// conditional and the null-condition pass of each step joined by APG guidance, the latent decoded to 48 kHz stereo, the peak
// set to -1 dB, a WAV file of 16-bit samples. Internal to the engine.
#ifndef QML_GEN_MUSIC_H
#define QML_GEN_MUSIC_H

#include "qml/qml_types.h"

#include <stdint.h>

#include <atomic>
#include <string>
#include <vector>

struct music_model;   // opaque

//------------------------------------------------------------
//Type : music_req_t — one piece
//------------------------------------------------------------
struct music_req_t
{
    std::string   prompt;                 // the caption: instruments, tempo, dynamics
    std::string   lyrics;                 // the sung text with section tags ([Verse], [Chorus] ...); empty: instrumental
    std::string   language;               // of the singing: "ko", "en" ...; empty: unknown
    uint32_t      seconds = 30;           // 1 .. music_limits
    uint32_t      steps = 50;
    float         guidance = 7.0f;        // 1 or less: the conditional pass alone
    uint64_t      seed = 0;
    const float * noise = nullptr;        // the initial latent [25 seconds][64] instead of the seed's (checks)
    // a piece made from an earlier one (the release's repaint): the frames of start .. end made new, the others kept
    std::vector<float> src;               // the earlier piece's final latent [frames][64] (music_source); empty: a new piece
    float         start = 0.f, end = 0.f; // seconds of the part made new; an end past the earlier piece makes it longer (seconds names the new length)
    float         src_gain = 0.f;         // the earlier piece's loudness factor, kept so that its frames sound as before
};

//------------------------------------------------------------
//Func : music_open
//  in: dir — a folder holding acestep-v15-base/ (or acestep-v15-turbo/), Qwen3-Embedding-0.6B/ (with tokenizer.json) and vae/;
//      device (0 when fewer GPUs are visible); out (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string music_open(const std::string & dir, int device, music_model ** out);

//------------------------------------------------------------
//Func : music_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
QML_API void music_close(music_model * m);

//------------------------------------------------------------
//Func : music_limits
//  in: max_seconds (out)
// out: none
//------------------------------------------------------------
QML_API void music_limits(uint32_t * max_seconds);

//------------------------------------------------------------
//Func : music_generate
//  in: m; r; wav (out) — the file's bytes (48 kHz stereo, 16-bit); latents (out, or NULL) — the final latent [25 seconds][64];
//      progress (out, or NULL) — percent done; stop (or NULL) — set by another thread: ends at the next step with "stopped";
//      secs (out, or NULL) — condition, sampling, decode seconds
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string music_generate(music_model * m, const music_req_t & r, std::string & wav, std::vector<float> * latents, std::atomic<uint32_t> * progress,
                                   const std::atomic<bool> * stop, double secs[3]);

//------------------------------------------------------------
//Func : music_source
//the piece a WAV file of music_generate carries in its chunk "qmlM" (behind the samples; players skip it): "QMLMUSIC1\n", one line of
//JSON {seconds, gain, seed, prompt, lyrics, vocal_language}, the final latent [25 seconds][64] as bf16
//  in: file — the file's bytes (a WAV without samples but with the chunk will do); r (in/out) — src, src_gain and seconds set; prompt, lyrics and language
//      set where they are empty
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string music_source(const std::string & file, music_req_t & r);

#endif // QML_GEN_MUSIC_H
