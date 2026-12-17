// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_dit.h — a video diffusion transformer over one packed sequence on the engine's kernels, by kind:
//   h3 — MiniMax-H3's MiniMaxH3Transformer3DModel (diffusers 0.43): 50 blocks of full self-attention over the text, video and audio
//        rows (hidden 5376, 56 heads of 128, q / k RMS norm per head, 3-axis RoPE on 96 of the 128 channels, SwiGLU 14336), AdaLN
//        modulation per (timestep, modality) row, a 2-block token refiner on the text; the bf16 roundings of the reference (the
//        residual stream in bf16, the linear outputs, norms, modulation and gates rounded where PyTorch rounds them; the input /
//        output projections and the time embedding in fp32). Self-attention by cuDNN SDPA in f16 (the bf16 values exactly).
// The weights of the blocks stay on the device; each block's AdaLN projection (13 B parameters in all) stays in pinned host
// memory and makes the modulation tables of the call's timesteps (dit_forward) or of a whole schedule (dit_sample) on the device.
// The pass buffers and the tables (about 3 GB and 89 KB a row) come with the first pass; dit_sample frees them at its end (the
// VAEs that follow get the GPU).
// Internal to the engine (exported for the test programs and the server library).
//
// Thread safety: one call at a time per dit_model (its stream and buffers).
#ifndef QML_GEN_DIT_H
#define QML_GEN_DIT_H
#include "qml/qml_types.h"

#include <stdint.h>
#include <functional>
#include <string>
#include <vector>

struct dit_model;   // opaque

//------------------------------------------------------------
//Type : dit_rows_t — one packed sequence: the transformer call's inputs (host)
//------------------------------------------------------------
struct dit_rows_t
{
    uint32_t        n = 0;                         // rows of the packed sequence
    const float *   video = nullptr;               // [n_video][96] patchified latent rows (fp32)
    const float *   audio = nullptr;               // [n_audio][32] audio latent rows (fp32)
    const float *   text = nullptr;                // [n_text][5120] the text encoder's rows (bf16 values as fp32)
    uint32_t        n_video = 0, n_audio = 0, n_text = 0;
    const int32_t * video_idx = nullptr;           // positions of those rows in the packed sequence
    const int32_t * audio_idx = nullptr;
    const int32_t * text_idx = nullptr;
    const float *   t = nullptr;                   // [n_t] the distinct timesteps (0 .. 1, 1 = clean)
    uint32_t        n_t = 0;
    const int32_t * t_idx = nullptr;               // [n] each row's timestep (index into t)
    const int32_t * tag = nullptr;                 // [n] each row's modality: 0 video, 1 text, 2 audio
    const double *  pos = nullptr;                 // [n][3] each row's (t, h, w) rotary coordinates
};

//------------------------------------------------------------
//Func : dit_open
//the transformer of a folder (config.json and its safetensors) of a known kind onto one device
//  in: dir — the transformer folder; device; max_rows — the largest packed sequence of a call; out (out); share — an open
//      instance (another GPU) whose pinned AdaLN image this one uses instead of reading it again (it must stay open while this
//      one is), or NULL; lora — a PEFT LoRA file applied at run time (each linear's output plus (B x alpha / r) bf16(A x),
//      added in place by the GEMM; alpha from the file's metadata: lightx2v's Minimax-H3-Turbo), or ""
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string dit_open(const std::string & dir, int device, uint32_t max_rows, dit_model ** out, const dit_model * share = nullptr,
                             const std::string & lora = "");

//------------------------------------------------------------
//Func : dit_tables
//the AdaLN modulation tables of a list of timesteps (a sampling schedule's, up to 128) on every instance: one read of the
//AdaLN projections from pinned host memory per instance; later calls whose timesteps are in the list use them
//  in: ms; t; n
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string dit_tables(const std::vector<dit_model *> & ms, const float * t, uint32_t n);

//------------------------------------------------------------
//Func : dit_forward
//the transformer's velocity for the video and audio rows of one packed sequence, on one instance or split over two (two GPUs:
//each computes half of the rows, the K / V rows of every block exchanged by peer copies); timesteps not in the dit_tables list
//get their tables first
//  in: ms — one or two instances; in; video_out (out) — [n_video][96] fp32 host; audio_out (out) — [n_audio][32] fp32 host
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string dit_forward(const std::vector<dit_model *> & ms, const dit_rows_t & in, float * video_out, float * audio_out);

//------------------------------------------------------------
//Type : dit_layout_t — the packed sequence of a text-to-video-and-audio request (kind h3)
//------------------------------------------------------------
struct dit_layout_t
{
    uint32_t             n = 0, n_text = 0, n_audio = 0, n_video = 0;   // rows: n_audio = 2 channels x audio latents
    std::vector<double>  pos;                                        // [n][3]
    std::vector<int32_t> tag, text_idx, audio_idx, video_idx;
    uint32_t             n_ref = 0;                                  // ref2va / fl2va: the first video rows (in video_idx order) are
                                                                     // the references' / keyframes' latents, held at the anchor
                                                                     // timestep (0.999)
};

//------------------------------------------------------------
//Func : dit_layout
//the rows of a t2va request as diffusers MiniMaxH3PrepareLayoutStep packs them (no keyframes): [text | audio (2 channels, one
//after the other) | video (latent frames, each its patches row by row)]; rotary coordinates: text (i, 0, 0); audio (n_text + i, 0,
//the width grid's first / last value); video (n_text + 5/3 x (1, 4, 4, 4, 4) spans, the aspect-normalized height / width grids x
//32); tags video 0, text 1, audio 2. With image references (ref2va, build_ref2va_packed_sequence): [text | each reference's latent
//frame | audio | video], a reference's rows at time n_text + k on its own grids, the audio and video from n_text + references;
//the text rows' tags from text_tag (a vision block's rows 0). With keyframes (fl2va, build_fl2va_packed_sequence; no references):
//[text | each keyframe's latent frame | audio | video], a keyframe on the video's grids at time n_text (first) or at the last latent
//frame's time (last: n_text + numpy's pairwise sum of the spans - 5/3), the audio and video from n_text
//  in: n_text; F, Hl, Wl — latent frames, height, width (16x spatial); n_audio — audio latents a channel; out (out); text_tag —
//      [n_text] or NULL (all 1); refs — each reference's latent (height, width), or NULL; anchors — each keyframe's end (0 first,
//      1 last), or NULL
// out: none
//------------------------------------------------------------
QML_API void dit_layout(uint32_t n_text, uint32_t F, uint32_t Hl, uint32_t Wl, uint32_t n_audio, dit_layout_t & out,
                        const std::vector<uint8_t> * text_tag = nullptr, const std::vector<std::pair<uint32_t, uint32_t>> * refs = nullptr,
                        const std::vector<uint8_t> * anchors = nullptr);

//------------------------------------------------------------
//Func : dit_sample
//the t2va sampling loop (MiniMaxH3 denoise with two MiniMaxH3Scheduler schedules: video shift 12, audio shift 3; Euler blend
//form, no guidance): per step the transformer on the packed rows (video and text rows at the video timestep, audio rows at the
//audio one), then each modality's Euler update on the host in fp32. The schedule's timesteps get their AdaLN tables once.
//With references (lay.n_ref): their rows at the anchor timestep 0.999 and not updated (MiniMaxH3Ref2VALoopDenoiser)
//  in: ms — one or two instances; lay; text — [n_text][5120]; steps — sigma grid points (50: 49 passes); video_shift,
//      audio_shift; video — [n_video][96] patch rows (initial noise in, final latent out); audio — [n_audio][32] (the same);
//      step_s (out, or NULL) — seconds of each step; on_step (or NULL) — called after each step with (steps done, all steps): the
//      caller's progress; false stops the sampling there ("stopped")
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string dit_sample(const std::vector<dit_model *> & ms, const dit_layout_t & lay, const float * text, uint32_t steps, float video_shift,
                               float audio_shift, float * video, float * audio, std::vector<double> * step_s,
                               const std::function<bool(uint32_t, uint32_t)> * on_step = nullptr);

//------------------------------------------------------------
//Func : dit_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
QML_API void dit_close(dit_model * m);

#endif // QML_GEN_DIT_H
