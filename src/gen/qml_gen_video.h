// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_video.h — a text-to-video model folder as qml_serve runs it: Wan2.2 T2V-A14B or MiniMax-H3 from a prompt to
// an MP4 on one or two GPUs (Wan2.2: qml_gen_text umT5, qml_gen_wan the two DiT experts, qml_gen_vae, qml_gen_mp4; MiniMax-H3:
// qml_gen_text Qwen3-VL, qml_gen_dit, qml_gen_vae, qml_gen_audio, qml_gen_mp4 with AAC). Everything comes from the folder and the
// machine, nothing from options. Wan2.2:
//   high_noise_model/, low_noise_model/   the experts (the release's layout: config.json, safetensors)
//   text_encoder/, vae/                    the Diffusers release's umT5 encoder and VAE (safetensors)
//   google/umt5-xxl/tokenizer.json or tokenizer/tokenizer.json
//   high_noise_model.safetensors, low_noise_model.safetensors (optional): a step-distilled LoRA pair as Wan2.2-Lightning gives
//     it, or experts converted with it merged (qml_convert --adapter: model.qimg records it); with them the LoRA is merged at the start
//     (or was at the conversion) and the sampler is that release's (Euler, 4 steps, shift 5, no guidance),
//     without them the release's own (UniPC, 40 steps, shift 12, guidance 4.0 / 3.0 with the negative prompt)
//   GPUs: two when the machine has two that reach each other (each pass, or each guidance branch, split over both; the VAE
//     each half of the height), else one.
// MiniMax-H3 (the diffusers release: transformer/, text_encoder/, vae/, audio_vae/): video and sound in one sampling (Euler, 50
//   steps, no guidance, video shift 12, audio shift 3), 24 fps, 17 n + 5 frames (5 .. 15 s; the release's 1344 x 768 at 124
//   frames the largest this takes); two GPUs: each pass split over both, the VAE every other clip; the text encoder's layers,
//   the VAE's layers stream from pinned host memory. The shifts from the diffusers release's scheduler/ and
//   audio_scheduler/scheduler_config.json ("shift"; 12 / 3 without them). transformer_lora.safetensors (optional): a
//   step-distilled LoRA (lightx2v's Minimax-H3-Turbo) applied at run time; its default steps from transformer_lora.json
//   {"num_inference_steps": N} (sigma grid points as diffusers counts them: passes + 1; 9 without the file); its folder carries
//   the schedulers' shift for it (6 / 3 for the 768p files).
// The weights stay loaded; one call at a time (the server's video worker). The functions are exported from libqml_engine
// for the server's library (QML_API), as engine/vla/qml_vla.h's.
#ifndef QML_GEN_VIDEO_H
#define QML_GEN_VIDEO_H
#include "qml/qml_types.h"

#include <atomic>
#include <stdint.h>
#include <string>
#include <vector>

struct video_model;   // opaque

//------------------------------------------------------------
//Type : video_req_t — one video; 0 / empty = the model's
//------------------------------------------------------------
struct video_req_t
{
    std::string prompt;
    std::string negative;          // guidance runs only; "" = the release's negative prompt
    uint32_t    width = 0;         // pixels, multiples of 16 (MiniMax-H3: 32) (0: Wan2.2 832, MiniMax-H3 1344)
    uint32_t    height = 0;        // (0: 480, 768)
    uint32_t    frames = 0;        // 4 n + 1, MiniMax-H3 17 n + 5 (0: 81, 124; or from seconds)
    uint32_t    steps = 0;         // sampling steps (0: 40, a step-distilled LoRA 4; MiniMax-H3 50 grid points, with its LoRA
                                   // transformer_lora.json's or 9)
    uint32_t    fps = 0;           // of the MP4 (0: 16; MiniMax-H3 24 only)
    uint64_t    seed = 0;          // of the initial noise
    double      seconds = 0;       // the video's length when frames is 0 (the model's frame rate and frame grid round it)
    std::vector<std::string> images;   // MiniMax-H3: reference images (PNG / JPEG bytes, in the order the prompt's Picture 1, 2 .. name
                                       // them): made by the folder's transformer_ref (ref2va); empty: from the text
    uint32_t    ref_edge = 0;          // their short edge (video_fill: the release's 2048, or less when the rows would not fit)
    std::string first_frame, last_frame;   // MiniMax-H3: keyframes (PNG / JPEG bytes) the video starts / ends on (fl2va, the folder's
                                       // transformer/; not with images)
};

//------------------------------------------------------------
//Func : video_model_dir
//  in: dir
// out: true for a folder this module runs (the two expert folders, or a MiniMax-H3 release)
//------------------------------------------------------------
QML_API bool video_model_dir(const std::string & dir);

//------------------------------------------------------------
//Func : video_open
//the experts (and the LoRA, merged), the text encoder and the VAE of the folder on its GPUs, kept loaded
//  in: dir; out (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string video_open(const std::string & dir, video_model ** out);

//------------------------------------------------------------
//Func : video_close
//  in: v (or NULL)
// out: none
//------------------------------------------------------------
QML_API void video_close(video_model * v);

//------------------------------------------------------------
//Func : video_about
//  in: v
// out: one line: the GPUs, the sampler and its steps, the largest video
//------------------------------------------------------------
QML_API std::string video_about(const video_model * v);

//------------------------------------------------------------
//Func : video_limits
//what a request may ask of the folder, as a JSON object: max_width, max_height, max_frames (at that size), max_rows (video
//patches, sound rows and text rows of a request together: a smaller size takes more frames), fps, default_steps,
//max_prompt_tokens, max_references (0 without transformer_ref/)
//  in: v
// out: JSON text
//------------------------------------------------------------
QML_API std::string video_limits(const video_model * v);

//------------------------------------------------------------
//Func : video_fill
//the model's values for the request's zeros (frames from seconds at the model's rate), and the request checked against the model
//(sizes, frames, the largest latent)
//  in: v; r (in / out)
// out: empty, or what is wrong with the request
//------------------------------------------------------------
QML_API std::string video_fill(const video_model * v, video_req_t & r);

//------------------------------------------------------------
//Func : video_make
//one video of a filled request
//  in: v; r (video_fill's); mp4 (out) — the file's bytes; progress (out, or NULL) — percent done, written as it goes;
//      times (out, or NULL) — "text a s, sampling b s (c a step), VAE d s, MP4 e s"; stop (or NULL) — set by another thread:
//      a MiniMax-H3 video ends at the next sampling step with "stopped" (its progress goes 10 .. 80 over the steps)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string video_make(video_model * v, const video_req_t & r, std::string & mp4, std::atomic<uint32_t> * progress, std::string * times,
                               const std::atomic<bool> * stop = nullptr);

//------------------------------------------------------------
//Func : video_reference_image
//a reference image as MiniMax-H3's pipeline prepares it (MiniMaxH3Ref2VASetupStep): decoded to RGB, its short edge scaled to
//short_edge and each side rounded to a multiple of 32, resized by PIL's LANCZOS (Image.resize: separable passes, horizontal
//first, 8-bit fixed-point weights) when the size changes
//  in: bytes — PNG / JPEG; short_edge; rgb (out) — [h][w][3]; w, h (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string video_reference_image(const std::string & bytes, uint32_t short_edge, std::vector<uint8_t> & rgb, uint32_t & w, uint32_t & h);
#endif // QML_GEN_VIDEO_H
