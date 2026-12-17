// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_audio.h — MiniMax-H3's audio VAE decoder (AutoencoderKLMiniMaxH3Audio: dec_in_proj, then BigVGAN —
// conv_pre, 7 transposed-convolution upsamplers (x 5, 5, 2, 2, 2, 2, 2), each followed by the mean of 3 AMP blocks (kernels 3 /
// 7 / 11, dilations 1 / 3 / 5) with anti-aliased SnakeBeta activations (Kaiser-sinc x 2 up, SnakeBeta, x 2 down), then SnakeBeta,
// conv_post and the clamp) on the engine. fp32 as the pipeline keeps it; the convolutions as GEMMs over gathered windows on
// TF32 (the reference's cuDNN default); the weight norms folded at load; rows [channel][time][width], the stereo channels a
// batch, the buffers only during a decode. 32 kHz, 800 samples a latent. Weights: the release's audio_vae folder (safetensors
// fp32).
//
// Thread safety: one call at a time per audio_dec.
#ifndef QML_GEN_AUDIO_H
#define QML_GEN_AUDIO_H
#include "qml/qml_types.h"

#include <stdint.h>
#include <string>
#include <vector>

struct audio_dec;   // opaque

//------------------------------------------------------------
//Func : audio_open
//  in: dir — the audio_vae folder (config.json naming AutoencoderKLMiniMaxH3Audio, safetensors); device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string audio_open(const std::string & dir, int device, audio_dec ** out);

//------------------------------------------------------------
//Func : audio_close
//  in: a (or NULL)
// out: none
//------------------------------------------------------------
void audio_close(audio_dec * a);

//------------------------------------------------------------
//Func : audio_decode
//latents [channels][32][n] (host fp32, normalized: the sampler's output) to waveforms [channels][800 n] (host fp32, -1 .. 1):
//x std + mean per channel, then the decoder
//  in: a; z; channels (1 or 2); n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string audio_decode(audio_dec * a, const float * z, uint32_t channels, uint32_t n, std::vector<float> & out);

//------------------------------------------------------------
//Func : audio_decode_frames
//kind oobleck (audio_open of a folder whose config.json names AutoencoderOobleck: ACE-Step 1.5's VAE): latent frames [n][64]
//(host fp32, 25 a second) to a stereo waveform [2][1920 n] (host fp32, 48 kHz), in windows of 384 frames with 64 more on each
//side that are dropped
//  in: a; z; n; out (out)
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string audio_decode_frames(audio_dec * a, const float * z, uint32_t n, std::vector<float> & out);
#endif // QML_GEN_AUDIO_H
