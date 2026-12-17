// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_vae.h — the decoder of Wan2.2 T2V-A14B's video VAE (Wan2.1 VAE: z 16, 4x time and 8x space, causal 3D
// convolutions) on the engine: fp32 as the reference (cuDNN convolutions with TF32 allowed, the
// reference's default; fp32 GEMMs without TF32 for the middle attention), one latent frame at a time with each causal
// convolution's last two input frames kept, as WanVAE_.decode. Weights: the Diffusers release's vae (AutoencoderKLWan,
// safetensors fp32). Kind h3: MiniMax-H3's video VAE decoder (AutoencoderKLMiniMaxH3: z 24, 4x time and 16x space; a ViT decoder of
// 36 layers over tiles of 256 pixels and clips of 7 latent frames as the release's tiled _decode, the pipeline's bf16 dtypes,
// bf16 blends), from the vae folder (config.json, safetensors fp32 read to bf16): the 36 layers (4.8 GB) in pinned host memory
// streamed through two layer buffers, as many tiles a pass as the free GPU memory takes (all 15 of 960 x 544 with 3.5 GB), the
// buffers only during a decode.
//
// Thread safety: one call at a time per vae_dec (a split call uses both of its decoders).
#ifndef QML_GEN_VAE_H
#define QML_GEN_VAE_H
#include <stdint.h>
#include <string>
#include <vector>

struct vae_dec;   // opaque

//------------------------------------------------------------
//Func : vae_open
//  in: file — the vae's diffusion_pytorch_model.safetensors (kind wan), or the vae folder whose config.json names
//      AutoencoderKLMiniMaxH3 (kind h3); device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_open(const std::string & file, int device, vae_dec ** out);

//------------------------------------------------------------
//Func : vae_close
//  in: v (or NULL)
// out: none
//------------------------------------------------------------
void vae_close(vae_dec * v);

//------------------------------------------------------------
//Func : vae_decode
//a latent [16][T][H][W] (host fp32; the sampler's output) to video frames [3][1 + 4 (T - 1)][8 H][8 W] (host fp32, clamped to
//-1 .. 1): z x std + mean per channel, the 1x1x1 convolution, then the decoder per latent frame. Kind h3: [24][T][H][W] (T = 5 n
//+ 2 for 17 n + 5 frames) to [3][frames][16 H][16 W], the pixels x pixel_std + pixel_mean clamped to 0 .. 1 and given as -1 .. 1
//  in: v; z; T, H, W; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_decode(vae_dec * v, const float * z, uint32_t T, uint32_t H, uint32_t W, std::vector<float> & out);

//------------------------------------------------------------
//Func : vae_decode_split
//vae_decode on two GPUs: each decoder the half of the height (v0 the upper rows), in a thread each; every 3-high convolution
//reads the other half's boundary row (peer access), the middle attention the other half's rows (it spans the frame). Kind h3:
//each decoder every other clip (no peer access), the clips joined on the host
//  in: v0, v1 — decoders opened on two devices with peer access; z; T, H (even), W; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_decode_split(vae_dec * v0, vae_dec * v1, const float * z, uint32_t T, uint32_t H, uint32_t W, std::vector<float> & out);

//------------------------------------------------------------
//Func : vae_encode
//kind h3: one image to the posterior of MiniMax-H3's video VAE (a reference image or a keyframe, as the pipeline's
//encode_vae_condition before its draw): the encoder on the single frame, tiles of 256 pixels blended in latent space
//  in: v; rgb — [H][W][3] bytes; H, W — multiples of 16; mean (out), stdv (out) — [24][H / 16][W / 16]
// out: empty, or what failed
//------------------------------------------------------------
std::string vae_encode(vae_dec * v, const uint8_t * rgb, uint32_t H, uint32_t W, std::vector<float> & mean, std::vector<float> & stdv);
#endif // QML_GEN_VAE_H
