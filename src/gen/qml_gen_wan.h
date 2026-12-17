// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_wan.h — one DiT expert of Wan2.2 T2V-A14B (WanModel: 40 blocks, dim 5120, 40 heads of 128, ffn 13824) on
// the engine's kernels (kind flow_latent): the matmuls through qml_tensor_gemm plans (bf16 operands, fp32 sums),
// self- and cross-attention through cuDNN SDPA plans without a mask, and the norms, modulation, 3D RoPE, activations and
// residual adds in qml_gen_wan.cu with the roundings of the reference (the official code under bf16 autocast: linear
// outputs, q / k norms and the RoPE results rounded to bf16; the residual stream, the LayerNorms, the modulation and the
// timestep embedding in fp32). Internal to the engine: the check calls it directly.
//
// Thread safety: one call at a time per wan_dit (its stream and buffers).
#ifndef QML_GEN_WAN_H
#define QML_GEN_WAN_H
#include "qml/qml_types.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <string>
#include <vector>

struct wan_dit;   // opaque: the experts' host images, the one on the device, the GEMM and attention plans, the pass buffers

//------------------------------------------------------------
//Func : wan_open
//the experts from their folders (config.json, diffusion_pytorch_model*.safetensors as the release gives them: fp32 or bf16),
//each converted to bf16 into a pinned host image (biases, norms and modulation in fp32) of one layout; one device copy of
//that layout, expert 0 in it (wan_use switches)
//  in: dirs — the experts (T2V-A14B: high noise, low noise); device; max_tokens — the largest latent of a call in patches
//      (F x H/2 x W/2); out (out); share — an open instance (another GPU) whose host images this one copies from instead of
//      reading the files again (it must stay open while this one is; NULL: read them); loras — per expert a LoRA file
//      (<name>.lora_down.weight, .lora_up.weight, .alpha as the Wan2.2-Lightning release gives them) merged into the fp32
//      weights before the bf16 rounding, or empty (none; ignored with share); attn_i8 — the self-attention with int8 Q K^T
//      (qml_gen_attn, SageAttention's way) instead of cuDNN's SDPA in f16
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_open(const std::vector<std::string> & dirs, int device, uint32_t max_tokens, wan_dit ** out, const wan_dit * share = nullptr,
                     const std::vector<std::string> & loras = {}, bool attn_i8 = false);

//------------------------------------------------------------
//Func : wan_use
//expert k's weights onto the device (a copy of its pinned host image; nothing when it is there already)
//  in: m; k
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_use(wan_dit * m, uint32_t k);

//------------------------------------------------------------
//Func : wan_close
//  in: m (or NULL)
// out: none
//------------------------------------------------------------
void wan_close(wan_dit * m);

//------------------------------------------------------------
//Func : wan_forward
//the expert on the device's prediction for one latent: x [16][F][H][W] fp32 (device), timestep t (0 .. 1000), the text
//context of the prompt (the text encoder's rows, n_ctx x 4096 values of bf16 as fp32, host; padded with zero rows to 512 as
//the reference does) -> out [16][F][H][W] fp32 (device). The cross-attention keys and values of the last two contexts are
//kept per expert and made again only for another context
//  in: m; x; F, H, W (H, W even); t; ctx; n_ctx (1 .. 512); out
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_forward(wan_dit * m, const float * x, uint32_t F, uint32_t H, uint32_t W, float t, const float * ctx, uint32_t n_ctx, float * out);

//------------------------------------------------------------
//Func : wan_sample
//the T2V sampling loop of the reference (WanT2V.generate with FlowUniPCMultistepScheduler: bh2, order 2, x0 prediction, lower
//order at the end; sigmas from fp32(0.999) to 0 shifted, timesteps truncated): per step the expert by the timestep (high noise,
//expert 0, from boundary x 1000 on; low noise, expert 1, below), the prompt and the negative prompt passes, guidance
//uncond + g (cond - uncond) with guide_hi / guide_lo, the UniPC corrector and predictor on the host in fp32. With two instances
//(two GPUs) the prompt pass runs on the first and the negative prompt's on the second at the same time
//  in: ms — one or two instances (experts 0 high, 1 low); latent [16][F][H][W] (host: the initial noise in, the final latent out); F, H, W; cond, n_cond;
//      null, n_null — the negative prompt's context; steps; shift; guide_hi, guide_lo; boundary (0.875); step_s (out, or NULL) —
//      seconds of each step
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_sample(const std::vector<wan_dit *> & ms, float * latent, uint32_t F, uint32_t H, uint32_t W, const float * cond, uint32_t n_cond,
                       const float * null, uint32_t n_null, uint32_t steps, float shift, float guide_hi, float guide_lo, float boundary,
                       std::vector<double> * step_s);

//------------------------------------------------------------
//Func : wan_sample_euler
//the T2V sampling loop of the step-distilled release (Wan2.2-Lightning WanT2V.generate, sample_solver euler, guidance 1: the
//prompt pass only): sigmas np.linspace(1000, 0, steps + 1) / 1000 shifted (fp32), per step the expert by the timestep
//(boundary as wan_sample), x + (sigma_next - sigma) v on the host in fp32. With two instances (two GPUs) every pass is split:
//each GPU computes half of the patches (rows), and before each block's self-attention the two send each other their K / V
//rows (PCIe peer copies) so that each half attends to all keys
//  in: ms — one or two instances; latent (initial noise in, final latent out); F, H, W; cond, n_cond; steps (4); shift (5);
//      boundary (0.875); step_s (out, or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string wan_sample_euler(const std::vector<wan_dit *> & ms, float * latent, uint32_t F, uint32_t H, uint32_t W, const float * cond, uint32_t n_cond,
                             uint32_t steps, float shift, float boundary, std::vector<double> * step_s);

//------------------------------------------------------------
//Func : wan_weights
//an expert folder's weights in the layout wan_open keeps (weights bf16 [n][k], rounded from the release's fp32 to nearest even;
//biases, norms and modulation fp32), for the general weight image writer (qml_weight_image_write, model/
//qml_model_load.h): wan_open reads <dir>/model.qimg instead of the safetensors when it is there (and merges a LoRA into the
//bf16 weights). qml_convert uses it (exported for it)
//  in: dir — the expert folder (config.json, safetensors); lora — a LoRA file as Wan2.2-Lightning gives it, merged into the fp32
//      values before the bf16 rounding (as wan_open from the safetensors), and recorded as QML_WEIGHT_IMAGE_ADAPTER; or "";
//      table (out) — each tensor's name, dtype, [n][k] / [n], layer and its place in bytes (file_offset); bytes (out);
//      fingerprint (out) — SHA-256 of config.json and the table
// out: empty, or what failed
//------------------------------------------------------------
QML_API std::string wan_weights(const std::string & dir, const std::string & lora, std::vector<qml_tensor_desc_t> & table, std::vector<uint8_t> & bytes,
                                uint8_t fingerprint[32]);

#endif // QML_GEN_WAN_H
