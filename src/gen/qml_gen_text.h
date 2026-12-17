// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_text.h — the text encoders of the video models, by the folder's kind. Kind umt5: Wan2.2's (umT5-XXL encoder: 24 layers, width 4096, 64 heads of 64, gated GELU
// FFN 10240, a relative position bias per layer, no attention scale) on the engine's kernels. The prompt
// cleaned as the reference does (HTML entities, white space; not ftfy's mojibake repair), tokenized by qml_ugm from the
// release's tokenizer.json (</s> at the end, at most 512), padded to 512 rows with a mask. The layers' bf16 weights stay in a
// pinned host image and go to the GPU one layer at a time (about 1 GB of device memory beside the DiT). The reference's bf16
// roundings: every linear output, the RMS norms, the scores, the softmax output, GELU op by op, the residual adds.
// Kind qwen3vl: MiniMax-H3's conditioner, Qwen3-VL-32B's language model to layer 50 (hidden_states[50], before the final norm),
// the prompt as it is (no chat template, no special tokens; at most 1024 tokens), tokenized by the engine's tokenizer from the
// folder's tokenizer.json (model/spec/qwen3vl.json). Its 50 layers in a pinned host image (about 49 GB), two layer images
// (about 2 GB) on the GPU only during an encode: the next layer's copy runs beside the kernels of this one.
//
// Thread safety: one call at a time per text_enc.
#ifndef QML_GEN_TEXT_H
#define QML_GEN_TEXT_H
#include <stdint.h>
#include <string>
#include <vector>

struct text_enc;   // opaque
//------------------------------------------------------------
//Type : text_image_t — an image of a presentation: [height][width][3] bytes, sides multiples of 32 (the caller resized it as the
//pipeline does)
//------------------------------------------------------------
struct text_image_t
{
    const uint8_t * rgb = nullptr;
    uint32_t        width = 0, height = 0;
};

//------------------------------------------------------------
//Func : text_open
//  in: dir — the text encoder folder (UMT5EncoderModel or Qwen3VLForConditionalGeneration safetensors, bf16); tokenizer —
//      tokenizer.json (kind umt5; kind qwen3vl reads the folder's own); device; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string text_open(const std::string & dir, const std::string & tokenizer, int device, text_enc ** out);

//------------------------------------------------------------
//Func : text_close
//  in: t (or NULL)
// out: none
//------------------------------------------------------------
void text_close(text_enc * t);

//------------------------------------------------------------
//Func : text_encode
//the contexts of up to two prompts in one pass (kind qwen3vl: one): per prompt its rows (umt5: tokens with </s>) x 4096 values
//(qwen3vl: x 5120) of bf16 as fp32, the form wan_forward / dit_forward take
//  in: t; prompts (1 or 2); out (out) — per prompt [rows][4096]; ids (out, or NULL) — per prompt its token ids
// out: empty, or what failed
//------------------------------------------------------------
std::string text_encode(text_enc * t, const std::vector<std::string> & prompts, std::vector<std::vector<float>> & out,
                        std::vector<std::vector<int32_t>> * ids);

//------------------------------------------------------------
//Func : text_encode_images
//kind qwen3vl: MiniMax-H3's presentation of images (ref2va's references, fl2va's keyframes) and a prompt, its rows after layer 50
//  in: t; prompt; images; out (out) — [rows][5120]; ids (out) — the rows' token ids; tags (out) — per row 1 text, 0 an image's
//      vision block (MiniMax-H3's modality tags)
// out: empty, or what failed
//------------------------------------------------------------
std::string text_encode_images(text_enc * t, const std::string & prompt, const std::vector<text_image_t> & images, std::vector<float> & out,
                               std::vector<int32_t> & ids, std::vector<uint8_t> & tags);
#endif // QML_GEN_TEXT_H
