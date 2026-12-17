// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/vision/qml_vision.h — image understanding: the vision encoder and projector
//
// Loads an mmproj GGUF as llama.cpp distributes it (general.architecture "clip") onto a CUDA device (the qml kernels) and
// turns one image into the embedding rows the language model takes in place of tokens. One ViT encoder
// (model/vision/qml_vision_vit.h) whose kind (clip.projector_type) picks its parts:
//   gemma3 (SigLIP): the image scaled into the fixed square with its aspect kept, centered on black (as llama.cpp; Pillow
//     bilinear), 4 x 4 average pooling, RMSNorm x soft_emb_norm, input projection: 256 rows (qml_vision_preprocess);
//   gemma4v (Gemma 4): any size, 70 to 1120 rows, one per 3 x 3 group of 16 x 16 patches;
//   qwen2vl_merger / qwen2.5vl_merger / qwen3vl_merger (Qwen2-VL, Qwen2.5-VL, Qwen3-VL / Qwen3.5): any size, 8 to 4096 rows,
//     one per 2 x 2 group of 14 x 14 (16 x 16 for qwen3vl) patches;
//   pixtral: any size, 8 to 1024 patches, a row per 16 x 16 patch and an [IMG_BREAK] row between patch rows;
//   internvl: tiles of 448 x 448 (the image cut into a grid of 1 .. 12 tiles when larger, then the whole image), 256 rows each;
//   mlp (LLaVA-1.5): 336 x 336, 576 rows;
//   idefics3 (SmolVLM): the gemma3 SigLIP blocks, pixel shuffle and fc; tiles of image_size (the image fitted into the grid of
//     its sides rounded to tiles, then the whole image), 81 rows each (SmolVLM2-2.2B) with text between them (qml_vision_image_tiles).
// Checked against llama.cpp libmtmd on the same image.
//
// Thread safety: one encode at a time per encoder (serialized inside).

#ifndef QML_VISION_H
#define QML_VISION_H

#include "model/backend/qml_backend.h"

QML_EXTERN_C_BEGIN

typedef struct qml_vision qml_vision_t; // opaque

//------------------------------------------------------------
//Type : qml_vision_info_t — what one image becomes
//------------------------------------------------------------
typedef struct
{
    uint32_t image_size;   // square side the image is resized to (pixels); 0: the size follows the image (Qwen)
    uint32_t patch_size;   // pixels per patch side
    uint32_t n_rows;       // embedding rows per image; 0: they follow the image (qml_vision_image_rows)
    uint32_t n_embd;       // width of a row (the language model's embedding width)
    uint32_t n_deepstack;  // deepstack parts after a row's n_embd values (Qwen3-VL: part 1 + k goes to the language model's layer k;
                           // appended 2026-11-06), 0 = none
    const char * projector; // clip.projector_type of the file (the language model's image marks follow it, as llama.cpp mtmd;
                           // appended 2026-11-10), valid while the encoder lives
} qml_vision_info_t;

//------------------------------------------------------------
//Func : qml_vision_create
//  in: path — mmproj GGUF (general.architecture "clip", clip.projector_type "gemma3", "gemma4v", "idefics3", "internvl", "mlp",
//      "pixtral", "qwen2vl_merger", "qwen2.5vl_merger" or "qwen3vl_merger")
//  in: be — backend the weights go to (a CUDA backend: the qml kernels on its device); out (out) — encoder
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_UNSUPPORTED (another projector, or a backend other than CUDA), QML_ERR_FORMAT,
//      QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_vision_create(const char * path, qml_backend_t * be, qml_vision_t ** out);

//------------------------------------------------------------
//Func : qml_vision_destroy
//  in: v — encoder (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_vision_destroy(qml_vision_t * v);

//------------------------------------------------------------
//Func : qml_vision_get_info
//  in: v; out (out)
// out: none
//------------------------------------------------------------
QML_API void qml_vision_get_info(const qml_vision_t * v, qml_vision_info_t * out);

//------------------------------------------------------------
//Func : qml_vision_preprocess
//the encoder's input of one image: decoded (JPEG, PNG, BMP, GIF: first frame), resized, normalized; planes R, G, B of
//image_size x image_size floats each (the fixed-size kind: gemma3; QML_ERR_UNSUPPORTED for qwen3vl_merger)
//  in: v; data, n — image file bytes; out (out) — 3 x image_size x image_size floats
//  in: w_out, h_out (out, may be NULL) — the decoded image's size
// out: QML_OK, QML_ERR_FORMAT (not an image)
//------------------------------------------------------------
qml_status_t qml_vision_preprocess(const qml_vision_t * v, const uint8_t * data, size_t n, float * out, uint32_t * w_out,
                                   uint32_t * h_out);

//------------------------------------------------------------
//Func : qml_vision_image_rows
//the rows one image becomes, as a grid: nx columns by ny rows (row-major in qml_vision_encode's output)
//  in: v; data, n — image file bytes; nx, ny (out)
// out: QML_OK, QML_ERR_FORMAT (not an image)
//------------------------------------------------------------
QML_API qml_status_t qml_vision_image_rows(const qml_vision_t * v, const uint8_t * data, size_t n, uint32_t * nx, uint32_t * ny);

//------------------------------------------------------------
//Func : qml_vision_image_tiles
//the tile grid of an image whose tiles the language model takes apart, text between them (idefics3: gx x gy tiles row-major,
//then the whole image; each tile's rows are qml_vision_image_rows' nx / (gx gy + 1))
//  in: v; data, n — image file bytes; gx, gy (out) — 0 x 0 for the other kinds (the rows as one block)
// out: QML_OK, QML_ERR_FORMAT (not an image)
//------------------------------------------------------------
QML_API qml_status_t qml_vision_image_tiles(const qml_vision_t * v, const uint8_t * data, size_t n, uint32_t * gx, uint32_t * gy);

//------------------------------------------------------------
//Func : qml_vision_set_video
//a video's frames on a kind whose rows follow the image's size and that has no frame merging of its own (gemma4v ...):
//the frames of one attachment (qml_vision_image_frames' form) are encoded one by one, each resized to at most rows_max
//rows (the model's media spec: Gemma 4 gives a frame 70 rows, an image up to 1120). qml_vision_image_frames then gives a
//block per frame and qml_vision_image_rows one frame's grid. Not set (0): such an attachment is read as one image
//  in: v; rows_max — rows per frame, 0 = off
// out: none
//------------------------------------------------------------
QML_API void qml_vision_set_video(qml_vision_t * v, uint32_t rows_max);

//------------------------------------------------------------
//Func : qml_vision_image_frames
//the frame pairs of a video's frames in one attachment (qwen3vl: PNG files of one size back to back, each with its time in
//seconds in a tEXt chunk "Frame Time"; the server's video decode stores a video so): pair t is frames 2t and 2t + 1 (the last
//frame twice when their count is odd), its time the mean of its frames' (as the HF Qwen3-VL processor); a kind of
//qml_vision_set_video: a block per frame, its time the frame's. qml_vision_image_rows
//gives one pair's grid; qml_vision_encode writes the pairs' rows one pair after the other
//  in: v; data, n — attachment bytes; cap — places of times; times (out) — seconds of the first min(cap, pairs) pairs;
//      pairs (out) — 0: an image (always on the other kinds)
// out: QML_OK
//------------------------------------------------------------
QML_API qml_status_t qml_vision_image_frames(const qml_vision_t * v, const uint8_t * data, size_t n, uint32_t cap, double * times, uint32_t * pairs);

//------------------------------------------------------------
//Func : qml_vision_encode
//  in: v; data, n — image file bytes; out (out) — nx * ny (qml_vision_image_rows) x (1 + n_deepstack) n_embd floats, row-major
//      (a video's frames: so many per frame pair, qml_vision_image_frames)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_NO_MEMORY, QML_ERR_IO (compute)
//------------------------------------------------------------
QML_API qml_status_t qml_vision_encode(qml_vision_t * v, const uint8_t * data, size_t n, float * out);

//------------------------------------------------------------
//Func : qml_vision_unload
//the encoder's device memory freed (weights, plans, buffers); the sizes stay (qml_vision_get_info, qml_vision_image_*), and
//each qml_vision_encode after it loads the encoder from the file again, which stays on the device until the next unload
//(the expert cache lends that memory: qml_serve --expert-host)
//  in: v
// out: none
//------------------------------------------------------------
QML_API void qml_vision_unload(qml_vision_t * v);

QML_EXTERN_C_END

#endif // QML_VISION_H
