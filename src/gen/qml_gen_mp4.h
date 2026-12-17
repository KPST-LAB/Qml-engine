// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_mp4.h — video frames to an MP4 file on the GPU's hardware encoder: H.264 (High profile, no B frames) by
// NVENC through the driver's libnvidia-encode.so.1 (loaded at run time; API header third_party/nvenc/nvEncodeAPI.h); on a device
// without NVENC (H200 / H100) by OpenH264 on the host (libopenh264.so loaded at run time; API headers third_party/openh264). The MP4
// boxes written here (ftyp, mdat, moov with one video track and, when given, an AAC audio track: libavcodec's AAC encoder, built in
// when CMake finds libavcodec). Internal to the engine.
#ifndef QML_GEN_MP4_H
#define QML_GEN_MP4_H
#include <stdint.h>
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : mp4_audio_t — a soundtrack for mp4_encode: planar float PCM in -1 .. 1, encoded as AAC-LC (libavcodec's encoder)
//------------------------------------------------------------
struct mp4_audio_t
{
    const float * pcm = nullptr;     // [channels][samples]
    uint32_t      channels = 0;      // 1 or 2
    uint32_t      samples = 0;       // a channel
    uint32_t      rate = 0;          // Hz
    uint32_t      bitrate = 0;       // bits a second (0: 96,000 a channel)
};

//------------------------------------------------------------
//Func : mp4_encode
//  in: rgb — n frames of h rows of w RGB bytes; n; w, h (even); fps; qp — the constant quantizer (lower: larger and closer,
//      18 .. 28 typical); device — the CUDA device whose encoder runs it; out (out) — the MP4 file's bytes; audio — a second
//      track (AAC-LC in an mp4a sample entry, the encoder's priming samples cut by an edit list), or NULL; a build without
//      libavcodec refuses it
// out: empty, or what failed
//------------------------------------------------------------
std::string mp4_encode(const std::vector<uint8_t> & rgb, uint32_t n, uint32_t w, uint32_t h, uint32_t fps, uint32_t qp, int device, std::string & out,
                       const mp4_audio_t * audio = nullptr);

#endif // QML_GEN_MP4_H
