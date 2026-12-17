// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_mp4.cpp — NVENC H.264 (a device without it: OpenH264 on the host, h264_host) and the MP4 boxes (qml_gen_mp4.h). One encoder session per call on the device's
// primary CUDA context; frames go through one host input buffer (ABGR: bytes R, G, B, A) and come back one access unit each
// (no B frames, no lookahead: one in, one out). The Annex-B output is split at its start codes: the SPS and PPS go into the
// avcC box, every other NAL unit into the sample with a 4-byte length.
#include "gen/qml_gen_mp4.h"
#include "nvenc/nvEncodeAPI.h"
#include "openh264/codec_api.h"
#include "qml/qml_platform.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#ifdef QML_GEN_AAC
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
}
#endif

#include <algorithm>
#include <thread>
#include <cstring>

namespace
{
//------------------------------------------------------------
//Func : put32 / put16 / put8 / put_str
//big-endian fields of an MP4 box
//  in: s; v
// out: none
//------------------------------------------------------------
void put32(std::string & s, uint32_t v)
{
    s += QML_CAST(char, v >> 24), s += QML_CAST(char, (v >> 16) & 0xFF), s += QML_CAST(char, (v >> 8) & 0xFF), s += QML_CAST(char, v & 0xFF);
}
void put16(std::string & s, uint32_t v)
{
    s += QML_CAST(char, (v >> 8) & 0xFF), s += QML_CAST(char, v & 0xFF);
}
void put8(std::string & s, uint32_t v)
{
    s += QML_CAST(char, v & 0xFF);
}

//------------------------------------------------------------
//Func : box
//a box: its size, type and body
//  in: type (4 characters); body
// out: the box
//------------------------------------------------------------
std::string box(const char * type, const std::string & body)
{
    std::string b;
    put32(b, QML_CAST(uint32_t, 8 + body.size()));
    b.append(type, 4);
    return b + body;
}

//------------------------------------------------------------
//Func : full
//a full box's version and flags, then the body
//  in: version; flags; body
// out: the body with its 4-byte prefix
//------------------------------------------------------------
std::string full(uint32_t version, uint32_t flags, const std::string & body)
{
    std::string b;
    put32(b, (version << 24) | flags);
    return b + body;
}

//------------------------------------------------------------
//Func : nal_units
//the NAL units of an Annex-B stream (start codes 00 00 01 or 00 00 00 01 removed)
//  in: p, n
// out: the units
//------------------------------------------------------------
std::vector<std::string> nal_units(const uint8_t * p, size_t n)
{
    std::vector<std::string> u;
    size_t i = 0, start = std::string::npos;
    while (i + 2 < n)
    {
        if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1)
        {
            if (start != std::string::npos)
            {
                size_t end = i;
                while (end > start && p[end - 1] == 0)
                    end--;
                u.emplace_back(QML_PTR_CAST(const char *, p + start), end - start);
            }
            i += 3, start = i;
        }
        else
            i++;
    }
    if (start != std::string::npos && start < n)
        u.emplace_back(QML_PTR_CAST(const char *, p + start), n - start);
    return u;
}

//------------------------------------------------------------
//Func : matrix
//the unity matrix of mvhd / tkhd
//  in: s
// out: none
//------------------------------------------------------------
void matrix(std::string & s)
{
    const uint32_t m[9] = { 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000 };
    for (uint32_t v : m)
        put32(s, v);
}

//------------------------------------------------------------
//Type : aac_t — an encoded soundtrack: AudioSpecificConfig, the access units (1,024 samples each), the encoder's priming
//------------------------------------------------------------
struct aac_t
{
    std::string              asc;
    std::vector<std::string> units;
    uint32_t                 rate = 0, channels = 0, samples = 0, delay = 0, bitrate = 0;
};

//------------------------------------------------------------
//Func : aac_encode
//planar float PCM to AAC-LC access units with libavcodec's AAC encoder
//  in: a; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string aac_encode(const mp4_audio_t & a, aac_t & out)
{
#ifdef QML_GEN_AAC
    const AVCodec * c = avcodec_find_encoder(AV_CODEC_ID_AAC);
    AVCodecContext * x = c ? avcodec_alloc_context3(c) : nullptr;
    if (!x)
        return "no AAC encoder in libavcodec";
    x->sample_fmt = AV_SAMPLE_FMT_FLTP, x->sample_rate = QML_CAST(int, a.rate), x->bit_rate = a.bitrate ? a.bitrate : 96000 * a.channels;
    x->profile = AV_PROFILE_AAC_LOW, x->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    av_channel_layout_default(&x->ch_layout, QML_CAST(int, a.channels));
    std::string why;
    AVFrame * f = nullptr;
    AVPacket * pk = av_packet_alloc();
    if (avcodec_open2(x, c, nullptr) < 0 || !pk)
        why = "AAC encoder open";
    else
    {
        out.asc.assign(QML_PTR_CAST(const char *, x->extradata), QML_CAST(size_t, x->extradata_size));
        out.rate = a.rate, out.channels = a.channels, out.samples = a.samples, out.delay = QML_CAST(uint32_t, x->initial_padding);
        out.bitrate = QML_CAST(uint32_t, x->bit_rate);
        const uint32_t fs = QML_CAST(uint32_t, x->frame_size);
        f = av_frame_alloc();
        auto drain = [&]() {
            int r;
            while ((r = avcodec_receive_packet(x, pk)) == 0)
            {
                out.units.emplace_back(QML_PTR_CAST(const char *, pk->data), QML_CAST(size_t, pk->size));
                av_packet_unref(pk);
            }
            return r == AVERROR(EAGAIN) || r == AVERROR_EOF;
        };
        for (uint32_t s0 = 0; why.empty() && s0 < a.samples; s0 += fs)
        {
            f->nb_samples = QML_CAST(int, fs), f->format = AV_SAMPLE_FMT_FLTP, f->sample_rate = x->sample_rate, f->pts = s0;
            if (av_channel_layout_copy(&f->ch_layout, &x->ch_layout) < 0 || av_frame_get_buffer(f, 0) < 0)
            {
                why = "AAC frame";
                break;
            }
            const uint32_t take = std::min(fs, a.samples - s0);
            for (uint32_t ch = 0; ch < a.channels; ch++)
            {
                float * d = QML_PTR_CAST(float *, f->data[ch]);
                memcpy(d, a.pcm + QML_CAST(size_t, ch) * a.samples + s0, take * 4);
                memset(d + take, 0, (fs - take) * 4);
            }
            if (avcodec_send_frame(x, f) < 0 || !drain())
                why = "AAC encode";
            av_frame_unref(f);
        }
        if (why.empty() && (avcodec_send_frame(x, nullptr) < 0 || !drain()))
            why = "AAC flush";
    }
    av_frame_free(&f);
    av_packet_free(&pk);
    avcodec_free_context(&x);
    return why;
#else
    (void) a, (void) out;
    return "this build has no AAC encoder (libavcodec not found by CMake)";
#endif
}

//------------------------------------------------------------
//Func : desc
//an MPEG-4 descriptor (ISO/IEC 14496-1): tag, size (one byte under 128, else four), body
//  in: tag; body
// out: the descriptor's bytes
//------------------------------------------------------------
std::string desc(uint32_t tag, const std::string & body)
{
    std::string s;
    put8(s, tag);
    const uint32_t n = QML_CAST(uint32_t, body.size());
    if (n < 128)
        put8(s, n);
    else
        put8(s, 0x80 | ((n >> 21) & 0x7F)), put8(s, 0x80 | ((n >> 14) & 0x7F)), put8(s, 0x80 | ((n >> 7) & 0x7F)), put8(s, n & 0x7F);
    return s + body;
}

//------------------------------------------------------------
//Func : audio_trak
//the AAC track: tkhd, edts (the priming samples cut), mdia (mdhd, hdlr soun, smhd, stbl with mp4a / esds)
//  in: a; data_at — its access units' offset in the file
// out: the trak box's body
//------------------------------------------------------------
std::string audio_trak(const aac_t & a, uint32_t data_at)
{
    const uint32_t nu = QML_CAST(uint32_t, a.units.size()), dur_ms = QML_CAST(uint32_t, QML_CAST(uint64_t, a.samples) * 1000 / a.rate);
    std::string tkhd;
    put32(tkhd, 0), put32(tkhd, 0), put32(tkhd, 2), put32(tkhd, 0), put32(tkhd, dur_ms), put32(tkhd, 0), put32(tkhd, 0), put16(tkhd, 0), put16(tkhd, 1),
        put16(tkhd, 0x0100), put16(tkhd, 0);
    matrix(tkhd);
    put32(tkhd, 0), put32(tkhd, 0);
    std::string elst;
    put32(elst, 1), put32(elst, dur_ms), put32(elst, a.delay), put32(elst, 0x00010000);
    std::string mdhd;
    put32(mdhd, 0), put32(mdhd, 0), put32(mdhd, a.rate), put32(mdhd, nu * 1024), put16(mdhd, 0x55C4), put16(mdhd, 0);
    std::string hdlr;
    put32(hdlr, 0), hdlr.append("soun", 4), put32(hdlr, 0), put32(hdlr, 0), put32(hdlr, 0), hdlr.append("SoundHandler", 13);
    std::string smhd;
    put16(smhd, 0), put16(smhd, 0);
    std::string dref;
    put32(dref, 1), dref += box("url ", full(0, 1, ""));
    uint32_t maxu = 0;
    for (const std::string & u : a.units)
        maxu = std::max(maxu, QML_CAST(uint32_t, u.size()));
    std::string dcd;
    put8(dcd, 0x40), put8(dcd, 0x15), put8(dcd, (maxu >> 16) & 0xFF), put16(dcd, maxu & 0xFFFF), put32(dcd, a.bitrate), put32(dcd, a.bitrate);
    std::string sl;
    put8(sl, 0x02);
    std::string es;
    put16(es, 0), put8(es, 0);
    es += desc(0x04, dcd + desc(0x05, a.asc)) + desc(0x06, sl);
    std::string mp4a;
    for (int i = 0; i < 6; i++)
        put8(mp4a, 0);
    put16(mp4a, 1), put32(mp4a, 0), put32(mp4a, 0), put16(mp4a, a.channels), put16(mp4a, 16), put16(mp4a, 0), put16(mp4a, 0), put32(mp4a, a.rate << 16);
    mp4a += box("esds", full(0, 0, desc(0x03, es)));
    std::string stsd, stts, stsc, stsz, stco;
    put32(stsd, 1), stsd += box("mp4a", mp4a);
    put32(stts, 1), put32(stts, nu), put32(stts, 1024);
    put32(stsc, 1), put32(stsc, 1), put32(stsc, nu), put32(stsc, 1);
    put32(stsz, 0), put32(stsz, nu);
    for (const std::string & u : a.units)
        put32(stsz, QML_CAST(uint32_t, u.size()));
    put32(stco, 1), put32(stco, data_at);
    const std::string stbl = box("stsd", full(0, 0, stsd)) + box("stts", full(0, 0, stts)) + box("stsc", full(0, 0, stsc)) + box("stsz", full(0, 0, stsz)) +
                             box("stco", full(0, 0, stco));
    const std::string minf = box("smhd", full(0, 0, smhd)) + box("dinf", box("dref", full(0, 0, dref))) + box("stbl", stbl);
    const std::string mdia = box("mdhd", full(0, 0, mdhd)) + box("hdlr", full(0, 0, hdlr)) + box("minf", minf);
    return box("tkhd", full(0, 3, tkhd)) + box("edts", box("elst", full(0, 0, elst))) + box("mdia", mdia);
}

//------------------------------------------------------------
//Func : mp4_file
//the MP4 file of one H.264 track and an optional AAC track: ftyp, mdat (the video samples, then the audio units), moov
//  in: samples; sync — per sample 1 when an IDR; sps, pps; w, h; fps; aac (or NULL)
// out: the file's bytes
//------------------------------------------------------------
std::string mp4_file(const std::vector<std::string> & samples, const std::vector<uint8_t> & sync, const std::string & sps, const std::string & pps, uint32_t w,
                     uint32_t h, uint32_t fps, const aac_t * aac)
{
    const uint32_t n = QML_CAST(uint32_t, samples.size());
    std::string ftyp;
    ftyp.append("isom", 4), put32(ftyp, 512), ftyp.append("isomiso2avc1mp41", 16);
    std::string out = box("ftyp", ftyp);
    std::string md;
    for (const std::string & s : samples)
        md += s;
    const uint32_t data_at = QML_CAST(uint32_t, out.size() + 8), audio_at = QML_CAST(uint32_t, data_at + md.size());
    if (aac)
        for (const std::string & u : aac->units)
            md += u;
    out += box("mdat", md);
    // moov
    std::string mvhd;
    const uint32_t vdur = QML_CAST(uint32_t, QML_CAST(uint64_t, n) * 1000 / fps), adur = aac ? QML_CAST(uint32_t, QML_CAST(uint64_t, aac->samples) * 1000 / aac->rate) : 0;
    put32(mvhd, 0), put32(mvhd, 0), put32(mvhd, 1000), put32(mvhd, std::max(vdur, adur)), put32(mvhd, 0x00010000), put16(mvhd, 0x0100),
        put16(mvhd, 0), put32(mvhd, 0), put32(mvhd, 0);
    matrix(mvhd);
    for (int i = 0; i < 6; i++)
        put32(mvhd, 0);
    put32(mvhd, aac ? 3 : 2);
    std::string tkhd;
    put32(tkhd, 0), put32(tkhd, 0), put32(tkhd, 1), put32(tkhd, 0), put32(tkhd, QML_CAST(uint32_t, QML_CAST(uint64_t, n) * 1000 / fps)), put32(tkhd, 0),
        put32(tkhd, 0), put16(tkhd, 0), put16(tkhd, 0), put16(tkhd, 0), put16(tkhd, 0);
    matrix(tkhd);
    put32(tkhd, w << 16), put32(tkhd, h << 16);
    std::string mdhd;
    put32(mdhd, 0), put32(mdhd, 0), put32(mdhd, fps), put32(mdhd, n), put16(mdhd, 0x55C4), put16(mdhd, 0);   // language "und"
    std::string hdlr;
    put32(hdlr, 0), hdlr.append("vide", 4), put32(hdlr, 0), put32(hdlr, 0), put32(hdlr, 0), hdlr.append("VideoHandler", 13);
    std::string vmhd;
    put16(vmhd, 0), put16(vmhd, 0), put16(vmhd, 0), put16(vmhd, 0);
    std::string dref;
    put32(dref, 1), dref += box("url ", full(0, 1, ""));
    // avcC (High profile: chroma 4:2:0, 8-bit)
    std::string avcc;
    put8(avcc, 1), put8(avcc, QML_CAST(uint8_t, sps[1])), put8(avcc, QML_CAST(uint8_t, sps[2])), put8(avcc, QML_CAST(uint8_t, sps[3])), put8(avcc, 0xFF), put8(avcc, 0xE1);
    put16(avcc, QML_CAST(uint32_t, sps.size())), avcc += sps, put8(avcc, 1), put16(avcc, QML_CAST(uint32_t, pps.size())), avcc += pps;
    if (QML_CAST(uint8_t, sps[1]) >= 100)
        put8(avcc, 0xFD), put8(avcc, 0xF8), put8(avcc, 0xF8), put8(avcc, 0);
    std::string avc1;
    for (int i = 0; i < 6; i++)
        put8(avc1, 0);
    put16(avc1, 1), put16(avc1, 0), put16(avc1, 0), put32(avc1, 0), put32(avc1, 0), put32(avc1, 0), put16(avc1, w), put16(avc1, h), put32(avc1, 0x00480000),
        put32(avc1, 0x00480000), put32(avc1, 0), put16(avc1, 1);
    for (int i = 0; i < 32; i++)
        put8(avc1, 0);
    put16(avc1, 0x0018), put16(avc1, 0xFFFF);
    avc1 += box("avcC", avcc);
    std::string stsd, stts, stss, stsc, stsz, stco;
    put32(stsd, 1), stsd += box("avc1", avc1);
    put32(stts, 1), put32(stts, n), put32(stts, 1);
    uint32_t ns = 0;
    std::string sl;
    for (uint32_t i = 0; i < n; i++)
        if (sync[i])
            put32(sl, i + 1), ns++;
    put32(stss, ns), stss += sl;
    put32(stsc, 1), put32(stsc, 1), put32(stsc, n), put32(stsc, 1);
    put32(stsz, 0), put32(stsz, n);
    for (const std::string & s : samples)
        put32(stsz, QML_CAST(uint32_t, s.size()));
    put32(stco, 1), put32(stco, data_at);
    const std::string stbl = box("stsd", full(0, 0, stsd)) + box("stts", full(0, 0, stts)) + box("stss", full(0, 0, stss)) + box("stsc", full(0, 0, stsc)) +
                             box("stsz", full(0, 0, stsz)) + box("stco", full(0, 0, stco));
    const std::string minf = box("vmhd", full(0, 1, vmhd)) + box("dinf", box("dref", full(0, 0, dref))) + box("stbl", stbl);
    const std::string mdia = box("mdhd", full(0, 0, mdhd)) + box("hdlr", full(0, 0, hdlr)) + box("minf", minf);
    const std::string trak = box("tkhd", full(0, 3, tkhd)) + box("mdia", mdia);
    out += box("moov", box("mvhd", full(0, 0, mvhd)) + box("trak", trak) + (aac ? box("trak", audio_trak(*aac, audio_at)) : std::string()));
    return out;
}

//------------------------------------------------------------
//Func : take_unit
//one access unit (Annex-B) into a sample: its SPS / PPS kept apart, access unit delimiters dropped, every other NAL unit with a
//4-byte length
//  in: p, n — the unit's bytes; samples, sync, sps, pps (in / out)
// out: none
//------------------------------------------------------------
void take_unit(const uint8_t * p, size_t n, std::vector<std::string> & samples, std::vector<uint8_t> & sync, std::string & sps, std::string & pps)
{
    std::string s;
    bool idr = false;
    for (const std::string & u : nal_units(p, n))
    {
        const int t = u.empty() ? 0 : (QML_CAST(uint8_t, u[0]) & 0x1F);
        if (t == 7)
            sps = u;
        else if (t == 8)
            pps = u;
        else if (t != 9)
        {
            put32(s, QML_CAST(uint32_t, u.size()));
            s += u;
            idr = idr || t == 5;
        }
    }
    samples.push_back(s), sync.push_back(idr ? 1 : 0);
}

//------------------------------------------------------------
//Func : h264_host
//the frames as H.264 by OpenH264 on the host (Cisco's library libopenh264.so, loaded at run time; API header
//third_party/openh264): for devices without NVENC (H200 / H100). High profile (CABAC), no frame skipped, the constant
//quantizer of the call, an IDR every 2 s as the NVENC path; up to 8 slices a picture, a host thread each; RGB to I420 by BT.601
//limited range, the frames on up to 16 host threads first (H200, 124 frames of 960 x 544: 1.6 s with one thread and slice)
//  in: rgb; n; w, h; fps; qp; samples, sync, sps, pps (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string h264_host(const std::vector<uint8_t> & rgb, uint32_t n, uint32_t w, uint32_t h, uint32_t fps, uint32_t qp, std::vector<std::string> & samples,
                      std::vector<uint8_t> & sync, std::string & sps, std::string & pps)
{
    void * lib = nullptr;
    for (const char * name : { "libopenh264.so.8", "libopenh264.so.7", "libopenh264.so" })
        if (!lib)
            lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        return "libopenh264.so (OpenH264, the host H.264 encoder of a device without NVENC)";
    typedef int (*create_fn)(ISVCEncoder **);
    typedef void (*destroy_fn)(ISVCEncoder *);
    const create_fn create = QML_PTR_CAST(create_fn, dlsym(lib, "WelsCreateSVCEncoder"));
    const destroy_fn destroy = QML_PTR_CAST(destroy_fn, dlsym(lib, "WelsDestroySVCEncoder"));
    ISVCEncoder * enc = nullptr;
    std::string why;
    if (!create || !destroy || create(&enc) != 0 || !enc)
        why = "WelsCreateSVCEncoder", enc = nullptr;
    // slices of a picture on host threads (up to 8, a slice at least 4 macroblock rows)
    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency()), n_slice = std::max(1u, std::min({ 8u, hw, h / 64 }));
    SEncParamExt ep;
    if (why.empty() && enc->GetDefaultParams(&ep) != 0)
        why = "OpenH264 GetDefaultParams";
    if (why.empty())
    {
        const int q = QML_CAST(int, std::min<uint32_t>(qp, 51));
        ep.iUsageType = CAMERA_VIDEO_REAL_TIME;
        ep.iPicWidth = QML_CAST(int, w), ep.iPicHeight = QML_CAST(int, h);
        ep.fMaxFrameRate = QML_CAST(float, fps);
        ep.iRCMode = RC_OFF_MODE;
        ep.iMinQp = ep.iMaxQp = q;
        ep.iTemporalLayerNum = 1, ep.iSpatialLayerNum = 1;
        ep.uiIntraPeriod = 2 * fps;
        ep.bEnableFrameSkip = false;
        ep.iEntropyCodingModeFlag = 1;
        ep.iComplexityMode = HIGH_COMPLEXITY;
        ep.iMultipleThreadIdc = QML_CAST(unsigned short, n_slice);
        ep.eSpsPpsIdStrategy = CONSTANT_ID;
        ep.bEnableDenoise = false, ep.bEnableSceneChangeDetect = false, ep.bEnableAdaptiveQuant = false;
        ep.sSpatialLayers[0].iVideoWidth = QML_CAST(int, w), ep.sSpatialLayers[0].iVideoHeight = QML_CAST(int, h);
        ep.sSpatialLayers[0].fFrameRate = QML_CAST(float, fps);
        ep.sSpatialLayers[0].uiProfileIdc = PRO_HIGH;
        ep.sSpatialLayers[0].iDLayerQp = q;
        ep.sSpatialLayers[0].sSliceArgument.uiSliceMode = n_slice > 1 ? SM_FIXEDSLCNUM_SLICE : SM_SINGLE_SLICE;
        ep.sSpatialLayers[0].sSliceArgument.uiSliceNum = n_slice;
        if (enc->InitializeExt(&ep) != 0)
            why = "OpenH264 InitializeExt (" + std::to_string(w) + " x " + std::to_string(h) + ")";
    }
    if (why.empty())
    {
        int fmt = videoFormatI420;
        enc->SetOption(ENCODER_OPTION_DATAFORMAT, &fmt);
    }
    // every frame's I420 planes first, on host threads (BT.601 limited range; each chroma value from the mean of its 2 x 2 pixels)
    const size_t fb = QML_CAST(size_t, w) * h * 3, ys = QML_CAST(size_t, w) * h, cw = w / 2, ch = h / 2, fy = ys + 2 * cw * ch;
    std::vector<uint8_t> yuv(why.empty() ? fy * n : 0), unit;
    if (why.empty())
    {
        const uint32_t nt = std::min(std::min(16u, hw), n);
        std::vector<std::thread> th;
        for (uint32_t t = 0; t < nt; t++)
            th.emplace_back([&, t] {
                for (uint32_t f = t; f < n; f += nt)
                {
                    const uint8_t * src = rgb.data() + f * fb;
                    uint8_t * Y = yuv.data() + f * fy, * U = Y + ys, * V = U + cw * ch;
                    for (uint32_t y = 0; y < h; y++)
                        for (uint32_t x = 0; x < w; x++)
                        {
                            const uint8_t * px = src + (QML_CAST(size_t, y) * w + x) * 3;
                            Y[QML_CAST(size_t, y) * w + x] = QML_CAST(uint8_t, (66 * px[0] + 129 * px[1] + 25 * px[2] + 128 + (16 << 8)) >> 8);
                        }
                    for (uint32_t y = 0; y < ch; y++)
                        for (uint32_t x = 0; x < cw; x++)
                        {
                            int r = 0, g = 0, b = 0;
                            for (uint32_t k = 0; k < 4; k++)
                            {
                                const uint8_t * px = src + ((QML_CAST(size_t, 2 * y + k / 2)) * w + 2 * x + k % 2) * 3;
                                r += px[0], g += px[1], b += px[2];
                            }
                            r = (r + 2) / 4, g = (g + 2) / 4, b = (b + 2) / 4;
                            U[QML_CAST(size_t, y) * cw + x] = QML_CAST(uint8_t, ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
                            V[QML_CAST(size_t, y) * cw + x] = QML_CAST(uint8_t, ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
                        }
                }
            });
        for (std::thread & x : th)
            x.join();
    }
    for (uint32_t f = 0; f < n && why.empty(); f++)
    {
        uint8_t * Y = yuv.data() + f * fy, * U = Y + ys, * V = U + cw * ch;
        SSourcePicture pic;
        memset(&pic, 0, sizeof pic);
        pic.iColorFormat = videoFormatI420, pic.iPicWidth = QML_CAST(int, w), pic.iPicHeight = QML_CAST(int, h);
        pic.iStride[0] = QML_CAST(int, w), pic.iStride[1] = pic.iStride[2] = QML_CAST(int, cw);
        pic.pData[0] = Y, pic.pData[1] = U, pic.pData[2] = V;
        pic.uiTimeStamp = QML_CAST(long long, f) * 1000 / fps;
        SFrameBSInfo info;
        memset(&info, 0, sizeof info);
        if (enc->EncodeFrame(&pic, &info) != cmResultSuccess || info.eFrameType == videoFrameTypeSkip || info.eFrameType == videoFrameTypeInvalid)
        {
            why = "OpenH264 EncodeFrame (frame " + std::to_string(f) + ")";
            break;
        }
        unit.clear();
        for (int l = 0; l < info.iLayerNum; l++)
        {
            size_t bytes = 0;
            for (int k = 0; k < info.sLayerInfo[l].iNalCount; k++)
                bytes += QML_CAST(size_t, info.sLayerInfo[l].pNalLengthInByte[k]);
            unit.insert(unit.end(), info.sLayerInfo[l].pBsBuf, info.sLayerInfo[l].pBsBuf + bytes);
        }
        take_unit(unit.data(), unit.size(), samples, sync, sps, pps);
    }
    if (enc)
    {
        enc->Uninitialize();
        destroy(enc);
    }
    dlclose(lib);
    return why;
}

//------------------------------------------------------------
//Func : h264_nvenc
//the frames as H.264 by the device's NVENC (High profile, no B frames, constant quantizer)
//  in: rgb; n; w, h; fps; qp; device; samples, sync, sps, pps (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string h264_nvenc(const std::vector<uint8_t> & rgb, uint32_t n, uint32_t w, uint32_t h, uint32_t fps, uint32_t qp, int device,
                       std::vector<std::string> & samples, std::vector<uint8_t> & sync, std::string & sps, std::string & pps)
{
    void * lib = dlopen("libnvidia-encode.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        return "libnvidia-encode.so.1 (the driver's NVENC library)";
    typedef NVENCSTATUS (*create_fn)(NV_ENCODE_API_FUNCTION_LIST *);
    const create_fn create = QML_PTR_CAST(create_fn, dlsym(lib, "NvEncodeAPICreateInstance"));
    NV_ENCODE_API_FUNCTION_LIST fl;
    memset(&fl, 0, sizeof fl);
    fl.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    CUcontext ctx = nullptr;
    void * enc = nullptr;
    std::string why;
    if (!create || create(&fl) != NV_ENC_SUCCESS)
        why = "NvEncodeAPICreateInstance";
    if (why.empty() && (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess || cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx))
        why = "CUDA context";
    if (why.empty())
    {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS op;
        memset(&op, 0, sizeof op);
        op.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER, op.deviceType = NV_ENC_DEVICE_TYPE_CUDA, op.device = ctx, op.apiVersion = NVENCAPI_VERSION;
        if (fl.nvEncOpenEncodeSessionEx(&op, &enc) != NV_ENC_SUCCESS)
            why = "nvEncOpenEncodeSessionEx (the driver must support NVENC API 13.0)", enc = nullptr;
    }
    NV_ENC_PRESET_CONFIG pc;
    memset(&pc, 0, sizeof pc);
    pc.version = NV_ENC_PRESET_CONFIG_VER, pc.presetCfg.version = NV_ENC_CONFIG_VER;
    if (why.empty() && fl.nvEncGetEncodePresetConfigEx(enc, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P5_GUID, NV_ENC_TUNING_INFO_HIGH_QUALITY, &pc) != NV_ENC_SUCCESS)
        why = "nvEncGetEncodePresetConfigEx";
    NV_ENC_CONFIG cfg = pc.presetCfg;
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
    cfg.gopLength = 2 * fps, cfg.frameIntervalP = 1;
    cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
    cfg.rcParams.constQP.qpInterP = qp, cfg.rcParams.constQP.qpInterB = qp, cfg.rcParams.constQP.qpIntra = qp > 2 ? qp - 2 : qp;
    cfg.rcParams.enableLookahead = 0;
    cfg.encodeCodecConfig.h264Config.idrPeriod = cfg.gopLength;
    cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
    cfg.encodeCodecConfig.h264Config.chromaFormatIDC = 1;
    NV_ENC_INITIALIZE_PARAMS ip;
    memset(&ip, 0, sizeof ip);
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER, ip.encodeGUID = NV_ENC_CODEC_H264_GUID, ip.presetGUID = NV_ENC_PRESET_P5_GUID;
    ip.encodeWidth = w, ip.encodeHeight = h, ip.darWidth = w, ip.darHeight = h, ip.maxEncodeWidth = w, ip.maxEncodeHeight = h;
    ip.frameRateNum = fps, ip.frameRateDen = 1, ip.enablePTD = 1, ip.encodeConfig = &cfg, ip.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    if (why.empty() && fl.nvEncInitializeEncoder(enc, &ip) != NV_ENC_SUCCESS)
        why = "nvEncInitializeEncoder";
    NV_ENC_CREATE_INPUT_BUFFER ib;
    NV_ENC_CREATE_BITSTREAM_BUFFER bb;
    memset(&ib, 0, sizeof ib), memset(&bb, 0, sizeof bb);
    ib.version = NV_ENC_CREATE_INPUT_BUFFER_VER, ib.width = w, ib.height = h, ib.bufferFmt = NV_ENC_BUFFER_FORMAT_ABGR;
    bb.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    if (why.empty() && (fl.nvEncCreateInputBuffer(enc, &ib) != NV_ENC_SUCCESS || fl.nvEncCreateBitstreamBuffer(enc, &bb) != NV_ENC_SUCCESS))
        why = "NVENC buffers";
    auto take = [&](void) -> std::string {
        NV_ENC_LOCK_BITSTREAM lb;
        memset(&lb, 0, sizeof lb);
        lb.version = NV_ENC_LOCK_BITSTREAM_VER, lb.outputBitstream = bb.bitstreamBuffer;
        if (fl.nvEncLockBitstream(enc, &lb) != NV_ENC_SUCCESS)
            return "nvEncLockBitstream";
        take_unit(QML_PTR_CAST(const uint8_t *, lb.bitstreamBufferPtr), lb.bitstreamSizeInBytes, samples, sync, sps, pps);
        fl.nvEncUnlockBitstream(enc, bb.bitstreamBuffer);
        return "";
    };
    const size_t fb = QML_CAST(size_t, w) * h * 3;
    for (uint32_t f = 0; f < n && why.empty(); f++)
    {
        NV_ENC_LOCK_INPUT_BUFFER li;
        memset(&li, 0, sizeof li);
        li.version = NV_ENC_LOCK_INPUT_BUFFER_VER, li.inputBuffer = ib.inputBuffer;
        if (fl.nvEncLockInputBuffer(enc, &li) != NV_ENC_SUCCESS)
        {
            why = "nvEncLockInputBuffer";
            break;
        }
        const uint8_t * src = rgb.data() + f * fb;
        for (uint32_t y = 0; y < h; y++)
        {
            uint8_t * d = QML_PTR_CAST(uint8_t *, li.bufferDataPtr) + QML_CAST(size_t, y) * li.pitch;
            for (uint32_t x = 0; x < w; x++)
                d[4 * x] = src[(QML_CAST(size_t, y) * w + x) * 3], d[4 * x + 1] = src[(QML_CAST(size_t, y) * w + x) * 3 + 1],
                d[4 * x + 2] = src[(QML_CAST(size_t, y) * w + x) * 3 + 2], d[4 * x + 3] = 255;
        }
        const uint32_t pitch = li.pitch;
        fl.nvEncUnlockInputBuffer(enc, ib.inputBuffer);
        NV_ENC_PIC_PARAMS pp;
        memset(&pp, 0, sizeof pp);
        pp.version = NV_ENC_PIC_PARAMS_VER, pp.inputBuffer = ib.inputBuffer, pp.bufferFmt = NV_ENC_BUFFER_FORMAT_ABGR, pp.inputWidth = w, pp.inputHeight = h;
        pp.inputPitch = pitch, pp.outputBitstream = bb.bitstreamBuffer, pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME, pp.inputTimeStamp = f;
        const NVENCSTATUS st = fl.nvEncEncodePicture(enc, &pp);
        if (st == NV_ENC_SUCCESS)
            why = take();
        else if (st != NV_ENC_ERR_NEED_MORE_INPUT)
            why = "nvEncEncodePicture";
    }
    if (enc)
    {
        NV_ENC_PIC_PARAMS eos;
        memset(&eos, 0, sizeof eos);
        eos.version = NV_ENC_PIC_PARAMS_VER, eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
        fl.nvEncEncodePicture(enc, &eos);
        if (ib.inputBuffer)
            fl.nvEncDestroyInputBuffer(enc, ib.inputBuffer);
        if (bb.bitstreamBuffer)
            fl.nvEncDestroyBitstreamBuffer(enc, bb.bitstreamBuffer);
        fl.nvEncDestroyEncoder(enc);
    }
    dlclose(lib);
    return why;
}
} // namespace

//------------------------------------------------------------
//Func : mp4_encode
//  in: rgb; n; w, h; fps; qp; device; out (out); audio (or NULL)
// out: empty, or what failed
//------------------------------------------------------------
std::string mp4_encode(const std::vector<uint8_t> & rgb, uint32_t n, uint32_t w, uint32_t h, uint32_t fps, uint32_t qp, int device, std::string & out,
                       const mp4_audio_t * audio)
{
    aac_t aac;
    if (audio)
    {
        if (!audio->pcm || !audio->channels || audio->channels > 2 || !audio->samples || !audio->rate)
            return "audio (1 or 2 channels, samples, rate)";
        const std::string why = aac_encode(*audio, aac);
        if (!why.empty())
            return why;
    }
    if (!n || !w || !h || w % 2 || h % 2 || !fps || rgb.size() < QML_CAST(size_t, n) * w * h * 3)
        return "arguments";
    // the device's NVENC, else OpenH264 on the host (H200 / H100 have no NVENC)
    std::vector<std::string> samples;
    std::vector<uint8_t> sync;
    std::string sps, pps;
    std::string why = h264_nvenc(rgb, n, w, h, fps, qp, device, samples, sync, sps, pps);
    if (!why.empty())
    {
        samples.clear(), sync.clear(), sps.clear(), pps.clear();
        const std::string host = h264_host(rgb, n, w, h, fps, qp, samples, sync, sps, pps);
        why = host.empty() ? "" : why + "; " + host;
    }
    if (why.empty() && (samples.size() != n || sps.empty() || pps.empty()))
        why = "encoder output (" + std::to_string(samples.size()) + " of " + std::to_string(n) + " frames, SPS / PPS)";
    if (why.empty())
        out = mp4_file(samples, sync, sps, pps, w, h, fps, audio ? &aac : nullptr);
    return why;
}
