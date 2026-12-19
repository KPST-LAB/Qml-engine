// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// gen/qml_gen_video.cpp — a text-to-video model folder from a prompt to an MP4 (qml_gen_video.h): Wan2.2 T2V-A14B and MiniMax-H3 (video and sound), the weights kept loaded between calls.
#include "gen/qml_gen_video.h"

#include "common/qml_common.h"
#include "common/qml_json.h"
#include "gen/qml_gen_audio.h"
#include "gen/qml_gen_dit.h"
#include "gen/qml_gen_mp4.h"
#include "gen/qml_gen_text.h"
#include "gen/qml_gen_vae.h"
#include "gen/qml_gen_wan.h"
#include "model/qml_model_load.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"            // qml_image_decode.h (stb_image): static, most loaders unused
#include "common/qml_image_decode.h"
#pragma GCC diagnostic pop
#include <sys/stat.h>

#include <algorithm>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

namespace
{
// the largest latent in patches the pass buffers are made for: 832 x 480 (or 480 x 832), 81 frames
constexpr uint32_t k_max_tokens = 21u * 30u * 52u;

// MiniMax-H3: the release's canvas (16:9, short edge 768) at 124 frames (5.2 s) is the largest packed sequence the DiT's buffers
// are made for: 37 latent frames of 24 x 42 patches, 2 x 207 audio latents, 2048 text tokens (more when the video leaves room, up to 8192); 24 fps, 5 .. 15 s
constexpr uint32_t k_h3_w = 1344, k_h3_h = 768, k_h3_frames = 124, k_h3_fps = 24, k_h3_steps = 50;
// with a step-distilled LoRA (transformer_lora.safetensors) and no transformer_lora.json: 9 grid points (8 passes)
constexpr uint32_t k_h3_lora_steps = 9;
// k_h3_text: the text rows a request is sized with; a longer prompt is taken when the video leaves room in k_h3_rows (up to the
// DiT's 8192 text rows), checked once the prompt is encoded
// k_h3_keys: room for both keyframes (first_frame / last_frame, one latent frame of rows each) at the largest size, so a video
// that continues a shot is taken at the release's canvas
constexpr uint32_t k_h3_keys = 2u * (768u / 32u) * (1344u / 32u);
constexpr uint32_t k_h3_text = 2048, k_h3_text_max = 8192, k_h3_rows = 37u * 24u * 42u + 2u * 207u + k_h3_text + k_h3_keys;
constexpr uint32_t k_h3_long = 243;     // frames at the largest size on a device of 100 GB or more (video_model.h3_rows)

// the release's negative prompt (wan/configs/shared_config.py sample_neg_prompt)
const char k_neg[] = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
                     "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

//------------------------------------------------------------
//Func : exists
//  in: p — path
// out: true when it is there
//------------------------------------------------------------
bool exists(const std::string & p)
{
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

//------------------------------------------------------------
//Func : secs
//  in: t0
// out: seconds since t0
//------------------------------------------------------------
double secs(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

//------------------------------------------------------------
//Func : is_h3
//  in: dir
// out: true for a MiniMax-H3 folder (transformer / text_encoder / vae / audio_vae of the diffusers release)
//------------------------------------------------------------
bool is_h3(const std::string & dir)
{
    std::ifstream f(dir + "/transformer/config.json");
    const std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return c.find("\"MiniMaxH3Transformer3DModel\"") != std::string::npos && exists(dir + "/text_encoder/config.json") &&
           exists(dir + "/vae/config.json") && exists(dir + "/audio_vae/config.json");
}

//------------------------------------------------------------
//Func : json_num
//  in: file; key; def
// out: the file's top-level number key, or def (no file, no such number)
//------------------------------------------------------------
double json_num(const std::string & file, const char * key, double def)
{
    std::ifstream f(file);
    const std::string t((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    qml_json_t j;
    if (t.empty() || !qml_json_parse(t.data(), t.size(), &j, nullptr))
        return def;
    const qml_json_t * v = j.get(key);
    return v && v->kind == qml_json_t::NUM ? v->num : def;
}

//------------------------------------------------------------
//Func : h3_latents
//  in: frames — 17 n + 5; F, na (out) — latent frames, audio latents a channel (diffusers video_latent_num_frames /
//      audio_latent_num_frames)
// out: none
//------------------------------------------------------------
void h3_latents(uint32_t frames, uint32_t & F, uint32_t & na)
{
    F = (frames - 5) / 17 * 5 + 2;
    na = static_cast<uint32_t>(std::lround(static_cast<double>(frames) / k_h3_fps * 40.0));
}
} // namespace

//------------------------------------------------------------
//Type : video_model — the loaded parts
//------------------------------------------------------------
struct video_model
{
    bool        h3 = false;                      // MiniMax-H3 (else Wan2.2)
    bool        turbo = false;                   // MiniMax-H3 with a step-distilled LoRA
    uint32_t    h3_steps = k_h3_steps;           // MiniMax-H3: default grid points (transformer_lora.json, else 9 with a LoRA, 50)
    float       h3_vshift = 12.f, h3_ashift = 3.f;   // the schedulers' shifts (scheduler/, audio_scheduler/scheduler_config.json)
    dit_model * hd[2] = { nullptr, nullptr };    // MiniMax-H3's DiT per GPU (the second shares the first one's AdaLN image)
    std::string dir, lora;                       // MiniMax-H3: the folder, transformer_lora.safetensors (or "")
    bool        has_ref = false, on_ref = false; // transformer_ref/ in the folder; hd[] is it (ref2va) instead of transformer/
    std::string ref_lora;                        // transformer_ref_lora.safetensors (or "")
    uint32_t    ref_steps = k_h3_steps;          // its default grid points (transformer_ref_lora.json, else 9 with a LoRA, 50)
    float       lat_mean[24] = {}, lat_std[24] = {};   // the video VAE's latents_mean / latents_std (vae/config.json)
    audio_dec * au = nullptr;
    wan_dit *   dit[2] = { nullptr, nullptr };   // per GPU (the second shares the first one's host images)
    vae_dec *   vae[2] = { nullptr, nullptr };
    text_enc *  te = nullptr;
    uint32_t    gpus = 1;
    bool        distilled = false;               // a step-distilled LoRA merged: Euler, no guidance
    // MiniMax-H3: the rows a request may have (video patches, sound rows, text) and the frames at the largest size: the 48 GB
    // layout's 1344 x 768 at 124 frames, or on one device of 100 GB or more 243 frames (10 s) at that size
    uint32_t    h3_rows = 0, h3_frames = 0;
};

//------------------------------------------------------------
//Func : video_model_dir
//  in: dir
// out: true for the two expert folders
//------------------------------------------------------------
bool video_model_dir(const std::string & dir)
{
    return (exists(dir + "/high_noise_model/config.json") && exists(dir + "/low_noise_model/config.json")) || is_h3(dir);
}

//------------------------------------------------------------
//Func : video_open
//  in: dir; out (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string video_open(const std::string & dir, video_model ** out)
{
    *out = nullptr;
    if (is_h3(dir))
    {
        video_model * v = new video_model;
        v->h3 = true;
        int n = 0, a = 0, b = 0;
        if (cudaGetDeviceCount(&n) == cudaSuccess && n >= 2 && cudaDeviceCanAccessPeer(&a, 0, 1) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&b, 1, 0) == cudaSuccess && a && b)
            v->gpus = 2;
        v->h3_rows = k_h3_rows, v->h3_frames = k_h3_frames;
        {
            size_t fr = 0, tot = 0;
            if (v->gpus == 1 && cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess && tot >= (100ull << 30))
            {
                uint32_t F = 0, na = 0;
                h3_latents(k_h3_long, F, na);
                v->h3_rows = F * (k_h3_h / 32) * (k_h3_w / 32) + 2 * na + k_h3_text + k_h3_keys, v->h3_frames = k_h3_long;
            }
        }
        const std::string lora = exists(dir + "/transformer_lora.safetensors") ? dir + "/transformer_lora.safetensors" : "";
        v->turbo = !lora.empty();
        v->dir = dir, v->lora = lora;
        // ref2va: transformer_ref/ and its LoRA (the same rule as transformer/'s), opened when a request has reference images
        v->has_ref = exists(dir + "/transformer_ref/config.json");
        {
            std::ifstream vf(dir + "/vae/config.json");
            const std::string vc((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
            qml_json_t j;
            std::string err;
            const qml_json_t * jm = qml_json_parse(vc.data(), vc.size(), &j, &err) ? j.get("latents_mean") : nullptr, * js = jm ? j.get("latents_std") : nullptr;
            if (!jm || !js || jm->arr.size() != 24 || js->arr.size() != 24)
            {
                video_close(v);
                return dir + "/vae/config.json: latents_mean / latents_std of 24";
            }
            for (size_t i = 0; i < 24; i++)
                v->lat_mean[i] = static_cast<float>(jm->arr[i].num), v->lat_std[i] = static_cast<float>(js->arr[i].num);
        }
        v->ref_lora = exists(dir + "/transformer_ref_lora.safetensors") ? dir + "/transformer_ref_lora.safetensors" : "";
        v->ref_steps = !v->ref_lora.empty() ? static_cast<uint32_t>(json_num(dir + "/transformer_ref_lora.json", "num_inference_steps", k_h3_lora_steps))
                                            : k_h3_steps;
        // the sampler from the folder: the diffusers schedulers' shifts; the default steps of a LoRA from transformer_lora.json
        v->h3_vshift = static_cast<float>(json_num(dir + "/scheduler/scheduler_config.json", "shift", 12.0));
        v->h3_ashift = static_cast<float>(json_num(dir + "/audio_scheduler/scheduler_config.json", "shift", 3.0));
        v->h3_steps = v->turbo ? static_cast<uint32_t>(json_num(dir + "/transformer_lora.json", "num_inference_steps", k_h3_lora_steps)) : k_h3_steps;
        if (v->h3_vshift <= 0.f || v->h3_ashift <= 0.f || v->h3_steps < 2 || v->h3_steps > 100 || v->ref_steps < 2 || v->ref_steps > 100)
        {
            video_close(v);
            return dir + ": scheduler shift or transformer_lora.json num_inference_steps out of range";
        }
        std::string why = dit_open(dir + "/transformer", 0, v->h3_rows, &v->hd[0], nullptr, lora);
        if (why.empty() && v->gpus == 2)
            why = dit_open(dir + "/transformer", 1, v->h3_rows, &v->hd[1], v->hd[0], lora);
        for (uint32_t g = 0; why.empty() && g < v->gpus; g++)
            why = vae_open(dir + "/vae", static_cast<int>(g), &v->vae[g]);
        if (why.empty())
            why = text_open(dir + "/text_encoder", "", static_cast<int>(v->gpus - 1), &v->te);
        if (why.empty())
            why = audio_open(dir + "/audio_vae", 0, &v->au);
        if (!why.empty())
        {
            video_close(v);
            return why;
        }
        *out = v;
        return "";
    }
    if (!video_model_dir(dir))
        return dir + ": no high_noise_model / low_noise_model folders (Wan2.2 T2V-A14B)";
    const std::string tok = exists(dir + "/google/umt5-xxl/tokenizer.json") ? dir + "/google/umt5-xxl/tokenizer.json" : dir + "/tokenizer/tokenizer.json";
    const std::string vae = dir + "/vae/diffusion_pytorch_model.safetensors";
    for (const std::string & p : { tok, dir + "/text_encoder", vae })
        if (!exists(p))
            return p + ": missing (the Diffusers release's text_encoder / vae / tokenizer in the model folder)";
    video_model * v = new video_model;
    // two GPUs when there are two that reach each other
    int n = 0, a = 0, b = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess && n >= 2 && cudaDeviceCanAccessPeer(&a, 0, 1) == cudaSuccess &&
        cudaDeviceCanAccessPeer(&b, 1, 0) == cudaSuccess && a && b)
        v->gpus = 2;
    const std::vector<std::string> experts = { dir + "/high_noise_model", dir + "/low_noise_model" };
    std::vector<std::string> loras;
    if (exists(dir + "/high_noise_model.safetensors") && exists(dir + "/low_noise_model.safetensors"))
        loras = { dir + "/high_noise_model.safetensors", dir + "/low_noise_model.safetensors" }, v->distilled = true;
    else
    {
        // experts converted with the LoRA merged (qml_convert --adapter): their images record it
        int merged = 0;
        for (const std::string & e : experts)
        {
            qml_weight_image_t * img = nullptr;
            if (exists(e + "/model.qimg") && qml_weight_image_open((e + "/model.qimg").c_str(), &img) == QML_OK)
            {
                for (uint32_t i = 0; i < img->header.n_tensors; i++)
                    merged += !strncmp(img->table[i].name, QML_WEIGHT_IMAGE_ADAPTER, sizeof img->table[i].name);
                qml_weight_image_close(img);
            }
        }
        if (merged == 2)
            v->distilled = true;
        else if (merged)
        {
            video_close(v);
            return dir + ": one expert has a LoRA merged and the other not";
        }
    }
    std::string why = wan_open(experts, 0, k_max_tokens, &v->dit[0], nullptr, loras);
    if (why.empty() && v->gpus == 2)
        why = wan_open(experts, 1, k_max_tokens, &v->dit[1], v->dit[0]);
    for (uint32_t g = 0; why.empty() && g < v->gpus; g++)
        why = vae_open(vae, static_cast<int>(g), &v->vae[g]);
    if (why.empty())
        why = text_open(dir + "/text_encoder", tok, static_cast<int>(v->gpus - 1), &v->te);   // one layer at a time on the device
    if (!why.empty())
    {
        video_close(v);
        return why;
    }
    *out = v;
    return "";
}

//------------------------------------------------------------
//Func : video_close
//  in: v (or NULL)
// out: none
//------------------------------------------------------------
void video_close(video_model * v)
{
    if (!v)
        return;
    text_close(v->te);
    audio_close(v->au);
    for (vae_dec * x : v->vae)
        vae_close(x);
    dit_close(v->hd[1]);                                        // the one sharing the other's AdaLN image first
    dit_close(v->hd[0]);
    wan_close(v->dit[1]);                                       // the one sharing the other's host images first
    wan_close(v->dit[0]);
    delete v;
}

//------------------------------------------------------------
//Func : video_about
//  in: v
// out: one line
//------------------------------------------------------------
std::string video_about(const video_model * v)
{
    char b[256];
    if (v->h3)
    {
        snprintf(b, sizeof b, "MiniMax-H3%s on %u GPU(s): video and sound, Euler %u grid points (shift %g / %g), no guidance, %u fps; up to %u x %u at %u frames",
                 v->turbo ? " with the step-distilled LoRA" : "", v->gpus, v->h3_steps, static_cast<double>(v->h3_vshift), static_cast<double>(v->h3_ashift),
                 k_h3_fps, k_h3_w, k_h3_h, v->h3_frames);
        return b;
    }
    snprintf(b, sizeof b, "Wan2.2 T2V-A14B on %u GPU(s), %s; up to %u patches a video (832 x 480, 81 frames)", v->gpus,
             v->distilled ? "step-distilled LoRA merged: Euler, 4 steps, no guidance" : "UniPC, 40 steps, guidance 4.0 / 3.0", k_max_tokens);
    return b;
}

//------------------------------------------------------------
//Func : video_limits
//  in: v
// out: JSON text
//------------------------------------------------------------
std::string video_limits(const video_model * v)
{
    char b[320];
    if (v->h3)
        snprintf(b, sizeof b,
                 "{\"max_width\":%u,\"max_height\":%u,\"max_frames\":%u,\"max_rows\":%u,\"fps\":%u,\"default_steps\":%u,\"max_prompt_tokens\":%u,"
                 "\"max_references\":%u}",
                 k_h3_w, k_h3_h, v->h3_frames, v->h3_rows, k_h3_fps, v->h3_steps, k_h3_text, v->has_ref ? 9u : 0u);
    else
        snprintf(b, sizeof b, "{\"max_width\":832,\"max_height\":480,\"max_frames\":81,\"max_rows\":%u,\"fps\":16,\"default_steps\":%u,"
                              "\"max_prompt_tokens\":512,\"max_references\":0}",
                 k_max_tokens, v->distilled ? 4u : 40u);
    return b;
}

//------------------------------------------------------------
//Func : video_fill
//  in: v; r (in / out)
// out: empty, or what is wrong with the request
//------------------------------------------------------------
std::string video_fill(const video_model * v, video_req_t & r)
{
    if (r.prompt.empty())
        return "prompt: empty";
    if (v->h3)
    {
        // the release's 16:9 canvas, 24 fps, frames rounded up to 17 n + 5 (the VAE's clips), 5 .. 15 s
        if (!r.width && !r.height)
            r.width = k_h3_w, r.height = k_h3_h;
        if (!r.fps)
            r.fps = k_h3_fps;
        if (!r.frames)
            r.frames = r.seconds > 0 ? static_cast<uint32_t>(std::lround(r.seconds * k_h3_fps)) : k_h3_frames;
        while (r.frames % 17 != 5)
            r.frames++;
        if (!r.images.empty() && (!r.first_frame.empty() || !r.last_frame.empty()))
            return "keyframes (first / last frame) and reference images are two kinds of request: one or the other";
        for (const std::string * k : { &r.first_frame, &r.last_frame })
        {
            int iw = 0, ih = 0, ic = 0;
            if (!k->empty() && (k->size() >= static_cast<size_t>(INT32_MAX) ||
                                !stbi_info_from_memory(reinterpret_cast<const uint8_t *>(k->data()), static_cast<int>(k->size()), &iw, &ih, &ic)))
                return "keyframe: not a PNG / JPEG image";
        }
        if (!r.images.empty() && !v->has_ref)
            return "input_reference: this folder has no transformer_ref/ (MiniMax-H3's Ref2VA transformer)";
        if (r.images.size() > 9)
            return "input_reference: at most 9 images";
        if (!r.steps)
            r.steps = r.images.empty() ? v->h3_steps : v->ref_steps;
        if (!r.width || !r.height || r.width % 32 || r.height % 32 || r.width < 256 || r.height < 256)
            return "size: width and height multiples of 32, at least 256 (the release's 1344x768)";
        if (r.fps != k_h3_fps)
            return "fps: MiniMax-H3 makes 24 fps";
        if (r.frames < 5 * k_h3_fps || r.frames > 15 * k_h3_fps)
            return "frames: 5 to 15 s at 24 fps (num_frames rounded up to 17 n + 5: 124 .. 345)";
        if (r.steps < 2 || r.steps > 100)
            return "num_inference_steps: sigma grid points as diffusers counts them (passes + 1), 2 .. 100";
        uint32_t F = 0, na = 0;
        h3_latents(r.frames, F, na);
        uint64_t rows = static_cast<uint64_t>(F) * (r.height / 32) * (r.width / 32) + 2ull * na + k_h3_text;
        // each keyframe (first_frame / last_frame) adds one latent frame of rows to the video
        rows += static_cast<uint64_t>(!r.first_frame.empty() + !r.last_frame.empty()) * (r.height / 32) * (r.width / 32);
        if (!r.images.empty())
        {
            // each reference adds its vision rows to the text and its latent rows to the video: the release's short edge 2048,
            // lowered by 32 at a time until the packed rows fit (the server's largest pass)
            std::vector<std::pair<uint32_t, uint32_t>> sz;
            for (const std::string & im : r.images)
            {
                int iw = 0, ih = 0, ic = 0;
                if (im.size() >= static_cast<size_t>(INT32_MAX) ||
                    !stbi_info_from_memory(reinterpret_cast<const uint8_t *>(im.data()), static_cast<int>(im.size()), &iw, &ih, &ic) || iw <= 0 || ih <= 0)
                    return "input_reference: not a PNG / JPEG image";
                if (iw > 4 * ih || ih > 4 * iw)
                    return "input_reference: images within 1:4 and 4:1";
                sz.emplace_back(static_cast<uint32_t>(iw), static_cast<uint32_t>(ih));
            }
            for (r.ref_edge = 2048; r.ref_edge >= 256; r.ref_edge -= 32)
            {
                uint64_t extra = 0;
                for (const auto & x : sz)
                {
                    const double sc = static_cast<double>(r.ref_edge) / std::min(x.first, x.second);
                    const uint64_t ww = std::max<uint64_t>(32, static_cast<uint64_t>(std::nearbyint(x.first * sc / 32.0)) * 32),
                                   hh = std::max<uint64_t>(32, static_cast<uint64_t>(std::nearbyint(x.second * sc / 32.0)) * 32);
                    extra += 2 * (ww / 32) * (hh / 32) + 16;   // the vision rows in the text, the latent rows in the video, the labels
                }
                if (rows + extra <= v->h3_rows && extra + 512 <= 8192)
                    break;
            }
            if (r.ref_edge < 256)
                return "input_reference: the images do not fit beside this video (" + std::to_string(rows) + " rows); fewer or a smaller video";
            rows = 0;
        }
        if (rows > v->h3_rows)
            return "the video is larger than this server takes (" + std::to_string(rows) + " rows with the text; at most " + std::to_string(v->h3_rows) +
                   ": 1344 x 768 at " + std::to_string(v->h3_frames) + " frames)";
        return "";
    }
    if (!r.width)
        r.width = 832;
    if (!r.height)
        r.height = 480;
    if (!r.steps)
        r.steps = v->distilled ? 4 : 40;
    if (!r.fps)
        r.fps = 16;
    if (!r.frames && r.seconds > 0)   // seconds at the video's frame rate: the nearest 4 n + 1
        r.frames = static_cast<uint32_t>(std::lround(r.seconds * r.fps / 4.0)) * 4 + 1;
    if (!r.frames)
        r.frames = 81;
    if (r.negative.empty())
        r.negative = k_neg;
    if (r.width % 16 || r.height % 16 || r.width < 64 || r.height < 64)
        return "size: width and height multiples of 16, at least 64";
    if (r.frames % 4 != 1)
        return "frames: 4 n + 1 (81 = 5 s at 16 fps)";
    if (r.steps > 100 || r.fps > 60)
        return "num_inference_steps up to 100, fps up to 60";
    const uint64_t tokens = static_cast<uint64_t>((r.frames - 1) / 4 + 1) * (r.height / 16) * (r.width / 16);
    if (tokens > k_max_tokens)
        return "the video is larger than this server takes (" + std::to_string(tokens) + " patches; at most " + std::to_string(k_max_tokens) +
               ": 832 x 480 or 480 x 832 at 81 frames)";
    return "";
}

namespace
{
//------------------------------------------------------------
//Func : pil_lanczos
//PIL's resampling weights of one axis (Resample.c precompute_coeffs with the LANCZOS filter, then normalize_coeffs_8bpc)
//  in: in_size, out_size; lo (out) — each output's first input; kk (out) — [out][ksize] fixed-point weights; ksize (out)
// out: none
//------------------------------------------------------------
void pil_lanczos(uint32_t in_size, uint32_t out_size, std::vector<int> & lo, std::vector<int> & cnt, std::vector<int32_t> & kk, int & ksize)
{
    constexpr int k_pb = 32 - 8 - 2;   // PRECISION_BITS
    auto sinc = [](double x) {
        if (!(x < 0.0 || x > 0.0))   // PIL: x == 0.0
            return 1.0;
        x *= 3.14159265358979323846;
        return std::sin(x) / x;
    };
    auto lanczos = [&](double x) { return x > -3.0 && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0; };
    const double scale = static_cast<double>(in_size) / out_size, fs = std::max(scale, 1.0), support = 3.0 * fs;
    ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    lo.assign(out_size, 0), cnt.assign(out_size, 0), kk.assign(static_cast<size_t>(out_size) * static_cast<size_t>(ksize), 0);
    std::vector<double> k(static_cast<size_t>(ksize));
    for (uint32_t xx = 0; xx < out_size; xx++)
    {
        const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
        int xmin = static_cast<int>(center - support + 0.5), xmax = static_cast<int>(center + support + 0.5);
        if (xmin < 0)
            xmin = 0;
        if (xmax > static_cast<int>(in_size))
            xmax = static_cast<int>(in_size);
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++)
        {
            const double w = lanczos((x + xmin - center + 0.5) * ss);
            k[static_cast<size_t>(x)] = w, ww += w;
        }
        for (int x = 0; x < xmax; x++)
        {
            const double w = ww < 0.0 || ww > 0.0 ? k[static_cast<size_t>(x)] / ww : k[static_cast<size_t>(x)];   // PIL: if (ww != 0.0)
            kk[static_cast<size_t>(xx) * static_cast<size_t>(ksize) + static_cast<size_t>(x)] =
                static_cast<int32_t>(w < 0 ? -0.5 + w * (1 << k_pb) : 0.5 + w * (1 << k_pb));
        }
        lo[xx] = xmin, cnt[xx] = xmax;
    }
}

//------------------------------------------------------------
//Func : pil_resize
//PIL Image.resize(LANCZOS) of an RGB image: the horizontal pass, then the vertical one (8-bit, PRECISION_BITS 22, clip8)
//  in: in [h][w][3]; w, h; ow, oh; out (out)
// out: none
//------------------------------------------------------------
void pil_resize(const uint8_t * in, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, std::vector<uint8_t> & out)
{
    constexpr int k_pb = 22;
    auto clip8 = [](int64_t v) { v >>= k_pb; return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v); };
    std::vector<uint8_t> mid;
    const uint8_t * src = in;
    uint32_t cw = w;
    if (ow != w)
    {
        std::vector<int> lo, cnt;
        std::vector<int32_t> kk;
        int ks = 0;
        pil_lanczos(w, ow, lo, cnt, kk, ks);
        mid.assign(static_cast<size_t>(h) * ow * 3, 0);
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < ow; x++)
                for (uint32_t c = 0; c < 3; c++)
                {
                    int64_t ss = 1 << (k_pb - 1);
                    for (int i = 0; i < cnt[x]; i++)
                        ss += static_cast<int64_t>(in[(static_cast<size_t>(y) * w + static_cast<size_t>(lo[x] + i)) * 3 + c]) *
                              kk[static_cast<size_t>(x) * static_cast<size_t>(ks) + static_cast<size_t>(i)];
                    mid[(static_cast<size_t>(y) * ow + x) * 3 + c] = clip8(ss);
                }
        src = mid.data(), cw = ow;
    }
    if (oh == h)
    {
        out.assign(src, src + static_cast<size_t>(h) * cw * 3);
        return;
    }
    std::vector<int> lo, cnt;
    std::vector<int32_t> kk;
    int ks = 0;
    pil_lanczos(h, oh, lo, cnt, kk, ks);
    out.assign(static_cast<size_t>(oh) * cw * 3, 0);
    for (uint32_t y = 0; y < oh; y++)
        for (uint32_t x = 0; x < cw; x++)
            for (uint32_t c = 0; c < 3; c++)
            {
                int64_t ss = 1 << (k_pb - 1);
                for (int i = 0; i < cnt[y]; i++)
                    ss += static_cast<int64_t>(src[(static_cast<size_t>(lo[y] + i) * cw + x) * 3 + c]) *
                          kk[static_cast<size_t>(y) * static_cast<size_t>(ks) + static_cast<size_t>(i)];
                out[(static_cast<size_t>(y) * cw + x) * 3 + c] = clip8(ss);
            }
}

//------------------------------------------------------------
//Func : keyframe_image
//a keyframe on the video's canvas as the pipeline puts it (MiniMaxH3FL2VASetupStep): the first stretched onto it, the last
//cover-scaled (each side at least the canvas, rounded) and center-cropped; PIL LANCZOS
//  in: bytes; W, H — the canvas; stretch — the first keyframe; rgb (out) — [H][W][3]
// out: empty, or what failed
//------------------------------------------------------------
std::string keyframe_image(const std::string & bytes, uint32_t W, uint32_t H, bool stretch, std::vector<uint8_t> & rgb)
{
    int iw = 0, ih = 0, ic = 0;
    uint8_t * px = bytes.size() < static_cast<size_t>(INT32_MAX)
                       ? stbi_load_from_memory(reinterpret_cast<const uint8_t *>(bytes.data()), static_cast<int>(bytes.size()), &iw, &ih, &ic, 3)
                       : nullptr;
    if (!px)
        return "not a PNG / JPEG image";
    const uint32_t w = static_cast<uint32_t>(iw), h = static_cast<uint32_t>(ih);
    if (stretch || (w == W && h == H))
    {
        if (w == W && h == H)
            rgb.assign(px, px + static_cast<size_t>(w) * h * 3);
        else
            pil_resize(px, w, h, W, H, rgb);
        stbi_image_free(px);
        return "";
    }
    const double sc = std::max(static_cast<double>(W) / w, static_cast<double>(H) / h);
    const uint32_t rw = std::max<uint32_t>(W, static_cast<uint32_t>(std::nearbyint(w * sc))), rh = std::max<uint32_t>(H, static_cast<uint32_t>(std::nearbyint(h * sc)));
    std::vector<uint8_t> big;
    pil_resize(px, w, h, rw, rh, big);
    stbi_image_free(px);
    const uint32_t left = (rw - W) / 2, top = (rh - H) / 2;
    rgb.resize(static_cast<size_t>(W) * H * 3);
    for (uint32_t y = 0; y < H; y++)
        memcpy(&rgb[static_cast<size_t>(y) * W * 3], &big[(static_cast<size_t>(top + y) * rw + left) * 3], static_cast<size_t>(W) * 3);
    return "";
}

//------------------------------------------------------------
//Func : h3_condition
//an image through the VAE encoder as the pipeline's conditioning: the posterior drawn under seed 42 (keyframe_encode_seed), fp16,
//normalized by latents_mean / std, then noised to the anchor (t x latent + (1 - t) x noise, t = 0.999 in fp32: scale_noise with
//keyframe_noise_aug) with noise from the request's stream, as patch rows appended to rows
//  in: v; rgb; w, h; noise — one value per latent value (the request's stream); rows (in / out)
// out: empty, or what failed
//------------------------------------------------------------
std::string h3_condition(video_model * v, const uint8_t * rgb, uint32_t w, uint32_t h, const float * noise, std::vector<float> & rows)
{
    std::vector<float> mean, sd;
    std::string why = vae_encode(v->vae[0], rgb, h, w, mean, sd);
    if (!why.empty())
        return why;
    const uint32_t rh = h / 16, rw = w / 16;
    std::vector<float> eps(mean.size());
    qml_noise_normal(42, eps.size(), eps.data());
    const float t = 0.999f, u = 1.0f - t;
    for (size_t i = 0; i < mean.size(); i++)
    {
        const float z = __half2float(__float2half_rn(mean[i] + sd[i] * eps[i]));
        const size_t c = i / (static_cast<size_t>(rh) * rw);
        mean[i] = t * ((z - v->lat_mean[c]) / v->lat_std[c]) + u * noise[i];
    }
    const size_t base = rows.size();
    rows.resize(base + static_cast<size_t>(rh) * rw * 24);
    for (uint32_t y = 0; y < rh / 2; y++)
        for (uint32_t x = 0; x < rw / 2; x++)
            for (uint32_t c = 0; c < 24; c++)
                for (uint32_t py = 0; py < 2; py++)
                    for (uint32_t px = 0; px < 2; px++)
                        rows[base + (static_cast<size_t>(y) * (rw / 2) + x) * 96 + c * 4 + py * 2 + px] = mean[(static_cast<size_t>(c) * rh + y * 2 + py) * rw + x * 2 + px];
    return "";
}

//------------------------------------------------------------
//Func : h3_use
//MiniMax-H3's DiT for a request: transformer/ (t2va) or transformer_ref/ (ref2va), each with its LoRA; the other closed first
//(the two do not fit the GPUs together)
//  in: v; ref
// out: empty, or what failed
//------------------------------------------------------------
std::string h3_use(video_model * v, bool ref)
{
    if (v->on_ref == ref && v->hd[0])
        return "";
    dit_close(v->hd[1]);
    dit_close(v->hd[0]);
    v->hd[0] = v->hd[1] = nullptr;
    const std::string d = v->dir + (ref ? "/transformer_ref" : "/transformer"), l = ref ? v->ref_lora : v->lora;
    std::string why = dit_open(d, 0, v->h3_rows, &v->hd[0], nullptr, l);
    if (why.empty() && v->gpus == 2)
        why = dit_open(d, 1, v->h3_rows, &v->hd[1], v->hd[0], l);
    v->on_ref = ref;
    return why;
}
} // namespace

//------------------------------------------------------------
//Func : video_reference_image
//  in: bytes; short_edge; rgb (out); w, h (out)
// out: empty, or what failed
//------------------------------------------------------------
std::string video_reference_image(const std::string & bytes, uint32_t short_edge, std::vector<uint8_t> & rgb, uint32_t & w, uint32_t & h)
{
    int iw = 0, ih = 0, ic = 0;
    uint8_t * px = bytes.size() < static_cast<size_t>(INT32_MAX)
                       ? stbi_load_from_memory(reinterpret_cast<const uint8_t *>(bytes.data()), static_cast<int>(bytes.size()), &iw, &ih, &ic, 3)
                       : nullptr;
    if (!px)
        return "not a PNG / JPEG image";
    const uint32_t W = static_cast<uint32_t>(iw), H = static_cast<uint32_t>(ih);
    // the release's rule: scale = short_edge / min(w, h), each side round(side x scale / 32) x 32 (Python's round: half to even)
    const double sc = static_cast<double>(short_edge) / std::min(W, H);
    w = std::max<uint32_t>(32, static_cast<uint32_t>(std::nearbyint(W * sc / 32.0)) * 32);
    h = std::max<uint32_t>(32, static_cast<uint32_t>(std::nearbyint(H * sc / 32.0)) * 32);
    if (w == W && h == H)
        rgb.assign(px, px + static_cast<size_t>(W) * H * 3);
    else
        pil_resize(px, W, H, w, h, rgb);
    stbi_image_free(px);
    return "";
}

//------------------------------------------------------------
//Func : video_make
//  in: v; r; mp4 (out); progress (out, or NULL); times (out, or NULL); stop (or NULL)
// out: empty, or what failed
//------------------------------------------------------------
namespace
{
//------------------------------------------------------------
//Func : make_h3
//video_make of a MiniMax-H3 folder: the text, one noise stream (the video latent, then the audio rows), the sampling, the video
//and audio VAEs, the MP4 with its AAC track
//  in: as video_make
// out: empty, or what failed
//------------------------------------------------------------
std::string make_h3(video_model * v, const video_req_t & r, std::string & mp4, std::atomic<uint32_t> * progress, std::string * times,
                    const std::atomic<bool> * stop)
{
    const auto put = [&](uint32_t p) {
        if (progress)
            progress->store(p);
    };
    uint32_t F = 0, na = 0;
    h3_latents(r.frames, F, na);
    const uint32_t Hl = r.height / 16, Wl = r.width / 16, h2 = Hl / 2, w2 = Wl / 2;
    // 0. the DiT of the request's kind (a switch closes the other one and opens this one)
    auto t0 = std::chrono::steady_clock::now();
    std::string why = h3_use(v, !r.images.empty());
    if (!why.empty())
        return "transformer: " + why;
    const double switch_s = secs(t0);
    // 1. the conditions (ref2va references at their own size, fl2va keyframes on the canvas) through the VAE encoder as anchored rows,
    // the text (with images: their presentation, "<Picture i>: " and a vision block each). One noise stream: the video latent, the
    // audio rows, then the anchors' noise (a text-only request draws the first two only)
    t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> ctx(1);
    std::vector<uint8_t> tags, anchors;
    std::vector<std::pair<uint32_t, uint32_t>> refs, lat;
    std::vector<std::vector<uint8_t>> imgs;
    std::vector<text_image_t> ti;
    for (size_t k = 0; k < r.images.size(); k++)
    {
        uint32_t w = 0, h = 0;
        imgs.emplace_back();
        why = video_reference_image(r.images[k], r.ref_edge ? r.ref_edge : 2048, imgs.back(), w, h);
        if (!why.empty())
            return "input_reference: " + why;
        ti.push_back(text_image_t{ imgs.back().data(), w, h });
        refs.emplace_back(h / 16, w / 16), lat.emplace_back(h / 16, w / 16);
    }
    for (int k = 0; k < 2 && r.images.empty(); k++)
    {
        const std::string & kb = k ? r.last_frame : r.first_frame;
        if (kb.empty())
            continue;
        imgs.emplace_back();
        why = keyframe_image(kb, r.width, r.height, k == 0, imgs.back());
        if (!why.empty())
            return std::string(k ? "last" : "first") + " frame: " + why;
        ti.push_back(text_image_t{ imgs.back().data(), r.width, r.height });
        anchors.push_back(static_cast<uint8_t>(k)), lat.emplace_back(Hl, Wl);
    }
    const size_t nv = static_cast<size_t>(24) * F * Hl * Wl, nva = static_cast<size_t>(2) * na * 32;
    size_t ncond = 0;
    for (const auto & x : lat)
        ncond += static_cast<size_t>(x.first) * x.second * 24;
    std::vector<float> nz(nv + nva + ncond), vr(nv), ar;
    qml_noise_normal(r.seed, nz.size(), nz.data());
    std::vector<float> rrows;
    for (size_t k = 0, off = nv + nva; k < ti.size() && why.empty(); k++)
    {
        why = h3_condition(v, ti[k].rgb, ti[k].width, ti[k].height, nz.data() + off, rrows);
        off += static_cast<size_t>(lat[k].first) * lat[k].second * 24;
        if (!why.empty())
            return "conditioning VAE: " + why;
    }
    if (ti.empty())
        why = text_encode(v->te, { r.prompt }, ctx, nullptr);
    else
    {
        std::vector<int32_t> ids;
        why = text_encode_images(v->te, r.prompt, ti, ctx[0], ids, tags);
    }
    if (!why.empty())
        return "text: " + why;
    const uint32_t nt = static_cast<uint32_t>(ctx[0].size() / 5120);
    const double text_s = secs(t0);
    put(5);
    // 2. noise: the video latent [24][F][Hl][Wl] as patch rows (f, y / 2, x / 2; channel, 2 x 2), then the audio rows [2 na][32]
    ar.assign(nz.begin() + static_cast<std::ptrdiff_t>(nv), nz.begin() + static_cast<std::ptrdiff_t>(nv + nva));
    for (uint32_t f = 0; f < F; f++)
        for (uint32_t y = 0; y < h2; y++)
            for (uint32_t x = 0; x < w2; x++)
                for (uint32_t c = 0; c < 24; c++)
                    for (uint32_t py = 0; py < 2; py++)
                        for (uint32_t px2 = 0; px2 < 2; px2++)
                            vr[((static_cast<size_t>(f) * h2 + y) * w2 + x) * 96 + c * 4 + py * 2 + px2] =
                                nz[((static_cast<size_t>(c) * F + f) * Hl + y * 2 + py) * Wl + x * 2 + px2];
    nz.resize(nv);
    // 3. sampling (references / keyframes: their rows first in the video rows, held)
    dit_layout_t lay;
    dit_layout(nt, F, Hl, Wl, na, lay, ti.empty() ? nullptr : &tags, refs.empty() ? nullptr : &refs, anchors.empty() ? nullptr : &anchors);
    if (lay.n > v->h3_rows || nt > k_h3_text_max)
    {
        const uint32_t room = std::min<uint32_t>(k_h3_text_max, v->h3_rows - std::min<uint32_t>(v->h3_rows, lay.n - nt));
        return "text: the prompt has " + std::to_string(nt) + " tokens; beside this video at most " + std::to_string(room) + " fit (" +
               std::to_string(v->h3_rows) + " rows in all)";
    }
    if (!rrows.empty())
        vr.insert(vr.begin(), rrows.begin(), rrows.end());
    std::vector<dit_model *> ms = { v->hd[0] };
    if (v->hd[1])
        ms.push_back(v->hd[1]);
    put(10);
    t0 = std::chrono::steady_clock::now();
    std::vector<double> ss;
    // the progress over the steps (10 .. 80); a stop asked by the caller ends the sampling at the next step
    const std::function<bool(uint32_t, uint32_t)> on_step = [&](uint32_t done, uint32_t all) {
        put(10 + 70 * done / std::max(1u, all));
        return !(stop && stop->load());
    };
    why = dit_sample(ms, lay, ctx[0].data(), r.steps, v->h3_vshift, v->h3_ashift, vr.data(), ar.data(), &ss, &on_step);
    if (!why.empty())
        return why == "stopped" ? why : "sampling: " + why;
    const double sample_s = secs(t0);
    if (!rrows.empty())
        vr.erase(vr.begin(), vr.begin() + static_cast<std::ptrdiff_t>(rrows.size()));
    put(80);
    // 4. video VAE: the rows back to [24][F][Hl][Wl]
    t0 = std::chrono::steady_clock::now();
    for (uint32_t f = 0; f < F; f++)
        for (uint32_t y = 0; y < h2; y++)
            for (uint32_t x = 0; x < w2; x++)
                for (uint32_t c = 0; c < 24; c++)
                    for (uint32_t py = 0; py < 2; py++)
                        for (uint32_t px = 0; px < 2; px++)
                            nz[((static_cast<size_t>(c) * F + f) * Hl + y * 2 + py) * Wl + x * 2 + px] =
                                vr[((static_cast<size_t>(f) * h2 + y) * w2 + x) * 96 + c * 4 + py * 2 + px];
    std::vector<float> vid;
    why = v->vae[1] ? vae_decode_split(v->vae[0], v->vae[1], nz.data(), F, Hl, Wl, vid) : vae_decode(v->vae[0], nz.data(), F, Hl, Wl, vid);
    if (!why.empty())
        return "vae: " + why;
    const double vae_s = secs(t0);
    put(92);
    // 5. audio VAE: the rows [2 na][32] as [2][32][na]
    t0 = std::chrono::steady_clock::now();
    std::vector<float> za(nva), wav;
    for (uint32_t ch = 0; ch < 2; ch++)
        for (uint32_t i = 0; i < na; i++)
            for (uint32_t k = 0; k < 32; k++)
                za[(static_cast<size_t>(ch) * 32 + k) * na + i] = ar[(static_cast<size_t>(ch) * na + i) * 32 + k];
    why = audio_decode(v->au, za.data(), 2, na, wav);
    if (!why.empty())
        return "audio: " + why;
    const double audio_s = secs(t0);
    put(96);
    // 6. MP4: 8-bit frames as diffusers' encode_video ((x in 0 .. 1) x 255 rounded), the soundtrack as AAC
    t0 = std::chrono::steady_clock::now();
    const size_t FO = static_cast<size_t>(r.height) * r.width;
    if (vid.size() != FO * 3 * r.frames)
        return "vae: " + std::to_string(vid.size() / (FO * 3)) + " frames, " + std::to_string(r.frames) + " asked";
    std::vector<uint8_t> all(FO * 3 * r.frames);
    {
        // the frames shared out to the host's threads
        const uint32_t nw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (uint32_t w = 0; w < nw; w++)
            th.emplace_back([&, w]() {
                for (uint32_t t = w; t < r.frames; t += nw)
                    for (size_t i = 0; i < FO; i++)
                        for (uint32_t c = 0; c < 3; c++)
                        {
                            const float x = (std::fmin(1.f, std::fmax(-1.f, vid[(static_cast<size_t>(c) * r.frames + t) * FO + i])) + 1.f) / 2.f;
                            all[(static_cast<size_t>(t) * FO + i) * 3 + c] = static_cast<uint8_t>(std::lround(x * 255.f));
                        }
            });
        for (auto & x : th)
            x.join();
    }
    mp4_audio_t au;
    au.pcm = wav.data(), au.channels = 2, au.samples = static_cast<uint32_t>(wav.size() / 2), au.rate = 32000;
    why = mp4_encode(all, r.frames, r.width, r.height, r.fps, 20, 0, mp4, &au);
    if (!why.empty())
        return "mp4: " + why;
    const double mp4_s = secs(t0);
    put(100);
    if (times)
    {
        char b[256];
        snprintf(b, sizeof b, "%s%stext %.1f s, sampling %.1f s (%.2f a step), VAE %.1f s, audio %.2f s, MP4 %.1f s",
                 switch_s > 1.0 ? (r.images.empty() ? "transformer/ opened " : "transformer_ref/ opened ") : "",
                 switch_s > 1.0 ? (std::to_string(static_cast<int>(switch_s)) + " s, ").c_str() : "", text_s, sample_s,
                 ss.empty() ? 0.0 : sample_s / static_cast<double>(ss.size()), vae_s, audio_s, mp4_s);
        *times = b;
    }
    return "";
}
} // namespace

std::string video_make(video_model * v, const video_req_t & r, std::string & mp4, std::atomic<uint32_t> * progress, std::string * times,
                       const std::atomic<bool> * stop)
{
    if (v->h3)
        return make_h3(v, r, mp4, progress, times, stop);
    const auto put = [&](uint32_t p) {
        if (progress)
            progress->store(p);
    };
    const uint32_t F = (r.frames - 1) / 4 + 1, H = r.height / 8, W = r.width / 8;
    // 1. text (the negative prompt only with guidance)
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> ctx;
    std::string why = v->distilled ? text_encode(v->te, { r.prompt }, ctx, nullptr) : text_encode(v->te, { r.prompt, r.negative }, ctx, nullptr);
    if (!why.empty())
        return "text: " + why;
    const double text_s = secs(t0);
    put(5);
    // 2. noise, 3. sampling
    std::vector<float> lat(static_cast<size_t>(16) * F * H * W);
    qml_noise_normal(r.seed, lat.size(), lat.data());
    std::vector<wan_dit *> ms = { v->dit[0] };
    if (v->dit[1])
        ms.push_back(v->dit[1]);
    put(10);
    t0 = std::chrono::steady_clock::now();
    std::vector<double> ss;
    const uint32_t nc = static_cast<uint32_t>(ctx[0].size() / 4096);
    if (v->distilled)
        why = wan_sample_euler(ms, lat.data(), F, H, W, ctx[0].data(), nc, r.steps, 5.f, 0.875f, &ss);
    else
        why = wan_sample(ms, lat.data(), F, H, W, ctx[0].data(), nc, ctx[1].data(), static_cast<uint32_t>(ctx[1].size() / 4096), r.steps, 12.f, 4.f, 3.f,
                         0.875f, &ss);
    if (!why.empty())
        return "sampling: " + why;
    const double sample_s = secs(t0);
    put(85);
    // 4. VAE
    t0 = std::chrono::steady_clock::now();
    std::vector<float> vid;
    why = v->vae[1] ? vae_decode_split(v->vae[0], v->vae[1], lat.data(), F, H, W, vid) : vae_decode(v->vae[0], lat.data(), F, H, W, vid);
    if (!why.empty())
        return "vae: " + why;
    const double vae_s = secs(t0);
    put(95);
    // 5. MP4: 8-bit frames as the reference's save_video ((x + 1) / 2 x 255 truncated)
    t0 = std::chrono::steady_clock::now();
    const size_t FO = static_cast<size_t>(r.height) * r.width;
    std::vector<uint8_t> all(FO * 3 * r.frames);
    for (uint32_t t = 0; t < r.frames; t++)
        for (size_t i = 0; i < FO; i++)
            for (uint32_t c = 0; c < 3; c++)
            {
                const float x = vid[(static_cast<size_t>(c) * r.frames + t) * FO + i];
                all[(static_cast<size_t>(t) * FO + i) * 3 + c] = static_cast<uint8_t>(((std::fmin(1.f, std::fmax(-1.f, x)) + 1.f) / 2.f) * 255.f);
            }
    why = mp4_encode(all, r.frames, r.width, r.height, r.fps, 20, 0, mp4);
    if (!why.empty())
        return "mp4: " + why;
    const double mp4_s = secs(t0);
    put(100);
    if (times)
    {
        char b[256];
        snprintf(b, sizeof b, "text %.1f s, sampling %.1f s (%.2f a step), VAE %.1f s, MP4 %.1f s", text_s, sample_s,
                 ss.empty() ? 0.0 : sample_s / static_cast<double>(ss.size()), vae_s, mp4_s);
        *times = b;
    }
    return "";
}
