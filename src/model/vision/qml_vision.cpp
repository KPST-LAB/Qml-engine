// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/vision/qml_vision.cpp — vision encoder and projector of an mmproj GGUF (see qml_vision.h)

#include "model/vision/qml_vision.h"
#include "model/vision/qml_vision_vit.h"
#include "model/qml_model_load.h"
#include "model/gguf/qml_gguf_model.h"
#include "common/qml_common.h"

#include "model/gguf/qml_gguf_file.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"            // qml_image_decode.h (stb_image): static, most loaders unused
#include "common/qml_image_decode.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <sys/stat.h>
#include <climits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace
{
} // namespace

//------------------------------------------------------------
//Type : qml_vision — encoder state
//------------------------------------------------------------
struct qml_vision
{
    qml_model_base_t *                   m = nullptr;
    qml_backend_t *                      be = nullptr;
    uint32_t                             image = 0, patch = 0, D = 0, H = 0, n_out = 0;
    float                                eps = 1e-6f, mean[3] = { 0.5f, 0.5f, 0.5f }, std_[3] = { 0.5f, 0.5f, 0.5f };
    bool                                 g3 = false;     // gemma3: the fixed square (qml_vision_preprocess), the encoder's kind gemma3
    qml_vision_vit *                     vt = nullptr;   // the ViT encoder's kinds (gemma4v, qwen2vl_merger, qwen2.5vl_merger)
    bool                                 unit = false;   // the ViT kinds: 2 x - 1 after (x / 255 - mean) / std (gemma4v)
    std::string                          projector;      // clip.projector_type
    uint32_t                             video_rows = 0; // a video's frames one by one, each at most this many rows
                                                         // (qml_vision_set_video; 0 = this kind takes no frames so)
    // qml_vision_unload: vt keeps the sizes only, each encode makes run from the file (path) and the next unload frees it
    std::string                          path;                 // (dir: a Mistral folder)
    bool                                 dir = false;
    bool                                 unloaded = false;
    qml_vision_vit *                     run = nullptr;
    std::mutex                           run_mu;
};

namespace
{
//------------------------------------------------------------
//Func : resample_weights
//Pillow's separable resampling (libImaging/Resample.c), bilinear or bicubic (a = -0.5) filter: for each output pixel the
//input range and its weights, centers at +0.5, the filter widened by the scale when shrinking, weights normalized then
//fixed point (22 bits, rounded half away from zero)
//  in: in_n, out_n — sizes; bounds (out) — first input and count per output; w (out) — weights, ksize per output; cubic
// out: ksize
//------------------------------------------------------------
int resample_weights(int in_n, int out_n, std::vector<int> & bounds, std::vector<int32_t> & w, bool cubic = false)
{
    const int bits = 22;
    const double scale = QML_CAST(double, in_n) / out_n, fs = std::max(1.0, scale), support = (cubic ? 2.0 : 1.0) * fs;
    auto filter = [cubic](double x) {
        x = std::fabs(x);
        if (!cubic)
            return x < 1.0 ? 1.0 - x : 0.0;
        const double a = -0.5;
        return x < 1.0 ? ((a + 2.0) * x - (a + 3.0)) * x * x + 1 : x < 2.0 ? (((x - 5) * x + 8) * x - 4) * a : 0.0;
    };
    const int ksize = QML_CAST(int, std::ceil(support)) * 2 + 1;
    std::vector<double> pre(QML_CAST(size_t, out_n) * QML_CAST(size_t, ksize), 0.0);
    bounds.assign(QML_CAST(size_t, out_n) * 2, 0);
    for (int xx = 0; xx < out_n; xx++)
    {
        const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
        int xmin = QML_CAST(int, center - support + 0.5), xmax = QML_CAST(int, center + support + 0.5);
        xmin = std::max(xmin, 0);
        xmax = std::min(xmax, in_n) - xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++)
        {
            const double f = filter((x + xmin - center + 0.5) * ss);
            pre[QML_CAST(size_t, xx) * QML_CAST(size_t, ksize) + QML_CAST(size_t, x)] = f;
            ww += f;
        }
        for (int x = 0; x < xmax && QML_FLOAT_NOT_EQ(ww, 0.0); x++)
            pre[QML_CAST(size_t, xx) * QML_CAST(size_t, ksize) + QML_CAST(size_t, x)] /= ww;
        bounds[QML_CAST(size_t, xx) * 2] = xmin;
        bounds[QML_CAST(size_t, xx) * 2 + 1] = xmax;
    }
    w.resize(pre.size());
    const double one = std::ldexp(1.0, bits);
    for (size_t i = 0; i < pre.size(); i++)
        w[i] = QML_CAST(int32_t, pre[i] * one + (pre[i] < 0 ? -0.5 : 0.5));
    return ksize;
}

//------------------------------------------------------------
//Func : resize_bilinear
//RGB bytes resized as Pillow's BILINEAR (or BICUBIC) resize (the horizontal pass, then the vertical one; a side of the same
//size is not resampled), as llama.cpp (mtmd-image.cpp resize_pillow) and the HF image processors
//  in: src, w, h — RGB rows; ow, oh — target size; out (out) — ow x oh RGB; cubic — bicubic filter
// out: none
//------------------------------------------------------------
void resize_bilinear(const uint8_t * src, int w, int h, int ow, int oh, std::vector<uint8_t> & out, bool cubic = false)
{
    const int bits = 22;
    auto clip8 = [](int32_t v) { return QML_CAST(uint8_t, v < 0 ? 0 : v > 255 ? 255 : v); };
    std::vector<uint8_t> tmp(src, src + QML_CAST(size_t, w) * QML_CAST(size_t, h) * 3);
    if (ow != w)
    {
        std::vector<int> b;
        std::vector<int32_t> k;
        const int ks = resample_weights(w, ow, b, k, cubic);
        std::vector<uint8_t> o(QML_CAST(size_t, ow) * QML_CAST(size_t, h) * 3);
        for (int y = 0; y < h; y++)
            for (int xx = 0; xx < ow; xx++)
            {
                const uint8_t * p = tmp.data() + (QML_CAST(size_t, y) * QML_CAST(size_t, w) + QML_CAST(size_t, b[QML_CAST(size_t, xx) * 2])) * 3;
                const int32_t * kk = &k[QML_CAST(size_t, xx) * QML_CAST(size_t, ks)];
                int32_t a0 = 1 << (bits - 1), a1 = a0, a2 = a0;
                for (int x = 0; x < b[QML_CAST(size_t, xx) * 2 + 1]; x++, p += 3)
                {
                    a0 += p[0] * kk[x];
                    a1 += p[1] * kk[x];
                    a2 += p[2] * kk[x];
                }
                uint8_t * d = o.data() + (QML_CAST(size_t, y) * QML_CAST(size_t, ow) + QML_CAST(size_t, xx)) * 3;
                d[0] = clip8(a0 >> bits), d[1] = clip8(a1 >> bits), d[2] = clip8(a2 >> bits);
            }
        tmp.swap(o);
    }
    if (oh != h)
    {
        std::vector<int> b;
        std::vector<int32_t> k;
        const int ks = resample_weights(h, oh, b, k, cubic);
        const size_t row = QML_CAST(size_t, ow) * 3;
        std::vector<uint8_t> o(row * QML_CAST(size_t, oh));
        std::vector<int32_t> acc(row);
        for (int yy = 0; yy < oh; yy++)
        {
            std::fill(acc.begin(), acc.end(), 1 << (bits - 1));
            for (int y = 0; y < b[QML_CAST(size_t, yy) * 2 + 1]; y++)
            {
                const uint8_t * r = tmp.data() + QML_CAST(size_t, b[QML_CAST(size_t, yy) * 2] + y) * row;
                const int32_t kw = k[QML_CAST(size_t, yy) * QML_CAST(size_t, ks) + QML_CAST(size_t, y)];
                for (size_t i = 0; i < row; i++)
                    acc[i] += r[i] * kw;
            }
            for (size_t i = 0; i < row; i++)
                o[QML_CAST(size_t, yy) * row + i] = clip8(acc[i] >> bits);
        }
        tmp.swap(o);
    }
    out.swap(tmp);
}

//------------------------------------------------------------
//Func : area_weights
//OpenCV's INTER_AREA along one axis: shrinking (both axes), each output pixel the mean of the input it covers, edge pixels by
//their covered part; else linear between two pixels with INTER_AREA's position (the output pixel's part past an input edge)
//  in: in_n, out_n; mean — the shrinking form; at (out) — first input and count per output; w (out) — the weights in order
// out: none
//------------------------------------------------------------
void area_weights(int in_n, int out_n, bool mean, std::vector<int> & at, std::vector<float> & w)
{
    const double sc = QML_CAST(double, in_n) / out_n;
    at.clear(), w.clear();
    for (int o = 0; o < out_n; o++)
    {
        const size_t w0 = w.size();
        int a = 0;
        if (mean)
        {
            const double lo = o * sc, hi = std::min(lo + sc, QML_CAST(double, in_n));
            a = std::min(QML_CAST(int, std::floor(lo + 1e-9)), in_n - 1);
            for (int i = a; i < in_n && i < hi - 1e-9; i++)
                w.push_back(QML_CAST(float, (std::min(hi, i + 1.0) - std::max(lo, QML_CAST(double, i))) / (hi - lo)));
        }
        else
        {
            a = std::min(QML_CAST(int, std::floor(o * sc)), in_n - 1);
            const double f0 = (o + 1) - (a + 1) / sc, f = f0 <= 0 ? 0.0 : f0 - std::floor(f0);
            w.push_back(QML_CAST(float, a + 1 < in_n ? 1.0 - f : 1.0));
            if (a + 1 < in_n)
                w.push_back(QML_CAST(float, f));
        }
        at.push_back(a), at.push_back(QML_CAST(int, w.size() - w0));
    }
}

//------------------------------------------------------------
//Func : resize_area
//RGB bytes resized as mistral_common does (2.0: cv2.resize of the fp32 image, INTER_AREA): the values stay fp32
//  in: src, w, h; ow, oh; out (out) — ow x oh x 3 floats (0 .. 255)
// out: none
//------------------------------------------------------------
void resize_area(const uint8_t * src, int w, int h, int ow, int oh, std::vector<float> & out)
{
    const bool mean = w >= ow && h >= oh;
    std::vector<int> ax, ay;
    std::vector<float> wx, wy;
    area_weights(w, ow, mean, ax, wx), area_weights(h, oh, mean, ay, wy);
    const size_t row = QML_CAST(size_t, ow) * 3;
    out.assign(row * QML_CAST(size_t, oh), 0.0f);
    std::vector<float> line(row);
    int have = -1;
    const float * kw = wy.data();
    for (int y = 0; y < oh; y++)
        for (int k = 0; k < ay[QML_CAST(size_t, y) * 2 + 1]; k++, kw++)
        {
            const int sy = ay[QML_CAST(size_t, y) * 2] + k;
            if (sy != have)                                    // input row sy along x (an edge row serves two output rows)
            {
                const uint8_t * p = src + QML_CAST(size_t, sy) * QML_CAST(size_t, w) * 3;
                const float * kx = wx.data();
                for (int x = 0; x < ow; x++)
                {
                    float v[3] = { 0.0f, 0.0f, 0.0f };
                    const uint8_t * q = p + QML_CAST(size_t, ax[QML_CAST(size_t, x) * 2]) * 3;
                    for (int i = 0; i < ax[QML_CAST(size_t, x) * 2 + 1]; i++, kx++, q += 3)
                        v[0] += *kx * q[0], v[1] += *kx * q[1], v[2] += *kx * q[2];
                    memcpy(&line[QML_CAST(size_t, x) * 3], v, sizeof v);
                }
                have = sy;
            }
            float * o = &out[QML_CAST(size_t, y) * row];
            for (size_t i = 0; i < row; i++)
                o[i] += *kw * line[i];
        }
}

//------------------------------------------------------------
//Func : on_white
//an image with an alpha channel over white (mistral_common _convert_to_rgb), as RGB
//  in: px — RGBA rows, rewritten as RGB rows in place; n — pixels
// out: none
//------------------------------------------------------------
void on_white(uint8_t * px, size_t n)
{
    for (size_t i = 0; i < n; i++)
    {
        const uint32_t a = px[4 * i + 3];
        for (size_t k = 0; k < 3; k++)
            px[3 * i + k] = QML_CAST(uint8_t, (px[4 * i + k] * a + 255u * (255u - a) + 127u) / 255u);
    }
}

//------------------------------------------------------------
//Func : resize_corner
//llama.cpp's former img_tool::resize_bilinear (the qwen3vl kind's resize): corner-aligned bilinear, each value truncated to a byte
//  in: src — w x h x 3; w, h; ow, oh; out (out) — ow x oh x 3
// out: none
//------------------------------------------------------------
void resize_corner(const uint8_t * src, int w, int h, int ow, int oh, std::vector<uint8_t> & out)
{
    auto lerp = [](float s, float e, float t) { return s + (e - s) * t; };
    out.resize(QML_CAST(size_t, ow) * QML_CAST(size_t, oh) * 3);
    const float xr = ow > 1 ? QML_CAST(float, w - 1) / QML_CAST(float, ow - 1) : 0.0f, yr = oh > 1 ? QML_CAST(float, h - 1) / QML_CAST(float, oh - 1) : 0.0f;
    for (int y = 0; y < oh; y++)
        for (int x = 0; x < ow; x++)
        {
            const float fx = QML_CAST(float, x) * xr, fy = QML_CAST(float, y) * yr;
            const int x0 = std::min(QML_CAST(int, fx), w - 1), y0 = std::min(QML_CAST(int, fy), h - 1), x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
            const float dx = fx - QML_CAST(float, x0), dy = fy - QML_CAST(float, y0);
            for (int c = 0; c < 3; c++)
            {
                const float top = lerp(src[(QML_CAST(size_t, y0) * QML_CAST(size_t, w) + QML_CAST(size_t, x0)) * 3 + QML_CAST(size_t, c)], src[(QML_CAST(size_t, y0) * QML_CAST(size_t, w) + QML_CAST(size_t, x1)) * 3 + QML_CAST(size_t, c)], dx);
                const float bot = lerp(src[(QML_CAST(size_t, y1) * QML_CAST(size_t, w) + QML_CAST(size_t, x0)) * 3 + QML_CAST(size_t, c)], src[(QML_CAST(size_t, y1) * QML_CAST(size_t, w) + QML_CAST(size_t, x1)) * 3 + QML_CAST(size_t, c)], dx);
                out[(QML_CAST(size_t, y) * QML_CAST(size_t, ow) + QML_CAST(size_t, x)) * 3 + QML_CAST(size_t, c)] = QML_CAST(uint8_t, lerp(top, bot, dy));
            }
        }
}

//------------------------------------------------------------
//Func : target_size
//llama.cpp img_tool::calc_size_preserved_ratio (min / max pixels): sides rounded to multiples of align, scaled down to the
//largest or up to the smallest image
//  in: w, h; align; min_px, max_px; tw, th (out)
// out: none
//------------------------------------------------------------
void target_size(int w, int h, int align, int min_px, int max_px, int * tw, int * th)
{
    auto round_f = [align](float x) { return QML_CAST(int, std::round(x / QML_CAST(float, align))) * align; };
    auto ceil_f = [align](float x) { return QML_CAST(int, std::ceil(x / QML_CAST(float, align))) * align; };
    auto floor_f = [align](float x) { return QML_CAST(int, std::floor(x / QML_CAST(float, align))) * align; };
    int hb = std::max(align, round_f(QML_CAST(float, h))), wb = std::max(align, round_f(QML_CAST(float, w)));
    if (hb * wb > max_px)
    {
        const float beta = std::sqrt(QML_CAST(float, h * w) / QML_CAST(float, max_px));
        hb = std::max(align, floor_f(QML_CAST(float, h) / beta));
        wb = std::max(align, floor_f(QML_CAST(float, w) / beta));
    }
    else if (hb * wb < min_px)
    {
        const float beta = std::sqrt(QML_CAST(float, min_px) / QML_CAST(float, h * w));
        hb = ceil_f(QML_CAST(float, h) * beta);
        wb = ceil_f(QML_CAST(float, w) * beta);
    }
    *tw = wb, *th = hb;
}

//------------------------------------------------------------
//Func : vit_size
//the size the ViT encoder's kind takes an image at (llama.cpp mtmd_image_preprocessor_dyn_size)
//  in: v; w, h — the image; tw, th (out)
// out: none
//------------------------------------------------------------
void vit_size(const qml_vision * v, int w, int h, int * tw, int * th, uint32_t cap = 0)
{
    uint32_t lo = 0, hi = 0;
    qml_vision_vit_limits(v->vt, &lo, &hi);
    const int al = QML_CAST(int, qml_vision_vit_align(v->vt));
    if (const uint32_t side = qml_vision_vit_side_max(v->vt))
    {
        // mistral_common ImageEncoder: the longest side down to side_max with the aspect kept, each side up to a multiple of al
        const double r = std::max(QML_CAST(double, h) / side, QML_CAST(double, w) / side);
        if (r > 1.0)
            w = std::max(QML_CAST(int, std::lrint(w / r)), 1), h = std::max(QML_CAST(int, std::lrint(h / r)), 1);
        *tw = ((w - 1) / al + 1) * al, *th = ((h - 1) / al + 1) * al;
        return;
    }
    if (cap)
    {
        // a video frame under the media spec's row limit, as the model's processor sizes it (Gemma 4
        // get_aspect_ratio_preserving_size): scaled up or down to the budget of cap rows with its aspect kept, each side taken
        // down to a multiple of the alignment (never above the budget); a side that comes to 0 is one alignment, the other
        // its ratio (at most cap alignments)
        const double f = std::sqrt(QML_CAST(double, cap) * al * al / (QML_CAST(double, w) * h));
        int bh = QML_CAST(int, std::floor(h * f / al)) * al, bw = QML_CAST(int, std::floor(w * f / al)) * al;
        const int most = QML_CAST(int, std::min(cap, hi)) * al;
        if (!bh && !bw)
            bh = bw = al;
        else if (!bh)
            bh = al, bw = std::min(QML_CAST(int, std::floor(QML_CAST(double, w) / h)) * al, most);
        else if (!bw)
            bw = al, bh = std::min(QML_CAST(int, std::floor(QML_CAST(double, h) / w)) * al, most);
        *tw = bw, *th = bh;
        return;
    }
    target_size(w, h, al, QML_CAST(int, lo) * al * al, QML_CAST(int, hi) * al * al, tw, th);
}

//------------------------------------------------------------
//Type : tile_t — a part of an image the encoder takes at its fixed size: the source rectangle in the image resized to rw x rh
//       (rw 0: the whole image stretched to the size)
//------------------------------------------------------------
struct tile_t
{
    int rw = 0, rh = 0, x = 0, y = 0;
};

//------------------------------------------------------------
//Func : tiles_of
//the encoder inputs of an image of a fixed-size kind, in order: internvl as llama.cpp mtmd (llava-uhd with the InternVL tile
//grids a x b, 1 .. 12 tiles: an image past the size in a side resized into the best grid (PAD_CEIL) and cut into its tiles,
//then the whole image stretched to the size (PAD_NONE); smaller images the stretched one only); idefics3 as llama.cpp mtmd
//without a longest edge (llava-uhd: the grid of the sides rounded to tiles, at least 1 x 1, always cut, then the whole image);
//mlp one input (rw -1: the image fitted with its aspect, PAD_CEIL)
//  in: v; w, h — the image
// out: tiles
//------------------------------------------------------------
std::vector<tile_t> tiles_of(const qml_vision * v, int w, int h)
{
    const int S = QML_CAST(int, v->image);
    std::vector<tile_t> t;
    if (v->projector == "mlp")
    {
        tile_t a;
        a.rw = -1;
        t.push_back(a);
        return t;
    }
    if (v->projector == "idefics3")
    {
        const int gx = std::max(1, QML_CAST(int, std::lround(QML_CAST(float, w) / QML_CAST(float, S)))), gy = std::max(1, QML_CAST(int, std::lround(QML_CAST(float, h) / QML_CAST(float, S))));
        for (int y = 0; y < gy * S; y += S)
            for (int x = 0; x < gx * S; x += S)
            {
                tile_t a;
                a.rw = gx * S, a.rh = gy * S, a.x = x, a.y = y;
                t.push_back(a);
            }
    }
    else if (w > S || h > S)
    {
        // select_best_resolution over the grids a x b (a, b >= 1, a b <= 12) in llama.cpp's order
        int best_w = 0, best_h = 0;
        long best_eff = 0, best_waste = LONG_MAX;
        for (int a = 1; a <= 12; a++)
            for (int b = std::max((1 + a - 1) / a, 1); b <= 12 / a; b++)
            {
                const int cw = a * S, ch = b * S;
                const float sc = std::min(QML_CAST(float, cw) / QML_CAST(float, w), QML_CAST(float, ch) / QML_CAST(float, h));
                const long eff = std::min(QML_CAST(long, QML_CAST(int, QML_CAST(float, w) * sc)) * QML_CAST(long, QML_CAST(int, QML_CAST(float, h) * sc)), QML_CAST(long, w) * h), waste = QML_CAST(long, cw) * ch - eff;
                if (eff > best_eff || (eff == best_eff && waste < best_waste))
                    best_eff = eff, best_waste = waste, best_w = cw, best_h = ch;
            }
        for (int y = 0; y < best_h; y += S)
            for (int x = 0; x < best_w; x += S)
            {
                tile_t a;
                a.rw = best_w, a.rh = best_h, a.x = x, a.y = y;
                t.push_back(a);
            }
    }
    t.push_back(tile_t());                                     // the whole image (internvl: last)
    return t;
}

//------------------------------------------------------------
//Func : tile_image
//one encoder input of a fixed-size kind: the tile cut from the image resized (Pillow bicubic) into rw x rh with its aspect kept
//and centered on the pad color (PAD_CEIL), or the image stretched to the size; normalized
//  in: v; px, w, h; a — tile; out (out) — 3 planes of size x size
// out: none
//------------------------------------------------------------
void tile_image(const qml_vision * v, const uint8_t * px, int w, int h, const tile_t & a, std::vector<float> & out)
{
    const int S = QML_CAST(int, v->image);
    const uint8_t pad[3] = { v->projector == "mlp" ? QML_CAST(uint8_t, 122) : QML_CAST(uint8_t, 0), v->projector == "mlp" ? QML_CAST(uint8_t, 116) : QML_CAST(uint8_t, 0),
                             v->projector == "mlp" ? QML_CAST(uint8_t, 104) : QML_CAST(uint8_t, 0) };   // llama.cpp: LLaVA's pad color
    std::vector<uint8_t> canvas, rs;
    int cw = S, ch = S;
    if (a.rw == 0)
        resize_bilinear(px, w, h, S, S, canvas, true);
    else
    {
        cw = a.rw < 0 ? S : a.rw, ch = a.rw < 0 ? S : a.rh;
        const float sc = std::min(QML_CAST(float, cw) / QML_CAST(float, w), QML_CAST(float, ch) / QML_CAST(float, h));
        const int nw = std::min(QML_CAST(int, std::ceil(QML_CAST(float, w) * sc)), cw), nh = std::min(QML_CAST(int, std::ceil(QML_CAST(float, h) * sc)), ch);
        resize_bilinear(px, w, h, nw, nh, rs, true);
        canvas.assign(QML_CAST(size_t, cw) * QML_CAST(size_t, ch) * 3, 0);
        for (size_t i = 0; i < canvas.size(); i++)
            canvas[i] = pad[i % 3];
        const int ox = (cw - nw) / 2, oy = (ch - nh) / 2;
        for (int y = 0; y < nh; y++)
            memcpy(&canvas[(QML_CAST(size_t, y + oy) * QML_CAST(size_t, cw) + QML_CAST(size_t, ox)) * 3], &rs[QML_CAST(size_t, y) * QML_CAST(size_t, nw) * 3], QML_CAST(size_t, nw) * 3);
    }
    const int x0 = a.rw > 0 ? a.x : 0, y0 = a.rw > 0 ? a.y : 0;
    const size_t plane = QML_CAST(size_t, S) * QML_CAST(size_t, S);
    out.resize(3 * plane);
    for (int y = 0; y < S; y++)
        for (int x = 0; x < S; x++)
            for (int k = 0; k < 3; k++)
                out[QML_CAST(size_t, k) * plane + QML_CAST(size_t, y) * QML_CAST(size_t, S) + QML_CAST(size_t, x)] = (QML_CAST(float, canvas[(QML_CAST(size_t, y + y0) * QML_CAST(size_t, cw) + QML_CAST(size_t, x) + QML_CAST(size_t, x0)) * 3 + QML_CAST(size_t, k)]) / 255.0f - v->mean[k]) / v->std_[k];
}

//------------------------------------------------------------
//Func : unit_of
//  in: v; x — a normalized value
// out: 2 x - 1 for the kinds that scale to [-1, 1] (gemma4v), else x
//------------------------------------------------------------
float unit_of(const qml_vision * v, float x)
{
    return v->unit ? 2.0f * x - 1.0f : x;
}

//------------------------------------------------------------
//Func : vit_image
//as llama.cpp for gemma4v, qwen2vl and qwen2.5vl: the image resized into the target size with its aspect kept (sides rounded
//up; Pillow bicubic), centered on black (PAD_CEIL); then x / 255, (x - mean) / std, and for gemma4v 2 x - 1 (the graph's
//scale_bias)
//  in: v; px, w, h — RGB rows; tw, th — target size; out (out) — 3 planes of th x tw floats
// out: none
//------------------------------------------------------------
void vit_image(const qml_vision * v, const uint8_t * px, int w, int h, int tw, int th, std::vector<float> & out)
{
    if (v->dir)                                                 // a Mistral folder: stretched to the size, no frame
    {
        std::vector<float> f;
        resize_area(px, w, h, tw, th, f);
        const size_t n = QML_CAST(size_t, tw) * QML_CAST(size_t, th);
        out.resize(3 * n);
        for (size_t i = 0; i < n; i++)
            for (size_t k = 0; k < 3; k++)
                out[k * n + i] = (f[3 * i + k] / 255.0f - v->mean[k]) / v->std_[k];
        return;
    }
    std::vector<uint8_t> rs;
    int nw = tw, nh = th, ox = 0, oy = 0;
    if (w == tw && h == th)
        rs.assign(px, px + QML_CAST(size_t, w) * QML_CAST(size_t, h) * 3);
    else
    {
        const float sc = std::min(QML_CAST(float, tw) / QML_CAST(float, w), QML_CAST(float, th) / QML_CAST(float, h));
        nw = std::min(QML_CAST(int, std::ceil(QML_CAST(float, w) * sc)), tw), nh = std::min(QML_CAST(int, std::ceil(QML_CAST(float, h) * sc)), th);
        ox = (tw - nw) / 2, oy = (th - nh) / 2;
        if (v->projector == "qwen3vl_merger")                  // as the qwen3vl encoder resized before (llama.cpp's former bilinear)
            resize_corner(px, w, h, nw, nh, rs);
        else
            resize_bilinear(px, w, h, nw, nh, rs, true);
    }
    const size_t plane = QML_CAST(size_t, tw) * QML_CAST(size_t, th);
    out.resize(3 * plane);
    for (int k = 0; k < 3; k++)                                // the black frame
        std::fill(out.begin() + QML_CAST(long, QML_CAST(size_t, k) * plane), out.begin() + QML_CAST(long, QML_CAST(size_t, k + 1) * plane), unit_of(v, (0.0f - v->mean[k]) / v->std_[k]));
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++)
            for (int k = 0; k < 3; k++)
                out[QML_CAST(size_t, k) * plane + QML_CAST(size_t, y + oy) * QML_CAST(size_t, tw) + QML_CAST(size_t, x + ox)] =
                    unit_of(v, (QML_CAST(float, rs[(QML_CAST(size_t, y) * QML_CAST(size_t, nw) + QML_CAST(size_t, x)) * 3 + QML_CAST(size_t, k)]) / 255.0f - v->mean[k]) / v->std_[k]);
}
} // namespace

//------------------------------------------------------------
//Func : qml_vision_create
//  in: path; be; out (out)
// out: see qml_vision.h
//------------------------------------------------------------
qml_status_t qml_vision_create(const char * path, qml_backend_t * be, qml_vision_t ** out)
{
    *out = nullptr;
    if (!be)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vision encoder needs a backend");
    qml_model_params_t mp;
    memset(&mp, 0, sizeof mp);
    qml_vision * v = new qml_vision;
    v->be = be, v->path = path;
    struct stat sb;
    if (stat(path, &sb) == 0 && S_ISDIR(sb.st_mode))
    {
        // a folder: the vision encoder of a model in mistral_common's format (Mistral 5), the mean / std of its ImageEncoder
        const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f }, sd[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
        memcpy(v->mean, mean, sizeof mean), memcpy(v->std_, sd, sizeof sd);
        v->dir = true, v->projector = "pixtral";
        const qml_status_t sd_st = stat((v->path + "/params.json").c_str(), &sb) != 0
                                       ? qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: the vision file is a GGUF file or a folder with params.json", path)
                                   : be->kind != QML_BACKEND_CUDA
                                       ? qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: pixtral needs a CUDA backend")
                                       : qml_vision_vit_create_dir(path, "", be->device_index, 0, &v->vt);
        if (sd_st != QML_OK)
        {
            qml_vision_destroy(v);
            return sd_st;
        }
        *out = v;
        return QML_OK;
    }
    qml_status_t st = qml_model_open(path, &mp, &v->m);
    if (st != QML_OK)
    {
        delete v;
        return st;
    }
    const qml_gguf_model_t * gm = qml_gguf_cast(v->m);
    if (!gm)                                          // an HF directory: the vision file is an mmproj GGUF
    {
        qml_model_close(v->m);
        delete v;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "%s: the vision file is a GGUF file", path);
    }
    const qml_gguf_t * g = gm->gguf;
    auto str = [&](const char * k) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? std::string(qml_gguf_get_val_str(g, i)) : std::string();
    };
    // the projector's name: clip.projector_type, or clip.vision.projector_type in files of newer converters (Gemma 4)
    // (older LLaVA files have neither: clip.has_llava_projector names the mlp projector, as llama.cpp reads them)
    std::string ptype = !str("clip.projector_type").empty() ? str("clip.projector_type") : str("clip.vision.projector_type");
    const int64_t kl = qml_gguf_find_key(g, "clip.has_llava_projector");
    if (ptype.empty() && kl >= 0 && qml_gguf_get_val_bool(g, kl))
        ptype = "mlp";
    v->projector = ptype;
    auto u32 = [&](const char * k, uint32_t def) {
        const int64_t i = qml_gguf_find_key(g, k);
        return i >= 0 ? qml_gguf_get_val_u32(g, i) : def;
    };
    if (str("general.architecture") != "clip")
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: architecture '%s' (an mmproj GGUF, clip)",
                           str("general.architecture").c_str());
    else if (ptype == "gemma4v" || ptype == "qwen2vl_merger" || ptype == "qwen2.5vl_merger" || ptype == "qwen3vl_merger" || ptype == "pixtral" ||
             ptype == "internvl" || ptype == "mlp" || ptype == "idefics3")
    {
        // the ViT encoder's kinds on the backend's CUDA device; the image's mean / std from the file
        if (be->kind != QML_BACKEND_CUDA)
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: %s needs a CUDA backend", ptype.c_str());
        v->unit = ptype == "gemma4v";                          // gemma4v: values to [-1, 1] after the mean / std
        if (ptype == "internvl" || ptype == "mlp" || ptype == "idefics3")   // fixed-size kinds: tiles of image_size
            v->image = u32("clip.vision.image_size", 0);
        if (ptype == "idefics3" && qml_gguf_find_key(g, "clip.vision.preproc_image_size") >= 0)
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: idefics3 with a longest edge "
                               "(clip.vision.preproc_image_size: Lanczos resizing, not built)");
        for (int which = 0; which < 2 && st == QML_OK; which++)
        {
            const int64_t k = qml_gguf_find_key(g, which ? "clip.vision.image_std" : "clip.vision.image_mean");
            if (k >= 0 && qml_gguf_get_arr_type(g, k) == QML_GGUF_TYPE_FLOAT32 && qml_gguf_get_arr_n(g, k) == 3)
                memcpy(which ? v->std_ : v->mean, qml_gguf_get_arr_data(g, k), sizeof(float) * 3);
            else if (ptype == "qwen3vl_merger")                // the qwen3vl encoder's 0.5 / 0.5 when the file has none
                continue;
            else if (!which)
                v->mean[0] = v->mean[1] = v->mean[2] = 0.0f;   // llama.cpp: 0 mean, 1 std when the file has none
            else
                v->std_[0] = v->std_[1] = v->std_[2] = 1.0f;
        }
        if (st == QML_OK)
            st = qml_vision_vit_create(g, path, be->device_index, &v->vt);
        if (st != QML_OK)
        {
            qml_vision_destroy(v);
            return st;
        }
        *out = v;
        return QML_OK;
    }
    else if (ptype != "gemma3")
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: projector '%s' (gemma3, gemma4v, idefics3, internvl, mlp, pixtral, "
                           "qwen2vl_merger, qwen2.5vl_merger, qwen3vl_merger)",
                           ptype.c_str());
    else if (be->kind != QML_BACKEND_CUDA)
        st = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: gemma3 needs a CUDA backend");
    if (st == QML_OK)
    {
        const int64_t ke = qml_gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
        if (ke >= 0)
            v->eps = qml_gguf_get_val_f32(g, ke);
        for (int which = 0; which < 2; which++)
        {
            const int64_t k = qml_gguf_find_key(g, which ? "clip.vision.image_std" : "clip.vision.image_mean");
            if (k >= 0 && qml_gguf_get_arr_type(g, k) == QML_GGUF_TYPE_FLOAT32 && qml_gguf_get_arr_n(g, k) == 3)
                memcpy(which ? v->std_ : v->mean, qml_gguf_get_arr_data(g, k), sizeof(float) * 3);
        }
        v->image = u32("clip.vision.image_size", 0);
        v->patch = u32("clip.vision.patch_size", 0);
        v->D = u32("clip.vision.embedding_length", 0);
        v->H = u32("clip.vision.attention.head_count", 0);
        if (!v->image || !v->patch || v->image % v->patch || !v->D || !v->H || v->D % v->H || !u32("clip.vision.block_count", 0))
            st = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vision hyperparameters");
    }
    if (st == QML_OK)
        st = qml_vision_vit_create(g, path, be->device_index, &v->vt);         // Gemma 3: the ViT encoder's kind gemma3
    if (st != QML_OK)
    {
        qml_vision_destroy(v);
        return st;
    }
    uint32_t lo = 0;
    qml_vision_vit_limits(v->vt, &lo, &v->n_out);
    v->g3 = true;
    *out = v;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vision_destroy
//  in: v
// out: none
//------------------------------------------------------------
void qml_vision_destroy(qml_vision_t * v)
{
    if (!v)
        return;
    qml_vision_vit_destroy(v->run);
    qml_vision_vit_destroy(v->vt);
    qml_model_close(v->m);
    delete v;
}

//------------------------------------------------------------
//Func : qml_vision_get_info
//  in: v; out (out)
// out: none
//------------------------------------------------------------
void qml_vision_get_info(const qml_vision_t * v, qml_vision_info_t * out)
{
    memset(out, 0, sizeof *out);
    out->projector = v->projector.c_str();
    if (v->vt && !v->g3)
    {
        out->image_size = 0, out->n_rows = 0;                  // the size follows the image
        out->patch_size = v->projector == "qwen3vl_merger" ? qml_vision_vit_align(v->vt) / 2 : qml_vision_vit_align(v->vt);
        out->n_embd = qml_vision_vit_n_embd(v->vt);
        out->n_deepstack = qml_vision_vit_n_deepstack(v->vt);
        return;
    }
    out->image_size = v->image;
    out->patch_size = v->patch;
    out->n_rows = v->n_out;
    out->n_embd = qml_vision_vit_n_embd(v->vt);
}

static bool is_frames(const uint8_t * data, size_t n);

//------------------------------------------------------------
//Func : enc_of
//the encoder an encode runs on: the one made for it after qml_vision_unload, else the one made with v
//  in: v
// out: encoder
//------------------------------------------------------------
static qml_vision_vit * enc_of(qml_vision_t * v)
{
    return v->run ? v->run : v->vt;
}

//------------------------------------------------------------
//Func : qml_vision_image_rows
//Gemma 3: the fixed square grid; Qwen: the merged grid of the image's resized size; a video's frames of a kind that
//takes them one by one (qml_vision_set_video): one frame's grid under the frames' row limit
//  in: v; data, n; nx, ny (out)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_vision_image_rows(const qml_vision_t * v, const uint8_t * data, size_t n, uint32_t * nx, uint32_t * ny)
{
    int w = 0, h = 0, c = 0;
    if (!n || n >= (size_t) INT32_MAX || !stbi_info_from_memory(data, QML_CAST(int, n), &w, &h, &c) || w <= 0 || h <= 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vision: not an image");
    if (v->vt && !v->g3)
    {
        int tw = 0, th = 0;
        if (v->image)                                          // fixed-size kinds: rows of every tile as one line
        {
            uint32_t lo = 0, hi = 0;
            qml_vision_vit_limits(v->vt, &lo, &hi);
            *nx = hi * QML_CAST(uint32_t, tiles_of(v, w, h).size()), *ny = 1;
            return QML_OK;
        }
        vit_size(v, w, h, &tw, &th, v->video_rows && is_frames(data, n) ? v->video_rows : 0);
        qml_vision_vit_rows(v->vt, QML_CAST(uint32_t, tw), QML_CAST(uint32_t, th), nx, ny);
    }
    else
        *nx = *ny = QML_CAST(uint32_t, std::lround(std::sqrt(QML_CAST(double, v->n_out))));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vision_image_tiles
//  in: v; data, n; gx, gy (out)
// out: see qml_vision.h
//------------------------------------------------------------
qml_status_t qml_vision_image_tiles(const qml_vision_t * v, const uint8_t * data, size_t n, uint32_t * gx, uint32_t * gy)
{
    *gx = *gy = 0;
    int w = 0, h = 0, c = 0;
    if (!n || n >= (size_t) INT32_MAX || !stbi_info_from_memory(data, QML_CAST(int, n), &w, &h, &c) || w <= 0 || h <= 0)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vision: not an image");
    if (v->projector != "idefics3")
        return QML_OK;
    const tile_t a = tiles_of(v, w, h).front();
    *gx = QML_CAST(uint32_t, a.rw / QML_CAST(int, v->image)), *gy = QML_CAST(uint32_t, a.rh / QML_CAST(int, v->image));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vision_preprocess
//as llama.cpp (mtmd-image.cpp, Gemma 3: fixed size, PAD_CEIL): the image scaled to fit the square with its aspect kept
//(sides rounded up) by Pillow's bilinear resampling, centered on a black square; then x / 255 and (x - mean) / std
//(the HF processor stretches to the square instead)
//  in: v; data, n; out (out); w_out, h_out (out)
// out: QML_OK, QML_ERR_FORMAT
//------------------------------------------------------------
qml_status_t qml_vision_preprocess(const qml_vision_t * v, const uint8_t * data, size_t n, float * out, uint32_t * w_out,
                                   uint32_t * h_out)
{
    if (!v->g3)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vision: preprocess is the gemma3 kind's");
    int w = 0, h = 0, c = 0;
    uint8_t * px = n && n < (size_t) INT32_MAX ? stbi_load_from_memory(data, QML_CAST(int, n), &w, &h, &c, 3) : nullptr;
    if (!px || w <= 0 || h <= 0)
    {
        if (px)
            stbi_image_free(px);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "image: not a decodable image (%s)",
                             stbi_failure_reason() ? stbi_failure_reason() : "empty");
    }
    if (w_out)
        *w_out = QML_CAST(uint32_t, w);
    if (h_out)
        *h_out = QML_CAST(uint32_t, h);
    const int S = QML_CAST(int, v->image);
    const size_t plane = QML_CAST(size_t, S) * QML_CAST(size_t, S);
    const float sc = std::min(QML_CAST(float, S) / QML_CAST(float, w), QML_CAST(float, S) / QML_CAST(float, h));
    const int nw = std::min(QML_CAST(int, std::ceil(QML_CAST(float, w) * sc)), S), nh = std::min(QML_CAST(int, std::ceil(QML_CAST(float, h) * sc)), S);
    const int ox = (S - nw) / 2, oy = (S - nh) / 2;
    std::vector<uint8_t> rs;
    resize_bilinear(px, w, h, nw, nh, rs);
    stbi_image_free(px);
    for (int k = 0; k < 3; k++)                                // the black square
        std::fill(out + QML_CAST(size_t, k) * plane, out + QML_CAST(size_t, k + 1) * plane, (0.0f - v->mean[k]) / v->std_[k]);
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++)
            for (int k = 0; k < 3; k++)
                out[QML_CAST(size_t, k) * plane + QML_CAST(size_t, y + oy) * QML_CAST(size_t, S) + QML_CAST(size_t, x + ox)] =
                    (QML_CAST(float, rs[(QML_CAST(size_t, y) * QML_CAST(size_t, nw) + QML_CAST(size_t, x)) * 3 + QML_CAST(size_t, k)]) / 255.0f - v->mean[k]) / v->std_[k];
    return QML_OK;
}

//------------------------------------------------------------
//Func : png_size_of
//the bytes of the PNG file at the start of data (signature, chunks up to IEND)
//  in: data, n
// out: its length, 0 when data does not start with a whole PNG file
//------------------------------------------------------------
static size_t png_size_of(const uint8_t * data, size_t n)
{
    static const uint8_t k_sig[8] = { 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    if (n < 8 || memcmp(data, k_sig, 8) != 0)
        return 0;
    size_t at = 8;
    while (n - at >= 12)
    {
        const size_t len = (QML_CAST(size_t, data[at]) << 24) | (QML_CAST(size_t, data[at + 1]) << 16) | (QML_CAST(size_t, data[at + 2]) << 8) | data[at + 3];
        if (len > n - at - 12)
            return 0;
        const bool end = memcmp(data + at + 4, "IEND", 4) == 0;
        at += 12 + len;
        if (end)
            return at;
    }
    return 0;
}

//------------------------------------------------------------
//Func : png_text_of
//the text of a PNG file's first tEXt chunk of a keyword
//  in: data, n — one PNG file (png_size_of); key
// out: the text, empty when the file has no such chunk
//------------------------------------------------------------
static std::string png_text_of(const uint8_t * data, size_t n, const char * key)
{
    const size_t nk = strlen(key) + 1;                         // the keyword and its 0
    for (size_t at = 8; at + 12 <= n;)
    {
        const size_t len = (QML_CAST(size_t, data[at]) << 24) | (QML_CAST(size_t, data[at + 1]) << 16) | (QML_CAST(size_t, data[at + 2]) << 8) | data[at + 3];
        if (len > n - at - 12)
            break;
        if (memcmp(data + at + 4, "tEXt", 4) == 0 && len > nk && memcmp(data + at + 8, key, nk) == 0)
            return std::string(QML_PTR_CAST(const char *, data) + at + 8 + nk, len - nk);
        at += 12 + len;
    }
    return std::string();
}

//------------------------------------------------------------
//Type : frame_t — one frame of a video's frames (frames_of): its PNG file in the attachment and its time in seconds
//------------------------------------------------------------
struct frame_t
{
    size_t at, n;
    double time;
};

static const char k_frame_time[] = "Frame Time";               // tEXt keyword of a frame's time (qml_vision_image_frames)

//------------------------------------------------------------
//Func : frames_of
//a video's frames in one attachment: PNG files back to back, each with its time in a tEXt chunk "Frame Time"
//  in: data, n
// out: the frames in order; empty when data is not such frames to its end (an image)
//------------------------------------------------------------
static std::vector<frame_t> frames_of(const uint8_t * data, size_t n)
{
    std::vector<frame_t> f;
    for (size_t at = 0; at < n;)
    {
        const size_t len = png_size_of(data + at, n - at);
        const std::string t = len ? png_text_of(data + at, len, k_frame_time) : std::string();
        if (t.empty())
            return std::vector<frame_t>();
        f.push_back({ at, len, atof(t.c_str()) });
        at += len;
    }
    return f;
}

//------------------------------------------------------------
//Func : is_frames
//  in: data, n — attachment bytes
// out: true when they are a video's frames (frames_of)
//------------------------------------------------------------
static bool is_frames(const uint8_t * data, size_t n)
{
    return !frames_of(data, n).empty();
}

//------------------------------------------------------------
//Func : qml_vision_set_video
//  in: v; rows_max — see qml_vision.h
// out: none
//------------------------------------------------------------
void qml_vision_set_video(qml_vision_t * v, uint32_t rows_max)
{
    v->video_rows = v->vt && !v->g3 && !v->image ? rows_max : 0;   // the kinds whose rows follow the image's size
}

//------------------------------------------------------------
//Func : qml_vision_image_frames
//  in: v; data, n; cap; times (out); pairs (out)
// out: see qml_vision.h
//------------------------------------------------------------
qml_status_t qml_vision_image_frames(const qml_vision_t * v, const uint8_t * data, size_t n, uint32_t cap, double * times, uint32_t * pairs)
{
    *pairs = 0;
    const bool two = v->projector == "qwen3vl_merger";         // this encoder merges two frames into one block of rows
    if (!two && !v->video_rows)
        return QML_OK;
    const std::vector<frame_t> f = frames_of(data, n);
    if (two)
    {
        *pairs = QML_CAST(uint32_t, (f.size() + 1) / 2);
        for (size_t t = 0; t < *pairs && t < cap; t++)
            times[t] = (f[2 * t].time + f[std::min(2 * t + 1, f.size() - 1)].time) / 2.0;
        return QML_OK;
    }
    *pairs = QML_CAST(uint32_t, f.size());                              // a block of rows per frame
    for (size_t t = 0; t < f.size() && t < cap; t++)
        times[t] = f[t].time;
    return QML_OK;
}

//------------------------------------------------------------
//Func : encode_each
//a video's frames one by one (the kinds of qml_vision_set_video): every frame at the first frame's size, resized under
//the frames' row limit, a launch per frame
//  in: v; data; f — frames_of; out (out) — each frame's rows, one frame after the other
// out: QML_OK, QML_ERR_FORMAT (a frame not decodable, frames of two sizes), qml_vision_vit_encode's statuses
//------------------------------------------------------------
static qml_status_t encode_each(qml_vision_t * v, const uint8_t * data, const std::vector<frame_t> & f, float * out)
{
    int w = 0, h = 0, tw = 0, th = 0;
    uint32_t nx = 0, ny = 0;
    std::vector<float> img;
    for (size_t i = 0; i < f.size(); i++)
    {
        int fw = 0, fh = 0, c = 0;
        uint8_t * px = f[i].n < (size_t) INT32_MAX ? stbi_load_from_memory(data + f[i].at, QML_CAST(int, f[i].n), &fw, &fh, &c, 3) : nullptr;
        if (!px || fw <= 0 || fh <= 0 || (i && (fw != w || fh != h)))
        {
            stbi_image_free(px);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vision: a video frame that is no image, or frames of two sizes");
        }
        if (!i)
        {
            w = fw, h = fh;
            vit_size(v, w, h, &tw, &th, v->video_rows);
            qml_vision_vit_rows(v->vt, QML_CAST(uint32_t, tw), QML_CAST(uint32_t, th), &nx, &ny);
        }
        vit_image(v, px, w, h, tw, th, img);
        stbi_image_free(px);
        const qml_status_t st = qml_vision_vit_encode(enc_of(v), img.data(), QML_CAST(uint32_t, tw), QML_CAST(uint32_t, th), out);
        if (st != QML_OK)
            return st;
        out += QML_CAST(size_t, nx) * ny * qml_vision_vit_n_embd(v->vt) * (1 + qml_vision_vit_n_deepstack(v->vt));
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : encode_frames
//a video's frame pairs in turn: frames 2t and 2t + 1 (the last frame twice when their count is odd), all at the first
//frame's size
//  in: v; data; f — frames_of; out (out) — each pair's rows, one pair after the other
// out: QML_OK, QML_ERR_FORMAT (a frame not decodable, frames of two sizes), qml_vision_vit_encode's statuses
//------------------------------------------------------------
static qml_status_t encode_frames(qml_vision_t * v, const uint8_t * data, const std::vector<frame_t> & f, float * out)
{
    const size_t k_threads = 8;                                    // frames decoded and resized at once
    int w = 0, h = 0, tw = 0, th = 0;
    uint32_t nx = 0, ny = 0;
    std::vector<std::vector<float>> img(f.size());
    std::atomic<size_t> next{ 0 };
    std::atomic<bool> bad{ false };
    // a frame decoded, checked against the first frame's size and resized (the first frame sets the size: run alone first)
    auto frame = [&](size_t i) {
        const frame_t & fr = f[i];
        int fw = 0, fh = 0, c = 0;
        uint8_t * px = fr.n < (size_t) INT32_MAX ? stbi_load_from_memory(data + fr.at, QML_CAST(int, fr.n), &fw, &fh, &c, 3) : nullptr;
        if (!px || fw <= 0 || fh <= 0 || (i && (fw != w || fh != h)))
        {
            stbi_image_free(px);
            bad = true;
            return;
        }
        if (!i)
        {
            w = fw, h = fh;
            vit_size(v, w, h, &tw, &th);
            qml_vision_vit_rows(v->vt, QML_CAST(uint32_t, tw), QML_CAST(uint32_t, th), &nx, &ny);
        }
        vit_image(v, px, w, h, tw, th, img[i]);
        stbi_image_free(px);
    };
    frame(next++);
    auto work = [&]() {
        for (size_t i = next++; i < f.size() && !bad; i = next++)
            frame(i);
    };
    std::vector<std::thread> th_run;
    for (size_t t = 1; !bad && t < std::min(k_threads, f.size() - 1); t++)
        th_run.emplace_back(work);
    if (!bad)
        work();
    for (std::thread & t : th_run)
        t.join();
    if (bad)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vision: a video frame that is no image, or frames of two sizes");
    // the pairs in launches of as many as the encoder's row limit takes
    uint32_t lo = 0, hi = 0;
    qml_vision_vit_limits(v->vt, &lo, &hi);
    const size_t n_pair = (f.size() + 1) / 2, per = std::max<size_t>(1, hi / std::max<uint32_t>(1, nx * ny));
    std::vector<const float *> a(n_pair), b(n_pair);
    for (size_t p = 0; p < n_pair; p++)
        a[p] = img[2 * p].data(), b[p] = img[std::min(2 * p + 1, f.size() - 1)].data();
    for (size_t p = 0; p < n_pair; p += per)
    {
        const size_t n = std::min(per, n_pair - p);
        const qml_status_t st = qml_vision_vit_encode_pairs(enc_of(v), &a[p], &b[p], QML_CAST(uint32_t, n), QML_CAST(uint32_t, tw), QML_CAST(uint32_t, th), out);
        if (st != QML_OK)
            return st;
        out += n * nx * ny * qml_vision_vit_n_embd(v->vt) * (1 + qml_vision_vit_n_deepstack(v->vt));
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vision_encode
//the ViT encoder's kinds: the decoded image resized and normalized at their size (fixed-size kinds: each tile), to
//qml_vision_vit_encode; gemma3: the preprocessed square (qml_vision_preprocess). qwen3vl: a video's frames (frames_of) as
//their frame pairs' rows (encode_frames)
//  in: v; data, n; out (out)
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_NO_MEMORY, QML_ERR_IO
//------------------------------------------------------------
static qml_status_t encode_on(qml_vision_t * v, const uint8_t * data, size_t n, float * out);

qml_status_t qml_vision_encode(qml_vision_t * v, const uint8_t * data, size_t n, float * out)
{
    std::lock_guard<std::mutex> g(v->run_mu);
    if (v->unloaded && !v->run)
    {
        const qml_status_t st = v->dir ? qml_vision_vit_create_dir(v->path.c_str(), "", v->be->device_index, 0, &v->run)
                                       : qml_vision_vit_create(qml_gguf_cast(v->m)->gguf, v->path.c_str(), v->be->device_index, &v->run);
        if (st != QML_OK)
            return st;
    }
    return encode_on(v, data, n, out);
}

//------------------------------------------------------------
//Func : qml_vision_unload
//  in: v
// out: none
//------------------------------------------------------------
void qml_vision_unload(qml_vision_t * v)
{
    std::lock_guard<std::mutex> g(v->run_mu);
    if (!v->vt)
        return;
    if (!v->unloaded)
        qml_vision_vit_release(v->vt);
    v->unloaded = true;
    qml_vision_vit_destroy(v->run);
    v->run = nullptr;
}

//------------------------------------------------------------
//Func : encode_on
//qml_vision_encode on the encoder of enc_of
//  in: v; data, n; out (out)
// out: see qml_vision.h
//------------------------------------------------------------
static qml_status_t encode_on(qml_vision_t * v, const uint8_t * data, size_t n, float * out)
{
    if (!v->g3)
    {
        if (v->projector == "qwen3vl_merger" || v->video_rows)
        {
            const std::vector<frame_t> f = frames_of(data, n);
            if (!f.empty())
                return v->projector == "qwen3vl_merger" ? encode_frames(v, data, f, out) : encode_each(v, data, f, out);
        }
        int w = 0, h = 0, c = 0, tw = 0, th = 0;
        uint8_t * px = n && n < (size_t) INT32_MAX ? stbi_load_from_memory(data, QML_CAST(int, n), &w, &h, &c, v->dir ? 4 : 3) : nullptr;
        if (px && v->dir)
            on_white(px, QML_CAST(size_t, w) * QML_CAST(size_t, h));
        if (!px || w <= 0 || h <= 0)
        {
            stbi_image_free(px);
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vision: not an image");
        }
        std::vector<float> img;
        if (v->image)
        {
            // fixed-size kinds: each tile's rows in turn
            uint32_t lo = 0, hi = 0;
            qml_vision_vit_limits(v->vt, &lo, &hi);
            qml_status_t st = QML_OK;
            for (const tile_t & a : tiles_of(v, w, h))
            {
                tile_image(v, px, w, h, a, img);
                if ((st = qml_vision_vit_encode(enc_of(v), img.data(), v->image, v->image, out)) != QML_OK)
                    break;
                out += QML_CAST(size_t, hi) * qml_vision_vit_n_embd(v->vt);
            }
            stbi_image_free(px);
            return st;
        }
        vit_size(v, w, h, &tw, &th);
        vit_image(v, px, w, h, tw, th, img);
        stbi_image_free(px);
        return qml_vision_vit_encode(enc_of(v), img.data(), QML_CAST(uint32_t, tw), QML_CAST(uint32_t, th), out);
    }
    const size_t S = v->image;
    std::vector<float> img(3 * S * S);
    qml_status_t st = qml_vision_preprocess(v, data, n, img.data(), nullptr, nullptr);
    if (st != QML_OK)
        return st;
    return qml_vision_vit_encode(enc_of(v), img.data(), v->image, v->image, out);
}
