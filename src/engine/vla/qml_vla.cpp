// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/vla/qml_vla.cpp — OpenVLA's vision backbone, projector and action head on the qml kernels (see qml_vla.h)

#include "engine/vla/qml_vla.h"
#include "attention/qml_attention.h"
#include "model/hf/qml_st_model.h"
#include "model/tokenizer/qml_tokenizer.h"
#include "common/qml_json.h"
#include "common/qml_common.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"            // qml_image_decode.h (stb_image): static, most loaders unused
#include "common/qml_image_decode.h"
#pragma GCC diagnostic pop

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
constexpr uint32_t k_img = 224, k_patch = 14, k_grid = 16, k_np = k_grid * k_grid;   // 256 patches of 14 x 14
constexpr uint32_t k_kp = 3 * k_patch * k_patch, k_kpad = 592;                       // patch values, padded to 16 bytes
constexpr uint32_t k_dim = 7;                                                        // action values
constexpr int k_bins = 256;
constexpr uint32_t k_oft_chunk = 8;                                                  // OpenVLA-OFT actions per pass (LIBERO's
                                                                                     // NUM_ACTIONS_CHUNK; not in the checkpoint)

//------------------------------------------------------------
//Type : dw_t — one weight on the device (f16 matrix or fp32 vector), with its shape
//------------------------------------------------------------
struct dw_t
{
    void *   p = nullptr;
    uint32_t rows = 0, cols = 0;
};

//------------------------------------------------------------
//Type : vit_layer_t — one pre-norm ViT block
//------------------------------------------------------------
struct vit_layer_t
{
    dw_t n1w, n1b, qkv, qkv_b, proj, proj_b, ls1, n2w, n2b, fc1, fc1_b, fc2, fc2_b, ls2;
};

//------------------------------------------------------------
//Type : vit_t — one vision encoder and its buffers
//------------------------------------------------------------
struct vit_t
{
    std::string                prefix;               // safetensors name prefix
    uint32_t                   D = 0, H = 0, dh = 0, F = 0, L = 0, n_pre = 0, T = 0;
    int                        gelu = 0;             // qml_tensor_bias_half: 2 erf (DINOv2), 1 tanh (SigLIP)
    float                      mean[3] = {}, std_[3] = {};
    dw_t                       patch_w, patch_b, pos, pre;   // pre: cls (+ registers) rows fp32
    std::vector<vit_layer_t>   layers;
    qml_tensor_gemm_plan_t *       p_patch = nullptr, * p_qkv = nullptr, * p_proj = nullptr, * p_fc1 = nullptr, * p_fc2 = nullptr;
    __half *                   px = nullptr;         // [256][k_kpad] patches
    float *                    res = nullptr;        // [T][D]
    __half *                   xh = nullptr;         // [T][D]
    __half *                   qkvh = nullptr;       // [T][3D]
    __half *                   ah = nullptr;         // [T][3D] (attention out at the q columns)
    __half *                   fh = nullptr;         // [T][F]
    int32_t *                  seg = nullptr;        // [2][T]
};

//------------------------------------------------------------
//Type : norm_t — one dataset's action statistics
//------------------------------------------------------------
struct norm_t
{
    std::string name;
    double      q01[k_dim] = {}, q99[k_dim] = {};
    bool        mask[k_dim] = {};
    std::vector<double> pq01, pq99;          // robot state (proprio) statistics (OpenVLA-OFT), empty when the dataset has none
    std::vector<bool>   pmask;
};

//------------------------------------------------------------
//Type : oft_t — OpenVLA-OFT's L1 regression action head (MLP ResNet, 2 blocks) and robot state projector
//------------------------------------------------------------
struct oft_t
{
    uint32_t                   chunk = 0, pdim = 0;  // actions per pass, robot state values
    dw_t                       ln1w, ln1b, fc1, fc1b; // [chunk][action_dim * E] -> [chunk][E]
    dw_t                       bw[2], bb[2], bfc[2], bfcb[2];
    std::vector<float>         ln2w, ln2b, fc2, fc2b; // last norm and [action_dim][E] on the host
    std::vector<float>         pfc1, pfc1b;           // robot state projector: [E][pdim] (host), GELU, then fc2 [E][E]
    dw_t                       pfc2, pfc2b;
    qml_tensor_gemm_plan_t *       p_fc1 = nullptr, * p_blk = nullptr, * p_pfc2 = nullptr;
    float *                    x = nullptr;         // [chunk][action_dim * E]
    __half *                   xh = nullptr;        // [chunk][action_dim * E]
    float *                    r = nullptr, * t = nullptr;   // [chunk][E]
    __half *                   ph = nullptr;        // [1][E] robot state after fc1 and GELU
    float *                    po = nullptr;        // [1][E]
};

struct flow_t;                                       // a flow matching policy (qml_vla_flow.inc)
} // namespace

struct qml_vla
{
    int                       device = 0;
    cudaStream_t              st = nullptr;
    std::mutex                mu;
    vit_t                     enc[2];               // DINOv2 and SigLIP (fused backbone), or SigLIP alone
    uint32_t                  n_enc = 0;
    std::vector<dw_t>         pw, pb;               // projector layers (GELU between them): fused 3, single 2
    std::vector<qml_tensor_gemm_plan_t *> pp;
    uint32_t                  fused = 0, E = 0;     // encoders' widths side by side (2176 / 1152), language model's (4096)
    __half *                  cat = nullptr;        // [256][fused]
    __half *                  h1 = nullptr, * h2 = nullptr;   // projector layers' f16 outputs (ping-pong)
    float *                   scratch = nullptr;    // fp32 GEMM outputs, the largest
    float *                   out = nullptr;        // [256][E]
    std::vector<void *>       allocs;
    std::vector<norm_t>       norms;
    int32_t                   action_base = 32000;
    bool                      letterbox = false;    // image_resize_strategy letterbox (pad to square), else resize-naive
    uint8_t                   fill[3] = { 127, 127, 127 };
    uint32_t                  prompt_style = 0;     // 0: "In: ...\nOut:" + token 29871 (Llama 2), 1: Vicuna v1.5 chat (ECoT)
    bool                      oft = false;          // OpenVLA-OFT checkpoint: action head and robot state projector
    oft_t                     h;
    flow_t *                  flow = nullptr;       // a flow matching policy (SmolVLA): the whole model, no language model of the engine
};

namespace
{
//------------------------------------------------------------
//Func : load_json
//  in: path; out (out)
// out: true when read and parsed
//------------------------------------------------------------
bool load_json(const std::string & path, qml_json_t & out)
{
    std::string t;
    return qml_file_read(path, t) && qml_json_parse(t.data(), t.size(), &out, nullptr);
}

//------------------------------------------------------------
//Func : bf16_f32
//  in: b — bf16 bits
// out: the float
//------------------------------------------------------------
float bf16_f32(uint16_t b)
{
    const uint32_t u = QML_CAST(uint32_t, b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

//------------------------------------------------------------
//Type : pk_t — a value of the pickle reader (pt_index): only what torch.save writes for a state dict
//------------------------------------------------------------
struct pk_t
{
    enum kind_t { NONE, MARK, INT, FLOAT, STR, GLOBAL, TUPLE, LIST, DICT, STORAGE, TENSOR, OTHER } kind = NONE;
    int64_t              i = 0;
    std::string          s;                  // STR, GLOBAL "module name", STORAGE key, TENSOR storage key
    std::string          dtype;              // STORAGE, TENSOR: "BF16", "F16", "F32"
    std::vector<pk_t>    items;              // TUPLE, LIST; DICT as key, value pairs; TENSOR: shape then stride as INTs
    uint32_t             n_shape = 0;        // TENSOR: dimensions
};

//------------------------------------------------------------
//Func : pt_index
//the tensors of a PyTorch checkpoint (torch.save of a state dict: a stored zip with data.pkl and data/<key>) as entries of the
//safetensors index, named prefix + the key without a leading "module.". The pickle is read as data only (a fixed set of
//opcodes; torch._utils._rebuild_tensor_v2 and collections.OrderedDict are the only callables taken, nothing is run)
//  in: path; prefix; out (in/out) — name -> entry
// out: true when every tensor is contiguous bf16 / f16 / fp32 in a stored member
//------------------------------------------------------------
bool pt_index(const std::string & path, const std::string & prefix, std::map<std::string, qml_st_entry_t> & out)
{
    std::string z;
    if (!qml_file_read(path, z) || z.size() < 22)
        return false;
    auto u16 = [&](size_t o) { uint16_t x; memcpy(&x, z.data() + o, 2); return QML_CAST(uint32_t, x); };
    auto u32 = [&](size_t o) { uint32_t x; memcpy(&x, z.data() + o, 4); return x; };
    size_t eocd = z.size() - 22;
    while (eocd > 0 && u32(eocd) != 0x06054b50u)
        eocd--;
    if (u32(eocd) != 0x06054b50u)
        return false;
    // members: name -> (data offset, size); only stored ones (torch.save writes them so)
    std::map<std::string, std::pair<uint64_t, uint64_t>> mem;
    size_t c = u32(eocd + 16);
    for (uint32_t k = 0, n = u16(eocd + 10); k < n; k++)
    {
        if (c + 46 > z.size() || u32(c) != 0x02014b50u)
            return false;
        const uint32_t method = u16(c + 10), nl = u16(c + 28), xl = u16(c + 30), cl = u16(c + 32);
        uint64_t size = u32(c + 24), loc = u32(c + 42);
        const std::string name = z.substr(c + 46, nl);
        // zip64 extra field: the 64-bit sizes and offset in place of the 0xFFFFFFFF ones
        for (size_t x = c + 46 + nl; x + 4 <= c + 46 + nl + xl;)
        {
            const uint32_t id = u16(x), len = u16(x + 2);
            size_t y = x + 4;
            if (id == 1)
            {
                if (u32(c + 24) == 0xFFFFFFFFu)
                    memcpy(&size, z.data() + y, 8), y += 8;
                if (u32(c + 20) == 0xFFFFFFFFu)
                    y += 8;
                if (u32(c + 42) == 0xFFFFFFFFu)
                    memcpy(&loc, z.data() + y, 8);
            }
            x += 4 + len;
        }
        if (method != 0 || loc + 30 > z.size() || u32(loc) != 0x04034b50u)
            return false;
        mem[name] = { loc + 30 + u16(loc + 26) + u16(loc + 28), size };
        c += 46 + nl + xl + cl;
    }
    std::string pkl, base;
    for (const auto & m : mem)
        if (m.first.size() >= 9 && m.first.compare(m.first.size() - 9, 9, "/data.pkl") == 0)
            base = m.first.substr(0, m.first.size() - 8), pkl = z.substr(m.second.first, m.second.second);
    if (pkl.empty())
        return false;
    // the pickle machine: stack, marks, memo
    std::vector<pk_t> st;
    std::vector<size_t> marks;
    std::map<uint32_t, pk_t> memo;
    size_t p = 0;
    auto need = [&](size_t n) { return p + n <= pkl.size(); };
    auto pop_mark = [&](std::vector<pk_t> & items) {
        if (marks.empty())
            return false;
        const size_t m = marks.back();
        marks.pop_back();
        items.assign(st.begin() + QML_CAST(ptrdiff_t, m), st.end());
        st.resize(m);
        return true;
    };
    auto le = [&](size_t n) { int64_t x = 0; memcpy(&x, pkl.data() + p, n); p += n; return x; };
    bool done = false;
    while (!done && need(1))
    {
        const uint8_t op = QML_CAST(uint8_t, pkl[p++]);
        pk_t v;
        std::vector<pk_t> it;
        switch (op)
        {
        case 0x80: if (!need(1)) return false; p += 1; break;                          // PROTO
        case 0x95: if (!need(8)) return false; p += 8; break;                          // FRAME
        case '}': v.kind = pk_t::DICT; st.push_back(v); break;
        case ']': v.kind = pk_t::LIST; st.push_back(v); break;
        case ')': v.kind = pk_t::TUPLE; st.push_back(v); break;
        case 'N': st.push_back(v); break;
        case 0x88: case 0x89: v.kind = pk_t::INT, v.i = op == 0x88; st.push_back(v); break;
        case '(': marks.push_back(st.size()); break;
        case 'K': if (!need(1)) return false; v.kind = pk_t::INT, v.i = QML_CAST(uint8_t, pkl[p++]); st.push_back(v); break;
        case 'M': if (!need(2)) return false; v.kind = pk_t::INT, v.i = le(2); st.push_back(v); break;
        case 'J': if (!need(4)) return false; v.kind = pk_t::INT, v.i = QML_CAST(int32_t, le(4)); st.push_back(v); break;
        case 0x8a:                                                                     // LONG1
        {
            if (!need(1)) return false;
            const size_t n = QML_CAST(uint8_t, pkl[p++]);
            if (n > 8 || !need(n)) return false;
            int64_t x = 0;
            memcpy(&x, pkl.data() + p, n);
            if (n && n < 8 && (pkl[p + n - 1] & 0x80))
                x -= QML_CAST(int64_t, 1) << (8 * n);
            p += n, v.kind = pk_t::INT, v.i = x;
            st.push_back(v);
            break;
        }
        case 'G': if (!need(8)) return false; p += 8; v.kind = pk_t::FLOAT; st.push_back(v); break;
        case 'X': case 0x8c:                                                           // BINUNICODE, SHORT_BINUNICODE
        {
            const size_t w = op == 'X' ? 4 : 1;
            if (!need(w)) return false;
            const size_t n = QML_CAST(size_t, le(w));
            if (!need(n)) return false;
            v.kind = pk_t::STR, v.s = pkl.substr(p, n), p += n;
            st.push_back(v);
            break;
        }
        case 'c':                                                                      // GLOBAL module\nname\n
        {
            const size_t a = pkl.find('\n', p), b = a == std::string::npos ? a : pkl.find('\n', a + 1);
            if (b == std::string::npos) return false;
            v.kind = pk_t::GLOBAL, v.s = pkl.substr(p, a - p) + " " + pkl.substr(a + 1, b - a - 1), p = b + 1;
            st.push_back(v);
            break;
        }
        case 0x93:                                                                     // STACK_GLOBAL
            if (st.size() < 2) return false;
            v.kind = pk_t::GLOBAL, v.s = st[st.size() - 2].s + " " + st.back().s;
            st.resize(st.size() - 2), st.push_back(v);
            break;
        case 'q': if (!need(1) || st.empty()) return false; memo[QML_CAST(uint8_t, pkl[p++])] = st.back(); break;
        case 'r': if (!need(4) || st.empty()) return false; memo[QML_CAST(uint32_t, le(4))] = st.back(); break;
        case 0x94: if (st.empty()) return false; memo[QML_CAST(uint32_t, memo.size())] = st.back(); break;
        case 'h': case 'j':
        {
            const size_t w = op == 'h' ? 1 : 4;
            if (!need(w)) return false;
            auto m = memo.find(QML_CAST(uint32_t, le(w)));
            if (m == memo.end()) return false;
            st.push_back(m->second);
            break;
        }
        case 't': if (!pop_mark(it)) return false; v.kind = pk_t::TUPLE, v.items = it; st.push_back(v); break;
        case 0x85: case 0x86: case 0x87:                                               // TUPLE1 .. 3
        {
            const size_t n = op - 0x84u;
            if (st.size() < n) return false;
            v.kind = pk_t::TUPLE, v.items.assign(st.end() - QML_CAST(ptrdiff_t, n), st.end());
            st.resize(st.size() - n), st.push_back(v);
            break;
        }
        case 'a': if (st.size() < 2) return false; st[st.size() - 2].items.push_back(st.back()); st.pop_back(); break;
        case 'e': if (!pop_mark(it) || st.empty()) return false; for (pk_t & x : it) st.back().items.push_back(x); break;
        case 's':
            if (st.size() < 3) return false;
            st[st.size() - 3].items.push_back(st[st.size() - 2]), st[st.size() - 3].items.push_back(st.back());
            st.resize(st.size() - 2);
            break;
        case 'u': if (!pop_mark(it) || st.empty() || it.size() % 2) return false; for (pk_t & x : it) st.back().items.push_back(x); break;
        case 'b': if (st.size() < 2) return false; st.pop_back(); break;               // BUILD: the state is not needed
        case 'Q':                                                                      // BINPERSID ('storage', type, key, location, numel)
        {
            if (st.empty()) return false;
            const pk_t id = st.back();
            st.pop_back();
            if (id.kind != pk_t::TUPLE || id.items.size() < 3 || id.items[1].kind != pk_t::GLOBAL || id.items[2].kind != pk_t::STR) return false;
            const std::string & ty = id.items[1].s;
            v.kind = pk_t::STORAGE, v.s = id.items[2].s;
            v.dtype = ty == "torch BFloat16Storage" ? "BF16" : ty == "torch HalfStorage" ? "F16" : ty == "torch FloatStorage" ? "F32" : "";
            st.push_back(v);
            break;
        }
        case 'R':                                                                      // REDUCE
        {
            if (st.size() < 2) return false;
            const pk_t args = st.back(), fn = st[st.size() - 2];
            st.resize(st.size() - 2);
            if (fn.kind == pk_t::GLOBAL && fn.s == "collections OrderedDict")
                v.kind = pk_t::DICT;
            else if (fn.kind == pk_t::GLOBAL && fn.s == "torch._utils _rebuild_tensor_v2" && args.kind == pk_t::TUPLE && args.items.size() >= 4 &&
                     args.items[0].kind == pk_t::STORAGE && args.items[1].kind == pk_t::INT && args.items[2].kind == pk_t::TUPLE &&
                     args.items[3].kind == pk_t::TUPLE && args.items[2].items.size() == args.items[3].items.size())
            {
                v.kind = pk_t::TENSOR, v.s = args.items[0].s, v.dtype = args.items[0].dtype, v.i = args.items[1].i;
                v.n_shape = QML_CAST(uint32_t, args.items[2].items.size());
                v.items = args.items[2].items;
                v.items.insert(v.items.end(), args.items[3].items.begin(), args.items[3].items.end());
            }
            else
                v.kind = pk_t::OTHER;
            st.push_back(v);
            break;
        }
        case '.': done = true; break;
        default: return false;                                                         // an opcode a state dict does not use
        }
    }
    if (!done || st.size() != 1 || st[0].kind != pk_t::DICT)
        return false;
    for (size_t k = 0; k + 1 < st[0].items.size(); k += 2)
    {
        const pk_t & key = st[0].items[k], & t = st[0].items[k + 1];
        if (key.kind != pk_t::STR || t.kind != pk_t::TENSOR || t.dtype.empty())
            return false;
        const size_t es = t.dtype == "F32" ? 4 : 2;
        // contiguous rows only: stride of dimension d = product of the later sizes
        int64_t want = 1, numel = 1;
        for (uint32_t d = t.n_shape; d-- > 0;)
        {
            if (t.items[d].i != 1 && t.items[t.n_shape + d].i != want)
                return false;
            want *= t.items[d].i, numel *= t.items[d].i;
        }
        auto m = mem.find(base + "data/" + t.s);
        if (m == mem.end() || QML_CAST(uint64_t, t.i + numel) * es > m->second.second)
            return false;
        qml_st_entry_t e;
        e.file = path, e.dtype = t.dtype, e.off = m->second.first + QML_CAST(uint64_t, t.i) * es, e.bytes = QML_CAST(uint64_t, numel) * es;
        for (uint32_t d = 0; d < t.n_shape; d++)
            e.shape.push_back(t.items[d].i);
        out[prefix + (key.s.compare(0, 7, "module.") == 0 ? key.s.substr(7) : key.s)] = e;
    }
    return true;
}

//------------------------------------------------------------
//Type : loader_t — reads checkpoint tensors (bf16 / f32) and puts them on the device as f16 matrices or fp32 vectors
//------------------------------------------------------------
struct loader_t
{
    const std::map<std::string, qml_st_entry_t> * ix = nullptr;
    qml_vla *                                  v = nullptr;
    std::string                                missing;

    //------------------------------------------------------------
    //Func : values
    //  in: name; vals (out) — the tensor as floats; shape (out)
    // out: true when found and read
    //------------------------------------------------------------
    bool values(const std::string & name, std::vector<float> & vals, std::vector<int64_t> & shape)
    {
        auto it = ix->find(name);
        if (it == ix->end())
        {
            missing = name;
            return false;
        }
        const qml_st_entry_t & e = it->second;
        const size_t es = e.dtype == "BF16" || e.dtype == "F16" ? 2 : e.dtype == "F32" ? 4 : 0;
        if (!es || e.bytes % es)
        {
            missing = name + " (dtype " + e.dtype + ")";
            return false;
        }
        std::vector<uint8_t> raw(e.bytes);
        const int fd = open(e.file.c_str(), O_RDONLY);
        const bool ok = fd >= 0 && pread(fd, raw.data(), e.bytes, QML_CAST(off_t, e.off)) == QML_CAST(ssize_t, e.bytes);
        if (fd >= 0)
            close(fd);
        if (!ok)
        {
            missing = name + " (read)";
            return false;
        }
        const size_t n = e.bytes / es;
        vals.resize(n);
        for (size_t i = 0; i < n; i++)
        {
            if (e.dtype == "F32")
                memcpy(&vals[i], raw.data() + i * 4, 4);
            else
            {
                uint16_t b;
                memcpy(&b, raw.data() + i * 2, 2);
                __half_raw hr;
                hr.x = b;
                vals[i] = e.dtype == "BF16" ? bf16_f32(b) : __half2float(__half(hr));
            }
        }
        shape = e.shape;
        return true;
    }

    //------------------------------------------------------------
    //Func : upload
    //  in: host, bytes; out (out) — device copy
    // out: true when copied
    //------------------------------------------------------------
    bool upload(const void * host, size_t bytes, void ** out)
    {
        if (cudaMalloc(out, bytes) != cudaSuccess)
        {
            cudaGetLastError();
            *out = nullptr;
            missing = "device memory";
            return false;
        }
        v->allocs.push_back(*out);
        return cudaMemcpy(*out, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    //------------------------------------------------------------
    //Func : mat
    //a 2-D (or wider, rows = first dimension) weight as f16 rows of cols values, padded with zeros to pad_cols
    //  in: name; w (out); pad_cols — 0: as it is
    // out: true when loaded
    //------------------------------------------------------------
    bool mat(const std::string & name, dw_t & w, uint32_t pad_cols = 0)
    {
        std::vector<float> f;
        std::vector<int64_t> sh;
        if (!values(name, f, sh) || sh.empty())
            return false;
        const uint32_t rows = QML_CAST(uint32_t, sh[0]), cols = QML_CAST(uint32_t, f.size() / rows), pc = std::max(pad_cols, cols);
        std::vector<__half> h(QML_CAST(size_t, rows) * pc, __float2half(0.0f));
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t c = 0; c < cols; c++)
                h[QML_CAST(size_t, r) * pc + c] = __float2half(f[QML_CAST(size_t, r) * cols + c]);
        w.rows = rows, w.cols = pc;
        return upload(h.data(), h.size() * 2, &w.p);
    }

    //------------------------------------------------------------
    //Func : vec
    //a tensor as fp32 values (biases, norms, LayerScale, position rows, prefix tokens)
    //  in: name; w (out)
    // out: true when loaded
    //------------------------------------------------------------
    bool vec(const std::string & name, dw_t & w)
    {
        std::vector<float> f;
        std::vector<int64_t> sh;
        if (!values(name, f, sh))
            return false;
        w.rows = 1, w.cols = QML_CAST(uint32_t, f.size());
        return upload(f.data(), f.size() * 4, &w.p);
    }
};

//------------------------------------------------------------
//Func : dalloc
//  in: v; bytes; out (out)
// out: true when allocated (kept in v->allocs)
//------------------------------------------------------------
bool dalloc(qml_vla * v, size_t bytes, void ** out)
{
    if (cudaMalloc(out, bytes) != cudaSuccess)
    {
        cudaGetLastError();
        *out = nullptr;
        return false;
    }
    v->allocs.push_back(*out);
    return true;
}

//------------------------------------------------------------
//Func : dalloc
//the same for a typed pointer: cudaMalloc writes a void *, which is then converted
//  in: v; bytes; out (out)
// out: true when allocated
//------------------------------------------------------------
template <class T> bool dalloc(qml_vla * v, size_t bytes, T ** out)
{
    void * p = nullptr;
    const bool ok = dalloc(v, bytes, &p);
    *out = QML_CAST(T *, p);
    return ok;
}

//------------------------------------------------------------
//Func : vit_load
//one encoder's weights, plans and buffers
//  in: v; ld — loader; e — encoder (prefix, sizes, n_pre set); n_pre_name — prefix tokens' tensors in order
// out: NULL, or what failed
//------------------------------------------------------------
const char * vit_load(qml_vla * v, loader_t & ld, vit_t & e, const std::vector<std::string> & pre_names)
{
    const std::string p = e.prefix;
    if (!ld.mat(p + "patch_embed.proj.weight", e.patch_w, k_kpad) || !ld.vec(p + "patch_embed.proj.bias", e.patch_b) || !ld.vec(p + "pos_embed", e.pos))
        return "patch embedding";
    if (e.patch_w.rows != e.D || e.pos.cols != k_np * e.D)
        return "patch embedding shape";
    // prefix rows (cls, registers) one after another
    std::vector<float> pre;
    for (const std::string & n : pre_names)
    {
        std::vector<float> f;
        std::vector<int64_t> sh;
        if (!ld.values(p + n, f, sh) || f.size() % e.D)
            return "prefix tokens";
        pre.insert(pre.end(), f.begin(), f.end());
    }
    if (pre.size() != QML_CAST(size_t, e.n_pre) * e.D)
        return "prefix token count";
    if (e.n_pre && !ld.upload(pre.data(), pre.size() * 4, &e.pre.p))
        return "prefix tokens";
    e.layers.resize(e.L);
    for (uint32_t l = 0; l < e.L; l++)
    {
        const std::string b = p + "blocks." + std::to_string(l) + ".";
        vit_layer_t & y = e.layers[l];
        const bool ls = e.gelu == 2;                         // DINOv2: LayerScale
        if (!ld.vec(b + "norm1.weight", y.n1w) || !ld.vec(b + "norm1.bias", y.n1b) || !ld.mat(b + "attn.qkv.weight", y.qkv) ||
            !ld.vec(b + "attn.qkv.bias", y.qkv_b) || !ld.mat(b + "attn.proj.weight", y.proj) || !ld.vec(b + "attn.proj.bias", y.proj_b) ||
            !ld.vec(b + "norm2.weight", y.n2w) || !ld.vec(b + "norm2.bias", y.n2b) || !ld.mat(b + "mlp.fc1.weight", y.fc1) ||
            !ld.vec(b + "mlp.fc1.bias", y.fc1_b) || !ld.mat(b + "mlp.fc2.weight", y.fc2) || !ld.vec(b + "mlp.fc2.bias", y.fc2_b) ||
            (ls && (!ld.vec(b + "ls1.scale_factor", y.ls1) || !ld.vec(b + "ls2.scale_factor", y.ls2))))
            return "block weights";
        if (y.qkv.rows != 3 * e.D || y.qkv.cols != e.D || y.fc1.rows != e.F || y.fc2.cols != e.F)
            return "block shape";
    }
    e.T = e.n_pre + k_np;
    const uint32_t T = e.T, D = e.D, F = e.F;
    if (qml_tensor_gemm_plan_create_f16(D, k_kpad, k_np, 0, &e.p_patch) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(3 * D, D, T, 0, &e.p_qkv) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, D, T, 0, &e.p_proj) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(F, D, T, 0, &e.p_fc1) != QML_TENSOR_OK ||
        qml_tensor_gemm_plan_create_f16(D, F, T, 0, &e.p_fc2) != QML_TENSOR_OK)
        return "GEMM plans";
    std::vector<int32_t> seg(2 * QML_CAST(size_t, T));
    for (uint32_t r = 0; r < T; r++)
        seg[r] = 0, seg[T + r] = QML_CAST(int32_t, T);
    if (!dalloc(v, QML_CAST(size_t, k_np) * k_kpad * 2, &e.px) || !dalloc(v, QML_CAST(size_t, T) * D * 4, &e.res) ||
        !dalloc(v, QML_CAST(size_t, T) * D * 2, &e.xh) || !dalloc(v, QML_CAST(size_t, T) * 3 * D * 2, &e.qkvh) ||
        !dalloc(v, QML_CAST(size_t, T) * 3 * D * 2, &e.ah) || !dalloc(v, QML_CAST(size_t, T) * F * 2, &e.fh) ||
        !dalloc(v, seg.size() * 4, &e.seg) || cudaMemcpy(e.seg, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return "buffers";
    return nullptr;
}

//------------------------------------------------------------
//Func : bicubic_filter
//Pillow's bicubic kernel (libImaging/Resample.c, a = -0.5)
//  in: x
// out: the weight
//------------------------------------------------------------
double bicubic_filter(double x)
{
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

//------------------------------------------------------------
//Func : resample_weights
//Pillow's separable resampling coefficients for the bicubic filter: per output pixel its first input and count, the
//filter widened by the scale when shrinking, normalized, then fixed point (22 bits, rounded half away from zero)
//  in: in_n, out_n; bounds (out); w (out)
// out: ksize (weights per output)
//------------------------------------------------------------
int resample_weights(int in_n, int out_n, std::vector<int> & bounds, std::vector<int32_t> & w)
{
    const int bits = 22;
    const double scale = QML_CAST(double, in_n) / out_n, fs = std::max(1.0, scale), support = 2.0 * fs;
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
            const double f = bicubic_filter((x + xmin - center + 0.5) * ss);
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
//Func : resize_bicubic
//RGB bytes resized as Pillow's BICUBIC resize (horizontal pass, then vertical; a side of the same size is not resampled)
//  in: src, w, h; ow, oh; out (out) — ow x oh RGB
// out: none
//------------------------------------------------------------
void resize_bicubic(const uint8_t * src, int w, int h, int ow, int oh, std::vector<uint8_t> & out)
{
    const int bits = 22;
    auto clip8 = [](int32_t v) { return QML_CAST(uint8_t, v < 0 ? 0 : v > 255 ? 255 : v); };
    std::vector<uint8_t> tmp(src, src + QML_CAST(size_t, w) * QML_CAST(size_t, h) * 3);
    if (ow != w)
    {
        std::vector<int> b;
        std::vector<int32_t> k;
        const int ks = resample_weights(w, ow, b, k);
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
        w = ow;
    }
    if (oh != h)
    {
        std::vector<int> b;
        std::vector<int32_t> k;
        const int ks = resample_weights(h, oh, b, k);
        const size_t row = QML_CAST(size_t, w) * 3;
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
//Func : letterbox_224
//Prismatic's letterbox: a symmetric border of the fill color (int((max - side) / 2) on each side), then torchvision
//Resize(224) (shorter side to 224, the longer int(224 * long / short), Pillow BICUBIC) and CenterCrop(224)
//  in: rgb, w, h; fill — RGB; out (out) — 224 x 224 RGB
// out: none
//------------------------------------------------------------
void letterbox_224(const uint8_t * rgb, int w, int h, const uint8_t * fill, std::vector<uint8_t> & out)
{
    const int m = std::max(w, h), ph = (m - w) / 2, pv = (m - h) / 2, pw_ = w + 2 * ph, phh = h + 2 * pv;
    std::vector<uint8_t> pad(QML_CAST(size_t, pw_) * QML_CAST(size_t, phh) * 3);
    for (int y = 0; y < phh; y++)
        for (int x = 0; x < pw_; x++)
        {
            uint8_t * d = &pad[(QML_CAST(size_t, y) * QML_CAST(size_t, pw_) + QML_CAST(size_t, x)) * 3];
            const int sx = x - ph, sy = y - pv;
            if (sx >= 0 && sx < w && sy >= 0 && sy < h)
                memcpy(d, rgb + (QML_CAST(size_t, sy) * QML_CAST(size_t, w) + QML_CAST(size_t, sx)) * 3, 3);
            else
                d[0] = fill[0], d[1] = fill[1], d[2] = fill[2];
        }
    const int s = QML_CAST(int, k_img);
    int rw, rh;
    if (pw_ <= phh)
        rw = s, rh = QML_CAST(int, QML_CAST(long long, s) * phh / pw_);
    else
        rh = s, rw = QML_CAST(int, QML_CAST(long long, s) * pw_ / phh);
    std::vector<uint8_t> rs;
    resize_bicubic(pad.data(), pw_, phh, rw, rh, rs);
    const int top = QML_CAST(int, std::lround((rh - s) / 2.0)), left = QML_CAST(int, std::lround((rw - s) / 2.0));
    out.resize(QML_CAST(size_t, s) * s * 3);
    for (int y = 0; y < s; y++)
        memcpy(&out[QML_CAST(size_t, y) * s * 3], &rs[(QML_CAST(size_t, y + top) * QML_CAST(size_t, rw) + QML_CAST(size_t, left)) * 3], QML_CAST(size_t, s) * 3);
}

//------------------------------------------------------------
//Func : patches
//the 224 x 224 image as the encoder's patch rows: x / 255, (x - mean) / std, rounded to bf16 as the reference casts its
//pixel values, then f16; row = patch (row-major grid), column = channel, y, x within the patch (the conv weight's order)
//  in: e — encoder (mean, std); rgb — 224 x 224 RGB; out (out) — [256][k_kpad] f16 (padding zero)
// out: none
//------------------------------------------------------------
void patches(const vit_t & e, const uint8_t * rgb, std::vector<__half> & out)
{
    out.assign(QML_CAST(size_t, k_np) * k_kpad, __float2half(0.0f));
    for (uint32_t py = 0; py < k_grid; py++)
        for (uint32_t px = 0; px < k_grid; px++)
            for (uint32_t c = 0; c < 3; c++)
                for (uint32_t ky = 0; ky < k_patch; ky++)
                    for (uint32_t kx = 0; kx < k_patch; kx++)
                    {
                        const uint32_t y = py * k_patch + ky, x = px * k_patch + kx;
                        const float f = (QML_CAST(float, rgb[(QML_CAST(size_t, y) * k_img + x) * 3 + c]) / 255.0f - e.mean[c]) / e.std_[c];
                        out[QML_CAST(size_t, py * k_grid + px) * k_kpad + c * k_patch * k_patch + ky * k_patch + kx] = __float2half(qml_bf16_round(f));
                    }
}

//------------------------------------------------------------
//Func : vit_run
//one encoder up to its second-to-last block's output; its patch rows go to columns col .. col + D of v->cat
//  in: v; e; px — host patch rows; col
// out: true when every kernel was queued
//------------------------------------------------------------
bool vit_run(qml_vla * v, vit_t & e, const std::vector<__half> & px, uint32_t col)
{
    cudaStream_t st = v->st;
    const uint32_t T = e.T, D = e.D, F = e.F, P = e.n_pre;
    const float eps = 1e-6f;
    float * t = v->scratch;
    bool ok = cudaMemcpyAsync(e.px, px.data(), px.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess;
    // patch rows + bias + position rows after the prefix rows (cls, registers: no position), then the first norm
    ok = ok && qml_tensor_gemm_run(e.p_patch, e.px, k_kpad, e.patch_w.p, t, D, k_np, st) == QML_TENSOR_OK;
    ok = ok && cudaMemcpyAsync(e.res + QML_CAST(size_t, P) * D, e.pos.p, QML_CAST(size_t, k_np) * D * 4, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
    if (P)
        ok = ok && cudaMemcpyAsync(e.res, e.pre.p, QML_CAST(size_t, P) * D * 4, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
             qml_tensor_res_layernorm(nullptr, D, nullptr, nullptr, e.res, P, D, QML_PTR_CAST(const float *, e.layers[0].n1w.p), QML_PTR_CAST(const float *, e.layers[0].n1b.p),
                                  eps, e.xh, st) == QML_TENSOR_OK;
    ok = ok && qml_tensor_res_layernorm(t, D, QML_PTR_CAST(const float *, e.patch_b.p), nullptr, e.res + QML_CAST(size_t, P) * D, k_np, D, QML_PTR_CAST(const float *, e.layers[0].n1w.p),
                                    QML_PTR_CAST(const float *, e.layers[0].n1b.p), eps, e.xh + QML_CAST(size_t, P) * D, st) == QML_TENSOR_OK;
    qml_attention_encoder_t at{};
    at.q = e.qkvh, at.k = e.qkvh + D, at.v = e.qkvh + 2 * D, at.ld = 3 * D, at.T = T, at.H = e.H, at.dh = e.dh;
    at.seg0 = e.seg, at.seg1 = e.seg + T, at.scale = 1.0f / sqrtf(QML_CAST(float, e.dh)), at.out = e.ah;
    const uint32_t run = e.L - 1;                            // blocks up to the second-to-last
    for (uint32_t l = 0; l < run && ok; l++)
    {
        const vit_layer_t & y = e.layers[l];
        const vit_layer_t * nx = l + 1 < run ? &e.layers[l + 1] : nullptr;
        ok = qml_tensor_gemm_run(e.p_qkv, e.xh, D, y.qkv.p, t, 3 * D, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(t, T, 3 * D, QML_PTR_CAST(const float *, y.qkv_b.p), 0, e.qkvh, st) == QML_TENSOR_OK && qml_attention_encoder(&at, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(e.p_proj, e.ah, 3 * D, y.proj.p, t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(t, D, QML_PTR_CAST(const float *, y.proj_b.p), QML_PTR_CAST(const float *, y.ls1.p), e.res, T, D, QML_PTR_CAST(const float *, y.n2w.p), QML_PTR_CAST(const float *, y.n2b.p),
                                  eps, e.xh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(e.p_fc1, e.xh, D, y.fc1.p, t, F, T, st) == QML_TENSOR_OK &&
             qml_tensor_bias_half(t, T, F, QML_PTR_CAST(const float *, y.fc1_b.p), e.gelu, e.fh, st) == QML_TENSOR_OK &&
             qml_tensor_gemm_run(e.p_fc2, e.fh, F, y.fc2.p, t, D, T, st) == QML_TENSOR_OK &&
             qml_tensor_res_layernorm(t, D, QML_PTR_CAST(const float *, y.fc2_b.p), QML_PTR_CAST(const float *, y.ls2.p), e.res, T, D, nx ? QML_PTR_CAST(const float *, nx->n1w.p) : nullptr,
                                  nx ? QML_PTR_CAST(const float *, nx->n1b.p) : nullptr, eps, nx ? e.xh : nullptr, st) == QML_TENSOR_OK;
    }
    return ok && qml_tensor_rows_half(e.res + QML_CAST(size_t, P) * D, D, k_np, D, v->cat + col, v->fused, st) == QML_TENSOR_OK;
}

//------------------------------------------------------------
//Func : parse_norm_obj
//datasets' action statistics (q01, q99, mask of "action") and robot state ones ("proprio", when given); a dataset already in
//out is replaced (dataset_statistics.json over config.json norm_stats)
//  in: ns — object of datasets; out (in/out)
// out: true when every dataset has 7 action values of each
//------------------------------------------------------------
bool parse_norm_obj(const qml_json_t & ns, std::vector<norm_t> & out)
{
    for (const auto & kv : ns.obj)
    {
        const qml_json_t * a = kv.second.get("action");
        const qml_json_t * q01 = a ? a->get("q01") : nullptr, * q99 = a ? a->get("q99") : nullptr, * m = a ? a->get("mask") : nullptr;
        if (!q01 || !q99 || q01->arr.size() != k_dim || q99->arr.size() != k_dim || (m && m->arr.size() != k_dim))
            return false;
        norm_t n;
        n.name = kv.first;
        for (uint32_t i = 0; i < k_dim; i++)
        {
            n.q01[i] = q01->arr[i].num, n.q99[i] = q99->arr[i].num;
            n.mask[i] = m ? m->arr[i].b : true;
        }
        const qml_json_t * pr = kv.second.get("proprio");
        const qml_json_t * p01 = pr ? pr->get("q01") : nullptr, * p99 = pr ? pr->get("q99") : nullptr, * pm = pr ? pr->get("mask") : nullptr;
        if (p01 && p99 && p01->arr.size() == p99->arr.size() && (!pm || pm->arr.size() == p01->arr.size()))
            for (size_t i = 0; i < p01->arr.size(); i++)
            {
                n.pq01.push_back(p01->arr[i].num), n.pq99.push_back(p99->arr[i].num);
                n.pmask.push_back(pm ? pm->arr[i].b : true);
            }
        auto same = std::find_if(out.begin(), out.end(), [&](const norm_t & x) { return x.name == n.name; });
        if (same != out.end())
            *same = n;
        else
            out.push_back(n);
    }
    return true;
}

//------------------------------------------------------------
//Func : parse_norms
//the action statistics of config.json norm_stats (q01, q99, mask of "action" per dataset)
//  in: cfg; out (out)
// out: true when every dataset has 7 values of each
//------------------------------------------------------------
bool parse_norms(const qml_json_t & cfg, std::vector<norm_t> & out)
{
    const qml_json_t * ns = cfg.get("norm_stats");
    if (!ns || ns->kind != qml_json_t::OBJ || ns->obj.empty())
        return false;
    return parse_norm_obj(*ns, out);
}

//------------------------------------------------------------
//Func : find_pt
//the PyTorch checkpoint of an OpenVLA-OFT component in dir (<stem>--<step>_checkpoint.pt, the last name in order)
//  in: dir; stem — "action_head" or "proprio_projector"
// out: its path, "" when there is none
//------------------------------------------------------------
std::string find_pt(const std::string & dir, const std::string & stem)
{
    std::string best;
    DIR * d = opendir(dir.c_str());
    if (!d)
        return best;
    const std::string pre = stem + "--", post = "_checkpoint.pt";
    while (dirent * e = readdir(d))
    {
        const std::string n = e->d_name;
        if (n.size() > pre.size() + post.size() && n.compare(0, pre.size(), pre) == 0 && n.compare(n.size() - post.size(), post.size(), post) == 0 &&
            n > best)
            best = n;
    }
    closedir(d);
    return best.empty() ? best : dir + "/" + best;
}

//------------------------------------------------------------
//Func : oft_load
//OpenVLA-OFT's action head and robot state projector (PyTorch checkpoints next to the model, read by pt_index) on the device,
//with their plans and buffers
//  in: v; ld — loader over ix; ix (in/out) — the index the checkpoints join; head, proj — their paths (proj "": a model
//      trained without the robot state)
// out: NULL, or what failed
//------------------------------------------------------------
const char * oft_load(qml_vla * v, loader_t & ld, std::map<std::string, qml_st_entry_t> & ix, const std::string & head, const std::string & proj)
{
    oft_t & h = v->h;
    const uint32_t E = v->E;
    if (!pt_index(head, "action_head.", ix) || (!proj.empty() && !pt_index(proj, "proprio_projector.", ix)))
        return "OpenVLA-OFT checkpoint (.pt)";
    std::vector<float> f;
    std::vector<int64_t> sh;
    const std::string a = "action_head.model.";
    if (!ld.vec(a + "layer_norm1.weight", h.ln1w) || !ld.vec(a + "layer_norm1.bias", h.ln1b) || !ld.mat(a + "fc1.weight", h.fc1) ||
        !ld.vec(a + "fc1.bias", h.fc1b))
        return "action head";
    for (int b = 0; b < 2; b++)
    {
        const std::string pb = a + "mlp_resnet_blocks." + std::to_string(b) + ".ffn.";
        if (!ld.vec(pb + "0.weight", h.bw[b]) || !ld.vec(pb + "0.bias", h.bb[b]) || !ld.mat(pb + "1.weight", h.bfc[b]) || !ld.vec(pb + "1.bias", h.bfcb[b]) ||
            h.bfc[b].rows != E || h.bfc[b].cols != E)
            return "action head blocks";
    }
    if (!ld.values(a + "layer_norm2.weight", h.ln2w, sh) || !ld.values(a + "layer_norm2.bias", h.ln2b, sh) || !ld.values(a + "fc2.weight", h.fc2, sh) ||
        sh.size() != 2 || sh[0] != k_dim || sh[1] != E || !ld.values(a + "fc2.bias", h.fc2b, sh))
        return "action head output";
    if (h.fc1.rows != E || h.fc1.cols != k_dim * E || h.ln1w.cols != k_dim * E)
        return "action head shape (7 action values per row)";
    if (!proj.empty() &&
        (!ld.values("proprio_projector.fc1.weight", h.pfc1, sh) || sh.size() != 2 || sh[0] != E || !ld.values("proprio_projector.fc1.bias", h.pfc1b, sh) ||
         !ld.mat("proprio_projector.fc2.weight", h.pfc2) || !ld.vec("proprio_projector.fc2.bias", h.pfc2b) || h.pfc2.rows != E || h.pfc2.cols != E))
        return "robot state projector";
    h.pdim = proj.empty() ? 0u : QML_CAST(uint32_t, h.pfc1.size() / E), h.chunk = k_oft_chunk;
    const uint32_t W = k_dim * E;
    if (qml_tensor_gemm_plan_create_f16(E, W, h.chunk, 0, &h.p_fc1) != QML_TENSOR_OK || qml_tensor_gemm_plan_create_f16(E, E, h.chunk, 0, &h.p_blk) != QML_TENSOR_OK ||
        (!proj.empty() && qml_tensor_gemm_plan_create_f16(E, E, 1, 0, &h.p_pfc2) != QML_TENSOR_OK))
        return "action head plans";
    if (!dalloc(v, QML_CAST(size_t, h.chunk) * W * 4, &h.x) || !dalloc(v, QML_CAST(size_t, h.chunk) * W * 2, &h.xh) ||
        !dalloc(v, QML_CAST(size_t, h.chunk) * E * 4, &h.r) || !dalloc(v, QML_CAST(size_t, h.chunk) * E * 4, &h.t) || !dalloc(v, QML_CAST(size_t, E) * 2, &h.ph) ||
        !dalloc(v, QML_CAST(size_t, E) * 4, &h.po))
        return "action head buffers";
    v->oft = true;
    return nullptr;
}
#include "engine/vla/qml_vla_flow.inc"
} // namespace

//------------------------------------------------------------
//Func : qml_vla_create
//  in: dir; device; out (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_create(const char * dir, int device, qml_vla_t ** out)
{
    if (!dir || !out)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: no directory");
    *out = nullptr;
    std::string d = dir;
    // a model opened from its weight image (<dir>/.qml/<hash>.qimg): the checkpoint directory above it
    const size_t qi = d.rfind("/.qml/");
    if (qi != std::string::npos && access((d + "/config.json").c_str(), R_OK) != 0)
        d = d.substr(0, qi);
    qml_json_t cfg, pre;
    if (!load_json(d + "/config.json", cfg))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vla: %s/config.json", dir);
    if (const qml_json_t * ty = cfg.get("type"))
        if (ty->kind == qml_json_t::STR && ty->str == "smolvla")
        {
            // a flow matching policy: vision, language model and action expert in one
            qml_vla * v = new qml_vla();
            v->device = device;
            v->flow = new flow_t();
            std::string missing;
            const char * why = nullptr;
            if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&v->st, cudaStreamNonBlocking) != cudaSuccess)
                why = "CUDA device";
            else
                why = flow_load(v, d, cfg, *v->flow, missing);
            if (why)
            {
                qml_vla_destroy(v);
                return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vla: SmolVLA %s %s", why, missing.c_str());
            }
            const flow_t & fl = *v->flow;
            qml_log(QML_LOG_INFO, "vla", "SmolVLA flow matching policy on the qml kernels: %u camera(s) at 512 px (SigLIP %u blocks, "
                    "pixel shuffle, %u rows each), language model %u layers x %u, action expert %u layers x %u (cross attention every other "
                    "layer), %u actions x %u per call over %u Euler steps", fl.cams, fl.VL, k_fv_rows, fl.L, fl.E, fl.L, fl.Ex, fl.chunk, fl.adim, fl.steps);
            *out = v;
            return QML_OK;
        }
    const qml_json_t * archs = cfg.get("architectures");
    const qml_json_t * ids = cfg.get("timm_model_ids");
    const qml_json_t * spec = cfg.get("arch_specifier");
    const qml_json_t * sizes = cfg.get("image_sizes");
    const qml_json_t * llm = cfg.get("llm_backbone_id");
    if (!archs || archs->arr.empty() || archs->arr[0].str != "OpenVLAForActionPrediction")
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vla: not an OpenVLA model");
    // backbones: DINOv2 + SigLIP (fused, 3-layer projector) or SigLIP alone (2-layer projector), 224 px
    const bool fused = ids && ids->arr.size() == 2 && ids->arr[0].str == "vit_large_patch14_reg4_dinov2.lvd142m" &&
                       ids->arr[1].str == "vit_so400m_patch14_siglip_224" && spec && spec->str == "no-align+fused-gelu-mlp";
    const bool single = ids && ids->arr.size() == 1 && ids->arr[0].str == "vit_so400m_patch14_siglip_224" && spec && spec->str == "no-align+gelu-mlp";
    bool sizes_ok = sizes && !sizes->arr.empty();
    for (size_t k = 0; sizes_ok && k < sizes->arr.size(); k++)
        sizes_ok = QML_CAST(uint32_t, sizes->arr[k].num) == k_img;
    if ((!fused && !single) || !sizes_ok || !llm || (llm->str != "llama2-7b-pure" && llm->str != "vicuna-v15-7b"))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED),
                             "vla: OpenVLA backbone other than dinosiglip / siglip 224 px with a GELU MLP and Llama 2 / Vicuna v1.5 7B");
    const uint32_t n_enc = fused ? 2 : 1;
    if (!load_json(d + "/preprocessor_config.json", pre))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vla: %s/preprocessor_config.json", dir);
    const qml_json_t * means = pre.get("means"), * stds = pre.get("stds"), * strat = pre.get("image_resize_strategy");
    if (!means || !stds || means->arr.size() != n_enc || stds->arr.size() != n_enc || !strat || (strat->str != "resize-naive" && strat->str != "letterbox"))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_UNSUPPORTED), "vla: image processor other than resize-naive / letterbox with one normalization per encoder");
    qml_vla * v = new qml_vla();
    v->device = device, v->n_enc = n_enc;
    v->letterbox = strat->str == "letterbox";
    if (const qml_json_t * fl = pre.get("tvf_letterbox_fill"))
        for (size_t c = 0; c < 3 && c < fl->arr.size(); c++)
            v->fill[c] = QML_CAST(uint8_t, fl->arr[c].num);
    v->prompt_style = llm->str == "vicuna-v15-7b" ? 1u : 0u;
    qml_json_t dstat;                                        // dataset_statistics.json (OpenVLA-OFT fine-tunes: their own datasets)
    const bool has_dstat = load_json(d + "/dataset_statistics.json", dstat) && dstat.kind == qml_json_t::OBJ;
    if (!parse_norms(cfg, v->norms) || (has_dstat && !parse_norm_obj(dstat, v->norms)))
    {
        delete v;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vla: norm_stats");
    }
    const qml_json_t * tc = cfg.get("text_config");
    const qml_json_t * pad = cfg.get("pad_to_multiple_of");
    if (tc && tc->get("vocab_size") && pad)
        v->action_base = QML_CAST(int32_t, tc->get("vocab_size")->num) - QML_CAST(int32_t, pad->num);
    // encoders: DINOv2 ViT-L/14 (4 registers, LayerScale, GELU erf), SigLIP so400m/14 (GELU tanh); 2nd-to-last block out.
    // The first is vision_backbone.featurizer, the second (fused) vision_backbone.fused_featurizer
    auto dino = [](vit_t & e, const char * pfx) { e.prefix = pfx, e.D = 1024, e.H = 16, e.dh = 64, e.F = 4096, e.L = 24, e.n_pre = 5, e.gelu = 2; };
    auto siglip = [](vit_t & e, const char * pfx) { e.prefix = pfx, e.D = 1152, e.H = 16, e.dh = 72, e.F = 4304, e.L = 27, e.n_pre = 0, e.gelu = 1; };
    if (fused)
        dino(v->enc[0], "vision_backbone.featurizer."), siglip(v->enc[1], "vision_backbone.fused_featurizer.");
    else
        siglip(v->enc[0], "vision_backbone.featurizer.");
    for (uint32_t k = 0; k < n_enc; k++)
        for (int c = 0; c < 3; c++)
        {
            v->enc[k].mean[c] = QML_CAST(float, means->arr[k].arr[QML_CAST(size_t, c)].num);
            v->enc[k].std_[c] = QML_CAST(float, stds->arr[k].arr[QML_CAST(size_t, c)].num);
        }
    std::map<std::string, qml_st_entry_t> ix;
    loader_t ld;
    ld.ix = &ix, ld.v = v;
    const char * why = nullptr;
    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&v->st, cudaStreamNonBlocking) != cudaSuccess)
        why = "CUDA device";
    else if (!qml_st_index(d, ix))
        why = "safetensors index";
    for (uint32_t k = 0; k < n_enc && !why; k++)
    {
        why = vit_load(v, ld, v->enc[k], v->enc[k].n_pre ? std::vector<std::string>{ "cls_token", "reg_token" } : std::vector<std::string>{});
        v->fused += v->enc[k].D;
    }
    // projector: fc1 .. fcN with GELU (erf) between them
    const uint32_t n_proj = fused ? 3 : 2;
    v->pw.resize(n_proj), v->pb.resize(n_proj), v->pp.assign(n_proj, nullptr);
    for (uint32_t l = 0; l < n_proj && !why; l++)
        if (!ld.mat("projector.fc" + std::to_string(l + 1) + ".weight", v->pw[l]) || !ld.vec("projector.fc" + std::to_string(l + 1) + ".bias", v->pb[l]))
            why = "projector";
    uint32_t widest = 0;
    if (!why)
    {
        v->E = v->pw.back().rows;
        for (uint32_t l = 0; l < n_proj && !why; l++)
        {
            if (v->pw[l].cols != (l ? v->pw[l - 1].rows : v->fused))
                why = "projector shape";
            widest = std::max(widest, v->pw[l].rows);
        }
    }
    if (!why)
    {
        size_t sc = QML_CAST(size_t, k_np) * widest;
        for (uint32_t k = 0; k < n_enc; k++)
            sc = std::max<size_t>({ sc, QML_CAST(size_t, v->enc[k].T) * 3 * v->enc[k].D, QML_CAST(size_t, v->enc[k].T) * v->enc[k].F });
        for (uint32_t l = 0; l < n_proj && !why; l++)
            if (qml_tensor_gemm_plan_create_f16(v->pw[l].rows, v->pw[l].cols, k_np, 0, &v->pp[l]) != QML_TENSOR_OK)
                why = "projector plans";
        if (!why && (!dalloc(v, QML_CAST(size_t, k_np) * v->fused * 2, &v->cat) || !dalloc(v, QML_CAST(size_t, k_np) * widest * 2, &v->h1) ||
                     !dalloc(v, QML_CAST(size_t, k_np) * widest * 2, &v->h2) || !dalloc(v, sc * 4, &v->scratch) ||
                     !dalloc(v, QML_CAST(size_t, k_np) * v->E * 4, &v->out)))
            why = "buffers";
    }
    // OpenVLA-OFT: an action head and a robot state projector next to the model (LoRA merged into its weights)
    const std::string pt_head = find_pt(d, "action_head"), pt_proj = find_pt(d, "proprio_projector");
    if (!why && !pt_head.empty())
        why = oft_load(v, ld, ix, pt_head, pt_proj);
    if (why)
    {
        const std::string detail = ld.missing;
        qml_vla_destroy(v);
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vla: %s %s", why, detail.c_str());
    }
    std::string proj = std::to_string(v->fused);
    for (const dw_t & w : v->pw)
        proj += " -> " + std::to_string(w.rows);
    qml_log(QML_LOG_INFO, "vla", "OpenVLA vision on the qml kernels: %s (%u of %u blocks each), GELU MLP %s, %s, %s prompt, %zu dataset(s) of "
            "action statistics", fused ? "DINOv2 ViT-L/14 + registers and SigLIP so400m/14" : "SigLIP so400m/14", v->enc[0].L - 1, v->enc[0].L,
            proj.c_str(), v->letterbox ? "letterbox" : "resize-naive", v->prompt_style ? "Vicuna v1.5 chat" : "In / Out", v->norms.size());
    if (v->oft)
        qml_log(QML_LOG_INFO, "vla", "OpenVLA-OFT: L1 regression action head (MLP ResNet, 2 blocks) of %u x %u actions per pass over bidirectional "
                "attention, %s", v->h.chunk, k_dim, v->h.pdim ? ("robot state projector of " + std::to_string(v->h.pdim) + " values").c_str() : "no robot state");
    *out = v;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vla_destroy
//  in: v
// out: none
//------------------------------------------------------------
void qml_vla_destroy(qml_vla_t * v)
{
    if (!v)
        return;
    cudaSetDevice(v->device);
    if (v->st)
        cudaStreamSynchronize(v->st);
    for (vit_t & e : v->enc)
        for (qml_tensor_gemm_plan_t * p : { e.p_patch, e.p_qkv, e.p_proj, e.p_fc1, e.p_fc2 })
            qml_tensor_gemm_plan_destroy(p);
    for (qml_tensor_gemm_plan_t * p : v->pp)
        qml_tensor_gemm_plan_destroy(p);
    for (qml_tensor_gemm_plan_t * p : { v->h.p_fc1, v->h.p_blk, v->h.p_pfc2 })
        qml_tensor_gemm_plan_destroy(p);
    if (v->flow)
    {
        flow_free(*v->flow);
        delete v->flow;
    }
    for (void * p : v->allocs)
        cudaFree(p);
    if (v->st)
        cudaStreamDestroy(v->st);
    delete v;
}

//------------------------------------------------------------
//Func : qml_vla_get_info
//  in: v; out (out)
// out: none
//------------------------------------------------------------
void qml_vla_get_info(const qml_vla_t * v, qml_vla_info_t * out)
{
    if (!v || !out)
        return;
    memset(out, 0, sizeof *out);
    if (const flow_t * fl = v->flow)
    {
        out->n_rows = k_fv_rows, out->n_embd = fl->E, out->image_size = k_fv_img, out->action_dim = fl->adim;
        out->chunk = fl->chunk, out->proprio_dim = fl->sdim, out->flow = 1, out->steps = fl->steps, out->cameras = fl->cams;
        return;
    }
    out->n_rows = k_np, out->n_embd = v->E, out->image_size = k_img, out->action_dim = k_dim;
    out->n_keys = QML_CAST(uint32_t, v->norms.size()), out->action_base = v->action_base;
    out->prompt_style = v->prompt_style;
    out->oft = v->oft ? 1u : 0u, out->chunk = v->oft ? v->h.chunk : 1u, out->proprio_dim = v->oft ? v->h.pdim : 0u;
    out->cameras = v->oft ? 0u : 1u;
}

//------------------------------------------------------------
//Func : qml_vla_key
//  in: v; i
// out: name or NULL
//------------------------------------------------------------
const char * qml_vla_key(const qml_vla_t * v, uint32_t i)
{
    return v && i < v->norms.size() ? v->norms[i].name.c_str() : nullptr;
}

//------------------------------------------------------------
//Func : qml_vla_encode_rgb
//  in: v; rgb, w, h; rows (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_encode_rgb(qml_vla_t * v, const uint8_t * rgb, int w, int h, float * rows)
{
    if (!v || !rgb || w <= 0 || h <= 0 || !rows)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: image %d x %d", w, h);
    std::vector<uint8_t> img;
    if (v->letterbox)
        letterbox_224(rgb, w, h, v->fill, img);
    else
        resize_bicubic(rgb, w, h, QML_CAST(int, k_img), QML_CAST(int, k_img), img);
    std::vector<__half> px[2];
    for (uint32_t k = 0; k < v->n_enc; k++)
        patches(v->enc[k], img.data(), px[k]);
    std::lock_guard<std::mutex> g(v->mu);
    cudaStream_t st = v->st;
    bool ok = cudaSetDevice(v->device) == cudaSuccess;
    for (uint32_t k = 0, col = 0; k < v->n_enc && ok; col += v->enc[k].D, k++)
        ok = vit_run(v, v->enc[k], px[k], col);
    // projector: each layer's GEMM + bias, GELU (erf) between layers as f16, the last one fp32 rows
    float * t = v->scratch;
    const __half * in = v->cat;
    uint32_t K = v->fused;
    for (size_t l = 0; l < v->pw.size() && ok; l++)
    {
        const bool last = l + 1 == v->pw.size();
        __half * o = (l % 2) ? v->h2 : v->h1;
        const uint32_t N = v->pw[l].rows;
        ok = qml_tensor_gemm_run(v->pp[l], in, K, v->pw[l].p, last ? v->out : t, N, k_np, st) == QML_TENSOR_OK &&
             (last ? qml_tensor_bias_rows(v->out, QML_PTR_CAST(const float *, v->pb[l].p), k_np, N, N, st) : qml_tensor_bias_half(t, k_np, N, QML_PTR_CAST(const float *, v->pb[l].p), 2, o, st)) ==
                 QML_TENSOR_OK;
        in = o, K = N;
    }
    ok = ok && cudaMemcpyAsync(rows, v->out, QML_CAST(size_t, k_np) * v->E * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
         cudaStreamSynchronize(st) == cudaSuccess;
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: encoder kernels failed: %s", cudaGetErrorString(cudaGetLastError()));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vla_encode
//  in: v; data, n; rows (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_encode(qml_vla_t * v, const uint8_t * data, size_t n, float * rows)
{
    int w = 0, h = 0, c = 0;
    uint8_t * px = data && n && n < (size_t) INT32_MAX ? stbi_load_from_memory(data, QML_CAST(int, n), &w, &h, &c, 3) : nullptr;
    if (!px)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vla: image decode: %s",
                             stbi_failure_reason() ? stbi_failure_reason() : "empty");
    const qml_status_t st = qml_vla_encode_rgb(v, px, w, h, rows);
    stbi_image_free(px);
    return st;
}

//------------------------------------------------------------
//Func : qml_vla_prompt
//  in: v; instruction; prefix; out, cap
// out: length
//------------------------------------------------------------
size_t qml_vla_prompt(const qml_vla_t * v, const char * instruction, const char * prefix, char * out, size_t cap)
{
    if (!v || !instruction || !out || !cap)
        return 0;
    std::string t;
    if (v->prompt_style == 0 && v->oft)
    {
        // OpenVLA-OFT's get_vla_action lower-cases the task
        std::string lo = instruction;
        for (char & c : lo)
            c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
        t = "In: What action should the robot take to " + lo + "?\nOut:";
    }
    else if (v->prompt_style == 0)
        t = std::string("In: What action should the robot take to ") + instruction + "?\nOut:";
    else
    {
        // Prismatic's VicunaV15ChatPromptBuilder (model family openvla), as ECoT builds it: system text, the turn, the answer's start
        std::string lo = instruction;
        for (char & c : lo)
            c = QML_CAST(char, tolower(QML_CAST(unsigned char, c)));
        t = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers "
            "to the user's questions. USER: What action should the robot take to " + lo + "? ASSISTANT:";
        if (prefix && *prefix)
            t += std::string(" ") + prefix;
    }
    snprintf(out, cap, "%s", t.c_str());
    return t.size();
}

//------------------------------------------------------------
//Func : qml_vla_action
//  in: v; key; tokens, n; action (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_action(const qml_vla_t * v, const char * key, const int32_t * tokens, uint32_t n, float * action)
{
    if (!v || !tokens || !action || n != k_dim)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: %u action tokens (%u)", n, k_dim);
    const norm_t * ns = nullptr;
    if (!key || !*key)
        ns = v->norms.size() == 1 ? &v->norms[0] : nullptr;
    else
        for (const norm_t & x : v->norms)
            if (x.name == key)
                ns = &x;
    if (!ns)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NOT_FOUND), "vla: unnorm key %s", key && *key ? key : "(none; the model has several)");
    // bins = linspace(-1, 1, 256), centers between them; token t is bin action_base - t (clipped to the 255 centers)
    for (uint32_t i = 0; i < k_dim; i++)
    {
        const int idx = std::min(std::max(v->action_base - tokens[i] - 1, 0), k_bins - 2);
        const double lo = -1.0 + 2.0 * idx / (k_bins - 1), hi = -1.0 + 2.0 * (idx + 1) / (k_bins - 1);
        const double c = (lo + hi) / 2.0;
        action[i] = ns->mask[i] ? QML_CAST(float, 0.5 * (c + 1.0) * (ns->q99[i] - ns->q01[i]) + ns->q01[i]) : QML_CAST(float, c);
    }
    return QML_OK;
}

namespace
{
//------------------------------------------------------------
//Func : find_norm
//  in: v; key — unnorm key, NULL / "" for the only one
// out: the dataset's statistics, NULL when unknown (or several and no key)
//------------------------------------------------------------
const norm_t * find_norm(const qml_vla * v, const char * key)
{
    if (!key || !*key)
        return v->norms.size() == 1 ? &v->norms[0] : nullptr;
    for (const norm_t & x : v->norms)
        if (x.name == key)
            return &x;
    return nullptr;
}
} // namespace

//------------------------------------------------------------
//Func : qml_vla_proprio
//  in: v; key; state, n; row (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_proprio(qml_vla_t * v, const char * key, const float * state, uint32_t n, float * row)
{
    if (!v || !v->oft || !state || !row || n != v->h.pdim)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: robot state of %u values (%u, OpenVLA-OFT only)", n,
                             v && v->oft ? v->h.pdim : 0);
    const norm_t * ns = find_norm(v, key);
    if (!ns)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NOT_FOUND), "vla: unnorm key %s", key && *key ? key : "(none; the model has several)");
    if (ns->pq01.size() != n)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NOT_FOUND), "vla: dataset %s has no robot state statistics of %u values", ns->name.c_str(), n);
    // BOUNDS_Q99 normalization, clipped to [-1, 1]; fc1 and GELU (erf) here, fc2 on the device
    const oft_t & h = v->h;
    const uint32_t E = v->E;
    std::vector<double> x(n);
    for (uint32_t i = 0; i < n; i++)
        x[i] = std::min(1.0, std::max(-1.0, ns->pmask[i] ? 2.0 * (QML_CAST(double, state[i]) - QML_CAST(double, ns->pq01[i])) / (ns->pq99[i] - ns->pq01[i] + 1e-8) - 1.0 : QML_CAST(double, state[i])));
    std::vector<__half> a(E);
    for (uint32_t o = 0; o < E; o++)
    {
        double y = h.pfc1b[o];
        for (uint32_t i = 0; i < n; i++)
            y += QML_CAST(double, h.pfc1[QML_CAST(size_t, o) * n + i]) * x[i];
        a[o] = __float2half(QML_CAST(float, 0.5 * y * (1.0 + erf(y * 0.7071067811865476))));
    }
    std::lock_guard<std::mutex> g(v->mu);
    cudaStream_t st = v->st;
    const bool ok = cudaSetDevice(v->device) == cudaSuccess && cudaMemcpyAsync(h.ph, a.data(), QML_CAST(size_t, E) * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                    qml_tensor_gemm_run(h.p_pfc2, h.ph, E, h.pfc2.p, h.po, E, 1, st) == QML_TENSOR_OK &&
                    qml_tensor_bias_rows(h.po, QML_PTR_CAST(const float *, h.pfc2b.p), 1, E, E, st) == QML_TENSOR_OK &&
                    cudaMemcpyAsync(row, h.po, QML_CAST(size_t, E) * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
    if (!ok)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: robot state projector: %s", cudaGetErrorString(cudaGetLastError()));
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vla_chunk
//  in: v; key; hidden; actions (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_chunk(qml_vla_t * v, const char * key, const float * hidden, float * actions)
{
    if (!v || !v->oft || !hidden || !actions)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: action chunk (OpenVLA-OFT only)");
    const norm_t * ns = find_norm(v, key);
    if (!ns)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_NOT_FOUND), "vla: unnorm key %s", key && *key ? key : "(none; the model has several)");
    const oft_t & h = v->h;
    const uint32_t E = v->E, W = k_dim * E, C = h.chunk;
    std::vector<float> r(QML_CAST(size_t, C) * E);
    {
        // the hidden rows as C rows of 7 E values: LayerNorm, fc1 + ReLU, two residual blocks (LayerNorm, fc + ReLU, add)
        std::lock_guard<std::mutex> g(v->mu);
        cudaStream_t st = v->st;
        bool ok = cudaSetDevice(v->device) == cudaSuccess && cudaMemcpyAsync(h.x, hidden, QML_CAST(size_t, C) * W * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                  qml_tensor_res_layernorm(nullptr, W, nullptr, nullptr, h.x, C, W, QML_PTR_CAST(const float *, h.ln1w.p), QML_PTR_CAST(const float *, h.ln1b.p), 1e-5f, h.xh, st) == QML_TENSOR_OK &&
                  qml_tensor_gemm_run(h.p_fc1, h.xh, W, h.fc1.p, h.r, E, C, st) == QML_TENSOR_OK &&
                  qml_tensor_bias_relu(h.r, C, E, QML_PTR_CAST(const float *, h.fc1b.p), nullptr, st) == QML_TENSOR_OK;
        for (int b = 0; b < 2 && ok; b++)
            ok = qml_tensor_res_layernorm(nullptr, E, nullptr, nullptr, h.r, C, E, QML_PTR_CAST(const float *, h.bw[b].p), QML_PTR_CAST(const float *, h.bb[b].p), 1e-5f, h.xh, st) == QML_TENSOR_OK &&
                 qml_tensor_gemm_run(h.p_blk, h.xh, E, h.bfc[b].p, h.t, E, C, st) == QML_TENSOR_OK &&
                 qml_tensor_bias_relu(h.t, C, E, QML_PTR_CAST(const float *, h.bfcb[b].p), h.r, st) == QML_TENSOR_OK;
        ok = ok && cudaMemcpyAsync(r.data(), h.r, r.size() * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
        if (!ok)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: action head: %s", cudaGetErrorString(cudaGetLastError()));
    }
    // last LayerNorm and fc2 on the host (7 outputs per row), then the dataset's BOUNDS_Q99 scale
    for (uint32_t c = 0; c < C; c++)
    {
        const float * x = r.data() + QML_CAST(size_t, c) * E;
        double mean = 0.0, var = 0.0;
        for (uint32_t i = 0; i < E; i++)
            mean += QML_CAST(double, x[i]);
        mean /= E;
        for (uint32_t i = 0; i < E; i++)
            var += (QML_CAST(double, x[i]) - mean) * (QML_CAST(double, x[i]) - mean);
        const double inv = 1.0 / sqrt(var / E + 1e-5);
        for (uint32_t j = 0; j < k_dim; j++)
        {
            double y = h.fc2b[j];
            for (uint32_t i = 0; i < E; i++)
                y += QML_CAST(double, h.fc2[QML_CAST(size_t, j) * E + i]) * ((QML_CAST(double, x[i]) - mean) * inv * QML_CAST(double, h.ln2w[i]) + QML_CAST(double, h.ln2b[i]));
            actions[QML_CAST(size_t, c) * k_dim + j] = ns->mask[j] ? QML_CAST(float, 0.5 * (y + 1.0) * (ns->q99[j] - ns->q01[j] + 1e-8) + ns->q01[j]) : QML_CAST(float, y);
        }
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vla_flow_tokens
//  in: v; instruction; out, cap
// out: token count, or -1
//------------------------------------------------------------
int32_t qml_vla_flow_tokens(const qml_vla_t * v, const char * instruction, int32_t * out, int32_t cap)
{
    std::vector<int32_t> t;
    if (!v || !v->flow || !flow_tokens(*v->flow, instruction, t))
        return -1;
    for (size_t i = 0; i < t.size() && QML_CAST(int32_t, i) < cap; i++)
        out[i] = t[i];
    return QML_CAST(int32_t, t.size());
}

//------------------------------------------------------------
//Func : qml_vla_flow_image
//  in: v; rgb, w, h; rows (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_flow_image(qml_vla_t * v, const uint8_t * rgb, int w, int h, float * rows)
{
    if (!v || !v->flow || !rgb || w <= 0 || h <= 0 || !rows)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: flow image");
    std::lock_guard<std::mutex> lk(v->mu);
    cudaSetDevice(v->device);
    flow_t & fl = *v->flow;
    std::vector<__half> px;
    flow_pixels(rgb, w, h, px);
    if (!flow_vision(v, fl, px) || cudaMemcpyAsync(rows, fl.img, QML_CAST(size_t, k_fv_rows) * fl.E * 4, cudaMemcpyDeviceToHost, v->st) != cudaSuccess ||
        cudaStreamSynchronize(v->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: flow vision kernels");
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vla_flow_rgb
//  in: v; images, n_images; instruction; state, n_state; seed; noise; actions (out); times (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_flow_rgb(qml_vla_t * v, const qml_vla_image_t * images, uint32_t n_images, const char * instruction, const float * state,
                              uint32_t n_state, uint64_t seed, const float * noise, float * actions, qml_vla_flow_times_t * times)
{
    if (!v || !v->flow || !images || !instruction || !state || !actions)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: flow arguments");
    flow_t & fl = *v->flow;
    if (n_images != fl.cams || n_state != fl.sdim)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: %u image(s) and %u state values wanted", fl.cams, fl.sdim);
    for (uint32_t i = 0; i < n_images; i++)
        if (!images[i].rgb || images[i].w <= 0 || images[i].h <= 0)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: image %u", i);
    std::lock_guard<std::mutex> lk(v->mu);
    cudaSetDevice(v->device);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> tok;
    if (!flow_tokens(fl, instruction, tok))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: instruction tokens");
    const uint32_t ni = k_fv_rows * fl.cams, L = ni + QML_CAST(uint32_t, tok.size()) + 1, T = fl.chunk;
    std::vector<float> pre(QML_CAST(size_t, L) * fl.E);
    // prefix: image rows x sqrt(E), instruction rows x sqrt(E), the robot state row (normalized, zero-padded, state_proj)
    const float sc = sqrtf(QML_CAST(float, fl.E));
    for (uint32_t i = 0; i < fl.cams; i++)
    {
        std::vector<__half> px;
        flow_pixels(images[i].rgb, images[i].w, images[i].h, px);
        float * dst = pre.data() + QML_CAST(size_t, i) * k_fv_rows * fl.E;
        if (!flow_vision(v, fl, px) || cudaMemcpyAsync(dst, fl.img, QML_CAST(size_t, k_fv_rows) * fl.E * 4, cudaMemcpyDeviceToHost, v->st) != cudaSuccess ||
            cudaStreamSynchronize(v->st) != cudaSuccess)
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: flow vision kernels");
        for (size_t k = 0; k < QML_CAST(size_t, k_fv_rows) * fl.E; k++)
            dst[k] *= sc;
    }
    if (!flow_embed(fl, tok, pre.data() + QML_CAST(size_t, ni) * fl.E))
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: token embeddings");
    std::vector<float> sn(fl.S, 0.0f);
    for (uint32_t i = 0; i < fl.sdim; i++)
        sn[i] = (state[i] - fl.s_mean[i]) / (fl.s_std[i] + 1e-8f);
    float * srow = pre.data() + QML_CAST(size_t, L - 1) * fl.E;
    for (uint32_t o = 0; o < fl.E; o++)
    {
        float acc = fl.state_b[o];
        for (uint32_t i = 0; i < fl.S; i++)
            acc += fl.state_w[QML_CAST(size_t, o) * fl.S + i] * sn[i];
        srow[o] = acc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    // attention ranges of the action steps: self layers see the prefix and the action rows up to their own, cross layers the
    // prefix; prefix rows (not used) see themselves
    const uint32_t TA = L + T;
    std::vector<int32_t> ss(2 * QML_CAST(size_t, TA)), cs(2 * QML_CAST(size_t, TA));
    for (uint32_t r = 0; r < TA; r++)
    {
        const bool act = r >= L;
        ss[r] = act ? 0 : QML_CAST(int32_t, r), ss[TA + r] = QML_CAST(int32_t, r + 1);
        cs[r] = act ? 0 : QML_CAST(int32_t, r), cs[TA + r] = act ? QML_CAST(int32_t, L) : QML_CAST(int32_t, r + 1);
    }
    if (cudaMemcpyAsync(fl.h, pre.data(), pre.size() * 4, cudaMemcpyHostToDevice, v->st) != cudaSuccess ||
        cudaMemcpyAsync(fl.seg_s, ss.data(), ss.size() * 4, cudaMemcpyHostToDevice, v->st) != cudaSuccess ||
        cudaMemcpyAsync(fl.seg_c, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice, v->st) != cudaSuccess || !flow_prefix(v, fl, L) ||
        cudaStreamSynchronize(v->st) != cudaSuccess)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: flow prefix kernels");
    const auto t2 = std::chrono::steady_clock::now();
    // Euler steps from the noise at t = 1: x <- x + dt v, dt = -1 / steps
    std::vector<float> x(QML_CAST(size_t, T) * fl.A), vel(x.size()), temb;
    if (noise)
        memcpy(x.data(), noise, x.size() * 4);
    else
        qml_noise_normal(seed, x.size(), x.data());
    const double dt = -1.0 / fl.steps;
    for (uint32_t k = 0; k < fl.steps; k++)
    {
        const float t = QML_CAST(float, 1.0 + k * dt);
        flow_time_rows(fl, QML_CAST(double, t), temb);
        if (cudaMemcpyAsync(fl.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice, v->st) != cudaSuccess || !flow_velocity(v, fl, L, temb, vel.data()))
            return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_IO), "vla: flow step kernels");
        for (size_t i = 0; i < x.size(); i++)
            x[i] = x[i] + QML_CAST(float, dt) * vel[i];
    }
    for (uint32_t r = 0; r < T; r++)
        for (uint32_t c = 0; c < fl.adim; c++)
            actions[QML_CAST(size_t, r) * fl.adim + c] = x[QML_CAST(size_t, r) * fl.A + c] * fl.a_std[c] + fl.a_mean[c];
    const auto t3 = std::chrono::steady_clock::now();
    if (times)
    {
        times->vision_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times->prefix_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        times->flow_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        times->prefix_rows = L;
    }
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_vla_flow
//  in: v; images, sizes, n_images — encoded files; instruction; state, n_state; seed; noise; actions (out); times (out)
// out: status
//------------------------------------------------------------
qml_status_t qml_vla_flow(qml_vla_t * v, const uint8_t * const * images, const size_t * sizes, uint32_t n_images, const char * instruction,
                          const float * state, uint32_t n_state, uint64_t seed, const float * noise, float * actions, qml_vla_flow_times_t * times)
{
    if (!v || !images || !sizes || n_images > 8)
        return qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_INVALID_ARG), "vla: flow images");
    std::vector<qml_vla_image_t> im(n_images);
    std::vector<uint8_t *> dec(n_images, nullptr);
    qml_status_t r = QML_OK;
    for (uint32_t i = 0; i < n_images && r == QML_OK; i++)
    {
        int w = 0, h = 0, c = 0;
        dec[i] = stbi_load_from_memory(images[i], QML_CAST(int, sizes[i]), &w, &h, &c, 3);
        if (!dec[i])
            r = qml_error_set(QML_ERR_MAKE(QML_MOD_MODEL, QML_E_FORMAT), "vla: image %u is not a JPEG / PNG", i);
        im[i].rgb = dec[i], im[i].w = w, im[i].h = h;
    }
    if (r == QML_OK)
        r = qml_vla_flow_rgb(v, im.data(), n_images, instruction, state, n_state, seed, noise, actions, times);
    for (uint8_t * p : dec)
        stbi_image_free(p);
    return r;
}
